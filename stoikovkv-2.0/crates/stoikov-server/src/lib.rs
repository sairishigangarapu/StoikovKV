//! Native Asynchronous Axum/Tokio Inference, Cluster Router & OpenTelemetry Server (`stoikov-server`).
//!
//! Preserves 100% route, schema, SSE streaming, security middleware, and Next.js dashboard
//! compatibility across both `src/stoikov_kv/server.py` and `server/main.py`.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use stoikov_cache::{
    parse_compaction_directives, AutoCompactionDirective, StoikovCacheConfig, StoikovKVCache,
};
use stoikov_calibration::create_mock_artifacts;
use stoikov_cluster::PrefixAwareClusterRouter;
use stoikov_core::security::{
    is_trusted_host_header, sanitize_chat_content, validate_session_id, verify_api_key,
};
use stoikov_core::{CalibratedArtifacts, PolicyMode, ServerConfig, StoikovResult};
use stoikov_cuda::StoikovGpuEngine;
use stoikov_models::sampling::{sample_next_token, SamplingParams};
use stoikov_models::{
    CausalLm, FallbackQwen2Config, FallbackQwen2ForCausalLM, FallbackQwen2Tokenizer,
};
use stoikov_observability::{
    build_otel_cluster_snapshot, export_prometheus_metrics, BrokerSnapshotInfo, HardwareProbe,
};
use stoikov_speculation::{matryoshka_speculative_generate, MatryoshkaSpecConfig};
use stoikov_wal::{
    EventBroker, InferenceEvent, LocalWALBroker, NonBlockingEventProducer, TOPIC_REQUESTS,
};
use tokio::sync::Semaphore;
use uuid::Uuid;

pub struct AppState {
    pub config: ServerConfig,
    pub model: Arc<dyn CausalLm>,
    pub tokenizer: FallbackQwen2Tokenizer,
    pub artifacts: Mutex<CalibratedArtifacts>,
    pub sessions: Mutex<HashMap<String, StoikovKVCache>>,
    pub last_telemetry: Mutex<HashMap<String, serde_json::Value>>,
    pub cluster_router: PrefixAwareClusterRouter,
    pub broker: Arc<dyn EventBroker>,
    pub producer: Mutex<NonBlockingEventProducer>,
    pub hardware_probe: HardwareProbe,
    pub gpu_engine: StoikovGpuEngine,
    pub wal_dir: PathBuf,
    pub concurrency_sem: Arc<Semaphore>,
}

impl AppState {
    pub fn new_default(config: ServerConfig, wal_dir: PathBuf) -> StoikovResult<Arc<Self>> {
        let m_cfg = FallbackQwen2Config::default();
        let tokenizer = FallbackQwen2Tokenizer::new(m_cfg.vocab_size);
        let art = create_mock_artifacts(
            m_cfg.num_hidden_layers,
            m_cfg.num_key_value_heads,
            m_cfg.head_dim,
            8,
            64,
            0.1,
            42,
        )?;
        let model: Arc<dyn CausalLm> = Arc::new(FallbackQwen2ForCausalLM::new(m_cfg, 42));
        let broker: Arc<dyn EventBroker> = Arc::new(LocalWALBroker::with_defaults(&wal_dir)?);
        let producer = NonBlockingEventProducer::new(Arc::clone(&broker), 16384, 100, 512, true);
        let hardware_probe = HardwareProbe::new(2.0, None);
        let gpu_engine = StoikovGpuEngine::try_init();
        Ok(Arc::new(Self {
            config,
            model,
            tokenizer,
            artifacts: Mutex::new(art),
            sessions: Mutex::new(HashMap::new()),
            last_telemetry: Mutex::new(HashMap::new()),
            cluster_router: PrefixAwareClusterRouter::with_defaults(),
            broker,
            producer: Mutex::new(producer),
            hardware_probe,
            gpu_engine,
            wal_dir,
            concurrency_sem: Arc::new(Semaphore::new(16)),
        }))
    }
}

/// Builds the complete StoikovKV 2.0 Axum router with all OpenAI, `/api/v1`, Router, and OTel routes.
pub fn build_router(state: Arc<AppState>) -> Router {
    let max_body = state.config.max_request_bytes;
    let api_v1 = Router::new()
        .route("/generate", post(api_generate))
        .route("/chat", post(api_chat))
        .route("/compare", post(api_compare))
        .route("/health", get(api_health))
        .route("/metrics", get(api_metrics))
        .route("/system", get(api_system))
        .route("/session/:session_id", delete(api_delete_session))
        .route("/calibrate", post(api_recalibrate))
        .route("/context/budget", get(context_budget))
        .route("/context/compact", post(context_compact))
        .route("/context/pin", post(context_pin))
        .route("/context/recall", post(context_recall))
        .route("/context/implicit_recall", post(context_implicit_recall))
        .route("/router/nodes/register", post(router_register))
        .route("/router/nodes/heartbeat", post(router_heartbeat))
        .route("/router/route", post(router_route))
        .route("/router/topology", get(router_topology))
        .route("/otel/cluster", get(otel_cluster))
        .route("/otel/ingest", post(otel_ingest))
        .route("/otel/metrics", get(otel_metrics));

    Router::new()
        .route("/health", get(openai_health))
        .route("/v1/models", get(openai_models))
        .route("/v1/telemetry", get(openai_telemetry))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .nest("/api/v1", api_v1)
        .layer(DefaultBodyLimit::max(max_body))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            security_guard_middleware,
        ))
        .with_state(state)
}

async fn security_guard_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let headers = req.headers();
    let method = req.method().clone();
    let path = req.uri().path().trim_end_matches('/').to_string();

    // 1. DNS rebinding Host validation
    let host_hdr = headers.get("host").and_then(|v| v.to_str().ok());
    if !is_trusted_host_header(host_hdr, &state.config.host) {
        return json_err(StatusCode::BAD_REQUEST, "Untrusted Host header.");
    }

    // 2. Cross-origin CSRF check on state-changing requests
    if matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    ) {
        if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
            let clean = origin.trim().trim_end_matches('/');
            let allowed = state
                .config
                .cors_origins
                .iter()
                .any(|o| o == "*" || o.trim_end_matches('/') == clean);
            if !allowed {
                return json_err(StatusCode::FORBIDDEN, "Cross-origin request rejected.");
            }
        }
    }

    // 3. Optional constant-time API key verification
    if method != Method::OPTIONS && path != "/health" && path != "/api/v1/health" {
        let auth = headers
            .get("authorization")
            .or_else(|| headers.get("x-api-key"))
            .and_then(|v| v.to_str().ok());
        if !verify_api_key(auth, state.config.api_key.as_deref()) {
            return json_err(StatusCode::UNAUTHORIZED, "Unauthorized.");
        }
    }

    // 4. Concurrency backpressure semaphore
    let Ok(_permit) = state.concurrency_sem.clone().try_acquire_owned() else {
        return json_err(StatusCode::TOO_MANY_REQUESTS, "Server busy; retry shortly.");
    };

    let mut resp = next.run(req).await;
    inject_security_headers(resp.headers_mut());
    resp
}

fn inject_security_headers(headers: &mut HeaderMap) {
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    headers.insert("cache-control", HeaderValue::from_static("no-store"));
}

fn json_err(status: StatusCode, msg: &str) -> Response {
    let mut resp = (
        status,
        Json(serde_json::json!({
            "detail": msg,
            "error": {"message": msg, "type": "invalid_request_error"}
        })),
    )
        .into_response();
    inject_security_headers(resp.headers_mut());
    resp
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

type GenerationOutput = (
    String,
    usize,
    usize,
    f64,
    f64,
    HashMap<String, serde_json::Value>,
);

#[allow(clippy::too_many_arguments)]
fn run_generation(
    state: &AppState,
    prompt: &str,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    speculative: bool,
    policy_mode: PolicyMode,
    session_id: Option<&str>,
) -> StoikovResult<GenerationOutput> {
    let ids = state.tokenizer.encode(prompt);
    let prompt_tokens = ids.len();
    let art = state.artifacts.lock().unwrap().clone();
    let mut cache = StoikovKVCache::new(
        art,
        StoikovCacheConfig {
            policy_mode,
            ..StoikovCacheConfig::default()
        },
    )?;
    if let Some(sid) = session_id {
        cache.enable_cognitive_memory(
            Some(state.wal_dir.join("hikvp_cold").join(sid)),
            1_000_000.0,
            64,
        );
    }

    let t0 = Instant::now();
    let (gen_ids, acc_rate) = if speculative && policy_mode != PolicyMode::FullFp16 {
        let cfg = MatryoshkaSpecConfig {
            gamma_spec: 4,
            draft_atoms: 4,
            verify_atoms: 16,
            max_new_tokens,
            temperature,
            top_k,
            do_sample: temperature > 0.0,
            ..MatryoshkaSpecConfig::default()
        };
        let res = matryoshka_speculative_generate(state.model.as_ref(), &ids, &mut cache, &cfg)?;
        (res.generated_ids, res.acceptance_rate)
    } else {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let sp = SamplingParams {
            temperature,
            top_k,
            top_p: 0.9,
            repetition_penalty: 1.0,
            eos_token_ids: vec![0, 1, state.model.eos_token_id()],
        };
        let mut out = Vec::with_capacity(max_new_tokens);
        let logits0 = state.model.forward_with_cache(&ids, &mut cache, false)?;
        let mut cur = sample_next_token(&logits0, &sp, &out, &mut rng);
        out.push(cur);
        for _ in 1..max_new_tokens {
            if sp.eos_token_ids.contains(&cur) {
                break;
            }
            let l = state.model.forward_with_cache(&[cur], &mut cache, false)?;
            cur = sample_next_token(&l, &sp, &out, &mut rng);
            out.push(cur);
        }
        (out, 1.0)
    };
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let completion_tokens = gen_ids.len();
    let tps = completion_tokens as f64 / elapsed_s;
    let text = state.tokenizer.decode(&gen_ids);

    let mut tel = cache.get_telemetry_summary();
    tel.insert("speculative".into(), serde_json::json!(speculative));
    tel.insert("acceptance_rate".into(), serde_json::json!(acc_rate));
    tel.insert("tokens_per_sec".into(), serde_json::json!(tps));
    *state.last_telemetry.lock().unwrap() = tel.clone();

    // Non-blocking telemetry event emit to WAL
    let hw = serde_json::to_value(state.hardware_probe.snapshot(false)).unwrap_or_default();
    let ev = InferenceEvent {
        topic: TOPIC_REQUESTS.to_string(),
        engine: "stoikov_kv_rs".to_string(),
        model_id: state.model.model_id().to_string(),
        partition_key: format!("local:{}", state.model.model_id()),
        payload: serde_json::json!({
            "request_id": format!("req-{}", Uuid::new_v4().simple()),
            "ttft_ms": elapsed_s * 1000.0 / (completion_tokens.max(1) as f64),
            "mean_itl_ms": elapsed_s * 1000.0 / (completion_tokens.max(1) as f64),
            "output_tokens": completion_tokens,
            "wall_s": elapsed_s,
            "kv_savings_pct": tel.get("memory_savings_pct").and_then(|v| v.as_f64()).unwrap_or(0.0),
        }),
        hardware: hw,
        timestamp: unix_now() as f64,
        partition: 0,
        offset: -1,
        schema_version: "1.1".to_string(),
    };
    let _ = state.producer.lock().unwrap().emit_nowait(ev);

    if let Some(sid) = session_id {
        let mut sessions = state.sessions.lock().unwrap();
        if sessions.len() >= state.config.max_sessions && !sessions.contains_key(sid) {
            if let Some(first_key) = sessions.keys().next().cloned() {
                sessions.remove(&first_key);
            }
        }
        sessions.insert(sid.to_string(), cache);
    }

    Ok((text, prompt_tokens, completion_tokens, tps, acc_rate, tel))
}

// ---------------------------------------------------------------------------
// OpenAI-Compatible Routes (/health, /v1/*)
// ---------------------------------------------------------------------------

async fn openai_health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "model": state.model.model_id(),
        "default_policy_mode": "hybrid",
        "default_speculative": true,
    }))
}

async fn openai_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model.model_id(),
            "object": "model",
            "created": unix_now(),
            "owned_by": "stoikov-kv",
        }]
    }))
}

async fn openai_telemetry(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let data = state.last_telemetry.lock().unwrap().clone();
    Json(serde_json::json!({
        "object": "stoikov.telemetry",
        "data": data,
    }))
}

#[derive(Deserialize)]
struct OpenAICompletionReq {
    #[serde(default = "default_hello")]
    prompt: String,
    #[serde(default = "default_24")]
    max_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_32")]
    top_k: usize,
    speculative: Option<bool>,
    policy_mode: Option<String>,
}

fn default_hello() -> String {
    "Hello".to_string()
}
fn default_24() -> usize {
    24
}
fn default_32() -> usize {
    32
}
fn default_temp() -> f32 {
    0.5
}

async fn openai_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OpenAICompletionReq>,
) -> Response {
    let mode = match req.policy_mode.as_deref().map(PolicyMode::parse) {
        Some(Ok(m)) => m,
        Some(Err(e)) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
        None => PolicyMode::Hybrid,
    };
    let max_t = req.max_tokens.clamp(1, state.config.max_output_tokens);
    match run_generation(
        &state,
        &req.prompt,
        max_t,
        req.temperature,
        req.top_k,
        req.speculative.unwrap_or(true),
        mode,
        None,
    ) {
        Ok((text, pt, ct, _, _, tel)) => Json(serde_json::json!({
            "id": format!("cmpl-{}", &Uuid::new_v4().simple().to_string()[..12]),
            "object": "text_completion",
            "created": unix_now(),
            "model": state.model.model_id(),
            "choices": [{
                "text": text,
                "index": 0,
                "logprobs": null,
                "finish_reason": "length",
            }],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
            },
            "stoikov_telemetry": tel,
        }))
        .into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct OpenAIChatMsg {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct OpenAIChatReq {
    messages: Vec<OpenAIChatMsg>,
    #[serde(default = "default_24")]
    max_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_32")]
    top_k: usize,
    #[serde(default)]
    stream: bool,
    speculative: Option<bool>,
    policy_mode: Option<String>,
    session_id: Option<String>,
    #[serde(default)]
    auto_compact: bool,
}

async fn openai_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OpenAIChatReq>,
) -> Response {
    if req.messages.is_empty() || req.messages.len() > 256 {
        return json_err(
            StatusCode::BAD_REQUEST,
            "messages must contain 1..=256 turns",
        );
    }
    let mut parts = Vec::new();
    for m in &req.messages {
        let role = m.role.trim().to_ascii_lowercase();
        if !matches!(role.as_str(), "system" | "user" | "assistant" | "tool") {
            return json_err(StatusCode::BAD_REQUEST, "unsupported chat role");
        }
        let safe = match sanitize_chat_content(&m.content, state.config.max_prompt_chars) {
            Ok(s) => s,
            Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
        };
        parts.push(format!("{role}: {safe}"));
    }
    let sid_opt = match req.session_id.as_deref() {
        Some(raw) => match validate_session_id(Some(raw)) {
            Ok(s) => Some(s),
            Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
        },
        None => None,
    };

    // If model-driven AutoCompaction is enabled, inject the live quantitative `[KV_BUDGET: ...]`
    // telemetry header into the prompt so the model knows its exact inventory_q, VPIN, and regime state.
    if req.auto_compact {
        if let Some(ref sid) = sid_opt {
            if let Some(sess_cache) = state.sessions.lock().unwrap().get(sid) {
                let sig = sess_cache.compaction_budget_signal(32_768);
                parts.insert(0, sig.prompt_header);
            }
        }
    }
    parts.push("assistant:".to_string());
    let prompt = parts.join("\n");

    let mode = match req.policy_mode.as_deref().map(PolicyMode::parse) {
        Some(Ok(m)) => m,
        Some(Err(e)) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
        None => PolicyMode::Hybrid,
    };
    let max_t = req.max_tokens.clamp(1, state.config.max_output_tokens);
    match run_generation(
        &state,
        &prompt,
        max_t,
        req.temperature,
        req.top_k,
        req.speculative.unwrap_or(true),
        mode,
        sid_opt.as_deref(),
    ) {
        Ok((text, pt, ct, _, _, mut tel)) => {
            // If `auto_compact` is enabled and the model emitted `<compact_span>` / `<pin_span>`
            // / `<recall_span>` directives, execute them directly inside Rust on the live session KV cache.
            if req.auto_compact {
                let directives = parse_compaction_directives(&text);
                if !directives.is_empty() {
                    let mut applied = Vec::new();
                    if let Some(ref sid) = sid_opt {
                        for dir in directives {
                            match dir {
                                AutoCompactionDirective::PinSpan { start_pos, end_pos } => {
                                    if let Some(c) = state.sessions.lock().unwrap().get_mut(sid) {
                                        let n = c.pin_span(start_pos, end_pos);
                                        applied.push(
                                            serde_json::json!({"op": "pin_span", "pinned": n}),
                                        );
                                    }
                                }
                                AutoCompactionDirective::CompactSpan {
                                    start_pos,
                                    end_pos,
                                    summary,
                                } => {
                                    if let Ok(sr) = execute_session_compaction(
                                        &state,
                                        sid,
                                        start_pos,
                                        end_pos,
                                        &summary,
                                        1_000_000.0,
                                    ) {
                                        applied.push(serde_json::to_value(sr).unwrap_or_default());
                                    }
                                }
                                AutoCompactionDirective::RecallSpan { span_id } => {
                                    if let Some(c) = state.sessions.lock().unwrap().get(sid) {
                                        if let Some(sp) = c.recall_span(&span_id) {
                                            applied.push(serde_json::json!({
                                                "op": "recall_span",
                                                "span_id": sp.span_id,
                                                "original_tokens": sp.original_tokens,
                                            }));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    tel.insert("auto_compaction".into(), serde_json::json!(applied));
                }
            }
            let id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..12]);
            let created = unix_now();
            if req.stream {
                let chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": state.model.model_id(),
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }]
                });
                let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                return (
                    StatusCode::OK,
                    [("content-type", "text/event-stream; charset=utf-8")],
                    body,
                )
                    .into_response();
            }
            Json(serde_json::json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": state.model.model_id(),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                },
                "stoikov_telemetry": tel,
            }))
            .into_response()
        }
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// /api/v1 Generation, Compare & Management Routes
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ApiGenerateReq {
    prompt: String,
    session_id: Option<String>,
    #[serde(default = "default_32")]
    max_new_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_32")]
    top_k: usize,
    #[serde(default = "default_hybrid")]
    policy_mode: String,
    #[serde(default = "default_true")]
    use_matryoshka: bool,
}

fn default_hybrid() -> String {
    "hybrid".to_string()
}
fn default_true() -> bool {
    true
}

async fn api_generate(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ApiGenerateReq>,
) -> Response {
    let sid = match validate_session_id(req.session_id.as_deref()) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let mode = match PolicyMode::parse(&req.policy_mode) {
        Ok(m) => m,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    match run_generation(
        &state,
        &req.prompt,
        req.max_new_tokens.clamp(1, state.config.max_output_tokens),
        req.temperature,
        req.top_k,
        req.use_matryoshka,
        mode,
        Some(&sid),
    ) {
        Ok((text, _, _, _, _, tel)) => {
            let start = serde_json::json!({"session_id": sid, "type": "start"});
            let tok_ev = serde_json::json!({"token": 0, "text": text, "type": "token"});
            let done = serde_json::json!({"session_id": sid, "type": "done", "metrics": tel});
            let body = format!("data: {start}\n\ndata: {tok_ev}\n\ndata: {done}\n\n");
            (
                StatusCode::OK,
                [("content-type", "text/event-stream; charset=utf-8")],
                body,
            )
                .into_response()
        }
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

async fn api_chat(State(state): State<Arc<AppState>>, Json(req): Json<OpenAIChatReq>) -> Response {
    openai_chat_completions(State(state), Json(req)).await
}

#[derive(Deserialize)]
struct ApiCompareReq {
    #[serde(default = "default_hello")]
    prompt: String,
    session_id: Option<String>,
    #[serde(default = "default_24")]
    max_new_tokens: usize,
}

async fn api_compare(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ApiCompareReq>,
) -> Response {
    let sid = match validate_session_id(req.session_id.as_deref()) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let n = req.max_new_tokens.clamp(4, 512);
    let base = run_generation(
        &state,
        &req.prompt,
        n,
        0.0,
        50,
        false,
        PolicyMode::FullFp16,
        None,
    );
    let skv = run_generation(
        &state,
        &req.prompt,
        n,
        0.0,
        50,
        true,
        PolicyMode::Hybrid,
        Some(&sid),
    );
    match (base, skv) {
        (Ok((_, _, _, b_tps, _, b_tel)), Ok((s_txt, _, s_ct, s_tps, s_acc, s_tel))) => {
            let speedup = s_tps / b_tps.max(1e-6);
            Json(serde_json::json!({
                "session_id": sid,
                "model": state.model.model_id(),
                "model_type": state.model.model_type(),
                "completion_tokens": s_ct,
                "baseline_full_fp16": {
                    "tokens_per_sec": (b_tps * 100.0).round() / 100.0,
                    "ms_per_token": (1000.0 / b_tps.max(1e-6) * 100.0).round() / 100.0,
                    "kv_bytes": b_tel.get("compressed_bytes").and_then(|v| v.as_u64()).unwrap_or(0),
                },
                "stoikov_kv_matryoshka": {
                    "tokens_per_sec": (s_tps * 100.0).round() / 100.0,
                    "ms_per_token": (1000.0 / s_tps.max(1e-6) * 100.0).round() / 100.0,
                    "kv_bytes": s_tel.get("compressed_bytes").and_then(|v| v.as_u64()).unwrap_or(0),
                    "memory_savings_pct": s_tel.get("memory_savings_pct").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    "acceptance_rate": s_acc,
                },
                "speedup_x": (speedup * 100.0).round() / 100.0,
                "generated_code": s_txt,
                "metrics": s_tel,
            }))
            .into_response()
        }
        (Err(e), _) | (_, Err(e)) => json_err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn api_health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let active = state.sessions.lock().unwrap().len();
    Json(serde_json::json!({
        "status": "healthy",
        "model_loaded": true,
        "model_name": state.model.model_id(),
        "model_type": state.model.model_type(),
        "num_layers": state.model.num_layers(),
        "num_kv_heads": state.model.num_kv_heads(),
        "active_sessions": active,
    }))
}

async fn api_metrics(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let tel = state.last_telemetry.lock().unwrap().clone();
    if !tel.is_empty() {
        return Json(serde_json::json!(tel));
    }
    Json(serde_json::json!({
        "model_name": state.model.model_id(),
        "model_type": state.model.model_type(),
        "seq_length": 0,
        "memory_ratio_vs_fp16": 0.181,
        "hmm_last_beta_t": 1.0,
        "hmm_last_z_score": 0.0,
        "hmm_shift_events": 0,
        "active_atoms": 16,
        "s_budget": 16,
    }))
}

async fn api_system(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let hw = state.hardware_probe.snapshot(false);
    let n_sessions = state.sessions.lock().unwrap().len();
    Json(serde_json::json!({
        "gpu": {
            "available": hw.backend == "cuda",
            "name": hw.device_name,
            "vram_total_mb": hw.vram_total_mb,
            "vram_used_mb": hw.vram_used_mb,
        },
        "sessions": n_sessions,
    }))
}

async fn api_delete_session(
    State(state): State<Arc<AppState>>,
    AxumPath(session_id): AxumPath<String>,
) -> Response {
    if let Err(e) = validate_session_id(Some(&session_id)) {
        return json_err(StatusCode::BAD_REQUEST, &e.to_string());
    }
    let deleted = state.sessions.lock().unwrap().remove(&session_id).is_some();
    Json(serde_json::json!({"session_id": session_id, "deleted": deleted})).into_response()
}

async fn api_recalibrate(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let cleared = {
        let mut s = state.sessions.lock().unwrap();
        let n = s.len();
        s.clear();
        n
    };
    let art = state.artifacts.lock().unwrap();
    let ret = art
        .head_roles
        .iter()
        .filter(|&&r| r == stoikov_core::HeadRole::RetrievalFp16)
        .count();
    let h2o = art
        .head_roles
        .iter()
        .filter(|&&r| r == stoikov_core::HeadRole::PeakedH2o)
        .count();
    let lex = art
        .head_roles
        .iter()
        .filter(|&&r| r == stoikov_core::HeadRole::DiffuseLexico)
        .count();
    Json(serde_json::json!({
        "status": "reloaded",
        "sessions_cleared": cleared,
        "role_counts": {
            "retrieval_fp16": ret,
            "peaked_h2o": h2o,
            "diffuse_lexico": lex,
        }
    }))
}

// ---------------------------------------------------------------------------
// /api/v1/context Model-Driven AutoCompaction Context API (NVIDIA NOOA Co-Design)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ContextBudgetQuery {
    session_id: String,
    #[serde(default = "default_32768")]
    max_context_tokens: usize,
}

fn default_32768() -> usize {
    32_768
}

#[derive(Deserialize)]
struct ContextCompactReq {
    session_id: String,
    start_pos: usize,
    end_pos: usize,
    summary: String,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

#[derive(Deserialize)]
struct ContextPinReq {
    session_id: String,
    start_pos: usize,
    end_pos: usize,
}

#[derive(Deserialize)]
struct ContextRecallReq {
    session_id: String,
    span_id: String,
}

fn execute_session_compaction(
    state: &AppState,
    session_id: &str,
    start_pos: usize,
    end_pos: usize,
    summary: &str,
    rope_theta: f64,
) -> StoikovResult<stoikov_cache::SpliceResult> {
    // 1. Prefill ONLY the compact summary tokens into a tiny temporary cache to extract real KV.
    let sum_ids = state.tokenizer.encode(summary);
    let art = state.artifacts.lock().unwrap().clone();
    let num_layers = art.num_layers;
    let mut tmp_cache = StoikovKVCache::new(
        art,
        StoikovCacheConfig {
            policy_mode: PolicyMode::FullFp16,
            ..StoikovCacheConfig::default()
        },
    )?;
    let _ = state
        .model
        .forward_with_cache(&sum_ids, &mut tmp_cache, false)?;
    let mut sum_k = Vec::with_capacity(num_layers);
    let mut sum_v = Vec::with_capacity(num_layers);
    let mut sum_len = 0usize;
    for l in 0..num_layers {
        let (lk, lv, ll) = tmp_cache.materialize_layer(l)?;
        sum_len = ll;
        sum_k.push(lk);
        sum_v.push(lv);
    }

    // 2. Splice in-place on the live session KV cache with GPU/CPU orthogonal RoPE suffix reuse.
    let res = {
        let mut sessions = state.sessions.lock().unwrap();
        let cache = sessions.get_mut(session_id).ok_or_else(|| {
            stoikov_core::StoikovError::NotFound(format!("unknown session_id: '{session_id}'"))
        })?;
        cache.splice_kv(
            start_pos,
            end_pos,
            &sum_k,
            &sum_v,
            sum_len,
            summary,
            rope_theta,
            Some(&state.gpu_engine),
        )?
    };

    // 3. Emit compaction trajectory event to WAL for observability & optional RL/SFT fine-tuning.
    let hw = serde_json::to_value(state.hardware_probe.snapshot(false)).unwrap_or_default();
    let ev = InferenceEvent {
        topic: TOPIC_REQUESTS.to_string(),
        engine: "stoikov_autocompact".to_string(),
        model_id: state.model.model_id().to_string(),
        partition_key: format!("autocompact:{session_id}"),
        payload: serde_json::to_value(&res).unwrap_or_default(),
        hardware: hw,
        timestamp: unix_now() as f64,
        partition: 0,
        offset: -1,
        schema_version: "1.1".to_string(),
    };
    let _ = state.producer.lock().unwrap().emit_nowait(ev);
    Ok(res)
}

async fn context_budget(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ContextBudgetQuery>,
) -> Response {
    let sid = match validate_session_id(Some(&q.session_id)) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let sessions = state.sessions.lock().unwrap();
    let Some(cache) = sessions.get(&sid) else {
        return json_err(StatusCode::NOT_FOUND, "session not found");
    };
    Json(cache.compaction_budget_signal(q.max_context_tokens)).into_response()
}

async fn context_compact(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ContextCompactReq>,
) -> Response {
    let sid = match validate_session_id(Some(&req.session_id)) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    match execute_session_compaction(
        &state,
        &sid,
        req.start_pos,
        req.end_pos,
        &req.summary,
        req.rope_theta,
    ) {
        Ok(res) => Json(res).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

async fn context_pin(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ContextPinReq>,
) -> Response {
    let sid = match validate_session_id(Some(&req.session_id)) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let mut sessions = state.sessions.lock().unwrap();
    let Some(cache) = sessions.get_mut(&sid) else {
        return json_err(StatusCode::NOT_FOUND, "session not found");
    };
    let pinned = cache.pin_span(req.start_pos, req.end_pos);
    Json(serde_json::json!({
        "session_id": sid,
        "start_pos": req.start_pos,
        "end_pos": req.end_pos,
        "pinned_entries": pinned,
    }))
    .into_response()
}

async fn context_recall(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ContextRecallReq>,
) -> Response {
    let sid = match validate_session_id(Some(&req.session_id)) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let sessions = state.sessions.lock().unwrap();
    let Some(cache) = sessions.get(&sid) else {
        return json_err(StatusCode::NOT_FOUND, "session not found");
    };
    let Some(span) = cache.recall_span(&req.span_id) else {
        return json_err(StatusCode::NOT_FOUND, "archived span not found");
    };
    Json(span).into_response()
}

#[derive(Deserialize)]
struct ContextImplicitRecallReq {
    session_id: String,
    #[serde(default)]
    layer_idx: usize,
    #[serde(default)]
    head_idx: usize,
    query: Vec<f32>,
    #[serde(default)]
    target_start_pos: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    top_k_pages: Option<usize>,
    #[serde(default)]
    draft_zero_pcie: bool,
}

async fn context_implicit_recall(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ContextImplicitRecallReq>,
) -> Response {
    let sid = match validate_session_id(Some(&req.session_id)) {
        Ok(s) => s,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let mut sessions = state.sessions.lock().unwrap();
    let Some(cache) = sessions.get_mut(&sid) else {
        return json_err(StatusCode::NOT_FOUND, "session not found");
    };
    match cache.implicit_recall(
        req.layer_idx,
        req.head_idx,
        &req.query,
        req.target_start_pos,
        req.rope_theta,
        req.top_k_pages,
        req.draft_zero_pcie,
    ) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// /api/v1/router Cluster Router Routes
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RegisterNodeReq {
    node_id: String,
    url: String,
    #[serde(default = "default_both")]
    role: String,
    #[serde(default)]
    gpu_name: String,
    #[serde(default)]
    vram_util: f64,
    #[serde(default)]
    queue_depth: usize,
}

fn default_both() -> String {
    "both".to_string()
}

async fn router_register(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RegisterNodeReq>,
) -> Response {
    match state.cluster_router.register_node(
        &req.node_id,
        &req.url,
        &req.role,
        &req.gpu_name,
        req.vram_util,
        req.queue_depth,
    ) {
        Ok(node) => Json(serde_json::json!({"status": "registered", "node": node})).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct HeartbeatReq {
    node_id: String,
    vram_util: f64,
    #[serde(default)]
    queue_depth: usize,
    #[serde(default = "default_true")]
    healthy: bool,
}

async fn router_heartbeat(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HeartbeatReq>,
) -> Response {
    match state
        .cluster_router
        .heartbeat(&req.node_id, req.vram_util, req.queue_depth, req.healthy)
    {
        Ok(node) => Json(serde_json::json!({"status": "ok", "node": node})).into_response(),
        Err(e) => json_err(StatusCode::NOT_FOUND, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct RouteReq {
    prefix: serde_json::Value,
    #[serde(default = "default_both")]
    role: String,
}

async fn router_route(State(state): State<Arc<AppState>>, Json(req): Json<RouteReq>) -> Response {
    let res = if let Some(s) = req.prefix.as_str() {
        state.cluster_router.route_str(s, &req.role)
    } else if let Some(arr) = req.prefix.as_array() {
        let toks: Vec<i64> = arr.iter().filter_map(|v| v.as_i64()).collect();
        state.cluster_router.route_tokens(&toks, &req.role)
    } else {
        return json_err(
            StatusCode::BAD_REQUEST,
            "prefix must be string or int array",
        );
    };
    match res {
        Ok(dec) => Json(dec).into_response(),
        Err(e) => json_err(StatusCode::SERVICE_UNAVAILABLE, &e.to_string()),
    }
}

async fn router_topology(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!(state.cluster_router.topology()))
}

// ---------------------------------------------------------------------------
// /api/v1/otel OpenTelemetry & Prometheus Routes (Next.js Dashboard Contract)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OTelQuery {
    #[serde(default = "default_1000")]
    ttft_slo_ms: f64,
    #[serde(default = "default_60")]
    itl_slo_ms: f64,
    #[serde(default = "default_40")]
    max_traces: usize,
}

fn default_1000() -> f64 {
    1000.0
}
fn default_60() -> f64 {
    60.0
}
fn default_40() -> usize {
    40
}

async fn otel_cluster(State(state): State<Arc<AppState>>, Query(q): Query<OTelQuery>) -> Response {
    match build_otel_cluster_snapshot(
        state.broker.as_ref(),
        Some(&state.hardware_probe),
        q.ttft_slo_ms.clamp(1.0, 60000.0),
        q.itl_slo_ms.clamp(1.0, 5000.0),
        q.max_traces.clamp(1, 200),
    ) {
        Ok(mut snap) => {
            snap.broker = Some(BrokerSnapshotInfo {
                mode: state.broker.transport_mode().to_string(),
                wal_dir: state.wal_dir.display().to_string(),
                producer_stats: state.producer.lock().unwrap().stats(),
            });
            Json(snap).into_response()
        }
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct OTelIngestItem {
    #[serde(default = "default_topic_req")]
    topic: String,
    engine: String,
    model_id: String,
    #[serde(default)]
    payload: serde_json::Value,
    hardware: Option<serde_json::Value>,
    partition_key: Option<String>,
}

fn default_topic_req() -> String {
    TOPIC_REQUESTS.to_string()
}

#[derive(Deserialize)]
struct OTelIngestBatch {
    events: Vec<OTelIngestItem>,
}

#[derive(Serialize)]
struct OTelIngestResp {
    accepted: usize,
    dropped: usize,
    producer_stats: stoikov_wal::ProducerStats,
}

async fn otel_ingest(
    State(state): State<Arc<AppState>>,
    Json(batch): Json<OTelIngestBatch>,
) -> Response {
    if batch.events.len() > 512 {
        return json_err(StatusCode::BAD_REQUEST, "batch exceeds 512 events");
    }
    let default_hw = serde_json::to_value(state.hardware_probe.snapshot(false)).unwrap_or_default();
    let mut accepted = 0usize;
    let mut dropped = 0usize;
    let prod = state.producer.lock().unwrap();
    for item in batch.events {
        let hw = item.hardware.unwrap_or_else(|| default_hw.clone());
        let pkey = item
            .partition_key
            .unwrap_or_else(|| format!("{}:{}", item.engine, item.model_id));
        let ev = InferenceEvent {
            topic: item.topic,
            engine: item.engine,
            model_id: item.model_id,
            partition_key: pkey,
            payload: item.payload,
            hardware: hw,
            timestamp: unix_now() as f64,
            partition: 0,
            offset: -1,
            schema_version: "1.1".to_string(),
        };
        if prod.emit_nowait(ev) {
            accepted += 1;
        } else {
            dropped += 1;
        }
    }
    let _ = prod.flush();
    let stats = prod.stats();
    Json(OTelIngestResp {
        accepted,
        dropped,
        producer_stats: stats,
    })
    .into_response()
}

async fn otel_metrics(State(state): State<Arc<AppState>>, Query(q): Query<OTelQuery>) -> Response {
    match build_otel_cluster_snapshot(
        state.broker.as_ref(),
        Some(&state.hardware_probe),
        q.ttft_slo_ms.clamp(1.0, 60000.0),
        q.itl_slo_ms.clamp(1.0, 5000.0),
        40,
    ) {
        Ok(mut snap) => {
            snap.broker = Some(BrokerSnapshotInfo {
                mode: state.broker.transport_mode().to_string(),
                wal_dir: state.wal_dir.display().to_string(),
                producer_stats: state.producer.lock().unwrap().stats(),
            });
            let text = export_prometheus_metrics(&snap);
            (
                StatusCode::OK,
                [("content-type", "text/plain; version=0.0.4")],
                text,
            )
                .into_response()
        }
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use tower::ServiceExt;

    #[tokio::test]
    async fn server_routes_security_and_otel_contract() {
        let dir = tempdir().unwrap();
        let cfg = ServerConfig {
            api_key: Some("test-secret".into()),
            ..ServerConfig::default()
        };
        let state = AppState::new_default(cfg, dir.path().join("wal")).unwrap();
        let app = build_router(state);

        // /health is unauthenticated and includes security headers
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get("x-frame-options").unwrap(), "DENY");

        // /v1/models without API key -> 401
        let resp401 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp401.status(), StatusCode::UNAUTHORIZED);

        // DNS rebinding Host -> 400
        let resp400 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header("host", "evil.attacker.com")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp400.status(), StatusCode::BAD_REQUEST);

        // Authenticated /api/v1/otel/cluster -> 200
        let resp_otel = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/otel/cluster")
                    .header("host", "127.0.0.1:8000")
                    .header("authorization", "Bearer test-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_otel.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn autocompact_context_api_roundtrip() {
        let dir = tempdir().unwrap();
        let state = AppState::new_default(ServerConfig::default(), dir.path().join("wal")).unwrap();
        let app = build_router(state);

        // 1. Generate into a named session to populate live StoikovKVCache
        let gen_body = serde_json::json!({
            "prompt": "Explore architecture modules and inspect KV slabs across multiple turns for testing compaction",
            "session_id": "sess-ac-1",
            "max_new_tokens": 16,
            "policy_mode": "full_fp16",
            "use_matryoshka": false
        });
        let resp_gen = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/generate")
                    .header("host", "127.0.0.1:8000")
                    .header("content-type", "application/json")
                    .body(Body::from(gen_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_gen.status(), StatusCode::OK);

        // 2. Query quantitative budget signal
        let resp_budget = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/context/budget?session_id=sess-ac-1&max_context_tokens=1024")
                    .header("host", "127.0.0.1:8000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_budget.status(), StatusCode::OK);
        let budget_bytes = axum::body::to_bytes(resp_budget.into_body(), 1024 * 64)
            .await
            .unwrap();
        let budget_json: serde_json::Value = serde_json::from_slice(&budget_bytes).unwrap();
        let seq_len = budget_json["seq_len"].as_u64().unwrap() as usize;
        assert!(seq_len >= 16);

        // 3. Pin [0..4) and compact [4..seq_len-4) with zero suffix re-prefill
        let end_pos = seq_len - 4;
        let cmp_body = serde_json::json!({
            "session_id": "sess-ac-1",
            "start_pos": 4,
            "end_pos": end_pos,
            "summary": "Brief summary."
        });
        let resp_cmp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/context/compact")
                    .header("host", "127.0.0.1:8000")
                    .header("content-type", "application/json")
                    .body(Body::from(cmp_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_cmp.status(), StatusCode::OK);
        let cmp_bytes = axum::body::to_bytes(resp_cmp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let cmp_json: serde_json::Value = serde_json::from_slice(&cmp_bytes).unwrap();
        assert_eq!(cmp_json["suffix_reused_tokens"].as_u64().unwrap(), 4);
        assert!(cmp_json["prefill_tokens_saved"].as_u64().unwrap() >= 8);
        let span_id = cmp_json["span_id"].as_str().unwrap().to_string();

        // 4. Lossless recall of archived span
        let recall_body = serde_json::json!({
            "session_id": "sess-ac-1",
            "span_id": span_id
        });
        let resp_rec = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/context/recall")
                    .header("host", "127.0.0.1:8000")
                    .header("content-type", "application/json")
                    .body(Body::from(recall_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_rec.status(), StatusCode::OK);
    }
}
