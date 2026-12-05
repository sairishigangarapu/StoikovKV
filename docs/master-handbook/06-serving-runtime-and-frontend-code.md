# 06 — Serving, 24/7 Inference Service, Shared Contracts & Frontend: AST-Verified Code Reference

> **Navigation:** [Master Index](./README.md) | **Prev:** [05 — Models, Memory & Security Code](./05-models-memory-and-security-code.md) | **Next:** [07 — Benchmarks, ADRs & Universal/Kafka Roadmap](./07-benchmarks-adrs-and-universal-roadmap.md)
> **Scope:** Complete AST-verified symbol tables and verbatim key code snippets for `src/stoikov_kv/server.py`, `src/stoikov_kv/cli.py`, `server/`, `stoikov-inference/stoikov_inference_service/`, inference-only `shared/stoikov_shared/` (explicitly excluding dormant trading config classes `TradingMode`, `PaperSettings`, `RiskSettings`, `MarketDataSettings`, `AutopilotSettings`), and `frontend/src/`.

---


## `src/stoikov_kv/server.py` (587 lines)
> OpenAI-Compatible Local Inference Server for StoikovKV (`stoikov_kv/server.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_format_chat_messages` | def | L44–L86 | `(messages: Any, tokenizer: Any, max_chars: int = MAX_PROMPT_CHARS) -> str` | Validates and formats OpenAI-style `messages` into a single prompt string. |
| **`class StoikovInferenceEngine`** | class | L89–L448 | `(object)` | Stateful local inference engine wrapping a CausalLM, tokenizer, and calibrated |
| `StoikovInferenceEngine.__init__` | method | L95–L140 | `(self, model: nn.Module, tokenizer: Any, artifacts: Dict[str, Any], model_id: str ...` | — |
| `StoikovInferenceEngine.from_pretrained` | method | L143–L185 | `(cls, model_name: str = 'Qwen/Qwen2.5-1.5B-Instruct', artifacts_path: str = 'artif...` | — |
| `StoikovInferenceEngine.generate_text` | method | L188–L297 | `(self, prompt: str, max_new_tokens: int = 32, temperature: float = 0.6, top_k: int...` | — |
| `StoikovInferenceEngine._check_auth` | method | L299–L305 | `(self, headers: Optional[Mapping[str, str]]) -> bool` | — |
| `StoikovInferenceEngine.handle_request` | method | L307–L448 | `(self, method: str, path: str, body: Optional[Dict[str, Any]] = None, headers: Opt...` | Handles an HTTP request in-memory and returns `(status_code, json_payload)`. |
| `create_http_server` | def | L451–L587 | `(engine: StoikovInferenceEngine, host: str = '127.0.0.1', port: int = 8000, max_bo...` | Creates a hardened `ThreadingHTTPServer` bound to `(host, port)` serving `engine`. |

### Verbatim Key Code Snippets

#### `StoikovInferenceEngine.generate_text` (`src/stoikov_kv/server.py`, L188–L297)
```python
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.6,
        top_k: int = 32,
        speculative: Optional[bool] = None,
        policy_mode: Optional[str] = None,
        use_speculative_encode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string.")
        if len(prompt) > self.max_prompt_chars:
            raise ValueError(f"prompt exceeds maximum length ({self.max_prompt_chars} chars).")
        clean_prompt = prompt.replace("\x00", "")

        max_new_tokens = require_bounded_int(
            max_new_tokens, "max_new_tokens", 1, self.max_new_tokens_limit
        )
        temperature = require_finite_float(temperature, "temperature", 0.0, 5.0)
        top_k = require_bounded_int(top_k, "top_k", 0, 250_000)

        if speculative is not None and not isinstance(speculative, bool):
            raise ValueError("speculative must be a boolean when provided.")
        use_spec = self.default_speculative if speculative is None else speculative
        use_spec_enc = (
            self.use_speculative_encode if use_speculative_encode is None else bool(use_speculative_encode)
        )

        mode = self.default_policy_mode if policy_mode is None else str(policy_mode)
        if mode not in _ALLOWED_POLICIES:
            raise ValueError(f"Invalid policy_mode {mode!r}; allowed: {sorted(_ALLOWED_POLICIES)}.")

        with self._gpu_lock:
            cache = StoikovKVCache(
                model=self.model,
                artifacts=self.artifacts,
                n_b=self.n_b,
                keep_ratio=self.keep_ratio,
                s_budget=self.s_budget,
                policy_mode=mode,
                use_speculative_encode=use_spec_enc,
                speculative_residual_threshold=self.speculative_residual_threshold,
            )

            device = next(self.model.parameters()).device
            enc = self.tokenizer(clean_prompt, return_tensors="pt")
            input_ids = (enc["input_ids"] if isinstance(enc, dict) else enc.input_ids).to(device)
            if input_ids.shape[-1] < 2:
                pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
                pad_fill = 2 - int(input_ids.shape[-1])
                input_ids = torch.cat(
                    [torch.full((1, pad_fill), pad_id, device=device, dtype=input_ids.dtype), input_ids],
                    dim=-1,
                )
    # ... (55 more lines; see L188-L297)
```

#### `StoikovInferenceEngine.handle_request` (`src/stoikov_kv/server.py`, L307–L448)
```python
    def handle_request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Handles an HTTP request in-memory and returns `(status_code, json_payload)`.
        """
        m = method.upper().strip()
        p = path.split("?")[0].rstrip("/") or "/"

        if m == "GET" and p == "/health":
            return 200, {
                "status": "ok",
                "model": self.model_id,
                "default_policy_mode": self.default_policy_mode,
                "default_speculative": self.default_speculative,
            }

        if not self._check_auth(headers):
            return 401, {
                "error": {"message": "Unauthorized: valid Bearer API key required.", "type": "authentication_error"}
            }

        if body is not None and not isinstance(body, dict):
            return 400, {
                "error": {"message": "Request JSON body must be an object.", "type": "invalid_request_error"}
            }

        if m == "GET" and p == "/v1/models":
            return 200, {
                "object": "list",
                "data": [
                    {
                        "id": self.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "stoikov-kv",
                    }
                ],
            }

        if m == "GET" and p == "/v1/telemetry":
            return 200, {"object": "stoikov.telemetry", "data": dict(self.last_telemetry)}

        try:
            if m == "POST" and p == "/v1/completions":
                req = body or {}
                raw_prompt = req.get("prompt", "Hello")
                if not isinstance(raw_prompt, str):
                    raise ValueError("prompt must be a string.")
                max_tokens = require_bounded_int(
                    req.get("max_tokens", 24), "max_tokens", 1, self.max_new_tokens_limit
    # ... (87 more lines; see L307-L448)
```

---

## `src/stoikov_kv/cli.py` (282 lines)
> Command-Line Interface for StoikovKV (`stoikov_kv/cli.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `build_parser` | def | L31–L94 | `() -> argparse.ArgumentParser` | — |
| `main` | def | L97–L278 | `(argv: Optional[List[str]] = None) -> int` | — |

### Verbatim Key Code Snippets

#### `main` (`src/stoikov_kv/cli.py`, L97–L278)
```python
def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "calibrate":
        subspace_rank = require_bounded_int(args.subspace_rank, "subspace_rank", 1, 512)
        dict_atoms = require_bounded_int(args.dict_atoms, "dict_atoms", 1, 32767)
        dict_steps = require_bounded_int(args.dict_steps, "dict_steps", 1, 50000)
        max_seq_len = require_bounded_int(args.max_seq_len, "max_seq_len", 16, 131072)
        validate_safe_path(args.out)

        model, tokenizer = load_model_and_tokenizer(
            model_name=args.model,
            device=args.device,
            use_real_model=args.real_model,
            load_in_4bit=args.load_in_4bit,
            trust_remote_code=args.trust_remote_code,
        )
        artifacts = calibrate_model(
            model=model,
            tokenizer=tokenizer,
            save_path=args.out,
            subspace_rank=subspace_rank,
            dict_atoms=dict_atoms,
            dict_steps=dict_steps,
            max_seq_len=max_seq_len,
        )
        print(
            json.dumps(
                {
                    "saved_to": args.out,
                    "raw_spearman_mean": artifacts["probe_metrics"]["raw_spearman_mean"],
                    "sink_aug_recall_at_20_mean": artifacts["probe_metrics"]["sink_aug_recall_at_20_mean"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "chat":
        max_new_tokens = require_bounded_int(args.max_new_tokens, "max_new_tokens", 1, 4096)
        gamma_spec = require_bounded_int(args.gamma_spec, "gamma_spec", 1, 32)
        validate_safe_path(args.artifacts)
        engine = StoikovInferenceEngine.from_pretrained(
            model_name=args.model,
            artifacts_path=args.artifacts,
            device=args.device,
            use_real_model=args.real_model,
            load_in_4bit=args.load_in_4bit,
            policy_mode=args.policy,
            keep_ratio=0.15,
            gamma_spec=gamma_spec,
            speculative=not args.no_speculative,
            trust_remote_code=args.trust_remote_code,
        )
    # ... (127 more lines; see L97-L278)
```

---

## `server/config.py` (66 lines)
| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class ModelConfig`** | class | L11–L20 | `(BaseSettings)` | — |
| **`class CacheConfig`** | class | L23–L37 | `(BaseSettings)` | — |
| **`class ServerConfig`** | class | L40–L49 | `(BaseSettings)` | — |
| `load_yaml_config` | def | L52–L61 | `(path: Path, cls)` | — |

---

## `server/main.py` (197 lines)
| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class _PayloadTooLargeError`** | class | L17–L18 | `(Exception)` | — |
| **`class SecurityGuardASGIMiddleware`** | class | L21–L144 | `(object)` | Pure ASGI boundary security middleware enforcing: |
| `SecurityGuardASGIMiddleware.__init__` | method | L38–L39 | `(self, app)` | — |
| `SecurityGuardASGIMiddleware._verify_api_key` | method | L42–L54 | `(headers: Dict[bytes, bytes]) -> bool` | — |
| `SecurityGuardASGIMiddleware._send_json_error` | async method | L56–L64 | `(self, send, status: int, detail: str) -> None` | — |
| `SecurityGuardASGIMiddleware.__call__` | async method | L66–L144 | `(self, scope, receive, send)` | — |
| `_lifespan` | async def | L148–L166 | `(application: FastAPI)` | — |

### Verbatim Key Code Snippets

#### `SecurityGuardASGIMiddleware.__call__` (`server/main.py`, L66–L144)
```python
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        hdrs: Dict[bytes, bytes] = {k.lower(): v for k, v in scope.get("headers", ())}
        method: str = scope.get("method", "GET").upper()
        path: str = (scope.get("path") or "/").rstrip("/") or "/"

        # 1. DNS rebinding check
        host_hdr = hdrs.get(b"host", b"").decode("latin-1")
        if not is_trusted_host_header(host_hdr, server_config.host):
            await self._send_json_error(send, 400, "Untrusted Host header.")
            return

        # 2. Cross-origin CSRF check on state-changing requests
        origin_hdr = hdrs.get(b"origin", b"").decode("latin-1").strip()
        if origin_hdr and method in ("POST", "DELETE"):
            allowed = set(server_config.cors_origins)
            if "*" not in allowed and origin_hdr.rstrip("/") not in {o.rstrip("/") for o in allowed}:
                await self._send_json_error(send, 403, "Cross-origin request rejected.")
                return

        # 3. Content-Length header check
        max_bytes = int(server_config.max_request_bytes)
        if b"content-length" in hdrs:
            try:
                cl_val = int(hdrs[b"content-length"].decode("ascii").strip())
            except ValueError:
                await self._send_json_error(send, 400, "Malformed Content-Length header.")
                return
            if cl_val < 0:
                await self._send_json_error(send, 400, "Negative Content-Length header.")
                return
            if cl_val > max_bytes:
                await self._send_json_error(send, 413, f"Request payload exceeds {max_bytes} bytes.")
                return

        # 4. Optional constant-time API key check
        if method != "OPTIONS" and path != "/api/v1/health":
            if not self._verify_api_key(hdrs):
                await self._send_json_error(send, 401, "Unauthorized.")
                return

        # 5. True streaming/chunked receive byte-limit enforcement + security header injection
        seen_bytes = 0
        exceeded_limit = False
        response_started = False

        async def _bounded_receive():
            nonlocal seen_bytes, exceeded_limit
            msg = await receive()
            if msg.get("type") == "http.request":
                seen_bytes += len(msg.get("body", b""))
                if seen_bytes > max_bytes:
    # ... (24 more lines; see L66-L144)
```

---

## `server/routes/generate.py` (673 lines)
| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_sample_next_token` | def | L17–L43 | `(logits, temperature: float, top_k: int, top_p: float)` | Apply standard decoding controls; temperature=0 remains greedy. |
| `_sample_tokens` | def | L46–L82 | `(model, input_ids, cache, max_new_tokens: int, temperature: float, top_k: int, top...` | Streaming decoder compatible with both real checkpoints and the fallback model. |
| **`class GenerateRequest`** | class | L88–L113 | `(BaseModel)` | — |
| `GenerateRequest._check_finite` | method | L104–L107 | `(cls, v: float) -> float` | — |
| `GenerateRequest._check_atoms` | method | L110–L113 | `(self) -> 'GenerateRequest'` | — |
| **`class CompareRequest`** | class | L116–L135 | `(BaseModel)` | — |
| `CompareRequest._check_atoms` | method | L132–L135 | `(self) -> 'CompareRequest'` | — |
| **`class ChatMessage`** | class | L138–L140 | `(BaseModel)` | — |
| **`class ChatRequest`** | class | L143–L156 | `(BaseModel)` | — |
| `ChatRequest._check_finite` | method | L153–L156 | `(cls, v: float) -> float` | — |
| `_encode_nonempty_ids` | def | L159–L168 | `(tokenizer, text: str, device)` | — |
| `generate_stream` | async def | L172–L301 | `(request: GenerateRequest, http_request: Request)` | — |
| `chat_stream` | async def | L305–L367 | `(request: ChatRequest, http_request: Request)` | — |
| `compare_speed_benchmark` | async def | L371–L520 | `(request: CompareRequest)` | Live head-to-head race on the loaded model (`Inkling-2-Mini` 48-layer looped GQA): |
| `health_check` | async def | L524–L538 | `()` | — |
| `metrics` | async def | L542–L588 | `(session_id: Optional[str] = None)` | — |
| `system_stats` | async def | L592–L630 | `(session_id: Optional[str] = None)` | Live VRAM usage plus aggregate KV-cache footprint across sessions. |
| `delete_session` | async def | L634–L641 | `(session_id: str)` | — |
| `recalibrate` | async def | L645–L673 | `()` | Reload calibrated artifacts from disk and reset all sessions. |

### Verbatim Key Code Snippets

#### `generate_stream` (`server/routes/generate.py`, L172–L301)
```python
async def generate_stream(request: GenerateRequest, http_request: Request):
    from server.main import app
    from server.services.cache_manager import cache_manager

    if cache_manager is None or not hasattr(app.state, "model"):
        raise HTTPException(503, "Model not loaded")

    try:
        session_id, cache = cache_manager.get_or_create(
            request.session_id,
            policy_mode=request.policy_mode,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    session_lock = cache_manager.get_session_lock(session_id)
    model = app.state.model
    tokenizer = app.state.tokenizer
    input_ids = _encode_nonempty_ids(tokenizer, request.prompt, model.device)

    async def token_stream():
        async with session_lock:
            yield f"data: {json.dumps({'session_id': session_id, 'type': 'start'})}\n\n"

            try:
                import torch

                is_cuda = getattr(model, "device", None) is not None and str(model.device).startswith("cuda") and torch.cuda.is_available()
                if request.use_matryoshka and cache.policy_mode != "full_fp16":
                    from stoikov_kv.matryoshka_spec import matryoshka_speculative_generate

                    eff_verify = min(request.verify_atoms, cache.s_budget)
                    eff_draft = min(request.draft_atoms, eff_verify)
                    if input_ids.shape[-1] < 2:
                        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
                        input_ids_spec = torch.cat(
                            [torch.tensor([[pad_id]], device=input_ids.device, dtype=input_ids.dtype), input_ids],
                            dim=-1,
                        )
                    else:
                        input_ids_spec = input_ids
                    async with cache_manager.get_async_gpu_lock():
                        with cache_manager.gpu_lock:
                            cache.set_matryoshka_mode(active_atoms=eff_verify)
                            if is_cuda:
                                torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            result = matryoshka_speculative_generate(
                                model=model,
                                tokenizer=tokenizer,
                                prompt=input_ids_spec,
                                cache=cache,
                                gamma_spec=request.gamma_spec,
                                draft_atoms=eff_draft,
                                verify_atoms=eff_verify,
    # ... (75 more lines; see L172-L301)
```

---

## `server/services/cache_manager.py` (124 lines)
| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class CacheManager`** | class | L13–L120 | `(object)` | — |
| `CacheManager.__init__` | method | L14–L21 | `(self, cache_factory, max_sessions: int = 32)` | — |
| `CacheManager.get_async_gpu_lock` | method | L23–L30 | `(self) -> asyncio.Lock` | — |
| `CacheManager.normalize_session_id` | method | L33–L40 | `(session_id: Optional[str], *, allow_generate: bool = True) -> str` | — |
| `CacheManager.get_session_lock` | method | L42–L49 | `(self, session_id: str) -> asyncio.Lock` | — |
| `CacheManager._build_cache` | method | L51–L57 | `(self, sid: str, policy_mode: Optional[str] = None) -> StoikovKVCache` | — |
| `CacheManager.get_or_create` | method | L59–L76 | `(self, session_id: Optional[str] = None, policy_mode: Optional[str] = None) -> Tup...` | — |
| `CacheManager.set_session_cache` | method | L78–L87 | `(self, session_id: Optional[str], cache: StoikovKVCache) -> str` | — |
| `CacheManager.crop_session` | method | L89–L93 | `(self, session_id: str, max_length: int) -> None` | — |
| `CacheManager.delete_session` | method | L95–L101 | `(self, session_id: str) -> bool` | — |
| `CacheManager.clear_all` | method | L103–L108 | `(self) -> int` | — |
| `CacheManager.get_telemetry` | method | L110–L120 | `(self, session_id: str) -> dict` | — |

### Verbatim Key Code Snippets

#### `CacheManager.get_or_create` (`server/services/cache_manager.py`, L59–L76)
```python
    def get_or_create(
        self,
        session_id: Optional[str] = None,
        policy_mode: Optional[str] = None,
    ) -> Tuple[str, StoikovKVCache]:
        sid = self.normalize_session_id(session_id, allow_generate=True)
        with self._lock:
            if sid in self.caches:
                existing = self.caches[sid]
                if policy_mode and getattr(existing, "policy_mode", policy_mode) != policy_mode:
                    self.caches[sid] = self._build_cache(sid, policy_mode=policy_mode)
                self.caches.move_to_end(sid)
                return sid, self.caches[sid]
            while len(self.caches) >= self.max_sessions:
                evicted_id, _ = self.caches.popitem(last=False)
                self._session_async_locks.pop(evicted_id, None)
            self.caches[sid] = self._build_cache(sid, policy_mode=policy_mode)
            return sid, self.caches[sid]
```

---

## `server/services/model_loader.py` (73 lines)
| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `load_model_and_tokenizer` | def | L28–L56 | `()` | — |
| `create_cache_factory` | def | L58–L73 | `()` | — |

### Verbatim Key Code Snippets

#### `load_model_and_tokenizer` (`server/services/model_loader.py`, L28–L56)
```python
def load_model_and_tokenizer():
    global _model, _tokenizer, _artifacts
    
    if _model is not None:
        return _model, _tokenizer, _artifacts
    
    device = model_config.device if (model_config.device != "cuda" or torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if model_config.dtype == "float16" else torch.bfloat16
    force_fallback = os.environ.get("STOIKOV_FORCE_FALLBACK", "").strip() == "1"
    has_local_checkpoint = os.path.isdir(model_config.name)
    use_real = bool(
        not force_fallback
        and model_config.use_real_model
        and (has_local_checkpoint or os.environ.get("STOIKOV_USE_REAL_MODEL", "").strip() == "1")
    )

    model, tokenizer = load_engine_model(
        model_name=model_config.name,
        device=device,
        dtype=dtype,
        use_real_model=use_real,
        trust_remote_code=model_config.trust_remote_code,
    )

    _artifacts = load_or_create_artifacts(model, artifacts_path=str(ARTIFACTS_PATH), tokenizer=tokenizer)

    _model = model
    _tokenizer = tokenizer
    return model, tokenizer, _artifacts
```

#### `create_cache_factory` (`server/services/model_loader.py`, L58–L73)
```python
def create_cache_factory():
    model, tokenizer, artifacts = load_model_and_tokenizer()

    def make_cache(session_id: str = "default", policy_mode: str = ""):
        eff_policy = policy_mode or cache_config.policy_mode
        return StoikovKVCache(
            model=model,
            artifacts=artifacts,
            n_b=cache_config.n_b,
            keep_ratio=cache_config.keep_ratio,
            s_budget=cache_config.s_budget,
            policy_mode=eff_policy,
            enable_hmm_decay=cache_config.enable_hmm_decay,
        )

    return make_cache, model, tokenizer, artifacts
```

---

## `stoikov-inference/stoikov_inference_service/__init__.py` (17 lines)
> StoikovKV inference subsystem — independently deployable service (spec 2.2).

*(Module exports constants / re-exports only — no standalone classes or functions.)*

---

## `stoikov-inference/stoikov_inference_service/runtime.py` (211 lines)
> Model runtime: lazy load/unload of the protected StoikovKV engine.

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class RuntimeConfig`** | class | L23–L43 | `(object)` | — |
| `is_oom_error` | def | L46–L61 | `(exc: BaseException) -> bool` | Detect CUDA OOM across torch versions and wrapper exception types. |
| **`class ModelRuntime`** | class | L64–L211 | `(object)` | Owns the engine handle and the ability to release it. |
| `ModelRuntime.__init__` | method | L67–L73 | `(self, config: RuntimeConfig) -> None` | — |
| `ModelRuntime.is_loaded` | method | L76–L77 | `(self) -> bool` | — |
| `ModelRuntime._evict_peer_if_needed` | method | L79–L93 | `(self) -> None` | Ask the peer model service (Inkling <-> Qwen) to release CUDA VRAM before loading. |
| `ModelRuntime.load` | method | L95–L173 | `(self) -> Any` | — |
| `ModelRuntime.unload` | method | L175–L197 | `(self) -> None` | — |
| `ModelRuntime.generate` | method | L199–L201 | `(self, engine_kwargs: Dict[str, Any]) -> Dict[str, Any]` | — |
| `ModelRuntime.health` | method | L203–L211 | `(self) -> Dict[str, Any]` | — |

### Verbatim Key Code Snippets

#### `ModelRuntime.load` (`stoikov-inference/stoikov_inference_service/runtime.py`, L95–L173)
```python
    def load(self) -> Any:
        with self._lock:
            if self._engine is not None:
                return self._engine

            # Reduce CUDA allocator fragmentation on 8 GB GPUs.
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

            lock_fh = None
            if not self.config.simultaneous_residency and self.config.gpu_lock_path:
                try:
                    import fcntl

                    lp = Path(self.config.gpu_lock_path)
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    lock_fh = open(lp, "a+", encoding="utf-8")
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                except Exception:
                    lock_fh = None

            try:
                self._evict_peer_if_needed()

                # Imported lazily so the trading side never pulls torch at import time.
                from stoikov_kv import load_or_create_artifacts
                from stoikov_kv.calibration import load_model_and_tokenizer
                from stoikov_kv.inkling_engine import is_inkling_model_path
                from stoikov_kv.server import StoikovInferenceEngine

                path = self.config.model_name
                logger.info(
                    "model_load_start",
                    model=path,
                    device=self.config.device,
                    load_in_4bit=self.config.load_in_4bit,
                    is_inkling=is_inkling_model_path(path),
                )
                t0 = time.monotonic()
                model, tokenizer = load_model_and_tokenizer(
                    model_name=path,
                    device=self.config.device,
                    use_real_model=self.config.real_model,
                    load_in_4bit=self.config.load_in_4bit,
                    trust_remote_code=self.config.trust_remote_code,
                )
                artifacts = load_or_create_artifacts(
                    model=model,
                    artifacts_path=self.config.artifacts_path,
                    tokenizer=tokenizer,
                )
                engine = StoikovInferenceEngine(
                    model=model,
                    tokenizer=tokenizer,
                    artifacts=artifacts,
                    model_id=path,
    # ... (24 more lines; see L95-L173)
```

#### `ModelRuntime.generate` (`stoikov-inference/stoikov_inference_service/runtime.py`, L199–L201)
```python
    def generate(self, engine_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        engine = self.load()
        return engine.generate_text(**engine_kwargs)
```

---

## `stoikov-inference/stoikov_inference_service/worker.py` (353 lines)
> Bounded inference worker with OOM recovery (spec 17.1-17.2).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class WorkerConfig`** | class | L31–L37 | `(object)` | — |
| **`class _Job`** | class | L41–L46 | `(object)` | — |
| **`class InferenceWorker`** | class | L49–L353 | `(object)` | Owns the model runtime and serializes GPU work. |
| `InferenceWorker.__init__` | method | L52–L73 | `(self, runtime: ModelRuntime, config: Optional[WorkerConfig] = None, recovery: Opt...` | — |
| `InferenceWorker.start` | method | L76–L82 | `(self) -> None` | — |
| `InferenceWorker.stop` | method | L84–L92 | `(self, timeout: float = 30.0) -> None` | — |
| `InferenceWorker.queue_depth` | method | L95–L96 | `(self) -> int` | — |
| `InferenceWorker.submit` | method | L99–L115 | `(self, request: InferenceRequest) -> InferenceResponse` | Blocking submit that waits for the response or a timeout. |
| `InferenceWorker._await` | method | L117–L143 | `(self, job: _Job) -> InferenceResponse` | — |
| `InferenceWorker.cancel_all` | method | L145–L161 | `(self) -> None` | — |
| `InferenceWorker._run` | method | L164–L197 | `(self) -> None` | — |
| `InferenceWorker._build_engine_kwargs` | method | L199–L222 | `(self, request: InferenceRequest, shrink: float = 1.0) -> Dict[str, Any]` | — |
| `InferenceWorker._execute` | method | L224–L318 | `(self, job: _Job) -> InferenceResponse` | — |
| `InferenceWorker._reclaim_gpu` | method | L320–L330 | `(self) -> None` | — |
| `InferenceWorker.metrics` | method | L333–L353 | `(self) -> Dict[str, Any]` | — |

### Verbatim Key Code Snippets

#### `InferenceWorker.submit` (`stoikov-inference/stoikov_inference_service/worker.py`, L99–L115)
```python
    def submit(self, request: InferenceRequest) -> InferenceResponse:
        """Blocking submit that waits for the response or a timeout."""
        job = _Job(request=request)
        try:
            self._queue.put(job, timeout=max(request.timeout_ms / 1000.0, 0.1))
        except queue.Full:
            with self._stats_lock:
                self.requests_failed += 1
            return InferenceResponse(
                request_id=request.request_id,
                model_id=self.runtime.config.model_name,
                text="",
                error="queue_full",
                degraded=True,
            )

        return self._await(job)
```

---

## `stoikov-inference/stoikov_inference_service/service.py` (268 lines)
> HTTP adapter exposing the inference contract (spec 2.3).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `build_app` | def | L47–L249 | `(runtime: Optional[ModelRuntime] = None, worker: Optional[InferenceWorker] = None,...` | — |
| `main` | def | L252–L264 | `() -> None` | — |

---

## `stoikov-inference/stoikov_inference_service/recovery.py` (159 lines)
> Recovery state machine with hysteresis (spec 17.5).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class RecoveryController`** | class | L66–L159 | `(object)` | Thread-safe state machine recording every transition. |
| `RecoveryController.__init__` | method | L69–L82 | `(self, component: str, hysteresis_s: float = 30.0, history_limit: int = 256, on_tr...` | — |
| `RecoveryController.state` | method | L85–L87 | `(self) -> RecoveryState` | — |
| `RecoveryController._in_hysteresis` | method | L89–L90 | `(self) -> bool` | — |
| `RecoveryController.transition` | method | L92–L143 | `(self, new_state: RecoveryState, trigger: str, recovery_action: Optional[str] = No...` | — |
| `RecoveryController.should_relax` | method | L145–L151 | `(self) -> bool` | True when we have been stable long enough to consider relaxing. |
| `RecoveryController.history` | method | L153–L155 | `(self) -> List[RecoveryTransition]` | — |
| `RecoveryController.reset` | method | L157–L159 | `(self) -> None` | — |

### Verbatim Key Code Snippets

#### `RecoveryController.transition` (`stoikov-inference/stoikov_inference_service/recovery.py`, L92–L143)
```python
    def transition(
        self,
        new_state: RecoveryState,
        trigger: str,
        recovery_action: Optional[str] = None,
        recovery_outcome: Optional[str] = None,
        force: bool = False,
        **metadata,
    ) -> bool:
        with self._lock:
            if new_state is self._state:
                return False
            if not force and new_state not in _ALLOWED.get(self._state, set()):
                logger.warning(
                    "recovery_transition_rejected",
                    component=self.component,
                    previous=self._state.value,
                    requested=new_state.value,
                    trigger=trigger,
                )
                return False

            transition = RecoveryTransition(
                component=self.component,
                previous_state=self._state,
                new_state=new_state,
                trigger=trigger,
                recovery_action=recovery_action,
                recovery_outcome=recovery_outcome,
                timestamp_ns=now_ns(),
                metadata=metadata,
            )
            self._state = new_state
            self._last_change = time.monotonic()
            self._history.append(transition)

        logger.info(
            "recovery_transition",
            component=transition.component,
            previous_state=transition.previous_state.value,
            new_state=transition.new_state.value,
            trigger=transition.trigger,
            recovery_action=transition.recovery_action,
            recovery_outcome=transition.recovery_outcome,
            extra_metadata=metadata,
        )
        if self._on_transition is not None:
            try:
                self._on_transition(transition)
            except Exception:  # pragma: no cover - observer must not break FSM
                logger.exception("recovery_observer_failed")
        return True
```

---

## `stoikov-inference/stoikov_inference_service/resources.py` (89 lines)
> Resource telemetry for the inference process (spec 16.1).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class ResourceSnapshot`** | class | L21–L47 | `(object)` | — |
| `ResourceSnapshot.to_dict` | method | L36–L37 | `(self) -> Dict[str, Any]` | — |
| `ResourceSnapshot.ram_pressure` | method | L40–L41 | `(self) -> bool` | — |
| `ResourceSnapshot.gpu_pressure` | method | L44–L47 | `(self) -> bool` | — |
| `snapshot` | def | L53–L89 | `(disk_path: Optional[str] = None) -> ResourceSnapshot` | — |

### Verbatim Key Code Snippets

#### `snapshot` (`stoikov-inference/stoikov_inference_service/resources.py`, L53–L89)
```python
def snapshot(disk_path: Optional[str] = None) -> ResourceSnapshot:
    snap = ResourceSnapshot()

    if torch is not None and torch.cuda.is_available():
        snap.cuda_available = True
        try:
            snap.cuda_device = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            snap.gpu_memory_total_mb = total_b / _MB
            snap.gpu_memory_free_mb = free_b / _MB
            snap.gpu_memory_used_mb = (total_b - free_b) / _MB
            snap.gpu_memory_reserved_mb = torch.cuda.memory_reserved() / _MB
        except Exception:
            snap.cuda_available = False

    if psutil is not None:
        vm = psutil.virtual_memory()
        snap.ram_total_mb = vm.total / _MB
        snap.ram_available_mb = vm.available / _MB
        snap.ram_used_mb = (vm.total - vm.available) / _MB
        snap.ram_percent = float(vm.percent)
        try:
            snap.cpu_percent = float(psutil.cpu_percent(interval=None))
        except Exception:
            pass
        try:
            proc = psutil.Process(os.getpid())
            snap.process_rss_mb = proc.memory_info().rss / _MB
        except Exception:
            pass
        try:
            target = disk_path or "/"
            snap.disk_used_percent = float(psutil.disk_usage(target).percent)
        except Exception:
            pass

    return snap
```

---

## `stoikov-inference/stoikov_inference_service/version.py` (5 lines)
*(Module exports constants / re-exports only — no standalone classes or functions.)*

---

## `shared/stoikov_shared/contracts/inference.py` (111 lines)
> Inference-service wire contract (spec section 2.3).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class InferenceRole`** | class | L17–L20 | `(str, Enum)` | — |
| **`class HealthStatus`** | class | L23–L28 | `(str, Enum)` | — |
| **`class Message`** | class | L31–L34 | `(BaseModel)` | — |
| **`class InferenceRequest`** | class | L37–L52 | `(BaseModel)` | — |
| **`class InferenceResponse`** | class | L55–L69 | `(BaseModel)` | — |
| **`class HealthReport`** | class | L72–L83 | `(BaseModel)` | — |
| **`class ReadinessReport`** | class | L86–L91 | `(BaseModel)` | — |
| **`class MetricsReport`** | class | L94–L111 | `(BaseModel)` | — |

### Verbatim Key Code Snippets

#### `class InferenceRequest` (`shared/stoikov_shared/contracts/inference.py`, L37–L52)
```python
class InferenceRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    role: InferenceRole = InferenceRole.GENERIC
    messages: List[Message] = Field(default_factory=list)
    prompt: Optional[str] = None
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=50, ge=0, le=250000)
    speculative: bool = True
    policy_mode: str = "hybrid"
    json_schema: Optional[Dict[str, Any]] = None
    timeout_ms: int = Field(default=120_000, ge=100)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at_ns: int = 0
```

#### `class InferenceResponse` (`shared/stoikov_shared/contracts/inference.py`, L55–L69)
```python
class InferenceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    model_id: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    telemetry: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    cancelled: bool = False
    degraded: bool = False
    fallback_used: bool = False
```

---

## `shared/stoikov_shared/contracts/events.py` (54 lines)
> Cross-service operational events: recovery state machine and system events.

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class RecoveryState`** | class | L12–L19 | `(str, Enum)` | — |
| **`class RecoveryTransition`** | class | L22–L35 | `(BaseModel)` | An auditable state-machine edge with its trigger and outcome. |
| **`class SystemEvent`** | class | L38–L54 | `(BaseModel)` | Generic structured operational event, aligned to the logging schema. |

---

## `shared/stoikov_shared/config.py` (196 lines)
> Typed, env-overridable platform configuration (spec section 20).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class ServiceConfig`** | class | L29–L35 | `(BaseSettings)` | — |
| **`class InferenceSettings`** | class | L38–L53 | `(ServiceConfig)` | — |
| **`class QwenSettings`** | class | L56–L68 | `(ServiceConfig)` | — |
| **`class ModelLifecycleSettings`** | class | L71–L78 | `(ServiceConfig)` | Controls whether Inkling and Qwen may be resident simultaneously. |
| **`class ResourceSettings`** | class | L155–L161 | `(ServiceConfig)` | — |
| **`class Settings`** | class | L164–L192 | `(BaseSettings)` | Root configuration aggregating all service blocks. |
| `load_settings` | def | L195–L196 | `() -> Settings` | — |

### Verbatim Key Code Snippets

#### `class InferenceSettings` (`shared/stoikov_shared/config.py`, L38–L53)
```python
class InferenceSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="INFERENCE_", extra="ignore")
    host: str = "127.0.0.1"
    port: int = 8010
    api_key: Optional[str] = Field(default=None, description="Bearer key for the inference service")
    model_name: str = str(REPO_ROOT / "models" / "Qwen2.5-7B-Instruct")
    artifacts_path: str = str(REPO_ROOT / "artifacts" / "calibrated_artifacts_7b_real.pt")
    device: str = "cuda"
    load_in_4bit: bool = True
    real_model: bool = True
    trust_remote_code: bool = False
    max_concurrency: int = 1
    queue_capacity: int = 16
    request_timeout_ms: int = 180_000
    oom_retry_limit: int = 2
    gpu_memory_budget_mb: int = 7000
```

#### `class ModelLifecycleSettings` (`shared/stoikov_shared/config.py`, L71–L78)
```python
class ModelLifecycleSettings(ServiceConfig):
    """Controls whether Inkling and Qwen may be resident simultaneously."""

    model_config = SettingsConfigDict(env_prefix="MODEL_", extra="ignore")
    simultaneous_residency: bool = False
    swap_timeout_ms: int = 120_000
    idle_unload_s: int = 600
    hysteresis_s: float = 30.0
```

#### `class ResourceSettings` (`shared/stoikov_shared/config.py`, L155–L161)
```python
class ResourceSettings(ServiceConfig):
    model_config = SettingsConfigDict(env_prefix="RESOURCE_", extra="ignore")
    ram_pressure_pct: float = 85.0
    ram_critical_pct: float = 93.0
    gpu_pressure_pct: float = 90.0
    monitor_interval_s: float = 5.0
    disk_pressure_pct: float = 92.0
```

---

## `shared/stoikov_shared/logging.py` (184 lines)
> Structured JSON logging foundation (spec section 19).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_scrub` | def | L28–L36 | `(value: Any) -> Any` | — |
| **`class JsonFormatter`** | class | L39–L61 | `(logging.Formatter)` | — |
| `JsonFormatter.__init__` | method | L40–L42 | `(self, service: str) -> None` | — |
| `JsonFormatter.format` | method | L44–L61 | `(self, record: logging.LogRecord) -> str` | — |
| **`class PlainFormatter`** | class | L64–L74 | `(logging.Formatter)` | — |
| `PlainFormatter.format` | method | L65–L74 | `(self, record: logging.LogRecord) -> str` | — |
| `configure_logging` | def | L77–L122 | `(service: str, level: Optional[str] = None, json_output: Optional[bool] = None, lo...` | Configure root logging once. Idempotent for a given service name. |
| **`class StructuredLogger`** | class | L125–L180 | `(object)` | Logger proxy that turns arbitrary kwargs into structured fields. |
| `StructuredLogger.__init__` | method | L139–L140 | `(self, logger: logging.Logger) -> None` | — |
| `StructuredLogger._emit` | method | L142–L151 | `(self, level: int, msg: str, args: tuple, kwargs: dict) -> None` | — |
| `StructuredLogger.debug` | method | L153–L154 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.info` | method | L156–L157 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.warning` | method | L159–L160 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.error` | method | L162–L163 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.critical` | method | L165–L166 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.exception` | method | L168–L170 | `(self, msg, *args, **kwargs)` | — |
| `StructuredLogger.isEnabledFor` | method | L172–L173 | `(self, level: int) -> bool` | — |
| `StructuredLogger.name` | method | L176–L177 | `(self) -> str` | — |
| `StructuredLogger.setLevel` | method | L179–L180 | `(self, level) -> None` | — |
| `get_logger` | def | L183–L184 | `(name: str) -> StructuredLogger` | — |

### Verbatim Key Code Snippets

#### `configure_logging` (`shared/stoikov_shared/logging.py`, L77–L122)
```python
def configure_logging(
    service: str,
    level: Optional[str] = None,
    json_output: Optional[bool] = None,
    log_dir: Optional[str] = None,
    max_bytes: int = 32 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Configure root logging once. Idempotent for a given service name."""
    lvl = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    as_json = json_output if json_output is not None else os.environ.get("LOG_JSON", "1") == "1"

    root = logging.getLogger()
    root.setLevel(getattr(logging, lvl, logging.INFO))

    marker = f"_stoikov_configured_{service}"
    if getattr(root, marker, False):
        return logging.getLogger(service)
    setattr(root, marker, True)

    for handler in list(root.handlers):
        root.removeHandler(handler)

    fmt: logging.Formatter = JsonFormatter(service) if as_json else PlainFormatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    try:
        target_dir = Path(log_dir or os.environ.get("LOG_DIR", "logs"))
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / f"{service}.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        pass

    return logging.getLogger(service)
```

---

## `shared/stoikov_shared/timeutil.py` (53 lines)
> Time helpers. Internally nanoseconds since epoch, exchange timezone Asia/Kolkata.

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `now_ns` | def | L12–L13 | `() -> int` | — |
| `ms_to_ns` | def | L16–L17 | `(ms: float) -> int` | — |
| `ns_to_ms` | def | L20–L21 | `(ns: int) -> float` | — |
| `ns_to_ist` | def | L24–L25 | `(ns: int) -> datetime` | — |
| `ist_to_ns` | def | L28–L31 | `(dt: datetime) -> int` | — |
| `to_ns` | def | L34–L37 | `(dt: datetime) -> int` | — |
| `parse_iso_ns` | def | L40–L53 | `(value: str) -> Optional[int]` | — |

---

## `shared/stoikov_shared/version.py` (6 lines)
> Version identifiers for the wire contracts between platform services.

*(Module exports constants / re-exports only — no standalone classes or functions.)*

---

## OpenTelemetry Backend Routes (`server/routes/otel.py`)
> Mounted in `server/main.py` to expose live cluster metrics, node health, SLO histograms, and distributed OTel spans backed by `src/stoikov_kv/event_bus.py`.

| Endpoint | Method | Role |
|---|---|---|
| `/api/v1/otel/cluster` | `GET` | Aggregates cluster-wide throughput (`tok/s`), TTFT/ITL percentiles, active KV compression ratio, and node fleet status. |
| `/api/v1/otel/traces` | `GET` | Returns recent inference request traces with per-stage timing (`prefill`, `write_probe`, `lexico_decode`, `cuda_graph_step`). |
| `/api/v1/otel/spans` | `GET` | Queries filtered OTel span streams directly from the Zero-JVM `TopicBroker` (`kv.telemetry` / `otel.spans`). |
| `/api/v1/otel/ingest` | `POST` | Ingests worker/node OTel span batches into the `TopicBroker` ring buffer (guarded by `SecurityGuardASGIMiddleware`). |

---

## Next.js OpenTelemetry Multi-Node Control Plane (`frontend/src/`)
> Replaced the legacy single-session chat UI in `v0.3.0` (`npm run build`: `0` errors). Provides real-time fleet observability over `server/routes/otel.py`.

| File | Role |
|---|---|
| `frontend/src/lib/otelApi.ts` | Typed HTTP client (`fetchClusterOverview`, `fetchTraceSpans`, `ingestSpan`) polling `server/routes/otel.py` with strict timeout and schema validation. |
| `frontend/src/app/layout.tsx` | Root Next.js App Router layout and metadata shell. |
| `frontend/src/app/page.tsx` | Main OpenTelemetry Control Plane orchestrating cluster KPI bar, multi-node fleet grid, TTFT/ITL SLO charts, and live distributed trace span inspector. |
| `frontend/src/components/ClusterOverviewBar.tsx` | Top-level cluster KPIs: aggregate `tok/s`, active nodes, SLO Goodput (`%`), and fleet-wide KV VRAM savings (`%`). |
| `frontend/src/components/NodeFleetGrid.tsx` | Multi-node GPU fleet cards showing per-node engine mode (`stoikov_native_v4_triton_cg` / `vllm_stoikov_plugin`), VRAM pressure, Avellaneda–Stoikov $q_t$, and VPIN state. |
| `frontend/src/components/InferenceSLOCharts.tsx` | Live p50/p95/p99 TTFT and ITL latency charts vs. SLO targets alongside KV compression ratio trends. |
| `frontend/src/components/TraceSpanTable.tsx` | Filterable OpenTelemetry distributed span table inspecting prefill, Triton kernel, and decode-step timings per request. |
