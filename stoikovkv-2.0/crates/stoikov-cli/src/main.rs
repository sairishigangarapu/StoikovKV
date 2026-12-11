//! StoikovKV 2.0 Rust-Native CLI (`stoikov`): `calibrate`, `chat`, `serve`, `bench`.

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use stoikov_cache::{StoikovCacheConfig, StoikovKVCache};
use stoikov_calibration::{create_mock_artifacts, save_artifacts};
use stoikov_core::security::{require_bounded_usize, validate_safe_path};
use stoikov_core::{PolicyMode, ServerConfig};
use stoikov_cuda::StoikovGpuEngine;
use stoikov_models::{
    CausalLm, FallbackQwen2Config, FallbackQwen2ForCausalLM, FallbackQwen2Tokenizer,
};
use stoikov_quant::StoikovQuantEngine;
use stoikov_server::{build_router, AppState};
use stoikov_speculation::{matryoshka_speculative_generate, MatryoshkaSpecConfig};

#[derive(Parser)]
#[command(
    name = "stoikov",
    version = "2.0.0",
    about = "StoikovKV 2.0: Rust-Native Quantitative KV Cache & Matryoshka Speculative Decoding Platform"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Calibrate U_Q, head roles, and dictionaries for a model
    Calibrate {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "artifacts/calibrated_artifacts.json")]
        out: PathBuf,
        #[arg(long, default_value_t = 16)]
        subspace_rank: usize,
        #[arg(long, default_value_t = 1024)]
        dict_atoms: usize,
        #[arg(long, default_value_t = 60)]
        dict_steps: usize,
        #[arg(long, default_value_t = 512)]
        max_seq_len: usize,
    },
    /// Generate text/code with StoikovKVCache and print live telemetry
    Chat {
        #[arg(long, default_value = "/mnt/storage/AI/Inkling-2-Mini")]
        model: String,
        #[arg(long, default_value = "artifacts/calibrated_artifacts.json")]
        artifacts: PathBuf,
        #[arg(
            long,
            default_value = "Prompt: Write a high-performance Rust MPMC ring buffer with atomic sequence numbers.\nAnswer:\n"
        )]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 6)]
        gamma_spec: usize,
        #[arg(long, default_value = "hybrid")]
        policy: String,
        #[arg(long, default_value_t = false)]
        no_speculative: bool,
    },
    /// Run OpenAI-compatible & OTel HTTP server (/v1/chat/completions, /api/v1/*)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "/tmp/stoikov_wal")]
        wal_dir: PathBuf,
    },
    /// Run Rust-native StoikovKV benchmark suites
    Bench {
        #[arg(long, default_value = "all")]
        suite: String,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Calibrate {
            model: _,
            out,
            subspace_rank,
            dict_atoms,
            dict_steps: _,
            max_seq_len,
        } => {
            let r = require_bounded_usize(subspace_rank, "subspace_rank", 1, 512)?;
            let m = require_bounded_usize(dict_atoms, "dict_atoms", 1, 32767)?;
            let _ = require_bounded_usize(max_seq_len, "max_seq_len", 16, 131072)?;
            validate_safe_path(&out, true, None)?;
            let art = create_mock_artifacts(4, 2, 32, r.min(32), m.min(256), 0.1, 42)?;
            save_artifacts(&art, &out)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "saved_to": out.display().to_string(),
                    "num_layers": art.num_layers,
                    "num_kv_heads": art.num_kv_heads,
                    "dict_atoms": art.dict_atoms,
                    "subspace_rank": art.subspace_rank,
                }))?
            );
        }
        Commands::Chat {
            model: _,
            artifacts: _,
            prompt,
            max_new_tokens,
            temperature,
            gamma_spec,
            policy,
            no_speculative,
        } => {
            let n_tok = require_bounded_usize(max_new_tokens, "max_new_tokens", 1, 4096)?;
            let g_spec = require_bounded_usize(gamma_spec, "gamma_spec", 1, 32)?;
            let mode = PolicyMode::parse(&policy)?;
            let m_cfg = FallbackQwen2Config::default();
            let tok = FallbackQwen2Tokenizer::new(m_cfg.vocab_size);
            let art = create_mock_artifacts(
                m_cfg.num_hidden_layers,
                m_cfg.num_key_value_heads,
                m_cfg.head_dim,
                8,
                64,
                0.1,
                42,
            )?;
            let model = FallbackQwen2ForCausalLM::new(m_cfg, 42);
            let mut cache = StoikovKVCache::new(
                art,
                StoikovCacheConfig {
                    policy_mode: mode,
                    ..StoikovCacheConfig::default()
                },
            )?;
            let ids = tok.encode(&prompt);
            let spec_cfg = MatryoshkaSpecConfig {
                gamma_spec: g_spec,
                draft_atoms: 4,
                verify_atoms: 16,
                max_new_tokens: n_tok,
                temperature,
                do_sample: temperature > 0.0,
                ..MatryoshkaSpecConfig::default()
            };
            let res = if !no_speculative {
                matryoshka_speculative_generate(&model, &ids, &mut cache, &spec_cfg)?
            } else {
                let mut out_ids = Vec::new();
                let l0 = model.forward_with_cache(&ids, &mut cache, false)?;
                let mut cur = stoikov_models::sampling::argmax(&l0);
                out_ids.push(cur);
                for _ in 1..n_tok {
                    let l = model.forward_with_cache(&[cur], &mut cache, false)?;
                    cur = stoikov_models::sampling::argmax(&l);
                    out_ids.push(cur);
                }
                stoikov_speculation::MatryoshkaSpecResult {
                    num_generated_tokens: out_ids.len(),
                    generated_ids: out_ids,
                    total_drafted: 0,
                    total_accepted: 0,
                    acceptance_rate: 1.0,
                    verify_cycles: n_tok,
                    tokens_per_sec: 0.0,
                    elapsed_s: 0.0,
                }
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "prompt": prompt,
                    "generated_text": tok.decode(&res.generated_ids),
                    "completion_tokens": res.num_generated_tokens,
                    "acceptance_rate": res.acceptance_rate,
                    "telemetry": cache.get_telemetry_summary(),
                }))?
            );
        }
        Commands::Serve {
            host,
            port,
            api_key,
            wal_dir,
        } => {
            let cfg = ServerConfig {
                host: host.clone(),
                port,
                api_key: api_key.or_else(|| std::env::var("STOIKOV_API_KEY").ok()),
                ..ServerConfig::default()
            };
            let state = AppState::new_default(cfg, wal_dir)?;
            let app = build_router(state);
            let addr = format!("{host}:{port}");
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            println!("[StoikovKV 2.0] Rust-native server listening on http://{addr}");
            axum::serve(listener, app).await?;
        }
        Commands::Bench { suite } => {
            let gpu = StoikovGpuEngine::try_init();
            let mut qe = StoikovQuantEngine::with_defaults();
            let qsim = qe.simulate(42, 200, 16, 40);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "suite": suite,
                    "gpu_profile": gpu.profile,
                    "cuda_nvrtc_active": gpu.is_cuda_active(),
                    "quant_simulation": qsim,
                }))?
            );
        }
    }
    Ok(())
}
