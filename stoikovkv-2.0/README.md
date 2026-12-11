# StoikovKV 2.0 — Complete Rust-Native Quantitative Inference & Distributed Platform

Complete 18-crate Rust-native reconstruction of [StoikovKV](https://github.com/sairishigangarapu/StoikovKV) with **zero Python runtime, zero PyO3/CPython, and zero Triton Python JIT** in the production execution path.

## Workspace Architecture (`18` Crates)

| Crate | Responsibility |
|---|---|
| `stoikov-core` | Core types, YAML config schemas, shared operational contracts, RoPE primitives, and hardened security (`O_NOFOLLOW`, `0o600` atomic writes, `0o700` per-UID dirs, constant-time API key, Host/Origin/chat sanitization) |
| `stoikov-quant` | **Six Mandatory Quantitative Intelligence Components**: Avellaneda–Stoikov (2008), GLFT (2013), Almgren–Chriss (2001), Hawkes (1971), VPIN (2012), and `OnlineRegimeChangeController` (`HMMTopicShiftController`) + unified `StoikovQuantEngine` |
| `stoikov-controller` | 7-state hysteresis `RecoveryController`, OOM escalation ladder, and `CacheControlBridge` |
| `stoikov-calibration` | Streaming `O(B*T)` query-subspace Jacobi eigendecomposition (`U_Q`), sign alignment, write-time importance probe, per-head role classification, FP64 dual-Woodbury ridge (`W_ridge`), and safe artifact persistence |
| `stoikov-codec` | `ElasticLexicoCodec` (`encode`, two-stage `speculative_encode`, `omp_encode`, FISTA `iterative_elasticnet_encode`, Matryoshka partial `decode`, `3*s + 2` B/vec INT8 quantizer, break-even audit) + KIVI 2-bit 3-group codec (`44` B/vec) |
| `stoikov-cuda` | Audited dynamic FFI to `libcuda.so.1` & `libnvrtc.so.13`, RAII GPU buffers/streams/graphs, 13 hardware profiles, and native CUDA C++ kernels (`lexico_reconstruct_f32`, `fused_rope_lexico_f32`, `slab_kv_write_f32`, `ragged_gqa_flash_decode_f32`, `rmsnorm_f32`) with CPU reference fallback |
| `stoikov-cache` | 4-tier `StoikovKVCache` (Retrieval FP16, Peaked H2O with bounded prefill decay floor `>= 0.35` & Anchor Shield `>= 60.0`, Diffuse Lexico, LowBit 2-bit), `O(1)` rollback `crop()`, `StoikovStaticArenaCache`, and `StoikovPagedKVConnector` |
| `stoikov-memory` | `HiKVP` (3-level Quest + Stoikov spread-gated tree, GPU LRU, `mmap` cold storage, zero-PCIe draft mode, `.skv` shared cold tier) & `AtlasKV` (Doc2KV, KG2KV, bidirectional triple consolidation, rectangular attention) |
| `stoikov-models` | Zero-mmap `O_NOFOLLOW` `pread` Safetensors reader, INT8 row-wise & W4A16 group-128 quantization, `FallbackQwen2ForCausalLM`, `Qwen25Engine`, `Eka1HybridEngine` (Mamba-2 + MLA + YaRN RoPE), `Inkling2MiniEngine` (48-pass Looped GQA), and `DoubleBufferedLayerStreamer` |
| `stoikov-speculation` | Matryoshka self-speculative decoding (fast greedy + strict Leviathan rejection sampling + Avellaneda–Stoikov volatility early stop) |
| `stoikov-wal` | Partitioned append-only WAL (bit-exact BLAKE2b partitioning, segment rotation & GC, SIGKILL torn-write recovery, `flock` atomic consumer offsets, explicit durability modes), `RedpandaKafkaBroker` with local fallback, `NonBlockingEventProducer`, and `IncrementalWindowSLOConsumer` |
| `stoikov-transport` | Wire-compatible `SKV1` (CRC32) & `SKV2` (CRC32 + HMAC-SHA256) zero-pickle framing, hardened TCP `KVTransportServer`/`Client`, and dynamic `libnccl.so.2` adapter |
| `stoikov-cluster` | `PrefixAwareClusterRouter` (bit-exact 96-bit BLAKE2b prefix hashing, SSRF guard, VRAM/queue shedding, 5%-bucketed load score + rendezvous tie-breaking, sticky LRU affinity) |
| `stoikov-distributed` | Disaggregated Prefill/Decode coordinator with idempotent request deduplication, retry policy, and recovery transitions |
| `stoikov-observability` | `HardwareProbe` (NVIDIA/ROCm/Neuron/CPU + Linux AC/BATTERY), `stoikov.otel.v1` JSON snapshot (Next.js dashboard compatible), and Prometheus / OpenMetrics text exposition |
| `stoikov-server` | Native Axum/Tokio async server preserving all OpenAI (`/v1/*`, `/health`), `/api/v1/*`, `/api/v1/router/*`, and `/api/v1/otel/*` routes with full security middleware |
| `stoikov-cli` | `stoikov` binary (`calibrate`, `chat`, `serve`, `bench`) |
| `stoikov-bench` | Criterion microbenchmarks and full subsystem benchmark suite |

## Quick Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
