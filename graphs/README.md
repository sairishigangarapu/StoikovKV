# `graphs/` — Fast Agent Orientation & System Architecture Graphs

> **For AI Agents:** Read this folder **first** before grepping `src/stoikov_kv/`. Every hot path, tensor shape, module boundary, and hardware dispatch rule is mapped here in `< 2k` tokens.

## Graph Index

| File | Purpose | When to Read |
| :--- | :--- | :--- |
| [`module_dependency_graph.json`](./module_dependency_graph.json) | Exact AST-generated module, line-count, class, public function, and import graph | Before refactoring, adding imports, or locating any symbol |
| [`module_dependency_graph.mmd`](./module_dependency_graph.mmd) | Visual Mermaid dependency topology (`src/stoikov_kv` + `server/`) | Quick architectural scan |
| [`inference_hotpath_graph.mmd`](./inference_hotpath_graph.mmd) | End-to-end prefill, decode slab, deferred probe, Triton materialize, looped Matryoshka draft/verify, and `O(1)` crop flow | Before any KV-cache, speculative, or latency optimization |
| [`hardware_dispatch_graph.mmd`](./hardware_dispatch_graph.mmd) | 13-preset laptop-to-datacenter hardware dispatch & two-stage `speculative_encode` gating | Before touching GPU kernels, CPU/MPS fallbacks, or codec paths |
| [`refresh_graphs.py`](./refresh_graphs.py) | Regenerates `module_dependency_graph.{json,mmd}` directly from AST (`< 0.2s`) | After adding/moving modules or changing imports |

## High-Signal Module Map (1-Line Cheat Sheet)
- **`src/stoikov_kv/cache.py`**: `StoikovKVCache(DynamicCache)` — unified shared-storage slabs, lazy telemetry, `O(1)` in-slab `crop()`, tier routing.
- **`src/stoikov_kv/controller.py`**: `OnlineRegimeChangeController` — Avellaneda–Stoikov, GLFT, Almgren–Chriss, Hawkes `kappa_t`, VPIN, bounded `deque(maxlen=256)` history.
- **`src/stoikov_kv/triton_kernels.py`**: 13-preset hardware detector (`x86_avx2/512`, `arm64_neon`, `mps`, `sm_75..sm_120`, `gfx942`, `xpu`) + fused Triton kernels (`_lexico_reconstruct`, `_fused_kv_materialize`, `_fused_write_probe`).
- **`src/stoikov_kv/elastic_lexico.py`**: `ElasticLexicoCodec` — 1-step Ridge (`encode`), two-stage residual-gated `speculative_encode`, OMP/FISTA baselines, `3s+2` byte INT8 quantization.
- **`src/stoikov_kv/matryoshka_spec.py`**: `matryoshka_speculative_generate` — zero-stall greedy fast path, shape-stable adaptive `dyn_gamma`, single vector sync/cycle.
- **`src/stoikov_kv/inkling_engine.py`**: `Inkling2LoopForCausalLM` — 24→48 looped GQA with contiguous 6-layer pre-loop `(0..5)` draft prefix & `O_NOFOLLOW` byte-offset streaming.
- **`src/stoikov_kv/hikvp.py` & `atlas_memory.py`**: 3-level pre-RoPE CPU offload (`258 KiB` flat GPU LRU) & `MeMo` zero-SFT bidirectional `KG2KV` / `Doc2KV`.
- **`src/stoikov_kv/calibration.py`, `artifacts.py`, `fallback_model.py`**: Streaming `O(B*T)` `U_Q`/head-role calibration, secure artifact loading, and offline GQA fallback model.
- **`src/stoikov_kv/_security.py` & `server/main.py`**: `weights_only=True`, `0o700` Triton cache, `O_NOFOLLOW` FD-pinned reads, pure ASGI streaming guard.
