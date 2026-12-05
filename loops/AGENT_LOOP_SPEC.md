# StoikovKV Agent Operating Protocol (`loops/AGENT_LOOP_SPEC.md`)

Read this before modifying `src/stoikov_kv/` or `server/`. Every invariant below has been verified by regression tests and live GPU benchmarks.

## Hard Performance Invariants (Do NOT Violate)
1. **Zero Eager Telemetry in Hot Paths:** `StoikovKVCache.update()` and `StoikovKVCache.crop()` MUST only set `self._telemetry_dirty = True`. Never call `_refresh_telemetry()` inside `update()` or `crop()`.
2. **Zero Per-Token GPU→CPU Syncs:** Never call `.item()`, `.cpu()`, or `.tolist()` inside the inner token/layer loop of `update()`, `crop()`, or greedy `matryoshka_speculative_generate()`. Greedy verification collapses all checks into **1 vector sync per cycle**.
3. **Fixed Verification Shapes (`dyn_gamma <= gamma_spec`):** Never dynamically expand `dyn_gamma` *above* `gamma_spec` — unseen verification batch shapes cold-dispatch cuBLAS/SDPA kernels and regress throughput. Only contract downward on rejections and recover back to `gamma_spec`.
4. **Zero `torch.cat` in Steady-State Decode/Verify:** `StoikovKVCache.update()` uses pre-allocated `_local_buf_k/v` and shared-storage `_unified_k/v` slabs for `q_len <= 16` when `cur_w + q_len <= cap`. Keep `physical_resident_bytes == compressed_bytes`.
5. **No Unbounded History Lists:** Any per-step diagnostics (e.g. `OnlineRegimeChangeController.step_history`) MUST use a bounded `collections.deque(maxlen=...)`.
6. **Hardware Portability (`90%+` Coverage):** Never emit Ampere-only Triton eviction hints (`evict_last`/`evict_first`) when `not profile.supports_eviction_hints` (`sm < 80`, MPS, CPU), and never assume FP64 support on Apple `mps`.

## Hard Security & API Invariants (Do NOT Violate)
1. **No Raw `torch.load`:** Always use `stoikov_kv._security.safe_torch_load(..., weights_only=True)` (`CWE-502`).
2. **No Raw `/tmp` Native Caches:** Always rely on `ensure_secure_triton_cache_dir()` (`0o700` UID-isolated).
3. **Preserve Public Re-Exports:** Keep backward-compatible re-exports in `cache.py` (`controller`, `artifacts`), `calibration.py` (`fallback_model`), and `__init__.py`.
4. **Never Spoof Benchmark Numbers:** Report exact measured GPU clocks/power state and OOD caveats honestly.
