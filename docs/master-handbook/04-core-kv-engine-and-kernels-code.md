# 04 — Core KV Engine & GPU Kernels: AST-Verified Code Reference

> **Navigation:** [Master Index](./README.md) | **Prev:** [03 — Why StoikovKV Is Fast](./03-why-stoikovkv-is-fast.md) | **Next:** [05 — Models, Memory & Security Code](./05-models-memory-and-security-code.md)
> **Scope:** Complete AST-verified symbol tables (100% of classes, methods, and functions with exact line ranges) and verbatim key code snippets for `src/stoikov_kv/__init__.py`, `cache.py`, `controller.py`, `calibration.py`, `elastic_lexico.py`, `triton_kernels.py`, and `matryoshka_spec.py`.

---


## `src/stoikov_kv/__init__.py` (129 lines)
> StoikovKV: FlashAttention-Compatible Hybrid Evict-or-Encode KV Cache.

*(Module exports constants / re-exports only — no standalone classes or functions.)*

---

## `src/stoikov_kv/cache.py` (2908 lines)
> Live Inference Engine for StoikovKV (`stoikov_kv/cache.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_quantize_lowbit_2bit` | def | L209–L236 | `(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Te...` | Packs a `[B, T, 128]` FP16/FP32 vector into KIVI-style 2-bit asymmetric group-quantized format |
| `_dequantize_lowbit_2bit` | def | L239–L259 | `(packed: torch.Tensor, q_min: torch.Tensor, q_scale: torch.Tensor, dtype: torch.dt...` | Unpacks `[B, T, 32]` 2-bit codes + `[B, T, 3]` FP16 `(q_min, q_scale)` back to `[B, T, 128]`. |
| **`class _HeadTierState`** | class | L263–L294 | `(object)` | Physical storage for a single `(layer_idx, kv_head_idx)` historical tier (tokens older than `n_b`). |
| `_ensure_hf_sdpa_compact_mask_support` | def | L305–L365 | `() -> bool` | Wraps HuggingFace's `sdpa_attention_forward` in `ALL_ATTENTION_FUNCTIONS["sdpa"]` |
| **`class StoikovKVCache`** | class | L368–L2908 | `(DynamicCache)` | FlashAttention/SDPA-Compatible Hybrid KV Cache (`StoikovKVCache(DynamicCache)`). |
| `StoikovKVCache.__init__` | method | L391–L646 | `(self, model: Optional[nn.Module] = None, artifacts: Optional[Dict[str, Any]] = No...` | — |
| `StoikovKVCache.set_hikvp_draft_mode` | method | L648–L657 | `(self, enabled: bool) -> None` | Toggles zero-PCIe draft mode on any attached `HiKVPStore` (and `AtlasMemoryBank` store). |
| `StoikovKVCache.set_atlas_bank` | method | L659–L661 | `(self, bank: Optional[Any]) -> None` | Attaches or detaches a persistent `AtlasMemoryBank` for Rectangular Attention. |
| `StoikovKVCache.attach_query_hooks` | method | L663–L738 | `(self, model: nn.Module) -> None` | Registers lightweight forward hooks on each layer's `self_attn.q_proj` to capture live |
| `StoikovKVCache.detach_query_hooks` | method | L740–L748 | `(self) -> None` | Removes all registered `q_proj` forward hooks and clears cached pre-RoPE queries. |
| `StoikovKVCache.hikvp_telemetry` | method | L750–L762 | `(self) -> Dict[str, Any]` | Returns HiKVP offload + AtlasMemoryBank Rectangular Attention telemetry. |
| `StoikovKVCache._get_pre_rope_query_for_layer` | method | L764–L782 | `(self, layer_idx: int, local_k: torch.Tensor, local_pos: Optional[torch.Tensor]) -...` | Returns live pre-RoPE query `[B, H_kv, Q, D]` captured via `attach_query_hooks`, or |
| `StoikovKVCache.set_matryoshka_mode` | method | L784–L799 | `(self, active_atoms: int) -> None` | Sets the number of active sorted dictionary atoms `m` (`1 <= m <= s_budget`) |
| `StoikovKVCache.get_seq_length` | method | L801–L805 | `(self, layer_idx: Optional[int] = 0) -> int` | — |
| `StoikovKVCache.get_mask_sizes` | method | L807–L817 | `(self, query_length: int, layer_idx: int = 0) -> Tuple[int, int]` | Returns the KV cache length and offset for the given layer and query length. |
| `StoikovKVCache.get_query_offset` | method | L819–L820 | `(self, layer_idx: int = 0) -> int` | — |
| `StoikovKVCache.get_max_cache_shape` | method | L822–L823 | `(self, layer_idx: int = 0) -> int` | — |
| `StoikovKVCache.get_max_length` | method | L825–L826 | `(self) -> Optional[int]` | — |
| `StoikovKVCache.get_usable_length` | method | L828–L829 | `(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int` | — |
| `StoikovKVCache.is_initialized` | method | L832–L833 | `(self) -> bool` | — |
| `StoikovKVCache.is_compileable` | method | L836–L837 | `(self) -> bool` | — |
| `StoikovKVCache.is_sliding` | method | L840–L841 | `(self) -> List[bool]` | — |
| `StoikovKVCache.is_linear` | method | L844–L845 | `(self) -> List[bool]` | — |
| `StoikovKVCache.is_croppable` | method | L848–L849 | `(self) -> bool` | — |
| `StoikovKVCache.batch_size` | method | L852–L855 | `(self) -> Optional[int]` | — |
| `StoikovKVCache.__len__` | method | L857–L858 | `(self) -> int` | — |
| `StoikovKVCache.__getitem__` | method | L860–L867 | `(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]` | — |
| `StoikovKVCache.__iter__` | method | L869–L871 | `(self)` | — |
| `StoikovKVCache.reset` | method | L873–L874 | `(self) -> None` | — |
| `StoikovKVCache._apply_batch_index` | method | L877–L933 | `(self, idx: torch.Tensor) -> None` | — |
| `StoikovKVCache.reorder_cache` | method | L935–L936 | `(self, beam_idx: torch.LongTensor) -> None` | — |
| `StoikovKVCache.batch_select_indices` | method | L938–L939 | `(self, indices: torch.Tensor) -> None` | — |
| `StoikovKVCache.batch_repeat_interleave` | method | L941–L946 | `(self, repeats: int) -> None` | — |
| `StoikovKVCache._ensure_rope_table` | method | L949–L966 | `(self, max_pos: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]` | — |
| `StoikovKVCache._rope_rotate` | method | L969–L1001 | `(self, x: torch.Tensor, positions: Optional[torch.Tensor], inverse: bool, force: b...` | Applies (or inverts) standard half-split RoPE to `x` (`[..., T, D]`) at absolute |
| `StoikovKVCache._compute_step_scores_and_controller` | method | L1004–L1193 | `(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, start...` | Computes FlashAttention-compatible write-time directional probe score `I_t` |
| `StoikovKVCache._route_overflow_to_tiers` | method | L1196–L1473 | `(self, layer_idx: int, overflow_k: torch.Tensor, overflow_v: torch.Tensor, overflo...` | Routes tokens aging out of the `n_b = 64` local FP16 window into per-head tiers: |
| `StoikovKVCache._bind_unified_slab` | method | L1476–L1521 | `(self, layer_idx: int, ck_src: torch.Tensor, cv_src: torch.Tensor, local_k: torch....` | Packs historical `ck_src`/`cv_src` (`[B, H_kv, hist_kept, D]`) and the active local decode |
| `StoikovKVCache._get_or_build_lexico_pack` | method | L1524–L1572 | `(self, layer_idx: int, lex_heads: List[int]) -> Optional[Tuple[torch.Tensor, ...]]` | Builds shared-storage 4D `[B, H_lex, T_hist, s]` views over all Lexico heads in `layer_idx` |
| `StoikovKVCache._materialize_layer_kv` | method | L1575–L2100 | `(self, layer_idx: int, dtype: torch.dtype, device: torch.device, q_len: int = 1) -...` | Materializes the rectangular `[batch, num_kv_heads, kv_len, head_dim]` tensor for |
| `StoikovKVCache._ensure_telemetry_fresh` | method | L2102–L2104 | `(self) -> None` | — |
| `StoikovKVCache.fp16_bytes` | method | L2107–L2109 | `(self) -> int` | — |
| `StoikovKVCache.compressed_bytes` | method | L2112–L2114 | `(self) -> int` | — |
| `StoikovKVCache.physical_resident_bytes` | method | L2117–L2119 | `(self) -> int` | — |
| `StoikovKVCache.raw_tensor_bytes` | method | L2122–L2124 | `(self) -> int` | — |
| `StoikovKVCache.raw_fp16_tensor_bytes` | method | L2127–L2129 | `(self) -> int` | — |
| `StoikovKVCache.dictionary_bytes` | method | L2132–L2134 | `(self) -> int` | — |
| `StoikovKVCache.per_tier_token_counts` | method | L2137–L2139 | `(self) -> Dict[str, int]` | — |
| `StoikovKVCache._refresh_telemetry` | method | L2142–L2320 | `(self) -> None` | Recomputes exact physical byte telemetry and per-tier token counts across all layers. |
| `StoikovKVCache._materialize_pending_slab_scores` | method | L2323–L2361 | `(self, layer_idx: int) -> None` | Evaluates write-time importance scores in one batched GPU kernel call for any staged |
| `StoikovKVCache._ensure_local_slab` | method | L2364–L2391 | `(self, layer_idx: int, bsz: int, n_kv: int, d_head: int, dtype: torch.dtype, devic...` | — |
| `StoikovKVCache._flush_all_pending_overflow` | method | L2394–L2446 | `(self) -> None` | Flushes any staged decode tokens above `n_b` down to exact `n_b` across all layers. |
| `StoikovKVCache.update` | method | L2449–L2699 | `(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache...` | Updates the hybrid StoikovKV cache for `layer_idx` with incoming `key_states` and |
| `StoikovKVCache.crop` | method | L2702–L2855 | `(self, max_length: int) -> None` | Rolls back the KV cache to `max_length` tokens across all layers and tiers. |
| `StoikovKVCache.get_telemetry_summary` | method | L2857–L2908 | `(self) -> Dict[str, Any]` | Returns a dictionary of memory and routing telemetry metrics. |

### Verbatim Key Code Snippets

#### `StoikovKVCache._bind_unified_slab` (`src/stoikov_kv/cache.py`, L1476–L1521)
```python
    def _bind_unified_slab(
        self,
        layer_idx: int,
        ck_src: torch.Tensor,
        cv_src: torch.Tensor,
        local_k: torch.Tensor,
        local_v: torch.Tensor,
        is_h2o: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Packs historical `ck_src`/`cv_src` (`[B, H_kv, hist_kept, D]`) and the active local decode
        slab (`cap = n_b + _decode_flush_stride`) into a single contiguous buffer so 1-token decode
        steps return an O(1) slice `uk[:, :, :hist_kept + win_len, :]` with zero `torch.cat` and
        zero duplicate VRAM (`st.h2o_k`/`st.fp16_k` and `_local_buf_k` share storage).
        """
        bsz, n_kv, hist_kept, d_head = ck_src.shape
        win_len = int(local_k.shape[-2])
        cap = self.n_b + self._decode_flush_stride
        if win_len > cap or hist_kept <= 0:
            return ck_src, cv_src
        with torch.inference_mode(False):
            uk = torch.empty((bsz, n_kv, hist_kept + cap, d_head), dtype=ck_src.dtype, device=ck_src.device)
            uv = torch.empty((bsz, n_kv, hist_kept + cap, d_head), dtype=cv_src.dtype, device=cv_src.device)
        uk[:, :, :hist_kept, :].copy_(ck_src)
        uv[:, :, :hist_kept, :].copy_(cv_src)
        uk[:, :, hist_kept : hist_kept + win_len, :].copy_(local_k)
        uv[:, :, hist_kept : hist_kept + win_len, :].copy_(local_v)
        ck_view = uk[:, :, :hist_kept, :]
        cv_view = uv[:, :, :hist_kept, :]
        for h_i in range(n_kv):
            if is_h2o:
                self._tiers[layer_idx][h_i].h2o_k = ck_view[:, h_i]
                self._tiers[layer_idx][h_i].h2o_v = cv_view[:, h_i]
            else:
                self._tiers[layer_idx][h_i].fp16_k = ck_view[:, h_i]
                self._tiers[layer_idx][h_i].fp16_v = cv_view[:, h_i]
        self._layer_compact_k[layer_idx] = ck_view
        self._layer_compact_v[layer_idx] = cv_view
        self._local_buf_k[layer_idx] = uk[:, :, hist_kept : hist_kept + cap, :]
        self._local_buf_v[layer_idx] = uv[:, :, hist_kept : hist_kept + cap, :]
        self._local_k[layer_idx] = uk[:, :, hist_kept : hist_kept + win_len, :]
        self._local_v[layer_idx] = uv[:, :, hist_kept : hist_kept + win_len, :]
        self._unified_k[layer_idx] = uk
        self._unified_v[layer_idx] = uv
        self._unified_hist_len[layer_idx] = hist_kept
        return ck_view, cv_view
```

#### `StoikovKVCache.update` (`src/stoikov_kv/cache.py`, L2449–L2699)
```python
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the hybrid StoikovKV cache for `layer_idx` with incoming `key_states` and
        `value_states` (`[batch, num_kv_heads, q_len, head_dim]`) and returns materialized
        `(key_states_full, value_states_full)` for SDPA / FlashAttention.
        """
        bsz, n_kv, q_len, d_head = key_states.shape
        start_pos = self._layer_seq_len[layer_idx]
        new_seq_len = start_pos + q_len
        self._layer_seq_len[layer_idx] = new_seq_len
        if layer_idx == 0:
            self._seen_tokens = new_seq_len

        # 1. Fast deferred batch-scoring check for 1-token slab decode:
        # On layers that do not drive the Layer-0 HMM controller, staging K/V in the slab and
        # computing write-time scores in ONE 64-token Tensor Core `tl.dot` call upon flush/decay/crop
        # produces identical scores while cutting 64 * L kernel launches down to L.
        cap = self.n_b + self._decode_flush_stride
        cur_lk = self._local_k[layer_idx]
        cur_w = int(cur_lk.shape[-2]) if cur_lk is not None else 0
        layer0_stride_due = (
            layer_idx == 0
            and self.controller.enable_hmm_decay
            and (((start_pos // 16) != (new_seq_len // 16)) or (cur_w + q_len) >= cap)
        )
        defer_slab_score = (
            q_len <= 16
            and cur_w + q_len <= cap
            and self.policy_mode != "snapkv"
            and self.controller_fn is None
            and (not layer0_stride_due)
            and can_use_triton(key_states)
        )
        if defer_slab_score:
            new_scores = None
            if layer_idx == 0:
                beta_t = self.controller.beta_stationary if self.controller.enable_hmm_decay else 1.0
                self.controller.last_beta_t = float(beta_t)
                keep_ratio = self.controller.compute_dynamic_keep_ratio(new_seq_len)
                s_budget = self.s_budget
            else:
                beta_t = float(self.controller.last_beta_t)
                keep_ratio = float(
                    self.controller.last_keep_ratio
                    if self.controller.enable_stoikov_control
                    else self.keep_ratio
                )
                s_budget = self.s_budget
        else:
    # ... (196 more lines; see L2449-L2699)
```

> **Bounded Prefill Decay Floor & Anchor Shield (`src/stoikov_kv/cache.py`, L1256–L1264):** Inside `_compress_peaked_head`, prefill age weighting uses a length-adaptive scale `decay_scale = max(16.0, float(n_over) / 4.0)` with a hard floor `min=0.35` plus an Anchor Shield (`score >= 60.0`) so early-document entities in `ROLE_PEAKED_H2O` heads never underflow during long single-turn prefills (closing `Qwen2.5-7B` `multi_fact_qa` from `43.8%` to **`100.0%`**). See [Handbook 07 — Stochastic Control & Hierarchical Memory](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md).

#### `StoikovKVCache.crop` (`src/stoikov_kv/cache.py`, L2702–L2855)
```python
    def crop(self, max_length: int) -> None:
        """
        Rolls back the KV cache to `max_length` tokens across all layers and tiers.
        Used by Matryoshka speculative decoding to discard rejected draft tokens cleanly.
        """
        cur_len = self.get_seq_length(0)
        if max_length < 0:
            max_length = cur_len - abs(max_length)
        max_length = max(0, int(max_length))
        if cur_len <= max_length:
            return

        self._seen_tokens = max_length
        if max_length == 0 and self.hikvp_store is not None:
            self.hikvp_store.crop(0)
        for l_idx in range(self.num_layers):
            l_cur = self._layer_seq_len[l_idx]
            if l_cur <= max_length:
                continue
            lk_cur = self._local_k[l_idx]
            bk_cur = self._local_buf_k[l_idx]
            if max_length > 0 and lk_cur is not None and bk_cur is not None and bk_cur.shape[0] == lk_cur.shape[0]:
                cur_w = int(lk_cur.shape[-2])
                cur_hist_floor = l_cur - cur_w
                if max_length >= cur_hist_floor:
                    # O(1) zero-alloc in-slab rollback: preserves _local_buf, _unified_k/v & _layer_lex_pack!
                    new_w = max_length - cur_hist_floor
                    self._layer_seq_len[l_idx] = max_length
                    self._local_k[l_idx] = bk_cur[:, :, :new_w, :]
                    self._local_v[l_idx] = self._local_buf_v[l_idx][:, :, :new_w, :]
                    self._local_scores[l_idx] = self._local_buf_sc[l_idx][:, :, :new_w]
                    self._local_positions[l_idx] = self._local_buf_pos[l_idx][:new_w]
                    self._slab_scored_len[l_idx] = min(self._slab_scored_len[l_idx], new_w)
                    self._slab_next_pos[l_idx] = max_length
                    continue
            if max_length > 0:
                self._materialize_pending_slab_scores(l_idx)
            self._layer_seq_len[l_idx] = max_length
            self._local_buf_k[l_idx] = None
            self._local_buf_v[l_idx] = None
            self._local_buf_sc[l_idx] = None
            self._local_buf_pos[l_idx] = None
            self._slab_next_pos[l_idx] = -1
            self._slab_scored_len[l_idx] = 0
            self._layer_compact_k[l_idx] = None
            self._layer_compact_v[l_idx] = None
            self._unified_k[l_idx] = None
            self._unified_v[l_idx] = None
            self._layer_lex_pack[l_idx] = None

            if max_length == 0:
                self._local_k[l_idx] = None
                self._local_v[l_idx] = None
                self._local_scores[l_idx] = None
                self._local_positions[l_idx] = None
    # ... (99 more lines; see L2702-L2855)
```

---

## `src/stoikov_kv/controller.py` (241 lines)
> Online Quantitative Microstructure & Regime-Change Controller (`stoikov_kv/controller.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `stoikov_control_step` | def | L25–L41 | `(inventory_q: float, sigma_sq: float, gamma_risk: float = 0.5, kappa_arrival: floa...` | Exact Avellaneda-Stoikov (2008) reservation skew & optimal half-spread: |
| **`class OnlineRegimeChangeController`** | class | L45–L237 | `(object)` | Online Avellaneda-Stoikov Inventory & Regime-Change Controller for StoikovKV |
| `OnlineRegimeChangeController.__post_init__` | method | L90–L92 | `(self) -> None` | — |
| `OnlineRegimeChangeController.reset` | method | L94–L109 | `(self) -> None` | — |
| `OnlineRegimeChangeController.compute_dynamic_keep_ratio` | method | L111–L150 | `(self, seq_len: int) -> float` | Evaluates the Avellaneda-Stoikov + Hawkes + GLFT/Almgren-Chriss retention ratio `keep_ratio_t`: |
| `OnlineRegimeChangeController._update_drift_and_microstructure` | method | L152–L204 | `(self, feat: torch.Tensor, min_dev_floor: float = 0.04) -> float` | Updates spherical EMA centroid, directional VPIN toxicity, and Hawkes arrival `kappa_t`. |
| `OnlineRegimeChangeController.observe_and_query` | method | L207–L237 | `(self, proj_energy: torch.Tensor, seq_len: int) -> Tuple[float, float, int]` | Observes normalized query-subspace projection energy `proj_energy` (`[r]` or `[H, r]`) |

### Verbatim Key Code Snippets

#### `stoikov_control_step` (`src/stoikov_kv/controller.py`, L25–L41)
```python
def stoikov_control_step(
    inventory_q: float,
    sigma_sq: float,
    gamma_risk: float = 0.5,
    kappa_arrival: float = 1.5,
) -> Tuple[float, float]:
    """
    Exact Avellaneda-Stoikov (2008) reservation skew & optimal half-spread:
        skew = q_t * gamma * sigma_t^2
        delta* = 0.5 * gamma * sigma_t^2 + (1 / gamma) * ln(1 + gamma / kappa)
    """
    g = max(float(gamma_risk), 1e-4)
    k = max(float(kappa_arrival), 1e-4)
    s2 = max(float(sigma_sq), 0.0)
    skew = float(inventory_q) * g * s2
    half_spread = 0.5 * g * s2 + (1.0 / g) * math.log(1.0 + g / k)
    return skew, half_spread
```

#### `OnlineRegimeChangeController.compute_dynamic_keep_ratio` (`src/stoikov_kv/controller.py`, L111–L150)
```python
    def compute_dynamic_keep_ratio(self, seq_len: int) -> float:
        """
        Evaluates the Avellaneda-Stoikov + Hawkes + GLFT/Almgren-Chriss retention ratio `keep_ratio_t`:
        - Hawkes (1971) self-exciting arrival `kappa_t >= kappa_0` narrows `delta_t*`, yielding a
          non-negative liquidity rebate `Delta_delta_t = delta*(kappa_0) - delta*(kappa_t) >= 0`
          that expands admission during dense entity/topic bursts.
        - Almgren-Chriss (2001) convex overload urgency `sinh(2*q_t)/sinh(2)` + optional GLFT (2013)
          terminal barrier `max_h2o_tokens` enforce VRAM tightening when `q_t > 0` even as `sigma_t^2 -> 0`.
        """
        if not self.enable_stoikov_control:
            self.last_keep_ratio = self.keep_ratio
            return self.keep_ratio
        target = float(max(128, self.inventory_target_tokens))
        q_t = max(-1.0, min(1.0, (float(seq_len) - target) / target))
        sigma_sq = float(self.ema_dev * self.ema_dev)
        eff_kappa = max(float(self.kappa_arrival), float(self.last_kappa_t))
        skew, half_spread = stoikov_control_step(
            q_t, sigma_sq, gamma_risk=self.gamma_risk, kappa_arrival=eff_kappa
        )
        _, half_spread_0 = stoikov_control_step(
            q_t, sigma_sq, gamma_risk=self.gamma_risk, kappa_arrival=self.kappa_arrival
        )
        liq_rebate = max(0.0, half_spread_0 - half_spread)
        self.last_inventory_q = q_t
        self.last_reservation_skew = skew
        self.last_half_spread = half_spread
        self.last_liquidity_rebate = liq_rebate

        k0 = float(self.keep_ratio)
        if q_t < 0.0:
            bonus = -0.35 * q_t * math.tanh(half_spread_0) - skew + 0.12 * liq_rebate
            k_dyn = max(k0, min(min(0.55, 3.0 * k0), k0 + bonus))
        else:
            q_ac = (math.sinh(2.0 * q_t) / math.sinh(2.0)) if q_t > 0.0 else 0.0
            carry_skew = skew + 0.35 * k0 * q_ac
            k_dyn = max(max(0.08, 0.65 * k0), min(k0, k0 - carry_skew + 0.12 * liq_rebate))
            if self.max_h2o_tokens > 0 and seq_len > 0:
                k_dyn = min(k_dyn, float(self.max_h2o_tokens) / float(seq_len))
        self.last_keep_ratio = float(k_dyn)
        return self.last_keep_ratio
```

#### `OnlineRegimeChangeController._update_drift_and_microstructure` (`src/stoikov_kv/controller.py`, L152–L204)
```python
    def _update_drift_and_microstructure(self, feat: torch.Tensor, min_dev_floor: float = 0.04) -> float:
        """Updates spherical EMA centroid, directional VPIN toxicity, and Hawkes arrival `kappa_t`."""
        feat_cpu = F.normalize(feat.detach().to(device="cpu", dtype=torch.float32).flatten(), p=2.0, dim=0, eps=1e-8)
        if self.ema_centroid is None or self.ema_centroid.shape != feat_cpu.shape or self.ema_centroid.device.type != "cpu":
            self.ema_centroid = feat_cpu.clone()
            self.ema_signed_drift = None
            self.ema_abs_step = 0.0
            self.last_z_score = 0.0
            self.last_vpin = 0.0
            self.last_kappa_t = self.kappa_arrival
            return self.beta_stationary

        delta_vec = feat_cpu - self.ema_centroid
        diff = float(torch.linalg.vector_norm(delta_vec, ord=2).item())
        z_score = diff / max(self.ema_dev, 1e-4)
        self.last_z_score = z_score

        if self.ema_signed_drift is None or self.ema_signed_drift.shape != delta_vec.shape:
            self.ema_signed_drift = delta_vec.clone()
            self.ema_abs_step = max(diff, 1e-6)
        else:
            self.ema_signed_drift = (
                (1.0 - self.ema_alpha) * self.ema_signed_drift + self.ema_alpha * delta_vec
            )
            self.ema_abs_step = (1.0 - self.ema_alpha) * self.ema_abs_step + self.ema_alpha * diff

        vpin_t = float(torch.linalg.vector_norm(self.ema_signed_drift, ord=2).item()) / max(
            self.ema_abs_step, 1e-6
        )
        self.last_vpin = min(1.0, vpin_t)

        shock_t = min(3.0, max(0.0, z_score - 1.0)) * max(0.25, self.last_vpin)
        self.last_kappa_t = (
            self.kappa_arrival
            + (self.last_kappa_t - self.kappa_arrival) * math.exp(-self.hawkes_beta)
            + self.hawkes_alpha * shock_t
        )

        self.ema_centroid = F.normalize(
            (1.0 - self.ema_alpha) * self.ema_centroid + self.ema_alpha * feat_cpu,
            p=2.0,
            dim=0,
            eps=1e-8,
        )
        self.ema_dev = (1.0 - self.ema_alpha) * self.ema_dev + self.ema_alpha * max(diff, min_dev_floor)

        is_toxic_shift = (z_score > self.shift_z_threshold) and (
            self.last_vpin >= self.vpin_threshold or z_score > 2.2 * self.shift_z_threshold
        )
        if is_toxic_shift:
            self.shift_events += 1
            return self.beta_shift
        return self.beta_stationary
```

---

## `src/stoikov_kv/calibration.py` (2318 lines)
> Offline Calibration, Query-Subspace SVD, Head Role Profiler, and Dictionary Learning

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_rotate_half` | def | L219–L223 | `(x: torch.Tensor) -> torch.Tensor` | Rotates half the hidden dims of the input for Rotary Position Embeddings (RoPE). |
| `_compute_rope_cos_sin` | def | L226–L242 | `(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, rope_theta...` | Computes standard RoPE `(cos, sin)` tensors of shape `[1, 1, seq_len, head_dim]`. |
| `_apply_rotary_pos_emb` | def | L245–L277 | `(q: torch.Tensor, k_or_cos: torch.Tensor, cos_or_sin: torch.Tensor, sin: Optional[...` | Applies Rotary Position Embedding either to a single tensor `_apply_rotary_pos_emb(x, cos, sin)` |
| `_repeat_kv` | def | L280–L291 | `(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor` | Maps GQA KV heads `[batch, num_kv_heads, seq_len, head_dim]` to query head granularity |
| `_ensure_local_qwen_checkpoint_metadata` | def | L307–L406 | `(model_dir: str) -> None` | If `model_dir` is a local directory containing `model-*-of-*.safetensors` shards |
| `load_model_and_tokenizer` | def | L409–L596 | `(model_name: str = 'Qwen/Qwen2.5-1.5B-Instruct', device: Optional[str] = None, dty...` | Loads a deterministic structured fallback by default.  Set |
| `_inspect_model_architecture` | def | L604–L701 | `(model: nn.Module, r_subspace: int = 16, dict_atoms: int = 1024) -> Dict[str, Any]` | Inspects `model` before registering hooks or assuming tensor shapes. |
| `score_write_time` | def | L709–L773 | `(K: torch.Tensor, V: torch.Tensor, U_Q: torch.Tensor, sink_tokens: int = 4, sink_b...` | Write-Time Query-Subspace Importance Probe: |
| `score_tokens_write_time` | def | L776–L789 | `(K: torch.Tensor, V: torch.Tensor, U_Q: torch.Tensor, sink_tokens: int = 4, sink_b...` | Aggregates per-KV-head write-time importance scores `score_write_time(K, V, U_Q)` across |
| `reduce_attention_to_kv_heads` | def | L792–L847 | `(attn: torch.Tensor, num_kv_heads: int, q_per_kv: Optional[int] = None, attention_...` | Reduces a 4D attention tensor `[batch, num_q_heads, query_tokens, key_tokens]` over the |
| `_compute_spearman_and_recall` | def | L850–L878 | `(pred_1d: np.ndarray, ref_1d: np.ndarray, top_ratio: float = 0.2) -> Tuple[Optiona...` | Computes Spearman rank correlation and Recall@top_ratio with deterministic tie-breaking. |
| `evaluate_write_time_probe` | def | L881–L1032 | `(K_list: Union[Sequence[torch.Tensor], torch.Tensor], V_list: Union[Sequence[torch...` | Evaluates the Write-Time Subspace Probe against attention-derived key importance scores. |
| `_train_layer_dictionary` | def | L1040–L1173 | `(kv_vectors: torch.Tensor, n_atoms: int = 1024, adam_steps: int = 120, sparsity_s:...` | Trains a unit-column-norm Universal Dictionary `D` of shape `[head_dim, n_atoms]` |
| `_find_needle_token_indices` | def | L1176–L1216 | `(input_ids_1d: torch.Tensor, tokenizer: Any, passkey: str = '94812') -> List[int]` | Locates the token indices corresponding to the buried in-context occurrence |
| `_compute_streaming_layer_attention_stats` | def | L1225–L1324 | `(q_rope: torch.Tensor, k_rope: torch.Tensor, num_kv_heads: int, q_per_kv: int, att...` | Computes exact causal attention statistics per layer directly from post-RoPE |
| `calibrate_model` | def | L1327–L1928 | `(model: nn.Module, tokenizer: Any, save_path: str = 'calibrated_artifacts.pt', r_s...` | Runs offline StoikovKV calibration on `model` and evaluates the query-subspace probe on held-out prompts. |
| `evaluate_compressed_cache_passkey` | def | L1931–L2313 | `(model: nn.Module, tokenizer: Any, artifacts: Dict[str, Any], codec: Optional[Any]...` | Executes end-to-end compressed-cache forward passes on Needle-in-a-Haystack passkey prompts |

### Verbatim Key Code Snippets

#### `score_write_time` (`src/stoikov_kv/calibration.py`, L709–L773)
```python
def score_write_time(
    K: torch.Tensor,
    V: torch.Tensor,
    U_Q: torch.Tensor,
    sink_tokens: int = 4,
    sink_bonus: float = 100.0,
) -> torch.Tensor:
    """
    Write-Time Query-Subspace Importance Probe:
        I_t = ||K_t @ U_Q||_2 * ||V_t||_2 + sink_bonus * 1_{t < sink_tokens}

    Tensor Dimensions & Mapping:
        - `K`: `[batch, num_kv_heads, seq_len, head_dim]` or `[num_kv_heads, seq_len, head_dim]`
        - `V`: `[batch, num_kv_heads, seq_len, head_dim]` or `[num_kv_heads, seq_len, head_dim]`
        - `U_Q`: `[num_kv_heads, head_dim, r]` or `[1, num_kv_heads, head_dim, r]`
          (each KV head `h` has an orthonormal basis `U_Q[h]` of shape `[head_dim, r]`
          aggregating all `q_per_kv` query heads in GQA group `h`).
        - Matrix product `K @ U_Q` projects each key vector `K[..., t, :]` (`1 x head_dim`)
          onto the `r` orthonormal columns of `U_Q`, yielding shape `[..., seq_len, r]`.
        - Euclidean norm `||K_t @ U_Q||_2` along `dim=-1` is multiplied elementwise by `||V_t||_2`,
          returning `I_t` of shape `[batch, num_kv_heads, seq_len]` or `[num_kv_heads, seq_len]`.

    Args:
        K: Key tensor (post-RoPE representation matching `U_Q`).
        V: Value tensor of shape matching `K`.
        U_Q: Orthonormal query subspace basis tensor.
        sink_tokens: Number of initial token positions receiving the sink gate (set `0` for raw probe).
        sink_bonus: Additive bonus for initial sink tokens (set `0.0` for raw probe).
    """
    if K.shape != V.shape:
        raise ValueError(f"K shape {tuple(K.shape)} must match V shape {tuple(V.shape)}.")
    if K.dim() not in (3, 4):
        raise ValueError(f"Expected 3D or 4D K/V tensors, got {K.dim()}D.")

    k_fp32 = K.to(torch.float32)
    v_fp32 = V.to(torch.float32)
    u_fp32 = U_Q.to(torch.float32)

    if k_fp32.dim() == 4 and u_fp32.dim() == 3:
        u_fp32 = u_fp32.unsqueeze(0)
    elif k_fp32.dim() == 3 and u_fp32.dim() == 4 and u_fp32.shape[0] == 1:
        u_fp32 = u_fp32.squeeze(0)

    if k_fp32.shape[-1] != u_fp32.shape[-2]:
        raise ValueError(
            f"Incompatible head_dim between K ({k_fp32.shape[-1]}) and U_Q ({u_fp32.shape[-2]})."
        )

    k_proj = torch.matmul(k_fp32, u_fp32)  # [..., seq_len, r]
    v_norm = torch.norm(v_fp32, p=2, dim=-1)
    if float(v_norm.mean().item()) > 4.0:
        dir_gate = F.softplus(k_proj[..., 0])
        proj_norm = torch.norm(F.relu(k_proj), p=2, dim=-1)
        v_factor = torch.where(v_norm > 0, v_norm.clamp(min=1e-6).sqrt(), torch.zeros_like(v_norm))
        I_t = dir_gate * (1.0 + 0.25 * proj_norm) * v_factor
    # ... (10 more lines; see L709-L773)
```

#### `reduce_attention_to_kv_heads` (`src/stoikov_kv/calibration.py`, L792–L847)
```python
def reduce_attention_to_kv_heads(
    attn: torch.Tensor,
    num_kv_heads: int,
    q_per_kv: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    normalize_by_exposure: bool = True,
    normalize_by_opportunity: Optional[bool] = None,
) -> torch.Tensor:
    """
    Reduces a 4D attention tensor `[batch, num_q_heads, query_tokens, key_tokens]` over the
    **query-token dimension** (`dim=-2`) to compute attention received per key token, and
    aggregates query heads within each GQA group (`num_q_heads = num_kv_heads * q_per_kv`)
    by averaging across the `q_per_kv` query heads sharing each KV head.

    Args:
        attn: Attention weights `[batch, num_q_heads, q_len, k_len]`.
        num_kv_heads: Number of KV heads.
        q_per_kv: Optional number of query heads per KV head (`num_q_heads // num_kv_heads`).
        attention_mask: Optional `[batch, q_len]` mask (`1` = valid token, `0` = padding).
        normalize_by_exposure: If True, divides cumulative attention received by key `t`
            by the number of valid causal query rows `(valid_q_len - t)` that can attend to `t`,
            producing the mean causal attention received per key position (preventing position bias
            from dominating non-sink comparisons).
        normalize_by_opportunity: Optional alias for `normalize_by_exposure`.

    Returns:
        Tensor of shape `[batch, num_kv_heads, k_len]` in `torch.float32`.
    """
    if normalize_by_opportunity is not None:
        normalize_by_exposure = bool(normalize_by_opportunity)
    bsz, num_q_heads, q_len, k_len = attn.shape
    if q_per_kv is None:
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
            )
        q_per_kv = num_q_heads // num_kv_heads
    attn_f = attn.to(torch.float32)

    if attention_mask is not None:
        valid_q = (attention_mask[:, :q_len] != 0).to(torch.float32)  # [bsz, q_len]
        valid_k = (attention_mask[:, :k_len] != 0).to(torch.float32)  # [bsz, k_len]
        attn_f = attn_f * valid_q[:, None, :, None] * valid_k[:, None, None, :]

    # Sum over query-token dimension (dim=-2) -> attention received by each key token
    key_received_q = attn_f.sum(dim=-2)  # [bsz, num_q_heads, k_len]

    if normalize_by_exposure and q_len == k_len:
        # Number of causal queries i >= j that can attend to key j
        idx = torch.arange(k_len, device=attn.device, dtype=torch.float32)
        exposure = (float(k_len) - idx).clamp(min=1.0).view(1, 1, k_len)
        key_received_q = key_received_q / exposure

    # Aggregate across the q_per_kv query heads mapped to each KV head
    key_received_kv = key_received_q.view(bsz, num_kv_heads, q_per_kv, k_len).mean(dim=2)
    # ... (1 more lines; see L792-L847)
```

#### `calibrate_model` (`src/stoikov_kv/calibration.py`, L1327–L1928)
```python
def calibrate_model(
    model: nn.Module,
    tokenizer: Any,
    save_path: str = "calibrated_artifacts.pt",
    r_subspace: int = 16,
    subspace_rank: Optional[int] = None,
    dict_atoms: int = 1024,
    dict_steps: int = 60,
    ridge_lambda: float = 0.1,
    sink_tokens: int = 4,
    sink_bonus: float = 100.0,
    max_seq_len: int = 512,
    seed: int = 42,
    calibration_prompts: Optional[Sequence[str]] = None,
    needle_prompts: Optional[Sequence[str]] = None,
    heldout_prompts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Runs offline StoikovKV calibration on `model` and evaluates the query-subspace probe on held-out prompts.

    Preserves the public entrypoint `calibrate_model(model, tokenizer, save_path="calibrated_artifacts.pt")`
    and saves `{"U_Q", "head_roles", "D", "W_ridge", "head_entropy", ...}` to `save_path`.
    """
    if subspace_rank is not None:
        r_subspace = int(subspace_rank)
    torch.manual_seed(seed)
    np.random.seed(seed)

    arch = _inspect_model_architecture(model, r_subspace=r_subspace, dict_atoms=dict_atoms)
    num_layers: int = arch["num_layers"]
    num_q_heads: int = arch["num_q_heads"]
    num_kv_heads: int = arch["num_kv_heads"]
    q_per_kv: int = arch["q_per_kv"]
    head_dim: int = arch["head_dim"]
    rope_theta: float = arch["rope_theta"]
    layers_module = arch["layers_module"]

    was_training = model.training
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype

    # Save and temporarily adjust attention backend if needed for output_attentions=True
    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    orig_output_attn = getattr(model.config, "output_attentions", None)

    calib_list = list(calibration_prompts) if calibration_prompts is not None else list(CALIBRATION_PROMPTS)
    needle_list = list(needle_prompts) if needle_prompts is not None else list(NEEDLE_PROMPTS)
    eval_list = list(heldout_prompts) if heldout_prompts is not None else list(HELDOUT_EVAL_PROMPTS)
    if len(calib_list) == 0:
        raise ValueError("calibration_prompts must contain at least one prompt.")

    print(
        f"[StoikovKV Calibration] Model={arch['model_id']} | "
        f"Layers={num_layers} | Q_Heads={num_q_heads} | KV_Heads={num_kv_heads} "
        f"(q_per_kv={q_per_kv}) | head_dim={head_dim} | device={device} ({model_dtype})"
    # ... (547 more lines; see L1327-L1928)
```

---

## `src/stoikov_kv/elastic_lexico.py` (1131 lines)
> Fast 1-Step Ridge-Projection Sparse KV Codec, Sequential OMP Baseline,

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class QuantizedInt8Values`** | class | L49–L120 | `(torch.Tensor)` | A `torch.int8` Tensor subclass representing quantized sparse coefficients in `[-127, 127]` |
| `QuantizedInt8Values.__new__` | method | L60–L71 | `(cls, int8_data: torch.Tensor, scale: torch.Tensor, debiased_norm_scale: Optional[...` | — |
| `QuantizedInt8Values.__getitem__` | method | L73–L95 | `(self, item: Any) -> 'QuantizedInt8Values' \| torch.Tensor` | — |
| `QuantizedInt8Values.num_atoms` | method | L98–L99 | `(self) -> int` | — |
| `QuantizedInt8Values.bytes_per_vector` | method | L102–L107 | `(self) -> int` | Logical serialized payload per vector in the fixed-sparsity top-s format: |
| `QuantizedInt8Values.total_bytes` | method | L110–L115 | `(self) -> int` | Total logical serialized payload bytes across all encoded vectors. |
| `QuantizedInt8Values.dequantize` | method | L117–L120 | `(self, dtype: torch.dtype = torch.float16) -> torch.Tensor` | Reconstructs floating-point coefficients `q_int8.to(dtype) * scale.to(dtype)`. |
| `quantize_sorted_atoms` | def | L123–L149 | `(y_sorted: torch.Tensor, validate_finite: bool = True) -> QuantizedInt8Values` | Symmetric per-vector int8 quantizer for sorted sparse atom coefficients `y_sorted` (`[..., s]`): |
| `compute_break_even_length` | def | L152–L211 | `(head_dim: int, M_adapt: int, s_univ: float, s_adapt: float, atom_dtype_bytes: int...` | Audited Break-Even Context Length Calculation: |
| **`class ElasticLexicoCodec`** | class | L214–L1131 | `(object)` | Sparse Dictionary KV Codec supporting: |
| `ElasticLexicoCodec.__init__` | method | L224–L288 | `(self, D: torch.Tensor, W_ridge: Optional[torch.Tensor] = None, ridge_lambda: floa...` | — |
| `ElasticLexicoCodec.from_artifacts` | method | L291–L310 | `(cls, artifacts_or_path: Union[str, Dict[str, Any]] = 'calibrated_artifacts.pt', d...` | Loads `ElasticLexicoCodec` from `calibrated_artifacts.pt` or an artifacts dictionary. |
| `ElasticLexicoCodec.logical_payload_bytes_per_vector` | method | L313–L321 | `(s: int) -> int` | Logical serialized payload size for a fixed-sparsity top-`s` record: |
| `ElasticLexicoCodec.csr_bytes_per_vector` | method | L324–L326 | `(s: int) -> int` | Backward-compatible alias for `logical_payload_bytes_per_vector(s)`. |
| `ElasticLexicoCodec.memory_accounting` | method | L328–L382 | `(self, indices: torch.Tensor, values: QuantizedInt8Values) -> Dict[str, Any]` | Explicitly separates logical serialized payload bytes from PyTorch tensor buffer bytes |
| `ElasticLexicoCodec.evaluate_reconstruction` | method | L385–L405 | `(X: torch.Tensor, X_hat: torch.Tensor) -> Dict[str, float]` | Computes reconstruction quality metrics between `X` and `X_hat`: |
| `ElasticLexicoCodec._validate_encode_inputs` | method | L407–L425 | `(self, X: torch.Tensor, layer_idx: int, s: int, validate_finite: bool = True) -> None` | — |
| `ElasticLexicoCodec._raw_reconstruct` | method | L427–L455 | `(self, indices: torch.Tensor, float_values: torch.Tensor, layer_idx: int) -> torch...` | Vectorized reconstruction `sum_{j=1}^m values[..., j] * D[layer_idx, :, indices[..., j]]`. |
| `ElasticLexicoCodec.encode` | method | L457–L541 | `(self, X: torch.Tensor, layer_idx: int = 0, s: int = 16, lambda1: float = 0.04, no...` | Fast 1-Step Approximate Ridge + Soft-Thresholding Sparse Encoder: |
| `ElasticLexicoCodec.speculative_encode` | method | L544–L654 | `(self, X: torch.Tensor, layer_idx: int = 0, s: int = 16, lambda1: float = 0.04, re...` | Speculative Two-Stage Sparse Encoder with Exact Residual Gating: |
| `ElasticLexicoCodec.omp_encode` | method | L656–L730 | `(self, X: torch.Tensor, layer_idx: int = 0, s: int = 16, norm_rescale: bool = True...` | Sequential Greedy Orthogonal Matching Pursuit (OMP) Baseline at Matched Sparsity `s`: |
| `ElasticLexicoCodec.iterative_elasticnet_encode` | method | L732–L818 | `(self, X: torch.Tensor, layer_idx: int = 0, s: int = 16, lambda1: float = 0.04, la...` | Trusted Iterative FISTA (Fast Iterative Shrinkage-Thresholding) ElasticNet Reference Solver: |
| `ElasticLexicoCodec.decode` | method | L820–L914 | `(self, indices: torch.Tensor, values: Union[QuantizedInt8Values, Tuple[torch.Tenso...` | Full and Nested Partial Sparse Decoder: |
| `ElasticLexicoCodec.adapt_online_atoms` | method | L916–L1129 | `(self, X: torch.Tensor, X_hat: Optional[torch.Tensor] = None, M_adapt: int = 64, l...` | Online Residual Dictionary Adaptation with Strict Held-Out Evaluation: |

### Verbatim Key Code Snippets

#### `ElasticLexicoCodec.encode` (`src/stoikov_kv/elastic_lexico.py`, L457–L541)
```python
    def encode(
        self,
        X: torch.Tensor,
        layer_idx: int = 0,
        s: int = 16,
        lambda1: float = 0.04,
        norm_rescale: bool = True,
        validate_finite: bool = True,
    ) -> Tuple[torch.Tensor, QuantizedInt8Values]:
        """
        Fast 1-Step Approximate Ridge + Soft-Thresholding Sparse Encoder:
          1. Computes `Z = X_scaled @ W_ridge[layer_idx].T` (`[..., n_atoms]`).
          2. Applies elementwise soft-thresholding `Y = sign(Z) * relu(|Z| - lambda1)`.
          3. Selects top-`s` coefficients by magnitude `|Y|`, sorted in descending order
             `|y_(1)| >= |y_(2)| >= ... >= |y_(s)|`.
          4. Applies 1-step inner-product refinement on the selected support and optional
             norm rescaling (`norm_rescale=True`) so `||X_hat||_2 == ||X||_2` for non-zero inputs.
          5. Quantizes to `(int16 indices, int8 values + fp16 scale)`.

        Note: This is a fast 1-step approximation designed for low-latency KV compression;
        selecting the largest-magnitude thresholded ridge coefficients in one step does not
        solve the iterative ElasticNet objective exactly.
        """
        self._validate_encode_inputs(X, layer_idx=layer_idx, s=s, validate_finite=validate_finite)
        if lambda1 < 0.0:
            raise ValueError(f"lambda1 must be >= 0, got {lambda1}.")

        x_fp32 = X.to(device=self.device, dtype=torch.float32)
        if (
            hasattr(self, "_W_ridge_T_fp32")
            and self._W_ridge_T_fp32.device == x_fp32.device
            and tuple(self._W_ridge_T_fp32.shape) == (self.num_layers, self.head_dim, self.n_atoms)
        ):
            w_ridge_t = self._W_ridge_T_fp32[layer_idx]
        else:
            w_ridge_t = self.W_ridge[layer_idx].T.to(device=x_fp32.device, dtype=torch.float32)

        x_norm = torch.norm(x_fp32, p=2, dim=-1, keepdim=True)
        is_zero_vec = x_norm <= 1e-8

        # Scale unit-normalized X by frame redundancy (n_atoms / head_dim) so lambda1 is scale-consistent
        frame_scale = float(self.n_atoms) / float(self.head_dim)
        x_scaled = torch.where(
            is_zero_vec,
            torch.zeros_like(x_fp32),
            (x_fp32 / x_norm.clamp(min=1e-8)) * frame_scale,
        )

        # 1. Preconditioned ridge projection
        Z = torch.matmul(x_scaled, w_ridge_t)  # [..., n_atoms]

        # 2. Soft-thresholding operator S_{lambda1}(Z)
        Y = torch.sign(Z) * torch.relu(Z.abs() - float(lambda1))

        # If all entries of a non-zero vector were thresholded to zero, fall back to unthresholded Z
    # ... (30 more lines; see L457-L541)
```

#### `ElasticLexicoCodec.speculative_encode` (`src/stoikov_kv/elastic_lexico.py`, L544–L654)
```python
    def speculative_encode(
        self,
        X: torch.Tensor,
        layer_idx: int = 0,
        s: int = 16,
        lambda1: float = 0.04,
        residual_threshold: float = 0.45,
        norm_rescale: bool = True,
        validate_finite: bool = True,
    ) -> Tuple[torch.Tensor, QuantizedInt8Values, Dict[str, float]]:
        """
        Speculative Two-Stage Sparse Encoder with Exact Residual Gating:
          1. Speculatively encodes all tokens in 1 GEMM via preconditioned ridge + soft-thresholding
             and exact scalar projection (zero `s x s` Gram / Cholesky FLOPs).
          2. Evaluates exact relative residual `e_i = ||x_i - x_hat_i||_2 / ||x_i||_2`.
          3. Tokens meeting `e_i <= residual_threshold` exit immediately; ONLY hard residual tokens
             (`e_i > residual_threshold`) execute batched `s x s` Cholesky least-squares refit on
             their selected support (hardware-adaptive FP64 on CUDA/ROCm, FP32 on Apple MPS/CPU),
             re-sorting by descending `|c|` to preserve Matryoshka nested prefix ordering.

        Guarantees >= 1-step ridge fidelity while eliminating redundant Cholesky solves on easy tokens.
        """
        self._validate_encode_inputs(X, layer_idx=layer_idx, s=s, validate_finite=validate_finite)
        orig_shape = X.shape
        x_flat = X.reshape(-1, self.head_dim).to(device=self.device, dtype=torch.float32)
        n_vecs = int(x_flat.shape[0])

        if (
            hasattr(self, "_W_ridge_T_fp32")
            and self._W_ridge_T_fp32.device == x_flat.device
            and tuple(self._W_ridge_T_fp32.shape) == (self.num_layers, self.head_dim, self.n_atoms)
        ):
            w_ridge_t = self._W_ridge_T_fp32[layer_idx]
        else:
            w_ridge_t = self.W_ridge[layer_idx].T.to(device=x_flat.device, dtype=torch.float32)

        x_norm = torch.norm(x_flat, p=2, dim=-1, keepdim=True)
        is_zero_vec = x_norm <= 1e-8
        frame_scale = float(self.n_atoms) / float(self.head_dim)
        x_scaled = torch.where(
            is_zero_vec,
            torch.zeros_like(x_flat),
            (x_flat / x_norm.clamp(min=1e-8)) * frame_scale,
        )

        # Stage 1: Speculative 1-step ridge support + optimal scalar projection
        Z = torch.matmul(x_scaled, w_ridge_t)
        Y = torch.sign(Z) * torch.relu(Z.abs() - float(lambda1))
        all_zero_non_trivial = (Y.abs().amax(dim=-1, keepdim=True) <= 1e-8) & (~is_zero_vec)
        Y = torch.where(all_zero_non_trivial, Z, Y)

        _, top_indices = torch.topk(Y.abs(), k=s, dim=-1, largest=True, sorted=True)
        y_spec = torch.gather(Y, dim=-1, index=top_indices)
        y_spec = torch.where(is_zero_vec, torch.zeros_like(y_spec), y_spec)

    # ... (56 more lines; see L544-L654)
```

#### `ElasticLexicoCodec.decode` (`src/stoikov_kv/elastic_lexico.py`, L820–L914)
```python
    def decode(
        self,
        indices: torch.Tensor,
        values: Union[QuantizedInt8Values, Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        layer_idx: int = 0,
        active_atoms: Optional[int] = None,
        scale: Optional[torch.Tensor] = None,
        check_bounds: bool = True,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full and Nested Partial Sparse Decoder:
        - Reconstructs `X_hat` from the first `m = active_atoms` largest-magnitude atoms
          (`indices[..., :m]`, `values[..., :m]`) or all `s` stored atoms when `active_atoms is None`.
        - Note: This performs partial sparse vector reconstruction; it is not a standalone
          speculative decoding runtime.
        """
        if not isinstance(indices, torch.Tensor) or indices.numel() == 0:
            raise ValueError("indices must be a non-empty torch.Tensor.")
        if not (0 <= int(layer_idx) < self.num_layers):
            raise ValueError(
                f"layer_idx={layer_idx} out of bounds for num_layers={self.num_layers}."
            )

        s_total = int(indices.shape[-1])
        if active_atoms is not None:
            m = int(active_atoms)
            if m <= 0 or m > s_total:
                raise ValueError(
                    f"active_atoms={m} must be in [1, s_total={s_total}]."
                )
        else:
            m = s_total

        # Fast fused Triton path on CUDA (zero intermediate [N, m, head_dim] HBM allocation)
        has_valid_cache_d = (
            hasattr(self, "_D_T_fp32")
            and self._D_T_fp32.device == self.device
            and tuple(self._D_T_fp32.shape) == (self.num_layers, self.n_atoms, self.head_dim)
        )
        if not check_bounds and has_valid_cache_d and can_use_triton(self._D_T_fp32) and indices.device == self.device:
            d_l = self._D_T_fp32[layer_idx]
            if isinstance(values, QuantizedInt8Values) and values.device == self.device:
                sc = scale if scale is not None else values.scale
                return triton_lexico_reconstruct(
                    indices, values, d_l, active_atoms=m, scale=sc, rope_cos=rope_cos, rope_sin=rope_sin, out_dtype=self.dtype
                )
            if isinstance(values, tuple) and values[0].device == self.device:
                return triton_lexico_reconstruct(
                    indices, values[0], d_l, active_atoms=m, scale=values[1], rope_cos=rope_cos, rope_sin=rope_sin, out_dtype=self.dtype
                )
            if isinstance(values, torch.Tensor) and values.device == self.device:
                sc = scale if scale is not None else getattr(values, "scale", None)
                return triton_lexico_reconstruct(
    # ... (40 more lines; see L820-L914)
```

---

## `src/stoikov_kv/triton_kernels.py` (1108 lines)
> General Hardware-Adaptive GPU Kernel Engine for StoikovKV (`stoikov_kv/triton_kernels.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_detect_cpu_simd_arch` | def | L37–L57 | `() -> Tuple[str, str]` | Detects host CPU ISA (AVX-512 / AVX2 / ARM64 NEON) for 90%+ laptop/server coverage. |
| **`class GPUHardwareProfile`** | class | L61–L76 | `(object)` | Hardware capability descriptor for dynamic Triton tile, pipeline, and cache tuning. |
| `_next_pow2` | def | L85–L86 | `(n: int) -> int` | — |
| `_get_active_triton_backend` | def | L89–L99 | `() -> Optional[str]` | — |
| `can_use_triton` | def | L102–L110 | `(tensor: torch.Tensor) -> bool` | Returns True when Triton is installed and its active driver backend matches `tensor.device`. |
| `_query_triton_driver_props` | def | L113–L121 | `(dev_idx: int) -> Tuple[Optional[Any], Dict[str, Any]]` | — |
| `detect_gpu_profile` | def | L124–L191 | `(device: Optional[Union[torch.device, str, int]] = None) -> GPUHardwareProfile` | Introspects active GPU architecture across CUDA, ROCm/HIP, Intel XPU, Apple MPS, or CPU. |
| `simulate_hardware_profile` | def | L211–L216 | `(preset: str) -> GPUHardwareProfile` | Returns a deterministic `GPUHardwareProfile` for cross-architecture tuning tests. |
| `select_kernel_config` | def | L219–L284 | `(profile: GPUHardwareProfile, op: str = 'lexico_reconstruct', n_vecs: int = 1024, ...` | Selects hardware-adaptive tiles, stages, L2 hints, TMA checks, and isolated backend kwargs. |
| `_cached_live_config` | def | L287–L294 | `(dev: torch.device, op: str, n_vecs: int, head_dim: int, aligned: bool) -> Dict[st...` | — |
| `_unwrap_values_and_scale` | def | L706–L708 | `(values: torch.Tensor, scale: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optio...` | — |
| `_pytorch_lexico_reconstruct` | def | L711–L734 | `(indices: torch.Tensor, raw_vals: torch.Tensor, d_layer_t: torch.Tensor, m: int, s...` | — |
| `triton_lexico_reconstruct` | def | L737–L789 | `(indices: torch.Tensor, values: torch.Tensor, d_layer_t: torch.Tensor, active_atom...` | Reconstructs `[..., head_dim]` vectors from sparse dictionary atoms (+ optional half-split RoPE). |
| `triton_fused_kv_lexico_materialize` | def | L792–L859 | `(k_idx: torch.Tensor, k_val: torch.Tensor, k_scale: Optional[torch.Tensor], v_idx:...` | Single-launch multi-head K+V Lexico materializer (`[B, H_lex, T_hist + T_local, D]`). |
| `_pytorch_write_probe` | def | L862–L877 | `(key_states: torch.Tensor, value_states: torch.Tensor, u_q_layer: torch.Tensor, st...` | — |
| `triton_fused_write_probe` | def | L880–L910 | `(key_states: torch.Tensor, value_states: torch.Tensor, u_q_layer: torch.Tensor, st...` | Single-launch fused write-time directional subspace importance scorer (`[B, H, T]` in `float32`). |
| `triton_fused_lexico_sdpa` | def | L913–L1053 | `(q: torch.Tensor, k_idx: torch.Tensor, k_val: torch.Tensor, k_scale: Optional[torc...` | Split-K + GQA-Group-Shared Zero-HBM-Materialization FlashDecoding over sparse Lexico-compressed KV |
| **`class CUDAGraphDecodeRunner`** | class | L1056–L1108 | `(object)` | Reusable CUDA Graph capture & replay wrapper for fixed-shape decode / draft forward passes. |
| `CUDAGraphDecodeRunner.__init__` | method | L1064–L1070 | `(self, fn: Callable[[torch.Tensor], torch.Tensor], warmup_steps: int = 3) -> None` | — |
| `CUDAGraphDecodeRunner.is_captured` | method | L1073–L1074 | `(self) -> bool` | — |
| `CUDAGraphDecodeRunner.capture` | method | L1076–L1093 | `(self, sample_input: torch.Tensor) -> None` | — |
| `CUDAGraphDecodeRunner.run` | method | L1095–L1108 | `(self, x: torch.Tensor) -> torch.Tensor` | — |

### Verbatim Key Code Snippets

#### `triton_fused_kv_lexico_materialize` (`src/stoikov_kv/triton_kernels.py`, L792–L859)
```python
def triton_fused_kv_lexico_materialize(
    k_idx: torch.Tensor, k_val: torch.Tensor, k_scale: Optional[torch.Tensor],
    v_idx: torch.Tensor, v_val: torch.Tensor, v_scale: Optional[torch.Tensor],
    d_layer_t: torch.Tensor, local_k: Optional[torch.Tensor] = None, local_v: Optional[torch.Tensor] = None,
    active_atoms: Optional[int] = None, rope_cos: Optional[torch.Tensor] = None, rope_sin: Optional[torch.Tensor] = None,
    out_k: Optional[torch.Tensor] = None, out_v: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch multi-head K+V Lexico materializer (`[B, H_lex, T_hist + T_local, D]`)."""
    bsz, h_lex, t_hist, s_total = map(int, k_idx.shape)
    k_raw, k_sc = _unwrap_values_and_scale(k_val, k_scale)
    v_raw, v_sc = _unwrap_values_and_scale(v_val, v_scale)
    s_eff = min(s_total, int(v_idx.shape[-1]), int(k_raw.shape[-1]), int(v_raw.shape[-1]))
    m = s_eff if active_atoms is None else max(0, min(int(active_atoms), s_eff))
    n_atoms, head_dim = int(d_layer_t.shape[0]), int(d_layer_t.shape[1])
    half_dim = head_dim // 2
    has_local = local_k is not None and local_v is not None and int(local_k.shape[-2]) > 0
    t_local = int(local_k.shape[-2]) if has_local else 0
    t_total = t_hist + t_local

    dtype = out_k.dtype if out_k is not None else (out_dtype or (local_k.dtype if local_k is not None else d_layer_t.dtype))
    if out_k is None:
        out_k = torch.empty((bsz, h_lex, t_total, head_dim), device=k_idx.device, dtype=dtype)
    if out_v is None:
        out_v = torch.empty((bsz, h_lex, t_total, head_dim), device=v_idx.device, dtype=dtype)
    if bsz == 0 or h_lex == 0 or t_total == 0:
        return out_k, out_v

    apply_rope = rope_cos is not None and rope_sin is not None and t_hist > 0
    rope_bounds_ok = (
        not apply_rope
        or (int(rope_cos.shape[0]) >= t_hist and int(rope_cos.shape[1]) >= half_dim
            and int(rope_sin.shape[0]) >= t_hist and int(rope_sin.shape[1]) >= half_dim)
    )
    if m == 0 or n_atoms == 0 or not can_use_triton(k_idx) or head_dim % 2 != 0 or not rope_bounds_ok:
        if t_hist > 0:
            if m == 0 or n_atoms == 0:
                out_k[:, :, :t_hist, :].zero_()
                out_v[:, :, :t_hist, :].zero_()
            else:
                out_k[:, :, :t_hist, :] = _pytorch_lexico_reconstruct(k_idx, k_raw, d_layer_t, m, k_sc, rope_cos, rope_sin, dtype)
                out_v[:, :, :t_hist, :] = _pytorch_lexico_reconstruct(v_idx, v_raw, d_layer_t, m, v_sc, None, None, dtype)
        if has_local:
            out_k[:, :, t_hist:t_total, :] = local_k.to(dtype=dtype)
            out_v[:, :, t_hist:t_total, :] = local_v.to(dtype=dtype)
        return out_k, out_v

    has_k_sc, has_v_sc = k_sc is not None, v_sc is not None
    k_sc_3d = (k_sc.squeeze(-1) if k_sc.ndim == 4 else k_sc) if has_k_sc else d_layer_t
    v_sc_3d = (v_sc.squeeze(-1) if v_sc.ndim == 4 else v_sc) if has_v_sc else d_layer_t
    ks_strides, vs_strides = (k_sc_3d.stride() if has_k_sc else (0, 0, 0)), (v_sc_3d.stride() if has_v_sc else (0, 0, 0))
    c_ptr, s_ptr = (rope_cos, rope_sin) if apply_rope else (d_layer_t, d_layer_t)
    stride_ct, stride_cd = (rope_cos.stride(0), rope_cos.stride(1)) if apply_rope else (0, 0)
    lk_ptr, lv_ptr = (local_k, local_v) if has_local else (d_layer_t, d_layer_t)
    lk_strides, lv_strides = (local_k.stride() if has_local else (0, 0, 0, 0)), (local_v.stride() if has_local else (0, 0, 0, 0))

    # ... (13 more lines; see L792-L859)
```

#### `triton_fused_write_probe` (`src/stoikov_kv/triton_kernels.py`, L880–L910)
```python
def triton_fused_write_probe(
    key_states: torch.Tensor, value_states: torch.Tensor, u_q_layer: torch.Tensor,
    start_pos: int = 0, sink_tokens: int = 4, sink_bonus: float = 100.0, softplus_mode: bool = True,
) -> torch.Tensor:
    """Single-launch fused write-time directional subspace importance scorer (`[B, H, T]` in `float32`)."""
    bsz, h_kv, t_len, head_dim = map(int, key_states.shape)
    if tuple(value_states.shape) != (bsz, h_kv, t_len, head_dim):
        raise ValueError(f"value_states shape {tuple(value_states.shape)} must match key_states {tuple(key_states.shape)}.")
    if int(u_q_layer.shape[0]) != h_kv or int(u_q_layer.shape[1]) != head_dim:
        raise ValueError(f"u_q_layer shape {tuple(u_q_layer.shape)} incompatible with (h_kv={h_kv}, head_dim={head_dim}).")
    r_rank = int(u_q_layer.shape[-1])
    if bsz == 0 or h_kv == 0 or t_len == 0:
        return torch.zeros((bsz, h_kv, t_len), device=key_states.device, dtype=torch.float32)
    if not can_use_triton(key_states) or r_rank == 0 or r_rank > 64:
        return _pytorch_write_probe(key_states, value_states, u_q_layer, int(start_pos), int(sink_tokens), float(sink_bonus), bool(softplus_mode))

    out = torch.empty((bsz, h_kv, t_len), device=key_states.device, dtype=torch.float32)
    cfg = _cached_live_config(key_states.device, "fused_write_probe", t_len, head_dim, key_states.data_ptr() % 16 == 0)
    block_d, block_r = min(128, max(16, _next_pow2(head_dim))), max(16, _next_pow2(r_rank))
    decode_path = t_len < 16
    block_t = 1 if decode_path else max(16, cfg["BLOCK_N"])
    grid = (t_len if decode_path else triton.cdiv(t_len, block_t), bsz * h_kv)

    _fused_write_probe_kernel[grid](
        key_states, value_states, u_q_layer, out, h_kv, t_len, head_dim, r_rank, int(start_pos), int(sink_tokens), float(sink_bonus),
        *key_states.stride(), *value_states.stride(), *u_q_layer.stride(), *out.stride(),
        DECODE_PATH=decode_path, SOFTPLUS_MODE=bool(softplus_mode), SINGLE_D_TILE=(head_dim <= block_d),
        BLOCK_T=block_t, BLOCK_D=block_d, BLOCK_R=block_r,
        EVICT_SHARED=cfg["evict_shared"], EVICT_STREAM=cfg["evict_stream"], **cfg["launch_kwargs"],
    )
    return out
```

#### `triton_fused_lexico_sdpa` (`src/stoikov_kv/triton_kernels.py`, L913–L1053)
```python
def triton_fused_lexico_sdpa(
    q: torch.Tensor,
    k_idx: torch.Tensor,
    k_val: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    v_idx: torch.Tensor,
    v_val: torch.Tensor,
    v_scale: Optional[torch.Tensor],
    d_layer_t: torch.Tensor,
    local_k: Optional[torch.Tensor] = None,
    local_v: Optional[torch.Tensor] = None,
    active_atoms: Optional[int] = None,
    rope_cos: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """
    Split-K + GQA-Group-Shared Zero-HBM-Materialization FlashDecoding over sparse Lexico-compressed KV
    + optional local FP16 window.
    Computes `SDPA(q, K_reconstructed, V_reconstructed)` for single-token decode `q: [B, H_q, 1, D]`
    with GQA sharing (`H_q % H_kv == 0`) directly in SRAM registers without allocating `[B, H_kv, T, D]`.
    """
    if q.ndim != 4 or int(q.shape[2]) != 1:
        raise ValueError(f"triton_fused_lexico_sdpa expects decode q [B, H_q, 1, D], got {tuple(q.shape)}.")
    bsz, h_q, _, head_dim = map(int, q.shape)
    _, h_kv, t_hist, s_total = map(int, k_idx.shape)
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"GQA mismatch: h_q={h_q} must be divisible by h_kv={h_kv}.")
    gqa_group = h_q // h_kv
    scale_f = float(1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)

    k_raw, k_sc = _unwrap_values_and_scale(k_val, k_scale)
    v_raw, v_sc = _unwrap_values_and_scale(v_val, v_scale)
    s_eff = min(s_total, int(v_idx.shape[-1]), int(k_raw.shape[-1]), int(v_raw.shape[-1]))
    m = s_eff if active_atoms is None else max(0, min(int(active_atoms), s_eff))
    n_atoms = int(d_layer_t.shape[0])
    half_dim = head_dim // 2

    has_local = local_k is not None and local_v is not None and int(local_k.shape[-2]) > 0
    t_local = int(local_k.shape[-2]) if has_local else 0
    t_total = t_hist + t_local
    if bsz == 0 or h_q == 0 or t_total == 0:
        return torch.zeros_like(q)

    apply_rope = rope_cos is not None and rope_sin is not None and t_hist > 0
    rope_bounds_ok = (
        not apply_rope
        or (int(rope_cos.shape[0]) >= t_hist and int(rope_cos.shape[1]) >= half_dim
            and int(rope_sin.shape[0]) >= t_hist and int(rope_sin.shape[1]) >= half_dim)
    )
    if not can_use_triton(q) or head_dim % 2 != 0 or m == 0 or n_atoms == 0 or not rope_bounds_ok:
        k_full, v_full = triton_fused_kv_lexico_materialize(
            k_idx, k_raw, k_sc, v_idx, v_raw, v_sc, d_layer_t,
            local_k=local_k, local_v=local_v, active_atoms=m,
    # ... (86 more lines; see L913-L1053)
```

#### `CUDAGraphDecodeRunner.capture` (`src/stoikov_kv/triton_kernels.py`, L1076–L1093)
```python
    def capture(self, sample_input: torch.Tensor) -> None:
        if not sample_input.is_cuda or not torch.cuda.is_available():
            self._captured = False
            return
        self._static_in = sample_input.detach().clone()
        stream = torch.cuda.Stream(device=sample_input.device)
        stream.wait_stream(torch.cuda.current_stream(device=sample_input.device))
        with torch.cuda.stream(stream):
            for _ in range(self._warmup_steps):
                _ = self._fn(self._static_in)
        torch.cuda.current_stream(device=sample_input.device).wait_stream(stream)
        torch.cuda.synchronize(device=sample_input.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_out = self._fn(self._static_in)
        self._graph = g
        self._captured = True
```

---

## `src/stoikov_kv/matryoshka_spec.py` (682 lines)
> Matryoshka Self-Speculative Decoding Engine (`stoikov_kv/matryoshka_spec.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class MatryoshkaSpecResult`** | class | L43–L54 | `(dict)` | Dictionary-like result object returned by `matryoshka_speculative_generate` |
| `MatryoshkaSpecResult.__getattr__` | method | L50–L54 | `(self, name: str) -> Any` | — |
| `_extract_logits` | def | L57–L65 | `(model_output: Any) -> torch.Tensor` | Extracts the `[batch, seq_len, vocab_size]` logits tensor from a CausalLM output. |
| `_contextual_logits` | def | L68–L85 | `(model: nn.Module, raw_logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor` | Removes the static uncontextualized self-embedding baseline `embed(input_ids) @ E.T` |
| `_logits_to_probs` | def | L88–L120 | `(logits: torch.Tensor, temperature: float = 0.6, top_k: int = 32, suppress_ids: Op...` | Converts raw logits `[..., vocab_size]` into a normalized top-k probability distribution |
| `matryoshka_speculative_generate` | def | L124–L682 | `(model: nn.Module, tokenizer: Any, prompt: Union[str, torch.Tensor, Dict[str, torc...` | Runs Matryoshka Self-Speculative Decoding on `model` using `StoikovKVCache`. |

---
