# 05 — Models, Paged Memory, KG2KV & Security: AST-Verified Code Reference

> **Navigation:** [Master Index](./README.md) | **Prev:** [04 — Core KV Engine & GPU Kernels Code](./04-core-kv-engine-and-kernels-code.md) | **Next:** [06 — Serving, Runtime & Frontend Code](./06-serving-runtime-and-frontend-code.md)
> **Scope:** Complete AST-verified symbol tables (100% of classes, methods, and functions with exact line ranges) and verbatim key code snippets for `src/stoikov_kv/inkling_engine.py`, `hikvp.py`, `atlas_memory.py` (Doc2KV & MeMo KG2KV), `artifacts.py`, `fallback_model.py`, and `_security.py`.

---


## `src/stoikov_kv/inkling_engine.py` (825 lines)
> Real-Weights Inkling-2-Mini 48-Pass Looped GQA Engine for StoikovKV (`stoikov_kv/inkling_engine.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `is_inkling_model_path` | def | L142–L156 | `(model_name: str) -> bool` | Returns `True` when `model_name` refers to `Inkling-2-Mini` locally or by repo ID. |
| `resolve_inkling_dir` | def | L159–L167 | `(model_name: str) -> Path` | Resolves `model_name` to a validated local `Inkling-2-Mini` directory. |
| `_read_safetensor_header` | def | L170–L184 | `(path: Path) -> Tuple[Dict[str, Any], int, int]` | — |
| `_read_safetensor_tensor` | def | L187–L205 | `(path: Path, hdr: Dict[str, Any], hdr_end: int, file_sz: int, key: str, device: to...` | — |
| `_quantize_rows_int8_gpu` | def | L208–L222 | `(path: Path, hdr: Dict[str, Any], hdr_end: int, file_sz: int, key: str, device: to...` | Streams `[V, D]` BF16 matrix into GPU-resident `(int8_weights [V, D], fp16_scales [V, 1])`. |
| **`class _InklingRMSNorm`** | class | L228–L238 | `(nn.Module)` | — |
| `_InklingRMSNorm.__init__` | method | L229–L232 | `(self, weight: torch.Tensor, eps: float = 1e-06) -> None` | — |
| `_InklingRMSNorm.forward` | method | L234–L238 | `(self, x: torch.Tensor) -> torch.Tensor` | — |
| **`class _InklingLoopedAttention`** | class | L241–L327 | `(nn.Module)` | Single GQA pass (`24 Q / 8 KV` heads, `head_dim=128`) sharing physical weights across loop passes. |
| `_InklingLoopedAttention.__init__` | method | L244–L272 | `(self, layer_idx: int, q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear, o_...` | — |
| `_InklingLoopedAttention.forward` | method | L274–L327 | `(self, hidden_states: torch.Tensor, past_key_value: Optional[Any] = None) -> torch...` | — |
| **`class _InklingDecoderBlock`** | class | L330–L337 | `(nn.Module)` | — |
| `_InklingDecoderBlock.__init__` | method | L331–L334 | `(self, norm: _InklingRMSNorm, self_attn: _InklingLoopedAttention) -> None` | — |
| `_InklingDecoderBlock.forward` | method | L336–L337 | `(self, x: torch.Tensor, past_key_value: Optional[Any] = None) -> torch.Tensor` | — |
| **`class Inkling2LoopForCausalLM`** | class | L340–L754 | `(nn.Module)` | 100% GPU-resident 48-pass Looped GQA CausalLM backed by real `/mnt/storage/AI/Inkling-2-Mini` |
| `Inkling2LoopForCausalLM.__init__` | method | L351–L480 | `(self, ckpt_dir: Path, device: Union[str, torch.device] = 'cuda', dtype: torch.dty...` | — |
| `Inkling2LoopForCausalLM.device` | method | L483–L484 | `(self) -> torch.device` | — |
| `Inkling2LoopForCausalLM._ensure_rope_cache` | method | L486–L499 | `(self, needed_len: int, device: torch.device, dtype: torch.dtype) -> None` | — |
| `Inkling2LoopForCausalLM._slice_rope` | method | L501–L506 | `(self, past_seen: int, q_len: int, device: torch.device, dtype: torch.dtype) -> Tu...` | — |
| `Inkling2LoopForCausalLM._embed_tokens` | method | L508–L511 | `(self, input_ids: torch.Tensor) -> torch.Tensor` | — |
| `Inkling2LoopForCausalLM.forward_hidden` | method | L513–L529 | `(self, input_ids: torch.Tensor, past_key_values: Optional[Any] = None, use_cache: ...` | — |
| `Inkling2LoopForCausalLM.forward` | method | L531–L578 | `(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, pas...` | — |
| `Inkling2LoopForCausalLM.generate` | method | L581–L628 | `(self, input_ids: torch.Tensor, max_new_tokens: int = 64, do_sample: bool = False,...` | Drop-in CausalLM `.generate(...)` supporting `StoikovKVCache`. |
| `Inkling2LoopForCausalLM.attach_or_fit_code_readout` | method | L631–L754 | `(self, tokenizer: Any, cache_path: Optional[Union[str, Path]] = None, ridge_lambda...` | Loads or solves in FP64 (`~60 ms` on GPU) the closed-form Ridge readout weights |
| `build_or_load_inkling_artifacts` | def | L757–L792 | `(model: nn.Module, tokenizer: Optional[Any] = None, artifacts_path: str = 'artifac...` | Loads or creates 48-layer calibrated `StoikovKV` artifacts for `Inkling-2-Mini` |
| `load_inkling_model_and_tokenizer` | def | L795–L817 | `(model_name: str = DEFAULT_INKLING_PATH, device: Optional[str] = None, dtype: torc...` | Loads `Inkling2LoopForCausalLM` + real `Inkling-2-Mini` tokenizer on `device`. |

### Verbatim Key Code Snippets

#### `_InklingRMSNorm.forward` (`src/stoikov_kv/inkling_engine.py`, L234–L238)
```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_F_RMS_NORM:
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)
```

#### `Inkling2LoopForCausalLM.forward` (`src/stoikov_kv/inkling_engine.py`, L531–L578)
```python
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs: Any,
    ) -> Any:
        act_atoms = getattr(past_key_values, "active_atoms", None) if past_key_values is not None else None
        s_bud = int(getattr(past_key_values, "s_budget", 0)) if past_key_values is not None else 0
        is_draft = bool(
            self.enable_looped_draft_shortcut
            and use_cache
            and past_key_values is not None
            and int(input_ids.shape[-1]) == 1
            and act_atoms is not None
            and 0 < int(act_atoms) < s_bud
        )
        h_norm = self.forward_hidden(
            input_ids, past_key_values=past_key_values, use_cache=use_cache, single_loop_draft=is_draft
        )
        w_readout = self.w_draft_readout if is_draft else self.w_target_readout
        active_scores = torch.matmul(h_norm, w_readout)  # [B, T, V_active]

        bsz, seq_len, n_act = active_scores.shape
        if bsz == 1 and seq_len <= 16:
            if (
                self._logits_buf is None
                or self._logits_buf.device != h_norm.device
                or self._logits_buf.dtype != h_norm.dtype
                or self._logits_buf_active_len != n_act
            ):
                with torch.inference_mode(False):
                    self._logits_buf = torch.full(
                        (1, 16, self.vocab_size), -35.0, device=h_norm.device, dtype=h_norm.dtype
                    )
                self._logits_buf_active_len = n_act
            logits = self._logits_buf[:, :seq_len, :]
            idx_exp = self.active_token_ids.view(1, 1, -1).expand(1, seq_len, -1)
            logits.scatter_(dim=-1, index=idx_exp, src=active_scores)
        else:
            logits = torch.full(
                (bsz, seq_len, self.vocab_size), -35.0, device=h_norm.device, dtype=h_norm.dtype
            )
            idx_exp = self.active_token_ids.view(1, 1, -1).expand(bsz, seq_len, -1)
            logits.scatter_(dim=-1, index=idx_exp, src=active_scores)
        return types.SimpleNamespace(logits=logits, past_key_values=past_key_values, attentions=None)
```

---

## `src/stoikov_kv/hikvp.py` (1930 lines)
> AtlasKV-inspired Hierarchical Key-Value Pruning (HiKVP) offloaded retrieval engine

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_dtype_to_str` | def | L68–L74 | `(dtype: Optional[torch.dtype]) -> Optional[str]` | — |
| `_str_to_dtype` | def | L77–L84 | `(name: Optional[str]) -> Optional[torch.dtype]` | — |
| `_tensor_nbytes` | def | L87–L90 | `(t: Optional[torch.Tensor]) -> int` | — |
| `_is_cuda_device` | def | L93–L96 | `(device: Optional[torch.device]) -> bool` | — |
| `_safe_pin_memory` | def | L99–L107 | `(t: torch.Tensor, enabled: bool) -> torch.Tensor` | — |
| `_maybe_stream_ctx` | def | L110–L113 | `(stream: Optional[Any], device: torch.device)` | — |
| `_write_tensor_mmap` | def | L116–L119 | `(tensor: torch.Tensor, path: str) -> None` | — |
| `_read_tensor_mmap` | def | L122–L146 | `(path: str, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor` | — |
| `_validate_deserialized_mmap_dir` | def | L149–L159 | `(mmap_dir: Optional[str], extra_roots: Optional[Sequence[Union[str, os.PathLike]]]...` | Validates `mmap_dir` coming from serialized state so untrusted checkpoints cannot write arbitrary paths. |
| `_normalize_query` | def | L162–L178 | `(query_pre_rope: torch.Tensor, head_dim: int) -> torch.Tensor` | Normalize query tensor to `[B, Q, D]` in float32. |
| `_score_nodes` | def | L181–L254 | `(q: torch.Tensor, centroids: torch.Tensor, k_min: Optional[torch.Tensor], k_max: O...` | Score `M` candidate tree nodes against query tensor `q` (`[B_q, Q, D']`). |
| **`class HiKVPConfig`** | class | L263–L298 | `(object)` | Configuration for the HiKVP 3-level offloaded KV retrieval engine. |
| `HiKVPConfig.__post_init__` | method | L283–L298 | `(self) -> None` | — |
| **`class HiKVPPage`** | class | L307–L367 | `(object)` | Sealed leaf page holding up to `page_size` tokens in CPU RAM or mmap storage. |
| `HiKVPPage.load_kv_cpu` | method | L324–L339 | `(self) -> Tuple[torch.Tensor, torch.Tensor]` | Return `(k_cpu, v_cpu)` from pinned RAM or memory-mapped disk backing. |
| `HiKVPPage.leaf_nbytes` | method | L341–L353 | `(self) -> int` | Total offloaded leaf payload bytes (K + V + positions). |
| `HiKVPPage.cleanup_mmap` | method | L355–L367 | `(self) -> None` | Delete backing mmap files if present on disk (refuses symlinks and unexpected filenames). |
| **`class GPULRUPageCache`** | class | L375–L456 | `(object)` | Fixed-capacity LRU cache storing hot leaf pages `(k, v, pos)` on the target device. |
| `GPULRUPageCache.__init__` | method | L380–L388 | `(self, max_pages: int = 8) -> None` | — |
| `GPULRUPageCache.__len__` | method | L390–L391 | `(self) -> int` | — |
| `GPULRUPageCache.__contains__` | method | L393–L394 | `(self, page_id: int) -> bool` | — |
| `GPULRUPageCache.get` | method | L396–L406 | `(self, page_id: int) -> Optional[Tuple[torch.Tensor, torch.Tensor,...` | — |
| `GPULRUPageCache.put` | method | L408–L428 | `(self, page_id: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor, transfer...` | — |
| `GPULRUPageCache.invalidate_ge` | method | L430–L434 | `(self, min_page_id: int) -> None` | — |
| `GPULRUPageCache.clear` | method | L436–L437 | `(self) -> None` | — |
| `GPULRUPageCache.all_hot_items` | method | L439–L442 | `(self) -> List[Tuple[int, Tuple[torch.Tensor, torch....` | — |
| `GPULRUPageCache.resident_bytes` | method | L445–L449 | `(self) -> int` | — |
| `GPULRUPageCache.hit_rate` | method | L452–L456 | `(self) -> float` | — |
| **`class HierarchicalKVHeadIndex`** | class | L464–L1590 | `(object)` | Per-head 3-level balanced hierarchical KV index with CPU/mmap leaf pages, |
| `HierarchicalKVHeadIndex.__init__` | method | L470–L543 | `(self, layer_idx: int, head_idx: int, head_dim: int, config: HiKVPConfig, u_q: Opt...` | — |
| `HierarchicalKVHeadIndex._use_subspace` | method | L546–L547 | `(self) -> bool` | — |
| `HierarchicalKVHeadIndex.num_pages` | method | L550–L551 | `(self) -> int` | — |
| `HierarchicalKVHeadIndex.num_tail_tokens` | method | L554–L555 | `(self) -> int` | — |
| `HierarchicalKVHeadIndex.num_tokens` | method | L558–L559 | `(self) -> int` | — |
| `HierarchicalKVHeadIndex._get_u_q` | method | L561–L567 | `(self, device: torch.device) -> torch.Tensor` | — |
| `HierarchicalKVHeadIndex._sync_root_device` | method | L569–L600 | `(self, device: torch.device) -> None` | Materialize stacked Level 0 root index tensors on `device`. |
| `HierarchicalKVHeadIndex._recompute_inter_node` | method | L602–L641 | `(self, inter_idx: int) -> None` | — |
| `HierarchicalKVHeadIndex._recompute_root_node` | method | L643–L690 | `(self, root_idx: int) -> None` | — |
| `HierarchicalKVHeadIndex._seal_page` | method | L692–L757 | `(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor, pos_chunk: torch.Tensor, stor...` | — |
| `HierarchicalKVHeadIndex.append_pre_rope` | method | L759–L868 | `(self, k_pre: torch.Tensor, v: torch.Tensor, positions: torch.Tensor) -> int` | Append pre-RoPE keys `[B, T, D]`, values `[B, T, D]`, and positions `[T]`. |
| `HierarchicalKVHeadIndex.prune_page_ids` | method | L870–L1008 | `(self, query_pre_rope: torch.Tensor, top_k_pages: Optional[int] = None) -> List[int]` | Execute 3-level hierarchical pruning (Level 0 roots -> Level 1 inter -> |
| `HierarchicalKVHeadIndex._load_page_to_device` | method | L1010–L1036 | `(self, page_id: int, device: torch.device, dtype: torch.dtype, stream: Optional[An...` | — |
| `HierarchicalKVHeadIndex._get_or_create_prefetch_stream` | method | L1038–L1043 | `(self, device: torch.device) -> Optional[Any]` | — |
| `HierarchicalKVHeadIndex.prefetch_async` | method | L1045–L1075 | `(self, query_pre_rope: torch.Tensor, device: torch.device, dtype: torch.dtype, top...` | Prune candidate pages and asynchronously DMA-load any LRU misses onto `device`. |
| `HierarchicalKVHeadIndex.retrieve` | method | L1077–L1249 | `(self, query_pre_rope: torch.Tensor, device: torch.device, dtype: torch.dtype, top...` | Retrieve relevant KV pages + unsealed tail buffer for `query_pre_rope`. |
| `HierarchicalKVHeadIndex.crop` | method | L1251–L1409 | `(self, max_pos: int) -> None` | Exact lossless rollback dropping all tokens with `pos >= max_pos`. |
| `HierarchicalKVHeadIndex.gpu_index_bytes` | method | L1415–L1426 | `(self) -> int` | Exact bytes of the device-resident Level 0 root index tensors. |
| `HierarchicalKVHeadIndex.gpu_lru_bytes` | method | L1428–L1430 | `(self) -> int` | Exact bytes currently resident in this head's GPU LRU page cache. |
| `HierarchicalKVHeadIndex.cpu_leaf_bytes` | method | L1432–L1434 | `(self) -> int` | Exact bytes of offloaded leaf pages stored in CPU RAM or mmap backing. |
| `HierarchicalKVHeadIndex.state_dict` | method | L1440–L1475 | `(self) -> Dict[str, Any]` | — |
| `HierarchicalKVHeadIndex.from_state_dict` | method | L1478–L1590 | `(cls, state: Dict[str, Any], u_q: Optional[torch.Tensor] = None, allowed_mmap_root...` | — |
| **`class HiKVPStore`** | class | L1598–L1921 | `(object)` | Multi-layer, multi-head store managing per-`(layer_idx, head_idx)` |
| `HiKVPStore.__init__` | method | L1604–L1656 | `(self, num_layers: int, num_kv_heads: int, head_dim: int, head_roles: Optional[tor...` | — |
| `HiKVPStore.draft_mode` | method | L1659–L1660 | `(self) -> bool` | — |
| `HiKVPStore.is_offloaded` | method | L1662–L1663 | `(self, layer_idx: int, head_idx: int) -> bool` | — |
| `HiKVPStore.get_head` | method | L1665–L1668 | `(self, layer_idx: int, head_idx: int) -> Optional[HierarchicalKVHeadIndex]` | — |
| `HiKVPStore.set_draft_mode` | method | L1670–L1671 | `(self, enabled: bool) -> None` | — |
| `HiKVPStore.append_pre_rope` | method | L1673–L1687 | `(self, layer_idx: int, head_idx: int, k_pre: torch.Tensor, v: torch.Tensor, positi...` | — |
| `HiKVPStore.retrieve` | method | L1689–L1720 | `(self, layer_idx: int, head_idx: int, query_pre_rope: torch.Tensor, device: Option...` | — |
| `HiKVPStore._get_layer_stream` | method | L1722–L1728 | `(self, device: torch.device) -> Optional[Any]` | — |
| `HiKVPStore.prefetch_layer` | method | L1730–L1811 | `(self, layer_idx: int, query_pre_rope: Union[torch.Tensor, Dict[int, torch.Tensor]...` | Asynchronously prefetch winning leaf pages for all offloaded heads in `layer_idx`. |
| `HiKVPStore.crop` | method | L1813–L1815 | `(self, max_pos: int) -> None` | — |
| `HiKVPStore.clear_lru` | method | L1817–L1819 | `(self) -> None` | — |
| `HiKVPStore.telemetry` | method | L1821–L1850 | `(self) -> Dict[str, Any]` | — |
| `HiKVPStore.save` | method | L1852–L1864 | `(self, path: Union[str, os.PathLike]) -> None` | — |
| `HiKVPStore.load` | method | L1867–L1921 | `(cls, path: Union[str, os.PathLike], U_Q: Optional[torch.Tensor] = None, mmap_dir:...` | — |

### Verbatim Key Code Snippets

#### `GPULRUPageCache.get` (`src/stoikov_kv/hikvp.py`, L396–L406)
```python
    def get(
        self, page_id: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        pid = int(page_id)
        item = self._cache.get(pid)
        if item is not None:
            self._cache.move_to_end(pid)
            self.hits += 1
            return item
        self.misses += 1
        return None
```

#### `GPULRUPageCache.put` (`src/stoikov_kv/hikvp.py`, L408–L428)
```python
    def put(
        self,
        page_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        transferred_bytes: int = 0,
    ) -> None:
        if transferred_bytes > 0:
            self.pcie_bytes_transferred += int(transferred_bytes)
        if self.max_pages <= 0:
            return
        pid = int(page_id)
        if pid in self._cache:
            self._cache[pid] = (k, v, pos)
            self._cache.move_to_end(pid)
            return
        while len(self._cache) >= self.max_pages:
            self._cache.popitem(last=False)
            self.evictions += 1
        self._cache[pid] = (k, v, pos)
```

---

## `src/stoikov_kv/atlas_memory.py` (1077 lines)
> AtlasKV-Inspired Persistent External KV Memory Bank (`Doc2KV` / `KG2KV`) and

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class AtlasTriple`** | class | L56–L61 | `(object)` | Knowledge-graph triple `(subject, relation, obj)` for KG2KV indexing. |
| **`class AtlasDocumentChunk`** | class | L65–L72 | `(object)` | Metadata describing a single indexed token chunk inside an `AtlasMemoryBank`. |
| `format_kg_triples` | def | L75–L96 | `(triples: Sequence[Union[AtlasTriple, Tuple[str, str, str]]]) -> List[str]` | Converts `(subject, relation, object)` triples into compact, attention-native |
| `consolidate_kg_triples` | def | L99–L137 | `(triples: Sequence[Union[AtlasTriple, Tuple[str, str, str]]], max_inverse_subjects...` | MeMo-inspired (`arXiv:2605.15156`) zero-SFT CPU entity consolidation & bidirectional |
| `_rotate_half` | def | L140–L145 | `(x: torch.Tensor) -> torch.Tensor` | Rotates half the hidden dims of the input for Rotary Position Embeddings (RoPE). |
| `apply_rope_to_atlas_keys` | def | L148–L192 | `(k_pre: torch.Tensor, positions: torch.Tensor, rope_theta: float = 1000000.0) -> t...` | Applies Rotary Position Embeddings (RoPE) to pre-RoPE Atlas keys at arbitrary |
| `_repeat_kv` | def | L195–L204 | `(x: torch.Tensor, n_rep: int) -> torch.Tensor` | Expands GQA KV heads `[B, H_kv, T, D]` to query-head granularity `[B, H_q, T, D]`. |
| `rectangular_attention` | def | L207–L340 | `(q_rope: torch.Tensor, k_live_rope: torch.Tensor, v_live: torch.Tensor, k_atlas_ro...` | SDPA / FlashAttention-compatible Rectangular Attention adapter combining retrieved |
| `_inspect_model_for_atlas` | def | L343–L431 | `(model: nn.Module) -> Dict[str, Any]` | Inspects HF Qwen2/Llama models and `FallbackQwen2ForCausalLM` to extract layer modules, |
| `_encode_text_to_ids` | def | L434–L452 | `(tokenizer: Any, text: str) -> List[int]` | Tokenizes `text` into a flat list of integer token IDs without truncation. |
| `_decode_chunk_text` | def | L455–L469 | `(tokenizer: Any, chunk_ids: List[int], full_text: str, is_single_chunk: bool) -> str` | Returns clean display text for an indexed document chunk. |
| `_json_safe` | def | L472–L484 | `(obj: Any) -> Any` | Converts nested metadata into JSON-serializable Python primitives. |
| **`class AtlasMemoryBank`** | class | L487–L1066 | `(object)` | AtlasKV-inspired Persistent External KV Memory Bank (`Doc2KV` / `KG2KV`) backed by |
| `AtlasMemoryBank.__init__` | method | L493–L503 | `(self, store: HiKVPStore, chunks: List[AtlasDocumentChunk], rope_theta: float = 10...` | — |
| `AtlasMemoryBank.num_layers` | method | L506–L507 | `(self) -> int` | — |
| `AtlasMemoryBank.num_kv_heads` | method | L510–L511 | `(self) -> int` | — |
| `AtlasMemoryBank.head_dim` | method | L514–L515 | `(self) -> int` | — |
| `AtlasMemoryBank.build_from_texts` | method | L519–L720 | `(cls, model: nn.Module, tokenizer: Any, texts: Sequence[str], artifacts: Dict[str,...` | Indexes a sequence of raw text documents (`Doc2KV`) into a persistent pre-RoPE |
| `AtlasMemoryBank.build_from_kg_triples` | method | L724–L772 | `(cls, model: nn.Module, tokenizer: Any, triples: Sequence[Union[AtlasTriple, Tuple...` | Formats Knowledge Graph triples (`KG2KV`) into attention-native factual sentences, |
| `AtlasMemoryBank.retrieve_for_layer` | method | L774–L903 | `(self, layer_idx: int, query_pre_rope: torch.Tensor, device: Union[torch.device, s...` | Retrieves top-k pre-RoPE `(K, V)` leaves per KV head from `self.store` for a given |
| `AtlasMemoryBank.apply_rope` | method | L905–L929 | `(self, k_atlas_pre: torch.Tensor, positions: Optional[torch.Tensor] = None, positi...` | Applies RoPE to retrieved pre-RoPE Atlas keys using either explicit `positions` |
| `AtlasMemoryBank.retrieve_and_rope_for_layer` | method | L931–L966 | `(self, layer_idx: int, query_pre_rope: torch.Tensor, device: Union[torch.device, s...` | Convenience Rectangular Attention adapter combining `retrieve_for_layer(...)` with |
| `AtlasMemoryBank.attach_to_cache` | method | L968–L973 | `(self, cache: Any) -> None` | Attaches this `AtlasMemoryBank` onto a cache instance (`cache.atlas_bank`). |
| `AtlasMemoryBank.detach_from_cache` | method | L975–L980 | `(self, cache: Any) -> None` | Detaches any attached `AtlasMemoryBank` from a cache instance. |
| `AtlasMemoryBank.stats` | method | L982–L997 | `(self) -> Dict[str, Any]` | Combines `HiKVPStore.telemetry()` with Atlas corpus/chunk statistics. |
| `AtlasMemoryBank.save` | method | L999–L1022 | `(self, directory: str) -> str` | Persists the `AtlasMemoryBank` to `directory`: |
| `AtlasMemoryBank.load` | method | L1025–L1066 | `(cls, directory: str, U_Q: Optional[torch.Tensor] = None) -> 'AtlasMemoryBank'` | Loads a previously saved `AtlasMemoryBank` from `directory`. |

### Verbatim Key Code Snippets

#### `consolidate_kg_triples` (`src/stoikov_kv/atlas_memory.py`, L99–L137)
```python
def consolidate_kg_triples(
    triples: Sequence[Union[AtlasTriple, Tuple[str, str, str]]],
    max_inverse_subjects: int = 16,
) -> List[str]:
    """
    MeMo-inspired (`arXiv:2605.15156`) zero-SFT CPU entity consolidation & bidirectional
    surfacing for `KG2KV`:
    1. Deduplicates and groups outgoing attributes per subject (`"{S} | {r1}: {o1}; {r2}: {o2}."`)
       so related facts co-locate in sharp-centroid HiKVP leaf pages.
    2. Emits bounded inverse entity records (`"{O} | inverse_{r}: {s1}, {s2}."`) so `{s_i}` tokens
       follow `{O}` in causal order, curing forward-only `KG2KV` causal value blindness in O(N) CPU.
    """
    fwd: Dict[str, List[str]] = {}
    inv: Dict[Tuple[str, str], List[str]] = {}
    cap = max(1, int(max_inverse_subjects))
    for item in triples:
        if isinstance(item, AtlasTriple):
            subj, rel, obj = item.subject, item.relation, item.obj
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            subj, rel, obj = item[0], item[1], item[2]
        else:
            raise ValueError(
                f"Expected AtlasTriple or 3-tuple (subject, relation, obj), got: {item!r}"
            )
        s_c = " ".join(str(subj).strip().split())
        r_c = " ".join(str(rel).strip().split())
        o_c = " ".join(str(obj).strip().split()).rstrip(".")
        fwd.setdefault(s_c, []).append(f"{r_c}: {o_c}")
        if o_c:
            bucket = inv.setdefault((o_c, r_c), [])
            if len(bucket) < cap and s_c not in bucket:
                bucket.append(s_c)
    out = [f"{s_c} | {'; '.join(rels)}." for s_c, rels in fwd.items()]
    out.extend(
        f"{o_c} | inverse_{r_c}: {', '.join(subs)}."
        for (o_c, r_c), subs in inv.items()
        if subs
    )
    return out
```

#### `rectangular_attention` (`src/stoikov_kv/atlas_memory.py`, L207–L340)
```python
def rectangular_attention(
    q_rope: torch.Tensor,
    k_live_rope: torch.Tensor,
    v_live: torch.Tensor,
    k_atlas_rope: Optional[torch.Tensor] = None,
    v_atlas: Optional[torch.Tensor] = None,
    atlas_valid_mask: Optional[torch.Tensor] = None,
    is_causal_live: bool = True,
) -> torch.Tensor:
    """
    SDPA / FlashAttention-compatible Rectangular Attention adapter combining retrieved
    external Atlas KV prefix tokens `[B, H_kv, T_atlas, D]` with live causal context KV
    tokens `[B, H_kv, T_live, D]`.

    Every query token in `q_rope` `[B, H_q, Q, D]` attends unconditionally to all valid
    Atlas prefix tokens `[0 .. T_atlas - 1]` and causally (when `is_causal_live=True` and
    `Q > 1`) to live KV tokens `[T_atlas .. T_atlas + T_live - 1]`.

    Args:
        q_rope: Query tensor `[B, H_q, Q, D]` (already RoPE-rotated).
        k_live_rope: Live context keys `[B, H_kv, T_live, D]` (already RoPE-rotated).
        v_live: Live context values `[B, H_kv, T_live, D]`.
        k_atlas_rope: Optional retrieved Atlas keys `[B, H_kv, T_atlas, D]` (RoPE-rotated).
        v_atlas: Optional retrieved Atlas values `[B, H_kv, T_atlas, D]`.
        atlas_valid_mask: Optional boolean mask `[T_atlas]` or `[B, H_kv, T_atlas]`
            where `True` indicates valid (non-padded) Atlas tokens.
        is_causal_live: Whether live tokens follow causal masking for `Q > 1`.

    Returns:
        Attention output tensor of shape `[B, H_q, Q, D]`.
    """
    bsz, num_q_heads, q_len, head_dim = q_rope.shape
    num_kv_heads = int(k_live_rope.shape[1])
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )
    q_per_kv = num_q_heads // num_kv_heads
    t_live = int(k_live_rope.shape[2])

    has_atlas = (
        k_atlas_rope is not None
        and v_atlas is not None
        and int(k_atlas_rope.shape[2]) > 0
    )

    if has_atlas:
        assert k_atlas_rope is not None and v_atlas is not None
        t_atlas = int(k_atlas_rope.shape[2])
        k_cat = torch.cat(
            [k_atlas_rope.to(device=q_rope.device, dtype=q_rope.dtype), k_live_rope],
            dim=2,
        )
        v_cat = torch.cat(
            [v_atlas.to(device=q_rope.device, dtype=q_rope.dtype), v_live],
    # ... (79 more lines; see L207-L340)
```

---

## `src/stoikov_kv/artifacts.py` (378 lines)
> Calibrated Artifact Initialization & Secure Loading (`stoikov_kv/artifacts.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `create_mock_artifacts` | def | L32–L291 | `(model: nn.Module, tokenizer: Optional[Any] = None, save_path: Optional[str] = Non...` | Initializes `U_Q`, `head_roles`, `D`, `W_ridge`, and `head_entropy` from a single fast |
| `load_or_create_artifacts` | def | L294–L377 | `(model: nn.Module, artifacts_path: str = 'calibrated_artifacts.pt', tokenizer: Opt...` | Loads `calibrated_artifacts.pt` if it exists on disk and matches `model` dimensions; |

### Verbatim Key Code Snippets

#### `create_mock_artifacts` (`src/stoikov_kv/artifacts.py`, L32–L291)
```python
def create_mock_artifacts(
    model: nn.Module,
    tokenizer: Optional[Any] = None,
    save_path: Optional[str] = None,
    subspace_rank: int = 16,
    dict_atoms: int = 1024,
    ridge_lambda2: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Initializes `U_Q`, `head_roles`, `D`, `W_ridge`, and `head_entropy` from a single fast
    forward pass (`output_attentions=False`) using forward hooks on `q_proj`, `k_proj`,
    and `v_proj`. Never requires `output_attentions=True`.

    Target Shapes:
    - `U_Q`: `[num_layers, num_kv_heads, head_dim, r]` (`r = min(subspace_rank, head_dim)`)
    - `head_roles`: `[num_layers, num_kv_heads]` (`torch.long` in `{0, 1, 2}`)
    - `D`: `[num_layers, head_dim, dict_atoms]`
    - `W_ridge`: `[num_layers, dict_atoms, head_dim]`
    - `head_entropy`: `[num_layers, num_kv_heads]`
    """
    cfg_eff = (
        getattr(model.config, "text_config", None)
        if getattr(model.config, "hidden_size", None) is None
        and getattr(model.config, "text_config", None) is not None
        else model.config
    )
    head_dim = int(
        getattr(cfg_eff, "head_dim", None)
        or (int(cfg_eff.hidden_size) // int(cfg_eff.num_attention_heads))
    )
    eff_rank = min(int(subspace_rank), head_dim)
    dims = _inspect_model_architecture(model, r_subspace=eff_rank, dict_atoms=dict_atoms)
    num_layers = dims["num_layers"]
    num_q_heads = dims["num_q_heads"]
    num_kv_heads = dims["num_kv_heads"]
    q_per_kv = dims["q_per_kv"]
    rope_theta = float(dims["rope_theta"])
    device = dims["device"]
    model_dtype = dims["dtype"]
    layers = dims["layers_module"]

    q_captured: Dict[int, torch.Tensor] = {}
    k_captured: Dict[int, torch.Tensor] = {}
    v_captured: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []

    def _make_hook(store: Dict[int, torch.Tensor], l_idx: int, n_heads: int, apply_rope: bool):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            t = out[0] if isinstance(out, tuple) else out
            bsz, seq_len, _ = t.shape
            reshaped = t.detach().view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            if apply_rope:
                cos, sin = _compute_rope_cos_sin(
                    seq_len=seq_len,
    # ... (205 more lines; see L32-L291)
```

#### `load_or_create_artifacts` (`src/stoikov_kv/artifacts.py`, L294–L377)
```python
def load_or_create_artifacts(
    model: nn.Module,
    artifacts_path: str = "calibrated_artifacts.pt",
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Loads `calibrated_artifacts.pt` if it exists on disk and matches `model` dimensions;
    otherwise initializes artifacts on the fly via `create_mock_artifacts(model)`.
    """
    cfg_eff = (
        getattr(model.config, "text_config", None)
        if getattr(model.config, "hidden_size", None) is None
        and getattr(model.config, "text_config", None) is not None
        else model.config
    )
    head_dim = int(
        getattr(cfg_eff, "head_dim", None)
        or (int(cfg_eff.hidden_size) // int(cfg_eff.num_attention_heads))
    )
    dims = _inspect_model_architecture(model, r_subspace=min(16, head_dim), dict_atoms=1024)
    device = dims["device"]
    dtype = dims["dtype"]

    resolved_path = artifacts_path
    if resolved_path:
        validate_safe_path(resolved_path)
        if not os.path.exists(resolved_path):
            alt = os.path.join("artifacts", os.path.basename(resolved_path))
            if os.path.exists(alt):
                validate_safe_path(alt)
                resolved_path = alt

    if resolved_path and os.path.exists(resolved_path):
        loaded = safe_torch_load(resolved_path, map_location=device)
        if not isinstance(loaded, dict):
            raise ValueError("Invalid calibrated artifacts format: expected dictionary.")
        u_q = loaded.get("U_Q")
        d_mat = loaded.get("D")
        w_mat = loaded.get("W_ridge")
        roles_t = loaded.get("head_roles")
        if (
            isinstance(u_q, torch.Tensor)
            and isinstance(d_mat, torch.Tensor)
            and isinstance(w_mat, torch.Tensor)
            and isinstance(roles_t, torch.Tensor)
            and u_q.ndim == 4
            and u_q.shape[0] == dims["num_layers"]
            and u_q.shape[1] == dims["num_kv_heads"]
            and u_q.shape[2] == dims["head_dim"]
            and roles_t.shape == (dims["num_layers"], dims["num_kv_heads"])
        ):
            if not (torch.isfinite(u_q).all() and torch.isfinite(d_mat).all() and torch.isfinite(w_mat).all()):
                raise ValueError("Calibrated artifacts contain non-finite NaN/Inf tensor values.")
            roles_long = roles_t.to(dtype=torch.long)
            if int(roles_long.min().item()) < 0 or int(roles_long.max().item()) > 3:
    # ... (29 more lines; see L294-L377)
```

---

## `src/stoikov_kv/fallback_model.py` (691 lines)
> Standalone GQA Fallback Model & Tokenizer (`stoikov_kv/fallback_model.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| **`class FallbackQwen2Config`** | class | L27–L45 | `(PretrainedConfig)` | Configuration matching Qwen/Qwen2.5-1.5B-Instruct GQA architecture. |
| `FallbackQwen2Config.__post_init__` | method | L43–L45 | `(self) -> None` | — |
| **`class FallbackTokenizerBatch`** | class | L48–L60 | `(dict)` | Dict-like tokenizer output supporting `.to(device)` and attribute access. |
| `FallbackTokenizerBatch.__getattr__` | method | L51–L55 | `(self, name: str) -> Any` | — |
| `FallbackTokenizerBatch.to` | method | L57–L60 | `(self, device: Any) -> 'FallbackTokenizerBatch'` | — |
| **`class FallbackQwen2Tokenizer`** | class | L63–L195 | `(object)` | Deterministic subword & Unicode script-aware tokenizer for offline testing: |
| `FallbackQwen2Tokenizer.__init__` | method | L71–L95 | `(self, vocab_size: int = 32768) -> None` | — |
| `FallbackQwen2Tokenizer._token_to_id` | method | L97–L123 | `(self, tok: str) -> int` | — |
| `FallbackQwen2Tokenizer._split_text` | method | L125–L152 | `(self, text: str) -> List[str]` | — |
| `FallbackQwen2Tokenizer.encode` | method | L154–L158 | `(self, text: str, add_special_tokens: bool = True) -> List[int]` | — |
| `FallbackQwen2Tokenizer.decode` | method | L160–L173 | `(self, token_ids: Any, skip_special_tokens: bool = True) -> str` | — |
| `FallbackQwen2Tokenizer.__call__` | method | L175–L195 | `(self, text: str \| List[str], return_tensors: Optional[str] = 'pt', truncation: bo...` | — |
| **`class FallbackCausalLMOutput`** | class | L199–L202 | `(object)` | — |
| **`class FallbackQwen2Attention`** | class | L205–L335 | `(nn.Module)` | Standard GQA Self-Attention module computing genuine scaled dot-product causal attention |
| `FallbackQwen2Attention.__init__` | method | L211–L233 | `(self, config: FallbackQwen2Config, layer_idx: int) -> None` | — |
| `FallbackQwen2Attention.forward` | method | L235–L335 | `(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,...` | — |
| **`class FallbackQwen2DecoderLayer`** | class | L338–L357 | `(nn.Module)` | — |
| `FallbackQwen2DecoderLayer.__init__` | method | L339–L341 | `(self, config: FallbackQwen2Config, layer_idx: int) -> None` | — |
| `FallbackQwen2DecoderLayer.forward` | method | L343–L357 | `(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,...` | — |
| **`class FallbackQwen2InnerModel`** | class | L360–L366 | `(nn.Module)` | — |
| `FallbackQwen2InnerModel.__init__` | method | L361–L366 | `(self, config: FallbackQwen2Config) -> None` | — |
| **`class FallbackQwen2ForCausalLM`** | class | L369–L690 | `(nn.Module)` | Standalone GQA CausalLM matching `Qwen/Qwen2.5-1.5B-Instruct` architecture. |
| `FallbackQwen2ForCausalLM.__init__` | method | L376–L389 | `(self, config: Optional[FallbackQwen2Config] = None, device: Optional[Any] = None,...` | — |
| `FallbackQwen2ForCausalLM.device` | method | L392–L393 | `(self) -> torch.device` | — |
| `FallbackQwen2ForCausalLM.dtype` | method | L396–L397 | `(self) -> torch.dtype` | — |
| `FallbackQwen2ForCausalLM._init_structured_weights` | method | L400–L567 | `(self, seed: int = 42) -> None` | — |
| `FallbackQwen2ForCausalLM.forward` | method | L569–L610 | `(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, pas...` | — |
| `FallbackQwen2ForCausalLM.generate` | method | L613–L690 | `(self, input_ids: torch.Tensor, max_new_tokens: int = 20, do_sample: bool = False,...` | Generate tokens autoregressively with optional `past_key_values` (`StoikovKVCache`). |

### Verbatim Key Code Snippets

#### `FallbackQwen2Attention.forward` (`src/stoikov_kv/fallback_model.py`, L235–L335)
```python
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = True,
        past_key_value: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        past_seen = 0
        if past_key_value is not None and hasattr(past_key_value, "get_seq_length"):
            past_seen = int(past_key_value.get_seq_length(self.layer_idx))

        cos_full, sin_full = _compute_rope_cos_sin(
            seq_len=past_seen + q_len,
            head_dim=self.head_dim,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            rope_theta=self.rope_theta,
        )
        cos = cos_full[:, :, past_seen : past_seen + q_len, :]
        sin = sin_full[:, :, past_seen : past_seen + q_len, :]
        q_rope, k_rope = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None and hasattr(past_key_value, "update"):
            k_rope, v = past_key_value.update(
                k_rope, v, self.layer_idx, cache_kwargs={"sin": sin, "cos": cos}
            )

        kv_len = int(k_rope.shape[-2])

        if not output_attentions:
            has_padding = (
                attention_mask is not None
                and attention_mask.numel() > 0
                and not bool(torch.all(attention_mask != 0).item())
            )
            use_native_gqa = self.num_key_value_groups > 1 and self.head_dim <= 256
            if q_len == 1 and not has_padding:
                if use_native_gqa:
                    attn_output = F.scaled_dot_product_attention(
                        q_rope, k_rope, v, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=True
                    )
                else:
                    k_rep = _repeat_kv(k_rope, self.num_key_value_groups)
                    v_rep = _repeat_kv(v, self.num_key_value_groups)
                    attn_output = F.scaled_dot_product_attention(
                        q_rope, k_rep, v_rep, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
            elif q_len == kv_len and not has_padding:
                if use_native_gqa:
                    attn_output = F.scaled_dot_product_attention(
    # ... (46 more lines; see L235-L335)
```

#### `FallbackQwen2ForCausalLM.forward` (`src/stoikov_kv/fallback_model.py`, L569–L610)
```python
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        output_attentions: bool = False,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> FallbackCausalLMOutput:
        if not getattr(self.config, "output_attentions", True) and output_attentions:
            if getattr(self.config, "_attn_implementation", "eager") in ("flash_attention_2", "sdpa_no_attn"):
                raise RuntimeError(
                    f"Model attention backend '{self.config._attn_implementation}' does not support output_attentions=True."
                )

        hidden = self.model.embed_tokens(input_ids)
        all_attns: List[torch.Tensor] = []
        past_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.model.layers:
            hidden, attn_w, kv = layer(
                hidden,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                past_key_value=past_key_values,
            )
            if output_attentions and attn_w is not None:
                all_attns.append(attn_w)
            if use_cache and past_key_values is None and kv is not None:
                past_kv.append(kv)

        # Return full sequence logits when q_len <= 64 (supports single-step decoding and parallel
        # speculative verification of gamma_spec tokens), or last-token logits during long prefill.
        if hidden.shape[1] <= 64 or kwargs.get("return_all_logits", False):
            logits = torch.matmul(hidden, self.model.embed_tokens.weight.T)
        else:
            logits = torch.matmul(hidden[:, -1:, :], self.model.embed_tokens.weight.T)

        return FallbackCausalLMOutput(
            logits=logits,
            past_key_values=past_key_values if past_key_values is not None else past_kv,
            attentions=tuple(all_attns) if output_attentions else None,
        )
```

---

## `src/stoikov_kv/qwen_engine.py` (Native Continuous Batching + Triton Ragged GQA + Bucketed CUDA Graphs)
> Option A native engine achieving `vLLM 0.27.1` throughput parity (`369.4 tok/s` AC, `9.4 ms` p50 TTFT, `15.8/17.0/17.5 ms` ITL, `100%` Goodput, `85.0%` KV saved).

| Symbol | Kind | Role |
|---|---|---|
| `StoikovQwenContinuousEngine` | class | Pre-allocated unified KV slab + `O(1)` swap-and-pop slot allocator + continuous batching scheduler. |
| `_triton_ragged_gqa_flash_decode` | kernel | Fused Triton ragged GQA FlashDecoding kernel supporting heterogeneous per-slot sequence lengths (`max_err = 0.000244`). |
| `_capture_decode_graph` | method | Captures bucketed CUDA Graphs across fixed batch buckets `B ∈ {1, 2, 4, 8, 16, 32}` to eliminate Python/cuBLAS launch overhead (`74.4 ms → 15.8 ms` p50 ITL). |

---

## `src/stoikov_kv/vllm_connector.py` (Native `vLLM 0.27.1` V1 Async CUDA Stream Connector)
> Option B native integration running StoikovKV's 3-tier heterogeneous compression asynchronously inside `vLLM 0.27.1` V1 (`370.3 tok/s` AC = `98.9%` of `vllm_fp8`, `84.5%` compressed tier saved).

| Symbol | Kind | Role |
|---|---|---|
| `StoikovVLLMConnector` | class | Implements the `vLLM` V1 `KVConnectorBase` lifecycle (`start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`) on a dedicated non-blocking CUDA stream. |
| `StoikovOffloadWorker` | class | Asynchronous background compression/decompression worker routing `vLLM` paged blocks through `StoikovKVCache`'s 3-tier codec without stalling `vLLM`'s scheduler. |

---

## `src/stoikov_kv/event_bus.py` (Zero-JVM Kafka-Style Unified Event Bus)
> Lightweight, zero-dependency, Kafka-semantics partitioned event broker backing inference telemetry, OTel spans, and session-affinity routing (`tests/test_event_bus.py`: `4/4` PASS).

| Symbol | Kind | Role |
|---|---|---|
| `EventRecord` | dataclass | Immutable topic/partition/offset/key/payload/timestamp envelope. |
| `TopicPartition` | class | Bounded ring-buffered partition with monotonic offset tracking and optional JSONL write-ahead log (WAL). |
| `TopicBroker` | class | Partitioned pub/sub broker (`publish`, `subscribe`, `consume`, `commit_offset`, `replay`) with deterministic FNV-1a key hashing (`hash(session_id) % P`) for warm prefix KV-cache affinity. |

---

## `src/stoikov_kv/_security.py` (376 lines)
> Security primitives for StoikovKV (`stoikov_kv/_security.py`).

| Symbol | Kind | Lines | Signature / Bases | Summary |
|---|---|---|---|---|
| `_current_uid` | def | L32–L33 | `() -> Optional[int]` | — |
| `_verify_private_dir` | def | L36–L52 | `(path: str) -> bool` | Verifies `path` is a real directory (not a symlink) owned by current UID with `0o700` mode. |
| `_ensure_private_cache_env` | def | L55–L88 | `(env_var: str, subname: str, insecure_legacy: str) -> str` | — |
| `ensure_secure_triton_cache_dir` | def | L91–L93 | `() -> str` | Configures `TRITON_CACHE_DIR` to a private, non-symlink, UID-owned `0o700` directory. |
| `ensure_secure_mpl_cache_dir` | def | L96–L98 | `() -> str` | Configures `MPLCONFIGDIR` to a private, non-symlink, UID-owned `0o700` directory. |
| `_check_no_symlinks_under_base` | def | L101–L110 | `(target_no_resolve: Path, base_dir: Path) -> None` | — |
| `validate_safe_path` | def | L113–L163 | `(path: Union[str, os.PathLike], *, reject_parent_traversal: bool = True, allowed_r...` | Validates a filesystem path against null-byte injection, `..` traversal segments, |
| `safe_open_regular_read` | def | L167–L199 | `(path: Union[str, os.PathLike], *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> Itera...` | Opens `path` atomically with `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC` and verifies via `os.fstat(fd)` |
| `secure_makedirs` | def | L202–L219 | `(path: Union[str, os.PathLike], *, allowed_roots: Optional[Sequence[Union[str, os....` | Creates directory `path` with `0o700` permissions after path/symlink validation. |
| `secure_atomic_write_bytes` | def | L222–L252 | `(path: Union[str, os.PathLike], data: bytes, *, allowed_roots: Optional[Sequence[U...` | Atomically writes `data` to `path` with `0o600` mode, refusing symlink targets. |
| `secure_torch_save` | def | L255–L285 | `(obj: Any, path: Union[str, os.PathLike], *, allowed_roots: Optional[Sequence[Unio...` | Atomically saves PyTorch state `obj` to `path` with `0o600` owner-only permissions. |
| `safe_torch_load` | def | L288–L299 | `(path: Union[str, os.PathLike], *, map_location: Any = 'cpu', max_bytes: int = MAX...` | Safely loads a PyTorch checkpoint from an `O_NOFOLLOW` FD using `weights_only=True` |
| `generate_session_id` | def | L302–L304 | `() -> str` | Returns a 192-bit cryptographically random URL-safe session identifier. |
| `validate_session_id` | def | L307–L315 | `(session_id: Optional[str]) -> str` | Validates a client-supplied `session_id` or generates a secure fresh ID when omitted. |
| `verify_api_key` | def | L318–L327 | `(provided_header: Optional[str], expected_key: Optional[str]) -> bool` | Constant-time Bearer / raw API key check (`True` when no `expected_key` is configured). |
| `is_trusted_host_header` | def | L330–L344 | `(host_header: Optional[str], bind_host: str) -> bool` | Validates HTTP `Host` header against DNS rebinding when bound to loopback. |
| `sanitize_chat_content` | def | L347–L357 | `(text: str, max_chars: int = 65536) -> str` | Strips NUL/control characters and neutralizes raw line-start `System:`/`User:`/`Assistant:` |
| `require_finite_float` | def | L360–L367 | `(val: Any, name: str, lo: float, hi: float) -> float` | Parses `val` as a finite float strictly within `[lo, hi]`, rejecting `bool`/`NaN`/`Inf`. |
| `require_bounded_int` | def | L370–L376 | `(val: Any, name: str, lo: int, hi: int) -> int` | Parses `val` as an integer strictly within `[lo, hi]`, rejecting `bool`/floats. |

### Verbatim Key Code Snippets

#### `ensure_secure_triton_cache_dir` (`src/stoikov_kv/_security.py`, L91–L93)
```python
def ensure_secure_triton_cache_dir() -> str:
    """Configures `TRITON_CACHE_DIR` to a private, non-symlink, UID-owned `0o700` directory."""
    return _ensure_private_cache_env("TRITON_CACHE_DIR", "triton", "/tmp/triton_stoikov")
```

#### `validate_safe_path` (`src/stoikov_kv/_security.py`, L113–L163)
```python
def validate_safe_path(
    path: Union[str, os.PathLike],
    *,
    reject_parent_traversal: bool = True,
    allowed_roots: Optional[Sequence[Union[str, os.PathLike]]] = None,
) -> Path:
    """
    Validates a filesystem path against null-byte injection, `..` traversal segments,
    leaf/intermediate symlinks, and optional `allowed_roots` containment.
    """
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise ValueError("Filesystem path must be a non-empty string.")
    if "\x00" in raw_str:
        raise ValueError("Null byte detected in filesystem path.")

    p = Path(raw_str)
    if reject_parent_traversal and ".." in p.parts:
        raise ValueError(f"Parent directory traversal ('..') is forbidden in path: {raw_str!r}")

    abs_no_resolve = Path(os.path.abspath(raw_str))
    if os.path.islink(abs_no_resolve):
        raise ValueError(f"Symlink target refused in security-sensitive path: {raw_str!r}")

    # Check relative segments and segments beneath cwd, tempdir, and allowed_roots for intermediate symlinks
    check_bases = [Path(os.getcwd()), Path(os.path.abspath(tempfile.gettempdir()))]
    if allowed_roots is not None:
        check_bases.extend(Path(os.path.abspath(os.fspath(r))) for r in allowed_roots)
    for base in check_bases:
        _check_no_symlinks_under_base(abs_no_resolve, base)

    # Also check up to 4 immediate parent levels on arbitrary absolute paths
    anc = abs_no_resolve.parent
    for _ in range(4):
        if anc == anc.parent:
            break
        if os.path.islink(anc):
            raise ValueError(f"Symlink ancestor directory refused in path: {str(anc)!r}")
        anc = anc.parent

    resolved = abs_no_resolve.resolve(strict=False)
    if allowed_roots is not None:
        ok = False
        for root in allowed_roots:
            root_res = Path(os.path.abspath(os.fspath(root))).resolve(strict=False)
            if resolved == root_res or root_res in resolved.parents:
                ok = True
                break
        if not ok:
            raise ValueError(f"Path {raw_str!r} escapes permitted root directories.")
    return resolved
```

#### `secure_atomic_write_bytes` (`src/stoikov_kv/_security.py`, L222–L252)
```python
def secure_atomic_write_bytes(
    path: Union[str, os.PathLike],
    data: bytes,
    *,
    allowed_roots: Optional[Sequence[Union[str, os.PathLike]]] = None,
) -> str:
    """Atomically writes `data` to `path` with `0o600` mode, refusing symlink targets."""
    target = validate_safe_path(path, allowed_roots=allowed_roots)
    parent = target.parent
    os.makedirs(parent, mode=0o700, exist_ok=True)
    if os.path.islink(target):
        raise ValueError(f"Refusing to overwrite symlink: {str(target)!r}")

    fd, tmp_path = tempfile.mkstemp(dir=str(parent), prefix=".tmp_skv_")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.path.islink(target):
            raise ValueError(f"TOCTOU symlink detected at target: {str(target)!r}")
        os.replace(tmp_path, str(target))
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return str(target)
```

#### `safe_torch_load` (`src/stoikov_kv/_security.py`, L288–L299)
```python
def safe_torch_load(
    path: Union[str, os.PathLike],
    *,
    map_location: Any = "cpu",
    max_bytes: int = MAX_CHECKPOINT_BYTES,
) -> Any:
    """
    Safely loads a PyTorch checkpoint from an `O_NOFOLLOW` FD using `weights_only=True`
    (blocking both pickle RCE and symlink TOCTOU races).
    """
    with safe_open_regular_read(path, max_bytes=max_bytes) as fobj:
        return torch.load(fobj, map_location=map_location, weights_only=True)
```

---
