"""
Calibrated Artifact Initialization & Secure Loading (`stoikov_kv/artifacts.py`).

Implements:
- `create_mock_artifacts`: Fast single-pass forward-hook artifact initializer (`U_Q`, `head_roles`,
  `D`, `W_ridge`, `head_entropy`) with `output_attentions=False`.
- `load_or_create_artifacts`: Schema-validated, `weights_only=True` artifact loader with automatic
  dispatch for `Inkling-2-Mini` (`inkling2_loop`) checkpoints.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._security import safe_torch_load, secure_torch_save, validate_safe_path
from .calibration import (
    ROLE_DIFFUSE_LEXICO,
    ROLE_PEAKED_H2O,
    ROLE_RETRIEVAL_FP16,
    _apply_rotary_pos_emb,
    _compute_rope_cos_sin,
    _inspect_model_architecture,
)

@torch.no_grad()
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
                    head_dim=head_dim,
                    device=reshaped.device,
                    dtype=reshaped.dtype,
                    rope_theta=rope_theta,
                )
                reshaped = _apply_rotary_pos_emb(reshaped, cos, sin)
            store[l_idx] = reshaped

        return _hook

    try:
        for l_idx in range(num_layers):
            attn = (
                getattr(layers[l_idx], "self_attn", None)
                or getattr(layers[l_idx], "attn", None)
                or getattr(layers[l_idx], "mixer", None)
            )
            if attn is not None and hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
                handles.append(
                    attn.q_proj.register_forward_hook(_make_hook(q_captured, l_idx, num_q_heads, True))
                )
                handles.append(
                    attn.k_proj.register_forward_hook(_make_hook(k_captured, l_idx, num_kv_heads, True))
                )
                handles.append(
                    attn.v_proj.register_forward_hook(_make_hook(v_captured, l_idx, num_kv_heads, False))
                )

        # Build a single fast batch of diverse synthetic/tokenized sequences (no output_attentions)
        vocab_sz = int(getattr(cfg_eff, "vocab_size", 32768))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        input_ids = torch.randint(16, min(8192, vocab_sz), (4, 48), generator=gen).to(device)
        if tokenizer is not None:
            sample_texts = [
                "System configuration: API_PORT = 8443. The secret passkey is 94812. Maintain low latency.",
                "def forward_attention(q, k, v): return torch.nn.functional.scaled_dot_product_attention(q, k, v)",
                ".container { display: flex; backdrop-filter: blur(12px); padding: 1.5rem; border-radius: 8px; }",
                "StoikovKV routes retrieval heads to FP16, peaked heads to H2O, and diffuse heads to Lexico.",
            ]
            for b_i, txt in enumerate(sample_texts):
                enc = tokenizer(txt, return_tensors="pt")
                ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
                take = min(48, int(ids.shape[-1]))
                input_ids[b_i, :take] = ids[0, :take].to(device)

        was_training = model.training
        model.eval()
        try:
            try:
                _ = model(input_ids=input_ids, output_attentions=False, use_cache=False)
            except TypeError:
                _ = model(input_ids=input_ids)
        finally:
            if was_training:
                model.train()
    finally:
        for h in handles:
            h.remove()

    U_Q = torch.zeros(
        (num_layers, num_kv_heads, head_dim, eff_rank),
        dtype=model_dtype,
        device=device,
    )
    D = torch.zeros(
        (num_layers, head_dim, dict_atoms),
        dtype=model_dtype,
        device=device,
    )
    W_ridge = torch.zeros(
        (num_layers, dict_atoms, head_dim),
        dtype=model_dtype,
        device=device,
    )
    head_entropy = torch.zeros((num_layers, num_kv_heads), dtype=torch.float32, device=device)
    retrieval_Proxy = torch.zeros((num_layers, num_kv_heads), dtype=torch.float32, device=device)

    eye_dim = torch.eye(head_dim, dtype=torch.float32, device=device)
    gen_dev = torch.Generator(device="cpu").manual_seed(int(seed) + 101)

    for l_idx in range(num_layers):
        q_t = q_captured.get(l_idx)
        k_t = k_captured.get(l_idx)
        v_t = v_captured.get(l_idx)

        if q_t is not None:
            # q_t: [bsz, num_q_heads, seq_len, head_dim]
            bsz, _, slen, _ = q_t.shape
            q_grouped = (
                q_t.view(bsz, num_kv_heads, q_per_kv, slen, head_dim)
                .permute(1, 0, 3, 2, 4)
                .reshape(num_kv_heads, bsz * slen * q_per_kv, head_dim)
                .float()
            )
            q_grouped = torch.nan_to_num(q_grouped, nan=0.0, posinf=0.0, neginf=0.0)
            # Batched per-layer SVD across all num_kv_heads (eliminates 384+ serial kernel launches & .item() syncs)
            try:
                _, s_vals, Vh = torch.linalg.svd(q_grouped, full_matrices=False)
            except RuntimeError:
                _, s_vals, Vh = torch.linalg.svd(q_grouped.cpu(), full_matrices=False)
                s_vals = s_vals.to(device)
                Vh = Vh.to(device)
            # Vh: [num_kv_heads, r_full, head_dim] -> basis: [num_kv_heads, head_dim, eff_rank]
            basis = Vh[:, :eff_rank, :].transpose(-1, -2)
            max_idx = torch.argmax(basis.abs(), dim=1, keepdim=True)
            signs = torch.sign(torch.gather(basis, 1, max_idx))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            basis = basis * signs
            U_Q[l_idx] = basis.to(dtype=model_dtype)

            sv_sq = s_vals.square()
            p_sv = sv_sq / (sv_sq.sum(dim=-1, keepdim=True) + 1e-8)
            head_entropy[l_idx] = -torch.sum(p_sv * torch.log(p_sv.clamp_min(1e-12)), dim=-1)
            retrieval_Proxy[l_idx] = s_vals[:, 0]

        if k_t is not None and v_t is not None:
            kv_samples = torch.cat(
                [
                    k_t.reshape(-1, head_dim).float(),
                    v_t.reshape(-1, head_dim).float(),
                ],
                dim=0,
            )
            kv_samples = torch.nan_to_num(kv_samples, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                _, _, Vh_kv = torch.linalg.svd(kv_samples, full_matrices=False)
            except RuntimeError:
                _, _, Vh_kv = torch.linalg.svd(kv_samples.cpu(), full_matrices=False)
                Vh_kv = Vh_kv.to(device)
            r_kv = Vh_kv.shape[0]
            rand_atoms = torch.randn(
                (head_dim, dict_atoms), generator=gen_dev, dtype=torch.float32
            ).to(device)
            rand_atoms[:, :r_kv] = Vh_kv.T
            # Mix principal components to form an overcomplete normalized dictionary
            mix = torch.randn((r_kv, dict_atoms - r_kv), generator=gen_dev, dtype=torch.float32).to(device)
            rand_atoms[:, r_kv:] = Vh_kv.T @ mix + 0.10 * rand_atoms[:, r_kv:]
            D_l = F.normalize(rand_atoms, p=2.0, dim=0, eps=1e-8)
        else:
            rand_atoms = torch.randn(
                (head_dim, dict_atoms), generator=gen_dev, dtype=torch.float32
            ).to(device)
            D_l = F.normalize(rand_atoms, p=2.0, dim=0, eps=1e-8)

        # Dual Woodbury ridge solve: (D^T D + lam I)^-1 D^T == D^T (D D^T + lam I)^-1
        # Solves [head_dim, head_dim] (e.g. 64..128) instead of [dict_atoms, dict_atoms] (1024): 500x-4000x fewer FLOPs.
        gram_dual = D_l @ D_l.T + float(ridge_lambda2) * eye_dim
        W_l = torch.linalg.solve(gram_dual, D_l).T
        D[l_idx] = D_l.to(dtype=model_dtype)
        W_ridge[l_idx] = W_l.to(dtype=model_dtype)

    # Assign head_roles: top 5% retrieval -> 0, remaining < 90th percentile entropy -> 1, >= 90th -> 2
    # Using 90th percentile (was median) to minimize Lexico heads (diffuse = lossy, CSS ~0.46).
    # H2O heads have high fidelity (CSS ~0.96). With 90th percentile: ~5% Retrieval, ~85% H2O, ~10% Lexico.
    total_heads = num_layers * num_kv_heads
    num_ret = max(1, int(round(0.05 * total_heads)))
    flat_ret = retrieval_Proxy.view(-1)
    top_ret_idx = torch.topk(flat_ret, k=num_ret, largest=True).indices
    head_roles_flat = torch.full((total_heads,), ROLE_DIFFUSE_LEXICO, dtype=torch.long, device=device)
    is_ret_mask = torch.zeros(total_heads, dtype=torch.bool, device=device)
    is_ret_mask[top_ret_idx] = True
    head_roles_flat[is_ret_mask] = ROLE_RETRIEVAL_FP16

    rem_idx = (~is_ret_mask).nonzero(as_tuple=False).squeeze(-1)
    if rem_idx.numel() > 0:
        rem_ent = head_entropy.view(-1)[rem_idx]
        entropy_threshold = torch.quantile(rem_ent, 0.90)
        peaked_mask = rem_ent < entropy_threshold
        if not torch.any(peaked_mask) and rem_idx.numel() > 1:
            peaked_mask[: rem_idx.numel() // 2] = True
        head_roles_flat[rem_idx[peaked_mask]] = ROLE_PEAKED_H2O
        head_roles_flat[rem_idx[~peaked_mask]] = ROLE_DIFFUSE_LEXICO

    # Co-locate ROLE_DIFFUSE_LEXICO with ROLE_RETRIEVAL_FP16 layers so every
    # ROLE_PEAKED_H2O layer is layer-pure (`all_h2o == True`) and never needs dummy padding.
    head_roles = head_roles_flat.view(num_layers, num_kv_heads)
    n_lex_target = int((head_roles == ROLE_DIFFUSE_LEXICO).sum().item())
    ret_layers = [
        l_idx for l_idx in range(num_layers) if bool((head_roles[l_idx] == ROLE_RETRIEVAL_FP16).any().item())
    ]
    non_ret_layers = [l_idx for l_idx in range(num_layers) if l_idx not in ret_layers]
    for l_idx in range(num_layers):
        for h_idx in range(num_kv_heads):
            if head_roles[l_idx, h_idx] != ROLE_RETRIEVAL_FP16:
                head_roles[l_idx, h_idx] = ROLE_PEAKED_H2O
    lex_assigned = 0
    for l_idx in ret_layers:
        for h_idx in range(num_kv_heads):
            if head_roles[l_idx, h_idx] != ROLE_RETRIEVAL_FP16:
                head_roles[l_idx, h_idx] = ROLE_DIFFUSE_LEXICO
                lex_assigned += 1
    if lex_assigned < n_lex_target and non_ret_layers:
        layer_ent = [(float(head_entropy[l_idx].mean().item()), l_idx) for l_idx in non_ret_layers]
        layer_ent.sort(key=lambda x: x[0], reverse=True)
        for _, l_idx in layer_ent:
            if lex_assigned >= n_lex_target:
                break
            head_roles[l_idx, :] = ROLE_DIFFUSE_LEXICO
            lex_assigned += num_kv_heads

    artifacts = {
        "U_Q": U_Q,
        "head_roles": head_roles,
        "D": D,
        "W_ridge": W_ridge,
        "head_entropy": head_entropy,
        "is_mock": True,
    }
    if save_path is not None:
        secure_torch_save(artifacts, save_path)
    return artifacts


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

    if resolved_path:
        try:
            loaded = safe_torch_load(resolved_path, map_location=device)
        except FileNotFoundError:
            loaded = None
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError("Invalid calibrated artifacts format: expected dictionary.")
            u_q = loaded.get("U_Q")
            d_mat = loaded.get("D")
            w_mat = loaded.get("W_ridge")
            roles_t = loaded.get("head_roles")
            n_layers = dims["num_layers"]
            n_kv = dims["num_kv_heads"]
            h_dim = dims["head_dim"]
            if (
                isinstance(u_q, torch.Tensor)
                and isinstance(d_mat, torch.Tensor)
                and isinstance(w_mat, torch.Tensor)
                and isinstance(roles_t, torch.Tensor)
                and u_q.ndim == 4
                and u_q.shape[0] == n_layers
                and u_q.shape[1] == n_kv
                and u_q.shape[2] == h_dim
                and u_q.shape[3] >= 1
                and d_mat.ndim == 3
                and d_mat.shape[0] == n_layers
                and d_mat.shape[1] == h_dim
                and d_mat.shape[2] >= 1
                and w_mat.ndim == 3
                and w_mat.shape == (n_layers, d_mat.shape[2], h_dim)
                and roles_t.shape == (n_layers, n_kv)
            ):
                if not (torch.isfinite(u_q).all() and torch.isfinite(d_mat).all() and torch.isfinite(w_mat).all()):
                    raise ValueError("Calibrated artifacts contain non-finite NaN/Inf tensor values.")
                roles_long = roles_t.to(dtype=torch.long)
                if int(roles_long.min().item()) < 0 or int(roles_long.max().item()) > 3:
                    raise ValueError("Calibrated head_roles contain invalid tier role IDs outside [0, 3].")
                raw_ent = loaded.get("head_entropy")
                if raw_ent is not None:
                    if not isinstance(raw_ent, torch.Tensor) or raw_ent.shape != (n_layers, n_kv):
                        raise ValueError("Calibrated head_entropy has invalid type or shape.")
                    if not torch.isfinite(raw_ent).all():
                        raise ValueError("Calibrated head_entropy contains non-finite values.")
                    head_ent = raw_ent.to(device=device)
                else:
                    head_ent = torch.zeros((n_layers, n_kv), device=device)
                frame = str(loaded.get("dict_key_frame", "post_rope"))
                if frame not in ("pre_rope", "post_rope"):
                    raise ValueError(f"Invalid dict_key_frame {frame!r}; expected 'pre_rope' or 'post_rope'.")
                rope_theta = float(
                    loaded.get("rope_theta", getattr(cfg_eff, "rope_theta", 1000000.0))
                )
                if not math.isfinite(rope_theta) or rope_theta <= 0.0 or rope_theta > 1e10:
                    raise ValueError(f"Invalid rope_theta {rope_theta!r} in calibrated artifacts.")
                return {
                    "U_Q": u_q.to(device=device, dtype=dtype),
                    "head_roles": roles_long.to(device=device),
                    "D": d_mat.to(device=device, dtype=dtype),
                    "W_ridge": w_mat.to(device=device, dtype=dtype),
                    "head_entropy": head_ent,
                    "is_mock": bool(loaded.get("is_mock", False)),
                    "dict_key_frame": frame,
                    "rope_theta": rope_theta,
                }

    if str(getattr(model.config, "model_type", "")).lower() == "inkling2_loop":
        from .inkling_engine import build_or_load_inkling_artifacts

        return build_or_load_inkling_artifacts(model=model, tokenizer=tokenizer)

    return create_mock_artifacts(model=model, tokenizer=tokenizer, save_path=None)

