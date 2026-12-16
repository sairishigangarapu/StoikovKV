"""
Online Quantitative Microstructure & Regime-Change Controller (`stoikov_kv/controller.py`).

Implements:
- `stoikov_control_step`: Exact Avellaneda-Stoikov (2008) reservation skew and optimal half-spread.
- `OnlineRegimeChangeController` (legacy alias `HMMTopicShiftController`):
  Combines Avellaneda-Stoikov inventory pressure, Hawkes (1971) self-exciting arrival intensity,
  Almgren-Chriss (2001) convex overload urgency, GLFT (2013) terminal barrier, and VPIN-gated
  regime-shift decay (`beta_shift = 0.65` vs `beta_stationary = 1.0`).
- Bounded ring-buffer `step_history` (`deque(maxlen=max_history)`) so long-running inference
  sessions never accumulate unbounded per-step telemetry dictionaries in RAM.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


_INV_SINH_2: float = 1.0 / math.sinh(2.0)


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
    q_f = float(inventory_q)
    s2_f = float(sigma_sq)
    g_f = float(gamma_risk)
    k_f = float(kappa_arrival)
    if not math.isfinite(q_f):
        q_f = 0.0
    if not math.isfinite(s2_f):
        s2_f = 0.0
    if not math.isfinite(g_f):
        g_f = 0.5
    if not math.isfinite(k_f):
        k_f = 1.5
    g = max(g_f, 1e-4)
    k = max(k_f, 1e-4)
    s2 = max(s2_f, 0.0)
    skew = q_f * g * s2
    half_spread = 0.5 * g * s2 + (1.0 / g) * math.log(1.0 + g / k)
    return skew, half_spread


@dataclass
class OnlineRegimeChangeController:
    """
    Online Avellaneda-Stoikov Inventory & Regime-Change Controller for StoikovKV
    (exported with legacy alias `HMMTopicShiftController`):
    - Tracks EMA centroid and instantaneous drift volatility `sigma_t^2 = ema_dev^2`.
    - Computes normalized KV inventory pressure `q_t = clip((L_t - L_target) / L_target, -1, 1)`
      and applies the Avellaneda-Stoikov reservation skew `q_t * gamma * sigma_t^2` and optimal
      half-spread `delta*` to adapt `keep_ratio` smoothly.
    - Triggers a single-step shift decay (`beta_t = beta_shift = 0.65`) on regime shifts (`z > 1.4`).
    """

    beta_stationary: float = 1.0
    beta_shift: float = 0.65
    keep_ratio: float = 0.20
    s_budget: int = 16
    shift_z_threshold: float = 1.4
    ema_alpha: float = 0.15
    enable_hmm_decay: bool = True
    enable_stoikov_control: bool = True
    gamma_risk: float = 0.5
    kappa_arrival: float = 1.5
    inventory_target_tokens: int = 2048
    hawkes_alpha: float = 0.6
    hawkes_beta: float = 0.25
    vpin_threshold: float = 0.42
    max_h2o_tokens: int = 0
    max_history: int = 256

    # Runtime state
    ema_centroid: Optional[torch.Tensor] = None
    ema_signed_drift: Optional[torch.Tensor] = None
    ema_abs_step: float = 0.0
    ema_dev: float = 0.05
    last_z_score: float = 0.0
    last_vpin: float = 0.0
    last_beta_t: float = 1.0
    last_kappa_t: float = 1.5
    last_liquidity_rebate: float = 0.0
    last_inventory_q: float = 0.0
    last_reservation_skew: float = 0.0
    last_half_spread: float = 0.0
    last_keep_ratio: float = 0.20
    shift_events: int = 0
    step_history: Deque[Dict[str, float]] = field(init=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.ema_alpha) and 0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be finite in (0, 1], got {self.ema_alpha!r}")
        if not (math.isfinite(self.hawkes_beta) and self.hawkes_beta >= 0.0):
            raise ValueError(f"hawkes_beta must be finite and >= 0, got {self.hawkes_beta!r}")
        if not (math.isfinite(self.keep_ratio) and 0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be finite in (0, 1], got {self.keep_ratio!r}")
        if not (math.isfinite(self.beta_shift) and 0.0 < self.beta_shift <= 1.0):
            raise ValueError(f"beta_shift must be finite in (0, 1], got {self.beta_shift!r}")
        maxlen = max(0, int(self.max_history))
        self.step_history = deque(maxlen=maxlen)

    def reset(self) -> None:
        self.ema_centroid = None
        self.ema_signed_drift = None
        self.ema_abs_step = 0.0
        self.ema_dev = 0.05
        self.last_z_score = 0.0
        self.last_vpin = 0.0
        self.last_beta_t = self.beta_stationary if self.enable_hmm_decay else 1.0
        self.last_kappa_t = self.kappa_arrival
        self.last_liquidity_rebate = 0.0
        self.last_inventory_q = 0.0
        self.last_reservation_skew = 0.0
        self.last_half_spread = 0.0
        self.last_keep_ratio = self.keep_ratio
        self.shift_events = 0
        self.step_history.clear()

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
            k_static = float(self.keep_ratio)
            if self.max_h2o_tokens > 0 and seq_len > 0:
                k_static = min(k_static, float(self.max_h2o_tokens) / float(seq_len))
            self.last_keep_ratio = k_static
            return k_static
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
            q_ac = (math.sinh(2.0 * q_t) * _INV_SINH_2) if q_t > 0.0 else 0.0
            carry_skew = skew + 0.35 * k0 * q_ac
            k_dyn = max(max(0.08, 0.65 * k0), min(k0, k0 - carry_skew + 0.12 * liq_rebate))
        if self.max_h2o_tokens > 0 and seq_len > 0:
            k_dyn = min(k_dyn, float(self.max_h2o_tokens) / float(seq_len))
        self.last_keep_ratio = float(k_dyn)
        return self.last_keep_ratio

    def _update_drift_and_microstructure(self, feat: torch.Tensor, min_dev_floor: float = 0.04) -> float:
        """Updates spherical EMA centroid, directional VPIN toxicity, and Hawkes arrival `kappa_t`."""
        raw_cpu = feat.detach().to(device="cpu", dtype=torch.float32).flatten()
        if raw_cpu.numel() == 0 or not bool(torch.isfinite(raw_cpu).all().item()):
            return self.beta_stationary
        feat_cpu = F.normalize(raw_cpu, p=2.0, dim=0, eps=1e-8)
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
            one_minus_a = 1.0 - self.ema_alpha
            self.ema_signed_drift = one_minus_a * self.ema_signed_drift + self.ema_alpha * delta_vec
            self.ema_abs_step = one_minus_a * self.ema_abs_step + self.ema_alpha * diff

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

    @torch.no_grad()
    def observe_and_query(
        self,
        proj_energy: torch.Tensor,
        seq_len: int,
    ) -> Tuple[float, float, int]:
        """
        Observes normalized query-subspace projection energy `proj_energy` (`[r]` or `[H, r]`)
        and returns `(beta_t, keep_ratio_t, s_budget)`.
        """
        if not self.enable_hmm_decay:
            self.last_beta_t = 1.0
            k_dyn = self.compute_dynamic_keep_ratio(seq_len)
            return 1.0, k_dyn, self.s_budget

        was_init = self.ema_centroid is not None and self.ema_centroid.numel() == proj_energy.numel()
        beta_t = self._update_drift_and_microstructure(proj_energy, min_dev_floor=0.04)
        self.last_beta_t = beta_t
        k_dyn = self.compute_dynamic_keep_ratio(seq_len)
        if was_init and self.max_history > 0:
            self.step_history.append(
                {
                    "seq_len": float(seq_len),
                    "z_score": float(self.last_z_score),
                    "vpin": float(self.last_vpin),
                    "kappa_t": float(self.last_kappa_t),
                    "beta_t": float(beta_t),
                    "keep_ratio_t": float(k_dyn),
                }
            )
        return beta_t, k_dyn, self.s_budget


# Backward-compatible alias for legacy callers and unit tests
HMMTopicShiftController = OnlineRegimeChangeController
