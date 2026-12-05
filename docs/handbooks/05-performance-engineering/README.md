# Handbook 05 — Performance Engineering

> **Scope:** First-principles GPU performance modeling (Roofline model, arithmetic intensity, hardware ridge points on RTX 4060 Ada `sm_89` vs. H100 Hopper `sm_90`, prefill vs. decode physics, Little's Law, Amdahl's Law), latency/throughput metrics (TTFT, TPOT, ITL, P50/P95/P99), thermal/power throttling physics, rigorous CUDA event timing, Nsight Systems/Compute profiling, and end-to-end StoikovKV optimization case studies.
> **Codebase Grounding:** Anchored directly to `src/stoikov_kv/triton_kernels.py`, `src/stoikov_kv/cache.py`, `src/stoikov_kv/inkling_engine.py`, `src/stoikov_kv/elastic_lexico.py`, and [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md).

---

## Chapter Index

| Chapter | File | Core Topics | Primary StoikovKV Anchors |
|---|---|---|---|
| **1. Roofline & Performance Models** | [`roofline-and-performance-models.md`](./roofline-and-performance-models.md) | Roofline model, arithmetic intensity $I = \text{FLOPs}/\text{Bytes}$, worked RTX 4060 (`sm_89`) vs. A100 (`sm_80`) vs. H100 (`sm_90`) ridge point & $B_{\text{ridge}}$ calculations, compute-bound prefill vs. memory-bound decode, KV-to-Weight Crossover $T^*$, speculative/QKVG/Split-K Roofline shifts, Amdahl's Law & Little's Law | `GPUHardwareProfile`, `detect_gpu_profile`, `simulate_hardware_profile`, `select_kernel_config`, `StoikovKVCache` |
| **2. Profiling, Benchmarking & Case Studies** | [`profiling-benchmarking-and-case-studies.md`](./profiling-benchmarking-and-case-studies.md) | TTFT, TPOT, ITL, P50/P95/P99 tail latency, thermal & power throttling (`13.9 W` battery vs. `65–115 W` AC TDP), `torch.cuda.Event` timing, Nsight Systems (`nsys`) & Nsight Compute (`ncu`) warp-stall taxonomy, 5 concrete StoikovKV case studies including `2026-12-02` Split-K GQA FlashDecoding (`7.58×`), `F.rms_norm` (`6.86×`), and `W_QKVG` (`1.21×`) | `triton_lexico_reconstruct`, `triton_fused_kv_lexico_materialize`, `triton_fused_lexico_sdpa`, `triton_fused_write_probe`, `_InklingRMSNorm`, `_InklingLoopedAttention`, `_bind_unified_slab` |

---

## Reading Guide & Prerequisites

### Prerequisites
- Familiarity with Transformer attention & KV cache geometry (see **[Handbook 01 — AI Engineering](../01-ai-engineering/README.md)**).
- Basic understanding of GPU execution (SMs, warps, HBM/GDDR6 global memory, L2 cache, on-chip SRAM / shared memory, asynchronous CUDA streams).

### Hardware Reference Baseline

| Hardware Parameter | NVIDIA RTX 4060 Laptop (`sm_89`) | NVIDIA H100 SXM5 (`sm_90`) |
|---|---:|---:|
| **Architecture / Preset** | Ada Lovelace (`rtx4060_ada`) | Hopper (`h100_hopper`) |
| **VRAM Capacity & Type** | `8,188 MiB` GDDR6 | `80 GB` HBM3 |
| **Peak Memory Bandwidth ($B_{\text{peak}}$)** | `256 GB/s` | `3,350 GB/s` (`3.35 TB/s`) |
| **Streaming Multiprocessors (SMs)** | `24` | `132` |
| **L2 Cache Size** | `32 MiB` | `50 MiB` |
| **Max Shared Memory / SM** | `101,376 B` (`99 KiB`) | `232,448 B` (`228 KiB`) |
| **Dense FP16 Tensor Peak ($\Pi_{\text{peak}}$)** | `~58.2 TFLOPS` (FP16 accum @ `2.37 GHz` AC TDP) | `989.5 TFLOPS` |
| **FP16 Ridge Point ($I_{\text{ridge}} = \Pi_{\text{peak}} / B_{\text{peak}}$)** | `~227 FLOPs/Byte` (`~114` FP32 accum) | `~295 FLOPs/Byte` |
| **TDP Envelope** | `13.9–15.4 W` (battery) / `65–115 W` (AC) | `700 W` |

*(Hardware capability profiles for both GPUs and 11 additional presets—including `a100_ampere`, `b200_blackwell`, `rtx5090_blackwell`, `mi300x_rocm`, `intel_xpu`, `apple_m3_mps`, and SIMD CPUs—are defined directly in `_SIMULATED_PRESETS` in `src/stoikov_kv/triton_kernels.py`.)*

---

## Pedagogical Structure

Every major concept in this handbook follows the **8-step first-principles framework**:
1. **Intuition** $\to$ 2. **Mental Model** $\to$ 3. **Mathematical Formulation** (all variables & units) $\to$ 4. **Computational Mechanics** $\to$ 5. **Minimal Working Code / Pseudocode** $\to$ 6. **Performance Consequences** $\to$ 7. **Connection to StoikovKV** (verified symbols & measured numbers) $\to$ 8. **Concise Revision Summary**.
