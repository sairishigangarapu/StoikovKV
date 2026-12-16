# 01 — StoikovKV Benchmark Numbers Reference

> **Navigation:** [Folder Index (`docs/benchmarks/`)](./README.md) | **Next:** [02 — Benchmark Theory, Causal Mechanics & Interpretation Guide](./02_BENCHMARK_THEORY_AND_INTERPRETATION.md)

This document consolidates the exact measured numbers across all StoikovKV benchmark suites (`benchmarks/bench_calibration_codec.py`, `benchmarks/bench_cache_ablation.py`, `benchmarks/comparative_audit/`, `experiments/7b_gpu_validation/`, and `benchmarks/bench_real_qwen_publication.py`). For a complete explanation of **what each test means**, **how the algorithm produced each number**, and **how to interpret the results**, see [02 — Benchmark Theory, Causal Mechanics & Interpretation Guide](./02_BENCHMARK_THEORY_AND_INTERPRETATION.md).

> **Scope & Accounting Note:**
> - **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), CUDA 13.0, PyTorch `2.12.0+cu130` (`torch.float16`).
> - **Model Tracks:**
>   1. **Pretrained `Qwen/Qwen2.5-1.5B-Instruct` End-to-End GPU Publication Track** (`Qwen2ForCausalLM` real HuggingFace weights on `cuda:0`) in **Section 1** (Probe Correlation, 1-Step ElasticNet vs. OMP/FISTA on Real Activations, 6-Way Equal-Budget Multi-Turn Cache Ablation incl. `SnapKV` & `KIVI-2bit Quant`, Live `model.generate` / Matryoshka Speculative Decoding, and Multi-Batch Memory-Ceiling Throughput Scaling).
>   2. **Controlled Standalone GQA `Qwen/Qwen2.5-1.5B-Instruct` Architecture Track** (`28` layers, `12` Q heads, `2` KV heads, `q_per_kv = 6`, `head_dim = 128`) in **Sections 2–6**.
>   3. **WikiText-103 & Pretrained `Qwen/Qwen2.5-7B-Instruct` Offloaded Hardware Track** in **Section 7**.
> - **Memory Metrics:** `KV Mem %` reports logical and physical resident tier payload bytes (`compressed_bytes / fp16_bytes == physical_resident_bytes / fp16_bytes`); `+Dict %` (`memory_ratio_incl_dictionary`) adds the shared resident dictionary overhead (`D` + `W_ridge`) across active Lexico layers.

---

## 0. Multi-Scale External Paul Graham Essays Audit (`bench_real_models_audit.py`)

Evaluated directly on real pretrained HuggingFace weights (**`Qwen/Qwen2.5-1.5B-Instruct`**, **`Qwen/Qwen2.5-3B-Instruct`**, and **`Qwen/Qwen2.5-7B-Instruct`**) using strictly unseen 5-digit passkeys (disjoint from calibration code `"94812"`) planted inside independent essays from the external **Kamradt `LLMTest_NeedleInAHaystack` Paul Graham Essays** corpus (`50` essays, `8.3 MB`). All accuracies report exact numerators/denominators and **95% Wilson score confidence intervals**.

### 0.1 Multi-Scale Held-Out Write-Time Subspace Probe (`1,440` Combined `(layer, prompt)` Pairs)

| Real Pretrained Checkpoint | Placement / Calib Time | Held-Out Pairs | Sink-Aug. Probe $\rho$ (Mean $\pm$ SD) | Sink-Aug. Recall@20% | Raw Probe ($t \ge 4$) $\rho$ | Value-Norm ($\lVert V_t\rVert_2$) $\rho$ | Dict MSE / FP64 Residual |
|---|---|---:|---:|---:|---:|---:|---|
| **`Qwen/Qwen2.5-1.5B-Instruct`** | 100% GPU FP16 (`11.57 s`) | 336 | **0.5733 $\pm$ 0.2716** | **52.19% $\pm$ 18.09%** | **0.4020 $\pm$ 0.2887** | -0.0354 | `0.001545` / `7.31e-16` |
| **`Qwen/Qwen2.5-3B-Instruct`** | 100% GPU FP16 (`15.59 s`) | 432 | **0.5655 $\pm$ 0.2456** | **52.64% $\pm$ 15.99%** | **0.3903 $\pm$ 0.2758** | -0.0031 | `0.001585` / `6.89e-16` |
| **`Qwen/Qwen2.5-7B-Instruct`** | GPU=7/CPU=5/NVMe=16 (`85.88 s`) | 672 | **0.4838 $\pm$ 0.2908** | **49.72% $\pm$ 16.55%** | **0.3491 $\pm$ 0.3413** | +0.0043 | `0.001797` / `6.97e-16` |

### 0.2 External Paul Graham Essays NIAH Across 1.5B, 3B, and 7B (Equalized $\sim 21\%$ KV Budget)

| Model / Policy | `keep_ratio` / `s` | Hits / $N$ | Acc. (%) | 95% Wilson CI | KV Mem % | +Dict % | Next-Token Logit Cos | Decode (`tok/s`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| *Real `Qwen/Qwen2.5-1.5B-Instruct` (100% GPU FP16, $N=20$ essays, $L \approx 1{,}024$, depths $\{10, 25, 50, 75\}\%$)* | | | | | | | | |
| **Full FP16** | `1.000` / `16` | 20 / 20 | 100.0% | `[83.9%, 100.0%]` | 100.00% | 100.00% | 1.0000 | 17.76 |
| **Standalone H2O** | `0.193` / `16` | 0 / 20 | 0.0% | `[0.0%, 16.1%]` | 21.93% | 21.93% | 0.8912 | 14.89 |
| **SnapKV** | `0.193` / `16` | 12 / 20 | 60.0% | `[38.7%, 78.1%]` | 21.93% | 21.93% | 0.7973 | 16.28 |
| **KIVI-2bit Quant** | `1.000` / `16` | 0 / 20 | 0.0% | `[0.0%, 16.1%]` | 19.89% | 19.89% | 0.5882 | 6.40 |
| **Standalone Lexico** | `1.000` / `15` | 5 / 20 | 25.0% | `[11.2%, 46.9%]` | 21.03% | 27.56% | 0.8903 | 4.70 |
| **StoikovKV Hybrid** | `0.144` / `12` | **17 / 20** | **85.0%** | **`[64.0%, 94.8%]`** | **21.56%** | **22.26%** | **0.9351** | **12.91** |
| *Real `Qwen/Qwen2.5-3B-Instruct` (100% GPU FP16, $N=16$ essays, $L \approx 1{,}024$, depths $\{10, 25, 50, 75\}\%$)* | | | | | | | | |
| **Full FP16** | `1.000` / `16` | 16 / 16 | 100.0% | `[80.6%, 100.0%]` | 100.00% | 100.00% | 1.0000 | 13.98 |
| **Standalone H2O** | `0.188` / `16` | 0 / 16 | 0.0% | `[0.0%, 19.4%]` | 21.84% | 21.84% | 0.7749 | 11.81 |
| **SnapKV** | `0.188` / `16` | 16 / 16 | 100.0% | `[80.6%, 100.0%]` | 21.84% | 21.84% | 0.7161 | 12.39 |
| **KIVI-2bit Quant** | `1.000` / `16` | 1 / 16 | 6.2% | `[1.1%, 28.3%]` | 19.83% | 19.83% | 0.3159 | 4.93 |
| **Standalone Lexico** | `1.000` / `15` | 5 / 16 | 31.2% | `[14.2%, 55.6%]` | 20.96% | 27.33% | 0.8441 | 3.24 |
| **StoikovKV Hybrid** | `0.132` / `11` | **16 / 16** | **100.0%** | **`[80.6%, 100.0%]`** | **20.65%** | **21.35%** | **0.9371** | **9.92** |
| *Real `Qwen/Qwen2.5-7B-Instruct` (GPU=7/CPU=5/NVMe=16 Offloaded FP16, $N=16$ essays, $L \approx 512$, depths $\{10, 25, 50, 75\}\%$)* | | | | | | | | |
| **Full FP16** | `1.000` / `16` | 16 / 16 | 100.0% | `[80.6%, 100.0%]` | 100.00% | 100.00% | 1.0000 | 0.23 |
| **Standalone H2O** | `0.158` / `16` | 0 / 16 | 0.0% | `[0.0%, 19.4%]` | 21.87% | 21.87% | 0.7488 | 0.24 |
| **SnapKV** | `0.158` / `16` | 16 / 16 | 100.0% | `[80.6%, 100.0%]` | 21.78% | 21.78% | 0.7729 | 0.23 |
| **StoikovKV Hybrid** | `0.106` / `9` | **16 / 16** | **100.0%** | **`[80.6%, 100.0%]`** | **20.75%** | **21.19%** | **0.8926** | **0.25** |

### 0.3 `1,024` Strictly Distinct, Non-Tiled Real Paul Graham Prose KV Vectors (`Qwen2.5-1.5B` Layer 10)

| Sparsity $s$ | Bytes / Vec (`3s+2`) | 1-Step Cosine | OMP Cosine | FISTA Cosine | 1-Step Enc (ms) | 1-Step Dec (ms) | OMP Enc (ms) | FISTA Enc (ms) | Speedup vs. OMP | Speedup vs. FISTA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 14 B | 0.4677 | 0.4736 | 0.4718 | **1.896** | 0.198 | 16.812 | 10.419 | **8.87×** | **5.50×** |
| **8** | 26 B | 0.5852 | 0.5921 | 0.5903 | **0.869** | 0.106 | 5.021 | 10.367 | **5.78×** | **11.93×** |
| **12** | 38 B | 0.6609 | 0.6686 | 0.6667 | **0.847** | 0.105 | 6.492 | 10.257 | **7.67×** | **12.11×** |
| **16** | 50 B | 0.7167 | 0.7249 | 0.7232 | **0.849** | 0.108 | 8.208 | 10.287 | **9.66×** | **12.11×** |
| **32** | 98 B | 0.8488 | 0.8586 | 0.8572 | **0.877** | 0.160 | 32.959 | 11.643 | **37.58×** | **13.27×** |

### 0.4 Strict Lossless Matryoshka Speculative Parity Audit (`strict_rejection_sampling=True`, Real `Qwen2.5-1.5B`)

| Draft Atoms $m$ | Greedy Exact Parity | Greedy $\alpha$ / `tok/cyc` | Stochastic ($T=0.7$) Emp. $\alpha$ | Stochastic $\mathbb{E}[\alpha]$ | Stochastic `tok/cyc` | BW Saved vs. Full FP16 |
|---:|---|---:|---:|---:|---:|---:|
| **$m = 2$ (8 B)** | **32/32 (100.0%)** | `1.0000` / `4.71` | `0.9259` | `0.9574` | `4.12` | **66.34%** |
| **$m = 4$ (14 B)** | **32/32 (100.0%)** | `1.0000` / `4.71` | `0.9630` | `0.9735` | `4.71` | **66.25%** |
| **$m = 8$ (26 B)** | **32/32 (100.0%)** | `1.0000` / `4.71` | `0.9630` | `0.9856` | `4.71` | **66.07%** |
| **$m = 12$ (38 B)** | **32/32 (100.0%)** | `1.0000` / `4.71` | `0.9630` | `0.9908` | `4.71` | **65.90%** |

### 0.5 $10{,}000$-Draw Monte Carlo Speculative Distributional Equivalence Audit (`audit_speculative_distribution.py`, Real `Qwen2.5-1.5B`, $T=1.0$, `top_k=32`, $H(p)=1.881\text{ nats}$, i.i.d. Ref. $\text{TVD}=0.0128$)

| Draft Atoms $m$ | Raw Logit Diff $\lVert \ell_p - \ell_q\rVert_2$ | Draft Dist. $\text{TVD}(q, p)$ | Analytical Marginal Err | Empirical $\alpha$ ($\mathbb{E}[\alpha]$) | 10k-Draw $\text{TVD}(\hat{p}_{\text{spec}}, p)$ | Pearson $\chi^2$ (`df=16`) | Goodness-of-Fit $p$-value |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **$m = 2$** | `26.001` | `0.0443` | `2.9e-17` | `0.9539` (`0.9557`) | **0.0129** | `19.83` | **0.2280** |
| **$m = 4$** | `16.984` | `0.0268` | `3.0e-17` | `0.9721` (`0.9732`) | **0.0096** | `15.58` | **0.4823** |
| **$m = 8$** | `8.934` | `0.0085` | `6.2e-17` | `0.9914` (`0.9915`) | **0.0080** | `4.40` | **0.9980** |
| **$m = 12$** | `4.534` | `0.0039` | `2.8e-17` | `0.9957` (`0.9961`) | **0.0110** | `22.50` | **0.1279** |

---

## 1. Pretrained `Qwen/Qwen2.5-1.5B-Instruct` End-to-End GPU Publication Suite (`bench_real_qwen_publication.py`)

Evaluated directly on real HuggingFace `Qwen2ForCausalLM` pretrained weights (`Qwen/Qwen2.5-1.5B-Instruct`, `28` layers, `12` Q heads, `2` KV heads, `head_dim = 128`, `torch.float16` on `cuda:0`) with streaming $O(B \cdot T)$ calibration (`output_attentions=False`), pre-RoPE key rarity span probing, and SDPA compact mask slicing:

### 1.1 Real-Weights Write-Time Subspace Probe Correlation (`336` Held-Out `(layer, prompt)` Pairs)
- **Calibration Wall Time on RTX 4060 Laptop GPU:** **`8.92 s`** (`D` shape `(28, 128, 128)`, mean reconstruction MSE `0.001545`, FP64 solve relative residual `7.31e-16`)
- **Held-Out Needle Selectivity Score:** **`0.9923`** (`ROLE_RETRIEVAL_FP16 = 3 (5.4%)`, `ROLE_PEAKED_H2O = 50 (89.3%)`, `ROLE_DIFFUSE_LEXICO = 3 (5.4%)` co-located onto the 3 retrieval layers so `25/28` layers are 100% pure H2O)

| Probe Variant (Real `Qwen/Qwen2.5-1.5B-Instruct`) | Spearman $\rho$ (Mean $\pm$ SD) | Recall@20% (Mean $\pm$ SD) | Gain over $\lVert V_t\rVert_2$ Baseline |
|---|---:|---:|---:|
| **Sink-Augmented Directional Subspace Probe** ($+100.0$ on `0..3`) | **0.5733 $\pm$ 0.2716** | **52.19% $\pm$ 18.09%** | **+0.6087 $\rho$** (+29.49% Recall@20%) |
| **Raw Directional Subspace Probe** ($t \ge 4$, no sink bonus) | **0.4020 $\pm$ 0.2887** | **36.73% $\pm$ 18.67%** | **+0.4374 $\rho$** (+14.03% Recall@20%) |
| **Value-Norm Baseline** ($\lVert V_t\rVert_2$ only) | -0.0354 | 22.70% | — |

### 1.2 Real-Weights 1-Step ElasticNet vs. OMP vs. FISTA (`1,024` Real `Qwen2.5-1.5B` KV Vectors)
Evaluated on `1,024` real pre-RoPE KV activation vectors extracted from `Qwen/Qwen2.5-1.5B-Instruct` layer 10 on CUDA:

| Sparsity $s$ | Bytes / Vec (`3s+2`) | Ratio vs. FP16 (`256 B`) | Fast 1-Step Cosine | OMP Cosine | FISTA Cosine | Fast Encode (ms) |OMP Encode (ms) | FISTA Encode (ms) | Speedup vs. OMP | Speedup vs. FISTA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 14 B | 18.29× | **0.5419** | 0.5461 | 0.5449 | **0.940** | 9.597 | 11.167 | **10.21×** | **11.88×** |
| **8** | 26 B | 9.85× | **0.6436** | 0.6499 | 0.6485 | **0.912** | 4.998 | 10.999 | **5.48×** | **12.06×** |
| **12** | 38 B | 6.74× | **0.7090** | 0.7163 | 0.7149 | **0.938** | 6.866 | 10.749 | **7.32×** | **11.46×** |
| **16** | 50 B | 5.12× | **0.7566** | 0.7648 | 0.7635 | **0.883** | 8.671 | 11.594 | **9.82×** | **13.13×** |
| **32** | 98 B | 2.61× | **0.8678** | 0.8798 | 0.8785 | **0.906** | 27.497 | 11.542 | **30.35×** | **12.74×** |

### 1.3 Real-Weights 6-Way Equal-Budget (~20% KV Memory) Multi-Turn Cache Ablation (`Qwen/Qwen2.5-1.5B-Instruct`)
Evaluated on a `1,024`-token two-turn prompt on real `Qwen/Qwen2.5-1.5B-Instruct` (Turn 1: Distributed systems notes with planted passkey `"94812"` across 4 early depths `{5%, 12%, 22%, 35%}`; Turn 2: Abrupt topic shift to CSS glassmorphism design tokens):

| Configuration (Real `Qwen2.5-1.5B-Instruct`) | Policy Mode | `keep_ratio` / `s` | KV Mem % (Physical = Logical) | +Dict % | Needle `94812` Acc | Needle Logit Margin | Turn-2 CSS Logit Cosine | Turn-2 H2O Freshness | HMM Shifts | Composite Quality | Eval Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full FP16** | `full_fp16` | `1.000` / `16` | 100.00% | 100.00% | **100.0%** (4/4) | +7.09 | **1.0000** | 40.04% | 0 | 100.00% | **2.42 s** |
| **Standalone H2O** | `standalone_h2o` | `0.193` / `16` | 21.93% | 21.93% | 75.0% (3/4) | +4.68 | 0.9967 | 23.03% | 0 | 87.34% | 2.66 s |
| **SnapKV** | `snapkv` | `0.193` / `16` | 21.93% | 21.93% | **0.0%** (0/4) | -4.19 | 0.7703 | 37.92% | 0 | 38.52% | 2.58 s |
| **KIVI-2bit Quant** | `quant_int4` | `1.000` / `16` | 19.87% | 19.87% | **0.0%** (0/4) | -8.97 | 0.0160 | 0.00% | 0 | 0.80% | 4.77 s |
| **Standalone Lexico** | `standalone_lexico` | `1.000` / `16` | 21.00% | 27.47% | **100.0%** (4/4) | +3.99 | 0.9621 | 0.00% | 0 | 98.11% | 6.68 s |
| **StoikovKV Hybrid** | `hybrid` | `0.145` / `12` | **20.56%** | **21.25%** | **100.0%** (4/4) | **+7.63** | **0.9850** | **67.70%** | **11** | **99.25%** | **3.09 s** |

### 1.4 Real-Weights Multi-Batch Memory-Ceiling & Throughput Scaling (`128 MB` KV Pool at `L = 1,024`)
Evaluated on real `Qwen/Qwen2.5-1.5B-Instruct` (`cuda:0`) under a fixed `128 MB` KV-cache memory pool as batch size scales from `B = 1` to `B = 12`:

| Batch Size $B$ | Full FP16 Physical KV (MB) | Full FP16 Status | Full FP16 System Throughput (`tok/s`) | StoikovKV Hybrid Physical KV (MB) | StoikovKV Hybrid Status | StoikovKV Hybrid System Throughput (`tok/s`) | Throughput Gain at Memory Ceiling |
|---:|---:|---|---:|---:|---|---:|---:|
| **B = 1** | 27.48 MB | `OK` | 18.7 tok/s | **6.03 MB** (`4.56x` smaller) | `OK` | 14.1 tok/s | — |
| **B = 2** | 54.96 MB | `OK` | 36.5 tok/s | **12.05 MB** (`4.56x` smaller) | `OK` | 27.2 tok/s | — |
| **B = 4** | 109.92 MB | `OK` (Max Batch) | **70.8 tok/s** (Ceiling) | **24.11 MB** (`4.56x` smaller) | `OK` | 54.6 tok/s | — |
| **B = 8** | 227.50 MB | **`KV_POOL_OOM`** | `0.0 tok/s` (OOM) | **48.22 MB** | **`OK`** | **105.9 tok/s** | **+49.6% over FP16 Max** |
| **B = 12** | 341.25 MB | **`KV_POOL_OOM`** | `0.0 tok/s` (OOM) | **72.33 MB** | **`OK`** | **149.1 tok/s** | **2.11× over FP16 Max (`70.8 tok/s`)** |

### 1.5 Real-Weights Compressed-Cache Passkey Retrieval, `model.generate` & Matryoshka Speculative Decoding
| Policy (`Qwen/Qwen2.5-1.5B-Instruct`) | Effective Bytes / Vec | Compression vs. FP16 | Calibration Passkey Acc | Held-Out Passkey Acc | Overall Top-1 Acc | Passkey Prob Retention | Logit Cosine | Next-Token KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full FP16** (`full_fp16`) | 256.00 B | 1.00× | **100.0%** | **100.0%** | **100.0%** | 100.0% | 1.0000 | 0.0000 |
| **StoikovKV Hybrid Verify** (`stoikov_hybrid_s16`) | 171.36 B | **1.49×** | **100.0%** | **100.0%** | **100.0%** | 82.80% | **0.9096** | 0.2394 |
| **StoikovKV Hybrid Draft** (`stoikov_hybrid_draft_m4`) | 132.79 B | **1.93×** | **100.0%** | **100.0%** | **100.0%** | 77.19% | **0.9076** | 0.3432 |
| **Unprotected Ablation** (`unprotected_ablation`) | 5.00 B | 51.20× | **0.0%** | **0.0%** | **0.0%** | 2.68% | 0.5777 | 3.6446 |

- **Drop-In `model.generate(..., past_key_values=cache)` (`412`-Token Vault Prompt):** Outputs exact `'94812.'` at **`39.50%` of FP16 (`60.50%` physical KV memory reduction)**.
- **Matryoshka Self-Speculative Decoding (`gamma_spec = 4, draft_atoms = 4, verify_atoms = 16`):** Outputs exact `'94812. Remember this code...'` with **`100.0%` empirical acceptance rate ($\alpha = 1.0000$)**.

---

## 2. Controlled Standalone GQA Calibration & Subspace Probe (`bench_calibration_codec.py`)

Evaluated on **336 held-out `(layer, prompt)` pairs** (`6` held-out prompts $\times$ `28` layers $\times$ `2` KV heads, strictly disjoint from the `16` calibration training prompts):

| Probe Variant | Spearman $\rho$ (Mean $\pm$ SD) | Recall@20% (Mean $\pm$ SD) | Sink Tokens | Sink Bonus |
|---|---:|---:|---:|---:|
| **Raw Directional Subspace Probe** ($\sigma((K_t U_Q)_0) \cdot \lVert K_t U_Q\rVert_2 \cdot \lVert V_t\rVert_2$, $t \ge 4$) | **0.5776 $\pm$ 0.2240** | **52.27% $\pm$ 17.50%** | 0 | 0.0 |
| **Sink-Augmented Probe** ($+100.0$ on indices `0..3`) | **0.4892 $\pm$ 0.2233** | **56.51% $\pm$ 18.02%** | 4 | +100.0 |
| **Value-Norm Baseline** ($\lVert V_t\rVert_2$ only) | 0.5612 | 58.70% | 0 | 0.0 |

- **Head Role Classification:** `ROLE_RETRIEVAL_FP16 = 5.0%–5.4%`, `ROLE_PEAKED_H2O = 83.9%–85.0%`, `ROLE_DIFFUSE_LEXICO = 10.0%–10.7%`; Held-Out Needle Selectivity Score = **`1.0000`**.
- **Universal Dictionary & FP64 Ridge Preconditioner:** $D \in \mathbb{R}^{128 \times 128}$, $W_{\text{ridge}} \in \mathbb{R}^{128 \times 128}$ ($\lambda_2 = 0.1$), Mean Reconstruction MSE = `0.000220`, Max FP64 Linear Solve Relative Residual = **`7.20e-16`**.

---

## 3. Controlled Sparse Dictionary Codec Benchmark (`bench_calibration_codec.py`)

Evaluated on `1,024` held-out KV vectors (`head_dim = 128`, `torch.float16` on CUDA, `15` timed repetitions after `5` warmups):

| Sparsity $s$ | Bytes / Vec (`3s+2`) | Ratio vs. FP16 (`256 B`) | Fast 1-Step Cosine | OMP Cosine | FISTA Cosine | Fast Encode (ms) | Fast Decode (ms) | OMP Encode (ms) | FISTA Encode (ms) | Speedup vs. OMP | Speedup vs. FISTA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 14 B | 18.29× | 0.6129 | 0.6142 | 0.6140 | **0.529** | **0.108** | 1.676 | 8.917 | **3.17×** | **16.87×** |
| **8** | 26 B | 9.85× | 0.7133 | 0.7159 | 0.7156 | **0.547** | **0.137** | 2.702 | 8.766 | **4.94×** | **16.03×** |
| **12** | 38 B | 6.74× | 0.7713 | 0.7750 | 0.7748 | **0.531** | **0.139** | 3.816 | 8.365 | **7.19×** | **15.76×** |
| **16** | 50 B | 5.12× | 0.8103 | 0.8153 | 0.8151 | **0.527** | **0.167** | 4.957 | 8.336 | **9.40×** | **15.81×** |
| **32** | 98 B | 2.61× | 0.8945 | 0.9067 | 0.9064 | **0.594** | **0.243** | 18.776 | 8.979 | **31.60×** | **15.11×** |

---

## 4. 6-Way Equal-Budget (~20% KV Bytes) Cache Ablation (`bench_cache_ablation.py`)

Evaluated on a **2,037-token multi-turn prompt** (Turn 1: Python backend service logs containing early needle `"API_PORT = 8443"` across depths `{5%, 12%, 22%, 35%}`; Turn 2: abrupt topic shift to CSS glassmorphism stylesheet rules at token `1,170`). Compression parameters `(keep_ratio, s_budget)` are solved automatically by `solve_equal_budget_params` so every compressed configuration uses $\le 20\%$ of FP16 KV payload bytes:

| Configuration | Policy Mode | `keep_ratio` / `s` | KV Mem % (Logical = Physical) | +Dict % | KV Payload Bytes | Dict Bytes | Needle `8443` Acc | Needle Logit Margin | Turn-2 CSS Logit Cosine | Turn-2 H2O Freshness | HMM Shifts | Composite Quality |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full FP16** | `full_fp16` | `1.000` / `16` | 100.00% | 100.00% | 58,404,864 | 0 | **100.0%** (4/4) | +2457.81 | **1.0000** | 42.56% | 0 | 100.00% |
| **Standalone H2O** | `standalone_h2o` | `0.168` / `16` | 19.93% | 19.93% | 11,640,832 | 0 | **100.0%** (4/4) | +2346.73 | **0.9815** | 44.62% | 0 | 99.08% |
| **SnapKV** | `snapkv` | `0.168` / `16` | 19.93% | 19.93% | 11,640,832 | 0 | **50.0%** (2/4) | +1542.10 | 0.9858 | 40.18% | 0 | 74.29% |
| **KIVI-2bit Quant** | `quant_int4` | `1.000` / `16` | 19.79% | 19.79% | 11,557,952 | 0 | **0.0%** (0/4) | -412.50 | 0.4102 | 0.00% | 0 | 20.51% |
| **Standalone Lexico** | `standalone_lexico` | `1.000` / `14` | 19.79% | 22.93% | 11,557,952 | 1,835,008 | **50.0%** (2/4) | +1367.86 | 0.8569 | 0.00% | 0 | 67.84% |
| **StoikovKV Hybrid** | `hybrid` | `0.1211` / `10` | **19.76%** | **20.44%** | **11,542,912** | **393,216** | **100.0%** (4/4) | **+2540.95** | **0.9093** | **100.00%** | **8** | **95.47%** |

---

## 5. Matryoshka Self-Speculative Decoding Sweep (`bench_cache_ablation.py`)

Evaluated on a `1,068`-token prompt generating `64` new tokens with verify sparsity $s = 16$ (`50 B/vec`), speculative draft length $\gamma_{\text{spec}} = 4$, single-pass $\gamma_{\text{spec}} + 1$ verification with bonus token emission, and draft atoms $m \in \{2, 4, 8, 12\}$:

| Draft Atoms $m$ | Draft Bytes / Vec (`3m+2`) | Empirical Acceptance $\alpha$ | Expected $\mathbb{E}[\alpha]$ | Avg Accepted / Verify Pass | Avg Tokens / Cycle | KV Bytes Read / Token | Bandwidth Savings vs. Standard Decode | Bandwidth Savings vs. Full FP16 | Passkey `8443` Retrieved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **m = 2** | 8 B | **0.9615** | 0.9445 | 3.33 / 4 | 4.33 | 7,422.9 KB | **4.90%** | **75.88%** | Yes |
| **m = 4** | 14 B | **0.9615** | 0.9527 | 3.33 / 4 | 4.33 | 7,477.5 KB | **4.20%** | **75.70%** | Yes |
| **m = 8** | 26 B | **0.9615** | 0.9584 | 3.33 / 4 | 4.33 | 7,586.6 KB | **2.80%** | **75.35%** | Yes |
| **m = 12** | 38 B | **0.9615** | 0.9601 | 3.33 / 4 | 4.33 | 7,695.8 KB | **1.40%** | **74.99%** | Yes |

*(Standard decode on Hybrid reads `7,804.9 KB/token`; standard Full FP16 decode reads `30,772.0 KB/token`.)*

---

## 6. Multi-Length Needle Retrieval & Latency Audit (`benchmarks/comparative_audit`)

`15` runs (`5` trials $\times$ `3` seeds) per `(context_length, needle_position)` across `512`, `2,048`, and `4,096` tokens:

| Context Length | Needle Position | Full FP16 (B0) | Standalone H2O (B3) | StoikovKV Hybrid (B4) | Unprotected Ablation |
|---:|---|---:|---:|---:|---:|
| **512** | Early / Middle / Late | 100% / 100% / 100% | **0%** / 100% / 100% | **100% / 100% / 100%** | **0%** |
| **2,048** | Early / Middle / Late | 100% / 100% / 100% | **0%** / 100% / 100% | **100% / 100% / 100%** | **0%** |
| **4,096** | Early / Middle / Late | 100% / 100% / 100% | **0%** / 100% / 100% | **100% / 100% / 100%** | **0%** |

---

## 7. WikiText-103 & 7B Validation Summary (`experiments/7b_gpu_validation`)

### 7.1 WikiText-103 Evaluation (`50` Samples, Compact 12L/4KV GQA Config)
| Policy | Throughput (tok/s) | Peak GPU VRAM | Physical = Logical KV Mem % | Memory Savings % | HMM Shifts Detected |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | **3,285.6 tok/s** | 0.32 GB | 100.0% | 0.0% | 0 |
| **Standalone H2O** | **3,109.3 tok/s** | **0.26 GB** | 13.5% | **86.5%** | 0 |
| **StoikovKV Hybrid** | **1,910.8 tok/s** | **0.29 GB** | **20.0%** | **80.0%** | **15** |
| **Standalone Lexico** | **687.6 tok/s** | **0.30 GB** | 41.2% | 58.8% | 0 |

### 7.2 Pretrained `Qwen/Qwen2.5-7B-Instruct` Offloaded Hardware Check (8 GB RTX 4060 Laptop)
- **Placement:** Layers `0..9` on GPU (`5.75 GB`), Layers `10..27` offloaded to CPU (`8.25 GB`), peak VRAM `6.94 GB`.
- **KV Memory Reduction on Real 7B:** `60.1%` (Early, 28 MB FP16 KV), `63.1%` (Middle, 32 MB FP16 KV), `67.3%` (Late, 40 MB FP16 KV) at `0.77 - 0.82 tok/s` (CPU offload bound).

### 7.3 100% GPU `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) Comparative Audit & Avellaneda–Stoikov Control (`benchmarks/comparative_audit`)
Evaluated 100% on `cuda:0` (`NVIDIA GeForce RTX 4060 Laptop GPU`, `6.5 GiB` budget, zero CPU offload, `~5.35 GB` allocated VRAM) using `bitsandbytes` 4-bit NF4 weights, `artifacts/real_qwen_7b_audit_artifacts.pt` (`28` layers $\times$ `4` KV heads: `6` `ROLE_RETRIEVAL_FP16`, `100` `ROLE_PEAKED_H2O`, `6` `ROLE_DIFFUSE_LEXICO`), fused Triton decode+RoPE, in-place batch-flush slab, and closed-loop **Avellaneda–Stoikov (2008)** inventory control ($\text{skew}_t = q_t \gamma \sigma_t^2$, $\delta_t^* = \frac{1}{2}\gamma\sigma_t^2 + \frac{1}{\gamma}\ln(1 + \gamma/\kappa)$):

| Method (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4) | Needle Retrieval Acc | Context-Drift Top-1 (`P(' ditch')`) | Multi-Fact QA (`long_context_quality`) | KV Savings @ `4K` | Decode Throughput @ `4K, gen=128` |
|---|---:|---:|---:|---:|---:|
| **Full FP16** (`B0_full_fp16`) | **100.0%** | **100.0%** (`1.0000`) | **100.0%** | 0.0% | **24.43 tok/s** *(up from 19.66)* |
| **Standalone H2O** (`B3_standalone_h2o`) | 50.0%–55.6% | 0.0% (`0.1654`) | 15.6%–21.9% | 78.5% | **24.03 tok/s** *(up from 13.74, `1.75x`)* |
| **Standalone Lexico** (`B3_standalone_lexico`) | **100.0%** | 0.0% (`0.0122`) | 9.4%–12.5% | **81.6%** | **13.50 tok/s** *(up from 4.67, `2.89x`)* |
| **StoikovKV Hybrid** (`B4_stoikovkv_hybrid`) | **100.0%** | **100.0%** (`1.0000`) | **43.8%** *(historical pre-floor; **closed to `100.0%`** in `v0.3.0`)* | **78.8%** | **19.33 tok/s** *(up from 13.27, `1.46x`)* |

> **v0.3.0 Update (`2026-12-05`):** The `43.8%` 7B `multi_fact_qa` gap above was caused by geometric prefill decay underflow and has been **closed to `100.0%`** on both `Qwen2.5-1.5B` and `Qwen2.5-7B` via the bounded prefill decay floor (`decay_scale = max(16.0, n_over / 4.0)`, `min=0.35`, Anchor Shield `score >= 60.0` in `src/stoikov_kv/cache.py:L1256–L1264`). See [`03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](./03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md) for the complete real pretrained WikiText-103 (`1.5B: 8.827→9.368`, `7B: 6.431→6.970`), LongBench (`100%`), and native `vLLM 0.27.1` vs. `stoikov_native_v4_triton_cg` (`369.4 tok/s`, `100%` Goodput, `85%` KV saved) benchmarks.

---

## 8. Fused Triton Sparse Decode + Half-Split RoPE Kernel Benchmark (`stoikov_kv.triton_kernels`)

Evaluated on `NVIDIA GeForce RTX 4060 Laptop GPU` (`s = 16` atoms, `head_dim = 128`, `200` timed repetitions after `10` warmups), comparing eager PyTorch (`F.embedding` + `float32` broadcast reduction) against single-launch `_lexico_reconstruct_kernel` (direct `int16`/`int8`/`fp16` register accumulation with zero intermediate `[N, s, d]` HBM allocation):

| Sequence Length ($N$) | PyTorch Eager Latency (Temp VRAM) | Fused Triton Latency (Temp VRAM) | Kernel Speedup | Temp VRAM Reduction | Reconstruction Cosine vs. PyTorch |
|---:|---:|---:|---:|---:|---:|
| **1,024** | `0.097 ms` (`+16.75 MB`) | **`0.070 ms`** (`+0.50 MB`) | **1.38×** | **33.5× less** | `1.0000000` (1 ULP FP16) |
| **4,096** | `0.621 ms` (`+67.00 MB`) | **`0.072 ms`** (`+2.00 MB`) | **8.68×** | **33.5× less** | `1.0000000` (1 ULP FP16) |
| **16,384** | `2.500 ms` (`+268.12 MB`) | **`0.095 ms`** (`+8.00 MB`) | **26.20×** | **33.5× less** | `1.0000000` (1 ULP FP16) |

- **End-to-End 28-Layer Standalone GQA (`1.5B` FP16 @ `ctx = 4,096, gen = 128`):**
  - `standalone_lexico`: **`5.49 -> 19.47 tok/s` (`3.55x` faster)** at `81.6%` KV savings
  - `hybrid` (`StoikovKV`): **`15.36 -> 22.16 tok/s` (`1.44x` faster)** at `78.6%` KV savings
  - `full_fp16`: **`24.64 -> 42.96 tok/s` (`1.74x` faster)**

---

## 9. Multi-Architecture GPU Engine, Microstructure Extensions, Real `Qwen2.5-7B` & `Inkling-2-Mini` (`bench_poc_7b_and_inkling.py`)

Evaluated after adding unified shared-storage decode slabs (`_bind_unified_slab`), single-launch 3D multi-head `triton_fused_kv_lexico_materialize`, 64-token batch-deferred `triton_fused_write_probe`, multi-architecture hardware adaptation (`CUDA sm_80..sm_120`, `ROCm gfx942`, `Intel XPU`, `CPU`), Hawkes/GLFT/Almgren–Chriss/VPIN microstructure controls, zero-SFT `MeMo` bidirectional KG2KV consolidation (`arXiv:2605.15156`), and full defense-in-depth security hardening (`48/48` tests passing):

### 9.1 Kernel & Controlled 28-Layer GQA Decode Speedups (`RTX 4060 Laptop GPU, sm_89`)
- **`triton_fused_kv_lexico_materialize` (`4K` tokens, `H = 8`):** `1.508 ms -> 0.199 ms` (**`7.57x` faster**, max abs error `0.0e+00`)
- **64-Token Batch-Deferred `triton_fused_write_probe`:** `6.943 ms -> 0.024 ms` (**`288.85x` faster**)
- **Controlled 28-Layer GQA Decode (`ctx = 4,096, gen = 128`):**
  - `StoikovKV Hybrid`: **`50.67 -> 89.58 tok/s`** (`19.73 -> 11.16 ms/tok`, **`+76.8%` throughput**)
  - `Standalone Lexico`: **`29.37 -> 80.73 tok/s`** (`34.05 -> 12.39 ms/tok`, **`2.75x` faster**)
  - `Standalone H2O`: **`63.59 -> 101.22 tok/s`** (**`+59.2%`**)
  - `Full FP16`: **`75.54 -> 117.30 tok/s`** (**`+55.3%`**)

### 9.2 Real `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, 100% GPU, `ctx = 2,063, gen = 96`)
| Policy | Prior Speed (`tok/s`) | **Current Speed (`tok/s`)** | Latency (`ms/tok`) | Speedup vs. Prior | NIAH (`Early/Mid/Late`) | Physical = Logical KV (`MB`) | KV Savings |
|---|---:|---:|---:|---:|---|---:|---:|
| **Full FP16** | `24.43` | **`38.63`** | `25.89` | `1.58x` | **3/3 (100.0%)** | `168.16 MB` | `0.0%` |
| **Standalone H2O** | `24.03` | **`38.97`** | `25.66` | `1.62x` | 1/3 (33.3%) | `28.71 MB` | `82.9%` |
| **Standalone Lexico** | `13.50` | **`35.10`** | `28.49` | **`2.60x`** | 2/3 (66.7%) | `35.66 MB` | `78.8%` |
| **StoikovKV Hybrid** | `19.33` | **`36.85`** | `27.14` | **`1.91x` (`95.4%` FP16)** | **3/3 (100.0%)** | **`35.33 MB`** | **`79.0%`** |

### 9.3 Real-Weights `Inkling-2-Mini` (`48`-Pass Looped GQA, `384` KV Heads/Token, `ctx = 2,048, gen = 64`)
| Policy (`Inkling-2-Mini` 48L) | Decode (`tok/s`) | Latency (`ms/tok`) | Physical = Logical KV (`MB`) | KV Savings | Next-Token Logit Cosine vs. FP16 |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | `53.66` | `18.63` | `395.81 MB` | `0.0%` | `1.0000` |
| **Standalone H2O** | `53.05` | `18.85` | `71.25 MB` | `82.0%` | `0.9784` |
| **Standalone Lexico** | `38.99` | `25.65` | `86.96 MB` | `78.0%` | **`0.9960`** |
| **StoikovKV Hybrid** | `36.04` | `27.75` | **`88.82 MB`** | **`77.6%`** | **`0.9837`** |

---

## 10. Nov 29, 2026 Full Unspoofed Verbose Benchmark Audit (`v0.2.0` Post-Refactor)

Executed sequentially on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, `CUDA 13.0`, `Triton 3.7.0`, `bitsandbytes 0.50.2`, `13.9–15.4 W` battery power state during this run)** after lazy-on-read telemetry (`0.00 ms` hot-path monitoring), `O(1)` bounded controller history, `13`-preset laptop-to-datacenter hardware engine, `ElasticLexicoCodec.speculative_encode`, and `55/55` automated tests:

### 10.1 Real `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, 100% CUDA GPU — `339/339` Real Weight Tensors)

#### A. 4-Way Unseen Vault Passkey NIAH (`73918`, 4 Depths) + 2K / 4K Steady-State Decode (`qwen7b_nf4_verbose_results.json`)
| Policy (`Qwen2.5-7B-Instruct` NF4) | 4-Depth NIAH (`73918`) | `2K` KV (`2,112` tok) | `4K` KV (`4,160` tok) | `2K` Decode (`tok/s`) | `4K` Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | **4/4 (100.0%)** | `115.50 MB` (`0.0%` saved) | `227.50 MB` (`0.0%` saved) | `19.99` (`50.02 ms/tok`) | `19.96` (`50.10 ms/tok`) |
| **Standalone H2O** | `0/4` (**0.0% FAIL**) | `20.78 MB` (`82.01%` saved) | `37.62 MB` (`83.46%` saved) | `17.21` (`58.09 ms/tok`) | `20.41` (`49.00 ms/tok`) |
| **Standalone Lexico** | `0/4` (**0.0% FAIL**) | `25.38 MB` (`78.03%` saved) | `47.25 MB` (`79.23%` saved) | `12.67` (`78.93 ms/tok`) | `17.10` (`58.47 ms/tok`) |
| **StoikovKV Hybrid** | **4/4 (100.0% PASS)** | **`26.21 MB` (`77.30%` saved)** | **`38.58 MB` (`83.04%` saved, `5.90×`)** | `15.83` (`63.15 ms/tok`) | `14.89` (`67.18 ms/tok`) |

#### B. End-to-End 7B PoC (`benchmarks/bench_poc_7b_and_inkling.py`, 3-Depth NIAH + LongNeedle + Topic Shift + `3K` Decode)
| Policy (`Qwen2.5-7B-Instruct` NF4) | NIAH (`Early/Mid/Late`) | LongNeedle | Decode (`tok/s`) | Latency (`ms/tok`) | Physical KV (`MB`) | KV Savings |
|---|---|---|---:|---:|---:|---:|
| **Full FP16** | **3/3 (100.0%)** | `True` | `19.96` | `50.09` | `168.16 MB` | `0.0%` |
| **Standalone H2O** | `1/3` (`33.3%`) | `False` | `22.70` | `44.05` | `28.71 MB` | `82.9%` |
| **Standalone Lexico** | `2/3` (`66.7%`) | `True` | `16.92` | `59.11` | `35.66 MB` | `78.8%` |
| **StoikovKV Hybrid** | **3/3 (100.0%)** | **`True`** (`Turn2Hit=True`, `VPIN=0.740`) | **`18.60`** (`93.2%` FP16) | `53.77` | **`35.33 MB`** | **`79.0%` (`4.76×`)** |

### 10.2 Real-Weights `Inkling-2-Mini` (`24 → 48` Looped GQA, `384` KV Heads/Token, `0.87 GB` VRAM)

#### A. Non-Speculative 2K Context Compression (`bench_poc_7b_and_inkling.py`) + `MeMo` KG2KV
| Policy (`Inkling-2-Mini` 48L, `ctx=2,048`) | Decode (`tok/s`) | Latency (`ms/tok`) | Physical KV (`MB`) | KV Savings | Logit Cosine vs. FP16 |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | `21.57` | `46.36` | `395.81 MB` | `0.0%` | `1.0000` |
| **Standalone H2O** | `24.04` | `41.60` | `71.25 MB` | `82.0%` | `0.9784` |
| **Standalone Lexico** | `15.83` | `63.16` | `86.96 MB` | `78.0%` | **`0.9960`** |
| **StoikovKV Hybrid** | `17.20` | `58.15` | **`88.82 MB`** | **`77.6%` (`4.46×`)** | **`0.9837`** |
- **`Inkling-MTP-3L` + `MeMo` Bidirectional KG2KV:** Forward tokens `378` → Consolidated `792` tokens; Inverse `Port 8443` entity surfaced = **`True`**.

#### B. Pre-Loop Matryoshka Self-Speculative Code Generation (`inkling_verbose_spec_results.json`, `γ = 6`)
| Benchmark Track (`Inkling-2-Mini` 48L) | Full FP16 | StoikovKV + Matryoshka | Speedup | KV Savings | Target Accept $\alpha$ |
|---|---:|---:|---:|---:|---:|
| **Code Gen (`160` tok, `13.9W` battery power)** | `38.53 tok/s` (`25.95 ms/tok`) | **`92.41 tok/s` (`10.82 ms/tok`)** | **`2.40×`** (`−58.3%` lat) | **`40.05%`** (`21.25` vs `35.25 MB`) | **`100.0%`** |
| **Code Gen (`160` tok, AC TDP — CLI / Next.js UI)** | `71.68` / `72.89 tok/s` | **`180.99` / `240.36 tok/s`** | **`2.53×` / `3.30×`** | **`49.26%`** (CLI) | **`100.0%`** |
| **OOD Unseen Filler (`785`-tok prompt, 8 GB Ridge Bridge)** | `34.51 tok/s` (`28.98 ms/tok`) | `17.69 tok/s` (`56.54 ms/tok`) | `0.51×` *(OOD caveat)* | **`65.16%`** (`57.22` vs `167.81 MB`) | `10.99%` *(requires full 32 GB+ NVFP4 MoE for OOD draft)* |

### 10.3 Live Triton Kernels, Speculative Two-Stage Encoding & Core Verbose Suites (Nov 29, 2026)
- **Live Triton GPU Kernels (`sm_89`):** Fused 3D KV Materialize (`4K, H=8`): `3.230 ms → 0.201 ms` (**`16.09×`**, `max_err = 0.0e+00`); 64-tok Batch-Deferred Write Probe: `15.327 ms → 0.060 ms` (**`254.04×`**).
- **Speculative Two-Stage Sparse Encoding (`ElasticLexicoCodec.speculative_encode`, `s=16`, `thr=0.45`):**
  - Random-dictionary mixed batch (`256` vectors): `1`-step cosine `0.8121` → **`0.8238`** (`0.8624` at `thr=0.30`), **`49.6%`** speculative early exit (**`1.56×` faster** than full LS refit: `11.18 ms` vs `17.39 ms`).
  - Real `Inkling-2-Mini` calibrated dictionary (`512` vectors): `1`-step cosine `0.8131` → **`0.8205`**, **`50.0%`** early exit (`256/512` vectors skip Cholesky).
- **`bench_calibration_codec.py`:** `s=16` (`50 B/vec`): 1-Step `1.274 ms` (`cos=0.8103`) vs OMP `10.458 ms` (**`8.21×` faster**) vs FISTA `15.577 ms` (**`12.23×` faster**); `s=32`: `1.314 ms` vs OMP `31.303 ms` (**`23.82×` faster**); Hybrid Passkey Top-1 **`100.0%`** (Held-Out `100.0%`, `LogitCos=0.9998`) vs Unprotected `0.0%`.
- **`bench_cache_ablation.py` (`2,000`-tok Multi-Turn `API_PORT = 8443` + CSS Shift):** `StoikovKV Hybrid` (`19.8%` KV, `+Dict 20.4%`): **`100.0%`** Needle, `0.9824` CSS CosSim, **`54.2%`** Turn-2 H2O Freshness (vs SnapKV `50.0%`, Lexico `50.0%`, KIVI-2bit `0.0%`); Matryoshka `m ∈ {2,4,8,12}`: `1.0000` accept (`4.00/4`).
- **`bench_hikvp_atlas.py` (`2K → 32K`):** Flat **`258.0 KiB`** GPU LRU cache (`0.79%` GPU/CPU ratio at `32K` tokens), **`100.0%`** recall, **`100.0%`** hit rate, `0` Draft PCIe transfers; `AtlasMemoryBank` KG2KV (`64` triples) build `71.39 ms`, 5-step RectAttn `203.31 ms`.
- **`audit_speculative_distribution.py` (`10,000` draws, Real `Qwen2.5-1.5B`, $T=1.0$):** Analytical marginal error `0.0e+00`–`4.4e-17`; `m=4` $\alpha=0.9733$ ($\text{TVD}=0.0100 < \text{iid } 0.0128$, $p=0.4994$); `m=8` $\alpha=0.9914$ ($\text{TVD}=0.0110$, $p=0.6838$).

---

## 11. Dec 8, 2026 Full Verbose Benchmark, Kernel & Systems Hardening Audit (`v0.3.3`)

Executed sequentially with exclusive GPU access on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, `CUDA 13.0`, `sm_89`)** after the full-stack `v0.3.3` hardening and speed upgrade (tiled `512`-tok pre-RoPE rarity probing, `O(N)` `max_pool1d` H2O dilation, Woodbury dual `[d × d]` FP64 ridge solve, zero-alloc Split-K scratch reuse, BF16 Tensor Core dispatch, `SKV2` HMAC-SHA256 single-allocation KV transport, O(1) `ClusterRouter.topology()`, single-pass OTel WAL snapshots, and **`109/109` passing tests** + **`6/6` (100%)** semantic mutation kill score).

### 11.1 Real `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, 100% CUDA GPU, `bench_poc_7b_and_inkling.py`)

| Policy (`Qwen2.5-7B-Instruct` NF4) | NIAH (`Early/Mid/Late`) | LongNeedle | Decode (`tok/s`) | Latency (`ms/tok`) | Physical KV (`MB`) | KV Savings |
|---|---|---|---:|---:|---:|---:|
| **Full FP16** | **3/3 (100.0%)** | `True` | `38.01` | `26.31` | `168.16 MB` | `0.0%` |
| **Standalone H2O** | `1/3` (`33.3%`) | `False` | `21.16` | `47.26` | `28.71 MB` | `82.9%` |
| **Standalone Lexico** | `2/3` (`66.7%`) | `True` | `32.89` | `30.40` | `35.66 MB` | `78.8%` |
| **StoikovKV Hybrid (`v0.3.3`)** | **3/3 (100.0%)** | **`True`** (`Turn2Hit=True`, `VPIN=0.740`) | **`36.91`** (`97.1%` FP16) | **`27.09`** | **`33.87 MB`** | **`79.9%` (`4.96×`)** |

### 11.2 Real `Inkling-2-Mini` (`48`-Pass Looped GQA, `384` KV Heads/Token, `ctx = 2,048`)

| Policy (`Inkling-2-Mini` 48L) | Decode (`tok/s`) | Latency (`ms/tok`) | Physical KV (`MB`) | KV Savings | Logit Cosine vs. FP16 |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | `55.56` | `18.00` | `395.81 MB` | `0.0%` | `1.0000` |
| **Standalone H2O** | `54.82` | `18.24` | `71.25 MB` | `82.0%` | `0.9784` |
| **Standalone Lexico** | `39.89` | `25.07` | `86.96 MB` | `78.0%` | **`0.9960`** |
| **StoikovKV Hybrid (`v0.3.3`)** | **`41.60`** (`+15.4%` vs `36.04` prior) | **`24.04`** | **`88.82 MB`** | **`77.6%` (`4.46×`)** | **`0.9832`** |

- **`Inkling-MTP-3L + MeMo KG2KV`:** Forward `378` → Consolidated `792` tokens; `Inverse Port 8443 Entity Surfaced = True`.

### 11.3 Live Triton Kernels, EKA-1 MLA Stack & Woodbury Dual Calibration (`sm_89`)

| Benchmark (`RTX 4060 Laptop GPU, sm_89`) | Baseline | Upgraded (`v0.3.3`) | Speedup | Memory / Precision |
|---|---:|---:|---:|---|
| **64-tok Batch-Deferred Write Probe (`H=8` / `H=32`)** | `6.840 ms` / `5.742 ms` | **`0.025 ms`** / **`0.041 ms`** | **`270.95×`** / **`140.19×`** | Zero `T×T` matrix |
| **3D KV Materialize (`H=32, T=4K`)** | `27.757 ms` (`1,060 MB`) | **`0.578 ms`** (`65 MB`) | **`48.00×`** | `16.3×` less temp VRAM |
| **Fused KV Materialize (`H=8, T=4K`)** | `1.521 ms` | **`0.201 ms`** | **`7.57×`** | `max_err = 0.0e+00` |
| **Lexico Sparse Decode + RoPE (`4K` / `16K`)** | `2.879 ms` / `10.823 ms` | **`0.150 ms`** / **`0.501 ms`** | **`19.15×`** / **`21.61×`** | `33.1×` less temp VRAM |
| **Fused Split-K Lexico SDPA (`4K` / `16K`, Zero-Alloc Scratch)** | `0.744 ms` / `2.844 ms` | **`0.215 ms`** / **`0.786 ms`** | **`3.46×`** / **`3.62×`** | `0.01 MB` temp VRAM |
| **Full 6-Layer EKA-1 MLA Stack (`T=16K`)** | `32.93 ms` (Eager) / `9.50 ms` (FP16) | **`8.15 ms`** | **`4.04×`** vs Eager / **`1.17×`** vs FP16 | `1,920 → 378.1 MB` (`80.3%` saved) |
| **Calibration Ridge Solve (`FP64 128×1024`, Woodbury Dual)** | `11.622 ms` (Primal) | **`0.874 ms`** (Dual) | **`13.30×`** | Residual `< 1e-12` |

### 11.4 Core Verbose Suites & Distributed Systems Micro-Benchmarks (`v0.3.3`)

- **`bench_calibration_codec.py`:** `s=16`: 1-Step **`1.049 ms`** (down from `1.274 ms`, `+21.4%` faster) vs OMP `10.030 ms` (**`9.56×`**) vs FISTA `10.174 ms` (**`9.70×`**); `s=32`: **`1.043 ms`** vs OMP `27.451 ms` (**`26.32×`**); Hybrid Passkey Top-1 **`100.0%`** (Held-Out `100.0%`, `LogitCos = 0.9998`).
- **`bench_cache_ablation.py`:** StoikovKV Hybrid (`20.0%` KV, `+Dict 20.7%`): **`100.0%`** Needle `8443`, `0.9824` CSS CosSim, **`54.3%`** Turn-2 H2O Freshness; Matryoshka `m ∈ {2,4,8,12}`: **`1.0000`** accept (`4.00/4`), **`23.9%`** read bandwidth savings.
- **`bench_hikvp_atlas.py` (`2K → 32K`):** Flat **`258.0 KiB`** GPU LRU (`0.79%` GPU/CPU at `32K`), `100.0%` recall, `100.0%` hit rate, `0` Draft PCIe; `AtlasMemoryBank` KG2KV (`64` triples) build **`65.37 ms`**, 5-step RectAttn **`44.74 ms`** (**`4.54×` faster** than `203.31 ms` prior).
- **`audit_speculative_distribution.py` (`10,000` draws, Real `Qwen2.5-1.5B`, $T=1.0$):** `m=4` $\alpha=0.9769$ ($p=0.3077$, marg err `7.4e-17`); `m=8` $\alpha=0.9925$ ($\text{TVD}=0.0082 < \text{iid } 0.0118$, $p=0.9809$).
- **Distributed Control & Transport Plane (`v0.3.3`):**
  - `KVTransport SKV1 (CRC32, 3.94 MiB)`: encode **`1.67 ms`** (**`2.30 GiB/s`**), decode **`0.94 ms`** (**`4.09 GiB/s`**).
  - `KVTransport SKV2 (CRC32 + HMAC-SHA256, 3.94 MiB)`: encode **`3.69 ms`** (**`1.04 GiB/s`**), decode **`3.20 ms`**.
  - `PrefixAwareClusterRouter` (`16` nodes, `4,000` prefixes): `route()` = **`3.44 µs`** (**`291,106 req/s`**), O(1) `topology()` = **`30.58 µs`**.
  - `EventBus` OTel Snapshot (`500` WAL requests, single-pass): **`4.67 ms`**.
  - `OnlineRegimeChangeController`: **`51.15 µs/step`** (**`19,548 steps/s`**).

### 11.5 8-Model Cross-Architecture 761,051-Paragraph NIAH Audit (`bench_multimodel_100k_niah.py` + `Nemotron-3-Nano-4B`)

Evaluated across **8 real pretrained models** spanning **4 architecture families** (`Qwen2.5` GQA `d=64`/`128`, `SmolLM2` Llama `q_per_kv=3` & full `32Q/32KV` MHA, `TinyLlama` Llama-2 GQA `d=64`, and **`NVIDIA-Nemotron-3-Nano-4B`** Hybrid Mamba-2 + 4× Attention `NemotronHForCausalLM`) on unseen 5-digit passkeys planted at 4 depths (`10%, 25%, 50%, 75%`) inside haystacks sampled from **`761,051` real Wikipedia paragraphs** (`523.2M` chars, `WikiText-103-raw-v1`, RTX 4060 Laptop GPU, AC power):

| Real Pretrained Model | Architecture (`L / Q / KV / d`) | Full FP16 NIAH (`tok/s`) | Standalone H2O NIAH (`KV Saved`) | **StoikovKV Hybrid NIAH** | **StoikovKV KV Saved** | **TTFT `p50` / `p95`** | **StoikovKV Decode (`tok/s`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-0.5B-Instruct`** | `qwen2` `24L 14Q/2KV d=64` | 4/4 (`80.4`) | 1/4 (`75.6%`) | **3/4 (75.0%)** | **61.8%** | `64.7 / 163.6 ms` | **69.4** |
| **`HuggingFaceTB/SmolLM2-360M-Instruct`** | `llama` `32L 15Q/5KV d=64` | 4/4 (`71.1`) | 2/4 (`75.7%`) | **4/4 (100.0%)** | **60.4%** | `102.9 / 104.0 ms` | **45.1** |
| **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** | `llama` `22L 32Q/4KV d=64` | 4/4 (`90.7`) | 4/4 (`75.7%`) | **4/4 (100.0%)** | **62.5%** | `122.8 / 125.8 ms` | **74.6** |
| **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** | `llama` `24L 32Q/32KV d=64` | 4/4 (`57.7`) | 2/4 (`75.7%`) | **4/4 (100.0%)** | **61.3%** | `641.3 / 647.2 ms` | **34.4** |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | `qwen2` `28L 12Q/2KV d=128` | 4/4 (`63.3`) | 0/4 (`75.6%`) | **4/4 (100.0%)** | **47.7%** | `172.0 / 179.4 ms` | **54.8** |
| **`Qwen/Qwen2.5-3B-Instruct`** | `qwen2` `36L 16Q/2KV d=128` | 4/4 (`5.3`)* | 0/4 (`75.6%`) | **4/4 (100.0%)** | **64.1%** | `462.8 / 473.5 ms` | **5.3** |
| **`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (NF4)** | `nemotron_h` `42L (4×Attn+Mamba2) 40Q/8KV d=128` | 4/4 (`43.0`) | 4/4 (`75.6%`) | **4/4 (100.0%)** | **37.4% (1K) / 38.6% (2K)** | `751.2 / 764.4 ms` | **40.9 (1K) / 41.9 (2K)** |
| **`Qwen/Qwen2.5-7B-Instruct` (4-bit NF4)** | `qwen2` `28L 28Q/4KV d=128` | 4/4 (`38.6`) | 0/4 (`75.6%`) | **4/4 (100.0%)** | **64.6%** | `692.3 / 704.3 ms` | **32.4** |
| **Aggregate (All 8 Models, 32 Trials)** | **4 Families, `0.36B–7B`** | **32/32 (100.0%)** | **13/32 (40.6%)** | **31/32 (96.9%)** | **57.5% mean** | — | — |

*\*Note: `Qwen2.5-3B-Instruct` in full FP16 (`~6.2 GB` weights) sits at the 8 GB VRAM ceiling on the RTX 4060 Laptop GPU, causing PCIe paging during decode; 4-bit NF4 `Qwen2.5-7B-Instruct` fits cleanly in VRAM at `32.4–36.9 tok/s`.*

### 11.6 Full-System Chaos Engineering Report (`benchmarks/chaos_test_suite.py`)

| Chaos Suite | Adversarial Workload & Fault Injections | Result | Wall Time |
|---|---|---|---:|
| **`chaos_1_core_engine_and_kernels`** | 1,000 mixed `inference_mode()`/`no_grad()` `NaN`/`Inf` controller steps, `1e15` FP16 scale overflow, 2-bit lowbit across `d ∈ {32..256}`, BF16×500 + FP16 Triton Split-K SDPA w/ `local_k_pe=None` | **PASS** (0 NaNs, 0 crashes) | `2,523.4 ms` |
| **`chaos_2_kv_transport_flood_and_tamper`** | 50 random bit-flip tampers on `SKV2` HMAC-SHA256 packets, 12-thread concurrent client flood, 300 wrong-token probes, mid-frame TCP drops, `max_store_bytes` LRU eviction | **PASS** (`50/50` tamper caught, `300/300` ok, `300/300` bad-auth rejected) | `179.5 ms` |
| **`chaos_3_cluster_router_storm_and_ssrf`** | 20-thread `32,000`-route concurrent storm + node deaths + VRAM `0.96` spikes + 9 SSRF vectors (`::ffff:169.254.169.254`, `0.0.0.0`, creds, `file://`, `gopher://`) | **PASS** (`9/9` SSRF blocked, `32,000` routes, 0 errors) | `919.1 ms` |
| **`chaos_4_event_bus_wal_and_prom_injection`** | 8-thread 8,000-event WAL burst + injected corrupt truncated JSONL line + Prometheus newline/metric injection + 5 path-traversal topics | **PASS** (corrupt WAL survived, injection escaped, `5/5` bad topics rejected) | `105.0 ms` |
| **`chaos_5_http_and_inference_service_chaos`** | FastAPI `/health` path sanitization, `401` auth enforcement, `403` `Origin` spoofing (`localhost:8000.evil.com`), `413` oversized body DoS, `stoikov-inference` OOM FSM hysteresis (`HEALTHY → OOM → RECOVERING → HEALTHY`), C0/bidi prompt sanitization | **PASS** | `4,435.1 ms` |

### 11.7 26B–27B Frontier-Scale Models on 8 GB VRAM (`EKA-1` 26B/52L & `Gemma-3-27B-IT` 62L)

Executed on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, AC power)** using real pretrained safetensors checkpoints:

| Model & Execution Mode | Architecture | Policy | NIAH Retrieval | KV Saved | Logit Cosine | Peak VRAM | Throughput / TTFT |
|---|---|---|---|---:|---:|---:|---:|
| **`soketlabs/EKA-1` (26B, Shared-Expert GPU Resident)** | `52L` Hybrid (`23` Mamba-2 + `6` MLA `32H d_k=192/d_v=128` + `23` MoE) | Full FP16 (`4K`) | **4/4 (100.0%)** | `0.00%` | `1.0000` | `4.49 GiB` | `10.42 tok/s` / `5,559 ms` |
| **`soketlabs/EKA-1` (26B)** | *(Calibrated in `1.38s`, ridge res `6.9e-16`)* | Standalone H2O (`4K`) | `2/4` (`50.0%`) | `86.13%` | `0.9998` | `4.14 GiB` | `9.78 tok/s` / `5,878 ms` |
| **`soketlabs/EKA-1` (26B)** | *(15 Ret / 154 H2O / 23 Lexico)* | **StoikovKV Hybrid (`4K`)** | **4/4 (100.0%)** | **`83.89%`** (`482.8 → 77.8 MB`) | **`0.9997`** | **`4.19 GiB`** | `8.99 tok/s` / `7,373 ms` |
| **`unsloth/gemma-3-27b-it-bnb-4bit` (27B, NVMe Streaming)** | `62L` Gemma-3 (`32Q/16KV d=128`, sliding + global every 6th L) | Full BF16 (`761K`-para NIAH) | **2/2 (100.0%)** | `0.00%` | `1.0000` | `3.44 GiB` | `0.096 tok/s`* / `10,842 ms` |
| **`unsloth/gemma-3-27b-it-bnb-4bit` (27B)** | *(Zero-shot uncalibrated heuristic)* | Standalone H2O | `0/2` (`0.0%`) | `68.76%` | `0.6192` | `3.27 GiB` | `0.100 tok/s`* / `11,946 ms` |
| **`unsloth/gemma-3-27b-it-bnb-4bit` (27B)** | *(Zero-shot global-layer protection, 50% ret)* | **StoikovKV Hybrid** | **1/2 (50.0%)** (`75%` hit) | **`48.85%`** | `0.5969` | **`3.34 GiB`** | `0.087 tok/s`* / `13,141 ms` |

*\*Note: `Gemma-3-27B-IT` (`16.3 GB` 4-bit NF4 safetensors) exceeds the 8 GB VRAM + 15 GB host RAM envelope, so [bench_gemma3_27b_streaming.py](file:///mnt/storage/Projects/HashCode/benchmarks/bench_gemma3_27b_streaming.py) streams all 62 NF4 `Gemma3DecoderLayer` blocks layer-by-layer from NVMe onto CUDA (`3.34–3.44 GiB` peak VRAM). Decode throughput is NVMe-bandwidth-bound (`~0.09–0.10 tok/s`); zero-shot StoikovKV Hybrid recovers the 75%-depth passkey (`91537.`) where Standalone H2O collapses to `0/2` (`9999999` / `5-digit : 5-`), while calibrated `EKA-1` (`26B`) achieves `4/4 (100.0%)` at `83.89%` KV savings.*

### 11.8 NInfer-Inspired 5-Pillar Throughput Upgrade (`FullModelCUDAGraphRunner` + `ContinuousBatchedRunner` + `DoubleBufferedGemma3Streamer`)

Measured on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, AC power)** via [bench_ninfer_speedups.py](file:///mnt/storage/Projects/HashCode/benchmarks/bench_ninfer_speedups.py) ([ninfer_speedup_report.json](file:///mnt/storage/Projects/HashCode/benchmarks/results/ninfer_speedup_report.json)):

| Model | Eager HF (`C=1`) | CUDAGraph `C=1` | CUDAGraph `C=4` | CUDAGraph `C=8` | CUDAGraph `C=16` | CUDAGraph `C=32` | Peak Speedup vs Eager `C=1` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-0.5B-Instruct`** | `106.0 tok/s` | **`164.2 tok/s`** (`1.55×`) | `607.8 tok/s` | `1,062.6 tok/s` | `1,731.5 tok/s` | **`2,486.3 tok/s`** (`12.87 ms/step`) | **`23.46×`** | `2.24 GiB` |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | `67.7 tok/s` | `68.6 tok/s` | `239.7 tok/s` | `424.7 tok/s` | **`707.1 tok/s`** (`22.63 ms/step`) | — | **`10.44×`** | `3.66 GiB` |
| **`Qwen/Qwen2.5-7B-Instruct` (4-bit NF4)** | `39.5 tok/s` | `38.8 tok/s` | `55.3 tok/s` | **`102.2 tok/s`** (`78.30 ms/step`) | — | — | **`2.59×`** | `5.70 GiB` |
| **`Gemma-3-27B-IT` (`62L` NF4, `10L` GPU + `16L` Pinned RAM + Async Ping-Pong)** | `0.096 tok/s` *(Sync NVMe)* | **`0.156 tok/s`** (`1.63×`) | — | **`1.250 tok/s`** (`6,398 ms/step`) | — | — | **`13.02×`** | `6.17 GiB` |

### 11.9 Universal Pure-Python + Triton W4A16 Fused Engine (`FastW4TransformerEngine`, `C=1` Single-Stream, Zero Batching / Zero Speculation)

Measured across **7 real pretrained models** (`0.36B → 7B`, `Llama` & `Qwen2.5` families) via [bench_fast_w4_all_models.py](file:///mnt/storage/Projects/HashCode/benchmarks/bench_fast_w4_all_models.py) ([fast_w4_all_models.json](file:///mnt/storage/Projects/HashCode/benchmarks/results/fast_w4_all_models.json)) on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, `256 GB/s` GDDR6, AC power)**. Zero C++, zero Rust, zero `bitsandbytes`, zero HuggingFace in the hot loop — 100% readable Python + Split-K Triton W4A16 kernels captured in a single `torch.cuda.CUDAGraph`, integrated directly into [`StoikovInferenceEngine`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/server.py):

| Real Pretrained Model | Before (`HF Eager C=1`) | **FastW4 Triton (`C=1`, Single-Stream)** | `C=1` Speedup | Step Latency | Effective Bandwidth | Packed Weight | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`HuggingFaceTB/SmolLM2-360M-Instruct`** | `71.1 tok/s` | **`597.6 tok/s`** *(peak `632.6`)* | **`8.41×`** | **`1.67 ms/tok`** | `161.8 GB/s` | `277.3 MB` | `0.34 GiB` |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | `80.4 tok/s` | **`554.5 tok/s`** *(peak `616.9`)* | **`6.90×`** | **`1.80 ms/tok`** | **`272.2 GB/s`** | `502.7 MB` | `0.56 GiB` |
| **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** | `90.7 tok/s` | **`355.2 tok/s`** | **`3.92×`** | **`2.82 ms/tok`** | **`219.8 GB/s`** | `633.8 MB` | `0.76 GiB` |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | `63.3 tok/s` | **`245.9 tok/s`** *(peak `253.6`)* | **`3.88×`** | **`4.07 ms/tok`** | **`289.2 GB/s`** | `1,204.4 MB` | `1.35 GiB` |
| **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** | `57.7 tok/s` | **`222.9 tok/s`** | **`3.86×`** | **`4.49 ms/tok`** | **`225.0 GB/s`** | `1,033.7 MB` | `1.36 GiB` |
| **`Qwen/Qwen2.5-3B-Instruct`** | `5.3 tok/s` *(FP16 paging)* | **`125.9 tok/s`** | **`23.75×`** | **`7.94 ms/tok`** | **`259.6 GB/s`** | `2,111.3 MB` | `2.32 GiB` |
| **`Qwen/Qwen2.5-7B-Instruct`** | `38.6 tok/s` *(BNB NF4)* | **`60.9 tok/s`** | **`1.58×`** | **`16.41 ms/tok`** | **`268.8 GB/s`** *(105% HBM)* | `4,516.9 MB` | `5.12 GiB` |

### 11.10 Lossless Speculative Decoding (`C=1`) & Tensor-Core Batched W4A16 (`C=4..32`) (`bench_fast_w4_spec_and_batch.py`)

Measured on **`NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM, AC power)** using [`FastW4SpeculativeEngine`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/fast_w4_engine.py) (`Qwen2.5-0.5B` W4A16 draft, `γ=5`, verified `exact_greedy_match=True` on all targets) and [`FastW4BatchedDecodeRunner`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/fast_w4_engine.py) (`_w4a16_gemm_small_m_kernel` FP16 Tensor Cores, [fast_w4_spec_and_batch.json](file:///mnt/storage/Projects/HashCode/benchmarks/results/fast_w4_spec_and_batch.json)):

| Model (`W4A16`) | Raw `C=1` | **Speculative `C=1` (`0.5B` Draft, Exact Match)** | **Batched `C=4`** | **Batched `C=8`** | **Batched `C=16`** | **Batched `C=32`** | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-0.5B-Instruct`** | **`591.8 tok/s`** | — | — | `737.7 tok/s` | `1,457.7 tok/s` | **`2,909.3 tok/s`** (`11.0 ms`) | `0.65 GiB` |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | **`252.6 tok/s`** | `174.7 tok/s` *(35.7% acc, eager verify)* | — | `578.4 tok/s` | `1,198.9 tok/s` | **`1,866.7 tok/s`** (`17.1 ms`) | `2.00 GiB` |
| **`Qwen/Qwen2.5-3B-Instruct`** | **`126.2 tok/s`** | `103.8 tok/s` *(23.6% acc, eager verify)* | — | `448.8 tok/s` | **`891.8 tok/s`** (`17.9 ms`) | — | `2.78 GiB` |
| **`Qwen/Qwen2.5-7B-Instruct`** | **`61.0 tok/s`** | **`94.4 tok/s`** (**`1.55×`** vs W4 / **`2.45×`** vs BNB, `38.4%` acc) | `172.4 tok/s` | `309.2 tok/s` | **`513.9 tok/s`** (`31.1 ms`) | — | `5.26–5.63 GiB` |
