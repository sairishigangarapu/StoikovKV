# Technical References & Hardware/Software Baselines

Verified hardware specifications, software versions, and authoritative external reference manuals anchoring this handbook collection.

---

## 1. Verified Local Hardware Baseline (Measured `2026-11-30`)

| Component | Verified Specification | Source |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`AD107`, Ada Lovelace `sm_89`) | `nvidia-smi` |
| **VRAM** | `8,188 MiB` GDDR6 (`7,796 MiB` free at idle; 128-bit bus, `256 GB/s` theoretical peak BW) | `nvidia-smi` / Ada spec |
| **SMs / L2 Cache** | `24` SMs, `32 MiB` L2 cache, warp size `32`, max shared memory `100 KiB/SM` | `detect_gpu_profile()` / Ada whitepaper |
| **Measured Power & Clocks** | `13.9–15.45 W` battery power cap (`2100 MHz` graphics, `7001 MHz` mem) vs. `65–115 W` AC TDP | `nvidia-smi` & `01_BENCHMARK_NUMBERS.md` |
| **Host System** | Linux x86_64, `15 GiB` RAM, `0 B` swap | Workspace baseline |

---

## 2. Verified Python / CUDA / Triton Software Stack

| Package / Runtime | Verified Version | Status |
|---|---|---|
| **Python** | `3.12.3` (`.venv/bin/python`) | Installed |
| **PyTorch** | `2.12.0+cu130` (CUDA `13.0`) | Installed |
| **Triton** | `3.7.0` | Installed |
| **bitsandbytes** | `0.50.2` | Installed |
| **transformers** | `5.20.2` | Installed |
| **accelerate** | `1.15.0` | Installed |
| **pytest** | `9.1.1` | Installed |
| **vLLM** | `0.27.1` (`/tmp/venv-vllm`, linked to `torch 2.12.0+cu130`) | Installed & integrated (`src/stoikov_kv/vllm_connector.py`) |
| **torchao / flash_attn** | Not installed | Explicitly documented as optional INT4 GEMV / FA2 dependencies |

---

## 3. Multi-Architecture Hardware Matrix (`triton_kernels.py` 13 Presets)

StoikovKV's `select_kernel_config()` adapts tiles, warps, pipeline stages, and L2 eviction hints across 13 hardware profiles:
- **NVIDIA CUDA:** `turing_rtx2060` (`sm_75`), `rtx4060_ada` (`sm_89`), `a100_ampere` (`sm_80`), `h100_hopper` (`sm_90`, TMA), `b200_blackwell` (`sm_100`, TMEM `tcgen05`), `rtx5090_blackwell` (`sm_120`).
- **Non-NVIDIA GPUs:** `mi300x_rocm` (AMD CDNA3, warp size `64`), `intel_xpu` (Intel Xe), `apple_m3_mps` (Apple Silicon Metal).
- **CPUs:** `laptop_x86_avx2`, `server_x86_avx512`, `arm64_neon`, `cpu_fallback`.

---

## 4. Authoritative External Engineering Manuals

- **NVIDIA CUDA C++ Programming Guide & Best Practices Guide:** Execution model, memory coalescing, shared memory banks, CUDA Graphs, and PTX ISA.
- **NVIDIA Ada Lovelace / Hopper / Blackwell Architecture Whitepapers:** SM microarchitecture, Tensor Core throughput, TMA, and TMEM specifications.
- **OpenAI Triton Language Reference (`triton 3.x`):** `tl.load`/`tl.store`, `eviction_policy`, `tl.dot`, `tl.max_contiguous`, `num_warps`, `num_stages`.
- **PyTorch `torch.cuda.CUDAGraph` & `torch.nn.functional.scaled_dot_product_attention` Documentation:** Static graph capture constraints and FlashAttention/MemEfficient/Math SDPA dispatch.
