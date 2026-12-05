# Chapter 2: CUDA Programming and Execution Model

> **Prerequisites:** [Chapter 1: GPU Architecture and Memory Hierarchy](./gpu-architecture-and-memory-hierarchy.md) and basic C/C++ pointers. No prior CUDA experience assumed.  
> **Hardware Focus:** Writing and compiling CUDA C++ from scratch (`nvcc`), SIMT indexing, 2D tiled shared-memory GEMM, warp shuffles, coalescing, occupancy & register spilling, CUDA Streams, and CUDA Graphs (`CUDAGraphDecodeRunner`).

---

## 1. Intuition: Decoupling Logical Parallelism from Physical Silicon

A GPU program must run cleanly on both a 24-SM laptop GPU (RTX 4060) and a 132-SM datacenter GPU (H100) without rewriting a single line of code. CUDA achieves this by decoupling **logical parallelism** from **physical hardware**:

1. **You write a single function (a *kernel*)** describing what **one thread** does, parameterized by its built-in coordinates `threadIdx` and `blockIdx`.
2. **You launch a *Grid* of independent *Thread Blocks (CTAs)*** using the triple-chevron syntax `my_kernel<<<gridDim, blockDim>>>(...)`.
3. **The GPU's hardware GigaThread Engine** schedules CTAs onto available SMs in arbitrary order. Because CTAs cannot assume another CTA is executing concurrently, the exact same binary scales transparently from 24 SMs to 148 SMs.
4. **Inside each SM**, CTAs are sliced into 32-thread **Warps** that share fast registers (`__shfl_down_sync`) and on-chip Shared Memory (`__shared__` + `__syncthreads()`).
5. **On the host CPU side**, launching tiny decode kernels one-by-one incurs **$\sim 15\text{–}30\,\mu\text{s}$ of CPU dispatch overhead per kernel**—often longer than the GPU execution time itself! **CUDA Streams** overlap host/device transfers with compute, and **CUDA Graphs** capture an entire sequence of kernel launches into a single static DAG that replays in $\sim 2\text{–}5\,\mu\text{s}$.

---

## 2. Mental Model

### 2.1 The 4-Level CUDA Execution Hierarchy

```mermaid
flowchart TB
    G["Grid (1 Kernel Launch)\nDimension: gridDim.x * gridDim.y * gridDim.z Blocks\nScope: Global Memory (GDDR6/HBM) & L2"]
    B0["Thread Block / CTA (0,0)\nAssigned to 1 SM\nScope: __shared__ Memory + __syncthreads()"]
    B1["Thread Block / CTA (1,0)\nAssigned to 1 SM\nIndependent of other CTAs"]
    W0["Warp 0 (Lanes 0..31)\nSIMT Lockstep Execution\nScope: __shfl_down_sync() Registers"]
    W1["Warp 1 (Lanes 32..63)\nZero-Cycle Context Switch"]
    T0["Thread 0\nPrivate Registers (RF)"]
    T31["Thread 31\nPrivate Registers (RF)"]

    G --> B0 & B1
    B0 --> W0 & W1
    W0 --> T0 & T31
```

### 2.2 CUDA Streams: Serial Default Stream vs. 3-Stream Asynchronous Overlap

```mermaid
flowchart LR
    subgraph Serial["Default Stream (Stream 0) — Serialized"]
        direction LR
        S1["H2D Chunk 0"] --> S2["Kernel 0"] --> S3["D2H Chunk 0"] --> S4["H2D Chunk 1"] --> S5["Kernel 1"] --> S6["D2H Chunk 1"]
    end

    subgraph Async["Non-Default Streams + Pinned Memory — Overlapped Engines"]
        direction TB
        A0["Copy Engine H2D:  [H2D 0] [H2D 1] [H2D 2]"]
        A1["SM Compute:              [K 0]   [K 1]   [K 2]"]
        A2["Copy Engine D2H:                 [D2H 0] [D2H 1] [D2H 2]"]
    end
```

### 2.3 Eager Kernel Launch vs. CUDA Graph Replay

```mermaid
sequenceDiagram
    participant CPU as "Host CPU (Python + CUDA Driver)"
    participant GPU as "GPU Command Processor + SMs"

    Note over CPU,GPU: Eager Execution (Host-Bound Decode: 20 us launch > 5 us kernel)
    CPU->>GPU: Launch K1 (~20 us CPU overhead)
    GPU-->>GPU: Execute K1 (5 us) then IDLE (15 us)
    CPU->>GPU: Launch K2 (~20 us CPU overhead)
    GPU-->>GPU: Execute K2 (5 us) then IDLE (15 us)
    CPU->>GPU: Launch K3 (~20 us CPU overhead)
    GPU-->>GPU: Execute K3 (5 us)

    Note over CPU,GPU: CUDA Graph Replay (1 Launch for Entire DAG)
    CPU->>GPU: cudaGraphLaunch() (~3 us total)
    GPU-->>GPU: Execute K1 -> K2 -> K3 back-to-back (zero gaps!)
```

---

## 3. Mathematical Formulation

### 3.1 Thread Indexing, 2D Coordinates, and Grid Sizing

For a **1D grid** of blocks (`gridDim.x` blocks, `blockDim.x` threads/block), the global thread index $i$, warp ID $w$, and lane ID $\ell \in [0, 31]$ are:

$$
i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}, \qquad w = \left\lfloor \frac{\text{threadIdx.x}}{32} \right\rfloor, \qquad \ell = \text{threadIdx.x} \bmod 32
$$

To cover $N$ elements with block size $B = \text{blockDim.x}$, always use **integer ceiling division** (and guard `if (i < N)` inside the kernel):

$$
G = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor
$$

For a **2D grid** over an $M \times N$ matrix (used in tiled GEMM), each thread maps to row $r$ and column $c$:

$$
r = \text{blockIdx.y} \cdot \text{blockDim.y} + \text{threadIdx.y}, \qquad c = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}
$$

Notice that `threadIdx.x` varies fastest across consecutive lanes in a warp—so mapping `threadIdx.x` to the **column** $c$ of a row-major matrix `A[r * N + c]` guarantees **coalesced** global memory accesses!

### 3.2 SM Occupancy Bounds

**Occupancy** $\mathcal{O} \in (0, 1]$ is the ratio of active resident warps per SM ($W_{\text{active}}$) to the hardware maximum warps per SM ($W_{\max}$: $48$ on Ada `sm_89`, $64$ on A100/H100/B200):

$$
\mathcal{O} = \frac{W_{\text{active}}}{W_{\max}} = \frac{N_{\text{CTA}} \cdot W_{\text{CTA}}}{W_{\max}}
$$

where $W_{\text{CTA}} = \lceil \text{blockDim} / 32 \rceil$, and the maximum concurrent CTAs per SM, $N_{\text{CTA}}$, is strictly bounded by **four hardware limits**:

$$
N_{\text{CTA}} = \min\!\left(
    N_{\text{CTA}}^{\max},\;
    \left\lfloor \frac{W_{\max}}{W_{\text{CTA}}} \right\rfloor,\;
    \left\lfloor \frac{R_{\text{SM}}}{R_{\text{CTA}}} \right\rfloor,\;
    \left\lfloor \frac{S_{\text{SM}}}{S_{\text{CTA}}} \right\rfloor
)
$$

where $N_{\text{CTA}}^{\max}$ is max CTAs/SM ($24$ on Ada, $32$ on A100/H100/B200), $R_{\text{SM}} = 65{,}536$ registers/SM, $R_{\text{CTA}}$ is registers per CTA (rounded up to 256-register warp granularity), and $S_{\text{SM}}$ is max shared memory per SM ($100\text{ KiB}$ on Ada, $164\text{ KiB}$ on A100, $228\text{ KiB}$ on H100/B200).

### 3.3 Little's Law for Latency Hiding

To keep an SM's memory pipeline saturated without stalling, the **bytes in flight** per SM must satisfy **Little's Law**:

$$
\text{Bytes}_{\text{in-flight}} \ge B_{\text{SM}} \cdot L_{\text{mem}}
$$

**Worked Example (RTX 4060 Laptop `sm_89`):** $B_{\text{SM}} = 256\text{ GB/s} / 24 \approx 10.67\text{ GB/s}$, $L_{\text{mem}} \approx 300\text{ ns}$:

$$
\text{Bytes}_{\text{in-flight}} \ge 10.67 \times 10^9\text{ B/s} \times 300 \times 10^{-9}\text{ s} \approx 3{,}200\text{ Bytes/SM}
$$

One warp issuing a single 128-byte coalesced load puts $128\text{ B}$ in flight, requiring $\ge 25$ independent loads in flight per SM—achieved either via **25 active warps** (TLP) *or* **8 active warps each issuing 4 independent loads** (ILP via `float4` + loop unrolling).

### 3.4 CUDA Graph Host-Overhead Amortization

Suppose one decode step executes $K$ kernels, each with GPU execution time $t_{\text{gpu}, k}$ and CPU host dispatch latency $t_{\text{launch}} \approx 20\,\mu\text{s}$:
- **Eager execution:** $T_{\text{eager}} \approx \sum_{k=1}^{K} \max(t_{\text{gpu}, k},\, t_{\text{launch}})$
- **CUDA Graph replay:** $T_{\text{graph}} \approx t_{\text{replay}} + \sum_{k=1}^{K} t_{\text{gpu}, k}$, where $t_{\text{replay}} \approx 3\text{–}5\,\mu\text{s}$

When $t_{\text{gpu}, k} < t_{\text{launch}}$ (e.g., $K = 250$ tiny $4\,\mu\text{s}$ micro-kernels), eager execution takes $250 \times 20\,\mu\text{s} = 5.0\text{ ms}$ ($80\%$ GPU idle!) whereas CUDA Graph replay takes $1.005\text{ ms}$ (**$5.0\times$ speedup**). Conversely, when $t_{\text{gpu}, k} \gg t_{\text{launch}}$ (e.g., large bandwidth-bound GEMVs), CPU launch overhead is already hidden behind GPU execution and graphs yield modest ($1.02\text{–}1.10\times$) gains—exactly as verified in StoikovKV's T-01 benchmark!

---

## 4. Computational Mechanics

### 4.1 CUDA C++ Qualifiers, Memory Lifecycle & Compilation (`nvcc`)

Every function in a `.cu` file carries an execution-space qualifier:
- **`__global__`:** Executed on the **GPU**, launched from the **CPU** via `<<<gridDim, blockDim, sharedBytes, stream>>>`. Must return `void`.
- **`__device__`:** Executed on the **GPU**, callable only from `__global__` or other `__device__` functions (inline helper math, warp shuffles).
- **`__host__`:** Standard CPU function (default). `__host__ __device__` compiles for both.

**Compilation with `nvcc`:**
```bash
# Compile for RTX 4060 Laptop (Ada Lovelace sm_89) with register/spill diagnostics
nvcc -O3 -arch=sm_89 --ptxas-options=-v vec_add.cu -o vec_add
```
`nvcc` splits the `.cu` file into host C++ (compiled by `g++`) and device code (compiled to virtual assembly **PTX** and then native GPU machine code **SASS** for `sm_89`). Always pass `--ptxas-options=-v` during development to inspect:
```text
ptxas info : Used 32 registers, 4096 bytes smem, 0 bytes spill stores, 0 bytes spill loads
```
If **`spill stores > 0`** or **`spill loads > 0`**, the compiler ran out of registers and is spilling temporary variables into **local memory**—which physically resides in slow L1/L2/DRAM and causes a sudden $2\times\text{–}5\times$ slowdown!

### 4.2 Memory Coalescing vs. Strided Access (SoA vs. AoS)

Suppose each of $N$ particles has `(x, y, z, w)` coordinates:
- **Array of Structures (AoS):** `struct Particle { float x, y, z, w; }; Particle p[N];`. If thread `tid` reads `p[tid].x`, consecutive threads access bytes `0, 16, 32, 48, ...` (stride 16 B). A 32-thread warp spans $512\text{ B} = 16$ sectors instead of 4 sectors $\implies \eta_{\text{coal}} = 128 / 512 = \mathbf{25\%}$ ($75\%$ bandwidth wasted!).
- **Structure of Arrays (SoA):** `float x[N], y[N], z[N], w[N];`. Thread `tid` reads `x[tid]` at bytes `0, 4, 8, 12, ...` (stride 4 B). All 32 threads fit inside **1 aligned 128-byte cache line (4 sectors)** $\implies \eta_{\text{coal}} = \mathbf{100\%}$!

### 4.3 Synchronization Primitives & Warp Shuffles

| Primitive | Scope | Mechanism & Latency | Typical Use Case |
| :--- | :--- | :--- | :--- |
| `__shfl_down_sync(mask, val, delta)` | **Warp** (32 threads) | Register-to-register crossbar; **~2 cycles**, zero SMEM | Intra-warp sum/max reductions (softmax, dot products) |
| `__shfl_xor_sync(mask, val, laneMask)` | **Warp** (32 threads) | Butterfly register exchange; **~2 cycles**, zero SMEM | All-reduce where *every* lane receives the final sum |
| `__syncwarp(mask)` | **Warp** (32 threads) | Reconverges divergent lanes (`sm_70+`) | Post-divergence warp coordination |
| `__syncthreads()` | **Thread Block (CTA)** | Hardware barrier (`BAR.SYNC`) + CTA memory fence; **~10–20 cycles** | Coordinating `__shared__` writes before reads |
| `atomicAdd(addr, val)` | **Block or Global** | Hardware RMW in SMEM or L2; serializes contending threads | Histogramming, Split-K accumulation |
| `__threadfence()` | **Device (All SMs)** | Flushes writes through L1 to L2 for cross-CTA visibility | Persistent kernels, lock-free queues |

**How `__shfl_down_sync` Reduces 32 Values in 5 Steps (Zero Shared Memory):**
In each step, lane $\ell$ receives the register value of lane $\ell + \text{offset}$ and adds it to its own register:
- `offset = 16`: lanes `0..15` accumulate `16..31`
- `offset = 8`: lanes `0..7` accumulate `8..15`
- `offset = 4` $\to$ `2` $\to$ `1`: lane `0` holds the exact sum of all 32 lanes in $\sim 10$ cycles!

> **Deadlock Rule:** `__syncthreads()` MUST be executed by **every** thread in the CTA. Putting `__syncthreads()` inside a divergent branch (`if (threadIdx.x < 16) __syncthreads();`) hangs the GPU forever.

### 4.4 Why 100% Occupancy Is Not Always Optimal (Volkov's Law)

At $100\%$ occupancy on Ada `sm_89` ($48$ warps $= 1{,}536$ threads/SM), each thread gets at most $\lfloor 65{,}536 / 1{,}536 \rfloor = 42$ registers (only $32$ on A100/H100). Fused kernels like FlashAttention or StoikovKV's `_fused_lexico_sdpa_kernel` need 64–128 registers/thread for accumulators. Forcing $100\%$ occupancy triggers **register spilling** into DRAM. As Vasily Volkov showed, **25–50% occupancy with high ILP** (register tiling + `float4` loads) routinely beats $100\%$ occupancy.

### 4.5 CUDA Streams, Pinned Memory, and CUDA Graphs

- **Streams (`cudaStream_t`):** Independent FIFO queues on the GPU. Operations in different non-default streams overlap H2D copy, SM compute, and D2H copy.
- **Pinned Memory (`cudaMallocHost` / `tensor.pin_memory()`):** Page-locked host RAM that GPU DMA engines can read directly over PCIe. Calling `cudaMemcpyAsync` on *pageable* memory silently degrades to a synchronous CPU staging copy!
- **CUDA Graphs (`cudaStreamBeginCapture` $\to$ `cudaStreamEndCapture` $\to$ `cudaGraphInstantiate` $\to$ `cudaGraphLaunch`):** Records a stream's operations into a static executable DAG (`cudaGraphExec_t`).
  - **4 Strict Invariants:** (1) Static tensor shapes & fixed pointer addresses (`static_in.copy_(x)` before replay); (2) Zero host-device syncs (`.item()`, `cudaDeviceSynchronize()`) during capture; (3) Side-stream warmup (`warmup_steps >= 3`) before capture so cuBLAS/Triton allocate workspaces beforehand; (4) Private memory pool isolation.

---

## 5. Minimal Working CUDA C++ & Python Code (From Scratch)

### 5.1 Your First Complete CUDA Program: Vector Addition (`vec_add.cu`)

```cpp
// Compile & run on RTX 4060 (sm_89):
//   nvcc -O3 -arch=sm_89 --ptxas-options=-v vec_add.cu -o vec_add && ./vec_add
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do {                                           \
    cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                cudaGetErrorString(err));                               \
        exit(EXIT_FAILURE);                                             \
    }                                                                   \
} while (0)

// __global__ runs on GPU; launched from CPU via <<<gridDim, blockDim>>>
__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // Global 1D thread index
    if (i < N) {                                    // Boundary guard for tail block
        c[i] = a[i] + b[i];                         // Coalesced 128B warp load/store
    }
}

int main() {
    const int N = 1 << 20;  // 1,048,576 floats (4 MiB)
    const size_t bytes = N * sizeof(float);

    std::vector<float> h_a(N, 1.5f), h_b(N, 2.5f), h_c(N, 0.0f);
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    int blockDim = 256;                        // 8 warps per CTA
    int gridDim  = (N + blockDim - 1) / blockDim;  // Ceiling division = 4096 CTAs
    vec_add_kernel<<<gridDim, blockDim>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    printf("c[0] = %.1f, c[N-1] = %.1f (expected 4.0)\n", h_c[0], h_c[N - 1]);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    return 0;
}
```

### 5.2 2D Tiled Shared-Memory GEMM (`__shared__` + `__syncthreads()`)

Naive GEMM reads $A$ and $B$ from DRAM $K$ times per output element. Tiling loads $32 \times 32$ tiles into fast Shared Memory once and reuses every loaded element $32\times$—with `+1` column padding to avoid 32-way bank conflicts:

```cpp
// Compile: nvcc -O3 -arch=sm_89 --ptxas-options=-v tiled_gemm.cu -o tiled_gemm
#include <cuda_runtime.h>

constexpr int TILE = 32;

__global__ void tiled_gemm_f32(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K) {
    // +1 padding guarantees conflict-free Shared Memory reads/writes
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    // Sweep K dimension in TILE-wide chunks
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int a_col = k0 + threadIdx.x;
        int b_row = k0 + threadIdx.y;
        // 1. Cooperative coalesced load: Global Memory -> Shared Memory
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();  // Barrier 1: wait until entire tile is loaded

        // 2. Compute partial dot product from fast on-chip SRAM
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();  // Barrier 2: wait until all warps finish reading before overwriting tile
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```

### 5.3 Warp-Shuffle Block Reduction (`__shfl_down_sync`)

```cpp
__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }
    return val;
}

__global__ void block_reduce_sum_kernel(const float* __restrict__ in,
                                        float* __restrict__ out, int N) {
    __shared__ float warp_sums[32];  // Max 32 warps per CTA (1024 threads)
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int lane = tid & 31, warp_id = tid >> 5;

    float sum = 0.0f;
    for (int i = gid; i < N; i += gridDim.x * blockDim.x) sum += in[i];  // Grid-stride loop

    sum = warp_reduce_sum(sum);             // Step 1: Intra-warp reduction in registers
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {                     // Step 2: Warp 0 reduces per-warp partial sums
        int num_warps = (blockDim.x + 31) >> 5;
        sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) atomicAdd(out, sum);
    }
}
```

### 5.4 Asynchronous Multi-Stream Pipeline & CUDA Graph Capture (C++ & Python)

**CUDA C++ — Pinned Memory + `cudaMemcpyAsync` + `cudaStreamBeginCapture`:**
```cpp
// 1. Pinned host buffer for true async DMA overlap
float* h_pinned = nullptr;
cudaMallocHost(&h_pinned, bytes);  // Page-locked!

cudaStream_t stream;
cudaStreamCreate(&stream);

// 2. Capture an entire sequence of async copies + kernels into a CUDA Graph
cudaGraph_t graph;
cudaGraphExec_t graph_exec;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
cudaMemcpyAsync(d_a, h_pinned, bytes, cudaMemcpyHostToDevice, stream);
vec_add_kernel<<<gridDim, blockDim, 0, stream>>>(d_a, d_b, d_c, N);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);

// 3. Replay the entire DAG in a single ~3 us launch on every decode step
for (int step = 0; step < 100; ++step) {
    cudaGraphLaunch(graph_exec, stream);
}
cudaStreamSynchronize(stream);
```

**Python / PyTorch — Production Pattern Matching `CUDAGraphDecodeRunner`:**
```python
import torch

def capture_decode_step(fn, sample_in: torch.Tensor, warmup_steps: int = 3):
    static_in = sample_in.detach().clone()
    # 1. Warm up on a side stream to stabilize cuBLAS/Triton workspaces & caching allocator
    side_stream = torch.cuda.Stream(device=sample_in.device)
    side_stream.wait_stream(torch.cuda.current_stream(sample_in.device))
    with torch.cuda.stream(side_stream):
        for _ in range(warmup_steps):
            _ = fn(static_in)
    torch.cuda.current_stream(sample_in.device).wait_stream(side_stream)
    torch.cuda.synchronize(sample_in.device)

    # 2. Capture static DAG into a CUDA Graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = fn(static_in)

    def replay(x: torch.Tensor) -> torch.Tensor:
        static_in.copy_(x)   # Must copy into the captured static address
        graph.replay()       # Single ~3 us GPU launch for the entire DAG
        return static_out

    return replay
```

---

## 6. Performance Consequences

1. **Wave Quantization (Tail Effect):** On an RTX 4060 (24 SMs) running 2 CTAs/SM (48 CTAs per wave), launching 49 CTAs requires **2 full waves**—leaving 23 of 24 SMs completely idle on the second wave and nearly doubling latency! Always size grids to be either $\gg N_{\text{SM}}$ or close to a multiple of $N_{\text{SM}}$.
2. **Host-Bound Decode Collapse:** Autoregressive LLM decode ($B=1, T=1$) launches hundreds of tiny kernels ($<10\,\mu\text{s}$). Without CUDA Graphs or kernel fusion, Python/CUDA host dispatch accounts for $50\text{–}80\%$ of end-to-end token latency.
3. **Register Spill Cliff:** Exceeding the per-thread register limit spills temporaries to local memory (L1/L2/DRAM), causing abrupt $2\times\text{–}5\times$ regressions—always verify `0 bytes spill` via `--ptxas-options=-v`.
4. **Silent Pageable Copy Serialization:** Calling `cudaMemcpyAsync` or PyTorch `.to("cuda", non_blocking=True)` on a non-pinned host buffer silently falls back to a synchronous CPU staging copy, destroying stream overlap.

---

## 7. Connection to StoikovKV (`src/stoikov_kv/triton_kernels.py`)

- **Production CUDA Graph Wrapper ([`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108)):**
  - Implements the exact side-stream warmup (`warmup_steps=3`), cross-stream event sync (`stream.wait_stream(...)` $\to$ `current_stream.wait_stream(stream)` $\to$ `torch.cuda.synchronize()`), and `torch.cuda.CUDAGraph()` capture workflow.
  - Enforces strict runtime safety in `run(x)`: if `x.shape`, `x.dtype`, or `x.device` mismatches `_static_in` (or if running on CPU), it falls back seamlessly to eager `self._fn(x)`; otherwise it executes `self._static_in.copy_(x)` and `self._graph.replay()`.
- **3D Grid Parallelism & Wave Utilization ([`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412)):** Launches a 3D grid `(triton.cdiv(t_total, block_n), bsz * h_lex, 2)` where `program_id(2)` splits Key (`0`) and Value (`1`) reconstruction across independent CTAs, doubling parallelism across the RTX 4060's 24 SMs while halving launch count.
- **Split-K Grid Expansion ([`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L665)):** Launches `(B * H_kv, num_splits)` CTAs so that even with `B = 1, H_kv = 4` (which would otherwise leave 20 of 24 SMs idle!), all 24 SMs stay fully occupied across the sequence length `T`.
- **Architecture-Aware Warp Sizing ([`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L265)):** Sets `num_warps = 4` (128 threads/CTA, lower register pressure) or `num_warps = 8` (256 threads/CTA, higher latency hiding for large workloads) on CUDA, and `num_warps = 4` for AMD 64-lane wavefronts (`warp_size == 64`).

---

## 8. Concise Revision Summary

- **Execution Hierarchy:** Grid (`<<<gridDim, blockDim>>>`) $\to$ CTA/Block (mapped to 1 SM, shares `__shared__` + `__syncthreads()`) $\to$ Warp (32 SIMT threads, shares `__shfl_down_sync()`) $\to$ Thread (private registers).
- **Coalescing & Tiling:** Map `threadIdx.x` to the innermost contiguous dimension (SoA layout) for 100% sector efficiency; use 2D `__shared__` tiles with `+1` padding and two `__syncthreads()` barriers to reuse global loads $B_K\times$.
- **Occupancy & Spills:** Check `nvcc --ptxas-options=-v` for zero register spills. Moderate occupancy ($25\text{–}50\%$) with high ILP frequently outperforms $100\%$ occupancy.
- **Streams & Pinned Memory:** Use `cudaMallocHost` (pinned memory) + non-default `cudaStream_t` to overlap H2D, compute, and D2H.
- **CUDA Graphs:** Capture fixed-shape decode DAGs with side-stream warmup (`CUDAGraphDecodeRunner`) to collapse hundreds of $\sim 20\,\mu\text{s}$ launches into a single $\sim 3\,\mu\text{s}$ replay.
