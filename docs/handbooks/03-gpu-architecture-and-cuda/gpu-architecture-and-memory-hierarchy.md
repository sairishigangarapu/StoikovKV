# Chapter 1: GPU Architecture and Memory Hierarchy

> **Prerequisites:** Basic computer organization (what a CPU core, ALU, cache, and DRAM are). No prior GPU knowledge assumed.  
> **Hardware Focus:** NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace `sm_89`, `24 SMs`, `256 GB/s` GDDR6, `32 MiB` L2) alongside Datacenter A100 (`sm_80`), H100 (`sm_90`), and B200 (`sm_100`).

---

## 1. Intuition: Why GPUs Exist (Latency vs. Throughput)

Suppose you have a fixed silicon budget—say, 20 billion transistors on a die—and you want to compute a billion floating-point multiplications. You face a fundamental architectural fork in the road:

- **The CPU Design Philosophy (Latency-Minimizing):** A CPU assumes your program is a single, complex, branch-heavy serial thread (an OS kernel, a compiler, a database query planner). To make that *one* thread finish as fast as possible, the CPU spends $\sim 70\text{–}80\%$ of its die area on **non-compute overhead**: giant L1/L2/L3 caches (to avoid ever waiting on DRAM), deep out-of-order execution engines, speculative branch predictors, and register-renaming tables. Only a small fraction of silicon is left for actual math units (ALUs).
- **The GPU Design Philosophy (Throughput-Maximizing):** A GPU assumes your workload has **tens of thousands of independent, regular operations** (pixels in a frame, elements of a matrix multiply, tokens in an attention head). It rips out speculative execution, branch prediction, and giant per-core caches, and spends the freed silicon on **massive banks of ALUs, Tensor Core matrix engines, and huge register files**.

How does a GPU survive a 400–600 cycle DRAM read without a giant per-core cache or out-of-order engine? **Zero-overhead hardware multithreading.** Instead of trying to make one thread avoid stalling, a GPU packs up to **48–64 groups of 32 threads (warps)** onto every core simultaneously. The instant Warp 0 stalls waiting for DRAM, the hardware warp scheduler switches to Warp 1 on the **very next clock cycle**—with zero context-switch cost, because every warp's registers stay live on-chip in the massive 256 KiB Register File!

```mermaid
flowchart LR
    subgraph CPU["CPU Core (Latency-Optimized Silicon)"]
        direction TB
        C_CTRL["Deep Control Logic\nBranch Prediction + Out-of-Order\n(~35% die area)"]
        C_CACHE["Large Multi-Level Caches\nL1 + L2 + L3\n(~45% die area)"]
        C_ALU["Few Wide SIMD ALUs\n(~20% die area)"]
    end

    subgraph GPU["GPU Streaming Multiprocessor (Throughput-Optimized Silicon)"]
        direction TB
        G_CTRL["Lean In-Order Warp Schedulers\n4 Schedulers / SM\n(~10% die area)"]
        G_RF["Massive Register File (256 KiB)\n+ Shared SRAM (100-228 KiB)\n(~30% die area)"]
        G_ALU["Dense Compute Arrays\n128 FP32 CUDA Cores + 4 Tensor Cores\n(~60% die area)"]
    end
```

Understanding GPU performance from scratch boils down to **two physical laws**:
1. **Compute is cheap; data movement is expensive.** Moving a single 32-bit float from off-chip GDDR6/HBM to a register consumes $\sim 100\times$ more energy and $\sim 400\times$ more latency than multiplying it in a register.
2. **Parallelism must be regular.** Hardware executes 32 threads in lockstep (a **warp**) and fetches off-chip memory in aligned 32-byte sectors / 128-byte cache lines. Fighting this granularity—via divergent branches, strided global accesses, or shared-memory bank conflicts—multiplies effective latency by up to $32\times$.

---

## 2. Mental Model

### 2.1 From GPU Chip Down to a Streaming Multiprocessor (SM)

A modern NVIDIA GPU is an array of independent **Streaming Multiprocessors (SMs)**—think of an SM as a self-contained "vector super-core." All SMs connect via a high-bandwidth crossbar to a unified device-wide **L2 Cache**, which fronts the off-chip **GDDR6 or HBM** memory controllers.

Inside every SM sit **4 Processing Blocks (Sub-Partitions)**. Each sub-partition has its own Warp Scheduler, Dispatch Unit, **64 KiB slice of the Register File** ($16{,}384$ 32-bit registers), scalar CUDA Cores (FP32/INT32), Special Function Units (SFUs), and **1 Tensor Core**. All 4 sub-partitions share a single unified **L1 Data Cache / Shared Memory (SMEM)** SRAM array.

```mermaid
flowchart TB
    subgraph GPU["GPU Die (RTX 4060: 24 SMs | A100: 108 SMs | H100: 132 SMs | B200: 148 SMs)"]
        direction TB
        subgraph SM["Streaming Multiprocessor (SM) — 4 Sub-Partitions"]
            direction LR
            SP0["Sub-Partition 0\nWarp Sched + 16K Regs\nCUDA Cores + Tensor Core"]
            SP1["Sub-Partition 1\nWarp Sched + 16K Regs\nCUDA Cores + Tensor Core"]
            SP2["Sub-Partition 2\nWarp Sched + 16K Regs\nCUDA Cores + Tensor Core"]
            SP3["Sub-Partition 3\nWarp Sched + 16K Regs\nCUDA Cores + Tensor Core"]
        end
        SMEM["Unified L1 Data Cache / Shared Memory SRAM\n(128 KiB Ada | 192 KiB A100 | 256 KiB H100/B200)"]
        TMEM["Tensor Memory (TMEM)\n256 KiB/SM (Blackwell sm_100 only)"]
        L2["Unified L2 Cache\n(32 MiB RTX 4060 | 40 MiB A100 | 50 MiB H100 | 128 MiB B200)"]
        DRAM["Off-Chip Global Memory\n(GDDR6 256 GB/s | HBM2e 2.04 TB/s | HBM3 3.35 TB/s | HBM3e 8.0 TB/s)"]
        HOST["Host RAM via PCIe Gen4/5 (32-64 GB/s) or NVLink (900-1800 GB/s)"]
    end

    SP0 & SP1 & SP2 & SP3 <--> SMEM
    SP0 & SP1 & SP2 & SP3 <-.-> TMEM
    SMEM <--> L2
    L2 <--> DRAM
    DRAM <--> HOST
```

### 2.2 The Warp Scheduler Lifecycle

Every cycle, each of the 4 warp schedulers inside an SM manages a pool of **Active** (resident) warps (up to 12 warps per sub-partition on Ada `sm_89`, or 16 on A100/H100). A warp transitions continuously between three states:

```mermaid
stateDiagram-v2
    [*] --> Active: Block assigned to SM
    Active --> Eligible: Operands ready & pipeline free
    Active --> Stalled: Waiting on DRAM / SMEM / Barrier / Pipe
    Stalled --> Eligible: Dependency clears (Scoreboard ready)
    Eligible --> Issued: Selected by Warp Scheduler (1 instr/cycle)
    Issued --> Active: Next PC fetched
    Active --> [*]: Warp exits
```

If **at least one** warp in a sub-partition is `Eligible` on cycle $t$, the scheduler issues an instruction and the hardware stays 100% busy—even if 11 other warps are `Stalled` waiting on 400-cycle GDDR6 reads. A cycle is wasted (`No Eligible Warp`) only when *every* resident warp in that sub-partition is simultaneously stalled.

### 2.3 The GPU Memory Hierarchy Pyramid

Each step down the memory hierarchy trades **$\sim 5\text{–}10\times$ higher capacity** for **$\sim 3\text{–}10\times$ higher latency and lower bandwidth**:

| Memory Level | Scope | Typical Capacity | Latency (Cycles) | Peak Aggregate Bandwidth | Programmer Control |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Register File (RF)** | Per Thread | 256 KiB / SM (max 255 regs/thread) | $1$ | $>100\text{ TB/s}$ | Implicit (compiler) |
| **Tensor Memory (TMEM)** | Per SM (`sm_100`) | 256 KiB / SM | $\sim 5\text{–}10$ | $>50\text{ TB/s}$ | Explicit (`tcgen05` / PTX) |
| **Shared Memory (SMEM)** | Per Thread Block (CTA) | 100–228 KiB / SM | $\sim 20\text{–}30$ | $\sim 15\text{–}33\text{ TB/s}$ | Explicit (`__shared__`) |
| **L1 Data Cache** | Per SM | Shares SRAM with SMEM | $\sim 25\text{–}35$ | $\sim 15\text{–}33\text{ TB/s}$ | Cache hints (`__ldg`, PTX) |
| **L2 Cache** | Device-Wide | 32 MiB (4060) – 128 MiB (B200) | $\sim 150\text{–}250$ | $\sim 2\text{–}12\text{ TB/s}$ | Eviction hints (`evict_first`/`last`) |
| **Global Memory (GDDR6/HBM)** | Device-Wide | 8 GB (4060) – 192 GB (B200) | $\sim 400\text{–}600$ | $0.256\text{–}8.0\text{ TB/s}$ | Explicit (`cudaMalloc`) |
| **Host Memory (DRAM)** | System-Wide | 32 GB – 2 TB+ | $>5,000$ | $32\text{–}64\text{ GB/s}$ (PCIe) / $900\text{ GB/s}$ (NVLink) | Pinned (`cudaMallocHost`) |

---

## 3. Mathematical Formulation & Worked Hardware Calculations

### 3.1 Peak Compute Throughput and Off-Chip Memory Bandwidth

Let:
- $N_{\text{SM}}$ = number of Streaming Multiprocessors on the GPU (dimensionless)
- $f_{\text{clk}}$ = boost clock frequency ($\text{Hz} = \text{cycles/s}$)
- $C_{\text{ops}}$ = arithmetic operations completed per SM per clock cycle ($\text{FLOP/cycle/SM}$, counting one FMA $a \cdot b + c$ as $2\text{ FLOP}$)
- $W_{\text{bus}}$ = memory bus width ($\text{bits}$)
- $R_{\text{mem}}$ = effective memory data transfer rate ($\text{transfers/s}$, e.g., $\text{GT/s} \times 10^9$)

Then the **peak compute throughput** $P_{\text{peak}}$ ($\text{FLOP/s}$) and **peak memory bandwidth** $B_{\text{mem}}$ ($\text{Bytes/s}$) are:

$$
P_{\text{peak}} = N_{\text{SM}} \cdot f_{\text{clk}} \cdot C_{\text{ops}}, \qquad B_{\text{mem}} = \frac{W_{\text{bus}}}{8} \cdot R_{\text{mem}}
$$

**Worked Example 1 — RTX 4060 Laptop (`sm_89`) Bandwidth & Scalar FP32 Compute:**
- **GDDR6 Bandwidth:** $W_{\text{bus}} = 128\text{ bits}$ (four 32-bit GDDR6 channels), effective data rate $R_{\text{mem}} = 16\text{ GT/s} = 16 \times 10^9\text{ s}^{-1}$:
  $$
  B_{\text{mem}} = \frac{128}{8}\text{ Bytes} \times 16 \times 10^9\text{ s}^{-1} = 256\text{ GB/s}
  $$
- **Scalar FP32 Throughput:** $N_{\text{SM}} = 24$, $128$ FP32 CUDA Cores/SM ($C_{\text{ops}} = 128 \times 2 = 256\text{ FLOP/cycle/SM}$), boost clock $f_{\text{clk}} \approx 2.37\text{ GHz}$ (at full AC TDP):
  $$
  P_{\text{FP32}} = 24 \times 2.37 \times 10^9\text{ s}^{-1} \times 256\text{ FLOP} \approx 14.56\text{ TFLOP/s}
  $$
- **FP16 Dense Tensor Core Throughput:** Ada's 4 Tensor Cores per SM execute $1{,}024\text{ FP16 FMA/cycle/SM} = 2{,}048\text{ FLOP/cycle/SM}$ (with FP16 accumulate) or $1{,}024\text{ FLOP/cycle/SM}$ (with FP32 accumulate):
  $$
  P_{\text{FP16-TC (FP32 acc)}} \approx 24 \times 2.37 \times 10^9 \times 1{,}024 \approx 58.2\text{ TFLOP/s} \quad (\approx 116\text{ TFLOP/s w/ FP16 acc; } 60\text{–}90\text{ TFLOP/s typical under laptop TDP})
  $$

**Worked Example 2 — H100 SXM5 (`sm_90`) HBM3 Bandwidth:**
- 5 active HBM3 stacks $\times$ 1024-bit bus = $W_{\text{bus}} = 5{,}120\text{ bits}$ at $R_{\text{mem}} \approx 5.23\text{ GT/s}$:
  $$
  B_{\text{mem}} = \frac{5{,}120}{8} \times 5.23 \times 10^9 \approx 3{,}350\text{ GB/s}
  $$

### 3.2 Register File Budget & Worked Occupancy Math

Every SM on Ada, Ampere, Hopper, and Blackwell has **$R_{\text{SM}} = 65{,}536$ 32-bit registers** ($256\text{ KiB}$), split evenly across its 4 sub-partitions ($16{,}384$ registers per sub-partition). Crucially, hardware allocates registers to warps in discrete chunks of **256 registers per warp** (i.e., multiples of 8 registers per thread), and no single thread may ever exceed **255 registers**.

For a kernel using $r$ registers per thread and $W_{\text{CTA}}$ warps per block:

$$
R_{\text{warp}} = \left\lceil \frac{32 \cdot r}{256} \right\rceil \cdot 256, \qquad R_{\text{CTA}} = W_{\text{CTA}} \cdot R_{\text{warp}}
$$

**Worked Occupancy Calculation (RTX 4060 `sm_89` vs. H100 `sm_90`):**
Suppose a kernel launches blocks of $256$ threads ($W_{\text{CTA}} = 8$ warps), uses $r = 64$ registers/thread, and requests $S_{\text{CTA}} = 32\text{ KiB}$ ($32{,}768\text{ B}$) of Shared Memory.
1. **Registers per CTA:** $R_{\text{warp}} = \lceil 32 \times 64 / 256 \rceil \times 256 = 2{,}048\text{ regs/warp} \implies R_{\text{CTA}} = 8 \times 2{,}048 = 16{,}384\text{ regs/CTA}$.
2. **Register-limited CTAs/SM:** $\lfloor 65{,}536 / 16{,}384 \rfloor = 4$ CTAs/SM.
3. **Warp-limited CTAs/SM:**
   - RTX 4060 (`sm_89`, $W_{\max} = 48$): $\lfloor 48 / 8 \rfloor = 6$ CTAs/SM.
   - H100 (`sm_90`, $W_{\max} = 64$): $\lfloor 64 / 8 \rfloor = 8$ CTAs/SM.
4. **SMEM-limited CTAs/SM:**
   - RTX 4060 ($S_{\text{SM}} = 100\text{ KiB}$): $\lfloor 100 / 32 \rfloor = \mathbf{3}$ CTAs/SM $\implies W_{\text{active}} = 3 \times 8 = 24$ warps $\implies \mathcal{O} = 24 / 48 = \mathbf{50\%}$ (SMEM-bound!).
   - H100 ($S_{\text{SM}} = 228\text{ KiB}$): $\lfloor 228 / 32 \rfloor = 7$ CTAs/SM $\implies \min(32, 8, 4, 7) = \mathbf{4}$ CTAs/SM $\implies W_{\text{active}} = 4 \times 8 = 32$ warps $\implies \mathcal{O} = 32 / 64 = \mathbf{50\%}$ (Register-bound!).

Notice how **increasing $r$ by just 1 register** (from $64 \to 65$) jumps $R_{\text{warp}}$ from $2{,}048 \to 2{,}304$, pushing $R_{\text{CTA}}$ to $18{,}432$ and collapsing $\lfloor 65{,}536 / 18{,}432 \rfloor$ from $4 \to 3$ CTAs/SM (a $25\%$ occupancy cliff on H100!).

### 3.3 Shared Memory Bank Index and Conflict Degree

NVIDIA Shared Memory (SRAM) is physically striped across $B_{\text{banks}} = 32$ independent memory banks, each $w_{\text{bank}} = 4\text{ Bytes}$ (32 bits) wide. For any byte address $a$ within shared memory, its bank index $b(a) \in \{0, 1, \dots, 31\}$ is:

$$
b(a) = \left\lfloor \frac{a}{4} \right\rfloor \bmod 32
$$

| Word Index (`float[i]`) | Byte Address $a$ | Bank Index $b(a) = i \bmod 32$ |
| :---: | :---: | :---: |
| `0` | `0..3` | **Bank 0** |
| `1` | `4..7` | **Bank 1** |
| $\vdots$ | $\vdots$ | $\vdots$ |
| `31` | `124..127` | **Bank 31** |
| `32` | `128..131` | **Bank 0** (wraps around!) |
| `33` | `132..135` | **Bank 1** |

If a warp of 32 threads accesses 32-bit words with element stride $s \in \mathbb{Z}^+$ (thread $t \in [0, 31]$ accesses word $s \cdot t$), the number of distinct banks hit is $32 / \gcd(s, 32)$, so the **bank conflict degree** $K_{\text{conflict}}$ (serialized transaction count) is:

$$
K_{\text{conflict}}(s) = \gcd(s, 32)
$$

| Access Pattern | Stride $s$ | $\gcd(s, 32)$ | Result |
| :--- | :---: | :---: | :--- |
| Contiguous `float` row (`tile[r][tid]`) | $1$ | $1$ | **Conflict-free** (1 cycle) |
| Stride-2 (`float2` / complex real part `a[2*tid]`) | $2$ | $2$ | **2-way conflict** ($2\times$ slower) |
| Stride-16 | $16$ | $16$ | **16-way conflict** ($16\times$ slower) |
| Column of `float tile[32][32]` (`tile[tid][c]`) | $32$ | $32$ | **32-way conflict** ($32\times$ serialization!) |
| Column of padded `float tile[32][33]` | $33$ | $1$ | **Conflict-free** (1 cycle, $+3.1\%$ SRAM) |
| **Broadcast:** all threads read the *exact same* word $a$ | $0$ | N/A | **Conflict-free** (hardware broadcast in 1 cycle) |

### 3.4 Global Memory Coalescing Efficiency (128B Cache Lines & 32B Sectors)

Off-chip GDDR6/HBM transfers occur in **32-byte sectors** (4 contiguous sectors form one **128-byte L1 cache line**). Suppose a warp requests $N_{\text{req}}$ useful bytes across its 32 threads, and those addresses touch $N_{\text{sec}}$ unique 32-byte sectors. The **memory bus utilization efficiency** $\eta_{\text{coal}} \in (0, 1]$ is:

$$
\eta_{\text{coal}} = \frac{N_{\text{req}}}{32 \cdot N_{\text{sec}}}
$$

- **Aligned coalesced FP32 load** (`base % 128 == 0`, thread $t$ reads `base[t]`): $N_{\text{req}} = 128\text{ B}$, $N_{\text{sec}} = 4 \implies \eta_{\text{coal}} = 128 / 128 = \mathbf{100\%}$.
- **Misaligned coalesced FP32 load** (`base` shifted by +4 bytes): straddles 5 sectors $\implies N_{\text{sec}} = 5 \implies \eta_{\text{coal}} = 128 / 160 = \mathbf{80\%}$.
- **Strided FP32 load** (stride $\ge 8$ floats = 32 B, 1 float per sector): $N_{\text{req}} = 128\text{ B}$, $N_{\text{sec}} = 32 \implies \eta_{\text{coal}} = 128 / 1024 = \mathbf{12.5\%}$ ($87.5\%$ of DRAM bandwidth thrown away!).

### 3.5 Effective Bandwidth Under L2 Cache Residency

Let $h_{\text{L2}} \in [0, 1]$ be the L2 cache hit rate for a data structure (e.g., StoikovKV's shared dictionary $D$), $B_{\text{L2}}$ be L2 cache bandwidth ($\text{Bytes/s}$), and $B_{\text{DRAM}}$ be off-chip GDDR6/HBM bandwidth ($\text{Bytes/s}$). The effective memory bandwidth $B_{\text{eff}}$ is bounded by the harmonic blend:

$$
\frac{1}{B_{\text{eff}}} = \frac{h_{\text{L2}}}{B_{\text{L2}}} + \frac{1 - h_{\text{L2}}}{B_{\text{DRAM}}} \implies B_{\text{eff}} = \frac{B_{\text{DRAM}}}{1 - h_{\text{L2}}\left(1 - \frac{B_{\text{DRAM}}}{B_{\text{L2}}}\right)}
$$

On RTX 4060 ($B_{\text{L2}} \approx 1.5\text{ TB/s}$ vs. $B_{\text{DRAM}} = 256\text{ GB/s}$), raising $h_{\text{L2}}$ from $0.20$ to $0.90$ via `evict_last` / `evict_first` policies boosts $B_{\text{eff}}$ from $\sim 307\text{ GB/s}$ to $\sim 1{,}010\text{ GB/s}$—a **$3.3\times$ effective bandwidth multiplier**.

---

## 4. Computational Mechanics

### 4.1 Streaming Multiprocessors (SMs) and Warp Schedulers

When a thread block (CTA) is assigned to an SM, its warps are distributed round-robin across the **4 sub-partitions**. Each sub-partition contains:
- **1 Warp Scheduler** and **1 Dispatch Unit** issuing 1 instruction per cycle from an eligible warp (zero-overhead switching among up to 12 warps/sub-partition on Ada `sm_89` or 16 on A100/H100).
- **16,384 32-bit registers** (64 KiB/sub-partition; 256 KiB/SM).
- **Execution Pipelines:** FP32 ALUs, INT32 ALUs, Load/Store (LD/ST) units, Special Function Units (SFUs for `exp`, `rsqrt`, `sin`, `cos`), and **1 Tensor Core** per sub-partition (4 Tensor Cores/SM).

### 4.2 CUDA Cores vs. Tensor Cores (FP16 / BF16 / FP8 MMA)

A scalar **CUDA Core** executes one FMA ($d = a \cdot b + c$) per thread per cycle. That requires reading 3 registers and writing 1 register for just 2 FLOPs—making register file bandwidth a bottleneck long before silicon area runs out.

A **Tensor Core** executes a hardware **Matrix Multiply-Accumulate (MMA)** tile instruction $D = A \cdot B + C$ across an entire warp (or 4-warp warpgroup). For a warp-level `mma.sync.aligned.m16n8k16` FP16 instruction:
- Operands read: $16 \times 16 + 16 \times 8 = 384$ FP16 elements ($768\text{ B}$).
- Compute performed: $2 \times 16 \times 8 \times 16 = \mathbf{4{,}096\text{ FLOPs}}$ in a handful of cycles!
- That is **$5.33\text{ FLOP/Byte}$ of register-file traffic**—an order of magnitude more register-bandwidth efficient than scalar CUDA cores.

| Dimension | CUDA Cores (Scalar SIMT) | Tensor Cores (Matrix MMA) |
| :--- | :--- | :--- |
| **Instruction Granularity** | 1 FMA per thread per cycle ($d = a \cdot b + c$) | Matrix tile multiply-accumulate ($D = A \cdot B + C$) across 1–4 warps |
| **Supported Precisions** | FP32, INT32, FP64 | FP16, BF16, TF32, **FP8 (`e4m3`/`e5m2` on `sm_89+`)**, FP4/FP6 (`sm_100`), INT8 |
| **Register Bandwidth Efficiency** | Low: 3 register reads per 2 FLOPs | High: $O(M \cdot N \cdot K)$ FLOPs from $O(M K + K N)$ operand reads |
| **Throughput Ratio (H100)** | $\sim 67\text{ TFLOP/s}$ (FP32) | $989\text{ TFLOP/s}$ (FP16) / $1{,}979\text{ TFLOP/s}$ (FP8) ($\sim 15\text{–}30\times$ higher) |

**Evolution of Tensor Core Programming Models:**
1. **WMMA / `mma.sync` (Volta `sm_70` – Ada `sm_89`):** Warp-synchronous instructions (32 threads cooperate on e.g. $16 \times 8 \times 16$ FP16/BF16 or $16 \times 8 \times 32$ FP8 tiles). Both $A$ and $B$ operands must be loaded into registers first (`ldmatrix` from SMEM $\to$ RF), creating high register pressure.
2. **WGMMA (`wgmma.mma_async`, Hopper `sm_90`):** **Warpgroup-level** (4 warps = 128 threads) asynchronous MMA operating on larger tiles ($64 \times N \times 16$). WGMMA reads operand $B$ (and optionally $A$) **directly from Shared Memory**, bypassing the register file and freeing registers for larger accumulators.
3. **`tcgen05.mma` + TMEM (Blackwell `sm_100`):** 5th-generation Tensor Cores move accumulators out of the general-purpose register file into a dedicated **256 KiB Tensor Memory (TMEM)** per SM, and allow a *single thread* to asynchronously issue 1-CTA or **2-CTA cooperative** MMA instructions up to $256 \times 256$!

### 4.3 SIMT Execution and Warp Divergence

GPUs execute under **SIMT (Single Instruction, Multiple Threads)**. All 32 threads in a warp share one instruction fetch, but each thread has its own registers and (since Volta `sm_70`) its own Program Counter (PC) and call stack (**Independent Thread Scheduling**).

When a conditional branch (`if (cond) { A } else { B }`) evaluates differently across threads in the *same* warp:
1. Hardware disables threads where `cond == false` via an **execution predicate mask** (`active_mask`) and executes `A`.
2. Hardware flips the mask and executes `B`.
3. Both paths execute **serially**, halving throughput until threads reconverge (`__syncwarp()`).

> **Design Rule:** Branching *between* warps (`if (blockIdx.x < limit)` or `if (warp_id == 0)`) causes **zero divergence**. Branching *within* a warp (`if (threadIdx.x % 2 == 0)`) serializes execution. Prefer branchless predication (`tl.where` / ternary select) for short conditionals.

### 4.4 Shared Memory Bank Conflicts: Padding vs. XOR Swizzling

Because `float tile[32][32]` maps every element in column `c` (`tile[0..31][c]`) to the **exact same bank `c`**, reading a column causes a 32-way bank conflict. Two hardware-level remedies eliminate it completely:
1. **+1 Column Padding:** Declare `float tile[32][33]`. Now `tile[r][c]` sits at word `33*r + c`, so its bank is `(r + c) % 32`. Every row *and* every column hits 32 distinct banks ($\gcd(33, 32) = 1$). Cost: $3.1\%$ extra SRAM.
2. **XOR Swizzling:** Map logical `(row, col)` to physical `(row, col ^ row)`. Zero extra SRAM overhead and preserves 16-byte alignment for vectorized `float4` / `ldmatrix` instructions. (Triton's MLIR backend automatically applies XOR swizzling to shared memory tiles!)

### 4.5 Global Memory Coalescing, DRAM Bursts & L2 Eviction Policies (`sm_80+`)

When a warp executes a global load (`LDG.E`), the Load/Store Unit inspects all 32 thread addresses and coalesces them into the minimum set of **32-byte L2 sectors** (grouped into 128-byte L1 cache lines). Off-chip GDDR6/HBM memory controllers service misses in fixed burst lengths (32B–64B per channel).

Starting with Ampere (`sm_80`), NVIDIA added PTX **L2 cache eviction priority hints** (`L2::evict_first`, `L2::evict_normal`, `L2::evict_last`):
- **`evict_first` (Streaming):** Marks cache lines as the *first* candidates for eviction once consumed. Ideal for single-pass streaming tensors (KV cache tokens, sparse indices, coefficients, scales) that won't be reused before L2 turns over.
- **`evict_last` (Persistent / Shared):** Marks cache lines as high-priority residents in L2. Ideal for small, heavily reused tables accessed by every thread block across the grid—such as StoikovKV's **sparse dictionary `D_layer`** and **RoPE `cos`/`sin` tables**.

### 4.6 Architecture Comparison: Ada (`sm_89`) vs. Hopper (`sm_90`) vs. Blackwell (`sm_100`)

| Architectural Feature | Ada Lovelace (`sm_89`) | Hopper (`sm_90`) | Blackwell (`sm_100`) |
| :--- | :--- | :--- | :--- |
| **Async Global $\to$ SMEM Copy** | `cp.async` (per-thread, 16 B max, address computed by CUDA cores) | **TMA (`cp.async.bulk.tensor`)**: dedicated hardware engine transfers entire 1D–5D tiles with 1 single-thread instruction; handles OOB predication & swizzling in hardware | **TMA v2**: supports multicast across 2-CTA clusters and direct feeding into `tcgen05` pipelines |
| **Shared Memory / SM** | 100 KiB (`101,376 B`) | 228 KiB (`232,448 B`) | 228 KiB (`232,448 B`) + **256 KiB TMEM** |
| **Tensor Core Generation** | 4th Gen (WMMA / `mma.sync`, FP8) | 4th Gen (**WGMMA**, 128-thread warpgroup async MMA, SMEM operands) | 5th Gen (**`tcgen05.mma`**, 1-CTA / 2-CTA cooperative MMA, TMEM accumulators, FP4/FP6) |
| **Thread Block Clusters** | No (CTA-only hierarchy) | Yes (Distributed Shared Memory across up to 16 CTAs in a GPC) | Yes (2-CTA cooperative MMA directly pairs two SMs' Tensor Cores) |
| **L2 Cache / SM Ratio** | Very high on RTX 4060 ($1.33\text{ MiB/SM}$) | Moderate ($0.38\text{ MiB/SM}$) | High ($0.86\text{ MiB/SM}$, 128 MiB total) |
| **Optimal Pipeline Depth** | 2 stages (constrained by 100 KiB SMEM) | 3–4 stages (228 KiB SMEM + TMA) | 4+ stages (228 KiB SMEM + TMEM frees RF) |

---

## 5. Minimal Working CUDA C++ / Python Code

### 5.1 Eliminating 32-Way Shared Memory Bank Conflicts (CUDA C++)

```cpp
// Compile: nvcc -O3 -arch=sm_89 bank_conflict_demo.cu -o bank_conflict_demo
#include <cuda_runtime.h>
#include <cstdio>

constexpr int TILE = 32;

// BAD: tile[32][32] -> column reads hit the SAME bank (32-way bank conflict!)
__global__ void transpose_naive_smem(const float* __restrict__ in,
                                     float* __restrict__ out, int N) {
    __shared__ float tile[TILE][TILE];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N) tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();

    int tx = blockIdx.y * TILE + threadIdx.x;
    int ty = blockIdx.x * TILE + threadIdx.y;
    // Thread (tx, ty) reads tile[threadIdx.x][threadIdx.y] -> stride-32 -> 32-way conflict!
    if (tx < N && ty < N) out[ty * N + tx] = tile[threadIdx.x][threadIdx.y];
}

// GOOD: tile[32][33] -> stride is 33, gcd(33, 32) == 1 -> ZERO bank conflicts!
__global__ void transpose_padded_smem(const float* __restrict__ in,
                                      float* __restrict__ out, int N) {
    __shared__ float tile[TILE][TILE + 1];  // +1 padding eliminates column bank conflicts
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N) tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();

    int tx = blockIdx.y * TILE + threadIdx.x;
    int ty = blockIdx.x * TILE + threadIdx.y;
    if (tx < N && ty < N) out[ty * N + tx] = tile[threadIdx.x][threadIdx.y];
}
```

### 5.2 Inspecting Hardware Profiles Across Architectures (Python / StoikovKV)

```python
from stoikov_kv.triton_kernels import simulate_hardware_profile, select_kernel_config

# Introspect simulated RTX 4060 Ada sm_89 and datacenter GPUs
for preset in ("rtx4060_ada", "a100_ampere", "h100_hopper", "b200_blackwell"):
    prof = simulate_hardware_profile(preset)
    cfg = select_kernel_config(prof, op="lexico_reconstruct", n_vecs=4096, head_dim=128)
    print(
        f"{preset:16s} | {prof.arch:6s} | SMs={prof.multiprocessor_count:3d} "
        f"| SMEM={prof.max_shared_mem // 1024:3d} KiB | L2={prof.l2_cache_bytes // (1024**2):3d} MiB "
        f"| TMA={str(prof.has_tma):5s} | TMEM={str(prof.has_tmem_tcgen05):5s} "
        f"| BLOCK_N={cfg['BLOCK_N']:3d} | stages={cfg['num_stages']} "
        f"| evict=({cfg['evict_shared']}/{cfg['evict_stream']})"
    )
```

---

## 6. Performance Consequences

1. **Uncoalesced Global Loads ($8\times\text{–}32\times$ slowdown):** Accessing a row-major `[T, D]` tensor along `T` with consecutive threads causes 32 separate 32-byte sector fetches per warp instead of 4. On RTX 4060 ($256\text{ GB/s}$), effective bandwidth collapses to $\le 32\text{ GB/s}$.
2. **32-Way Shared Memory Bank Conflicts ($5\times\text{–}15\times$ SMEM latency):** Serializing 32 bank requests turns a 25-cycle SMEM read into a $>100$-cycle stall, making shared memory slower than L1 cache hits.
3. **L2 Thrashing During Long-Context Decode ($2\times\text{–}3\times$ bandwidth loss):** Streaming multi-gigabyte KV indices without `evict_first` sweeps through L2 and evicts the small shared dictionary (`D_layer`, typically $256\text{ KiB–}2\text{ MiB}$). Re-fetching dictionary atoms from GDDR6/HBM on every token destroys the bandwidth advantage of sparse compression.
4. **SMEM Over-Allocation Clips Pipeline Depth:** Requesting `num_stages=4` on Ada `sm_89` ($100\text{ KiB}$ max SMEM) when each stage needs $32\text{ KiB}$ fails to launch or forces occupancy to 1 block/SM with severe register spilling.

---

## 7. Connection to StoikovKV (`src/stoikov_kv/triton_kernels.py`)

StoikovKV codifies these exact architectural hardware boundaries in [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py):

- **Hardware Capability Descriptor ([`GPUHardwareProfile`](../../../src/stoikov_kv/triton_kernels.py#L61-L82)):** Captures `multiprocessor_count`, `max_shared_mem`, `l2_cache_bytes`, `warp_size`, `has_tma` (`sm >= 90`), `has_tmem_tcgen05` (`sm in (100, 103)`), and `supports_eviction_hints` (`sm >= 80`).
- **13-Preset Cross-Architecture Registry ([`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208)):** Encodes exact SM counts, shared memory limits, and L2 capacities for `turing_rtx2060` (`sm_75`), `rtx4060_ada` (`sm_89`, 24 SMs, 101,376 B SMEM, 32 MiB L2), `a100_ampere` (`sm_80`), `h100_hopper` (`sm_90`, TMA), `b200_blackwell` (`sm_100`, TMA + TMEM), `rtx5090_blackwell` (`sm_120`), `mi300x_rocm` (`gfx942`, 64-lane wavefronts), `intel_xpu`, `apple_m3_mps`, and 4 CPU SIMD presets.
- **SRAM-Budgeted Tile & Stage Selection ([`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284)):**
  - Enforces an $80\%$ shared memory budget (`sram_budget = int(smem * 0.80)`) so software pipelining never exceeds hardware SMEM limits.
  - Adapts `max_stages` to SMEM capacity: `2` stages for Ada (`<= 110 KB`), `3` stages for Ampere (`<= 190 KB`), and `4` stages for Hopper/Blackwell (`> 190 KB`).
  - Sets `evict_shared = "evict_last"` (dictionary atoms `dict_ptr`, RoPE `cos_ptr`/`sin_ptr`, projection matrix `u_ptr`) and `evict_stream = "evict_first"` (single-pass KV indices, values, scales) on all `sm_80+` GPUs.
  - Verifies 16-byte TMA alignment (`tma_aligned`) and Blackwell TMEM eligibility (`tmem_eligible`).

---

## 8. Concise Revision Summary

- **Throughput vs. Latency:** GPUs hide 400–600 cycle DRAM latency via zero-overhead warp switching across 4 sub-partitions per SM, not via speculative execution.
- **Memory Hierarchy:** Registers ($1$ cycle, 256 KiB/SM) $\to$ SMEM/L1 ($\sim 25$ cycles, 100–228 KiB/SM) $\to$ L2 ($\sim 200$ cycles, 32–128 MiB) $\to$ GDDR6/HBM ($\sim 500$ cycles, 0.256–8.0 TB/s).
- **Coalescing & Banks:** Keep adjacent threads reading adjacent addresses (32-byte sectors / 128-byte cache lines) and avoid shared memory stride multiples of 32 (`gcd(stride, 32) == 1` via `+1` padding or XOR swizzling).
- **Tensor Cores:** Execute matrix MMA tiles ($D = A \cdot B + C$) in FP16/BF16/FP8, achieving $15\text{–}30\times$ higher throughput than scalar FP32 by amortizing register reads over $O(M N K)$ FLOPs.
- **L2 Cache Control (`sm_80+`):** Tag reusable tables (`dict`, RoPE) with `evict_last` and streaming tensors (KV cache) with `evict_first` to prevent L2 thrashing—especially vital on RTX 4060's 32 MiB L2 (`1.33 MiB/SM`).
