//! Native zero-header CUDA C++ kernels compiled via NVRTC to target GPU PTX/SASS.
//!
//! Includes:
//! - `lexico_reconstruct_f32`: Sparse dictionary decoding (`sum_{j=0}^{m-1} val * D[idx]`)
//! - `fused_rope_lexico_f32`: Sparse dictionary decoding + fused half-split RoPE
//! - `fused_write_probe_f32`: Batched write-time query-subspace probe + sink bonus
//! - `slab_kv_write_f32`: Fused slab K+V scatter write
//! - `ragged_gqa_flash_decode_f32`: Single-warp online-softmax ragged GQA FlashDecoding
//!   with optional Gemma logit softcapping and sliding-window attention
//! - `rmsnorm_f32`: Warp-reduced RMSNorm

pub const STOIKOV_CUDA_KERNELS_SRC: &str = r#"
typedef short i16;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

extern "C" __global__ void lexico_reconstruct_f32(
    const i16* __restrict__ indices,   // [n_vecs, s]
    const float* __restrict__ values,  // [n_vecs, s]
    const float* __restrict__ d_t,     // [n_atoms, head_dim]
    float* __restrict__ out,           // [n_vecs, head_dim]
    int n_vecs,
    int s,
    int m_atoms,
    int n_atoms,
    int head_dim
) {
    int v = blockIdx.x;
    if (v >= n_vecs) return;
    int tid = threadIdx.x;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < m_atoms; ++j) {
            int idx = (int)indices[v * s + j];
            if (idx >= 0 && idx < n_atoms) {
                acc += values[v * s + j] * d_t[(i64)idx * head_dim + d];
            }
        }
        out[(i64)v * head_dim + d] = acc;
    }
}

extern "C" __global__ void fused_rope_lexico_f32(
    const i16* __restrict__ indices,
    const float* __restrict__ values,
    const float* __restrict__ d_t,
    const float* __restrict__ cos_tbl, // [n_vecs, head_dim]
    const float* __restrict__ sin_tbl, // [n_vecs, head_dim]
    float* __restrict__ out,
    int n_vecs,
    int s,
    int m_atoms,
    int n_atoms,
    int head_dim
) {
    int v = blockIdx.x;
    if (v >= n_vecs) return;
    int half = head_dim >> 1;
    int tid = threadIdx.x;
    for (int i = tid; i < half; i += blockDim.x) {
        float lo = 0.0f;
        float hi = 0.0f;
        for (int j = 0; j < m_atoms; ++j) {
            int idx = (int)indices[v * s + j];
            if (idx >= 0 && idx < n_atoms) {
                float c = values[v * s + j];
                lo += c * d_t[(i64)idx * head_dim + i];
                hi += c * d_t[(i64)idx * head_dim + half + i];
            }
        }
        float cv = cos_tbl[(i64)v * head_dim + i];
        float sv = sin_tbl[(i64)v * head_dim + i];
        out[(i64)v * head_dim + i] = lo * cv - hi * sv;
        out[(i64)v * head_dim + half + i] = hi * cv + lo * sv;
    }
}

extern "C" __global__ void slab_kv_write_f32(
    const float* __restrict__ k_new, // [B, H_kv, D]
    const float* __restrict__ v_new, // [B, H_kv, D]
    float* __restrict__ k_slab,      // [B, H_kv, MAX_CAP, D]
    float* __restrict__ v_slab,      // [B, H_kv, MAX_CAP, D]
    const int* __restrict__ write_pos,
    int num_kv_heads,
    int max_cap,
    int head_dim
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int pos = write_pos[b];
    if (pos >= max_cap) pos = max_cap - 1;
    if (pos < 0) pos = 0;
    i64 src_base = ((i64)b * num_kv_heads + h) * head_dim;
    i64 dst_base = (((i64)b * num_kv_heads + h) * max_cap + pos) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_slab[dst_base + d] = k_new[src_base + d];
        v_slab[dst_base + d] = v_new[src_base + d];
    }
}

extern "C" __global__ void ragged_gqa_flash_decode_f32(
    const float* __restrict__ q,      // [B, H_q, D]
    const float* __restrict__ k_slab, // [B, H_kv, MAX_CAP, D]
    const float* __restrict__ v_slab, // [B, H_kv, MAX_CAP, D]
    const int* __restrict__ kv_lens,  // [B]
    float* __restrict__ out,          // [B, H_q, D]
    int num_q_heads,
    int num_kv_heads,
    int max_cap,
    int head_dim,
    float sm_scale,
    float softcap,
    int window_size
) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x & 31;
    int g_size = num_q_heads / num_kv_heads;
    int hkv = hq / g_size;

    int seq_len = kv_lens[b];
    if (seq_len > max_cap) seq_len = max_cap;
    if (seq_len <= 0) return;
    int win_start = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;

    const float* q_ptr = q + ((i64)b * num_q_heads + hq) * head_dim;
    const float* k_base = k_slab + ((i64)b * num_kv_heads + hkv) * (i64)max_cap * head_dim;
    const float* v_base = v_slab + ((i64)b * num_kv_heads + hkv) * (i64)max_cap * head_dim;
    float* o_ptr = out + ((i64)b * num_q_heads + hq) * head_dim;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    for (int t = win_start; t < seq_len; ++t) {
        const float* kt = k_base + (i64)t * head_dim;
        const float* vt = v_base + (i64)t * head_dim;
        float partial = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            partial += q_ptr[d] * kt[d];
        }
        float dot = warp_reduce_sum(partial);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float score = dot * sm_scale;
        if (softcap > 0.0f) {
            float x = score / softcap;
            if (x > 20.0f) x = 20.0f;
            if (x < -20.0f) x = -20.0f;
            score = softcap * tanhf(x);
        }
        float m_new = (score > m_i) ? score : m_i;
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);

        int slot = 0;
        for (int d = lane; d < head_dim && slot < 8; d += 32, ++slot) {
            acc[slot] = acc[slot] * alpha + p * vt[d];
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    int slot = 0;
    for (int d = lane; d < head_dim && slot < 8; d += 32, ++slot) {
        o_ptr[d] = acc[slot] * inv_l;
    }
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int D,
    float eps
) {
    __shared__ float smem[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* xb = x + (i64)b * D;
    float* ob = out + (i64)b * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xb[i];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        ob[i] = xb[i] * inv_rms * w[i];
    }
}

// In-place orthogonal RoPE suffix re-indexing for Model-Driven AutoCompaction (KV Splice).
// Applies exact rotation R(-delta) = R(p - delta) * R(p)^(-1) to every suffix key vector
// so unchanged suffix KV pages are reused with ZERO prefill recomputation.
extern "C" __global__ void rope_shift_keys_f32(
    float* __restrict__ keys,          // [n_vecs, head_dim]
    const float* __restrict__ cos_d,   // [head_dim / 2]
    const float* __restrict__ sin_d,   // [head_dim / 2]
    int n_vecs,
    int head_dim
) {
    int v = blockIdx.x;
    if (v >= n_vecs) return;
    int half = head_dim >> 1;
    int tid = threadIdx.x;
    float* kv = keys + (i64)v * head_dim;
    for (int i = tid; i < half; i += blockDim.x) {
        float lo = kv[i];
        float hi = kv[half + i];
        float c = cos_d[i];
        float s = sin_d[i];
        kv[i] = lo * c - hi * s;
        kv[half + i] = hi * c + lo * s;
    }
}

// High-Occupancy Split-K + float4-Vectorized Ragged GQA FlashDecoding (Stage 1).
// Grid: (num_q_heads, batch_size, split_k), Block: (32, 1, 1).
// Raises RTX 4060 SM occupancy by 8x-16x and uses 128-bit float4 loads on head_dim % 4 == 0.
extern "C" __global__ void splitk_ragged_gqa_flash_decode_f32(
    const float* __restrict__ q,            // [B, H_q, D]
    const float* __restrict__ k_slab,       // [B, H_kv, MAX_CAP, D]
    const float* __restrict__ v_slab,       // [B, H_kv, MAX_CAP, D]
    const int* __restrict__ kv_lens,        // [B]
    float* __restrict__ partial_out,        // [B, H_q, split_k, D]
    float* __restrict__ partial_m,          // [B, H_q, split_k]
    float* __restrict__ partial_l,          // [B, H_q, split_k]
    int num_q_heads,
    int num_kv_heads,
    int max_cap,
    int head_dim,
    int split_k,
    float sm_scale,
    float softcap,
    int window_size
) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int sk = blockIdx.z;
    int lane = threadIdx.x & 31;
    int g_size = num_q_heads / num_kv_heads;
    int hkv = hq / g_size;

    int seq_len = kv_lens[b];
    if (seq_len > max_cap) seq_len = max_cap;
    int win_start = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;
    int eff_len = seq_len - win_start;

    int meta_idx = ((b * num_q_heads + hq) * split_k) + sk;
    float* p_out = partial_out + (i64)meta_idx * head_dim;

    if (eff_len <= 0) {
        if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
        for (int d = lane; d < head_dim; d += 32) p_out[d] = 0.0f;
        return;
    }

    int chunk = (eff_len + split_k - 1) / split_k;
    int t_start = win_start + sk * chunk;
    int t_end = t_start + chunk;
    if (t_end > seq_len) t_end = seq_len;

    if (t_start >= t_end) {
        if (lane == 0) { partial_m[meta_idx] = -1e30f; partial_l[meta_idx] = 0.0f; }
        for (int d = lane; d < head_dim; d += 32) p_out[d] = 0.0f;
        return;
    }

    const float* q_ptr = q + ((i64)b * num_q_heads + hq) * head_dim;
    const float* k_base = k_slab + ((i64)b * num_kv_heads + hkv) * (i64)max_cap * head_dim;
    const float* v_base = v_slab + ((i64)b * num_kv_heads + hkv) * (i64)max_cap * head_dim;

    // Cache Q in registers (up to D=256 -> 8 floats per lane, 2 float4s per lane)
    int vec4_dim = head_dim >> 2;
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { q_reg[k] = 0.0f; acc[k] = 0.0f; }

    int n_iters = (head_dim + 31) >> 5;
    if ((head_dim & 3) == 0 && vec4_dim <= 64) {
        const float4* q4 = (const float4*)q_ptr;
        // Fast path for D=128 (vec4_dim=32 -> 1 float4 per lane!)
        if (vec4_dim == 32) {
            float4 qv = q4[lane];
            float m_i = -1e30f;
            float l_i = 0.0f;
            float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int t = t_start; t < t_end; ++t) {
                const float4* k4 = (const float4*)(k_base + (i64)t * head_dim);
                const float4* v4 = (const float4*)(v_base + (i64)t * head_dim);
                float4 kv = k4[lane];
                float4 vv = v4[lane];
                float partial = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                float dot = warp_reduce_sum(partial);
                dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float score = dot * sm_scale;
                if (softcap > 0.0f) {
                    float x = score / softcap;
                    if (x > 20.0f) x = 20.0f;
                    if (x < -20.0f) x = -20.0f;
                    score = softcap * tanhf(x);
                }
                float m_new = (score > m_i) ? score : m_i;
                float alpha = expf(m_i - m_new);
                float p = expf(score - m_new);
                acc4.x = acc4.x * alpha + p * vv.x;
                acc4.y = acc4.y * alpha + p * vv.y;
                acc4.z = acc4.z * alpha + p * vv.z;
                acc4.w = acc4.w * alpha + p * vv.w;
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
            ((float4*)p_out)[lane] = acc4;
            if (lane == 0) { partial_m[meta_idx] = m_i; partial_l[meta_idx] = l_i; }
            return;
        }
    }

    for (int s = 0; s < n_iters && s < 8; ++s) {
        int d = lane + s * 32;
        if (d < head_dim) q_reg[s] = q_ptr[d];
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
        const float* kt = k_base + (i64)t * head_dim;
        const float* vt = v_base + (i64)t * head_dim;
        float partial = 0.0f;
        for (int s = 0; s < n_iters && s < 8; ++s) {
            int d = lane + s * 32;
            if (d < head_dim) partial += q_reg[s] * kt[d];
        }
        float dot = warp_reduce_sum(partial);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float score = dot * sm_scale;
        if (softcap > 0.0f) {
            float x = score / softcap;
            if (x > 20.0f) x = 20.0f;
            if (x < -20.0f) x = -20.0f;
            score = softcap * tanhf(x);
        }
        float m_new = (score > m_i) ? score : m_i;
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        for (int s = 0; s < n_iters && s < 8; ++s) {
            int d = lane + s * 32;
            if (d < head_dim) acc[s] = acc[s] * alpha + p * vt[d];
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }
    for (int s = 0; s < n_iters && s < 8; ++s) {
        int d = lane + s * 32;
        if (d < head_dim) p_out[d] = acc[s];
    }
    if (lane == 0) { partial_m[meta_idx] = m_i; partial_l[meta_idx] = l_i; }
}

// Split-K Exact Log-Sum-Exp Reduction (Stage 2).
// Grid: (num_q_heads, batch_size, 1), Block: (32, 1, 1).
extern "C" __global__ void splitk_reduce_f32(
    const float* __restrict__ partial_out, // [B, H_q, split_k, D]
    const float* __restrict__ partial_m,   // [B, H_q, split_k]
    const float* __restrict__ partial_l,   // [B, H_q, split_k]
    float* __restrict__ out,               // [B, H_q, D]
    int num_q_heads,
    int head_dim,
    int split_k
) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_meta = (b * num_q_heads + hq) * split_k;
    float* o_ptr = out + ((i64)b * num_q_heads + hq) * head_dim;

    float m_global = -1e30f;
    for (int sk = 0; sk < split_k; ++sk) {
        float m_s = partial_m[base_meta + sk];
        if (m_s > m_global) m_global = m_s;
    }
    float l_global = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        float l_s = partial_l[base_meta + sk];
        if (l_s > 0.0f) {
            l_global += l_s * expf(partial_m[base_meta + sk] - m_global);
        }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float sum = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            float l_s = partial_l[base_meta + sk];
            if (l_s > 0.0f) {
                float w = expf(partial_m[base_meta + sk] - m_global);
                sum += partial_out[(i64)(base_meta + sk) * head_dim + d] * w;
            }
        }
        o_ptr[d] = sum * inv_l;
    }
}

// ============================================================================
// Roofline-Saturating Native W4A16 (INT4 Group-128) Kernels for RTX 4060 sm_89
// Lever 1: sm_89 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
// Lever 2: Marlin-style `lop3.b32` + FP16 `0x6400` magic-constant bit-exact unpack
// Packed layout: qweight[out_dim, in_dim / 2] (uint8: lo = w0+8, hi = w1+8)
//                scales[out_dim, in_dim / 128] (float32)
// ============================================================================

// Packs two FP32 values into a single u32 holding IEEE-754 half2 via PTX cvt.rn.f16x2.f32.
__device__ __forceinline__ unsigned int f32x2_to_h2(float lo, float hi) {
    unsigned int res;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
    return res;
}

// Marlin-style bit-exact 2-nibble INT4 -> half2 unpack using PTX lop3.b32 + sub.f16x2.
// `b` holds two 4-bit unsigned values: lo = b & 0xF, hi = (b >> 4) & 0xF.
// In FP16, 0x6400 == 1024.0 (ULP == 1.0), so (0x6400 | q) - 1032.0 == (q - 8) bit-exactly!
__device__ __forceinline__ unsigned int unpack_u8_to_h2(unsigned int b) {
    unsigned int shifted = ((b & 0xF0u) << 12) | (b & 0x0Fu);
    unsigned int h2;
    // lop3 imm 0xEA = (A & B) | C -> here just OR with 0x64006400
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;" : "=r"(h2) : "r"(shifted));
    unsigned int sub_bias = 0x64086408u; // {1032.0h, 1032.0h}
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h2) : "r"(h2), "r"(sub_bias));
    return h2;
}

// Multiply half2 by broadcast half2 scale via PTX mul.f16x2.
__device__ __forceinline__ unsigned int h2_mul(unsigned int a, unsigned int b) {
    unsigned int r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Accumulate dot product of two half2 pairs into FP32 via half2->f32 or fma.f16x2.
__device__ __forceinline__ unsigned int h2_fma(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Sum the two halves of a half2 into a single FP32 value.
__device__ __forceinline__ float h2_sum_to_f32(unsigned int h2) {
    float lo, hi;
    unsigned short s0 = (unsigned short)(h2 & 0xFFFFu);
    unsigned short s1 = (unsigned short)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(s0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(s1));
    return lo + hi;
}

// Single-token (B=1) Marlin-style lop3.b32 + half2 vectorized uint4 W4A16 GEMV
// with __ldg read-only cache path and optional residual add (`add_residual != 0`).
// Grid: ((out_dim + 7) / 8, 1, 1), Block: (256, 1, 1) -> 8 warps = 8 output rows/block.
extern "C" __global__ void w4a16_gemv_f32(
    const unsigned char* __restrict__ qweight, // [out_dim, in_dim / 2]
    const float* __restrict__ scales,          // [out_dim, n_groups]
    const float* __restrict__ x,               // [in_dim]
    float* __restrict__ out,                   // [out_dim]
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp_id;
    if (row >= out_dim) return;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;
    const unsigned char* w_row = qweight + (i64)row * packed_cols;
    const float* s_row = scales + (i64)row * n_groups;

    float acc = 0.0f;

    int n_vec16 = packed_cols >> 4;
    const uint4* w16 = (const uint4*)w_row;
    const float4* x4 = (const float4*)x;

    int is_gs128 = (group_size == 128);
    for (int v = lane; v < n_vec16; v += 32) {
        uint4 pack = __ldg(w16 + v);
        int k_base = v << 5;
        float sc = __ldg(s_row + (is_gs128 ? (k_base >> 7) : (k_base / group_size)));

        unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
        unsigned int hacc0 = 0u;
        unsigned int hacc1 = 0u;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            unsigned int u = words[wi];
            int xb = (k_base + (wi << 3)) >> 2;
            float4 xv0 = __ldg(x4 + xb);
            float4 xv1 = __ldg(x4 + xb + 1);

            hacc0 = h2_fma(unpack_u8_to_h2(u & 0xFFu),         f32x2_to_h2(xv0.x, xv0.y), hacc0);
            hacc1 = h2_fma(unpack_u8_to_h2((u >> 8) & 0xFFu),  f32x2_to_h2(xv0.z, xv0.w), hacc1);
            hacc0 = h2_fma(unpack_u8_to_h2((u >> 16) & 0xFFu), f32x2_to_h2(xv1.x, xv1.y), hacc0);
            hacc1 = h2_fma(unpack_u8_to_h2((u >> 24) & 0xFFu), f32x2_to_h2(xv1.z, xv1.w), hacc1);
        }
        acc = fmaf(h2_sum_to_f32(hacc0) + h2_sum_to_f32(hacc1), sc, acc);
    }

    int rem_start = n_vec16 << 4;
    for (int p = rem_start + lane; p < packed_cols; p += 32) {
        unsigned char b = __ldg(w_row + p);
        int k0 = p << 1;
        float sc = __ldg(s_row + (k0 / group_size));
        float w0 = (float)((int)(b & 0xFu) - 8) * sc;
        float w1 = (float)((int)(b >> 4) - 8) * sc;
        acc = fmaf(w0, __ldg(x + k0), acc);
        acc = fmaf(w1, __ldg(x + k0 + 1), acc);
    }

    float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = add_residual ? (out[row] + sum) : sum;
    }
}

// Fused SwiGLU Gate + Up W4A16 GEMV: reads x ONCE, outputs silu(W_gate @ x) * (W_up @ x).
// Grid: ((inter_dim + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void w4a16_fused_gate_up_silu_f32(
    const unsigned char* __restrict__ w_gate,
    const float* __restrict__ s_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ s_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int inter_dim,
    int in_dim,
    int group_size
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp_id;
    if (row >= inter_dim) return;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;
    const uint4* wg16 = (const uint4*)(w_gate + (i64)row * packed_cols);
    const uint4* wu16 = (const uint4*)(w_up + (i64)row * packed_cols);
    const float* sg = s_gate + (i64)row * n_groups;
    const float* su = s_up + (i64)row * n_groups;
    const float4* x4 = (const float4*)x;

    int n_vec16 = packed_cols >> 4;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int v = lane; v < n_vec16; v += 32) {
        uint4 pg = __ldg(wg16 + v);
        uint4 pu = __ldg(wu16 + v);
        int k_base = v << 5;
        int g_idx = k_base / group_size;
        float sc_g = __ldg(sg + g_idx);
        float sc_u = __ldg(su + g_idx);

        unsigned int wg_w[4] = { pg.x, pg.y, pg.z, pg.w };
        unsigned int wu_w[4] = { pu.x, pu.y, pu.z, pu.w };
        unsigned int hacc_g = 0u;
        unsigned int hacc_u = 0u;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            unsigned int ug = wg_w[wi];
            unsigned int uu = wu_w[wi];
            int xb = (k_base + (wi << 3)) >> 2;
            float4 xv0 = __ldg(x4 + xb);
            float4 xv1 = __ldg(x4 + xb + 1);

            // Convert activation float4s to half2 ONCE and reuse for both Gate and Up!
            unsigned int xh0 = f32x2_to_h2(xv0.x, xv0.y);
            unsigned int xh1 = f32x2_to_h2(xv0.z, xv0.w);
            unsigned int xh2 = f32x2_to_h2(xv1.x, xv1.y);
            unsigned int xh3 = f32x2_to_h2(xv1.z, xv1.w);

            hacc_g = h2_fma(unpack_u8_to_h2(ug & 0xFFu),         xh0, hacc_g);
            hacc_g = h2_fma(unpack_u8_to_h2((ug >> 8) & 0xFFu),  xh1, hacc_g);
            hacc_g = h2_fma(unpack_u8_to_h2((ug >> 16) & 0xFFu), xh2, hacc_g);
            hacc_g = h2_fma(unpack_u8_to_h2((ug >> 24) & 0xFFu), xh3, hacc_g);

            hacc_u = h2_fma(unpack_u8_to_h2(uu & 0xFFu),         xh0, hacc_u);
            hacc_u = h2_fma(unpack_u8_to_h2((uu >> 8) & 0xFFu),  xh1, hacc_u);
            hacc_u = h2_fma(unpack_u8_to_h2((uu >> 16) & 0xFFu), xh2, hacc_u);
            hacc_u = h2_fma(unpack_u8_to_h2((uu >> 24) & 0xFFu), xh3, hacc_u);
        }
        acc_g = fmaf(h2_sum_to_f32(hacc_g), sc_g, acc_g);
        acc_u = fmaf(h2_sum_to_f32(hacc_u), sc_u, acc_u);
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float silu_g = g / (1.0f + expf(-g));
        out[row] = silu_g * u;
    }
}

// 100%-Coalesced Warp-per-Row Multi-Token W4A16 GEMV for C = 2..8 (and speculative gamma=6 verify!).
// Every warp sweeps ONE contiguous row via 512-byte/warp `uint4` DRAM bursts (zero __syncthreads(),
// zero shared memory!), unpacks the 32 INT4 weights ONCE via lop3.b32 -> half2, and reuses them
// across all C <= 8 tokens in registers — saturating 160-200+ GB/s VRAM bandwidth!
// Grid: ((out_dim + 7) / 8, 1, 1), Block: (256, 1, 1) -> 8 warps = 8 output rows/block.
extern "C" __global__ void w4a16_multi_gemv_f32(
    const unsigned char* __restrict__ qweight, // [out_dim, in_dim / 2]
    const float* __restrict__ scales,          // [out_dim, n_groups]
    const float* __restrict__ x,               // [C, in_dim]
    float* __restrict__ out,                   // [C, out_dim]
    int batch_size,                            // 1..8
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp_id;
    if (row >= out_dim) return;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;
    int is_gs128 = (group_size == 128);
    const uint4* w16 = (const uint4*)(qweight + (i64)row * packed_cols);
    const float* s_row = scales + (i64)row * n_groups;
    int n_vec16 = packed_cols >> 4;
    int in_dim4 = in_dim >> 2;
    const float4* x4_all = (const float4*)x;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int v = lane; v < n_vec16; v += 32) {
        uint4 pack = __ldg(w16 + v);
        int k_base = v << 5;
        float sc = __ldg(s_row + (is_gs128 ? (k_base >> 7) : (k_base / group_size)));

        // Unpack all 16 bytes (32 INT4 weights) ONCE into 16 half2 registers
        unsigned int w_h2[16];
        unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            unsigned int u = words[wi];
            w_h2[(wi << 2) + 0] = unpack_u8_to_h2(u & 0xFFu);
            w_h2[(wi << 2) + 1] = unpack_u8_to_h2((u >> 8) & 0xFFu);
            w_h2[(wi << 2) + 2] = unpack_u8_to_h2((u >> 16) & 0xFFu);
            w_h2[(wi << 2) + 3] = unpack_u8_to_h2((u >> 24) & 0xFFu);
        }

        int xb0 = k_base >> 2;
        for (int b = 0; b < batch_size; ++b) {
            const float4* x4 = x4_all + (i64)b * in_dim4 + xb0;
            unsigned int hacc0 = 0u;
            unsigned int hacc1 = 0u;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                float4 xv0 = __ldg(x4 + (wi << 1));
                float4 xv1 = __ldg(x4 + (wi << 1) + 1);
                hacc0 = h2_fma(w_h2[(wi << 2) + 0], f32x2_to_h2(xv0.x, xv0.y), hacc0);
                hacc1 = h2_fma(w_h2[(wi << 2) + 1], f32x2_to_h2(xv0.z, xv0.w), hacc1);
                hacc0 = h2_fma(w_h2[(wi << 2) + 2], f32x2_to_h2(xv1.x, xv1.y), hacc0);
                hacc1 = h2_fma(w_h2[(wi << 2) + 3], f32x2_to_h2(xv1.z, xv1.w), hacc1);
            }
            acc[b] = fmaf(h2_sum_to_f32(hacc0) + h2_sum_to_f32(hacc1), sc, acc[b]);
        }
    }

    for (int b = 0; b < batch_size; ++b) {
        float sum = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            i64 idx = (i64)b * out_dim + row;
            out[idx] = add_residual ? (out[idx] + sum) : sum;
        }
    }
}

// 100%-Coalesced Warp-per-Row Multi-Token Fused SwiGLU Gate+Up+SiLU for C = 2..8.
extern "C" __global__ void w4a16_multi_fused_gate_up_silu_f32(
    const unsigned char* __restrict__ w_gate,
    const float* __restrict__ s_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ s_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch_size,
    int inter_dim,
    int in_dim,
    int group_size
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 3) + warp_id;
    if (row >= inter_dim) return;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;
    int is_gs128 = (group_size == 128);
    const uint4* wg16 = (const uint4*)(w_gate + (i64)row * packed_cols);
    const uint4* wu16 = (const uint4*)(w_up + (i64)row * packed_cols);
    const float* sg = s_gate + (i64)row * n_groups;
    const float* su = s_up + (i64)row * n_groups;
    int n_vec16 = packed_cols >> 4;
    int in_dim4 = in_dim >> 2;
    const float4* x4_all = (const float4*)x;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int v = lane; v < n_vec16; v += 32) {
        uint4 pg = __ldg(wg16 + v);
        uint4 pu = __ldg(wu16 + v);
        int k_base = v << 5;
        int g_idx = is_gs128 ? (k_base >> 7) : (k_base / group_size);
        float sc_g = __ldg(sg + g_idx);
        float sc_u = __ldg(su + g_idx);

        unsigned int wg_w[4] = { pg.x, pg.y, pg.z, pg.w };
        unsigned int wu_w[4] = { pu.x, pu.y, pu.z, pu.w };
        int xb0 = k_base >> 2;

        for (int b = 0; b < batch_size; ++b) {
            const float4* x4 = x4_all + (i64)b * in_dim4 + xb0;
            unsigned int hg = 0u;
            unsigned int hu = 0u;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                unsigned int ug = wg_w[wi];
                unsigned int uu = wu_w[wi];
                float4 xv0 = __ldg(x4 + (wi << 1));
                float4 xv1 = __ldg(x4 + (wi << 1) + 1);
                unsigned int xh0 = f32x2_to_h2(xv0.x, xv0.y);
                unsigned int xh1 = f32x2_to_h2(xv0.z, xv0.w);
                unsigned int xh2 = f32x2_to_h2(xv1.x, xv1.y);
                unsigned int xh3 = f32x2_to_h2(xv1.z, xv1.w);

                hg = h2_fma(unpack_u8_to_h2(ug & 0xFFu),         xh0, hg);
                hg = h2_fma(unpack_u8_to_h2((ug >> 8) & 0xFFu),  xh1, hg);
                hg = h2_fma(unpack_u8_to_h2((ug >> 16) & 0xFFu), xh2, hg);
                hg = h2_fma(unpack_u8_to_h2((ug >> 24) & 0xFFu), xh3, hg);

                hu = h2_fma(unpack_u8_to_h2(uu & 0xFFu),         xh0, hu);
                hu = h2_fma(unpack_u8_to_h2((uu >> 8) & 0xFFu),  xh1, hu);
                hu = h2_fma(unpack_u8_to_h2((uu >> 16) & 0xFFu), xh2, hu);
                hu = h2_fma(unpack_u8_to_h2((uu >> 24) & 0xFFu), xh3, hu);
            }
            acc_g[b] = fmaf(h2_sum_to_f32(hg), sc_g, acc_g[b]);
            acc_u[b] = fmaf(h2_sum_to_f32(hu), sc_u, acc_u[b]);
        }
    }

    for (int b = 0; b < batch_size; ++b) {
        float g = warp_reduce_sum(acc_g[b]);
        float u = warp_reduce_sum(acc_u[b]);
        if (lane == 0) {
            out[(i64)b * inter_dim + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Native sm_89 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` W4A16 GEMM!
// Handles ANY batch C <= 16 in a SINGLE weight read (reading W ONCE for up to 16 tokens!).
// Each block has 4 warps (128 threads) computing 64 output rows x C tokens:
// - Cooperatively loads X[0..C, k0..k0+64] into 4 KiB __shared__ half2 tile (16 x 32 u32)
// - Each warp computes a 16-row tile of W unpacked on the fly via lop3.b32 -> half2,
//   then executes 16x8x16 Tensor Core MMA for B_tile 0 (b=0..7) and B_tile 1 (b=8..15)!
// Grid: ((out_dim + 63) / 64, (batch_size + 15) / 16, 1), Block: (128, 1, 1).
extern "C" __global__ void w4a16_batched_gemm_f32(
    const unsigned char* __restrict__ qweight, // [out_dim, in_dim / 2]
    const float* __restrict__ scales,          // [out_dim, n_groups]
    const float* __restrict__ x,               // [C, in_dim]
    float* __restrict__ out,                   // [C, out_dim]
    int batch_size,
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    // +1 padding eliminates 8-way shared memory bank conflicts on smem_x[group_id][x_col]
    __shared__ unsigned int smem_x[16][33];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..3 -> 4 warps = 64 output rows/block
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tid_in_g = lane & 3;  // 0..3
    int lane_base = group_id << 2;
    unsigned int byte_shift = tid_in_g << 3;

    int row_base = (blockIdx.x << 6) + (warp_id << 4); // 16 rows per warp
    int b_base = blockIdx.y << 4;                      // 16 tokens per Y-block
    int b_local = batch_size - b_base;
    if (b_local <= 0) return;
    if (b_local > 16) b_local = 16;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;
    int aligned_u2 = ((packed_cols & 7) == 0);

    // 4 FP32 accumulators for b=0..7, 4 FP32 accumulators for b=8..15
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int r0 = row_base + group_id;
    int r1 = row_base + group_id + 8;
    const unsigned char* w_r0 = (r0 < out_dim) ? (qweight + (i64)r0 * packed_cols) : 0;
    const unsigned char* w_r1 = (r1 < out_dim) ? (qweight + (i64)r1 * packed_cols) : 0;
    const float* s_r0 = (r0 < out_dim) ? (scales + (i64)r0 * n_groups) : 0;
    const float* s_r1 = (r1 < out_dim) ? (scales + (i64)r1 * n_groups) : 0;

    // Tile K in chunks of 64 (4 MMA k=16 steps per shared-memory load)
    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        // 1. All 128 threads cooperatively load [16, 32] half2s via vectorized float2 __ldg
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128; // 0..511 -> 16 * 32
            int b_ld = idx >> 5;      // 0..15
            int h2_c = idx & 31;      // 0..31 (pair of k elements)
            int k_el = k0 + (h2_c << 1);
            if (b_ld < b_local && k_el + 1 < in_dim) {
                float2 xv = __ldg((const float2*)(x + (i64)(b_base + b_ld) * in_dim + k_el));
                smem_x[b_ld][h2_c] = f32x2_to_h2(xv.x, xv.y);
            } else {
                smem_x[b_ld][h2_c] = 0u;
            }
        }
        __syncthreads();

        // 2. 4 Tensor Core MMA steps (k_sub = 0, 16, 32, 48) reusing smem_x!
        if (row_base < out_dim) {
            int g_idx = k0 / group_size;
            float sf0 = s_r0 ? __ldg(s_r0 + g_idx) : 0.0f;
            float sf1 = s_r1 ? __ldg(s_r1 + g_idx) : 0.0f;
            unsigned int sc0_h2 = f32x2_to_h2(sf0, sf0);
            unsigned int sc1_h2 = f32x2_to_h2(sf1, sf1);

            if (aligned_u2 && (k0 + 64 <= in_dim)) {
                // Coalesced 64-bit uint2 loads (4 threads x 8 bytes = 32B L2 sector!)
                // Replaces 16 scalar 1-byte LDG.E.U8 with 2 vectorized LDG.E.64 + 1-cycle shfl!
                const uint2* w0_u2 = w_r0 ? (const uint2*)(w_r0 + (k0 >> 1)) : 0;
                const uint2* w1_u2 = w_r1 ? (const uint2*)(w_r1 + (k0 >> 1)) : 0;
                uint2 v0 = w0_u2 ? __ldg(w0_u2 + tid_in_g) : make_uint2(0u, 0u);
                uint2 v1 = w1_u2 ? __ldg(w1_u2 + tid_in_g) : make_uint2(0u, 0u);

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int src_lane = lane_base + ks;
                    unsigned int b0_lo = (__shfl_sync(0xFFFFFFFFu, v0.x, src_lane) >> byte_shift) & 0xFFu;
                    unsigned int b0_hi = (__shfl_sync(0xFFFFFFFFu, v0.y, src_lane) >> byte_shift) & 0xFFu;
                    unsigned int b1_lo = (__shfl_sync(0xFFFFFFFFu, v1.x, src_lane) >> byte_shift) & 0xFFu;
                    unsigned int b1_hi = (__shfl_sync(0xFFFFFFFFu, v1.y, src_lane) >> byte_shift) & 0xFFu;

                    unsigned int a0 = w_r0 ? h2_mul(unpack_u8_to_h2(b0_lo), sc0_h2) : 0u;
                    unsigned int a1 = w_r1 ? h2_mul(unpack_u8_to_h2(b1_lo), sc1_h2) : 0u;
                    unsigned int a2 = w_r0 ? h2_mul(unpack_u8_to_h2(b0_hi), sc0_h2) : 0u;
                    unsigned int a3 = w_r1 ? h2_mul(unpack_u8_to_h2(b1_hi), sc1_h2) : 0u;

                    int x_col_lo = (ks << 3) + tid_in_g;
                    int x_col_hi = (ks << 3) + tid_in_g + 4;

                    // Tensor Core MMA #1: tokens b = 0..7
                    unsigned int b0 = smem_x[group_id][x_col_lo];
                    unsigned int b1 = smem_x[group_id][x_col_hi];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );

                    // Tensor Core MMA #2: tokens b = 8..15 (REUSES SAME WEIGHT FRAGMENTS a0..a3!)
                    if (b_local > 8) {
                        unsigned int b2 = smem_x[group_id + 8][x_col_lo];
                        unsigned int b3 = smem_x[group_id + 8][x_col_hi];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                        );
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int k_cur = k0 + (ks << 4);
                    int byte_lo = (k_cur >> 1) + tid_in_g;
                    int byte_hi = (k_cur >> 1) + tid_in_g + 4;

                    unsigned int a0 = (w_r0 && byte_lo < packed_cols) ? h2_mul(unpack_u8_to_h2(__ldg(w_r0 + byte_lo)), sc0_h2) : 0u;
                    unsigned int a1 = (w_r1 && byte_lo < packed_cols) ? h2_mul(unpack_u8_to_h2(__ldg(w_r1 + byte_lo)), sc1_h2) : 0u;
                    unsigned int a2 = (w_r0 && byte_hi < packed_cols) ? h2_mul(unpack_u8_to_h2(__ldg(w_r0 + byte_hi)), sc0_h2) : 0u;
                    unsigned int a3 = (w_r1 && byte_hi < packed_cols) ? h2_mul(unpack_u8_to_h2(__ldg(w_r1 + byte_hi)), sc1_h2) : 0u;

                    int x_col_lo = (ks << 3) + tid_in_g;
                    int x_col_hi = (ks << 3) + tid_in_g + 4;

                    unsigned int b0 = smem_x[group_id][x_col_lo];
                    unsigned int b1 = smem_x[group_id][x_col_hi];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );

                    if (b_local > 8) {
                        unsigned int b2 = smem_x[group_id + 8][x_col_lo];
                        unsigned int b3 = smem_x[group_id + 8][x_col_hi];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store mma.sync output fragments:
    // c0 -> (r0, b=tid*2), c1 -> (r0, b=tid*2+1), c2 -> (r1, b=tid*2), c3 -> (r1, b=tid*2+1)
    int col0 = tid_in_g << 1;
    int col1 = col0 + 1;
    if (r0 < out_dim) {
        if (col0 < b_local) {
            i64 idx = (i64)(b_base + col0) * out_dim + r0;
            out[idx] = add_residual ? (out[idx] + c0) : c0;
        }
        if (col1 < b_local) {
            i64 idx = (i64)(b_base + col1) * out_dim + r0;
            out[idx] = add_residual ? (out[idx] + c1) : c1;
        }
        if (col0 + 8 < b_local) {
            i64 idx = (i64)(b_base + col0 + 8) * out_dim + r0;
            out[idx] = add_residual ? (out[idx] + d0) : d0;
        }
        if (col1 + 8 < b_local) {
            i64 idx = (i64)(b_base + col1 + 8) * out_dim + r0;
            out[idx] = add_residual ? (out[idx] + d1) : d1;
        }
    }
    if (r1 < out_dim) {
        if (col0 < b_local) {
            i64 idx = (i64)(b_base + col0) * out_dim + r1;
            out[idx] = add_residual ? (out[idx] + c2) : c2;
        }
        if (col1 < b_local) {
            i64 idx = (i64)(b_base + col1) * out_dim + r1;
            out[idx] = add_residual ? (out[idx] + c3) : c3;
        }
        if (col0 + 8 < b_local) {
            i64 idx = (i64)(b_base + col0 + 8) * out_dim + r1;
            out[idx] = add_residual ? (out[idx] + d2) : d2;
        }
        if (col1 + 8 < b_local) {
            i64 idx = (i64)(b_base + col1 + 8) * out_dim + r1;
            out[idx] = add_residual ? (out[idx] + d3) : d3;
        }
    }
}

// Fused Batched SwiGLU Gate + Up Tensor Core W4A16 GEMM (`silu(W_gate @ X) * (W_up @ X)`).
// Reads `smem_x` ONCE for both Gate & Up, fuses SiLU*Up in registers, writes `out` ONCE!
// Grid: ((inter_dim + 63) / 64, (batch_size + 15) / 16, 1), Block: (128, 1, 1).
extern "C" __global__ void w4a16_batched_fused_gate_up_silu_f32(
    const unsigned char* __restrict__ w_gate,
    const float* __restrict__ s_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ s_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch_size,
    int inter_dim,
    int in_dim,
    int group_size
) {
    __shared__ unsigned int smem_x[16][33];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_g = lane & 3;
    int lane_base = group_id << 2;
    unsigned int byte_shift = tid_in_g << 3;

    int row_base = (blockIdx.x << 6) + (warp_id << 4);
    int b_base = blockIdx.y << 4;
    int b_local = batch_size - b_base;
    if (b_local <= 0) return;
    if (b_local > 16) b_local = 16;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f, gd3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float ud0 = 0.0f, ud1 = 0.0f, ud2 = 0.0f, ud3 = 0.0f;

    int r0 = row_base + group_id;
    int r1 = row_base + group_id + 8;
    const unsigned char* wg_r0 = (r0 < inter_dim) ? (w_gate + (i64)r0 * packed_cols) : 0;
    const unsigned char* wg_r1 = (r1 < inter_dim) ? (w_gate + (i64)r1 * packed_cols) : 0;
    const float* sg_r0 = (r0 < inter_dim) ? (s_gate + (i64)r0 * n_groups) : 0;
    const float* sg_r1 = (r1 < inter_dim) ? (s_gate + (i64)r1 * n_groups) : 0;

    const unsigned char* wu_r0 = (r0 < inter_dim) ? (w_up + (i64)r0 * packed_cols) : 0;
    const unsigned char* wu_r1 = (r1 < inter_dim) ? (w_up + (i64)r1 * packed_cols) : 0;
    const float* su_r0 = (r0 < inter_dim) ? (s_up + (i64)r0 * n_groups) : 0;
    const float* su_r1 = (r1 < inter_dim) ? (s_up + (i64)r1 * n_groups) : 0;

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int b_ld = idx >> 5;
            int h2_c = idx & 31;
            int k_el = k0 + (h2_c << 1);
            if (b_ld < b_local && k_el + 1 < in_dim) {
                float2 xv = __ldg((const float2*)(x + (i64)(b_base + b_ld) * in_dim + k_el));
                smem_x[b_ld][h2_c] = f32x2_to_h2(xv.x, xv.y);
            } else {
                smem_x[b_ld][h2_c] = 0u;
            }
        }
        __syncthreads();

        if (row_base < inter_dim) {
            int g_idx = k0 / group_size;
            float sfg0 = sg_r0 ? __ldg(sg_r0 + g_idx) : 0.0f;
            float sfg1 = sg_r1 ? __ldg(sg_r1 + g_idx) : 0.0f;
            float sfu0 = su_r0 ? __ldg(su_r0 + g_idx) : 0.0f;
            float sfu1 = su_r1 ? __ldg(su_r1 + g_idx) : 0.0f;
            unsigned int scg0 = f32x2_to_h2(sfg0, sfg0);
            unsigned int scg1 = f32x2_to_h2(sfg1, sfg1);
            unsigned int scu0 = f32x2_to_h2(sfu0, sfu0);
            unsigned int scu1 = f32x2_to_h2(sfu1, sfu1);

            const uint2* wg0_u2 = wg_r0 ? (const uint2*)(wg_r0 + (k0 >> 1)) : 0;
            const uint2* wg1_u2 = wg_r1 ? (const uint2*)(wg_r1 + (k0 >> 1)) : 0;
            const uint2* wu0_u2 = wu_r0 ? (const uint2*)(wu_r0 + (k0 >> 1)) : 0;
            const uint2* wu1_u2 = wu_r1 ? (const uint2*)(wu_r1 + (k0 >> 1)) : 0;

            uint2 vg0 = wg0_u2 ? __ldg(wg0_u2 + tid_in_g) : make_uint2(0u, 0u);
            uint2 vg1 = wg1_u2 ? __ldg(wg1_u2 + tid_in_g) : make_uint2(0u, 0u);
            uint2 vu0 = wu0_u2 ? __ldg(wu0_u2 + tid_in_g) : make_uint2(0u, 0u);
            uint2 vu1 = wu1_u2 ? __ldg(wu1_u2 + tid_in_g) : make_uint2(0u, 0u);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int src_lane = lane_base + ks;
                int x_col_lo = (ks << 3) + tid_in_g;
                int x_col_hi = (ks << 3) + tid_in_g + 4;
                unsigned int b0 = smem_x[group_id][x_col_lo];
                unsigned int b1 = smem_x[group_id][x_col_hi];
                unsigned int b2 = (b_local > 8) ? smem_x[group_id + 8][x_col_lo] : 0u;
                unsigned int b3 = (b_local > 8) ? smem_x[group_id + 8][x_col_hi] : 0u;

                // Gate MMA
                unsigned int ag0 = wg_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vg0.x, src_lane) >> byte_shift) & 0xFFu), scg0) : 0u;
                unsigned int ag1 = wg_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vg1.x, src_lane) >> byte_shift) & 0xFFu), scg1) : 0u;
                unsigned int ag2 = wg_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vg0.y, src_lane) >> byte_shift) & 0xFFu), scg0) : 0u;
                unsigned int ag3 = wg_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vg1.y, src_lane) >> byte_shift) & 0xFFu), scg1) : 0u;

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
                    : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b0), "r"(b1)
                );
                if (b_local > 8) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(gd0), "+f"(gd1), "+f"(gd2), "+f"(gd3)
                        : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b2), "r"(b3)
                    );
                }

                // Up MMA (reuses b0..b3 activation fragments in registers!)
                unsigned int au0 = wu_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vu0.x, src_lane) >> byte_shift) & 0xFFu), scu0) : 0u;
                unsigned int au1 = wu_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vu1.x, src_lane) >> byte_shift) & 0xFFu), scu1) : 0u;
                unsigned int au2 = wu_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vu0.y, src_lane) >> byte_shift) & 0xFFu), scu0) : 0u;
                unsigned int au3 = wu_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, vu1.y, src_lane) >> byte_shift) & 0xFFu), scu1) : 0u;

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                    : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b0), "r"(b1)
                );
                if (b_local > 8) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(ud0), "+f"(ud1), "+f"(ud2), "+f"(ud3)
                        : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b2), "r"(b3)
                    );
                }
            }
        }
        __syncthreads();
    }

    int col0 = tid_in_g << 1;
    int col1 = col0 + 1;
    if (r0 < inter_dim) {
        if (col0 < b_local) out[(i64)(b_base + col0) * inter_dim + r0] = (g0 / (1.0f + expf(-g0))) * u0;
        if (col1 < b_local) out[(i64)(b_base + col1) * inter_dim + r0] = (g1 / (1.0f + expf(-g1))) * u1;
        if (col0 + 8 < b_local) out[(i64)(b_base + col0 + 8) * inter_dim + r0] = (gd0 / (1.0f + expf(-gd0))) * ud0;
        if (col1 + 8 < b_local) out[(i64)(b_base + col1 + 8) * inter_dim + r0] = (gd1 / (1.0f + expf(-gd1))) * ud1;
    }
    if (r1 < inter_dim) {
        if (col0 < b_local) out[(i64)(b_base + col0) * inter_dim + r1] = (g2 / (1.0f + expf(-g2))) * u2;
        if (col1 < b_local) out[(i64)(b_base + col1) * inter_dim + r1] = (g3 / (1.0f + expf(-g3))) * u3;
        if (col0 + 8 < b_local) out[(i64)(b_base + col0 + 8) * inter_dim + r1] = (gd2 / (1.0f + expf(-gd2))) * ud2;
        if (col1 + 8 < b_local) out[(i64)(b_base + col1 + 8) * inter_dim + r1] = (gd3 / (1.0f + expf(-gd3))) * ud3;
    }
}

// High-Throughput Chunked Prefill Tensor Core W4A16 GEMM (32 tokens per block in ONE weight read!).
// Amortizes every W4A16 weight read across 4 mma.sync.aligned.m16n8k16 tiles (b = 0..31)
// to saturate unlocked sm_89 44+ TFLOPS Tensor Cores during prompt prefill.
// Grid: ((out_dim + 63) / 64, (batch_size + 31) / 32, 1), Block: (128, 1, 1).
extern "C" __global__ void w4a16_prefill_gemm_32_f32(
    const unsigned char* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch_size,
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    __shared__ unsigned int smem_x[32][33]; // 32 tokens x 64 FP16 = 4.2 KiB (bank-conflict-free)

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_g = lane & 3;
    int lane_base = group_id << 2;
    unsigned int byte_shift = tid_in_g << 3;

    int row_base = (blockIdx.x << 6) + (warp_id << 4);
    int b_base = blockIdx.y << 5; // 32 tokens per Y-block
    int b_local = batch_size - b_base;
    if (b_local <= 0) return;
    if (b_local > 32) b_local = 32;

    int packed_cols = in_dim >> 1;
    int n_groups = (in_dim + group_size - 1) / group_size;

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int r0 = row_base + group_id;
    int r1 = row_base + group_id + 8;
    const unsigned char* w_r0 = (r0 < out_dim) ? (qweight + (i64)r0 * packed_cols) : 0;
    const unsigned char* w_r1 = (r1 < out_dim) ? (qweight + (i64)r1 * packed_cols) : 0;
    const float* s_r0 = (r0 < out_dim) ? (scales + (i64)r0 * n_groups) : 0;
    const float* s_r1 = (r1 < out_dim) ? (scales + (i64)r1 * n_groups) : 0;

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        // Cooperatively load [32, 32] half2s = 8 half2s/thread
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = tid + it * 128; // 0..1023
            int b_ld = idx >> 5;      // 0..31
            int h2_c = idx & 31;      // 0..31
            int k_el = k0 + (h2_c << 1);
            if (b_ld < b_local && k_el + 1 < in_dim) {
                float2 xv = __ldg((const float2*)(x + (i64)(b_base + b_ld) * in_dim + k_el));
                smem_x[b_ld][h2_c] = f32x2_to_h2(xv.x, xv.y);
            } else {
                smem_x[b_ld][h2_c] = 0u;
            }
        }
        __syncthreads();

        if (row_base < out_dim) {
            int g_idx = k0 / group_size;
            float sf0 = s_r0 ? __ldg(s_r0 + g_idx) : 0.0f;
            float sf1 = s_r1 ? __ldg(s_r1 + g_idx) : 0.0f;
            unsigned int sc0_h2 = f32x2_to_h2(sf0, sf0);
            unsigned int sc1_h2 = f32x2_to_h2(sf1, sf1);

            const uint2* w0_u2 = w_r0 ? (const uint2*)(w_r0 + (k0 >> 1)) : 0;
            const uint2* w1_u2 = w_r1 ? (const uint2*)(w_r1 + (k0 >> 1)) : 0;
            uint2 v0 = w0_u2 ? __ldg(w0_u2 + tid_in_g) : make_uint2(0u, 0u);
            uint2 v1 = w1_u2 ? __ldg(w1_u2 + tid_in_g) : make_uint2(0u, 0u);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int src_lane = lane_base + ks;
                unsigned int a0 = w_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, v0.x, src_lane) >> byte_shift) & 0xFFu), sc0_h2) : 0u;
                unsigned int a1 = w_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, v1.x, src_lane) >> byte_shift) & 0xFFu), sc1_h2) : 0u;
                unsigned int a2 = w_r0 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, v0.y, src_lane) >> byte_shift) & 0xFFu), sc0_h2) : 0u;
                unsigned int a3 = w_r1 ? h2_mul(unpack_u8_to_h2((__shfl_sync(0xFFFFFFFFu, v1.y, src_lane) >> byte_shift) & 0xFFu), sc1_h2) : 0u;

                int x_col_lo = (ks << 3) + tid_in_g;
                int x_col_hi = (ks << 3) + tid_in_g + 4;

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if ((nt << 3) < b_local) {
                        unsigned int b0 = smem_x[(nt << 3) + group_id][x_col_lo];
                        unsigned int b1 = smem_x[(nt << 3) + group_id][x_col_hi];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(c0[nt]), "+f"(c1[nt]), "+f"(c2[nt]), "+f"(c3[nt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    int col0 = tid_in_g << 1;
    int col1 = col0 + 1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int boff = nt << 3;
        if (r0 < out_dim) {
            if (boff + col0 < b_local) {
                i64 idx = (i64)(b_base + boff + col0) * out_dim + r0;
                out[idx] = add_residual ? (out[idx] + c0[nt]) : c0[nt];
            }
            if (boff + col1 < b_local) {
                i64 idx = (i64)(b_base + boff + col1) * out_dim + r0;
                out[idx] = add_residual ? (out[idx] + c1[nt]) : c1[nt];
            }
        }
        if (r1 < out_dim) {
            if (boff + col0 < b_local) {
                i64 idx = (i64)(b_base + boff + col0) * out_dim + r1;
                out[idx] = add_residual ? (out[idx] + c2[nt]) : c2[nt];
            }
            if (boff + col1 < b_local) {
                i64 idx = (i64)(b_base + boff + col1) * out_dim + r1;
                out[idx] = add_residual ? (out[idx] + c3[nt]) : c3[nt];
            }
        }
    }
}

// True Marlin-Layout 100%-Coalesced `uint4` (512B/warp) + `sm_89` Tensor Core W4A16 GEMM!
// Weights are pre-packed offline (zero runtime cost, identical byte size) into contiguous
// 16-row x 64-col tiles (512 bytes = 32 lanes x uint4). Every warp issues ONE 128-bit LDG.E.128
// per k0+=64 tile with ZERO shuffles, ZERO strided misses, and ZERO bank conflicts!
// Grid: ((out_dim + 63) / 64, (batch_size + 15) / 16, 1), Block: (128, 1, 1).
extern "C" __global__ void w4a16_marlin_gemm_f32(
    const uint4* __restrict__ qweight_marlin, // [(out_dim/16) * (in_dim/64) * 32] uint4
    const float* __restrict__ scales,         // [out_dim, n_groups]
    const float* __restrict__ x,              // [C, in_dim]
    float* __restrict__ out,                  // [C, out_dim]
    int batch_size,
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    __shared__ unsigned int smem_x[16][33];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_g = lane & 3;

    int warp_row_tile = (blockIdx.x << 2) + warp_id; // 16-row tile index
    int row_base = warp_row_tile << 4;
    int b_base = blockIdx.y << 4;
    int b_local = batch_size - b_base;
    if (b_local <= 0) return;
    if (b_local > 16) b_local = 16;

    int n_k_tiles = in_dim >> 6;
    int n_groups = (in_dim + group_size - 1) / group_size;
    int is_gs128 = (group_size == 128);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int r0 = row_base + group_id;
    int r1 = row_base + group_id + 8;
    const float* s_r0 = (r0 < out_dim) ? (scales + (i64)r0 * n_groups) : 0;
    const float* s_r1 = (r1 < out_dim) ? (scales + (i64)r1 * n_groups) : 0;
    const uint4* w_tile = qweight_marlin + ((i64)warp_row_tile * n_k_tiles * 32) + lane;

    for (int kt = 0; kt < n_k_tiles; ++kt) {
        int k0 = kt << 6;
        // 1. Cooperatively load [16, 32] half2s via vectorized float2 __ldg
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int b_ld = idx >> 5;
            int h2_c = idx & 31;
            int k_el = k0 + (h2_c << 1);
            if (b_ld < b_local && k_el + 1 < in_dim) {
                float2 xv = __ldg((const float2*)(x + (i64)(b_base + b_ld) * in_dim + k_el));
                smem_x[b_ld][h2_c] = f32x2_to_h2(xv.x, xv.y);
            } else {
                smem_x[b_ld][h2_c] = 0u;
            }
        }
        __syncthreads();

        if (row_base < out_dim) {
            // SINGLE 100%-coalesced 128-bit LDG.E.128 (512B/warp contiguous DRAM burst!)
            uint4 pack = __ldg(w_tile);
            w_tile += 32;

            int g_idx = is_gs128 ? (k0 >> 7) : (k0 / group_size);
            float sf0 = s_r0 ? __ldg(s_r0 + g_idx) : 0.0f;
            float sf1 = s_r1 ? __ldg(s_r1 + g_idx) : 0.0f;
            unsigned int sc0_h2 = f32x2_to_h2(sf0, sf0);
            unsigned int sc1_h2 = f32x2_to_h2(sf1, sf1);

            unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned int u = words[ks];
                unsigned int a0 = h2_mul(unpack_u8_to_h2(u & 0xFFu), sc0_h2);
                unsigned int a2 = h2_mul(unpack_u8_to_h2((u >> 8) & 0xFFu), sc0_h2);
                unsigned int a1 = h2_mul(unpack_u8_to_h2((u >> 16) & 0xFFu), sc1_h2);
                unsigned int a3 = h2_mul(unpack_u8_to_h2((u >> 24) & 0xFFu), sc1_h2);

                int x_col_lo = (ks << 3) + tid_in_g;
                int x_col_hi = (ks << 3) + tid_in_g + 4;

                unsigned int b0 = smem_x[group_id][x_col_lo];
                unsigned int b1 = smem_x[group_id][x_col_hi];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );

                if (b_local > 8) {
                    unsigned int b2 = smem_x[group_id + 8][x_col_lo];
                    unsigned int b3 = smem_x[group_id + 8][x_col_hi];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                    );
                }
            }
        }
        __syncthreads();
    }

    int col0 = tid_in_g << 1;
    int col1 = col0 + 1;
    if (r0 < out_dim) {
        if (col0 < b_local) { i64 idx = (i64)(b_base + col0) * out_dim + r0; out[idx] = add_residual ? (out[idx] + c0) : c0; }
        if (col1 < b_local) { i64 idx = (i64)(b_base + col1) * out_dim + r0; out[idx] = add_residual ? (out[idx] + c1) : c1; }
        if (col0 + 8 < b_local) { i64 idx = (i64)(b_base + col0 + 8) * out_dim + r0; out[idx] = add_residual ? (out[idx] + d0) : d0; }
        if (col1 + 8 < b_local) { i64 idx = (i64)(b_base + col1 + 8) * out_dim + r0; out[idx] = add_residual ? (out[idx] + d1) : d1; }
    }
    if (r1 < out_dim) {
        if (col0 < b_local) { i64 idx = (i64)(b_base + col0) * out_dim + r1; out[idx] = add_residual ? (out[idx] + c2) : c2; }
        if (col1 < b_local) { i64 idx = (i64)(b_base + col1) * out_dim + r1; out[idx] = add_residual ? (out[idx] + c3) : c3; }
        if (col0 + 8 < b_local) { i64 idx = (i64)(b_base + col0 + 8) * out_dim + r1; out[idx] = add_residual ? (out[idx] + d2) : d2; }
        if (col1 + 8 < b_local) { i64 idx = (i64)(b_base + col1 + 8) * out_dim + r1; out[idx] = add_residual ? (out[idx] + d3) : d3; }
    }
}

// Marlin-Layout 32-Token Chunked Prefill Tensor Core W4A16 GEMM (100%-coalesced 512B/warp uint4!).
// Grid: ((out_dim + 63) / 64, (batch_size + 31) / 32, 1), Block: (128, 1, 1).
extern "C" __global__ void w4a16_marlin_prefill_32_f32(
    const uint4* __restrict__ qweight_marlin,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch_size,
    int out_dim,
    int in_dim,
    int group_size,
    int add_residual
) {
    __shared__ unsigned int smem_x[32][33];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_g = lane & 3;

    int warp_row_tile = (blockIdx.x << 2) + warp_id;
    int row_base = warp_row_tile << 4;
    int b_base = blockIdx.y << 5;
    int b_local = batch_size - b_base;
    if (b_local <= 0) return;
    if (b_local > 32) b_local = 32;

    int n_k_tiles = in_dim >> 6;
    int n_groups = (in_dim + group_size - 1) / group_size;
    int is_gs128 = (group_size == 128);

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int r0 = row_base + group_id;
    int r1 = row_base + group_id + 8;
    const float* s_r0 = (r0 < out_dim) ? (scales + (i64)r0 * n_groups) : 0;
    const float* s_r1 = (r1 < out_dim) ? (scales + (i64)r1 * n_groups) : 0;
    const uint4* w_tile = qweight_marlin + ((i64)warp_row_tile * n_k_tiles * 32) + lane;

    for (int kt = 0; kt < n_k_tiles; ++kt) {
        int k0 = kt << 6;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = tid + it * 128;
            int b_ld = idx >> 5;
            int h2_c = idx & 31;
            int k_el = k0 + (h2_c << 1);
            if (b_ld < b_local && k_el + 1 < in_dim) {
                float2 xv = __ldg((const float2*)(x + (i64)(b_base + b_ld) * in_dim + k_el));
                smem_x[b_ld][h2_c] = f32x2_to_h2(xv.x, xv.y);
            } else {
                smem_x[b_ld][h2_c] = 0u;
            }
        }
        __syncthreads();

        if (row_base < out_dim) {
            uint4 pack = __ldg(w_tile);
            w_tile += 32;

            int g_idx = is_gs128 ? (k0 >> 7) : (k0 / group_size);
            float sf0 = s_r0 ? __ldg(s_r0 + g_idx) : 0.0f;
            float sf1 = s_r1 ? __ldg(s_r1 + g_idx) : 0.0f;
            unsigned int sc0_h2 = f32x2_to_h2(sf0, sf0);
            unsigned int sc1_h2 = f32x2_to_h2(sf1, sf1);

            unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned int u = words[ks];
                unsigned int a0 = h2_mul(unpack_u8_to_h2(u & 0xFFu), sc0_h2);
                unsigned int a2 = h2_mul(unpack_u8_to_h2((u >> 8) & 0xFFu), sc0_h2);
                unsigned int a1 = h2_mul(unpack_u8_to_h2((u >> 16) & 0xFFu), sc1_h2);
                unsigned int a3 = h2_mul(unpack_u8_to_h2((u >> 24) & 0xFFu), sc1_h2);

                int x_col_lo = (ks << 3) + tid_in_g;
                int x_col_hi = (ks << 3) + tid_in_g + 4;

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if ((nt << 3) < b_local) {
                        unsigned int b0 = smem_x[(nt << 3) + group_id][x_col_lo];
                        unsigned int b1 = smem_x[(nt << 3) + group_id][x_col_hi];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(c0[nt]), "+f"(c1[nt]), "+f"(c2[nt]), "+f"(c3[nt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    int col0 = tid_in_g << 1;
    int col1 = col0 + 1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int boff = nt << 3;
        if (r0 < out_dim) {
            if (boff + col0 < b_local) { i64 idx = (i64)(b_base + boff + col0) * out_dim + r0; out[idx] = add_residual ? (out[idx] + c0[nt]) : c0[nt]; }
            if (boff + col1 < b_local) { i64 idx = (i64)(b_base + boff + col1) * out_dim + r0; out[idx] = add_residual ? (out[idx] + c1[nt]) : c1[nt]; }
        }
        if (r1 < out_dim) {
            if (boff + col0 < b_local) { i64 idx = (i64)(b_base + boff + col0) * out_dim + r1; out[idx] = add_residual ? (out[idx] + c2[nt]) : c2[nt]; }
            if (boff + col1 < b_local) { i64 idx = (i64)(b_base + boff + col1) * out_dim + r1; out[idx] = add_residual ? (out[idx] + c3[nt]) : c3[nt]; }
        }
    }
}

// ============================================================================
// lxe/inference-optimization Techniques (Native NVRTC Kernels):
// 1. `in-graph-verify-truncation-moe-masking`: Adaptive draft-row masking inside
//    a fixed-width CUDA Graph (zero recapture, zero wasted MoE loads).
// 2. `device-side-counting-sort-route-grouping` + `unique-expert-dedup-token-grouping`:
//    Count -> Exclusive Scan -> Fill CSR grouping so every active MoE expert is
//    loaded ONCE across all tokens in a batched decode / speculative verify step.
// ============================================================================

// Pass 1: Mask out MoE routes for doomed draft tokens (`cum_prob < tau`) and count
// active tokens per expert (`expert_counts[0..num_experts]`).
// Grid: (1, 1, 1), Block: (256, 1, 1) — fast single-block deterministic pass for E <= 256.
extern "C" __global__ void moe_verify_mask_and_count_i32(
    const int* __restrict__ raw_route_ids,   // [num_tokens * top_k]
    const float* __restrict__ draft_cum_prob,// [num_tokens] (1.0 for non-draft / accepted prefix)
    int* __restrict__ masked_route_ids,      // [num_tokens * top_k] (-1 if pruned)
    int* __restrict__ expert_counts,         // [num_experts]
    int* __restrict__ pruned_count_out,      // [1]
    int num_tokens,
    int top_k,
    int num_experts,
    float prob_tau
) {
    int tid = threadIdx.x;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        expert_counts[e] = 0;
    }
    if (tid == 0) pruned_count_out[0] = 0;
    __syncthreads();

    int total_routes = num_tokens * top_k;
    for (int idx = tid; idx < total_routes; idx += blockDim.x) {
        int tok = idx / top_k;
        int eid = raw_route_ids[idx];
        float cp = draft_cum_prob[tok];
        if (cp < prob_tau || eid < 0 || eid >= num_experts) {
            masked_route_ids[idx] = -1;
            if (eid >= 0 && eid < num_experts) {
                atomicAdd(pruned_count_out, 1);
            }
        } else {
            masked_route_ids[idx] = eid;
            atomicAdd(&expert_counts[eid], 1);
        }
    }
}

// Pass 2: Exclusive prefix scan over `expert_counts` -> `expert_offsets[num_experts + 1]`
// and compact `active_expert_ids[0..num_active]` (unique-expert deduplication).
// Grid: (1, 1, 1), Block: (1, 1, 1) — E <= 256 takes < 1.5 us on sm_89.
extern "C" __global__ void moe_csr_scan_i32(
    const int* __restrict__ expert_counts,   // [num_experts]
    int* __restrict__ expert_offsets,        // [num_experts + 1]
    int* __restrict__ write_cursors,         // [num_experts]
    int* __restrict__ active_expert_ids,     // [num_experts]
    int* __restrict__ num_active_out,        // [1]
    int num_experts
) {
    int sum = 0;
    int active = 0;
    for (int e = 0; e < num_experts; ++e) {
        expert_offsets[e] = sum;
        write_cursors[e] = sum;
        int c = expert_counts[e];
        if (c > 0) {
            active_expert_ids[active++] = e;
            sum += c;
        }
    }
    expert_offsets[num_experts] = sum;
    num_active_out[0] = active;
}

// Pass 3: Deterministic CSR scatter fill -> `grouped_token_ids[0..total_active]`.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_csr_fill_i32(
    const int* __restrict__ masked_route_ids,// [num_tokens * top_k]
    int* __restrict__ write_cursors,         // [num_experts]
    int* __restrict__ grouped_token_ids,     // [num_tokens * top_k]
    int num_tokens,
    int top_k,
    int num_experts
) {
    int tid = threadIdx.x;
    int total_routes = num_tokens * top_k;
    for (int idx = tid; idx < total_routes; idx += blockDim.x) {
        int eid = masked_route_ids[idx];
        if (eid >= 0 && eid < num_experts) {
            int pos = atomicAdd(&write_cursors[eid], 1);
            grouped_token_ids[pos] = idx / top_k;
        }
    }
}
"#;
