// src/models/qwen4exp/kernels/s2_expert_grouped.cu - R4's grouped GPU expert.  Read the header first.
//
// THE ARITHMETIC IS `src/kernels/cpu/expert.cpp`'s, over the same bytes, one warp per output row.
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` is fp16 (one per 32 elements), so the float work is one multiply-add per
// 32-element chunk rather than one per element.
//
// **THE SUMMATION ORDER IS NOT THE CPU's AND CANNOT BE.**  Lane `L` takes chunks `L, L+32, ...` and the
// partials are reduced through shuffle; the CPU walks every chunk in order with its own accumulator shape.
// The two agree to float rounding and not to the bit, which is the same contract `s_gemv_parity` carries for
// the same reason.  `moe_hit_parity` is the check.
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"

#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
// the code once for each (hidden, expert) width: Flash-Next's copy is the code it always had; Qwen4-MoE's and Qwen4-35B-A3B's
// widths (2048, 512) share the other
#define S2_NS s2_flash
#define S2_SHAPE models::qwen4exp::kFlash
#include "s2_expert_grouped_body.inc"
#undef S2_NS
#undef S2_SHAPE
#define S2_NS s2_2048
#define S2_SHAPE models::qwen4exp::kMoe
#include "s2_expert_grouped_body.inc"
#undef S2_NS
#undef S2_SHAPE

constexpr bool s2_widths_built() {
    for (const models::qwen4exp::Shape& s : models::qwen4exp::kShapes)
        if (!(s.embd == 2560 && s.ff == 640) && !(s.embd == 2048 && s.ff == 512)) return false;
    return true;
}
static_assert(s2_widths_built(), "each shape's expert widths have a copy above");
static bool s2_wide() { return models::qwen4exp::active_shape().embd == 2560; }
#define S2_CALL(f, ...) (s2_wide() ? s2_flash::f(__VA_ARGS__) : s2_2048::f(__VA_ARGS__))

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    return s2_flash::moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff);   // the widths are its arguments
}
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits,
                        int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream, const float* x_scales) {
    S2_CALL(moe_hit_grouped_s2, blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, stream, x_scales);
}
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    S2_CALL(moe_hit_select, ids, res_row, k, n_expert, slot, dst, count, stream);
}
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    S2_CALL(moe_hit_grouped_s2_dev, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out, stream, x_scales);
}
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    S2_CALL(moe_hit_add, parts, hit_out, dst, count, cap, n_embd, stream);
}

// Gate/up: a block = GU_ROWS rows of ONE group.  The group's activations (each entry's token row of x_q8_0 and
// its fp32 scales) are staged once into shared memory as aligned words; each warp then walks its rows, loading
// each lane's code chunks once and dotting them with every entry.
template <int H_, int FF_>
__global__ void __launch_bounds__(256) gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_tok,
                                                         const uint8_t* __restrict__ x_q8_0,
                                                         const float* __restrict__ x_scales,
                                                         float* __restrict__ gate_up, int cap_entries) {
    constexpr int ROW_GU_ = H_ / 4;
    constexpr int ROW_D_ = FF_ / 4;
    constexpr int SC_GU_ = H_ / QK;
    constexpr size_t O_D_CODES_ = (size_t) 2 * FF_ * ROW_GU_;
    constexpr size_t O_GU_SCALES_ = O_D_CODES_ + (size_t) H_ * ROW_D_;
    constexpr int GU_CHUNKS_ = (H_ / 32 + 31) / 32;
    __shared__ int xs_q[GMAX][H_ / 4];
    __shared__ float xs_d[GMAX][H_ / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (H_ / 32); i += blockDim.x) {
        const int k = i / (H_ / 32), c = i - k * (H_ / 32);
        const uint8_t* xb = x_q8_0 + (size_t) ent_tok[e0 + k] * (size_t) (H_ / 32) * 34 + (size_t) c * 34;
        xs_d[k][c] = x_scales ? x_scales[(size_t) ent_tok[e0 + k] * (H_ / 32) + c] : f16_at(xb);
        const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int v;
            memcpy(&v, q + 4 * w, 4);
            xs_q[k][c * 8 + w] = v;
        }
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    for (int rr = warp; rr < GU_ROWS; rr += 8) {
        const int i = row0 + rr;
        const uint8_t* codes = blob + (size_t) i * ROW_GU_;
        const uint8_t* scales = blob + O_GU_SCALES_ + (size_t) i * SC_GU_ * 2;
        uint2 cb[GU_CHUNKS_];
        float dw[GU_CHUNKS_];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS_; ++q) {
            const int c = lane + 32 * q;
            if (c < H_ / 32) {
                cb[q] = *(const uint2*) (codes + (size_t) c * 8);
                dw[q] = f16_at(scales + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS_; ++q) {
                const int c = lane + 32 * q;
                if (c >= H_ / 32) break;
                acc += chunk_dot(cb[q], &xs_q[k][c * 8], dw[q], xs_d[k][c]);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                const size_t base = (i & 1) ? ((size_t) cap_entries * FF_ + (size_t) e * FF_) : ((size_t) e * FF_);
                gate_up[base + (size_t) r] = sum;
            }
        }
    }
}

template <int H_, int FF_>
__global__ void __launch_bounds__(256) down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst,
                                                           const uint8_t* __restrict__ h_q8_0,
                                                           const float* __restrict__ h_scales,
                                                           float* __restrict__ out) {
    constexpr int ROW_GU_ = H_ / 4;
    constexpr int ROW_D_ = FF_ / 4;
    constexpr int SC_GU_ = H_ / QK;
    constexpr int SC_D_ = FF_ / QK;
    constexpr size_t O_D_CODES_ = (size_t) 2 * FF_ * ROW_GU_;
    constexpr size_t O_GU_SCALES_ = O_D_CODES_ + (size_t) H_ * ROW_D_;
    constexpr size_t O_D_SCALES_ = O_GU_SCALES_ + (size_t) 2 * FF_ * SC_GU_ * 2;
    __shared__ int hs_q[GMAX][FF_ / 4];
    __shared__ float hs_d[GMAX][FF_ / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (FF_ / 32); i += blockDim.x) {
        const int k = i / (FF_ / 32), c = i - k * (FF_ / 32);
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) (FF_ / 32) * 34 + (size_t) c * 34;
        hs_d[k][c] = h_scales ? h_scales[(size_t) (e0 + k) * (FF_ / 32) + c] : f16_at(xb);
        const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int v;
            memcpy(&v, q + 4 * w, 4);
            hs_q[k][c * 8 + w] = v;
        }
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int rr = warp; rr < D_ROWS; rr += 8) {
        const int r = row0 + rr;
        const uint8_t* codes = blob + O_D_CODES_ + (size_t) r * ROW_D_;
        const uint8_t* scales = blob + O_D_SCALES_ + (size_t) r * SC_D_ * 2;
        const int c = lane;
        uint2 cb = make_uint2(0, 0);
        float dw = 0.0f;
        if (c < FF_ / 32) {
            cb = *(const uint2*) (codes + (size_t) c * 8);
            dw = f16_at(scales + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
            if (c < FF_ / 32) acc += chunk_dot(cb, &hs_q[k][c * 8], dw, hs_d[k][c]);
            const float sum = warp_sum(acc);
            if (lane == 0) out[(size_t) ent_dst[e0 + k] * H_ + r] = sum;
        }
    }
}

// ---- The grouped kernels with the staged activations laid out for the reads.
//
// **THE LAYOUT ABOVE IS AN 8-WAY BANK CONFLICT.**  `xs_q[k][c * 8 + j]` puts lane `L`'s word `j` at `8L + j`, so
// lanes `L, L + 4, L + 8, ...` share a bank on every one of the chunk's eight reads; and `chunk_dot` recomputes
// `hx`, which depends on the entry alone, for every row.  Here the staging writes, once per (entry, chunk):
//
//     xs_w[j][k * NC + c]   word j of the regrouped chunk (`load_x_chunk`), so lanes read consecutive words
//     xs_dh[k * NC + c]     (dx, hx) - one 64-bit read per chunk instead of a float and eight `dp4a`
//
// Word-major, the staging writes are consecutive as well (the flat index `i` IS `k * NC + c`), so neither side
// conflicts and no padding is needed.  Each warp takes its rows TWO at a time (adjacent rows: gate `r` and up `r`,
// or down rows `r, r + 1`), so every shared read serves both; the codes of both are expanded once per row, not
// once per entry.  Per (row, entry) the lane's chunks, their order, the float expression and the shuffle
// reduction are the kernels' above, so every output is bitwise theirs.

// Stages chunk `i = k * NC + c` of a group: its regrouped words at `xs_w[j * STRIDE + i]` and (dx, hx) at `xs_dh[i]`.
template <int STRIDE>
__device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i) {
    int X[8];
    const int hx = load_x_chunk(xb, X);
#pragma unroll
    for (int j = 0; j < 8; ++j) xs_w[j * STRIDE + i] = X[j];
    xs_dh[i] = make_int2(__float_as_int(dx), hx);
}

template <int H_, int FF_>
__global__ void __launch_bounds__(256) gu_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const uint8_t* __restrict__ x_q8_0,
                                                           const float* __restrict__ x_scales,
                                                           float* __restrict__ gate_up, int cap_entries) {
    constexpr int NC = H_ / 32;
    constexpr int ROW_GU_ = H_ / 4;
    constexpr int ROW_D_ = FF_ / 4;
    constexpr int SC_GU_ = H_ / QK;
    constexpr size_t O_D_CODES_ = (size_t) 2 * FF_ * ROW_GU_;
    constexpr size_t O_GU_SCALES_ = O_D_CODES_ + (size_t) H_ * ROW_D_;
    constexpr int GU_CHUNKS_ = (NC + 31) / 32;
    __shared__ int xs_w[8 * GMAX * NC];
    __shared__ int2 xs_dh[GMAX * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * NC; i += blockDim.x) {
        const int k = i / NC, c = i - k * NC;
        const int tok = ent_tok[e0 + k];
        const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) c * 34;
        const float dx = x_scales ? x_scales[(size_t) tok * NC + c] : f16_ld(xb);
        stage_chunk<GMAX * NC>(xb, dx, xs_w, xs_dh, i);
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
        const int i = row0 + 2 * pp;
        const uint8_t* codes = blob + (size_t) i * ROW_GU_;
        const uint8_t* scales = blob + O_GU_SCALES_ + (size_t) i * SC_GU_ * 2;
        int m0[GU_CHUNKS_][8], m1[GU_CHUNKS_][8];
        float dw0[GU_CHUNKS_], dw1[GU_CHUNKS_];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS_; ++q) {
            const int c = lane + 32 * q;
            if (c < NC) {
                expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0[q]);
                expand_codes(*(const uint2*) (codes + ROW_GU_ + (size_t) c * 8), m1[q]);
                dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1[q] = f16_ld(scales + SC_GU_ * 2 + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS_; ++q) {
                const int c = lane + 32 * q;
                if (c >= NC) break;
                const int at = k * NC + c;
                int X[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) X[j] = xs_w[j * (GMAX * NC) + at];
                const int2 dh = xs_dh[at];
                const float dx = __int_as_float(dh.x);
                acc0 += dw0[q] * dx * (float) (chunk_s(m0[q], X) - dh.y);
                acc1 += dw1[q] * dx * (float) (chunk_s(m1[q], X) - dh.y);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                gate_up[(size_t) e * FF_ + (size_t) r] = s0;
                gate_up[(size_t) cap_entries * FF_ + (size_t) e * FF_ + (size_t) r] = s1;
            }
        }
    }
}

template <int H_, int FF_>
__global__ void __launch_bounds__(256) down_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const uint8_t* __restrict__ h_q8_0,
                                                             const float* __restrict__ h_scales,
                                                             float* __restrict__ out) {
    constexpr int NC = FF_ / 32;
    constexpr int ROW_GU_ = H_ / 4;
    constexpr int ROW_D_ = FF_ / 4;
    constexpr int SC_GU_ = H_ / QK;
    constexpr int SC_D_ = FF_ / QK;
    constexpr size_t O_D_CODES_ = (size_t) 2 * FF_ * ROW_GU_;
    constexpr size_t O_GU_SCALES_ = O_D_CODES_ + (size_t) H_ * ROW_D_;
    constexpr size_t O_D_SCALES_ = O_GU_SCALES_ + (size_t) 2 * FF_ * SC_GU_ * 2;
    __shared__ int hs_w[8 * GMAX * NC];
    __shared__ int2 hs_dh[GMAX * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], ne = min(grp_start[g + 1] - e0, GMAX);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * NC; i += blockDim.x) {
        const int k = i / NC, c = i - k * NC;
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) c * 34;
        const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + c] : f16_ld(xb);
        stage_chunk<GMAX * NC>(xb, dx, hs_w, hs_dh, i);
    }
    __syncthreads();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
        const int r = row0 + 2 * pp;
        const uint8_t* codes = blob + O_D_CODES_ + (size_t) r * ROW_D_;
        const uint8_t* scales = blob + O_D_SCALES_ + (size_t) r * SC_D_ * 2;
        const int c = lane;
        int m0[8], m1[8];
        float dw0 = 0.0f, dw1 = 0.0f;
        if (c < NC) {
            expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
            expand_codes(*(const uint2*) (codes + ROW_D_ + (size_t) c * 8), m1);
            dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
            dw1 = f16_ld(scales + SC_D_ * 2 + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc0 = 0.0f, acc1 = 0.0f;
            if (c < NC) {
                const int at = k * NC + c;
                int X[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) X[j] = hs_w[j * (GMAX * NC) + at];
                const int2 dh = hs_dh[at];
                const float dx = __int_as_float(dh.x);
                acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
            }
            const float s0 = warp_sum(acc0);
            const float s1 = warp_sum(acc1);
            if (lane == 0) {
                const size_t o = (size_t) ent_dst[e0 + k] * H_ + (size_t) r;
                out[o] = s0;
                out[o + 1] = s1;
            }
        }
    }
}
}  // namespace

namespace {
// Groups built on the device when every expert is resident at `base + id * blob` (the MTP layer):
// one block of 128 threads, groups in first-appearance order, entries of a group in routing order.
__global__ void group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                                      long long blob, unsigned long long* __restrict__ grp_ptr,
                                      int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                                      int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok,
                                      const unsigned long long* __restrict__ ptr_table,
                                      uint32_t* __restrict__ hit_counts) {
    __shared__ int e_s[128], first_s[128], size_s[128], gidx_s[128], gstart_s[129];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    __syncthreads();
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    __syncthreads();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = ptr_table != nullptr ? ptr_table[e_s[j]]
                                                   : (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                if (hit_counts != nullptr) atomicAdd(&hit_counts[e_s[j]], (uint32_t) size_s[j]);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    __syncthreads();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}
}  // namespace

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream,
                        const unsigned long long* ptr_table, uint32_t* hit_counts) {
    if (n < 1 || n > 128) { basalt::log::error("basalt", "moe_group_resident: n must be 1..128"); std::exit(1); }
    group_resident_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, n, k_per_tok, base, (long long) blob, grp_ptr,
                                                               grp_start, counts, ent_dst, ent_tok, ptr_table, hit_counts);
    check("moe_group_resident", stream);
}

template <int H_, int FF_>
static void moe_grouped_s2_impl(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const uint64_t gu_bytes = ((uint64_t) cap_entries * (uint64_t) (2 * FF_) * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) cap_entries * (uint64_t) (FF_ / 32) * 34 + 15) & ~15ull;
    float* gate_up = (float*) scratch;
    uint8_t* h_q8_0 = (uint8_t*) scratch + gu_bytes;
    float* h_scales = (float*) ((uint8_t*) scratch + gu_bytes + q8_bytes);
    const bool fast = new_grouped(x_q8_0, scratch);
    {
        const dim3 grid((unsigned) (2 * FF_ / GU_ROWS), (unsigned) cap_groups);
        if (fast)
            gu_grouped_t_kernel<H_, FF_><<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0, x_scales,
                                                               gate_up, (int) cap_entries);
        else
            gu_grouped_kernel<H_, FF_><<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0, x_scales,
                                                             gate_up, (int) cap_entries);
        check("moe_grouped_s2/gu", stream);
    }
    {
        const long long pairs = cap_entries * (long long) FF_;
        swiglu_kernel<<<(unsigned) ((pairs + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate_up, pairs);
        check("moe_grouped_s2/swiglu", stream);
    }
    if (x_scales != nullptr) quantize_q8_0_scaled(gate_up, h_q8_0, h_scales, cap_entries * (int64_t) FF_, stream);
    else quantize_q8_0(gate_up, h_q8_0, cap_entries * (int64_t) FF_, stream);
    {
        const dim3 grid((unsigned) (H_ / D_ROWS), (unsigned) cap_groups);
        const float* hs = x_scales != nullptr ? h_scales : nullptr;
        if (fast)
            down_grouped_t_kernel<H_, FF_><<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q8_0, hs, out);
        else
            down_grouped_kernel<H_, FF_><<<grid, 256, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q8_0, hs, out);
        check("moe_grouped_s2/down", stream);
    }
}

void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const auto& geo = basalt::core::active_geometry();
    if (geo.n_embd == 2048 && geo.n_ff == 512)
        moe_grouped_s2_impl<2048, 512>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                                       x_q8_0, x_scales, scratch, out, stream);
    else
        moe_grouped_s2_impl<2560, 640>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                                       x_q8_0, x_scales, scratch, out, stream);
}
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    S2_CALL(moe_group_resident, ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok, stream);
}
void moe_grouped_select_old(int old) {
    s2_flash::moe_grouped_select_old(old);
    s2_2048::moe_grouped_select_old(old);
}
int moe_grouped_last_path() { return S2_CALL(moe_grouped_last_path); }
#undef S2_CALL

}  // namespace basalt::kernels
