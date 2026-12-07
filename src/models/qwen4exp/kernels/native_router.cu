// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/pdl.hpp"
#include "resident_plan.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM>
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
template <int ITEMS, int TOPK = 10, bool NORM = true>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * (ITEMS * 32); ids += (size_t) blockIdx.x * TOPK; weights += (size_t) blockIdx.x * TOPK;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < TOPK) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
}
// The window's rows routed by the warps of one block (warp w takes rows w, w + 32, ...), then the block plans them
// (resident_plan's kernel, the same plan): one launch where there were two
template <int REG, int KT, bool NORM>
__launch_bounds__(kResidentPlanMax, 1)
__global__ void route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    for (int t = (int) threadIdx.y; t < n_tok; t += (int) blockDim.y)
        route_row<REG, KT, NORM>(logits + (size_t) t * (REG * 32), ids + (size_t) t * KT, weights + (size_t) t * KT,
                                 threadIdx.x);
    __syncthreads();   // the ids the block wrote, read back by other threads of the block
    resident_plan_block((int) (threadIdx.y * blockDim.x + threadIdx.x), ids, n_tok * KT, KT, p.res, p.n_expert,
                        p.cache_base, p.slot_off, p.blob, p.plan, p.capx, nullptr, 0, p.plan_err);
}
// One token: route_plan's output for n_tok == 1 from one warp. The picks are distinct experts, so every expert has one entry
// and one group: entry j is group j (pointer of its slot, start j), dst j, token 0; the same bits as resident_plan_block's
// plan, with no block barrier and no shared memory
template <int REG, int KT, bool NORM>
__launch_bounds__(32, 1)
__global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                            ResidentPlanArgs p) {
    pdl_wait();
    // the dependent launch is released here, not at this kernel's exit: the expert gate/up's blocks are resident and wait
    // for this plan in their own pdl_wait (which also waits for this grid's memory), instead of launching a few us late
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x;
    const int expert = route_row<REG, KT, NORM>(logits, ids, weights, lane);
    const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
    if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (lane < KT) {
        ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[KT] = KT;
        start2[0] = KT;
        counts[0] = KT;
        counts[1] = KT;
        counts[2] = 0;
    }
}
// A few tokens (every entry in one warp's lanes): route_plan's output with a warp a token routing, then warp 0 planning.
// Fewer entries than a group holds, so each expert has one group; groups follow their experts' first entries and an
// expert's entries keep their order: the same plan as resident_plan_block's, with one block barrier
template <int REG, int KT, bool NORM>
__launch_bounds__(128, 1)
__global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();   // as route_plan1: the experts' blocks wait for this grid in their own pdl_wait
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    route_row<REG, KT, NORM>(logits + (size_t) w * (REG * 32), ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
    __syncthreads();   // the ids the warps wrote, read back by warp 0
    if (w != 0) return;
    const int n = n_tok * KT;
    const int x = lane < n ? ids[lane] : -1;
    const int32_t slot = lane < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same = __ballot_sync(0xffffffffu, lane < n);   // the lanes of x (resident_plan_block's ballots)
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
        same &= (x >> bit) & 1 ? set : ~set;
    }
    const int first = lane < n ? __ffs(same) - 1 : 32;
    const bool is_first = lane < n && first == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
    int ent = 0;   // the entries of the experts whose first entry comes earlier
    for (int i = 0; i < 32; ++i) {
        const int fi = __shfl_sync(0xffffffffu, first, i);
        ent += i < n && fi < first ? 1 : 0;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (is_first) {
        const int grp = __popc(firsts & ((1u << lane) - 1u));
        ptr[grp] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[grp] = ent;
    }
    if (lane < n) {
        const int at = ent + __popc(same & ((1u << lane) - 1u));
        dst[at] = lane;
        tok[at] = lane / KT;
    }
    if (lane == 0) {
        const int groups = __popc(firsts);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// The residency-biased router: the weights are `route`'s, the selection ranks the resident experts' probabilities times
// `boost`. One warp a token.
template <int ITEMS, int TOPK = 10>
__launch_bounds__(32, 1)
__global__ void route_prior(const float* logits, ResidentTabs held, float boost, int32_t* __restrict__ ids,
                            float* __restrict__ weights, unsigned long long* counts) {
    pdl_wait();
    logits += (size_t) blockIdx.x * (ITEMS * 32); ids += (size_t) blockIdx.x * TOPK; weights += (size_t) blockIdx.x * TOPK;
    const int lane = threadIdx.x;
    float values[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    float score[ITEMS];
    uint32_t resident = 0;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        const bool in = held.held(lane + i * 32);
        resident |= (uint32_t) in << i;
        score[i] = in ? values[i] * boost : values[i];
    }
    // the k-th largest probability of the unbiased router, to count the picks the bias changed
    float tenth = 0.0f;
    if (counts != nullptr) {
        float u[ITEMS];
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) u[i] = values[i];
        for (int rank = 0; rank < TOPK; ++rank) {
            float best = u[0];
#pragma unroll
            for (int i = 1; i < ITEMS; ++i) best = max(best, u[i]);
            best = warp_max(best);
            tenth = best;
            int hit = ITEMS;
#pragma unroll
            for (int i = ITEMS - 1; i >= 0; --i) if (u[i] == best) hit = i;
            const unsigned lanes = __ballot_sync(0xffffffffu, hit < ITEMS);
            if (lane == __ffs(lanes) - 1) {
#pragma unroll
                for (int i = 0; i < ITEMS; ++i) if (i == hit) u[i] = -INFINITY;
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int selected_res = 0;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = score[0], prob = values[0];
        int expert = lane, in = (int) (resident & 1u);
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (score[i] > best) { best = score[i]; prob = values[i]; expert = lane + i * 32; in = (int) (resident >> i & 1u); }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const float other_prob = __shfl_xor_sync(0xffffffffu, prob, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            const int other_in = __shfl_xor_sync(0xffffffffu, in, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; prob = other_prob; expert = other_id; in = other_in; }
        }
        if ((expert & 31) == lane) {
            score[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += prob;
        }
        if (rank == lane) { selected = prob; selected_res = in; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < TOPK) weights[lane] = selected * inverse_selected_sum;
    if (counts != nullptr) {
        const unsigned changed = __ballot_sync(0xffffffffu, lane < TOPK && selected < tenth);
        const unsigned outside = __ballot_sync(0xffffffffu, lane < TOPK && selected_res == 0);
        if (lane == 0) {
            atomicAdd(&counts[3], (unsigned long long) TOPK);
            atomicAdd(&counts[4], (unsigned long long) __popc(changed));
            atomicAdd(&counts[5], (unsigned long long) __popc(outside));
        }
    }
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
// the kernel for (experts, picks, normalised); null when it is not built
using RouteFn = void (*)(const float*, int32_t*, float*);
RouteFn route_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route<16, 10, true> : route<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route<8, 8, true> : route<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route<16, 8, true> : route<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route<8, 10, true> : route<8, 10, false>;
    return nullptr;
}
using RoutePlanFn = void (*)(const float*, int32_t*, float*, int, ResidentPlanArgs);
RoutePlanFn route_plan_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan<16, 10, true> : route_plan<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan<8, 8, true> : route_plan<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan<16, 8, true> : route_plan<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan<8, 10, true> : route_plan<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_few_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_few<16, 10, true> : route_plan_few<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_few<8, 8, true> : route_plan_few<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_few<16, 8, true> : route_plan_few<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_few<8, 10, true> : route_plan_few<8, 10, false>;
    return nullptr;
}
using RoutePlan1Fn = void (*)(const float*, int32_t*, float*, ResidentPlanArgs);
RoutePlan1Fn route_plan1_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan1<16, 10, true> : route_plan1<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan1<8, 8, true> : route_plan1<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan1<16, 8, true> : route_plan1<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan1<8, 10, true> : route_plan1<8, 10, false>;
    return nullptr;
}
}
bool native_router_supported(int64_t n_expert, int64_t k) { return route_fn((int) n_expert, (int) k, true) != nullptr; }
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream) {
    const size_t lb = (size_t) n_expert * 4, kb = (size_t) k * 4;
    const RouteFn fn = route_fn(n_expert, k, true);
    if (fn == nullptr) throw std::invalid_argument("native router: not built for these experts and picks");
    if (!stream || !valid(logits, lb) || !valid(ids, kb) || !valid(weights, kb)
        || overlap(logits, lb, ids, kb) || overlap(logits, lb, weights, kb)
        || overlap(ids, kb, weights, kb))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<16><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream, bool norm) {
    const RouteFn fn = route_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (multi): not built for these experts and picks");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch_pdl(fn, dim3((unsigned) n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream), logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream) {
    const RoutePlanFn fn = route_plan_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (plan): not built for these experts and picks");
    if (!stream || n_tok < 1 || n_tok * k > kResidentPlanMax || !valid(logits, (size_t) n_tok * n_expert * 4) ||
        !valid(ids, (size_t) n_tok * k * 4) || !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr ||
        plan.res == nullptr)
        throw std::invalid_argument("native router (plan) requires a stream, aligned buffers, a plan and at most 1024 entries");
    if (n_tok == 1) {   // one warp, no block barrier: the same plan
        launch_pdl(route_plan1_fn(n_expert, k, norm), dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, ids,
                   weights, plan);
    } else if (n_tok * k <= 32) {   // every entry in one warp: one block barrier, the same plan
        launch_pdl(route_plan_few_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else {
        launch_pdl(fn, dim3(1), dim3(32, kResidentPlanMax / 32), 0, static_cast<cudaStream_t>(stream), logits, ids, weights,
                   n_tok, plan);
    }
    static_assert(kRoutePlanMax == kResidentPlanMax, "the router's plan is resident_plan's block");
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    native_router(logits, ids, weights, 512, 10, stream);   // the route<16, 10, true> kernel, one warp, 32x8 block
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream, int n_expert, int k) {
    if (!stream || n_tok < 1 || (n_expert != 512 && n_expert != 256) || (k != 10 && k != 8) ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) || !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,256|512]/[n,8|10] buffers");
    auto st = static_cast<cudaStream_t>(stream);
    if (n_expert == 256 && k == 8)
        launch_pdl(route<8, 8>, dim3((unsigned) n_tok), dim3(32, 8), 0, st, logits, ids, weights);
    else if (n_expert == 256)
        launch_pdl(route<8, 10>, dim3((unsigned) n_tok), dim3(32, 8), 0, st, logits, ids, weights);
    else if (k == 8)
        launch_pdl(route<16, 8>, dim3((unsigned) n_tok), dim3(32, 8), 0, st, logits, ids, weights);
    else
        launch_pdl(route<16, 10>, dim3((unsigned) n_tok), dim3(32, 8), 0, st, logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream, int n_expert, int k) {
    if (!stream || n_tok < 1 || (n_expert != 512 && n_expert != 256) || (k != 10 && k != 8) ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) || !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("route prior requires a stream and aligned [n,256|512]/[n,8|10] buffers");
    auto st = static_cast<cudaStream_t>(stream);
    const float boost = std::exp(lambda);
    if (n_expert == 256 && k == 8)
        launch_pdl(route_prior<8, 8>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else if (n_expert == 256)
        launch_pdl(route_prior<8, 10>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else if (k == 8)
        launch_pdl(route_prior<16, 8>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    else
        launch_pdl(route_prior<16, 10>, dim3((unsigned) n_tok), dim3(32), 0, st, logits, held, boost, ids, weights, counts);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

namespace {
__launch_bounds__(256, 2)
__global__ void fused_router_bf16_256_top8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
                                                  float* __restrict__ logits, int32_t* __restrict__ ids,
                                                  float* __restrict__ weights) {
    pdl_wait();
    __shared__ float s_x[2048];
    __shared__ float s_logits[256];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.x;

    const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t) tok * 2048);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid] = xt4[tid];
    sx4[tid + 256] = xt4[tid + 256];
    __syncthreads();

    float* lt = logits + (size_t) tok * 256;
    const int e_base = warp * 32;
    for (int j = 0; j < 32; ++j) {
        const int e = e_base + j;
        const uint4* we = reinterpret_cast<const uint4*>(w_bf16 + (size_t) e * 2048);
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 32 + lane;
            const uint4 wb = we[idx];
            const int k = idx * 8;
            const float4 x0 = sx4[k / 4];
            const float4 x1 = sx4[k / 4 + 1];
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wb.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wb.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wb.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wb.w);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            acc = fmaf(f0.x, x0.x, acc);
            acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc);
            acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc);
            acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc);
            acc = fmaf(f3.y, x1.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            s_logits[e] = acc;
            lt[e] = acc;
        }
    }
    __syncthreads();

    if (warp != 0) return;
    int32_t* id_out = ids + (size_t) tok * 8;
    float* w_out = weights + (size_t) tok * 8;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) values[i] = s_logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            id_out[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 8) w_out[lane] = selected * inverse_selected_sum;
}
}  // namespace

void fused_router_bf16_256_top8_multi(const float* x, const uint16_t* w_bf16, float* logits,
                                      int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !x || !w_bf16 || !logits || !ids || !weights ||
        (((uintptr_t) x | (uintptr_t) w_bf16) & 15u) != 0)
        throw std::invalid_argument("fused_router_bf16_256_top8_multi: invalid arguments or alignment");
    launch_pdl(fused_router_bf16_256_top8_kernel, dim3((unsigned) n_tok), dim3(256), 0,
               static_cast<cudaStream_t>(stream), x, w_bf16, logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
