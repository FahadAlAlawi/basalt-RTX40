#pragma once
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"

namespace basalt::kernels {

// Pinned CUDA topk-moe contract for ONE token, n_expert experts, top k, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads n_expert finite F32 logits; writes k I32 IDs and k F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
// Built for 512 or 256 experts and 10 or 8 picks (native_router_supported); anything else throws.
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream);
/// n_tok rows at once (logits [n,n_expert], ids/weights [n,k]); each row exactly as the single call.  `norm` false: the k
/// weights are the softmax probabilities as they are, not renormalised to sum to one.
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// Where native_router_plan writes the plan of a window whose routed experts are all resident (resident_plan's
/// arguments, verify_kernels.hpp, without `skip`: an expert not in VRAM empties the plan and sets *plan_err).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;   ///< the layer's residency table [n_expert]: slot or -1
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
};
/// native_router_multi followed by resident_plan over its n_tok * k entries, in one launch with the same outputs
/// (n_tok * k at most kRoutePlanMax).
inline constexpr int kRoutePlanMax = 1024;
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n, n_expert], ids/weights [n, k]; n_expert 512 or 256, k 10 or 8); each row exact.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream,
                               int n_expert = 512, int k = 10);
/// Residency-biased routing (opt-in, changes the output): n_tok rows as native_router_top10_multi, except that an
/// expert a GPU holds (any table of `held` has a slot for it) is picked as if its probability were exp(lambda) times
/// larger. Only the selection is biased: the weights are the router's own probabilities of the picked experts,
/// renormalised over the k picked. lambda 0 gives native_router_top10_multi's output bit for bit.
/// counts (device, optional): [3] entries, [4] entries picked only because of the bias, [5] entries no GPU holds (added to).
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream, int n_expert = 512, int k = 10);

/// Fused BF16 router GEMV + softmax + top-8 for Qwen4-35B-A3B (n_embd=2048, n_expert=256, k=8):
/// loads each token's x[2048] once into shared memory, computes & writes logits[n_tok, 256], and
/// selects top-8 ids/weights in the same CTA (saves 40 launches + 40 logit global round-trips per window).
void fused_router_bf16_256_top8_multi(const float* x, const uint16_t* w_bf16, float* logits,
                                      int32_t* ids, float* weights, int n_tok, void* stream);
}
