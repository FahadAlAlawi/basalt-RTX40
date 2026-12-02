// src/models/qwen4exp/kernels/mid_chain.cu - see include/basalt/models/qwen4exp/kernels/mid_chain.hpp.
//
// Ada fork: the mid chain runs as one persistent kernel written for 8.9 - mid_chain_ada.cu. This file stays
// the translation unit the chain's headers expect (the geometry helpers the parity programs read), with a
// thin public entry. Upstream's k_mid pipeline is removed: it never compiled at -arch=89 anyway.
#define FZ_DEV_ONLY
#include "hc_fused.cu"
#define smem smem_dtc
#include "dense_tc.cu"
#undef smem
#define div_approx_ftz div_approx_ftz_rec
#include "../../../kernels/cuda/gdn_window.cu"
#undef div_approx_ftz
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

using namespace basalt::kernels;
// the wait helpers of the bound header: this translation unit keeps its own copies
#define mkb_word mid_mkb_word
#define mkb_give_up mid_mkb_give_up
#define mkb_mwait mid_mkb_mwait
#define mkb_now mid_mkb_now
#define mkb_try mid_mkb_try
#include "attn_chain_bound.cuh"
#define mkc mkmid
#include "attn_chain_kernel.cuh"
#include "basalt/log.hpp"


namespace basalt::kernels {
using namespace mkmid;   // make_geo and the geometry constants that mid_chain_ring_slots reports

// the compute capability 8.9 kernel (mid_chain_ada.cu)
bool mid_ada_device();
void mid_ada_init();
bool mid_ada_supported(const MidChainArgs& a);
void mid_ada(const MidChainArgs& a, void* stream);

// Ada fork: the mid chain on 8.9 hardware is mid_chain_ada.cu's one persistent kernel. Upstream's k_mid
// (the sm_90 TMA/mbarrier pipeline) is removed: at -arch=89 its body compiled into nothing, and this fork's
// cards always take the Ada kernel. The entry shape is unchanged for the callers and the parity programs.
void mid_chain_init() { mid_ada_init(); }

int mid_chain_ring_slots(int type_q, int type_z, int type_o) { return make_geo(type_q, type_z, type_o, 4).ns; }

bool mid_chain_supported(const MidChainArgs& a) { return mid_ada_supported(a); }

void mid_chain(const MidChainArgs& a, void* stream) {
    if (!mid_ada_device()) {
        basalt::log::error("basalt", "mid_chain: this fork runs the mid chain's Ada kernel (mid_chain_ada.cu), not enabled");
        std::exit(1);
    }
    mid_ada(a, stream);
}

}  // namespace basalt::kernels