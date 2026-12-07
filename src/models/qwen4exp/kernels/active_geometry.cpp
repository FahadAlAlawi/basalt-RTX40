// src/models/qwen4exp/kernels/active_geometry.cpp - the engine's active geometry, one definition for the kernel
// components and the engine alike: the fused kernels' dynamic dispatch reads it (see decode/layout.hpp), and tests
// that link only model_qwen4exp_kernels need it too.
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/gdn_prompt.hpp"

namespace basalt::core {
namespace {

ModelGeometry g_active_geo{};

}  // namespace

const ModelGeometry& active_geometry() { return g_active_geo; }
void set_active_geometry(const ModelGeometry& g) {
    g_active_geo = g;
    basalt::kernels::ple_set_geometry((int) g.n_embd, (int) g.ple_head_dim);
    basalt::kernels::gdn_prompt_set_v_heads((int) g.ssm_v_heads);
}

}  // namespace basalt::core
