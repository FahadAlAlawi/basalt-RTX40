<<<<<<< HEAD
// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
=======
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::core {
namespace {

uint64_t q8_bytes(int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
}

int env_shift() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_SHIFT") != 0 || s == nullptr) return 1;
    const int val = (*s == '\0') ? 1 : std::atoi(s);
    std::free(s);
    return val;
#else
    const char* s = std::getenv("BASALT_DFLASH2_SHIFT");
    if (s == nullptr || *s == '\0') return 1;
    return std::atoi(s);
#endif
}

bool env_head_whole() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_HEAD") != 0 || s == nullptr) return false;
    const bool whole = (std::strcmp(s, "whole") == 0);
    std::free(s);
    return whole;
#else
    const char* s = std::getenv("BASALT_DFLASH2_HEAD");
    return s != nullptr && std::strcmp(s, "whole") == 0;
#endif
}

bool cells_apart(int64_t cpos, int n, int64_t bpos, int b, int64_t cap) {
    return bpos >= cpos + n ? bpos + b - cpos <= cap : cpos >= bpos + b && cpos + n - bpos <= cap;
}

void build_pos3_ptr(int32_t* out, int n, int64_t pos0) {
    for (int i = 0; i < n; ++i) {
        const int32_t p = (int32_t) (pos0 + i);
        out[i * 3 + 0] = p;
        out[i * 3 + 1] = p;
        out[i * 3 + 2] = p;
    }
>>>>>>> acff6e580 (qwen4exp: add DFlash2 block-diffusion drafter and converter)
}

}  // namespace

<<<<<<< HEAD
bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

Dflash2Drafter::~Dflash2Drafter() {
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_stage_) cudaFreeHost(h_stage_);
    if (stage_done_) cudaEventDestroy(stage_done_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * g.n_embd * (4 + 2);
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head of these bytes, at most)
    const uint64_t topk = kernels::head_topk::scratch_bytes((int64_t) (head_bytes / (uint64_t) g.n_embd), (int) rows);
    return section_bytes + rings + taps + topk + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    // the section's bytes, as they are, to the device
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    w_ = (uint8_t*) dev(section.bytes, ok);
    if (!ok || cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: the weights do not fit on the device";
        return false;
    }
    // a tensor's place in the section; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tens->get(name);
        const Json* ty = t ? t->get("type") : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        const uint64_t want = type == "BF16"           ? (uint64_t) elems * 2
                              : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !dflash2_span(t, want, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        if (!find_as(name, elems, off, type)) return false;
        if (type != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return false; }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        return find(name, elems, off) ? (const uint16_t*) (w_ + off) : nullptr;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    // a projection as stored: BF16 rows, NVFP4 planes (its FP32 scale in the record), or Q8_0 blocks laid out as Q8 planes
    // in place
    void* q8_tmp = nullptr;
    size_t q8_cap = 0;
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
        m.w = w_ + off;
        if (type == "BF16") return m;
        if (type == "NVFP4_PLANES") {
            const Json* sc = tens->get(name)->get("scale");
            if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                return m;
            }
            const float v = (float) sc->num();
            float* d = (float*) dev(sizeof(float), ok);
            if (!ok || cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return m;
            }
            m.scale = d;
            m.fmt = wg::Format::Nvfp4;
            return m;
        }
        const size_t n = (size_t) (rows * K) / 32 * 34;
        if (n > q8_cap) {
            if (q8_tmp) cudaFree(q8_tmp);
            q8_tmp = nullptr;
            q8_cap = n;
            if (cudaMalloc(&q8_tmp, n) != cudaSuccess) { err = "dflash2: out of device memory"; return m; }
        }
        if (cudaMemcpy(q8_tmp, w_ + off, n, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: load failed"; return m; }
        wg::q8_planes(q8_tmp, rows, K, w_ + off, nullptr);
        m.fmt = wg::Format::Q8;
        return m;
    };
    const int groups = (int) (N / c_.conv_group);
    fc_ = mat("fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N);
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
        succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
        // a call's matrices share one format (q, k and v; gate and up; the commit's k and v)
        if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
            err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (q8_tmp) cudaFree(q8_tmp);
    if (!err.empty()) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    if (!rings_for(0, err)) return false;
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    // the draft scratch: a block per batch slot (draft takes the first block's rows)
    const int RB = B * std::min(std::max(sessions, 1), kBatchSlots);
    rows_max_ = RB;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call cl;
            cl.fmt = f;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rows) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need(cl, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    need(N * NT, {N}, R);
    need(N, {KV, KV}, R);
    need(N, {4LL * groups}, RB);
    need(N, {AQ, KV, KV}, RB);
    need(AQ, {N}, RB);
    need(N, {c_.ff, c_.ff}, RB);
    need(c_.ff, {N}, RB);
    need(N, {c_.rank}, RB);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    return true;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row
        int64_t scored = n_vocab;
        if (dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed) {
            std::vector<int32_t> base;
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            n_base_ = (int64_t) base.size();
            n_rows_ = (n_base_ + Dflash2CtxRows::kRows + 127) / 128 * 128;
            map_ = (int32_t*) dev((size_t) n_rows_ * 4, ok);
            if (ok && cudaHostAlloc((void**) &h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
                h_stage_ = nullptr;
                ok = false;
            }
            if (ok && cudaEventCreateWithFlags(&stage_done_, cudaEventDisableTiming) != cudaSuccess) {
                stage_done_ = nullptr;
                ok = false;
            }
            if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
            ctx_.reset(n_vocab, base.data(), n_base_);
            if (cudaMemcpy(map_, base.data(), (size_t) n_base_ * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemset(map_ + n_base_, 0xff, (size_t) (n_rows_ - n_base_) * 4) != cudaSuccess) {   // -1: unused
                err = "dflash2: the draft vocabulary's map did not reach the device";
                return false;
            }
            scored = n_rows_;
            basalt::log::info("basalt dflash2", "draft head over %lld listed tokens and %lld context rows", (long long) n_base_,
                              (long long) Dflash2CtxRows::kRows);
        }
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        i8_codes_ = static_cast<const int8_t*>(head->i8());
        i8_scales_ = reinterpret_cast<const float*>(i8_codes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    if (map_ == nullptr || ids == nullptr) return;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.note_prompt(ids, n);
}

// the anchors' rows, then the rows noted since the last upload into the map, ahead of the draft on `s`
bool Dflash2Drafter::ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (stage_pending_) {   // the last upload's copies read the staging until the stream passes its event
        if (cudaEventSynchronize(stage_done_) != cudaSuccess) { err = "dflash2: the context rows' upload failed"; return false; }
        stage_pending_ = false;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_.released();
    }
    Dflash2CtxRows::Upload u;
    {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        for (int i = 0; i < n; ++i) ctx_.note(anchors[i]);
        u = ctx_.stage(h_stage_);
        if (u.spans == 0 && ctx_.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
    }
    if (u.spans == 0) return true;
    bool ok = true;
    for (int k = 0; k < u.spans; ++k)
        ok = ok && cudaMemcpyAsync(map_ + n_base_ + u.first[k], h_stage_ + u.first[k], (size_t) u.n[k] * 4, cudaMemcpyHostToDevice,
                                   s) == cudaSuccess;
    if (!ok || cudaEventRecord(stage_done_, s) != cudaSuccess) {
        // a queued copy may still read the staging: it is free again only once the stream has drained
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(s) == cudaSuccess) {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx_.released();
        }
        err = "dflash2: the context rows' upload failed";
        return false;
    }
    stage_pending_ = true;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_.sent(u);
    return true;
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(T): the layers whose rows fit the buffers together.
int Dflash2Drafter::kv_layers(int T) const { return std::max(1, std::min(c_.layers, kTapRows / std::max(T, 1))); }
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2;
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    const kernels::PdlScope pdl(true, true);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
    const int32_t* pos3 = tok_ + 1;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (map_ != nullptr && !ctx_send(&anchor, 1, s, err)) return false;
    cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    native_embed()->gather_dev(tok_, 1, x_, s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    // the block's kernels start as programmatic dependents (each stages its weights while the one before it finishes)
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        // attention, between the convolution's two halves
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, B, lane_[0].ws, s);
        }
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, B, N, c_.conv_group, s, &segs);
        // the MLP, likewise
        wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, B, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, B, N, c_.conv_group, s, &segs);
    }
    // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    if (topk_scr_ != nullptr) {
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_codes_, i8_scales_, map_,
                                map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s,
                            nullptr, nullptr, pairs_);
    pdl.reset();
    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err) {
    if (count < 1 || count > kBatchSlots || head_ == nullptr) {
        err = "dflash2: a batch draft past the drafter's slots";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || !has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    const auto t0 = std::chrono::steady_clock::now();
    if (map_ != nullptr && !ctx_send(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err)) return false;
    batch_synced_ = false;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s);   // tokens, then positions (3 a row)
    native_embed()->gather_dev(tok_, RB, x_, s);
    const int32_t* pos3 = tok_ + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell_host[i] = pos[i];
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = pos[i];
            g.T = B;
            g.hi = pos[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            g.min_pos = 0;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
        wg::norm_pack(x_, D.post_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        }
        kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_, RB, N, c_.conv_group, s, &segs);
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, s);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_codes_, i8_scales_, map_,
                                map_ != nullptr ? n_rows_ : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
            head_logits(hq_, D1, s);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, s);
        }
    }
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                  pred_, succ_, c_.rank, tok_, D1, ids_, conf_, count, (int64_t) B * kernels::kLogprobStride,
                                  (int64_t) B * c_.rank, B, D1, s);
    pdl.reset();
    cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, ids_, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, conf_, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

int Dflash2Drafter::take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (!batch_synced_) {
        cudaStreamSynchronize(s);
        batch_synced_ = true;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    return n;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    cudaStreamSynchronize(s);
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
=======
QfnDflash2::~QfnDflash2() { release(); }

void QfnDflash2::release() {
    if (commit_stream_) { cudaStreamSynchronize(commit_stream_); cudaStreamDestroy(commit_stream_); commit_stream_ = nullptr; }
    if (commit_start_ev_) { cudaEventDestroy(commit_start_ev_); commit_start_ev_ = nullptr; }
    if (commit_done_ev_) { cudaEventDestroy(commit_done_ev_); commit_done_ev_ = nullptr; }
    for (cudaEvent_t e : commit_ev_) {
        if (e) cudaEventDestroy(e);
    }
    commit_ev_.clear();
    for (cudaGraphExec_t g : draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    draft_graphs_.clear();
    graphs_on_ = true;
    draft_rounds_ = 0;
    commit_pending_ = false;
    commit_n_ = 0;
    commit_pos0_ = 0;
    commit_next_l_ = 0;
    mask_x_set_ = false;
    d_mask_x_ = nullptr;
    d_pairs_ = nullptr;
    d_c_act_ = nullptr;
    d_c_xn_ = nullptr;
    d_c_k_ = nullptr;
    d_c_v_ = nullptr;
    d_c_pos_ = nullptr;
    c_wg_ws_ = basalt::kernels::wgemm::Workspace{};
    if (h_c_pos_) { cudaFreeHost(h_c_pos_); h_c_pos_ = nullptr; }
    if (ctx_ev_) { cudaEventDestroy(ctx_ev_); ctx_ev_ = nullptr; }
    if (ctx_stage_) { cudaFreeHost(ctx_stage_); ctx_stage_ = nullptr; }
    if (h_tok_) { cudaFreeHost(h_tok_); h_tok_ = nullptr; }
    if (h_pos_) { cudaFreeHost(h_pos_); h_pos_ = nullptr; }
    if (h_out_ids_) { cudaFreeHost(h_out_ids_); h_out_ids_ = nullptr; }
    if (h_out_probs_) { cudaFreeHost(h_out_probs_); h_out_probs_ = nullptr; }
    d_row_ids_ = nullptr;
    head_mode_ = Dflash2Head::Whole;
    n_base_ = n_scored_ = 0;
    for (void* p : owned_dev_) {
        if (p) cudaFree(p);
    }
    owned_dev_.clear();
    if (pred_host_) { cudaFreeHost(pred_host_); pred_host_ = nullptr; }
    if (succ_host_) { cudaFreeHost(succ_host_); succ_host_ = nullptr; }
    d_pred_ = d_succ_ = nullptr;
    loaded_ = false;
}

void* QfnDflash2::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = std::string("dflash2 cudaMalloc (") + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e);
        return nullptr;
    }
    owned_dev_.push_back(p);
    vram_bytes_ += (uint64_t) bytes;
    return p;
}

bool QfnDflash2::present(const ModelFile& mf) {
    return mf.find("dflash2/data") != nullptr && mf.meta().get("dflash2") != nullptr;
}

bool QfnDflash2::plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                            uint64_t& out_bytes, std::string& err) {
    out_bytes = 0;
    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object()) {
        err = "dflash2: missing meta[\"dflash2\"]";
        return false;
    }
    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    const int n_layers = get_i("n_layers", 5);
    const int H = get_i("hidden_size", (int) g.n_embd);
    const int FF = get_i("intermediate_size", 6144);
    const int n_head = get_i("n_head", 16);
    const int n_kv = get_i("n_head_kv", 2);
    const int head_dim = get_i("head_dim", 128);
    const int sw = get_i("sliding_window", 2048);
    const int B = get_i("block_size", 8);
    const int cg = get_i("conv_group_size", 16);
    const int sel_rank = get_i("selector_rank", 256);
    const Json* t_arr = df->get("target_layer_ids");
    const int n_targets = (t_arr && t_arr->is_array() && !t_arr->items.empty()) ? (int) t_arr->items.size() : 5;

    const int aq = n_head * head_dim;
    const int kv = n_kv * head_dim;
    const int dyn_rows = 4 * (H / cg);
    const int ring_cap = sw + kRingExtra;

    uint64_t b = 0;
    // Q8_0 projections on GPU (fc + 5 layers' attn/ffn/conv)
    b += (uint64_t) n_targets * q8_bytes(H, H);
    b += (uint64_t) n_layers * (q8_bytes(aq, H) + 2 * q8_bytes(kv, H) + q8_bytes(H, aq) +
                                2 * q8_bytes(FF, H) + q8_bytes(H, FF) + 2 * q8_bytes(dyn_rows, H));
    // Norms + conv bases + selector.hidden (pred/succ live in mapped pinned host RAM)
    b += (uint64_t) (2 + n_layers * 10) * (uint64_t) H * sizeof(float);
    b += (uint64_t) sel_rank * (uint64_t) H * sizeof(uint16_t);
    // Fixed FP16 sliding-window KV ring + taps + scratch/workspace margin
    b += (uint64_t) n_layers * 2 * (uint64_t) ring_cap * (uint64_t) kv * sizeof(uint16_t);
    b += (uint64_t) n_targets * ((uint64_t) std::max(8, max_verify_S) * (uint64_t) H * sizeof(float) +
                                 (uint64_t) sw * (uint64_t) H * sizeof(uint16_t));
    b += (uint64_t) (B - 1) * 262144ull * sizeof(float);  // upper bound (listed mode uses ~1.2 MiB)
    b += (uint64_t) (B - 1) * (uint64_t) H * sizeof(float);  // d_mask_x_
    b += (uint64_t) basalt::kernels::candidate_path_pair_floats(std::max(1, B - 1), 16) * sizeof(float);  // d_pairs_
    b += 26ull << 20;  // scratch + commit/draft wgemm workspaces
    out_bytes = b;
    return true;
}

void QfnDflash2::note_prompt(const int32_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    ctx_rows_.note_prompt(ids, n);
}

void QfnDflash2::note_prompt(const int64_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    ctx_rows_.note_prompt(ids, n);
}

int QfnDflash2::tap_slot(int layer) const {
    for (size_t i = 0; i < tap_layers_.size(); ++i) {
        if (tap_layers_[i] == layer) return (int) i;
    }
    return -1;
}

float* QfnDflash2::verify_tap_ptr(int slot) {
    if (slot < 0 || slot >= (int) verify_tap_.size()) return nullptr;
    return verify_tap_[(size_t) slot];
}

void QfnDflash2::reset(int64_t resume_pos) {
    if (commit_pending_ && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    kv_pos_ = std::max<int64_t>(0, resume_pos);
    kv_start_ = std::max<int64_t>(0, kv_pos_ - sliding_window_);
}

bool QfnDflash2::load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
                      int max_verify_S, LoadPlan& reads, std::string& err) {
    release();
    vram_bytes_ = 0;
    host_bytes_ = 0;

    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object() || mf.find("dflash2/data") == nullptr) {
        err = "dflash2: missing dflash2/data section or meta[\"dflash2\"]";
        return false;
    }
    if (!head || !head->loaded()) {
        err = "dflash2: native_head must be loaded first";
        return false;
    }
    head_ = head;
    n_vocab_ = head_->n_out();
    max_verify_S_ = std::max(8, max_verify_S);

    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (float) j->num() : def;
    };

    n_layers_ = get_i("n_layers", 5);
    hidden_size_ = get_i("hidden_size", (int) g.n_embd);
    intermediate_size_ = get_i("intermediate_size", 6144);
    n_head_ = get_i("n_head", 16);
    n_kv_ = get_i("n_head_kv", 2);
    head_dim_ = get_i("head_dim", 128);
    sliding_window_ = get_i("sliding_window", 2048);
    ring_cap_ = sliding_window_ + kRingExtra;
    block_size_ = get_i("block_size", 8);
    const Json* causal_j = df->get("is_causal");
    is_causal_ = causal_j ? causal_j->b : true;
    rope_theta_ = get_f("rope_theta", 10000000.0f);
    eps_ = get_f("rms_norm_eps", 1e-6f);
    mask_token_id_ = get_i("mask_token_id", 248077);
    conv_group_ = get_i("conv_group_size", 16);
    selector_rank_ = get_i("selector_rank", 256);
    selector_top_k_ = get_i("selector_top_k", 16);

    if (hidden_size_ != g.n_embd || hidden_size_ % conv_group_ != 0 || head_->n_in() != hidden_size_) {
        err = "dflash2: incompatible hidden_size or conv_group_size";
        return false;
    }

    const Json* t_arr = df->get("target_layer_ids");
    if (!t_arr || !t_arr->is_array() || t_arr->items.empty() || (int) t_arr->items.size() > kMaxTargets) {
        err = "dflash2: invalid target_layer_ids";
        return false;
    }
    const int shift = env_shift();
    target_layers_.clear();
    tap_layers_.clear();
    for (const Json& it : t_arr->items) {
        const int tid = (int) it.i64();
        target_layers_.push_back(tid);
        tap_layers_.push_back(tid + shift);
    }

    const Json* tensors = df->get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "dflash2: missing tensors table in meta[\"dflash2\"]";
        return false;
    }

    const FileRange sec = mf.range("dflash2/data");
    const int fidx = reads.file(sec.path);
    int dev = 0;
    cudaGetDevice(&dev);

    auto queue_dev = [&](const std::string& name, void* dst, uint64_t expect_bytes) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        if (expect_bytes != 0 && nb != expect_bytes) {
            err = "dflash2: tensor " + name + " size mismatch (" + std::to_string(nb) + " vs " + std::to_string(expect_bytes) + ")";
            return false;
        }
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.dev = dst;
        it.device = dev;
        reads.add(it);
        return true;
    };

    auto alloc_q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint8_t*& out_ptr) -> bool {
        const uint64_t nb = q8_bytes(rows, cols);
        out_ptr = (uint8_t*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        pending_q8_.push_back({out_ptr, rows, cols});
        return queue_dev(name, out_ptr, nb);
    };

    auto alloc_f32 = [&](const std::string& name, int64_t count, float*& out_ptr) -> bool {
        const uint64_t nb = (uint64_t) count * sizeof(float);
        out_ptr = (float*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        return queue_dev(name, out_ptr, nb);
    };

    const int n_targets = (int) target_layers_.size();
    fc_.assign((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        if (!alloc_q8("fc." + std::to_string(j) + ".weight", hidden_size_, hidden_size_, fc_[(size_t) j])) return false;
    }
    if (!alloc_f32("hidden_norm.weight", hidden_size_, hidden_norm_)) return false;
    if (!alloc_f32("norm.weight", hidden_size_, norm_)) return false;

    const int groups = hidden_size_ / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const int aq = n_head_ * head_dim_;
    const int kv = n_kv_ * head_dim_;

    layers_.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& L = layers_[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!alloc_q8(p + "attn_q.weight", aq, hidden_size_, L.attn_q)) return false;
        if (!alloc_q8(p + "attn_k.weight", kv, hidden_size_, L.attn_k)) return false;
        if (!alloc_q8(p + "attn_v.weight", kv, hidden_size_, L.attn_v)) return false;
        if (!alloc_q8(p + "attn_output.weight", hidden_size_, aq, L.attn_output)) return false;
        if (!alloc_q8(p + "ffn_gate.weight", intermediate_size_, hidden_size_, L.ffn_gate)) return false;
        if (!alloc_q8(p + "ffn_up.weight", intermediate_size_, hidden_size_, L.ffn_up)) return false;
        if (!alloc_q8(p + "ffn_down.weight", hidden_size_, intermediate_size_, L.ffn_down)) return false;
        if (!alloc_q8(p + "attn_conv.weight", dyn_rows, hidden_size_, L.attn_conv)) return false;
        if (!alloc_q8(p + "ffn_conv.weight", dyn_rows, hidden_size_, L.ffn_conv)) return false;
        if (!alloc_f32(p + "attn_norm.weight", hidden_size_, L.attn_norm)) return false;
        if (!alloc_f32(p + "ffn_norm.weight", hidden_size_, L.ffn_norm)) return false;
        if (!alloc_f32(p + "attn_q_norm.weight", head_dim_, L.q_norm)) return false;
        if (!alloc_f32(p + "attn_k_norm.weight", head_dim_, L.k_norm)) return false;
        if (!alloc_f32(p + "attn_conv.base", 4ll * hidden_size_, L.attn_conv_base)) return false;
        if (!alloc_f32(p + "ffn_conv.base", 4ll * hidden_size_, L.ffn_conv_base)) return false;
    }

    {
        const uint64_t nb = (uint64_t) selector_rank_ * (uint64_t) hidden_size_ * sizeof(uint16_t);
        sel_hidden_ = (uint16_t*) dev_alloc((size_t) nb, err);
        if (!sel_hidden_ || !queue_dev("selector.hidden.weight", sel_hidden_, nb)) return false;
    }

    auto alloc_mapped_cb = [&](const std::string& name, uint16_t*& host_ptr, const uint16_t*& dev_ptr) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        const uint64_t expect = (uint64_t) n_vocab_ * (uint64_t) selector_rank_ * sizeof(uint16_t);
        if (nb != expect) {
            err = "dflash2: codebook " + name + " size mismatch";
            return false;
        }
        if (cudaHostAlloc((void**) &host_ptr, (size_t) nb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAllocMapped failed for " + name;
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, host_ptr, 0) != cudaSuccess) {
            err = "dflash2: cudaHostGetDevicePointer failed for " + name;
            return false;
        }
        dev_ptr = (const uint16_t*) dp;
        host_bytes_ += nb;
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.host = (uint8_t*) host_ptr;
        reads.add(it);
        return true;
    };
    if (!alloc_mapped_cb("selector.pred", pred_host_, d_pred_)) return false;
    if (!alloc_mapped_cb("selector.succ", succ_host_, d_succ_)) return false;

    // Fixed sliding-window FP16 KV ring: [ring_cap][n_kv][head_dim] per layer.
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    dk_.resize((size_t) n_layers_, nullptr);
    dv_.resize((size_t) n_layers_, nullptr);
    for (int l = 0; l < n_layers_; ++l) {
        dk_[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
        dv_[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
        if (!dk_[(size_t) l] || !dv_[(size_t) l]) return false;
    }

    // Tap buffers (verify F32 + prefill tail BF16).
    verify_tap_.resize((size_t) n_targets, nullptr);
    prefill_tap_.resize((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        verify_tap_[(size_t) j] = (float*) dev_alloc((size_t) max_verify_S_ * (size_t) hidden_size_ * sizeof(float), err);
        prefill_tap_[(size_t) j] = (uint16_t*) dev_alloc((size_t) sliding_window_ * (size_t) hidden_size_ * sizeof(uint16_t), err);
        if (!verify_tap_[(size_t) j] || !prefill_tap_[(size_t) j]) return false;
    }

    // Scratch buffers (sized for kRows=64 commit_prefill chunks and block_size=8 drafting).
    const int max_c = basalt::kernels::wgemm::kRows;  // 64
    const size_t act_b = std::max(basalt::kernels::wgemm::act_bytes(hidden_size_),
                                  basalt::kernels::wgemm::act_bytes(intermediate_size_)) * 1;
    // wgemm::act_bytes(K) is [16][K] bf16; for up to 64 rows we allocate 4 * act_bytes.
    d_act_ = dev_alloc(act_b * 4, err);
    d_acc_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_x_ = (float*) dev_alloc((size_t) block_size_ * (size_t) hidden_size_ * sizeof(float), err);
    d_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_bh_ = (float*) dev_alloc((size_t) block_size_ * (size_t) hidden_size_ * sizeof(float), err);
    d_tmp_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_dyn_ = (float*) dev_alloc((size_t) block_size_ * (size_t) dyn_rows * sizeof(float), err);
    d_q_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_qo_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_ao_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_gate_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    d_up_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    d_h_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    // Decide head scoring mode (#1423): Listed (4.9x faster, ~1.5 MiB) when Q8_0 non-planar head is available.
    // Uses pack's `mtp/draft_vocab` if present, otherwise default BPE base (40,960) + special tail (320) + 1,024 ctx rows.
    head_mode_ = Dflash2Head::Whole;
    n_base_ = 0;
    n_scored_ = n_vocab_;
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    const bool q80_rows_ok = !env_head_whole() && cc_major >= 8 && head_->type() == 8 && !head_->planes() &&
                             hidden_size_ >= 1024 && (hidden_size_ % 32) == 0;
    if (q80_rows_ok) {
        std::vector<int32_t> base_ids;
        if (mf.find("mtp/draft_vocab") != nullptr) {
            if (!dflash2_read_list(mf.range("mtp/draft_vocab"), n_vocab_, selector_top_k_, base_ids, err)) {
                return false;
            }
        } else {
            base_ids = dflash2_default_bpe_list(n_vocab_);
        }
        if ((int) base_ids.size() >= selector_top_k_ && (int64_t) base_ids.size() + Dflash2CtxRows::kRows <= n_vocab_) {
            head_mode_ = Dflash2Head::Listed;
            n_base_ = (int) base_ids.size();
            n_scored_ = n_base_ + (int) Dflash2CtxRows::kRows;
            ctx_rows_.reset(n_vocab_, base_ids.data(), n_base_);
            d_row_ids_ = (int32_t*) dev_alloc((size_t) n_scored_ * sizeof(int32_t), err);
            if (!d_row_ids_) return false;
            std::vector<int32_t> init_ids((size_t) n_scored_, -1);
            std::copy(base_ids.begin(), base_ids.end(), init_ids.begin());
            if (cudaMemcpy(d_row_ids_, init_ids.data(), (size_t) n_scored_ * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaHostAlloc((void**) &ctx_stage_, (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ctx_ev_, cudaEventDisableTiming) != cudaSuccess) {
                err = "dflash2: failed to initialize listed draft-vocab buffers";
                return false;
            }
            basalt::log::info("basalt dflash2", "draft head: listed (%d base + %lld ctx = %d of %d rows, %s)",
                              n_base_, (long long) Dflash2CtxRows::kRows, n_scored_, n_vocab_,
                              mf.find("mtp/draft_vocab") != nullptr ? "pack mtp/draft_vocab" : "default BPE+special");
        }
    }

    const size_t attn_sc = basalt::kernels::gqa_decode_scratch_floats(ring_cap_, block_size_, n_head_, head_dim_);
    d_attn_scratch_ = (float*) dev_alloc(attn_sc * sizeof(float), err);
    d_head_xq_ = dev_alloc(basalt::kernels::native_q8_1_bytes(hidden_size_, block_size_), err);
    d_logits_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) n_scored_ * sizeof(float), err);
    d_sel_h_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) selector_rank_ * sizeof(float), err);
    d_lp_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) basalt::kernels::kLogprobStride * sizeof(float), err);
    d_lp_scratch_ = (float*) dev_alloc(basalt::kernels::row_logprobs_scratch_floats(block_size_ - 1, n_scored_) * sizeof(float), err);
    d_tok_ = (int32_t*) dev_alloc((size_t) block_size_ * sizeof(int32_t), err);
    d_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);
    d_out_ids_ = (int32_t*) dev_alloc((size_t) (block_size_ - 1) * sizeof(int32_t), err);
    d_out_probs_ = (float*) dev_alloc((size_t) (block_size_ - 1) * sizeof(float), err);
    d_mask_x_ = (float*) dev_alloc((size_t) std::max(1, block_size_ - 1) * (size_t) hidden_size_ * sizeof(float), err);
    d_pairs_ = (float*) dev_alloc(
        basalt::kernels::candidate_path_pair_floats(std::max(1, block_size_ - 1), selector_top_k_) * sizeof(float), err);

    // Disjoint commit scratch + stream/events for overlapped commit_verify (#1490).
    d_c_act_ = dev_alloc(act_b * 4, err);
    d_c_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_c_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);

    if (cudaHostAlloc((void**) &h_tok_, (size_t) block_size_ * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pos_, (size_t) block_size_ * 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_ids_, (size_t) (block_size_ - 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_probs_, (size_t) (block_size_ - 1) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_c_pos_, (size_t) max_c * 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: cudaHostAlloc staging failed";
        return false;
    }

    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreateWithPriority(&commit_stream_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_start_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: failed to create commit stream/events";
        return false;
    }
    commit_ev_.assign((size_t) n_layers_, nullptr);
    for (cudaEvent_t& ev : commit_ev_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: failed to create commit layer event";
            return false;
        }
    }

    if (!d_act_ || !d_acc_ || !d_x_ || !d_xn_ || !d_bh_ || !d_tmp_ || !d_dyn_ || !d_q_ || !d_qo_ ||
        !d_k_ || !d_v_ || !d_ao_ || !d_gate_ || !d_up_ || !d_h_ || !d_attn_scratch_ || !d_head_xq_ ||
        !d_logits_ || !d_sel_h_ || !d_lp_ || !d_lp_scratch_ || !d_tok_ || !d_pos_ || !d_out_ids_ || !d_out_probs_ ||
        !d_mask_x_ || !d_pairs_ || !d_c_act_ || !d_c_xn_ || !d_c_k_ || !d_c_v_ || !d_c_pos_) {
        return false;
    }

    // Size wgemm workspace across all calls QfnDflash2 makes.
    namespace wg = basalt::kernels::wgemm;
    size_t max_p = 0, max_t = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        max_p = std::max(max_p, p);
        max_t = std::max(max_t, t);
    };
    need(wg::Format::Q8, hidden_size_, {hidden_size_});
    need(wg::Format::Q8, hidden_size_, {kv, kv});
    need(wg::Format::Q8, hidden_size_, {dyn_rows});
    need(wg::Format::Q8, hidden_size_, {aq, kv, kv});
    need(wg::Format::Q8, hidden_size_, {intermediate_size_, intermediate_size_});
    need(wg::Format::Q8, intermediate_size_, {hidden_size_});
    need(wg::Format::Bf16, hidden_size_, {selector_rank_});
    wg_ws_.partial_floats = max_p;
    wg_ws_.tickets_n = max_t;
    wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    c_wg_ws_.partial_floats = max_p;
    c_wg_ws_.tickets_n = max_t;
    c_wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    c_wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    if (!wg_ws_.partial || !wg_ws_.tickets || !c_wg_ws_.partial || !c_wg_ws_.tickets) return false;
    cudaMemset(wg_ws_.tickets, 0, max_t * sizeof(int32_t));
    cudaMemset(c_wg_ws_.tickets, 0, max_t * sizeof(int32_t));

    rope_ = basalt::kernels::RopeSpec{};
    rope_.rot = head_dim_;
    rope_.theta = rope_theta_;

    reset(0);
    return true;
}

bool QfnDflash2::finish(std::string& err) {
    if (pending_q8_.empty()) {
        loaded_ = true;
        return true;
    }
    uint64_t max_bytes = 0;
    for (const auto& q : pending_q8_) max_bytes = std::max(max_bytes, q8_bytes(q.rows, q.cols));
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) max_bytes) != cudaSuccess) {
        err = "dflash2: out of VRAM converting Q8_0 weights to planes";
        return false;
    }
    for (const auto& q : pending_q8_) {
        const uint64_t nb = q8_bytes(q.rows, q.cols);
        if (cudaMemcpy(tmp, q.ptr, (size_t) nb, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(tmp);
            err = "dflash2: cudaMemcpy failed during q8_planes";
            return false;
        }
        basalt::kernels::wgemm::q8_planes(tmp, q.rows, q.cols, q.ptr, nullptr);
    }
    const cudaError_t e = cudaDeviceSynchronize();
    cudaFree(tmp);
    pending_q8_.clear();
    if (e != cudaSuccess) {
        err = std::string("dflash2 finish: ") + cudaGetErrorString(e);
        return false;
    }
    loaded_ = true;
    basalt::log::info("basalt", "dflash2: %d layers, block=%d, window=%d, causal=%d, taps=[%d,%d,%d,%d,%d], "
                      "%.1f MiB VRAM + %.1f MiB mapped host codebooks",
                      n_layers_, block_size_, sliding_window_, is_causal_ ? 1 : 0,
                      tap_layers_.size() > 0 ? tap_layers_[0] : -1,
                      tap_layers_.size() > 1 ? tap_layers_[1] : -1,
                      tap_layers_.size() > 2 ? tap_layers_[2] : -1,
                      tap_layers_.size() > 3 ? tap_layers_[3] : -1,
                      tap_layers_.size() > 4 ? tap_layers_[4] : -1,
                      (double) vram_bytes_ / 1048576.0, (double) host_bytes_ / 1048576.0);
    return true;
}

bool QfnDflash2::commit_kv_from_acc(int n, int64_t pos0, cudaStream_t stream, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    build_pos3_ptr(h_c_pos_, n, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, stream);
    const int kv = n_kv_ * head_dim_;
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, stream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, dk_[(size_t) l], dv_[(size_t) l], pos0, stream, head_dim_, false,
                                         ring_cap_);
    }
    kv_pos_ = pos0 + n;
    kv_start_ = std::max(kv_start_, kv_pos_ - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_kv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    const int n = commit_n_;
    const int64_t pos0 = commit_pos0_;
    const int kv = n_kv_ * head_dim_;
    if (commit_next_l_ == 0 && upto > 0) {
        wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, cstream);
    }
    while (commit_next_l_ < upto && commit_next_l_ < n_layers_) {
        const int l = commit_next_l_;
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, cstream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, dk_[(size_t) l], dv_[(size_t) l], pos0, cstream, head_dim_, false,
                                         ring_cap_);
        if (record_ev && cudaEventRecord(commit_ev_[(size_t) l], cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit layer event";
            return false;
        }
        ++commit_next_l_;
    }
    if (commit_next_l_ >= n_layers_) {
        if (cudaEventRecord(commit_done_ev_, cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit done event";
            return false;
        }
    }
    return true;
}

bool QfnDflash2::join_commit(cudaStream_t stream, std::string& err) {
    if (!commit_pending_) return true;
    if (commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    if (cudaStreamWaitEvent(stream, commit_done_ev_, 0) != cudaSuccess) {
        err = "dflash2: stream wait for commit_done_ev failed";
        return false;
    }
    commit_pending_ = false;
    commit_next_l_ = 0;
    return true;
}

bool QfnDflash2::commit_verify(int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err) {
    if (!loaded_ || n_accepted <= 0) return true;
    if (n_accepted > max_verify_S_) {
        err = "dflash2 commit_verify: n_accepted exceeds max_verify_S";
        return false;
    }
    if (!join_commit(stream, err)) return false;
    if (cudaEventRecord(commit_start_ev_, stream) != cudaSuccess ||
        cudaStreamWaitEvent(commit_stream_, commit_start_ev_, 0) != cudaSuccess) {
        err = "dflash2: failed to fork commit_verify";
        return false;
    }

    namespace wg = basalt::kernels::wgemm;
    build_pos3_ptr(h_c_pos_, n_accepted, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n_accepted * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, commit_stream_);
    const int n_targets = (int) fc_.size();
    for (int j = 0; j < n_targets; ++j) {
        wg::pack(verify_tap_[(size_t) j], hidden_size_, hidden_size_, n_accepted, d_c_act_, commit_stream_);
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
        c.n = 1;
        c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
        wg::gemm(c, d_c_act_, n_accepted, c_wg_ws_, commit_stream_);
    }
    commit_n_ = n_accepted;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    kv_pos_ = pos0 + n_accepted;
    kv_start_ = std::max(kv_start_, kv_pos_ - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                                  cudaStream_t stream, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= (int) prefill_tap_.size()) return true;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;
    const int64_t count = ov_b - ov_a;
    const int64_t src_off = ov_a - p0;
    const int64_t dst_off = ov_a - keep_from;
    if (dst_off < 0 || dst_off + count > sliding_window_) {
        err = "dflash2 prefill_tap_bf16: tail slice out of bounds";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(
        prefill_tap_[(size_t) slot] + (size_t) dst_off * (size_t) hidden_size_,
        mixed_bf + (size_t) src_off * (size_t) hidden_size_,
        (size_t) count * (size_t) hidden_size_ * sizeof(uint16_t),
        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 prefill_tap_bf16: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    if (!join_commit(stream, err)) return false;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;

    namespace wg = basalt::kernels::wgemm;
    const int64_t total = ov_b - ov_a;
    const int64_t base_dst = ov_a - keep_from;
    const int n_targets = (int) fc_.size();
    const int max_c = wg::kRows;  // 64

    for (int64_t off = 0; off < total; off += max_c) {
        const int c = (int) std::min<int64_t>(max_c, total - off);
        for (int j = 0; j < n_targets; ++j) {
            const uint16_t* src = prefill_tap_[(size_t) j] + (size_t) (base_dst + off) * (size_t) hidden_size_;
            basalt::kernels::to_f32(src, d_tmp_, (int64_t) c * (int64_t) hidden_size_, stream);
            wg::pack(d_tmp_, hidden_size_, hidden_size_, c, d_act_, stream);
            wg::Call call;
            call.fmt = wg::Format::Q8;
            call.K = hidden_size_;
            call.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
            call.n = 1;
            call.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
            wg::gemm(call, d_act_, c, wg_ws_, stream);
        }
        if (!commit_kv_from_acc(c, ov_a + off, stream, err)) return false;
    }
    return true;
}

void QfnDflash2::draft_pre_attn(int l, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = block_size_;
    const int H = hidden_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    wg::norm_pack(d_x_, L.attn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.attn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_xn_, d_dyn_, dyn_rows, L.attn_conv_base, d_bh_, B, H, conv_group_, stream);
    wg::pack(d_bh_, H, H, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 3;
        c.m[0] = {L.attn_q, AQ, nullptr, d_q_, AQ};
        c.m[1] = {L.attn_k, KV, nullptr, d_k_, KV};
        c.m[2] = {L.attn_v, KV, nullptr, d_v_, KV};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
}

void QfnDflash2::draft_post_attn(int l, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = block_size_;
    const int H = hidden_size_;
    const int FF = intermediate_size_;
    const int AQ = n_head_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    wg::pack(d_ao_, AQ, AQ, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = AQ;
        c.n = 1;
        c.m[0] = {L.attn_output, H, nullptr, d_tmp_, H};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.attn_conv_base + 2 * H, d_bh_, B, H, conv_group_, stream);
    basalt::kernels::add_scaled(d_x_, d_bh_, nullptr, (int64_t) B * H, stream);

    wg::norm_pack(d_x_, L.ffn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.ffn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_xn_, d_dyn_, dyn_rows, L.ffn_conv_base, d_bh_, B, H, conv_group_, stream);
    wg::pack(d_bh_, H, H, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 2;
        c.m[0] = {L.ffn_gate, FF, nullptr, d_gate_, FF};
        c.m[1] = {L.ffn_up, FF, nullptr, d_up_, FF};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::swiglu_scaled(d_gate_, d_up_, nullptr, nullptr, d_h_, B, FF, FF, stream);
    wg::pack(d_h_, FF, FF, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = FF;
        c.n = 1;
        c.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.ffn_conv_base + 2 * H, d_bh_, B, H, conv_group_, stream);
    basalt::kernels::add_scaled(d_x_, d_bh_, nullptr, (int64_t) B * H, stream);
}

void QfnDflash2::draft_head(int n_draft, cudaStream_t stream, bool& head_ok) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    wg::norm_pack(d_x_ + H, norm_, eps_, H, n_draft, d_act_, d_xn_, stream);
    if (head_mode_ == Dflash2Head::Listed) {
        basalt::kernels::native_quantize_q8_1(d_xn_, d_head_xq_, H, n_draft, stream);
        head_ok = basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), d_row_ids_, d_head_xq_,
                                                         d_logits_, H, n_scored_, n_draft, stream);
    } else {
        std::string ignored;
        head_ok = head_->run_rows(d_xn_, n_draft, d_head_xq_, d_logits_, stream, ignored);
    }
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.n = 1;
        c.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
        wg::gemm(c, d_act_, n_draft, wg_ws_, stream);
    }
    basalt::kernels::row_logprobs(d_logits_, n_draft, head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_,
                                  d_tok_ + 1, selector_top_k_, d_lp_, d_lp_scratch_, stream,
                                  head_mode_ == Dflash2Head::Listed ? d_row_ids_ : nullptr);
}

void QfnDflash2::draft_part(int k, const NativeEmbed* emb, int n_draft, cudaStream_t stream, bool& head_ok) {
    if (k == 0) emb->gather_dev(d_tok_, 1, d_x_, stream);
    else draft_post_attn(k - 1, stream);
    if (k < n_layers_) draft_pre_attn(k, stream);
    else draft_head(n_draft, stream, head_ok);
}

void QfnDflash2::run_draft_part(int k, const NativeEmbed* emb, int n_draft, cudaStream_t stream, bool& head_ok) {
    if (graphs_on_ && n_draft == block_size_ - 1 && draft_graphs_.size() == (size_t) n_layers_ + 1) {
        cudaGraphExec_t& g = draft_graphs_[(size_t) k];
        if (!g) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_part(k, emb, n_draft, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "drafter graphs failed to capture; falling back to direct launches");
            }
        }
        if (g && cudaGraphLaunch(g, stream) == cudaSuccess) return;
        (void) cudaGetLastError();
        graphs_on_ = false;
    }
    draft_part(k, emb, n_draft, stream, head_ok);
}

bool QfnDflash2::draft_launch(int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream, std::string& err,
                              float temp, uint64_t seed) {
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }

    const int B = block_size_;  // 8
    const int D1 = B - 1;
    const int H = hidden_size_;

    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    h_tok_[0] = anchor;
    for (int i = 0; i < B; ++i) {
        const int32_t p = (int32_t) (pos + i);
        h_pos_[i * 3 + 0] = p;
        h_pos_[i * 3 + 1] = p;
        h_pos_[i * 3 + 2] = p;
    }

    cudaMemcpyAsync(d_tok_, h_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_pos_, h_pos_, (size_t) B * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_x_ + H, d_mask_x_, (size_t) D1 * (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, stream);

    // Overlap commit_verify's K/V ring writes layer-by-layer unless the ring cells overlap (#1490).
    bool forked = commit_pending_;
    if (forked && !cells_apart(commit_pos0_, commit_n_, pos, B, ring_cap_)) {
        if (!join_commit(stream, err)) return false;
        forked = false;
    }

    // Run round 0 ungraphed so every kernel initializes once before CUDA graph capture (#1488).
    if (draft_graphs_.empty() && draft_rounds_ > 0) draft_graphs_.assign((size_t) n_layers_ + 1, nullptr);
    ++draft_rounds_;

    bool head_ok = true;
    for (int l = 0; l < n_layers_; ++l) {
        run_draft_part(l, emb, D1, stream, head_ok);
        const LayerWeights& L = layers_[(size_t) l];
        basalt::kernels::attn_qk_prepare(d_q_, d_k_, d_v_, L.q_norm, L.k_norm, eps_, rope_, d_pos_, B,
                                         n_head_, n_kv_, d_qo_, dk_[(size_t) l], dv_[(size_t) l], pos, stream,
                                         head_dim_, false, ring_cap_);
        if (forked) {
            if (!flush_commit_tail(l + 1, commit_stream_, true, err) ||
                cudaStreamWaitEvent(stream, commit_ev_[(size_t) l], 0) != cudaSuccess) {
                if (err.empty()) err = "dflash2: stream wait for commit layer event failed";
                return false;
            }
        }
        int64_t win = sliding_window_;
        bool block_win = false;
        if (kv_start_ > 0 && pos - kv_start_ < (int64_t) sliding_window_ - 1) {
            win = std::max<int64_t>(1, pos - kv_start_ + 1);
            block_win = true;
        }
        basalt::kernels::gqa_window_attn(d_qo_, dk_[(size_t) l], dv_[(size_t) l], n_head_, n_kv_, head_dim_,
                                         pos, B, pos + B, win, ring_cap_, d_attn_scratch_, ring_cap_,
                                         d_ao_, stream, block_win, {}, is_causal_);
    }
    if (forked) {
        commit_pending_ = false;
        commit_next_l_ = 0;
    }

    const int n_draft = std::min(D1, max_drafts);
    if (n_draft <= 0) return true;

    if (head_mode_ == Dflash2Head::Listed) {
        if (ctx_rows_.busy() && cudaEventQuery(ctx_ev_) == cudaSuccess) ctx_rows_.released();
        ctx_rows_.note(anchor);
        const Dflash2CtxRows::Upload up = ctx_rows_.stage(ctx_stage_);
        if (up.spans > 0) {
            bool copy_ok = true;
            for (int s = 0; s < up.spans; ++s) {
                if (cudaMemcpyAsync(d_row_ids_ + n_base_ + up.first[s], ctx_stage_ + up.first[s],
                                    (size_t) up.n[s] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    copy_ok = false;
                    break;
                }
            }
            if (copy_ok && cudaEventRecord(ctx_ev_, stream) == cudaSuccess) ctx_rows_.sent(up);
            else ctx_rows_.released();
        }
    }

    run_draft_part(n_layers_, emb, n_draft, stream, head_ok);
    if (!head_ok) {
        err = head_mode_ == Dflash2Head::Listed
            ? "dflash2: native_q8_0_mmvq_rows unavailable for listed head"
            : "dflash2: head run_rows failed";
        return false;
    }

    basalt::kernels::CandidateDraw draw;
    draw.temperature = temp;
    draw.seed = seed;
    draw.pos0 = pos + 1;
    basalt::kernels::candidate_path(d_lp_, basalt::kernels::kLogprobStride, selector_top_k_, d_sel_h_,
                                    d_pred_, d_succ_, selector_rank_, d_tok_, n_draft,
                                    d_out_ids_, d_out_probs_, draw, stream, d_pairs_);

    cudaMemcpyAsync(h_out_ids_, d_out_ids_, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out_probs_, d_out_probs_, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
    return true;
}

bool QfnDflash2::draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err) {
    const int n_draft = std::min(block_size_ - 1, max_drafts);
    if (n_draft <= 0) return true;
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 draft sync: ") + cudaGetErrorString(e);
        return false;
    }
    std::memcpy(out_ids, h_out_ids_, (size_t) n_draft * sizeof(int32_t));
    std::memcpy(out_probs, h_out_probs_, (size_t) n_draft * sizeof(float));
    return true;
>>>>>>> acff6e580 (qwen4exp: add DFlash2 block-diffusion drafter and converter)
}

bool QfnDflash2::draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
                       cudaStream_t stream, std::string& err, float temp, uint64_t seed) {
    return draft_launch(anchor, pos, max_drafts, stream, err, temp, seed) &&
           draft_wait(max_drafts, out_ids, out_probs, stream, err);
}

}  // namespace basalt::core
