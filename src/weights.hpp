#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace ink2 {

// Inkling-2-Mini-MTPLX-Optimized-Quality (Looped 24 physical -> 48 visits)
static constexpr uint32_t H = 2304;
static constexpr uint32_t N_PHYS_LAYERS = 24;
static constexpr uint32_t N_VISITS = 48;
static constexpr uint32_t LOOP_START = 6;
static constexpr uint32_t LOOP_END = 18;
static constexpr uint32_t LOOP_LEN = LOOP_END - LOOP_START; // 12
static constexpr uint32_t LOOP_PASSES = 3;
static constexpr uint32_t GATE_RANK = 64;

static constexpr uint32_t HQ = 24;
static constexpr uint32_t HKV = 8;
static constexpr uint32_t GQA = 3;
static constexpr uint32_t HD = 128;
static constexpr uint32_t D_REL = 16;
static constexpr uint32_t REL_EXT = 1024;
static constexpr uint32_t SWA_WIN = 1024;
static constexpr uint32_t SWA_RING = 9216; // >= MAX_M(4096) + SWA_WIN(1024) -> collision-free 4K prefill!
static constexpr uint32_t N_EXPERTS = 128;
static constexpr uint32_t TOP_K = 8;
static constexpr uint32_t INTER = 1152;
static constexpr uint32_t VOCAB_PAD = 201024;
static constexpr uint32_t VOCAB = 200058;
static constexpr uint32_t ATTN_RES_BLOCK = 6;

// Bundled 3-Layer Block-8 DSpark Drafter (mtp.safetensors)
static constexpr uint32_t DSP_LAYERS = 3;
static constexpr uint32_t DSP_INTER = 9216;
static constexpr uint32_t DSP_BLOCK = 8;
static constexpr uint32_t DSP_RANK = 256;
static constexpr uint32_t DSP_N_TAPS = 4;
static constexpr uint32_t DSP_TAPS[4] = {5, 23, 41, 48};

// External 5-Layer Block-8 DFlash2 Drafter (incoai / @grantoverton NVFP4)
static constexpr uint32_t DF2_LAYERS  = 5;
static constexpr uint32_t DF2_HQ      = 32;
static constexpr uint32_t DF2_HKV     = 8;
static constexpr uint32_t DF2_INTER   = 6912;
static constexpr uint32_t DF2_BLOCK   = 8;
static constexpr uint32_t DF2_RING    = 2176;
static constexpr uint32_t DF2_WIN     = 2048;
static constexpr uint32_t DF2_GROUPS  = 144;
static constexpr uint32_t DF2_RANK    = 256;
static constexpr uint32_t DF2_TOPK    = 16;
static constexpr uint32_t DF2_MASK_ID = 200056;
static constexpr uint32_t DF2_SHORTLIST_V = 32768;

static constexpr uint32_t VISIT_ORDER[N_VISITS] = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

struct CopyJob {
    std::string file_path;
    uint64_t file_offset;
    uint64_t nbytes;
    uint8_t* dst;
};

struct ControllerWeights {
    ergo::Slice down_w;    // [64, 4608] BF16
    ergo::Slice forget_wt; // transposed [64, 2304] BF16 for 100% coalesced reads!
    ergo::Slice gain_wt;   // transposed [64, 2304] BF16
};

struct LayerWeights {
    bool is_global = false;
    bool is_looped = false;
    bool is_mxfp8 = false;

    // AttnRes queries (in shared arena)
    ergo::Slice attn_query; // F32 [2304] (local l>0) or [3, 2304] (global)
    ergo::Slice mlp_query;  // F32 [2304]

    // Norms
    ergo::Slice attn_norm;    // local only
    ergo::Slice q_input_norm; // global only
    ergo::Slice k_input_norm; // global only
    ergo::Slice v_input_norm; // global only
    ergo::Slice mlp_norm;

    // Stacked attention projections
    // Non-looped local (0..4, 18..22): in_proj [8600, 2304] (q:3072, k:1024, v:1024, r:384, gate:3072, sink:24)
    // Looped local (6..10, 12..16):    q_proj [6552, 2304], k_proj [1024, 2304], v_proj [1024, 2304]
    // Global (5, 11, 17, 23):          q_proj [6552, 2304], k_proj [1056, 2304], v_proj [1056, 2304]
    ergo::Slice in_proj;
    ergo::Slice q_proj;
    ergo::Slice k_proj;
    ergo::Slice v_proj;
    ergo::Slice o_proj; // [2304, 3072] BF16

    // Convs & attention params
    ergo::Slice k_sconv;    // local: [1024, 4] BF16; global: static_w [4, 1024] BF16
    ergo::Slice v_sconv;    // local: [1024, 4] BF16; global: static_w [4, 1024] BF16
    ergo::Slice attn_sconv; // [2304, 4] BF16
    ergo::Slice mlp_sconv;  // [2304, 4] BF16
    ergo::Slice q_scale;    // [24, 128] BF16
    ergo::Slice r_scale;    // [24, 16] BF16
    ergo::Slice rel_proj;   // transposed [1024, 16] BF16

    // Looped-core controllers (l in 6..17): 0=attn, 1=k, 2=v, 3=mlp
    ControllerWeights ctrl[4];

    // MoE (128 experts, top-8, INTER=1152)
    ergo::Slice router_w; // [128, 2304] BF16
    ergo::Slice router_b; // [128] F32
    ergo::Slice w13_w;    // NVFP4: U8 [128, 2304, 1152] | MXFP8: U8 [128, 2304, 2304]
    ergo::Slice w13_s;    // NVFP4: U8 [128, 2304, 144]  | MXFP8: U8 [128, 2304, 72]
    ergo::Slice w2_w;     // NVFP4: U8 [128, 2304, 576]  | MXFP8: U8 [128, 2304, 1152]
    ergo::Slice w2_s;     // NVFP4: U8 [128, 2304, 72]   | MXFP8: U8 [128, 2304, 36]
    ergo::Slice phi13;    // NVFP4 only: F32 [128]
    ergo::Slice phi2;     // NVFP4 only: F32 [128]
};

struct Q4Mat {
    ergo::Slice w; // [N, K/8] u32
    ergo::Slice s; // [N, K/64] bf16
    ergo::Slice b; // [N, K/64] bf16
};

struct DSparkLayerWeights {
    ergo::Slice dflare_norm;
    ergo::Slice input_layernorm;
    ergo::Slice post_attention_layernorm;
    ergo::Slice qkv_blk;    // [5120, 2304] BF16 (q:3072, k:1024, v:1024)
    ergo::Slice kv_ctx;     // [2048, 2304] BF16 (k_ctx:1024, v_ctx:1024)
    ergo::Slice o_proj;     // [2304, 3072] BF16
    ergo::Slice q_norm;     // [128] BF16
    ergo::Slice k_norm;     // [128] BF16
    ergo::Slice k_norm_ctx; // [128] BF16
    ergo::Slice gate_proj;  // [9216, 2304] BF16
    ergo::Slice up_proj;    // [9216, 2304] BF16
    ergo::Slice down_proj;  // [2304, 9216] BF16
    // Runtime Q4_G64 copies for ultra-fast lossless draft proposals (~4x faster!)
    Q4Mat q4_qkv_blk;
    Q4Mat q4_o_proj;
    Q4Mat q4_gate_proj;
    Q4Mat q4_up_proj;
    Q4Mat q4_down_proj;
};

struct DSparkWeights {
    bool loaded = false;
    ergo::Slice alpha[4];      // F32 [4] each (0..2 layers, 3 markov_head)
    DSparkLayerWeights layers[DSP_LAYERS];
    ergo::Slice norm;          // [2304] BF16
    ergo::Slice mask_embed;    // [2304] BF16
    ergo::Slice mk_dflare_norm;// [2304] BF16
    ergo::Slice mk_w1;         // [201024, 256] BF16
    ergo::Slice mk_rnn_w;      // [768, 5120] BF16
    ergo::Slice mk_rnn_w_sm;   // [768, 512] BF16
    ergo::Slice mk_rnn_w_y;    // [768, 2304] BF16
    ergo::Slice mk_rnn_w_f;    // [768, 2304] BF16
    ergo::Slice mk_rnn_b;      // [768] BF16
    ergo::Slice fold_w_t;      // [256, 200058] BF16
    ergo::Slice fold_w_q8;     // [256, 200058] INT8 (51.2 MB)
    ergo::Slice fold_w_sc;     // [256] F32 per-row scale (Q8)
    ergo::Slice fold_w_q4;     // [128, 200058] packed 2x4-bit (25.6 MB < 48 MB M5 Max SLC!)
    ergo::Slice fold_w_q4_sc;  // [256] F32 per-row scale (Q4)
    ergo::Slice fold_b;        // [200058] BF16
    // Runtime Q4_G64 copy of unembed[:200058] for ultra-fast draft base logits (100% lossless!)
    ergo::Slice q4_unembed_w;  // [200058, 288] u32
    ergo::Slice q4_unembed_s;  // [200058, 36] bf16
    ergo::Slice q4_unembed_b;  // [200058, 36] bf16
};

struct DFlash2LayerWeights {
    ergo::Slice input_layernorm;          // [2304] BF16
    ergo::Slice post_attention_layernorm; // [2304] BF16
    ergo::Slice q_norm;                   // [128] BF16
    ergo::Slice k_norm;                   // [128] BF16
    ergo::Slice attn_conv_base;           // [2, 2, 2304] BF16
    ergo::Slice attn_conv_proj;           // [576, 2304] BF16
    ergo::Slice mlp_conv_base;            // [2, 2, 2304] BF16
    ergo::Slice mlp_conv_proj;            // [576, 2304] BF16
    Q4Mat qkv_proj;                       // stacked [6144, 2304] (q:4096 | k:1024 | v:1024)
    Q4Mat o_proj;                         // [2304, 4096]
    Q4Mat gate_up_proj;                   // stacked [13824, 2304] (gate:6912 | up:6912)
    Q4Mat down_proj;                      // [2304, 6912]
};

struct DFlash2Weights {
    bool loaded = false;
    bool has_shortlist = false;
    uint32_t shortlist_v = 0;
    std::string dir;
    ergo::Slice hidden_norm;              // [2304] BF16
    ergo::Slice norm;                     // [2304] BF16
    Q4Mat fc;                             // [2304, 9216]
    Q4Mat hidden_proj;                    // [256, 2304]
    ergo::Slice pred_cb_w;                // [201024, 128] U8 (NVFP4)
    ergo::Slice pred_cb_s;                // [201024, 16] F8_E4M3
    float pred_global = 1.0f;
    ergo::Slice succ_cb_w;                // [201024, 128] U8 (NVFP4)
    ergo::Slice succ_cb_s;                // [201024, 16] F8_E4M3
    float succ_global = 1.0f;
    DFlash2LayerWeights layers[DF2_LAYERS];
    // Optional 32K shortlist gathered from q4_unembed (42.5 MB -> 100% SLC-resident!)
    ergo::Slice vocab_map;                // [32768] U32
    Q4Mat q4_unembed_32k;                 // [32768, 2304]
};

class ModelWeights {
public:
    MMContext* ctx = nullptr;
    std::unique_ptr<ergo::MetalArena> shared_arena;
    std::unique_ptr<ergo::MetalArena> weight_arena;
    std::unique_ptr<ergo::MetalArena> df2_arena;

    ergo::Slice embed;              // [201024, 2304] BF16
    ergo::Slice embed_norm;         // [2304] BF16
    ergo::Slice final_norm;         // [2304] BF16
    ergo::Slice output_query;       // [2304] F32
    ergo::Slice cross_pass_queries; // [12, 4, 2304] F32 (0=attn, 1=k, 2=v, 3=mlp)
    ergo::Slice unembed;            // [200058, 2304] BF16

    LayerWeights layers[N_PHYS_LAYERS];
    DSparkWeights dspark;
    DFlash2Weights dflash2;

    bool load(MMContext* c, const std::string& model_dir, bool load_dspark, MMPipeline* first_touch_pso,
              MMPipeline* q4_quant_pso) {
        ctx = c;
        ergo::SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index %s\n", model_dir.c_str());
            return false;
        }

        // Single unified pinned residency arena (~18.9 GiB < 96 GiB M5 Max maxWS -> ZERO bank switching, ZERO tail waste!)
        shared_arena = std::make_unique<ergo::MetalArena>(ctx, 960ull << 20, 960ull << 20, false, false);
        weight_arena = std::make_unique<ergo::MetalArena>(ctx, 2ull << 30, 18432ull << 20, false, false);

        std::vector<CopyJob> jobs;
        jobs.reserve(4096);

        auto req = [&](const std::string& name) -> const ergo::TensorInfo& {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] FATAL: missing tensor %s\n", name.c_str());
                std::abort();
            }
            return it->second;
        };
        auto alloc_copy = [&](ergo::MetalArena& arena, const std::string& name, size_t max_bytes = 0) -> ergo::Slice {
            const auto& ti = req(name);
            size_t nb = (max_bytes > 0 && max_bytes < ti.nbytes) ? max_bytes : ti.nbytes;
            auto sl = arena.alloc(nb);
            jobs.push_back({ti.file_path, ti.file_offset, nb, (uint8_t*)sl.cpu_ptr});
            return sl;
        };
        auto alloc_stack = [&](ergo::MetalArena& arena, const std::vector<std::string>& names) -> ergo::Slice {
            size_t total = 0;
            for (const auto& n : names) total += req(n).nbytes;
            auto sl = arena.alloc(total);
            size_t off = 0;
            for (const auto& n : names) {
                const auto& ti = req(n);
                jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr + off});
                off += ti.nbytes;
            }
            return sl;
        };

        // 1. Shared trunk tensors
        embed        = alloc_copy(*shared_arena, "model.llm.embed.weight");
        embed_norm   = alloc_copy(*shared_arena, "model.llm.embed_norm.weight");
        final_norm   = alloc_copy(*shared_arena, "model.llm.norm.weight");
        output_query = alloc_copy(*shared_arena, "model.llm.attn_res.output_query");

        // Cross-pass queries: combine main [12, 2, H] + kv [12, 2, H] -> [12, 4, H] F32
        cross_pass_queries = shared_arena->alloc((size_t)LOOP_LEN * 4u * H * sizeof(float));
        std::vector<float> cp_main_host((size_t)LOOP_LEN * 2u * H);
        std::vector<float> cp_kv_host((size_t)LOOP_LEN * 2u * H);
        {
            const auto& tm = req("model.llm.middle_cycle_cross_pass_queries");
            const auto& tk = req("model.llm.middle_cycle_cross_pass_kv_queries");
            jobs.push_back({tm.file_path, tm.file_offset, tm.nbytes, (uint8_t*)cp_main_host.data()});
            jobs.push_back({tk.file_path, tk.file_offset, tk.nbytes, (uint8_t*)cp_kv_host.data()});
        }

        for (uint32_t l = 0; l < N_PHYS_LAYERS; ++l) {
            if (l > 0) {
                layers[l].attn_query = alloc_copy(*shared_arena, "model.llm.attn_res.attn_queries." + std::to_string(l - 1));
            }
            layers[l].mlp_query = alloc_copy(*shared_arena, "model.llm.attn_res.mlp_queries." + std::to_string(l));
        }

        // 2. Physical layers 0..23
        struct PhiJob {
            std::string amax_k, denom_k;
            float* dst;
        };
        std::vector<PhiJob> phi_jobs;
        static const char* ctrl_names[4] = {"attn", "k", "v", "mlp"};

        for (uint32_t l = 0; l < N_PHYS_LAYERS; ++l) {
            auto& lw = layers[l];
            lw.is_global = ((l + 1u) % 6u == 0u);
            lw.is_looped = (l >= LOOP_START && l < LOOP_END);
            std::string pre = "model.llm.layers." + std::to_string(l) + ".";
            lw.is_mxfp8 = (idx.tensors.find(pre + "mlp.experts.w13_weight_amax") == idx.tensors.end());

            if (!lw.is_global && !lw.is_looped) {
                lw.attn_norm = alloc_copy(*weight_arena, pre + "attn_norm.weight");
                lw.in_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wq_du.weight",
                    pre + "attn.wk_dv.weight",
                    pre + "attn.wv_dv.weight",
                    pre + "attn.wr_du.weight",
                    pre + "attn.gate_attn.weight",
                    pre + "attn.attn_sink_proj.weight"
                });
                lw.k_sconv = alloc_copy(*weight_arena, pre + "attn.k_sconv.weight");
                lw.v_sconv = alloc_copy(*weight_arena, pre + "attn.v_sconv.weight");
            } else if (!lw.is_global && lw.is_looped) {
                // Looped local: separate q_proj / k_proj / v_proj because Passes 2 & 3 apply distinct q/k/v controllers!
                lw.attn_norm = alloc_copy(*weight_arena, pre + "attn_norm.weight");
                lw.q_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wq_du.weight",
                    pre + "attn.wr_du.weight",
                    pre + "attn.gate_attn.weight",
                    pre + "attn.attn_sink_proj.weight"
                });
                lw.k_proj = alloc_copy(*weight_arena, pre + "attn.wk_dv.weight");
                lw.v_proj = alloc_copy(*weight_arena, pre + "attn.wv_dv.weight");
                lw.k_sconv = alloc_copy(*weight_arena, pre + "attn.k_sconv.weight");
                lw.v_sconv = alloc_copy(*weight_arena, pre + "attn.v_sconv.weight");
            } else {
                lw.q_input_norm = alloc_copy(*weight_arena, pre + "q_input_norm.weight");
                lw.k_input_norm = alloc_copy(*weight_arena, pre + "k_input_norm.weight");
                lw.v_input_norm = alloc_copy(*weight_arena, pre + "v_input_norm.weight");
                lw.q_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wq_du.weight",
                    pre + "attn.wr_du.weight",
                    pre + "attn.gate_attn.weight",
                    pre + "attn.attn_sink_proj.weight"
                });
                lw.k_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wk_dv.weight",
                    pre + "attn.k_sconv.weight_proj"
                });
                lw.v_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wv_dv.weight",
                    pre + "attn.v_sconv.weight_proj"
                });
                lw.k_sconv = alloc_copy(*weight_arena, pre + "attn.k_sconv.static_w");
                lw.v_sconv = alloc_copy(*weight_arena, pre + "attn.v_sconv.static_w");
            }
            lw.o_proj     = alloc_copy(*weight_arena, pre + "attn.wo_ud.weight");
            lw.q_scale    = alloc_copy(*weight_arena, pre + "attn.q_l2_clip.scale");
            lw.r_scale    = alloc_copy(*weight_arena, pre + "attn.rel_l2_clip.scale");
            lw.rel_proj   = alloc_copy(*weight_arena, pre + "attn.rel_logits_proj.proj");
            lw.attn_sconv = alloc_copy(*weight_arena, pre + "attn_sconv.weight");
            lw.mlp_sconv  = alloc_copy(*weight_arena, pre + "mlp_sconv.weight");
            lw.mlp_norm   = alloc_copy(*weight_arena, pre + "mlp_norm.weight");

            if (lw.is_looped) {
                for (uint32_t ci = 0; ci < 4u; ++ci) {
                    std::string cp = pre + "controllers." + ctrl_names[ci] + ".";
                    lw.ctrl[ci].down_w    = alloc_copy(*weight_arena, cp + "down_weight");
                    lw.ctrl[ci].forget_wt = alloc_copy(*weight_arena, cp + "forget_weight");
                    lw.ctrl[ci].gain_wt   = alloc_copy(*weight_arena, cp + "gain_weight");
                }
            }

            lw.router_w   = alloc_copy(*weight_arena, pre + "mlp.gate.weight");
            lw.router_b   = alloc_copy(*weight_arena, pre + "mlp.gate.bias");
            lw.w13_w      = alloc_copy(*weight_arena, pre + "mlp.experts.w13_weight");
            lw.w13_s      = alloc_copy(*weight_arena, pre + "mlp.experts.w13_weight_scale");
            lw.w2_w       = alloc_copy(*weight_arena, pre + "mlp.experts.w2_weight");
            lw.w2_s       = alloc_copy(*weight_arena, pre + "mlp.experts.w2_weight_scale");

            if (!lw.is_mxfp8) {
                lw.phi13 = weight_arena->alloc(N_EXPERTS * sizeof(float));
                lw.phi2  = weight_arena->alloc(N_EXPERTS * sizeof(float));
                phi_jobs.push_back({pre + "mlp.experts.w13_weight_amax",
                                    pre + "mlp.experts.w13_weight_outer_scale_denominator",
                                    (float*)lw.phi13.cpu_ptr});
                phi_jobs.push_back({pre + "mlp.experts.w2_weight_amax",
                                    pre + "mlp.experts.w2_weight_outer_scale_denominator",
                                    (float*)lw.phi2.cpu_ptr});
            }
        }
        // Slice unembed to unpadded vocab (200058 rows x 2304 BF16)
        unembed = alloc_copy(*weight_arena, "model.llm.unembed.weight", (size_t)VOCAB * H * 2ull);

        // 3. Bundled DSpark (mtp.safetensors)
        ergo::SafetensorsIndex mtp_idx;
        std::string mtp_path = model_dir + "/mtp.safetensors";
        bool has_mtp = load_dspark && (::access(mtp_path.c_str(), R_OK) == 0) && mtp_idx.parse_shard_header(mtp_path);
        std::vector<uint16_t> fuse_w_host;
        std::vector<uint16_t> hidden_out_w_host;
        std::vector<uint16_t> hidden_out_b_host;

        if (has_mtp) {
            auto mreq = [&](const std::string& name) -> const ergo::TensorInfo& {
                auto it = mtp_idx.tensors.find(name);
                if (it == mtp_idx.tensors.end()) {
                    fprintf(stderr, "[weights] FATAL: missing mtp tensor %s\n", name.c_str());
                    std::abort();
                }
                return it->second;
            };
            auto malloc_copy = [&](const std::string& name) -> ergo::Slice {
                const auto& ti = mreq(name);
                auto sl = weight_arena->alloc(ti.nbytes);
                jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr});
                return sl;
            };
            auto malloc_stack = [&](const std::vector<std::string>& names) -> ergo::Slice {
                size_t total = 0;
                for (const auto& n : names) total += mreq(n).nbytes;
                auto sl = weight_arena->alloc(total);
                size_t off = 0;
                for (const auto& n : names) {
                    const auto& ti = mreq(n);
                    jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr + off});
                    off += ti.nbytes;
                }
                return sl;
            };

            for (uint32_t f = 0; f < 4; ++f) dspark.alpha[f] = weight_arena->alloc(DSP_N_TAPS * sizeof(float));
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                std::string p = "layers." + std::to_string(dl) + ".";
                auto& lw = dspark.layers[dl];
                lw.dflare_norm              = malloc_copy(p + "dflare_norm.weight");
                lw.input_layernorm          = malloc_copy(p + "input_layernorm.weight");
                lw.post_attention_layernorm = malloc_copy(p + "post_attention_layernorm.weight");
                lw.qkv_blk = malloc_stack({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
                lw.kv_ctx  = malloc_stack({p + "self_attn.k_proj_ctx.weight", p + "self_attn.v_proj_ctx.weight"});
                lw.o_proj     = malloc_copy(p + "self_attn.o_proj.weight");
                lw.q_norm     = malloc_copy(p + "self_attn.q_norm.weight");
                lw.k_norm     = malloc_copy(p + "self_attn.k_norm.weight");
                lw.k_norm_ctx = malloc_copy(p + "self_attn.k_norm_ctx.weight");
                lw.gate_proj  = malloc_copy(p + "mlp.gate_proj.weight");
                lw.up_proj    = malloc_copy(p + "mlp.up_proj.weight");
                lw.down_proj  = malloc_copy(p + "mlp.down_proj.weight");
                auto alloc_q4 = [&](uint32_t N, uint32_t K) -> Q4Mat {
                    Q4Mat q;
                    q.w = weight_arena->alloc((size_t)N * (K / 8u) * sizeof(uint32_t));
                    q.s = weight_arena->alloc((size_t)N * (K / 64u) * 2ull);
                    q.b = weight_arena->alloc((size_t)N * (K / 64u) * 2ull);
                    return q;
                };
                lw.q4_qkv_blk   = alloc_q4(5120u, H);
                lw.q4_o_proj    = alloc_q4(H, 3072u);
                lw.q4_gate_proj = alloc_q4(DSP_INTER, H);
                lw.q4_up_proj   = alloc_q4(DSP_INTER, H);
                lw.q4_down_proj = alloc_q4(H, DSP_INTER);
            }
            dspark.norm           = malloc_copy("norm.weight");
            dspark.mask_embed     = malloc_copy("mask_embed");
            dspark.mk_dflare_norm = malloc_copy("markov_head.dflare_norm.weight");
            dspark.mk_w1          = malloc_copy("markov_head.markov_w1.weight");
            dspark.mk_rnn_w       = malloc_copy("markov_head.rnn_proj.weight");
            dspark.mk_rnn_w_sm    = weight_arena->alloc(768ull * 512ull * 2ull);
            dspark.mk_rnn_w_y     = weight_arena->alloc(768ull * H * 2ull);
            dspark.mk_rnn_w_f     = weight_arena->alloc(768ull * H * 2ull);
            dspark.mk_rnn_b       = malloc_copy("markov_head.rnn_proj.bias");
            dspark.fold_w_t       = weight_arena->alloc((size_t)DSP_RANK * VOCAB * 2ull);
            dspark.fold_w_q8      = weight_arena->alloc((size_t)DSP_RANK * VOCAB);
            dspark.fold_w_sc      = weight_arena->alloc((size_t)DSP_RANK * sizeof(float));
            dspark.fold_w_q4      = weight_arena->alloc((size_t)(DSP_RANK / 2u) * VOCAB);
            dspark.fold_w_q4_sc   = weight_arena->alloc((size_t)DSP_RANK * sizeof(float));
            dspark.fold_b         = weight_arena->alloc((size_t)VOCAB * 2ull);
            dspark.q4_unembed_w   = weight_arena->alloc((size_t)VOCAB * (H / 8u) * sizeof(uint32_t));
            dspark.q4_unembed_s   = weight_arena->alloc((size_t)VOCAB * (H / 64u) * 2ull);
            dspark.q4_unembed_b   = weight_arena->alloc((size_t)VOCAB * (H / 64u) * 2ull);

            auto read_host = [&](const std::string& name, std::vector<uint16_t>& vec) {
                const auto& ti = mreq(name);
                vec.resize(ti.nbytes / 2);
                int fd = ::open(ti.file_path.c_str(), O_RDONLY);
                ::pread(fd, vec.data(), ti.nbytes, (off_t)ti.file_offset);
                ::close(fd);
            };
            read_host("fuse_weight", fuse_w_host);
            read_host("markov_head.hidden_out.weight", hidden_out_w_host); // [2304, 256]
            read_host("markov_head.hidden_out.bias", hidden_out_b_host);   // [2304]
            dspark.loaded = true;
        }

        // 4. Commit residency & GPU first-touch BEFORE CPU pread!
        shared_arena->commit_and_first_touch(first_touch_pso);
        weight_arena->commit_and_first_touch(first_touch_pso);

        // 5. Parallel Direct-DMA (F_NOCACHE + F_RDAHEAD=0) pread sharded across 8 threads (even for 1 giant shard!)
        std::sort(jobs.begin(), jobs.end(), [](const CopyJob& a, const CopyJob& b) {
            if (a.file_path != b.file_path) return a.file_path < b.file_path;
            return a.file_offset < b.file_offset;
        });
        uint64_t total_bytes = 0;
        for (const auto& j : jobs) total_bytes += j.nbytes;

        const int n_threads = 8;
        std::atomic<size_t> next_job{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                ergo::SafetensorsIndex::AlignedBounce bounce;
                std::unordered_map<std::string, int> fds;
                while (true) {
                    size_t ji = next_job.fetch_add(1);
                    if (ji >= jobs.size()) break;
                    const auto& j = jobs[ji];
                    auto it = fds.find(j.file_path);
                    int fd;
                    if (it == fds.end()) {
                        fd = ::open(j.file_path.c_str(), O_RDONLY);
                        if (fd < 0) {
                            fprintf(stderr, "[weights] open failed: %s\n", j.file_path.c_str());
                            std::abort();
                        }
                        ergo::SafetensorsIndex::configure_direct_io(fd);
                        fds[j.file_path] = fd;
                    } else {
                        fd = it->second;
                    }
                    if (!ergo::SafetensorsIndex::pread_exact(fd, j.dst, j.nbytes, j.file_offset, bounce)) {
                        fprintf(stderr, "[weights] pread failed: %s off=%llu nb=%llu\n",
                                j.file_path.c_str(), (unsigned long long)j.file_offset, (unsigned long long)j.nbytes);
                        std::abort();
                    }
                }
                for (auto& kv : fds) ::close(kv.second);
            });
        }
        for (auto& th : workers) th.join();

        // 6. Assemble cross_pass_queries [12, 4, H] = [main[:, 0], kv[:, 0], kv[:, 1], main[:, 1]]
        {
            float* dst = (float*)cross_pass_queries.cpu_ptr;
            for (uint32_t i = 0; i < LOOP_LEN; ++i) {
                std::memcpy(dst + ((size_t)i * 4u + 0u) * H, cp_main_host.data() + ((size_t)i * 2u + 0u) * H, H * sizeof(float));
                std::memcpy(dst + ((size_t)i * 4u + 1u) * H, cp_kv_host.data()   + ((size_t)i * 2u + 0u) * H, H * sizeof(float));
                std::memcpy(dst + ((size_t)i * 4u + 2u) * H, cp_kv_host.data()   + ((size_t)i * 2u + 1u) * H, H * sizeof(float));
                std::memcpy(dst + ((size_t)i * 4u + 3u) * H, cp_main_host.data() + ((size_t)i * 2u + 1u) * H, H * sizeof(float));
            }
        }

        // 7. Transpose rel_proj [16, 1024] -> [1024, 16] AND controller forget/gain [2304, 64] -> [64, 2304]!
        {
            std::vector<uint16_t> tmp_rel(D_REL * REL_EXT);
            std::vector<uint16_t> tmp_ctrl(H * GATE_RANK);
            for (uint32_t l = 0; l < N_PHYS_LAYERS; ++l) {
                uint16_t* rp = (uint16_t*)layers[l].rel_proj.cpu_ptr;
                std::memcpy(tmp_rel.data(), rp, tmp_rel.size() * 2u);
                for (uint32_t d = 0; d < REL_EXT; ++d) {
                    for (uint32_t j = 0; j < D_REL; ++j) rp[d * D_REL + j] = tmp_rel[j * REL_EXT + d];
                }
                if (layers[l].is_looped) {
                    for (uint32_t ci = 0; ci < 4u; ++ci) {
                        for (auto* sl : {&layers[l].ctrl[ci].forget_wt, &layers[l].ctrl[ci].gain_wt}) {
                            uint16_t* p = (uint16_t*)sl->cpu_ptr;
                            std::memcpy(tmp_ctrl.data(), p, tmp_ctrl.size() * 2u);
                            for (uint32_t r = 0; r < GATE_RANK; ++r) {
                                for (uint32_t d = 0; d < H; ++d) p[r * H + d] = tmp_ctrl[d * GATE_RANK + r];
                            }
                        }
                    }
                }
            }
        }

        // 8. Compute NVFP4 phi[128] = amax / denom
        for (const auto& pj : phi_jobs) {
            const auto& ta = req(pj.amax_k);
            const auto& td = req(pj.denom_k);
            float amax[N_EXPERTS], denom = 2688.0f;
            int fd = ::open(ta.file_path.c_str(), O_RDONLY);
            ::pread(fd, amax, sizeof(amax), (off_t)ta.file_offset);
            ::pread(fd, &denom, sizeof(float), (off_t)td.file_offset);
            ::close(fd);
            float inv_d = 1.0f / denom;
            for (uint32_t e = 0; e < N_EXPERTS; ++e) pj.dst[e] = amax[e] * inv_d;
        }

        // 9. Compute DSpark alphas, fold_w_t & fold_b (Accelerate BLAS), and Q4 draft layers + LM head!
        if (dspark.loaded) {
            for (uint32_t f = 0; f < 4u; ++f) {
                float s[DSP_N_TAPS], mx = -1e30f;
                for (uint32_t j = 0; j < DSP_N_TAPS; ++j) {
                    s[j] = bf16_to_f32(fuse_w_host[f * DSP_N_TAPS + j]);
                    mx = std::max(mx, s[j]);
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j < DSP_N_TAPS; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
                float* dst = (float*)dspark.alpha[f].cpu_ptr;
                for (uint32_t j = 0; j < DSP_N_TAPS; ++j) dst[j] = bf16_to_f32(f32_to_bf16(s[j] / sum));
            }

            // Split mk_rnn_w [768, 5120] into contiguous [768, 512], [768, 2304], [768, 2304]
            {
                const uint16_t* src = (const uint16_t*)dspark.mk_rnn_w.cpu_ptr;
                uint16_t* d_sm = (uint16_t*)dspark.mk_rnn_w_sm.cpu_ptr;
                uint16_t* d_y  = (uint16_t*)dspark.mk_rnn_w_y.cpu_ptr;
                uint16_t* d_f  = (uint16_t*)dspark.mk_rnn_w_f.cpu_ptr;
                for (uint32_t r = 0; r < 768u; ++r) {
                    const uint16_t* row = src + (size_t)r * 5120u;
                    std::memcpy(d_sm + (size_t)r * 512u, row, 512u * 2u);
                    std::memcpy(d_y  + (size_t)r * H,    row + 512u, H * 2u);
                    std::memcpy(d_f  + (size_t)r * H,    row + 512u + H, H * 2u);
                }
            }

            // Fold unembed[:VOCAB, H] @ hidden_out.weight [H, 256] -> fold_w_t [256, VOCAB] BF16
            std::vector<float> proj_f32((size_t)H * DSP_RANK);
            for (size_t i = 0; i < (size_t)H * DSP_RANK; ++i) proj_f32[i] = bf16_to_f32(hidden_out_w_host[i]);
            std::vector<float> bias_f32(H);
            for (size_t i = 0; i < H; ++i) bias_f32[i] = bf16_to_f32(hidden_out_b_host[i]);

            const uint16_t* unemb = (const uint16_t*)unembed.cpu_ptr;
            uint16_t* fw_t = (uint16_t*)dspark.fold_w_t.cpu_ptr;
            uint16_t* fb   = (uint16_t*)dspark.fold_b.cpu_ptr;

            constexpr uint32_t CHUNK = 8192;
            std::vector<float> head_f32((size_t)CHUNK * H);
            std::vector<float> out_w((size_t)CHUNK * DSP_RANK);
            std::vector<float> out_b(CHUNK);

            for (uint32_t v0 = 0; v0 < VOCAB; v0 += CHUNK) {
                uint32_t vc = std::min(CHUNK, VOCAB - v0);
                for (uint32_t i = 0; i < vc; ++i) {
                    const uint16_t* src = unemb + (size_t)(v0 + i) * H;
                    float* dst = head_f32.data() + (size_t)i * H;
                    for (uint32_t k = 0; k < H; ++k) dst[k] = bf16_to_f32(src[k]);
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)vc, (int)DSP_RANK, (int)H,
                            1.0f, head_f32.data(), (int)H,
                            proj_f32.data(), (int)DSP_RANK,
                            0.0f, out_w.data(), (int)DSP_RANK);
                cblas_sgemv(CblasRowMajor, CblasNoTrans,
                            (int)vc, (int)H, 1.0f, head_f32.data(), (int)H,
                            bias_f32.data(), 1, 0.0f, out_b.data(), 1);
                for (uint32_t i = 0; i < vc; ++i) {
                    fb[v0 + i] = f32_to_bf16(out_b[i]);
                    for (uint32_t r = 0; r < DSP_RANK; ++r) {
                        fw_t[(size_t)r * VOCAB + (v0 + i)] = f32_to_bf16(out_w[(size_t)i * DSP_RANK + r]);
                    }
                }
            }
            // Quantize fold_w_t [256, VOCAB] -> int8 fold_w_q8 (51.2 MB) AND packed Q4 fold_w_q4 (25.6 MB < 48 MB M5 Max SLC!)
            {
                int8_t* fq8 = (int8_t*)dspark.fold_w_q8.cpu_ptr;
                float*  fsc = (float*)dspark.fold_w_sc.cpu_ptr;
                uint8_t* fq4 = (uint8_t*)dspark.fold_w_q4.cpu_ptr;
                float*  fsc4 = (float*)dspark.fold_w_q4_sc.cpu_ptr;
                std::vector<float> amax_r(DSP_RANK, 0.0f);
                for (uint32_t r = 0; r < DSP_RANK; ++r) {
                    const uint16_t* row = fw_t + (size_t)r * VOCAB;
                    float amax = 0.0f;
                    for (uint32_t v = 0; v < VOCAB; ++v) amax = std::max(amax, std::fabs(bf16_to_f32(row[v])));
                    amax_r[r] = amax;
                    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    fsc[r] = sc;
                    fsc4[r] = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                    int8_t* dst = fq8 + (size_t)r * VOCAB;
                    for (uint32_t v = 0; v < VOCAB; ++v) {
                        int q = (int)std::lrint(bf16_to_f32(row[v]) * inv);
                        dst[v] = (int8_t)std::clamp(q, -127, 127);
                    }
                }
                for (uint32_t dp = 0; dp < DSP_RANK / 2u; ++dp) {
                    const uint16_t* row0 = fw_t + (size_t)(2u * dp + 0u) * VOCAB;
                    const uint16_t* row1 = fw_t + (size_t)(2u * dp + 1u) * VOCAB;
                    float inv0 = (amax_r[2u * dp + 0u] > 0.0f) ? (7.0f / amax_r[2u * dp + 0u]) : 0.0f;
                    float inv1 = (amax_r[2u * dp + 1u] > 0.0f) ? (7.0f / amax_r[2u * dp + 1u]) : 0.0f;
                    uint8_t* dst = fq4 + (size_t)dp * VOCAB;
                    for (uint32_t v = 0; v < VOCAB; ++v) {
                        int q0 = std::clamp((int)std::lrint(bf16_to_f32(row0[v]) * inv0), -7, 7) + 7;
                        int q1 = std::clamp((int)std::lrint(bf16_to_f32(row1[v]) * inv1), -7, 7) + 7;
                        dst[v] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
                    }
                }
            }

            if (q4_quant_pso) {
                mm_residency_commit(ctx);
                struct InkQ4Params { uint32_t M, N, K, _pad; };
                MMArgTable* at = mm_argtable_create(ctx, 8);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                mm_enc_set_pipeline(ctx, q4_quant_pso);
                auto enc_q4 = [&](const ergo::Slice& src, const ergo::Slice& dw, const ergo::Slice& ds, const ergo::Slice& db, uint32_t N, uint32_t K) {
                    InkQ4Params qp{1, N, K, 0};
                    uint64_t pa = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_argtable_set_addr(at, 0, src.gpu_addr);
                    mm_argtable_set_addr(at, 1, dw.gpu_addr);
                    mm_argtable_set_addr(at, 2, ds.gpu_addr);
                    mm_argtable_set_addr(at, 3, db.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, N, K / 64u, 1, 64, 1, 1);
                };
                enc_q4(unembed, dspark.q4_unembed_w, dspark.q4_unembed_s, dspark.q4_unembed_b, VOCAB, H);
                for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                    const auto& lw = dspark.layers[dl];
                    enc_q4(lw.qkv_blk,   lw.q4_qkv_blk.w,   lw.q4_qkv_blk.s,   lw.q4_qkv_blk.b,   5120u, H);
                    enc_q4(lw.o_proj,    lw.q4_o_proj.w,    lw.q4_o_proj.s,    lw.q4_o_proj.b,    H, 3072u);
                    enc_q4(lw.gate_proj, lw.q4_gate_proj.w, lw.q4_gate_proj.s, lw.q4_gate_proj.b, DSP_INTER, H);
                    enc_q4(lw.up_proj,   lw.q4_up_proj.w,   lw.q4_up_proj.s,   lw.q4_up_proj.b,   DSP_INTER, H);
                    enc_q4(lw.down_proj, lw.q4_down_proj.w, lw.q4_down_proj.s, lw.q4_down_proj.b, H, DSP_INTER);
                }
                mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
                mm_argtable_destroy(at);
            }
        }


        // 10. Auto-detect & load optional NVFP4 DFlash2 Drafter (@grantoverton / incoai)
        if (load_dspark) {
            bool disable_df2 = false;
            if (const char* nd = std::getenv("INK_NO_DFLASH2")) disable_df2 = (std::atoi(nd) != 0);
            if (!disable_df2) {
                std::vector<std::string> cands;
                if (const char* ed = std::getenv("INK_DFLASH2_DIR"); ed && ed[0] != '\0') {
                    cands.push_back(ed);
                }
                cands.push_back(model_dir + "/dflash2");
                cands.push_back(model_dir + "/drafter");
                cands.push_back(model_dir + "/../Inkling-2-Mini-EXL3-Liberated/dflash2");
                cands.push_back(model_dir + "/../Inkling-2-Mini-DFlash2");
                std::string found_dir;
                for (const auto& cd : cands) {
                    std::string sf = cd + "/model.safetensors";
                    if (::access(sf.c_str(), R_OK) == 0) { found_dir = cd; break; }
                }
                if (!found_dir.empty()) {
                    load_dflash2_dir(found_dir);
                }
            }
        }

        fprintf(stderr, "[weights] Loaded %.2f GiB weights (shared=%.2f/%.2f GiB, main=%.2f/%.2f GiB, dspark=%s)\n",
                (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)shared_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)shared_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)weight_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)weight_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                dspark.loaded ? "ON" : "OFF");
        return true;
    }

    static float fp8_e4m3_to_f32_host(uint8_t bits) {
        uint32_t s = (bits >> 7) & 1u;
        uint32_t e = (bits >> 3) & 15u;
        uint32_t m = bits & 7u;
        if (e == 15u && m == 7u) return 0.0f; // NaN -> 0
        float val;
        if (e == 0u) {
            val = std::ldexp((float)m, -9); // subnormal: m * 2^-3 * 2^-6
        } else {
            val = std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
        }
        return s ? -val : val;
    }

    bool load_dflash2_dir(const std::string& df2_dir) {
        ergo::SafetensorsIndex didx;
        if (!didx.load_directory(df2_dir)) {
            fprintf(stderr, "[weights] DFlash2: failed to index %s\n", df2_dir.c_str());
            return false;
        }
        if (didx.tensors.find("fc.weight") == didx.tensors.end() ||
            didx.tensors.find("layers.4.mlp.down_proj.weight") == didx.tensors.end()) {
            fprintf(stderr, "[weights] DFlash2: unexpected keys in %s\n", df2_dir.c_str());
            return false;
        }

        // Dedicated 512 MiB pinned residency arena for DFlash2 (~300 MiB used)
        df2_arena = std::make_unique<ergo::MetalArena>(ctx, 512ull << 20, 512ull << 20, false, false);

        auto dreq = [&](const std::string& name) -> const ergo::TensorInfo& {
            auto it = didx.tensors.find(name);
            if (it == didx.tensors.end()) {
                fprintf(stderr, "[weights] DFlash2 FATAL: missing tensor %s\n", name.c_str());
                std::abort();
            }
            return it->second;
        };

        std::vector<CopyJob> raw_jobs;
        auto dcopy = [&](const std::string& name) -> ergo::Slice {
            const auto& ti = dreq(name);
            auto sl = df2_arena->alloc(ti.nbytes);
            raw_jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr});
            return sl;
        };
        auto dread_f32 = [&](const std::string& name) -> float {
            const auto& ti = dreq(name);
            float v = 1.0f;
            int fd = ::open(ti.file_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                ::pread(fd, &v, sizeof(float), (off_t)ti.file_offset);
                ::close(fd);
            }
            return v;
        };
        auto alloc_q4 = [&](uint32_t N, uint32_t K) -> Q4Mat {
            Q4Mat q;
            q.w = df2_arena->alloc((size_t)N * (K >> 3) * 4ull);
            q.s = df2_arena->alloc((size_t)N * (K >> 6) * 2ull);
            q.b = df2_arena->alloc((size_t)N * (K >> 6) * 2ull);
            return q;
        };

        struct Nvfp4ToQ4Job {
            std::string file_path;
            uint64_t w_off, s_off;
            uint32_t N, K;
            float global_sc;
            uint32_t* dst_w;
            uint16_t* dst_s;
            uint16_t* dst_b;
        };
        std::vector<Nvfp4ToQ4Job> q4_jobs;
        auto add_q4_job = [&](const std::string& prefix, const Q4Mat& dst, uint32_t row_off, uint32_t N, uint32_t K) {
            const auto& tw = dreq(prefix + ".weight");
            const auto& ts = dreq(prefix + ".weight_scale");
            float gsc = dread_f32(prefix + ".weight_scale_2");
            q4_jobs.push_back({
                tw.file_path, tw.file_offset, ts.file_offset, N, K, gsc,
                (uint32_t*)dst.w.cpu_ptr + (size_t)row_off * (K >> 3),
                (uint16_t*)dst.s.cpu_ptr + (size_t)row_off * (K >> 6),
                (uint16_t*)dst.b.cpu_ptr + (size_t)row_off * (K >> 6)
            });
        };

        dflash2.hidden_norm = dcopy("hidden_norm.weight");
        dflash2.norm        = dcopy("norm.weight");
        dflash2.pred_cb_w   = dcopy("candidate_selector.predecessor_codebook");
        dflash2.pred_cb_s   = dcopy("candidate_selector.predecessor_codebook_scale");
        dflash2.pred_global = dread_f32("candidate_selector.predecessor_codebook_scale_2");
        dflash2.succ_cb_w   = dcopy("candidate_selector.successor_codebook");
        dflash2.succ_cb_s   = dcopy("candidate_selector.successor_codebook_scale");
        dflash2.succ_global = dread_f32("candidate_selector.successor_codebook_scale_2");

        dflash2.fc          = alloc_q4(H, 4u * H);
        dflash2.hidden_proj = alloc_q4(DF2_RANK, H);
        add_q4_job("fc", dflash2.fc, 0, H, 4u * H);
        add_q4_job("candidate_selector.hidden_projection", dflash2.hidden_proj, 0, DF2_RANK, H);

        for (uint32_t i = 0; i < DF2_LAYERS; ++i) {
            std::string p = "layers." + std::to_string(i) + ".";
            auto& lw = dflash2.layers[i];
            lw.input_layernorm          = dcopy(p + "input_layernorm.weight");
            lw.post_attention_layernorm = dcopy(p + "post_attention_layernorm.weight");
            lw.q_norm                   = dcopy(p + "self_attn.q_norm.weight");
            lw.k_norm                   = dcopy(p + "self_attn.k_norm.weight");
            lw.attn_conv_base           = dcopy(p + "attention_conv.base_kernel");
            lw.attn_conv_proj           = dcopy(p + "attention_conv.kernel_projection.weight");
            lw.mlp_conv_base            = dcopy(p + "mlp_conv.base_kernel");
            lw.mlp_conv_proj            = dcopy(p + "mlp_conv.kernel_projection.weight");

            lw.qkv_proj     = alloc_q4(6144u, H);
            lw.o_proj       = alloc_q4(H, 4096u);
            lw.gate_up_proj = alloc_q4(2u * DF2_INTER, H);
            lw.down_proj    = alloc_q4(H, DF2_INTER);

            add_q4_job(p + "self_attn.q_proj", lw.qkv_proj, 0u, 4096u, H);
            add_q4_job(p + "self_attn.k_proj", lw.qkv_proj, 4096u, 1024u, H);
            add_q4_job(p + "self_attn.v_proj", lw.qkv_proj, 5120u, 1024u, H);
            add_q4_job(p + "self_attn.o_proj", lw.o_proj, 0u, H, 4096u);
            add_q4_job(p + "mlp.gate_proj",    lw.gate_up_proj, 0u, DF2_INTER, H);
            add_q4_job(p + "mlp.up_proj",      lw.gate_up_proj, DF2_INTER, DF2_INTER, H);
            add_q4_job(p + "mlp.down_proj",    lw.down_proj, 0u, H, DF2_INTER);
        }

        // Parallel copy of raw BF16/codebook tensors + parallel NVFP4 -> Q4_G64 packing on <= 16 threads!
        static constexpr float E2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        float e4m3_lut[256];
        for (uint32_t b = 0; b < 256u; ++b) e4m3_lut[b] = fp8_e4m3_to_f32_host((uint8_t)b);

        // Execute raw copies first (fast, ~80 MB total)
        {
            std::atomic<size_t> next_j{0};
            uint32_t nt = std::min<uint32_t>(8u, std::max<uint32_t>(1u, (uint32_t)raw_jobs.size()));
            std::vector<std::thread> ths;
            for (uint32_t t = 0; t < nt; ++t) {
                ths.emplace_back([&]() {
                    std::unordered_map<std::string, int> fds;
                    std::vector<uint8_t> bounce(4u << 20);
                    while (true) {
                        size_t ji = next_j.fetch_add(1);
                        if (ji >= raw_jobs.size()) break;
                        const auto& j = raw_jobs[ji];
                        auto it = fds.find(j.file_path);
                        int fd = (it == fds.end()) ? (fds[j.file_path] = ::open(j.file_path.c_str(), O_RDONLY)) : it->second;
                        if (fd < 0 || !ergo::SafetensorsIndex::pread_exact(fd, j.dst, j.nbytes, j.file_offset, bounce)) {
                            fprintf(stderr, "[weights] DFlash2 pread failed\n");
                            std::abort();
                        }
                    }
                    for (auto& kv : fds) if (kv.second >= 0) ::close(kv.second);
                });
            }
            for (auto& th : ths) th.join();
        }

        // Execute NVFP4 -> Q4_G64 direct decode & pack on 16 threads (zero BF16 temp buffer!)
        {
            std::atomic<size_t> next_j{0};
            uint32_t nt = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (uint32_t)q4_jobs.size()));
            std::vector<std::thread> ths;
            for (uint32_t t = 0; t < nt; ++t) {
                ths.emplace_back([&]() {
                    std::unordered_map<std::string, int> fds;
                    std::vector<uint8_t> wbuf, sbuf;
                    while (true) {
                        size_t ji = next_j.fetch_add(1);
                        if (ji >= q4_jobs.size()) break;
                        const auto& j = q4_jobs[ji];
                        auto it = fds.find(j.file_path);
                        int fd = (it == fds.end()) ? (fds[j.file_path] = ::open(j.file_path.c_str(), O_RDONLY)) : it->second;
                        size_t row_wb = j.K >> 1;
                        size_t row_sb = j.K >> 4;
                        size_t wbytes = (size_t)j.N * row_wb;
                        size_t sbytes = (size_t)j.N * row_sb;
                        wbuf.resize(wbytes);
                        sbuf.resize(sbytes);
                        if (::pread(fd, wbuf.data(), wbytes, (off_t)j.w_off) != (ssize_t)wbytes ||
                            ::pread(fd, sbuf.data(), sbytes, (off_t)j.s_off) != (ssize_t)sbytes) {
                            fprintf(stderr, "[weights] DFlash2 NVFP4 pread failed\n");
                            std::abort();
                        }
                        const uint32_t n_g64 = j.K >> 6;
                        const uint32_t w_stride = j.K >> 3;
                        const double g_f64 = (double)j.global_sc;
                        for (uint32_t r = 0; r < j.N; ++r) {
                            const uint8_t* wr = wbuf.data() + (size_t)r * row_wb;
                            const uint8_t* sr = sbuf.data() + (size_t)r * row_sb;
                            uint32_t* dw = j.dst_w + (size_t)r * w_stride;
                            uint16_t* ds = j.dst_s + (size_t)r * n_g64;
                            uint16_t* db = j.dst_b + (size_t)r * n_g64;
                            for (uint32_t g = 0; g < n_g64; ++g) {
                                float vals[64];
                                float mn = 1e30f, mx = -1e30f;
                                for (uint32_t b4 = 0; b4 < 4u; ++b4) {
                                    double sc = (double)e4m3_lut[sr[g * 4u + b4]] * g_f64;
                                    const uint8_t* cb = wr + (g * 4u + b4) * 8u;
                                    for (uint32_t bi = 0; bi < 8u; ++bi) {
                                        uint8_t byte = cb[bi];
                                        float v0 = (float)((double)E2M1[byte & 0xFu] * sc);
                                        float v1 = (float)((double)E2M1[byte >> 4]   * sc);
                                        vals[b4 * 16u + bi * 2u]      = v0;
                                        vals[b4 * 16u + bi * 2u + 1u] = v1;
                                        if (v0 < mn) mn = v0;
                                        if (v0 > mx) mx = v0;
                                        if (v1 < mn) mn = v1;
                                        if (v1 > mx) mx = v1;
                                    }
                                }
                                float sc = (mx - mn) / 15.0f;
                                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                for (uint32_t w8 = 0; w8 < 8u; ++w8) {
                                    uint32_t word = 0u;
                                    for (uint32_t j8 = 0; j8 < 8u; ++j8) {
                                        int q = (int)std::lrint((vals[w8 * 8u + j8] - mn) * inv);
                                        q = std::clamp(q, 0, 15);
                                        word |= ((uint32_t)q << (4u * j8));
                                    }
                                    dw[g * 8u + w8] = word;
                                }
                                ds[g] = f32_to_bf16(sc);
                                db[g] = f32_to_bf16(mn);
                            }
                        }
                    }
                    for (auto& kv : fds) if (kv.second >= 0) ::close(kv.second);
                });
            }
            for (auto& th : ths) th.join();
        }

        // Load optional 32K shortlist (df2-vocab-32k.u32) & gather SLC-resident Q4 unembed [32768, 2304]!
        std::string map_path = df2_dir + "/df2-vocab-32k.u32";
        if (dspark.loaded && ::access(map_path.c_str(), R_OK) == 0) {
            int fd = ::open(map_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                off_t sz = ::lseek(fd, 0, SEEK_END);
                if (sz > 0 && (sz % 4) == 0 && (size_t)(sz / 4) <= VOCAB) {
                    uint32_t sv = (uint32_t)(sz / 4);
                    dflash2.vocab_map = df2_arena->alloc((size_t)sv * 4ull);
                    if (::pread(fd, dflash2.vocab_map.cpu_ptr, (size_t)sz, 0) == sz) {
                        dflash2.q4_unembed_32k = alloc_q4(sv, H);
                        const uint32_t* vm = (const uint32_t*)dflash2.vocab_map.cpu_ptr;
                        const uint32_t* sw = (const uint32_t*)dspark.q4_unembed_w.cpu_ptr;
                        const uint16_t* ss = (const uint16_t*)dspark.q4_unembed_s.cpu_ptr;
                        const uint16_t* sb = (const uint16_t*)dspark.q4_unembed_b.cpu_ptr;
                        uint32_t* dw = (uint32_t*)dflash2.q4_unembed_32k.w.cpu_ptr;
                        uint16_t* ds = (uint16_t*)dflash2.q4_unembed_32k.s.cpu_ptr;
                        uint16_t* db = (uint16_t*)dflash2.q4_unembed_32k.b.cpu_ptr;
                        constexpr uint32_t W_STR = H >> 3;
                        constexpr uint32_t G_STR = H >> 6;
                        for (uint32_t i = 0; i < sv; ++i) {
                            uint32_t tok = std::min(vm[i], VOCAB - 1u);
                            std::memcpy(dw + (size_t)i * W_STR, sw + (size_t)tok * W_STR, W_STR * 4u);
                            std::memcpy(ds + (size_t)i * G_STR, ss + (size_t)tok * G_STR, G_STR * 2u);
                            std::memcpy(db + (size_t)i * G_STR, sb + (size_t)tok * G_STR, G_STR * 2u);
                        }
                        dflash2.has_shortlist = true;
                        dflash2.shortlist_v = sv;
                    }
                }
                ::close(fd);
            }
        }

        dflash2.loaded = true;
        dflash2.dir = df2_dir;
        fprintf(stderr, "[weights] DFlash2 loaded from %s (%.1f/%.1f MiB, 32k_shortlist=%s [%u])\n",
                df2_dir.c_str(),
                (double)df2_arena->total_allocated_bytes() / (1024.0 * 1024.0),
                (double)df2_arena->total_slab_bytes() / (1024.0 * 1024.0),
                dflash2.has_shortlist ? "ON" : "OFF", dflash2.shortlist_v);
        return true;
    }
};

} // namespace ink2
