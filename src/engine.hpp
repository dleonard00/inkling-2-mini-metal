#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace ink2 {

struct ProfileStats {
    double total_ms = 0.0;
    double bank0_ms = 0.0;
    double bank1_ms = 0.0;
    double dspark_obs_ms = 0.0;
    double dspark_prop_ms = 0.0;
    uint64_t calls = 0;
    uint64_t tokens_emitted = 0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
    uint64_t spec_cycles = 0;
    void reset() {
        total_ms = bank0_ms = bank1_ms = dspark_obs_ms = dspark_prop_ms = 0.0;
        calls = tokens_emitted = draft_proposed = draft_accepted = spec_cycles = 0;
    }
};

struct LayerDiag {
    double l2[8] = {};
    uint32_t layer_ids[8] = {0, 5, 6, 17, 18, 30, 42, 48};
};

class Inkling2Engine {
public:
    static constexpr uint32_t MAX_SLOTS = 64;
    static constexpr uint32_t LONG_SLOTS = 4;      // Move 37 R9: 4 full 32K/9216 slots (9.6 GiB) + lazy 64-slot compact pool (19 GiB) + lazy xlong global pool (up to 1M!)
    static constexpr uint32_t SWA_RING_COMPACT = 1536;
    static constexpr uint32_t GLOBAL_CTX_COMPACT = 2048;
    static constexpr uint32_t DSP_CTX_RING = 1152; // SWA_WIN(1024) + 128 headroom for single-pass prefix checkpoint
    static constexpr uint32_t BASE_GLOBAL_CTX = 32768;
    static constexpr uint32_t NATIVE_MAX_GLOBAL_CTX = 1048576; // Native Inkling-2-Mini model_max_length (1M)
    static constexpr uint32_t MAX_GLOBAL_CTX = BASE_GLOBAL_CTX;
    static constexpr uint32_t MAX_M = 8192;
    static constexpr uint32_t MAX_VERIFY_B = 128;
    static constexpr uint32_t MAX_SPLITS = 64;
    static constexpr uint32_t PART_ROW_SPLITS = 2048;
    static constexpr uint32_t TOPK_MAX_K = 64;
    static constexpr uint32_t TOPK_CHUNKS = (VOCAB + 1023u) / 1024u;
    enum KvPoolMode : uint8_t { KV_LONG_32K = 0, KV_COMPACT_2K = 1, KV_XLONG = 2 };
    uint32_t n_slots = MAX_SLOTS; // Runtime active slot count (64 on >=256 GiB Macs, 16 on >=96 GiB, 8 on >=60 GiB)
    uint32_t max_global_ctx = NATIVE_MAX_GLOBAL_CTX; // Runtime served max context (1M on >=256 GiB, 256K on >=96 GiB, 128K on >=60 GiB)
    uint32_t xlong_slots = 2;     // Max concurrent slots in lazy ultra-long global KV pool (2 up to 256K, 1 above 256K)
    uint32_t xlong_active_slots = 0; // Active slot count in currently allocated Tier-2 pool
    uint32_t xlong_ctx = 0;       // Currently allocated Tier-2 global KV capacity (0 until first >32K request!)
    KvPoolMode kv_mode = KV_LONG_32K;
    bool compact_kv_mode = false; // Mirrors (kv_mode == KV_COMPACT_2K)

    MMContext* ctx = nullptr;
    ModelWeights weights;
    std::unique_ptr<ergo::MetalArena> kv_arena;
    std::unique_ptr<ergo::MetalArena> kv_compact_arena;
    std::unique_ptr<ergo::MetalArena> kv_xlong_arena;
    std::unique_ptr<ergo::MetalArena> scratch_arena;
    MMArgTable* at = nullptr;

    // Pipelines
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_embed_norm = nullptr;
    MMPipeline* p_scatter_mm_embeds = nullptr;
    MMPipeline* p_rms_norm = nullptr;
    MMPipeline* p_attn_res_mix_norm = nullptr;
    MMPipeline* p_loop_messages_norm = nullptr;
    MMPipeline* p_cross_pass_msg = nullptr;
    MMPipeline* p_ctrl_prep_mixed = nullptr;
    MMPipeline* p_ctrl_apply_norm = nullptr;
    MMPipeline* p_ctrl_apply_nax = nullptr;
    MMPipeline* p_ctrl_down_b16 = nullptr;
    MMPipeline* p_ctrl_mix_h = nullptr;
    MMPipeline* p_loop_attn_prep = nullptr;
    MMPipeline* p_loop_mlp_prep = nullptr;
    MMPipeline* p_ctrl_down_qkv_b16 = nullptr;
    MMPipeline* p_ctrl_mix_qkv_h = nullptr;
    MMPipeline* p_rms_norm_qkv = nullptr;
    MMPipeline* p_short_conv = nullptr;
    MMPipeline* p_dynamic_conv = nullptr;
    MMPipeline* p_sk_attn_sconv = nullptr;
    MMPipeline* p_qkv_prep = nullptr;
    MMPipeline* p_attn_decode_gqa3 = nullptr;
    MMPipeline* p_attn_merge_gate = nullptr;
    MMPipeline* p_attn_prefill_flash = nullptr;
    MMPipeline* p_attn_prefill_flash_nax = nullptr;
    MMPipeline* p_gemv_bf16_b1 = nullptr;
    MMPipeline* p_gemv_bf16_mb4 = nullptr;
    MMPipeline* p_gemv_bf16_mb58 = nullptr;
    MMPipeline* p_gemv_bf16_to_f32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16_n32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk_m32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m32_dd = nullptr;
    MMPipeline* p_ctrl_apply_nax_m16 = nullptr;
    MMPipeline* p_router_select_sk_nax = nullptr;
    MMPipeline* p_router_select_sk_split = nullptr;
    MMPipeline* p_moe_gu_nv_nax128_bk128 = nullptr;
    MMPipeline* p_moe_dn_nv_nax128_bk128 = nullptr;
    MMPipeline* p_moe_gu_mx_nax128_bk128 = nullptr;
    MMPipeline* p_moe_dn_mx_nax128_bk128 = nullptr;
    MMPipeline* p_sk_reduce = nullptr;
    MMPipeline* p_unembed_b1 = nullptr;
    MMPipeline* p_unembed_nax = nullptr;
    MMPipeline* p_unembed_nax_m32 = nullptr;
    MMPipeline* p_argmax_f32 = nullptr;
    MMPipeline* p_topk_stage1 = nullptr;
    MMPipeline* p_topk_stage2 = nullptr;
    MMPipeline* p_router = nullptr;
    MMPipeline* p_router_select = nullptr;
    MMPipeline* p_router_select_buckets = nullptr;
    MMPipeline* p_buckets = nullptr;
    MMPipeline* p_nax_tiles = nullptr;
    MMPipeline* p_moe_gather = nullptr;
    MMPipeline* p_moe_gu_nv_b1 = nullptr;
    MMPipeline* p_moe_dn_nv_b1 = nullptr;
    MMPipeline* p_moe_gu_nv_grp = nullptr;
    MMPipeline* p_moe_dn_nv_grp = nullptr;
    MMPipeline* p_moe_gu_nv_nax = nullptr;
    MMPipeline* p_moe_dn_nv_nax = nullptr;
    MMPipeline* p_moe_gu_mx_b1 = nullptr;
    MMPipeline* p_moe_dn_mx_b1 = nullptr;
    MMPipeline* p_moe_gu_mx_grp = nullptr;
    MMPipeline* p_moe_dn_mx_grp = nullptr;
    MMPipeline* p_moe_gu_mx_nax = nullptr;
    MMPipeline* p_moe_dn_mx_nax = nullptr;
    MMPipeline* p_moe_combine = nullptr;
    MMPipeline* p_moe_combine_sconv = nullptr;
    // DSpark pipelines
    MMPipeline* p_dsp_fuse = nullptr;
    MMPipeline* p_dsp_init_blk = nullptr;
    MMPipeline* p_dsp_split_qkv = nullptr;
    MMPipeline* p_dsp_qkv_rope = nullptr;
    MMPipeline* p_dsp_attn = nullptr;
    MMPipeline* p_dsp_res_norm = nullptr;
    MMPipeline* p_dsp_res_norm_sk = nullptr;
    MMPipeline* p_dsp_swiglu = nullptr;
    MMPipeline* p_dsp_rnn = nullptr;
    MMPipeline* p_dsp_rnn_fast = nullptr;
    MMPipeline* p_dsp_mk_logits = nullptr;
    MMPipeline* p_dsp_mk_logits_q8 = nullptr;
    MMPipeline* p_dsp_mk_logits_q4 = nullptr;
    MMPipeline* p_dsp_mk_reduce = nullptr;
    MMPipeline* p_short_conv_prefill = nullptr;
    MMPipeline* p_dynamic_conv_prefill = nullptr;
    MMPipeline* p_dsp_rnn_fast_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q4_batch = nullptr;
    MMPipeline* p_dsp_mk_reduce_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_top4 = nullptr;
    MMPipeline* p_dsp_mk_logits_q4_top4 = nullptr;
    MMPipeline* p_dsp_mk_reduce_top4 = nullptr;
    MMPipeline* p_gemm_q4_nax = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax = nullptr;
    MMPipeline* p_gemm_q4_nax_sk = nullptr;
    MMPipeline* p_quant_q4 = nullptr;
    // Wave 1A fused barrier-elimination & zero-spill chunk-4 MoE pipelines
    MMPipeline* p_ctrl_apply_norm_qkv = nullptr;
    MMPipeline* p_conv_qkv_prep = nullptr;
    MMPipeline* p_gemv_o_sconv_b1 = nullptr;
    MMPipeline* p_gemv_o_sconv_mb = nullptr;
    MMPipeline* p_router_select_tiles4 = nullptr;
    MMPipeline* p_moe_build_tiles4 = nullptr;
    MMPipeline* p_moe_gu_nv_grp4 = nullptr;
    MMPipeline* p_moe_dn_nv_grp4 = nullptr;
    MMPipeline* p_moe_gu_mx_grp4 = nullptr;
    MMPipeline* p_moe_dn_mx_grp4 = nullptr;
    MMPipeline* p_moe_combine_sconv_pf = nullptr;
    MMPipeline* p_loop_attn_full = nullptr;
    MMPipeline* p_loop_mlp_full = nullptr;
    MMPipeline* p_router_gemv_tiles4 = nullptr;
    // Wave 3: Lossless 5-Layer Block-8 DFlash2 Drafter pipelines
    MMPipeline* p_df2_pack_taps = nullptr;
    MMPipeline* p_df2_init_blk = nullptr;
    MMPipeline* p_df2_qkv_rope = nullptr;
    MMPipeline* p_df2_attn = nullptr;
    MMPipeline* p_df2_conv_s0 = nullptr;
    MMPipeline* p_df2_conv_res_norm_sk = nullptr;
    MMPipeline* p_df2_silu_mul = nullptr;
    MMPipeline* p_df2_topk1 = nullptr;
    MMPipeline* p_df2_topk2 = nullptr;
    MMPipeline* p_df2_edges = nullptr;
    // Move 37 R7 pipelines: BM=16 Double-Buffered NAX MoE + BM=64 Q4 NAX + Batched DFlash2 Observe
    MMPipeline* p_moe_gu_nv_nax16 = nullptr;
    MMPipeline* p_moe_dn_nv_nax16 = nullptr;
    MMPipeline* p_moe_gu_mx_nax16 = nullptr;
    MMPipeline* p_moe_dn_mx_nax16 = nullptr;
    MMPipeline* p_gemm_q4_nax_m64 = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax_m64 = nullptr;
    MMPipeline* p_df2_pack_taps_batch = nullptr;
    MMPipeline* p_df2_qkv_rope_obs_batch = nullptr;
    // Move 37 R9 pipelines: Zero-smX BK=128 Q4 NAX Turbo + Zero-RSS Split-KV FlashPrefill
    MMPipeline* p_gemm_q4_bf16_r9_m16_bn32 = nullptr;
    MMPipeline* p_gemm_q4_f32_r9_m16_bn32 = nullptr;
    MMPipeline* p_gemm_q4_sk_r9_m16_bn32 = nullptr;
    MMPipeline* p_gemm_q4_bf16_r9_m64_bn64 = nullptr;
    MMPipeline* p_gemm_q4_f32_r9_m64_bn64 = nullptr;
    MMPipeline* p_attn_prefill_flash_nax_sk = nullptr;
    // Move 37 R10 pipelines: GPU Deferred Batched Conv Rollback, Shared-KV Block-Grouped Verify SDPA, BM=128 DD Unembed
    MMPipeline* p_rollback_conv_batch = nullptr;
    MMPipeline* p_attn_verify_blk_gqa3 = nullptr;
    MMPipeline* p_unembed_nax_m128 = nullptr;
    MMPipeline* p_attn_prefill_flash_nax_bk128 = nullptr;
    MMPipeline* p_moe_gu_nv_r10_m64 = nullptr;
    MMPipeline* p_moe_dn_nv_r10_m64 = nullptr;
    MMPipeline* p_moe_gu_mx_r10_m64 = nullptr;
    MMPipeline* p_moe_dn_mx_r10_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_r10_m64 = nullptr;
    MMPipeline* p_df2_gather_draft_rows = nullptr;
    bool use_blk_verify_attn = true;
    bool use_gpu_rollback = true;
    bool use_fa_bk128 = true;
    bool use_pf_moe_r10 = true;
    int  c64_moe_r10_mode = 2; // 0=R9 3-bkt, 1=3-bkt w/ r10 c>16, 2=2-bkt grp4+r10 (ZERO gather!)
    int  r10_2bkt_min_m = 49;
    int  bf16_r10_mode = 1;    // 0=orig m64(2x64 4-SG), 1=64x64 4-SG zero-spill NAX
    bool use_ctrl_sk_r10 = true;
    bool force_dspark = false;
    bool df2_full_vocab = false;
    bool is_ultra = false;
    bool use_dflash2() const { return weights.dflash2.loaded && !force_dspark; }
    bool has_drafter() const { return use_dflash2() || weights.dspark.loaded; }
    const char* drafter_name() const { return use_dflash2() ? "dflash2" : (weights.dspark.loaded ? "dspark" : "none"); }
    bool dbg_use_conv_prep = true;
    bool dbg_use_o_sconv = true;
    bool dbg_use_grp4 = true;
    bool dbg_use_ctrl_qkv = true;
    bool dbg_use_loop_full = false;
    bool dbg_use_router_fused = false;
    uint32_t cur_fwd_barriers = 0;
    uint32_t last_fwd_barriers = 0;
    inline void enc_barrier() { mm_enc_barrier(ctx); cur_fwd_barriers++; }

    // Separate KV & Conv caches per VISIT (0..47)
    ergo::Slice k_cache[N_VISITS];      // Eager Tier-1 pool [LONG_SLOTS, HKV, 9216/32768, HD]
    ergo::Slice v_cache[N_VISITS];
    ergo::Slice k_cache_c[N_VISITS];    // Lazy Tier-0 compact pool [n_slots, HKV, 1536/2048, HD]
    ergo::Slice v_cache_c[N_VISITS];
    ergo::Slice k_cache_xl[N_VISITS];   // Lazy Tier-2 ultra-long global pool [xlong_slots, HKV, xlong_ctx, HD] (8 global visits only!)
    ergo::Slice v_cache_xl[N_VISITS];

    uint32_t max_ctx() const { return max_global_ctx; }
    uint32_t base_global_ctx() const { return BASE_GLOBAL_CTX; }
    uint32_t active_global_ctx() const {
        if (kv_mode == KV_COMPACT_2K && kv_compact_arena) return GLOBAL_CTX_COMPACT;
        if (kv_mode == KV_XLONG && kv_xlong_arena)        return xlong_ctx;
        return BASE_GLOBAL_CTX;
    }
    uint32_t active_swa_ring() const {
        if (kv_mode == KV_COMPACT_2K && kv_compact_arena) return SWA_RING_COMPACT;
        return SWA_RING;
    }
    uint32_t active_kv_ring(uint32_t v) const {
        return weights.layers[VISIT_ORDER[v]].is_global ? active_global_ctx() : active_swa_ring();
    }
    uint32_t active_mode_slots() const {
        if (kv_mode == KV_COMPACT_2K) return n_slots;
        if (kv_mode == KV_XLONG)      return (xlong_active_slots > 0u) ? xlong_active_slots : std::min(xlong_slots, std::min(n_slots, LONG_SLOTS));
        return std::min(n_slots, LONG_SLOTS);
    }
    const ergo::Slice& active_k_slice(uint32_t v) const {
        if (kv_mode == KV_COMPACT_2K && kv_compact_arena) return k_cache_c[v];
        if (kv_mode == KV_XLONG && kv_xlong_arena && weights.layers[VISIT_ORDER[v]].is_global) return k_cache_xl[v];
        return k_cache[v];
    }
    const ergo::Slice& active_v_slice(uint32_t v) const {
        if (kv_mode == KV_COMPACT_2K && kv_compact_arena) return v_cache_c[v];
        if (kv_mode == KV_XLONG && kv_xlong_arena && weights.layers[VISIT_ORDER[v]].is_global) return v_cache_xl[v];
        return v_cache[v];
    }
    void set_max_ctx(uint32_t req_ctx) {
        if (req_ctx < BASE_GLOBAL_CTX) req_ctx = BASE_GLOBAL_CTX;
        if (req_ctx > NATIVE_MAX_GLOBAL_CTX) req_ctx = NATIVE_MAX_GLOBAL_CTX;
        max_global_ctx = req_ctx;
    }
    ergo::Slice k_conv_st[N_VISITS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice v_conv_st[N_VISITS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice attn_conv_st[N_VISITS]; // [MAX_SLOTS, 3, H] F32
    ergo::Slice mlp_conv_st[N_VISITS];  // [MAX_SLOTS, 3, H] F32

    // Verify rollback windows (up to MAX_SLOTS, 3 + MAX_VERIFY_B rows)
    ergo::Slice xp_k[N_VISITS];    // [n_slots, 3+MAX_VERIFY_B, 1024] F32
    ergo::Slice xp_v[N_VISITS];    // [n_slots, 3+MAX_VERIFY_B, 1024] F32
    ergo::Slice xp_attn[N_VISITS]; // [n_slots, 3+MAX_VERIFY_B, H] F32
    ergo::Slice xp_mlp[N_VISITS];  // [n_slots, 3+MAX_VERIFY_B, H] F32

    // Single-pass prefix checkpoint conv snapshots (3.8 MiB total, zero extra prefill pass!)
    ergo::Slice ckpt_k[N_VISITS];    // [3, 1024] F32
    ergo::Slice ckpt_v[N_VISITS];    // [3, 1024] F32
    ergo::Slice ckpt_attn[N_VISITS]; // [3, H] F32
    ergo::Slice ckpt_mlp[N_VISITS];  // [3, H] F32
    ergo::Slice ckpt_dsp_f_rnn;      // [H] BF16

    // DSpark per-slot context KV cache & f_rnn state
    ergo::Slice dsp_ctx_k[DSP_LAYERS]; // [n_slots, 8, DSP_CTX_RING, 128] BF16
    ergo::Slice dsp_ctx_v[DSP_LAYERS]; // [n_slots, 8, DSP_CTX_RING, 128] BF16
    ergo::Slice dsp_f_rnn[MAX_SLOTS];  // [H] BF16
    ergo::Slice df2_ctx_k[DF2_LAYERS]; // [n_slots, 8, 2176, 128] BF16
    ergo::Slice df2_ctx_v[DF2_LAYERS]; // [n_slots, 8, 2176, 128] BF16
    uint32_t dsp_committed[MAX_SLOTS] = {};

    // Per-slot token position, adaptive DSpark acceptance EMA & 6-gram prompt-lookup history
    uint32_t slot_pos[MAX_SLOTS] = {};
    float slot_acc_ema[MAX_SLOTS] = {};
    std::vector<uint32_t> slot_hist[MAX_SLOTS];
    int slot_ngram_cd[MAX_SLOTS] = {};
    int slot_ngram_streak[MAX_SLOTS] = {};
    uint32_t last_gpu_topk_k = 0u; // Active K from last forward_batch GPU Top-K (0 if argmax-only)
    uint32_t last_gpu_topk_rows = 0u;
    bool use_gpu_topk = true;
    bool use_ngram = true;
    uint64_t ngram_hits = 0u;
    uint64_t ngram_accepted = 0u;

    // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (0 extra GPU arena RAM!)
    struct ExactPromptSnapshot {
        bool valid = false;
        uint32_t slot_id = 0u;
        uint32_t exact_len = 0u;
        uint32_t first_argmax = 0u;
        bool df2_backed_up = false;
        uint32_t df2_backup_slot = 0u;
        std::vector<uint32_t> prompt_ids;
        uint16_t final_h[H] = {};
        std::vector<float> conv_k;
        std::vector<float> conv_v;
        std::vector<float> conv_attn;
        std::vector<float> conv_mlp;
        uint16_t dsp_rnn[H] = {};
        // Zero-TTFT T==0.0 deterministic first-visible-token snapshot (skips header-token step 1 -> <1.5ms HTTP TTFT!)
        bool has_t0_vis = false;
        uint32_t t0_vis_len = 0u;
        std::vector<uint32_t> t0_vis_toks;
        std::vector<float> t0_conv_k;
        std::vector<float> t0_conv_v;
        std::vector<float> t0_conv_attn;
        std::vector<float> t0_conv_mlp;
        uint16_t t0_dsp_rnn[H] = {};
    };
    ExactPromptSnapshot exact_snap;
    uint32_t last_prefill_final_row = 0u;

    // Move 37 R10: Deferred GPU Batched Conv Rollback state (zero CPU memcpy!)
    struct InkRollbackVisitPtrs {
        uint64_t k_dst, k_src, v_dst, v_src, a_dst, a_src, m_dst, m_src;
    };
    struct InkRollbackBatchParams {
        uint32_t n_rb, var_xp, _p0, _p1;
        uint32_t slot[64];
        uint32_t keep[64];
    };
    struct InkBlkAttnParams {
        uint32_t n_slots, in_stride, gate_col_off, sink_col_off;
        uint32_t kv_ring, window;
        uint64_t slot_kv_stride;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64];
    };
    static_assert(sizeof(InkBlkAttnParams) == 800, "InkBlkAttnParams ABI mismatch");
    ergo::Slice rb_ptrs_buf;
    uint32_t pending_rb_count = 0u;
    uint32_t pending_rb_var_xp = 1u;
    uint32_t pending_rb_slots[64] = {};
    uint32_t pending_rb_keeps[64] = {};

    // Scratch buffers
    ergo::Slice h_buf;           // [MAX_M, H] BF16
    ergo::Slice entry_buf;       // [MAX_M, H] BF16 (saved entry at v=6 for Pass 2 & Pass 3 reset!)
    ergo::Slice loop_messages;   // [MAX_M, 2, H] F32
    ergo::Slice msg_4_buf;       // [MAX_M, 4, H] F32
    ergo::Slice ar_out_f32[3];   // [MAX_M, H] F32 each (raw AttnRes output before Controllers)
    ergo::Slice ctrl_mixed[3];   // [MAX_M, 2*H] BF16 each
    ergo::Slice ctrl_state[3];   // [MAX_M, 64] BF16 each
    ergo::Slice res_buf;         // [MAX_M, H] F32
    ergo::Slice norm_q;          // [MAX_M, H] BF16
    ergo::Slice norm_k;          // [MAX_M, H] BF16
    ergo::Slice norm_v;          // [MAX_M, H] BF16
    ergo::Slice blocks_buf;      // [4, MAX_M, H] F32
    ergo::Slice in_proj_out;     // [MAX_M, 8600] BF16
    ergo::Slice k_proj_out;      // [MAX_M, 1056] BF16
    ergo::Slice v_proj_out;      // [MAX_M, 1056] BF16
    ergo::Slice k_conv_out;      // [MAX_M, 1024] BF16
    ergo::Slice v_conv_out;      // [MAX_M, 1024] F32
    ergo::Slice q_buf;           // [MAX_M, 24, 128] BF16
    ergo::Slice r_buf;           // [MAX_M, 24, 16] BF16
    ergo::Slice attn_out;        // [MAX_M, 3072] BF16
    ergo::Slice o_out;           // [MAX_M, H] BF16
    ergo::Slice part_o;          // [32, 24, MAX_SPLITS, 128] F32
    ergo::Slice part_ml;         // [32, 24, MAX_SPLITS] float2
    ergo::Slice router_logits;   // [MAX_M, 128] F32
    ergo::Slice router_ids;      // [MAX_M, 8] u32
    ergo::Slice router_w;        // [MAX_M, 8] F32
    ergo::Slice sk_partial;      // [8, 16, H] F32 for Split-K NAX
    ergo::Slice nax_tiles_buf;   // [MAX_M * 8] InkNaxTile
    ergo::Slice moe_offsets;     // [129 + 128] u32
    ergo::Slice moe_sorted;      // [MAX_M, 8] u32
    ergo::Slice ind_gu;          // [3] u32
    ergo::Slice ind_down;        // [3] u32
    ergo::Slice ind_split;       // [24] u32 (7x indirect args for 3-bucket concurrent wave MoE)
    ergo::Slice moe_mid;         // [MAX_M * 8, INTER] BF16
    ergo::Slice moe_down;        // [MAX_M * 8, H] BF16
    ergo::Slice moe_out_f32;     // [MAX_M, H] F32
    ergo::Slice logits_buf;      // [16, VOCAB] F32
    ergo::Slice argmax_buf;      // [16] u32
    ergo::Slice tok_ids_buf;     // [MAX_M] u32
    ergo::Slice row_pos_buf;     // [MAX_M] u32
    ergo::Slice row_slot_buf;    // [MAX_M] u32
    ergo::Slice capture_taps;    // [4, MAX_M, H] BF16
    ergo::Slice diag_buf;        // [8, H] BF16

    // DSpark scratch
    ergo::Slice dsp_ctx_mixed;   // [MAX_M, H] BF16
    ergo::Slice dsp_ctx_kv_raw;  // [MAX_M, 2048] BF16
    ergo::Slice dsp_ctx_k_tmp;   // [MAX_M, 1024] BF16
    ergo::Slice dsp_ctx_v_tmp;   // [MAX_M, 1024] BF16
    ergo::Slice dsp_anchor_emb;  // [H] BF16
    ergo::Slice dsp_x;           // [8, H] BF16
    ergo::Slice dsp_norm;        // [8, H] BF16
    ergo::Slice dsp_qkv_raw;     // [8, 5120] BF16
    ergo::Slice dsp_q;           // [8, 3072] BF16
    ergo::Slice dsp_k;           // [8, 1024] BF16
    ergo::Slice dsp_v;           // [8, 1024] BF16
    ergo::Slice dsp_attn_out;    // [8, 3072] BF16
    ergo::Slice dsp_delta;       // [8, H] BF16
    ergo::Slice dsp_gate;        // [8, DSP_INTER] BF16
    ergo::Slice dsp_up;          // [8, DSP_INTER] BF16
    ergo::Slice dsp_swiglu;      // [8, DSP_INTER] BF16
    ergo::Slice dsp_base_logits;
    // DFlash2 scratch buffers (~22-45 MiB total inside scratch_arena)
    static constexpr uint32_t DF2_OBS_CHUNK = 512u;
    ergo::Slice df2_taps_packed; // [256, 9216] BF16
    ergo::Slice df2_fcx;         // [256, 2304] BF16
    ergo::Slice df2_hctx;        // [256, 2304] BF16
    ergo::Slice df2_kv_raw;      // [256, 2048] BF16
    ergo::Slice df2_anchor_toks; // [4] U32
    ergo::Slice df2_resid;       // [32, 2304] BF16
    ergo::Slice df2_x;           // [32, 2304] BF16
    ergo::Slice df2_xc;          // [32, 2304] BF16
    ergo::Slice df2_dyn;         // [32, 576] BF16
    ergo::Slice df2_qkv_raw;     // [32, 6144] BF16
    ergo::Slice df2_q;           // [32, 32, 128] BF16
    ergo::Slice df2_kb;          // [32, 8, 128] BF16
    ergo::Slice df2_vb;          // [32, 8, 128] BF16
    ergo::Slice df2_attn_out;    // [32, 32, 128] BF16
    ergo::Slice df2_gu;          // [32, 13824] BF16
    ergo::Slice df2_act;         // [32, 6912] BF16
    ergo::Slice df2_x_draft;     // [28, 2304] BF16
    ergo::Slice df2_hid;         // [28, 256] BF16
    ergo::Slice df2_topk_pv;     // [28, 200, 16] F32
    ergo::Slice df2_topk_pi;     // [28, 200, 16] U32
    ergo::Slice df2_uv;          // [28, 16] F32
    ergo::Slice df2_ui;          // [28, 16] U32
    ergo::Slice df2_edge_probs;  // [4, 7, 16, 16] F32 // [7, VOCAB] F32
    ergo::Slice dsp_rnn_state;   // [256] BF16
    ergo::Slice dsp_kappa_y;     // [7, 768] F32
    ergo::Slice dsp_kappa_f;     // [768] F32
    ergo::Slice dsp_latent;      // [256] BF16
    ergo::Slice dsp_draft_toks;  // [8] u32
    ergo::Slice dsp_draft_conf;  // [8] F32 (exact top-1 softmax prob per draft step!)
    ergo::Slice dsp_grp_val;     // [1024] F32
    ergo::Slice dsp_grp_idx;     // [1024] u32
    ergo::Slice dsp_grp_sum;     // [1024] F32

    bool use_q4_draft_head = true;
    bool use_q4_dspark_layers = true;
    bool use_q8_markov = true;
    bool use_q4_markov = false;   // Exact Q8 Markov wins +3.09 tok/s over Q4 Markov in A/B!
    bool use_bayes_pruner = true; // Move 37 #1: Per-Block Draft-Confidence Bayes-Optimal Depth Pruner!
    int draft_k = 7;
    int max_tree_br = 2;          // Move 37 R3: BR=2 Bayes-Optimal Tree (+5.2% @ 256/256 bit-exact!); env INK_MAX_TREE_BR=0..4 overrides
    int max_tree_b  = 8;          // Max verify batch B for tree verify (stays in zero-spill GEMV B<=8! env INK_MAX_TREE_B=8..16)
    int c4_max_m      = 32;       // Max verify batch M_tot in c2..c4 (env INK_C4_MAX_M=12..32)
    int c8_max_m      = 64;       // Move 37 R7: Full NAX verify budget in c5..c8 (env INK_C8_MAX_M=32..64)
    int c16_max_m     = 128;      // Move 37 R7: Full c9..c16 NAX verify budget (env INK_C16_MAX_M=48..128)
    int c32_max_m     = 256;      // Move 37 R8: Full c17..c32 3-bucket wave verify budget (env INK_C32_MAX_M=64..256)
    int c64_max_m     = 512;      // Move 37 R9: Full c33..c64 3-bucket wave verify budget (env INK_C64_MAX_M=128..512)
    int moe_nax_min_m = 23;       // Crossover from grp4 (M<=22) -> 3-bucket wave MoE (23<=M<=512) -> BM=128 BK=128 (M>512)
    int moe_nax16_max_m = 512;    // Max M for 3-bucket concurrent wave MoE before BM=128 BK=128 prefill MoE
    int split_grp_max = 4;        // Move 37 R8: c <= split_grp_max -> zero-barrier FP32 grp4 (A/B winner=4; env INK_SPLIT_GRP_MAX)
    int split_nax16_max = 16;     // Move 37 R8: split_grp_max < c <= split_nax16_max -> nax16_db; > -> nax64_sb (env INK_SPLIT_NAX16_MAX)
    int ctrl_nax_min_m = 6;       // Move 37 R8: Min M for single-instruction NAX controller mix (env INK_CTRL_NAX_MIN_M)
    bool use_split_moe = true;    // Move 37 R8: 3-bucket concurrent wave MoE (env INK_SPLIT_MOE=0/1)
    bool use_prefill_nax128 = true; // Move 37 R8: BM=128 BN=64 BK=128 LDS=136 8-SG prefill MoE (env INK_PREFILL_NAX128=0/1)
    int df2_prefill_win = 512;    // Move 37 R7: 4x faster prefill DFlash2 observe (env INK_DF2_PREFILL_WIN=64..2056)
    bool use_hetero_batch = true; // Move 37 R7: Two-Regime Global-Max Heterogeneous Bayes Packing (env INK_HETERO_BATCH=0/1)
    float tree_moe_penalty_ms = 0.8f; // MoE extra-expert verify penalty when n_br >= 2 (env INK_TREE_PENALTY_MS)
    // Online self-calibrating verify latency table (ms) for B = 1..16 (exact M5 Max R6 NAX curve; one-shot auto-scales on M5 Ultra!)
    float t_verify_ema[17] = {
        0.0f,
        14.60f, 17.14f, 19.40f, 21.02f, 22.25f, 23.74f, 25.44f, 26.96f,
        28.60f, 30.25f, 31.90f, 33.63f, 35.00f, 36.36f, 37.73f, 39.10f
    };
    int t_verify_warmup = 0;
    float t_prop_ema = 2.00f;
    float prop_batch_ms_ema = 2.85f;
    // Move 37 R7: Independent Two-Regime cold-spike-proof latency EMAs:
    //   Regime 1 (grp4, M<=32):      T_ver(M) = grp_base_ms_ema + grp_slope_ms_ema * M
    //   Regime 2 (nax16_db, M>=33):  T_ver(M) = nax_base_ms_ema + nax_slope_ms_ema * M (4.5x flatter slope!)
    float grp_base_ms_ema  = 16.8f;
    float grp_slope_ms_ema = 1.24f;
    float nax_base_ms_ema  = 48.0f;
    float nax_slope_ms_ema = 0.28f;
    int grp_ms_warmup = 0;
    int nax_ms_warmup = 0;
    // Unbiased Wald's-identity / Martingale confidence calibration (ratio of EMAs, zero stopping-time bias!)
    float slot_acc_num[MAX_SLOTS]  = {};
    float slot_conf_den[MAX_SLOTS] = {};
    float slot_cal[MAX_SLOTS]      = {};
    struct PendingObs {
        bool valid = false;
        uint32_t slot = 0, base_pos = 0, stride_m = 0, row_off = 0, count = 0;
    } pending_obs_list[MAX_SLOTS];
    struct VarSlotLayout {
        bool enabled = false;
        uint32_t off[MAX_SLOTS] = {};
        uint32_t cnt[MAX_SLOTS] = {};
        uint32_t id[MAX_SLOTS]  = {};
    };
    struct TreeVerifyLayout {
        bool enabled = false;
        uint32_t base_pos = 0;
        uint32_t br_off[4] = {0, 0, 0, 0};
    };
    ProfileStats stats;
    std::mt19937 rng{42};

    ~Inkling2Engine() { shutdown(); }

    void shutdown() {
        if (!ctx) return;
        mm_residency_release(ctx);
        scratch_arena.reset();
        kv_xlong_arena.reset();
        kv_compact_arena.reset();
        kv_arena.reset();
        weights.df2_arena.reset();
        weights.weight_arena.reset();
        weights.shared_arena.reset();
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed_norm); dp(p_scatter_mm_embeds); dp(p_rms_norm); dp(p_attn_res_mix_norm);
        dp(p_loop_messages_norm); dp(p_cross_pass_msg); dp(p_ctrl_prep_mixed); dp(p_ctrl_apply_norm); dp(p_ctrl_apply_nax);
        dp(p_ctrl_down_b16); dp(p_ctrl_mix_h);
        dp(p_loop_attn_prep); dp(p_loop_mlp_prep); dp(p_ctrl_down_qkv_b16); dp(p_ctrl_mix_qkv_h); dp(p_rms_norm_qkv);
        dp(p_short_conv); dp(p_short_conv_prefill); dp(p_dynamic_conv); dp(p_dynamic_conv_prefill); dp(p_sk_attn_sconv); dp(p_qkv_prep);
        dp(p_attn_decode_gqa3); dp(p_attn_merge_gate); dp(p_attn_prefill_flash); dp(p_attn_prefill_flash_nax);
        dp(p_gemv_bf16_b1); dp(p_gemv_bf16_mb4); dp(p_gemv_bf16_mb58); dp(p_gemv_bf16_to_f32);
        dp(p_gemm_bf16_nax_m16); dp(p_gemm_bf16_nax_m16_n32); dp(p_gemm_bf16_nax_m32); dp(p_gemm_bf16_nax_m64);
        dp(p_gemm_bf16_nax_sk); dp(p_gemm_bf16_nax_sk_m32); dp(p_gemm_bf16_nax_m32_dd); dp(p_ctrl_apply_nax_m16);
        dp(p_router_select_sk_nax); dp(p_router_select_sk_split);
        dp(p_moe_gu_nv_nax128_bk128); dp(p_moe_dn_nv_nax128_bk128); dp(p_moe_gu_mx_nax128_bk128); dp(p_moe_dn_mx_nax128_bk128);
        dp(p_sk_reduce);
        dp(p_unembed_b1); dp(p_unembed_nax); dp(p_unembed_nax_m32); dp(p_argmax_f32);
        dp(p_topk_stage1); dp(p_topk_stage2);
        dp(p_router); dp(p_router_select); dp(p_router_select_buckets); dp(p_buckets); dp(p_nax_tiles); dp(p_moe_gather);
        dp(p_moe_gu_nv_b1); dp(p_moe_dn_nv_b1); dp(p_moe_gu_nv_grp); dp(p_moe_dn_nv_grp); dp(p_moe_gu_nv_nax); dp(p_moe_dn_nv_nax);
        dp(p_moe_gu_mx_b1); dp(p_moe_dn_mx_b1); dp(p_moe_gu_mx_grp); dp(p_moe_dn_mx_grp); dp(p_moe_gu_mx_nax); dp(p_moe_dn_mx_nax);
        dp(p_moe_combine); dp(p_moe_combine_sconv);
        dp(p_dsp_fuse); dp(p_dsp_init_blk); dp(p_dsp_split_qkv); dp(p_dsp_qkv_rope);
        dp(p_dsp_attn); dp(p_dsp_res_norm); dp(p_dsp_res_norm_sk); dp(p_dsp_swiglu);
        dp(p_dsp_rnn); dp(p_dsp_rnn_fast); dp(p_dsp_rnn_fast_batch); dp(p_dsp_mk_logits); dp(p_dsp_mk_logits_q8); dp(p_dsp_mk_logits_q8_batch); dp(p_dsp_mk_logits_q4); dp(p_dsp_mk_logits_q4_batch); dp(p_dsp_mk_reduce); dp(p_dsp_mk_reduce_batch);
        dp(p_dsp_mk_logits_q8_top4); dp(p_dsp_mk_logits_q4_top4); dp(p_dsp_mk_reduce_top4);
        dp(p_gemm_q4_nax); dp(p_gemm_q4_bf16_nax); dp(p_gemm_q4_nax_sk); dp(p_quant_q4);
        dp(p_ctrl_apply_norm_qkv); dp(p_conv_qkv_prep); dp(p_gemv_o_sconv_b1); dp(p_gemv_o_sconv_mb);
        dp(p_router_select_tiles4); dp(p_moe_build_tiles4);
        dp(p_moe_gu_nv_grp4); dp(p_moe_dn_nv_grp4); dp(p_moe_gu_mx_grp4); dp(p_moe_dn_mx_grp4); dp(p_moe_combine_sconv_pf);
        dp(p_loop_attn_full); dp(p_loop_mlp_full); dp(p_router_gemv_tiles4);
        dp(p_df2_pack_taps); dp(p_df2_init_blk); dp(p_df2_qkv_rope); dp(p_df2_attn);
        dp(p_df2_conv_s0); dp(p_df2_conv_res_norm_sk); dp(p_df2_silu_mul);
        dp(p_df2_topk1); dp(p_df2_topk2); dp(p_df2_edges);
        dp(p_moe_gu_nv_nax16); dp(p_moe_dn_nv_nax16); dp(p_moe_gu_mx_nax16); dp(p_moe_dn_mx_nax16);
        dp(p_gemm_q4_nax_m64); dp(p_gemm_q4_bf16_nax_m64);
        dp(p_df2_pack_taps_batch); dp(p_df2_qkv_rope_obs_batch);
        dp(p_gemm_q4_bf16_r9_m16_bn32); dp(p_gemm_q4_f32_r9_m16_bn32); dp(p_gemm_q4_sk_r9_m16_bn32);
        dp(p_gemm_q4_bf16_r9_m64_bn64); dp(p_gemm_q4_f32_r9_m64_bn64);
        dp(p_attn_prefill_flash_nax_sk);
        dp(p_rollback_conv_batch); dp(p_attn_verify_blk_gqa3); dp(p_unembed_nax_m128);
        dp(p_attn_prefill_flash_nax_bk128);
        dp(p_moe_gu_nv_r10_m64); dp(p_moe_dn_nv_r10_m64); dp(p_moe_gu_mx_r10_m64); dp(p_moe_dn_mx_r10_m64);
        dp(p_gemm_bf16_nax_r10_m64); dp(p_df2_gather_draft_rows);
        mm_destroy(ctx);
        ctx = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path, bool enable_dspark = true) {
        mm_set_qos_interactive();
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx, &di);
        fprintf(stderr, "[engine] Device: %s (%.1f GiB RAM, maxWS=%.1f GiB)\n",
                di.device_name, di.memory_size / (1024.0 * 1024.0 * 1024.0),
                di.max_recommended_working_set_size / (1024.0 * 1024.0 * 1024.0));

        auto mp = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) { fprintf(stderr, "[engine] FATAL: missing pipeline %s\n", name); std::abort(); }
            return p;
        };
        // Move 37 R9: Create ONLY the 2 startup-needed PSOs first, then run 4-thread parallel PSO
        // compilation CONCURRENTLY with weights.load() (-1.5s cold start!)
        p_first_touch = mp("gpu_first_touch_pages");
        p_quant_q4    = mp("ink_quantize_bf16_to_q4");

        struct PsoItem { MMPipeline** dst; const char* name; };
        const PsoItem pso_list[] = {
            {&p_embed_norm, "ink_embed_norm"},
            {&p_scatter_mm_embeds, "ink_scatter_mm_embeds"},
            {&p_rms_norm, "ink_rms_norm"},
            {&p_attn_res_mix_norm, "ink_attn_res_mix_norm"},
            {&p_loop_messages_norm, "ink_loop_messages_norm"},
            {&p_cross_pass_msg, "ink_cross_pass_msg"},
            {&p_ctrl_prep_mixed, "ink_ctrl_prep_mixed"},
            {&p_ctrl_apply_norm, "ink_ctrl_apply_norm"},
            {&p_ctrl_apply_nax, "ink_ctrl_apply_nax"},
            {&p_ctrl_down_b16, "ink_ctrl_down_b16"},
            {&p_ctrl_mix_h, "ink_ctrl_mix_h"},
            {&p_loop_attn_prep, "ink_loop_attn_prep"},
            {&p_loop_mlp_prep, "ink_loop_mlp_prep"},
            {&p_ctrl_down_qkv_b16, "ink_ctrl_down_qkv_b16"},
            {&p_ctrl_mix_qkv_h, "ink_ctrl_mix_qkv_h"},
            {&p_rms_norm_qkv, "ink_rms_norm_qkv"},
            {&p_short_conv, "ink_short_conv"},
            {&p_short_conv_prefill, "ink_short_conv_prefill"},
            {&p_dynamic_conv, "ink_dynamic_conv"},
            {&p_dynamic_conv_prefill, "ink_dynamic_conv_prefill"},
            {&p_sk_attn_sconv, "ink_sk_attn_sconv"},
            {&p_qkv_prep, "ink_qkv_prep"},
            {&p_attn_decode_gqa3, "ink_attn_decode_gqa3"},
            {&p_attn_merge_gate, "ink_attn_merge_gate"},
            {&p_attn_prefill_flash, "ink_attn_prefill_flash"},
            {&p_attn_prefill_flash_nax, "ink_attn_prefill_flash_nax"},
            {&p_attn_prefill_flash_nax_sk, "ink_attn_prefill_flash_nax_sk"},
            {&p_gemv_bf16_b1, "ink_gemv_bf16_b1"},
            {&p_gemv_bf16_mb4, "ink_gemv_bf16_mb4"},
            {&p_gemv_bf16_mb58, "ink_gemv_bf16_mb58"},
            {&p_gemv_bf16_to_f32, "ink_gemv_bf16_to_f32"},
            {&p_gemm_bf16_nax_m16, "ink_gemm_bf16_nax_m16"},
            {&p_gemm_bf16_nax_m16_n32, "ink_gemm_bf16_nax_m16_n32"},
            {&p_gemm_bf16_nax_m32, "ink_gemm_bf16_nax_m32"},
            {&p_gemm_bf16_nax_m64, "ink_gemm_bf16_nax_m64"},
            {&p_gemm_bf16_nax_sk, "ink_gemm_bf16_nax_sk"},
            {&p_gemm_bf16_nax_sk_m32, "ink_gemm_bf16_nax_sk_m32"},
            {&p_gemm_bf16_nax_m32_dd, "ink_gemm_bf16_nax_m32_dd"},
            {&p_ctrl_apply_nax_m16, "ink_ctrl_apply_nax_m16"},
            {&p_router_select_sk_nax, "ink_router_select_sk_and_nax_tiles"},
            {&p_router_select_sk_split, "ink_router_select_sk_and_split_tiles"},
            {&p_moe_gu_nv_nax128_bk128, "ink_moe_gu_nvfp4_nax128_bk128"},
            {&p_moe_dn_nv_nax128_bk128, "ink_moe_down_nvfp4_nax128_bk128"},
            {&p_moe_gu_mx_nax128_bk128, "ink_moe_gu_mxfp8_nax128_bk128"},
            {&p_moe_dn_mx_nax128_bk128, "ink_moe_down_mxfp8_nax128_bk128"},
            {&p_sk_reduce, "ink_sk_reduce"},
            {&p_unembed_b1, "ink_unembed_softcap_b1"},
            {&p_unembed_nax, "ink_unembed_softcap_nax"},
            {&p_unembed_nax_m32, "ink_unembed_softcap_nax_m32"},
            {&p_argmax_f32, "ink_argmax_f32"},
            {&p_topk_stage1, "ink_topk_f32_stage1"},
            {&p_topk_stage2, "ink_topk_f32_stage2"},
            {&p_router, "ink_router_topk8_128"},
            {&p_router_select, "ink_router_select_topk8"},
            {&p_router_select_buckets, "ink_router_select_and_buckets"},
            {&p_buckets, "ink_moe_build_buckets"},
            {&p_nax_tiles, "ink_moe_build_nax_tiles"},
            {&p_moe_gather, "ink_moe_gather_sorted"},
            {&p_moe_gu_nv_b1, "ink_moe_gu_nvfp4_b1"},
            {&p_moe_dn_nv_b1, "ink_moe_down_nvfp4_b1"},
            {&p_moe_gu_nv_grp, "ink_moe_gu_nvfp4_grouped"},
            {&p_moe_dn_nv_grp, "ink_moe_down_nvfp4_grouped"},
            {&p_moe_gu_nv_nax, "ink_moe_gu_nvfp4_nax64_sb"},
            {&p_moe_dn_nv_nax, "ink_moe_down_nvfp4_nax64_sb"},
            {&p_moe_gu_mx_b1, "ink_moe_gu_mxfp8_b1"},
            {&p_moe_dn_mx_b1, "ink_moe_down_mxfp8_b1"},
            {&p_moe_gu_mx_grp, "ink_moe_gu_mxfp8_grouped"},
            {&p_moe_dn_mx_grp, "ink_moe_down_mxfp8_grouped"},
            {&p_moe_gu_mx_nax, "ink_moe_gu_mxfp8_nax64_sb"},
            {&p_moe_dn_mx_nax, "ink_moe_down_mxfp8_nax64_sb"},
            {&p_moe_combine, "ink_moe_combine_f32"},
            {&p_moe_combine_sconv, "ink_moe_combine_mlp_sconv"},
            {&p_dsp_fuse, "ink_dspark_fuse_taps"},
            {&p_dsp_init_blk, "ink_dspark_init_block"},
            {&p_dsp_split_qkv, "ink_dspark_split_qkv"},
            {&p_dsp_qkv_rope, "ink_dspark_qkv_rope"},
            {&p_dsp_attn, "ink_dspark_attn"},
            {&p_dsp_res_norm, "ink_dspark_res_norm"},
            {&p_dsp_res_norm_sk, "ink_dspark_res_norm_sk"},
            {&p_dsp_swiglu, "ink_dspark_swiglu"},
            {&p_dsp_rnn, "ink_dspark_rnn_step"},
            {&p_dsp_rnn_fast, "ink_dspark_rnn_fast"},
            {&p_dsp_rnn_fast_batch, "ink_dspark_rnn_fast_batch"},
            {&p_dsp_mk_logits, "ink_dspark_markov_logits"},
            {&p_dsp_mk_logits_q8, "ink_dspark_markov_logits_q8"},
            {&p_dsp_mk_logits_q8_batch, "ink_dspark_markov_logits_q8_batch"},
            {&p_dsp_mk_logits_q4, "ink_dspark_markov_logits_q4"},
            {&p_dsp_mk_logits_q4_batch, "ink_dspark_markov_logits_q4_batch"},
            {&p_dsp_mk_reduce, "ink_dspark_markov_reduce"},
            {&p_dsp_mk_reduce_batch, "ink_dspark_markov_reduce_batch"},
            {&p_dsp_mk_logits_q8_top4, "ink_dspark_markov_logits_q8_top4"},
            {&p_dsp_mk_logits_q4_top4, "ink_dspark_markov_logits_q4_top4"},
            {&p_dsp_mk_reduce_top4, "ink_dspark_markov_reduce_top4"},
            {&p_gemm_q4_nax, "ink_gemm_q4_nax_m16"},
            {&p_gemm_q4_bf16_nax, "ink_gemm_q4_bf16_nax_m16"},
            {&p_gemm_q4_nax_sk, "ink_gemm_q4_nax_sk"},
            {&p_gemm_q4_bf16_r9_m16_bn32, "ink_gemm_q4_bf16_r9_m16_bn32"},
            {&p_gemm_q4_f32_r9_m16_bn32, "ink_gemm_q4_f32_r9_m16_bn32"},
            {&p_gemm_q4_sk_r9_m16_bn32, "ink_gemm_q4_sk_r9_m16_bn32"},
            {&p_gemm_q4_bf16_r9_m64_bn64, "ink_gemm_q4_bf16_r9_m64_bn64"},
            {&p_gemm_q4_f32_r9_m64_bn64, "ink_gemm_q4_f32_r9_m64_bn64"},
            {&p_ctrl_apply_norm_qkv, "ink_ctrl_apply_norm_qkv"},
            {&p_conv_qkv_prep, "ink_conv_qkv_prep"},
            {&p_gemv_o_sconv_b1, "ink_gemv_bf16_o_sconv_b1"},
            {&p_gemv_o_sconv_mb, "ink_gemv_bf16_o_sconv_mb"},
            {&p_router_select_tiles4, "ink_router_select_and_tiles4"},
            {&p_moe_build_tiles4, "ink_moe_build_tiles4"},
            {&p_moe_gu_nv_grp4, "ink_moe_gu_nvfp4_grp4"},
            {&p_moe_dn_nv_grp4, "ink_moe_down_nvfp4_grp4"},
            {&p_moe_gu_mx_grp4, "ink_moe_gu_mxfp8_grp4"},
            {&p_moe_dn_mx_grp4, "ink_moe_down_mxfp8_grp4"},
            {&p_moe_combine_sconv_pf, "ink_moe_combine_mlp_sconv_prefill"},
            {&p_loop_attn_full, "ink_loop_attn_full"},
            {&p_loop_mlp_full, "ink_loop_mlp_full"},
            {&p_router_gemv_tiles4, "ink_router_gemv_select_tiles4"},
            {&p_df2_pack_taps, "df2_pack_taps"},
            {&p_df2_init_blk, "df2_init_blk_embed_norm"},
            {&p_df2_qkv_rope, "df2_qkv_rope"},
            {&p_df2_attn, "df2_attn"},
            {&p_df2_conv_s0, "df2_conv_side0"},
            {&p_df2_conv_res_norm_sk, "df2_conv_res_norm_sk"},
            {&p_df2_silu_mul, "df2_silu_mul_stacked"},
            {&p_df2_topk1, "df2_topk16_stage1"},
            {&p_df2_topk2, "df2_topk16_stage2"},
            {&p_df2_edges, "df2_edges_nvfp4"},
            {&p_moe_gu_nv_nax16, "ink_moe_gu_nvfp4_nax16_db"},
            {&p_moe_dn_nv_nax16, "ink_moe_down_nvfp4_nax16_db"},
            {&p_moe_gu_mx_nax16, "ink_moe_gu_mxfp8_nax16_db"},
            {&p_moe_dn_mx_nax16, "ink_moe_down_mxfp8_nax16_db"},
            {&p_gemm_q4_nax_m64, "ink_gemm_q4_nax_m64"},
            {&p_gemm_q4_bf16_nax_m64, "ink_gemm_q4_bf16_nax_m64"},
            {&p_df2_pack_taps_batch, "df2_pack_taps_batch"},
            {&p_df2_qkv_rope_obs_batch, "df2_qkv_rope_obs_batch"},
            {&p_rollback_conv_batch, "ink_rollback_conv_batch"},
            {&p_attn_verify_blk_gqa3, "ink_attn_verify_blk_gqa3"},
            {&p_unembed_nax_m128, "ink_unembed_softcap_nax_m128"},
            {&p_attn_prefill_flash_nax_bk128, "ink_attn_prefill_flash_nax_bk128"},
            {&p_moe_gu_nv_r10_m64, "ink_moe_gu_nvfp4_r10_m64_bk64"},
            {&p_moe_dn_nv_r10_m64, "ink_moe_down_nvfp4_r10_m64_bk64"},
            {&p_moe_gu_mx_r10_m64, "ink_moe_gu_mxfp8_r10_m64_bk64"},
            {&p_moe_dn_mx_r10_m64, "ink_moe_down_mxfp8_r10_m64_bk64"},
            {&p_gemm_bf16_nax_r10_m64, "ink_gemm_bf16_nax_r10_m64"},
            {&p_df2_gather_draft_rows, "ink_df2_gather_draft_rows"},
        };
        constexpr size_t n_psos = sizeof(pso_list) / sizeof(pso_list[0]);
        constexpr size_t N_PSO_THREADS = 4;
        std::thread pso_threads[N_PSO_THREADS];
        for (size_t t = 0; t < N_PSO_THREADS; ++t) {
            pso_threads[t] = std::thread([&, t]() {
                for (size_t i = t; i < n_psos; i += N_PSO_THREADS) {
                    *pso_list[i].dst = mp(pso_list[i].name);
                }
            });
        }
        // Auto-detect Apple M5 Ultra (80-core GPU): exact R9 measured curve + BR=3 / PEN=0.3!
        if (std::strstr(di.device_name, "Ultra") != nullptr || di.memory_size >= (256ull << 30)) {
            is_ultra = true;
            static constexpr float ultra_ver[17] = {
                0.0f,
                12.24f, 13.55f, 14.80f, 16.05f, 17.30f, 18.50f, 19.70f, 20.91f,
                22.10f, 23.25f, 24.40f, 25.55f, 26.68f, 27.80f, 28.92f, 30.04f
            };
            for (uint32_t bi = 0; bi <= 16u; ++bi) t_verify_ema[bi] = ultra_ver[bi];
            t_prop_ema = 1.39f;
            max_tree_br = 3;
            max_tree_b  = 8;
            tree_moe_penalty_ms = 0.3f;
            // M5 Ultra 80C: exact R10 measured priors (M=64: 48.5, M=128: 60.4, M=256: 80.5, M=384: 95.3, M=512: 113.1)
            grp_base_ms_ema  = 11.2f;
            grp_slope_ms_ema = 1.15f;
            nax_base_ms_ema  = 42.0f;
            nax_slope_ms_ema = 0.145f;
            moe_nax_min_m    = 24;
            c8_max_m    = 64;
            c16_max_m   = 128;
            c32_max_m   = 256;
            c64_max_m   = 512;
        }
        if (const char* e = std::getenv("INK_DF2_PREFILL_WIN")) df2_prefill_win = std::clamp(std::atoi(e), 64, (int)(DF2_WIN + DF2_BLOCK));
        if (const char* e = std::getenv("INK_MAX_TREE_BR")) max_tree_br = std::clamp(std::atoi(e), 0, 4);
        if (const char* e = std::getenv("INK_MAX_TREE_B"))  max_tree_b  = std::clamp(std::atoi(e), 8, 16);
        if (const char* e = std::getenv("INK_C4_MAX_M"))      c4_max_m      = std::clamp(std::atoi(e), 8, 32);
        if (const char* e = std::getenv("INK_C8_MAX_M"))      c8_max_m      = std::clamp(std::atoi(e), 32, 64);
        if (const char* e = std::getenv("INK_C16_MAX_M"))     c16_max_m     = std::clamp(std::atoi(e), 48, 128);
        if (const char* e = std::getenv("INK_C32_MAX_M"))     c32_max_m     = std::clamp(std::atoi(e), 64, 256);
        if (const char* e = std::getenv("INK_C64_MAX_M"))     c64_max_m     = std::clamp(std::atoi(e), 128, 512);
        if (const char* e = std::getenv("INK_MOE_NAX_MIN_M")) moe_nax_min_m = std::clamp(std::atoi(e), 2, 64);
        if (const char* e = std::getenv("INK_SPLIT_GRP_MAX")) split_grp_max = std::clamp(std::atoi(e), 0, 8);
        if (const char* e = std::getenv("INK_SPLIT_NAX16_MAX")) split_nax16_max = std::clamp(std::atoi(e), 4, 64);
        if (const char* e = std::getenv("INK_CTRL_NAX_MIN_M")) ctrl_nax_min_m = std::clamp(std::atoi(e), 2, 128);
        if (const char* e = std::getenv("INK_SPLIT_MOE"))     use_split_moe = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_PREFILL_NAX128")) use_prefill_nax128 = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_BLK_ATTN"))      use_blk_verify_attn = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_GPU_ROLLBACK"))  use_gpu_rollback = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_FA_BK128"))      use_fa_bk128 = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_PF_MOE_R10"))    use_pf_moe_r10 = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_C64_MOE_R10"))   c64_moe_r10_mode = std::clamp(std::atoi(e), 0, 2);
        if (const char* e = std::getenv("INK_R10_2BKT_MIN_M")) r10_2bkt_min_m = std::clamp(std::atoi(e), 17, 512);
        if (const char* e = std::getenv("INK_BF16_R10"))      bf16_r10_mode = std::clamp(std::atoi(e), 0, 1);
        if (const char* e = std::getenv("INK_CTRL_SK_R10"))   use_ctrl_sk_r10 = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_HETERO_BATCH"))  use_hetero_batch = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_NAX_BASE_MS"))   nax_base_ms_ema  = std::clamp((float)std::atof(e), 10.0f, 90.0f);
        if (const char* e = std::getenv("INK_NAX_SLOPE_MS"))  nax_slope_ms_ema = std::clamp((float)std::atof(e), 0.05f, 1.5f);
        if (const char* e = std::getenv("INK_TREE_PENALTY_MS")) tree_moe_penalty_ms = std::clamp((float)std::atof(e), 0.0f, 10.0f);
        if (const char* fd = std::getenv("INK_FORCE_DSPARK")) force_dspark = (std::atoi(fd) != 0);
        if (const char* fv = std::getenv("INK_DF2_FULL_VOCAB")) df2_full_vocab = (std::atoi(fv) != 0);
        if (const char* e = std::getenv("INK_USE_CONV_PREP"))    dbg_use_conv_prep    = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_O_SCONV"))      dbg_use_o_sconv      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_GRP4"))         dbg_use_grp4         = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_CTRL_QKV"))     dbg_use_ctrl_qkv     = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_LOOP_FULL"))    dbg_use_loop_full    = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_ROUTER_FUSED")) dbg_use_router_fused = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_TREE_BR"))    max_tree_br = std::atoi(e);
        if (const char* e = std::getenv("INK_MAX_TREE_B")) max_tree_b  = std::atoi(e);
        if (const char* e = std::getenv("INK_GPU_TOPK"))   use_gpu_topk = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_NGRAM"))      use_ngram    = (std::atoi(e) != 0);
        n_slots = (di.memory_size >= (256ull << 30)) ? MAX_SLOTS : ((di.memory_size >= (96ull << 30)) ? 16u : ((di.memory_size >= (60ull << 30)) ? 8u : 4u));
        if (const char* e = std::getenv("INK_MAX_SLOTS"))  n_slots = (uint32_t)std::clamp(std::atoi(e), 4, (int)MAX_SLOTS);
        max_global_ctx = (di.memory_size >= (256ull << 30)) ? NATIVE_MAX_GLOBAL_CTX
                       : ((di.memory_size >= (96ull << 30)) ? 262144u
                       : ((di.memory_size >= (60ull << 30)) ? 131072u : BASE_GLOBAL_CTX));
        xlong_slots = (di.memory_size >= (256ull << 30)) ? 2u : 1u;
        if (const char* e = std::getenv("INK_MAX_CTX")) set_max_ctx((uint32_t)std::strtoul(e, nullptr, 10));
        else if (const char* e = std::getenv("MAX_CTX")) set_max_ctx((uint32_t)std::strtoul(e, nullptr, 10));
        if (const char* e = std::getenv("INK_XLONG_SLOTS")) xlong_slots = (uint32_t)std::clamp(std::atoi(e), 1, (int)LONG_SLOTS);
        at = mm_argtable_create(ctx, 24);

        auto t0 = std::chrono::steady_clock::now();
        bool w_ok = weights.load(ctx, model_dir, enable_dspark, p_first_touch, p_quant_q4);
        for (size_t t = 0; t < N_PSO_THREADS; ++t) pso_threads[t].join();
        if (!w_ok) return false;
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Weights + %zu PSOs (4T parallel) ready in %.2fs (n_slots=%u, max_ctx=%u, base_ctx=%u, xlong_slots=%u, gpu_topk=%d, ngram=%d)\n",
                n_psos + 2, load_s, n_slots, max_global_ctx, BASE_GLOBAL_CTX, xlong_slots, use_gpu_topk ? 1 : 0, use_ngram ? 1 : 0);

        // Move 37 R9 Elastic Dual-Pool Lazy KV:
        //  - Eager kv_arena holds LONG_SLOTS (4) full 32K/9216 slots (~9.63 GiB) + DFlash2 KV (~2.18 GiB) = 1 single 12 GiB slab!
        //    Slashes IOGPU MTLBuffer page-table init from ~3.0s (160 GiB / 10 slabs) -> ~0.25s (-1.5s vs R8 cold start!).
        //  - Lazy kv_compact_arena (allocated on first c>=5 burst) holds n_slots (64) compact 2K/1536 slots (~20.5 GiB virtual, ~2.6 GiB RSS touched).
        // Move 37 R9 Transient xp Compression: multi-stream var_xp uses stride 11u (3+8), c1 PLD uses 67u (3+64) ->
        // max(n_slots*11, 67) rows saves ~540 MiB scratch RSS even while doubling MAX_SLOTS 32->64 & PLD B=32->64!
        const uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        uint64_t kv_hint_mb = (uint64_t)long_n * 2500ull + (uint64_t)n_slots * (use_dflash2() ? 42ull : 36ull) + 128ull;
        kv_arena = std::make_unique<ergo::MetalArena>(ctx, ergo::MetalArena::SLAB_SIZE, kv_hint_mb << 20, false, false);
        const size_t xp_rows = std::max<size_t>((size_t)n_slots * 11u, (size_t)(3u + MAX_VERIFY_B));
        uint64_t sc_hint_mb = (use_dflash2() ? 3480ull : 3416ull) + (is_ultra ? (uint64_t)n_slots * 18ull : 0ull);
        scratch_arena = std::make_unique<ergo::MetalArena>(ctx, 4ull << 30, sc_hint_mb << 20, false, false);
        auto& st_arena = is_ultra ? scratch_arena : kv_arena;
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            uint32_t ring = weights.layers[l].is_global ? BASE_GLOBAL_CTX : SWA_RING;
            size_t kv_bytes = (size_t)long_n * HKV * ring * HD * 2ull;
            k_cache[v]      = kv_arena->alloc(kv_bytes);
            v_cache[v]      = kv_arena->alloc(kv_bytes);
            k_conv_st[v]    = st_arena->alloc((size_t)n_slots * 3u * 1024u * 4ull);
            v_conv_st[v]    = st_arena->alloc((size_t)n_slots * 3u * 1024u * 4ull);
            attn_conv_st[v] = st_arena->alloc((size_t)n_slots * 3u * H * 4ull);
            mlp_conv_st[v]  = st_arena->alloc((size_t)n_slots * 3u * H * 4ull);
            xp_k[v]         = st_arena->alloc(xp_rows * 1024u * 4ull);
            xp_v[v]         = st_arena->alloc(xp_rows * 1024u * 4ull);
            xp_attn[v]      = st_arena->alloc(xp_rows * H * 4ull);
            xp_mlp[v]       = st_arena->alloc(xp_rows * H * 4ull);
            ckpt_k[v]       = st_arena->alloc(3ull * 1024u * 4ull);
            ckpt_v[v]       = st_arena->alloc(3ull * 1024u * 4ull);
            ckpt_attn[v]    = st_arena->alloc(3ull * H * 4ull);
            ckpt_mlp[v]     = st_arena->alloc(3ull * H * 4ull);
        }
        ckpt_dsp_f_rnn = st_arena->alloc((size_t)H * 2ull);
        if (!use_dflash2()) {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t dkv_b = (size_t)n_slots * HKV * DSP_CTX_RING * HD * 2ull;
                dsp_ctx_k[dl] = kv_arena->alloc(dkv_b);
                dsp_ctx_v[dl] = kv_arena->alloc(dkv_b);
            }
        }
        for (uint32_t s = 0; s < n_slots; ++s) {
            dsp_f_rnn[s] = st_arena->alloc((size_t)H * 2ull);
        }
        if (weights.dflash2.loaded) {
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                size_t dkv_b = (size_t)n_slots * DF2_HKV * DF2_RING * HD * 2ull;
                df2_ctx_k[dl] = kv_arena->alloc(dkv_b);
                df2_ctx_v[dl] = kv_arena->alloc(dkv_b);
            }
        }

        // Scratch tensors (scratch_arena allocated above)
        h_buf          = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        entry_buf      = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        loop_messages  = scratch_arena->alloc((size_t)MAX_M * 2u * H * 4ull);
        msg_4_buf      = scratch_arena->alloc((size_t)MAX_M * 4u * H * 4ull);
        for (uint32_t ci = 0; ci < 3u; ++ci) {
            ar_out_f32[ci] = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
            ctrl_mixed[ci] = scratch_arena->alloc((size_t)MAX_M * 2u * H * 2ull);
            ctrl_state[ci] = scratch_arena->alloc((size_t)MAX_M * GATE_RANK * 2ull);
        }
        res_buf        = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        norm_q         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_k         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_v         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        blocks_buf     = scratch_arena->alloc((size_t)4u * MAX_M * H * 4ull);
        in_proj_out    = scratch_arena->alloc((size_t)MAX_M * 8600ull * 2ull);
        k_proj_out     = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        v_proj_out     = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        k_conv_out     = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
        v_conv_out     = scratch_arena->alloc((size_t)MAX_M * 1024ull * 4ull);
        q_buf          = scratch_arena->alloc((size_t)MAX_M * 3072ull * 2ull);
        r_buf          = scratch_arena->alloc((size_t)MAX_M * 384ull * 2ull);
        attn_out       = scratch_arena->alloc((size_t)MAX_M * 3072ull * 2ull);
        o_out          = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        part_o         = scratch_arena->alloc((size_t)PART_ROW_SPLITS * HQ * HD * 4ull);
        part_ml        = scratch_arena->alloc((size_t)PART_ROW_SPLITS * HQ * 8ull);
        router_logits  = scratch_arena->alloc((size_t)MAX_M * N_EXPERTS * 4ull);
        router_ids     = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        router_w       = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        sk_partial     = scratch_arena->alloc(8ull * 128ull * H * 4ull);
        nax_tiles_buf  = scratch_arena->alloc((size_t)MAX_M * TOP_K * 12ull);
        moe_offsets    = scratch_arena->alloc((size_t)(129u + 128u) * 4ull);
        moe_sorted     = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        ind_gu         = scratch_arena->alloc(16ull);
        ind_down       = scratch_arena->alloc(16ull);
        ind_split      = scratch_arena->alloc(256ull);
        moe_mid        = scratch_arena->alloc((size_t)MAX_M * TOP_K * INTER * 2ull);
        moe_down       = scratch_arena->alloc((size_t)MAX_M * TOP_K * H * 2ull);
        moe_out_f32    = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        logits_buf     = scratch_arena->alloc((size_t)512u * VOCAB * 4ull);
        argmax_buf     = scratch_arena->alloc(2048ull);
        tok_ids_buf    = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_pos_buf    = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_slot_buf   = scratch_arena->alloc((size_t)MAX_M * 4ull);
        capture_taps   = scratch_arena->alloc((size_t)DSP_N_TAPS * MAX_M * H * 2ull);
        diag_buf       = scratch_arena->alloc((size_t)8u * H * 2ull);

        dsp_base_logits = logits_buf; // Aliases idle logits_buf (256 * VOCAB * 4 = 205 MiB -> saves 205 MiB RSS!)
        if (!use_dflash2()) {
            dsp_ctx_mixed  = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
            dsp_ctx_kv_raw = scratch_arena->alloc((size_t)MAX_M * 2048ull * 2ull);
            dsp_ctx_k_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
            dsp_ctx_v_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
            dsp_anchor_emb = scratch_arena->alloc((size_t)MAX_SLOTS * H * 2ull);
            dsp_x          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_norm       = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_qkv_raw    = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 5120ull * 2ull);
            dsp_q          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 3072ull * 2ull);
            dsp_k          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 1024ull * 2ull);
            dsp_v          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 1024ull * 2ull);
            dsp_attn_out   = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 3072ull * 2ull);
            dsp_delta      = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_gate       = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_up         = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_swiglu     = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_rnn_state  = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
            dsp_kappa_y    = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 768ull * 4ull);
            dsp_kappa_f    = scratch_arena->alloc((size_t)MAX_SLOTS * 768ull * 4ull);
            dsp_latent     = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
            dsp_draft_toks = scratch_arena->alloc((size_t)MAX_SLOTS * 32ull);
            dsp_draft_conf = scratch_arena->alloc((size_t)MAX_SLOTS * 32ull);
            dsp_grp_val    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
            dsp_grp_idx    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
            dsp_grp_sum    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
        }

        if (weights.dflash2.loaded) {
            df2_taps_packed = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * 4u * H * 2ull);
            df2_fcx         = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * H * 2ull);
            df2_hctx        = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * H * 2ull);
            df2_kv_raw      = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * 2048u * 2ull);
            df2_anchor_toks = scratch_arena->alloc((size_t)MAX_SLOTS * 4ull);
            df2_resid       = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * H * 2ull);
            df2_x           = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * H * 2ull);
            df2_xc          = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * H * 2ull);
            df2_dyn         = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * (4u * DF2_GROUPS) * 2ull);
            df2_qkv_raw     = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * 6144u * 2ull);
            df2_q           = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * DF2_HQ * HD * 2ull);
            df2_kb          = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * DF2_HKV * HD * 2ull);
            df2_vb          = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * DF2_HKV * HD * 2ull);
            df2_attn_out    = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * DF2_HQ * HD * 2ull);
            df2_gu          = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * (2u * DF2_INTER) * 2ull);
            df2_act         = scratch_arena->alloc((size_t)MAX_SLOTS * DF2_BLOCK * DF2_INTER * 2ull);
            df2_x_draft     = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * H * 2ull);
            df2_hid         = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * DF2_RANK * 2ull);
            df2_topk_pv     = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * 200u * DF2_TOPK * 4ull);
            df2_topk_pi     = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * 200u * DF2_TOPK * 4ull);
            df2_uv          = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * DF2_TOPK * 4ull);
            df2_ui          = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * DF2_TOPK * 4ull);
            df2_edge_probs  = scratch_arena->alloc((size_t)MAX_SLOTS * 7u * DF2_TOPK * DF2_TOPK * 4ull);
        }
        rb_ptrs_buf = scratch_arena->alloc((size_t)N_VISITS * sizeof(InkRollbackVisitPtrs));
        scratch_arena->commit_and_first_touch(p_first_touch); // Eager scratch (zero first-prefill page-fault stall!) + lazy kv_arena!
        // Populate visit pointer table AFTER commit_and_first_touch so it is never zeroed!
        {
            auto* vp = (InkRollbackVisitPtrs*)rb_ptrs_buf.cpu_ptr;
            for (uint32_t v = 0; v < N_VISITS; ++v) {
                vp[v] = {
                    k_conv_st[v].gpu_addr, xp_k[v].gpu_addr,
                    v_conv_st[v].gpu_addr, xp_v[v].gpu_addr,
                    attn_conv_st[v].gpu_addr, xp_attn[v].gpu_addr,
                    mlp_conv_st[v].gpu_addr, xp_mlp[v].gpu_addr
                };
            }
        }
        fprintf(stderr, "[engine] Arenas: kv=%.2f/%.2f GiB, scratch=%.2f/%.2f GiB\n",
                (double)kv_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0));
        for (uint32_t s = 0; s < n_slots; ++s) reset_slot(s);
        return true;
    }

    void ensure_compact_kv() {
        if (kv_compact_arena) return;
        auto t0 = std::chrono::steady_clock::now();
        uint64_t ckv_hint_mb = (uint64_t)n_slots * 330ull + 64ull;
        kv_compact_arena = std::make_unique<ergo::MetalArena>(ctx, ergo::MetalArena::SLAB_SIZE, ckv_hint_mb << 20, false, false);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            uint32_t ring = weights.layers[l].is_global ? GLOBAL_CTX_COMPACT : SWA_RING_COMPACT;
            size_t kv_bytes = (size_t)n_slots * HKV * ring * HD * 2ull;
            k_cache_c[v] = kv_compact_arena->alloc(kv_bytes);
            v_cache_c[v] = kv_compact_arena->alloc(kv_bytes);
        }
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Lazy compact KV arena allocated: %.2f/%.2f GiB (%u slots x %u/%u) in %.1f ms\n",
                (double)kv_compact_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_compact_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                n_slots, SWA_RING_COMPACT, GLOBAL_CTX_COMPACT, dt_ms);
    }

    void ensure_xlong_kv(uint32_t need_ctx) {
        if (need_ctx <= BASE_GLOBAL_CTX) return;
        uint32_t tier = BASE_GLOBAL_CTX * 2u; // 65536 -> 131072 -> 262144 -> 524288 -> 1048576
        while (tier < need_ctx && tier < max_global_ctx) tier <<= 1u;
        if (tier > max_global_ctx) tier = max_global_ctx;
        // Align to 128 for BK=128 NAX FlashPrefill
        tier = (tier + 127u) & ~127u;
        if (kv_xlong_arena && xlong_ctx >= tier) return;

        auto t0 = std::chrono::steady_clock::now();
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        exact_snap.valid = false;
        if (kv_xlong_arena) {
            kv_xlong_arena.reset();
            xlong_ctx = 0u;
            xlong_active_slots = 0u;
        }
        // Up to 262K: 2 concurrent slots (4/8/16 GiB). Above 262K (512K/1M): 1 slot (16/32 GiB) -> saves 32 GiB footprint!
        const uint32_t xl_n = (tier > 262144u) ? 1u : std::min(xlong_slots, std::min(n_slots, LONG_SLOTS));
        // Only the 8 global visits expand! Local SWA visits keep reusing SWA_RING=9216 in kv_arena.
        // 8 global visits * 2 (K+V) * xl_n * 8 HKV * tier * 128 HD * 2 B = xl_n * tier * 32 KiB
        const uint64_t total_bytes = (uint64_t)xl_n * 8ull * 2ull * HKV * (uint64_t)tier * HD * 2ull;
        kv_xlong_arena = std::make_unique<ergo::MetalArena>(ctx, ergo::MetalArena::SLAB_SIZE, total_bytes, false, false);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            if (!weights.layers[VISIT_ORDER[v]].is_global) {
                k_cache_xl[v] = {};
                v_cache_xl[v] = {};
                continue;
            }
            size_t kv_bytes = (size_t)xl_n * HKV * (size_t)tier * HD * 2ull;
            k_cache_xl[v] = kv_xlong_arena->alloc(kv_bytes);
            v_cache_xl[v] = kv_xlong_arena->alloc(kv_bytes);
        }
        mm_residency_commit(ctx);
        xlong_ctx = tier;
        xlong_active_slots = xl_n;
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Lazy xlong global KV arena allocated: %.2f/%.2f GiB (%u slots x %u global ctx, 8 global visits) in %.1f ms\n",
                (double)kv_xlong_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_xlong_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                xl_n, xlong_ctx, dt_ms);
    }

    void set_kv_mode(KvPoolMode mode, uint32_t need_ctx = BASE_GLOBAL_CTX) {
        if (mode == KV_COMPACT_2K) {
            ensure_compact_kv();
        } else if (mode == KV_XLONG) {
            if (need_ctx <= BASE_GLOBAL_CTX || max_global_ctx <= BASE_GLOBAL_CTX) {
                mode = KV_LONG_32K;
            } else {
                ensure_xlong_kv(need_ctx);
                if (!kv_xlong_arena || xlong_ctx == 0u) mode = KV_LONG_32K;
            }
        }
        if (kv_mode != mode) {
            exact_snap.valid = false;
        }
        kv_mode = mode;
        compact_kv_mode = (mode == KV_COMPACT_2K);
    }

    void set_compact_kv_mode(bool enable) {
        set_kv_mode(enable ? KV_COMPACT_2K : KV_LONG_32K, BASE_GLOBAL_CTX);
    }

    void queue_conv_rollback(uint32_t slot, uint32_t accepted, uint32_t n_drafts, bool var_xp) {
        uint32_t rejected = n_drafts - accepted;
        if (rejected == 0u) return;
        slot_pos[slot] -= rejected;
        if (pending_rb_count < 64u) {
            if (pending_rb_count == 0u) pending_rb_var_xp = var_xp ? 1u : 0u;
            pending_rb_slots[pending_rb_count] = slot;
            pending_rb_keeps[pending_rb_count] = accepted + 1u;
            pending_rb_count++;
        } else {
            // Overflow fallback (never hit for <= 64 slots)
            slot_pos[slot] += rejected;
            rollback_slot_conv(slot, accepted, n_drafts, var_xp);
        }
    }

    void encode_pending_conv_rollbacks() {
        if (pending_rb_count == 0u || !p_rollback_conv_batch) return;
        InkRollbackBatchParams rp{};
        rp.n_rb = pending_rb_count;
        rp.var_xp = pending_rb_var_xp;
        for (uint32_t i = 0u; i < pending_rb_count; ++i) {
            rp.slot[i] = pending_rb_slots[i];
            rp.keep[i] = pending_rb_keeps[i];
        }
        uint64_t prp = mm_push_constants(ctx, &rp, sizeof(rp));
        mm_enc_set_pipeline(ctx, p_rollback_conv_batch);
        mm_argtable_set_addr(at, 0, rb_ptrs_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, prp);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, pending_rb_count, N_VISITS, 1, 256, 1, 1);
        pending_rb_count = 0u;
    }

    void flush_pending_conv_rollbacks() {
        if (pending_rb_count == 0u) return;
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        encode_pending_conv_rollbacks();
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    void reset_slot(uint32_t slot) {
        if (slot >= n_slots) return;
        flush_pending_conv_rollbacks();
        if (exact_snap.valid && exact_snap.slot_id == slot) exact_snap.valid = false;
        if (exact_snap.valid && exact_snap.df2_backed_up && exact_snap.df2_backup_slot == slot) exact_snap.df2_backed_up = false;
        pending_obs_list[slot].valid = false;
        slot_pos[slot] = 0;
        slot_acc_ema[slot] = 0.65f;
        slot_acc_num[slot] = 3.0f;
        slot_conf_den[slot] = 3.1f;
        slot_cal[slot] = 0.97f;
        dsp_committed[slot] = 0;
        slot_hist[slot].clear();
        slot_ngram_cd[slot] = 0;
        slot_ngram_streak[slot] = 0;
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memset((float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     0, 3u * H * 4u);
            std::memset((float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     0, 3u * H * 4u);
        }
        std::memset(dsp_f_rnn[slot].cpu_ptr, 0, H * 2u);
    }

    void hist_append(uint32_t slot, const uint32_t* toks, uint32_t n) {
        if (slot >= n_slots || n == 0u) return;
        auto& hv = slot_hist[slot];
        if (n >= 16384u) {
            hv.assign(toks + (n - 16384u), toks + n);
            return;
        }
        hv.insert(hv.end(), toks, toks + n);
        if (hv.size() > 20480u) {
            hv.erase(hv.begin(), hv.begin() + (hv.size() - 16384u));
        }
    }

    // Move 37 R9: Zero-cost Longest-Suffix-Match (8..16-gram) Prompt-Lookup Drafter!
    // Returns continuation count (<= max_k) and exact matched suffix length in *out_match_len (for >=10-gram cooldown bypass!)
    uint32_t try_ngram_lookup(uint32_t slot, uint32_t anchor_tok, uint32_t max_k, uint32_t* out_drafts,
                              uint32_t* out_match_len = nullptr) const {
        if (out_match_len) *out_match_len = 0u;
        if (slot >= n_slots) return 0u;
        const auto& hv = slot_hist[slot];
        constexpr size_t N = 8u;
        if (hv.size() < N + 12u) return 0u;
        uint32_t key[16];
        size_t key_len = std::min<size_t>(16u, hv.size());
        size_t search_lim = 0u;
        if (hv.back() == anchor_tok) {
            for (size_t i = 0; i < key_len; ++i) key[i] = hv[hv.size() - key_len + i];
            search_lim = hv.size() - N;
        } else {
            key_len = std::min<size_t>(16u, hv.size() + 1u);
            for (size_t i = 0; i + 1 < key_len; ++i) key[i] = hv[hv.size() - (key_len - 1u) + i];
            key[key_len - 1u] = anchor_tok;
            search_lim = hv.size() - (N - 1u);
        }
        const uint32_t* p = hv.data();
        const uint32_t k_last = key[key_len - 1u];
        const uint32_t k_prev = key[key_len - 2u];
        size_t min_start = (search_lim > 16384u) ? (search_lim - 16384u) : 0u;
        size_t best_pos = 0u;
        uint32_t best_ml = 0u;
        for (size_t pos = search_lim; pos-- > min_start + N; ) {
            if (p[pos] == k_last && p[pos - 1] == k_prev) {
                uint32_t ml = 2u;
                while (ml < key_len && pos >= ml && p[pos - ml] == key[key_len - 1u - ml]) ml++;
                if (ml >= N) {
                    size_t avail = search_lim - pos;
                    if (avail >= 4u && ml > best_ml) {
                        best_ml = ml;
                        best_pos = pos;
                        if (ml >= 12u) break; // Most recent >=12-gram exact match is unambiguous!
                    }
                }
            }
        }
        if (best_ml >= N) {
            size_t avail = search_lim - best_pos;
            uint32_t cnt = (uint32_t)std::min<size_t>(avail, max_k);
            for (uint32_t i = 0; i < cnt; ++i) out_drafts[i] = p[best_pos + 1u + i];
            if (out_match_len) *out_match_len = best_ml;
            return cnt;
        }
        return 0u;
    }

    // Move 37 R9: Zero-Copy Live-Slot Exact Sub-Prefix Reuse (0 GPU KV blits, <0.1 ms conv-only restore!)
    // Safe whenever slot `dst_slot` ALREADY ran `prefix_len` exact tokens AND has not overwritten its SWA/DF2 ring!
    bool reuse_live_slot_prefix(uint32_t src_prefix_slot, uint32_t dst_slot, uint32_t prefix_len) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (kv_mode != KV_LONG_32K || src_prefix_slot == dst_slot || src_prefix_slot >= long_n || dst_slot >= long_n || prefix_len == 0u) return false;
        if (slot_pos[dst_slot] < prefix_len) return false;
        uint32_t extra = slot_pos[dst_slot] - prefix_len;
        if (extra >= (SWA_RING - SWA_WIN)) return false;
        if (use_dflash2() && extra >= (DF2_RING - DF2_WIN)) return false;
        if (!use_dflash2() && weights.dspark.loaded && extra >= (DSP_CTX_RING - SWA_WIN)) return false;
        if (exact_snap.valid && exact_snap.slot_id == dst_slot) exact_snap.valid = false;
        if (exact_snap.valid && exact_snap.df2_backed_up && exact_snap.df2_backup_slot == dst_slot) exact_snap.df2_backed_up = false;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
        if (slot_hist[src_prefix_slot].size() >= prefix_len) {
            slot_hist[dst_slot].assign(slot_hist[src_prefix_slot].begin(), slot_hist[src_prefix_slot].begin() + prefix_len);
        }
        // Unified memory CPU memcpy of ONLY the tiny 3-row conv states (3.8 MiB total, ~0.08 ms, ZERO GPU CB!)
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, (float*)k_conv_st[v].cpu_ptr    + (size_t)src_prefix_slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, (float*)v_conv_st[v].cpu_ptr    + (size_t)src_prefix_slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)dst_slot * 3u * H,     (float*)attn_conv_st[v].cpu_ptr + (size_t)src_prefix_slot * 3u * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)dst_slot * 3u * H,     (float*)mlp_conv_st[v].cpu_ptr  + (size_t)src_prefix_slot * 3u * H,     3u * H * 4u);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            std::memcpy(dsp_f_rnn[dst_slot].cpu_ptr, dsp_f_rnn[src_prefix_slot].cpu_ptr, (size_t)H * 2ull);
        }
        return true;
    }

    // GPU-Accelerated Active-Window Slot Copy (copies ONLY active SWA-1024 wrapped ring + global prefix + convs + DSpark/DFlash2 KV!)
    // Replaces 838 MB single-thread CPU memcpy (~200 ms) with single-CB GPU copy (~0.8 ms = 250x faster!)
    void copy_slot_state(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        uint32_t mode_n = active_mode_slots();
        if (kv_mode == KV_COMPACT_2K || src_slot == dst_slot || src_slot >= mode_n || dst_slot >= mode_n) return;
        if (exact_snap.valid && exact_snap.slot_id == dst_slot) exact_snap.valid = false;
        if (exact_snap.valid && exact_snap.df2_backed_up && exact_snap.df2_backup_slot == dst_slot) exact_snap.df2_backed_up = false;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        if (slot_hist[src_slot].size() >= prefix_len) {
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + prefix_len);
        } else {
            slot_hist[dst_slot] = slot_hist[src_slot];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = active_kv_ring(v);
            const auto& ks = active_k_slice(v);
            const auto& vs = active_v_slice(v);
            if (prefix_len > 0u) {
                if (is_glob) {
                    uint32_t copy_n = std::min(prefix_len, ring);
                    size_t nbytes = (size_t)copy_n * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_b = ((size_t)src_slot * HKV + kh) * ring * HD * 2ull;
                        size_t dst_b = ((size_t)dst_slot * HKV + kh) * ring * HD * 2ull;
                        mm_enc_copy_buf(ctx, ks.buf, ks.offset + src_b, ks.buf, ks.offset + dst_b, nbytes);
                        mm_enc_copy_buf(ctx, vs.buf, vs.offset + src_b, vs.buf, vs.offset + dst_b, nbytes);
                    }
                } else {
                    // Copy ONLY active wrapped SWA window [max(0, prefix_len - SWA_WIN) .. prefix_len - 1]
                    uint32_t win = std::min(prefix_len, SWA_WIN);
                    uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                    uint32_t n1 = std::min(win, SWA_RING - lo);
                    uint32_t n2 = win - n1;
                    size_t b1 = (size_t)n1 * HD * 2ull;
                    size_t b2 = (size_t)n2 * HD * 2ull;
                    size_t lo_b = (size_t)lo * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_h = ((size_t)src_slot * HKV + kh) * SWA_RING * HD * 2ull;
                        size_t dst_h = ((size_t)dst_slot * HKV + kh) * SWA_RING * HD * 2ull;
                        mm_enc_copy_buf(ctx, ks.buf, ks.offset + src_h + lo_b, ks.buf, ks.offset + dst_h + lo_b, b1);
                        mm_enc_copy_buf(ctx, vs.buf, vs.offset + src_h + lo_b, vs.buf, vs.offset + dst_h + lo_b, b1);
                        if (n2 > 0u) {
                            mm_enc_copy_buf(ctx, ks.buf, ks.offset + src_h, ks.buf, ks.offset + dst_h, b2);
                            mm_enc_copy_buf(ctx, vs.buf, vs.offset + src_h, vs.buf, vs.offset + dst_h, b2);
                        }
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, k_conv_st[v].buf,    k_conv_st[v].offset    + src_slot * kv_csz, k_conv_st[v].buf,    k_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, v_conv_st[v].buf,    v_conv_st[v].offset    + src_slot * kv_csz, v_conv_st[v].buf,    v_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, attn_conv_st[v].buf, attn_conv_st[v].offset + src_slot * h_csz,  attn_conv_st[v].buf, attn_conv_st[v].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + src_slot * h_csz,  mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + dst_slot * h_csz,  h_csz);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t sz = (size_t)HKV * DSP_CTX_RING * HD * 2ull;
                mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
            }
            mm_enc_copy_buf(ctx, dsp_f_rnn[src_slot].buf, dsp_f_rnn[src_slot].offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        }
        if (weights.dflash2.loaded) {
            size_t dsz = (size_t)DF2_HKV * DF2_RING * HD * 2ull;
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + src_slot * dsz, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * dsz, dsz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + src_slot * dsz, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * dsz, dsz);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache!
    // Captures ONLY final_h (4.6 KiB) + first_argmax + 48x 3-row conv states (3.83 MiB CPU memcpy, ~0.12 ms, 0 GPU CB)
    // right AFTER first token is emitted, keeping target KV live in `slot` (up to 8,192 gen tokens headroom!).
    void capture_exact_snapshot(uint32_t slot, const std::vector<uint32_t>& pids) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (kv_mode != KV_LONG_32K || slot >= long_n || pids.size() < 256u) return;
        flush_pending_conv_rollbacks();
        exact_snap.valid = true;
        exact_snap.slot_id = slot;
        exact_snap.exact_len = (uint32_t)pids.size();
        exact_snap.first_argmax = ((const uint32_t*)argmax_buf.cpu_ptr)[0];
        exact_snap.df2_backed_up = false;
        exact_snap.df2_backup_slot = 0u;
        exact_snap.has_t0_vis = false;
        exact_snap.t0_vis_len = 0u;
        exact_snap.t0_vis_toks.clear();
        exact_snap.prompt_ids = pids;
        std::memcpy(exact_snap.final_h,
                    (const uint16_t*)norm_q.cpu_ptr + (size_t)last_prefill_final_row * H,
                    (size_t)H * sizeof(uint16_t));
        exact_snap.conv_k.resize((size_t)N_VISITS * 3u * 1024u);
        exact_snap.conv_v.resize((size_t)N_VISITS * 3u * 1024u);
        exact_snap.conv_attn.resize((size_t)N_VISITS * 3u * H);
        exact_snap.conv_mlp.resize((size_t)N_VISITS * 3u * H);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy(exact_snap.conv_k.data()    + (size_t)v * 3u * 1024u, (const float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy(exact_snap.conv_v.data()    + (size_t)v * 3u * 1024u, (const float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy(exact_snap.conv_attn.data() + (size_t)v * 3u * H,     (const float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     3u * H * 4u);
            std::memcpy(exact_snap.conv_mlp.data()  + (size_t)v * 3u * H,     (const float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     3u * H * 4u);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            std::memcpy(exact_snap.dsp_rnn, dsp_f_rnn[slot].cpu_ptr, (size_t)H * 2ull);
        }
    }

    // Move 37 R10: Post-Cycle-1 Zero-TTFT T==0.0 First-Visible-Token Snapshot!
    // Captures deterministic greedy header+first-visible prefix (~3-6 tokens) + conv states at slot_pos[slot]
    // AFTER first visible SSE bytes stream -> 4K & 16K exact-repeat warm HTTP TTFT drops to < 1.5 ms!
    void capture_exact_t0_visible(uint32_t slot, const std::vector<uint32_t>& emitted_prefix) {
        if (!exact_snap.valid || exact_snap.slot_id != slot || kv_mode != KV_LONG_32K) return;
        if (emitted_prefix.size() < 2u || emitted_prefix.size() > 16u) return;
        flush_pending_conv_rollbacks();
        uint32_t expected_pos = exact_snap.exact_len + (uint32_t)emitted_prefix.size() - 1u;
        if (slot_pos[slot] != expected_pos) return;
        exact_snap.has_t0_vis = true;
        exact_snap.t0_vis_len = expected_pos;
        exact_snap.t0_vis_toks = emitted_prefix;
        exact_snap.t0_conv_k.resize((size_t)N_VISITS * 3u * 1024u);
        exact_snap.t0_conv_v.resize((size_t)N_VISITS * 3u * 1024u);
        exact_snap.t0_conv_attn.resize((size_t)N_VISITS * 3u * H);
        exact_snap.t0_conv_mlp.resize((size_t)N_VISITS * 3u * H);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy(exact_snap.t0_conv_k.data()    + (size_t)v * 3u * 1024u, (const float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy(exact_snap.t0_conv_v.data()    + (size_t)v * 3u * 1024u, (const float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy(exact_snap.t0_conv_attn.data() + (size_t)v * 3u * H,     (const float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     3u * H * 4u);
            std::memcpy(exact_snap.t0_conv_mlp.data()  + (size_t)v * 3u * H,     (const float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     3u * H * 4u);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            std::memcpy(exact_snap.t0_dsp_rnn, dsp_f_rnn[slot].cpu_ptr, (size_t)H * 2ull);
        }
    }

    bool try_exact_repeat_t0_visible(uint32_t dst_slot, const std::vector<uint32_t>& pids,
                                     int max_tokens, std::vector<uint32_t>& out_toks) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (!matches_exact_repeat(pids) || !exact_snap.has_t0_vis || dst_slot >= long_n) return false;
        if ((int)exact_snap.t0_vis_toks.size() > max_tokens) return false;
        uint32_t src = exact_snap.slot_id;
        uint32_t tlen = exact_snap.t0_vis_len;
        if (src >= long_n || slot_pos[src] < tlen) return false;
        uint32_t extra = slot_pos[src] - tlen;
        if (extra >= (SWA_RING - SWA_WIN)) return false;
        if (!use_dflash2() && weights.dspark.loaded && extra >= (DSP_CTX_RING - SWA_WIN)) return false;

        flush_pending_conv_rollbacks();
        if (pending_obs_list[src].valid) flush_pending_observe();
        bool df2_live = (!use_dflash2() || extra < (DF2_RING - DF2_WIN));
        if (!df2_live && !exact_snap.df2_backed_up) return false;
        if (use_dflash2() && df2_live && dsp_committed[src] < tlen) return false;

        if (dst_slot != src) {
            bool saved_valid = exact_snap.valid;
            copy_slot_state(src, dst_slot, tlen);
            exact_snap.valid = saved_valid;
        }
        if (use_dflash2() && !df2_live && exact_snap.df2_backed_up) {
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            size_t dsz = (size_t)DF2_HKV * DF2_RING * HD * 2ull;
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + exact_snap.df2_backup_slot * dsz,
                                df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * dsz, dsz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + exact_snap.df2_backup_slot * dsz,
                                df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * dsz, dsz);
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        }

        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, exact_snap.t0_conv_k.data()    + (size_t)v * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, exact_snap.t0_conv_v.data()    + (size_t)v * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)dst_slot * 3u * H,     exact_snap.t0_conv_attn.data() + (size_t)v * 3u * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)dst_slot * 3u * H,     exact_snap.t0_conv_mlp.data()  + (size_t)v * 3u * H,     3u * H * 4u);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            std::memcpy(dsp_f_rnn[dst_slot].cpu_ptr, exact_snap.t0_dsp_rnn, (size_t)H * 2ull);
        }

        pending_obs_list[dst_slot].valid = false;
        slot_pos[dst_slot] = tlen;
        dsp_committed[dst_slot] = tlen;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
        slot_hist[dst_slot].clear();
        hist_append(dst_slot, pids.data(), (uint32_t)pids.size());
        hist_append(dst_slot, exact_snap.t0_vis_toks.data(), (uint32_t)exact_snap.t0_vis_toks.size());
        out_toks = exact_snap.t0_vis_toks;
        return true;
    }

    // Back up 44.5 MiB DFlash2 KV into an idle long slot AFTER cycle 1 (deferred, ~0.05 ms GPU blit) so exact-repeat
    // stays 100% live even if the first request generates > 128 tokens!
    void backup_exact_df2_kv(uint32_t backup_slot) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (!exact_snap.valid || kv_mode != KV_LONG_32K || !weights.dflash2.loaded) return;
        if (backup_slot >= long_n || backup_slot == exact_snap.slot_id) return;
        if (slot_pos[exact_snap.slot_id] < exact_snap.exact_len) return;
        if ((slot_pos[exact_snap.slot_id] - exact_snap.exact_len) >= (DF2_RING - DF2_WIN)) return;
        flush_pending_observe();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        size_t dsz = (size_t)DF2_HKV * DF2_RING * HD * 2ull;
        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
            mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + exact_snap.slot_id * dsz,
                            df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + backup_slot * dsz, dsz);
            mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + exact_snap.slot_id * dsz,
                            df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + backup_slot * dsz, dsz);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        exact_snap.df2_backed_up = true;
        exact_snap.df2_backup_slot = backup_slot;
    }

    bool matches_exact_repeat(const std::vector<uint32_t>& pids) const {
        if (!exact_snap.valid || kv_mode != KV_LONG_32K) return false;
        if (pids.size() != exact_snap.prompt_ids.size() || pids.empty()) return false;
        return std::memcmp(pids.data(), exact_snap.prompt_ids.data(), pids.size() * sizeof(uint32_t)) == 0;
    }

    // Restores full-prompt state in ~0.12 ms (zero target KV blits when dst_slot == exact_snap.slot_id!)
    // T == 0.0 -> returns cached exact first_argmax (0 GPU kernels!); T > 0.0 -> runs 1-row lm_head (~0.95 ms, bit-exact!).
    bool try_exact_repeat_hit(uint32_t dst_slot, const std::vector<uint32_t>& pids,
                              float temperature, float top_p, int top_k, uint64_t seed,
                              uint32_t* out_first_tok) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (!matches_exact_repeat(pids) || dst_slot >= long_n) return false;
        uint32_t src = exact_snap.slot_id;
        uint32_t plen = exact_snap.exact_len;
        if (src >= long_n || slot_pos[src] < plen) return false;
        uint32_t extra = slot_pos[src] - plen;
        if (extra >= (SWA_RING - SWA_WIN)) return false;
        if (!use_dflash2() && weights.dspark.loaded && extra >= (DSP_CTX_RING - SWA_WIN)) return false;

        flush_pending_conv_rollbacks();
        // Flush any pending prefill observe on src BEFORE resetting positions!
        if (pending_obs_list[src].valid) flush_pending_observe();
        bool df2_live = (!use_dflash2() || extra < (DF2_RING - DF2_WIN));
        if (!df2_live && !exact_snap.df2_backed_up) return false;
        if (use_dflash2() && df2_live && dsp_committed[src] < plen) return false;

        if (dst_slot != src) {
            bool saved_valid = exact_snap.valid;
            copy_slot_state(src, dst_slot, plen);
            exact_snap.valid = saved_valid;
        }
        if (use_dflash2() && !df2_live && exact_snap.df2_backed_up) {
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            size_t dsz = (size_t)DF2_HKV * DF2_RING * HD * 2ull;
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + exact_snap.df2_backup_slot * dsz,
                                df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * dsz, dsz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + exact_snap.df2_backup_slot * dsz,
                                df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * dsz, dsz);
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        }

        // Restore exact post-prefill 3-row conv states (~0.12 ms unified-memory memcpy!)
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, exact_snap.conv_k.data()    + (size_t)v * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, exact_snap.conv_v.data()    + (size_t)v * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)dst_slot * 3u * H,     exact_snap.conv_attn.data() + (size_t)v * 3u * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)dst_slot * 3u * H,     exact_snap.conv_mlp.data()  + (size_t)v * 3u * H,     3u * H * 4u);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            std::memcpy(dsp_f_rnn[dst_slot].cpu_ptr, exact_snap.dsp_rnn, (size_t)H * 2ull);
        }

        pending_obs_list[dst_slot].valid = false;
        slot_pos[dst_slot] = plen;
        dsp_committed[dst_slot] = plen;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
        slot_hist[dst_slot].clear();
        hist_append(dst_slot, pids.data(), plen);

        uint32_t tok = exact_snap.first_argmax;
        if (temperature > 0.0f) {
            rng.seed((uint32_t)seed);
            std::memcpy(norm_q.cpu_ptr, exact_snap.final_h, (size_t)H * sizeof(uint16_t));
            last_gpu_topk_k = 0u;
            last_gpu_topk_rows = 0u;
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            InkGemmParams gp{1u, VOCAB, H, 1u /*softcap30*/};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
            tok = sample_row(0, temperature, top_p, top_k);
        }
        hist_append(dst_slot, &tok, 1u);
        *out_first_tok = tok;
        return true;
    }

    // Move 37 R5: Single-Pass Deferred Prefix Checkpoint (called AFTER first token is emitted to SSE!)
    // Copies active KV window + single-pass ckpt_* conv states + DFlash2/DSpark KV (~0.8 ms GPU blit, zero extra prefill pass!)
    void commit_prefix_checkpoint(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        uint32_t long_n = std::min(n_slots, LONG_SLOTS);
        if (kv_mode != KV_LONG_32K || src_slot == dst_slot || src_slot >= long_n || dst_slot >= long_n || prefix_len == 0u) return;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        if (slot_hist[src_slot].size() >= prefix_len) {
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + prefix_len);
        } else {
            slot_hist[dst_slot] = slot_hist[src_slot];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = is_glob ? MAX_GLOBAL_CTX : SWA_RING;
            if (is_glob) {
                uint32_t copy_n = std::min(prefix_len, ring);
                size_t nbytes = (size_t)copy_n * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_b = ((size_t)src_slot * HKV + kh) * ring * HD * 2ull;
                    size_t dst_b = ((size_t)dst_slot * HKV + kh) * ring * HD * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_b, k_cache[v].buf, k_cache[v].offset + dst_b, nbytes);
                    mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_b, v_cache[v].buf, v_cache[v].offset + dst_b, nbytes);
                }
            } else {
                uint32_t win = std::min(prefix_len, SWA_WIN);
                uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                uint32_t n1 = std::min(win, SWA_RING - lo);
                uint32_t n2 = win - n1;
                size_t b1 = (size_t)n1 * HD * 2ull;
                size_t b2 = (size_t)n2 * HD * 2ull;
                size_t lo_b = (size_t)lo * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_h = ((size_t)src_slot * HKV + kh) * SWA_RING * HD * 2ull;
                    size_t dst_h = ((size_t)dst_slot * HKV + kh) * SWA_RING * HD * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h + lo_b, k_cache[v].buf, k_cache[v].offset + dst_h + lo_b, b1);
                    mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h + lo_b, v_cache[v].buf, v_cache[v].offset + dst_h + lo_b, b1);
                    if (n2 > 0u) {
                        mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h, k_cache[v].buf, k_cache[v].offset + dst_h, b2);
                        mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h, v_cache[v].buf, v_cache[v].offset + dst_h, b2);
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, ckpt_k[v].buf,    ckpt_k[v].offset,    k_conv_st[v].buf,    k_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_v[v].buf,    ckpt_v[v].offset,    v_conv_st[v].buf,    v_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_attn[v].buf, ckpt_attn[v].offset, attn_conv_st[v].buf, attn_conv_st[v].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, ckpt_mlp[v].buf,  ckpt_mlp[v].offset,  mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + dst_slot * h_csz,  h_csz);
        }
        if (!use_dflash2() && weights.dspark.loaded) {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t sz = (size_t)HKV * DSP_CTX_RING * HD * 2ull;
                mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
            }
            mm_enc_copy_buf(ctx, ckpt_dsp_f_rnn.buf, ckpt_dsp_f_rnn.offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        }
        if (weights.dflash2.loaded) {
            size_t dsz = (size_t)DF2_HKV * DF2_RING * HD * 2ull;
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + src_slot * dsz, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * dsz, dsz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + src_slot * dsz, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * dsz, dsz);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    void rollback_slot_conv(uint32_t slot, uint32_t accepted, uint32_t n_drafts, bool var_xp = false) {
        uint32_t rejected = n_drafts - accepted;
        if (rejected == 0) return;
        slot_pos[slot] -= rejected;
        uint32_t keep = accepted + 1u;
        size_t xp_base = var_xp ? ((size_t)slot * 11u) : 0ull;
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_k[v].cpu_ptr    + (xp_base + keep) * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_v[v].cpu_ptr    + (xp_base + keep) * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     (float*)xp_attn[v].cpu_ptr + (xp_base + keep) * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     (float*)xp_mlp[v].cpu_ptr  + (xp_base + keep) * H,     3u * H * 4u);
        }
    }

    // Move 37 R3: Bit-exact multi-branch tree conv rollback + unified-memory KV/taps commit (<0.02 ms, zero extra GPU CB!)
    void commit_tree_branch_state(uint32_t slot, uint32_t p0, uint32_t B, uint32_t br_off, uint32_t accepted, bool need_kv_blit) {
        uint32_t idx[3];
        if (accepted == 0u)      { idx[0] = 1u; idx[1] = 2u; idx[2] = 3u; }
        else if (accepted == 1u) { idx[0] = 2u; idx[1] = 3u; idx[2] = 3u + br_off; }
        else if (accepted == 2u) { idx[0] = 3u; idx[1] = 3u + br_off; idx[2] = 3u + br_off + 1u; }
        else                     { idx[0] = 3u + br_off + accepted - 3u; idx[1] = idx[0] + 1u; idx[2] = idx[0] + 2u; }

        for (uint32_t v = 0; v < N_VISITS; ++v) {
            float* kc = (float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* vc = (float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* ac = (float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H;
            float* mc = (float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H;
            const float* xk = (const float*)xp_k[v].cpu_ptr;
            const float* xv = (const float*)xp_v[v].cpu_ptr;
            const float* xa = (const float*)xp_attn[v].cpu_ptr;
            const float* xm = (const float*)xp_mlp[v].cpu_ptr;
            for (uint32_t j = 0; j < 3u; ++j) {
                std::memcpy(kc + j * 1024u, xk + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(vc + j * 1024u, xv + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(ac + j * H,     xa + (size_t)idx[j] * H,     H * 4u);
                std::memcpy(mc + j * H,     xm + (size_t)idx[j] * H,     H * 4u);
            }
            if (need_kv_blit && accepted > 0u) {
                const bool is_glob = weights.layers[VISIT_ORDER[v]].is_global;
                const uint32_t ring = active_kv_ring(v);
                const size_t slot_off = (size_t)slot * HKV * ring * HD;
                uint16_t* kbuf = (uint16_t*)active_k_slice(v).cpu_ptr + slot_off;
                uint16_t* vbuf = (uint16_t*)active_v_slice(v).cpu_ptr + slot_off;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t hoff = (size_t)kh * ring * HD;
                    for (uint32_t i = 0; i < accepted; ++i) {
                        uint32_t sp = p0 + br_off + i;
                        uint32_t dp = p0 + 1u + i;
                        uint32_t si = is_glob ? sp : (sp % ring);
                        uint32_t di = is_glob ? dp : (dp % ring);
                        std::memcpy(kbuf + hoff + (size_t)di * HD, kbuf + hoff + (size_t)si * HD, HD * 2u);
                        std::memcpy(vbuf + hoff + (size_t)di * HD, vbuf + hoff + (size_t)si * HD, HD * 2u);
                    }
                }
            }
        }
        if (need_kv_blit && accepted > 0u) {
            uint16_t* ct = (uint16_t*)capture_taps.cpu_ptr;
            for (uint32_t ti = 0; ti < DSP_N_TAPS; ++ti) {
                size_t tbase = (size_t)ti * B * H;
                std::memmove(ct + tbase + H, ct + tbase + (size_t)br_off * H, (size_t)accepted * H * 2u);
            }
        }
    }

    void get_top5(uint32_t row_idx, uint32_t out_ids[5], float out_vals[5]) const {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        for (int k = 0; k < 5; ++k) { out_ids[k] = 0; out_vals[k] = -1e30f; }
        for (uint32_t i = 0; i < VOCAB; ++i) {
            float v = lg[i];
            if (v > out_vals[4]) {
                int pos = 4;
                while (pos > 0 && v > out_vals[pos - 1]) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos]  = out_ids[pos - 1];
                    --pos;
                }
                out_vals[pos] = v;
                out_ids[pos]  = i;
            }
        }
    }

private:
    struct InkEmbedParams { uint32_t rows, H; };
    struct InkScatterMmParams { uint32_t count, H; };
    struct InkNormParams { uint32_t rows, H, in_is_f32, out_is_f32; };
    struct InkARParams { uint32_t rows, n_blocks, rows_stride, n_queries, H, save_hn_slot, partial_is_f32, flags; };
    struct InkLoopParams { uint32_t rows, msg_idx, rows_stride, _pad; };
    struct InkConvParams {
        uint32_t L, C, x_stride, x_col_off, flags, state_stride, n_slots, rows_per_slot;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64];
    };
    struct InkFusedConvPrepParams {
        uint32_t rows, in_stride, r_col_off, kv_ring, prep_flags, log_floor;
        float log_alpha;
        uint32_t tree_base_pos;
        uint64_t slot_kv_stride;
        uint32_t k_stride, k_col_off, v_stride, v_col_off, conv_flags, n_slots, rows_per_slot, _pad0;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64];
    };
    struct InkPrepParams { uint32_t rows, in_stride, r_col_off, kv_ring, is_global, log_floor; float log_alpha; uint32_t tree_base_pos; uint64_t slot_kv_stride; };
    struct InkAttnParams { uint32_t rows, in_stride, gate_col_off, sink_col_off, kv_ring, window, num_splits, tree_base_pos; uint64_t slot_kv_stride; uint32_t tree_br_off[4]; };
    struct InkFlashParams { uint32_t L, start_pos, in_stride, gate_col_off, sink_col_off, kv_ring, window, _pad0; uint64_t slot_kv_off; };
    struct InkFlashSkParams { uint32_t L, start_pos, in_stride, gate_col_off, sink_col_off, kv_ring, window, num_splits; uint64_t slot_kv_off; };
    static_assert(sizeof(InkFusedConvPrepParams) == 840, "InkFusedConvPrepParams ABI mismatch");
    static_assert(sizeof(InkPrepParams) == 40, "InkPrepParams ABI mismatch");
    static_assert(sizeof(InkAttnParams) == 56, "InkAttnParams ABI mismatch");
    static_assert(sizeof(InkFlashParams) == 40, "InkFlashParams ABI mismatch");
    static_assert(sizeof(InkFlashSkParams) == 40, "InkFlashSkParams ABI mismatch");
    struct InkGemmParams { uint32_t M, N, K, flags; };
    struct InkArgmaxParams { uint32_t M, V; };
    struct InkTopkParams { uint32_t B, V, K, chunks; };
    struct InkRouteParams { uint32_t M, H, E, top_k; float route_scale; };
    struct InkFusedRouteBucketParams { uint32_t M, SK, grid_x_gu, grid_x_down; float route_scale; };
    struct InkSplitRouteParams {
        uint32_t M, SK, c_grp_max, c_nax16_max;
        uint32_t gx_grp_gu, gx_grp_dn, gx_nax_gu, gx_nax_dn, gx_gather;
        float route_scale;
    };
    struct InkBucketParams { uint32_t num_routes, num_experts, grid_x_gu, grid_x_down; };
    struct InkNaxBucketParams { uint32_t num_routes, grid_x_gu, grid_x_down, _pad; };
    struct InkMoeParams { uint32_t M, N, K, top_k; };
    struct InkDsparkFuseParams { uint32_t count, stride_m, row_off, n_taps; };
    struct InkDsparkSplitParams { uint32_t rows, mode; };
    struct InkDsparkQkvParams { uint32_t rows, base_pos, kv_ring, mode, batched_blk; uint32_t slot_base_pos[64]; };
    struct InkDsparkAttnParams { uint32_t block_size, committed, kv_ring, window, n_slots; uint32_t slot_committed[64], slot_phys[64]; };
    struct InkElemParams { uint32_t count, H; };
    struct InkMarkovRnnParams { uint32_t step, use_buf_tok, tok_id, _pad; };
    struct InkMarkovLogitsParams { uint32_t V, step, n_groups, _pad; };
    struct InkQ4Params { uint32_t M, N, K, _pad; };

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K, bool allow_sk = true) {
        InkGemmParams gp{M, N, K, 0};
        uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, w_addr);
        mm_argtable_set_addr(at, 2, y_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_argtable(ctx, at);
        if (M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_b1);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 4u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb4);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 8u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb58);
            mm_enc_dispatch_tg(ctx, (N + 3u) >> 2, 1, 1, 128, 1, 1);
        } else if (M <= 16u) {
            if (allow_sk && N <= 2304u && K >= 2304u) {
                uint32_t SK = (N <= 1024u) ? 4u : 2u;
                InkGemmParams skp{M, N, K, SK};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M + 15u) >> 4, 128, 1, 1);
                enc_barrier();

                InkGemmParams rp{M, N, SK, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, y_addr);
                mm_argtable_set_addr(at, 2, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (M * N + 255u) >> 8, 1, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m16_n32);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, (M + 15u) >> 4, 1, 128, 1, 1);
            }
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m32_dd);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else {
            if (bf16_r10_mode == 1 && p_gemm_bf16_nax_r10_m64) {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_r10_m64);
                mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m64);
                mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
            }
        }
    }

    void encode_visit(uint32_t v, uint32_t M, uint32_t n_slots_in, uint32_t rows_per_slot,
                      uint32_t base_slot, bool is_prefill, uint32_t prefill_start_pos,
                      bool save_xp, bool capture_dspark, bool capture_diag, uint32_t max_pos_in_batch,
                      const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                      uint32_t ckpt_local = 0u) {
        const uint32_t l = VISIT_ORDER[v];
        const auto& lw = weights.layers[l];
        const bool is_boundary = (l % ATTN_RES_BLOCK == 0u);
        const uint32_t blocks_in = (l + ATTN_RES_BLOCK - 1u) / ATTN_RES_BLOCK;
        const bool use_ctrl = (v >= 18u && v < 42u); // Passes 2 & 3 of L6..17
        const bool var_mode = (var_lay != nullptr && var_lay->enabled);
        const bool tree_mode = (!var_mode && tree_lay != nullptr && tree_lay->enabled);
        auto make_cp = [&](uint32_t C, uint32_t x_stride, uint32_t x_col_off, uint32_t flags) -> InkConvParams {
            InkConvParams cp{var_mode ? M : rows_per_slot, C, x_stride, x_col_off,
                             flags | (var_mode ? 32u : 0u) | (tree_mode ? 64u : 0u), 3u * C, n_slots_in, rows_per_slot,
                             {}, {}, {}};
            for (uint32_t i = 0u; i < MAX_SLOTS; ++i) cp.slot_id[i] = i;
            if (var_mode) {
                for (uint32_t i = 0; i < n_slots_in; ++i) {
                    cp.slot_off[i] = var_lay->off[i];
                    cp.slot_cnt[i] = var_lay->cnt[i];
                    cp.slot_id[i]  = var_lay->id[i];
                }
            } else if (tree_mode) {
                for (uint32_t i = 0; i < 4u; ++i) cp.slot_off[i] = tree_lay->br_off[i];
            }
            return cp;
        };

        // Loop pass transitions at l == LOOP_START (v = 6, 18, 30)
        if (l == LOOP_START) {
            if (v == LOOP_START) {
                mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset, entry_buf.buf, entry_buf.offset, (size_t)M * H * 2ull);
            } else {
                InkLoopParams lp{M, 0u, M, 0u};
                uint64_t pa = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_loop_messages_norm);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, loop_messages.gpu_addr);
                mm_argtable_set_addr(at, 3, entry_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                enc_barrier();
            }
        }

        // DSpark tap capture before visits {5, 23, 41}
        if (capture_dspark) {
            for (uint32_t ti = 0; ti < 3u; ++ti) {
                if (DSP_TAPS[ti] == v) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset,
                                    capture_taps.buf, capture_taps.offset + (size_t)ti * M * H * 2ull,
                                    (size_t)M * H * 2ull);
                }
            }
        }
        // Layer diagnostic capture
        if (capture_diag) {
            static constexpr uint32_t dvids[7] = {0, 5, 6, 17, 18, 30, 42};
            for (uint32_t di = 0; di < 7u; ++di) {
                if (dvids[di] == v) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset + (size_t)(M - 1u) * H * 2ull,
                                    diag_buf.buf, diag_buf.offset + (size_t)di * H * 2ull,
                                    (size_t)H * 2ull);
                }
            }
        }

        // 0 & 1. Attention input AttnRes (+ Fused Wave 2B Controllers on Passes 2 & 3) + RMSNorm
        if (!use_ctrl) {
            uint32_t nq = (l == 0u) ? 0u : (lw.is_global ? 3u : 1u);
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, (l > 0u) ? lw.attn_query.gpu_addr : lw.mlp_query.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            enc_barrier();
        } else if (M <= 8u && dbg_use_loop_full) {
            // Wave 2C: Full-fused cross_pass_msg + AttnRes + ctrl_down + forget/gain + RMSNorm (-48 barriers!)
            uint32_t nq = lw.is_global ? 3u : 1u;
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 1u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_loop_attn_full);
            mm_argtable_set_addr(at, 0,  blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1,  h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2,  lw.attn_query.gpu_addr);
            mm_argtable_set_addr(at, 3,  weights.cross_pass_queries.gpu_addr + (uint64_t)(l - LOOP_START) * 4ull * H * 4ull);
            mm_argtable_set_addr(at, 4,  loop_messages.gpu_addr);
            mm_argtable_set_addr(at, 5,  msg_4_buf.gpu_addr);
            mm_argtable_set_addr(at, 6,  lw.ctrl[0].down_w.gpu_addr);
            mm_argtable_set_addr(at, 7,  lw.ctrl[1].down_w.gpu_addr);
            mm_argtable_set_addr(at, 8,  lw.ctrl[2].down_w.gpu_addr);
            mm_argtable_set_addr(at, 9,  lw.ctrl[0].forget_wt.gpu_addr);
            mm_argtable_set_addr(at, 10, lw.ctrl[1].forget_wt.gpu_addr);
            mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
            mm_argtable_set_addr(at, 12, lw.ctrl[0].gain_wt.gpu_addr);
            mm_argtable_set_addr(at, 13, lw.ctrl[1].gain_wt.gpu_addr);
            mm_argtable_set_addr(at, 14, lw.ctrl[2].gain_wt.gpu_addr);
            mm_argtable_set_addr(at, 15, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 16, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 17, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 18, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 19, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 20, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 21, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
            enc_barrier();
        } else {
            // Fused cross_pass_msg + AttnRes + 3x ctrl_prep_mixed in 1 dispatch & 1 barrier!
            uint32_t nq = lw.is_global ? 3u : 1u;
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 1u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_loop_attn_prep);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_query.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.cross_pass_queries.gpu_addr + (uint64_t)(l - LOOP_START) * 4ull * H * 4ull);
            mm_argtable_set_addr(at, 4, loop_messages.gpu_addr);
            mm_argtable_set_addr(at, 5, msg_4_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, ar_out_f32[0].gpu_addr);
            mm_argtable_set_addr(at, 7, ar_out_f32[1].gpu_addr);
            mm_argtable_set_addr(at, 8, ar_out_f32[2].gpu_addr);
            mm_argtable_set_addr(at, 9, ctrl_mixed[0].gpu_addr);
            mm_argtable_set_addr(at, 10, ctrl_mixed[1].gpu_addr);
            mm_argtable_set_addr(at, 11, ctrl_mixed[2].gpu_addr);
            mm_argtable_set_addr(at, 12, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            enc_barrier();

            if (M <= 16u) {
                InkLoopParams lp{M, 0u, M, lw.is_global ? 1u : 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_ctrl_down_qkv_b16);
                mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                mm_argtable_set_addr(at, 3, lw.ctrl[0].down_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.ctrl[1].down_w.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.ctrl[2].down_w.gpu_addr);
                mm_argtable_set_addr(at, 6, ctrl_state[0].gpu_addr);
                mm_argtable_set_addr(at, 7, ctrl_state[1].gpu_addr);
                mm_argtable_set_addr(at, 8, ctrl_state[2].gpu_addr);
                mm_argtable_set_addr(at, 9, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 3, 1, 128, 1, 1);
                enc_barrier();

                if (M >= (uint32_t)ctrl_nax_min_m) {
                    // Move 37 R8: Single-instruction zero-barrier NAX controller mix (216 TGs, 1x weight read vs M scalar reads!)
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        uint64_t src_addr = lw.is_global ? ar_out_f32[ci].gpu_addr : ar_out_f32[0].gpu_addr;
                        InkLoopParams lpc{M, ci, M, 0u};
                        uint64_t plc = mm_push_constants(ctx, &lpc, sizeof(lpc));
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax_m16);
                        mm_argtable_set_addr(at, 0, src_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[ci].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[ci].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 6, plc);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 1, 1, 128, 1, 1);
                    }
                    enc_barrier();
                    InkLoopParams lp_n{M, 0u, M, 0u};
                    uint64_t pln = mm_push_constants(ctx, &lp_n, sizeof(lp_n));
                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pln);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    enc_barrier();
                } else if (M >= 6u && dbg_use_ctrl_qkv) {
                    mm_enc_set_pipeline(ctx, p_ctrl_apply_norm_qkv);
                    mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                    mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr);
                    mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 13, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 14, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 15, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 16, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 17, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 18, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 19, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    enc_barrier();
                } else {
                    mm_enc_set_pipeline(ctx, p_ctrl_mix_qkv_h);
                    mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                    mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr);
                    mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 13, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 14, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 15, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 16, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 36, 3u * M, 1, 64, 1, 1);
                    enc_barrier();

                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    enc_barrier();
                }
            } else {
                if (M <= 512u || (use_ctrl_sk_r10 && M <= 2048u)) {
                    // Move 37 R8/R9/R10: Split-K BM=32 NAX for all 3 ctrl_down (N=64, K=4608) in parallel -> 48-768 TGs!
                    const uint32_t sk_c = (M <= 64u) ? 8u : ((M <= 512u) ? 4u : 2u);
                    const size_t sk_stride = (((size_t)sk_c * M * GATE_RANK * 4ull) + 255ull) & ~255ull;
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        InkGemmParams skp{M, GATE_RANK, 2u * H, sk_c};
                        uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                        mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.ctrl[ci].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, sk_partial.gpu_addr + (size_t)ci * sk_stride);
                        mm_argtable_set_addr(at, 3, psk);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (GATE_RANK + 31u) >> 5, sk_c, (M + 31u) >> 5, 128, 1, 1);
                    }
                    enc_barrier();
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        InkGemmParams rp{M, GATE_RANK, sk_c, 0u};
                        uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                        mm_enc_set_pipeline(ctx, p_sk_reduce);
                        mm_argtable_set_addr(at, 0, sk_partial.gpu_addr + (size_t)ci * sk_stride);
                        mm_argtable_set_addr(at, 1, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 2, pr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (M * GATE_RANK + 255u) >> 8, 1, 1, 256, 1, 1);
                    }
                    enc_barrier();
                } else {
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        encode_bf16_linear(ctrl_mixed[ci].gpu_addr, lw.ctrl[ci].down_w.gpu_addr,
                                           ctrl_state[ci].gpu_addr, M, GATE_RANK, 2u * H, false);
                    }
                    enc_barrier();
                }
                if (M >= 64u) {
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        uint64_t src_addr = lw.is_global ? ar_out_f32[ci].gpu_addr : ar_out_f32[0].gpu_addr;
                        InkLoopParams lp{M, ci, M, 0u};
                        uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                        mm_argtable_set_addr(at, 0, src_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[ci].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[ci].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
                    }
                    enc_barrier();
                    InkLoopParams lp_n{M, 0u, M, 0u};
                    uint64_t pln = mm_push_constants(ctx, &lp_n, sizeof(lp_n));
                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pln);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    enc_barrier();
                } else {
                    uint64_t nw_addrs[3] = {
                        lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr,
                        lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr,
                        lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr
                    };
                    uint64_t dst_addrs[3] = { norm_q.gpu_addr, norm_k.gpu_addr, norm_v.gpu_addr };
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        uint64_t src_addr = lw.is_global ? ar_out_f32[ci].gpu_addr : ar_out_f32[0].gpu_addr;
                        InkLoopParams lp{M, ci, M, 0u};
                        uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_norm);
                        mm_argtable_set_addr(at, 0, src_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[ci].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[ci].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, nw_addrs[ci]);
                        mm_argtable_set_addr(at, 6, dst_addrs[ci]);
                        mm_argtable_set_addr(at, 7, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                    }
                    enc_barrier();
                }
            }
        }

        // 2 & 3. QKV/R/Gate/Sink projections + Fused K/V conv + QKV prep (-48 barriers in decode/verify!)
        const bool par_conv = (!var_mode && !save_xp && n_slots_in == 1u && rows_per_slot >= 64u);
        const uint32_t conv_ty = par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots_in;
        uint32_t in_stride, r_off, gate_off, sink_off;
        uint64_t k_src_addr, v_src_addr;
        uint32_t k_stride, k_col_off, v_stride, v_col_off;
        size_t conv_st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * 1024u * 4ull);
        if (!lw.is_global && !lw.is_looped) {
            in_stride = 8600u; r_off = 5120u; gate_off = 5504u; sink_off = 8576u;
            k_src_addr = in_proj_out.gpu_addr; k_stride = in_stride; k_col_off = 3072u;
            v_src_addr = in_proj_out.gpu_addr; v_stride = in_stride; v_col_off = 4096u;
            encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H);
            enc_barrier();
        } else if (!lw.is_global && lw.is_looped) {
            in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
            k_src_addr = k_proj_out.gpu_addr; k_stride = 1024u; k_col_off = 0u;
            v_src_addr = v_proj_out.gpu_addr; v_stride = 1024u; v_col_off = 0u;
            uint64_t ka = use_ctrl ? norm_k.gpu_addr : norm_q.gpu_addr;
            uint64_t va = use_ctrl ? norm_v.gpu_addr : norm_q.gpu_addr;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
            encode_bf16_linear(ka, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1024u, H, false);
            encode_bf16_linear(va, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1024u, H, false);
            enc_barrier();
        } else {
            in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
            k_src_addr = k_proj_out.gpu_addr; k_stride = 1056u; k_col_off = 0u;
            v_src_addr = v_proj_out.gpu_addr; v_stride = 1056u; v_col_off = 0u;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
            encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1056u, H, false);
            encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1056u, H, false);
            enc_barrier();
        }

        const uint32_t kv_ring = active_kv_ring(v);
        const uint64_t kc_addr = active_k_slice(v).gpu_addr;
        const uint64_t vc_addr = active_v_slice(v).gpu_addr;
        const uint64_t slot_kv_stride = (uint64_t)HKV * (uint64_t)kv_ring * (uint64_t)HD;
        const uint64_t base_slot_kv_off = (uint64_t)base_slot * slot_kv_stride;
        uint32_t eff_ctx_pf = lw.is_global ? (max_pos_in_batch + 1u) : std::min(max_pos_in_batch + 1u, SWA_WIN);
        // Move 37 R9/R10: Zero-RSS Split-KV NAX FlashPrefill on warm prefix tails (M=8..63, eff_ctx>=2048 -> reads 16K..1M KV ONCE!)
        // + NAX FlashAttention on single-slot contiguous verify B>=64 (K=63/K=127 PLD!)
        const bool single_contig = !var_mode && !tree_mode && (n_slots_in == 1u);
        const bool use_flash_sk = is_prefill && single_contig && (M >= 8u && M < 64u) && (eff_ctx_pf >= 2048u);
        const bool use_flash_pf = single_contig && (M >= 64u || (is_prefill && M >= 16u && prefill_start_pos < 1024u));
        if (!par_conv && dbg_use_conv_prep) {
            uint32_t prep_flags = (lw.is_global ? 1u : 0u) | ((use_flash_pf || use_flash_sk) ? 2u : 0u) | (tree_mode ? 4u : 0u);
            InkConvParams cp_ref = make_cp(1024u, k_stride, k_col_off, (save_xp ? 16u : 0u));
            InkFusedConvPrepParams fp{};
            fp.rows = M; fp.in_stride = in_stride; fp.r_col_off = r_off; fp.kv_ring = kv_ring;
            fp.prep_flags = prep_flags; fp.log_floor = 8192u; fp.log_alpha = 0.1f;
            fp.tree_base_pos = tree_mode ? tree_lay->base_pos : 0u;
            fp.slot_kv_stride = slot_kv_stride;
            fp.k_stride = k_stride; fp.k_col_off = k_col_off; fp.v_stride = v_stride; fp.v_col_off = v_col_off;
            fp.conv_flags = cp_ref.flags; fp.n_slots = n_slots_in; fp.rows_per_slot = rows_per_slot;
            for (uint32_t i = 0u; i < MAX_SLOTS; ++i) {
                fp.slot_off[i] = cp_ref.slot_off[i];
                fp.slot_cnt[i] = cp_ref.slot_cnt[i];
                fp.slot_id[i]  = cp_ref.slot_id[i];
            }
            uint64_t pfp = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_conv_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, k_src_addr);
            mm_argtable_set_addr(at, 2, v_src_addr);
            mm_argtable_set_addr(at, 3, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 5, k_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 6, v_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 7, xp_k[v].gpu_addr);
            mm_argtable_set_addr(at, 8, xp_v[v].gpu_addr);
            mm_argtable_set_addr(at, 9, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 10, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 11, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 12, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 13, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 14, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 15, kc_addr);
            mm_argtable_set_addr(at, 16, vc_addr);
            mm_argtable_set_addr(at, 17, pfp);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, std::max(M, n_slots_in), 40, 1, 128, 1, 1);
            enc_barrier();
        } else {
            if (!lw.is_global) {
                InkConvParams cp_k = make_cp(1024u, k_stride, k_col_off, 0u);
                if (par_conv) cp_k.slot_off[0] = ckpt_local;
                uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
                mm_enc_set_pipeline(ctx, p_short_conv_prefill);
                mm_argtable_set_addr(at, 0, k_src_addr);
                mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[v].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, k_src_addr);
                mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 5, xp_k[v].gpu_addr);
                mm_argtable_set_addr(at, 6, pk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);

                InkConvParams cp_v = make_cp(1024u, v_stride, v_col_off, 2u);
                if (par_conv) cp_v.slot_off[0] = ckpt_local;
                uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
                mm_argtable_set_addr(at, 0, v_src_addr);
                mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, v_conv_st[v].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, v_src_addr);
                mm_argtable_set_addr(at, 4, v_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 5, xp_v[v].gpu_addr);
                mm_argtable_set_addr(at, 6, pv);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);
            } else {
                InkConvParams cp_k = make_cp(1024u, 1056u, 0u, 0u);
                if (par_conv) cp_k.slot_off[0] = ckpt_local;
                uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
                mm_enc_set_pipeline(ctx, p_dynamic_conv_prefill);
                mm_argtable_set_addr(at, 0, k_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[v].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, k_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 4, xp_k[v].gpu_addr);
                mm_argtable_set_addr(at, 5, pk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);

                InkConvParams cp_v = make_cp(1024u, 1056u, 0u, 2u);
                if (par_conv) cp_v.slot_off[0] = ckpt_local;
                uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
                mm_argtable_set_addr(at, 0, v_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, v_conv_st[v].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, v_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 4, xp_v[v].gpu_addr);
                mm_argtable_set_addr(at, 5, pv);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);
            }
            enc_barrier();
            mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset, k_conv_st[v].buf, k_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
            mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset, v_conv_st[v].buf, v_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
            if (par_conv && ckpt_local > 0u) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + 3ull * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + 3ull * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
            }

            uint32_t prep_flags = (lw.is_global ? 1u : 0u) | ((use_flash_pf || use_flash_sk) ? 2u : 0u);
            InkPrepParams pp{M, in_stride, r_off, kv_ring, prep_flags, 8192u, 0.1f, 0u, slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx, p_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 5, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, kc_addr);
            mm_argtable_set_addr(at, 10, vc_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 40, 1, 128, 1, 1);
            enc_barrier();
        }

        // 4. Banded-Sink Attention + fused sigmoid(gate_attn)
        if (use_flash_pf) {
            InkFlashParams fp{M, prefill_start_pos, in_stride, gate_off, sink_off, kv_ring,
                              lw.is_global ? 0u : SWA_WIN, 0u, base_slot_kv_off};
            uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
            const bool run_bk128 = use_fa_bk128 && p_attn_prefill_flash_nax_bk128 && ((kv_ring % 128u) == 0u) && (M >= 64u);
            mm_enc_set_pipeline(ctx, run_bk128 ? p_attn_prefill_flash_nax_bk128 : p_attn_prefill_flash_nax);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, kc_addr);
            mm_argtable_set_addr(at, 4, vc_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            enc_barrier();
        } else if (use_flash_sk) {
            uint32_t max_sp_mem = std::max<uint32_t>(1u, PART_ROW_SPLITS / std::max<uint32_t>(1u, M));
            uint32_t n_splits = (eff_ctx_pf > 32768u)
                ? std::min<uint32_t>(std::min<uint32_t>(MAX_SPLITS, max_sp_mem), std::max<uint32_t>(8u, eff_ctx_pf / 2048u))
                : ((M <= 32u) ? std::min<uint32_t>(8u, std::max<uint32_t>(4u, eff_ctx_pf / 2048u)) : 4u);
            InkFlashSkParams fsp{M, prefill_start_pos, in_stride, gate_off, sink_off, kv_ring,
                                 lw.is_global ? 0u : SWA_WIN, n_splits, base_slot_kv_off};
            uint64_t pa = mm_push_constants(ctx, &fsp, sizeof(fsp));
            mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax_sk);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, kc_addr);
            mm_argtable_set_addr(at, 4, vc_addr);
            mm_argtable_set_addr(at, 5, part_o.gpu_addr);
            mm_argtable_set_addr(at, 6, part_ml.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, n_splits, 128, 1, 1);
            enc_barrier();

            InkAttnParams ap{M, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, n_splits, 0u, slot_kv_stride, {0u, 0u, 0u, 0u}};
            uint64_t pm = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_attn_merge_gate);
            mm_argtable_set_addr(at, 0, part_o.gpu_addr);
            mm_argtable_set_addr(at, 1, part_ml.gpu_addr);
            mm_argtable_set_addr(at, 2, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 3, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 4, pm);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M * HQ, 1, 1, 128, 1, 1);
            enc_barrier();
        } else {
            // Move 37 R10: Shared-KV Multi-Row Block-Grouped Verify SDPA (B_r <= 8 contiguous/slot, 8x fewer KV loads!)
            uint32_t max_vlay_cnt = 0u;
            if (var_mode && var_lay) {
                for (uint32_t i = 0u; i < n_slots_in; ++i) max_vlay_cnt = std::max(max_vlay_cnt, var_lay->cnt[i]);
            }
            const bool use_blk_attn = use_blk_verify_attn && p_attn_verify_blk_gqa3 &&
                                      var_mode && !tree_mode && n_slots_in >= 8u && M >= 32u &&
                                      max_vlay_cnt >= 2u && max_vlay_cnt <= 8u;
            if (use_blk_attn) {
                InkBlkAttnParams bap{};
                bap.n_slots = n_slots_in;
                bap.in_stride = in_stride;
                bap.gate_col_off = gate_off;
                bap.sink_col_off = sink_off;
                bap.kv_ring = kv_ring;
                bap.window = lw.is_global ? 0u : SWA_WIN;
                bap.slot_kv_stride = slot_kv_stride;
                for (uint32_t i = 0u; i < n_slots_in; ++i) {
                    bap.slot_off[i] = var_lay->off[i];
                    bap.slot_cnt[i] = var_lay->cnt[i];
                    bap.slot_id[i]  = var_lay->id[i];
                }
                uint64_t pbap = mm_push_constants(ctx, &bap, sizeof(bap));
                mm_enc_set_pipeline(ctx, p_attn_verify_blk_gqa3);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
                mm_argtable_set_addr(at, 3, kc_addr);
                mm_argtable_set_addr(at, 4, vc_addr);
                mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, attn_out.gpu_addr);
                mm_argtable_set_addr(at, 8, pbap);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_slots_in, 8, 1, 256, 1, 1);
                enc_barrier();
            } else {
                uint32_t eff_ctx = lw.is_global ? (max_pos_in_batch + 1u) : std::min(max_pos_in_batch + 1u, SWA_WIN);
                uint32_t n_splits = 1u;
                if (eff_ctx >= 1024u && M <= 32u) {
                    if (eff_ctx > 32768u) {
                        uint32_t max_sp_mem = std::max<uint32_t>(1u, PART_ROW_SPLITS / M);
                        n_splits = std::min<uint32_t>(std::min<uint32_t>(MAX_SPLITS, max_sp_mem), std::max<uint32_t>(16u, eff_ctx / 2048u));
                        uint32_t tg_cap = is_ultra ? 2048u : 1024u;
                        if (M * 8u * n_splits > tg_cap) n_splits = std::max<uint32_t>(1u, tg_cap / (M * 8u));
                    } else {
                        n_splits = std::min<uint32_t>(16u, std::max<uint32_t>(2u, eff_ctx / 512u));
                        if (M * 8u * n_splits > 512u) n_splits = std::max<uint32_t>(1u, 512u / (M * 8u));
                    }
                }
                InkAttnParams ap{M, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, n_splits,
                                 tree_mode ? tree_lay->base_pos : 0u, slot_kv_stride,
                                 {tree_mode ? tree_lay->br_off[0] : 0u, tree_mode ? tree_lay->br_off[1] : 0u,
                                  tree_mode ? tree_lay->br_off[2] : 0u, tree_mode ? tree_lay->br_off[3] : 0u}};
                uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
                mm_argtable_set_addr(at, 3, kc_addr);
                mm_argtable_set_addr(at, 4, vc_addr);
                mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr);
                mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, attn_out.gpu_addr);
                mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                mm_argtable_set_addr(at, 10, part_ml.gpu_addr);
                mm_argtable_set_addr(at, 11, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M * 8u, n_splits, 1, 96, 1, 1);
                enc_barrier();

                if (n_splits > 1u) {
                    mm_enc_set_pipeline(ctx, p_attn_merge_gate);
                    mm_argtable_set_addr(at, 0, part_o.gpu_addr);
                    mm_argtable_set_addr(at, 1, part_ml.gpu_addr);
                    mm_argtable_set_addr(at, 2, in_proj_out.gpu_addr);
                    mm_argtable_set_addr(at, 3, attn_out.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M * HQ, 1, 1, 128, 1, 1);
                    enc_barrier();
                }
            }
        }

        // 5. O_proj [2304, 3072] + attn_sconv (+ residual h if !is_boundary) -> res_buf (F32)
        if (M <= 8u && !par_conv && dbg_use_o_sconv) {
            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, 3072u, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, (M == 1u) ? p_gemv_o_sconv_b1 : p_gemv_o_sconv_mb);
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, attn_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_attn[v].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 3u) >> 2, 1, 1, 128, 1, 1);
            enc_barrier();
        } else if (M >= 9u && M <= 128u && !par_conv) {
            constexpr uint32_t SK = 2u;
            const bool use_m32 = (M >= 17u);
            InkGemmParams skp{M, H, 3072u, SK};
            uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
            mm_enc_set_pipeline(ctx, use_m32 ? p_gemm_bf16_nax_sk_m32 : p_gemm_bf16_nax_sk);
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 3, psk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, use_m32 ? ((M + 31u) >> 5) : ((M + 15u) >> 4), 128, 1, 1);
            enc_barrier();

            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, SK, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_sk_attn_sconv);
            mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots_in, 1, 64, 1, 1);
            enc_barrier();
        } else {
            encode_bf16_linear(attn_out.gpu_addr, lw.o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u);
            enc_barrier();
            uint32_t flags = 2u | (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            if (par_conv) cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, o_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            enc_barrier();
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset, attn_conv_st[v].buf, attn_conv_st[v].offset + st_off, 3ull * H * 4ull);
                if (ckpt_local > 0u) {
                    mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset + 3ull * H * 4ull, ckpt_attn[v].buf, ckpt_attn[v].offset, 3ull * H * 4ull);
                }
            }
        }

        // 6. MLP AttnRes (+ optional MLP Controller on Passes 2 & 3) + RMSNorm
        {
            uint32_t mlp_blocks = blocks_in + (is_boundary ? 1u : 0u);
            if (!use_ctrl) {
                InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u /*partial_is_f32*/, 0u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                mm_argtable_set_addr(at, 9, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                enc_barrier();
            } else if (M <= 8u && dbg_use_loop_full) {
                // Wave 2C: Full-fused MLP AttnRes + ctrl_down + forget/gain + RMSNorm (-72 barriers!)
                InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u, 1u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_loop_mlp_full);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
                mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.ctrl[3].down_w.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.ctrl[3].forget_wt.gpu_addr);
                mm_argtable_set_addr(at, 6, lw.ctrl[3].gain_wt.gpu_addr);
                mm_argtable_set_addr(at, 7, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 8, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 9, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                enc_barrier();
            } else {
                // Fused MLP AttnRes + ctrl_prep_mixed(3) in 1 dispatch & 1 barrier!
                InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u, 1u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_loop_mlp_prep);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
                mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, ar_out_f32[0].gpu_addr);
                mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                enc_barrier();

                InkLoopParams lp{M, 3u, M, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (M <= 16u) {
                    mm_enc_set_pipeline(ctx, p_ctrl_down_b16);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.ctrl[3].down_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 3, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                    enc_barrier();

                    if (M >= (uint32_t)ctrl_nax_min_m) {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax_m16);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 1, 1, 128, 1, 1);
                        enc_barrier();

                        InkNormParams np{M, H, 1u, 2u};
                        uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                        mm_enc_set_pipeline(ctx, p_rms_norm);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 3, pn);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        enc_barrier();
                    } else if (M >= 6u) {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_norm);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 7, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        enc_barrier();
                    } else {
                        mm_enc_set_pipeline(ctx, p_ctrl_mix_h);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 36, M, 1, 64, 1, 1);
                        enc_barrier();

                        InkNormParams np{M, H, 1u, 2u};
                        uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                        mm_enc_set_pipeline(ctx, p_rms_norm);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 3, pn);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        enc_barrier();
                    }
                } else {
                    if (M <= 256u || (use_ctrl_sk_r10 && M <= 2048u)) {
                        const uint32_t sk_c = (M <= 64u) ? 8u : 4u;
                        InkGemmParams skp{M, GATE_RANK, 2u * H, sk_c};
                        uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                        mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.ctrl[3].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                        mm_argtable_set_addr(at, 3, psk);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (GATE_RANK + 31u) >> 5, sk_c, (M + 31u) >> 5, 128, 1, 1);
                        enc_barrier();

                        InkGemmParams rp{M, GATE_RANK, sk_c, 0u};
                        uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                        mm_enc_set_pipeline(ctx, p_sk_reduce);
                        mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                        mm_argtable_set_addr(at, 1, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 2, pr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (M * GATE_RANK + 255u) >> 8, 1, 1, 256, 1, 1);
                        enc_barrier();
                    } else {
                        encode_bf16_linear(ctrl_mixed[0].gpu_addr, lw.ctrl[3].down_w.gpu_addr,
                                           ctrl_state[0].gpu_addr, M, GATE_RANK, 2u * H, false);
                        enc_barrier();
                    }

                    if (M >= 64u) {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
                        enc_barrier();

                        InkNormParams np{M, H, 1u, 2u};
                        uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                        mm_enc_set_pipeline(ctx, p_rms_norm);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 3, pn);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        enc_barrier();
                    } else {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_norm);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 7, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        enc_barrier();
                    }
                }
            }
        }

        // 7 & 8. Router (128 experts) + MoE Experts (NVFP4 L0..19, MXFP8 L20..23)
        InkMoeParams mp_gu{M, INTER, H, TOP_K};
        InkMoeParams mp_dn{M, H, INTER, TOP_K};
        uint64_t p_gu = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
        uint64_t p_dn = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));

        if (M == 1u) {
            if (dbg_use_router_fused) {
                InkFusedRouteBucketParams fp{1u, 0u, 0u, 0u, 8.0f};
                uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_router_gemv_tiles4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.router_b.gpu_addr);
                mm_argtable_set_addr(at, 3, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, router_w.gpu_addr);
                mm_argtable_set_addr(at, 5, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 7, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 8, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 9, pf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 512, 1, 1);
                enc_barrier();
            } else {
                InkGemmParams gp{1u, N_EXPERTS, H, 2u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
                enc_barrier();

                InkRouteParams rp{1u, H, N_EXPERTS, TOP_K, 8.0f};
                uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_router_select);
                mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 32, 1, 1);
                enc_barrier();
            }

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                enc_barrier();

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                enc_barrier();
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 5, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                enc_barrier();

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 5, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                enc_barrier();
            }
        } else if (M < (uint32_t)moe_nax_min_m) {
            if (M <= 8u && dbg_use_router_fused) {
                InkFusedRouteBucketParams fp{M, 1u, (INTER + 3u) >> 2, (H + 7u) >> 3, 8.0f};
                uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_router_gemv_tiles4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.router_b.gpu_addr);
                mm_argtable_set_addr(at, 3, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, router_w.gpu_addr);
                mm_argtable_set_addr(at, 5, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 7, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 8, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 9, pf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 512, 1, 1);
                enc_barrier();
            } else {
                uint32_t sk_used = 1u;
                uint64_t rtr_src = router_logits.gpu_addr;
                if (M <= 3u) {
                    InkGemmParams gp{M, N_EXPERTS, H, 2u};
                    uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
                } else {
                    sk_used = (is_ultra && M <= 16u) ? 12u : 8u;
                    rtr_src = sk_partial.gpu_addr;
                    const bool use_m32 = (M >= 17u);
                    InkGemmParams skp{M, N_EXPERTS, H, sk_used};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, use_m32 ? p_gemm_bf16_nax_sk_m32 : p_gemm_bf16_nax_sk);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_used, use_m32 ? ((M + 31u) >> 5) : ((M + 15u) >> 4), 128, 1, 1);
                }
                enc_barrier();

                InkFusedRouteBucketParams fp{M, sk_used, (INTER + 3u) >> 2, (H + 7u) >> 3, 8.0f};
                uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_router_select_tiles4);
                mm_argtable_set_addr(at, 0, rtr_src);
                mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 8, pf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                enc_barrier();
            }

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 7, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                enc_barrier();

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 7, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                enc_barrier();
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                enc_barrier();

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp4);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                enc_barrier();
            }
        } else {
            const bool use_split = use_split_moe && (M <= (uint32_t)moe_nax16_max_m) && (M <= 512u);
            const bool use_pf_r10 = use_pf_moe_r10 && p_moe_gu_nv_r10_m64 && (M > (uint32_t)moe_nax16_max_m);
            const bool use_pf128 = !use_pf_r10 && use_prefill_nax128 && (M > (uint32_t)moe_nax16_max_m);
            const uint32_t tm_nax = (M <= (uint32_t)moe_nax16_max_m) ? 16u : (use_pf128 ? 128u : 64u);
            if (use_split) {
                const bool use_r10_2bkt = (c64_moe_r10_mode == 2) && p_moe_gu_nv_r10_m64 && (M >= (uint32_t)r10_2bkt_min_m);
                const bool use_r10_hi   = (c64_moe_r10_mode >= 1) && p_moe_gu_nv_r10_m64 && (M >= 64u || use_r10_2bkt);
                // Move 37 R8/R9/R10: Split-K BM=32 NAX router + 2/3-Bucket Concurrent Wave MoE (M <= 512 -> c64!)
                const uint32_t sk_r = (M <= 32u) ? 12u : ((M <= 64u) ? 6u : ((M <= 256u) ? 4u : 2u));
                InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_r, (M + 31u) >> 5, 128, 1, 1);
                enc_barrier();

                InkSplitRouteParams srp{
                    M, sk_r, (uint32_t)split_grp_max,
                    use_r10_2bkt ? (uint32_t)split_grp_max : (uint32_t)split_nax16_max,
                    (INTER + 3u) >> 2, (H + 7u) >> 3, (2u * INTER + 63u) >> 6, (H + 63u) >> 6,
                    (H + 511u) >> 9, 8.0f
                };
                uint64_t psrp = mm_push_constants(ctx, &srp, sizeof(srp));
                mm_enc_set_pipeline(ctx, p_router_select_sk_split);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 6, ind_split.gpu_addr);
                mm_argtable_set_addr(at, 7, psrp);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                enc_barrier();

                // Skip p_moe_gather completely when 2-bucket Direct-Gather R10 mode is active (-48 barriers!)
                if (!use_r10_2bkt) {
                    InkGemmParams gp_g{M * TOP_K, TOP_K, H, lw.is_mxfp8 ? 1u : 0u};
                    uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                    mm_enc_set_pipeline(ctx, p_moe_gather);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg_g);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 72ull, 64, 1, 1);
                    enc_barrier();
                }

                // Disjoint addresses: grp4 uses moe_mid + 16 MiB; NAX uses moe_mid + 0 (<= 9.0 MiB for M<=512)!
                const uint64_t grp_mid_addr   = moe_mid.gpu_addr + (16ull << 20);
                const uint64_t tiles_grp      = nax_tiles_buf.gpu_addr;
                const uint64_t tiles_nax16    = nax_tiles_buf.gpu_addr + 512ull * 12ull;
                const uint64_t tiles_nax64    = nax_tiles_buf.gpu_addr + 1024ull * 12ull;

                if (!lw.is_mxfp8) {
                    // Concurrent Gate+Up wave (100% disjoint expert buckets & output regions -> ONE barrier!)
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, grp_mid_addr);
                    mm_argtable_set_addr(at, 7, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);

                    if (!use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                        mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                        mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 7, p_gu);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);
                    }

                    mm_enc_set_pipeline(ctx, use_r10_hi ? p_moe_gu_nv_r10_m64 : p_moe_gu_nv_nax);
                    mm_argtable_set_addr(at, 0, use_r10_hi ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_nax64);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    enc_barrier();

                    // Concurrent Down wave (100% disjoint route outputs in moe_down -> ONE barrier!)
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                    mm_argtable_set_addr(at, 0, grp_mid_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);

                    if (!use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);
                    }

                    mm_enc_set_pipeline(ctx, use_r10_hi ? p_moe_dn_nv_r10_m64 : p_moe_dn_nv_nax);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_nax64);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    enc_barrier();
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp4);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, grp_mid_addr);
                    mm_argtable_set_addr(at, 6, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);

                    if (!use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                        mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 6, p_gu);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);
                    }

                    mm_enc_set_pipeline(ctx, use_r10_hi ? p_moe_gu_mx_r10_m64 : p_moe_gu_mx_nax);
                    mm_argtable_set_addr(at, 0, use_r10_hi ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_nax64);
                    mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    enc_barrier();

                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp4);
                    mm_argtable_set_addr(at, 0, grp_mid_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);

                    if (!use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax16);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);
                    }

                    mm_enc_set_pipeline(ctx, use_r10_hi ? p_moe_dn_mx_r10_m64 : p_moe_dn_mx_nax);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_nax64);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    enc_barrier();
                }
            } else {
                const bool use_nax16 = (M <= (uint32_t)moe_nax16_max_m);
                if (M <= 256u) {
                    const uint32_t sk_r = (M <= 32u) ? 12u : ((M <= 64u) ? 6u : 4u);
                    InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_r, (M + 31u) >> 5, 128, 1, 1);
                    enc_barrier();

                    InkFusedRouteBucketParams fp{M, sk_r | (tm_nax << 16u), (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 8.0f};
                    uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
                    mm_enc_set_pipeline(ctx, p_router_select_sk_nax);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
                    mm_argtable_set_addr(at, 8, pf);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    enc_barrier();
                } else {
                    InkGemmParams gp{M, N_EXPERTS, H, 2u};
                    uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_enc_set_pipeline(ctx, p_unembed_nax_m32);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
                    enc_barrier();

                    InkRouteParams rp{M, H, N_EXPERTS, TOP_K, 8.0f};
                    uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_router_select);
                    mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
                    enc_barrier();

                    InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, tm_nax};
                    uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                    mm_enc_set_pipeline(ctx, p_nax_tiles);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                    mm_argtable_set_addr(at, 5, pnb);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    enc_barrier();
                }

                // Skip p_moe_gather completely in Move 37 R10 Direct-Gather 8.5 KiB MoE (-21ms @ 8K, -48 barriers!)
                if (!use_pf_r10) {
                    InkGemmParams gp_g{M * TOP_K, TOP_K, H, lw.is_mxfp8 ? 1u : 0u};
                    uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                    mm_enc_set_pipeline(ctx, p_moe_gather);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg_g);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H + 511u) >> 9, M * TOP_K, 1, 64, 1, 1);
                    enc_barrier();
                }

                const uint32_t tg_moe = use_pf128 ? 256u : 128u;
                if (!lw.is_mxfp8) {
                    mm_enc_set_pipeline(ctx, use_nax16 ? p_moe_gu_nv_nax16 : (use_pf_r10 ? p_moe_gu_nv_r10_m64 : (use_pf128 ? p_moe_gu_nv_nax128_bk128 : p_moe_gu_nv_nax)));
                    mm_argtable_set_addr(at, 0, use_pf_r10 ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, tg_moe, 1, 1);
                    enc_barrier();

                    mm_enc_set_pipeline(ctx, use_nax16 ? p_moe_dn_nv_nax16 : (use_pf_r10 ? p_moe_dn_nv_r10_m64 : (use_pf128 ? p_moe_dn_nv_nax128_bk128 : p_moe_dn_nv_nax)));
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, tg_moe, 1, 1);
                    enc_barrier();
                } else {
                    mm_enc_set_pipeline(ctx, use_nax16 ? p_moe_gu_mx_nax16 : (use_pf_r10 ? p_moe_gu_mx_r10_m64 : (use_pf128 ? p_moe_gu_mx_nax128_bk128 : p_moe_gu_mx_nax)));
                    mm_argtable_set_addr(at, 0, use_pf_r10 ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, tg_moe, 1, 1);
                    enc_barrier();

                    mm_enc_set_pipeline(ctx, use_nax16 ? p_moe_dn_mx_nax16 : (use_pf_r10 ? p_moe_dn_mx_r10_m64 : (use_pf128 ? p_moe_dn_mx_nax128_bk128 : p_moe_dn_mx_nax)));
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, tg_moe, 1, 1);
                    enc_barrier();
                }
            }
        }

        // 9. Top-8 combine + mlp_sconv + F32 residual add -> BF16 h_buf (per-visit state [v]!)
        if (M >= 64u && par_conv) {
            size_t st_off = (size_t)base_slot * 3u * H * 4ull;
            InkConvParams cp = make_cp(H, H, 0u, 0u);
            cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv_pf);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            enc_barrier();
            mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset, mlp_conv_st[v].buf, mlp_conv_st[v].offset + st_off, 3ull * H * 4ull);
            if (ckpt_local > 0u) {
                mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset + 3ull * H * 4ull, ckpt_mlp[v].buf, ckpt_mlp[v].offset, 3ull * H * 4ull);
            }
        } else if (M >= 64u && !var_mode) {
            mm_enc_set_pipeline(ctx, p_moe_combine);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 3, p_dn);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 255u) / 256u, M, 1, 256, 1, 1);
            enc_barrier();

            uint32_t flags = 1u | 4u | 8u | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            if (par_conv) cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            enc_barrier();
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset, mlp_conv_st[v].buf, mlp_conv_st[v].offset + st_off, 3ull * H * 4ull);
                if (ckpt_local > 0u) {
                    mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset + 3ull * H * 4ull, ckpt_mlp[v].buf, ckpt_mlp[v].offset, 3ull * H * 4ull);
                }
            }
        } else {
            uint32_t flags = (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots_in, 1, 64, 1, 1);
            enc_barrier();
        }
    }

public:
    static constexpr size_t TOPK_PV_OFF = 0ull;
    static constexpr size_t TOPK_PI_OFF = 512ull * TOPK_CHUNKS * TOPK_MAX_K * 4ull;
    static constexpr size_t TOPK_OV_OFF = TOPK_PI_OFF * 2ull;
    static constexpr size_t TOPK_OI_OFF = TOPK_OV_OFF + 512ull * TOPK_MAX_K * 4ull;

    double forward_batch(const uint32_t* tok_ids, const uint32_t* positions, const uint32_t* slots,
                         uint32_t M, uint32_t n_slots_in, uint32_t rows_per_slot, uint32_t base_slot,
                         bool is_prefill, uint32_t prefill_start_pos, bool save_xp,
                         bool capture_dspark, uint32_t logits_mode, LayerDiag* out_diag = nullptr,
                         const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                         uint32_t ckpt_local = 0u, uint32_t gpu_topk = 0u, bool inline_flush_obs = false,
                         const uint16_t* chunk_mm_embeds = nullptr, const uint32_t* chunk_mm_local_pos = nullptr,
                         uint32_t n_chunk_mm = 0u) {
        std::memcpy(tok_ids_buf.cpu_ptr, tok_ids, M * sizeof(uint32_t));
        std::memcpy(row_pos_buf.cpu_ptr, positions, M * sizeof(uint32_t));
        std::memcpy(row_slot_buf.cpu_ptr, slots, M * sizeof(uint32_t));
        if (n_chunk_mm > 0u && chunk_mm_embeds && chunk_mm_local_pos) {
            // Reuse idle o_out ([MAX_M, H] BF16) + router_ids ([MAX_M, 8] u32) BEFORE visit 0 -> 0 extra GPU RAM!
            std::memcpy(o_out.cpu_ptr, chunk_mm_embeds, (size_t)n_chunk_mm * H * sizeof(uint16_t));
            std::memcpy(router_ids.cpu_ptr, chunk_mm_local_pos, (size_t)n_chunk_mm * sizeof(uint32_t));
        }
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < M; ++i) max_pos = std::max(max_pos, positions[i]);

        auto t0 = std::chrono::steady_clock::now();

        cur_fwd_barriers = 0u;
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        if (inline_flush_obs) {
            for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                PendingObs po = pending_obs_list[ps];
                pending_obs_list[ps].valid = false;
                encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
                enc_barrier();
            }
        }
        {
            // Move 37 R10: Execute any deferred GPU conv rollbacks in parallel with ink_embed_norm (0 extra barriers!)
            encode_pending_conv_rollbacks();
            InkEmbedParams ep{M, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            enc_barrier();

            if (n_chunk_mm > 0u && chunk_mm_embeds && chunk_mm_local_pos) {
                // Inkling-2 vision scatter AFTER embed_norm (100% bit-exact with mlx_vlm Inkling2Model!)
                InkScatterMmParams sp{n_chunk_mm, H};
                uint64_t psp = mm_push_constants(ctx, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx, p_scatter_mm_embeds);
                mm_argtable_set_addr(at, 0, o_out.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, psp);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_chunk_mm, 1, 1, 256, 1, 1);
                enc_barrier();
            }
        }
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            encode_visit(v, M, n_slots_in, rows_per_slot, base_slot, is_prefill, prefill_start_pos,
                         save_xp, capture_dspark, out_diag != nullptr, max_pos, var_lay, tree_lay, ckpt_local);
        }

        // Final AttnRes (4 completed blocks [0..3] + h_buf) + fused final_norm -> norm_q [M, H] BF16
        {
            InkARParams arp{M, 4u, M, 1u, H, 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.output_query.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            enc_barrier();
        }

        if (capture_dspark) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset,
                            capture_taps.buf, capture_taps.offset + 3ull * M * H * 2ull,
                            (size_t)M * H * 2ull);
            if (ckpt_local > 0u && !use_dflash2() && weights.dspark.loaded) {
                enc_barrier();
                InkDsparkFuseParams fp{1u, M, ckpt_local - 1u, DSP_N_TAPS};
                uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_dsp_fuse);
                mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.alpha[3].gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.mk_dflare_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, ckpt_dsp_f_rnn.gpu_addr);
                mm_argtable_set_addr(at, 4, p_f);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            }
        }
        if (out_diag) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)(M - 1u) * H * 2ull,
                            diag_buf.buf, diag_buf.offset + 7ull * H * 2ull,
                            (size_t)H * 2ull);
        }

        last_gpu_topk_k = 0u;
        last_gpu_topk_rows = 0u;
        if (logits_mode > 0u) {
            if (logits_mode == 1u) last_prefill_final_row = M - 1u;
            uint32_t lm_rows = (logits_mode == 1u) ? 1u : ((logits_mode == 3u && var_lay && var_lay->enabled) ? n_slots_in : M);
            uint64_t x_addr = norm_q.gpu_addr + ((logits_mode == 1u) ? (uint64_t)(M - 1u) * H * 2ull : 0ull);
            if (logits_mode == 3u && var_lay && var_lay->enabled) {
                // Gather each stream's final token hidden state into idle h_buf [0..n_slots_in-1]
                for (uint32_t r = 0u; r < n_slots_in; ++r) {
                    uint32_t last_row = var_lay->off[r] + var_lay->cnt[r] - 1u;
                    mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)last_row * H * 2ull,
                                    h_buf.buf, h_buf.offset + (size_t)r * H * 2ull, (size_t)H * 2ull);
                }
                enc_barrier();
                x_addr = h_buf.gpu_addr;
            }
            InkGemmParams gp{lm_rows, VOCAB, H, 1u /*softcap30*/};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            if (lm_rows > 32u && p_unembed_nax_m128) {
                mm_enc_set_pipeline(ctx, p_unembed_nax_m128);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 127u) >> 7, 1, 128, 1, 1);
            } else if (lm_rows > 16u) {
                mm_enc_set_pipeline(ctx, p_unembed_nax_m32);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_unembed_nax);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 15u) >> 4, 1, 128, 1, 1);
            }
            enc_barrier();

            if (gpu_topk > 0u && gpu_topk <= TOPK_MAX_K && use_gpu_topk && lm_rows <= 512u) {
                // Zero-RSS Exact GPU Batched Top-K (aliases idle moe_mid!)
                InkTopkParams tkp{lm_rows, VOCAB, gpu_topk, TOPK_CHUNKS};
                uint64_t ptk = mm_push_constants(ctx, &tkp, sizeof(tkp));
                mm_enc_set_pipeline(ctx, p_topk_stage1);
                mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PV_OFF);
                mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_PI_OFF);
                mm_argtable_set_addr(at, 3, ptk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, TOPK_CHUNKS, lm_rows, 1, 256, 1, 1);
                enc_barrier();

                mm_enc_set_pipeline(ctx, p_topk_stage2);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr + TOPK_PV_OFF);
                mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PI_OFF);
                mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_OV_OFF);
                mm_argtable_set_addr(at, 3, moe_mid.gpu_addr + TOPK_OI_OFF);
                mm_argtable_set_addr(at, 4, argmax_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, ptk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, lm_rows, 1, 1, 256, 1, 1);
                last_gpu_topk_k = gpu_topk;
                last_gpu_topk_rows = lm_rows;
            } else {
                InkArgmaxParams ap{lm_rows, VOCAB};
                uint64_t paa = mm_push_constants(ctx, &ap, sizeof(ap));
                mm_enc_set_pipeline(ctx, p_argmax_f32);
                mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, argmax_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, paa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, lm_rows, 1, 1, 256, 1, 1);
            }
        }
        mm_enc_end(ctx);
        last_fwd_barriers = cur_fwd_barriers;
        mm_cmd_submit_and_wait(ctx, nullptr);
        auto t2 = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        stats.bank0_ms += ms * 0.5;
        stats.bank1_ms += ms * 0.5;
        stats.total_ms += ms;
        stats.calls++;

        if (out_diag) {
            const uint16_t* db = (const uint16_t*)diag_buf.cpu_ptr;
            for (uint32_t i = 0; i < 8u; ++i) {
                double ss = 0.0;
                for (uint32_t d = 0; d < H; ++d) {
                    double v = bf16_to_f32(db[(size_t)i * H + d]);
                    ss += v * v;
                }
                out_diag->l2[i] = std::sqrt(ss);
            }
        }
        return ms;
    }


    struct Df2PackTapsParams { uint32_t count, stride_m, row_off, _pad; };
    struct Df2InitBlkParams  { uint32_t n_active, mask_id, _p0, _p1; };
    struct Df2QkvParams      { uint32_t rows, base_pos, ring, mode; uint32_t slot_base_pos[64]; };
    struct Df2AttnParams     { uint32_t n_active, ring, window, _pad; uint32_t slot_committed[64], slot_anchor[64], slot_phys[64]; };
    struct Df2ConvParams     { uint32_t rows, side, sk, _pad; };
    struct Df2TopkParams     { uint32_t rows, V, n_chunks, use_map; };
    struct Df2EdgesParams    { uint32_t n_active, n_drafts, vocab; float softcap, pred_global, succ_global; uint32_t _p0, _p1; };

    void encode_dflash2_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (!weights.dflash2.loaded || count == 0u) return;
        const auto& df2 = weights.dflash2;
        struct InkQ4Params { uint32_t M, N, K, _pad; };
        constexpr size_t KV_W_OFF = 4096ull * (H >> 3) * 4ull;
        constexpr size_t KV_S_OFF = 4096ull * (H >> 6) * 2ull;
        constexpr size_t KV_B_OFF = 4096ull * (H >> 6) * 2ull;
        const size_t slot_kv_off = (size_t)slot * DF2_HKV * DF2_RING * HD * 2ull;

        for (uint32_t off = 0u; off < count; off += DF2_OBS_CHUNK) {
            uint32_t cnt = std::min<uint32_t>(DF2_OBS_CHUNK, count - off);
            uint32_t m_tiles = (cnt + 15u) >> 4;

            // 1. Pack 4 taps [4, stride_m, H] -> [cnt, 9216] BF16
            Df2PackTapsParams ptp{cnt, stride_m, row_off + off, 0u};
            uint64_t ppt = mm_push_constants(ctx, &ptp, sizeof(ptp));
            mm_enc_set_pipeline(ctx, p_df2_pack_taps);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_taps_packed.gpu_addr);
            mm_argtable_set_addr(at, 2, ppt);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 2. fc [2304, 9216] Q4 -> df2_fcx [cnt, 2304] BF16 (R9 Zero-smX BK=128 Q4 NAX for cnt>=24!)
            const bool use_r9_m64 = (cnt >= 48u);
            const bool use_r9_m16 = (!use_r9_m64 && cnt >= 24u);
            InkQ4Params fqp{cnt, H, 4u * H, 0u};
            uint64_t pfq = mm_push_constants(ctx, &fqp, sizeof(fqp));
            mm_enc_set_pipeline(ctx, use_r9_m64 ? p_gemm_q4_bf16_r9_m64_bn64 : (use_r9_m16 ? p_gemm_q4_bf16_r9_m16_bn32 : p_gemm_q4_bf16_nax));
            mm_argtable_set_addr(at, 0, df2_taps_packed.gpu_addr);
            mm_argtable_set_addr(at, 1, df2.fc.w.gpu_addr);
            mm_argtable_set_addr(at, 2, df2.fc.s.gpu_addr);
            mm_argtable_set_addr(at, 3, df2.fc.b.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_fcx.gpu_addr);
            mm_argtable_set_addr(at, 5, pfq);
            mm_enc_set_argtable(ctx, at);
            if (use_r9_m64)      mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (cnt + 63u) >> 6, 1, 256, 1, 1);
            else if (use_r9_m16) mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, m_tiles, 1, 128, 1, 1);
            else                 mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, m_tiles, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            // 3. hidden_norm RMSNorm -> df2_hctx [cnt, 2304] BF16
            InkNormParams np{cnt, H, 0u, 2u};
            uint64_t pnp = mm_push_constants(ctx, &np, sizeof(np));
            mm_enc_set_pipeline(ctx, p_rms_norm);
            mm_argtable_set_addr(at, 0, df2_fcx.gpu_addr);
            mm_argtable_set_addr(at, 1, df2.hidden_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_hctx.gpu_addr);
            mm_argtable_set_addr(at, 3, pnp);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 4. For each of 5 layers: stacked k|v [2048, 2304] Q4 -> k_norm + RoPE -> df2_ctx_k/v[dl]
            for (uint32_t dl = 0u; dl < DF2_LAYERS; ++dl) {
                const auto& lw = df2.layers[dl];
                InkQ4Params kvp{cnt, 2048u, H, 0u};
                uint64_t pkv = mm_push_constants(ctx, &kvp, sizeof(kvp));
                mm_enc_set_pipeline(ctx, use_r9_m64 ? p_gemm_q4_bf16_r9_m64_bn64 : (use_r9_m16 ? p_gemm_q4_bf16_r9_m16_bn32 : p_gemm_q4_bf16_nax));
                mm_argtable_set_addr(at, 0, df2_hctx.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.qkv_proj.w.gpu_addr + KV_W_OFF);
                mm_argtable_set_addr(at, 2, lw.qkv_proj.s.gpu_addr + KV_S_OFF);
                mm_argtable_set_addr(at, 3, lw.qkv_proj.b.gpu_addr + KV_B_OFF);
                mm_argtable_set_addr(at, 4, df2_kv_raw.gpu_addr);
                mm_argtable_set_addr(at, 5, pkv);
                mm_enc_set_argtable(ctx, at);
                if (use_r9_m64)      mm_enc_dispatch_tg(ctx, (2048u + 63u) >> 6, (cnt + 63u) >> 6, 1, 256, 1, 1);
                else if (use_r9_m16) mm_enc_dispatch_tg(ctx, (2048u + 31u) >> 5, m_tiles, 1, 128, 1, 1);
                else                 mm_enc_dispatch_tg(ctx, (2048u + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                Df2QkvParams qp{cnt, base_pos + off, DF2_RING, 0u, {}};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_df2_qkv_rope);
                mm_argtable_set_addr(at, 0, df2_kv_raw.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.k_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, df2_q.gpu_addr);
                mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr + slot_kv_off);
                mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr + slot_kv_off);
                mm_argtable_set_addr(at, 6, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt * DF2_HKV, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        }
        dsp_committed[slot] = base_pos + count;
    }

    double dflash2_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                 const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                 uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8],
                                 uint32_t tree_branches = 1u) {
        if (!weights.dflash2.loaded || n_active == 0u || n_drafts == 0u) return 0.0;
        const auto& df2 = weights.dflash2;
        n_drafts = std::min<uint32_t>(n_drafts, 7u);
        uint32_t M_blk = n_active * DF2_BLOCK;
        uint32_t m_tiles = (M_blk + 15u) >> 4;
        struct InkQ4Params { uint32_t M, N, K, _pad; };

        uint32_t* atok_cpu = (uint32_t*)df2_anchor_toks.cpu_ptr;
        for (uint32_t s = 0u; s < n_active; ++s) atok_cpu[s] = anchor_toks[s];

        // Move 37 R7/R10: Pack ALL pending multi-slot DFlash2 observes into chunked batched Q4 passes (even >512 rows after c64 prefill!)
        uint32_t obs_slots = 0u, obs_rows = 0u, obs_stride = 0u;
        bool obs_can_batch = true;
        for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
            if (!pending_obs_list[ps].valid) continue;
            if (obs_slots == 0u) obs_stride = pending_obs_list[ps].stride_m;
            else if (pending_obs_list[ps].stride_m != obs_stride) obs_can_batch = false;
            obs_slots++;
            obs_rows += pending_obs_list[ps].count;
        }
        if (obs_slots < 2u || obs_rows == 0u || obs_rows > MAX_M) obs_can_batch = false;
        if (obs_can_batch) {
            uint32_t* src_cpu = (uint32_t*)tok_ids_buf.cpu_ptr;
            uint32_t* pos_cpu = (uint32_t*)row_pos_buf.cpu_ptr;
            uint32_t* sl_cpu  = (uint32_t*)row_slot_buf.cpu_ptr;
            uint32_t idx = 0u;
            for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                PendingObs po = pending_obs_list[ps];
                for (uint32_t k = 0u; k < po.count; ++k) {
                    src_cpu[idx] = po.row_off + k;
                    pos_cpu[idx] = po.base_pos + k;
                    sl_cpu[idx]  = po.slot;
                    idx++;
                }
                dsp_committed[po.slot] = po.base_pos + po.count;
                pending_obs_list[ps].valid = false;
            }
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        if (obs_can_batch) {
            constexpr size_t KV_W_OFF = 4096ull * (H >> 3) * 4ull;
            constexpr size_t KV_S_OFF = 4096ull * (H >> 6) * 2ull;
            constexpr size_t KV_B_OFF = 4096ull * (H >> 6) * 2ull;
            for (uint32_t co = 0u; co < obs_rows; co += DF2_OBS_CHUNK) {
                const uint32_t cnt = std::min<uint32_t>(DF2_OBS_CHUNK, obs_rows - co);
                const bool use_r9_m64 = (cnt >= 48u);
                const bool use_r9_m16 = (!use_r9_m64 && cnt >= 24u);
                const uint32_t mt16 = (cnt + 15u) >> 4;
                Df2PackTapsParams ptp{cnt, obs_stride, 0u, 0u};
                uint64_t ppt = mm_push_constants(ctx, &ptp, sizeof(ptp));
                mm_enc_set_pipeline(ctx, p_df2_pack_taps_batch);
                mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
                mm_argtable_set_addr(at, 1, tok_ids_buf.gpu_addr + (uint64_t)co * 4ull);
                mm_argtable_set_addr(at, 2, df2_taps_packed.gpu_addr);
                mm_argtable_set_addr(at, 3, ppt);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                InkQ4Params fqp{cnt, H, 4u * H, 0u};
                uint64_t pfq = mm_push_constants(ctx, &fqp, sizeof(fqp));
                mm_enc_set_pipeline(ctx, use_r9_m64 ? p_gemm_q4_bf16_r9_m64_bn64 : (use_r9_m16 ? p_gemm_q4_bf16_r9_m16_bn32 : p_gemm_q4_bf16_nax));
                mm_argtable_set_addr(at, 0, df2_taps_packed.gpu_addr);
                mm_argtable_set_addr(at, 1, df2.fc.w.gpu_addr);
                mm_argtable_set_addr(at, 2, df2.fc.s.gpu_addr);
                mm_argtable_set_addr(at, 3, df2.fc.b.gpu_addr);
                mm_argtable_set_addr(at, 4, df2_fcx.gpu_addr);
                mm_argtable_set_addr(at, 5, pfq);
                mm_enc_set_argtable(ctx, at);
                if (use_r9_m64)      mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (cnt + 63u) >> 6, 1, 256, 1, 1);
                else if (use_r9_m16) mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, mt16, 1, 128, 1, 1);
                else                 mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, mt16, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkNormParams np{cnt, H, 0u, 2u};
                uint64_t pnp = mm_push_constants(ctx, &np, sizeof(np));
                mm_enc_set_pipeline(ctx, p_rms_norm);
                mm_argtable_set_addr(at, 0, df2_fcx.gpu_addr);
                mm_argtable_set_addr(at, 1, df2.hidden_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, df2_hctx.gpu_addr);
                mm_argtable_set_addr(at, 3, pnp);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                Df2QkvParams qp{cnt, 0u, DF2_RING, 0u, {}};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                for (uint32_t dl = 0u; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = df2.layers[dl];
                    InkQ4Params kvp{cnt, 2048u, H, 0u};
                    uint64_t pkv = mm_push_constants(ctx, &kvp, sizeof(kvp));
                    mm_enc_set_pipeline(ctx, use_r9_m64 ? p_gemm_q4_bf16_r9_m64_bn64 : (use_r9_m16 ? p_gemm_q4_bf16_r9_m16_bn32 : p_gemm_q4_bf16_nax));
                    mm_argtable_set_addr(at, 0, df2_hctx.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.qkv_proj.w.gpu_addr + KV_W_OFF);
                    mm_argtable_set_addr(at, 2, lw.qkv_proj.s.gpu_addr + KV_S_OFF);
                    mm_argtable_set_addr(at, 3, lw.qkv_proj.b.gpu_addr + KV_B_OFF);
                    mm_argtable_set_addr(at, 4, df2_kv_raw.gpu_addr);
                    mm_argtable_set_addr(at, 5, pkv);
                    mm_enc_set_argtable(ctx, at);
                    if (use_r9_m64)      mm_enc_dispatch_tg(ctx, (2048u + 63u) >> 6, (cnt + 63u) >> 6, 1, 256, 1, 1);
                    else if (use_r9_m16) mm_enc_dispatch_tg(ctx, (2048u + 31u) >> 5, mt16, 1, 128, 1, 1);
                    else                 mm_enc_dispatch_tg(ctx, (2048u + 63u) >> 6, mt16, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_df2_qkv_rope_obs_batch);
                    mm_argtable_set_addr(at, 0, df2_kv_raw.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.k_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, row_pos_buf.gpu_addr + (uint64_t)co * 4ull);
                    mm_argtable_set_addr(at, 3, row_slot_buf.gpu_addr + (uint64_t)co * 4ull);
                    mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr);
                    mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr);
                    mm_argtable_set_addr(at, 6, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, cnt * DF2_HKV, 1, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
        } else {
            // Single-slot or >256-tok prefill observe fallback
            for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                PendingObs po = pending_obs_list[ps];
                pending_obs_list[ps].valid = false;
                encode_dflash2_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            }
        }

        // 1. Fused Target Embed + EmbedNorm + Layer-0 Input RMSNorm -> df2_resid & df2_x
        {
            Df2InitBlkParams ip{n_active, DF2_MASK_ID, 0u, 0u};
            uint64_t pi = mm_push_constants(ctx, &ip, sizeof(ip));
            mm_enc_set_pipeline(ctx, p_df2_init_blk);
            mm_argtable_set_addr(at, 0, df2_anchor_toks.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, df2.layers[0].input_layernorm.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_resid.gpu_addr);
            mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 6, pi);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_blk, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        Df2QkvParams qkv_p{M_blk, 0u, DF2_RING, 1u, {}};
        Df2AttnParams attn_p{n_active, DF2_RING, DF2_WIN, 0u, {}, {}, {}};
        for (uint32_t s = 0u; s < n_active; ++s) {
            uint32_t ps = active_slots[s];
            qkv_p.slot_base_pos[s]   = anchor_pos[s];
            attn_p.slot_committed[s] = dsp_committed[ps];
            attn_p.slot_anchor[s]    = anchor_pos[s];
            attn_p.slot_phys[s]      = ps;
        }
        uint64_t p_qkv_p  = mm_push_constants(ctx, &qkv_p, sizeof(qkv_p));
        uint64_t p_attn_p = mm_push_constants(ctx, &attn_p, sizeof(attn_p));

        auto enc_q4_bf16 = [&](uint64_t x_addr, const Q4Mat& wq, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K) {
            InkQ4Params qp{M, N, K, 0u};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            const bool use_r9_m64 = (M >= 48u);
            const bool use_r9_m16 = (!use_r9_m64 && M >= 24u);
            mm_enc_set_pipeline(ctx, use_r9_m64 ? p_gemm_q4_bf16_r9_m64_bn64 : (use_r9_m16 ? p_gemm_q4_bf16_r9_m16_bn32 : p_gemm_q4_bf16_nax));
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, wq.w.gpu_addr);
            mm_argtable_set_addr(at, 2, wq.s.gpu_addr);
            mm_argtable_set_addr(at, 3, wq.b.gpu_addr);
            mm_argtable_set_addr(at, 4, y_addr);
            mm_argtable_set_addr(at, 5, pq);
            mm_enc_set_argtable(ctx, at);
            if (use_r9_m64)      mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 63u) >> 6, 1, 256, 1, 1);
            else if (use_r9_m16) mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, (M + 15u) >> 4, 1, 128, 1, 1);
            else                 mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 15u) >> 4, 1, 128, 1, 1);
        };
        auto enc_q4_sk = [&](uint64_t x_addr, const Q4Mat& wq, uint32_t M, uint32_t N, uint32_t K, uint32_t SK) {
            if (SK == 1u) {
                InkQ4Params qp{M, N, K, 1u /*keep_f32*/};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_f32_r9_m64_bn64);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, wq.w.gpu_addr);
                mm_argtable_set_addr(at, 2, wq.s.gpu_addr);
                mm_argtable_set_addr(at, 3, wq.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 63u) >> 6, 1, 256, 1, 1);
            } else {
                InkQ4Params qp{M, N, K, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, (M >= 24u) ? p_gemm_q4_sk_r9_m16_bn32 : p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, wq.w.gpu_addr);
                mm_argtable_set_addr(at, 2, wq.s.gpu_addr);
                mm_argtable_set_addr(at, 3, wq.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M + 15u) >> 4, 128, 1, 1);
            }
        };

        // 2. Five Qwen3 + Grouped-2-Tap-Conv Layers! (SK=1 for M_blk>=48 -> -32.5% DFlash2 & 4x smaller sk_partial!)
        const uint32_t SK_DF2 = (M_blk >= 48u) ? 1u : 4u;
        Df2ConvParams cp_s0{M_blk, 0u, 0u, 0u};
        Df2ConvParams cp_s1{M_blk, 1u, SK_DF2, 0u};
        uint64_t p_cs0 = mm_push_constants(ctx, &cp_s0, sizeof(cp_s0));
        uint64_t p_cs1 = mm_push_constants(ctx, &cp_s1, sizeof(cp_s1));
        InkElemParams silu_p{M_blk * DF2_INTER, DF2_INTER};
        uint64_t p_silu = mm_push_constants(ctx, &silu_p, sizeof(silu_p));

        for (uint32_t dl = 0u; dl < DF2_LAYERS; ++dl) {
            const auto& lw = df2.layers[dl];

            auto enc_df2_conv_proj = [&](uint64_t x_addr, uint64_t w_addr) {
                if (use_ctrl_sk_r10 && M_blk >= 32u && M_blk <= 512u) {
                    const uint32_t sk_d = (M_blk <= 128u) ? 4u : 2u;
                    InkGemmParams skp{M_blk, 4u * DF2_GROUPS, H, sk_d};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, w_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, ((4u * DF2_GROUPS) + 31u) >> 5, sk_d, (M_blk + 31u) >> 5, 128, 1, 1);
                    mm_enc_barrier(ctx);
                    InkGemmParams rp{M_blk, 4u * DF2_GROUPS, sk_d, 0u};
                    uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_sk_reduce);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
                    mm_argtable_set_addr(at, 2, pr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (M_blk * 4u * DF2_GROUPS + 255u) >> 8, 1, 1, 256, 1, 1);
                } else {
                    encode_bf16_linear(x_addr, w_addr, df2_dyn.gpu_addr, M_blk, 4u * DF2_GROUPS, H, false);
                }
            };

            // 2a. Attention conv proj + side=0 conv
            enc_df2_conv_proj(df2_x.gpu_addr, lw.attn_conv_proj.gpu_addr);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_df2_conv_s0);
            mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_conv_base.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_xc.gpu_addr);
            mm_argtable_set_addr(at, 4, p_cs0);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, M_blk, 1, 64, 1, 1);
            mm_enc_barrier(ctx);

            // 2b. Stacked Q|K|V [6144, 2304] Q4 -> Q/K RMSNorm + RoPE -> Block-Shared SWA-2048 Attn
            enc_q4_bf16(df2_xc.gpu_addr, lw.qkv_proj, df2_qkv_raw.gpu_addr, M_blk, 6144u, H);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_df2_qkv_rope);
            mm_argtable_set_addr(at, 0, df2_qkv_raw.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.q_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.k_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_q.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_kb.gpu_addr);
            mm_argtable_set_addr(at, 5, df2_vb.gpu_addr);
            mm_argtable_set_addr(at, 6, p_qkv_p);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_blk * 48u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_df2_attn);
            mm_argtable_set_addr(at, 0, df2_q.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_kb.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_vb.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_ctx_k[dl].gpu_addr);
            mm_argtable_set_addr(at, 4, df2_ctx_v[dl].gpu_addr);
            mm_argtable_set_addr(at, 5, df2_attn_out.gpu_addr);
            mm_argtable_set_addr(at, 6, p_attn_p);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_active * DF2_HQ, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 2c. O_proj [2304, 4096] Q4 SK=4 -> Triple-Fused SK Reduce + attn_conv(side=1) + Residual + PostAttnNorm!
            enc_q4_sk(df2_attn_out.gpu_addr, lw.o_proj, M_blk, H, 4096u, SK_DF2);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_df2_conv_res_norm_sk);
            mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_conv_base.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_resid.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.post_attention_layernorm.gpu_addr);
            mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 6, p_cs1);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_blk, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 2d. MLP conv proj + side=0 conv
            enc_df2_conv_proj(df2_x.gpu_addr, lw.mlp_conv_proj.gpu_addr);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_df2_conv_s0);
            mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_xc.gpu_addr);
            mm_argtable_set_addr(at, 4, p_cs0);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, M_blk, 1, 64, 1, 1);
            mm_enc_barrier(ctx);

            // 2e. Stacked Gate|Up [13824, 2304] Q4 -> SiLU*Up -> Down [2304, 6912] Q4 SK=4 -> Triple-Fused Conv(side=1)+Res+NextNorm!
            enc_q4_bf16(df2_xc.gpu_addr, lw.gate_up_proj, df2_gu.gpu_addr, M_blk, 2u * DF2_INTER, H);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_df2_silu_mul);
            mm_argtable_set_addr(at, 0, df2_gu.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_act.gpu_addr);
            mm_argtable_set_addr(at, 2, p_silu);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M_blk * DF2_INTER + 255u) >> 8, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            enc_q4_sk(df2_act.gpu_addr, lw.down_proj, M_blk, H, DF2_INTER, SK_DF2);
            mm_enc_barrier(ctx);
            uint64_t next_norm_addr = (dl + 1u < DF2_LAYERS) ? df2.layers[dl + 1u].input_layernorm.gpu_addr : df2.norm.gpu_addr;
            mm_enc_set_pipeline(ctx, p_df2_conv_res_norm_sk);
            mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_resid.gpu_addr);
            mm_argtable_set_addr(at, 4, next_norm_addr);
            mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 6, p_cs1);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_blk, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 3. Draft Head (rows j = 1..n_drafts per active slot): 32K SLC-resident Q4 Unembed || Hidden Projection (same wave!)
        uint32_t head_rows = n_active * n_drafts;
        uint64_t head_in_addr = df2_x.gpu_addr + (size_t)H * 2ull;
        if (n_active > 1u) {
            if (p_df2_gather_draft_rows) {
                InkGemmParams gp{n_active, n_drafts, H, DF2_BLOCK};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx, p_df2_gather_draft_rows);
                mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_x_draft.gpu_addr);
                mm_argtable_set_addr(at, 2, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, head_rows, 1, 1, 256, 1, 1);
            } else {
                for (uint32_t s = 0u; s < n_active; ++s) {
                    mm_enc_copy_buf(ctx,
                                    df2_x.buf, df2_x.offset + ((size_t)s * DF2_BLOCK + 1ull) * H * 2ull,
                                    df2_x_draft.buf, df2_x_draft.offset + (size_t)s * n_drafts * H * 2ull,
                                    (size_t)n_drafts * H * 2ull);
                }
            }
            mm_enc_barrier(ctx);
            head_in_addr = df2_x_draft.gpu_addr;
        }

        const bool use_sl = df2.has_shortlist && !df2_full_vocab;
        const uint32_t V_head = use_sl ? df2.shortlist_v : VOCAB;
        const uint32_t n_chunks = (V_head + 1023u) >> 10;
        {
            InkQ4Params uqp{head_rows, V_head, H, 0u};
            uint64_t puq = mm_push_constants(ctx, &uqp, sizeof(uqp));
            const bool use_r9_u64 = (head_rows >= 48u);
            const bool use_r9_u16 = (!use_r9_u64 && head_rows >= 24u);
            mm_enc_set_pipeline(ctx, use_r9_u64 ? p_gemm_q4_f32_r9_m64_bn64 : (use_r9_u16 ? p_gemm_q4_f32_r9_m16_bn32 : p_gemm_q4_nax));
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, use_sl ? df2.q4_unembed_32k.w.gpu_addr : weights.dspark.q4_unembed_w.gpu_addr);
            mm_argtable_set_addr(at, 2, use_sl ? df2.q4_unembed_32k.s.gpu_addr : weights.dspark.q4_unembed_s.gpu_addr);
            mm_argtable_set_addr(at, 3, use_sl ? df2.q4_unembed_32k.b.gpu_addr : weights.dspark.q4_unembed_b.gpu_addr);
            mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 5, puq);
            mm_enc_set_argtable(ctx, at);
            if (use_r9_u64)      mm_enc_dispatch_tg(ctx, (V_head + 63u) >> 6, (head_rows + 63u) >> 6, 1, 256, 1, 1);
            else if (use_r9_u16) mm_enc_dispatch_tg(ctx, (V_head + 31u) >> 5, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            else                 mm_enc_dispatch_tg(ctx, (V_head + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);

            // Parallel in SAME wave: hidden_projection [256, 2304] Q4 -> df2_hid [head_rows, 256] BF16!
            enc_q4_bf16(head_in_addr, df2.hidden_proj, df2_hid.gpu_addr, head_rows, DF2_RANK, H);
            mm_enc_barrier(ctx);
        }

        // 4. Exact 2-Stage Top-16 + Full 16x16 Bilinear Selector Edges (native NVFP4 codebooks!)
        {
            Df2TopkParams tkp{head_rows, V_head, n_chunks, use_sl ? 1u : 0u};
            uint64_t ptk = mm_push_constants(ctx, &tkp, sizeof(tkp));
            mm_enc_set_pipeline(ctx, p_df2_topk1);
            mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 1, use_sl ? df2.vocab_map.gpu_addr : df2_anchor_toks.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_topk_pv.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_topk_pi.gpu_addr);
            mm_argtable_set_addr(at, 4, ptk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_chunks, head_rows, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_df2_topk2);
            mm_argtable_set_addr(at, 0, df2_topk_pv.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_topk_pi.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_uv.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_ui.gpu_addr);
            mm_argtable_set_addr(at, 4, ptk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, head_rows, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            Df2EdgesParams ep{n_active, n_drafts, VOCAB, 30.0f, df2.pred_global, df2.succ_global, 0u, 0u};
            uint64_t pep = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_df2_edges);
            mm_argtable_set_addr(at, 0, df2_anchor_toks.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_uv.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_ui.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_hid.gpu_addr);
            mm_argtable_set_addr(at, 4, df2.pred_cb_w.gpu_addr);
            mm_argtable_set_addr(at, 5, df2.pred_cb_s.gpu_addr);
            mm_argtable_set_addr(at, 6, df2.succ_cb_w.gpu_addr);
            mm_argtable_set_addr(at, 7, df2.succ_cb_s.gpu_addr);
            mm_argtable_set_addr(at, 8, df2_edge_probs.gpu_addr);
            mm_argtable_set_addr(at, 9, pep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, DF2_TOPK, n_drafts, n_active, 32, 1, 1);
        }

        mm_enc_end(ctx);
        auto t_sub = std::chrono::steady_clock::now();
        mm_cmd_submit_and_wait(ctx, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sub).count();
        stats.dspark_prop_ms += ms;

        // 5. Extract Multi-Branch Tree (c1, BR=1..4) or Greedy Chains (c4) directly from unified-memory 16x16 edges!
        const uint32_t* ui_cpu = (const uint32_t*)df2_ui.cpu_ptr;
        const float*    ep_cpu = (const float*)df2_edge_probs.cpu_ptr;

        if (n_active == 1u && tree_branches >= 2u) {
            uint32_t nbr = std::clamp(tree_branches, 1u, 4u);
            const float* p0 = ep_cpu; // s=0, e=0, p_idx=0 -> [16]
            uint32_t order[DF2_TOPK];
            for (uint32_t c = 0u; c < DF2_TOPK; ++c) order[c] = c;
            std::partial_sort(order, order + nbr, order + DF2_TOPK, [&](uint32_t a, uint32_t b) {
                return p0[a] > p0[b];
            });
            for (uint32_t b = 0u; b < nbr; ++b) {
                uint32_t c0 = order[b];
                out_drafts[b][0] = ui_cpu[c0];
                out_confs[b][0]  = p0[c0];
                uint32_t prev_idx = c0;
                for (uint32_t step = 1u; step < n_drafts; ++step) {
                    const float* pe = ep_cpu + ((size_t)step * DF2_TOPK + prev_idx) * DF2_TOPK;
                    uint32_t best_c = 0u;
                    float best_p = pe[0];
                    for (uint32_t c = 1u; c < DF2_TOPK; ++c) {
                        if (pe[c] > best_p) { best_p = pe[c]; best_c = c; }
                    }
                    out_drafts[b][step] = ui_cpu[(size_t)step * DF2_TOPK + best_c];
                    out_confs[b][step]  = best_p;
                    prev_idx = best_c;
                }
            }
        } else {
            for (uint32_t s = 0u; s < n_active; ++s) {
                const uint32_t* ui_s = ui_cpu + (size_t)s * n_drafts * DF2_TOPK;
                const float*    ep_s = ep_cpu + (size_t)s * 7u * DF2_TOPK * DF2_TOPK;
                uint32_t prev_idx = 0u;
                for (uint32_t step = 0u; step < n_drafts; ++step) {
                    const float* pe = ep_s + ((size_t)step * DF2_TOPK + prev_idx) * DF2_TOPK;
                    uint32_t best_c = 0u;
                    float best_p = pe[0];
                    for (uint32_t c = 1u; c < DF2_TOPK; ++c) {
                        if (pe[c] > best_p) { best_p = pe[c]; best_c = c; }
                    }
                    out_drafts[s][step] = ui_s[(size_t)step * DF2_TOPK + best_c];
                    out_confs[s][step]  = best_p;
                    prev_idx = best_c;
                }
            }
        }
        return ms;
    }

    void encode_dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (use_dflash2()) { encode_dflash2_observe(slot, base_pos, stride_m, row_off, count); return; }
        size_t slot_off = (size_t)slot * HKV * DSP_CTX_RING * HD * 2ull;
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            InkDsparkFuseParams fp{count, stride_m, row_off, DSP_N_TAPS};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[dl].gpu_addr);
            mm_argtable_set_addr(at, 2, lw.dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_mixed.gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            encode_bf16_linear(dsp_ctx_mixed.gpu_addr, lw.kv_ctx.gpu_addr, dsp_ctx_kv_raw.gpu_addr, count, 2048u, H);
            mm_enc_barrier(ctx);

            InkDsparkSplitParams sp{count, 1u};
            uint64_t p_s = mm_push_constants(ctx, &sp, sizeof(sp));
            mm_enc_set_pipeline(ctx, p_dsp_split_qkv);
            mm_argtable_set_addr(at, 0, dsp_ctx_kv_raw.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 4, p_s);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (count * 2048u + 255u) / 256u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            InkDsparkQkvParams qp{count, base_pos, DSP_CTX_RING, 1u, 0u, {}};
            uint64_t p_q = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
            mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.k_norm_ctx.gpu_addr);
            mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 6, dsp_ctx_v[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 7, p_q);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count * 8u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // Update dsp_f_rnn[slot] using alpha[3] (markov_head)
        {
            InkDsparkFuseParams fp{1u, stride_m, row_off + count - 1u, DSP_N_TAPS};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[3].gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.mk_dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_f_rnn[slot].gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        dsp_committed[slot] = base_pos + count;
    }

    void flush_pending_observe() {
        bool any = false;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) if (pending_obs_list[s].valid) any = true;
        if (!any) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (!pending_obs_list[s].valid) continue;
            PendingObs po = pending_obs_list[s];
            pending_obs_list[s].valid = false;
            encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (!weights.dspark.loaded || count == 0u) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        encode_dspark_observe(slot, base_pos, stride_m, row_off, count);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Unified Single-CB Batched DSpark Propose for 1..4 active streams!
    // Shares ONE weight pass of all 3 Q4 DSpark layers + Q4 unembed across ALL active streams!
    double dspark_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8],
                                uint32_t tree_br = 1u) {
        if (use_dflash2()) return dflash2_propose_batch(active_slots, anchor_toks, anchor_pos, n_active, n_drafts, out_drafts, out_confs, tree_br);
        auto t0 = std::chrono::steady_clock::now();
        uint32_t M_dsp = n_active * DSP_BLOCK;
        for (uint32_t s = 0; s < n_active; ++s) {
            ((uint32_t*)tok_ids_buf.cpu_ptr)[s] = anchor_toks[s];
            std::memset((uint8_t*)dsp_rnn_state.cpu_ptr + (size_t)s * DSP_RANK * 2ull, 0, DSP_RANK * 2u);
            ((uint32_t*)dsp_draft_toks.cpu_ptr)[s * 8u] = anchor_toks[s];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Pipelined observe from previous verify cycle inside the SAME command buffer!
        for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
            if (!pending_obs_list[ps].valid) continue;
            PendingObs po = pending_obs_list[ps];
            pending_obs_list[ps].valid = false;
            encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }

        {
            InkEmbedParams ep{n_active, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_dsp_init_blk);
            mm_argtable_set_addr(at, 0, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mask_embed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_x.gpu_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        uint32_t m_tiles = (M_dsp + 15u) >> 4;
        auto enc_dsp_lin = [&](uint64_t x_addr, const ergo::Slice& bf_w, const Q4Mat& q4_w, uint64_t y_addr, uint32_t N, uint32_t K) {
            if (use_q4_dspark_layers) {
                if (N <= 2304u && K >= 3072u) {
                    uint32_t SK = (K >= 6144u) ? 4u : 2u;
                    InkQ4Params qp{M_dsp, N, K, SK};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    InkGemmParams rp{M_dsp, N, SK, 0u};
                    uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_sk_reduce);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, y_addr);
                    mm_argtable_set_addr(at, 2, pr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (M_dsp * N + 255u) >> 8, 1, 1, 256, 1, 1);
                } else {
                    InkQ4Params qp{M_dsp, N, K, 0};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, y_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                }
            } else {
                encode_bf16_linear(x_addr, bf_w.gpu_addr, y_addr, M_dsp, N, K);
            }
        };

        size_t slot0_off = (n_active == 1u) ? ((size_t)active_slots[0] * HKV * DSP_CTX_RING * HD * 2ull) : 0ull;
        InkDsparkQkvParams qp_blk{M_dsp, anchor_pos[0], 0u, 0u, (n_active > 1u) ? 1u : 0u, {}};
        InkDsparkAttnParams ap_blk{DSP_BLOCK, dsp_committed[active_slots[0]], DSP_CTX_RING, SWA_WIN - 1u, n_active, {}, {}};
        for (uint32_t s = 0; s < n_active; ++s) {
            qp_blk.slot_base_pos[s] = anchor_pos[s];
            ap_blk.slot_committed[s] = dsp_committed[active_slots[s]];
            ap_blk.slot_phys[s] = active_slots[s];
        }

        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            if (dl == 0u) {
                InkNormParams np{M_dsp, H, 0u, 2u};
                uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                mm_enc_set_pipeline(ctx, p_rms_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.input_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, pn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            enc_dsp_lin(dsp_norm.gpu_addr, lw.qkv_blk, lw.q4_qkv_blk, dsp_qkv_raw.gpu_addr, 5120u, H);
            mm_enc_barrier(ctx);
            {
                // Move 37 R3: Fused Split-QKV + Q/K RMSNorm+RoPE + V copy in 1 dispatch (deletes 5 p_dsp_split_qkv + 5 barriers!)
                InkDsparkQkvParams qp_fused = qp_blk;
                qp_fused.mode = 2u;
                uint64_t pq = mm_push_constants(ctx, &qp_fused, sizeof(qp_fused));
                mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_qkv_raw.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.k_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 6, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 7, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp * 40u, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }

            {
                uint64_t pa = mm_push_constants(ctx, &ap_blk, sizeof(ap_blk));
                mm_enc_set_pipeline(ctx, p_dsp_attn);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 4, dsp_ctx_v[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 5, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active * 24u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 2u;
                InkQ4Params qp{M_dsp, H, 3072u, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_o_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_o_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_o_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_attn_out.gpu_addr, lw.o_proj, lw.q4_o_proj, dsp_delta.gpu_addr, H, 3072u);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            enc_dsp_lin(dsp_norm.gpu_addr, lw.gate_proj, lw.q4_gate_proj, dsp_gate.gpu_addr, DSP_INTER, H);
            enc_dsp_lin(dsp_norm.gpu_addr, lw.up_proj, lw.q4_up_proj, dsp_up.gpu_addr, DSP_INTER, H);
            mm_enc_barrier(ctx);
            {
                uint32_t cnt = M_dsp * DSP_INTER;
                InkElemParams ep{cnt, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_swiglu);
                mm_argtable_set_addr(at, 0, dsp_gate.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_up.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (cnt + 255u) / 256u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint64_t next_norm_addr = (dl + 1u < DSP_LAYERS)
                ? weights.dspark.layers[dl + 1u].input_layernorm.gpu_addr
                : weights.dspark.norm.gpu_addr;
            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 4u;
                InkQ4Params qp{M_dsp, H, DSP_INTER, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_down_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_down_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_down_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_swiglu.gpu_addr, lw.down_proj, lw.q4_down_proj, dsp_delta.gpu_addr, H, DSP_INTER);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 3. Base logits: compact active draft rows [s*8 + 1 .. s*8 + n_drafts] into dsp_x when n_active > 1!
        // For c4 k=4: 4*4 = 16 rows -> 1 SINGLE BM=16 NAX tile on q4_unembed (2x less DRAM than 32 rows!)
        uint64_t head_in_addr = (n_active == 1u) ? (dsp_norm.gpu_addr + (uint64_t)H * 2ull) : dsp_x.gpu_addr;
        uint32_t head_rows    = n_active * n_drafts;
        if (n_active > 1u) {
            for (uint32_t s = 0; s < n_active; ++s) {
                mm_enc_copy_buf(ctx, dsp_norm.buf, dsp_norm.offset + ((size_t)s * DSP_BLOCK + 1ull) * H * 2ull,
                                dsp_x.buf, dsp_x.offset + (size_t)s * n_drafts * H * 2ull,
                                (size_t)n_drafts * H * 2ull);
            }
            mm_enc_barrier(ctx);
        }
        if (use_q4_draft_head) {
            InkQ4Params qp{head_rows, VOCAB, H, 0};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
            mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 5, pq);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            InkGemmParams gp{head_rows, VOCAB, H, 0u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 4. Precompute kappa_y & kappa_f for all active streams
        {
            InkGemmParams gpy{head_rows, 768u, H, 2u};
            uint64_t pgy = mm_push_constants(ctx, &gpy, sizeof(gpy));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_y.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
            mm_argtable_set_addr(at, 3, pgy);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (768u + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);

            for (uint32_t s = 0; s < n_active; ++s) {
                InkGemmParams gpf{1u, 768u, H, 2u};
                uint64_t pgf = mm_push_constants(ctx, &gpf, sizeof(gpf));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, dsp_f_rnn[active_slots[s]].gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_f.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull);
                mm_argtable_set_addr(at, 3, pgf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (768u + 7u) >> 3, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx);
        }

        // 5. Fast Autoregressive Markov RNN head for all active streams (or Zero-Extra-Transformer-Pass Multi-Branch Tree!)
        uint32_t n_groups = (VOCAB + 255u) / 256u;
        const bool do_tree = (n_active == 1u && tree_br >= 2u && (use_q4_markov || use_q8_markov));
        if (do_tree) {
            {
                InkMarkovRnnParams rp{0u, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, 0u, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_top4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_top4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_top4);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 6, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint32_t packed_pad = (tree_br & 0xFu) | 0x1000u;
            // Roll out secondary branches only up to step 3 (depth 4); steps 4..n_drafts-1 run single-stream ns=1 on Branch 0!
            uint32_t br_steps = std::min<uint32_t>(n_drafts, 4u);
            for (uint32_t step = 1u; step < br_steps; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, packed_pad};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, tree_br, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, tree_br, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            for (uint32_t step = br_steps; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else if (n_active > 1u && n_active <= 4u && (use_q4_markov || use_q8_markov)) {
            // Move 37 Batched Multi-Stream Q4/Q8 Markov Head: reads fold_w ONCE per step across ALL n_active streams!
            uint32_t packed_pad = (n_active & 0xFu) | (n_drafts << 4);
            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, n_drafts, n_active};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, n_active, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else for (uint32_t s = 0; s < n_active; ++s) {
            uint64_t row_skip = (uint64_t)s * n_drafts;
            uint64_t bl_s = dsp_base_logits.gpu_addr + row_skip * VOCAB * 4ull;
            uint64_t ky_s = dsp_kappa_y.gpu_addr + row_skip * 768ull * 4ull;
            uint64_t kf_s = dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull;
            uint64_t st_s = dsp_rnn_state.gpu_addr + (uint64_t)s * DSP_RANK * 2ull;
            uint64_t dt_s = dsp_draft_toks.gpu_addr + (uint64_t)s * 8ull * 4ull;
            uint64_t dc_s = dsp_draft_conf.gpu_addr + (uint64_t)s * 8ull * 4ull;

            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, st_s);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, ky_s);
                mm_argtable_set_addr(at, 3, kf_s);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dt_s);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                    mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 8, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                } else if (use_q8_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                    mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 8, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_t.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 3, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 7, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dt_s);
                mm_argtable_set_addr(at, 4, dc_s);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        const uint32_t* dt = (const uint32_t*)dsp_draft_toks.cpu_ptr;
        const float* dc = (const float*)dsp_draft_conf.cpu_ptr;
        uint32_t n_out = do_tree ? tree_br : n_active;
        for (uint32_t s = 0; s < n_out; ++s) {
            for (uint32_t i = 0; i < n_drafts; ++i) {
                out_drafts[s][i] = dt[s * 8u + i + 1u];
                out_confs[s][i]  = dc[s * 8u + i];
            }
        }
        double prop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats.dspark_prop_ms += prop_ms;
        return prop_ms;
    }

    double dspark_propose(uint32_t slot, uint32_t anchor_tok, uint32_t anchor_pos, uint32_t n_drafts,
                          uint32_t* out_drafts, float* out_confs = nullptr) {
        uint32_t tmp_d[MAX_SLOTS][8] = {};
        float tmp_c[MAX_SLOTS][8] = {};
        double ms = dspark_propose_batch(&slot, &anchor_tok, &anchor_pos, 1u, n_drafts, tmp_d, tmp_c);
        for (uint32_t i = 0; i < n_drafts; ++i) {
            out_drafts[i] = tmp_d[0][i];
            if (out_confs) out_confs[i] = tmp_c[0][i];
        }
        t_prop_ema = 0.85f * t_prop_ema + 0.15f * (float)ms;
        return ms;
    }

    // Move 37 R5: Zero-RSS Hybrid GPU Batched Top-K + 16-wide ARM64 NEON Fallback Exact Leviathan-Chen T>0 Verifier!
    // When GPU Top-K was computed in forward_batch:
    //   - Case A (1 <= top_k <= K): 100% exact GPU Top-K, ZERO CPU 200K vocab scan (< 2 us)!
    //   - Case B (top_k == 0 && v_last < mx - 18*T): 100% of all non-zero-prob tokens are ALREADY inside GPU Top-K! ZERO CPU scan!
    //   - Case C (rare high-entropy top_k == 0 or top_k > K): mx already known from GPU Top-K[0] + 16-wide NEON threshold scan!
    int verify_sample_t(uint32_t row_idx, const uint32_t* cands, uint32_t n_cands,
                        float temperature, float top_p, int top_k, uint32_t* out_tok,
                        std::mt19937* rng_ptr = nullptr) {
        std::mt19937& gen = rng_ptr ? *rng_ptr : rng;
        std::vector<std::pair<float, uint32_t>> cand;
        float mx = -1e30f;
        const bool have_gpu_tk = (last_gpu_topk_k > 0u && row_idx < last_gpu_topk_rows);
        const float* tk_v = have_gpu_tk
            ? (const float*)((const uint8_t*)moe_mid.cpu_ptr + TOPK_OV_OFF) + (size_t)row_idx * last_gpu_topk_k
            : nullptr;
        const uint32_t* tk_i = have_gpu_tk
            ? (const uint32_t*)((const uint8_t*)moe_mid.cpu_ptr + TOPK_OI_OFF) + (size_t)row_idx * last_gpu_topk_k
            : nullptr;

        bool fast_gpu_path = false;
        if (have_gpu_tk) {
            mx = tk_v[0];
            float thresh = mx - 18.0f * temperature;
            if ((top_k > 0 && top_k <= (int)last_gpu_topk_k) ||
                (top_k == 0 && tk_v[last_gpu_topk_k - 1u] < thresh)) {
                fast_gpu_path = true;
                uint32_t lim = (top_k > 0) ? (uint32_t)top_k : last_gpu_topk_k;
                cand.reserve(lim);
                for (uint32_t k = 0u; k < lim; ++k) {
                    if (tk_v[k] < thresh && k > 0u) break;
                    if (tk_i[k] < VOCAB) cand.push_back({tk_v[k], tk_i[k]});
                }
            }
        }
        if (!fast_gpu_path) {
            const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
            if (!have_gpu_tk) {
                float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
                float32x4_t vm2 = vdupq_n_f32(-1e30f), vm3 = vdupq_n_f32(-1e30f);
                uint32_t i = 0u;
                for (; i + 16u <= VOCAB; i += 16u) {
                    vm0 = vmaxq_f32(vm0, vld1q_f32(lg + i));
                    vm1 = vmaxq_f32(vm1, vld1q_f32(lg + i + 4u));
                    vm2 = vmaxq_f32(vm2, vld1q_f32(lg + i + 8u));
                    vm3 = vmaxq_f32(vm3, vld1q_f32(lg + i + 12u));
                }
                mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
                for (; i < VOCAB; ++i) if (lg[i] > mx) mx = lg[i];
            }
            cand.reserve(128);
            float thresh = mx - 18.0f * temperature;
            float32x4_t vth = vdupq_n_f32(thresh);
            uint32_t v = 0u;
            for (; v + 16u <= VOCAB; v += 16u) {
                uint32x4_t m0 = vcgeq_f32(vld1q_f32(lg + v), vth);
                uint32x4_t m1 = vcgeq_f32(vld1q_f32(lg + v + 4u), vth);
                uint32x4_t m2 = vcgeq_f32(vld1q_f32(lg + v + 8u), vth);
                uint32x4_t m3 = vcgeq_f32(vld1q_f32(lg + v + 12u), vth);
                uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if (vmaxvq_u32(any)) {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        if (lg[v + j] >= thresh) cand.push_back({lg[v + j], v + j});
                    }
                }
            }
            for (; v < VOCAB; ++v) if (lg[v] >= thresh) cand.push_back({lg[v], v});
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        }
        float inv_t = 1.0f / temperature;
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t k = 0; k < cand.size(); ++k) {
            probs[k] = std::exp((double)(cand[k].first - mx) * inv_t);
            sum += probs[k];
        }
        double inv_s = 1.0 / sum;
        for (size_t k = 0; k < cand.size(); ++k) probs[k] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                cum += probs[k];
                if (cum >= top_p) { cut = k + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }

        // Exact sequential Leviathan-Chen over n_cands distinct draft candidates (100% lossless!)
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double rem_mass = 1.0;
        for (uint32_t c = 0u; c < n_cands; ++c) {
            uint32_t dtok = cands[c];
            size_t match_idx = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                if (cand[k].second == dtok) { match_idx = k; break; }
            }
            double pd = (match_idx < cand.size()) ? probs[match_idx] : 0.0;
            double acc_p = (rem_mass > 1e-12) ? std::min(1.0, pd / rem_mass) : 0.0;
            if (uni(gen) < acc_p) {
                *out_tok = dtok;
                return (int)c;
            }
            if (match_idx < cand.size()) {
                rem_mass -= probs[match_idx];
                probs[match_idx] = 0.0;
            }
        }

        // Sample exact residual distribution p(x) / rem_mass excluding all tested candidates!
        if (rem_mass <= 1e-12) {
            *out_tok = (n_cands > 0u) ? cands[0] : cand[0].second;
            return -1;
        }
        double r = uni(gen) * rem_mass, cum = 0.0;
        for (size_t k = 0; k < cand.size(); ++k) {
            if (probs[k] <= 0.0) continue;
            cum += probs[k];
            if (r <= cum) { *out_tok = cand[k].second; return -1; }
        }
        for (size_t k = cand.size(); k-- > 0;) {
            if (probs[k] > 0.0) { *out_tok = cand[k].second; return -1; }
        }
        *out_tok = cand[0].second;
        return -1;
    }

    uint32_t sample_row(uint32_t row_idx, float temperature, float top_p, int top_k,
                        float* out_prob_of_tok = nullptr, uint32_t query_tok = 0,
                        std::mt19937* rng_ptr = nullptr) {
        if (temperature <= 0.0f) {
            uint32_t tok = ((const uint32_t*)argmax_buf.cpu_ptr)[row_idx];
            if (out_prob_of_tok) *out_prob_of_tok = (tok == query_tok) ? 1.0f : 0.0f;
            return tok;
        }
        if (!out_prob_of_tok) {
            uint32_t tok = 0u;
            verify_sample_t(row_idx, nullptr, 0u, temperature, top_p, top_k, &tok, rng_ptr);
            return tok;
        }
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        double inv_s = 1.0 / sum;
        for (size_t i = 0; i < cand.size(); ++i) probs[i] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }
        if (out_prob_of_tok) {
            float pq = 0.0f;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (cand[i].second == query_tok) { pq = (float)probs[i]; break; }
            }
            *out_prob_of_tok = pq;
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    uint32_t sample_row_excluding(uint32_t row_idx, uint32_t exclude_tok, float temperature, float top_p, int top_k) {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
        }
        double rem = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            if (cand[i].second == exclude_tok) probs[i] = 0.0;
            rem += probs[i];
        }
        if (rem <= 1e-12) return exclude_tok;
        std::uniform_real_distribution<double> uni(0.0, rem);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (probs[i] > 0.0 && r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    uint32_t pick_gpu_topk(float temperature, int top_k, uint32_t lm_rows = 1u) const {
        if (!use_gpu_topk || temperature <= 0.0f) return 0u;
        if (lm_rows <= 8u) {
            // c1 T>0: lazy 16-wide ARM64 NEON only scans ~2.5 accepted rows (~0.18 ms) vs full 8-row GPU Top-K!
            return (top_k > 0 && top_k <= 32) ? (uint32_t)top_k : 0u;
        }
        // c4/c8 batched verify (lm_rows >= 9): GPU Batched Top-K eliminates 12..32 CPU vocab scans!
        if (top_k > 0 && top_k <= (int)TOPK_MAX_K) return (uint32_t)top_k;
        return 32u;
    }

    uint32_t prefill(uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                     float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                     bool observe_dspark = true, LayerDiag* out_diag = nullptr,
                     uint32_t save_prefix_len = 0u, const std::atomic<bool>* cancel_flag = nullptr) {
        if (n_tokens == 0u) return 0u;
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t obs_win = use_dflash2() ? (uint32_t)df2_prefill_win : SWA_WIN;
        if (save_prefix_len > 0u) obs_win += 128u;
        uint32_t dsp_start_idx = (n_tokens > obs_win) ? (n_tokens - obs_win) : 0u;

        bool skip_unembed = (top_k == -2);
        uint32_t gtk = skip_unembed ? 0u : pick_gpu_topk(temperature, top_k, 1u);
        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        // Balanced multi-chunk prefill: avoids tiny-tail MoE NAX padding cliffs (e.g. 4619 -> 2310+2309 instead of 4096+523!)
        uint32_t n_chunks = (n_tokens + MAX_M - 1u) / MAX_M;
        uint32_t chunk_lim = (n_tokens + n_chunks - 1u) / n_chunks;
        for (uint32_t off = 0; off < n_tokens; off += chunk_lim) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return 200006u;
            uint32_t cnt = std::min(chunk_lim, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            uint32_t ckpt_local = (save_prefix_len > c_start && save_prefix_len <= c_start + cnt)
                                      ? (save_prefix_len - c_start) : 0u;
            bool need_cap = observe_dspark && has_drafter() && ((off + cnt > dsp_start_idx) || ckpt_local > 0u);
            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 8u, c_start, false, need_cap, (is_last && !skip_unembed) ? 1u : 0u,
                          is_last ? out_diag : nullptr, nullptr, nullptr, ckpt_local, is_last ? gtk : 0u);
            slot_pos[slot] = c_start + cnt;
            if (need_cap && (off + cnt > dsp_start_idx)) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                if (is_last && !skip_unembed) {
                    // Defer last-chunk drafter observe into first propose CB: emits first token immediately!
                    pending_obs_list[slot] = {true, slot, c_start + obs_local, cnt, obs_local, cnt - obs_local};
                } else {
                    dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
                }
            }
        }
        hist_append(slot, tokens, n_tokens);
        uint32_t first = skip_unembed ? 0u : sample_row(0, temperature, top_p, top_k);
        if (!skip_unembed) hist_append(slot, &first, 1u);
        return first;
    }

    // Inkling-2 Multimodal Prefill: computes embed_norm(embed[tokens]), scatters mm_embeds_bf16 at mm_positions
    // AFTER embed_norm (100% bit-exact with mlx_vlm Inkling2Model), and runs standard 1D causal prefill + drafter observe!
    uint32_t prefill_embeds(
        uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
        const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
        float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
        bool observe_dspark = true, LayerDiag* out_diag = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        if (n_tokens == 0u) return 0u;
        if (num_mm_tokens == 0u || !mm_positions || !mm_embeds_bf16) {
            return prefill(slot, tokens, n_tokens, temperature, top_p, top_k, observe_dspark, out_diag, 0u, cancel_flag);
        }
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t obs_win = use_dflash2() ? (uint32_t)df2_prefill_win : SWA_WIN;
        uint32_t dsp_start_idx = (n_tokens > obs_win) ? (n_tokens - obs_win) : 0u;

        // Check whether mm_positions is sorted ascending (always true from np.where in metal-mm-sidecar)
        bool mm_sorted = true;
        for (uint32_t i = 1u; i < num_mm_tokens; ++i) {
            if (mm_positions[i] < mm_positions[i - 1u]) { mm_sorted = false; break; }
        }

        bool skip_unembed = (top_k == -2);
        uint32_t gtk = skip_unembed ? 0u : pick_gpu_topk(temperature, top_k, 1u);
        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        std::vector<uint32_t> chunk_mm_pos;
        std::vector<uint16_t> chunk_mm_tmp;
        chunk_mm_pos.reserve(std::min(num_mm_tokens, MAX_M));

        uint32_t n_chunks = (n_tokens + MAX_M - 1u) / MAX_M;
        uint32_t chunk_lim = (n_tokens + n_chunks - 1u) / n_chunks;
        uint32_t mm_cur = 0u;

        for (uint32_t off = 0u; off < n_tokens; off += chunk_lim) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return 200006u;
            uint32_t cnt = std::min(chunk_lim, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0u; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            bool need_cap = observe_dspark && has_drafter() && (off + cnt > dsp_start_idx);

            chunk_mm_pos.clear();
            const uint16_t* chunk_emb_ptr = nullptr;
            if (mm_sorted) {
                while (mm_cur < num_mm_tokens && mm_positions[mm_cur] < (int32_t)off) ++mm_cur;
                uint32_t i0 = mm_cur;
                while (mm_cur < num_mm_tokens && mm_positions[mm_cur] < (int32_t)(off + cnt)) {
                    chunk_mm_pos.push_back((uint32_t)(mm_positions[mm_cur] - (int32_t)off));
                    ++mm_cur;
                }
                if (!chunk_mm_pos.empty()) chunk_emb_ptr = mm_embeds_bf16 + (size_t)i0 * H;
            } else {
                chunk_mm_tmp.clear();
                for (uint32_t i = 0u; i < num_mm_tokens; ++i) {
                    int32_t mp = mm_positions[i];
                    if (mp >= (int32_t)off && mp < (int32_t)(off + cnt)) {
                        chunk_mm_pos.push_back((uint32_t)(mp - (int32_t)off));
                        const uint16_t* row_p = mm_embeds_bf16 + (size_t)i * H;
                        chunk_mm_tmp.insert(chunk_mm_tmp.end(), row_p, row_p + H);
                    }
                }
                if (!chunk_mm_pos.empty()) chunk_emb_ptr = chunk_mm_tmp.data();
            }

            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 8u, c_start, false, need_cap, (is_last && !skip_unembed) ? 1u : 0u,
                          is_last ? out_diag : nullptr, nullptr, nullptr, 0u, is_last ? gtk : 0u,
                          false, chunk_emb_ptr, chunk_mm_pos.empty() ? nullptr : chunk_mm_pos.data(),
                          (uint32_t)chunk_mm_pos.size());
            slot_pos[slot] = c_start + cnt;
            if (need_cap && (off + cnt > dsp_start_idx)) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                if (is_last && !skip_unembed) {
                    pending_obs_list[slot] = {true, slot, c_start + obs_local, cnt, obs_local, cnt - obs_local};
                } else {
                    dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
                }
            }
        }
        // Append only non-image text tokens to n-gram lookup history (never match repeated image placeholder IDs!)
        {
            std::vector<uint32_t> text_only;
            text_only.reserve(std::min<uint32_t>(n_tokens, 16384u));
            uint32_t tail_start = (n_tokens > 16384u) ? (n_tokens - 16384u) : 0u;
            uint32_t m_idx = 0u;
            if (mm_sorted) {
                while (m_idx < num_mm_tokens && mm_positions[m_idx] < (int32_t)tail_start) ++m_idx;
            }
            for (uint32_t t = tail_start; t < n_tokens; ++t) {
                if (mm_sorted && m_idx < num_mm_tokens && mm_positions[m_idx] == (int32_t)t) {
                    ++m_idx;
                    continue;
                }
                if (tokens[t] == 200054u) continue;
                text_only.push_back(tokens[t]);
            }
            if (!text_only.empty()) hist_append(slot, text_only.data(), (uint32_t)text_only.size());
        }
        uint32_t first = skip_unembed ? 0u : sample_row(0, temperature, top_p, top_k);
        if (!skip_unembed) hist_append(slot, &first, 1u);
        return first;
    }

    // Move 37 R6: Multi-Slot Batched Short-Prompt Cold Prefill (2..8 simultaneous cold slots in ONE 48-visit GPU pass!)
    void prefill_batch_cold(
        const uint32_t* slots,
        const std::vector<const std::vector<uint32_t>*>& prompts,
        const float* temps, const float* top_ps, const int* top_ks,
        const uint64_t* seeds, bool observe_dspark, uint32_t* out_first_toks
    ) {
        uint32_t n_req = (uint32_t)prompts.size();
        if (n_req == 0u || n_req > n_slots) return;
        for (uint32_t r = 0u; r < n_req; ++r) {
            if (slots[r] >= LONG_SLOTS) { set_compact_kv_mode(true); break; }
        }
        flush_pending_observe();

        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t M_tot = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) M_tot += (uint32_t)prompts[r]->size();
        std::vector<uint32_t> tok_v(M_tot), pos_v(M_tot), sl_v(M_tot);

        uint32_t cur = 0u;
        uint32_t gtk = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots[r];
            reset_slot(sid);
            const auto& pr = *prompts[r];
            uint32_t plen = (uint32_t)pr.size();
            vlay.off[r] = cur;
            vlay.cnt[r] = plen;
            vlay.id[r]  = sid;
            std::memcpy(tok_v.data() + cur, pr.data(), plen * sizeof(uint32_t));
            for (uint32_t k = 0u; k < plen; ++k) {
                pos_v[cur + k] = k;
                sl_v[cur + k]  = sid;
            }
            cur += plen;
            gtk = std::max(gtk, pick_gpu_topk(temps[r], top_ks[r], n_req));
        }

        bool want_obs = observe_dspark && has_drafter();
        forward_batch(tok_v.data(), pos_v.data(), sl_v.data(), M_tot, n_req, 0u, 0u,
                      false /*is_prefill*/, 0u, false /*save_xp*/, want_obs,
                      3u /*var_lay last-row gather logits*/, nullptr, &vlay, nullptr, 0u, gtk);

        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots[r];
            const auto& pr = *prompts[r];
            uint32_t plen = vlay.cnt[r];
            slot_pos[sid] = plen;
            if (want_obs) {
                pending_obs_list[sid] = {true, sid, 0u, M_tot, vlay.off[r], plen};
            }
            if (temps[r] > 0.0f) rng.seed((uint32_t)seeds[r]);
            uint32_t first = sample_row(r, temps[r], top_ps[r], top_ks[r]);
            hist_append(sid, pr.data(), plen);
            hist_append(sid, &first, 1u);
            out_first_toks[r] = first;
        }
    }

    uint32_t decode_step_ar(uint32_t slot, uint32_t tok, float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                            bool observe_dspark = false, LayerDiag* out_diag = nullptr) {
        flush_pending_observe();
        uint32_t p = slot_pos[slot];
        uint32_t gtk = pick_gpu_topk(temperature, top_k, 1u);
        forward_batch(&tok, &p, &slot, 1u, 1u, 1u, slot, false, p, false,
                      observe_dspark && weights.dspark.loaded, 1u, out_diag, nullptr, nullptr, 0u, gtk);
        slot_pos[slot] = p + 1u;
        if (observe_dspark && weights.dspark.loaded) {
            dspark_observe(slot, p, 1u, 0u, 1u);
        }
        stats.tokens_emitted++;
        uint32_t nt = sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &nt, 1u);
        return nt;
    }

    void decode_step_batch(const uint32_t* active_slots, const uint32_t* toks, uint32_t n_active,
                           const float* temps, const float* top_ps, const int* top_ks, uint32_t* out_toks) {
        flush_pending_observe();
        uint32_t pos[MAX_SLOTS];
        uint32_t gtk = 0u;
        for (uint32_t i = 0; i < n_active; ++i) {
            pos[i] = slot_pos[active_slots[i]];
            gtk = std::max(gtk, pick_gpu_topk(temps[i], top_ks[i], n_active));
        }
        bool contig = true;
        for (uint32_t i = 0; i < n_active; ++i) if (active_slots[i] != i) contig = false;
        if (contig && n_active > 1u) {
            forward_batch(toks, pos, active_slots, n_active, n_active, 1u, 0u, false, 0u, false, false, 2u,
                          nullptr, nullptr, nullptr, 0u, gtk);
            for (uint32_t i = 0; i < n_active; ++i) {
                slot_pos[i] = pos[i] + 1u;
                out_toks[i] = sample_row(i, temps[i], top_ps[i], top_ks[i]);
                hist_append(i, &out_toks[i], 1u);
                stats.tokens_emitted++;
            }
        } else {
            for (uint32_t i = 0; i < n_active; ++i) {
                out_toks[i] = decode_step_ar(active_slots[i], toks[i], temps[i], top_ps[i], top_ks[i], false);
            }
        }
    }

    std::vector<uint32_t> decode_step_dspark(uint32_t slot, uint32_t anchor_tok,
                                             float temperature = 0.0f, float top_p = 1.0f, int top_k = 0) {
        if (!has_drafter() || draft_k <= 0) {
            return {decode_step_ar(slot, anchor_tok, temperature, top_p, top_k, false)};
        }
        uint32_t p0 = slot_pos[slot];
        uint32_t cur_ctx_cap = active_global_ctx();
        uint32_t kv_rem = (cur_ctx_cap > p0 + 1u) ? (cur_ctx_cap - p0 - 1u) : 0u;
        if (kv_rem == 0u) {
            return {decode_step_ar(slot, anchor_tok, temperature, top_p, top_k, false)};
        }
        uint32_t max_k = std::min<uint32_t>((uint32_t)std::clamp(draft_k, 1, 7), kv_rem);

        // Move 37 R10: Edit-Boundary >=10-Gram Cooldown-Bypass + Direct-Jump Escalating K = 15/63 -> 31/127 -> 63 -> 127 (B <= 128, 100% lossless!)
        if (use_ngram && temperature <= 0.0f && kv_rem >= 4u) {
            uint32_t ng_cap = (slot_ngram_streak[slot] >= 3) ? 127u
                            : ((slot_ngram_streak[slot] >= 2) ? 63u
                            : ((slot_ngram_streak[slot] >= 1) ? 127u : 63u));
            ng_cap = std::min(ng_cap, kv_rem);
            uint32_t ng_drafts[128] = {};
            uint32_t ng_ml = 0u;
            uint32_t ng_k = try_ngram_lookup(slot, anchor_tok, ng_cap, ng_drafts, &ng_ml);
            // Cap short-prefix matches (<16 tokens) conservatively so normal prose never over-drafts;
            // long verbatim suffix matches (>=16 tokens) jump directly to K=63 -> K=127!
            if (ng_ml < 16u) {
                uint32_t safe_cap = (slot_ngram_streak[slot] >= 3) ? 127u
                                  : ((slot_ngram_streak[slot] >= 2) ? 63u
                                  : ((slot_ngram_streak[slot] >= 1) ? 31u : 15u));
                if (ng_k > safe_cap) ng_k = safe_cap;
            } else if (slot_ngram_streak[slot] == 0 && ng_k > 63u) {
                ng_k = 63u;
            }
            bool allow_ng = false;
            if (slot_ngram_cd[slot] > 0) {
                if (ng_ml >= 10u && ng_k >= 6u) {
                    slot_ngram_cd[slot] = 0; // Unambiguous >=10-gram suffix match after edit -> bypass cooldown!
                    allow_ng = true;
                } else {
                    slot_ngram_cd[slot]--;
                }
            } else if (ng_k >= 4u) {
                allow_ng = true;
            }
            if (allow_ng) {
                if (slot_ngram_streak[slot] == 0 && ng_ml < 12u && ng_k > max_k) ng_k = max_k;
                uint32_t B = ng_k + 1u;
                uint32_t toks[128], pos[128], sl[128];
                toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot;
                for (uint32_t i = 0; i < ng_k; ++i) {
                    toks[1u + i] = ng_drafts[i];
                    pos[1u + i]  = p0 + 1u + i;
                    sl[1u + i]   = slot;
                }
                // Inline-flush pending drafter observe in the SAME CB (0.00 ms extra CB sync!)
                forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, true, true, 2u,
                              nullptr, nullptr, nullptr, 0u, 0u, true /*inline_flush_obs*/);
                const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
                std::vector<uint32_t> emitted;
                emitted.reserve(128);
                uint32_t accepted = 0u;
                for (uint32_t i = 0; i < ng_k; ++i) {
                    if (am[i] == ng_drafts[i]) {
                        emitted.push_back(ng_drafts[i]);
                        accepted++;
                    } else {
                        emitted.push_back(am[i]);
                        break;
                    }
                }
                if (accepted == ng_k) emitted.push_back(am[ng_k]);
                slot_pos[slot] = p0 + B;
                if (accepted < ng_k) rollback_slot_conv(slot, accepted, ng_k, false);
                pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
                hist_append(slot, emitted.data(), (uint32_t)emitted.size());
                ngram_hits++;
                ngram_accepted += accepted;
                if (accepted >= ng_k * 3u / 4u && accepted >= 6u) {
                    slot_ngram_streak[slot] = std::min(slot_ngram_streak[slot] + 1, 3);
                } else {
                    slot_ngram_streak[slot] = 0;
                    if (accepted < 2u) slot_ngram_cd[slot] = 4;
                }
                stats.draft_proposed += ng_k;
                stats.draft_accepted += accepted;
                stats.spec_cycles++;
                stats.tokens_emitted += emitted.size();
                return emitted;
            } else {
                slot_ngram_streak[slot] = 0;
            }
        }

        uint32_t want_br = (max_tree_br > 0) ? (uint32_t)max_tree_br : (use_dflash2() ? 2u : ((temperature > 0.0f) ? 2u : 1u));
        uint32_t tree_br = (use_bayes_pruner && (use_dflash2() || use_q4_markov || use_q8_markov) && want_br >= 2u && kv_rem >= (uint32_t)std::clamp(max_tree_b, 8, 16))
            ? std::clamp(want_br, 1u, 4u) : 1u;

        uint32_t br_drafts[MAX_SLOTS][8] = {};
        float    br_confs[MAX_SLOTS][8]  = {};
        double prop_ms = dspark_propose_batch(&slot, &anchor_tok, &p0, 1u, max_k, br_drafts, br_confs, tree_br);
        t_prop_ema = 0.85f * t_prop_ema + 0.15f * (float)prop_ms;

        // Move 37 R3: Exact Concavity Marginal-Cost Bayes-Optimal Multi-Branch Speculative Tree Pruner!
        uint32_t kb[4] = {0u, 0u, 0u, 0u};
        uint32_t B = 1u;
        if (!use_bayes_pruner) {
            kb[0] = max_k;
            B = max_k + 1u;
        } else {
            float cal = slot_cal[slot];
            float raw_sum0 = 0.0f;
            for (uint32_t b = 0u; b < tree_br; ++b) raw_sum0 += std::max(br_confs[b][0], 0.0f);
            float cal0 = std::min(cal, 0.98f / std::max(raw_sum0, 1e-4f));
            float gain[4][8] = {};
            for (uint32_t b = 0u; b < tree_br; ++b) {
                bool dup = false;
                for (uint32_t pb = 0u; pb < b; ++pb) if (br_drafts[b][0] == br_drafts[pb][0]) dup = true;
                if (dup) continue;
                float g = std::clamp(br_confs[b][0] * cal0, 0.0f, 0.98f);
                gain[b][0] = g;
                uint32_t b_lim = (b == 0u) ? max_k : std::min<uint32_t>(max_k, 4u);
                for (uint32_t j = 1u; j < b_lim; ++j) {
                    g *= std::clamp(br_confs[b][j] * cal, 0.02f, 0.99f);
                    gain[b][j] = g;
                }
            }
            uint32_t max_b = (uint32_t)std::clamp(max_tree_b, 8, 16);
            uint32_t cur_k[4] = {0u, 0u, 0u, 0u};
            float cur_emit = 1.0f;
            float best_rate = 1.0f / (t_verify_ema[1] + t_prop_ema);
            uint32_t best_k[4] = {0u, 0u, 0u, 0u};
            uint32_t best_B = 1u;
            for (uint32_t nb = 2u; nb <= max_b; ++nb) {
                int pick_b = -1;
                float pick_g = 0.0f;
                for (uint32_t b = 0u; b < tree_br; ++b) {
                    if (cur_k[b] < max_k && gain[b][cur_k[b]] > pick_g) {
                        pick_g = gain[b][cur_k[b]];
                        pick_b = (int)b;
                    }
                }
                if (pick_b < 0 || pick_g <= 1e-4f) break;
                cur_k[pick_b]++;
                cur_emit += pick_g;
                uint32_t cur_nbr = 0u;
                for (uint32_t b = 0u; b < tree_br; ++b) if (cur_k[b] > 0u) cur_nbr++;
                float extra_ms = (cur_nbr >= 2u) ? (tree_moe_penalty_ms * (float)(cur_nbr - 1u)) : 0.0f;
                float rate = cur_emit / (t_verify_ema[nb] + t_prop_ema + extra_ms);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_B = nb;
                    for (uint32_t b = 0u; b < 4u; ++b) best_k[b] = cur_k[b];
                }
            }
            for (uint32_t b = 0u; b < 4u; ++b) kb[b] = best_k[b];
            B = best_B;
        }

        uint32_t act_br_idx[4] = {}, act_br_k[4] = {}, act_br_off[4] = {};
        uint32_t n_br = 0u;
        uint32_t toks[16], pos[16], sl[16];
        toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot;
        uint32_t cur_row = 1u;
        for (uint32_t b = 0u; b < tree_br; ++b) {
            if (kb[b] == 0u) continue;
            act_br_idx[n_br] = b;
            act_br_k[n_br]   = kb[b];
            act_br_off[n_br] = cur_row;
            for (uint32_t i = 0u; i < kb[b]; ++i) {
                toks[cur_row] = br_drafts[b][i];
                pos[cur_row]  = p0 + 1u + i;
                sl[cur_row]   = slot;
                cur_row++;
            }
            n_br++;
        }
        B = cur_row;

        TreeVerifyLayout tlay{};
        if (n_br >= 2u) {
            tlay.enabled = true;
            tlay.base_pos = p0;
            for (uint32_t i = 0u; i < 4u; ++i) tlay.br_off[i] = (i < n_br) ? act_br_off[i] : 9999u;
        }

        uint32_t gtk = pick_gpu_topk(temperature, top_k, B);
        double ver_ms = forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, (B > 1u), true, (B > 1u) ? 2u : 1u,
                                      nullptr, nullptr, tlay.enabled ? &tlay : nullptr, 0u, gtk);
        if (B >= 1u && B <= 16u && ver_ms > 1.0 && ver_ms < 200.0) {
            t_verify_warmup++;
            if (t_verify_warmup == 6) {
                // One-shot hardware auto-scale AFTER GPU P-state clocks warm up (avoids cold cycle #1 bias!)
                float scale = std::clamp((float)ver_ms / t_verify_ema[B], 0.25f, 2.5f);
                if (std::fabs(scale - 1.0f) > 0.15f) {
                    for (uint32_t bi = 1u; bi <= 16u; ++bi) t_verify_ema[bi] *= scale;
                } else {
                    t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
                }
            } else if (t_verify_warmup > 6 && (float)ver_ms < 2.0f * t_verify_ema[B]) {
                t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
            }
        }

        std::vector<uint32_t> emitted;
        emitted.reserve(8);
        uint32_t accepted = 0u;
        uint32_t win_br = 0u;
        if (n_br == 0u) {
            emitted.push_back(sample_row(0, temperature, top_p, top_k));
        } else if (temperature <= 0.0f) {
            const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
            uint32_t tok0 = am[0];
            int hit_br = -1;
            for (uint32_t b = 0u; b < n_br; ++b) {
                if (br_drafts[act_br_idx[b]][0] == tok0) { hit_br = (int)b; break; }
            }
            if (hit_br < 0) {
                emitted.push_back(tok0);
            } else {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                emitted.push_back(tok0);
                accepted = 1u;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    if (am[row_pred] == br_drafts[bi][i]) {
                        emitted.push_back(br_drafts[bi][i]);
                        accepted++;
                    } else {
                        emitted.push_back(am[row_pred]);
                        break;
                    }
                }
                if (accepted == bk) emitted.push_back(am[bo + bk - 1u]);
            }
        } else {
            uint32_t cands0[4];
            for (uint32_t b = 0u; b < n_br; ++b) cands0[b] = br_drafts[act_br_idx[b]][0];
            uint32_t tok0 = 0u;
            int hit_br = verify_sample_t(0u, cands0, n_br, temperature, top_p, top_k, &tok0);
            emitted.push_back(tok0);
            if (hit_br >= 0) {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                accepted = 1u;
                bool rejected = false;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    uint32_t tok = 0u;
                    int hit = verify_sample_t(row_pred, &br_drafts[bi][i], 1u, temperature, top_p, top_k, &tok);
                    emitted.push_back(tok);
                    if (hit >= 0) {
                        accepted++;
                    } else {
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) emitted.push_back(sample_row(bo + bk - 1u, temperature, top_p, top_k));
            }
        }

        slot_pos[slot] = p0 + 1u + accepted;
        if (tlay.enabled) {
            commit_tree_branch_state(slot, p0, B, act_br_off[win_br], accepted, (win_br > 0u && accepted > 0u));
        } else if (n_br == 1u && accepted < act_br_k[0]) {
            slot_pos[slot] = p0 + B;
            rollback_slot_conv(slot, accepted, act_br_k[0], false);
        }

        if (n_br > 0u) {
            uint32_t total_drafts = B - 1u;
            slot_acc_ema[slot] = 0.65f * slot_acc_ema[slot] + 0.35f * ((float)accepted / (float)total_drafts);
            float sum_c = 0.0f;
            for (uint32_t b = 0u; b < n_br; ++b) sum_c += std::max(br_confs[act_br_idx[b]][0], 0.03f);
            if (accepted >= 1u) {
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br];
                uint32_t checked_tail = std::min(bk - 1u, accepted);
                for (uint32_t j = 1u; j <= checked_tail; ++j) sum_c += std::max(br_confs[bi][j], 0.05f);
            }
            slot_acc_num[slot]  = 0.85f * slot_acc_num[slot]  + (float)accepted;
            slot_conf_den[slot] = 0.85f * slot_conf_den[slot] + sum_c;
            slot_cal[slot] = std::clamp(slot_acc_num[slot] / std::max(slot_conf_den[slot], 0.5f), 0.50f, 1.40f);
        }
        pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
        hist_append(slot, emitted.data(), (uint32_t)emitted.size());

        stats.draft_proposed += (B - 1u);
        stats.draft_accepted += accepted;
        stats.spec_cycles++;
        stats.tokens_emitted += emitted.size();
        return emitted;
    }

    // Batched Multi-Stream Speculative DSpark (`n_active = 2..4`) with Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
    // 100% lossless for both T=0 (greedy) and T>0 (exact Leviathan-Chen per stream), handles arbitrary active slot subsets!
    void decode_step_dspark_batch(const uint32_t* active_slots, const uint32_t* anchor_toks, uint32_t n_active,
                                  const float* temps, const float* top_ps, const int* top_ks,
                                  uint32_t out_emitted[MAX_SLOTS][8], uint32_t out_counts[MAX_SLOTS]) {
        if (n_active == 0u) return;
        if (!has_drafter() || draft_k <= 0) {
            uint32_t out1[MAX_SLOTS];
            decode_step_batch(active_slots, anchor_toks, n_active, temps, top_ps, top_ks, out1);
            for (uint32_t r = 0; r < n_active; ++r) { out_emitted[r][0] = out1[r]; out_counts[r] = 1u; }
            return;
        }
        if (n_active == 1u) {
            auto v = decode_step_dspark(active_slots[0], anchor_toks[0], temps[0], top_ps[0], top_ks[0]);
            out_counts[0] = (uint32_t)v.size();
            for (size_t i = 0; i < v.size(); ++i) out_emitted[0][i] = v[i];
            return;
        }

        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        // Move 37 R6: Full k=7 DFlash2 proposals on c5..c8 (32K SLC shortlist, B=48..64 Hardware NAX verify!)
        uint32_t prop_k = use_dflash2()
                        ? max_k
                        : ((use_bayes_pruner && n_active >= 4u) ? std::min<uint32_t>(max_k, 4u)
                        : (use_bayes_pruner && n_active == 3u) ? std::min<uint32_t>(max_k, 5u)
                        : max_k);
        uint32_t p0[MAX_SLOTS] = {};
        uint32_t kv_rem_r[MAX_SLOTS] = {};
        uint32_t cur_ctx_cap = active_global_ctx();
        for (uint32_t r = 0; r < n_active; ++r) {
            p0[r] = slot_pos[active_slots[r]];
            kv_rem_r[r] = (cur_ctx_cap > p0[r] + 1u) ? (cur_ctx_cap - p0[r] - 1u) : 0u;
        }

        uint32_t drafts[MAX_SLOTS][8] = {};
        float confs[MAX_SLOTS][8] = {};
        double prop_ms = dspark_propose_batch(active_slots, anchor_toks, p0, n_active, prop_k, drafts, confs);
        max_k = prop_k;
        if (prop_ms > 0.3 && prop_ms < 25.0) {
            if (grp_ms_warmup + nax_ms_warmup < 2) prop_batch_ms_ema = (float)prop_ms;
            else                                   prop_batch_ms_ema = 0.85f * prop_batch_ms_ema + 0.15f * (float)prop_ms;
        }

        // Move 37 R7: Piecewise Two-Regime Global-Max Heterogeneous Per-Stream Marginal-Gain Bayes Packing!
        // Evaluates BOTH grp4 (M<=32, steep 1.35ms/tok) AND BM=16 DB NAX (M>=33, flat 0.28ms/tok!) globally
        // so c8/c16 crosses the non-convex M=32->33 barrier whenever remaining draft mass justifies NAX!
        float cum_p[MAX_SLOTS][8] = {};
        for (uint32_t r = 0; r < n_active; ++r) {
            float cal = slot_cal[active_slots[r]];
            float surv = 1.0f;
            for (uint32_t j = 0; j < max_k; ++j) {
                float qj = std::clamp(cal * confs[r][j], 0.02f, 0.99f);
                surv *= qj;
                cum_p[r][j] = surv;
            }
        }
        uint32_t kr[MAX_SLOTS] = {};
        uint32_t M_tot = n_active;
        const uint32_t MAX_BATCH_VERIFY_M = (n_active >= 33u && use_dflash2())
            ? (uint32_t)std::clamp(c64_max_m, 128, 512)
            : ((n_active >= 17u && use_dflash2())
                ? (uint32_t)std::clamp(c32_max_m, 64, 256)
                : ((n_active >= 9u && use_dflash2())
                    ? (uint32_t)std::clamp(c16_max_m, 48, 128)
                    : ((n_active >= 5u && use_dflash2())
                        ? (uint32_t)std::clamp(c8_max_m, 32, 64)
                        : (uint32_t)std::clamp(c4_max_m, 8, 32))));
        const uint32_t nax_thresh = (uint32_t)moe_nax_min_m;
        auto pred_ver_ms = [&](uint32_t m) -> float {
            if (m < nax_thresh) return grp_base_ms_ema + grp_slope_ms_ema * (float)m;
            return nax_base_ms_ema + nax_slope_ms_ema * (float)m;
        };
        auto pred_cyc_ms = [&](uint32_t m) -> float {
            return pred_ver_ms(m) + prop_batch_ms_ema;
        };
        if (use_bayes_pruner && use_hetero_batch) {
            uint32_t cur_kr[MAX_SLOTS] = {};
            uint32_t best_kr[MAX_SLOTS] = {};
            uint32_t cur_M = n_active;
            uint32_t best_M = n_active;
            float cur_E = (float)n_active;
            float best_tps = cur_E / pred_cyc_ms(cur_M);
            while (cur_M < MAX_BATCH_VERIFY_M) {
                int best_r = -1;
                float best_gain = -1.0f;
                for (uint32_t r = 0; r < n_active; ++r) {
                    uint32_t lim_r = std::min(max_k, kv_rem_r[r]);
                    if (cur_kr[r] < lim_r && cum_p[r][cur_kr[r]] > best_gain) {
                        best_gain = cum_p[r][cur_kr[r]];
                        best_r = (int)r;
                    }
                }
                if (best_r < 0 || best_gain <= 0.01f) break;
                cur_kr[best_r]++;
                cur_M++;
                cur_E += best_gain;
                float tps = cur_E / pred_cyc_ms(cur_M);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_M = cur_M;
                    for (uint32_t r = 0; r < n_active; ++r) best_kr[r] = cur_kr[r];
                }
            }
            for (uint32_t r = 0; r < n_active; ++r) kr[r] = best_kr[r];
            M_tot = best_M;
        } else {
            uint32_t per_k = std::min(max_k, (MAX_BATCH_VERIFY_M / n_active) - 1u);
            M_tot = 0u;
            for (uint32_t r = 0; r < n_active; ++r) {
                kr[r] = std::min(per_k, kv_rem_r[r]);
                M_tot += kr[r] + 1u;
            }
        }

        // Pack variable per-slot rows into contiguous [0 .. M_tot-1] batch!
        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t toks[512], pos[512], sl[512];
        uint32_t cur = 0u;
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t B_r = kr[r] + 1u;
            vlay.off[r] = cur;
            vlay.cnt[r] = B_r;
            vlay.id[r]  = s;
            toks[cur] = anchor_toks[r];
            pos[cur]  = p0[r];
            sl[cur]   = s;
            for (uint32_t i = 0; i < kr[r]; ++i) {
                toks[cur + 1u + i] = drafts[r][i];
                pos[cur + 1u + i]  = p0[r] + 1u + i;
                sl[cur + 1u + i]   = s;
            }
            cur += B_r;
        }

        uint32_t gtk = 0u;
        for (uint32_t r = 0; r < n_active; ++r) gtk = std::max(gtk, pick_gpu_topk(temps[r], top_ks[r], M_tot));
        double ver_ms = forward_batch(toks, pos, sl, M_tot, n_active, 0u, 0u, false, 0u,
                                      true /*save_xp*/, true /*capture_dspark*/, 2u /*all M_tot logits*/,
                                      nullptr, &vlay, nullptr, 0u, gtk);
        // Cold-spike-proof independent Two-Regime EMA calibration (never corrupts priors on cold cycle #1 or >2x spikes!)
        if (ver_ms > 2.0 && ver_ms < 250.0) {
            float pred_v = pred_ver_ms(M_tot);
            if (M_tot < nax_thresh) {
                grp_ms_warmup++;
                if (grp_ms_warmup == 4) {
                    float sc = std::clamp((float)ver_ms / std::max(pred_v, 1.0f), 0.4f, 2.0f);
                    grp_base_ms_ema  *= sc;
                    grp_slope_ms_ema *= sc;
                } else if (grp_ms_warmup > 4 && (float)ver_ms < 2.0f * pred_v) {
                    float err_ms = (float)ver_ms - pred_v;
                    grp_base_ms_ema  = std::clamp(grp_base_ms_ema  + 0.03f  * err_ms, 6.0f, 40.0f);
                    grp_slope_ms_ema = std::clamp(grp_slope_ms_ema + 0.004f * err_ms, 0.3f, 3.0f);
                }
            } else {
                nax_ms_warmup++;
                if (nax_ms_warmup == 4) {
                    float sc = std::clamp((float)ver_ms / std::max(pred_v, 1.0f), 0.4f, 2.0f);
                    nax_base_ms_ema  *= sc;
                    nax_slope_ms_ema *= sc;
                } else if (nax_ms_warmup > 4 && (float)ver_ms < 2.0f * pred_v) {
                    float err_ms = (float)ver_ms - pred_v;
                    nax_base_ms_ema  = std::clamp(nax_base_ms_ema  + 0.04f  * err_ms, 18.0f, 90.0f);
                    nax_slope_ms_ema = std::clamp(nax_slope_ms_ema + 0.002f * err_ms, 0.08f, 1.2f);
                }
            }
        }

        const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
        uint32_t acc_arr[MAX_SLOTS] = {};
        bool any_t_pos = false;
        for (uint32_t r = 0; r < n_active; ++r) {
            if (temps[r] > 0.0f) { any_t_pos = true; break; }
        }
        auto verify_one_stream = [&](uint32_t r, std::mt19937* local_rng) {
            uint32_t k = kr[r];
            uint32_t off = vlay.off[r];
            uint32_t accepted = 0u;
            uint32_t n_emit = 0u;
            if (k == 0u) {
                out_emitted[r][n_emit++] = sample_row(off, temps[r], top_ps[r], top_ks[r], nullptr, 0u, local_rng);
            } else if (temps[r] <= 0.0f) {
                for (uint32_t i = 0; i < k; ++i) {
                    if (am[off + i] == drafts[r][i]) {
                        out_emitted[r][n_emit++] = drafts[r][i];
                        accepted++;
                    } else {
                        out_emitted[r][n_emit++] = am[off + i];
                        break;
                    }
                }
                if (accepted == k) out_emitted[r][n_emit++] = am[off + k];
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < k; ++i) {
                    uint32_t tok = 0u;
                    int hit = verify_sample_t(off + i, &drafts[r][i], 1u, temps[r], top_ps[r], top_ks[r], &tok, local_rng);
                    out_emitted[r][n_emit++] = tok;
                    if (hit >= 0) {
                        accepted++;
                    } else {
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) out_emitted[r][n_emit++] = sample_row(off + k, temps[r], top_ps[r], top_ks[r], nullptr, 0u, local_rng);
            }
            out_counts[r] = n_emit;
            acc_arr[r] = accepted;
        };

        // Move 37 R10: 8-Thread Parallel T>0 Batch Verification/Sampling (deterministic per-stream RNG seeds!)
        if (any_t_pos && n_active >= 8u) {
            uint32_t seeds_r[MAX_SLOTS];
            for (uint32_t r = 0; r < n_active; ++r) seeds_r[r] = rng();
            const uint32_t n_th = std::min<uint32_t>(8u, n_active);
            std::thread ths[8];
            for (uint32_t t = 0u; t < n_th; ++t) {
                uint32_t r0 = (n_active * t) / n_th;
                uint32_t r1 = (n_active * (t + 1u)) / n_th;
                ths[t] = std::thread([&, r0, r1]() {
                    for (uint32_t r = r0; r < r1; ++r) {
                        std::mt19937 lrng(seeds_r[r]);
                        verify_one_stream(r, &lrng);
                    }
                });
            }
            for (uint32_t t = 0u; t < n_th; ++t) ths[t].join();
        } else {
            for (uint32_t r = 0; r < n_active; ++r) verify_one_stream(r, nullptr);
        }

        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t k = kr[r];
            uint32_t B_r = k + 1u;
            uint32_t off = vlay.off[r];
            uint32_t accepted = acc_arr[r];
            uint32_t n_emit = out_counts[r];
            slot_pos[s] = p0[r] + B_r;

            // Move 37 R10: Deferred GPU Batched Conv Rollback (-23.5 ms CPU stall at c64!)
            if (accepted < k) {
                if (use_gpu_rollback && p_rollback_conv_batch && n_active >= 2u) {
                    queue_conv_rollback(s, accepted, k, true /*var_xp*/);
                } else {
                    rollback_slot_conv(s, accepted, k, true /*var_xp*/);
                }
            }
            if (k > 0u) {
                slot_acc_ema[s] = 0.65f * slot_acc_ema[s] + 0.35f * ((float)accepted / (float)k);
                uint32_t checked = std::min(k, accepted + 1u);
                float sum_c = 0.0f;
                for (uint32_t i = 0; i < checked; ++i) sum_c += std::max(confs[r][i], 0.05f);
                slot_acc_num[s]  = 0.85f * slot_acc_num[s]  + (float)accepted;
                slot_conf_den[s] = 0.85f * slot_conf_den[s] + sum_c;
                slot_cal[s] = std::clamp(slot_acc_num[s] / std::max(slot_conf_den[s], 0.5f), 0.50f, 1.40f);
            }
            pending_obs_list[s] = {true, s, p0[r], M_tot, off, accepted + 1u};
            hist_append(s, out_emitted[r], n_emit);

            stats.draft_proposed += k;
            stats.draft_accepted += accepted;
            stats.tokens_emitted += n_emit;
        }
        stats.spec_cycles++;
    }

    void profile_breakdown() {
        auto time_gpu = [&](int iters, auto&& fn) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, &tm);
                sum_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            }
            return sum_ms / iters;
        };

        const auto& l0 = weights.layers[0];
        const auto& l20 = weights.layers[20];
        uint32_t ids_host[64];
        for (int t = 0; t < 8; ++t) for (int k = 0; k < 8; ++k) ids_host[t * 8 + k] = (uint32_t)((k * 13 + (t / 2) * 11) % N_EXPERTS);
        std::memcpy(router_ids.cpu_ptr, ids_host, sizeof(ids_host));

        // Pre-warm GPU DVFS clocks to peak frequency before measuring B=1!
        for (int w = 0; w < 16; ++w) {
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            InkGemmParams gp{1u, VOCAB, H, 1u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
        }

        printf("\n=== SILICON KERNEL PROFILE (M5 Max GPU timestamps, WARMED) ===\n");
        for (uint32_t B : {1u, 2u, 4u, 5u, 6u, 8u}) {
            if (B > 1u) {
                InkBucketParams bp{B * TOP_K, N_EXPERTS, (INTER + 3u) >> 2, (H + 7u) >> 3};
                mm_cmd_begin(ctx); mm_enc_begin(ctx);
                uint64_t pb = mm_push_constants(ctx, &bp, sizeof(bp));
                mm_enc_set_pipeline(ctx, p_buckets);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 5, pb);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double t_in   = time_gpu(5, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, B, 8600u, H); });
            double t_o    = time_gpu(5, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, B, H, 3072u); });
            InkMoeParams mp_gu{B, INTER, H, TOP_K}, mp_dn{B, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi13.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                }
            });
            double t_nv_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi2.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                }
            });
            double t_mx_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l20.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_mid.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l20.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                }
            });
            double t_mx_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l20.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l20.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                }
            });
            double t_unemb = time_gpu(5, [&]{
                InkGemmParams gp{B, VOCAB, H, 1u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
            });
            uint32_t n_act = (B == 1u) ? 8u : ((const uint32_t*)ind_gu.cpu_ptr)[1];
            double proj_tot = 48.0 * (t_in + t_o) + 44.0 * (t_nv_gu + t_nv_dn) + 4.0 * (t_mx_gu + t_mx_dn) + t_unemb;
            printf("[B=%u act=%u] in=%.3f o=%.3f | nv=%.3f+%.3f | mx=%.3f+%.3f | unemb=%.3f | sum=%.2fms\n",
                   B, n_act, t_in, t_o, t_nv_gu, t_nv_dn, t_mx_gu, t_mx_dn, t_unemb, proj_tot);
        }
        if (weights.dspark.loaded) {
            double t_mk = time_gpu(5, [&]{
                uint32_t ng = (VOCAB + 255u) / 256u;
                InkMarkovLogitsParams lp{VOCAB, 0u, ng, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr); mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr); mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, ng, 1, 1, 256, 1, 1);
            });
            double t_mk4 = time_gpu(5, [&]{
                uint32_t ng = (VOCAB + 255u) / 256u;
                InkMarkovLogitsParams lp{VOCAB, 0u, ng, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr); mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr); mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, ng, 1, 1, 256, 1, 1);
            });
            printf("[DSpark B=8] mk_logits_q8=%.3fms (x7=%.2fms) | mk_logits_q4=%.3fms (x7=%.2fms)\n", t_mk, 7.0 * t_mk, t_mk4, 7.0 * t_mk4);
        }

        // Prefill M=4096 Stage Breakdown (GPU timestamps!)
        {
            constexpr uint32_t M = 4096u;
            const auto& l5 = weights.layers[5]; // global
            const auto& l6 = weights.layers[6]; // looped local
            std::vector<uint32_t> pos_h(M), sl_h(M, 0), rids_h(M * TOP_K);
            for (uint32_t i = 0; i < M; ++i) pos_h[i] = i;
            for (uint32_t i = 0; i < M * TOP_K; ++i) rids_h[i] = (i * 17u) % N_EXPERTS;
            std::memcpy(row_pos_buf.cpu_ptr, pos_h.data(), M * 4u);
            std::memcpy(row_slot_buf.cpu_ptr, sl_h.data(), M * 4u);
            std::memcpy(router_ids.cpu_ptr, rids_h.data(), M * TOP_K * 4u);

            InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 0u};
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
            mm_enc_set_pipeline(ctx, p_nax_tiles);
            mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);

            double t_in = time_gpu(3, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H); });
            double t_o  = time_gpu(3, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u); });
            double t_sconv_h = time_gpu(3, [&]{
                InkConvParams cp{M, H, H, 0u, 2u | 8u, 3u * H, 1u, M, {}, {}, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_short_conv_prefill);
                mm_argtable_set_addr(at, 0, o_out.gpu_addr); mm_argtable_set_addr(at, 1, l0.attn_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, attn_conv_st[0].gpu_addr); mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, xp_attn[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, (M + 63u) >> 6, 1, 64, 1, 1);
            });
            double t_sconv_kv = time_gpu(3, [&]{
                InkConvParams cp{M, 1024u, 8600u, 3072u, 0u, 3u * 1024u, 1u, M, {}, {}, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_short_conv_prefill);
                mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr); mm_argtable_set_addr(at, 1, l0.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[0].gpu_addr); mm_argtable_set_addr(at, 3, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr); mm_argtable_set_addr(at, 5, xp_k[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16, (M + 63u) >> 6, 1, 64, 1, 1);
            });
            double t_flash_loc = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 8600u, 5504u, 8576u, SWA_RING, SWA_WIN, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            });
            double t_flash_glob = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 6552u, 3456u, 6528u, BASE_GLOBAL_CTX, 0u, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l5.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[5].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[5].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            });
            double t_ctrl_apply = time_gpu(3, [&]{
                InkLoopParams lp{M, 0u, M, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr); mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 3, l6.ctrl[0].forget_wt.gpu_addr);
                mm_argtable_set_addr(at, 4, l6.ctrl[0].gain_wt.gpu_addr); mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
            });
            InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double t_nv_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            double t_mx_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double t_mx_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            printf("[PREFILL 4096] in=%.2f o=%.2f | sconv_h=%.2f (x96=%.0fms) sconv_kv=%.2f (x96=%.0fms) | flash_loc=%.2f (x40=%.0fms) flash_glob=%.2f (x8=%.0fms) | ctrl_apply=%.2f (x96=%.0fms) | nv=%.2f+%.2f (x44=%.0fms) | mx=%.2f+%.2f (x4=%.0fms)\n",
                   t_in, t_o, t_sconv_h, 96.0 * t_sconv_h, t_sconv_kv, 96.0 * t_sconv_kv,
                   t_flash_loc, 40.0 * t_flash_loc, t_flash_glob, 8.0 * t_flash_glob,
                   t_ctrl_apply, 96.0 * t_ctrl_apply,
                   t_nv_gu, t_nv_dn, 44.0 * (t_nv_gu + t_nv_dn),
                   t_mx_gu, t_mx_dn, 4.0 * (t_mx_gu + t_mx_dn));

            // Full end-to-end verify curve (B=1..32) + Prefill 4096 wall timing!
            printf("\n=== FULL END-TO-END FORWARD_BATCH LATENCY CURVE ===\n");
            uint32_t ft[32], fp_pos[32], fsl[32];
            for (uint32_t i = 0; i < 32; ++i) { ft[i] = 1000u + i * 7u; fp_pos[i] = 64u + i; fsl[i] = 0u; }
            for (uint32_t B : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u}) {
                reset_slot(0); slot_pos[0] = 64u;
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    double ms = forward_batch(ft, fp_pos, fsl, B, 1u, B, 0u, false, 64u, (B > 1u), true, (B > 1u) ? 2u : 1u);
                    if (ms < best) best = ms;
                }
                printf("  B=%2u: %6.2f ms (barriers=%u)\n", B, best, last_fwd_barriers);
            }
            std::vector<uint32_t> pf_toks(4096u, 1234u);
            for (uint32_t i = 0; i < 4096u; ++i) pf_toks[i] = 500u + (i * 31u) % 50000u;
            reset_slot(0);
            auto tp0 = std::chrono::steady_clock::now();
            prefill(0, pf_toks.data(), 4096u, 0.0f, 1.0f, 0, false);
            double pf_no_dsp = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            reset_slot(0);
            auto tp1 = std::chrono::steady_clock::now();
            prefill(0, pf_toks.data(), 4096u, 0.0f, 1.0f, 0, true);
            double pf_with_dsp = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
            printf("  FULL prefill(4096): no_dspark=%.1f ms (%.1f tok/s) | with_dspark(1024)=%.1f ms (%.1f tok/s) | dspark_obs_delta=%.1f ms\n",
                   pf_no_dsp, 4096.0 / (pf_no_dsp * 1e-3),
                   pf_with_dsp, 4096.0 / (pf_with_dsp * 1e-3),
                   pf_with_dsp - pf_no_dsp);

            // Real 48-visit cold-DRAM category breakdown at B=1 and B=8!
            printf("\n=== REAL 48-VISIT COLD-DRAM STAGE BREAKDOWN (B=1 & B=8) ===\n");
            for (uint32_t B : {1u, 4u, 8u}) {
                // Prepare realistic diverse router_ids (32 unique experts for B=8)
                for (uint32_t t = 0; t < B; ++t) for (uint32_t k = 0; k < 8u; ++k)
                    ids_host[t * 8 + k] = (uint32_t)((k * 13u + t * 5u) % N_EXPERTS);
                std::memcpy(router_ids.cpu_ptr, ids_host, B * 8u * 4u);
                if (B > 1u) {
                    InkBucketParams bp{B * TOP_K, N_EXPERTS, (INTER + 3u) >> 2, (H + 7u) >> 3};
                    mm_cmd_begin(ctx); mm_enc_begin(ctx);
                    uint64_t pb = mm_push_constants(ctx, &bp, sizeof(bp));
                    mm_enc_set_pipeline(ctx, p_moe_build_tiles4);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pb);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
                }
                auto time_48 = [&](auto&& per_visit_fn) -> double {
                    return time_gpu(2, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            per_visit_fn(v, VISIT_ORDER[v]);
                            mm_enc_barrier(ctx);
                        }
                    });
                };
                double c_in = time_48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    if (!lw.is_global && !lw.is_looped) encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, B, 8600u, H, false);
                    else {
                        encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, B, 6552u, H, false);
                        encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, B, lw.is_global ? 1056u : 1024u, H, false);
                        encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, B, lw.is_global ? 1056u : 1024u, H, false);
                    }
                });
                double c_o = time_48([&](uint32_t v, uint32_t l) {
                    encode_bf16_linear(attn_out.gpu_addr, weights.layers[l].o_proj.gpu_addr, o_out.gpu_addr, B, H, 3072u, false);
                });
                double c_moe = time_48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    InkMoeParams mp_gu{B, INTER, H, TOP_K}, mp_dn{B, H, INTER, TOP_K};
                    uint64_t pg = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                    uint64_t pd = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                    if (B == 1u) {
                        if (!lw.is_mxfp8) {
                            mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.phi13.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                            mm_argtable_set_addr(at, 6, pg); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.phi2.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                            mm_argtable_set_addr(at, 6, pd); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, moe_mid.gpu_addr); mm_argtable_set_addr(at, 5, pg);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                        }
                    } else {
                        if (!lw.is_mxfp8) {
                            mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                            mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, pg);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                            mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp4);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                            mm_argtable_set_addr(at, 6, pg); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp4);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                            mm_argtable_set_addr(at, 6, pd); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                        }
                    }
                });
                double c_ctrl = time_gpu(2, [&]{
                    for (uint32_t v = 18u; v < 42u; ++v) {
                        const auto& lw = weights.layers[VISIT_ORDER[v]];
                        InkLoopParams lp{B, 0u, B, lw.is_global ? 1u : 0u};
                        uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                        mm_enc_set_pipeline(ctx, p_ctrl_down_qkv_b16);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr); mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr); mm_argtable_set_addr(at, 3, lw.ctrl[0].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[1].down_w.gpu_addr); mm_argtable_set_addr(at, 5, lw.ctrl[2].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 6, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 7, ctrl_state[1].gpu_addr);
                        mm_argtable_set_addr(at, 8, ctrl_state[2].gpu_addr); mm_argtable_set_addr(at, 9, pl);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 64, 3, 1, 128, 1, 1); mm_enc_barrier(ctx);
                        mm_enc_set_pipeline(ctx, p_ctrl_mix_qkv_h);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr); mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                        mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr); mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                        mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr); mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr); mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr); mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr); mm_argtable_set_addr(at, 13, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 14, ctrl_mixed[1].gpu_addr); mm_argtable_set_addr(at, 15, ctrl_mixed[2].gpu_addr);
                        mm_argtable_set_addr(at, 16, pl); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 36, 3u * B, 1, 64, 1, 1); mm_enc_barrier(ctx);
                    }
                });
                double c_un = time_gpu(3, [&]{
                    InkGemmParams gp{B, VOCAB, H, 1u}; uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                    mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at); mm_enc_set_pipeline(ctx, p_unembed_nax);
                    mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
                });
                double c_full = forward_batch(ft, fp_pos, fsl, B, 1u, B, 0u, false, 64u, (B > 1u), true, (B > 1u) ? 2u : 1u);
                uint32_t n_act = (B == 1u) ? 8u : ((const uint32_t*)ind_gu.cpu_ptr)[1];
                printf("  [B=%u act=%2u] in48=%.2f o48=%.2f moe48=%.2f ctrl24=%.2f unemb=%.2f | sum=%.2f vs FULL=%.2f ms (other=%.2f ms)\n",
                       B, n_act, c_in, c_o, c_moe, c_ctrl, c_un, c_in + c_o + c_moe + c_ctrl + c_un, c_full,
                       c_full - (c_in + c_o + c_moe + c_ctrl + c_un));
            }

            // X-ray breakdown of DSpark propose (c1 M=8/k=7 AND c4 M=32/k=4) + non-GEMM "other" at B=1/B=8!
            if (weights.dspark.loaded) {
                printf("\n=== X-RAY: DSPARK PROPOSE & NON-GEMM 'OTHER' BREAKDOWN ===\n");
                for (uint32_t ns : {1u, 4u}) {
                    uint32_t M_dsp = ns * DSP_BLOCK;
                    uint32_t m_tiles = (M_dsp + 15u) >> 4;
                    uint32_t head_rows = (ns == 1u) ? 7u : 16u;
                    const auto& dlw = weights.dspark.layers[0];
                    double t_q4_qkv = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, 5120u, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                            mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_qkv_blk.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_qkv_blk.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_qkv_blk.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_qkv_raw.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (5120u + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_o = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, H, 3072u, 2u}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                            mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_o_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_o_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_o_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, sk_partial.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 2u, m_tiles, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_mlp = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, DSP_INTER, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                            mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_gate_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_gate_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_gate_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_gate.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_up_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_up_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_up_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_up.gpu_addr);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            InkQ4Params qd{M_dsp, H, DSP_INTER, 4u}; uint64_t pd = mm_push_constants(ctx, &qd, sizeof(qd));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                            mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_down_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_down_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_down_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, sk_partial.gpu_addr); mm_argtable_set_addr(at, 5, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 4u, m_tiles, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_head = time_gpu(5, [&]{
                        InkQ4Params qp{head_rows, VOCAB, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                        mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
                        mm_argtable_set_addr(at, 0, dsp_x.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                        mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
                    });
                    uint32_t act_s[4] = {0, 1, 2, 3}, anc_t[4] = {100, 101, 102, 103}, anc_p[4] = {64, 64, 64, 64};
                    uint32_t od[MAX_SLOTS][8] = {}; float oc[MAX_SLOTS][8] = {};
                    double t_full_prop = dspark_propose_batch(act_s, anc_t, anc_p, ns, (ns == 1u ? 7u : 4u), od, oc);
                    (void)dlw;
                    printf("  [DSpark ns=%u M=%2u hr=%2u] 5L_qkv=%.2f 5L_o=%.2f 5L_mlp=%.2f q4_head=%.2f | full_prop=%.2f ms\n",
                           ns, M_dsp, head_rows, t_q4_qkv, t_q4_o, t_q4_mlp, t_q4_head, t_full_prop);
                }
                // Non-GEMM 48-visit breakdown at B=1 and B=8
                for (uint32_t B : {1u, 8u}) {
                    double t_ar = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            InkARParams arp{B, 3u, B, 1u, H, 99u, 1u, 0u}; uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
                            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr); mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.layers[VISIT_ORDER[v]].mlp_query.gpu_addr);
                            mm_argtable_set_addr(at, 3, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 4, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 5, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 6, norm_q.gpu_addr); mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                            mm_argtable_set_addr(at, 8, norm_v.gpu_addr); mm_argtable_set_addr(at, 9, pa);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_conv = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            InkConvParams cp{B, H, H, 0u, 2u, 1u, B, 0u, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
                            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                            mm_enc_set_pipeline(ctx, p_short_conv);
                            mm_argtable_set_addr(at, 0, o_out.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].attn_sconv.gpu_addr);
                            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr); mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
                            mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
                            mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, 1, 1, 64, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_attn = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            const auto& lw = weights.layers[VISIT_ORDER[v]];
                            uint32_t kv_ring = lw.is_global ? MAX_GLOBAL_CTX : SWA_RING;
                            InkAttnParams ap{B, 6552u, 3456u, 6528u, kv_ring, lw.is_global ? 0u : SWA_WIN, 1u, 0u, (uint64_t)HKV * kv_ring * HD, {0,0,0,0}};
                            uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                            mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
                            mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
                            mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                            mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr); mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                            mm_argtable_set_addr(at, 8, attn_out.gpu_addr); mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                            mm_argtable_set_addr(at, 10, part_ml.gpu_addr); mm_argtable_set_addr(at, 11, pa);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B * 8u, 1, 1, 96, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_rtr = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            if (B == 1u) {
                                InkGemmParams gp{1u, N_EXPERTS, H, 2u}; uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].router_w.gpu_addr);
                                mm_argtable_set_addr(at, 2, router_logits.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1); mm_enc_barrier(ctx);
                            } else {
                                InkGemmParams skp{B, N_EXPERTS, H, 8u}; uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].router_w.gpu_addr);
                                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr); mm_argtable_set_addr(at, 3, psk);
                                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, 8u, 1, 128, 1, 1); mm_enc_barrier(ctx);
                            }
                        }
                    });
                    printf("  [OTHER 48v B=%u] ar48=%.2f (x2=%.2f) conv48=%.2f (x4=%.2f) attn48=%.2f rtr48=%.2f\n",
                           B, t_ar, 2.0 * t_ar, t_conv, 4.0 * t_conv, t_attn, t_rtr);
                }
            }
        }
    }

    // Move 37 R10: Deep c64 & 4K/8K/16K Cold-DRAM Profile Breakdown!
    void profile_r10() {
        auto time_gpu = [&](int iters, auto&& fn) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, &tm);
                sum_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            }
            return sum_ms / iters;
        };

        printf("\n=== R10 DEEP PROFILE: c64 (M=64..512) & 4K/8K/16K PREFILL ===\n");
        set_compact_kv_mode(true);
        const uint32_t ns = std::min<uint32_t>(64u, n_slots);
        uint32_t sids[64], atoks[64], apos[64];
        for (uint32_t r = 0; r < ns; ++r) {
            reset_slot(r);
            sids[r] = r; atoks[r] = 1000u + r * 7u; apos[r] = 180u; slot_pos[r] = 180u; dsp_committed[r] = 180u;
        }

        // 1. DFlash2 propose_batch at c16, c32, c64
        uint32_t dr[MAX_SLOTS][8] = {};
        float    cf[MAX_SLOTS][8] = {};
        for (uint32_t na : {16u, 32u, 64u}) {
            if (na > ns) continue;
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                double ms = dflash2_propose_batch(sids, atoks, apos, na, 7u, dr, cf, 1u);
                if (ms < best) best = ms;
            }
            printf("  [DF2 Propose ns=%2u M_blk=%3u] %.2f ms\n", na, na * 8u, best);
        }

        // 2. Full c64 forward_batch latency across M = 64, 128, 192, 256, 320, 384, 512 (with pos=180)
        for (uint32_t M_tot : {64u, 128u, 192u, 256u, 320u, 384u, 512u}) {
            VarSlotLayout vlay{}; vlay.enabled = true;
            uint32_t toks[512], pos[512], sl[512];
            uint32_t cur = 0u;
            for (uint32_t r = 0; r < ns; ++r) {
                uint32_t cnt = M_tot / ns;
                vlay.off[r] = cur; vlay.cnt[r] = cnt; vlay.id[r] = r;
                for (uint32_t j = 0; j < cnt; ++j) {
                    toks[cur] = 500u + (r * 19u + j * 7u) % 30000u;
                    pos[cur] = 180u + j;
                    sl[cur] = r;
                    cur++;
                }
            }
            double best0 = 1e9, best_tk = 1e9;
            for (int r = 0; r < 3; ++r) {
                double ms = forward_batch(toks, pos, sl, M_tot, ns, 0u, 0u, false, 0u, true, true, 2u, nullptr, &vlay, nullptr, 0u, 0u);
                if (ms < best0) best0 = ms;
            }
            for (int r = 0; r < 2; ++r) {
                double ms = forward_batch(toks, pos, sl, M_tot, ns, 0u, 0u, false, 0u, true, true, 2u, nullptr, &vlay, nullptr, 0u, 32u);
                if (ms < best_tk) best_tk = ms;
            }
            printf("  [c64 Fwd M=%3u (B/s=%u)] T=0: %6.2f ms | T>0(gpu_topk=32): %6.2f ms (barriers=%u)\n",
                   M_tot, M_tot / ns, best0, best_tk, last_fwd_barriers);
        }

        // 3. Measure c64 attn_decode_gqa3 (48 visits, M=384, pos=200), unembed (M=384), and CPU rollback_slot_conv (64 slots)!
        {
            const uint32_t M_c = 384u;
            uint32_t pos_c[384], sl_c[384];
            for (uint32_t i = 0; i < M_c; ++i) { sl_c[i] = i / 6u; pos_c[i] = 200u + (i % 6u); }
            std::memcpy(row_pos_buf.cpu_ptr, pos_c, M_c * 4u);
            std::memcpy(row_slot_buf.cpu_ptr, sl_c, M_c * 4u);
            double t_attn48 = time_gpu(3, [&]{
                for (uint32_t v = 0; v < 48u; ++v) {
                    const auto& lw = weights.layers[VISIT_ORDER[v]];
                    uint32_t kv_ring = lw.is_global ? GLOBAL_CTX_COMPACT : SWA_RING_COMPACT;
                    InkAttnParams ap{M_c, 6552u, 3456u, 6528u, kv_ring, lw.is_global ? 0u : SWA_WIN, 1u, 0u, (uint64_t)HKV * kv_ring * HD, {0,0,0,0}};
                    uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                    mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache_c[v].gpu_addr);
                    mm_argtable_set_addr(at, 4, v_cache_c[v].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                    mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr); mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, attn_out.gpu_addr); mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                    mm_argtable_set_addr(at, 10, part_ml.gpu_addr); mm_argtable_set_addr(at, 11, pa);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M_c * 8u, 1, 1, 96, 1, 1); mm_enc_barrier(ctx);
                }
            });
            double t_unemb384 = time_gpu(3, [&]{
                InkGemmParams gp{M_c, VOCAB, H, 1u};
                uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_set_pipeline(ctx, p_unembed_nax_m32);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (M_c + 31u) >> 5, 1, 128, 1, 1);
            });
            auto tr0 = std::chrono::steady_clock::now();
            for (uint32_t r = 0; r < 64u; ++r) { slot_pos[r] = 206u; rollback_slot_conv(r, 2u, 5u, true); }
            double t_rb_cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            printf("  [c64 M=384 pos=200] attn48=%.2f ms | unemb384=%.2f ms | cpu_rollback_64=%.2f ms\n",
                   t_attn48, t_unemb384, t_rb_cpu);
        }

        // 4. ACTUAL 4K & 8K Prefill Stage Breakdown (with REAL nax128_bk128, gather, nax_tiles, flash_loc, flash_glob!)
        set_compact_kv_mode(false);
        for (uint32_t M : {4096u, 8192u}) {
            std::vector<uint32_t> rids_h(M * TOP_K);
            for (uint32_t i = 0; i < M * TOP_K; ++i) rids_h[i] = (i * 17u + (i / 8u) * 3u) % N_EXPERTS;
            std::memcpy(router_ids.cpu_ptr, rids_h.data(), M * TOP_K * 4u);

            InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 128u};
            double t_tiles = time_gpu(3, [&]{
                uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                mm_enc_set_pipeline(ctx, p_nax_tiles);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            });
            double t_gather = time_gpu(3, [&]{
                InkGemmParams gp_g{M * TOP_K, TOP_K, H, 0u};
                uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                mm_enc_set_pipeline(ctx, p_moe_gather);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_down.gpu_addr); mm_argtable_set_addr(at, 3, pg_g);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 511u) >> 9, M * TOP_K, 1, 64, 1, 1);
            });
            const auto& l0 = weights.layers[0];
            const auto& l5 = weights.layers[5];
            const auto& l20 = weights.layers[20];
            InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax128_bk128);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 256, 1, 1);
            });
            double t_nv_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax128_bk128);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 256, 1, 1);
            });
            double t_floc = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 8600u, 5504u, 8576u, SWA_RING, SWA_WIN, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            });
            double t_fglob = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 6552u, 3456u, 6528u, BASE_GLOBAL_CTX, 0u, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l5.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[5].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[5].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            });
            double t_in = time_gpu(3, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H); });
            double t_o  = time_gpu(3, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u); });
            (void)l20;
            printf("  [PF M=%u] tiles=%.2f(x48=%.0fms) gather=%.2f(x48=%.0fms) | nv128=%.2f+%.2f(x48=%.0fms) | floc=%.2f(x40=%.0fms) fglob=%.2f(x8=%.0fms) | in=%.2f(x48=%.0fms) o=%.2f(x48=%.0fms)\n",
                   M, t_tiles, 48*t_tiles, t_gather, 48*t_gather,
                   t_nv_gu, t_nv_dn, 48*(t_nv_gu+t_nv_dn),
                   t_floc, 40*t_floc, t_fglob, 8*t_fglob,
                   t_in, 48*t_in, t_o, 48*t_o);
        }
    }
};

} // namespace ink2
