#ifndef INKLING2_DFLASH2_METAL
#define INKLING2_DFLASH2_METAL

// ============================================================================
// 9. Lossless 5-Layer Block-8 DFlash2 Drafter (incoai / @grantoverton NVFP4)
//    H=2304, 32Q/8KV, HD=128, I=6912, SWA=2048, Ring=2176, ConvG=144, Rank=256, TopK=16
// ============================================================================

static constant constexpr uint DF2_H       = 2304u;
static constant constexpr uint DF2_HQ      = 32u;
static constant constexpr uint DF2_HKV     = 8u;
static constant constexpr uint DF2_HD      = 128u;
static constant constexpr uint DF2_INTER   = 6912u;
static constant constexpr uint DF2_BLOCK   = 8u;
static constant constexpr uint DF2_RING    = 2176u;
static constant constexpr uint DF2_WIN     = 2048u;
static constant constexpr uint DF2_GROUPS  = 144u;
static constant constexpr uint DF2_RANK    = 256u;
static constant constexpr uint DF2_TOPK    = 16u;
static constant constexpr uint DF2_MASK_ID = 200056u;
static constant constexpr float DF2_EPS    = 1e-6f;
static constant constexpr float DF2_THETA  = 10000.0f;
static constant constexpr float DF2_SOFTCAP = 30.0f;

// 60-digit-exact Q0.64 turns-per-position table for DFlash2 RoPE (theta=10000, HD=128)
// Eliminates FP32 angle phase loss at pos = 262K..1M (< 3.8e-7 rad error up to pos = 2^32!)
constant constexpr uint64_t DF2_ROPE_STEP_Q64[64] = {
    0x28be60db9391054aull, 0x234855e55644662full, 0x1e8dae29db02bb88ull, 0x1a754bcdf1528959ull,
    0x16e96ecaebf83f44ull, 0x13d7416a896a28aaull, 0x112e743e936615eeull, 0x0ee0e780ee2a8099ull,
    0x0ce2601005b0277cull, 0x0b28467931a8dd3dull, 0x09a96eb80f7efaf3ull, 0x085de7800fb32dcbull,
    0x073ed00d7f5d2561ull, 0x0646339e03ecc18bull, 0x056ee9ce86c0d77bull, 0x04b47b368f3b0d41ull,
    0x041309af8ec1b3bbull, 0x03873bca223a0a38ull, 0x030e2b042f8045f4ull, 0x02a5546164eea756ull,
    0x024a8b144acc0654ull, 0x01fbecf10dbdd0deull, 0x01b7d86ca8570231ull, 0x017ce3f34b04400full,
    0x0149d66800919d8cull, 0x011da0a5b82a7c86ull, 0x00f757df34bfe5e5ull, 0x00d630c00191eafbull,
    0x00b97b348cbc83bdull, 0x00a09ec3006479c1ull, 0x008b176173e0158cull, 0x007872b8a7ec4e20ull,
    0x00684dc4c179c52cull, 0x005a52c769d29a9full, 0x004e37806b266d65ull, 0x0043bba356e4aa55ull,
    0x003aa782077acd6full, 0x0032cae4e7c62e7dull, 0x002bfc0adda24d05ull, 0x002616cb87806cceull,
    0x0020fbd73341c2f4ull, 0x001c9010926aa60dull, 0x0018bbfcb87996fdull, 0x00156b46668e977full,
    0x00128c520e12d9f9ull, 0x00100fe04cd6d8faull, 0x000de8bcf1fccef4ull, 0x000c0b78dd97a16aull,
    0x000a6e2d468c2d51ull, 0x00090847242ea910ull, 0x0007d259a450a48aull, 0x0006c5f6bbe3aaa2ull,
    0x0005dd8d00bf7af1ull, 0x0005144a172d6b0cull, 0x000466011629d480ull, 0x0003cf145a59a47bull,
    0x00034c6251ecf9e5ull, 0x0002db34db71109bull, 0x00027932df3f5be6ull, 0x00022453d70e425aull,
    0x0001dad5016848ffull, 0x00019b3007af15b3ull, 0x00016412e4ffae4cull, 0x00013458e2f59024ull,
};

inline float df2_rope_angle(uint i, uint pos) {
    uint64_t frac_q64 = (uint64_t)pos * DF2_ROPE_STEP_Q64[i & 63u];
    return (float)(frac_q64 >> 40) * (6.28318530717958647692f / 16777216.0f);
}

struct Df2PackTapsParams {
    uint count;
    uint stride_m;
    uint row_off;
    uint _pad;
};

// Gather [4, stride_m, 2304] BF16 -> [count, 9216] BF16 for DFlash2 fc projection
// Grid: (count, 1, 1), TG: (256, 1, 1)
kernel void df2_pack_taps(
    device const bfloat* taps [[buffer(0)]],
    device bfloat* out        [[buffer(1)]],
    constant Df2PackTapsParams& p [[buffer(2)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    if (row >= p.count) return;
    uint src_r = p.row_off + row;
    device bfloat* dst = out + (uint64_t)row * (4ull * DF2_H);
    for (uint ti = 0u; ti < 4u; ++ti) {
        device const bfloat* src = taps + ((uint64_t)ti * p.stride_m + src_r) * DF2_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            dst[ti * DF2_H + d] = src[d];
        }
    }
}

struct Df2InitBlkParams {
    uint n_active;
    uint mask_id;
    uint _p0, _p1;
};

// Fused Target Embed + Target EmbedNorm + Layer-0 Input RMSNorm -> df2_x & df2_norm!
// Grid: (n_active * 8, 1, 1), TG: (256, 1, 1)
kernel void df2_init_blk_embed_norm(
    device const uint* anchor_toks [[buffer(0)]], // [n_active]
    device const bfloat* embed     [[buffer(1)]], // [V, 2304]
    device const bfloat* emb_norm  [[buffer(2)]], // [2304]
    device const bfloat* l0_norm   [[buffer(3)]], // [2304]
    device bfloat* x_out           [[buffer(4)]], // [n_active * 8, 2304]
    device bfloat* norm_out        [[buffer(5)]], // [n_active * 8, 2304]
    constant Df2InitBlkParams& p   [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_active * DF2_BLOCK) return;
    uint s = row >> 3;
    uint j = row & 7u;
    uint tok = (j == 0u) ? anchor_toks[s] : p.mask_id;
    device const bfloat* src = embed + (uint64_t)tok * DF2_H;

    float reg[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        float v = (float)src[tid + k * 256u];
        reg[k] = v;
        ss = fma(v, v, ss);
    }
    threadgroup float red[8];
    float sr = simd_sum(ss);
    if (lane == 0u) red[sg] = sr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    float inv_e = metal::precise::rsqrt(tot / (float)DF2_H + DF2_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* xd = x_out + (uint64_t)row * DF2_H;
    float ss2 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float xv = (float)(bfloat)((float)emb_norm[d] * (reg[k] * inv_e));
        xd[d] = (bfloat)xv;
        reg[k] = xv;
        ss2 = fma(xv, xv, ss2);
    }
    float sr2 = simd_sum(ss2);
    if (lane == 0u) red[sg] = sr2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot2 += red[i];
    float inv_n = metal::precise::rsqrt(tot2 / (float)DF2_H + DF2_EPS);

    device bfloat* nd = norm_out + (uint64_t)row * DF2_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        nd[d] = (bfloat)((float)l0_norm[d] * (float)(bfloat)(reg[k] * inv_n));
    }
}

struct Df2QkvParams {
    uint rows;
    uint base_pos;
    uint ring;
    uint mode; // 0: ctx kv_raw[rows, 2048] -> ctx_k/v[8, ring, 128]; 1: blk qkv_raw[rows, 6144] -> q/kb/vb
    uint slot_base_pos[64];
};

// Qwen3 per-head RMSNorm + rotate-half RoPE (theta=10000.0) for DFlash2 context KV & block QKV!
// mode=0: Grid=(rows * 8, 1, 1), TG=(128, 1, 1)
// mode=1: Grid=(rows * 48, 1, 1), TG=(128, 1, 1)
kernel void df2_qkv_rope(
    device const bfloat* raw    [[buffer(0)]],
    device const bfloat* q_norm [[buffer(1)]],
    device const bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out        [[buffer(3)]], // [rows, 32, 128] (mode=1)
    device bfloat* k_out        [[buffer(4)]], // [8, ring, 128] (mode=0) or [rows, 8, 128] (mode=1)
    device bfloat* v_out        [[buffer(5)]], // [8, ring, 128] (mode=0) or [rows, 8, 128] (mode=1)
    constant Df2QkvParams& p    [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float red[4];
    threadgroup float nrm[128];

    if (p.mode == 0u) {
        uint row = tgid / 8u;
        uint kh  = tgid % 8u;
        if (row >= p.rows) return;
        uint pos = p.base_pos + row;
        uint slot_p = pos % p.ring;
        device const bfloat* ks = raw + (uint64_t)row * 2048ull + kh * 128u;
        device const bfloat* vs = ks + 1024u;

        float kv = (float)ks[tid];
        float s = simd_sum(kv * kv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + DF2_EPS);
        nrm[tid] = (float)(bfloat)((float)k_norm[tid] * (float)(bfloat)(kv * inv));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint i = tid & 63u;
        float angle = df2_rope_angle(i, pos);
        float cs = (float)(bfloat)metal::precise::cos(angle);
        float sn = (float)(bfloat)metal::precise::sin(angle);
        float rot = (tid < 64u) ? -nrm[tid + 64u] : nrm[tid - 64u];
        uint64_t dst = ((uint64_t)kh * p.ring + slot_p) * 128ull + tid;
        k_out[dst] = (bfloat)((float)(bfloat)(nrm[tid] * cs) + (float)(bfloat)(rot * sn));
        v_out[dst] = vs[tid];
    } else {
        uint row  = tgid / 48u;
        uint work = tgid % 48u;
        if (row >= p.rows) return;
        uint sl = row >> 3;
        uint pos = p.slot_base_pos[sl] + (row & 7u);
        device const bfloat* base = raw + (uint64_t)row * 6144ull;

        if (work >= 40u) {
            uint kh = work - 40u;
            v_out[((uint64_t)row * 8ull + kh) * 128ull + tid] = base[5120u + kh * 128u + tid];
            return;
        }
        bool is_q = (work < 32u);
        uint h = is_q ? work : (work - 32u);
        device const bfloat* src = base + (is_q ? (h * 128u) : (4096u + h * 128u));
        device const bfloat* nw  = is_q ? q_norm : k_norm;
        float v = (float)src[tid];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + DF2_EPS);
        nrm[tid] = (float)(bfloat)((float)nw[tid] * (float)(bfloat)(v * inv));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint i = tid & 63u;
        float angle = df2_rope_angle(i, pos);
        float cs = (float)(bfloat)metal::precise::cos(angle);
        float sn = (float)(bfloat)metal::precise::sin(angle);
        float rot = (tid < 64u) ? -nrm[tid + 64u] : nrm[tid - 64u];
        bfloat out_v = (bfloat)((float)(bfloat)(nrm[tid] * cs) + (float)(bfloat)(rot * sn));
        if (is_q) q_out[((uint64_t)row * 32ull + h) * 128ull + tid] = out_v;
        else      k_out[((uint64_t)row * 8ull  + h) * 128ull + tid] = out_v;
    }
}

struct Df2AttnParams {
    uint n_active;
    uint ring;
    uint window;
    uint _pad;
    uint slot_committed[64];
    uint slot_anchor[64];
    uint slot_phys[64];
};

// Block-Shared 8x-Less-KV SWA-2048 Bidirectional-Block Attention for DFlash2!
// Grid: (n_active * 32, 1, 1), TG: (256, 1, 1) -> 8 SGs (1 SG per block row j=0..7) share ONE KV pass!
kernel void df2_attn(
    device const bfloat* Q      [[buffer(0)]], // [n_active*8, 32, 128]
    device const bfloat* Kb     [[buffer(1)]], // [n_active*8, 8, 128]
    device const bfloat* Vb     [[buffer(2)]], // [n_active*8, 8, 128]
    device const bfloat* K_ctx  [[buffer(3)]], // [MAX_SLOTS, 8, ring, 128]
    device const bfloat* V_ctx  [[buffer(4)]], // [MAX_SLOTS, 8, ring, 128]
    device bfloat* out          [[buffer(5)]], // [n_active*8, 32, 128]
    constant Df2AttnParams& p   [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint s = tgid / DF2_HQ;
    uint h = tgid % DF2_HQ;
    if (s >= p.n_active) return;
    uint kh = h >> 2; // GQA = 4
    uint j = sg;      // block row 0..7
    uint row = s * DF2_BLOCK + j;

    uint committed = p.slot_committed[s];
    uint anchor    = p.slot_anchor[s];
    uint phys_slot = p.slot_phys[s];

    // Global lower bound across all 8 block rows; per-row exact SWA lower bound checked inside!
    uint lo_all = (anchor + 1u > p.window) ? (anchor + 1u - p.window) : 0u;
    uint row_lo = (anchor + j + 1u > p.window) ? (anchor + j + 1u - p.window) : 0u;
    uint ctx_end = min(committed, anchor);

    const float scale = (1.0f / sqrt(128.0f)) * INK_LOG2E;
    float4 qv = float4(*(device const bfloat4*)(Q + ((uint64_t)row * DF2_HQ + h) * 128ull + lane * 4u)) * scale;

    uint64_t slot_off = (uint64_t)phys_slot * DF2_HKV * p.ring * 128ull;
    device const bfloat* kc = K_ctx + slot_off + (uint64_t)kh * p.ring * 128ull;
    device const bfloat* vc = V_ctx + slot_off + (uint64_t)kh * p.ring * 128ull;

    threadgroup bfloat4 smK[8][32];
    threadgroup bfloat4 smV[8][32];

    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint kp0 = lo_all; kp0 < ctx_end; kp0 += 8u) {
        uint cnt = min(8u, ctx_end - kp0);
        if (j < cnt) {
            uint ridx = (kp0 + j) % p.ring;
            smK[j][lane] = *(device const bfloat4*)(kc + (uint64_t)ridx * 128ull + lane * 4u);
            smV[j][lane] = *(device const bfloat4*)(vc + (uint64_t)ridx * 128ull + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cnt; ++i) {
            uint kp = kp0 + i;
            if (kp < row_lo) continue;
            float sc = simd_sum(dot(qv, float4(smK[i][lane])));
            float nm = max(m, sc);
            float a = fast::exp2(m - nm);
            float b = fast::exp2(sc - nm);
            l = l * a + b;
            acc = acc * a + b * float4(smV[i][lane]);
            m = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bidirectional attention over all 8 block tokens (loaded once by all 8 SGs!)
    smK[j][lane] = *(device const bfloat4*)(Kb + ((uint64_t)(s * DF2_BLOCK + j) * DF2_HKV + kh) * 128ull + lane * 4u);
    smV[j][lane] = *(device const bfloat4*)(Vb + ((uint64_t)(s * DF2_BLOCK + j) * DF2_HKV + kh) * 128ull + lane * 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < DF2_BLOCK; ++i) {
        float sc = simd_sum(dot(qv, float4(smK[i][lane])));
        float nm = max(m, sc);
        float a = fast::exp2(m - nm);
        float b = fast::exp2(sc - nm);
        l = l * a + b;
        acc = acc * a + b * float4(smV[i][lane]);
        m = nm;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *(device bfloat4*)(out + ((uint64_t)row * DF2_HQ + h) * 128ull + lane * 4u) = bfloat4(acc * inv_l);
}

struct Df2ConvParams {
    uint rows;
    uint side; // 0: pre-proj, 1: post-proj
    uint sk;   // used by df2_conv_res_norm_sk
    uint _pad;
};

// Grouped 2-tap block convolution (side=0): Y = bf16(bf16(c0*X[r]) + bf16(c1*X[r-1]))
// Grid: (ceil(2304/64)=36, rows, 1), TG: (64, 1, 1)
kernel void df2_conv_side0(
    device const bfloat* X    [[buffer(0)]], // [rows, 2304]
    device const bfloat* D    [[buffer(1)]], // [rows, 576] (4 * 144)
    device const bfloat* base [[buffer(2)]], // [2, 2, 2304]
    device bfloat* Y          [[buffer(3)]], // [rows, 2304]
    constant Df2ConvParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 64u + tid;
    uint r  = tgid.y;
    if (ch >= DF2_H || r >= p.rows) return;
    uint g = ch >> 4; // group_size = 16 -> 144 groups!
    device const bfloat* d = D + (uint64_t)r * (4ull * DF2_GROUPS) + p.side * (2u * DF2_GROUPS);
    float c0 = (float)(bfloat)((float)base[(p.side * 2u) * DF2_H + ch] + (float)d[g]);
    float c1 = (float)(bfloat)((float)base[(p.side * 2u + 1u) * DF2_H + ch] + (float)d[DF2_GROUPS + g]);
    float y = (float)(bfloat)(c0 * (float)X[(uint64_t)r * DF2_H + ch]);
    if ((r & 7u) >= 1u) {
        y = (float)(bfloat)(y + (float)(bfloat)(c1 * (float)X[(uint64_t)(r - 1u) * DF2_H + ch]));
    }
    Y[(uint64_t)r * DF2_H + ch] = (bfloat)y;
}

// TRIPLE-FUSED: Split-K Reduce + Grouped 2-Tap Block Conv (side=1) + Residual Add + RMSNorm!
// Eliminates 30 barriers + 30 dispatches per DFlash2 propose pass!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void df2_conv_res_norm_sk(
    device const float* sk_part [[buffer(0)]], // [SK, rows, 2304]
    device const bfloat* D      [[buffer(1)]], // [rows, 576]
    device const bfloat* base   [[buffer(2)]], // [2, 2, 2304]
    device bfloat* resid        [[buffer(3)]], // [rows, 2304] (in/out!)
    device const bfloat* norm_w [[buffer(4)]], // [2304]
    device bfloat* norm_out     [[buffer(5)]], // [rows, 2304]
    constant Df2ConvParams& p   [[buffer(6)]],
    uint r                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    const bool has_prev = ((r & 7u) >= 1u);
    const uint64_t stride = (uint64_t)p.rows * DF2_H;
    device const bfloat* drow = D + (uint64_t)r * (4ull * DF2_GROUPS) + 2u * DF2_GROUPS;
    device bfloat* xr = resid + (uint64_t)r * DF2_H;

    float reg[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint ch = tid + k * 256u;
        uint g = ch >> 4;
        float s_cur = 0.0f;
        for (uint s = 0u; s < p.sk; ++s) s_cur += sk_part[s * stride + (uint64_t)r * DF2_H + ch];
        float x0 = (float)(bfloat)s_cur;
        float c0 = (float)(bfloat)((float)base[2u * DF2_H + ch] + (float)drow[g]);
        float y = (float)(bfloat)(c0 * x0);
        if (has_prev) {
            float s_prv = 0.0f;
            for (uint s = 0u; s < p.sk; ++s) s_prv += sk_part[s * stride + (uint64_t)(r - 1u) * DF2_H + ch];
            float x1 = (float)(bfloat)s_prv;
            float c1 = (float)(bfloat)((float)base[3u * DF2_H + ch] + (float)drow[DF2_GROUPS + g]);
            y = (float)(bfloat)(y + (float)(bfloat)(c1 * x1));
        }
        float rv = (float)(bfloat)((float)xr[ch] + y);
        xr[ch] = (bfloat)rv;
        reg[k] = rv;
        ss = fma(rv, rv, ss);
    }

    threadgroup float red[8];
    float sr = simd_sum(ss);
    if (lane == 0u) red[sg] = sr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    float inv = metal::precise::rsqrt(tot / (float)DF2_H + DF2_EPS);

    device bfloat* nd = norm_out + (uint64_t)r * DF2_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint ch = tid + k * 256u;
        nd[ch] = (bfloat)((float)norm_w[ch] * (float)(bfloat)(reg[k] * inv));
    }
}

// Qwen3 SiLU*Up on stacked gate|up [rows, 13824] -> [rows, 6912]
// Grid: (ceil(rows*6912/256), 1, 1), TG: (256, 1, 1)
kernel void df2_silu_mul_stacked(
    device const bfloat* gu [[buffer(0)]],
    device bfloat* act      [[buffer(1)]],
    constant InkElemParams& p [[buffer(2)]], // count = rows * 6912, H = 6912
    uint tid                [[thread_position_in_grid]]
) {
    if (tid >= p.count) return;
    uint r = tid / p.H;
    uint c = tid % p.H;
    uint64_t at = (uint64_t)r * (2ull * p.H) + c;
    float g = (float)gu[at];
    float e = metal::precise::exp(-fabs(g));
    float y = 1.0f / (1.0f + e);
    float s = (g < 0.0f) ? (e * y) : y;
    act[tid] = (bfloat)((float)(bfloat)(g * s) * (float)gu[at + p.H]);
}

struct Df2TopkParams {
    uint rows;
    uint V;          // 32768 (shortlist) or 200058 (full)
    uint n_chunks;   // ceil(V / 1024)
    uint use_map;    // 1 if vocab_map maps idx -> real token id
};

// Fast 2-Stage Exact Top-16 over F32 logits [rows, V] (32K shortlist = 32 chunks -> ~0.02 ms!)
// Stage 1: Grid=(n_chunks, rows, 1), TG=(256, 1, 1) -> each chunk scans 1024 entries (4/thread), picks exact top-16!
kernel void df2_topk16_stage1(
    device const float* logits   [[buffer(0)]],
    device const uint* vocab_map [[buffer(1)]],
    device float* part_val       [[buffer(2)]], // [rows, n_chunks, 16]
    device uint* part_id         [[buffer(3)]], // [rows, n_chunks, 16]
    constant Df2TopkParams& p    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x, row = tgid.y;
    if (ch >= p.n_chunks || row >= p.rows) return;
    uint base = ch * 1024u;
    device const float* lrow = logits + (uint64_t)row * p.V;

    float lv[4];
    uint li[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint idx = base + tid + j * 256u;
        if (idx < p.V) {
            float v = lrow[idx];
            lv[j] = isfinite(v) ? v : -INFINITY;
            li[j] = p.use_map ? vocab_map[idx] : idx;
        } else {
            lv[j] = -INFINITY;
            li[j] = 0xFFFFFFFFu;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  win_t;

    uint64_t out_off = ((uint64_t)row * p.n_chunks + ch) * DF2_TOPK;
    for (uint k = 0u; k < DF2_TOPK; ++k) {
        float best = lv[0]; uint bi = li[0]; uint bj = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            if (lv[j] > best || (lv[j] == best && li[j] < bi)) { best = lv[j]; bi = li[j]; bj = j; }
        }
        float top = simd_max(best);
        uint cand_id = (best == top) ? bi : 0xFFFFFFFFu;
        uint win_id = simd_min(cand_id);
        if (lane == 0u) { sg_v[sg] = top; sg_i[sg] = win_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gbest = sg_v[0]; uint gid = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gbest || (sg_v[s] == gbest && sg_i[s] < gid)) { gbest = sg_v[s]; gid = sg_i[s]; }
            }
            part_val[out_off + k] = gbest;
            part_id[out_off + k]  = gid;
            win_t = gid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wt = win_t;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (li[j] == wt) { lv[j] = -INFINITY; li[j] = 0xFFFFFFFFu; }
        }
    }
}

// Stage 2: Grid=(rows, 1, 1), TG=(256, 1, 1) -> merges n_chunks * 16 candidates into final exact top-16!
kernel void df2_topk16_stage2(
    device const float* part_val [[buffer(0)]],
    device const uint* part_id   [[buffer(1)]],
    device float* out_val        [[buffer(2)]], // [rows, 16]
    device uint* out_id          [[buffer(3)]], // [rows, 16]
    constant Df2TopkParams& p    [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint total = p.n_chunks * DF2_TOPK; // 512 for 32K, 3136 for 200K
    device const float* pv = part_val + (uint64_t)row * total;
    device const uint*  pi = part_id  + (uint64_t)row * total;

    // Supports up to 16 candidates per thread (4096 total -> covers full 200K vocab too!)
    float lv[16];
    uint li[16];
    uint nloc = 0u;
    for (uint idx = tid; idx < total && nloc < 16u; idx += 256u) {
        lv[nloc] = pv[idx];
        li[nloc] = pi[idx];
        nloc++;
    }

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  win_t;

    uint64_t out_off = (uint64_t)row * DF2_TOPK;
    for (uint k = 0u; k < DF2_TOPK; ++k) {
        float best = -INFINITY; uint bi = 0xFFFFFFFFu;
        for (uint j = 0u; j < nloc; ++j) {
            if (lv[j] > best || (lv[j] == best && li[j] < bi)) { best = lv[j]; bi = li[j]; }
        }
        float top = simd_max(best);
        uint cand_id = (best == top) ? bi : 0xFFFFFFFFu;
        uint win_id = simd_min(cand_id);
        if (lane == 0u) { sg_v[sg] = top; sg_i[sg] = win_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gbest = sg_v[0]; uint gid = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gbest || (sg_v[s] == gbest && sg_i[s] < gid)) { gbest = sg_v[s]; gid = sg_i[s]; }
            }
            out_val[out_off + k] = gbest;
            out_id[out_off + k]  = gid;
            win_t = gid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wt = win_t;
        for (uint j = 0u; j < nloc; ++j) {
            if (li[j] == wt) { lv[j] = -INFINITY; li[j] = 0xFFFFFFFFu; }
        }
    }
}

inline float df2_nvfp4_cb(device const uchar* codes, device const uchar* scales, uint row, uint col, float global_sc) {
    uchar byte = codes[(uint64_t)row * (DF2_RANK >> 1) + (col >> 1)];
    half2 pair = FP4_PAIR_H[byte];
    float val = (col & 1u) ? (float)pair.y : (float)pair.x;
    float sc = (float)fp8_e4m3_to_half(scales[(uint64_t)row * (DF2_RANK >> 4) + (col >> 4)]);
    return (val * sc) * global_sc;
}

struct Df2EdgesParams {
    uint n_active;
    uint n_drafts; // <= 7
    uint vocab;
    float softcap;
    float pred_global;
    float succ_global;
    uint _p0, _p1;
};

// Full 16x16 Bilinear Selector Edge Probabilities reading native NVFP4 pred/succ codebooks!
// Grid: (16, n_drafts, n_active), TG: (32, 1, 1) -> <0.03 ms for ALL 7 slots x 16 parents x 16 cands!
kernel void df2_edges_nvfp4(
    device const uint* anchor_toks [[buffer(0)]], // [n_active]
    device const float* UV         [[buffer(1)]], // [n_active * n_drafts, 16]
    device const uint* UI          [[buffer(2)]], // [n_active * n_drafts, 16]
    device const bfloat* H         [[buffer(3)]], // [n_active * n_drafts, 256]
    device const uchar* pred_w     [[buffer(4)]], // [201024, 128] U8
    device const uchar* pred_s     [[buffer(5)]], // [201024, 16] F8_E4M3
    device const uchar* succ_w     [[buffer(6)]], // [201024, 128] U8
    device const uchar* succ_s     [[buffer(7)]], // [201024, 16] F8_E4M3
    device float* out_probs        [[buffer(8)]], // [n_active, 7, 16, 16]
    constant Df2EdgesParams& p     [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint p_idx = tgid.x;
    uint e     = tgid.y;
    uint s     = tgid.z;
    if (s >= p.n_active || e >= p.n_drafts || p_idx >= DF2_TOPK) return;

    uint row_base = s * p.n_drafts;
    uint prev = (e == 0u) ? ((p_idx == 0u) ? min(anchor_toks[s], p.vocab - 1u) : p.vocab)
                          : UI[(uint64_t)(row_base + e - 1u) * DF2_TOPK + p_idx];
    device float* dst = out_probs + ((((uint64_t)s * 7ull + e) * DF2_TOPK + p_idx) * DF2_TOPK);
    if (prev >= p.vocab) {
        if (lane < DF2_TOPK) dst[lane] = 0.0f;
        return;
    }

    device const float* uv = UV + (uint64_t)(row_base + e) * DF2_TOPK;
    device const uint*  ui = UI + (uint64_t)(row_base + e) * DF2_TOPK;
    device const bfloat* hh = H + (uint64_t)(row_base + e) * DF2_RANK;

    float ah[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint d = lane + j * 32u;
        float av = df2_nvfp4_cb(pred_w, pred_s, prev, d, p.pred_global);
        ah[j] = (float)(bfloat)(av * (float)hh[d]);
    }

    float my_score = -INFINITY;
    for (uint c = 0u; c < DF2_TOPK; ++c) {
        uint cand = ui[c];
        uint cl = min(cand, p.vocab - 1u);
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint d = lane + j * 32u;
            acc = fma(ah[j], df2_nvfp4_cb(succ_w, succ_s, cl, d, p.succ_global), acc);
        }
        float dot_s = simd_sum(acc);
        if (lane == c && cand < p.vocab) {
            float raw = uv[c] + dot_s;
            my_score = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
        }
    }
    float peak = simd_max(my_score);
    float ex = (lane < DF2_TOPK && isfinite(my_score)) ? metal::precise::exp(my_score - peak) : 0.0f;
    float mass = simd_sum(ex);
    if (lane < DF2_TOPK) dst[lane] = (mass > 0.0f) ? (ex / mass) : 0.0f;
}


// Move 37 R7: Batched Single-Pass Multi-Slot DFlash2 Observe (7x-14x faster c4/c8/c16 observe!)
// Grid: (count, 1, 1), TG: (256, 1, 1)
kernel void df2_pack_taps_batch(
    device const bfloat* taps     [[buffer(0)]],
    device const uint* src_rows   [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant Df2PackTapsParams& p [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (row >= p.count) return;
    uint src_r = src_rows[row];
    device bfloat* dst = out + (uint64_t)row * (4ull * DF2_H);
    for (uint ti = 0u; ti < 4u; ++ti) {
        device const bfloat* src = taps + ((uint64_t)ti * p.stride_m + src_r) * DF2_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            dst[ti * DF2_H + d] = src[d];
        }
    }
}

// Grid: (rows * 8, 1, 1), TG: (128, 1, 1)
kernel void df2_qkv_rope_obs_batch(
    device const bfloat* raw      [[buffer(0)]],
    device const bfloat* k_norm   [[buffer(1)]],
    device const uint* row_pos    [[buffer(2)]],
    device const uint* row_slot   [[buffer(3)]],
    device bfloat* k_ctx          [[buffer(4)]], // [MAX_SLOTS, 8, ring, 128]
    device bfloat* v_ctx          [[buffer(5)]], // [MAX_SLOTS, 8, ring, 128]
    constant Df2QkvParams& p      [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid >> 3;
    uint kh  = tgid & 7u;
    if (row >= p.rows) return;
    uint pos = row_pos[row];
    uint ps  = row_slot[row];
    uint slot_p = pos % p.ring;
    device const bfloat* ks = raw + (uint64_t)row * 2048ull + kh * 128u;
    device const bfloat* vs = ks + 1024u;

    threadgroup float red[4];
    threadgroup float nrm[128];
    float kv = (float)ks[tid];
    float s = simd_sum(kv * kv);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + DF2_EPS);
    nrm[tid] = (float)(bfloat)((float)k_norm[tid] * (float)(bfloat)(kv * inv));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = tid & 63u;
    float angle = df2_rope_angle(i, pos);
    float cs = (float)(bfloat)metal::precise::cos(angle);
    float sn = (float)(bfloat)metal::precise::sin(angle);
    float rot = (tid < 64u) ? -nrm[tid + 64u] : nrm[tid - 64u];
    uint64_t dst = (((uint64_t)ps * DF2_HKV + kh) * p.ring + slot_p) * 128ull + tid;
    k_ctx[dst] = (bfloat)((float)(bfloat)(nrm[tid] * cs) + (float)(bfloat)(rot * sn));
    v_ctx[dst] = vs[tid];
}

#endif
