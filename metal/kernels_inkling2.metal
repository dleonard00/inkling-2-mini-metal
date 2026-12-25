#include "common.metal"
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// Inkling-2-Mini-MTPLX-Optimized-Quality (Looped 24L -> 48 visits) Metal 4.1 + NAX Kernels
//   H = 2304, 24 phys -> 48 visits (40 local SWA-1024 + 8 global l%6==5), 24Q / 8KV (GQA=3), HD = 128
//   d_rel = 16, rel_extent = 1024, sconv K = 4, AttnRes block = 6, Loop core L6..17 x 3 passes
//   128 routed experts, top-8, I = 1152 (L0..19 NVFP4, L20..23 MXFP8)
//   Unpadded vocab = 200058 (padded 201024), logit softcap = 30.0
//   Bundled 3-layer Block-8 DSpark drafter (mtp.safetensors, markov_rank = 256, 4 taps)
// ============================================================================

constant constexpr uint INK_H = 2304u;
constant constexpr uint INK_HQ = 24u;
constant constexpr uint INK_RELEXT = 1024u;
constant constexpr float INK_EPS = 1e-6f;
constant constexpr float INK_AR_SCALE = 0.020833333333333332f; // 1 / sqrt(2304) = 1 / 48
constant constexpr float INK_QK_CLIP = 22.627416997969522f;
constant constexpr float INK_REL_CLIP = 8.0f;
constant constexpr float INK_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr float INK_LOG2E = 1.4426950408889634f;
constant constexpr float INK_SCONV_SCALE = 0.4472135954999579f; // 1 / sqrt(5)
constant constexpr float INK_DCONV_SCALE = 0.3333333333333333f; // 1 / 3

// ============================================================================
// 1. Embedding + RMSNorm + Unit-RMS + Fused AttnRes
// ============================================================================

struct InkEmbedParams {
    uint rows;
    uint H;
};

// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_embed_norm(
    device const uint* ids        [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device const bfloat* weight   [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant InkEmbedParams& p    [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint tid_safe = min(ids[row], 201023u);
    device const bfloat* x = table + (uint64_t)tid_safe * p.H;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float v = (float)x[d];
        ss += v * v;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)p.H + INK_EPS);
    device bfloat* dst = out + (uint64_t)row * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        dst[d] = (bfloat)((float)x[d] * inv * (float)weight[d]);
    }
}

struct InkScatterMmParams {
    uint count;
    uint H;
};

// Overwrite h_buf[dst_rows[i]] with pre-encoded BF16 multimodal embeddings AFTER ink_embed_norm!
// Grid: (count, 1, 1), TG: (256, 1, 1)
kernel void ink_scatter_mm_embeds(
    device const bfloat* mm_embeds [[buffer(0)]], // [count, H]
    device const uint* dst_rows    [[buffer(1)]], // [count] chunk-local row indices
    device bfloat* h_buf           [[buffer(2)]], // [M, H]
    constant InkScatterMmParams& p [[buffer(3)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (row >= p.count) return;
    uint dst_r = dst_rows[row];
    device const bfloat* src = mm_embeds + (uint64_t)row * p.H;
    device bfloat* dst = h_buf + (uint64_t)dst_r * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        dst[d] = src[d];
    }
}

struct InkNormParams {
    uint rows;
    uint H;
    uint in_is_f32;
    uint out_is_f32;
};

// Unit RMS (weight == nullptr) or weighted RMSNorm
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_rms_norm(
    device const uchar* x_raw     [[buffer(0)]],
    device const bfloat* weight   [[buffer(1)]], // may be unused when has_weight==0
    device uchar* out_raw         [[buffer(2)]],
    constant InkNormParams& p     [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float ss = 0.0f;
    if (p.in_is_f32) {
        device const float* x = (device const float*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) { float v = x[d]; ss += v * v; }
    } else {
        device const bfloat* x = (device const bfloat*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) { float v = (float)x[d]; ss += v * v; }
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)p.H + INK_EPS);

    bool use_w = (p.out_is_f32 & 2u) != 0u;
    bool o_f32 = (p.out_is_f32 & 1u) != 0u;
    if (p.in_is_f32) {
        device const float* x = (device const float*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) {
            float v = x[d] * inv * (use_w ? (float)weight[d] : 1.0f);
            if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.H + d] = v;
            else       ((device bfloat*)out_raw)[(uint64_t)row * p.H + d] = (bfloat)v;
        }
    } else {
        device const bfloat* x = (device const bfloat*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) {
            float v = (float)x[d] * inv * (use_w ? (float)weight[d] : 1.0f);
            if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.H + d] = v;
            else       ((device bfloat*)out_raw)[(uint64_t)row * p.H + d] = (bfloat)v;
        }
    }
}

struct InkARParams {
    uint rows;
    uint n_blocks;   // completed blocks in `blocks` buffer [n_blocks, rows_stride, H]
    uint rows_stride;
    uint n_queries;  // 0 (L0), 1, or 3
    uint H;
    uint save_hn_slot; // if < 16, also store unit_rms(partial) into blocks[save_hn_slot]
    uint partial_is_f32;
    uint flags;        // bit0: output raw F32 AttnRes mix without RMSNorm (for Looped-Core Controllers!)
};

// Fused: unit_rms(partial) -> optional save to blocks[slot] -> AttnRes mix over [blocks[0..n_blocks-1], partial_n]
//        -> fused RMSNorm with norm_w[q] -> BF16 out[q, row, H] (or raw F32 when flags&1)!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_attn_res_mix_norm(
    device float* blocks          [[buffer(0)]], // [max_blocks, rows_stride, H] F32 unit-RMS
    device const uchar* partial   [[buffer(1)]], // [rows, H] BF16 or F32
    device const float* queries   [[buffer(2)]], // [n_queries, H] F32
    device const bfloat* norm_w0  [[buffer(3)]], // [H]
    device const bfloat* norm_w1  [[buffer(4)]], // [H] (used if n_queries==3)
    device const bfloat* norm_w2  [[buffer(5)]], // [H] (used if n_queries==3)
    device uchar* out0            [[buffer(6)]], // [rows, H] BF16 or F32
    device uchar* out1            [[buffer(7)]], // [rows, H] BF16 or F32
    device uchar* out2            [[buffer(8)]], // [rows, H] BF16 or F32
    constant InkARParams& p       [[buffer(9)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    // H = 2304 = 9 * 256 -> keep partial_n in 9 registers per thread!
    float p_reg[9];
    float ss = 0.0f;
    if (p.partial_is_f32) {
        device const float* src = (device const float*)partial + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            float v = src[tid + k * 256u];
            p_reg[k] = v;
            ss += v * v;
        }
    } else {
        device const bfloat* src = (device const bfloat*)partial + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            float v = (float)src[tid + k * 256u];
            p_reg[k] = v;
            ss += v * v;
        }
    }
    threadgroup float red[8];
    {
        float s = simd_sum(ss);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) p_reg[k] *= inv_p;

    if (p.save_hn_slot < 16u) {
        device float* dst_blk = blocks + ((uint64_t)p.save_hn_slot * p.rows_stride + row) * INK_H;
        for (uint k = 0u; k < 9u; ++k) dst_blk[tid + k * 256u] = p_reg[k];
    }

    if (p.n_queries == 0u) {
        device bfloat* o0 = (device bfloat*)out0 + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            o0[d] = (bfloat)(p_reg[k] * (float)norm_w0[d]);
        }
        return;
    }

    const uint NS = p.n_blocks + 1u; // <= 5
    threadgroup float dots[9 * 3];
    threadgroup float w_sm[9 * 3];

    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks)
            ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H)
            : nullptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            float sv = (s < p.n_blocks) ? blk[d] : p_reg[k];
            d0 += sv * queries[d];
            if (p.n_queries > 1u) {
                d1 += sv * queries[INK_H + d];
                d2 += sv * queries[2u * INK_H + d];
            }
        }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
            dots[s * 3u + 0u] = sum * INK_AR_SCALE;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.n_queries > 1u) {
            float r1 = simd_sum(d1);
            if (lane == 0u) red[sg] = r1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
                dots[s * 3u + 1u] = sum * INK_AR_SCALE;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r2 = simd_sum(d2);
            if (lane == 0u) red[sg] = r2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
                dots[s * 3u + 2u] = sum * INK_AR_SCALE;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        for (uint q = 0u; q < p.n_queries; ++q) {
            float m = -1e30f;
            for (uint s = 0u; s < NS; ++s) m = max(m, dots[s * 3u + q]);
            float z = 0.0f;
            for (uint s = 0u; s < NS; ++s) {
                float e = metal::precise::exp(dots[s * 3u + q] - m);
                w_sm[s * 3u + q] = e;
                z += e;
            }
            float iz = 1.0f / z;
            for (uint s = 0u; s < NS; ++s) w_sm[s * 3u + q] *= iz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool raw_f32 = (p.flags & 1u) != 0u;
    for (uint q = 0u; q < p.n_queries; ++q) {
        float mix_reg[9];
        float mss = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            float acc = w_sm[(NS - 1u) * 3u + q] * p_reg[k];
            for (uint s = 0u; s < p.n_blocks; ++s) {
                acc += w_sm[s * 3u + q] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
            }
            mix_reg[k] = acc;
            mss += acc * acc;
        }
        device uchar* dst_raw = (q == 0u) ? out0 : (q == 1u ? out1 : out2);
        if (raw_f32) {
            device float* dst_f = (device float*)dst_raw + (uint64_t)row * INK_H;
            for (uint k = 0u; k < 9u; ++k) dst_f[tid + k * 256u] = mix_reg[k];
        } else {
            float ms = simd_sum(mss);
            if (lane == 0u) red[sg] = ms;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mtot = 0.0f;
            for (uint j = 0u; j < 8u; ++j) mtot += red[j];
            float minv = metal::precise::rsqrt(mtot / (float)INK_H + INK_EPS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const bfloat* nw = (q == 0u) ? norm_w0 : (q == 1u ? norm_w1 : norm_w2);
            device bfloat* dst = (device bfloat*)dst_raw + (uint64_t)row * INK_H;
            for (uint k = 0u; k < 9u; ++k) {
                uint d = tid + k * 256u;
                dst[d] = (bfloat)(mix_reg[k] * minv * (float)nw[d]);
            }
        }
    }
}

// ============================================================================
// 1B. Looped-Core Cross-Pass Message Preparation & Controllers (Passes 2 & 3)
// ============================================================================

struct InkLoopParams {
    uint rows;
    uint msg_idx; // 0=attn/q, 1=k, 2=v, 3=mlp
    uint rows_stride;
    uint _pad;
};

// Build cross-pass `messages` [M, 2, H] F32 at Pass 2 (v=18) & Pass 3 (v=30):
//   messages[row, 0] = blocks[2][row] (already unit-RMS F32 from l=12!)
//   messages[row, 1] = unit_rms(h_buf[row]) (F32 from end of l=17!)
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_loop_messages_norm(
    device const float* blocks    [[buffer(0)]], // [4, rows_stride, H]
    device bfloat* h_buf          [[buffer(1)]], // [M, H] (read then reset from entry_buf!)
    device float* msg_out         [[buffer(2)]], // [M, 2, H]
    device const bfloat* entry_bf [[buffer(3)]], // [M, H]
    constant InkLoopParams& p     [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float h_reg[9];
    float ss = 0.0f;
    device bfloat* hp = h_buf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        float v = (float)hp[tid + k * 256u];
        h_reg[k] = v;
        ss += v * v;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);

    device const float* b2 = blocks + (2ull * p.rows_stride + row) * INK_H;
    device const bfloat* ep = entry_bf + (uint64_t)row * INK_H;
    device float* dst0 = msg_out + ((uint64_t)row * 2ull + 0ull) * INK_H;
    device float* dst1 = msg_out + ((uint64_t)row * 2ull + 1ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        dst0[d] = b2[d];
        dst1[d] = h_reg[k] * inv;
        hp[d] = ep[d];
    }
}

// Read 4 cross-pass messages [M, 4, H] F32 from messages [M, 2, H] using layer queries [4, H] F32!
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_cross_pass_msg(
    device const float* queries   [[buffer(0)]], // [4, H] F32
    device const float* messages  [[buffer(1)]], // [M, 2, H] F32
    device float* msg_out         [[buffer(2)]], // [M, 4, H] F32
    constant InkLoopParams& p     [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float m0[9], m1[9];
    device const float* mp0 = messages + ((uint64_t)row * 2ull + 0ull) * INK_H;
    device const float* mp1 = messages + ((uint64_t)row * 2ull + 1ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        m0[k] = mp0[d];
        m1[k] = mp1[d];
    }
    threadgroup float red[8];
    threadgroup float ww[2];
    for (uint c = 0u; c < 4u; ++c) {
        device const float* qp = queries + (uint64_t)c * INK_H;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            float qv = qp[tid + k * 256u];
            d0 += qv * m0[k];
            d1 += qv * m1[k];
        }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s0 = 0.0f;
        if (tid == 0u) { for (uint j = 0u; j < 8u; ++j) s0 += red[j]; ww[0] = s0 * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r1 = simd_sum(d1);
        if (lane == 0u) red[sg] = r1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s1 = 0.0f; for (uint j = 0u; j < 8u; ++j) s1 += red[j];
            float a = ww[0], b = s1 * INK_AR_SCALE;
            float mx = max(a, b);
            float ea = metal::precise::exp(a - mx);
            float eb = metal::precise::exp(b - mx);
            float inv = 1.0f / (ea + eb);
            ww[0] = ea * inv;
            ww[1] = eb * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w0 = ww[0], w1 = ww[1];
        device float* dst = msg_out + ((uint64_t)row * 4ull + c) * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            dst[tid + k * 256u] = w0 * m0[k] + w1 * m1[k];
        }
    }
}

// Controller step 1: concat([unit_rms(src_f32), unit_rms(msg_4[msg_idx])]) -> BF16 [M, 4608]
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_ctrl_prep_mixed(
    device const float* src_f32   [[buffer(0)]], // [M, H]
    device const float* msg_4     [[buffer(1)]], // [M, 4, H]
    device bfloat* mixed_out      [[buffer(2)]], // [M, 2*H]
    constant InkLoopParams& p     [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float xr[9], mr[9];
    float sx = 0.0f, sm = 0.0f;
    device const float* xp = src_f32 + (uint64_t)row * INK_H;
    device const float* mp = msg_4 + ((uint64_t)row * 4ull + p.msg_idx) * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float xv = xp[d], mv = mp[d];
        xr[k] = xv; mr[k] = mv;
        sx += xv * xv; sm += mv * mv;
    }
    threadgroup float red[8];
    float rx = simd_sum(sx);
    if (lane == 0u) red[sg] = rx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f; for (uint j = 0u; j < 8u; ++j) tx += red[j];
    float inv_x = metal::precise::rsqrt(tx / (float)INK_H + INK_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rm = simd_sum(sm);
    if (lane == 0u) red[sg] = rm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = 0.0f; for (uint j = 0u; j < 8u; ++j) tm += red[j];
    float inv_m = metal::precise::rsqrt(tm / (float)INK_H + INK_EPS);

    device bfloat* dst = mixed_out + (uint64_t)row * (2ull * INK_H);
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        dst[d]         = (bfloat)(xr[k] * inv_x);
        dst[INK_H + d] = (bfloat)(mr[k] * inv_m);
    }
}

// Controller step 3 (Fused forget/gain matmul + tanh mix + RMSNorm -> BF16 out)!
// forget_wt & gain_wt are pre-transposed to [64, 2304] BF16 for 100% coalesced reads across 256 threads!
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_ctrl_apply_norm(
    device const float* src_f32    [[buffer(0)]], // [M, H]
    device const float* msg_4      [[buffer(1)]], // [M, 4, H]
    device const bfloat* state_bf  [[buffer(2)]], // [M, 64]
    device const bfloat* forget_wt [[buffer(3)]], // [64, H]
    device const bfloat* gain_wt   [[buffer(4)]], // [64, H]
    device const bfloat* norm_w    [[buffer(5)]], // [H]
    device bfloat* out_bf          [[buffer(6)]], // [M, H]
    constant InkLoopParams& p      [[buffer(7)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float sh_s[64];
    if (tid < 64u) sh_s[tid] = (float)state_bf[(uint64_t)row * 64ull + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fg[9] = {0,0,0,0,0,0,0,0,0};
    float gn[9] = {0,0,0,0,0,0,0,0,0};
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        device const bfloat* fr = forget_wt + (uint64_t)r * INK_H;
        device const bfloat* gr = gain_wt   + (uint64_t)r * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            fg[k] = fma(sv, (float)fr[d], fg[k]);
            gn[k] = fma(sv, (float)gr[d], gn[k]);
        }
    }

    device const float* xp = src_f32 + (uint64_t)row * INK_H;
    device const float* mp = msg_4 + ((uint64_t)row * 4ull + p.msg_idx) * INK_H;
    float hr[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float h = (1.0f - metal::precise::tanh(fg[k])) * xp[d] + metal::precise::tanh(gn[k]) * mp[d];
        hr[k] = h;
        ss += h * h;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);

    device bfloat* dst = out_bf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        dst[d] = (bfloat)(hr[k] * inv * (float)norm_w[d]);
    }
}

// High-occupancy Controller down_proj [M, 4608] x [64, 4608]^T -> [M, 64] BF16 for M <= 16!
// Launches 64 TGs (192 TGs when q/k/v run in parallel) -> 100% M5 Max saturation vs 2 TGs before!
// Grid: (64, 1, 1), TG: (128, 1, 1)
kernel void ink_ctrl_down_b16(
    device const bfloat* mixed  [[buffer(0)]], // [M, 4608]
    device const bfloat* down_w [[buffer(1)]], // [64, 4608]
    device bfloat* state_out    [[buffer(2)]], // [M, 64]
    constant InkLoopParams& p   [[buffer(3)]], // rows = M (<= 16)
    uint r                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (r >= 64u) return;
    constexpr uint K = 2u * INK_H; // 4608
    device const bfloat* wr = down_w + (uint64_t)r * K;
    threadgroup float red[16][4];
    for (uint m0 = 0u; m0 < p.rows; m0 += 16u) {
        uint mc = min(16u, p.rows - m0);
        float acc[16];
        for (uint m = 0u; m < mc; ++m) acc[m] = 0.0f;
        for (uint k = tid * 8u; k < K; k += 1024u) {
            ulong2 wv = *(device const ulong2*)(wr + k);
            float4 w0 = float4(as_type<bfloat4>(wv.x));
            float4 w1 = float4(as_type<bfloat4>(wv.y));
            for (uint m = 0u; m < mc; ++m) {
                ulong2 xv = *(device const ulong2*)(mixed + (uint64_t)(m0 + m) * K + k);
                acc[m] += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y)));
            }
        }
        for (uint m = 0u; m < mc; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) red[m][sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < mc) {
            state_out[(uint64_t)(m0 + tid) * 64ull + r] = (bfloat)(red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3]);
        }
        if (m0 + 16u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// High-occupancy Controller forget/gain mix -> F32 out [M, 2304] (36 * M TGs -> 108 TGs for q/k/v at B=1!)
// Grid: (36, M, 1), TG: (64, 1, 1)
kernel void ink_ctrl_mix_h(
    device const float* src_f32    [[buffer(0)]], // [M, 2304]
    device const float* msg_4      [[buffer(1)]], // [M, 4, 2304]
    device const bfloat* state_bf  [[buffer(2)]], // [M, 64]
    device const bfloat* forget_wt [[buffer(3)]], // [64, 2304]
    device const bfloat* gain_wt   [[buffer(4)]], // [64, 2304]
    device float* out_f32          [[buffer(5)]], // [M, 2304]
    constant InkLoopParams& p      [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64u + tid;
    uint row = tgid.y;
    if (d >= INK_H || row >= p.rows) return;
    threadgroup float sh_s[64];
    sh_s[tid] = (float)state_bf[(uint64_t)row * 64ull + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fg = 0.0f, gn = 0.0f;
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        fg = fma(sv, (float)forget_wt[(uint64_t)r * INK_H + d], fg);
        gn = fma(sv, (float)gain_wt[(uint64_t)r * INK_H + d], gn);
    }
    float xv = src_f32[(uint64_t)row * INK_H + d];
    float mv = msg_4[((uint64_t)row * 4ull + p.msg_idx) * INK_H + d];
    out_f32[(uint64_t)row * INK_H + d] = (1.0f - metal::precise::tanh(fg)) * xv + metal::precise::tanh(gn) * mv;
}

// Move 37 Wave 4B: Metal 4.1 NAX Controller Forget/Gain Mix for Prefill (M > 32)!
// Single-instruction 64x64x64 NAX (K=64 -> zero K-loop, zero TG-mem, zero barriers!)
// Grid: (ceil(2304/64)=36, ceil(M/64), 1), TG: (128, 1, 1)
kernel void ink_ctrl_apply_nax(
    device const float* src_f32 [[buffer(0)]], // [M, H]
    device const float* msg_4   [[buffer(1)]], // [M, 4, H]
    device bfloat* state_bf     [[buffer(2)]], // [M, 64]
    device bfloat* forget_wt    [[buffer(3)]], // [64, H]
    device bfloat* gain_wt      [[buffer(4)]], // [64, H]
    device float* out_f32       [[buffer(5)]], // [M, H]
    constant InkLoopParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint num_n = (INK_H + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= INK_H || m0 >= p.rows) return;

    auto tS = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(state_bf, dextents<int32_t, 2>(64, (int32_t)p.rows));
    auto tF = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(forget_wt, dextents<int32_t, 2>((int32_t)INK_H, 64));
    auto tG = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(gain_wt, dextents<int32_t, 2>((int32_t)INK_H, 64));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sS = tS.slice<64, 64>(0, (int32_t)m0);
    auto sF = tF.slice<64, 64>((int32_t)n0, 0);
    auto sG = tG.slice<64, 64>((int32_t)n0, 0);
    auto cF = op.get_destination_cooperative_tensor<decltype(sS), decltype(sF), float>();
    auto cG = op.get_destination_cooperative_tensor<decltype(sS), decltype(sG), float>();
    op.run(sS, sF, cF);
    op.run(sS, sG, cG);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (cF.is_valid_element(i)) {
            auto idx = cF.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint rr = m0 + (uint)idx[1];
            if (rr < p.rows && cc < INK_H) {
                float xv = src_f32[(uint64_t)rr * INK_H + cc];
                float mv = msg_4[((uint64_t)rr * 4ull + p.msg_idx) * INK_H + cc];
                out_f32[(uint64_t)rr * INK_H + cc] = (1.0f - metal::precise::tanh(cF[i])) * xv + metal::precise::tanh(cG[i]) * mv;
            }
        }
    }
}

// ============================================================================
// 1C. Fused Looped-Core Wave 2B Kernels (Kills 48 barriers + 264 dispatches/step!)
// ============================================================================

// Fused: cross_pass_msg(4) + AttnRes(1 or 3 queries, optional save_hn) + 3x ctrl_prep_mixed!
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_loop_attn_prep(
    device float* blocks           [[buffer(0)]], // [4, rows_stride, H]
    device const bfloat* h_buf     [[buffer(1)]], // [M, H]
    device const float* attn_q     [[buffer(2)]], // [n_queries, H]
    device const float* cp_queries [[buffer(3)]], // [4, H]
    device const float* messages   [[buffer(4)]], // [M, 2, H]
    device float* msg_4_out        [[buffer(5)]], // [M, 4, H]
    device float* ar_out0          [[buffer(6)]], // [M, H]
    device float* ar_out1          [[buffer(7)]], // [M, H]
    device float* ar_out2          [[buffer(8)]], // [M, H]
    device bfloat* mixed0          [[buffer(9)]], // [M, 2*H]
    device bfloat* mixed1          [[buffer(10)]],// [M, 2*H]
    device bfloat* mixed2          [[buffer(11)]],// [M, 2*H]
    constant InkARParams& p        [[buffer(12)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float red[8];

    // 1. Unit-RMS of h_buf[row] + optional save to blocks[save_hn_slot]
    float p_reg[9];
    float ss = 0.0f;
    device const bfloat* hsrc = h_buf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        float v = (float)hsrc[tid + k * 256u];
        p_reg[k] = v;
        ss += v * v;
    }
    {
        float s = simd_sum(ss);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) p_reg[k] *= inv_p;
    if (p.save_hn_slot < 16u) {
        device float* dst_blk = blocks + ((uint64_t)p.save_hn_slot * p.rows_stride + row) * INK_H;
        for (uint k = 0u; k < 9u; ++k) dst_blk[tid + k * 256u] = p_reg[k];
    }

    // 2. AttnRes dots & softmax over [blocks[0..n_blocks-1], p_reg]
    const uint NS = p.n_blocks + 1u;
    threadgroup float dots[9 * 3];
    threadgroup float w_sm[9 * 3];
    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks) ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H) : nullptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            float sv = (s < p.n_blocks) ? blk[d] : p_reg[k];
            d0 += sv * attn_q[d];
            if (p.n_queries > 1u) { d1 += sv * attn_q[INK_H + d]; d2 += sv * attn_q[2u * INK_H + d]; }
        }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s * 3u + 0u] = sm * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.n_queries > 1u) {
            float r1 = simd_sum(d1);
            if (lane == 0u) red[sg] = r1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s * 3u + 1u] = sm * INK_AR_SCALE; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r2 = simd_sum(d2);
            if (lane == 0u) red[sg] = r2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s * 3u + 2u] = sm * INK_AR_SCALE; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        for (uint q = 0u; q < p.n_queries; ++q) {
            float m = -1e30f;
            for (uint s = 0u; s < NS; ++s) m = max(m, dots[s * 3u + q]);
            float z = 0.0f;
            for (uint s = 0u; s < NS; ++s) { float e = metal::precise::exp(dots[s * 3u + q] - m); w_sm[s * 3u + q] = e; z += e; }
            float iz = 1.0f / z;
            for (uint s = 0u; s < NS; ++s) w_sm[s * 3u + q] *= iz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Load messages[row, 0..1] ONCE into registers for cross-pass attention
    float m0[9], m1[9];
    device const float* mp0 = messages + ((uint64_t)row * 2ull + 0ull) * INK_H;
    device const float* mp1 = messages + ((uint64_t)row * 2ull + 1ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) { uint d = tid + k * 256u; m0[k] = mp0[d]; m1[k] = mp1[d]; }

    // 4. For each query q in 0..n_queries-1: write ar_out[q] AND unit-RMS into mixed[q][0..H-1] (or all 3 if n_queries==1!)
    for (uint q = 0u; q < p.n_queries; ++q) {
        float ar[9]; float mss = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            float acc = w_sm[(NS - 1u) * 3u + q] * p_reg[k];
            for (uint s = 0u; s < p.n_blocks; ++s) acc += w_sm[s * 3u + q] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
            ar[k] = acc; mss += acc * acc;
        }
        float rs = simd_sum(mss);
        if (lane == 0u) red[sg] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mt = 0.0f; for (uint j = 0u; j < 8u; ++j) mt += red[j];
        float inv_ar = metal::precise::rsqrt(mt / (float)INK_H + INK_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* adst = ((q == 0u) ? ar_out0 : (q == 1u ? ar_out1 : ar_out2)) + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            adst[d] = ar[k];
            bfloat xn = (bfloat)(ar[k] * inv_ar);
            if (p.n_queries == 1u) {
                mixed0[(uint64_t)row * (2ull * INK_H) + d] = xn;
                mixed1[(uint64_t)row * (2ull * INK_H) + d] = xn;
                mixed2[(uint64_t)row * (2ull * INK_H) + d] = xn;
            } else {
                device bfloat* mdst = ((q == 0u) ? mixed0 : (q == 1u ? mixed1 : mixed2)) + (uint64_t)row * (2ull * INK_H);
                mdst[d] = xn;
            }
        }
    }

    // 5. Cross-pass messages c = 0..3 -> write msg_4_out[row, c] AND unit-RMS into mixed[c][H..2H-1] for c < 3!
    threadgroup float ww[2];
    for (uint c = 0u; c < 4u; ++c) {
        device const float* qp = cp_queries + (uint64_t)c * INK_H;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) { float qv = qp[tid + k * 256u]; d0 += qv * m0[k]; d1 += qv * m1[k]; }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s0 = 0.0f; for (uint j = 0u; j < 8u; ++j) s0 += red[j]; ww[0] = s0 * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r1 = simd_sum(d1);
        if (lane == 0u) red[sg] = r1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s1 = 0.0f; for (uint j = 0u; j < 8u; ++j) s1 += red[j];
            float a = ww[0], b = s1 * INK_AR_SCALE;
            float mx = max(a, b);
            float ea = metal::precise::exp(a - mx), eb = metal::precise::exp(b - mx);
            float inv = 1.0f / (ea + eb);
            ww[0] = ea * inv; ww[1] = eb * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w0 = ww[0], w1 = ww[1];
        float mr[9]; float ms = 0.0f;
        device float* mdst_f = msg_4_out + ((uint64_t)row * 4ull + c) * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            float mv = w0 * m0[k] + w1 * m1[k];
            mdst_f[d] = mv;
            mr[k] = mv;
            ms += mv * mv;
        }
        if (c < 3u) {
            float rms = simd_sum(ms);
            if (lane == 0u) red[sg] = rms;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tm = 0.0f; for (uint j = 0u; j < 8u; ++j) tm += red[j];
            float inv_m = metal::precise::rsqrt(tm / (float)INK_H + INK_EPS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device bfloat* mdst_b = ((c == 0u) ? mixed0 : (c == 1u ? mixed1 : mixed2)) + (uint64_t)row * (2ull * INK_H) + INK_H;
            for (uint k = 0u; k < 9u; ++k) mdst_b[tid + k * 256u] = (bfloat)(mr[k] * inv_m);
        }
    }
}

// Fused MLP AttnRes(res_buf F32) + ctrl_prep_mixed(msg_idx=3) -> ar_out0 F32 + mixed0 [M, 2*H] BF16!
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_loop_mlp_prep(
    device const float* blocks     [[buffer(0)]],
    device const float* res_buf    [[buffer(1)]],
    device const float* mlp_q      [[buffer(2)]],
    device const float* msg_4      [[buffer(3)]], // [M, 4, H]
    device float* ar_out0          [[buffer(4)]], // [M, H]
    device bfloat* mixed0          [[buffer(5)]], // [M, 2*H]
    constant InkARParams& p        [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float red[8];
    float p_reg[9]; float ss = 0.0f;
    device const float* rsrc = res_buf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) { float v = rsrc[tid + k * 256u]; p_reg[k] = v; ss += v * v; }
    { float s = simd_sum(ss); if (lane == 0u) red[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) p_reg[k] *= inv_p;

    const uint NS = p.n_blocks + 1u;
    threadgroup float dots[9];
    threadgroup float w_sm[9];
    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks) ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H) : nullptr;
        float d0 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) { uint d = tid + k * 256u; d0 += ((s < p.n_blocks) ? blk[d] : p_reg[k]) * mlp_q[d]; }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s] = sm * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float m = -1e30f; for (uint s = 0u; s < NS; ++s) m = max(m, dots[s]);
        float z = 0.0f; for (uint s = 0u; s < NS; ++s) { float e = metal::precise::exp(dots[s] - m); w_sm[s] = e; z += e; }
        float iz = 1.0f / z; for (uint s = 0u; s < NS; ++s) w_sm[s] *= iz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ar[9], mr[9]; float sx = 0.0f, sm = 0.0f;
    device const float* mp = msg_4 + ((uint64_t)row * 4ull + 3ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float acc = w_sm[NS - 1u] * p_reg[k];
        for (uint s = 0u; s < p.n_blocks; ++s) acc += w_sm[s] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
        ar[k] = acc; sx += acc * acc;
        float mv = mp[d]; mr[k] = mv; sm += mv * mv;
    }
    float rx = simd_sum(sx); if (lane == 0u) red[sg] = rx; threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f; for (uint j = 0u; j < 8u; ++j) tx += red[j];
    float inv_x = metal::precise::rsqrt(tx / (float)INK_H + INK_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rm = simd_sum(sm); if (lane == 0u) red[sg] = rm; threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = 0.0f; for (uint j = 0u; j < 8u; ++j) tm += red[j];
    float inv_m = metal::precise::rsqrt(tm / (float)INK_H + INK_EPS);

    device float* adst = ar_out0 + (uint64_t)row * INK_H;
    device bfloat* mdst = mixed0 + (uint64_t)row * (2ull * INK_H);
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        adst[d] = ar[k];
        mdst[d] = (bfloat)(ar[k] * inv_x);
        mdst[INK_H + d] = (bfloat)(mr[k] * inv_m);
    }
}

// Batched 3-controller down_proj (ci = 0,1,2 in 1 dispatch! Grid: (64, 3, 1), TG: (128, 1, 1))
kernel void ink_ctrl_down_qkv_b16(
    device const bfloat* mixed0 [[buffer(0)]],
    device const bfloat* mixed1 [[buffer(1)]],
    device const bfloat* mixed2 [[buffer(2)]],
    device const bfloat* down0  [[buffer(3)]],
    device const bfloat* down1  [[buffer(4)]],
    device const bfloat* down2  [[buffer(5)]],
    device bfloat* state0       [[buffer(6)]],
    device bfloat* state1       [[buffer(7)]],
    device bfloat* state2       [[buffer(8)]],
    constant InkLoopParams& p   [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r = tgid.x, ci = tgid.y;
    if (r >= 64u || ci >= 3u) return;
    constexpr uint K = 2u * INK_H;
    device const bfloat* mixed = (ci == 0u) ? mixed0 : (ci == 1u ? mixed1 : mixed2);
    device const bfloat* dw    = (ci == 0u) ? down0  : (ci == 1u ? down1  : down2);
    device bfloat* sout        = (ci == 0u) ? state0 : (ci == 1u ? state1 : state2);
    device const bfloat* wr = dw + (uint64_t)r * K;
    threadgroup float red[16][4];
    for (uint m0 = 0u; m0 < p.rows; m0 += 16u) {
        uint mc = min(16u, p.rows - m0);
        float acc[16];
        for (uint m = 0u; m < mc; ++m) acc[m] = 0.0f;
        for (uint k = tid * 8u; k < K; k += 1024u) {
            ulong2 wv = *(device const ulong2*)(wr + k);
            float4 w0 = float4(as_type<bfloat4>(wv.x)), w1 = float4(as_type<bfloat4>(wv.y));
            for (uint m = 0u; m < mc; ++m) {
                ulong2 xv = *(device const ulong2*)(mixed + (uint64_t)(m0 + m) * K + k);
                acc[m] += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y)));
            }
        }
        for (uint m = 0u; m < mc; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) red[m][sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < mc) sout[(uint64_t)(m0 + tid) * 64ull + r] = (bfloat)(red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3]);
        if (m0 + 16u < p.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched 3-controller mix_h (ci = 0,1,2 in 1 dispatch! Grid: (36, 3*M, 1), TG: (64, 1, 1))
// p._pad = is_global (0 -> all 3 read ar_out0; 1 -> ci reads ar_out[ci])
kernel void ink_ctrl_mix_qkv_h(
    device const float* ar0      [[buffer(0)]],
    device const float* ar1      [[buffer(1)]],
    device const float* ar2      [[buffer(2)]],
    device const float* msg_4    [[buffer(3)]],
    device const bfloat* st0     [[buffer(4)]],
    device const bfloat* st1     [[buffer(5)]],
    device const bfloat* st2     [[buffer(6)]],
    device const bfloat* fw0     [[buffer(7)]],
    device const bfloat* gw0     [[buffer(8)]],
    device const bfloat* fw1     [[buffer(9)]],
    device const bfloat* gw1     [[buffer(10)]],
    device const bfloat* fw2     [[buffer(11)]],
    device const bfloat* gw2     [[buffer(12)]],
    device float* out0           [[buffer(13)]],
    device float* out1           [[buffer(14)]],
    device float* out2           [[buffer(15)]],
    constant InkLoopParams& p    [[buffer(16)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64u + tid;
    uint ci = tgid.y / p.rows;
    uint row = tgid.y % p.rows;
    if (d >= INK_H || ci >= 3u) return;
    device const bfloat* st = (ci == 0u) ? st0 : (ci == 1u ? st1 : st2);
    device const bfloat* fw = (ci == 0u) ? fw0 : (ci == 1u ? fw1 : fw2);
    device const bfloat* gw = (ci == 0u) ? gw0 : (ci == 1u ? gw1 : gw2);
    device const float* src = (p._pad == 0u || ci == 0u) ? ar0 : (ci == 1u ? ar1 : ar2);
    device float* dst       = (ci == 0u) ? out0 : (ci == 1u ? out1 : out2);

    threadgroup float sh_s[64];
    sh_s[tid] = (float)st[(uint64_t)row * 64ull + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fg = 0.0f, gn = 0.0f;
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        fg = fma(sv, (float)fw[(uint64_t)r * INK_H + d], fg);
        gn = fma(sv, (float)gw[(uint64_t)r * INK_H + d], gn);
    }
    float xv = src[(uint64_t)row * INK_H + d];
    float mv = msg_4[((uint64_t)row * 4ull + ci) * INK_H + d];
    dst[(uint64_t)row * INK_H + d] = (1.0f - metal::precise::tanh(fg)) * xv + metal::precise::tanh(gn) * mv;
}

// Batched 3-head F32->BF16 RMSNorm (Grid: (M, 3, 1), TG: (256, 1, 1))
kernel void ink_rms_norm_qkv(
    device const float* in0   [[buffer(0)]],
    device const float* in1   [[buffer(1)]],
    device const float* in2   [[buffer(2)]],
    device const bfloat* nw0  [[buffer(3)]],
    device const bfloat* nw1  [[buffer(4)]],
    device const bfloat* nw2  [[buffer(5)]],
    device bfloat* out0       [[buffer(6)]],
    device bfloat* out1       [[buffer(7)]],
    device bfloat* out2       [[buffer(8)]],
    constant InkLoopParams& p [[buffer(9)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x, ci = tgid.y;
    if (row >= p.rows || ci >= 3u) return;
    device const float* x = ((ci == 0u) ? in0 : (ci == 1u ? in1 : in2)) + (uint64_t)row * INK_H;
    device const bfloat* nw = (ci == 0u) ? nw0 : (ci == 1u ? nw1 : nw2);
    device bfloat* dst = ((ci == 0u) ? out0 : (ci == 1u ? out1 : out2)) + (uint64_t)row * INK_H;
    float reg[9]; float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) { float v = x[tid + k * 256u]; reg[k] = v; ss += v * v; }
    threadgroup float red[8];
    float s = simd_sum(ss); if (lane == 0u) red[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) { uint d = tid + k * 256u; dst[d] = (bfloat)(reg[k] * inv * (float)nw[d]); }
}

// ============================================================================
// 2. Depthwise Causal Short Convolution (Static K=4 & Dynamic Global K=4)
// ============================================================================

struct InkConvParams {
    uint L;          // sequence length per slot (or total M when var_rows)
    uint C;          // 1024 or 2304
    uint x_stride;   // row stride in elements of x (or SK for ink_sk_attn_sconv)
    uint x_col_off;  // column offset in x
    uint flags;      // bit0: x_is_f32, bit1: out_is_f32, bit2: res_is_f32, bit3: has_res, bit4: save_xp, bit5: var_rows
    uint state_stride; // elements per slot in state (= 3 * C)
    uint n_slots;    // number of independent streams (1 for single-req / prefill; B for c4 decode!)
    uint rows_per_slot; // L per slot (when !var_rows)
    uint slot_off[64];
    uint slot_cnt[64];
    uint slot_id[64];
};

// Static K=4 depthwise conv with residual + in-place state update + optional verify xp save.
// Grid: (ceil(C/64), n_slots, 1), TG: (64, 1, 1)
kernel void ink_short_conv(
    device const uchar* x_raw     [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]], // [C, 4]
    device float* state           [[buffer(2)]], // [n_slots, 3, C]
    device const uchar* res_raw   [[buffer(3)]], // [total_rows, C] BF16 or F32
    device uchar* out_raw         [[buffer(4)]], // [total_rows, C] BF16 or F32
    device float* xp_out          [[buffer(5)]], // [n_slots, xp_stride, C] if save_xp
    constant InkConvParams& p     [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool x_f32   = (p.flags & 1u) != 0u;
    const bool o_f32   = (p.flags & 2u) != 0u;
    const bool r_f32   = (p.flags & 4u) != 0u;
    const bool has_res = (p.flags & 8u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;
    const bool tree_mode = (p.flags & 64u) != 0u;

    float w0 = (float)w[c * 4u + 0u];
    float w1 = (float)w[c * 4u + 1u];
    float w2 = (float)w[c * 4u + 2u];
    float w3 = (float)w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint t = 0u; t < row_cnt; ++t) {
        if (tree_mode && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
            s0 = a0; s1 = a1; s2 = a2;
        }
        uint row = row_base + t;
        float own;
        if (x_f32) {
            float xv = ((device const float*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
            own = (float)(bfloat)xv; // short_conv rounds x to BF16 before conv & state
        } else {
            own = (float)((device const bfloat*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
        }
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * own;
        float conv = (float)(bfloat)acc;
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        if (has_res) {
            float rv = r_f32
                ? ((device const float*)res_raw)[(uint64_t)row * p.C + c]
                : (float)((device const bfloat*)res_raw)[(uint64_t)row * p.C + c];
            o = rv + o;
        }
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;

        s0 = s1; s1 = s2; s2 = own;
        if (tree_mode && t == 0u) { a0 = s0; a1 = s1; a2 = s2; }
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// Dynamic K=4 depthwise conv for Global K/V (static_w[4, 1024] + dyn[L, 32], scale=1/3).
// x_raw is stacked [L, 1056] BF16 where [0..1023] is x and [1024..1055] is dyn (8 heads * 4 lags)!
// Grid: (ceil(C/64), n_slots, 1), TG: (64, 1, 1)
kernel void ink_dynamic_conv(
    device const bfloat* x_dyn    [[buffer(0)]], // [total_rows, 1056]
    device const bfloat* static_w [[buffer(1)]], // [4, 1024]
    device float* state           [[buffer(2)]], // [n_slots, 3, 1024]
    device uchar* out_raw         [[buffer(3)]], // [total_rows, 1024] BF16 or F32
    device float* xp_out          [[buffer(4)]], // [n_slots, xp_stride, 1024] if save_xp
    constant InkConvParams& p     [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    uint head = c >> 7; // C=1024, 8 heads of 128
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool o_f32   = (p.flags & 2u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;
    const bool tree_mode = (p.flags & 64u) != 0u;

    float sw0 = (float)static_w[0u * p.C + c];
    float sw1 = (float)static_w[1u * p.C + c];
    float sw2 = (float)static_w[2u * p.C + c];
    float sw3 = (float)static_w[3u * p.C + c];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint t = 0u; t < row_cnt; ++t) {
        if (tree_mode && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
            s0 = a0; s1 = a1; s2 = a2;
        }
        uint row = row_base + t;
        device const bfloat* xrow = x_dyn + (uint64_t)row * p.x_stride;
        float own = (float)xrow[c];
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        device const bfloat* drow = xrow + p.C + head * 4u;
        // lag 0 = current (own), lag 1 = s2, lag 2 = s1, lag 3 = s0
        float acc = own * (sw0 + (float)drow[0])
                  + s2  * (sw1 + (float)drow[1])
                  + s1  * (sw2 + (float)drow[2])
                  + s0  * (sw3 + (float)drow[3]);
        float o = (float)(bfloat)((acc + own) * INK_DCONV_SCALE);
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;

        s0 = s1; s1 = s2; s2 = own;
        if (tree_mode && t == 0u) { a0 = s0; a1 = s1; a2 = s2; }
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// Fused Split-K Reduce + attn_sconv (+ optional BF16 h_buf residual) -> F32 res_buf!
// Grid: (ceil(H/64), n_slots, 1), TG: (64, 1, 1)
kernel void ink_sk_attn_sconv(
    device const float* sk_part   [[buffer(0)]], // [SK, total_rows, H]
    device const bfloat* w        [[buffer(1)]], // [H, 4]
    device float* state           [[buffer(2)]], // [n_slots, 3, H]
    device const bfloat* res_bf   [[buffer(3)]], // [total_rows, H] h_buf
    device float* out_f32         [[buffer(4)]], // [total_rows, H] res_buf
    device float* xp_out          [[buffer(5)]], // [n_slots, xp_stride, H]
    constant InkConvParams& p     [[buffer(6)]], // x_stride = SK, flags: bit3=has_res, bit4=save_xp, bit5=var_rows
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c], s1 = st[1u * p.C + c], s2 = st[2u * p.C + c];
    const bool has_res = (p.flags & 8u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;
    const bool tree_mode = (p.flags & 64u) != 0u;
    const uint SK = p.x_stride;
    const uint total_mn = (var_rows ? p.L : (p.n_slots * p.rows_per_slot)) * p.C;

    float w0 = (float)w[c * 4u + 0u], w1 = (float)w[c * 4u + 1u];
    float w2 = (float)w[c * 4u + 2u], w3 = (float)w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) { xp[0u * p.C + c] = s0; xp[1u * p.C + c] = s1; xp[2u * p.C + c] = s2; }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint t = 0u; t < row_cnt; ++t) {
        if (tree_mode && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
            s0 = a0; s1 = a1; s2 = a2;
        }
        uint row = row_base + t;
        uint idx = row * p.C + c;
        float sum_sk = 0.0f;
        for (uint sk = 0u; sk < SK; ++sk) sum_sk += sk_part[(uint64_t)sk * total_mn + idx];
        float own = (float)(bfloat)sum_sk;
        if (save_xp) xp[(3u + t) * p.C + c] = own;
        float conv = (float)(bfloat)(w0 * s0 + w1 * s1 + w2 * s2 + w3 * own);
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        if (has_res) o = (float)res_bf[idx] + o;
        out_f32[idx] = o;
        s0 = s1; s1 = s2; s2 = own;
        if (tree_mode && t == 0u) { a0 = s0; a1 = s1; a2 = s2; }
    }
    st[0u * p.C + c] = s0; st[1u * p.C + c] = s1; st[2u * p.C + c] = s2;
}

// Move 37 Parallel-L FIR Prefill K=4 Depthwise Conv (ZERO sequential dependency across L!)
// Grid: (ceil(C/64), ceil(L/64), 1), TG: (64, 1, 1) -> 2,304 TGs at L=4096 vs 36 TGs serial (~20x faster!)
kernel void ink_short_conv_prefill(
    device const uchar* x_raw     [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]], // [C, 4]
    device const float* state_in  [[buffer(2)]], // [3, C] (read-only!)
    device const uchar* res_raw   [[buffer(3)]], // [L, C] BF16 or F32
    device uchar* out_raw         [[buffer(4)]], // [L, C] BF16 or F32
    device float* state_out       [[buffer(5)]], // [3, C] (xp_out scratch, copied to state after barrier!)
    constant InkConvParams& p     [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint t0 = tgid.y * 64u;
    if (c >= p.C || t0 >= p.L) return;
    uint t_end = min(p.L, t0 + 64u);

    const bool x_f32   = (p.flags & 1u) != 0u;
    const bool o_f32   = (p.flags & 2u) != 0u;
    const bool r_f32   = (p.flags & 4u) != 0u;
    const bool has_res = (p.flags & 8u) != 0u;

    auto load_x = [&](uint row) -> float {
        if (x_f32) {
            return (float)(bfloat)((device const float*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
        } else {
            return (float)((device const bfloat*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
        }
    };

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = state_in[0u * p.C + c];
        s1 = state_in[1u * p.C + c];
        s2 = state_in[2u * p.C + c];
    } else {
        s0 = load_x(t0 - 3u);
        s1 = load_x(t0 - 2u);
        s2 = load_x(t0 - 1u);
    }

    float w0 = (float)w[c * 4u + 0u];
    float w1 = (float)w[c * 4u + 1u];
    float w2 = (float)w[c * 4u + 2u];
    float w3 = (float)w[c * 4u + 3u];

    for (uint row = t0; row < t_end; ++row) {
        float own = load_x(row);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * own;
        float conv = (float)(bfloat)acc;
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        if (has_res) {
            float rv = r_f32
                ? ((device const float*)res_raw)[(uint64_t)row * p.C + c]
                : (float)((device const bfloat*)res_raw)[(uint64_t)row * p.C + c];
            o = rv + o;
        }
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;
        s0 = s1; s1 = s2; s2 = own;
        if (p.slot_off[0] > 0u && (row + 1u) == p.slot_off[0]) {
            state_out[3u * p.C + c] = s0;
            state_out[4u * p.C + c] = s1;
            state_out[5u * p.C + c] = s2;
        }
    }
    if (t_end == p.L) {
        state_out[0u * p.C + c] = s0;
        state_out[1u * p.C + c] = s1;
        state_out[2u * p.C + c] = s2;
    }
}

// Move 37 Parallel-L FIR Prefill Dynamic K=4 Conv for Global K/V!
// Grid: (ceil(C/64), ceil(L/64), 1), TG: (64, 1, 1)
kernel void ink_dynamic_conv_prefill(
    device const bfloat* x_dyn    [[buffer(0)]], // [L, 1056]
    device const bfloat* static_w [[buffer(1)]], // [4, 1024]
    device const float* state_in  [[buffer(2)]], // [3, 1024] (read-only!)
    device uchar* out_raw         [[buffer(3)]], // [L, 1024] BF16 or F32
    device float* state_out       [[buffer(4)]], // [3, 1024] (xp_out scratch)
    constant InkConvParams& p     [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint t0 = tgid.y * 64u;
    if (c >= p.C || t0 >= p.L) return;
    uint t_end = min(p.L, t0 + 64u);

    uint head = c >> 7;
    const bool o_f32 = (p.flags & 2u) != 0u;

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = state_in[0u * p.C + c];
        s1 = state_in[1u * p.C + c];
        s2 = state_in[2u * p.C + c];
    } else {
        s0 = (float)x_dyn[(uint64_t)(t0 - 3u) * p.x_stride + c];
        s1 = (float)x_dyn[(uint64_t)(t0 - 2u) * p.x_stride + c];
        s2 = (float)x_dyn[(uint64_t)(t0 - 1u) * p.x_stride + c];
    }

    float sw0 = (float)static_w[0u * p.C + c];
    float sw1 = (float)static_w[1u * p.C + c];
    float sw2 = (float)static_w[2u * p.C + c];
    float sw3 = (float)static_w[3u * p.C + c];

    for (uint row = t0; row < t_end; ++row) {
        device const bfloat* xrow = x_dyn + (uint64_t)row * p.x_stride;
        float own = (float)xrow[c];
        device const bfloat* drow = xrow + p.C + head * 4u;
        float acc = own * (sw0 + (float)drow[0])
                  + s2  * (sw1 + (float)drow[1])
                  + s1  * (sw2 + (float)drow[2])
                  + s0  * (sw3 + (float)drow[3]);
        float o = (float)(bfloat)((acc + own) * INK_DCONV_SCALE);
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;
        s0 = s1; s1 = s2; s2 = own;
        if (p.slot_off[0] > 0u && (row + 1u) == p.slot_off[0]) {
            state_out[3u * p.C + c] = s0;
            state_out[4u * p.C + c] = s1;
            state_out[5u * p.C + c] = s2;
        }
    }
    if (t_end == p.L) {
        state_out[0u * p.C + c] = s0;
        state_out[1u * p.C + c] = s1;
        state_out[2u * p.C + c] = s2;
    }
}

// ============================================================================
// 3. Q/K/V/R Prep (L2-Clip + Unit-RMS V + Global log_tau + Write KV Cache)
// ============================================================================

struct InkPrepParams {
    uint rows;
    uint in_stride;    // 8600 (local in_proj) or 6552 (global/looped q_proj)
    uint r_col_off;    // 5120 (local) or 3072 (global/looped)
    uint kv_ring;      // 9216 for local SWA, or active_global_ctx for global
    uint is_global;    // bit0: global log_tau, bit1: hm_q, bit2: tree_mode (phys KV pos = tree_base_pos + row)
    uint log_floor;    // 8192
    float log_alpha;   // 0.1
    uint tree_base_pos;
    uint64_t slot_kv_stride; // elements per slot in k_cache/v_cache (= 8 * kv_ring * 128)
};

// Grid: (rows, 64, 1), TG: (128, 1, 1)
//   tgid.y in [0..47]: Q head (L2-clip + log_tau) + R head (L2-clip + log_tau)
//   tgid.y in [48..55]: K head (L2-clip) -> k_cache[slot, kvh, pos%ring, 128]
//   tgid.y in [56..63]: V head (unit-RMS F32->BF16) -> v_cache[slot, kvh, pos%ring, 128]
kernel void ink_qkv_prep(
    device const bfloat* q_in     [[buffer(0)]], // [rows, in_stride]
    device const bfloat* k_in     [[buffer(1)]], // [rows, 1024]
    device const float* v_in      [[buffer(2)]], // [rows, 1024] F32
    device const bfloat* q_scale  [[buffer(3)]], // [48, 128]
    device const bfloat* r_scale  [[buffer(4)]], // [48, 16]
    device const uint* row_pos    [[buffer(5)]], // [rows]
    device const uint* row_slot   [[buffer(6)]], // [rows]
    device bfloat* q_out          [[buffer(7)]], // [rows, 48, 128]
    device bfloat* r_out          [[buffer(8)]], // [rows, 48, 16]
    device bfloat* k_cache        [[buffer(9)]], // [n_slots, 8, kv_ring, 128]
    device bfloat* v_cache        [[buffer(10)]],// [n_slots, 8, kv_ring, 128]
    constant InkPrepParams& p     [[buffer(11)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint work = tgid.y;
    if (row >= p.rows) return;
    threadgroup float red[4];

    const bool is_glob = (p.is_global & 1u) != 0u;
    const bool hm_q    = (p.is_global & 2u) != 0u;
    const bool tree_m  = (p.is_global & 4u) != 0u;
    uint pos = row_pos[row];
    uint phys_pos = tree_m ? (p.tree_base_pos + row) : pos;
    uint slot = row_slot[row];
    float tau = 1.0f;
    if (is_glob && (pos + 1u) > p.log_floor) {
        tau = 1.0f + p.log_alpha * metal::precise::log((float)(pos + 1u) / (float)p.log_floor);
    }

    if (work < 24u) {
        uint h = work;
        // Q head: 128 dims
        float qv = (float)q_in[(uint64_t)row * p.in_stride + h * 128u + tid] * (float)q_scale[h * 128u + tid];
        float s = simd_sum(qv * qv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        float clip = min(INK_QK_CLIP / (norm + 1e-6f), 1.0f);
        bfloat qc = (bfloat)(qv * clip);
        if (is_glob) qc = (bfloat)((float)qc * tau);
        if (hm_q) q_out[((uint64_t)h * p.rows + row) * 128ull + tid] = qc;
        else      q_out[((uint64_t)row * 24ull + h) * 128ull + tid] = qc;

        // R head: 16 dims (all 32 lanes of sg 0 participate unconditionally in simd_shuffle_xor!)
        if (sg == 0u) {
            float rv = (lane < 16u)
                ? ((float)q_in[(uint64_t)row * p.in_stride + p.r_col_off + h * 16u + lane] * (float)r_scale[h * 16u + lane])
                : 0.0f;
            float rs = rv * rv;
            rs += simd_shuffle_xor(rs, 1u);
            rs += simd_shuffle_xor(rs, 2u);
            rs += simd_shuffle_xor(rs, 4u);
            rs += simd_shuffle_xor(rs, 8u);
            if (lane < 16u) {
                float rclip = min(INK_REL_CLIP / (metal::precise::sqrt(rs) + 1e-6f), 1.0f);
                bfloat rc = (bfloat)(rv * rclip);
                if (is_glob) rc = (bfloat)((float)rc * tau);
                if (hm_q) r_out[((uint64_t)h * p.rows + row) * 16ull + lane] = rc;
                else      r_out[((uint64_t)row * 24ull + h) * 16ull + lane] = rc;
            }
        }
    } else if (work < 32u) {
        uint kh = work - 24u;
        float kv = (float)k_in[(uint64_t)row * 1024ull + kh * 128u + tid];
        float s = simd_sum(kv * kv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        float clip = min(INK_QK_CLIP / (norm + 1e-6f), 1.0f);
        uint kpos = is_glob ? phys_pos : (phys_pos % p.kv_ring);
        uint64_t dst = (uint64_t)slot * p.slot_kv_stride + ((uint64_t)kh * p.kv_ring + kpos) * 128ull + tid;
        k_cache[dst] = (bfloat)(kv * clip);
    } else {
        uint kh = work - 32u;
        float vv = v_in[(uint64_t)row * 1024ull + kh * 128u + tid];
        float s = simd_sum(vv * vv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        uint kpos = is_glob ? phys_pos : (phys_pos % p.kv_ring);
        uint64_t dst = (uint64_t)slot * p.slot_kv_stride + ((uint64_t)kh * p.kv_ring + kpos) * 128ull + tid;
        v_cache[dst] = (bfloat)(vv * inv);
    }
}

// ============================================================================
// 4. Banded-Sink Attention (Decode/Verify GQA-6 + Prefill Flash Banded-Sink)
// ============================================================================

struct InkAttnParams {
    uint rows;
    uint in_stride;    // 8600 (local) or 6552 (global/looped)
    uint gate_col_off; // 5504 (local) or 3456 (global/looped)
    uint sink_col_off; // 8576 (local) or 6528 (global/looped)
    uint kv_ring;      // 9216 (local) or active_global_ctx (global)
    uint window;       // 1024 (local) or 0 (global)
    uint num_splits;   // 1 for single-pass fused gate, >1 for split-KV
    uint tree_base_pos;
    uint64_t slot_kv_stride;
    uint tree_br_off[4]; // [1..3] > 0 enables multi-branch speculative tree KV indirection!
};

// Single-split OR Split-KV Decode/Verify Attention (GQA=3: 3 SGs = 96 threads per TG, 1 KV head per TG!)
// Grid: (rows * 8, num_splits, 1), TG: (96, 1, 1)
kernel void ink_attn_decode_gqa3(
    device const bfloat* q        [[buffer(0)]], // [rows, 24, 128]
    device const bfloat* r        [[buffer(1)]], // [rows, 24, 16]
    device const bfloat* rel_proj [[buffer(2)]], // [1024, 16]
    device const bfloat* k_cache  [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* v_cache  [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [rows, in_stride] for gate & sink
    device const uint* row_pos    [[buffer(6)]], // [rows]
    device const uint* row_slot   [[buffer(7)]], // [rows]
    device bfloat* out            [[buffer(8)]], // [rows, 24, 128] (used when num_splits==1)
    device float* part_o          [[buffer(9)]], // [rows, 24, num_splits, 128]
    device float2* part_ml        [[buffer(10)]],// [rows, 24, num_splits]
    constant InkAttnParams& p     [[buffer(11)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x / 8u;
    uint kvh = tgid.x % 8u;
    uint sp  = tgid.y;
    if (row >= p.rows || sp >= p.num_splits) return;

    uint pos = row_pos[row];
    uint slot = row_slot[row];
    uint br_start = 0u;
    if (p.tree_br_off[1] > 0u) {
        if (row >= p.tree_br_off[3])      br_start = p.tree_br_off[3];
        else if (row >= p.tree_br_off[2]) br_start = p.tree_br_off[2];
        else if (row >= p.tree_br_off[1]) br_start = p.tree_br_off[1];
    }
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint total_k = pos + 1u - lo;
    uint chunk = (total_k + p.num_splits - 1u) / p.num_splits;
    uint k_start = lo + sp * chunk;
    uint k_end   = min(pos + 1u, k_start + chunk);

    uint qh = kvh * 3u + sg;
    device const bfloat* qptr = q + ((uint64_t)row * 24ull + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qptr + lane * 4u));

    device const bfloat* rptr = r + ((uint64_t)row * 24ull + qh) * 16ull;
    float r_lane = (lane < 16u) ? (float)rptr[lane] : 0.0f;

    device const bfloat* kc = k_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;
    device const bfloat* vc = v_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    if (p.num_splits == 1u) {
        m = (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + qh] * INK_LOG2E;
        l = 1.0f;
    }

    const float qscale = INK_ATTN_SCALE * INK_LOG2E;
    threadgroup bfloat4 ks[16 * 32];
    threadgroup bfloat4 vs[16 * 32];

    for (uint kt = k_start; kt < k_end; kt += 16u) {
        uint cnt = min(16u, k_end - kt);
        for (uint i = sg; i < cnt; i += 3u) {
            uint kp = kt + i;
            uint phys_kp = (br_start > 0u && kp > p.tree_base_pos)
                ? (p.tree_base_pos + br_start + (kp - p.tree_base_pos - 1u))
                : kp;
            uint kidx = (p.window > 0u) ? (phys_kp % p.kv_ring) : phys_kp;
            ks[i * 32u + lane] = *(device const bfloat4*)(kc + (uint64_t)kidx * 128ull + lane * 4u);
            vs[i * 32u + lane] = *(device const bfloat4*)(vc + (uint64_t)kidx * 128ull + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kp_l = kt + lane;
        const bool need_bias = (lane < cnt) && (pos >= kp_l) && ((pos - kp_l) < INK_RELEXT);
        const uint dist_safe = need_bias ? (pos - kp_l) : 0u;
        float4 p0 = float4(0.0f), p1 = float4(0.0f), p2 = float4(0.0f), p3 = float4(0.0f);
        if (need_bias) {
            device const bfloat* rp = rel_proj + (uint64_t)dist_safe * 16ull;
            ulong2 r0 = *(device const ulong2*)(rp);
            ulong2 r1 = *(device const ulong2*)(rp + 8u);
            p0 = float4(as_type<bfloat4>(r0.x)); p1 = float4(as_type<bfloat4>(r0.y));
            p2 = float4(as_type<bfloat4>(r1.x)); p3 = float4(as_type<bfloat4>(r1.y));
        }
        float bacc = 0.0f;
        bacc += simd_shuffle(r_lane, 0u) * p0.x + simd_shuffle(r_lane, 1u) * p0.y
              + simd_shuffle(r_lane, 2u) * p0.z + simd_shuffle(r_lane, 3u) * p0.w;
        bacc += simd_shuffle(r_lane, 4u) * p1.x + simd_shuffle(r_lane, 5u) * p1.y
              + simd_shuffle(r_lane, 6u) * p1.z + simd_shuffle(r_lane, 7u) * p1.w;
        bacc += simd_shuffle(r_lane, 8u) * p2.x + simd_shuffle(r_lane, 9u) * p2.y
              + simd_shuffle(r_lane, 10u) * p2.z + simd_shuffle(r_lane, 11u) * p2.w;
        bacc += simd_shuffle(r_lane, 12u) * p3.x + simd_shuffle(r_lane, 13u) * p3.y
              + simd_shuffle(r_lane, 14u) * p3.z + simd_shuffle(r_lane, 15u) * p3.w;
        float bias_lane = need_bias ? (float)(bfloat)bacc : 0.0f;

        for (uint i = 0u; i < cnt; ++i) {
            float4 kv = float4(ks[i * 32u + lane]);
            float score = simd_sum(dot(qv, kv)) * qscale;
            float bias = simd_shuffle(bias_lane, (ushort)i);
            score += bias * INK_LOG2E;
            float nm = max(m, score);
            float a0 = metal::precise::exp2(m - nm);
            float p0 = metal::precise::exp2(score - nm);
            float4 vv = float4(vs[i * 32u + lane]);
            l = l * a0 + p0;
            acc0 = acc0 * a0 + p0 * vv.x;
            acc1 = acc1 * a0 + p0 * vv.y;
            acc2 = acc2 * a0 + p0 * vv.z;
            acc3 = acc3 * a0 + p0 * vv.w;
            m = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        float inv_l = 1.0f / l;
        device const bfloat* gptr = q_in + (uint64_t)row * p.in_stride + p.gate_col_off + qh * 128u + lane * 4u;
        float4 gv = float4(*(device const bfloat4*)gptr);
        bfloat4 o4 = bfloat4(
            (bfloat)(acc0 * inv_l * sigmoid_f32(gv.x)),
            (bfloat)(acc1 * inv_l * sigmoid_f32(gv.y)),
            (bfloat)(acc2 * inv_l * sigmoid_f32(gv.z)),
            (bfloat)(acc3 * inv_l * sigmoid_f32(gv.w))
        );
        *(device bfloat4*)(out + ((uint64_t)row * 24ull + qh) * 128ull + lane * 4u) = o4;
    } else {
        uint64_t slot_o = ((uint64_t)row * 24ull + qh) * p.num_splits + sp;
        if (lane == 0u) part_ml[slot_o] = float2(m, l);
        device float* dst = part_o + slot_o * 128ull + lane * 4u;
        dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
    }
}

// Merge split-KV partials + fold sink + multiply sigmoid(gate) -> BF16 out [rows, 24, 128]
// Grid: (rows * 24, 1, 1), TG: (128, 1, 1)
kernel void ink_attn_merge_gate(
    device const float* part_o    [[buffer(0)]],
    device const float2* part_ml  [[buffer(1)]],
    device const bfloat* q_in     [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant InkAttnParams& p     [[buffer(4)]],
    uint rh                       [[threadgroup_position_in_grid]],
    uint d                        [[thread_position_in_threadgroup]]
) {
    uint row = rh / 24u;
    uint qh  = rh % 24u;
    if (row >= p.rows) return;
    float mm = (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + qh] * INK_LOG2E;
    float ll = 1.0f;
    float oo = 0.0f;
    uint64_t base = (uint64_t)rh * p.num_splits;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 ml = part_ml[base + s];
        if (ml.y == 0.0f) continue;
        float nm = max(mm, ml.x);
        float a0 = metal::precise::exp2(mm - nm);
        float b0 = metal::precise::exp2(ml.x - nm);
        ll = ll * a0 + ml.y * b0;
        oo = oo * a0 + part_o[(base + s) * 128ull + d] * b0;
        mm = nm;
    }
    float gv = (float)q_in[(uint64_t)row * p.in_stride + p.gate_col_off + qh * 128u + d];
    out[(uint64_t)rh * 128ull + d] = (bfloat)((oo / ll) * sigmoid_f32(gv));
}

// Prefill Flash Banded-Sink Attention (BQ=32, BK=16, 4 SGs = 128 threads, exact sink + rel_proj + gate!)
// Single stream (`slot` passed in `num_splits` field, `start_pos` in `rows_start`!).
struct InkFlashParams {
    uint L;
    uint start_pos;    // absolute position of row 0
    uint in_stride;    // 8600 or 6552
    uint gate_col_off;
    uint sink_col_off;
    uint kv_ring;      // 9216 (local) or active_global_ctx (global)
    uint window;       // 1024 (local) or 0 (global)
    uint _pad0;
    uint64_t slot_kv_off; // slot * slot_kv_stride (64-bit, overflow-free up to 1M+ ctx!)
};

// Grid: (ceil(L/32), 48, 1), TG: (128, 1, 1)
kernel void ink_attn_prefill_flash(
    device const bfloat* q        [[buffer(0)]], // [L, 48, 128]
    device const bfloat* r        [[buffer(1)]], // [L, 48, 16]
    device const bfloat* rel_proj [[buffer(2)]], // [16, 1024]
    device const bfloat* k_cache  [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* v_cache  [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [L, in_stride]
    device bfloat* out            [[buffer(6)]], // [L, 48, 128]
    constant InkFlashParams& p    [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int D  = 128;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;

    const int q0 = (int)tgid.x * BQ;
    const int h  = (int)tgid.y;
    const int hk = h / 3;

    const short qid = (short)(lane / 4u);
    const short fm  = (qid & 4) + (short)((lane / 2u) % 4u);
    const short fn  = (qid & 2) * 2 + (short)((lane % 2u) * 2u);
    const int row   = q0 + (int)sg * 8 + fm;
    const bool row_ok = row < (int)p.L;
    const int a_row = (int)p.start_pos + row;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            device const bfloat* qp = q + ((uint64_t)row * 24ull + h) * 128ull + db * 8 + fn;
            qv = float2((float)qp[0], (float)qp[1]);
        }
        Qf[db].thread_elements()[0] = (half)qv.x;
        Qf[db].thread_elements()[1] = (half)qv.y;
    }

    // Load this thread's row's r[16] into 4 float4 registers (paired with transposed rel_proj_t [1024, 16]!)
    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
    if (row_ok) {
        device const bfloat* rp = r + ((uint64_t)row * 24ull + h) * 16ull;
        ulong2 ra = *(device const ulong2*)(rp);
        ulong2 rb = *(device const ulong2*)(rp + 8u);
        r0 = float4(as_type<bfloat4>(ra.x)); r1 = float4(as_type<bfloat4>(ra.y));
        r2 = float4(as_type<bfloat4>(rb.x)); r3 = float4(as_type<bfloat4>(rb.y));
    }

    simdgroup_float8x8 Of[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m = row_ok ? (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + h] * INK_LOG2E : 0.0f;
    float l = 1.0f;

    const int a_first = (int)p.start_pos + q0;
    const int a_last  = (int)p.start_pos + min(q0 + BQ, (int)p.L) - 1;
    const int lo = (p.window > 0u) ? max(0, a_first - (int)p.window + 1) : 0;
    const int k_begin = (lo / BK) * BK;

    device const bfloat* kb = k_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;
    device const bfloat* vb = v_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;

    for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = (int)tid; c < BK * (D / 8); c += 128) {
            int kr = c / (D / 8);
            int col = (c % (D / 8)) * 8;
            int key = k0 + kr;
            uint4 kw = uint4(0), vw = uint4(0);
            if (key <= a_last && key >= lo) {
                uint kidx = (p.window > 0u) ? ((uint)key % p.kv_ring) : (uint)key;
                kw = *(device const uint4*)(kb + (uint64_t)kidx * 128ull + col);
                vw = *(device const uint4*)(vb + (uint64_t)kidx * 128ull + col);
            }
            threadgroup half* kd = Ks + col * LDK + kr;
            threadgroup half* vd = Vs + kr * LDV + col;
            for (int j = 0; j < 4; ++j) {
                kd[(2 * j + 0) * LDK] = (half)as_type<float>(kw[j] << 16);
                kd[(2 * j + 1) * LDK] = (half)as_type<float>(kw[j] & 0xFFFF0000u);
                vd[2 * j + 0] = (half)as_type<float>(vw[j] << 16);
                vd[2 * j + 1] = (half)as_type<float>(vw[j] & 0xFFFF0000u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + (int)sg * 8 >= (int)p.L) continue;

        simdgroup_float8x8 Sf[BK / 8];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            Sf[kb_i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb_i * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb_i], Qf[db], Kt, Sf[kb_i]);
            }
        }

        float rmax = -1e30f;
        bool vis_m[BK / 8][2];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            for (int e = 0; e < 2; ++e) {
                int key = k0 + kb_i * 8 + fn + e;
                int dist = a_row - key;
                bool vis = row_ok && dist >= 0 && (p.window == 0u || dist < (int)p.window);
                vis_m[kb_i][e] = vis;
                float s = Sf[kb_i].thread_elements()[e] * qscale;
                if (vis) {
                    if (dist < (int)INK_RELEXT) {
                        device const bfloat* pt = rel_proj + (uint64_t)dist * 16ull;
                        ulong2 pa = *(device const ulong2*)(pt);
                        ulong2 pb = *(device const ulong2*)(pt + 8u);
                        float bacc = dot(r0, float4(as_type<bfloat4>(pa.x)))
                                   + dot(r1, float4(as_type<bfloat4>(pa.y)))
                                   + dot(r2, float4(as_type<bfloat4>(pb.x)))
                                   + dot(r3, float4(as_type<bfloat4>(pb.y)));
                        s += (float)(bfloat)bacc * INK_LOG2E;
                    }
                    rmax = max(rmax, s);
                } else {
                    s = -1e30f;
                }
                Sf[kb_i].thread_elements()[e] = s;
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float m_new = max(m, rmax);
        float factor = metal::precise::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            for (int e = 0; e < 2; ++e) {
                float pr = vis_m[kb_i][e] ? metal::precise::exp2(Sf[kb_i].thread_elements()[e] - m_new) : 0.0f;
                Pf[kb_i].thread_elements()[e] = (half)pr;
                rsum += pr;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1u);
        rsum += simd_shuffle_xor(rsum, 8u);
        l = l * factor + rsum;
        m = m_new;
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb_i * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb_i], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        float inv = 1.0f / l;
        device bfloat* op = out + ((uint64_t)row * 24ull + h) * 128ull;
        device const bfloat* gp = q_in + (uint64_t)row * p.in_stride + p.gate_col_off + h * 128u;
        for (int db = 0; db < D / 8; ++db) {
            int c0 = db * 8 + fn;
            int c1 = c0 + 1;
            op[c0] = (bfloat)(Of[db].thread_elements()[0] * inv * sigmoid_f32((float)gp[c0]));
            op[c1] = (bfloat)(Of[db].thread_elements()[1] * inv * sigmoid_f32((float)gp[c1]));
        }
    }
}

// Move 37 Wave 5A: Zero-smQ <16 KB (2x Occupancy!) Metal 4.1 NAX Flash Banded-Sink Attention (BQ=32, BK=64, D=128, native BF16!)
// Reads head-major q_hm [24, L, 128] & r_hm [24, L, 16] directly -> 15.4 KB TG mem (< 16 KB -> 2 TGs/core!)
// Grid: (ceil(L/32), 24, 1), TG: (128, 1, 1)
kernel void ink_attn_prefill_flash_nax(
    device bfloat* q              [[buffer(0)]], // [24, L, 128] head-major!
    device const bfloat* r        [[buffer(1)]], // [24, L, 16] head-major!
    device const bfloat* rel_proj [[buffer(2)]], // [1024, 16]
    device bfloat* k_cache        [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device bfloat* v_cache        [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [L, in_stride]
    device bfloat* out            [[buffer(6)]], // [L, 24, 128]
    constant InkFlashParams& p    [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint q0 = tgid.x * 32u;
    const uint h  = tgid.y;
    if (q0 >= p.L || h >= INK_HQ) return;
    const uint q_cnt = min(32u, p.L - q0);
    const uint hk = h / 3u;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    threadgroup float  smS[32][64];    // 8 KB
    threadgroup bfloat smP[32][64];    // 4 KB
    threadgroup bfloat sm_rel[96][16]; // 3 KB -> 15.4 KB total (< 16 KB = 2x occupancy!)
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];

    if (tid < 32u) {
        sm_m[tid] = (tid < q_cnt) ? (float)q_in[(uint64_t)(q0 + tid) * p.in_stride + p.sink_col_off + h] * INK_LOG2E : -INFINITY;
        sm_l[tid] = (tid < q_cnt) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int a_first = (int)p.start_pos + (int)q0;
    const int a_last  = (int)p.start_pos + (int)(q0 + q_cnt) - 1;
    const int lo = (p.window > 0u) ? max(0, a_first - (int)p.window + 1) : 0;
    const int k_begin = (lo / 64) * 64;
    const uint kv_rows = (p.window > 0u) ? p.kv_ring : (uint)(a_last + 1);

    device bfloat* qb = q + (uint64_t)h * p.L * 128ull;
    device const bfloat* rb_h = r + (uint64_t)h * p.L * 16ull;
    device bfloat* kb = k_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;
    device bfloat* vb = v_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qb, dextents<int32_t, 2>(128, (int32_t)p.L));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kb, dextents<int32_t, 2>(128, (int32_t)kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vb, dextents<int32_t, 2>(128, (int32_t)kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)q0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    int k_near_begin = k_begin;
    if (p.window == 0u && a_first >= (int)INK_RELEXT + 64) {
        int k_far_end = ((a_first - (int)INK_RELEXT) / 64) * 64;
        for (int k0 = k_begin; k0 < k_far_end; k0 += 64) {
            auto mK = tK.slice(0, (int32_t)k0);
            auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            opQK.run(mQ, mK, cS);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    auto idx = cS.get_multidimensional_index(i);
                    smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * qscale;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rr = sg; rr < 32u; rr += 4u) {
                if (rr < q_cnt) {
                    uint c0 = lane, c1 = lane + 32u;
                    float s0 = smS[rr][c0], s1 = smS[rr][c1];
                    float rm = simd_max(max(s0, s1));
                    float mo = sm_m[rr], mn = max(mo, rm);
                    float alpha = fast::exp2(mo - mn);
                    float p0 = fast::exp2(s0 - mn);
                    float p1 = fast::exp2(s1 - mn);
                    float ps = simd_sum(p0 + p1);
                    smP[rr][c0] = (bfloat)p0;
                    smP[rr][c1] = (bfloat)p1;
                    if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
                } else {
                    smP[rr][lane] = (bfloat)0.0f;
                    smP[rr][lane + 32u] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[rr] = 1.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
            auto mV = tV.slice(0, (int32_t)k0);
            opPV.run(tP, mV, cO);
        }
        k_near_begin = k_far_end;
    }

    for (int k0 = k_near_begin; k0 <= a_last; k0 += 64) {
        uint ring_k0 = (p.window > 0u) ? ((uint)k0 % p.kv_ring) : (uint)k0;
        auto mK = tK.slice(0, (int32_t)ring_k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * qscale;
            }
        }

        int d_lo = max(0, a_first - (k0 + 63));
        int d_hi = min((int)INK_RELEXT - 1, a_last - k0);
        bool has_rel = (d_lo <= d_hi);
        if (has_rel) {
            uint n_rel2 = (uint)(d_hi - d_lo + 1) * 2u;
            for (uint i = tid; i < n_rel2; i += 128u) {
                uint dr = i >> 1;
                uint dc = (i & 1u) << 3;
                *(threadgroup ulong2*)(&sm_rel[dr][dc]) = *(device const ulong2*)(rel_proj + (uint64_t)(d_lo + (int)dr) * 16ull + dc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            if (rr < q_cnt) {
                int a_row = (int)p.start_pos + (int)(q0 + rr);
                uint c0 = lane, c1 = lane + 32u;
                int dist0 = a_row - (k0 + (int)c0);
                int dist1 = a_row - (k0 + (int)c1);
                bool v0 = (dist0 >= 0) && (p.window == 0u || dist0 < (int)p.window);
                bool v1 = (dist1 >= 0) && (p.window == 0u || dist1 < (int)p.window);
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                if (has_rel) {
                    device const bfloat* rp = rb_h + (uint64_t)(q0 + rr) * 16ull;
                    ulong2 ra = *(device const ulong2*)(rp);
                    ulong2 rb = *(device const ulong2*)(rp + 8u);
                    float4 r0 = float4(as_type<bfloat4>(ra.x)), r1 = float4(as_type<bfloat4>(ra.y));
                    float4 r2 = float4(as_type<bfloat4>(rb.x)), r3 = float4(as_type<bfloat4>(rb.y));
                    if (v0 && dist0 < (int)INK_RELEXT) {
                        uint dr = (uint)(dist0 - d_lo);
                        ulong2 pa = *(threadgroup const ulong2*)(&sm_rel[dr][0]);
                        ulong2 pb = *(threadgroup const ulong2*)(&sm_rel[dr][8]);
                        float b0 = dot(r0, float4(as_type<bfloat4>(pa.x))) + dot(r1, float4(as_type<bfloat4>(pa.y)))
                                 + dot(r2, float4(as_type<bfloat4>(pb.x))) + dot(r3, float4(as_type<bfloat4>(pb.y)));
                        s0 += (float)(bfloat)b0 * INK_LOG2E;
                    }
                    if (v1 && dist1 < (int)INK_RELEXT) {
                        uint dr = (uint)(dist1 - d_lo);
                        ulong2 pa = *(threadgroup const ulong2*)(&sm_rel[dr][0]);
                        ulong2 pb = *(threadgroup const ulong2*)(&sm_rel[dr][8]);
                        float b1 = dot(r0, float4(as_type<bfloat4>(pa.x))) + dot(r1, float4(as_type<bfloat4>(pa.y)))
                                 + dot(r2, float4(as_type<bfloat4>(pb.x))) + dot(r3, float4(as_type<bfloat4>(pb.y)));
                        s1 += (float)(bfloat)b1 * INK_LOG2E;
                    }
                }
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = fast::exp2(mo - mn);
                float p0 = v0 ? fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? fast::exp2(s1 - mn) : 0.0f;
                float ps = simd_sum(p0 + p1);
                smP[rr][c0] = (bfloat)p0;
                smP[rr][c1] = (bfloat)p1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            } else {
                smP[rr][lane] = (bfloat)0.0f;
                smP[rr][lane + 32u] = (bfloat)0.0f;
                if (lane == 0u) sm_alpha[rr] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        auto mV = tV.slice(0, (int32_t)ring_k0);
        opPV.run(tP, mV, cO);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = 1.0f / sm_l[rr];
                float gv = (float)q_in[(uint64_t)(q0 + rr) * p.in_stride + p.gate_col_off + h * 128u + col];
                out[((uint64_t)(q0 + rr) * 24ull + h) * 128ull + col] = (bfloat)(cO[i] * inv_l * sigmoid_f32(gv));
            }
        }
    }
}

// ============================================================================
// 5. BF16 Linear / GEMV (B=1, B=2..8, NAX GEMM for B>=5 & Prefill) + Unembed
// ============================================================================

struct InkGemmParams {
    uint M;
    uint N;
    uint K;
    uint flags; // bit0: softcap30+f32 out (for unembed)
};

// Zero-Spill Compile-Time Template BF16 GEMV (M=1..8):
// M=1..4: 2 rows/SG x 4 SGs = 8 rows/TG (TG=128, 503+ GB/s!); M=5..8: 1 row/SG x 4 SGs = 4 rows/TG (TG=128, 511 GB/s!)
template <uint MB>
inline void gemv_bf16_2r_impl(
    device const bfloat* X, device const bfloat* W, device bfloat* Y,
    constant InkGemmParams& p, uint tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0[MB], a1[MB];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
        float4 w1a = float4(as_type<bfloat4>(wr1.x)), w1b = float4(as_type<bfloat4>(wr1.y));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MB; ++m) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)m * p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[m] += dot(w0a, x0) + dot(w0b, x1);
            a1[m] += dot(w1a, x0) + dot(w1b, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            device bfloat* y = Y + (uint64_t)m * p.N;
            y[r0] = (bfloat)s0;
            if (rb + 1u < p.N) y[r1] = (bfloat)s1;
        }
    }
}

template <uint MB>
inline void gemv_bf16_1r_impl(
    device const bfloat* X, device const bfloat* W, device bfloat* Y,
    constant InkGemmParams& p, uint tgid, uint sg, uint lane
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (r0 >= p.N) return;
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;

    float a0[MB];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) a0[m] = 0.0f;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MB; ++m) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)m * p.K + k);
            a0[m] += dot(w0a, float4(as_type<bfloat4>(xr.x))) + dot(w0b, float4(as_type<bfloat4>(xr.y)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) {
        float s0 = simd_sum(a0[m]);
        if (lane == 0u) Y[(uint64_t)m * p.N + r0] = (bfloat)s0;
    }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1)
kernel void ink_gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    gemv_bf16_2r_impl<1u>(X, W, Y, p, tgid, sg, lane);
}

// Zero-Spill Multi-row BF16 GEMV for M=2..4 (Grid: ceil(N/8), TG: 128)
kernel void ink_gemv_bf16_mb4(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    switch (p.M) {
        case 2u: gemv_bf16_2r_impl<2u>(X, W, Y, p, tgid, sg, lane); break;
        case 3u: gemv_bf16_2r_impl<3u>(X, W, Y, p, tgid, sg, lane); break;
        default: gemv_bf16_2r_impl<4u>(X, W, Y, p, tgid, sg, lane); break;
    }
}

// Zero-Spill Multi-row BF16 GEMV for M=5..8 (Grid: ceil(N/4), TG: 128)
kernel void ink_gemv_bf16_mb58(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    switch (p.M) {
        case 5u: gemv_bf16_1r_impl<5u>(X, W, Y, p, tgid, sg, lane); break;
        case 6u: gemv_bf16_1r_impl<6u>(X, W, Y, p, tgid, sg, lane); break;
        case 7u: gemv_bf16_1r_impl<7u>(X, W, Y, p, tgid, sg, lane); break;
        default: gemv_bf16_1r_impl<8u>(X, W, Y, p, tgid, sg, lane); break;
    }
}

// Metal 4.1 NAX BF16 GEMM (BM=16, BN=64, BK=64, 4 SGs -> great for verify B=5..16!)
// Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m16(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3;         // 0..15
    uint xc = (tid & 7u) << 3;  // 0..56 (8 bf16 = 16B)
    uint wr_base = tid >> 3;    // 0..15
    uint wc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M) {
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        } else {
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        }
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = wr_base + u * 16u;
            if (n0 + wr < p.N) {
                *(threadgroup ulong2*)(&smW[wr][wc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + wc);
            } else {
                *(threadgroup ulong2*)(&smW[wr][wc]) = ulong2(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
            }
        }
    }
}

// Move 37 R3: BM=32 Metal 4.1 NAX BF16 GEMM (BM=32, BN=64, BK=64, 4 SGs -> halves DRAM reads for M=17..64!)
// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[32][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tX(&smX[0][0], extents<int, 64, 32>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 16>(0, 0)), float>();
    auto acc1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    uint r_base = tid >> 3;
    uint c_off  = (tid & 7u) << 3;
    bool has_m1 = (m0 + 16u < p.M);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + r_base < p.M)
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = ulong2(0);
        if (m0 + 16u + r_base < p.M)
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + 16u + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = ulong2(0);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = r_base + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][c_off]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + c_off);
            else
                *(threadgroup ulong2*)(&smW[wr][c_off]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sW  = tW.slice<64, 16>(0, (int)(sg * 16u));
        auto sX0 = tX.slice<64, 16>(0, 0);
        op.run(sX0, sW, acc0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 16>(0, 16);
            op.run(sX1, sW, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto idx = acc0.get_multidimensional_index(i);
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 16u;
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (cc < p.N) {
                if (r0 < p.M) Y[(uint64_t)r0 * p.N + cc] = (bfloat)acc0[i];
                if (r1 < p.M) Y[(uint64_t)r1 * p.N + cc] = (bfloat)acc1[i];
            }
        }
    }
}

// Metal 4.1 Zero-TG-Mem Zero-Barrier Direct-Device NAX BF16 GEMM (BM=128, BN=64, BK=64, 4 SGs!)
// Hits 105-120 TFLOPS on M5 Ultra! Grid: (ceil(N/64), ceil(M/128), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m64(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    bool has_m1 = (m0 + 64u < p.M);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        auto sW = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        auto sX0 = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX0, sW, c0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 64>((int32_t)k0, (int32_t)(m0 + 64u));
            op.run(sX1, sW, c1);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 64u;
            if (cc < p.N) {
                if (r0 < p.M) Y[(uint64_t)r0 * p.N + cc] = (bfloat)c0[i];
                if (r1 < p.M) Y[(uint64_t)r1 * p.N + cc] = (bfloat)c1[i];
            }
        }
    }
}

// Unembed + softcap(30.0) -> F32 logits [1, V] (V = 200058)
// Linear TG mapping (NO 32-way striping -> avoids TLB thrash on 1.84 GB unembed!), 4 SGs x 4 rows = 16 rows/TG
// Grid: (ceil(V/16), 1, 1), TG: (128, 1, 1)
kernel void ink_unembed_softcap_b1(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 16u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        logits[r0] = softcap_f32((float)(bfloat)s0, 30.0f);
        if (rb + 1u < p.N) logits[r1] = softcap_f32((float)(bfloat)s1, 30.0f);
        if (rb + 2u < p.N) logits[r2] = softcap_f32((float)(bfloat)s2, 30.0f);
        if (rb + 3u < p.N) logits[r3] = softcap_f32((float)(bfloat)s3, 30.0f);
    }
}

// Multi-row Unembed NAX (BM=16, BN=64, BK=64) -> F32 softcap30 logits [M, V] (or raw BF16 if flags&2)
// Grid: (ceil(V/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_unembed_softcap_nax(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    uint wr_base = tid >> 3, wc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = wr_base + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][wc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + wc);
            else
                *(threadgroup ulong2*)(&smW[wr][wc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                float v = (p.flags & 2u) ? acc[i] : (float)(bfloat)acc[i];
                logits[(uint64_t)rr * p.N + cc] = (p.flags & 1u) ? softcap_f32(v, 30.0f) : v;
            }
        }
    }
}

// Move 37 R3: BM=32 Unembed NAX (reads 922 MB unembed ONCE for M=17..32 + linear tgid.x = zero TLB thrash!)
// Grid: (ceil(V/64), ceil(M/32), 1), TG: (128, 1, 1)
kernel void ink_unembed_softcap_nax_m32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[32][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tX(&smX[0][0], extents<int, 64, 32>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 16>(0, 0)), float>();
    auto acc1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    uint r_base = tid >> 3, c_off = (tid & 7u) << 3;
    bool has_m1 = (m0 + 16u < p.M);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + r_base < p.M)
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = ulong2(0);
        if (m0 + 16u + r_base < p.M)
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + 16u + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = ulong2(0);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = r_base + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][c_off]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + c_off);
            else
                *(threadgroup ulong2*)(&smW[wr][c_off]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sW  = tW.slice<64, 16>(0, (int)(sg * 16u));
        auto sX0 = tX.slice<64, 16>(0, 0);
        op.run(sX0, sW, acc0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 16>(0, 16);
            op.run(sX1, sW, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto idx = acc0.get_multidimensional_index(i);
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 16u;
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (cc < p.N) {
                if (r0 < p.M) {
                    float v = (p.flags & 2u) ? acc0[i] : (float)(bfloat)acc0[i];
                    logits[(uint64_t)r0 * p.N + cc] = (p.flags & 1u) ? softcap_f32(v, 30.0f) : v;
                }
                if (r1 < p.M) {
                    float v = (p.flags & 2u) ? acc1[i] : (float)(bfloat)acc1[i];
                    logits[(uint64_t)r1 * p.N + cc] = (p.flags & 1u) ? softcap_f32(v, 30.0f) : v;
                }
            }
        }
    }
}

// Fast multi-TG BF16 -> F32 GEMV for B=1..4 (used by 384-expert router: 48 TGs across all 80 GPU cores!)
// Grid: (ceil(N/8), 1, 1), TG: (64, 1, 1)
kernel void ink_gemv_bf16_to_f32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* Y           [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    for (uint m0 = 0u; m0 < p.M; m0 += 4u) {
        uint mc = min(4u, p.M - m0);
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0}, a2[4] = {0,0,0,0}, a3[4] = {0,0,0,0};
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            ulong2 wr0 = *(device const ulong2*)(w0 + k);
            ulong2 wr1 = *(device const ulong2*)(w1 + k);
            ulong2 wr2 = *(device const ulong2*)(w2 + k);
            ulong2 wr3 = *(device const ulong2*)(w3 + k);
            float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
            float4 w1a = float4(as_type<bfloat4>(wr1.x)), w1b = float4(as_type<bfloat4>(wr1.y));
            float4 w2a = float4(as_type<bfloat4>(wr2.x)), w2b = float4(as_type<bfloat4>(wr2.y));
            float4 w3a = float4(as_type<bfloat4>(wr3.x)), w3b = float4(as_type<bfloat4>(wr3.y));
            for (uint m = 0u; m < mc; ++m) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)(m0 + m) * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[m] += dot(w0a, x0) + dot(w0b, x1);
                a1[m] += dot(w1a, x0) + dot(w1b, x1);
                a2[m] += dot(w2a, x0) + dot(w2b, x1);
                a3[m] += dot(w3a, x0) + dot(w3b, x1);
            }
        }
        for (uint m = 0u; m < mc; ++m) {
            float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
            if (lane == 0u) {
                device float* y = Y + (uint64_t)(m0 + m) * p.N;
                y[r0] = s0;
                if (rb + 1u < p.N) y[r1] = s1;
                if (rb + 2u < p.N) y[r2] = s2;
                if (rb + 3u < p.N) y[r3] = s3;
            }
        }
    }
}

struct InkRouteParams {
    uint M;
    uint H;
    uint E;     // 384
    uint top_k; // 8
    float route_scale; // 8.0
};

// Fast 1-warp top-8 selection over precomputed router logits [M, 128] F32!
// Grid: (M, 1, 1), TG: (32, 1, 1)
kernel void ink_router_select_topk8(
    device const float* logits [[buffer(0)]], // [M, 128]
    device const float* bias   [[buffer(1)]], // [128]
    device uint* out_ids       [[buffer(2)]], // [M, 8]
    device float* out_weights  [[buffer(3)]], // [M, 8]
    constant InkRouteParams& p [[buffer(4)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    device const float* lr = logits + (uint64_t)row * 128ull;
    float k_loc[4], s_loc[4];
    for (uint j = 0u; j < 4u; ++j) {
        uint e = lane + j * 32u;
        float sc = sigmoid_f32(lr[e]);
        s_loc[j] = sc;
        k_loc[j] = sc + bias[e];
    }
    uint chosen[8];
    float picked[8];
    float total = 0.0f;
    for (uint t = 0u; t < 8u; ++t) {
        float best = -INFINITY;
        uint bj = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
        sv = simd_sum(sv);
        if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
        chosen[t] = win;
        picked[t] = sv;
        total += sv;
    }
    if (lane == 0u) {
        float norm = p.route_scale / (total + 1e-20f);
        for (uint t = 0u; t < 8u; ++t) {
            out_ids[row * 8u + t] = chosen[t];
            out_weights[row * 8u + t] = picked[t] * norm;
        }
    }
}

// Metal 4.1 NAX BF16 GEMM (BM=16, BN=32, BK=64, 4 SGs -> 8 KB smW -> 2x occupancy at B=5..16!)
// Grid: (ceil(N/32), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m16_n32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 2u; ++u) {
            uint wr = xr + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][xc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + xc);
            else
                *(threadgroup ulong2*)(&smW[wr][xc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
        }
    }
}

struct InkArgmaxParams {
    uint M;
    uint V;
};

// Fast 1-pass GPU argmax per row -> out_ids[M]
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_argmax_f32(
    device const float* logits  [[buffer(0)]],
    device uint* out_ids        [[buffer(1)]],
    constant InkArgmaxParams& p [[buffer(2)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    device const float* lr = logits + (uint64_t)row * p.V;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint oi  = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        out_ids[row] = bi;
    }
}

// Move 37 R3: BM=32 Split-K Metal 4.1 NAX BF16 GEMM (BM=32, BN=32, BK=64, 8 KB TG mem -> halves o_proj & router DRAM reads at M=17..32!)
// Writes FP32 partial [SK, M, N]. Grid: (ceil(N/32), SK, ceil(M/32)), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_sk_m32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* partial     [[buffer(2)]], // [SK, M, N]
    constant InkGemmParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y;
    uint SK = p.flags;
    uint m0 = tgid.z * 32u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint k_chunks = p.K >> 6;
    uint c_per = (k_chunks + SK - 1u) / SK;
    uint k_start = sk * c_per * 64u;
    uint k_end   = min(p.K, (sk + 1u) * c_per * 64u);

    threadgroup bfloat smX[32][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tX(&smX[0][0], extents<int, 64, 32>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 8>(0, 0)), float>();
    auto acc1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                      decltype(tW.slice<64, 8>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    uint r_base = tid >> 3, c_off = (tid & 7u) << 3;
    bool has_m1 = (m0 + 16u < p.M);

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (m0 + r_base < p.M)
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[r_base][c_off]) = ulong2(0);
        if (m0 + 16u + r_base < p.M)
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = *(device const ulong2*)(X + (uint64_t)(m0 + 16u + r_base) * p.K + k0 + c_off);
        else
            *(threadgroup ulong2*)(&smX[16u + r_base][c_off]) = ulong2(0);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            uint wr = r_base + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][c_off]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + c_off);
            else
                *(threadgroup ulong2*)(&smW[wr][c_off]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sW  = tW.slice<64, 8>(0, (int)(sg * 8u));
        auto sX0 = tX.slice<64, 16>(0, 0);
        op.run(sX0, sW, acc0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 16>(0, 16);
            op.run(sX1, sW, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    for (int i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto idx = acc0.get_multidimensional_index(i);
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 16u;
            uint cc = n0 + sg * 8u + (uint)idx[0];
            if (cc < p.N) {
                if (r0 < p.M) partial[sk_off + (uint64_t)r0 * p.N + cc] = acc0[i];
                if (r1 < p.M) partial[sk_off + (uint64_t)r1 * p.N + cc] = acc1[i];
            }
        }
    }
}

// Split-K Metal 4.1 NAX BF16 GEMM (BM=16, BN=32, BK=64, 4 SGs, SK=p.flags -> eliminates wave-tail & saturates 80 cores on small N!)
// Writes FP32 partial [SK, M, N]. Grid: (ceil(N/32), SK, ceil(M/16)), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_sk(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* partial     [[buffer(2)]], // [SK, M, N]
    constant InkGemmParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y;
    uint SK = p.flags;
    uint m0 = tgid.z * 16u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint k_chunks = p.K >> 6; // K / 64
    uint c_per = (k_chunks + SK - 1u) / SK;
    uint k_start = (sk * c_per) << 6;
    uint k_end   = min(p.K, ((sk + 1u) * c_per) << 6);

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 2u; ++u) {
            uint wr = xr + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][xc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + xc);
            else
                *(threadgroup ulong2*)(&smW[wr][xc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) partial[sk_off + (uint64_t)rr * p.N + cc] = acc[i];
        }
    }
}

// Split-K reduce -> BF16 (flags==0) or F32 (flags==1), SK passed in p.K!
// Grid: (ceil(M*N/256), 1, 1), TG: (256, 1, 1)
kernel void ink_sk_reduce(
    device const float* partial [[buffer(0)]],
    device uchar* out_raw       [[buffer(1)]],
    constant InkGemmParams& p   [[buffer(2)]],
    uint i                      [[thread_position_in_grid]]
) {
    uint total = p.M * p.N;
    if (i >= total) return;
    float s = 0.0f;
    for (uint sk = 0u; sk < p.K; ++sk) s += partial[(uint64_t)sk * total + i];
    if (p.flags & 1u) ((device float*)out_raw)[i] = s;
    else              ((device bfloat*)out_raw)[i] = (bfloat)s;
}

// Fused Split-K Router Reduce + Top-8 Select + Compact Active-Expert Bucket Builder (M <= 16)!
// Kills 2 dispatches + 2 full-GPU barriers per layer on verify!
// Grid: (1, 1, 1), TG: (256, 1, 1)
struct InkFusedRouteBucketParams {
    uint M;
    uint SK;          // 1 if logits already reduced, >1 to reduce partial[SK, M, 384]
    uint grid_x_gu;
    uint grid_x_down;
    float route_scale;
};

kernel void ink_router_select_and_buckets(
    device const float* partial     [[buffer(0)]], // [SK, M, 128]
    device const float* bias        [[buffer(1)]], // [128]
    device uint* out_ids            [[buffer(2)]], // [M, 8]
    device float* out_weights       [[buffer(3)]], // [M, 8]
    device uint* offsets            [[buffer(4)]], // [129 + 128]
    device uint* sorted_routes      [[buffer(5)]], // [M * 8]
    device uint* indirect_gu        [[buffer(6)]], // [3]
    device uint* indirect_down      [[buffer(7)]], // [3]
    constant InkFusedRouteBucketParams& p [[buffer(8)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup uint sm_ids[32u * 8u];
    uint stride = p.M * 128u;
    for (uint row = sg; row < p.M; row += 8u) {
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            float lv = 0.0f;
            for (uint sk = 0u; sk < p.SK; ++sk) lv += partial[(uint64_t)sk * stride + row * 128u + e];
            float sc = sigmoid_f32(lv);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                sm_ids[row * 8u + t] = chosen[t];
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }

    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_routes = p.M * 8u;
    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_act = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            if (c > 0u) { offsets[129u + n_act] = e; n_act++; }
            acc += c;
        }
        offsets[128u] = acc;
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_act;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_act; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 6. Router Top-8 (128 Experts) + Compact Bucket Builder
// ============================================================================

kernel void ink_router_topk8_128(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]], // [128, H]
    device const float* bias   [[buffer(2)]], // [128]
    device uint* out_ids       [[buffer(3)]], // [M, 8]
    device float* out_weights  [[buffer(4)]], // [M, 8]
    constant InkRouteParams& p [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    threadgroup float scores[128];
    threadgroup float keys[128];
    threadgroup bfloat x_tg[INK_H];
    for (uint d = tid * 8u; d < INK_H; d += 128u * 8u) {
        *(threadgroup ulong2*)(x_tg + d) = *(device const ulong2*)(X + (uint64_t)row * INK_H + d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint eb = sg * 32u; eb < (sg + 1u) * 32u; eb += 4u) {
        device const bfloat* w0 = W + (uint64_t)(eb + 0u) * INK_H;
        device const bfloat* w1 = W + (uint64_t)(eb + 1u) * INK_H;
        device const bfloat* w2 = W + (uint64_t)(eb + 2u) * INK_H;
        device const bfloat* w3 = W + (uint64_t)(eb + 3u) * INK_H;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = lane * 8u; k < INK_H; k += 256u) {
            ulong2 xr = *(threadgroup const ulong2*)(x_tg + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            ulong2 wr0 = *(device const ulong2*)(w0 + k);
            ulong2 wr1 = *(device const ulong2*)(w1 + k);
            ulong2 wr2 = *(device const ulong2*)(w2 + k);
            ulong2 wr3 = *(device const ulong2*)(w3 + k);
            a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
            a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (lane == 0u) {
            float sc0 = sigmoid_f32(s0), sc1 = sigmoid_f32(s1), sc2 = sigmoid_f32(s2), sc3 = sigmoid_f32(s3);
            scores[eb + 0u] = sc0; keys[eb + 0u] = sc0 + bias[eb + 0u];
            scores[eb + 1u] = sc1; keys[eb + 1u] = sc1 + bias[eb + 1u];
            scores[eb + 2u] = sc2; keys[eb + 2u] = sc2 + bias[eb + 2u];
            scores[eb + 3u] = sc3; keys[eb + 3u] = sc3 + bias[eb + 3u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            k_loc[j] = keys[e];
            s_loc[j] = scores[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }
}

struct InkBucketParams {
    uint num_routes;
    uint num_experts;
    uint grid_x_gu;
    uint grid_x_down;
};

kernel void ink_moe_build_buckets(
    device const uint* inds         [[buffer(0)]],
    device uint* offsets            [[buffer(1)]], // [129 + 128]
    device uint* sorted_routes      [[buffer(2)]],
    device uint* indirect_gu        [[buffer(3)]],
    device uint* indirect_down      [[buffer(4)]],
    constant InkBucketParams& p     [[buffer(5)]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_act = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            if (c > 0u) { offsets[129u + n_act] = e; n_act++; }
            acc += c;
        }
        offsets[128u] = acc;
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_act;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_act; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 7. MoE Experts: NVFP4 (L0..39) & MXFP8 (L40..47) — B=1 & Grouped Multi-Token
// ============================================================================

struct InkMoeParams {
    uint M;
    uint N;     // 2304 for gu, 4608 for down
    uint K;     // 4608 for gu, 2304 for down
    uint top_k; // 8
};

inline bfloat ink_softcap_swiglu(float g_raw, float u_raw) {
    float g = (float)(bfloat)g_raw;
    float u = (float)(bfloat)u_raw;
    return (bfloat)(softcap_f32(g, 4.0f) * sigmoid_f32(g) * softcap_f32(u, 25.0f));
}

// --- NVFP4 B=1 Gate+Up (uint4 16B burst loads + 2 pairs/SG, tg=64 -> saturates 900+ GB/s!) ---
// Grid: (ceil(N/4), M * 8, 1), TG: (128, 1, 1) -> 4 SGs x 1 (gate,up) pair/SG (low reg pressure -> peak occupancy!)
kernel void ink_moe_gu_nvfp4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w13    [[buffer(2)]], // [384, 4608, 2304]
    device const uchar* s13    [[buffer(3)]], // [384, 4608, 288] F8_E4M3
    device const float* phi13  [[buffer(4)]], // [384] precomputed amax/denom
    device bfloat* mid         [[buffer(5)]], // [M*8, 2304]
    constant InkMoeParams& p   [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint route = tgid.y;
    if (j >= p.N || route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t base_r = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * kb;
    device const uchar* uw = gw + kb;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;
    device const bfloat* xp = X + (uint64_t)tok * p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 vg = *(device const uint2*)(gw + off);
        uint2 vu = *(device const uint2*)(uw + off);
        ulong2 xr0 = *(device const ulong2*)(xp + k);
        ulong2 xr1 = *(device const ulong2*)(xp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4_pair(vg.x, x0, x1) + nvfp4_dot8_f4_pair(vg.y, x2, x3), (float)fp8_e4m3_to_half(gs[g]), g_acc);
        u_acc = fma(nvfp4_dot8_f4_pair(vu.x, x0, x1) + nvfp4_dot8_f4_pair(vu.y, x2, x3), (float)fp8_e4m3_to_half(us[g]), u_acc);
    }
    float phi = phi13[e];
    float gv = simd_sum(g_acc) * phi;
    float uv = simd_sum(u_acc) * phi;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// --- NVFP4 B=1 Down (4 SGs x 2 rows/SG, tg=128 -> 2x occupancy!) ---
// Grid: (ceil(N/8), M * 8, 1), TG: (128, 1, 1) -> 4 SGs x 2 rows/SG
kernel void ink_moe_down_nvfp4_b1(
    device const bfloat* mid   [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w2     [[buffer(2)]],
    device const uchar* s2     [[buffer(3)]],
    device const float* phi2   [[buffer(4)]],
    device bfloat* down_out    [[buffer(5)]], // [M*8, 2304]
    constant InkMoeParams& p   [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint route = tgid.y;
    if (rb >= p.N || route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)route * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v0 = *(device const uint2*)(d0 + off), v1 = *(device const uint2*)(d1 + off);
        ulong2 xr0 = *(device const ulong2*)(mp + k), xr1 = *(device const ulong2*)(mp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        a0 = fma(nvfp4_dot8_f4_pair(v0.x, x0, x1) + nvfp4_dot8_f4_pair(v0.y, x2, x3), (float)fp8_e4m3_to_half(sc0[g]), a0);
        a1 = fma(nvfp4_dot8_f4_pair(v1.x, x0, x1) + nvfp4_dot8_f4_pair(v1.y, x2, x3), (float)fp8_e4m3_to_half(sc1[g]), a1);
    }
    float phi = phi2[e];
    float o0 = simd_sum(a0) * phi, o1 = simd_sum(a1) * phi;
    if (lane == 0u) {
        device bfloat* dst = down_out + (uint64_t)route * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// --- Unpack-Once Zero-Spill NVFP4 Grouped Multi-Token Gate+Up (CNT=1..8, 1 pair/SG x 4 SGs, TG=128!) ---
template <uint CNT>
inline void moe_gu_nv_chunk(
    uint base, uint j, uint lane, float phi,
    device const bfloat* X, device const uint* sorted_routes,
    device const uchar* gw, device const uchar* uw,
    device const uchar* gs, device const uchar* us,
    device bfloat* mid, constant InkMoeParams& p)
{
    uint routes[CNT], toks[CNT];
    float ga[CNT], ua[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        toks[i] = routes[i] / p.top_k;
        ga[i] = 0.0f; ua[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 vg = *(device const uint2*)(gw + off);
        uint2 vu = *(device const uint2*)(uw + off);
        half scg = fp8_e4m3_to_half(gs[g]);
        half scu = fp8_e4m3_to_half(us[g]);
        {
            uchar4 bg = as_type<uchar4>(vg.x), bu = as_type<uchar4>(vu.x);
            half4 wg0 = half4(FP4_PAIR_H[bg.x], FP4_PAIR_H[bg.y]) * scg;
            half4 wg1 = half4(FP4_PAIR_H[bg.z], FP4_PAIR_H[bg.w]) * scg;
            half4 wu0 = half4(FP4_PAIR_H[bu.x], FP4_PAIR_H[bu.y]) * scu;
            half4 wu1 = half4(FP4_PAIR_H[bu.z], FP4_PAIR_H[bu.w]) * scu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                ua[i] += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
        }
        {
            uchar4 bg = as_type<uchar4>(vg.y), bu = as_type<uchar4>(vu.y);
            half4 wg0 = half4(FP4_PAIR_H[bg.x], FP4_PAIR_H[bg.y]) * scg;
            half4 wg1 = half4(FP4_PAIR_H[bg.z], FP4_PAIR_H[bg.w]) * scg;
            half4 wu0 = half4(FP4_PAIR_H[bu.x], FP4_PAIR_H[bu.y]) * scu;
            half4 wu1 = half4(FP4_PAIR_H[bu.z], FP4_PAIR_H[bu.w]) * scu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                ua[i] += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float gv = simd_sum(ga[i]) * phi, uv = simd_sum(ua[i]) * phi;
        if (lane == 0u) mid[(uint64_t)routes[i] * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// Grid (indirect): (ceil(N/4), num_active_experts, 1), TG: (128, 1, 1) -> unpack-once zero-spill CNT=1..8!
kernel void ink_moe_gu_nvfp4_grouped(
    device const bfloat* X           [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device bfloat* mid               [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[129u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (j >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t base_r = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * kb;
    device const uchar* uw = gw + kb;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;
    float phi = phi13[e];

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        switch (cnt) {
            case 8u: moe_gu_nv_chunk<8>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 7u: moe_gu_nv_chunk<7>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 6u: moe_gu_nv_chunk<6>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 5u: moe_gu_nv_chunk<5>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 4u: moe_gu_nv_chunk<4>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 3u: moe_gu_nv_chunk<3>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 2u: moe_gu_nv_chunk<2>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            default: moe_gu_nv_chunk<1>(base, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        }
    }
}

// --- Unpack-Once Zero-Spill NVFP4 Grouped Multi-Token Down (CNT=1..8, 2 rows/SG x 4 SGs, TG=128!) ---
template <uint CNT>
inline void moe_dn_nv_chunk(
    uint base, uint rb, uint r0, uint r1, uint lane, float phi,
    device const bfloat* mid, device const uint* sorted_routes,
    device const uchar* d0, device const uchar* d1,
    device const uchar* sc0, device const uchar* sc1,
    device bfloat* down_out, constant InkMoeParams& p)
{
    uint routes[CNT];
    float a0[CNT], a1[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        a0[i] = 0.0f; a1[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v0 = *(device const uint2*)(d0 + off);
        uint2 v1 = *(device const uint2*)(d1 + off);
        half s0 = fp8_e4m3_to_half(sc0[g]), s1 = fp8_e4m3_to_half(sc1[g]);
        {
            uchar4 b0 = as_type<uchar4>(v0.x), b1 = as_type<uchar4>(v1.x);
            half4 w0a = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * s0;
            half4 w0b = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * s0;
            half4 w1a = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * s1;
            half4 w1b = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * s1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(float4(w0a), x0) + dot(float4(w0b), x1);
                a1[i] += dot(float4(w1a), x0) + dot(float4(w1b), x1);
            }
        }
        {
            uchar4 b0 = as_type<uchar4>(v0.y), b1 = as_type<uchar4>(v1.y);
            half4 w0a = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * s0;
            half4 w0b = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * s0;
            half4 w1a = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * s1;
            half4 w1b = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * s1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(float4(w0a), x0) + dot(float4(w0b), x1);
                a1[i] += dot(float4(w1a), x0) + dot(float4(w1b), x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float o0 = simd_sum(a0[i]) * phi, o1 = simd_sum(a1[i]) * phi;
        if (lane == 0u) {
            device bfloat* dst = down_out + (uint64_t)routes[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
    }
}

// Grid (indirect): (ceil(N/8), num_active_experts, 1), TG: (128, 1, 1) -> unpack-once zero-spill CNT=1..8!
kernel void ink_moe_down_nvfp4_grouped(
    device const bfloat* mid         [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[129u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    float phi = phi2[e];

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        switch (cnt) {
            case 8u: moe_dn_nv_chunk<8>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 7u: moe_dn_nv_chunk<7>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 6u: moe_dn_nv_chunk<6>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 5u: moe_dn_nv_chunk<5>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 4u: moe_dn_nv_chunk<4>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 3u: moe_dn_nv_chunk<3>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 2u: moe_dn_nv_chunk<2>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            default: moe_dn_nv_chunk<1>(base, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        }
    }
}

// --- MXFP8 Helper: dot product of 32 E4M3 weights with 32 BF16 activations (scaled by 2^-8) ---
inline float mxfp8_dot16_u4(uint4 w4, device const bfloat* x) {
    ulong2 xr0 = *(device const ulong2*)(x);
    ulong2 xr1 = *(device const ulong2*)(x + 8u);
    float s = dot(fp8x4_e4m3_scaled_2m8(w4.x), float4(as_type<bfloat4>(xr0.x)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.y), float4(as_type<bfloat4>(xr0.y)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.z), float4(as_type<bfloat4>(xr1.x)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.w), float4(as_type<bfloat4>(xr1.y)));
    return s;
}

// --- MXFP8 B=1 Gate+Up (L40..47: [384, 4608, 4608] F8_E4M3, scales [384, 4608, 144] UE8M0) ---
// Grid: (ceil(N/4), M * 8, 1), TG: (128, 1, 1)
kernel void ink_moe_gu_mxfp8_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w13    [[buffer(2)]],
    device const uchar* s13    [[buffer(3)]],
    device bfloat* mid         [[buffer(4)]],
    constant InkMoeParams& p   [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint route = tgid.y;
    if (j >= p.N || route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint64_t row_g = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + row_g * p.K;
    device const uchar* uw = gw + p.K;
    device const uchar* gs = s13 + row_g * kg;
    device const uchar* us = gs + kg;
    device const bfloat* xp = X + (uint64_t)tok * p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    // Block size = 32; 32 lanes x 32 dims = 1024 dims per iter!
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 gw0 = *(device const uint4*)(gw + k);
        uint4 gw1 = *(device const uint4*)(gw + k + 16u);
        uint4 uw0 = *(device const uint4*)(uw + k);
        uint4 uw1 = *(device const uint4*)(uw + k + 16u);
        float gsc = ue8m0_to_float_x256(gs[g]);
        float usc = ue8m0_to_float_x256(us[g]);
        g_acc = fma(mxfp8_dot16_u4(gw0, xp + k) + mxfp8_dot16_u4(gw1, xp + k + 16u), gsc, g_acc);
        u_acc = fma(mxfp8_dot16_u4(uw0, xp + k) + mxfp8_dot16_u4(uw1, xp + k + 16u), usc, u_acc);
    }
    float gv = simd_sum(g_acc);
    float uv = simd_sum(u_acc);
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// --- MXFP8 B=1 Down (4 SGs x 2 rows/SG, tg=128 -> 2x occupancy!) ---
// Grid: (ceil(N/8), M * 8, 1), TG: (128, 1, 1)
kernel void ink_moe_down_mxfp8_b1(
    device const bfloat* mid   [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w2     [[buffer(2)]],
    device const uchar* s2     [[buffer(3)]],
    device bfloat* down_out    [[buffer(4)]],
    constant InkMoeParams& p   [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint route = tgid.y;
    if (rb >= p.N || route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * p.K;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * p.K;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)route * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 v0a = *(device const uint4*)(d0 + k), v0b = *(device const uint4*)(d0 + k + 16u);
        uint4 v1a = *(device const uint4*)(d1 + k), v1b = *(device const uint4*)(d1 + k + 16u);
        a0 = fma(mxfp8_dot16_u4(v0a, mp + k) + mxfp8_dot16_u4(v0b, mp + k + 16u), ue8m0_to_float_x256(sc0[g]), a0);
        a1 = fma(mxfp8_dot16_u4(v1a, mp + k) + mxfp8_dot16_u4(v1b, mp + k + 16u), ue8m0_to_float_x256(sc1[g]), a1);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = down_out + (uint64_t)route * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// --- Unpack-Once Zero-Spill MXFP8 Grouped Multi-Token Gate+Up (CNT=1..8, 1 pair/SG x 4 SGs, TG=128!) ---
template <uint CNT>
inline void moe_gu_mx_chunk(
    uint base, uint j, uint lane,
    device const bfloat* X, device const uint* sorted_routes,
    device const uchar* gw, device const uchar* uw,
    device const uchar* gs, device const uchar* us,
    device bfloat* mid, constant InkMoeParams& p)
{
    uint routes[CNT], toks[CNT];
    float ga[CNT], ua[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        toks[i] = routes[i] / p.top_k;
        ga[i] = 0.0f; ua[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 vg = *(device const uint4*)(gw + k);
        uint4 vu = *(device const uint4*)(uw + k);
        float fg = ue8m0_to_float_x256(gs[g]), fu = ue8m0_to_float_x256(us[g]);
        {
            float4 wg0 = fp8x4_e4m3_scaled_2m8(vg.x) * fg, wg1 = fp8x4_e4m3_scaled_2m8(vg.y) * fg;
            float4 wu0 = fp8x4_e4m3_scaled_2m8(vu.x) * fu, wu1 = fp8x4_e4m3_scaled_2m8(vu.y) * fu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(wg0, x0) + dot(wg1, x1);
                ua[i] += dot(wu0, x0) + dot(wu1, x1);
            }
        }
        {
            float4 wg0 = fp8x4_e4m3_scaled_2m8(vg.z) * fg, wg1 = fp8x4_e4m3_scaled_2m8(vg.w) * fg;
            float4 wu0 = fp8x4_e4m3_scaled_2m8(vu.z) * fu, wu1 = fp8x4_e4m3_scaled_2m8(vu.w) * fu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(wg0, x0) + dot(wg1, x1);
                ua[i] += dot(wu0, x0) + dot(wu1, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float gv = simd_sum(ga[i]), uv = simd_sum(ua[i]);
        if (lane == 0u) mid[(uint64_t)routes[i] * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// Grid (indirect): (ceil(N/4), num_active_experts, 1), TG: (128, 1, 1) -> unpack-once zero-spill CNT=1..8!
kernel void ink_moe_gu_mxfp8_grouped(
    device const bfloat* X           [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid               [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[129u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (j >= p.N) return;

    uint64_t kg = p.K >> 5;
    uint64_t base_r = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * p.K;
    device const uchar* uw = gw + p.K;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        switch (cnt) {
            case 8u: moe_gu_mx_chunk<8>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 7u: moe_gu_mx_chunk<7>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 6u: moe_gu_mx_chunk<6>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 5u: moe_gu_mx_chunk<5>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 4u: moe_gu_mx_chunk<4>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 3u: moe_gu_mx_chunk<3>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            case 2u: moe_gu_mx_chunk<2>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
            default: moe_gu_mx_chunk<1>(base, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        }
    }
}

// --- Unpack-Once Zero-Spill MXFP8 Grouped Multi-Token Down (CNT=1..8, 2 rows/SG x 4 SGs, TG=128!) ---
template <uint CNT>
inline void moe_dn_mx_chunk(
    uint base, uint rb, uint r0, uint r1, uint lane,
    device const bfloat* mid, device const uint* sorted_routes,
    device const uchar* d0, device const uchar* d1,
    device const uchar* sc0, device const uchar* sc1,
    device bfloat* down_out, constant InkMoeParams& p)
{
    uint routes[CNT];
    float a0[CNT], a1[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        a0[i] = 0.0f; a1[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 5;
        uint4 v0 = *(device const uint4*)(d0 + k);
        uint4 v1 = *(device const uint4*)(d1 + k);
        float f0 = ue8m0_to_float_x256(sc0[g]), f1 = ue8m0_to_float_x256(sc1[g]);
        {
            float4 w0a = fp8x4_e4m3_scaled_2m8(v0.x) * f0, w0b = fp8x4_e4m3_scaled_2m8(v0.y) * f0;
            float4 w1a = fp8x4_e4m3_scaled_2m8(v1.x) * f1, w1b = fp8x4_e4m3_scaled_2m8(v1.y) * f1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
        {
            float4 w0a = fp8x4_e4m3_scaled_2m8(v0.z) * f0, w0b = fp8x4_e4m3_scaled_2m8(v0.w) * f0;
            float4 w1a = fp8x4_e4m3_scaled_2m8(v1.z) * f1, w1b = fp8x4_e4m3_scaled_2m8(v1.w) * f1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = down_out + (uint64_t)routes[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
    }
}

// Grid (indirect): (ceil(N/8), num_active_experts, 1), TG: (128, 1, 1) -> unpack-once zero-spill CNT=1..8!
kernel void ink_moe_down_mxfp8_grouped(
    device const bfloat* mid         [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[129u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kg = p.K >> 5;
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * p.K;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * p.K;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;

    for (uint base = start; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        switch (cnt) {
            case 8u: moe_dn_mx_chunk<8>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 7u: moe_dn_mx_chunk<7>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 6u: moe_dn_mx_chunk<6>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 5u: moe_dn_mx_chunk<5>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 4u: moe_dn_mx_chunk<4>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 3u: moe_dn_mx_chunk<3>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            case 2u: moe_dn_mx_chunk<2>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
            default: moe_dn_mx_chunk<1>(base, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        }
    }
}

// Weighted top-8 combine -> F32 [M, 4608]
// Grid: (ceil(4608/256), M, 1), TG: (256, 1, 1)
kernel void ink_moe_combine_f32(
    device const bfloat* down_out [[buffer(0)]], // [M*8, 4608]
    device const float* weights   [[buffer(1)]], // [M*8]
    device float* out             [[buffer(2)]], // [M, 4608]
    constant InkMoeParams& p      [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 256u + tid;
    uint m = tgid.y;
    if (d >= p.N || m >= p.M) return;
    float acc = 0.0f;
    uint base = m * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += (float)down_out[(uint64_t)(base + k) * p.N + d] * weights[base + k];
    }
    out[(uint64_t)m * p.N + d] = acc;
}

// Fused MoE top-8 combine + MLP short_conv + F32 residual add -> BF16 h_buf!
// Eliminates 48 dispatches, 48 full-GPU barriers, and 48 moe_out_f32 DRAM roundtrips per token!
// Grid: (ceil(H/64), n_slots, 1), TG: (64, 1, 1) -> 72 TGs (90% of 80 cores!)
kernel void ink_moe_combine_mlp_sconv(
    device const bfloat* down_out [[buffer(0)]], // [n_slots * rows_per_slot * 8, 4608]
    device const float* weights   [[buffer(1)]], // [n_slots * rows_per_slot * 8]
    device const bfloat* conv_w   [[buffer(2)]], // [4608, 4]
    device float* state           [[buffer(3)]], // [n_slots, 3, 4608]
    device const float* res_in    [[buffer(4)]], // [n_slots * rows_per_slot, 4608] F32
    device bfloat* h_out          [[buffer(5)]], // [n_slots * rows_per_slot, 4608] BF16
    device float* xp_out          [[buffer(6)]], // [n_slots, 3 + L, 4608] if save_xp
    constant InkConvParams& p     [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool save_xp = (p.flags & 16u) != 0u;
    const bool tree_mode = (p.flags & 64u) != 0u;
    float w0 = (float)conv_w[c * 4u + 0u];
    float w1 = (float)conv_w[c * 4u + 1u];
    float w2 = (float)conv_w[c * 4u + 2u];
    float w3 = (float)conv_w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint t = 0u; t < row_cnt; ++t) {
        if (tree_mode && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
            s0 = a0; s1 = a1; s2 = a2;
        }
        uint row = row_base + t;
        float m_acc = 0.0f;
        uint rbase = row * 8u;
        for (uint k = 0u; k < 8u; ++k) {
            m_acc += (float)down_out[(uint64_t)(rbase + k) * p.C + c] * weights[rbase + k];
        }
        float own = (float)(bfloat)m_acc;
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * own;
        float conv = (float)(bfloat)acc;
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        h_out[(uint64_t)row * p.C + c] = (bfloat)(res_in[(uint64_t)row * p.C + c] + o);

        s0 = s1; s1 = s2; s2 = own;
        if (tree_mode && t == 0u) { a0 = s0; a1 = s1; a2 = s2; }
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// ============================================================================
// 7B. Prefill Metal 4.1 NAX Grouped MoE (NVFP4 & MXFP8, 16x64 NAX tiles!)
// ============================================================================

struct InkNaxTile {
    uint expert;
    uint start;
    uint count;
};

struct InkNaxBucketParams {
    uint num_routes;
    uint grid_x_gu;   // ceil(4608 / 64) = 72 (32 gate/up pairs per TG!)
    uint grid_x_down; // ceil(4608 / 64) = 72
    uint _pad;
};

// Build 16-row NAX tile table across active experts for Prefill (M >= 24)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_moe_build_nax_tiles(
    device const uint* inds       [[buffer(0)]], // [M * 8]
    device uint* sorted_routes    [[buffer(1)]], // [M * 8]
    device InkNaxTile* tiles      [[buffer(2)]], // max M*8 tiles (e.g. <= 4096)
    device uint* indirect_gu      [[buffer(3)]], // [3]
    device uint* indirect_down    [[buffer(4)]], // [3]
    constant InkNaxBucketParams& p [[buffer(5)]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            uint tm = (p._pad > 0u) ? p._pad : 64u;
            for (uint off = 0u; off < c; off += tm) {
                tiles[n_tiles++] = InkNaxTile{e, acc + off, min(tm, c - off)};
            }
            acc += c;
        }
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_tiles; indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// One-shot contiguous gather of X into sorted expert order (reuses moe_down scratch before MoE runs!)
// Enables ZERO-smX direct-device NAX (8 KiB TG mem -> 4 TGs/core + zero redundant gathers across 72 N-tiles!)
// Grid: (ceil(K/512), M * 8, 1), TG: (64, 1, 1) -> each thread copies 8 elements (ulong2 = 16 bytes)
kernel void ink_moe_gather_sorted(
    device const bfloat* X           [[buffer(0)]], // [M, K]
    device const uint* sorted_routes [[buffer(1)]], // [M * 8]
    device uchar* out_raw            [[buffer(2)]], // [M * 8, K] half (flags==0) or bfloat (flags==1)
    constant InkGemmParams& p        [[buffer(3)]], // M = M*8, N = top_k, K = H, flags: 0=half, 1=bfloat
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint col = (tgid.x * 64u + tid) * 8u;
    if (row >= p.M || col >= p.K) return;
    uint tok = sorted_routes[row] / p.N;
    ulong2 xv = *(device const ulong2*)(X + (uint64_t)tok * p.K + col);
    if (p.flags == 0u) {
        device half4* dst = (device half4*)((device half*)out_raw + (uint64_t)row * p.K + col);
        dst[0] = half4(float4(as_type<bfloat4>(xv.x)));
        dst[1] = half4(float4(as_type<bfloat4>(xv.y)));
    } else {
        *(device ulong2*)((device bfloat*)out_raw + (uint64_t)row * p.K + col) = xv;
    }
}

// Prefill NVFP4 Zero-smX Direct-Device NAX Gate+Up+SoftcapSwiGLU: BM=64 (ZERO reg spill!), BN=64, BK=64, Double-Buffered smW[2][64][64] (1 barrier/K-iter!)
kernel void ink_moe_gu_nvfp4_nax(
    device half* X_sorted            [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup half smW[2][64][64];

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 pk = *(device const uint4*)(wptr + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[0][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 pk = *(device const uint4*)(wptr + (kn >> 1) + wh * 16u);
            uchar2 scp = *(device const uchar2*)(sptr + (kn >> 4) + wh * 2u);
            half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
            threadgroup half4* dst = (threadgroup half4*)(&smW[nxt][wr][wh * 32u]);
            uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
            uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
            dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
            dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
            dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
            dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
            dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
            dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
            dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
            dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i] * phi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
        }
    }
}

// Prefill NVFP4 Zero-smX Direct-Device NAX Down: BM=64 (ZERO reg spill!), BN=64, BK=64, Double-Buffered smW[2][64][64]!
kernel void ink_moe_down_nvfp4_nax(
    device half* mid_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup half smW[2][64][64];
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 pk = *(device const uint4*)(wptr + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[0][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 pk = *(device const uint4*)(wptr + (kn >> 1) + wh * 16u);
            uchar2 scp = *(device const uchar2*)(sptr + (kn >> 4) + wh * 2u);
            half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
            threadgroup half4* dst = (threadgroup half4*)(&smW[nxt][wr][wh * 32u]);
            uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
            uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
            dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
            dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
            dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
            dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
            dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
            dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
            dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
            dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
            }
        }
    }
}

// Prefill MXFP8 Zero-smX Direct-Device NAX Gate+Up+SoftcapSwiGLU: BM=64 (ZERO reg spill!), BN=64, BK=64, Double-Buffered smW[2][64][64]!
kernel void ink_moe_gu_mxfp8_nax(
    device bfloat* X_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup bfloat smW[2][64][64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 w0 = *(device const uint4*)(wptr + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[0][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 w0 = *(device const uint4*)(wptr + kn + wh * 32u);
            uint4 w1 = *(device const uint4*)(wptr + kn + wh * 32u + 16u);
            float sc = ue8m0_to_float_x256(sptr[(kn >> 5) + wh]);
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[nxt][wr][wh * 32u]);
            dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
            dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
            dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
            dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
            dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
            dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
            dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
            dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] =
                ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
        }
    }
}

// Prefill MXFP8 Zero-smX Direct-Device NAX Down: BM=64 (ZERO reg spill!), BN=64, BK=64, Double-Buffered smW[2][64][64]!
kernel void ink_moe_down_mxfp8_nax(
    device bfloat* mid_sorted        [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64];
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 w0 = *(device const uint4*)(wptr + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[0][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 w0 = *(device const uint4*)(wptr + kn + wh * 32u);
            uint4 w1 = *(device const uint4*)(wptr + kn + wh * 32u + 16u);
            float sc = ue8m0_to_float_x256(sptr[(kn >> 5) + wh]);
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[nxt][wr][wh * 32u]);
            dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
            dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
            dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
            dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
            dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
            dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
            dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
            dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
            }
        }
    }
}


// ============================================================================
// 8. Bundled 5-Layer Block-8 DSpark Drafter (mtp.safetensors)
//    H = 4608, 48Q / 8KV, HD = 128, I = 18432, rope_theta = 1e6, markov_rank = 256
// ============================================================================

struct InkDsparkFuseParams {
    uint count;    // number of new context rows
    uint stride_m; // row stride per tap in taps[8, stride_m, 4608]
    uint row_off;  // starting row offset inside taps
    uint n_taps;   // 8
};

// Mix 8 target taps [8, stride_m, 4608] at rows [row_off .. row_off+count-1] with alpha[8] + dflare_norm[4608]
// Grid: (count, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_fuse_taps(
    device const bfloat* taps      [[buffer(0)]], // [8, stride_m, 4608]
    device const float* alpha      [[buffer(1)]], // [8]
    device const bfloat* norm_w    [[buffer(2)]], // [4608]
    device bfloat* out             [[buffer(3)]], // [count, 4608]
    constant InkDsparkFuseParams& p [[buffer(4)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    float a[4];
    for (uint j = 0u; j < 4u; ++j) a[j] = alpha[j];
    float reg[9];
    float ss = 0.0f;
    uint src_row = p.row_off + row;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float mixed = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            mixed += a[j] * (float)taps[((uint64_t)j * p.stride_m + src_row) * INK_H + d];
        }
        reg[k] = mixed;
        ss += mixed * mixed;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* dst = out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        dst[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// Initialize DSpark block(s) [n_slots * 8, H]: local row 0 = embed_norm(anchor[slot]), rows 1..7 = mask_embed
// Grid: (n_slots * 8, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_init_block(
    device const bfloat* anchor_emb [[buffer(0)]], // [n_slots, H]
    device const bfloat* mask_emb   [[buffer(1)]], // [H]
    device bfloat* out              [[buffer(2)]], // [n_slots * 8, H]
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    uint s = row >> 3;
    uint local = row & 7u;
    device const bfloat* src = (local == 0u) ? (anchor_emb + (uint64_t)s * INK_H) : mask_emb;
    device bfloat* dst = out + (uint64_t)row * INK_H;
    for (uint d = tid; d < INK_H; d += 256u) dst[d] = src[d];
}

// Copy [rows, 8192] stacked DSpark qkv_blk into separate contiguous q[rows, 6144], k[rows, 1024], v[rows, 1024]
// OR split ctx_kv [rows, 2048] into k[rows, 1024], v[rows, 1024]
// Grid: (ceil(total/256), 1, 1), TG: (256, 1, 1)
struct InkDsparkSplitParams {
    uint rows;
    uint mode; // 0 = split qkv_blk (8192 -> 6144,1024,1024), 1 = split ctx_kv (2048 -> 1024,1024)
};
kernel void ink_dspark_split_qkv(
    device const bfloat* src    [[buffer(0)]],
    device bfloat* q_dst        [[buffer(1)]],
    device bfloat* k_dst        [[buffer(2)]],
    device bfloat* v_dst        [[buffer(3)]],
    constant InkDsparkSplitParams& p [[buffer(4)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (p.mode == 0u) {
        if (i >= p.rows * 5120u) return;
        uint r = i / 5120u, c = i % 5120u;
        bfloat v = src[i];
        if (c < 3072u) q_dst[(uint64_t)r * 3072u + c] = v;
        else if (c < 4096u) k_dst[(uint64_t)r * 1024u + (c - 3072u)] = v;
        else v_dst[(uint64_t)r * 1024u + (c - 4096u)] = v;
    } else {
        if (i >= p.rows * 2048u) return;
        uint r = i >> 11, c = i & 2047u;
        bfloat v = src[i];
        if (c < 1024u) k_dst[(uint64_t)r * 1024u + c] = v;
        else v_dst[(uint64_t)r * 1024u + (c - 1024u)] = v;
    }
}

struct InkDsparkQkvParams {
    uint rows;        // 8 * n_slots (block) or count (ctx)
    uint base_pos;    // starting position (when batched_blk==0)
    uint kv_ring;     // 1024 for ctx cache (0 for block)
    uint mode;        // 0 = block Q(24)/K(8) RMSNorm+RoPE, 1 = ctx K(8) RMSNorm+RoPE + V(8) copy into ring
    uint batched_blk; // 1 -> per-slot base_pos[row >> 3] + (row & 7)
    uint slot_base_pos[64];
};

// 60-digit-exact Q0.64 turns-per-position table for DSpark RoPE (theta=1e6, HD=128)
// Eliminates FP32 angle phase loss at pos = 262K..1M (< 3.8e-7 rad error up to pos = 2^32!)
constant constexpr uint64_t DSP_ROPE_STEP_Q64[64] = {
    0x28be60db9391054aull, 0x20d53d2925f67455ull, 0x1a754bcdf1528959ull, 0x1552352f8941b08dull,
    0x112e743e936615eeull, 0x0dd875b948b28eadull, 0x0b28467931a8dd3dull, 0x08fdb50634ad64e9ull,
    0x073ed00d7f5d2561ull, 0x05d6afb33f733a7bull, 0x04b47b368f3b0d41ull, 0x03ca9f315c34f772ull,
    0x030e2b042f8045f4ull, 0x02764dd2da302666ull, 0x01fbecf10dbdd0deull, 0x01994ece8966ef84ull,
    0x0149d66800919d8cull, 0x0109cc07b015a4ebull, 0x00d630c00191eafbull, 0x00ac9a8b11cb9296ull,
    0x008b176173e0158cull, 0x007015edf6892b10ull, 0x005a52c769d29a9full, 0x0048c94f8f79e94eull,
    0x003aa782077acd6full, 0x002f442137d117bbull, 0x002616cb87806cceull, 0x001eb19a1cf78363ull,
    0x0018bbfcb87996fdull, 0x0013ee9518d1aadcull, 0x00100fe04cd6d8faull, 0x000cf185f65ff0feull,
    0x000a6e2d468c2d51ull, 0x000867bdbcb5c01eull, 0x0006c5f6bbe3aaa2ull, 0x0005754d1a81587full,
    0x000466011629d480ull, 0x00038b61b8a6110aull, 0x0002db34db71109bull, 0x00024d3cad9ee4b5ull,
    0x0001dad5016848ffull, 0x00017ea3c3643613ull, 0x00013458e2f59024ull, 0x0000f87aac61553dull,
    0x0000c83c2a081074ull, 0x0000a15b9a548735ull, 0x0000820768b7bde8ull, 0x000068c8660680c0ull,
    0x000054703b647f64ull, 0x0000440b458d556aull, 0x000036d52f1b06a3ull, 0x00002c2fc14c3c4eull,
    0x0000239b7d4cc4a1ull, 0x00001cb1a55dd54bull, 0x0000171f6e711b4aull, 0x000012a220a7cd4aull,
    0x00000f03f853d5b6ull, 0x00000c19a21a93bcull, 0x000009c0341a7f16ull, 0x000007db8bce124full,
    0x00000654fd1ccb29ull, 0x0000051a42d73feaull, 0x0000041ca3eab5faull, 0x00000350430ff7cbull,
};

inline float dspark_rope_angle(uint d, uint pos) {
    uint64_t frac_q64 = (uint64_t)pos * DSP_ROPE_STEP_Q64[d & 63u];
    return (float)(frac_q64 >> 40) * (6.28318530717958647692f / 16777216.0f);
}

// Grid: (rows * 32, 1, 1) for mode 0 (24Q + 8K) or (rows * 8, 1, 1) for mode 1 (8 ctx K+V), TG: (128, 1, 1)
kernel void ink_dspark_qkv_rope(
    device bfloat* q_buf         [[buffer(0)]], // mode0: [rows, 24, 128] in-place; mode1: unused
    device bfloat* k_buf         [[buffer(1)]], // mode0: [rows, 8, 128] in-place; mode1: k_raw [rows, 8, 128]
    device const bfloat* v_raw   [[buffer(2)]], // mode1: [rows, 8, 128]
    device const bfloat* q_nw    [[buffer(3)]], // [128]
    device const bfloat* k_nw    [[buffer(4)]], // [128]
    device bfloat* ctx_k         [[buffer(5)]], // [8, kv_ring, 128]
    device bfloat* ctx_v         [[buffer(6)]], // [8, kv_ring, 128]
    constant InkDsparkQkvParams& p [[buffer(7)]],
    uint group                   [[threadgroup_position_in_grid]],
    uint d                       [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float red[4];
    threadgroup float sh_x[128];
    if (p.mode == 0u) {
        uint row = group / 32u, work = group % 32u;
        if (row >= p.rows) return;
        bool is_q = work < 24u;
        uint h = is_q ? work : (work - 24u);
        device bfloat* ptr = is_q
            ? (q_buf + ((uint64_t)row * 24ull + h) * 128ull)
            : (k_buf + ((uint64_t)row * 8ull + h) * 128ull);
        device const bfloat* nw = is_q ? q_nw : k_nw;
        float v = (float)ptr[d];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        sh_x[d] = (float)(bfloat)(v * inv * (float)nw[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = (d < 64u) ? (d + 64u) : (d - 64u);
        uint pos = (p.batched_blk != 0u) ? (p.slot_base_pos[row >> 3] + (row & 7u)) : (p.base_pos + row);
        float ang = dspark_rope_angle(d, pos);
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float x = sh_x[d], o = sh_x[partner];
        ptr[d] = (bfloat)((d < 64u) ? (x * cs - o * sn) : (o * sn + x * cs));
    } else if (p.mode == 2u) {
        // Move 37 R3: Fused Split-QKV + Q/K RMSNorm+RoPE + V copy directly from stacked qkv_raw[rows, 5120]!
        // Grid: (rows * 40, 1, 1), TG: (128, 1, 1) -> deletes 5 p_dsp_split_qkv dispatches + 5 barriers!
        // Buffer layout: q_buf = dst Q, k_buf = dst K, v_raw = src qkv_raw[rows, 5120], ctx_v = dst V!
        uint row = group / 40u, work = group % 40u;
        if (row >= p.rows) return;
        device const bfloat* raw = v_raw + (uint64_t)row * 5120ull;
        if (work >= 32u) {
            uint vh = work - 32u;
            ctx_v[((uint64_t)row * 8ull + vh) * 128ull + d] = raw[4096u + vh * 128u + d];
            return;
        }
        bool is_q = work < 24u;
        uint h = is_q ? work : (work - 24u);
        device const bfloat* sptr = is_q ? (raw + h * 128u) : (raw + 3072u + h * 128u);
        device bfloat* dptr = is_q
            ? (q_buf + ((uint64_t)row * 24ull + h) * 128ull)
            : (k_buf + ((uint64_t)row * 8ull + h) * 128ull);
        device const bfloat* nw = is_q ? q_nw : k_nw;
        float v = (float)sptr[d];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        sh_x[d] = (float)(bfloat)(v * inv * (float)nw[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = (d < 64u) ? (d + 64u) : (d - 64u);
        uint pos = (p.batched_blk != 0u) ? (p.slot_base_pos[row >> 3] + (row & 7u)) : (p.base_pos + row);
        float ang = dspark_rope_angle(d, pos);
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float x = sh_x[d], o = sh_x[partner];
        dptr[d] = (bfloat)((d < 64u) ? (x * cs - o * sn) : (o * sn + x * cs));
    } else {
        uint row = group / 8u, h = group % 8u;
        if (row >= p.rows) return;
        device const bfloat* kp = k_buf + ((uint64_t)row * 8ull + h) * 128ull;
        device const bfloat* vp = v_raw + ((uint64_t)row * 8ull + h) * 128ull;
        float v = (float)kp[d];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        sh_x[d] = (float)(bfloat)(v * inv * (float)k_nw[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = p.base_pos + row;
        uint partner = (d < 64u) ? (d + 64u) : (d - 64u);
        float ang = dspark_rope_angle(d, pos);
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float x = sh_x[d], o = sh_x[partner];
        uint slot = pos % p.kv_ring;
        ctx_k[((uint64_t)h * p.kv_ring + slot) * 128ull + d] = (bfloat)((d < 64u) ? (x * cs - o * sn) : (o * sn + x * cs));
        ctx_v[((uint64_t)h * p.kv_ring + slot) * 128ull + d] = vp[d];
    }
}

struct InkDsparkAttnParams {
    uint block_size; // 8 (per slot)
    uint committed;  // total committed context positions (when n_slots <= 1)
    uint kv_ring;    // 1024
    uint window;     // 1023 (sliding_window_size - 1)
    uint n_slots;    // 1 for single-slot (ctx_k/v already offset), 2..32 for batched (base ctx_k/v + slot_phys!)
    uint slot_committed[64];
    uint slot_phys[64];
};

// Move 37 R3: Block-Shared DSpark bidirectional 8-token attention over [ctx_kv (last <=1023), block_kv (8)]
// 24Q / 8KV, HD=128. Grid: (n_slots * 24, 1, 1), TG: (256, 1, 1) -> 8 SGs = all 8 block rows share ONE KV load!
kernel void ink_dspark_attn(
    device const bfloat* q        [[buffer(0)]], // [n_slots * 8, 24, 128]
    device const bfloat* blk_k    [[buffer(1)]], // [n_slots * 8, 8, 128]
    device const bfloat* blk_v    [[buffer(2)]], // [n_slots * 8, 8, 128]
    device const bfloat* ctx_k    [[buffer(3)]], // [MAX_SLOTS, 8, kv_ring, 128] (or offset if n_slots<=1)
    device const bfloat* ctx_v    [[buffer(4)]], // [MAX_SLOTS, 8, kv_ring, 128]
    device bfloat* out            [[buffer(5)]], // [n_slots * 8, 24, 128]
    constant InkDsparkAttnParams& p [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint ns = (p.n_slots > 1u) ? p.n_slots : 1u;
    uint s  = tgid / 24u;
    uint qh = tgid % 24u;
    if (s >= ns || sg >= p.block_size) return;

    uint kvh = qh / 3u;
    uint blk_base = s * p.block_size;
    uint row = blk_base + sg;
    uint committed = (p.n_slots > 1u) ? p.slot_committed[s] : p.committed;
    uint64_t slot_kv_off = (p.n_slots > 1u) ? ((uint64_t)p.slot_phys[s] * 8ull * p.kv_ring * 128ull) : 0ull;

    float4 qv = float4(*(device const bfloat4*)(q + ((uint64_t)row * 24ull + qh) * 128ull + lane * 4u));
    device const bfloat* ck = ctx_k + slot_kv_off + (uint64_t)kvh * p.kv_ring * 128ull;
    device const bfloat* cv = ctx_v + slot_kv_off + (uint64_t)kvh * p.kv_ring * 128ull;

    uint first = (committed > p.window) ? (committed - p.window) : 0u;
    uint retained = committed - first;
    uint total = retained + p.block_size;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    threadgroup bfloat4 ks[16 * 32];
    threadgroup bfloat4 vs[16 * 32];

    for (uint kt = 0u; kt < total; kt += 16u) {
        uint cnt = min(16u, total - kt);
        for (uint i = sg; i < cnt; i += 8u) {
            uint j = kt + i;
            if (j < retained) {
                uint idx = (first + j) % p.kv_ring;
                ks[i * 32u + lane] = *(device const bfloat4*)(ck + (uint64_t)idx * 128ull + lane * 4u);
                vs[i * 32u + lane] = *(device const bfloat4*)(cv + (uint64_t)idx * 128ull + lane * 4u);
            } else {
                uint b = blk_base + (j - retained);
                ks[i * 32u + lane] = *(device const bfloat4*)(blk_k + ((uint64_t)b * 8ull + kvh) * 128ull + lane * 4u);
                vs[i * 32u + lane] = *(device const bfloat4*)(blk_v + ((uint64_t)b * 8ull + kvh) * 128ull + lane * 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cnt; ++i) {
            float score = simd_sum(dot(qv, float4(ks[i * 32u + lane]))) * qscale;
            float nm = max(m, score);
            float a0 = metal::precise::exp2(m - nm);
            float p0 = metal::precise::exp2(score - nm);
            float4 vv = float4(vs[i * 32u + lane]);
            l = l * a0 + p0;
            acc0 = acc0 * a0 + p0 * vv.x;
            acc1 = acc1 * a0 + p0 * vv.y;
            acc2 = acc2 * a0 + p0 * vv.z;
            acc3 = acc3 * a0 + p0 * vv.w;
            m = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv = 1.0f / l;
    *(device bfloat4*)(out + ((uint64_t)row * 24ull + qh) * 128ull + lane * 4u) =
        bfloat4((bfloat)(acc0 * inv), (bfloat)(acc1 * inv), (bfloat)(acc2 * inv), (bfloat)(acc3 * inv));
}

struct InkElemParams {
    uint count;
    uint H;
};

// Fused Split-K Reduce + residual add + RMSNorm for DSpark layers!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_res_norm_sk(
    device bfloat* resid          [[buffer(0)]],
    device const float* sk_part   [[buffer(1)]],
    device const bfloat* norm_w   [[buffer(2)]],
    device bfloat* norm_out       [[buffer(3)]],
    constant InkElemParams& p     [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    uint SK = p.H;
    uint total_mn = p.count * INK_H;
    float reg[9];
    float ss = 0.0f;
    device bfloat* rp = resid + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        uint idx = row * INK_H + d;
        float dsum = 0.0f;
        for (uint sk = 0u; sk < SK; ++sk) dsum += sk_part[(uint64_t)sk * total_mn + idx];
        float v = (float)rp[d] + (float)(bfloat)dsum;
        rp[d] = (bfloat)v;
        reg[k] = (float)(bfloat)v;
        ss += reg[k] * reg[k];
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* op = norm_out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        op[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// Fused residual add + RMSNorm for DSpark layers
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_res_norm(
    device bfloat* resid          [[buffer(0)]],
    device const bfloat* delta    [[buffer(1)]],
    device const bfloat* norm_w   [[buffer(2)]],
    device bfloat* norm_out       [[buffer(3)]],
    constant InkElemParams& p     [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    float reg[9];
    float ss = 0.0f;
    device bfloat* rp = resid + (uint64_t)row * INK_H;
    device const bfloat* dp = delta + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float v = (float)rp[d] + (float)dp[d];
        rp[d] = (bfloat)v;
        reg[k] = (float)(bfloat)v;
        ss += reg[k] * reg[k];
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* op = norm_out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        op[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// DSpark SwiGLU: silu(g) * u
// Grid: (ceil(count/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_swiglu(
    device const bfloat* g    [[buffer(0)]],
    device const bfloat* u    [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint i                    [[thread_position_in_grid]]
) {
    if (i >= p.count) return;
    float gv = (float)g[i];
    out[i] = (bfloat)((gv / (1.0f + metal::precise::exp(-gv))) * (float)u[i]);
}

// DSpark Markov RNN Step (1 TG of 256 threads):
//   inputs = concat[state(256), markov_w1[prev_tok](256), hidden[step](4608), f_rnn(4608)] -> len 9728
//   proj = rnn_proj(inputs) -> [768] (3 * 256)
//   gate = sigmoid(proj[0..255]), state = bf16(bf16(gate*state) + bf16((1-gate)*tanh(proj[256..511])))
//   latent = bf16(tanh(proj[512..767]))
struct InkMarkovRnnParams {
    uint step;
    uint use_buf_tok; // 0 -> tok_id, 1 -> draft_toks[step]
    uint tok_id;
    uint _pad;
};

// Move 37 R3: Coalesced Multi-TG DSpark Markov RNN Step (64 TGs across 40 cores, 512B coalesced bursts!)
// Grid: (64, 1, 1), TG: (128, 1, 1) -> 4 SGs/TG, 1 SG per output channel i = tgid*4 + sg!
kernel void ink_dspark_rnn_fast(
    device bfloat* state          [[buffer(0)]], // [256] in-place
    device const bfloat* markov_w1 [[buffer(1)]], // [201024, 256]
    device const float* kappa_y   [[buffer(2)]], // [7, 768] F32
    device const float* kappa_f   [[buffer(3)]], // [768] F32
    device const bfloat* rnn_w_sm [[buffer(4)]], // [768, 512] BF16
    device const bfloat* rnn_b    [[buffer(5)]], // [768] BF16
    device const uint* draft_toks [[buffer(6)]], // [8]
    device bfloat* latent_out     [[buffer(7)]], // [256]
    constant InkMarkovRnnParams& p [[buffer(8)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint tok = p.use_buf_tok ? draft_toks[p.step] : p.tok_id;
    threadgroup bfloat sh_s[256];
    threadgroup bfloat sh_m[256];
    sh_s[tid]        = state[tid];
    sh_s[tid + 128u] = state[tid + 128u];
    sh_m[tid]        = markov_w1[(uint64_t)tok * 256ull + tid];
    sh_m[tid + 128u] = markov_w1[(uint64_t)tok * 256ull + tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = tgid * 4u + sg;
    ulong2 sv_u = *(threadgroup const ulong2*)(sh_s + lane * 8u);
    ulong2 mv_u = *(threadgroup const ulong2*)(sh_m + lane * 8u);
    float4 s0 = float4(as_type<bfloat4>(sv_u.x)), s1 = float4(as_type<bfloat4>(sv_u.y));
    float4 m0 = float4(as_type<bfloat4>(mv_u.x)), m1 = float4(as_type<bfloat4>(mv_u.y));

    float vals[3];
    #pragma clang loop unroll(full)
    for (uint part = 0u; part < 3u; ++part) {
        uint ch = part * 256u + i;
        device const bfloat* wr = rnn_w_sm + (uint64_t)ch * 512ull;
        ulong2 ws_u = *(device const ulong2*)(wr + lane * 8u);
        ulong2 wm_u = *(device const ulong2*)(wr + 256u + lane * 8u);
        float psum = dot(s0, float4(as_type<bfloat4>(ws_u.x))) + dot(s1, float4(as_type<bfloat4>(ws_u.y)))
                   + dot(m0, float4(as_type<bfloat4>(wm_u.x))) + dot(m1, float4(as_type<bfloat4>(wm_u.y)));
        float acc = simd_sum(psum);
        if (lane == 0u) {
            vals[part] = (float)(bfloat)((float)rnn_b[ch] + kappa_y[(uint64_t)p.step * 768ull + ch] + kappa_f[ch] + acc);
        }
    }
    if (lane == 0u) {
        bfloat gate = (bfloat)sigmoid_f32(vals[0]);
        bfloat cand = (bfloat)metal::precise::tanh(vals[1]);
        bfloat keep = (bfloat)(1.0f - (float)gate);
        state[i] = (bfloat)((float)(bfloat)((float)gate * (float)sh_s[i]) + (float)(bfloat)((float)keep * (float)cand));
        latent_out[i] = (bfloat)metal::precise::tanh(vals[2]);
    }
}

// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_rnn_step(
    device bfloat* state          [[buffer(0)]], // [256] in-place
    device const bfloat* markov_w1 [[buffer(1)]], // [201024, 256]
    device const bfloat* hidden   [[buffer(2)]], // [7, 4608] (mask rows 1..7)
    device const bfloat* f_rnn    [[buffer(3)]], // [4608]
    device const bfloat* rnn_w    [[buffer(4)]], // [768, 9728]
    device const bfloat* rnn_b    [[buffer(5)]], // [768]
    device const uint* draft_toks [[buffer(6)]], // [8]
    device bfloat* latent_out     [[buffer(7)]], // [256]
    constant InkMarkovRnnParams& p [[buffer(8)]],
    uint i                        [[thread_position_in_threadgroup]]
) {
    uint tok = p.use_buf_tok ? draft_toks[p.step] : p.tok_id;
    threadgroup bfloat sh_s[256];
    threadgroup bfloat sh_m[256];
    sh_s[i] = state[i];
    sh_m[i] = markov_w1[(uint64_t)tok * 256ull + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* h_row = hidden + (uint64_t)p.step * INK_H;
    float vals[3];
    for (uint part = 0u; part < 3u; ++part) {
        uint ch = part * 256u + i;
        device const bfloat* wr = rnn_w + (uint64_t)ch * 5120ull;
        float acc = (float)rnn_b[ch];
        for (uint d = 0u; d < 256u; ++d) acc += (float)sh_s[d] * (float)wr[d];
        for (uint d = 0u; d < 256u; ++d) acc += (float)sh_m[d] * (float)wr[256u + d];
        for (uint d = 0u; d < INK_H; d += 4u) {
            float4 hv = float4(*(device const bfloat4*)(h_row + d));
            float4 wv = float4(*(device const bfloat4*)(wr + 512u + d));
            acc += dot(hv, wv);
        }
        for (uint d = 0u; d < INK_H; d += 4u) {
            float4 fv = float4(*(device const bfloat4*)(f_rnn + d));
            float4 wv = float4(*(device const bfloat4*)(wr + 512u + INK_H + d));
            acc += dot(fv, wv);
        }
        vals[part] = (float)(bfloat)acc;
    }
    bfloat gate = (bfloat)sigmoid_f32(vals[0]);
    bfloat cand = (bfloat)metal::precise::tanh(vals[1]);
    bfloat keep = (bfloat)(1.0f - (float)gate);
    state[i] = (bfloat)((float)(bfloat)((float)gate * (float)sh_s[i]) + (float)(bfloat)((float)keep * (float)cand));
    latent_out[i] = (bfloat)metal::precise::tanh(vals[2]);
}

// DSpark Markov Logits + Argmax (part 1: per-TG argmax over 256 vocab entries -> group_v, group_i)
// base_logits[step, v] + fold_bias[v] + dot(latent[256], fold_weight[v, 256]) -> softcap 30 -> argmax!
struct InkMarkovLogitsParams {
    uint V;      // 200058
    uint step;   // 0..6
    uint n_groups;
    uint _pad;
};

// Move 37 #2: SLC-Resident Q4 Markov Logits (fold_w_q4 is 25.6 MB < 48 MB M5 Max SLC!)
// ALSO computes per-TG exp-sum `grp_sum` for ZERO-OVERHEAD Move 37 #1 Draft-Confidence Bayes Pruning!
// Grid: (ceil(V/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits_q4(
    device const float* base_logits [[buffer(0)]], // [7, V]
    device const uchar* fold_w_q4   [[buffer(1)]], // [128, V] packed 2x4-bit (lo=q0+7, hi=q1+7)
    device const float* fold_w_sc   [[buffer(2)]], // [256] per-dim scale
    device const bfloat* fold_b     [[buffer(3)]], // [V]
    device const bfloat* latent     [[buffer(4)]], // [256]
    device float* grp_val           [[buffer(5)]], // [n_groups]
    device uint* grp_idx            [[buffer(6)]], // [n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_groups] sum exp(lv - grp_val)
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid] * fold_w_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint dp = 0u; dp < 128u; ++dp) {
            uchar pk = fold_w_q4[(uint64_t)dp * p.V + v];
            float q0 = (float)((int)(pk & 15u) - 7);
            float q1 = (float)((int)(pk >> 4u) - 7);
            acc = fma(sh_lat[2u * dp + 0u], q0, acc);
            acc = fma(sh_lat[2u * dp + 1u], q1, acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        lv = softcap_f32(raw, 30.0f);
        li = v;
    }
    float my_lv = lv;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(lv, off);
        uint oi  = simd_shuffle_xor(li, off);
        if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        tg_max_val = bv;
        grp_val[tg] = bv;
        grp_idx[tg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
    float es = simd_sum(e_val);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
        grp_sum[tg] = tot_e;
    }
}

// Q8_0 Markov Logits + exact per-TG exp-sum for Move 37 #1 Draft-Confidence Bayes Pruning!
// Grid: (ceil(V/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits_q8(
    device const float* base_logits [[buffer(0)]], // [7, V]
    device const char* fold_w_q8    [[buffer(1)]], // [256, V] int8
    device const float* fold_w_sc   [[buffer(2)]], // [256] per-dim scale
    device const bfloat* fold_b     [[buffer(3)]], // [V]
    device const bfloat* latent     [[buffer(4)]], // [256]
    device float* grp_val           [[buffer(5)]], // [n_groups]
    device uint* grp_idx            [[buffer(6)]], // [n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_groups]
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid] * fold_w_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint d = 0u; d < 256u; ++d) {
            acc = fma(sh_lat[d], (float)fold_w_q8[(uint64_t)d * p.V + v], acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        lv = softcap_f32(raw, 30.0f);
        li = v;
    }
    float my_lv = lv;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(lv, off);
        uint oi  = simd_shuffle_xor(li, off);
        if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        tg_max_val = bv;
        grp_val[tg] = bv;
        grp_idx[tg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
    float es = simd_sum(e_val);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
        grp_sum[tg] = tot_e;
    }
}

// Grid: (ceil(V/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits(
    device const float* base_logits [[buffer(0)]],
    device const bfloat* fold_w_t   [[buffer(1)]],
    device const bfloat* fold_b     [[buffer(2)]],
    device const bfloat* latent     [[buffer(3)]],
    device float* grp_val           [[buffer(4)]],
    device uint* grp_idx            [[buffer(5)]],
    device float* grp_sum           [[buffer(6)]],
    constant InkMarkovLogitsParams& p [[buffer(7)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint d = 0u; d < 256u; ++d) {
            acc = fma(sh_lat[d], (float)fold_w_t[(uint64_t)d * p.V + v], acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        lv = softcap_f32(raw, 30.0f);
        li = v;
    }
    float my_lv = lv;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(lv, off);
        uint oi  = simd_shuffle_xor(li, off);
        if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        tg_max_val = bv;
        grp_val[tg] = bv;
        grp_idx[tg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
    float es = simd_sum(e_val);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
        grp_sum[tg] = tot_e;
    }
}

// Part 2: reduce n_groups -> draft_toks[step + 1] AND exact softmax top-1 prob draft_conf[step]!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_reduce(
    device const float* grp_val [[buffer(0)]],
    device const uint* grp_idx  [[buffer(1)]],
    device const float* grp_sum [[buffer(2)]],
    device uint* draft_toks     [[buffer(3)]],
    device float* draft_conf    [[buffer(4)]],
    constant InkMarkovLogitsParams& p [[buffer(5)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        float v = grp_val[g]; uint idx = grp_idx[g];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi  = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float gmax;
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rv = sv[0]; uint ri = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > rv || (sv[j] == rv && si[j] < ri)) { rv = sv[j]; ri = si[j]; }
        }
        gmax = rv;
        draft_toks[p.step + 1u] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float zloc = 0.0f;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        zloc += grp_sum[g] * metal::precise::exp(grp_val[g] - gmax);
    }
    float zs = simd_sum(zloc);
    if (lane == 0u) sv[sg] = zs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float Z = 0.0f;
        for (uint j = 0u; j < 8u; ++j) Z += sv[j];
        draft_conf[p.step] = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
    }
}

// Move 37 R3: Coalesced Multi-TG Batched Multi-Stream Markov RNN Step (64 x n_active TGs, 512B coalesced bursts!)
// Grid: (64, n_active, 1), TG: (128, 1, 1)
kernel void ink_dspark_rnn_fast_batch(
    device bfloat* states          [[buffer(0)]], // [n_active, 256]
    device const bfloat* markov_w1 [[buffer(1)]], // [201024, 256]
    device const float* kappa_y    [[buffer(2)]], // [n_active * 8, 768]
    device const float* kappa_f    [[buffer(3)]], // [n_active, 768]
    device const bfloat* rnn_w_sm  [[buffer(4)]], // [768, 512]
    device const bfloat* rnn_b     [[buffer(5)]], // [768]
    device const uint* draft_toks  [[buffer(6)]], // [n_active, 8]
    device bfloat* latent_out      [[buffer(7)]], // [n_active, 256]
    constant InkMarkovRnnParams& p [[buffer(8)]], // step, use_buf_tok, tok_id, _pad=n_active
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint s = tgid.y;
    if (s >= (p._pad & 0xFu)) return;
    uint tok = draft_toks[s * 8u + p.step];
    device bfloat* st = states + (uint64_t)s * 256ull;
    threadgroup bfloat sh_s[256];
    threadgroup bfloat sh_m[256];
    sh_s[tid]        = st[tid];
    sh_s[tid + 128u] = st[tid + 128u];
    sh_m[tid]        = markov_w1[(uint64_t)tok * 256ull + tid];
    sh_m[tid + 128u] = markov_w1[(uint64_t)tok * 256ull + tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ky_row = ((p._pad & 0x1000u) != 0u) ? p.step
                : ((p.tok_id > 0u) ? (s * p.tok_id + p.step) : (s * 8u + 1u + p.step));
    device const float* ky = kappa_y + (uint64_t)ky_row * 768ull;
    device const float* kf = kappa_f + (((p._pad & 0x1000u) != 0u) ? 0ull : ((uint64_t)s * 768ull));

    uint i = tgid.x * 4u + sg;
    ulong2 sv_u = *(threadgroup const ulong2*)(sh_s + lane * 8u);
    ulong2 mv_u = *(threadgroup const ulong2*)(sh_m + lane * 8u);
    float4 s0 = float4(as_type<bfloat4>(sv_u.x)), s1 = float4(as_type<bfloat4>(sv_u.y));
    float4 m0 = float4(as_type<bfloat4>(mv_u.x)), m1 = float4(as_type<bfloat4>(mv_u.y));

    float vals[3];
    #pragma clang loop unroll(full)
    for (uint part = 0u; part < 3u; ++part) {
        uint ch = part * 256u + i;
        device const bfloat* wr = rnn_w_sm + (uint64_t)ch * 512ull;
        ulong2 ws_u = *(device const ulong2*)(wr + lane * 8u);
        ulong2 wm_u = *(device const ulong2*)(wr + 256u + lane * 8u);
        float psum = dot(s0, float4(as_type<bfloat4>(ws_u.x))) + dot(s1, float4(as_type<bfloat4>(ws_u.y)))
                   + dot(m0, float4(as_type<bfloat4>(wm_u.x))) + dot(m1, float4(as_type<bfloat4>(wm_u.y)));
        float acc = simd_sum(psum);
        if (lane == 0u) {
            vals[part] = (float)(bfloat)((float)rnn_b[ch] + ky[ch] + kf[ch] + acc);
        }
    }
    if (lane == 0u) {
        bfloat gate = (bfloat)sigmoid_f32(vals[0]);
        bfloat cand = (bfloat)metal::precise::tanh(vals[1]);
        bfloat keep = (bfloat)(1.0f - (float)gate);
        st[i] = (bfloat)((float)(bfloat)((float)gate * (float)sh_s[i]) + (float)(bfloat)((float)keep * (float)cand));
        latent_out[(uint64_t)s * 256ull + i] = (bfloat)metal::precise::tanh(vals[2]);
    }
}

// Move 37 R3: Compile-time templated Multi-Stream / Multi-Branch Q8_0 Markov Logits (zero inner branches, 1x base_logits when SHARED_BL!)
template <uint NS, bool SHARED_BL>
inline void markov_logits_q8_impl(
    device const float* base_logits, device const char* fold_w_q8, device const float* fold_w_sc,
    device const bfloat* fold_b, device const bfloat* latents,
    device float* grp_val, device uint* grp_idx, device float* grp_sum,
    threadgroup float* sh_lat, threadgroup float* sv, threadgroup uint* si, threadgroup float& tg_max_val,
    constant InkMarkovLogitsParams& p, uint stride_s, uint tg, uint tid, uint sg, uint lane
) {
    float sc_d = fold_w_sc[tid];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) {
        sh_lat[s * 256u + tid] = (float)latents[(uint64_t)s * 256ull + tid] * sc_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float a[NS];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) a[s] = 0.0f;
    if (v < p.V) {
        float fb = (float)fold_b[v];
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NS; ++s) a[s] = fb;
        for (uint d = 0u; d < 256u; ++d) {
            float w = (float)fold_w_q8[(uint64_t)d * p.V + v];
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < NS; ++s) a[s] = fma(sh_lat[s * 256u + d], w, a[s]);
        }
    }

    float bl_shared = (SHARED_BL && v < p.V) ? base_logits[(uint64_t)p.step * p.V + v] : 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) {
        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        if (v < p.V) {
            float bl = SHARED_BL ? bl_shared
                : base_logits[(uint64_t)((stride_s > 0u) ? (s * stride_s + p.step) : (s * 8u + 1u + p.step)) * p.V + v];
            lv = softcap_f32(bl + (float)(bfloat)a[s], 30.0f);
            li = v;
        }
        float my_lv = lv;
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            uint oi  = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sv[0]; uint bi = si[0];
            for (uint j = 1u; j < 8u; ++j) {
                if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
            }
            tg_max_val = bv;
            grp_val[(uint64_t)s * p.n_groups + tg] = bv;
            grp_idx[(uint64_t)s * p.n_groups + tg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
        float es = simd_sum(e_val);
        if (lane == 0u) sv[sg] = es;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_e = 0.0f;
            for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
            grp_sum[(uint64_t)s * p.n_groups + tg] = tot_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Move 37 Batched Multi-Stream Q8_0 Markov Logits: reads 51.2 MB fold_w_q8 ONCE across ALL n_active streams (4x less DRAM!)
// Grid: (n_groups, 1, 1), TG: (256, 1, 1); p._pad = (n_active & 0xF) | (stride_s << 4) | (shared_bl << 12)
kernel void ink_dspark_markov_logits_q8_batch(
    device const float* base_logits [[buffer(0)]],
    device const char* fold_w_q8    [[buffer(1)]],
    device const float* fold_w_sc   [[buffer(2)]],
    device const bfloat* fold_b     [[buffer(3)]],
    device const bfloat* latents    [[buffer(4)]],
    device float* grp_val           [[buffer(5)]],
    device uint* grp_idx            [[buffer(6)]],
    device float* grp_sum           [[buffer(7)]],
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[4 * 256];
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    uint ns = p._pad & 0xFu;
    uint stride_s = (p._pad >> 4) & 0xFFu;
    if ((p._pad & 0x1000u) != 0u) {
        if (ns == 2u)      markov_logits_q8_impl<2u, true>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else if (ns == 3u) markov_logits_q8_impl<3u, true>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else               markov_logits_q8_impl<4u, true>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
    } else {
        if (ns == 2u)      markov_logits_q8_impl<2u, false>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else if (ns == 3u) markov_logits_q8_impl<3u, false>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else               markov_logits_q8_impl<4u, false>(base_logits, fold_w_q8, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
    }
}

// Move 37 R3: Compile-time templated Multi-Stream / Multi-Branch Q4 Markov Logits (zero inner branches, 1x base_logits when SHARED_BL!)
template <uint NS, bool SHARED_BL>
inline void markov_logits_q4_impl(
    device const float* base_logits, device const uchar* fold_w_q4, device const float* fold_w_sc,
    device const bfloat* fold_b, device const bfloat* latents,
    device float* grp_val, device uint* grp_idx, device float* grp_sum,
    threadgroup float* sh_lat, threadgroup float* sv, threadgroup uint* si, threadgroup float& tg_max_val,
    constant InkMarkovLogitsParams& p, uint stride_s, uint tg, uint tid, uint sg, uint lane
) {
    float sc_d = fold_w_sc[tid];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) {
        sh_lat[s * 256u + tid] = (float)latents[(uint64_t)s * 256ull + tid] * sc_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float a[NS];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) a[s] = 0.0f;
    if (v < p.V) {
        float fb = (float)fold_b[v];
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NS; ++s) a[s] = fb;
        for (uint dp = 0u; dp < 128u; ++dp) {
            uchar pk = fold_w_q4[(uint64_t)dp * p.V + v];
            float q0 = (float)((int)(pk & 15u) - 7);
            float q1 = (float)((int)(pk >> 4u) - 7);
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < NS; ++s) {
                a[s] = fma(sh_lat[s * 256u + 2u * dp + 0u], q0, fma(sh_lat[s * 256u + 2u * dp + 1u], q1, a[s]));
            }
        }
    }

    float bl_shared = (SHARED_BL && v < p.V) ? base_logits[(uint64_t)p.step * p.V + v] : 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < NS; ++s) {
        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        if (v < p.V) {
            float bl = SHARED_BL ? bl_shared
                : base_logits[(uint64_t)((stride_s > 0u) ? (s * stride_s + p.step) : (s * 8u + 1u + p.step)) * p.V + v];
            lv = softcap_f32(bl + (float)(bfloat)a[s], 30.0f);
            li = v;
        }
        float my_lv = lv;
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            uint oi  = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sv[0]; uint bi = si[0];
            for (uint j = 1u; j < 8u; ++j) {
                if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
            }
            tg_max_val = bv;
            grp_val[(uint64_t)s * p.n_groups + tg] = bv;
            grp_idx[(uint64_t)s * p.n_groups + tg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
        float es = simd_sum(e_val);
        if (lane == 0u) sv[sg] = es;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_e = 0.0f;
            for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
            grp_sum[(uint64_t)s * p.n_groups + tg] = tot_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Move 37 Wave 4C: Batched Multi-Stream SLC-Resident Q4 Markov Logits (25.6 MB read ONCE across ALL n_active streams!)
// Grid: (n_groups, 1, 1), TG: (256, 1, 1); p._pad = (n_active & 0xF) | (stride_s << 4) | (shared_bl << 12)
kernel void ink_dspark_markov_logits_q4_batch(
    device const float* base_logits [[buffer(0)]],
    device const uchar* fold_w_q4   [[buffer(1)]], // [128, V] packed 2x4-bit
    device const float* fold_w_sc   [[buffer(2)]], // [256]
    device const bfloat* fold_b     [[buffer(3)]], // [V]
    device const bfloat* latents    [[buffer(4)]], // [n_active, 256]
    device float* grp_val           [[buffer(5)]], // [n_active, n_groups]
    device uint* grp_idx            [[buffer(6)]], // [n_active, n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_active, n_groups]
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[4 * 256];
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    uint ns = p._pad & 0xFu;
    uint stride_s = (p._pad >> 4) & 0xFFu;
    if ((p._pad & 0x1000u) != 0u) {
        if (ns == 2u)      markov_logits_q4_impl<2u, true>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else if (ns == 3u) markov_logits_q4_impl<3u, true>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else               markov_logits_q4_impl<4u, true>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
    } else {
        if (ns == 2u)      markov_logits_q4_impl<2u, false>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else if (ns == 3u) markov_logits_q4_impl<3u, false>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
        else               markov_logits_q4_impl<4u, false>(base_logits, fold_w_q4, fold_w_sc, fold_b, latents, grp_val, grp_idx, grp_sum, sh_lat, sv, si, tg_max_val, p, stride_s, tg, tid, sg, lane);
    }
}

// Batched Multi-Stream Markov Reduce (Grid: (n_active, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_reduce_batch(
    device const float* grp_val [[buffer(0)]],
    device const uint* grp_idx  [[buffer(1)]],
    device const float* grp_sum [[buffer(2)]],
    device uint* draft_toks     [[buffer(3)]],
    device float* draft_conf    [[buffer(4)]],
    constant InkMarkovLogitsParams& p [[buffer(5)]],
    uint s                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (s >= (p._pad & 0xFu)) return;
    device const float* gv = grp_val + (uint64_t)s * p.n_groups;
    device const uint*  gi = grp_idx + (uint64_t)s * p.n_groups;
    device const float* gs = grp_sum + (uint64_t)s * p.n_groups;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        float v = gv[g]; uint idx = gi[g];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi  = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float gmax;
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rv = sv[0]; uint ri = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > rv || (sv[j] == rv && si[j] < ri)) { rv = sv[j]; ri = si[j]; }
        }
        gmax = rv;
        draft_toks[s * 8u + p.step + 1u] = ri;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float zloc = 0.0f;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        zloc += gs[g] * metal::precise::exp(gv[g] - gmax);
    }
    float zs = simd_sum(zloc);
    if (lane == 0u) sv[sg] = zs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float Z = 0.0f;
        for (uint j = 0u; j < 8u; ++j) Z += sv[j];
        draft_conf[s * 8u + p.step] = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
    }
}

// Move 37 R3: Zero-Extra-DRAM Step-0 Top-4 Q8_0 Markov Logits (exact Q8 precision + Top-4 distinct candidates!)
// Grid: (n_groups, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits_q8_top4(
    device const float* base_logits [[buffer(0)]],
    device const char* fold_w_q8    [[buffer(1)]],
    device const float* fold_w_sc   [[buffer(2)]],
    device const bfloat* fold_b     [[buffer(3)]],
    device const bfloat* latent     [[buffer(4)]],
    device float* grp_val           [[buffer(5)]], // [4, n_groups]
    device uint* grp_idx            [[buffer(6)]], // [4, n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_groups]
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid] * fold_w_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float my_lv = -INFINITY;
    uint my_li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint d = 0u; d < 256u; ++d) {
            acc = fma(sh_lat[d], (float)fold_w_q8[(uint64_t)d * p.V + v], acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        my_lv = softcap_f32(raw, 30.0f);
        my_li = v;
    }

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    threadgroup uint picked_idx;

    float cur_lv = my_lv;
    uint cur_li = my_li;
    for (uint rank = 0u; rank < 4u; ++rank) {
        float lv = cur_lv;
        uint li = cur_li;
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            uint oi  = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sv[0]; uint bi = si[0];
            for (uint j = 1u; j < 8u; ++j) {
                if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
            }
            if (rank == 0u) tg_max_val = bv;
            picked_idx = bi;
            grp_val[(uint64_t)rank * p.n_groups + tg] = bv;
            grp_idx[(uint64_t)rank * p.n_groups + tg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_li == picked_idx) { cur_lv = -INFINITY; cur_li = 0xFFFFFFFFu; }
    }

    float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
    float es = simd_sum(e_val);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
        grp_sum[tg] = tot_e;
    }
}

// Move 37 R3: Zero-Extra-DRAM Step-0 Top-4 Q4 Markov Logits (extracts Top-4 distinct candidates + exp-sum in 1 pass!)
// Grid: (n_groups, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits_q4_top4(
    device const float* base_logits [[buffer(0)]],
    device const uchar* fold_w_q4   [[buffer(1)]],
    device const float* fold_w_sc   [[buffer(2)]],
    device const bfloat* fold_b     [[buffer(3)]],
    device const bfloat* latent     [[buffer(4)]],
    device float* grp_val           [[buffer(5)]], // [4, n_groups]
    device uint* grp_idx            [[buffer(6)]], // [4, n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_groups]
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid] * fold_w_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float my_lv = -INFINITY;
    uint my_li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint dp = 0u; dp < 128u; ++dp) {
            uchar pk = fold_w_q4[(uint64_t)dp * p.V + v];
            float q0 = (float)((int)(pk & 15u) - 7);
            float q1 = (float)((int)(pk >> 4u) - 7);
            acc = fma(sh_lat[2u * dp + 0u], q0, fma(sh_lat[2u * dp + 1u], q1, acc));
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        my_lv = softcap_f32(raw, 30.0f);
        my_li = v;
    }

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_val;
    threadgroup uint picked_idx;

    float cur_lv = my_lv;
    uint cur_li = my_li;
    for (uint rank = 0u; rank < 4u; ++rank) {
        float lv = cur_lv;
        uint li = cur_li;
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            uint oi  = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sv[0]; uint bi = si[0];
            for (uint j = 1u; j < 8u; ++j) {
                if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
            }
            if (rank == 0u) tg_max_val = bv;
            picked_idx = bi;
            grp_val[(uint64_t)rank * p.n_groups + tg] = bv;
            grp_idx[(uint64_t)rank * p.n_groups + tg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_li == picked_idx) { cur_lv = -INFINITY; cur_li = 0xFFFFFFFFu; }
    }

    float e_val = (v < p.V) ? metal::precise::exp(my_lv - tg_max_val) : 0.0f;
    float es = simd_sum(e_val);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot_e += sv[j];
        grp_sum[tg] = tot_e;
    }
}

// Move 37 R3: Global Top-4 Step-0 Reduce + Replicate RNN state[0] -> state[1..3] for parallel multi-branch rollout!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_reduce_top4(
    device const float* grp_val [[buffer(0)]], // [4, n_groups]
    device const uint* grp_idx  [[buffer(1)]], // [4, n_groups]
    device const float* grp_sum [[buffer(2)]], // [n_groups]
    device uint* draft_toks     [[buffer(3)]], // [4, 8] -> writes [b*8 + 1]
    device float* draft_conf    [[buffer(4)]], // [4, 8] -> writes [b*8 + 0]
    device bfloat* rnn_states   [[buffer(5)]], // [4, 256] -> copies [0] -> [1..3]
    constant InkMarkovLogitsParams& p [[buffer(6)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    // Replicate post-step-0 RNN state to branches 1..3 in parallel
    bfloat st0 = rnn_states[tid];
    rnn_states[1u * 256u + tid] = st0;
    rnn_states[2u * 256u + tid] = st0;
    rnn_states[3u * 256u + tid] = st0;

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float top_v[4];
    threadgroup uint top_i[4];

    uint total_cands = 4u * p.n_groups;
    for (uint rank = 0u; rank < 4u; ++rank) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint idx_g = tid; idx_g < total_cands; idx_g += 256u) {
            uint cand_i = grp_idx[idx_g];
            bool dup = false;
            for (uint pr = 0u; pr < rank; ++pr) {
                if (cand_i == top_i[pr]) dup = true;
            }
            if (!dup) {
                float v = grp_val[idx_g];
                if (v > bv || (v == bv && cand_i < bi)) { bv = v; bi = cand_i; }
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi  = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float rv = sv[0]; uint ri = si[0];
            for (uint j = 1u; j < 8u; ++j) {
                if (sv[j] > rv || (sv[j] == rv && si[j] < ri)) { rv = sv[j]; ri = si[j]; }
            }
            top_v[rank] = rv;
            top_i[rank] = ri;
            draft_toks[rank * 8u + 1u] = ri;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float gmax = top_v[0];
    float zloc = 0.0f;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        zloc += grp_sum[g] * metal::precise::exp(grp_val[g] - gmax);
    }
    float zs = simd_sum(zloc);
    if (lane == 0u) sv[sg] = zs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float Z = 0.0f;
        for (uint j = 0u; j < 8u; ++j) Z += sv[j];
        for (uint rank = 0u; rank < 4u; ++rank) {
            draft_conf[rank * 8u + 0u] = (Z > 0.0f) ? (metal::precise::exp(top_v[rank] - gmax) / Z) : 0.0f;
        }
    }
}

// Q4_G64 affine matmul for ultra-fast DSpark draft LM head (M=7 rows x V=200058, K=4608)!
// 100% lossless since target verifies every proposed token with exact BF16 unembed!
struct InkQ4Params {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

// Move 37 R3: 6 KB High-Occupancy Half-NAX Q4_G64 matmul (BN=32, BK=64 -> 4x occupancy + linear tgid.x on 259 MB q4_unembed!)
// Grid: (ceil(N/32), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_q4_nax_m16_n32(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* Y            [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smX[16][64];
    threadgroup half smW[32][64];

    auto tX = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[0][0], extents<int, 64, 16>());
    auto tW = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 2, wh_idx = tid & 3u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = 0u; g < groups_per_row; ++g) {
        half sc = (half)(float)sr_base[g], bi = (half)(float)br_base[g];
        uint2 q4 = *(device const uint2*)(wr_base + g * 8u + wh_idx * 2u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[wr_idx][wh_idx * 16u]);
        uint wd0 = q4.x, wd1 = q4.y;
        wdst[0] = fma(sc, half4(wd0 & 15u, (wd0 >> 4u) & 15u, (wd0 >> 8u) & 15u, (wd0 >> 12u) & 15u), bi);
        wdst[1] = fma(sc, half4((wd0 >> 16u) & 15u, (wd0 >> 20u) & 15u, (wd0 >> 24u) & 15u, wd0 >> 28u), bi);
        wdst[2] = fma(sc, half4(wd1 & 15u, (wd1 >> 4u) & 15u, (wd1 >> 8u) & 15u, (wd1 >> 12u) & 15u), bi);
        wdst[3] = fma(sc, half4((wd1 >> 16u) & 15u, (wd1 >> 20u) & 15u, (wd1 >> 24u) & 15u, wd1 >> 28u), bi);
        threadgroup half4* xdst = (threadgroup half4*)(&smX[xr][xc]);
        if (m0 + xr < p.M) {
            ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
            xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
            xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
        } else {
            xdst[0] = half4(0); xdst[1] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (float)(bfloat)acc[i];
        }
    }
}

inline half4 ink_q4_unpack_lo(uint wd, half sc, half bi) {
    ushort4 nib = ushort4(wd & 15u, (wd >> 4u) & 15u, (wd >> 8u) & 15u, (wd >> 12u) & 15u);
    return fma(sc, as_type<half4>(nib | ushort4(0x6400u)) - half4(1024.0h), bi);
}
inline half4 ink_q4_unpack_hi(uint wd, half sc, half bi) {
    ushort4 nib = ushort4((wd >> 16u) & 15u, (wd >> 20u) & 15u, (wd >> 24u) & 15u, wd >> 28u);
    return fma(sc, as_type<half4>(nib | ushort4(0x6400u)) - half4(1024.0h), bi);
}

// Move 37 R3: Double-Buffered Magic-FP16 Q4_G64 Half-NAX for DSpark draft LM head (M=7/16 x V=200058, K=2304)!
// 1 barrier/group + DRAM prefetch overlap + bit-exact Magic-FP16 nibble unpack + linear tgid.x on 259 MB unembed!
// Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_q4_nax_m16(
    device const bfloat* X     [[buffer(0)]], // [M, K]
    device const uint* W       [[buffer(1)]], // [N, K/8] packed 4-bit
    device const bfloat* S     [[buffer(2)]], // [N, K/64]
    device const bfloat* B     [[buffer(3)]], // [N, K/64]
    device float* Y            [[buffer(4)]], // [M, N] F32 raw (uncapped)
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smX[2][16][64];
    threadgroup half smW[2][64][64];

    auto tX0 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[0][0][0], extents<int, 64, 16>());
    auto tX1 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[1][0][0], extents<int, 64, 16>());
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX0.slice<64, 16>(0, 0)),
                                                     decltype(tW0.slice<64, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3;
    uint groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    {
        half sc = (half)(float)sr_base[0], bi = (half)(float)br_base[0];
        uint4 q4 = *(device const uint4*)(wr_base + wh_idx * 4u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[0][wr_idx][wh_idx * 32u]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
            wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
        }
        threadgroup half4* xdst = (threadgroup half4*)(&smX[0][xr][xc]);
        if (m0 + xr < p.M) {
            ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + xc);
            xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
            xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
        } else {
            xdst[0] = half4(0); xdst[1] = half4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups_per_row; ++g) {
        uint cur = g & 1u, nxt = cur ^ 1u;
        if (cur == 0u) {
            auto sX = tX0.slice<64, 16>(0, 0);
            auto sW = tW0.slice<64, 16>(0, (int)(sg * 16u));
            op.run(sX, sW, acc);
        } else {
            auto sX = tX1.slice<64, 16>(0, 0);
            auto sW = tW1.slice<64, 16>(0, (int)(sg * 16u));
            op.run(sX, sW, acc);
        }
        uint gn = g + 1u;
        if (gn < groups_per_row) {
            half sc = (half)(float)sr_base[gn], bi = (half)(float)br_base[gn];
            uint4 q4 = *(device const uint4*)(wr_base + gn * 8u + wh_idx * 4u);
            threadgroup half4* wdst = (threadgroup half4*)(&smW[nxt][wr_idx][wh_idx * 32u]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint wd = q4[j];
                wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
                wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
            }
            threadgroup half4* xdst = (threadgroup half4*)(&smX[nxt][xr][xc]);
            if (m0 + xr < p.M) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + gn * 64u + xc);
                xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
                xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
            } else {
                xdst[0] = half4(0); xdst[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                Y[(uint64_t)rr * p.N + cc] = (float)(bfloat)acc[i];
            }
        }
    }
}

// Move 37 R3: Double-Buffered Magic-FP16 Q4_G64 Half-NAX -> BF16 output (for 3 DSpark draft layers!)
// BM=16, BN=64, BK=64, 4 SGs. Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_q4_bf16_nax_m16(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smX[2][16][64];
    threadgroup half smW[2][64][64];

    auto tX0 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[0][0][0], extents<int, 64, 16>());
    auto tX1 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[1][0][0], extents<int, 64, 16>());
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX0.slice<64, 16>(0, 0)),
                                                     decltype(tW0.slice<64, 16>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    {
        half sc = (half)(float)sr_base[0], bi = (half)(float)br_base[0];
        uint4 q4 = *(device const uint4*)(wr_base + wh_idx * 4u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[0][wr_idx][wh_idx * 32u]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
            wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
        }
        threadgroup half4* xdst = (threadgroup half4*)(&smX[0][xr][xc]);
        if (m0 + xr < p.M) {
            ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + xc);
            xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
            xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
        } else {
            xdst[0] = half4(0); xdst[1] = half4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups_per_row; ++g) {
        uint cur = g & 1u, nxt = cur ^ 1u;
        if (cur == 0u) {
            auto sX = tX0.slice<64, 16>(0, 0);
            auto sW = tW0.slice<64, 16>(0, (int)(sg * 16u));
            op.run(sX, sW, acc);
        } else {
            auto sX = tX1.slice<64, 16>(0, 0);
            auto sW = tW1.slice<64, 16>(0, (int)(sg * 16u));
            op.run(sX, sW, acc);
        }
        uint gn = g + 1u;
        if (gn < groups_per_row) {
            half sc = (half)(float)sr_base[gn], bi = (half)(float)br_base[gn];
            uint4 q4 = *(device const uint4*)(wr_base + gn * 8u + wh_idx * 4u);
            threadgroup half4* wdst = (threadgroup half4*)(&smW[nxt][wr_idx][wh_idx * 32u]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint wd = q4[j];
                wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
                wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
            }
            threadgroup half4* xdst = (threadgroup half4*)(&smX[nxt][xr][xc]);
            if (m0 + xr < p.M) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + gn * 64u + xc);
                xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
                xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
            } else {
                xdst[0] = half4(0); xdst[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
        }
    }
}

// Move 37 R3: Double-Buffered Magic-FP16 Split-K Q4_G64 Half-NAX (BM=16, BN=32, BK=64, 4 SGs, SK=p._pad)!
// Writes FP32 partial [SK, M, N]. Grid: (ceil(N/32), SK, ceil(M/16)), TG: (128, 1, 1)
kernel void ink_gemm_q4_nax_sk(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* partial      [[buffer(4)]], // [SK, M, N]
    constant InkQ4Params& p    [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y, SK = p._pad;
    uint m0 = tgid.z * 16u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint groups_per_row = p.K >> 6;
    uint g_per = (groups_per_row + SK - 1u) / SK;
    uint g_start = sk * g_per;
    uint g_end = min(groups_per_row, (sk + 1u) * g_per);
    if (g_start >= g_end) return;

    threadgroup half smX[2][16][64];
    threadgroup half smW[2][32][64];

    auto tX0 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[0][0][0], extents<int, 64, 16>());
    auto tX1 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(&smX[1][0][0], extents<int, 64, 16>());
    auto tW0 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(&smW[0][0][0], extents<int, 64, 32>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(&smW[1][0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX0.slice<64, 16>(0, 0)),
                                                     decltype(tW0.slice<64, 8>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3;
    uint wr_idx = tid >> 2, wh_idx = tid & 3u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    {
        half sc = (half)(float)sr_base[g_start], bi = (half)(float)br_base[g_start];
        uint2 q4 = *(device const uint2*)(wr_base + g_start * 8u + wh_idx * 2u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[0][wr_idx][wh_idx * 16u]);
        wdst[0] = ink_q4_unpack_lo(q4.x, sc, bi);
        wdst[1] = ink_q4_unpack_hi(q4.x, sc, bi);
        wdst[2] = ink_q4_unpack_lo(q4.y, sc, bi);
        wdst[3] = ink_q4_unpack_hi(q4.y, sc, bi);
        threadgroup half4* xdst = (threadgroup half4*)(&smX[0][xr][xc]);
        if (m0 + xr < p.M) {
            ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g_start * 64u + xc);
            xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
            xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
        } else {
            xdst[0] = half4(0); xdst[1] = half4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = g_start; g < g_end; ++g) {
        uint cur = (g - g_start) & 1u, nxt = cur ^ 1u;
        if (cur == 0u) {
            auto sX = tX0.slice<64, 16>(0, 0);
            auto sW = tW0.slice<64, 8>(0, (int)(sg * 8u));
            op.run(sX, sW, acc);
        } else {
            auto sX = tX1.slice<64, 16>(0, 0);
            auto sW = tW1.slice<64, 8>(0, (int)(sg * 8u));
            op.run(sX, sW, acc);
        }
        uint gn = g + 1u;
        if (gn < g_end) {
            half sc = (half)(float)sr_base[gn], bi = (half)(float)br_base[gn];
            uint2 q4 = *(device const uint2*)(wr_base + gn * 8u + wh_idx * 2u);
            threadgroup half4* wdst = (threadgroup half4*)(&smW[nxt][wr_idx][wh_idx * 16u]);
            wdst[0] = ink_q4_unpack_lo(q4.x, sc, bi);
            wdst[1] = ink_q4_unpack_hi(q4.x, sc, bi);
            wdst[2] = ink_q4_unpack_lo(q4.y, sc, bi);
            wdst[3] = ink_q4_unpack_hi(q4.y, sc, bi);
            threadgroup half4* xdst = (threadgroup half4*)(&smX[nxt][xr][xc]);
            if (m0 + xr < p.M) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + gn * 64u + xc);
                xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
                xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
            } else {
                xdst[0] = half4(0); xdst[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) partial[sk_off + (uint64_t)rr * p.N + cc] = acc[i];
        }
    }
}

// Runtime GPU BF16 -> Q4_G64 quantizer (runs once at startup for DSpark draft LM head & draft layers!)
// Grid: (N, K/64, 1), TG: (64, 1, 1)
kernel void ink_quantize_bf16_to_q4(
    device const bfloat* src   [[buffer(0)]], // [N, K]
    device uint* dst_w         [[buffer(1)]], // [N, K/8]
    device bfloat* dst_s       [[buffer(2)]], // [N, K/64]
    device bfloat* dst_b       [[buffer(3)]], // [N, K/64]
    constant InkQ4Params& p    [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x, g = tgid.y;
    if (row >= p.N) return;
    float v = (float)src[(uint64_t)row * p.K + g * 64u + tid];
    float mn = simd_min(v), mx = simd_max(v);
    threadgroup float smin[2], smax[2];
    if (lane == 0u) { smin[sg] = mn; smax[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmin = min(smin[0], smin[1]);
    float gmax = max(smax[0], smax[1]);
    float sc = (gmax - gmin) / 15.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint q = (uint)clamp((int)rint((v - gmin) * inv), 0, 15);
    threadgroup uint sq[64];
    sq[tid] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        uint word = 0u;
        for (uint j = 0u; j < 8u; ++j) word |= (sq[tid * 8u + j] << (4u * j));
        dst_w[(uint64_t)row * (p.K >> 3) + g * 8u + tid] = word;
    }
    if (tid == 0u) {
        dst_s[(uint64_t)row * (p.K >> 6) + g] = (bfloat)sc;
        dst_b[(uint64_t)row * (p.K >> 6) + g] = (bfloat)gmin;
    }
}


// ============================================================================
// Move 37 Wave 1A: Barrier-Wave Elimination + Zero-Spill Chunk-4 Grouped MoE
// ============================================================================

// Fused 3-controller forget/gain mix + RMSNorm -> norm_q, norm_k, norm_v (eliminates 24 barriers/step!)
// Grid: (M, 3, 1), TG: (256, 1, 1)
kernel void ink_ctrl_apply_norm_qkv(
    device const float* ar0      [[buffer(0)]],
    device const float* ar1      [[buffer(1)]],
    device const float* ar2      [[buffer(2)]],
    device const float* msg_4    [[buffer(3)]],
    device const bfloat* st0     [[buffer(4)]],
    device const bfloat* st1     [[buffer(5)]],
    device const bfloat* st2     [[buffer(6)]],
    device const bfloat* fw0     [[buffer(7)]],
    device const bfloat* gw0     [[buffer(8)]],
    device const bfloat* fw1     [[buffer(9)]],
    device const bfloat* gw1     [[buffer(10)]],
    device const bfloat* fw2     [[buffer(11)]],
    device const bfloat* gw2     [[buffer(12)]],
    device const bfloat* nw0     [[buffer(13)]],
    device const bfloat* nw1     [[buffer(14)]],
    device const bfloat* nw2     [[buffer(15)]],
    device bfloat* out0          [[buffer(16)]],
    device bfloat* out1          [[buffer(17)]],
    device bfloat* out2          [[buffer(18)]],
    constant InkLoopParams& p    [[buffer(19)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x, ci = tgid.y;
    if (row >= p.rows || ci >= 3u) return;
    device const bfloat* st  = (ci == 0u) ? st0  : (ci == 1u ? st1  : st2);
    device const bfloat* fw  = (ci == 0u) ? fw0  : (ci == 1u ? fw1  : fw2);
    device const bfloat* gw  = (ci == 0u) ? gw0  : (ci == 1u ? gw1  : gw2);
    device const bfloat* nw  = (ci == 0u) ? nw0  : (ci == 1u ? nw1  : nw2);
    device const float* src  = (p._pad == 0u || ci == 0u) ? ar0 : (ci == 1u ? ar1 : ar2);
    device bfloat* dst       = (ci == 0u) ? out0 : (ci == 1u ? out1 : out2);

    threadgroup float sh_s[64];
    if (tid < 64u) sh_s[tid] = (float)st[(uint64_t)row * 64ull + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fg[9] = {0,0,0,0,0,0,0,0,0};
    float gn[9] = {0,0,0,0,0,0,0,0,0};
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        device const bfloat* fr = fw + (uint64_t)r * INK_H;
        device const bfloat* gr = gw + (uint64_t)r * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            fg[k] = fma(sv, (float)fr[d], fg[k]);
            gn[k] = fma(sv, (float)gr[d], gn[k]);
        }
    }

    device const float* xp = src + (uint64_t)row * INK_H;
    device const float* mp = msg_4 + ((uint64_t)row * 4ull + ci) * INK_H;
    float hr[9];
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float h = (1.0f - metal::precise::tanh(fg[k])) * xp[d] + metal::precise::tanh(gn[k]) * mp[d];
        hr[k] = h;
        ss += h * h;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);

    device bfloat* odst = dst + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        odst[d] = (bfloat)(hr[k] * inv * (float)nw[d]);
    }
}

// Fused K/V short/dynamic conv + Q/K/V/R L2-clip & unit-RMS + KV cache write (eliminates 48 barriers + 96 dispatches!)
struct InkFusedConvPrepParams {
    uint rows;
    uint in_stride;
    uint r_col_off;
    uint kv_ring;
    uint prep_flags;     // bit0: is_global (dynamic conv + log_tau), bit1: hm_q, bit2: tree_mode
    uint log_floor;
    float log_alpha;
    uint tree_base_pos;
    uint64_t slot_kv_stride;
    uint k_stride;
    uint k_col_off;
    uint v_stride;
    uint v_col_off;
    uint conv_flags;     // bit4: save_xp, bit5: var_rows, bit6: tree_mode
    uint n_slots;
    uint rows_per_slot;
    uint _pad0;
    uint slot_off[64];
    uint slot_cnt[64];
    uint slot_id[64];
};

// Grid: (max(M, n_slots), 40, 1), TG: (128, 1, 1)
//   tgid.y in [0..23]:  Q+R head prep (for row = tgid.x < rows)
//   tgid.y in [24..31]: K conv (static or dynamic) + K L2-clip -> k_cache (for slot = tgid.x < n_slots)
//   tgid.y in [32..39]: V conv (static or dynamic) + V unit-RMS -> v_cache (for slot = tgid.x < n_slots)
kernel void ink_conv_qkv_prep(
    device const bfloat* q_in     [[buffer(0)]],
    device const bfloat* k_src    [[buffer(1)]],
    device const bfloat* v_src    [[buffer(2)]],
    device const bfloat* k_w      [[buffer(3)]], // local [1024, 4] or global [4, 1024]
    device const bfloat* v_w      [[buffer(4)]], // local [1024, 4] or global [4, 1024]
    device float* k_st            [[buffer(5)]], // [n_slots, 3, 1024]
    device float* v_st            [[buffer(6)]], // [n_slots, 3, 1024]
    device float* xp_k            [[buffer(7)]],
    device float* xp_v            [[buffer(8)]],
    device const bfloat* q_scale  [[buffer(9)]],
    device const bfloat* r_scale  [[buffer(10)]],
    device const uint* row_pos    [[buffer(11)]],
    device const uint* row_slot   [[buffer(12)]],
    device bfloat* q_out          [[buffer(13)]],
    device bfloat* r_out          [[buffer(14)]],
    device bfloat* k_cache        [[buffer(15)]],
    device bfloat* v_cache        [[buffer(16)]],
    constant InkFusedConvPrepParams& p [[buffer(17)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint work = tgid.y;
    const bool is_glob   = (p.prep_flags & 1u) != 0u;
    const bool hm_q      = (p.prep_flags & 2u) != 0u;
    const bool tree_m    = (p.prep_flags & 4u) != 0u;
    threadgroup float red[4];

    if (work < 24u) {
        uint row = tgid.x;
        if (row >= p.rows) return;
        uint h = work;
        uint pos = row_pos[row];
        float tau = 1.0f;
        if (is_glob && (pos + 1u) > p.log_floor) {
            tau = 1.0f + p.log_alpha * metal::precise::log((float)(pos + 1u) / (float)p.log_floor);
        }
        float qv = (float)q_in[(uint64_t)row * p.in_stride + h * 128u + tid] * (float)q_scale[h * 128u + tid];
        float s = simd_sum(qv * qv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        float clip = min(INK_QK_CLIP / (norm + 1e-6f), 1.0f);
        bfloat qc = (bfloat)(qv * clip);
        if (is_glob) qc = (bfloat)((float)qc * tau);
        if (hm_q) q_out[((uint64_t)h * p.rows + row) * 128ull + tid] = qc;
        else      q_out[((uint64_t)row * 24ull + h) * 128ull + tid] = qc;

        if (sg == 0u) {
            float rv = (lane < 16u)
                ? ((float)q_in[(uint64_t)row * p.in_stride + p.r_col_off + h * 16u + lane] * (float)r_scale[h * 16u + lane])
                : 0.0f;
            float rs = rv * rv;
            rs += simd_shuffle_xor(rs, 1u);
            rs += simd_shuffle_xor(rs, 2u);
            rs += simd_shuffle_xor(rs, 4u);
            rs += simd_shuffle_xor(rs, 8u);
            if (lane < 16u) {
                float rclip = min(INK_REL_CLIP / (metal::precise::sqrt(rs) + 1e-6f), 1.0f);
                bfloat rc = (bfloat)(rv * rclip);
                if (is_glob) rc = (bfloat)((float)rc * tau);
                if (hm_q) r_out[((uint64_t)h * p.rows + row) * 16ull + lane] = rc;
                else      r_out[((uint64_t)row * 24ull + h) * 16ull + lane] = rc;
            }
        }
        return;
    }

    uint slot_i = tgid.x;
    if (slot_i >= p.n_slots) return;
    const bool is_v     = (work >= 32u);
    const uint kh       = is_v ? (work - 32u) : (work - 24u);
    const uint c        = kh * 128u + tid;
    const bool save_xp  = (p.conv_flags & 16u) != 0u;
    const bool var_rows = (p.conv_flags & 32u) != 0u;
    const bool conv_tm  = (p.conv_flags & 64u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot_i] : slot_i;

    device const bfloat* src = is_v ? v_src : k_src;
    device const bfloat* w   = is_v ? v_w   : k_w;
    device float* st_base    = is_v ? v_st  : k_st;
    device float* xp_base    = is_v ? xp_v  : xp_k;
    device bfloat* cache     = is_v ? v_cache : k_cache;
    uint x_stride  = is_v ? p.v_stride  : p.k_stride;
    uint x_col_off = is_v ? p.v_col_off : p.k_col_off;

    device float* st = st_base + (uint64_t)phys_slot * 3ull * 1024ull;
    float s0 = st[0u * 1024u + c];
    float s1 = st[1u * 1024u + c];
    float s2 = st[2u * 1024u + c];

    float w0, w1, w2, w3;
    if (!is_glob) {
        w0 = (float)w[c * 4u + 0u];
        w1 = (float)w[c * 4u + 1u];
        w2 = (float)w[c * 4u + 2u];
        w3 = (float)w[c * 4u + 3u];
    } else {
        w0 = (float)w[0u * 1024u + c];
        w1 = (float)w[1u * 1024u + c];
        w2 = (float)w[2u * 1024u + c];
        w3 = (float)w[3u * 1024u + c];
    }

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_base + (uint64_t)phys_slot * xp_stride * 1024ull) : nullptr;
    if (save_xp) {
        xp[0u * 1024u + c] = s0;
        xp[1u * 1024u + c] = s1;
        xp[2u * 1024u + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot_i] : (slot_i * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot_i] : p.rows_per_slot;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (uint t = 0u; t < row_cnt; ++t) {
        if (conv_tm && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
            s0 = a0; s1 = a1; s2 = a2;
        }
        uint row = row_base + t;
        device const bfloat* xrow = src + (uint64_t)row * x_stride;
        float own = (float)xrow[x_col_off + c];
        if (save_xp) xp[(3u + t) * 1024u + c] = own;

        float val;
        if (!is_glob) {
            float conv = (float)(bfloat)(w0 * s0 + w1 * s1 + w2 * s2 + w3 * own);
            val = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        } else {
            device const bfloat* drow = xrow + 1024u + kh * 4u;
            float acc = own * (w0 + (float)drow[0])
                      + s2  * (w1 + (float)drow[1])
                      + s1  * (w2 + (float)drow[2])
                      + s0  * (w3 + (float)drow[3]);
            val = (float)(bfloat)((acc + own) * INK_DCONV_SCALE);
        }
        s0 = s1; s1 = s2; s2 = own;
        if (conv_tm && t == 0u) { a0 = s0; a1 = s1; a2 = s2; }

        float ss = simd_sum(val * val);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = red[0] + red[1] + red[2] + red[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pos = row_pos[row];
        uint phys_pos = tree_m ? (p.tree_base_pos + row) : pos;
        uint rslot = row_slot[row];
        uint kpos = is_glob ? phys_pos : (phys_pos % p.kv_ring);
        uint64_t dst = (uint64_t)rslot * p.slot_kv_stride + ((uint64_t)kh * p.kv_ring + kpos) * 128ull + tid;
        if (!is_v) {
            float clip = min(INK_QK_CLIP / (metal::precise::sqrt(tot) + 1e-6f), 1.0f);
            cache[dst] = (bfloat)(val * clip);
        } else {
            float inv = metal::precise::rsqrt(tot / 128.0f + INK_EPS);
            cache[dst] = (bfloat)(val * inv);
        }
    }
    st[0u * 1024u + c] = s0;
    st[1u * 1024u + c] = s1;
    st[2u * 1024u + c] = s2;
}

// Fused O_proj [M, 3072] x [2304, 3072]^T + attn_sconv (+ residual h_buf) -> res_buf (F32) for M=1..8!
// Eliminates 48 barriers + 48 dispatches + 48 o_out DRAM round-trips per forward pass!
// Grid: (ceil(H/4) = 576, 1, 1), TG: (128, 1, 1) -> 4 SGs x 1 channel/SG!
template <uint MB>
inline void gemv_o_sconv_impl(
    device const bfloat* X, device const bfloat* W, device const bfloat* sw,
    device float* state, device const bfloat* h_res, device float* res_out,
    device float* xp_out, constant InkConvParams& p, threadgroup float* sm_vals,
    uint tgid, uint sg, uint lane
) {
    uint num_tiles = (INK_H + 3u) >> 2;
    uint c = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (c >= INK_H) return;
    constexpr uint K = 3072u;
    device const bfloat* w0 = W + (uint64_t)c * K;

    float a0[MB];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) a0[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        float4 wa = float4(as_type<bfloat4>(wr0.x)), wb = float4(as_type<bfloat4>(wr0.y));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MB; ++m) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)m * K + k);
            a0[m] += dot(wa, float4(as_type<bfloat4>(xr.x))) + dot(wb, float4(as_type<bfloat4>(xr.y)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MB; ++m) {
        float s = simd_sum(a0[m]);
        if (lane == 0u) sm_vals[sg * 8u + m] = (float)(bfloat)s;
    }
    if (lane != 0u) return;

    const bool has_res   = (p.flags & 8u) != 0u;
    const bool save_xp   = (p.flags & 16u) != 0u;
    const bool var_rows  = (p.flags & 32u) != 0u;
    const bool tree_mode = (p.flags & 64u) != 0u;
    float cw0 = (float)sw[c * 4u + 0u];
    float cw1 = (float)sw[c * 4u + 1u];
    float cw2 = (float)sw[c * 4u + 2u];
    float cw3 = (float)sw[c * 4u + 3u];
    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);

    for (uint sl = 0u; sl < p.n_slots; ++sl) {
        uint phys_slot = var_rows ? p.slot_id[sl] : sl;
        device float* st = state + (uint64_t)phys_slot * 3ull * INK_H;
        float s0 = st[0u * INK_H + c];
        float s1 = st[1u * INK_H + c];
        float s2 = st[2u * INK_H + c];
        device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * INK_H) : nullptr;
        if (save_xp) {
            xp[0u * INK_H + c] = s0;
            xp[1u * INK_H + c] = s1;
            xp[2u * INK_H + c] = s2;
        }
        uint row_base = var_rows ? p.slot_off[sl] : (sl * p.rows_per_slot);
        uint row_cnt  = var_rows ? p.slot_cnt[sl] : p.rows_per_slot;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        for (uint t = 0u; t < row_cnt; ++t) {
            if (tree_mode && (t == p.slot_off[1] || t == p.slot_off[2] || t == p.slot_off[3])) {
                s0 = b0; s1 = b1; s2 = b2;
            }
            uint row = row_base + t;
            float own = sm_vals[sg * 8u + row];
            if (save_xp) xp[(3u + t) * INK_H + c] = own;
            float conv = (float)(bfloat)(cw0 * s0 + cw1 * s1 + cw2 * s2 + cw3 * own);
            float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
            if (has_res) o += (float)h_res[(uint64_t)row * INK_H + c];
            res_out[(uint64_t)row * INK_H + c] = o;
            s0 = s1; s1 = s2; s2 = own;
            if (tree_mode && t == 0u) { b0 = s0; b1 = s1; b2 = s2; }
        }
        st[0u * INK_H + c] = s0;
        st[1u * INK_H + c] = s1;
        st[2u * INK_H + c] = s2;
    }
}

kernel void ink_gemv_bf16_o_sconv_b1(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device const bfloat* sw    [[buffer(2)]],
    device float* state        [[buffer(3)]],
    device const bfloat* h_res [[buffer(4)]],
    device float* res_out      [[buffer(5)]],
    device float* xp_out       [[buffer(6)]],
    constant InkConvParams& p  [[buffer(7)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vals[32];
    gemv_o_sconv_impl<1u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane);
}

kernel void ink_gemv_bf16_o_sconv_mb(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device const bfloat* sw    [[buffer(2)]],
    device float* state        [[buffer(3)]],
    device const bfloat* h_res [[buffer(4)]],
    device float* res_out      [[buffer(5)]],
    device float* xp_out       [[buffer(6)]],
    constant InkConvParams& p  [[buffer(7)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vals[32];
    uint M = (p.flags & 32u) ? p.L : (p.n_slots * p.rows_per_slot);
    switch (M) {
        case 2u: gemv_o_sconv_impl<2u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        case 3u: gemv_o_sconv_impl<3u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        case 4u: gemv_o_sconv_impl<4u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        case 5u: gemv_o_sconv_impl<5u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        case 6u: gemv_o_sconv_impl<6u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        case 7u: gemv_o_sconv_impl<7u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
        default: gemv_o_sconv_impl<8u>(X, W, sw, state, h_res, res_out, xp_out, p, sm_vals, tgid, sg, lane); break;
    }
}

// Chunk-4 Router Select + Tile Builder (emits InkNaxTile chunks of <= 4 routes for zero-spill MoE!)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_router_select_and_tiles4(
    device const float* partial     [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device uint* out_ids            [[buffer(2)]],
    device float* out_weights       [[buffer(3)]],
    device InkNaxTile* tiles        [[buffer(4)]],
    device uint* sorted_routes      [[buffer(5)]],
    device uint* indirect_gu        [[buffer(6)]],
    device uint* indirect_down      [[buffer(7)]],
    constant InkFusedRouteBucketParams& p [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup uint sm_ids[32u * 8u];
    uint stride = p.M * 128u;
    for (uint row = sg; row < p.M; row += 8u) {
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            float lv = 0.0f;
            for (uint sk = 0u; sk < p.SK; ++sk) lv += partial[(uint64_t)sk * stride + row * 128u + e];
            float sc = sigmoid_f32(lv);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                sm_ids[row * 8u + t] = chosen[t];
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }

    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_routes = p.M * 8u;
    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 4u) {
                tiles[n_tiles++] = InkNaxTile{e, acc + off, min(4u, c - off)};
            }
            acc += c;
        }
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_tiles;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

kernel void ink_moe_build_tiles4(
    device const uint* inds         [[buffer(0)]],
    device InkNaxTile* tiles        [[buffer(1)]],
    device uint* sorted_routes      [[buffer(2)]],
    device uint* indirect_gu        [[buffer(3)]],
    device uint* indirect_down      [[buffer(4)]],
    constant InkBucketParams& p     [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 4u) {
                tiles[n_tiles++] = InkNaxTile{e, acc + off, min(4u, c - off)};
            }
            acc += c;
        }
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_tiles;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// Zero-Spill NVFP4 Grouped-4 Gate+Up (CNT <= 4 -> <40 regs/thread, 3-4x M5 Ultra cold-DRAM occupancy!)
template <uint CNT>
inline void moe_gu_nv_c4(
    uint base, uint j, uint lane, float phi,
    device const bfloat* X, device const uint* sorted_routes,
    device const uchar* gw, device const uchar* uw,
    device const uchar* gs, device const uchar* us,
    device bfloat* mid, constant InkMoeParams& p)
{
    uint routes[CNT], toks[CNT];
    float ga[CNT], ua[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        toks[i] = routes[i] / p.top_k;
        ga[i] = 0.0f; ua[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 vg = *(device const uint2*)(gw + off);
        uint2 vu = *(device const uint2*)(uw + off);
        half scg = fp8_e4m3_to_half(gs[g]);
        half scu = fp8_e4m3_to_half(us[g]);
        {
            uchar4 bg = as_type<uchar4>(vg.x), bu = as_type<uchar4>(vu.x);
            float4 wg0 = float4(half4(FP4_PAIR_H[bg.x], FP4_PAIR_H[bg.y]) * scg);
            float4 wg1 = float4(half4(FP4_PAIR_H[bg.z], FP4_PAIR_H[bg.w]) * scg);
            float4 wu0 = float4(half4(FP4_PAIR_H[bu.x], FP4_PAIR_H[bu.y]) * scu);
            float4 wu1 = float4(half4(FP4_PAIR_H[bu.z], FP4_PAIR_H[bu.w]) * scu);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(wg0, x0) + dot(wg1, x1);
                ua[i] += dot(wu0, x0) + dot(wu1, x1);
            }
        }
        {
            uchar4 bg = as_type<uchar4>(vg.y), bu = as_type<uchar4>(vu.y);
            float4 wg0 = float4(half4(FP4_PAIR_H[bg.x], FP4_PAIR_H[bg.y]) * scg);
            float4 wg1 = float4(half4(FP4_PAIR_H[bg.z], FP4_PAIR_H[bg.w]) * scg);
            float4 wu0 = float4(half4(FP4_PAIR_H[bu.x], FP4_PAIR_H[bu.y]) * scu);
            float4 wu1 = float4(half4(FP4_PAIR_H[bu.z], FP4_PAIR_H[bu.w]) * scu);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                ga[i] += dot(wg0, x0) + dot(wg1, x1);
                ua[i] += dot(wu0, x0) + dot(wu1, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float gv = simd_sum(ga[i]) * phi, uv = simd_sum(ua[i]) * phi;
        if (lane == 0u) mid[(uint64_t)routes[i] * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

kernel void ink_moe_gu_nvfp4_grp4(
    device const bfloat* X           [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device bfloat* mid               [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (j >= p.N) return;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t base_r = (uint64_t)tl.expert * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * kb;
    device const uchar* uw = gw + kb;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;
    float phi = phi13[tl.expert];

    switch (tl.count) {
        case 4u: moe_gu_nv_c4<4>(tl.start, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        case 3u: moe_gu_nv_c4<3>(tl.start, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        case 2u: moe_gu_nv_c4<2>(tl.start, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        default: moe_gu_nv_c4<1>(tl.start, j, lane, phi, X, sorted_routes, gw, uw, gs, us, mid, p); break;
    }
}

template <uint CNT>
inline void moe_dn_nv_c4(
    uint base, uint rb, uint r0, uint r1, uint lane, float phi,
    device const bfloat* mid, device const uint* sorted_routes,
    device const uchar* d0, device const uchar* d1,
    device const uchar* sc0, device const uchar* sc1,
    device bfloat* down_out, constant InkMoeParams& p)
{
    uint routes[CNT];
    float a0[CNT], a1[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        a0[i] = 0.0f; a1[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v0 = *(device const uint2*)(d0 + off);
        uint2 v1 = *(device const uint2*)(d1 + off);
        half s0 = fp8_e4m3_to_half(sc0[g]), s1 = fp8_e4m3_to_half(sc1[g]);
        {
            uchar4 b0 = as_type<uchar4>(v0.x), b1 = as_type<uchar4>(v1.x);
            float4 w0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * s0);
            float4 w0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * s0);
            float4 w1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * s1);
            float4 w1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * s1);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
        {
            uchar4 b0 = as_type<uchar4>(v0.y), b1 = as_type<uchar4>(v1.y);
            float4 w0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * s0);
            float4 w0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * s0);
            float4 w1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * s1);
            float4 w1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * s1);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < CNT; ++i) {
                ulong2 xr = *(device const ulong2*)(mid + (uint64_t)routes[i] * p.K + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float o0 = simd_sum(a0[i]) * phi, o1 = simd_sum(a1[i]) * phi;
        if (lane == 0u) {
            device bfloat* dst = down_out + (uint64_t)routes[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        }
    }
}

kernel void ink_moe_down_nvfp4_grp4(
    device const bfloat* mid         [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = w2 + ((uint64_t)tl.expert * p.N + r0) * kb;
    device const uchar* d1 = w2 + ((uint64_t)tl.expert * p.N + r1) * kb;
    device const uchar* sc0 = s2 + ((uint64_t)tl.expert * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)tl.expert * p.N + r1) * kg;
    float phi = phi2[tl.expert];

    switch (tl.count) {
        case 4u: moe_dn_nv_c4<4>(tl.start, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        case 3u: moe_dn_nv_c4<3>(tl.start, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        case 2u: moe_dn_nv_c4<2>(tl.start, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        default: moe_dn_nv_c4<1>(tl.start, rb, r0, r1, lane, phi, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
    }
}

kernel void ink_moe_gu_mxfp8_grp4(
    device const bfloat* X           [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid               [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (j >= p.N) return;
    uint64_t kg = p.K >> 5;
    uint64_t base_r = (uint64_t)tl.expert * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * p.K;
    device const uchar* uw = gw + p.K;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;
    switch (tl.count) {
        case 4u: moe_gu_mx_chunk<4>(tl.start, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        case 3u: moe_gu_mx_chunk<3>(tl.start, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        case 2u: moe_gu_mx_chunk<2>(tl.start, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
        default: moe_gu_mx_chunk<1>(tl.start, j, lane, X, sorted_routes, gw, uw, gs, us, mid, p); break;
    }
}

kernel void ink_moe_down_mxfp8_grp4(
    device const bfloat* mid         [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kg = p.K >> 5;
    device const uchar* d0 = w2 + ((uint64_t)tl.expert * p.N + r0) * p.K;
    device const uchar* d1 = w2 + ((uint64_t)tl.expert * p.N + r1) * p.K;
    device const uchar* sc0 = s2 + ((uint64_t)tl.expert * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)tl.expert * p.N + r1) * kg;
    switch (tl.count) {
        case 4u: moe_dn_mx_chunk<4>(tl.start, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        case 3u: moe_dn_mx_chunk<3>(tl.start, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        case 2u: moe_dn_mx_chunk<2>(tl.start, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
        default: moe_dn_mx_chunk<1>(tl.start, rb, r0, r1, lane, mid, sorted_routes, d0, d1, sc0, sc1, down_out, p); break;
    }
}


// ============================================================================
// Move 37 Wave 2A: 8-SG BM=128 Single-Buffered 8KB Zero-smX Direct-Device NAX MoE Prefill!
// ============================================================================

kernel void ink_moe_gu_nvfp4_nax128(
    device half* X_sorted            [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup half smW[64][64];

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 2, wg = tid & 3u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint2 pk = *(device const uint2*)(wptr + (k0 >> 1) + wg * 8u);
        half sc = fp8_e4m3_to_half(sptr[(k0 >> 4) + wg]);
        threadgroup half4* dst = (threadgroup half4*)(&smW[wr][wg * 16u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 128>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0];
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 32u) {
        uint rcnt = min(32u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i] * phi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 256u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_nvfp4_nax128(
    device half* mid_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup half smW[64][64];
    threadgroup uint routes_tg[128];
    if (tid < 128u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 2, wg = tid & 3u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint2 pk = *(device const uint2*)(wptr + (k0 >> 1) + wg * 8u);
        half sc = fp8_e4m3_to_half(sptr[(k0 >> 4) + wg]);
        threadgroup half4* dst = (threadgroup half4*)(&smW[wr][wg * 16u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 128>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
            }
        }
    }
}

kernel void ink_moe_gu_mxfp8_nax128(
    device bfloat* X_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup bfloat smW[64][64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 2, wg = tid & 3u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wg * 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + (wg >> 1)]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[wr][wg * 16u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 128>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0];
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 32u) {
        uint rcnt = min(32u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 256u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] =
                    ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_mxfp8_nax128(
    device bfloat* mid_sorted        [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[64][64];
    threadgroup uint routes_tg[128];
    if (tid < 128u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 2, wg = tid & 3u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wg * 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + (wg >> 1)]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[wr][wg * 16u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 128>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
            }
        }
    }
}



// ============================================================================
// Move 37 Wave 2B: Single-Buffered 8KB BM=64 NAX MoE (4 TGs/core!) + Fused Prefill Combine+MLP SConv
// ============================================================================

kernel void ink_moe_gu_nvfp4_nax64_sb(
    device half* X_sorted            [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup half smW[64][64]; // 8 KB single-buffered -> 4 TGs/core!

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 pk = *(device const uint4*)(wptr + (k0 >> 1) + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + (k0 >> 4) + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0]; // 2048 floats = 32 x 64
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 32u) {
        uint rcnt = min(32u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i] * phi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 128u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_nvfp4_nax64_sb(
    device half* mid_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup half smW[64][64];
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 pk = *(device const uint4*)(wptr + (k0 >> 1) + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + (k0 >> 4) + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
            }
        }
    }
}

kernel void ink_moe_gu_mxfp8_nax64_sb(
    device bfloat* X_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup bfloat smW[64][64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + k0 + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0];
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 32u) {
        uint rcnt = min(32u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 128u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] =
                    ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_mxfp8_nax64_sb(
    device bfloat* mid_sorted        [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[64][64];
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + k0 + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        op.run(sX0, tW, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
            }
        }
    }
}


// Fused Prefill Top-8 MoE Combine + Parallel-L MLP Short Conv + Residual -> BF16 h_buf!
// Eliminates 48 barriers + 1.82 GB (4K) / 7.3 GB (16K) of moe_out_f32 DRAM traffic!
// Grid: (ceil(H/64), ceil(L/64), 1), TG: (64, 1, 1)
kernel void ink_moe_combine_mlp_sconv_prefill(
    device const bfloat* down_out [[buffer(0)]], // [L * 8, H]
    device const float* weights   [[buffer(1)]], // [L * 8]
    device const bfloat* conv_w   [[buffer(2)]], // [H, 4]
    device const float* state     [[buffer(3)]], // [3, H]
    device const float* res_in    [[buffer(4)]], // [L, H] F32
    device bfloat* h_out          [[buffer(5)]], // [L, H] BF16
    device float* xp_out          [[buffer(6)]], // [3, H] new state written by last chunk
    constant InkConvParams& p     [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint r0 = tgid.y * 64u;
    if (c >= p.C || r0 >= p.L) return;
    uint r_end = min(r0 + 64u, p.L);

    float w0 = (float)conv_w[c * 4u + 0u];
    float w1 = (float)conv_w[c * 4u + 1u];
    float w2 = (float)conv_w[c * 4u + 2u];
    float w3 = (float)conv_w[c * 4u + 3u];

    auto load_comb = [&](int idx) -> float {
        if (idx < 0) return state[(uint)(3 + idx) * p.C + c];
        uint rb = (uint)idx * 8u;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            acc += (float)down_out[(uint64_t)(rb + k) * p.C + c] * weights[rb + k];
        }
        return (float)(bfloat)acc;
    };

    float s0 = load_comb((int)r0 - 3);
    float s1 = load_comb((int)r0 - 2);
    float s2 = load_comb((int)r0 - 1);

    for (uint t = r0; t < r_end; ++t) {
        uint rb = t * 8u;
        float m_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            m_acc += (float)down_out[(uint64_t)(rb + k) * p.C + c] * weights[rb + k];
        }
        float own = (float)(bfloat)m_acc;
        float conv = (float)(bfloat)(w0 * s0 + w1 * s1 + w2 * s2 + w3 * own);
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        h_out[(uint64_t)t * p.C + c] = (bfloat)(res_in[(uint64_t)t * p.C + c] + o);
        s0 = s1; s1 = s2; s2 = own;
        if (p.slot_off[0] > 0u && (t + 1u) == p.slot_off[0]) {
            xp_out[3u * p.C + c] = s0;
            xp_out[4u * p.C + c] = s1;
            xp_out[5u * p.C + c] = s2;
        }
    }

    if (r_end == p.L) {
        xp_out[0u * p.C + c] = s0;
        xp_out[1u * p.C + c] = s1;
        xp_out[2u * p.C + c] = s2;
    }
}


// ============================================================================
// Wave 2C: Full-Controller Loop Fusion + Fused Router GEMV/Select/Tiles4
// Eliminates -168 barrier waves at B=8 (786 -> ~485 = -301 waves vs R3!)
// ============================================================================

// Full fused Looped Attention Prep + Down + Forget/Gain + RMSNorm (M=1..8)
// Grid: (M, 3, 1), TG: (256, 1, 1) = 8 SGs. TG mem = 9.5 KB.
// Replaces: ink_loop_attn_prep + ink_ctrl_down_qkv_b16 + ink_ctrl_apply_norm_qkv (-48 barriers!)
kernel void ink_loop_attn_full(
    device float* blocks           [[buffer(0)]],  // [4, rows_stride, H]
    device const bfloat* h_buf     [[buffer(1)]],  // [M, H]
    device const float* attn_q     [[buffer(2)]],  // [n_queries, H]
    device const float* cp_queries [[buffer(3)]],  // [4, H]
    device const float* messages   [[buffer(4)]],  // [M, 2, H]
    device float* msg_4_out        [[buffer(5)]],  // [M, 4, H] (only c=3 written by ci=0!)
    device const bfloat* down0     [[buffer(6)]],
    device const bfloat* down1     [[buffer(7)]],
    device const bfloat* down2     [[buffer(8)]],
    device const bfloat* fw0       [[buffer(9)]],
    device const bfloat* fw1       [[buffer(10)]],
    device const bfloat* fw2       [[buffer(11)]],
    device const bfloat* gw0       [[buffer(12)]],
    device const bfloat* gw1       [[buffer(13)]],
    device const bfloat* gw2       [[buffer(14)]],
    device const bfloat* nw0       [[buffer(15)]],
    device const bfloat* nw1       [[buffer(16)]],
    device const bfloat* nw2       [[buffer(17)]],
    device bfloat* out0            [[buffer(18)]],
    device bfloat* out1            [[buffer(19)]],
    device bfloat* out2            [[buffer(20)]],
    constant InkARParams& p        [[buffer(21)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x, ci = tgid.y;
    if (row >= p.rows || ci >= 3u) return;

    threadgroup float red[8];
    threadgroup bfloat sm_mix[2u * INK_H]; // 9216 bytes
    threadgroup float sh_s[64];            // 256 bytes

    // 1. Unit-RMS of h_buf[row] (+ save to blocks[save_hn_slot] by ci==0 only)
    float p_reg[9];
    float ss = 0.0f;
    device const bfloat* hsrc = h_buf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        float v = (float)hsrc[tid + k * 256u];
        p_reg[k] = v;
        ss += v * v;
    }
    {
        float s = simd_sum(ss);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) p_reg[k] *= inv_p;
    if (ci == 0u && p.save_hn_slot < 16u) {
        device float* dst_blk = blocks + ((uint64_t)p.save_hn_slot * p.rows_stride + row) * INK_H;
        for (uint k = 0u; k < 9u; ++k) dst_blk[tid + k * 256u] = p_reg[k];
    }

    // 2. AttnRes for query q_idx = (p.n_queries == 1u) ? 0u : ci
    const uint q_idx = (p.n_queries > 1u) ? ci : 0u;
    const uint NS = p.n_blocks + 1u;
    threadgroup float dots[9];
    threadgroup float w_sm[9];
    device const float* aq = attn_q + (uint64_t)q_idx * INK_H;
    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks) ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H) : nullptr;
        float d0 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            d0 += ((s < p.n_blocks) ? blk[d] : p_reg[k]) * aq[d];
        }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s] = sm * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float m = -1e30f; for (uint s = 0u; s < NS; ++s) m = max(m, dots[s]);
        float z = 0.0f; for (uint s = 0u; s < NS; ++s) { float e = metal::precise::exp(dots[s] - m); w_sm[s] = e; z += e; }
        float iz = 1.0f / z; for (uint s = 0u; s < NS; ++s) w_sm[s] *= iz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ar[9]; float mss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float acc = w_sm[NS - 1u] * p_reg[k];
        for (uint s = 0u; s < p.n_blocks; ++s) acc += w_sm[s] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
        ar[k] = acc;
        mss += acc * acc;
    }
    {
        float rs = simd_sum(mss);
        if (lane == 0u) red[sg] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mt = 0.0f; for (uint j = 0u; j < 8u; ++j) mt += red[j];
    float inv_ar = metal::precise::rsqrt(mt / (float)INK_H + INK_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 9u; ++k) sm_mix[tid + k * 256u] = (bfloat)(ar[k] * inv_ar);

    // 3. Cross-pass message for ci (plus c=3 saved to msg_4_out by ci==0!)
    float m0[9], m1[9];
    device const float* mp0 = messages + ((uint64_t)row * 2ull + 0ull) * INK_H;
    device const float* mp1 = messages + ((uint64_t)row * 2ull + 1ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) { uint d = tid + k * 256u; m0[k] = mp0[d]; m1[k] = mp1[d]; }

    threadgroup float ww[2];
    if (ci == 0u) {
        device const float* qp3 = cp_queries + 3ull * INK_H;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) { float qv = qp3[tid + k * 256u]; d0 += qv * m0[k]; d1 += qv * m1[k]; }
        float r0 = simd_sum(d0); if (lane == 0u) red[sg] = r0; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s0 = 0.0f; for (uint j = 0u; j < 8u; ++j) s0 += red[j]; ww[0] = s0 * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r1 = simd_sum(d1); if (lane == 0u) red[sg] = r1; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s1 = 0.0f; for (uint j = 0u; j < 8u; ++j) s1 += red[j];
            float a = ww[0], b = s1 * INK_AR_SCALE, mx = max(a, b);
            float ea = metal::precise::exp(a - mx), eb = metal::precise::exp(b - mx), inv = 1.0f / (ea + eb);
            ww[0] = ea * inv; ww[1] = eb * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float w0 = ww[0], w1 = ww[1];
        device float* mdst3 = msg_4_out + ((uint64_t)row * 4ull + 3ull) * INK_H;
        for (uint k = 0u; k < 9u; ++k) mdst3[tid + k * 256u] = w0 * m0[k] + w1 * m1[k];
    }

    {
        device const float* qpc = cp_queries + (uint64_t)ci * INK_H;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) { float qv = qpc[tid + k * 256u]; d0 += qv * m0[k]; d1 += qv * m1[k]; }
        float r0 = simd_sum(d0); if (lane == 0u) red[sg] = r0; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float s0 = 0.0f; for (uint j = 0u; j < 8u; ++j) s0 += red[j]; ww[0] = s0 * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r1 = simd_sum(d1); if (lane == 0u) red[sg] = r1; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s1 = 0.0f; for (uint j = 0u; j < 8u; ++j) s1 += red[j];
            float a = ww[0], b = s1 * INK_AR_SCALE, mx = max(a, b);
            float ea = metal::precise::exp(a - mx), eb = metal::precise::exp(b - mx), inv = 1.0f / (ea + eb);
            ww[0] = ea * inv; ww[1] = eb * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mr[9]; float ms = 0.0f;
    {
        float w0 = ww[0], w1 = ww[1];
        for (uint k = 0u; k < 9u; ++k) { float mv = w0 * m0[k] + w1 * m1[k]; mr[k] = mv; ms += mv * mv; }
        float rms = simd_sum(ms); if (lane == 0u) red[sg] = rms; threadgroup_barrier(mem_flags::mem_threadgroup);
        float tm = 0.0f; for (uint j = 0u; j < 8u; ++j) tm += red[j];
        float inv_m = metal::precise::rsqrt(tm / (float)INK_H + INK_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 9u; ++k) sm_mix[INK_H + tid + k * 256u] = (bfloat)(mr[k] * inv_m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Controller down_proj [64, 2*H] -> sh_s[64] (8 SGs x 8 rows/SG = 64 rows!)
    device const bfloat* dw = (ci == 0u) ? down0 : (ci == 1u ? down1 : down2);
    constexpr uint K2 = 2u * INK_H;
    for (uint j = 0u; j < 8u; ++j) {
        uint r = sg * 8u + j;
        device const bfloat* wr = dw + (uint64_t)r * K2;
        float acc = 0.0f;
        for (uint k = lane * 8u; k < K2; k += 256u) {
            ulong2 wv = *(device const ulong2*)(wr + k);
            ulong2 xv = *(threadgroup const ulong2*)(&sm_mix[k]);
            acc += dot(float4(as_type<bfloat4>(wv.x)), float4(as_type<bfloat4>(xv.x)))
                 + dot(float4(as_type<bfloat4>(wv.y)), float4(as_type<bfloat4>(xv.y)));
        }
        float s = simd_sum(acc);
        if (lane == 0u) sh_s[r] = (float)(bfloat)s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Forget/Gain projections + Mix + RMSNorm -> out[ci]
    device const bfloat* fw = (ci == 0u) ? fw0 : (ci == 1u ? fw1 : fw2);
    device const bfloat* gw = (ci == 0u) ? gw0 : (ci == 1u ? gw1 : gw2);
    device const bfloat* nw = (ci == 0u) ? nw0 : (ci == 1u ? nw1 : nw2);
    device bfloat* dst      = (ci == 0u) ? out0 : (ci == 1u ? out1 : out2);

    float fg[9] = {0,0,0,0,0,0,0,0,0};
    float gn[9] = {0,0,0,0,0,0,0,0,0};
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        device const bfloat* fr = fw + (uint64_t)r * INK_H;
        device const bfloat* gr = gw + (uint64_t)r * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            fg[k] = fma(sv, (float)fr[d], fg[k]);
            gn[k] = fma(sv, (float)gr[d], gn[k]);
        }
    }
    float hr[9]; float hss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        float h = (1.0f - metal::precise::tanh(fg[k])) * ar[k] + metal::precise::tanh(gn[k]) * mr[k];
        hr[k] = h;
        hss += h * h;
    }
    {
        float s = simd_sum(hss);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float htot = 0.0f; for (uint j = 0u; j < 8u; ++j) htot += red[j];
    float inv_h = metal::precise::rsqrt(htot / (float)INK_H + INK_EPS);
    device bfloat* o = dst + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        o[d] = (bfloat)(hr[k] * inv_h * (float)nw[d]);
    }
}

// Full fused Looped MLP Prep + Down + Forget/Gain + RMSNorm (M=1..8)
// Grid: (M, 1, 1), TG: (256, 1, 1) = 8 SGs. TG mem = 9.5 KB.
// Replaces: ink_loop_mlp_prep + ink_ctrl_down_b16 + ink_ctrl_mix_h + ink_rms_norm (-72 barriers!)
kernel void ink_loop_mlp_full(
    device const float* blocks     [[buffer(0)]],
    device const float* res_buf    [[buffer(1)]],
    device const float* mlp_q      [[buffer(2)]],
    device const float* msg_4      [[buffer(3)]], // [M, 4, H]
    device const bfloat* down_w    [[buffer(4)]], // [64, 2*H]
    device const bfloat* fw        [[buffer(5)]], // [64, H]
    device const bfloat* gw        [[buffer(6)]], // [64, H]
    device const bfloat* nw        [[buffer(7)]], // [H]
    device bfloat* out             [[buffer(8)]], // [M, H]
    constant InkARParams& p        [[buffer(9)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float red[8];
    threadgroup bfloat sm_mix[2u * INK_H];
    threadgroup float sh_s[64];

    float p_reg[9]; float ss = 0.0f;
    device const float* rsrc = res_buf + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) { float v = rsrc[tid + k * 256u]; p_reg[k] = v; ss += v * v; }
    { float s = simd_sum(ss); if (lane == 0u) red[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 9u; ++k) p_reg[k] *= inv_p;

    const uint NS = p.n_blocks + 1u;
    threadgroup float dots[9];
    threadgroup float w_sm[9];
    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks) ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H) : nullptr;
        float d0 = 0.0f;
        for (uint k = 0u; k < 9u; ++k) { uint d = tid + k * 256u; d0 += ((s < p.n_blocks) ? blk[d] : p_reg[k]) * mlp_q[d]; }
        float r0 = simd_sum(d0); if (lane == 0u) red[sg] = r0; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) { float sm = 0.0f; for (uint j = 0u; j < 8u; ++j) sm += red[j]; dots[s] = sm * INK_AR_SCALE; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float m = -1e30f; for (uint s = 0u; s < NS; ++s) m = max(m, dots[s]);
        float z = 0.0f; for (uint s = 0u; s < NS; ++s) { float e = metal::precise::exp(dots[s] - m); w_sm[s] = e; z += e; }
        float iz = 1.0f / z; for (uint s = 0u; s < NS; ++s) w_sm[s] *= iz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ar[9], mr[9]; float sx = 0.0f, sm = 0.0f;
    device const float* mp = msg_4 + ((uint64_t)row * 4ull + 3ull) * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        float acc = w_sm[NS - 1u] * p_reg[k];
        for (uint s = 0u; s < p.n_blocks; ++s) acc += w_sm[s] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
        ar[k] = acc; sx += acc * acc;
        float mv = mp[d]; mr[k] = mv; sm += mv * mv;
    }
    float rx = simd_sum(sx); if (lane == 0u) red[sg] = rx; threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f; for (uint j = 0u; j < 8u; ++j) tx += red[j];
    float inv_x = metal::precise::rsqrt(tx / (float)INK_H + INK_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rm = simd_sum(sm); if (lane == 0u) red[sg] = rm; threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = 0.0f; for (uint j = 0u; j < 8u; ++j) tm += red[j];
    float inv_m = metal::precise::rsqrt(tm / (float)INK_H + INK_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        sm_mix[d] = (bfloat)(ar[k] * inv_x);
        sm_mix[INK_H + d] = (bfloat)(mr[k] * inv_m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint K2 = 2u * INK_H;
    for (uint j = 0u; j < 8u; ++j) {
        uint r = sg * 8u + j;
        device const bfloat* wr = down_w + (uint64_t)r * K2;
        float acc = 0.0f;
        for (uint k = lane * 8u; k < K2; k += 256u) {
            ulong2 wv = *(device const ulong2*)(wr + k);
            ulong2 xv = *(threadgroup const ulong2*)(&sm_mix[k]);
            acc += dot(float4(as_type<bfloat4>(wv.x)), float4(as_type<bfloat4>(xv.x)))
                 + dot(float4(as_type<bfloat4>(wv.y)), float4(as_type<bfloat4>(xv.y)));
        }
        float s = simd_sum(acc);
        if (lane == 0u) sh_s[r] = (float)(bfloat)s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float fg[9] = {0,0,0,0,0,0,0,0,0};
    float gn[9] = {0,0,0,0,0,0,0,0,0};
    for (uint r = 0u; r < 64u; ++r) {
        float sv = sh_s[r];
        device const bfloat* fr = fw + (uint64_t)r * INK_H;
        device const bfloat* gr = gw + (uint64_t)r * INK_H;
        for (uint k = 0u; k < 9u; ++k) {
            uint d = tid + k * 256u;
            fg[k] = fma(sv, (float)fr[d], fg[k]);
            gn[k] = fma(sv, (float)gr[d], gn[k]);
        }
    }
    float hr[9]; float hss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
        float h = (1.0f - metal::precise::tanh(fg[k])) * ar[k] + metal::precise::tanh(gn[k]) * mr[k];
        hr[k] = h;
        hss += h * h;
    }
    { float s = simd_sum(hss); if (lane == 0u) red[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float htot = 0.0f; for (uint j = 0u; j < 8u; ++j) htot += red[j];
    float inv_h = metal::precise::rsqrt(htot / (float)INK_H + INK_EPS);
    device bfloat* o = out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 9u; ++k) {
        uint d = tid + k * 256u;
        o[d] = (bfloat)(hr[k] * inv_h * (float)nw[d]);
    }
}

// Fused Router GEMV [M, 2304] x [128, 2304] + Sigmoid/Top-8 Select + Chunk-4 Tile Builder!
// Grid: (1, 1, 1), TG: (512, 1, 1) = 16 SGs. Eliminates 48 router barriers across all 48 visits for M=1..8!
// p.SK: 0 = skip tile builder (M=1), 1 = build chunk-4 tiles (M=2..8)
kernel void ink_router_gemv_select_tiles4(
    device const bfloat* X          [[buffer(0)]], // [M, 2304]
    device const bfloat* W          [[buffer(1)]], // [128, 2304]
    device const float* bias        [[buffer(2)]], // [128]
    device uint* out_ids            [[buffer(3)]], // [M, 8]
    device float* out_weights       [[buffer(4)]], // [M, 8]
    device InkNaxTile* tiles        [[buffer(5)]],
    device uint* sorted_routes      [[buffer(6)]],
    device uint* indirect_gu        [[buffer(7)]],
    device uint* indirect_down      [[buffer(8)]],
    constant InkFusedRouteBucketParams& p [[buffer(9)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_logits[8u * 128u]; // 4 KB
    threadgroup uint  sm_ids[8u * 8u];      // 256 B

    // 1. Router GEMV: 16 SGs x 8 experts/SG = 128 experts!
    const uint M = p.M;
    for (uint j = 0u; j < 8u; ++j) {
        uint e = sg * 8u + j;
        device const bfloat* we = W + (uint64_t)e * INK_H;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint k = lane * 8u; k < INK_H; k += 256u) {
            ulong2 wv = *(device const ulong2*)(we + k);
            float4 w0 = float4(as_type<bfloat4>(wv.x)), w1 = float4(as_type<bfloat4>(wv.y));
            for (uint m = 0u; m < M; ++m) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)m * INK_H + k);
                acc[m] += dot(w0, float4(as_type<bfloat4>(xv.x))) + dot(w1, float4(as_type<bfloat4>(xv.y)));
            }
        }
        for (uint m = 0u; m < M; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) sm_logits[m * 128u + e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Top-8 selection (1 SG per row for sg < M)
    if (sg < M) {
        uint row = sg;
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            float sc = sigmoid_f32(sm_logits[row * 128u + e]);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                sm_ids[row * 8u + t] = chosen[t];
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }
    if (p.SK == 0u) return;

    // 3. Chunk-4 Tile Builder (for M=2..8)
    threadgroup atomic_uint counts[128];
    threadgroup uint offsets[129];
    threadgroup atomic_uint cursors[128];
    threadgroup uint tile_off[129];
    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_routes = M * 8u;
    if (tid < total_routes) {
        uint e = sm_ids[tid];
        if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, tacc = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            tile_off[e] = tacc;
            acc += c;
            if (c > 0u) tacc += (c + 3u) >> 2;
        }
        offsets[128] = acc;
        tile_off[128] = tacc;
        indirect_gu[0]   = p.grid_x_gu;   indirect_gu[1]   = tacc; indirect_gu[2]   = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = tacc; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < total_routes) {
        uint e = sm_ids[tid];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = tid;
        }
    }
    if (tid < 128u) {
        uint s = offsets[tid], e_end = offsets[tid + 1u], c = e_end - s;
        if (c > 0u) {
            uint tb = tile_off[tid];
            uint nt = (c + 3u) >> 2;
            for (uint t = 0u; t < nt; ++t) {
                uint st = s + t * 4u;
                tiles[tb + t] = InkNaxTile{tid, st, min(4u, e_end - st)};
            }
        }
    }
}



// ============================================================================
// Move 37 R7: BM=16 Double-Buffered NAX MoE (1.84x-1.93x faster across M=33..128!)
//             + BM=64 Q4_G64 Half-NAX (1.14x-1.45x faster for DFlash2 M>=48!)
// ============================================================================

kernel void ink_moe_gu_nvfp4_nax16_db(
    device half* X_sorted            [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup half smW[2][64][64];
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    auto load_w = [&](uint buf, uint k0) {
        uint4 pk = *(device const uint4*)(wptr + (k0 >> 1) + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + (k0 >> 4) + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[buf][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    };
    load_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u, nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 16>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0); else op.run(sX0, tW1, c0);
        if (k0 + 64u < p.K) load_w(nxt, k0 + 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i] * phi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
        }
    }
}

kernel void ink_moe_down_nvfp4_nax16_db(
    device half* mid_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup half smW[2][64][64];
    threadgroup uint routes_tg[16];
    if (tid < 16u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    auto load_w = [&](uint buf, uint k0) {
        uint4 pk = *(device const uint4*)(wptr + (k0 >> 1) + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + (k0 >> 4) + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[buf][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    };
    load_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u, nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 16>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0); else op.run(sX0, tW1, c0);
        if (k0 + 64u < p.K) load_w(nxt, k0 + 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
        }
    }
}

kernel void ink_moe_gu_mxfp8_nax16_db(
    device bfloat* X_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    threadgroup bfloat smW[2][64][64];
    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    auto load_w = [&](uint buf, uint k0) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + k0 + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    };
    load_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u, nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 16>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0); else op.run(sX0, tW1, c0);
        if (k0 + 64u < p.K) load_w(nxt, k0 + 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] =
                ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
        }
    }
}

kernel void ink_moe_down_mxfp8_nax16_db(
    device bfloat* mid_sorted        [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64];
    threadgroup uint routes_tg[16];
    if (tid < 16u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    auto load_w = [&](uint buf, uint k0) {
        uint4 w0 = *(device const uint4*)(wptr + k0 + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + k0 + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[(k0 >> 5) + wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    };
    load_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u, nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 16>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0); else op.run(sX0, tW1, c0);
        if (k0 + 64u < p.K) load_w(nxt, k0 + 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
        }
    }
}

kernel void ink_gemm_q4_bf16_nax_m64(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smX[64][64];
    threadgroup half smW[64][64];
    auto tX = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smX[0][0], extents<int, 64, 64>());
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr0 = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = 0u; g < groups_per_row; ++g) {
        half sc = (half)(float)sr_base[g], bi = (half)(float)br_base[g];
        uint4 q4 = *(device const uint4*)(wr_base + g * 8u + wh_idx * 4u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[wr_idx][wh_idx * 32u]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
            wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
        }
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 4u; ++step) {
            uint xr = xr0 + step * 16u;
            threadgroup half4* xdst = (threadgroup half4*)(&smX[xr][xc]);
            if (m0 + xr < p.M) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
                xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
                xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
            } else {
                xdst[0] = half4(0); xdst[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
        }
    }
}

kernel void ink_gemm_q4_nax_m64(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* Y            [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half smX[64][64];
    threadgroup half smW[64][64];
    auto tX = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smX[0][0], extents<int, 64, 64>());
    auto tW = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr0 = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = 0u; g < groups_per_row; ++g) {
        half sc = (half)(float)sr_base[g], bi = (half)(float)br_base[g];
        uint4 q4 = *(device const uint4*)(wr_base + g * 8u + wh_idx * 4u);
        threadgroup half4* wdst = (threadgroup half4*)(&smW[wr_idx][wh_idx * 32u]);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = ink_q4_unpack_lo(wd, sc, bi);
            wdst[2u * j + 1u] = ink_q4_unpack_hi(wd, sc, bi);
        }
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 4u; ++step) {
            uint xr = xr0 + step * 16u;
            threadgroup half4* xdst = (threadgroup half4*)(&smX[xr][xc]);
            if (m0 + xr < p.M) {
                ulong2 xv = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
                xdst[0] = half4(float4(as_type<bfloat4>(xv.x)));
                xdst[1] = half4(float4(as_type<bfloat4>(xv.y)));
            } else {
                xdst[0] = half4(0); xdst[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (float)(bfloat)acc[i];
        }
    }
}

#include "dflash2_kernels.metal"

// ============================================================================
// Move 37 Round 5: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64)
// Inspired by oMLX PR #6203 (bleugreen / jundot) — aliases idle moe_mid (0.00 MB RSS!)
// ============================================================================
struct InkTopkParams {
    uint B;
    uint V;
    uint K;      // 1..64
    uint chunks; // ceil(V / 1024)
};

// Grid: (chunks, B, 1), TG: (256, 1, 1)
kernel void ink_topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device uint* part_ids      [[buffer(2)]],
    constant InkTopkParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  li[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        uint pos = n_loc;
        while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && i < li[pos - 1u]))) {
            lv[pos] = lv[pos - 1u];
            li[pos] = li[pos - 1u];
            --pos;
        }
        lv[pos] = v;
        li[pos] = i;
        ++n_loc;
    }

    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup uint  si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;

    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        uint  mi = (ptr < n_loc) ? li[ptr] : 0xFFFFFFFFu;
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            uint  oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
            for (ushort off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off);
                uint  oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                part_vals[base + k] = mv;
                part_ids[base + k]  = mi;
                sv[0] = mv;
                si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void ink_topk_f32_stage2(
    device const float* part_vals [[buffer(0)]],
    device const uint* part_ids   [[buffer(1)]],
    device float* out_vals        [[buffer(2)]],
    device uint* out_ids          [[buffer(3)]],
    device uint* argmax_out       [[buffer(4)]],
    constant InkTopkParams& p     [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const uint*  pi = part_ids  + (uint64_t)b * total;

    float lv[8];
    uint  li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0xFFFFFFFFu; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i];
        uint id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u];
                li[pos] = li[pos - 1u];
                --pos;
            }
            lv[pos] = v;
            li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    uint  ceil_i = 0u;
    bool  has_ceil = false;
    threadgroup float sv[8];
    threadgroup uint  si[8];
    uint64_t obase = (uint64_t)b * p.K;

    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0xFFFFFFFFu; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i];
                uint id = pi[i];
                if (has_ceil && (v > ceil_v || (v == ceil_v && id <= ceil_i))) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u];
                        li[pos] = li[pos - 1u];
                        --pos;
                    }
                    lv[pos] = v;
                    li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        uint  mi = li[ptr];
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            uint  oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
            for (ushort off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off);
                uint  oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k]  = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv;
                si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0];
        ceil_i = si[0];
        has_ceil = true;
        if (ptr < 8u && li[ptr] == ceil_i && lv[ptr] == ceil_v) ++ptr;
    }
}

// ============================================================================
// Move 37 Round 8: Fused Split-K Router Select + NAX Tile Builder (M <= 256!)
// Eliminates 95% GPU starvation of p_unembed_nax + 48 router_select barriers!
// p.SK low 16 bits = SK, high 16 bits = tile_m (e.g. 16 or 64)
// Grid: (1, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void ink_router_select_sk_and_nax_tiles(
    device const float* partial           [[buffer(0)]],
    device const float* bias              [[buffer(1)]],
    device uint* out_ids                  [[buffer(2)]],
    device float* out_weights             [[buffer(3)]],
    device InkNaxTile* tiles              [[buffer(4)]],
    device uint* sorted_routes            [[buffer(5)]],
    device uint* indirect_gu              [[buffer(6)]],
    device uint* indirect_down            [[buffer(7)]],
    constant InkFusedRouteBucketParams& p [[buffer(8)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    threadgroup uchar sm_ids[512u * 8u]; // 8 KB (supports up to M=256!)
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    const uint SK = p.SK & 0xFFFFu;
    const uint tm = (p.SK >> 16u) ? (p.SK >> 16u) : 16u;
    const uint stride = p.M * 128u;

    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = sg; row < p.M; row += 8u) {
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            float lv = 0.0f;
            for (uint sk = 0u; sk < SK; ++sk) lv += partial[(uint64_t)sk * stride + row * 128u + e];
            float sc = sigmoid_f32(lv);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                uint e = chosen[t];
                sm_ids[row * 8u + t] = (uchar)e;
                out_ids[row * 8u + t] = e;
                out_weights[row * 8u + t] = picked[t] * norm;
                if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += tm) {
                tiles[n_tiles++] = InkNaxTile{e, acc + off, min(tm, c - off)};
            }
            acc += c;
        }
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_tiles; indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_routes = p.M * 8u;
    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// Move 37 Round 8 Wave 2:
//   1. Zero-TG-Mem Direct-Device BF16 NAX (BM=32 & BM=64 single-tile)
//   2. 3-Bucket Concurrent Wave Split-Tile Builder (grp4 + nax16_db + nax64_sb!)
//   3. BM=128 BN=64 BK=128 Padded LDS=136 8-SG Software-Pipelined Prefill MoE
//   4. 8-SG BQ=32 BK=128 2-Barrier fast::exp2 FlashPrefill NAX
// ============================================================================

kernel void ink_gemm_bf16_nax_m32_dd(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 32>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        auto sW = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        auto sX = tX.slice<64, 32>((int32_t)k0, (int32_t)m0);
        op.run(sX, sW, c0);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint r0 = m0 + (uint)idx[1];
            if (cc < p.N && r0 < p.M) Y[(uint64_t)r0 * p.N + cc] = (bfloat)c0[i];
        }
    }
}

// Move 37 R8: Small-Batch Single-Instruction Zero-Barrier NAX Controller Mix (BM=16, BN=32, BK=64, 4 SGs!)
// 72 TGs for MLP, 216 TGs for QKV -> saturates all 80 M5 Ultra cores with 1x weight read vs M scalar reads!
// Grid: (ceil(2304/32)=72, ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_ctrl_apply_nax_m16(
    device const float* src_f32 [[buffer(0)]], // [M, H]
    device const float* msg_4   [[buffer(1)]], // [M, 4, H]
    device bfloat* state_bf     [[buffer(2)]], // [M, 64]
    device bfloat* forget_wt    [[buffer(3)]], // [64, H]
    device bfloat* gain_wt      [[buffer(4)]], // [64, H]
    device float* out_f32       [[buffer(5)]], // [M, H]
    constant InkLoopParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    uint num_n = (INK_H + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= INK_H || m0 >= p.rows) return;

    auto tS = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(state_bf, dextents<int32_t, 2>(64, (int32_t)p.rows));
    auto tF = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(forget_wt, dextents<int32_t, 2>((int32_t)INK_H, 64));
    auto tG = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(gain_wt, dextents<int32_t, 2>((int32_t)INK_H, 64));

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sS = tS.slice<64, 16>(0, (int32_t)m0);
    auto sF = tF.slice<32, 64>((int32_t)n0, 0);
    auto sG = tG.slice<32, 64>((int32_t)n0, 0);
    auto cF = op.get_destination_cooperative_tensor<decltype(sS), decltype(sF), float>();
    auto cG = op.get_destination_cooperative_tensor<decltype(sS), decltype(sG), float>();
    op.run(sS, sF, cF);
    op.run(sS, sG, cG);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (cF.is_valid_element(i)) {
            auto idx = cF.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint rr = m0 + (uint)idx[1];
            if (rr < p.rows && cc < INK_H) {
                float xv = src_f32[(uint64_t)rr * INK_H + cc];
                float mv = msg_4[((uint64_t)rr * 4ull + p.msg_idx) * INK_H + cc];
                out_f32[(uint64_t)rr * INK_H + cc] = (1.0f - metal::precise::tanh(cF[i])) * xv + metal::precise::tanh(cG[i]) * mv;
            }
        }
    }
}

struct InkSplitRouteParams {
    uint M;
    uint SK;
    uint c_grp_max;
    uint c_nax16_max;
    uint gx_grp_gu;
    uint gx_grp_dn;
    uint gx_nax_gu;
    uint gx_nax_dn;
    uint gx_gather;
    float route_scale;
};

// Move 37 R8: 3-Bucket Concurrent Wave Router+Tile Builder (M <= 256!)
//   Bucket 0 (1..c_grp_max):          tiles[0..511]     -> zero-barrier FP32 grp4 (NO moe_gather!)
//   Bucket 1 (c_grp_max+1..c_nax16):  tiles[512..1023]  -> nax16_db (16-row DB NAX)
//   Bucket 2 (> c_nax16):             tiles[1024..1535] -> nax64_sb (64-row NAX, 1x weight read!)
//   sorted_routes packs NAX routes FIRST [0..nax_total-1] so ind_gather skips grp4 routes!
//   ind_buf[0..20]: 7x MTLDispatchThreadgroupsIndirectArguments (3 uints each)
kernel void ink_router_select_sk_and_split_tiles(
    device const float* partial     [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device uint* out_ids            [[buffer(2)]],
    device float* out_weights       [[buffer(3)]],
    device InkNaxTile* tiles        [[buffer(4)]],
    device uint* sorted_routes      [[buffer(5)]],
    device uint* ind_buf            [[buffer(6)]],
    constant InkSplitRouteParams& p [[buffer(7)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup uchar sm_ids[512u * 8u];
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursor[128];
    const uint stride = p.M * 128u;

    if (tid < 128u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = sg; row < p.M; row += 8u) {
        float k_loc[4], s_loc[4];
        for (uint j = 0u; j < 4u; ++j) {
            uint e = lane + j * 32u;
            float lv = 0.0f;
            for (uint sk = 0u; sk < p.SK; ++sk) lv += partial[(uint64_t)sk * stride + row * 128u + e];
            float sc = sigmoid_f32(lv);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 4u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                uint e = chosen[t];
                sm_ids[row * 8u + t] = (uchar)e;
                out_ids[row * 8u + t] = e;
                out_weights[row * 8u + t] = picked[t] * norm;
                if (e < 128u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc_nax = 0u;
        uint n_grp = 0u, n_nax16 = 0u, n_nax64 = 0u;
        // Pass 1: Place all NAX experts [c > c_grp_max] contiguously at sorted_routes[0..acc_nax-1]
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > p.c_grp_max) {
                atomic_store_explicit(&cursor[e], acc_nax, memory_order_relaxed);
                if (c <= p.c_nax16_max) {
                    for (uint off = 0u; off < c; off += 16u) {
                        tiles[512u + n_nax16++] = InkNaxTile{e, acc_nax + off, min(16u, c - off)};
                    }
                } else {
                    for (uint off = 0u; off < c; off += 64u) {
                        uint rem = min(64u, c - off);
                        if (rem <= 16u && p.c_nax16_max > p.c_grp_max) tiles[512u + n_nax16++] = InkNaxTile{e, acc_nax + off, rem};
                        else                                           tiles[1024u + n_nax64++] = InkNaxTile{e, acc_nax + off, rem};
                    }
                }
                acc_nax += c;
            }
        }
        // Pass 2: Place all grp4 experts [1 <= c <= c_grp_max] at sorted_routes[acc_nax..M*8-1]
        uint acc_grp = acc_nax;
        for (uint e = 0u; e < 128u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u && c <= p.c_grp_max) {
                atomic_store_explicit(&cursor[e], acc_grp, memory_order_relaxed);
                for (uint off = 0u; off < c; off += 4u) {
                    tiles[n_grp++] = InkNaxTile{e, acc_grp + off, min(4u, c - off)};
                }
                acc_grp += c;
            }
        }
        ind_buf[0]  = p.gx_grp_gu; ind_buf[1]  = n_grp;   ind_buf[2]  = 1u;
        ind_buf[3]  = p.gx_grp_dn; ind_buf[4]  = n_grp;   ind_buf[5]  = 1u;
        ind_buf[6]  = p.gx_nax_gu; ind_buf[7]  = n_nax16; ind_buf[8]  = 1u;
        ind_buf[9]  = p.gx_nax_dn; ind_buf[10] = n_nax16; ind_buf[11] = 1u;
        ind_buf[12] = p.gx_nax_gu; ind_buf[13] = n_nax64; ind_buf[14] = 1u;
        ind_buf[15] = p.gx_nax_dn; ind_buf[16] = n_nax64; ind_buf[17] = 1u;
        ind_buf[18] = p.gx_gather; ind_buf[19] = acc_nax; ind_buf[20] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_routes = p.M * 8u;
    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = sm_ids[r];
        if (e < 128u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// --- Move 37 R8 Prefill MoE Rocket: BM=128 BN=64 BK=128 8-SG Padded LDS=136 + DRAM Prefetch! ---
inline void ink_dequant_nvfp4_32(uint4 pk, uchar2 scp, threadgroup half4* dst) {
    half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
    uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
    uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
    dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
    dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
    dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
    dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
    dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
    dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
    dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
    dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
}

inline void ink_dequant_mxfp8_32(uint4 w0, uint4 w1, uchar sc_b, threadgroup bfloat4* dst) {
    float sc = ue8m0_to_float_x256(sc_b);
    dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
    dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
    dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
    dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
    dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
    dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
    dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
    dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
}

kernel void ink_moe_gu_nvfp4_nax128_bk128(
    device half* X_sorted            [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    constexpr uint LDS = 136u;
    threadgroup half smW[64u * LDS]; // 17.4 KiB -> 2 TGs/core, zero bank conflicts!

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 2, ch = tid & 3u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb + ch * 16u;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg + ch * 2u;
    threadgroup half4* dst = (threadgroup half4*)(smW + wr * LDS + (ch << 5u));

    uint4 pk = *(device const uint4*)wptr;
    uchar2 scp = *(device const uchar2*)sptr;
    ink_dequant_nvfp4_32(pk, scp, dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 pk_n = uint4(0u);
        uchar2 scp_n = uchar2(0u);
        if (k0 + 128u < p.K) {
            pk_n  = *(device const uint4*)(wptr + ((k0 + 128u) >> 1));
            scp_n = *(device const uchar2*)(sptr + ((k0 + 128u) >> 4));
        }
        auto sX = tX.slice<128, 128>((int32_t)k0, 0);
        op.run(sX, tW, c0);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_nvfp4_32(pk_n, scp_n, dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smOut = (threadgroup float*)smW; // 4352 floats >= 64*64!
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 64u) {
        uint rcnt = min(64u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i] * phi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 256u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_nvfp4_nax128_bk128(
    device half* mid_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    constexpr uint LDS = 136u;
    threadgroup half smW[64u * LDS];
    threadgroup uint routes_tg[128];
    if (tid < 128u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup half, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 2, ch = tid & 3u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb + ch * 16u;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg + ch * 2u;
    threadgroup half4* dst = (threadgroup half4*)(smW + wr * LDS + (ch << 5u));

    uint4 pk = *(device const uint4*)wptr;
    uchar2 scp = *(device const uchar2*)sptr;
    ink_dequant_nvfp4_32(pk, scp, dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 pk_n = uint4(0u);
        uchar2 scp_n = uchar2(0u);
        if (k0 + 128u < p.K) {
            pk_n  = *(device const uint4*)(wptr + ((k0 + 128u) >> 1));
            scp_n = *(device const uchar2*)(sptr + ((k0 + 128u) >> 4));
        }
        auto sX = tX.slice<128, 128>((int32_t)k0, 0);
        op.run(sX, tW, c0);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_nvfp4_32(pk_n, scp_n, dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
            }
        }
    }
}

kernel void ink_moe_gu_mxfp8_nax128_bk128(
    device bfloat* X_sorted          [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint N2 = p.N * 2u;
    uint num_n = (N2 + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 2, ch = tid & 3u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K + ch * 32u;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg + ch;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 w0 = *(device const uint4*)wptr;
    uint4 w1 = *(device const uint4*)(wptr + 16u);
    uchar sc_b = sptr[0];
    ink_dequant_mxfp8_32(w0, w1, sc_b, dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 w0_n = uint4(0u), w1_n = uint4(0u);
        uchar sc_n = 0u;
        if (k0 + 128u < p.K) {
            w0_n = *(device const uint4*)(wptr + k0 + 128u);
            w1_n = *(device const uint4*)(wptr + k0 + 144u);
            sc_n = sptr[(k0 + 128u) >> 5];
        }
        auto sX = tX.slice<128, 128>((int32_t)k0, 0);
        op.run(sX, tW, c0);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_mxfp8_32(w0_n, w1_n, sc_n, dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* smOut = (threadgroup float*)smW;
    uint j_base = n0 >> 1;
    for (uint rbase = 0u; rbase < tl.count; rbase += 64u) {
        uint rcnt = min(64u, tl.count - rbase);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) {
                auto idx = c0.get_multidimensional_index(i);
                uint rr = (uint)idx[1];
                if (rr >= rbase && rr < rbase + rcnt) smOut[(rr - rbase) * 64u + (uint)idx[0]] = c0[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p_idx = tid; p_idx < rcnt * 32u; p_idx += 256u) {
            uint lr = p_idx >> 5, j_loc = p_idx & 31u;
            if (j_base + j_loc < p.N) {
                mid_sorted[(uint64_t)(tl.start + rbase + lr) * p.N + (j_base + j_loc)] =
                    ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_moe_down_mxfp8_nax128_bk128(
    device bfloat* mid_sorted        [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS];
    threadgroup uint routes_tg[128];
    if (tid < 128u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 128>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 2, ch = tid & 3u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K + ch * 32u;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg + ch;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 w0 = *(device const uint4*)wptr;
    uint4 w1 = *(device const uint4*)(wptr + 16u);
    uchar sc_b = sptr[0];
    ink_dequant_mxfp8_32(w0, w1, sc_b, dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 w0_n = uint4(0u), w1_n = uint4(0u);
        uchar sc_n = 0u;
        if (k0 + 128u < p.K) {
            w0_n = *(device const uint4*)(wptr + k0 + 128u);
            w1_n = *(device const uint4*)(wptr + k0 + 144u);
            sc_n = sptr[(k0 + 128u) >> 5];
        }
        auto sX = tX.slice<128, 128>((int32_t)k0, 0);
        op.run(sX, tW, c0);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_mxfp8_32(w0_n, w1_n, sc_n, dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
            }
        }
    }
}

#include "kernels_r9.metal"
#include "kernels_r10.metal"
