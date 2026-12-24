#ifndef INKLING2_KERNELS_R10_METAL
#define INKLING2_KERNELS_R10_METAL

// ============================================================================
// Move 37 Round 10 Kernels:
//   1. ink_rollback_conv_batch     : Single-dispatch GPU deferred conv rollback across
//                                    all 48 visits x up to 64 slots (-23.5 ms at c64!)
//   2. ink_attn_verify_blk_gqa3    : Shared-KV Multi-Row Block-Grouped Verify SDPA
//                                    (1 TG per (slot, kvh), 8 SGs share 1 KV load across
//                                    B_r<=8 tokens x 3 Q heads = 24x KV reuse -> -9 ms!)
//   3. ink_unembed_softcap_nax_m128: Zero-TG-mem 2x64=128-row Direct-Device NAX Unembed
//                                    (4x fewer 926 MB unembed DRAM reads at c64 -> -7 ms!)
// ============================================================================

struct InkRollbackVisitPtrs {
    uint64_t k_dst, k_src;
    uint64_t v_dst, v_src;
    uint64_t a_dst, a_src;
    uint64_t m_dst, m_src;
};

struct InkRollbackBatchParams {
    uint32_t n_rb;
    uint32_t var_xp;
    uint32_t _p0, _p1;
    uint32_t slot[64];
    uint32_t keep[64];
};

// Grid: (n_rb, 48, 1), TG: (256, 1, 1)
// Copies 3*1024 (k) + 3*1024 (v) + 3*2304 (attn) + 3*2304 (mlp) floats = 4992 float4s per (rb, visit)!
kernel void ink_rollback_conv_batch(
    device const InkRollbackVisitPtrs* vptrs [[buffer(0)]],
    constant InkRollbackBatchParams& p       [[buffer(1)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]]
) {
    const uint r = tgid.x;
    const uint v = tgid.y;
    if (r >= p.n_rb || v >= 48u) return;

    const uint slot = p.slot[r];
    const uint keep = p.keep[r];
    const uint64_t xp_base = (p.var_xp != 0u) ? ((uint64_t)slot * 11ull) : 0ull;
    const InkRollbackVisitPtrs vp = vptrs[v];

    // 1. k_conv_st & v_conv_st: 3 * 1024 floats = 768 float4s each
    {
        device float4* kd = (device float4*)(vp.k_dst) + (uint64_t)slot * 768ull;
        device const float4* ks = (device const float4*)(vp.k_src) + (xp_base + keep) * 256ull;
        device float4* vd = (device float4*)(vp.v_dst) + (uint64_t)slot * 768ull;
        device const float4* vs = (device const float4*)(vp.v_src) + (xp_base + keep) * 256ull;
        for (uint i = tid; i < 768u; i += 256u) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    }
    // 2. attn_conv_st & mlp_conv_st: 3 * 2304 floats = 1728 float4s each
    {
        device float4* ad = (device float4*)(vp.a_dst) + (uint64_t)slot * 1728ull;
        device const float4* as = (device const float4*)(vp.a_src) + (xp_base + keep) * 576ull;
        device float4* md = (device float4*)(vp.m_dst) + (uint64_t)slot * 1728ull;
        device const float4* ms = (device const float4*)(vp.m_src) + (xp_base + keep) * 576ull;
        for (uint i = tid; i < 1728u; i += 256u) {
            ad[i] = as[i];
            md[i] = ms[i];
        }
    }
}

// ============================================================================
// 2. Move 37 Shared-KV Multi-Row Block-Grouped Verify SDPA (B_r <= 8 contiguous/slot)
//    Grid: (n_slots, 8, 1), TG: (256, 1, 1) = 8 SGs (8.75 KiB -> 3 TGs/core!)
//    Each SG handles 1 token of the slot's verify block across ALL 3 GQA Q heads!
//    Reads KV cache ONCE across up to 8 tokens x 3 Q heads = 24 queries!
// ============================================================================
struct InkBlkAttnParams {
    uint32_t n_slots;
    uint32_t in_stride;
    uint32_t gate_col_off;
    uint32_t sink_col_off;
    uint32_t kv_ring;
    uint32_t window;
    uint32_t slot_kv_stride;
    uint32_t _pad;
    uint32_t slot_off[64];
    uint32_t slot_cnt[64];
    uint32_t slot_id[64];
};

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_verify_blk_gqa3(
    device const bfloat* q        [[buffer(0)]], // [M, 24, 128]
    device const bfloat* r        [[buffer(1)]], // [M, 24, 16]
    device const bfloat* rel_proj [[buffer(2)]], // [1024, 16]
    device const bfloat* k_cache  [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* v_cache  [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [M, in_stride]
    device const uint* row_pos    [[buffer(6)]], // [M]
    device bfloat* out            [[buffer(7)]], // [M, 24, 128]
    constant InkBlkAttnParams& p  [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint sidx = tgid.x;
    const uint kvh  = tgid.y;
    if (sidx >= p.n_slots || kvh >= 8u) return;

    const uint row0      = p.slot_off[sidx];
    const uint cnt_r     = p.slot_cnt[sidx];
    const uint slot      = p.slot_id[sidx];
    const uint pos_first = row_pos[row0];
    const uint pos_last  = pos_first + cnt_r - 1u;
    const uint lo        = (p.window > 0u && pos_first + 1u > p.window) ? (pos_first + 1u - p.window) : 0u;
    const uint k_end     = pos_last + 1u;

    const bool active = (sg < cnt_r);
    const uint row    = row0 + sg;
    const uint my_pos = pos_first + sg;
    const uint qh0    = kvh * 3u;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f);
    float r0_l = 0.0f, r1_l = 0.0f, r2_l = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 1.0f, l1 = 1.0f, l2 = 1.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    if (active) {
        device const bfloat* qb = q + ((uint64_t)row * 24ull + qh0) * 128ull + lane * 4u;
        q0 = float4(*(device const bfloat4*)(qb)) * qscale;
        q1 = float4(*(device const bfloat4*)(qb + 128u)) * qscale;
        q2 = float4(*(device const bfloat4*)(qb + 256u)) * qscale;
        if (lane < 16u) {
            device const bfloat* rb = r + ((uint64_t)row * 24ull + qh0) * 16ull + lane;
            r0_l = (float)rb[0];
            r1_l = (float)rb[16];
            r2_l = (float)rb[32];
        }
        device const bfloat* sp = q_in + (uint64_t)row * p.in_stride + p.sink_col_off + qh0;
        m0 = (float)sp[0] * INK_LOG2E;
        m1 = (float)sp[1] * INK_LOG2E;
        m2 = (float)sp[2] * INK_LOG2E;
    }

    device const bfloat* kc = k_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;
    device const bfloat* vc = v_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;

    threadgroup bfloat4 smK[16 * 32];   // 4.00 KiB
    threadgroup bfloat4 smV[16 * 32];   // 4.00 KiB
    threadgroup bfloat  smRel[24 * 16]; // 0.75 KiB -> 8.75 KiB total (3 TGs/core!)

    for (uint kt = lo; kt < k_end; kt += 16u) {
        const uint kcnt = min(16u, k_end - kt);
        for (uint i = sg; i < kcnt; i += 8u) {
            uint kp = kt + i;
            uint kidx = (p.window > 0u) ? (kp % p.kv_ring) : kp;
            smK[i * 32u + lane] = *(device const bfloat4*)(kc + (uint64_t)kidx * 128ull + lane * 4u);
            smV[i * 32u + lane] = *(device const bfloat4*)(vc + (uint64_t)kidx * 128ull + lane * 4u);
        }
        int d_lo = max(0, (int)pos_first - (int)(kt + kcnt - 1u));
        int d_hi = min((int)INK_RELEXT - 1, (int)pos_last - (int)kt);
        bool has_rel = (d_lo <= d_hi);
        if (has_rel) {
            uint n_rel2 = (uint)(d_hi - d_lo + 1) * 2u;
            if (tid < n_rel2) {
                uint dr = tid >> 1;
                uint dc = (tid & 1u) << 3;
                *(threadgroup ulong2*)(smRel + dr * 16u + dc) =
                    *(device const ulong2*)(rel_proj + (uint64_t)(d_lo + (int)dr) * 16ull + dc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            // Precompute rel_proj bias for all 3 heads across lanes 0..kcnt-1
            float b0_lane = 0.0f, b1_lane = 0.0f, b2_lane = 0.0f;
            if (has_rel) {
                uint kp_l = kt + lane;
                bool need_b = (lane < kcnt) && (my_pos >= kp_l) && ((my_pos - kp_l) < INK_RELEXT);
                float4 p0 = float4(0.0f), p1 = float4(0.0f), p2 = float4(0.0f), p3 = float4(0.0f);
                if (need_b) {
                    uint dr = (uint)((int)(my_pos - kp_l) - d_lo);
                    ulong2 u0 = *(threadgroup const ulong2*)(smRel + dr * 16u);
                    ulong2 u1 = *(threadgroup const ulong2*)(smRel + dr * 16u + 8u);
                    p0 = float4(as_type<bfloat4>(u0.x)); p1 = float4(as_type<bfloat4>(u0.y));
                    p2 = float4(as_type<bfloat4>(u1.x)); p3 = float4(as_type<bfloat4>(u1.y));
                }
                auto dot_r = [&](float rl) -> float {
                    float acc = 0.0f;
                    acc += simd_shuffle(rl, 0u)  * p0.x + simd_shuffle(rl, 1u)  * p0.y
                         + simd_shuffle(rl, 2u)  * p0.z + simd_shuffle(rl, 3u)  * p0.w;
                    acc += simd_shuffle(rl, 4u)  * p1.x + simd_shuffle(rl, 5u)  * p1.y
                         + simd_shuffle(rl, 6u)  * p1.z + simd_shuffle(rl, 7u)  * p1.w;
                    acc += simd_shuffle(rl, 8u)  * p2.x + simd_shuffle(rl, 9u)  * p2.y
                         + simd_shuffle(rl, 10u) * p2.z + simd_shuffle(rl, 11u) * p2.w;
                    acc += simd_shuffle(rl, 12u) * p3.x + simd_shuffle(rl, 13u) * p3.y
                         + simd_shuffle(rl, 14u) * p3.z + simd_shuffle(rl, 15u) * p3.w;
                    return need_b ? ((float)(bfloat)acc * INK_LOG2E) : 0.0f;
                };
                b0_lane = dot_r(r0_l);
                b1_lane = dot_r(r1_l);
                b2_lane = dot_r(r2_l);
            }

            for (uint i = 0u; i < kcnt; ++i) {
                uint kp = kt + i;
                if (kp > my_pos) break;
                if (p.window > 0u && (my_pos - kp) >= p.window) continue;

                float4 kv = float4(smK[i * 32u + lane]);
                float4 vv = float4(smV[i * 32u + lane]);

                float s0 = simd_sum(dot(q0, kv)) + simd_shuffle(b0_lane, (ushort)i);
                float nm0 = max(m0, s0);
                float a0 = fast::exp2(m0 - nm0);
                float w0 = fast::exp2(s0 - nm0);
                l0 = l0 * a0 + w0;
                o0 = fma(vv, float4(w0), o0 * a0);
                m0 = nm0;

                float s1 = simd_sum(dot(q1, kv)) + simd_shuffle(b1_lane, (ushort)i);
                float nm1 = max(m1, s1);
                float a1 = fast::exp2(m1 - nm1);
                float w1 = fast::exp2(s1 - nm1);
                l1 = l1 * a1 + w1;
                o1 = fma(vv, float4(w1), o1 * a1);
                m1 = nm1;

                float s2 = simd_sum(dot(q2, kv)) + simd_shuffle(b2_lane, (ushort)i);
                float nm2 = max(m2, s2);
                float a2 = fast::exp2(m2 - nm2);
                float w2 = fast::exp2(s2 - nm2);
                l2 = l2 * a2 + w2;
                o2 = fma(vv, float4(w2), o2 * a2);
                m2 = nm2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        device const bfloat* gp = q_in + (uint64_t)row * p.in_stride + p.gate_col_off + qh0 * 128u + lane * 4u;
        device bfloat* op = out + ((uint64_t)row * 24ull + qh0) * 128ull + lane * 4u;
        auto store_head = [&](float4 ov, float lv, device const bfloat* gptr, device bfloat* optr) {
            float inv_l = 1.0f / lv;
            float4 gv = float4(*(device const bfloat4*)gptr);
            *(device bfloat4*)optr = bfloat4(
                (bfloat)(ov.x * inv_l * sigmoid_f32(gv.x)),
                (bfloat)(ov.y * inv_l * sigmoid_f32(gv.y)),
                (bfloat)(ov.z * inv_l * sigmoid_f32(gv.z)),
                (bfloat)(ov.w * inv_l * sigmoid_f32(gv.w))
            );
        };
        store_head(o0, l0, gp,        op);
        store_head(o1, l1, gp + 128u, op + 128u);
        store_head(o2, l2, gp + 256u, op + 256u);
    }
}

// ============================================================================
// 3. Zero-TG-Mem 2x64=128-Row Direct-Device NAX Unembed + Softcap30 (M >= 33!)
//    Grid: (ceil(N/64), ceil(M/128), 1), TG: (128, 1, 1) -> 0 B TG mem, 0 barriers!
//    Reads 926 MB unembed 4x fewer times than m32 at c64 (12x -> 3x at M=384)!
// ============================================================================
kernel void ink_unembed_softcap_nax_m128(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 64u;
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
        auto sW  = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        auto sX0 = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX0, sW, c0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 64>((int32_t)k0, (int32_t)(m0 + 64u));
            op.run(sX1, sW, c1);
        }
    }

    const bool keep_f32 = (p.flags & 2u) != 0u;
    const bool do_cap   = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 64u;
            if (cc < p.N) {
                if (r0 < p.M) {
                    float v = keep_f32 ? c0[i] : (float)(bfloat)c0[i];
                    logits[(uint64_t)r0 * p.N + cc] = do_cap ? softcap_f32(v, 30.0f) : v;
                }
                if (has_m1 && r1 < p.M) {
                    float v = keep_f32 ? c1[i] : (float)(bfloat)c1[i];
                    logits[(uint64_t)r1 * p.N + cc] = do_cap ? softcap_f32(v, 30.0f) : v;
                }
            }
        }
    }
}

// ============================================================================
// 4. Move 37 R10: 16.000 KiB EXACT (2 TGs/Core) 4-SG BQ=32 BK=128 NAX FlashPrefill!
//    - Union-aliased sm.s[32*128] (16,384 B EXACT!) with sm.d.{p[32*128], alpha[32], l_out[32]}
//    - Halves K-loop iterations & doubles NAX opPV K-dim (64 -> 128)
//    - Register-resident m_old/l_old + 4-thread-per-row simd_shuffle_xor reduction
//    - Near loop reads 32 KiB L1-resident rel_proj directly (zero sm_rel!)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_attn_prefill_flash_nax_bk128(
    device bfloat* q              [[buffer(0)]], // [24, L, 128] head-major
    device const bfloat* r        [[buffer(1)]], // [24, L, 16] head-major
    device const bfloat* rel_proj [[buffer(2)]], // [1024, 16]
    device bfloat* k_cache        [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device bfloat* v_cache        [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [L, in_stride]
    device bfloat* out            [[buffer(6)]], // [L, 24, 128]
    constant InkFlashParams& p    [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint q0 = tgid.x * 32u;
    const uint h  = tgid.y;
    if (q0 >= p.L || h >= INK_HQ) return;
    const uint q_cnt = min(32u, p.L - q0);
    const uint hk = h / 3u;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    union InkFa16K {
        float s[32 * 128]; // 16,384 B exact -> 2 TGs/core!
        struct {
            bfloat p[32 * 128]; // 8,192 B
            float  alpha[32];   // 128 B
            float  l_out[32];   // 128 B
        } d;
    };
    threadgroup InkFa16K sm;

    const int a_first = (int)p.start_pos + (int)q0;
    const int a_last  = (int)p.start_pos + (int)(q0 + q_cnt) - 1;
    const int lo = (p.window > 0u) ? max(0, a_first - (int)p.window + 1) : 0;
    const int k_begin = (lo / 128) * 128;
    const uint kv_rows = (p.window > 0u) ? p.kv_ring : (uint)(a_last + 1);

    device bfloat* qb = q + (uint64_t)h * p.L * 128ull;
    device const bfloat* rb_h = r + (uint64_t)h * p.L * 16ull;
    device bfloat* kb = k_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;
    device bfloat* vb = v_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qb, dextents<int32_t, 2>(128, (int32_t)p.L));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kb, dextents<int32_t, 2>(128, (int32_t)kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vb, dextents<int32_t, 2>(128, (int32_t)kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sm.d.p, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)q0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const uint qr   = tid >> 2;         // 0..31
    const uint col0 = (tid & 3u) * 32u; // 0, 32, 64, 96
    const bool q_valid = (qr < q_cnt);
    const int a_row = (int)p.start_pos + (int)(q0 + qr);

    float m_old = q_valid ? ((float)q_in[(uint64_t)(q0 + qr) * p.in_stride + p.sink_col_off + h] * INK_LOG2E) : -INFINITY;
    float l_old = q_valid ? 1.0f : 0.0f;

    // Preload r[q0 + qr] once in registers for the near loop!
    float4 rv0 = float4(0.0f), rv1 = float4(0.0f), rv2 = float4(0.0f), rv3 = float4(0.0f);
    if (q_valid) {
        device const bfloat* rp = rb_h + (uint64_t)(q0 + qr) * 16ull;
        ulong2 ra = *(device const ulong2*)(rp);
        ulong2 rb = *(device const ulong2*)(rp + 8u);
        rv0 = float4(as_type<bfloat4>(ra.x)); rv1 = float4(as_type<bfloat4>(ra.y));
        rv2 = float4(as_type<bfloat4>(rb.x)); rv3 = float4(as_type<bfloat4>(rb.y));
    }

    bool first_blk = true;
    int k_near_begin = k_begin;
    // Far-past loop (global layers, dist >= 1024 -> zero rel_proj, zero masking!)
    if (p.window == 0u && a_first >= (int)INK_RELEXT + 128) {
        int k_far_end = ((a_first - (int)INK_RELEXT) / 128) * 128;
        for (int k0 = k_begin; k0 < k_far_end; k0 += 128) {
            auto mK = tK.slice(0, (int32_t)k0);
            auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            opQK.run(mQ, mK, cS);
            if (!first_blk) threadgroup_barrier(mem_flags::mem_threadgroup);
            first_blk = false;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    auto idx = cS.get_multidimensional_index(i);
                    sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * qscale;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bfloat pb[32];
            float alpha = 1.0f;
            if (q_valid) {
                float m_loc = -INFINITY;
                for (uint j = 0u; j < 32u; ++j) m_loc = max(m_loc, sm.s[qr * 128u + col0 + j]);
                float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
                m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
                float m_new = max(m_old, m_blk);
                alpha = (m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new);
                float l_loc = 0.0f;
                for (uint j = 0u; j < 32u; ++j) {
                    float pr = fast::exp2(sm.s[qr * 128u + col0 + j] - m_new);
                    pb[j] = (bfloat)pr;
                    l_loc += pr;
                }
                float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
                l_blk += simd_shuffle_xor(l_blk, 2);
                m_old = m_new;
                l_old = l_old * alpha + l_blk;
            } else {
                for (uint j = 0u; j < 32u; ++j) pb[j] = (bfloat)0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < 32u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
            if ((tid & 3u) == 0u) sm.d.alpha[qr] = alpha;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    float a = sm.d.alpha[(uint)idx[1]];
                    if (a != 1.0f) cO[i] *= a;
                }
            }
            auto mV = tV.slice(0, (int32_t)k0);
            opPV.run(tP, mV, cO);
        }
        k_near_begin = k_far_end;
    }

    // Near loop (local SWA-1024 + last 1024 of global; direct L1-resident rel_proj!)
    for (int k0 = k_near_begin; k0 <= a_last; k0 += 128) {
        // SWA_RING = 9216 = 72 * 128 (exact multiple of 128 -> zero wrap inside a 128-row KV block!)
        uint ring_k0 = (p.window > 0u) ? ((uint)k0 % p.kv_ring) : (uint)k0;
        auto mK = tK.slice(0, (int32_t)ring_k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        if (!first_blk) threadgroup_barrier(mem_flags::mem_threadgroup);
        first_blk = false;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sm.s[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * qscale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat pb[32];
        float alpha = 1.0f;
        if (q_valid) {
            float sv[32];
            float m_loc = -INFINITY;
            int d_base = a_row - (k0 + (int)col0);
            for (uint j = 0u; j < 32u; ++j) {
                int dist = d_base - (int)j;
                bool valid = (dist >= 0) && (p.window == 0u || dist < (int)p.window);
                float s = valid ? sm.s[qr * 128u + col0 + j] : -INFINITY;
                if (valid && dist < (int)INK_RELEXT) {
                    device const bfloat* rp = rel_proj + (uint64_t)dist * 16ull;
                    ulong2 pa = *(device const ulong2*)(rp);
                    ulong2 pb_r = *(device const ulong2*)(rp + 8u);
                    float b = dot(rv0, float4(as_type<bfloat4>(pa.x)))   + dot(rv1, float4(as_type<bfloat4>(pa.y)))
                            + dot(rv2, float4(as_type<bfloat4>(pb_r.x))) + dot(rv3, float4(as_type<bfloat4>(pb_r.y)));
                    s += (float)(bfloat)b * INK_LOG2E;
                }
                sv[j] = s;
                m_loc = max(m_loc, s);
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float m_new = max(m_old, m_blk);
            alpha = (m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new);
            float l_loc = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                float pr = (sv[j] == -INFINITY) ? 0.0f : fast::exp2(sv[j] - m_new);
                pb[j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            m_old = m_new;
            l_old = l_old * alpha + l_blk;
        } else {
            for (uint j = 0u; j < 32u; ++j) pb[j] = (bfloat)0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 32u; ++j) sm.d.p[qr * 128u + col0 + j] = pb[j];
        if ((tid & 3u) == 0u) sm.d.alpha[qr] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                float a = sm.d.alpha[(uint)idx[1]];
                if (a != 1.0f) cO[i] *= a;
            }
        }
        auto mV = tV.slice(0, (int32_t)ring_k0);
        opPV.run(tP, mV, cO);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) sm.d.l_out[qr] = l_old;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = 1.0f / sm.d.l_out[rr];
                float gv = (float)q_in[(uint64_t)(q0 + rr) * p.in_stride + p.gate_col_off + h * 128u + col];
                out[((uint64_t)(q0 + rr) * 24ull + h) * 128ull + col] = (bfloat)(cO[i] * inv_l * sigmoid_f32(gv));
            }
        }
    }
}

// ============================================================================
// 5. Move 37 R10: 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64 Direct-Gather MoE
//    (NVFP4 + MXFP8, ZERO p_moe_gather, ZERO bank conflicts LDS=68, ZERO epilogue smem!)
// ============================================================================
inline short2 ink_r10_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
inline void ink_r10_load_a_dev(thread T& pa, device const bfloat* r0, device const bfloat* r1) {
    const bfloat4 a0 = *(device const bfloat4*)(r0);
    const bfloat4 a1 = *(device const bfloat4*)(r1);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j]     = a0[j];
        pa[4 + j] = a1[j];
    }
}

template <typename T>
inline void ink_r10_load_b_tg(thread T& pb, threadgroup const bfloat* Ws, int tn, int koff, short2 home) {
    const int k0 = koff + home.x;
    const bfloat4 b0 = *(threadgroup const bfloat4*)(Ws + (tn + home.y)      * 68 + k0);
    const bfloat4 b1 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 8)  * 68 + k0);
    const bfloat4 b2 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 16) * 68 + k0);
    const bfloat4 b3 = *(threadgroup const bfloat4*)(Ws + (tn + home.y + 24) * 68 + k0);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[0 + j]  = b0[j];
        pb[4 + j]  = b1[j];
        pb[8 + j]  = b2[j];
        pb[12 + j] = b3[j];
    }
}

inline void ink_dequant_nvfp4_32_bf4(uint4 pk, uchar2 scp, threadgroup bfloat4* dst) {
    half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
    uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
    uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
    dst[0] = bfloat4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0);
    dst[1] = bfloat4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0);
    dst[2] = bfloat4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0);
    dst[3] = bfloat4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0);
    dst[4] = bfloat4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1);
    dst[5] = bfloat4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1);
    dst[6] = bfloat4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1);
    dst[7] = bfloat4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1);
}

// 5a. NVFP4 Gate+Up Direct-Gather 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gu_nvfp4_r10_m64_bk64(
    device const bfloat* X_norm      [[buffer(0)]], // [M, H] BF16 (direct from norm_q!)
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device bfloat* mid_sorted        [[buffer(6)]], // [M*8, INTER] BF16
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    const uint N2 = p.N * 2u;
    const uint num_n = (N2 + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    const int mc = (int)tl.count;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1u);
    const int tm = 32 * sg_m, tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = ink_r10_frag_home(lane);

    const uint t0 = sorted_routes[tl.start + (uint)min(tm + home.y,          mc - 1)] / p.top_k;
    const uint t1 = sorted_routes[tl.start + (uint)min(tm + home.y + 8,      mc - 1)] / p.top_k;
    const uint t2 = sorted_routes[tl.start + (uint)min(tm + 16 + home.y,     mc - 1)] / p.top_k;
    const uint t3 = sorted_routes[tl.start + (uint)min(tm + 16 + home.y + 8, mc - 1)] / p.top_k;
    device const bfloat* xr0 = X_norm + (uint64_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = X_norm + (uint64_t)t1 * p.K + (uint)home.x;
    device const bfloat* xr2 = X_norm + (uint64_t)t2 * p.K + (uint)home.x;
    device const bfloat* xr3 = X_norm + (uint64_t)t3 * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core, zero bank conflicts!

    const uint64_t kb = p.K >> 1, kg = p.K >> 4;
    const uint64_t ew_base = (uint64_t)tl.expert * N2 * kb;
    const uint64_t es_base = (uint64_t)tl.expert * N2 * kg;

    const uint rw = tid >> 1, ch = tid & 1u;
    const uint row_g = min(n0 + rw, N2 - 1u);
    device const uchar* wrow = w13 + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s13 + es_base + (uint64_t)row_g * kg + (ch << 1);
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 pk = *(device const uint4*)(wrow + (k >> 1));
        const uchar2 scp = *(device const uchar2*)(srow + (k >> 4));
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_dequant_nvfp4_32_bf4(pk, scp, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                ink_r10_load_b_tg(pb, Ws, tn, kk, home);
                ink_r10_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    ink_r10_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const float phi = phi13[tl.expert];
        const uint j0 = (n0 + (uint)tn + (uint)home.x) >> 1;
        const uint j1 = j0 + 8u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(tl.start + (uint)(tm + rr)) * p.N;
                if (j0 + 1u < p.N) {
                    *(device bfloat2*)(yrow + j0) = bfloat2(
                        ink_softcap_swiglu(c0_acc[i*4+0] * phi, c0_acc[i*4+1] * phi),
                        ink_softcap_swiglu(c0_acc[i*4+2] * phi, c0_acc[i*4+3] * phi));
                }
                if (j1 + 1u < p.N) {
                    *(device bfloat2*)(yrow + j1) = bfloat2(
                        ink_softcap_swiglu(c0_acc[8+i*4+0] * phi, c0_acc[8+i*4+1] * phi),
                        ink_softcap_swiglu(c0_acc[8+i*4+2] * phi, c0_acc[8+i*4+3] * phi));
                }
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(tl.start + (uint)(tm + rr)) * p.N;
                    if (j0 + 1u < p.N) {
                        *(device bfloat2*)(yrow + j0) = bfloat2(
                            ink_softcap_swiglu(c1_acc[i*4+0] * phi, c1_acc[i*4+1] * phi),
                            ink_softcap_swiglu(c1_acc[i*4+2] * phi, c1_acc[i*4+3] * phi));
                    }
                    if (j1 + 1u < p.N) {
                        *(device bfloat2*)(yrow + j1) = bfloat2(
                            ink_softcap_swiglu(c1_acc[8+i*4+0] * phi, c1_acc[8+i*4+1] * phi),
                            ink_softcap_swiglu(c1_acc[8+i*4+2] * phi, c1_acc[8+i*4+3] * phi));
                    }
                }
            }
        }
    }
}

// 5b. NVFP4 Down 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_nvfp4_r10_m64_bk64(
    device const bfloat* mid_sorted  [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    const int mc = (int)tl.count;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1u);
    const int tm = 32 * sg_m, tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = ink_r10_frag_home(lane);

    const uint s0 = tl.start + (uint)min(tm + home.y,          mc - 1);
    const uint s1 = tl.start + (uint)min(tm + home.y + 8,      mc - 1);
    const uint s2_i = tl.start + (uint)min(tm + 16 + home.y,   mc - 1);
    const uint s3 = tl.start + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)s0   * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)s1   * p.K + (uint)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)s2_i * p.K + (uint)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)s3   * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 68]; // 8.5 KiB -> 3 TGs/core!

    const uint64_t kb = p.K >> 1, kg = p.K >> 4;
    const uint64_t ew_base = (uint64_t)tl.expert * p.N * kb;
    const uint64_t es_base = (uint64_t)tl.expert * p.N * kg;

    const uint rw = tid >> 1, ch = tid & 1u;
    const uint row_g = min(n0 + rw, p.N - 1u);
    device const uchar* wrow = w2 + ew_base + (uint64_t)row_g * kb + (ch << 4);
    device const uchar* srow = s2 + es_base + (uint64_t)row_g * kg + (ch << 1);
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 pk = *(device const uint4*)(wrow + (k >> 1));
        const uchar2 scp = *(device const uchar2*)(srow + (k >> 4));
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_dequant_nvfp4_32_bf4(pk, scp, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                ink_r10_load_b_tg(pb, Ws, tn, kk, home);
                ink_r10_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    ink_r10_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const float phi = phi2[tl.expert];
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const uint rids[4] = { sorted_routes[s0], sorted_routes[s1], sorted_routes[s2_i], sorted_routes[s3] };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = down_out + (uint64_t)rids[i] * p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4(bfloat(c0_acc[i*4+0]*phi), bfloat(c0_acc[i*4+1]*phi), bfloat(c0_acc[i*4+2]*phi), bfloat(c0_acc[i*4+3]*phi));
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4(bfloat(c0_acc[8+i*4+0]*phi), bfloat(c0_acc[8+i*4+1]*phi), bfloat(c0_acc[8+i*4+2]*phi), bfloat(c0_acc[8+i*4+3]*phi));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = down_out + (uint64_t)rids[2 + i] * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4(bfloat(c1_acc[i*4+0]*phi), bfloat(c1_acc[i*4+1]*phi), bfloat(c1_acc[i*4+2]*phi), bfloat(c1_acc[i*4+3]*phi));
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4(bfloat(c1_acc[8+i*4+0]*phi), bfloat(c1_acc[8+i*4+1]*phi), bfloat(c1_acc[8+i*4+2]*phi), bfloat(c1_acc[8+i*4+3]*phi));
                }
            }
        }
    }
}

// 5c. MXFP8 Gate+Up Direct-Gather 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gu_mxfp8_r10_m64_bk64(
    device const bfloat* X_norm      [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    const uint N2 = p.N * 2u;
    const uint num_n = (N2 + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= N2) return;

    const int mc = (int)tl.count;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1u);
    const int tm = 32 * sg_m, tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = ink_r10_frag_home(lane);

    const uint t0 = sorted_routes[tl.start + (uint)min(tm + home.y,          mc - 1)] / p.top_k;
    const uint t1 = sorted_routes[tl.start + (uint)min(tm + home.y + 8,      mc - 1)] / p.top_k;
    const uint t2 = sorted_routes[tl.start + (uint)min(tm + 16 + home.y,     mc - 1)] / p.top_k;
    const uint t3 = sorted_routes[tl.start + (uint)min(tm + 16 + home.y + 8, mc - 1)] / p.top_k;
    device const bfloat* xr0 = X_norm + (uint64_t)t0 * p.K + (uint)home.x;
    device const bfloat* xr1 = X_norm + (uint64_t)t1 * p.K + (uint)home.x;
    device const bfloat* xr2 = X_norm + (uint64_t)t2 * p.K + (uint)home.x;
    device const bfloat* xr3 = X_norm + (uint64_t)t3 * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 68];

    const uint64_t kb = p.K, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)tl.expert * N2 * kb;
    const uint64_t es_base = (uint64_t)tl.expert * N2 * kg;

    const uint rw = tid >> 1, ch = tid & 1u;
    const uint row_g = min(n0 + rw, N2 - 1u);
    device const uchar* wrow = w13 + ew_base + (uint64_t)row_g * kb + (ch << 5);
    device const uchar* srow = s13 + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 w0 = *(device const uint4*)(wrow + k);
        const uint4 w1 = *(device const uint4*)(wrow + k + 16u);
        const uchar sc = srow[k >> 5];
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_dequant_mxfp8_32(w0, w1, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                ink_r10_load_b_tg(pb, Ws, tn, kk, home);
                ink_r10_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    ink_r10_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint j0 = (n0 + (uint)tn + (uint)home.x) >> 1;
        const uint j1 = j0 + 8u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(tl.start + (uint)(tm + rr)) * p.N;
                if (j0 + 1u < p.N) {
                    *(device bfloat2*)(yrow + j0) = bfloat2(
                        ink_softcap_swiglu(c0_acc[i*4+0], c0_acc[i*4+1]),
                        ink_softcap_swiglu(c0_acc[i*4+2], c0_acc[i*4+3]));
                }
                if (j1 + 1u < p.N) {
                    *(device bfloat2*)(yrow + j1) = bfloat2(
                        ink_softcap_swiglu(c0_acc[8+i*4+0], c0_acc[8+i*4+1]),
                        ink_softcap_swiglu(c0_acc[8+i*4+2], c0_acc[8+i*4+3]));
                }
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(tl.start + (uint)(tm + rr)) * p.N;
                    if (j0 + 1u < p.N) {
                        *(device bfloat2*)(yrow + j0) = bfloat2(
                            ink_softcap_swiglu(c1_acc[i*4+0], c1_acc[i*4+1]),
                            ink_softcap_swiglu(c1_acc[i*4+2], c1_acc[i*4+3]));
                    }
                    if (j1 + 1u < p.N) {
                        *(device bfloat2*)(yrow + j1) = bfloat2(
                            ink_softcap_swiglu(c1_acc[8+i*4+0], c1_acc[8+i*4+1]),
                            ink_softcap_swiglu(c1_acc[8+i*4+2], c1_acc[8+i*4+3]));
                    }
                }
            }
        }
    }
}

// 5d. MXFP8 Down 8.5 KiB 3-TG/Core 4-SG BM=64 BN=64 BK=64
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_mxfp8_r10_m64_bk64(
    device const bfloat* mid_sorted  [[buffer(0)]],
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (n0 >= p.N) return;

    const int mc = (int)tl.count;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1u);
    const int tm = 32 * sg_m, tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = ink_r10_frag_home(lane);

    const uint s0 = tl.start + (uint)min(tm + home.y,          mc - 1);
    const uint s1 = tl.start + (uint)min(tm + home.y + 8,      mc - 1);
    const uint s2_i = tl.start + (uint)min(tm + 16 + home.y,   mc - 1);
    const uint s3 = tl.start + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)s0   * p.K + (uint)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)s1   * p.K + (uint)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)s2_i * p.K + (uint)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)s3   * p.K + (uint)home.x;

    threadgroup bfloat Ws[64 * 68];

    const uint64_t kb = p.K, kg = p.K >> 5;
    const uint64_t ew_base = (uint64_t)tl.expert * p.N * kb;
    const uint64_t es_base = (uint64_t)tl.expert * p.N * kg;

    const uint rw = tid >> 1, ch = tid & 1u;
    const uint row_g = min(n0 + rw, p.N - 1u);
    device const uchar* wrow = w2 + ew_base + (uint64_t)row_g * kb + (ch << 5);
    device const uchar* srow = s2 + es_base + (uint64_t)row_g * kg + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 68u + (ch << 5));

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        const uint4 w0 = *(device const uint4*)(wrow + k);
        const uint4 w1 = *(device const uint4*)(wrow + k + 16u);
        const uchar sc = srow[k >> 5];
        if (k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_dequant_mxfp8_32(w0, w1, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 64; kk += 16) {
                ink_r10_load_b_tg(pb, Ws, tn, kk, home);
                ink_r10_load_a_dev(pa, xr0 + k + kk, xr1 + k + kk);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    ink_r10_load_a_dev(pa, xr2 + k + kk, xr3 + k + kk);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const uint rids[4] = { sorted_routes[s0], sorted_routes[s1], sorted_routes[s2_i], sorted_routes[s3] };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = down_out + (uint64_t)rids[i] * p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4(bfloat(c0_acc[i*4+0]), bfloat(c0_acc[i*4+1]), bfloat(c0_acc[i*4+2]), bfloat(c0_acc[i*4+3]));
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4(bfloat(c0_acc[8+i*4+0]), bfloat(c0_acc[8+i*4+1]), bfloat(c0_acc[8+i*4+2]), bfloat(c0_acc[8+i*4+3]));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = down_out + (uint64_t)rids[2 + i] * p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4(bfloat(c1_acc[i*4+0]), bfloat(c1_acc[i*4+1]), bfloat(c1_acc[i*4+2]), bfloat(c1_acc[i*4+3]));
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4(bfloat(c1_acc[8+i*4+0]), bfloat(c1_acc[8+i*4+1]), bfloat(c1_acc[8+i*4+2]), bfloat(c1_acc[8+i*4+3]));
                }
            }
        }
    }
}

// ============================================================================
// 6. Move 37 R10 Wave 4: Zero-Spill BF16 NAX GEMMs (4-SG 64x64 + 8-SG 128x64)
//    Fixes 64-acc/thread register spill in ink_gemm_bf16_nax_m64 & doubles grid!
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_gemm_bf16_nax_r10_m64(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        auto sX = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        auto sW = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        op.run(sX, sW, c0);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            const uint cc = n0 + (uint)idx[0];
            const uint rr = m0 + (uint)idx[1];
            if (cc < p.N && rr < p.M) Y[(uint64_t)rr * p.N + cc] = (bfloat)c0[i];
        }
    }
}

// 7. Single-dispatch DFlash2 draft-row gather (replaces up to 64 mm_enc_copy_buf blits!)
//    Grid: (n_active * n_drafts, 1, 1), TG: (256, 1, 1)
//    p.M = n_active, p.N = n_drafts, p.K = H, p.pad = DF2_BLOCK (8)
kernel void ink_df2_gather_draft_rows(
    device const bfloat* src  [[buffer(0)]],
    device bfloat* dst        [[buffer(1)]],
    constant InkGemmParams& p [[buffer(2)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    const uint s = tgid / p.N;
    const uint j = tgid - s * p.N;
    if (s >= p.M) return;
    const uint src_row = s * p.flags + 1u + j;
    device const ulong2* sp = (device const ulong2*)(src + (uint64_t)src_row * p.K);
    device ulong2* dp = (device ulong2*)(dst + (uint64_t)tgid * p.K);
    const uint n_vec = p.K >> 3;
    for (uint i = tid; i < n_vec; i += 256u) dp[i] = sp[i];
}

#endif
