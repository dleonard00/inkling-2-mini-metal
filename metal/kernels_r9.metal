#ifndef INKLING2_KERNELS_R9_METAL
#define INKLING2_KERNELS_R9_METAL

// ============================================================================
// Move 37 Round 9 Verified Kernels:
//   1. Zero-smX BK=128 Padded LDS=136 Q4 NAX Turbo (DFlash2 -15%..-32.5%!)
//   2. Direct-Device BK=128 BF16 NAX GEMM (Wide-N in_proj/q_proj -1.9%..-3.4%!)
//   3. Zero-RSS Split-KV NAX FlashPrefill (16K warm prefix tail, 0 extra RAM!)
// ============================================================================

inline void ink_dequant_q4_bf16_32(uint4 q4, half sc, half bi, threadgroup bfloat4* dst) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint wd = q4[j];
        dst[2u * j + 0u] = bfloat4(float4(ink_q4_unpack_lo(wd, sc, bi)));
        dst[2u * j + 1u] = bfloat4(float4(ink_q4_unpack_hi(wd, sc, bi)));
    }
}

// 1a. Zero-smX 8.5 KiB 3-TG/Core BK=128 Padded LDS=136 Q4 NAX (BM=16, BN=32, 4 SGs -> BF16)
kernel void ink_gemm_q4_bf16_r9_m16_bn32(
    device bfloat* X           [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[32u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 16>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr = tid >> 2, ch = tid & 3u, g_half = ch >> 1;
    uint vid = min(n0 + wr, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row + ch * 4u;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 q4 = *(device const uint4*)wr_base;
    half sc = (half)(float)sr_base[g_half], bi = (half)(float)br_base[g_half];
    ink_dequant_q4_bf16_32(q4, sc, bi, wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 q4_n = uint4(0u);
        half sc_n = 0.0h, bi_n = 0.0h;
        if (k0 + 128u < p.K) {
            uint gn = ((k0 + 128u) >> 6) + g_half;
            q4_n = *(device const uint4*)(wr_base + ((k0 + 128u) >> 3));
            sc_n = (half)(float)sr_base[gn];
            bi_n = (half)(float)br_base[gn];
        }
        auto sX = tX.slice<128, 16>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_q4_bf16_32(q4_n, sc_n, bi_n, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

// 1b. Zero-smX 8.5 KiB 3-TG/Core BK=128 Padded LDS=136 Q4 NAX (BM=16, BN=32, 4 SGs -> F32)
kernel void ink_gemm_q4_f32_r9_m16_bn32(
    device bfloat* X           [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* Y            [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = ((p.N > 32768u) ? tgid.x : stripe_tile_id(tgid.x, num_n)) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[32u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 16>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr = tid >> 2, ch = tid & 3u, g_half = ch >> 1;
    uint vid = min(n0 + wr, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row + ch * 4u;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 q4 = *(device const uint4*)wr_base;
    half sc = (half)(float)sr_base[g_half], bi = (half)(float)br_base[g_half];
    ink_dequant_q4_bf16_32(q4, sc, bi, wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 q4_n = uint4(0u);
        half sc_n = 0.0h, bi_n = 0.0h;
        if (k0 + 128u < p.K) {
            uint gn = ((k0 + 128u) >> 6) + g_half;
            q4_n = *(device const uint4*)(wr_base + ((k0 + 128u) >> 3));
            sc_n = (half)(float)sr_base[gn];
            bi_n = (half)(float)br_base[gn];
        }
        auto sX = tX.slice<128, 16>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_q4_bf16_32(q4_n, sc_n, bi_n, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

// 1c. Zero-smX 8.5 KiB 3-TG/Core BK=128 Split-K Q4 NAX (BM=16, BN=32, 4 SGs -> F32 partial)
kernel void ink_gemm_q4_sk_r9_m16_bn32(
    device bfloat* X           [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* partial      [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y, SK = p._pad;
    uint m0 = tgid.z * 16u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint k_tiles = p.K >> 7;
    uint kt_per = (k_tiles + SK - 1u) / SK;
    uint kt_start = sk * kt_per;
    uint kt_end = min(k_tiles, (sk + 1u) * kt_per);
    if (kt_start >= kt_end) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[32u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 16>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr = tid >> 2, ch = tid & 3u, g_half = ch >> 1;
    uint vid = min(n0 + wr, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row + ch * 4u;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint k_start = kt_start << 7;
    uint k_end   = kt_end << 7;
    uint4 q4 = *(device const uint4*)(wr_base + (k_start >> 3));
    half sc = (half)(float)sr_base[(k_start >> 6) + g_half], bi = (half)(float)br_base[(k_start >> 6) + g_half];
    ink_dequant_q4_bf16_32(q4, sc, bi, wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint4 q4_n = uint4(0u);
        half sc_n = 0.0h, bi_n = 0.0h;
        if (k0 + 128u < k_end) {
            uint gn = ((k0 + 128u) >> 6) + g_half;
            q4_n = *(device const uint4*)(wr_base + ((k0 + 128u) >> 3));
            sc_n = (half)(float)sr_base[gn];
            bi_n = (half)(float)br_base[gn];
        }
        auto sX = tX.slice<128, 16>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        if (k0 + 128u < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_q4_bf16_32(q4_n, sc_n, bi_n, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + (uint)idx[0];
            if (rr < p.M && cc < p.N) partial[sk_off + (uint64_t)rr * p.N + cc] = acc[i];
        }
    }
}

// 1d. Zero-smX 17.4 KiB 2-TG/Core BK=128 Padded LDS=136 Q4 NAX (BM=64, BN=64, 8 SGs -> BF16)
kernel void ink_gemm_q4_bf16_r9_m64_bn64(
    device bfloat* X           [[buffer(0)]],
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

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr = tid >> 2, ch = tid & 3u, g_half = ch >> 1;
    uint vid = min(n0 + wr, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row + ch * 4u;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 q4 = *(device const uint4*)wr_base;
    half sc = (half)(float)sr_base[g_half], bi = (half)(float)br_base[g_half];
    ink_dequant_q4_bf16_32(q4, sc, bi, wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 q4_n = uint4(0u);
        half sc_n = 0.0h, bi_n = 0.0h;
        if (k0 + 128u < p.K) {
            uint gn = ((k0 + 128u) >> 6) + g_half;
            q4_n = *(device const uint4*)(wr_base + ((k0 + 128u) >> 3));
            sc_n = (half)(float)sr_base[gn];
            bi_n = (half)(float)br_base[gn];
        }
        auto sX = tX.slice<128, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_q4_bf16_32(q4_n, sc_n, bi_n, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

// 1e. Zero-smX 17.4 KiB 2-TG/Core BK=128 Padded LDS=136 Q4 NAX (BM=64, BN=64, 8 SGs -> F32)
kernel void ink_gemm_q4_f32_r9_m64_bn64(
    device bfloat* X           [[buffer(0)]],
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

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(
        smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<128, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr = tid >> 2, ch = tid & 3u, g_half = ch >> 1;
    uint vid = min(n0 + wr, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row + ch * 4u;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(smW + wr * LDS + (ch << 5u));

    uint4 q4 = *(device const uint4*)wr_base;
    half sc = (half)(float)sr_base[g_half], bi = (half)(float)br_base[g_half];
    ink_dequant_q4_bf16_32(q4, sc, bi, wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 q4_n = uint4(0u);
        half sc_n = 0.0h, bi_n = 0.0h;
        if (k0 + 128u < p.K) {
            uint gn = ((k0 + 128u) >> 6) + g_half;
            q4_n = *(device const uint4*)(wr_base + ((k0 + 128u) >> 3));
            sc_n = (half)(float)sr_base[gn];
            bi_n = (half)(float)br_base[gn];
        }
        auto sX = tX.slice<128, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX, tW, acc);
        if (k0 + 128u < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_dequant_q4_bf16_32(q4_n, sc_n, bi_n, wdst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool keep_f32 = (p._pad == 1u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = keep_f32 ? acc[i] : (float)(bfloat)acc[i];
        }
    }
}

// 2. Zero-RSS Split-KV NAX FlashPrefill (BQ=32, BK=64, D=128, 4 SGs -> part_o & part_ml!)
// Reads 4K/16K KV ONCE across all M=12..63 warm tail queries while saturating 80 cores via num_splits!
// Merged by existing ink_attn_merge_gate (which adds sink + sigmoid(gate)) -> 0.00 MB extra RAM!
struct InkFlashSkParams {
    uint L;
    uint start_pos;
    uint in_stride;
    uint gate_col_off;
    uint sink_col_off;
    uint kv_ring;
    uint window;
    uint slot_kv_off;
    uint num_splits;
    uint _p0, _p1, _p2;
};

// Grid: (ceil(L/32), 24, num_splits), TG: (128, 1, 1)
kernel void ink_attn_prefill_flash_nax_sk(
    device bfloat* q               [[buffer(0)]], // [24, L, 128] head-major
    device const bfloat* r         [[buffer(1)]], // [24, L, 16] head-major
    device const bfloat* rel_proj  [[buffer(2)]], // [1024, 16]
    device bfloat* k_cache         [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device bfloat* v_cache         [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device float* part_o           [[buffer(5)]], // [L * 24, num_splits, 128]
    device float2* part_ml         [[buffer(6)]], // [L * 24, num_splits]
    constant InkFlashSkParams& p   [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint q0 = tgid.x * 32u;
    const uint h  = tgid.y;
    const uint sp = tgid.z;
    if (q0 >= p.L || h >= INK_HQ || sp >= p.num_splits) return;
    const uint q_cnt = min(32u, p.L - q0);
    const uint hk = h / 3u;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    const int a_first = (int)p.start_pos + (int)q0;
    const int a_last  = (int)p.start_pos + (int)(q0 + q_cnt) - 1;
    const int lo = (p.window > 0u) ? max(0, a_first - (int)p.window + 1) : 0;
    const int k_begin = (lo / 64) * 64;
    const int total_blks = ((a_last - k_begin) / 64) + 1;
    const int blks_per = (total_blks + (int)p.num_splits - 1) / (int)p.num_splits;
    const int sb_begin = (int)sp * blks_per;
    const int sb_end   = min(total_blks, ((int)sp + 1) * blks_per);

    if (sb_begin >= sb_end) {
        if (tid < q_cnt) {
            uint64_t base = ((uint64_t)(q0 + tid) * INK_HQ + h) * p.num_splits + sp;
            part_ml[base] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const int k_sp_begin = k_begin + sb_begin * 64;
    const int k_sp_end   = min(a_last + 1, k_begin + sb_end * 64);
    const uint kv_rows   = (p.window > 0u) ? p.kv_ring : (uint)(a_last + 1);

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup bfloat sm_rel[96][16];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];

    if (tid < 32u) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    int k_near_begin = k_sp_begin;
    if (p.window == 0u && a_first >= (int)INK_RELEXT + 64) {
        int k_far_end = min(k_sp_end, ((a_first - (int)INK_RELEXT) / 64) * 64);
        for (int k0 = k_sp_begin; k0 < k_far_end; k0 += 64) {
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
                    float alpha = (sm_l[rr] > 0.0f) ? fast::exp2(mo - mn) : 0.0f;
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
        k_near_begin = max(k_sp_begin, k_far_end);
    }

    for (int k0 = k_near_begin; k0 < k_sp_end; k0 += 64) {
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
                float alpha = (sm_l[rr] > 0.0f && isfinite(mn)) ? fast::exp2(mo - mn) : 0.0f;
                float p0 = (v0 && isfinite(mn)) ? fast::exp2(s0 - mn) : 0.0f;
                float p1 = (v1 && isfinite(mn)) ? fast::exp2(s1 - mn) : 0.0f;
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

    if (tid < q_cnt) {
        uint64_t base = ((uint64_t)(q0 + tid) * INK_HQ + h) * p.num_splits + sp;
        part_ml[base] = float2(sm_m[tid], sm_l[tid]);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint lr = (uint)idx[1], cc = (uint)idx[0];
            if (lr < q_cnt && cc < 128u) {
                uint64_t base = ((uint64_t)(q0 + lr) * INK_HQ + h) * p.num_splits + sp;
                part_o[base * 128ull + cc] = cO[i];
            }
        }
    }
}

#endif
