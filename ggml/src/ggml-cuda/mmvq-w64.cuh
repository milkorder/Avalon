#pragma once
// gfx906 (wave64) up / gate of the MoE cache entries (entry_ptrs) for the i-quants with a grid: IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S. On Vega 20 these dot products are bound by instructions, not by memory (a slot hot in L2 costs as
// much as a cold one): the HIP emulations of __vcmpne4 / __vsub4 (signs) and the gathers of the grid from global memory
// were most of it. Here the grid and a table of sign masks (0xff bytes where negative) sit in LDS, the signs applied as
// (g ^ m) + (m & 0x01010101) = -g bytewise (grid bytes are > 0, no carry): the integer sums are those of vecdotq.cuh,
// the dot products the same bits. 4 waves a block share the tables, 4 rows a wave, the (row, chunk) pairs dealt to the
// lanes as flat_k does: a row's chunks c and c + 64 fall to the same lane and its rows start at 80 r mod 64, offsets
// that differ by 0 or 32 from those of 2 rows a wave (xor 32: the same butterfly sums), so the results are the bits
// of mul_mat_vec_q_moe / mul_mat_vec_q_moe_grouped. Microbench: tests/gfx906bench/expbench906.hip (1.4-1.8x).
// GGML_CUDA_MMVQ_W64=0: the generic kernels.

#if defined(GGML_USE_HIP)

static __device__ __forceinline__ int mmvq_w64_sgn(const int g, const uint32_t m) { return (g ^ m) + (m & 0x01010101u); }

// a sign byte's masks (IQ3_S, IQ2_S: the byte itself; the others a 7-bit ksigns index, the parity as 8th bit)
static __device__ __forceinline__ uint2 mmvq_w64_sgn_entry(const int i, const bool ksigns) {
    uint32_t s = (uint32_t) i;
    if (ksigns) {
        s ^= (uint32_t) (__popc(s) & 1) << 7;
    }
    uint2 m;
    m.x = ((s &  1) ? 0xffu : 0) | ((s &  2) ? 0xff00u : 0) | ((s &  4) ? 0xff0000u : 0) | ((s &   8) ? 0xff000000u : 0);
    m.y = ((s & 16) ? 0xffu : 0) | ((s & 32) ? 0xff00u : 0) | ((s & 64) ? 0xff0000u : 0) | ((s & 128) ? 0xff000000u : 0);
    return m;
}

template <ggml_type type> struct mmvq_w64_t { static constexpr bool ok = false; };
template <> struct mmvq_w64_t<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ3_S_Q8_1_MMVQ; typedef uint32_t g; static constexpr int n = 512; static constexpr bool ks = false; static constexpr int nsg = 256;
    static __device__ __forceinline__ const g * grid() { return (const g *) iq3s_grid; }
    static __device__ __forceinline__ float2 dot(const g * grid, const uint2 * sm, const void * vbq, const block_q8_1 * bq8_1, const int kbx, const int iqs) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq3->qh[iqs/2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gx = grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const int gy = grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint2 m = sm[signs_packed_8[l0/2]];
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(gx, m.x), get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(gy, m.y), get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
        }
        sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
        return make_float2(d, (float) sumi);
    }
};
template <> struct mmvq_w64_t<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ2_XXS_Q8_1_MMVQ; typedef uint64_t g; static constexpr int n = 256; static constexpr bool ks = true; static constexpr int nsg = 128;
    static __device__ __forceinline__ const g * grid() { return (const g *) iq2xxs_grid; }
    static __device__ __forceinline__ float2 dot(const g * grid, const uint2 * sm, const void * vbq, const block_q8_1 * bq8_1, const int kbx, const int iqs) {
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
        int sumi = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2 *) grid)[aux8[k0/2]];
            const uint2 m = sm[(aux32 >> (7 * k0 / 2)) & 0x7F];
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(grid_pos.x, m.x), get_int_b4(bq8_1[iqs/2].qs, k0 + 0), sumi);
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(grid_pos.y, m.y), get_int_b4(bq8_1[iqs/2].qs, k0 + 1), sumi);
        }
        const int ls = aux32 >> 27 | 1;
        sumi = sumi * ls / 8;
        const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
        return make_float2(d, (float) sumi);
    }
};
template <> struct mmvq_w64_t<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ2_XS_Q8_1_MMVQ; typedef uint64_t g; static constexpr int n = 512; static constexpr bool ks = true; static constexpr int nsg = 128;
    static __device__ __forceinline__ const g * grid() { return (const g *) iq2xs_grid; }
    static __device__ __forceinline__ float2 dot(const g * grid, const uint2 * sm, const void * vbq, const block_q8_1 * bq8_1, const int kbx, const int iqs) {
        const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t * q2 = (const uint16_t *) &q2_packed;
        const int ls0 = bq2->scales[iqs/2] & 0x0F;
        const int ls1 = bq2->scales[iqs/2] >> 4;
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2 *) grid)[q2[l0/2] & 0x1FF];
            const uint2 m = sm[q2[l0/2] >> 9];
            const int grid_l = mmvq_w64_sgn(grid_pos.x, m.x);
            const int grid_h = mmvq_w64_sgn(grid_pos.y, m.y);
            const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
            }
        }
        const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
        const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
        return make_float2(d, (float) sumi);
    }
};
template <> struct mmvq_w64_t<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ2_S_Q8_1_MMVQ; typedef uint64_t g; static constexpr int n = 1024; static constexpr bool ks = false; static constexpr int nsg = 256;
    static __device__ __forceinline__ const g * grid() { return (const g *) iq2s_grid; }
    static __device__ __forceinline__ float2 dot(const g * grid, const uint2 * sm, const void * vbq, const block_q8_1 * bq8_1, const int kbx, const int iqs) {
        const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs/2);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq2->qh[iqs/2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
        const int ls0 = bq2->scales[iqs/2] & 0x0F;
        const int ls1 = bq2->scales[iqs/2] >> 4;
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2 *) grid)[qs[l0/2] | ((qh << (8-l0)) & 0x300)];
            const uint2 m = sm[signs_packed_8[l0/2]];
            const int grid_l = mmvq_w64_sgn(grid_pos.x, m.x);
            const int grid_h = mmvq_w64_sgn(grid_pos.y, m.y);
            const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
            }
        }
        const int sumi = (__mul24(sumi0, ls0) + __mul24(sumi1, ls1) + (sumi0 + sumi1)/2)/4;
        const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
        return make_float2(d, (float) sumi);
    }
};
template <> struct mmvq_w64_t<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ3_XXS_Q8_1_MMVQ; typedef uint32_t g; static constexpr int n = 256; static constexpr bool ks = true; static constexpr int nsg = 128;
    static __device__ __forceinline__ const g * grid() { return (const g *) iq3xxs_grid; }
    static __device__ __forceinline__ float2 dot(const g * grid, const uint2 * sm, const void * vbq, const block_q8_1 * bq8_1, const int kbx, const int iqs) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gx = grid[q3[l0 + 0]];
            const int gy = grid[q3[l0 + 1]];
            const uint2 m = sm[(aux32 >> (7*l0/2)) & 0x7F];
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(gx, m.x), get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
            sumi = ggml_cuda_dp4a(mmvq_w64_sgn(gy, m.y), get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
        }
        const int ls = aux32 >> 28;
        sumi = (ls*sumi + sumi/2)/2;
        const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
        return make_float2(d, (float) sumi);
    }
};

// a dot product (d, sumi) added to a sum: the product rounded then added (contract off), or one fma; the generic kernels'
// sums are one or the other per kernel and column count (the compiler's contraction): matched bit for bit (w64check)
static __device__ __forceinline__ float mmvq_w64_mul(const float2 v) {
#pragma clang fp contract(off)
    return v.x * v.y;
}
template <bool fma> static __device__ __forceinline__ float mmvq_w64_acc(const float t, const float2 v) {
    if constexpr (fma) {
        return __builtin_fmaf(v.x, v.y, t);
    } else {
#pragma clang fp contract(off)
        return t + mmvq_w64_mul(v);
    }
}

// the generic kernels' sums on gfx906 (ROCm 7.14 clang, -O3; w64check scans the 16): mul_mat_vec_q_moe (a routed row per
// grid row) up with fma, gate rounded; mul_mat_vec_q_moe_grouped both rounded at every column count
#ifndef MMVQ_W64_F_GROUPED
#define MMVQ_W64_F_GROUPED 0
#endif
#ifndef MMVQ_W64_F_SINGLE
#define MMVQ_W64_F_SINGLE 1
#endif
#define MMVQ_W64_ROWS  4   // rows a wave
#define MMVQ_W64_WAVES 4   // waves a block (sharing the tables)

// the nc columns of one entry (nc fixed), 4 rows from row0: dots, butterfly, clamp / SwiGLU, writes
template <ggml_type type, int nc, bool has_clamp, bool fu, bool fg>
static __device__ __forceinline__ void mmvq_w64_chunk(
        const typename mmvq_w64_t<type>::g * grid, const uint2 * sm, const void * vx, const void * vgate,
        const block_q8_1 * const (&y)[MOE_GROUP_COLS], const uint32_t (&routes)[MOE_GROUP_COLS], float * dst,
        const int row0, const int nrows_x, const int ncols_x, const int stride_row_x, const uint32_t stride_channel_dst,
        const float up_min, const float up_max, const float gate_min, const float gate_max) {
    constexpr int R = MMVQ_W64_ROWS;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = mmvq_w64_t<type>::vdr;
    constexpr int lanes_per_block = qi/vdr;
    const int per_row   = (ncols_x/qk) * lanes_per_block;
    const int rows_here = min(R, nrows_x - row0);
    const int kbx_offset = row0*stride_row_x;
    float tmp[nc][R] = {{0.0f}};
    float tmp_gate[nc][R] = {{0.0f}};
    int r = 0;
    int c = threadIdx.x;
    while (c >= per_row) {
        c -= per_row;
        ++r;
    }
    while (r < rows_here) {
        const int kbx = c / lanes_per_block;
        const int kqs = vdr * (c % lanes_per_block);
        const int kby = kbx * (qk/QK8_1);
        float2 v[nc];
        float2 w[nc];
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            v[j] = mmvq_w64_t<type>::dot(grid, sm, vx,    &y[j][kby], kbx_offset + r*stride_row_x + kbx, kqs);
            w[j] = mmvq_w64_t<type>::dot(grid, sm, vgate, &y[j][kby], kbx_offset + r*stride_row_x + kbx, kqs);
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i == r) {
#pragma unroll
                for (int j = 0; j < nc; ++j) {
                    tmp[j][i] = mmvq_w64_acc<fu>(tmp[j][i], v[j]);
                    tmp_gate[j][i] = mmvq_w64_acc<fg>(tmp_gate[j][i], w[j]);
                }
            }
        }
        c += 64;
        while (c >= per_row) {
            c -= per_row;
            ++r;
        }
    }
#pragma unroll
    for (int j = 0; j < nc; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            tmp[j][i] = warp_reduce_sum<64>(tmp[j][i]);
            tmp_gate[j][i] = warp_reduce_sum<64>(tmp_gate[j][i]);
        }
    }
    if (threadIdx.x < R && (int) threadIdx.x < rows_here) {
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            float result = 0.0f;
            float gate_value = 0.0f;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (threadIdx.x == i) {
                    result = tmp[j][i];
                    gate_value = tmp_gate[j][i];
                }
            }
            if constexpr (has_clamp) {
                result = fmaxf(fminf(result, up_max), up_min);
                gate_value = fmaxf(fminf(gate_value, gate_max), gate_min);
            }
            result *= ggml_cuda_op_silu_single(gate_value);
            dst[routes[j]*stride_channel_dst + row0 + threadIdx.x] = result;
        }
    }
}

// grouped: the plan's chunk list (groups), grid rows striding over the chunks as mul_mat_vec_q_moe_grouped;
// else a routed row per grid row (mul_mat_vec_q_moe with entry_ptrs)
template <ggml_type type, bool has_clamp, bool grouped, int F = -1>
__launch_bounds__(64*MMVQ_W64_WAVES, 1)
static __global__ void mul_mat_vec_q_moe_gu_w64(
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy,
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups, const uint64_t * __restrict__ chunk_ent,
        float * __restrict__ dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float up_min, const float up_max, const float gate_min, const float gate_max) {
    // F >= 0 (tests): bit 0 fma in up at 1 column, 1 in gate at 1 column, 2 up at 2-4 columns, 3 gate at 2-4; else the
    // default (MMVQ_W64_F_GROUPED / MMVQ_W64_F_SINGLE)
    constexpr int f = F >= 0 ? F : grouped ? MMVQ_W64_F_GROUPED : MMVQ_W64_F_SINGLE;
#define MMVQ_W64_FU(n) (((f >> ((n) == 1 ? 0 : 2)) & 1) != 0)
#define MMVQ_W64_FG(n) (((f >> ((n) == 1 ? 1 : 3)) & 1) != 0)
    typedef typename mmvq_w64_t<type>::g G;
    __shared__ G     s_grid[mmvq_w64_t<type>::n];
    __shared__ uint2 s_sgn[mmvq_w64_t<type>::nsg];
    {
        const G * g = mmvq_w64_t<type>::grid();
        const int tid = threadIdx.y*64 + threadIdx.x;
        for (int i = tid; i < mmvq_w64_t<type>::n; i += 64*MMVQ_W64_WAVES) {
            s_grid[i] = g[i];
        }
        for (int i = tid; i < mmvq_w64_t<type>::nsg; i += 64*MMVQ_W64_WAVES) {
            s_sgn[i] = mmvq_w64_sgn_entry(i, mmvq_w64_t<type>::ks);
        }
    }
    __syncthreads();
    const int row0 = MMVQ_W64_ROWS*(blockIdx.x*blockDim.y + threadIdx.y);
    if (row0 >= (int) nrows_x) {
        return;
    }
    ggml_cuda_pdl_sync();
    if constexpr (grouped) {
        const mmvq_chunk_ent_reader cer = mmvq_chunk_ent_reader::make<true>(chunk_ent, groups);
        const int n_chunks = groups[0];
        for (int chunk = blockIdx.y; chunk < n_chunks; chunk += gridDim.y) {
            const int nc = groups[1 + chunk];
            uint32_t routes[MOE_GROUP_COLS];
            mmvq_chunk_routes<MOE_GROUP_COLS>(groups, chunk, nc, routes);
            uint64_t up_entry, gate_entry;
            cer.get<true>(chunk, up_entries, gate_entries, routes[0], up_entry, gate_entry);
            if (up_entry == 0) {
                continue;
            }
            const void * vx = mmvq_global_ptr(up_entry);
            const void * vgate = mmvq_global_ptr(gate_entry);
            const block_q8_1 * y[MOE_GROUP_COLS];
#pragma unroll
            for (int j = 0; j < MOE_GROUP_COLS; ++j) {
                const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
                y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
            }
            switch (nc) {
                case 1:  mmvq_w64_chunk<type, 1, has_clamp, MMVQ_W64_FU(1), MMVQ_W64_FG(1)>(s_grid, s_sgn, vx, vgate, y, routes, dst, row0, nrows_x, ncols_x, stride_row_x, stride_channel_dst, up_min, up_max, gate_min, gate_max); break;
                case 2:  mmvq_w64_chunk<type, 2, has_clamp, MMVQ_W64_FU(2), MMVQ_W64_FG(2)>(s_grid, s_sgn, vx, vgate, y, routes, dst, row0, nrows_x, ncols_x, stride_row_x, stride_channel_dst, up_min, up_max, gate_min, gate_max); break;
                case 3:  mmvq_w64_chunk<type, 3, has_clamp, MMVQ_W64_FU(2), MMVQ_W64_FG(2)>(s_grid, s_sgn, vx, vgate, y, routes, dst, row0, nrows_x, ncols_x, stride_row_x, stride_channel_dst, up_min, up_max, gate_min, gate_max); break;
                default: mmvq_w64_chunk<type, MOE_GROUP_COLS, has_clamp, MMVQ_W64_FU(2), MMVQ_W64_FG(2)>(s_grid, s_sgn, vx, vgate, y, routes, dst, row0, nrows_x, ncols_x, stride_row_x, stride_channel_dst, up_min, up_max, gate_min, gate_max); break;
            }
        }
    } else {
        const uint32_t route = blockIdx.y;
        const uint64_t up_entry = up_entries[route];
        if (up_entry == 0) {
            return;   // a row the cache does not hold: computed elsewhere
        }
        const void * vx = mmvq_global_ptr(up_entry);
        const void * vgate = mmvq_global_ptr(gate_entries[route]);
        const uint32_t channel_y = act_ids ? act_ids[route] : fastmodulo(route, nchannels_y);
        const block_q8_1 * y[MOE_GROUP_COLS];
        uint32_t routes[MOE_GROUP_COLS];
#pragma unroll
        for (int j = 0; j < MOE_GROUP_COLS; ++j) {
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
            routes[j] = route;
        }
        mmvq_w64_chunk<type, 1, has_clamp, MMVQ_W64_FU(1), MMVQ_W64_FG(1)>(s_grid, s_sgn, vx, vgate, y, routes, dst, row0, nrows_x, ncols_x, stride_row_x, stride_channel_dst, up_min, up_max, gate_min, gate_max);
    }
    ggml_cuda_pdl_lc();
#undef MMVQ_W64_FU
#undef MMVQ_W64_FG
}

static bool mmvq_w64_on() {
    static const bool on = !getenv("GGML_CUDA_MMVQ_W64") || atoi(getenv("GGML_CUDA_MMVQ_W64")) != 0;
    return on;
}


// ---- down (no gate): IQ4_NL, Q2_0 ----
// The generic kernels for down (K short: mul_mat_vec_q_moe <4 rows, not flat_k> at 1 token, mul_mat_vec_q_moe_grouped
// <4 rows, not flat_k> at 2-4) give lane t of a 64-lane warp the chunk (kbx = t / lpb, kqs = vdr * (t % lpb)) of each of
// their 4 rows (one pass when K / qk <= vdr * 64 / qi: one dot product, a leaf 0 + dot, lanes past the row's chunks 0) and
// sum each row with the xor butterfly of warp_reduce_sum (offsets 32, 16, ..., 1). Here G lanes per row (64 / G rows a
// wave): lane g holds the leaves t = g + G m and adds them in the butterfly's order of its offsets >= G (32 ... G),
// then the offsets G / 2 ... 1 are shuffles: the same additions in the same order (bit for bit, whatever the contraction:
// a leaf 0 + d * sumi rounds the same fused or not; the tree is additions only), 4 rows x 6 shuffles -> log2(G).
template <ggml_type type> struct mmvq_w64_down_t { static constexpr bool ok = false; };
template <> struct mmvq_w64_down_t<GGML_TYPE_IQ4_NL> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_IQ4_NL_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * vx, const block_q8_1 * y, const int kbx, const int kqs) {
        return vec_dot_iq4_nl_q8_1(vx, y, kbx, kqs);
    }
};
template <> struct mmvq_w64_down_t<GGML_TYPE_Q2_0> {
    static constexpr bool ok = true; static constexpr int vdr = VDR_Q2_0_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * vx, const block_q8_1 * y, const int kbx, const int kqs) {
        return vec_dot_q2_0_q8_1(vx, y, kbx, kqs);
    }
};

#ifndef MMVQ_W64_DOWN_G
#define MMVQ_W64_DOWN_G 8   // lanes per row of down
#endif
#define MMVQ_W64_DOWN_WAVES 4

// the host's test: one pass of the generic kernel's K loop, and its 4-row (not flat) variant (short K)
template <ggml_type type> static bool mmvq_w64_down_fits(const uint32_t ncols_x) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = mmvq_w64_down_t<type>::vdr;
    return (int) (ncols_x / qk) <= vdr * 64 / qi;
}

template <ggml_type type, int G, int nc>
static __device__ __forceinline__ void mmvq_w64_down_rows(
        const void * vx, const block_q8_1 * const (&y)[MOE_GROUP_COLS], const uint32_t (&routes)[MOE_GROUP_COLS], float * dst,
        const int row, const bool row_ok, const int ncols_x, const int stride_row_x, const uint32_t stride_channel_dst) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = mmvq_w64_down_t<type>::vdr;
    constexpr int lpb = qi/vdr;
    constexpr int M = 64/G;
    const int g = threadIdx.x % G;
    const int per_row = (ncols_x/qk) * lpb;
    float x[nc][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int t = g + G*m;
        const int kbx = t / lpb;
        const int kqs = vdr * (t % lpb);
        const bool on = row_ok && t < per_row;
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            x[j][m] = 0.0f;
            if (on) {
                x[j][m] = 0.0f + mmvq_w64_down_t<type>::dot(vx, &y[j][kbx*(qk/QK8_1)], row*stride_row_x + kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int off = M/2; off >= 1; off >>= 1) {
#pragma unroll
        for (int i = 0; i < off; ++i) {
#pragma unroll
            for (int j = 0; j < nc; ++j) {
                x[j][i] = x[j][i] + x[j][i + off];
            }
        }
    }
#pragma unroll
    for (int off = G/2; off >= 1; off >>= 1) {
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            x[j][0] += __shfl_xor_sync(0xffffffff, x[j][0], off, 64);
        }
    }
    if (g == 0 && row_ok) {
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            dst[routes[j]*stride_channel_dst + row] = x[j][0];
        }
    }
}

template <ggml_type type, bool grouped, int G = MMVQ_W64_DOWN_G>
__launch_bounds__(64*MMVQ_W64_DOWN_WAVES, 1)
static __global__ void mul_mat_vec_q_moe_down_w64(
        const uint64_t * __restrict__ entries, const void * __restrict__ vy, const int32_t * __restrict__ act_ids,
        const int32_t * __restrict__ groups, const uint64_t * __restrict__ chunk_ent, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    constexpr int RW = 64/G;
    const int row = RW*(blockIdx.x*blockDim.y + threadIdx.y) + threadIdx.x/G;
    if (RW*(blockIdx.x*blockDim.y + threadIdx.y) >= (int) nrows_x) {
        return;   // the whole wave past the rows
    }
    const bool row_ok = row < (int) nrows_x;
    ggml_cuda_pdl_sync();
    if constexpr (grouped) {
        const mmvq_chunk_ent_reader cer = mmvq_chunk_ent_reader::make<false>(chunk_ent, groups);
        const int n_chunks = groups[0];
        for (int chunk = blockIdx.y; chunk < n_chunks; chunk += gridDim.y) {
            const int nc = groups[1 + chunk];
            uint32_t routes[MOE_GROUP_COLS];
            mmvq_chunk_routes<MOE_GROUP_COLS>(groups, chunk, nc, routes);
            uint64_t entry, unused;
            cer.get<false>(chunk, entries, nullptr, routes[0], entry, unused);
            if (entry == 0) {
                continue;
            }
            const void * vx = mmvq_global_ptr(entry);
            const block_q8_1 * y[MOE_GROUP_COLS];
#pragma unroll
            for (int j = 0; j < MOE_GROUP_COLS; ++j) {
                const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
                y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
            }
            switch (nc) {
                case 1:  mmvq_w64_down_rows<type, G, 1>(vx, y, routes, dst, row, row_ok, ncols_x, stride_row_x, stride_channel_dst); break;
                case 2:  mmvq_w64_down_rows<type, G, 2>(vx, y, routes, dst, row, row_ok, ncols_x, stride_row_x, stride_channel_dst); break;
                case 3:  mmvq_w64_down_rows<type, G, 3>(vx, y, routes, dst, row, row_ok, ncols_x, stride_row_x, stride_channel_dst); break;
                default: mmvq_w64_down_rows<type, G, MOE_GROUP_COLS>(vx, y, routes, dst, row, row_ok, ncols_x, stride_row_x, stride_channel_dst); break;
            }
        }
    } else {
        const uint32_t route = blockIdx.y;
        const uint64_t entry = entries[route];
        if (entry == 0) {
            return;   // a row the cache does not hold: computed elsewhere
        }
        const void * vx = mmvq_global_ptr(entry);
        const uint32_t channel_y = act_ids ? act_ids[route] : fastmodulo(route, nchannels_y);
        const block_q8_1 * y[MOE_GROUP_COLS];
        uint32_t routes[MOE_GROUP_COLS];
#pragma unroll
        for (int j = 0; j < MOE_GROUP_COLS; ++j) {
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
            routes[j] = route;
        }
        mmvq_w64_down_rows<type, G, 1>(vx, y, routes, dst, row, row_ok, ncols_x, stride_row_x, stride_channel_dst);
    }
    ggml_cuda_pdl_lc();
}

static bool mmvq_w64_down_on() {
    static const bool on = !getenv("GGML_CUDA_MMVQ_W64_DOWN") || atoi(getenv("GGML_CUDA_MMVQ_W64_DOWN")) != 0;
    return on;
}

#endif // defined(GGML_USE_HIP)
