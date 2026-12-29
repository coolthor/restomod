// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * Routed experts for few tokens: how one matrix row finds its bits inside a tile (host and device),
 * and the entry points of the launchers in ftq_cuda_moe_few.cu.
 *
 * Only the coarse trellis stream is handled (fine_bits == 0) at nc == 32 (2 bits) and nc == 40 (2.5 bits).
 */
#ifndef FTQ_CUDA_MOE_FEW_CUH
#define FTQ_CUDA_MOE_FEW_CUH

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define FTQ_FEW_HD __host__ __device__ __forceinline__
#else
#define FTQ_FEW_HD inline
#endif

namespace ftq_few {

/* low 32 bits of (hi:lo) >> s, 0 <= s < 32 */
FTQ_FEW_HD uint32_t shr64(uint32_t lo, uint32_t hi, uint32_t s) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, s);
#else
    return uint32_t(((uint64_t(hi) << 32) | lo) >> s);
#endif
}

/* high 32 bits of (hi:lo) << s, 0 <= s < 32 */
FTQ_FEW_HD uint32_t shl64(uint32_t lo, uint32_t hi, uint32_t s) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, s);
#else
    return s ? ((hi << s) | (lo >> (32u - s))) : hi;
#endif
}

/*
 * Row r of a tile reads the bits [nc*r - (16 - nc/8), nc*(r+1)) of the ring.
 *
 * nc == 32: word r and the low bits of word r-1. Each lane loads word r and takes r-1 from its neighbour.
 *
 * nc == 40: the first word of row r is (40r - 11) >> 5, which is a different word for each of the 16 rows. The four
 * words no row starts in are 1, 6, 11 and 16, one per group of four rows. So every lane loads its own first word
 * `a` and the extra word `b` of its group: each of the 20 words is read once per half warp, and one shuffle with
 * the next row gives the rest.
 */
template<int NC> struct Row;

template<> struct Row<32> {
    static constexpr unsigned tile_words = 16u;
    static constexpr bool two_loads = false;
    unsigned a, b, other;
    FTQ_FEW_HD explicit Row(unsigned r) : a(r), b(0u), other((r - 1u) & 15u) {}
    /* o = word `a` of row `other` */
    FTQ_FEW_HD void window(uint32_t wa, uint32_t, uint32_t o, uint32_t &hi, uint32_t &lo) const { hi = o; lo = wa; }
    template<int I> static FTQ_FEW_HD uint32_t state(uint32_t hi, uint32_t lo) {
        if constexpr (I < 3) return shr64(lo, hi, 28u - 4u * unsigned(I)) & 0xffffu;
        else if constexpr (I == 3) return lo >> 16;
        else return (lo >> (28u - 4u * unsigned(I))) & 0xffffu;
    }
};

template<> struct Row<40> {
    static constexpr unsigned tile_words = 20u;
    static constexpr bool two_loads = true;
    unsigned a, b, other, off;
    bool own_second;
    FTQ_FEW_HD explicit Row(unsigned r)
        : a(((40u * r + 640u - 11u) >> 5) % 20u), b(5u * (r >> 2) + 1u), other((r + 1u) & 15u),
          off((40u * r + 640u - 11u) & 31u), own_second((r & 3u) == 1u) {}
    FTQ_FEW_HD void window(uint32_t wa, uint32_t wb, uint32_t o, uint32_t &hi, uint32_t &lo) const {
        const uint32_t w1 = own_second ? wb : o;
        const uint32_t w2 = own_second ? o : wb; /* rows with r % 4 >= 2 end inside w1: their w2 is never used */
        hi = shl64(w1, wa, off);
        lo = shl64(w2, w1, off);
    }
    template<int I> static FTQ_FEW_HD uint32_t state(uint32_t hi, uint32_t lo) {
        if constexpr (I == 0) return hi >> 16;
        else if constexpr (I < 4) return (hi >> (16u - 5u * unsigned(I))) & 0xffffu;
        else return shr64(lo, hi, 48u - 5u * unsigned(I)) & 0xffffu;
    }
};

} // namespace ftq_few

#if defined(__CUDACC__)
#include "ftq_cuda_internal.cuh"

namespace ftq_few {

/*
 * The launchers return true when they launched. They return false, having done nothing, when the switch is off or a
 * rate, shape, stride or device is not one they were written for; the caller then goes on with its usual path.
 *
 * Switches, read at every call:
 *   FTQ_MOE_FEW         0 off, 1 on; not set: on for compute capability 9.0 and up
 *   FTQ_MOE_FEW_MAX     most tokens for gate/up, 1..32; 8 = as before the kernel learned more. Not set: 32
 *   FTQ_MOE_FEW_PDL=0   ordinary launches instead of dependent launches (compute capability 9.0 and up)
 *   FTQ_MOE_FEW_SHARE   how many tokens one pass over an expert's gate/up weights serves: 0 or 1 (decode again for
 *                       every token), 2, 4. Not set: 1 up to 4 tokens, 4 above. Few tokens rarely share an expert,
 *                       and then the search for sharers costs more than it saves.
 *   FTQ_MOE_FEW_GLU_WARPS (4, 8, 16, 32), FTQ_MOE_FEW_REDUCE_WARPS (8, 16, 32): warps per block, for measurements
 *   FTQ_MOE_FEW_JOBS=0  a block per (token, expert) pair also with many pairs, <n>: jobs shared among n blocks per SM
 *   FTQ_MOE_FEW_MAT=0   launch_mat off
 *   FTQ_MOE_FEW_LOG=1   one line on stderr per launch
 *   FTQ_MOE_FEW_MMA     2 to 64 tokens on the matrix unit (ftq_cuda_moe_few_mma.cu): 0 off, 1 on, 2 only gate/up, 3 only one matrix.
 *                       Not set: on for compute capability 12.1 (DGX Spark)
 */
constexpr uint32_t GLU_MAX_TOKENS = 32u;
constexpr uint32_t MMA_MAX_TOKENS = 64u; /* ftq_cuda_moe_few_mma.cu */
/* What all kernels here need: one 2 or 2.5 bit format, one lookup table, matrices at even distances. */
inline bool table_ok(const ::ftq_cuda_moe_table *t) {
    return t && t->few_ok && t->uniform_fixed && t->uniform_lut_h2 && t->uniform_lut_bits == 10u && t->uniform_fb == 0u &&
           (t->uniform_nc == 32u || t->uniform_nc == 40u) && !t->has_rot_in && !t->has_rot_out && t->all_fp16_mma_safe &&
           t->cols == t->pc_max && t->rows == t->pr_max && t->rows % 16u == 0u;
}
struct GluCall {
    const ::ftq_cuda_moe_table *gate, *up;
    uint32_t n_tokens, top_k, glu_op;
    float glu_alpha, glu_limit;
    const int32_t *ids; ptrdiff_t ids_slot_s, ids_tok_s;
    const float *x; ptrdiff_t x_tok_s;
    float *y; ptrdiff_t y_slot_s, y_tok_s;
    ftq_cuda_internal::CudaScratchArena *arena; /* room for the matrix unit's inputs; null: not used */
};
bool launch_glu_mma(const ftq_cuda_ctx *ctx, const GluCall &c, cudaStream_t stream, ftq_status *st);
bool launch_glu(const ftq_cuda_ctx *ctx, const GluCall &c, cudaStream_t stream, ftq_status *st);

/* RTX 20 series, called when a table is made: 2 bits per 16 weights that spread the lookups of a warp over the banks of
   shared memory. FTQ_TI_TWO_TABLES=0 leaves it out. Without the memory for it the table works as before. */
void build_sides(const ftq_cuda_ctx *ctx, ::ftq_cuda_moe_table *t);

/* One matrix, a result per (token, expert). */
struct MatCall {
    const ::ftq_cuda_moe_table *tbl;
    uint32_t n_tokens, top_k, n_x_slots;
    const int32_t *ids; ptrdiff_t ids_slot_s, ids_tok_s;
    const float *x; ptrdiff_t x_slot_s, x_tok_s;
    float *y; ptrdiff_t y_slot_s, y_tok_s;
    ftq_cuda_internal::CudaScratchArena *arena;
};
bool launch_mat_mma(const ftq_cuda_ctx *ctx, const MatCall &c, cudaStream_t stream, ftq_status *st);
bool launch_mat(const ftq_cuda_ctx *ctx, const MatCall &c, cudaStream_t stream, ftq_status *st);

struct ReduceCall {
    const ::ftq_cuda_moe_table *tbl;
    uint32_t n_tokens, top_k, n_x_slots;
    const int32_t *ids; ptrdiff_t ids_slot_s, ids_tok_s;
    const float *x; ptrdiff_t x_slot_s, x_tok_s;
    const float *probs; ptrdiff_t probs_slot_s, probs_tok_s;
    const float *residual; ptrdiff_t res_row_s;
    float *y; ptrdiff_t y_row_s;
};
bool launch_reduce(const ftq_cuda_ctx *ctx, const ReduceCall &c, cudaStream_t stream, ftq_status *st);

} // namespace ftq_few
#endif

#endif /* FTQ_CUDA_MOE_FEW_CUH */
