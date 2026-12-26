// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * Routed experts for 1..8 tokens.
 *
 * Differences from the general kernels in ftq_cuda_gemm_fused.cu:
 *  - The address of an expert is computed (base + id * stride) instead of read from the table, one memory round
 *    trip less between the expert ids and the weights.
 *  - The weight words of the next step are requested before the present step is decoded.
 *  - With one token there are too few blocks to fill a large GPU, so each block uses more warps, each with fewer
 *    steps to do one after the other.
 *  - Gate/up: when several tokens use the same expert, the block of the first one decodes the weights once and
 *    serves all of them; the other blocks leave at once.
 *  - Dependent launch: blocks may start, and copy the lookup table, while the previous kernel still runs. They wait
 *    for it before they read ids or activations.
 *
 * With the same number of warps the order of the additions is that of the general kernels. The number of warps
 * differs for 1 token only.
 */

#include "ftq_cuda_moe_few.cuh"

#include <cstdio>
#include <cstdlib>

using namespace ftq_cuda_internal;
using namespace ftq_few;

namespace {

static __device__ __forceinline__ void wait_for_previous_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
static __device__ __forceinline__ void allow_next_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

/* One matrix of every expert. */
struct Bank {
    const uint8_t *payload;
    ptrdiff_t payload_stride;
    const float *scales;
    ptrdiff_t scales_stride;
    size_t row_pitch;
};

constexpr unsigned LUT_N = 1024u, LUT_SHIFT = 21u, LUT_MASK = LUT_N - 1u;
constexpr unsigned MAX_PAIRS = 64u;

struct Pair { uint32_t a, b; };

template<int NC>
static __device__ __forceinline__ Pair load_words(const uint32_t *tile, const Row<NC> &row) {
    Pair w{tile[row.a], 0u};
    if constexpr (Row<NC>::two_loads) w.b = tile[row.b];
    return w;
}

/* The eight table entries (two weights each, signs applied) of this lane's row. */
template<int NC>
static __device__ __forceinline__ void decode(Pair w, const Row<NC> &row, unsigned lane, const uint32_t *lut, uint32_t (&v)[8]) {
    const uint32_t o = __shfl_sync(0xffffffffu, w.a, (lane & 16u) | row.other);
    uint32_t hi, lo;
    row.window(w.a, w.b, o, hi, lo);
    const uint32_t s[8] = {
        Row<NC>::template state<0>(hi, lo), Row<NC>::template state<1>(hi, lo),
        Row<NC>::template state<2>(hi, lo), Row<NC>::template state<3>(hi, lo),
        Row<NC>::template state<4>(hi, lo), Row<NC>::template state<5>(hi, lo),
        Row<NC>::template state<6>(hi, lo), Row<NC>::template state<7>(hi, lo)};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t h = s[i] * 0x61C88647u;
        v[i] = lut[(h >> LUT_SHIFT) & LUT_MASK] ^ (h & 0x80008000u);
    }
}

struct X16 { float4 v[4]; };
static __device__ __forceinline__ X16 load_x(const float *x) {
    const float4 *p = reinterpret_cast<const float4 *>(x);
    return X16{{p[0], p[1], p[2], p[3]}};
}

/* Same order of additions as dot_tile_x2_fast. */
static __device__ __forceinline__ float dot(const uint32_t (&v)[8], const X16 &x) {
    float c0 = 0.0f, c1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float4 q = x.v[i >> 1];
        const float2 w0 = __half22float2(as_half2(v[i]));
        c0 = fmaf(w0.x, q.x, fmaf(w0.y, q.y, c0));
        const float2 w1 = __half22float2(as_half2(v[i + 1]));
        c1 = fmaf(w1.x, q.z, fmaf(w1.y, q.w, c1));
    }
    return c0 + c1;
}

static __device__ __forceinline__ void copy_lut(uint4 *dst, const uint32_t *src, unsigned threads) {
    const uint4 *s = reinterpret_cast<const uint4 *>(src);
    for (unsigned i = threadIdx.x; i < LUT_N / 4u; i += threads) dst[i] = s[i];
}

static __device__ __forceinline__ float glu(uint32_t op, float g, float u, float alpha, float limit) {
    if (op == FTQ_GLU_SWIGLU_CLAMP) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

/*
 * Block (tile row, pair): 16 output rows of gate and up for one (token, expert) pair.
 * W warps share the columns; every warp step covers 32 columns. M tokens are served per pass over the weights.
 */
template<int NC, int W, int M, int MIN_BLOCKS>
__global__ void __launch_bounds__(W * 32, MIN_BLOCKS) moe_few_glu_kernel(
    Bank bg, Bank bu, const uint32_t *lut_src, uint32_t n_experts, uint32_t n_pairs, uint32_t top_k, uint32_t steps,
    bool share, const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const float *d_x, ptrdiff_t x_tok_s,
    uint32_t glu_op, float glu_alpha, float glu_limit, float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    __shared__ uint4 lut_vec[LUT_N / 4u];
    __shared__ float part[W][M][2][16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x, me = blockIdx.y;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);

    copy_lut(lut_vec, lut_src, unsigned(W) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();

    /* Every warp finds the pairs that use the same expert: bit i of `mine` is pair i. */
    auto id_of = [&](unsigned p) {
        return p < n_pairs ? d_ids[ptrdiff_t(p / top_k) * ids_tok_s + ptrdiff_t(p % top_k) * ids_slot_s] : -1;
    };
    int32_t id;
    uint64_t mine;
    if (share) {
        const int32_t i0 = id_of(lane), i1 = id_of(lane + 32u);
        id = __shfl_sync(0xffffffffu, me < 32u ? i0 : i1, me & 31u);
        const uint32_t m0 = __ballot_sync(0xffffffffu, i0 == id && lane < n_pairs);
        const uint32_t m1 = __ballot_sync(0xffffffffu, i1 == id && lane + 32u < n_pairs);
        mine = (uint64_t(m1) << 32) | m0;
        if (mine & ((uint64_t(1) << me) - 1u)) return;
    } else {
        id = id_of(me);
        mine = uint64_t(1) << me;
    }

    __syncthreads(); /* the lookup table is complete */

    const unsigned row = tr * 16u + r;
    const bool valid = uint32_t(id) < n_experts;
    const Row<NC> bits(r);
    constexpr unsigned TW = Row<NC>::tile_words;
    const uint32_t *g0 = nullptr, *u0 = nullptr;
    if (valid) {
        const unsigned skip = (warp * 2u + half) * TW;
        g0 = reinterpret_cast<const uint32_t *>(bg.payload + ptrdiff_t(id) * bg.payload_stride + size_t(tr) * bg.row_pitch) + skip;
        u0 = reinterpret_cast<const uint32_t *>(bu.payload + ptrdiff_t(id) * bu.payload_stride + size_t(tr) * bu.row_pitch) + skip;
    }

    while (mine) {
        /* the next M pairs, 64 = none */
        unsigned p[M];
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            p[j] = mine ? unsigned(__ffsll(mine) - 1) : MAX_PAIRS;
            mine &= mine - 1u;
        }
        float cg[M], cu[M];
        #pragma unroll
        for (int j = 0; j < M; ++j) cg[j] = cu[j] = 0.0f;
        if (valid) {
            const float *x[M];
            #pragma unroll
            for (int j = 0; j < M; ++j) x[j] = d_x + ptrdiff_t(p[j] / top_k) * x_tok_s + (warp * 2u + half) * 16u;
            const uint32_t *pg = g0, *pu = u0;
            Pair ng = load_words<NC>(pg, bits), nu = load_words<NC>(pu, bits);
            for (unsigned k = 0; k < steps; ++k) {
                const Pair wg = ng, wu = nu;
                pg += unsigned(W) * 2u * TW;
                pu += unsigned(W) * 2u * TW;
                if (k + 1u < steps) {
                    ng = load_words<NC>(pg, bits);
                    nu = load_words<NC>(pu, bits);
                }
                X16 x0 = load_x(x[0] + size_t(k) * (unsigned(W) * 32u));
                uint32_t vg[8], vu[8];
                decode<NC>(wg, bits, lane, lut, vg);
                decode<NC>(wu, bits, lane, lut, vu);
                cg[0] += dot(vg, x0);
                cu[0] += dot(vu, x0);
                #pragma unroll
                for (int j = 1; j < M; ++j) {
                    if (p[j] < MAX_PAIRS) {
                        x0 = load_x(x[j] + size_t(k) * (unsigned(W) * 32u));
                        cg[j] += dot(vg, x0);
                        cu[j] += dot(vu, x0);
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            cg[j] += __shfl_xor_sync(0xffffffffu, cg[j], 16);
            cu[j] += __shfl_xor_sync(0xffffffffu, cu[j], 16);
            if (lane < 16u) {
                part[warp][j][0][r] = cg[j];
                part[warp][j][1][r] = cu[j];
            }
        }
        __syncthreads();
        /* one half warp per token writes the result */
        const unsigned j = tid >> 4;
        if (j < unsigned(M) && j < unsigned(W) * 2u) {
            unsigned q = MAX_PAIRS;
            #pragma unroll
            for (int i = 0; i < M; ++i) if (j == unsigned(i)) q = p[i];
            if (q < MAX_PAIRS) {
                float v = 0.0f;
                if (valid) {
                    float sg = 0.0f, su = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < W; ++k) { sg += part[k][j][0][r]; su += part[k][j][1][r]; }
                    v = glu(glu_op, sg * bg.scales[ptrdiff_t(id) * bg.scales_stride + ptrdiff_t(row)],
                            su * bu.scales[ptrdiff_t(id) * bu.scales_stride + ptrdiff_t(row)], glu_alpha, glu_limit);
                }
                d_y[ptrdiff_t(q / top_k) * y_tok_s + ptrdiff_t(q % top_k) * y_slot_s + ptrdiff_t(row)] = v;
            }
        }
        if (mine) __syncthreads();
    }
}

/*
 * Block (tile row, token): 16 output rows of sum over the token's experts of probability * (down * x), plus residual.
 * The warps are dealt to the experts in turn, as in moe_gemv_h2_weighted_reduce_kernel; W is a multiple of top_k.
 */
template<int NC, int W, int MIN_BLOCKS>
__global__ void __launch_bounds__(W * 32, MIN_BLOCKS) moe_few_reduce_kernel(
    Bank bank, const uint32_t *lut_src, uint32_t n_experts, uint32_t top_k, uint32_t n_x_slots, uint32_t steps,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *d_residual, ptrdiff_t res_row_s, float *d_y, ptrdiff_t y_row_s) {
    __shared__ uint4 lut_vec[LUT_N / 4u];
    __shared__ float part[W][16];
    __shared__ int32_t slot_id[W];
    __shared__ float slot_prob[W];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x, t = blockIdx.y, row = tr * 16u + r;
    const unsigned s = warp % top_k, ks = warp / top_k, n_ks = unsigned(W) / top_k;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);

    copy_lut(lut_vec, lut_src, unsigned(W) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();

    int32_t id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
    const float prob = d_probs[ptrdiff_t(t) * probs_tok_s + ptrdiff_t(s) * probs_slot_s];
    if (uint32_t(id) >= n_experts || (__float_as_uint(prob) << 1u) == 0u) id = -1;
    if (lane == 0u && ks == 0u) {
        slot_id[s] = id;
        slot_prob[s] = prob;
    }
    __syncthreads(); /* the table is complete */

    float c = 0.0f;
    if (id >= 0) {
        constexpr unsigned TW = Row<NC>::tile_words;
        const Row<NC> bits(r);
        const uint32_t *pw = reinterpret_cast<const uint32_t *>(
            bank.payload + ptrdiff_t(id) * bank.payload_stride + size_t(tr) * bank.row_pitch) + (ks * 2u + half) * TW;
        const float *x = d_x + ptrdiff_t(t) * x_tok_s + ptrdiff_t(s % n_x_slots) * x_slot_s + (ks * 2u + half) * 16u;
        Pair next = load_words<NC>(pw, bits);
        for (unsigned k = 0; k < steps; ++k) {
            const Pair w = next;
            pw += n_ks * 2u * TW;
            if (k + 1u < steps) next = load_words<NC>(pw, bits);
            const X16 xs = load_x(x + size_t(k) * (n_ks * 32u));
            uint32_t v[8];
            decode<NC>(w, bits, lane, lut, v);
            c += dot(v, xs);
        }
        c += __shfl_xor_sync(0xffffffffu, c, 16);
    }
    if (lane < 16u) part[warp][r] = c;
    __syncthreads();
    if (tid < 16u) {
        double sum = 0.0;
        for (unsigned i = 0u; i < top_k; ++i) {
            if (slot_id[i] < 0) continue;
            double value = 0.0;
            for (unsigned k = i; k < unsigned(W); k += top_k) value += double(part[k][r]);
            const float scale = bank.scales[ptrdiff_t(slot_id[i]) * bank.scales_stride + ptrdiff_t(row)];
            sum += value * (f32_to_f64_ieee(scale) * f32_to_f64_ieee(slot_prob[i]));
        }
        const double residual = d_residual ? f32_to_f64_ieee(d_residual[ptrdiff_t(t) * res_row_s + ptrdiff_t(row)]) : 0.0;
        d_y[ptrdiff_t(t) * y_row_s + ptrdiff_t(row)] = f64_to_f32_ieee(sum + residual);
    }
}

/* ---------- Host side ---------- */

bool env_on(const char *name, bool otherwise = true) {
    const char *v = std::getenv(name);
    return v ? std::atoi(v) != 0 : otherwise;
}

/* Only measured for, and by default only used on, compute capability 9.0 and up. */
bool switched_on(const ftq_cuda_ctx *ctx) { return ctx && env_on("FTQ_MOE_FEW", ctx->prop.major >= 9); }

void log_launch(const char *what, unsigned tokens, unsigned nc, unsigned warps) {
    if (env_on("FTQ_MOE_FEW_LOG", false)) fprintf(stderr, "ftq_few %s tokens %u nc %u warps %u\n", what, tokens, nc, warps);
}

Bank bank_of(const ::ftq_cuda_moe_table *t) {
    return Bank{t->few_payload, t->few_payload_stride, t->few_scales, t->few_scales_stride, t->few_row_pitch};
}

bool table_ok(const ::ftq_cuda_moe_table *t) {
    return t && t->few_ok && t->uniform_fixed && t->uniform_lut_h2 && t->uniform_lut_bits == 10u && t->uniform_fb == 0u &&
           (t->uniform_nc == 32u || t->uniform_nc == 40u) && !t->has_rot_in && !t->has_rot_out && t->all_fp16_mma_safe &&
           t->cols == t->pc_max && t->rows == t->pr_max && t->rows % 16u == 0u;
}

/*
 * A kernel may be launched as a dependent only if its machine code contains the wait, i.e. was built for compute
 * capability 9.0 or later. ptxVersion / binaryVersion tell which code the driver picked.
 */
template<class... P, class... A>
ftq_status launch(const ftq_cuda_ctx *ctx, void (*kernel)(P...), dim3 grid, unsigned threads, cudaStream_t stream, A... args) {
    bool dependent = ctx->prop.major >= 9 && env_on("FTQ_MOE_FEW_PDL");
    if (dependent) {
        cudaFuncAttributes fa{};
        FTQ_CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&fa, reinterpret_cast<const void *>(kernel)));
        dependent = fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
    }
    if (dependent) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(threads);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return status(cudaLaunchKernelEx(&cfg, kernel, P(args)...));
    }
    kernel<<<grid, threads, 0, stream>>>(P(args)...);
    return status(cudaGetLastError());
}

} // namespace

namespace ftq_few {

bool launch_glu(const ftq_cuda_ctx *ctx, const GluCall &c, cudaStream_t stream, ftq_status *st) {
    const ::ftq_cuda_moe_table *g = c.gate, *u = c.up;
    const uint64_t pairs = uint64_t(c.n_tokens) * c.top_k;
    if (!switched_on(ctx) || c.n_tokens < 1u || c.n_tokens > 8u || c.top_k < 1u || pairs > MAX_PAIRS) return false;
    if (!table_ok(g) || !table_ok(u) || g->uniform_nc != u->uniform_nc || g->uniform_lut_h2 != u->uniform_lut_h2 ||
        g->max_slots != u->max_slots || g->rows != u->rows || g->cols != u->cols) return false;
    if (c.glu_op != FTQ_GLU_SWIGLU && c.glu_op != FTQ_GLU_SWIGLU_CLAMP) return false;
    if (u->cols < 1024u || u->cols % 512u != 0u || (reinterpret_cast<uintptr_t>(c.x) & 15u) != 0u || (c.x_tok_s & 3) != 0) return false;

    const dim3 grid(u->rows / 16u, unsigned(pairs));
    const unsigned units = grid.x * grid.y, sms = ctx->sm_count;
    const char *share_env = std::getenv("FTQ_MOE_FEW_SHARE");
    const int share_n = share_env ? std::atoi(share_env) : c.n_tokens > 4u ? 4 : 1; /* measured, see the header */
    const bool share = c.n_tokens > 1u && share_n > 1;
    const unsigned step_pairs = u->cols / 32u;
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(u->uniform_nc, 0u, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        auto go = [&](auto kernel, unsigned warps) {
            log_launch("gate/up", c.n_tokens, NC, warps);
            *st = launch(ctx, kernel, grid, warps * 32u, stream, bank_of(g), bank_of(u), u->uniform_lut_h2, u->max_slots,
                         uint32_t(pairs), c.top_k, step_pairs / warps, share, c.ids, c.ids_slot_s, c.ids_tok_s, c.x, c.x_tok_s,
                         c.glu_op, c.glu_alpha, c.glu_limit, c.y, c.y_slot_s, c.y_tok_s);
        };
        /* the warp counts for 2 and more tokens are those of the general path */
        unsigned warps = units <= sms * 2u ? 16u : units <= sms * 4u ? 8u : 4u;
        if (const char *w_env = std::getenv("FTQ_MOE_FEW_GLU_WARPS")) warps = unsigned(std::atoi(w_env));
        const int m = share ? share_n : 1;
        if (warps >= 32u) go(moe_few_glu_kernel<NC, 32, 1, 1>, 32u);
        else if (warps >= 16u) {
            if (m > 1) go(moe_few_glu_kernel<NC, 16, 2, 1>, 16u);
            else go(moe_few_glu_kernel<NC, 16, 1, 2>, 16u);
        } else if (warps >= 8u) {
            if (m > 1) go(moe_few_glu_kernel<NC, 8, 2, 3>, 8u);
            else go(moe_few_glu_kernel<NC, 8, 1, 4>, 8u);
        } else if (m > 2) go(moe_few_glu_kernel<NC, 4, 4, 5>, 4u);
        else if (m == 2) go(moe_few_glu_kernel<NC, 4, 2, 6>, 4u);
        else go(moe_few_glu_kernel<NC, 4, 1, 8>, 4u);
    });
    return true;
}

bool launch_reduce(const ftq_cuda_ctx *ctx, const ReduceCall &c, cudaStream_t stream, ftq_status *st) {
    const ::ftq_cuda_moe_table *w = c.tbl;
    if (!switched_on(ctx) || c.n_tokens < 1u || c.n_tokens > 8u || c.top_k != 8u || !table_ok(w)) return false;
    if (w->cols < 128u || w->cols % 128u != 0u || (reinterpret_cast<uintptr_t>(c.x) & 15u) != 0u ||
        (c.x_tok_s & 3) != 0 || (c.x_slot_s & 3) != 0) return false;

    const dim3 grid(w->rows / 16u, c.n_tokens);
    const unsigned units = grid.x * grid.y, sms = ctx->sm_count;
    const unsigned step_pairs = w->cols / 32u;
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(w->uniform_nc, 0u, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        auto go = [&](auto kernel, unsigned warps) {
            log_launch("reduce", c.n_tokens, NC, warps);
            *st = launch(ctx, kernel, grid, warps * 32u, stream, bank_of(w), w->uniform_lut_h2, w->max_slots, c.top_k, c.n_x_slots,
                         step_pairs / (warps / 8u), c.ids, c.ids_slot_s, c.ids_tok_s, c.x, c.x_slot_s, c.x_tok_s,
                         c.probs, c.probs_slot_s, c.probs_tok_s, c.residual, c.res_row_s, c.y, c.y_row_s);
        };
        unsigned warps = units <= sms ? 32u : units <= sms * 2u ? 16u : 8u;
        if (const char *w_env = std::getenv("FTQ_MOE_FEW_REDUCE_WARPS")) warps = unsigned(std::atoi(w_env));
        if (warps >= 32u) go(moe_few_reduce_kernel<NC, 32, 1>, 32u);
        else if (warps >= 16u) go(moe_few_reduce_kernel<NC, 16, 2>, 16u);
        else go(moe_few_reduce_kernel<NC, 8, 4>, 8u);
    });
    return true;
}

} // namespace ftq_few
