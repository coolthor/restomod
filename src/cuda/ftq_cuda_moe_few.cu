// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * Routed experts for few tokens: gate/up for 1..32, down with the weighted sum for 1..8, any one matrix for 1..32.
 *
 * Differences from the general kernels in ftq_cuda_gemm_fused.cu:
 *  - The address of an expert is computed (base + id * stride) instead of read from the table, one memory round
 *    trip less between the expert ids and the weights.
 *  - The weight words of the next step are requested before the present step is decoded.
 *  - With one token there are too few blocks to fill a large GPU, so each block uses more warps, each with fewer
 *    steps to do one after the other.
 *  - Gate/up: when several tokens use the same expert, the block of the first one decodes the weights once and
 *    serves all of them; the other blocks leave at once. Above 8 tokens the general path decodes gate and up in two
 *    launches of its own, each with planning steps before it; this kernel stays ahead of it well past that point.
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
    const uint32_t *sides; /* see TWO below, may be null */
};

constexpr unsigned LUT_N = 1024u, LUT_SHIFT = 21u, LUT_MASK = LUT_N - 1u;
/*
 * TWO: two copies of the lookup table in shared memory, the second one SIDE banks further. Shared memory has 32 banks and a bank serves one
 * address at a time, so with one table a lookup of 32 lanes takes 3.4 passes on average. The addresses follow from the weights alone:
 * when a table is made, build_sides chooses for every lane which copy it reads, and the lookups take about 2.3 passes.
 * One bit serves four lookups. A word holds the bits of one lane for 16 steps of 32 columns: word (id, tile row, c % words, lane),
 * bits 2 * (c / words), c = the step of 32 columns, words = cols / 512.
 */
constexpr unsigned SIDE = 4u, SIDE_STEPS = 16u, SIDE_COLS = SIDE_STEPS * 32u;
constexpr unsigned NO_PAIR = 0xffffu;

/* The pairs that use the same expert: bit i of word g is pair 32 * g + i. */
template<int G> struct PairSet {
    uint32_t w[G];
    __device__ __forceinline__ bool any() const {
        uint32_t o = 0u;
        #pragma unroll
        for (int g = 0; g < G; ++g) o |= w[g];
        return o != 0u;
    }
    __device__ __forceinline__ bool any_before(unsigned p) const {
        uint32_t o = 0u;
        #pragma unroll
        for (int g = 0; g < G; ++g) o |= unsigned(g) < (p >> 5) ? w[g] : unsigned(g) == (p >> 5) ? w[g] & ((1u << (p & 31u)) - 1u) : 0u;
        return o != 0u;
    }
    /* takes the first pair out; NO_PAIR when the set is empty */
    __device__ __forceinline__ unsigned take() {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            if (w[g]) {
                const unsigned p = unsigned(g) * 32u + unsigned(__ffs(w[g]) - 1);
                w[g] &= w[g] - 1u;
                return p;
            }
        }
        return NO_PAIR;
    }
};

/* The pairs with the same expert as pair `me`, and that expert. Called by a whole warp. */
template<int G>
static __device__ __forceinline__ PairSet<G> same_expert(const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
                                                         uint32_t n_pairs, uint32_t top_k, unsigned lane, unsigned me, int32_t &id) {
    int32_t ids[G];
    PairSet<G> s;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned p = lane + 32u * unsigned(g);
        ids[g] = p < n_pairs ? d_ids[ptrdiff_t(p / top_k) * ids_tok_s + ptrdiff_t(p % top_k) * ids_slot_s] : -1;
    }
    id = ids[0];
    #pragma unroll
    for (int g = 1; g < G; ++g) if ((me >> 5) == unsigned(g)) id = ids[g];
    id = __shfl_sync(0xffffffffu, id, me & 31u);
    #pragma unroll
    for (int g = 0; g < G; ++g) s.w[g] = __ballot_sync(0xffffffffu, ids[g] == id && lane + 32u * unsigned(g) < n_pairs);
    return s;
}

struct Pair { uint32_t a, b; };

template<int NC>
static __device__ __forceinline__ Pair load_words(const uint32_t *tile, const Row<NC> &row) {
    Pair w{tile[row.a], 0u};
    if constexpr (Row<NC>::two_loads) w.b = tile[row.b];
    return w;
}

/* The eight trellis states of this lane's row, hashed. Bits 21 to 30 are the table index, 15 and 31 the signs. `plus` is added to entry i / 4. */
template<int NC>
static __device__ __forceinline__ void hashes(Pair w, const Row<NC> &row, unsigned lane, uint32_t plus0, uint32_t plus1, uint32_t (&h)[8]) {
    const uint32_t o = __shfl_sync(0xffffffffu, w.a, (lane & 16u) | row.other);
    uint32_t hi, lo;
    row.window(w.a, w.b, o, hi, lo);
    const uint32_t s[8] = {
        Row<NC>::template state<0>(hi, lo), Row<NC>::template state<1>(hi, lo),
        Row<NC>::template state<2>(hi, lo), Row<NC>::template state<3>(hi, lo),
        Row<NC>::template state<4>(hi, lo), Row<NC>::template state<5>(hi, lo),
        Row<NC>::template state<6>(hi, lo), Row<NC>::template state<7>(hi, lo)};
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = s[i] * 0x61C88647u + (i < 4 ? plus0 : plus1);
}

/* The eight table entries (two weights each, signs applied) of this lane's row. */
template<int NC>
static __device__ __forceinline__ void decode(Pair w, const Row<NC> &row, unsigned lane, const uint32_t *lut, uint32_t (&v)[8]) {
    uint32_t h[8];
    hashes<NC>(w, row, lane, 0u, 0u, h);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = lut[(h[i] >> LUT_SHIFT) & LUT_MASK] ^ (h[i] & 0x80008000u);
}

/*
 * The same entries from two copies of the table: bit 0 of `side` chooses for entries 0 to 3, bit 1 for 4 to 7. Adding SIDE to the index
 * is part of the hash. Where the index wraps, the carry flips the sign in bit 31; copy_lut_two has flipped these four entries as well.
 */
template<int NC>
static __device__ __forceinline__ void decode_two(Pair w, const Row<NC> &row, unsigned lane, const uint32_t *lut, uint32_t side, uint32_t (&v)[8]) {
    const uint32_t s0 = side & 1u, s1 = (side >> 1) & 1u;
    uint32_t h[8];
    hashes<NC>(w, row, lane, s0 * (SIDE << LUT_SHIFT), s1 * (SIDE << LUT_SHIFT), h);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = lut[((h[i] >> LUT_SHIFT) & LUT_MASK) ^ ((i < 4 ? s0 : s1) * LUT_N)] ^ (h[i] & 0x80008000u);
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
static __device__ __forceinline__ void copy_lut_two(uint4 *dst, const uint32_t *src, unsigned threads) {
    const uint4 *s = reinterpret_cast<const uint4 *>(src);
    for (unsigned i = threadIdx.x; i < LUT_N / 4u; i += threads) {
        uint4 q = s[i];
        dst[i] = q;
        const uint32_t flip = i + SIDE / 4u >= LUT_N / 4u ? 0x80000000u : 0u;
        q.x ^= flip; q.y ^= flip; q.z ^= flip; q.w ^= flip;
        dst[LUT_N / 4u + ((i + SIDE / 4u) & (LUT_N / 4u - 1u))] = q;
    }
}
/* The choices of this lane, see SIDE. The first step's bits are the lowest; a step moves on by 2 * warps / words bits. */
static __device__ __forceinline__ uint32_t load_sides(const Bank &b, int32_t id, uint32_t tile_rows, uint32_t words, unsigned tr, unsigned warp, unsigned lane) {
    return b.sides[((size_t(id) * tile_rows + tr) * words + warp % words) * 32u + lane] >> (2u * (warp / words));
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
 * G * 32 is the largest number of pairs.
 */
template<int NC, int W, int M, int MIN_BLOCKS, int G = 2, bool FIXED = false, bool TWO = false>
__global__ void __launch_bounds__(W * 32, MIN_BLOCKS) moe_few_glu_kernel(
    Bank bg, Bank bu, const uint32_t *lut_src, uint32_t n_experts, uint32_t n_pairs, uint32_t top_k, uint32_t steps,
    bool share, const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const float *d_x, ptrdiff_t x_tok_s,
    uint32_t glu_op, float glu_alpha, float glu_limit, float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    __shared__ uint4 lut_vec[(TWO ? 2u : 1u) * LUT_N / 4u];
    __shared__ float part[W][M][2][16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x, me = blockIdx.y;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);

    if constexpr (TWO) copy_lut_two(lut_vec, lut_src, unsigned(W) * 32u);
    else copy_lut(lut_vec, lut_src, unsigned(W) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();

    constexpr bool SINGLE = FIXED && M == 1;
    if constexpr (FIXED) {
        share = M > 1;
        top_k = 8u;
        steps = 64u / W;
    }
    /* Every warp finds the pairs that use the same expert. */
    int32_t id;
    PairSet<G> mine;
    if (share) {
        mine = same_expert<G>(d_ids, ids_slot_s, ids_tok_s, n_pairs, top_k, lane, me, id);
        if (mine.any_before(me)) return;
    } else {
        id = d_ids[ptrdiff_t(me / top_k) * ids_tok_s + ptrdiff_t(me % top_k) * ids_slot_s];
        #pragma unroll
        for (int g = 0; g < G; ++g) mine.w[g] = (me >> 5) == unsigned(g) ? 1u << (me & 31u) : 0u;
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

    const float sg_row = SINGLE && valid ? bg.scales[ptrdiff_t(id) * bg.scales_stride + ptrdiff_t(row)] : 0.0f;
    const float su_row = SINGLE && valid ? bu.scales[ptrdiff_t(id) * bu.scales_stride + ptrdiff_t(row)] : 0.0f;
    uint32_t side_g = 0u, side_u = 0u;
    const uint32_t side_words = FIXED ? 64u / SIDE_STEPS : steps * unsigned(W) / SIDE_STEPS;
    if constexpr (TWO) {
        if (valid) {
            side_g = load_sides(bg, id, gridDim.x, side_words, tr, warp, lane);
            side_u = load_sides(bu, id, gridDim.x, side_words, tr, warp, lane);
        }
    }
    const unsigned side_step = TWO ? 2u * unsigned(W) / side_words : 0u;
    while (SINGLE || mine.any()) {
        unsigned p[M]; /* the next M pairs */
        #pragma unroll
        for (int j = 0; j < M; ++j) p[j] = SINGLE ? me : mine.take();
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
                if constexpr (TWO) {
                    decode_two<NC>(wg, bits, lane, lut, side_g >> (k * side_step), vg);
                    decode_two<NC>(wu, bits, lane, lut, side_u >> (k * side_step), vu);
                } else {
                    decode<NC>(wg, bits, lane, lut, vg);
                    decode<NC>(wu, bits, lane, lut, vu);
                }
                cg[0] += dot(vg, x0);
                cu[0] += dot(vu, x0);
                #pragma unroll
                for (int j = 1; j < M; ++j) {
                    if (p[j] != NO_PAIR) {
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
            unsigned q = NO_PAIR;
            #pragma unroll
            for (int i = 0; i < M; ++i) if (j == unsigned(i)) q = p[i];
            if (q != NO_PAIR) {
                float v = 0.0f;
                if (valid) {
                    float sg = 0.0f, su = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < W; ++k) { sg += part[k][j][0][r]; su += part[k][j][1][r]; }
                    const float gs = SINGLE ? sg_row : bg.scales[ptrdiff_t(id) * bg.scales_stride + ptrdiff_t(row)];
                    const float us = SINGLE ? su_row : bu.scales[ptrdiff_t(id) * bu.scales_stride + ptrdiff_t(row)];
                    v = glu(glu_op, sg * gs, su * us, glu_alpha, glu_limit);
                }
                d_y[ptrdiff_t(q / top_k) * y_tok_s + ptrdiff_t(q % top_k) * y_slot_s + ptrdiff_t(row)] = v;
            }
        }
        if constexpr (SINGLE) break;
        if (mine.any()) __syncthreads();
    }
}

/*
 * Many pairs: a block per pair would spend much of its time on its start (lookup table, ids, first words, scales), and only some blocks run at
 * a time. In the two kernels below a block goes on from one job to the next, and requests the first words of the next job during the last step of
 * the present one. A job is one pass over the weights of an expert for up to M pairs that use it. Job j goes to block j % gridDim.y.
 */
struct Shares {
    int32_t *ids;   /* expert of every pair, shared memory */
    uint32_t *lead; /* bit i of word g: pair 32 * g + i is the first of a job, shared memory */
};

template<int M> struct Job {
    int32_t id;
    unsigned p[M]; /* its pairs, NO_PAIR = none; p[0] == NO_PAIR: no job */
};

/* Fills `s`. Called by all threads of the block; ends with a barrier. */
template<int G, int M>
static __device__ __forceinline__ void plan_jobs(const Shares &s, const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
                                                 uint32_t n_pairs, uint32_t top_k, unsigned threads) {
    const unsigned tid = threadIdx.x;
    for (unsigned p = tid; p < unsigned(G) * 32u; p += threads)
        s.ids[p] = p < n_pairs ? d_ids[ptrdiff_t(p / top_k) * ids_tok_s + ptrdiff_t(p % top_k) * ids_slot_s] : -1;
    __syncthreads();
    for (unsigned p = tid; p < unsigned(G) * 32u; p += threads) {
        unsigned before = 0u; /* pairs before p with the same expert */
        if (p < n_pairs) {
            const int4 *v = reinterpret_cast<const int4 *>(s.ids);
            const int32_t id = s.ids[p];
            for (unsigned q = 0; q < p; q += 4u) {
                const int4 e = v[q >> 2];
                before += unsigned(e.x == id) + unsigned(e.y == id && q + 1u < p) + unsigned(e.z == id && q + 2u < p) + unsigned(e.w == id && q + 3u < p);
            }
        }
        const uint32_t bits = __ballot_sync(0xffffffffu, p < n_pairs && before % unsigned(M) == 0u);
        if ((tid & 31u) == 0u) s.lead[p >> 5] = bits;
    }
    __syncthreads();
}

/* Job number `n`, called by a whole warp. */
template<int G, int M>
static __device__ __forceinline__ Job<M> find_job(const Shares &s, unsigned n, unsigned lane) {
    Job<M> job;
    job.id = -1;
    #pragma unroll
    for (int j = 0; j < M; ++j) job.p[j] = NO_PAIR;
    unsigned g = 0u;
    uint32_t w = s.lead[0];
    for (;;) {
        const unsigned c = unsigned(__popc(w));
        if (n < c) break;
        n -= c;
        if (++g == unsigned(G)) return job;
        w = s.lead[g];
    }
    for (; n; --n) w &= w - 1u;
    const unsigned first = g * 32u + unsigned(__ffs(w) - 1);
    const int32_t id = s.ids[first];
    PairSet<G> same;
    #pragma unroll
    for (int i = 0; i < G; ++i) {
        const unsigned p = lane + 32u * unsigned(i);
        same.w[i] = __ballot_sync(0xffffffffu, p >= first && s.ids[p] == id);
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) job.p[j] = same.take();
    job.id = id;
    return job;
}

/* Four warps, one bit per pair. Each leader writes a job at its rank in the four ballots. */
struct Jobs128 {
    uint32_t masks[4][256];
    uint32_t lead[4];
    Job<4> list[128];

    __device__ __forceinline__ unsigned plan(const int32_t *ids, ptrdiff_t slot_s, ptrdiff_t tok_s) {
        const unsigned p = threadIdx.x, g = p >> 5, lane = p & 31u;
        const int32_t id = ids[ptrdiff_t(p / 8u) * tok_s + ptrdiff_t(p % 8u) * slot_s];
        const bool valid = uint32_t(id) < 256u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            masks[i][p] = 0u;
            masks[i][p + 128u] = 0u;
        }
        __syncthreads();
        if (valid) atomicOr(&masks[g][id], 1u << lane);
        __syncthreads();
        PairSet<4> same;
        unsigned before = 0u;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned bits = valid ? masks[i][id] : (i == g ? 1u << lane : 0u);
            const unsigned prior = i < g ? ~0u : i == g ? (1u << lane) - 1u : 0u;
            before += __popc(bits & prior);
            same.w[i] = bits & ~prior;
        }
        const bool first = before % 4u == 0u;
        const unsigned leaders = __ballot_sync(0xffffffffu, first);
        if (lane == 0u) lead[g] = leaders;
        __syncthreads();
        unsigned n = 0u, rank = __popc(leaders & ((1u << lane) - 1u));
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned count = __popc(lead[i]);
            n += count;
            if (i < g) rank += count;
        }
        if (first) {
            list[rank].id = id;
            #pragma unroll
            for (int j = 0; j < 4; ++j) list[rank].p[j] = same.take();
        }
        __syncthreads();
        return n;
    }

    __device__ __forceinline__ Job<4> get(unsigned n, unsigned count) const {
        if (n < count) return list[n];
        return {-1, {NO_PAIR, NO_PAIR, NO_PAIR, NO_PAIR}};
    }
};

/* Block (tile row, share of the jobs): gate and up as in moe_few_glu_kernel, the same additions in the same order. */
template<int NC, int W, int M, int MIN_BLOCKS, int G, bool FAST = false, bool TWO = false>
__global__ void __launch_bounds__(W * 32, MIN_BLOCKS) moe_few_glu_jobs_kernel(
    Bank bg, Bank bu, const uint32_t *lut_src, uint32_t n_experts, uint32_t n_pairs, uint32_t top_k, uint32_t steps,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const float *d_x, ptrdiff_t x_tok_s,
    uint32_t glu_op, float glu_alpha, float glu_limit, float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    __shared__ uint4 lut_vec[(TWO ? 2u : 1u) * LUT_N / 4u];
    __shared__ int4 s_ids[G * 8];
    __shared__ uint32_t s_lead[G];
    __shared__ float part[W][M][2][16];
    static_assert(W * 2 >= M, "one half warp per pair writes the result");
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u, half = lane >> 4, me = tid >> 4;
    const unsigned tr = blockIdx.x, row = tr * 16u + r;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);
    const Shares shares{reinterpret_cast<int32_t *>(s_ids), s_lead};

    if constexpr (TWO) copy_lut_two(lut_vec, lut_src, unsigned(W) * 32u);
    else copy_lut(lut_vec, lut_src, unsigned(W) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();
    __shared__ Jobs128 jobs;
    unsigned count = 0u;
    if constexpr (FAST) {
        static_assert(W == 4 && M == 4 && G == 4);
        top_k = 8u;
        count = jobs.plan(d_ids, ids_slot_s, ids_tok_s);
    } else {
        plan_jobs<G, M>(shares, d_ids, ids_slot_s, ids_tok_s, n_pairs, top_k, unsigned(W) * 32u);
    }
    auto get = [&](unsigned index) {
        if constexpr (FAST) return jobs.get(index, count);
        else return find_job<G, M>(shares, index, lane);
    };

    const Row<NC> bits(r);
    constexpr unsigned TW = Row<NC>::tile_words;
    const unsigned skip = (warp * 2u + half) * TW;
    auto words = [&](const Bank &b, int32_t id) {
        return reinterpret_cast<const uint32_t *>(b.payload + ptrdiff_t(id) * b.payload_stride + size_t(tr) * b.row_pitch) + skip;
    };

    unsigned n = blockIdx.y;
    Job<M> job = get(n);
    if (job.p[0] == NO_PAIR) return;
    bool valid = uint32_t(job.id) < n_experts;
    const uint32_t *pg = nullptr, *pu = nullptr;
    Pair ng{0u, 0u}, nu{0u, 0u};
    const uint32_t side_words = steps * unsigned(W) / SIDE_STEPS;
    const unsigned side_step = TWO ? 2u * unsigned(W) / side_words : 0u;
    uint32_t next_side_g = 0u, next_side_u = 0u;
    auto sides = [&](int32_t id) {
        if constexpr (TWO) {
            next_side_g = load_sides(bg, id, gridDim.x, side_words, tr, warp, lane);
            next_side_u = load_sides(bu, id, gridDim.x, side_words, tr, warp, lane);
        }
    };
    if (valid) {
        pg = words(bg, job.id);
        pu = words(bu, job.id);
        sides(job.id);
        ng = load_words<NC>(pg, bits);
        nu = load_words<NC>(pu, bits);
    }
    for (;;) {
        n += gridDim.y;
        const Job<M> next = get(n);
        const bool next_valid = next.p[0] != NO_PAIR && uint32_t(next.id) < n_experts;
        const float scale_g = valid ? bg.scales[ptrdiff_t(job.id) * bg.scales_stride + ptrdiff_t(row)] : 0.0f;
        const float scale_u = valid ? bu.scales[ptrdiff_t(job.id) * bu.scales_stride + ptrdiff_t(row)] : 0.0f;
        const float *x[M];
        float cg[M], cu[M];
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            cg[j] = cu[j] = 0.0f;
            x[j] = d_x + ptrdiff_t(job.p[j] / top_k) * x_tok_s + (warp * 2u + half) * 16u;
        }
        const uint32_t side_g = next_side_g, side_u = next_side_u;
        for (unsigned k = 0; k < steps; ++k) {
            const Pair wg = ng, wu = nu;
            const bool last = k + 1u == steps;
            if (last) {
                if (next_valid) {
                    pg = words(bg, next.id);
                    pu = words(bu, next.id);
                    sides(next.id);
                }
            } else {
                pg += unsigned(W) * 2u * TW;
                pu += unsigned(W) * 2u * TW;
            }
            if (last ? next_valid : valid) {
                ng = load_words<NC>(pg, bits);
                nu = load_words<NC>(pu, bits);
            }
            if (!valid) continue;
            X16 xs = load_x(x[0] + size_t(k) * (unsigned(W) * 32u));
            uint32_t vg[8], vu[8];
            if constexpr (TWO) {
                decode_two<NC>(wg, bits, lane, lut, side_g >> (k * side_step), vg);
                decode_two<NC>(wu, bits, lane, lut, side_u >> (k * side_step), vu);
            } else {
                decode<NC>(wg, bits, lane, lut, vg);
                decode<NC>(wu, bits, lane, lut, vu);
            }
            cg[0] += dot(vg, xs);
            cu[0] += dot(vu, xs);
            #pragma unroll
            for (int j = 1; j < M; ++j) {
                if (job.p[j] != NO_PAIR) {
                    xs = load_x(x[j] + size_t(k) * (unsigned(W) * 32u));
                    cg[j] += dot(vg, xs);
                    cu[j] += dot(vu, xs);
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
        if (me < unsigned(M)) {
            unsigned q = NO_PAIR;
            #pragma unroll
            for (int i = 0; i < M; ++i) if (me == unsigned(i)) q = job.p[i];
            if (q != NO_PAIR) {
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int k = 0; k < W; ++k) { sg += part[k][me][0][r]; su += part[k][me][1][r]; }
                d_y[ptrdiff_t(q / top_k) * y_tok_s + ptrdiff_t(q % top_k) * y_slot_s + ptrdiff_t(row)] =
                    valid ? glu(glu_op, sg * scale_g, su * scale_u, glu_alpha, glu_limit) : 0.0f;
            }
        }
        if (next.p[0] == NO_PAIR) return;
        job = next;
        valid = next_valid;
        __syncthreads();
    }
}

/* Block (R tile rows, share of the jobs): one matrix, a result per pair. Every warp has a tile row of its own. */
template<int NC, int R, int M, int MIN_BLOCKS, int G, bool FAST = false>
__global__ void __launch_bounds__(R * 32, MIN_BLOCKS) moe_few_mat_jobs_kernel(
    Bank bank, const uint32_t *lut_src, uint32_t n_experts, uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots, uint32_t steps,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    __shared__ uint4 lut_vec[LUT_N / 4u];
    __shared__ int4 s_ids[G * 8];
    __shared__ uint32_t s_lead[G];
    const unsigned tid = threadIdx.x, lane = tid & 31u, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x * unsigned(R) + (tid >> 5), row = tr * 16u + r;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);
    const Shares shares{reinterpret_cast<int32_t *>(s_ids), s_lead};

    copy_lut(lut_vec, lut_src, unsigned(R) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();
    __shared__ Jobs128 jobs;
    unsigned count = 0u;
    if constexpr (FAST) {
        static_assert(R == 4 && M == 4 && G == 4);
        top_k = 8u;
        count = jobs.plan(d_ids, ids_slot_s, ids_tok_s);
    } else {
        plan_jobs<G, M>(shares, d_ids, ids_slot_s, ids_tok_s, n_pairs, top_k, unsigned(R) * 32u);
    }
    auto get = [&](unsigned index) {
        if constexpr (FAST) return jobs.get(index, count);
        else return find_job<G, M>(shares, index, lane);
    };

    const Row<NC> bits(r);
    constexpr unsigned TW = Row<NC>::tile_words;
    auto words = [&](int32_t id) {
        return reinterpret_cast<const uint32_t *>(bank.payload + ptrdiff_t(id) * bank.payload_stride + size_t(tr) * bank.row_pitch) + half * TW;
    };

    unsigned n = blockIdx.y;
    Job<M> job = get(n);
    if (job.p[0] == NO_PAIR) return;
    bool valid = uint32_t(job.id) < n_experts;
    const uint32_t *pw = nullptr;
    Pair nw{0u, 0u};
    if (valid) {
        pw = words(job.id);
        nw = load_words<NC>(pw, bits);
    }
    for (;;) {
        n += gridDim.y;
        const Job<M> next = get(n);
        const bool next_valid = next.p[0] != NO_PAIR && uint32_t(next.id) < n_experts;
        const float scale = valid ? bank.scales[ptrdiff_t(job.id) * bank.scales_stride + ptrdiff_t(row)] : 0.0f;
        const float *x[M];
        float c[M];
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            c[j] = 0.0f;
            x[j] = d_x + ptrdiff_t(job.p[j] / top_k) * x_tok_s + ptrdiff_t(job.p[j] % top_k % n_x_slots) * x_slot_s + half * 16u;
        }
        for (unsigned k = 0; k < steps; ++k) {
            const Pair w = nw;
            const bool last = k + 1u == steps;
            if (last) {
                if (next_valid) pw = words(next.id);
            } else {
                pw += 2u * TW;
            }
            if (last ? next_valid : valid) nw = load_words<NC>(pw, bits);
            if (!valid) continue;
            X16 xs = load_x(x[0] + size_t(k) * 32u);
            uint32_t v[8];
            decode<NC>(w, bits, lane, lut, v);
            c[0] += dot(v, xs);
            #pragma unroll
            for (int j = 1; j < M; ++j) {
                if (job.p[j] != NO_PAIR) {
                    xs = load_x(x[j] + size_t(k) * 32u);
                    c[j] += dot(v, xs);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            c[j] += __shfl_xor_sync(0xffffffffu, c[j], 16);
            if (lane < 16u && job.p[j] != NO_PAIR)
                d_y[ptrdiff_t(job.p[j] / top_k) * y_tok_s + ptrdiff_t(job.p[j] % top_k) * y_slot_s + ptrdiff_t(row)] = valid ? c[j] * scale : 0.0f;
        }
        if (next.p[0] == NO_PAIR) return;
        job = next;
        valid = next_valid;
    }
}

/*
 * Block (tile row, token): 16 output rows of sum over the token's experts of probability * (down * x), plus residual.
 * The warps are dealt to the experts in turn, as in moe_gemv_h2_weighted_reduce_kernel; W is a multiple of top_k.
 */
template<int NC, int W, int MIN_BLOCKS, bool EARLY = false, bool SINGLE = false, bool TWO = false>
__global__ void __launch_bounds__(W * 32, MIN_BLOCKS) moe_few_reduce_kernel(
    Bank bank, const uint32_t *lut_src, uint32_t n_experts, uint32_t top_k, uint32_t n_x_slots, uint32_t steps,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *d_residual, ptrdiff_t res_row_s, float *d_y, ptrdiff_t y_row_s) {
    __shared__ uint4 lut_vec[(TWO ? 2u : 1u) * LUT_N / 4u];
    __shared__ float part[W][16];
    __shared__ float slot_scale[EARLY ? 8 : 1][16];
    __shared__ int32_t slot_id[W];
    __shared__ float slot_prob[W];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x, t = blockIdx.y, row = tr * 16u + r;
    if constexpr (EARLY) top_k = 8u;
    if constexpr (SINGLE) steps = 4u;
    const unsigned s = warp % top_k, ks = warp / top_k, n_ks = unsigned(W) / top_k;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);

    if constexpr (TWO) copy_lut_two(lut_vec, lut_src, unsigned(W) * 32u);
    else copy_lut(lut_vec, lut_src, unsigned(W) * 32u);
    wait_for_previous_kernel();
    allow_next_kernel();

    int32_t id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
    const float prob = d_probs[ptrdiff_t(t) * probs_tok_s + ptrdiff_t(s) * probs_slot_s];
    if (uint32_t(id) >= n_experts || (__float_as_uint(prob) << 1u) == 0u) id = -1;
    // Fetch all eight rows of scales while their warps work on the dot products.
    float row_scale = 0.0f;
    if constexpr (EARLY) {
        if (ks == 0u && lane < 16u && id >= 0)
            row_scale = bank.scales[ptrdiff_t(id) * bank.scales_stride + ptrdiff_t(row)];
    }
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
        uint32_t side = 0u;
        const uint32_t side_words = steps * n_ks / SIDE_STEPS;
        if constexpr (TWO) side = load_sides(bank, id, gridDim.x, side_words, tr, ks, lane);
        const unsigned side_step = TWO ? 2u * n_ks / side_words : 0u;
        for (unsigned k = 0; k < steps; ++k) {
            const Pair w = next;
            pw += n_ks * 2u * TW;
            if (k + 1u < steps) next = load_words<NC>(pw, bits);
            const X16 xs = load_x(x + size_t(k) * (n_ks * 32u));
            uint32_t v[8];
            if constexpr (TWO) decode_two<NC>(w, bits, lane, lut, side >> (k * side_step), v);
            else decode<NC>(w, bits, lane, lut, v);
            c += dot(v, xs);
        }
        c += __shfl_xor_sync(0xffffffffu, c, 16);
    }
    if constexpr (EARLY) {
        if (ks == 0u && lane < 16u) slot_scale[s][r] = row_scale;
    }
    if (lane < 16u) part[warp][r] = c;
    __syncthreads();
    if (tid < 16u) {
        double sum = 0.0;
        for (unsigned i = 0u; i < top_k; ++i) {
            if (slot_id[i] < 0) continue;
            double value = 0.0;
            for (unsigned k = i; k < unsigned(W); k += top_k) value += double(part[k][r]);
            const float scale = EARLY ? slot_scale[i][r] : bank.scales[ptrdiff_t(slot_id[i]) * bank.scales_stride + ptrdiff_t(row)];
            sum += value * (f32_to_f64_ieee(scale) * f32_to_f64_ieee(slot_prob[i]));
        }
        const double residual = d_residual ? f32_to_f64_ieee(d_residual[ptrdiff_t(t) * res_row_s + ptrdiff_t(row)]) : 0.0;
        d_y[ptrdiff_t(t) * y_row_s + ptrdiff_t(row)] = f64_to_f32_ieee(sum + residual);
    }
}

/* How many lanes read each of the 32 banks, 4 bits each. A wrong count (more than 15) can only cost time. */
struct BankCounts {
    uint64_t lo, hi;
    __device__ __forceinline__ unsigned get(unsigned bank) const { return unsigned((bank & 16u ? hi : lo) >> ((bank & 15u) * 4u)) & 15u; }
    __device__ __forceinline__ void add(unsigned bank, int64_t n) {
        const uint64_t d = uint64_t(n) << ((bank & 15u) * 4u);
        if (bank & 16u) hi += d; else lo += d;
    }
    __device__ __forceinline__ unsigned most() const {
        unsigned m = 0u;
        #pragma unroll 4
        for (unsigned k = 0u; k < 32u; ++k) { const unsigned n = get(k); m = n > m ? n : m; }
        return m;
    }
};

/*
 * Fills Bank::sides. Block (tile row, word, matrix), one warp. For each step of 32 columns and each half of its eight lookups, the 32 lanes
 * search from 32 different starts for the choice with the fewest passes. A lane moves to the other copy when that lowers the sum of 8^n over
 * the banks, n = lanes in the bank. The search is deterministic, and a poor choice costs time, never a wrong weight.
 */
template<int NC>
__global__ void __launch_bounds__(32) few_sides_kernel(Bank b, uint32_t words, uint32_t *out) {
    __shared__ uint32_t homes[2][32]; /* the banks of four lookups in the first copy, a byte each */
    const unsigned lane = threadIdx.x, r = lane & 15u, half = lane >> 4;
    const unsigned tr = blockIdx.x, word = blockIdx.y, id = blockIdx.z;
    const Row<NC> bits(r);
    constexpr unsigned TW = Row<NC>::tile_words;
    const uint32_t *p = reinterpret_cast<const uint32_t *>(b.payload + ptrdiff_t(id) * b.payload_stride + size_t(tr) * b.row_pitch);
    const uint32_t start = lane == 0u ? 0u : (lane * 0x9E3779B9u) ^ ((lane * 0x85EBCA6Bu) >> 13);
    uint32_t mine = 0u;
    for (unsigned f = 0u; f < SIDE_STEPS; ++f) {
        const unsigned c = f * words + word;
        uint32_t h[8];
        hashes<NC>(load_words<NC>(p + (c * 2u + half) * TW, bits), bits, lane, 0u, 0u, h);
        for (int g = 0; g < 2; ++g) {
            uint32_t q = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) q |= ((h[4 * g + i] >> LUT_SHIFT) & 31u) << (8 * i);
            homes[g][lane] = q;
        }
        __syncthreads();
        for (int g = 0; g < 2; ++g) {
            uint32_t side = start;
            BankCounts n[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) n[i].lo = n[i].hi = 0u;
            for (int l = 0; l < 32; ++l) {
                const uint32_t q = homes[g][l] + (((side >> l) & 1u) * SIDE) * 0x01010101u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) n[i].add((q >> (8 * i)) & 31u, 1);
            }
            for (int turn = 0; turn < 64; ++turn) {
                const int l = turn & 31;
                const uint32_t s = (side >> l) & 1u, a = homes[g][l] + (s * SIDE) * 0x01010101u, o = homes[g][l] + ((s ^ 1u) * SIDE) * 0x01010101u;
                uint32_t stay = 0u, go = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned from = n[i].get((a >> (8 * i)) & 31u) - 1u, to = n[i].get((o >> (8 * i)) & 31u);
                    stay += 1u << (3u * (from < 9u ? from : 9u));
                    go += 1u << (3u * (to < 9u ? to : 9u));
                }
                if (go < stay) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        n[i].add((a >> (8 * i)) & 31u, -1);
                        n[i].add((o >> (8 * i)) & 31u, 1);
                    }
                    side ^= 1u << l;
                }
            }
            unsigned best = (n[0].most() + n[1].most() + n[2].most() + n[3].most()) * 32u + lane;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const unsigned other = __shfl_xor_sync(0xffffffffu, best, d);
                best = other < best ? other : best;
            }
            side = __shfl_sync(0xffffffffu, side, best & 31u);
            mine |= ((side >> lane) & 1u) << (2u * f + unsigned(g));
        }
        __syncthreads();
    }
    out[((size_t(id) * gridDim.x + tr) * words + word) * 32u + lane] = mine;
}

/* ---------- Host side ---------- */

bool env_on(const char *name, bool otherwise = true) {
    const char *v = std::getenv(name);
    return v ? std::atoi(v) != 0 : otherwise;
}

/* Gate/up: most tokens per call. 8 = the general path from 9 tokens on. */
uint32_t glu_max_tokens() {
    const char *v = std::getenv("FTQ_MOE_FEW_MAX");
    const int n = v ? std::atoi(v) : int(GLU_MAX_TOKENS);
    return uint32_t(n < 1 ? 1 : n > int(GLU_MAX_TOKENS) ? int(GLU_MAX_TOKENS) : n);
}

bool sm75(const ftq_cuda_ctx *ctx) { return ctx && ctx->prop.major == 7 && ctx->prop.minor == 5; }
bool switched_on(const ftq_cuda_ctx *ctx) { return ctx && env_on("FTQ_MOE_FEW", ctx->prop.major >= 9); }

void log_launch(const char *what, unsigned tokens, unsigned nc, unsigned warps) {
    if (env_on("FTQ_MOE_FEW_LOG", false)) fprintf(stderr, "ftq_few %s tokens %u nc %u warps %u\n", what, tokens, nc, warps);
}

Bank bank_of(const ::ftq_cuda_moe_table *t) {
    return Bank{t->few_payload, t->few_payload_stride, t->few_scales, t->few_scales_stride, t->few_row_pitch, t->few_sides.p};
}

/* Among how many blocks the jobs of a tile row (or a group of them) are shared: about as many blocks as run at a time. FTQ_MOE_FEW_JOBS=0: a block
 * per pair as before, <n>: n blocks per SM, for measurements. DGX Spark: 24, there eight people write about 3% faster with more and shorter blocks. */
unsigned job_shares(unsigned sms, unsigned groups, unsigned pairs, bool sixteen, bool spark) {
    const char *v = std::getenv("FTQ_MOE_FEW_JOBS");
    if (!v && sixteen) v = std::getenv("FTQ_MOE_JOBS16");
    const unsigned per_sm = v ? unsigned(std::atoi(v)) : sixteen ? 10u : spark ? 24u : 8u;
    if (per_sm == 0u) return 0u;
    const unsigned n = (sms * per_sm + groups / 2u) / groups;
    return n < 1u ? 1u : n < pairs ? n : pairs;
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

void build_sides(const ftq_cuda_ctx *ctx, ::ftq_cuda_moe_table *t) {
    /* the shapes launch_glu and launch_reduce serve on this card */
    const bool shape = t && ((t->cols == 2048u && t->rows == 512u) || (t->cols == 512u && t->rows == 2048u));
    if (!sm75(ctx) || !shape || !table_ok(t) || !env_on("FTQ_MOE_FEW") || !env_on("FTQ_TI_TWO_TABLES")) return;
    const unsigned words = t->cols / SIDE_COLS, tile_rows = t->rows / 16u;
    /* 4 MiB for 256 experts. Tables are made on first use, after everything else is in place: leave the last 512 MiB of the card alone */
    const size_t n_sides = size_t(t->max_slots) * tile_rows * words * 32u;
    size_t mem_free = 0u, mem_total = 0u;
    if (cudaMemGetInfo(&mem_free, &mem_total) != cudaSuccess || mem_free < n_sides * sizeof(uint32_t) + (size_t(512u) << 20)) return;
    if (t->few_sides.alloc(n_sides) != FTQ_OK) {
        t->few_sides.p = nullptr;
        (void)cudaGetLastError();
        return;
    }
    Bank b = bank_of(t);
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(t->uniform_nc, 0u, [&](auto rate) {
        few_sides_kernel<decltype(rate)::nc><<<dim3(tile_rows, words, t->max_slots), 32, 0, nullptr>>>(b, words, t->few_sides.p);
    });
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) (void)t->few_sides.release();
}

bool launch_glu(const ftq_cuda_ctx *ctx, const GluCall &c, cudaStream_t stream, ftq_status *st) {
    if (launch_glu_mma(ctx, c, stream, st)) return true;
    const ::ftq_cuda_moe_table *g = c.gate, *u = c.up;
    const uint64_t pairs = uint64_t(c.n_tokens) * c.top_k;
    const bool fixed = sm75(ctx) && env_on("FTQ_TI_FIXED_GLU");
    const bool ti = sm75(ctx) && c.n_tokens >= (fixed ? 1u : 2u) && c.n_tokens <= 8u && c.top_k == 8u &&
                    u && u->cols == 2048u && u->rows == 512u && env_on("FTQ_TI_GLU");
    if (!(ti ? env_on("FTQ_MOE_FEW") : switched_on(ctx)) || c.n_tokens < 1u || c.n_tokens > glu_max_tokens() || c.top_k < 1u || pairs > 256u) return false;
    if (c.n_tokens <= 8u && pairs > 64u) return false;
    if (!table_ok(g) || !table_ok(u) || g->uniform_nc != u->uniform_nc || g->uniform_lut_h2 != u->uniform_lut_h2 ||
        g->max_slots != u->max_slots || g->rows != u->rows || g->cols != u->cols) return false;
    if (c.glu_op != FTQ_GLU_SWIGLU && c.glu_op != FTQ_GLU_SWIGLU_CLAMP) return false;
    if (u->cols < 1024u || u->cols % 512u != 0u || (reinterpret_cast<uintptr_t>(c.x) & 15u) != 0u || (c.x_tok_s & 3) != 0) return false;

    const dim3 grid(u->rows / 16u, unsigned(pairs));
    const unsigned units = grid.x * grid.y, sms = ctx->sm_count;
    const char *share_env = std::getenv("FTQ_MOE_FEW_SHARE");
    const int share_n = share_env ? std::atoi(share_env) : c.n_tokens > 4u ? 4 : ti ? 2 : 1;
    const bool share = c.n_tokens > 1u && (share_n > 1 || pairs > 64u);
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
        const unsigned shares = job_shares(sms, 32u, unsigned(pairs), ctx->prop.major == 12 && c.n_tokens == 16u && c.top_k == 8u,
                                         ctx->prop.major == 12 && ctx->prop.minor == 1);
        if (pairs > 32u && shares > 0u && shares < pairs && share_n > 1) {
            log_launch("gate/up jobs", c.n_tokens, NC, shares);
            auto jobs = [&](auto kernel) {
                *st = launch(ctx, kernel, dim3(grid.x, shares), 128u, stream, bank_of(g), bank_of(u), u->uniform_lut_h2, u->max_slots,
                             uint32_t(pairs), c.top_k, step_pairs / 4u, c.ids, c.ids_slot_s, c.ids_tok_s, c.x, c.x_tok_s,
                             c.glu_op, c.glu_alpha, c.glu_limit, c.y, c.y_slot_s, c.y_tok_s);
            };
            if (c.n_tokens == 16u && c.top_k == 8u && u->max_slots == 256u && ctx->prop.major == 12 && env_on("FTQ_MOE_MASK16"))
                jobs(moe_few_glu_jobs_kernel<NC, 4, 4, 5, 4, true>);
            else if (ti && pairs <= 64u && g->few_sides.p && u->few_sides.p) jobs(moe_few_glu_jobs_kernel<NC, 4, 4, 5, 2, false, true>);
            else if (pairs > 128u) jobs(moe_few_glu_jobs_kernel<NC, 4, 4, 5, 8>);
            else if (pairs > 64u) jobs(moe_few_glu_jobs_kernel<NC, 4, 4, 5, 4>);
            else jobs(moe_few_glu_jobs_kernel<NC, 4, 4, 5, 2>);
            return;
        }
        if (ti && g->few_sides.p && u->few_sides.p) {
            if (c.n_tokens == 1u && warps == 8u) return go(moe_few_glu_kernel<NC, 8, 1, 4, 1, true, true>, 8u);
            if (c.n_tokens == 2u && warps == 4u && m == 2 && fixed) return go(moe_few_glu_kernel<NC, 4, 2, 6, 1, true, true>, 4u);
            if (warps == 4u && m == 2 && pairs <= 64u) return go(moe_few_glu_kernel<NC, 4, 2, 6, 2, false, true>, 4u);
        }
        /* many pairs: always shared, 4 tokens per pass (8 are not faster), 4 warps as there are more than enough blocks */
        if (ti && c.n_tokens == 1u && warps == 8u) {
            go(moe_few_glu_kernel<NC, 8, 1, 4, 1, true>, 8u);
        } else if (ti && c.n_tokens == 2u && warps == 4u && m == 2 && fixed) {
            go(moe_few_glu_kernel<NC, 4, 2, 6, 1, true>, 4u);
        } else if (ctx->prop.major >= 9 && c.n_tokens == 1u && c.top_k == 8u && u->cols == 2048u &&
            warps == 16u && env_on("FTQ_MOE_FEW_SINGLE")) {
            go(moe_few_glu_kernel<NC, 16, 1, 2, 2, true>, 16u);
        } else if (pairs > 128u) go(moe_few_glu_kernel<NC, 4, 4, 5, 8>, 4u);
        else if (pairs > 64u) go(moe_few_glu_kernel<NC, 4, 4, 5, 4>, 4u);
        else if (warps >= 32u) go(moe_few_glu_kernel<NC, 32, 1, 1>, 32u);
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

bool launch_mat(const ftq_cuda_ctx *ctx, const MatCall &c, cudaStream_t stream, ftq_status *st) {
    if (launch_mat_mma(ctx, c, stream, st)) return true;
    const ::ftq_cuda_moe_table *w = c.tbl;
    const uint64_t pairs = uint64_t(c.n_tokens) * c.top_k;
    if (!switched_on(ctx) || !env_on("FTQ_MOE_FEW_MAT") || c.n_tokens < 1u || c.top_k < 1u || pairs > 256u || !table_ok(w)) return false;
    if (w->rows % 64u != 0u || w->cols < 64u || w->cols % 32u != 0u || (reinterpret_cast<uintptr_t>(c.x) & 15u) != 0u ||
        (c.x_tok_s & 3) != 0 || (c.x_slot_s & 3) != 0) return false;

    unsigned shares = job_shares(ctx->sm_count, w->rows / 64u, unsigned(pairs), ctx->prop.major == 12 && c.n_tokens == 16u && c.top_k == 8u,
                                 ctx->prop.major == 12 && ctx->prop.minor == 1);
    if (shares == 0u) shares = unsigned(pairs);
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(w->uniform_nc, 0u, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        log_launch("matrix jobs", c.n_tokens, NC, shares);
        auto go = [&](auto kernel) {
            *st = launch(ctx, kernel, dim3(w->rows / 64u, shares), 128u, stream, bank_of(w), w->uniform_lut_h2, w->max_slots,
                         uint32_t(pairs), c.top_k, c.n_x_slots, w->cols / 32u, c.ids, c.ids_slot_s, c.ids_tok_s,
                         c.x, c.x_slot_s, c.x_tok_s, c.y, c.y_slot_s, c.y_tok_s);
        };
        if (c.n_tokens == 16u && c.top_k == 8u && w->max_slots == 256u && ctx->prop.major == 12 && env_on("FTQ_MOE_MASK16"))
            go(moe_few_mat_jobs_kernel<NC, 4, 4, 5, 4, true>);
        else if (pairs > 128u) go(moe_few_mat_jobs_kernel<NC, 4, 4, 5, 8>);
        else if (pairs > 64u) go(moe_few_mat_jobs_kernel<NC, 4, 4, 5, 4>);
        else go(moe_few_mat_jobs_kernel<NC, 4, 4, 5, 2>);
    });
    return true;
}

bool launch_reduce(const ftq_cuda_ctx *ctx, const ReduceCall &c, cudaStream_t stream, ftq_status *st) {
    const ::ftq_cuda_moe_table *w = c.tbl;
    const bool ti = sm75(ctx) && w && w->cols == 512u && w->rows == 2048u && c.n_tokens <= 4u && env_on("FTQ_TI_DOWN");
    if (!(ti ? env_on("FTQ_MOE_FEW") : switched_on(ctx)) || c.n_tokens < 1u || c.n_tokens > 8u || c.top_k != 8u || !table_ok(w)) return false;
    if (w->cols < 128u || w->cols % 128u != 0u || (reinterpret_cast<uintptr_t>(c.x) & 15u) != 0u ||
        (c.x_tok_s & 3) != 0 || (c.x_slot_s & 3) != 0) return false;

    // Outside graph capture one token may use split-Z scratch, with a different sum order.
    if (ti && c.n_tokens == 1u) {
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusActive) return false;
    }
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
        if (ti && w->few_sides.p && env_on("FTQ_MOE_FEW_EARLY_SCALE")) {
            if (warps == 16u) return go(moe_few_reduce_kernel<NC, 16, 2, true, false, true>, 16u);
            if (warps == 8u) return go(moe_few_reduce_kernel<NC, 8, 4, true, false, true>, 8u);
        }
        if ((ti || ctx->prop.major >= 9) && env_on("FTQ_MOE_FEW_EARLY_SCALE")) {
            if (c.n_tokens == 1u && w->cols == 512u && warps == 32u && env_on("FTQ_MOE_FEW_SINGLE"))
                go(moe_few_reduce_kernel<NC, 32, 1, true, true>, 32u);
            else if (warps >= 32u) go(moe_few_reduce_kernel<NC, 32, 1, true>, 32u);
            else if (warps >= 16u) go(moe_few_reduce_kernel<NC, 16, 2, true>, 16u);
            else go(moe_few_reduce_kernel<NC, 8, 4, true>, 8u);
        } else if (warps >= 32u) go(moe_few_reduce_kernel<NC, 32, 1>, 32u);
        else if (warps >= 16u) go(moe_few_reduce_kernel<NC, 16, 2>, 16u);
        else go(moe_few_reduce_kernel<NC, 8, 4>, 8u);
    });
    return true;
}

} // namespace ftq_few
