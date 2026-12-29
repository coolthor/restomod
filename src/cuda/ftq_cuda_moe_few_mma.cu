// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
// Added to the Restomod fork by coolthor, 2026.

/*
 * Routed experts for 2 to 64 tokens on the matrix unit (mma m16n8k16, FP16 in, F32 sums). One pass over the
 * weights of an expert serves up to eight tokens, and the sums of eight tokens cost what those of one cost.
 *
 * What is different from ftq_cuda_moe_few.cu (sums in F32, one weight at a time) and from moe_grouped_f16_mma_kernel:
 *  - A small kernel before each step turns the inputs into FP16 (same scaling as moe_prep_unique_f16_fused_kernel) in
 *    the order the lanes want them, and makes the list of jobs once instead of in every block.
 *  - A lane holds two neighbouring rows and two neighbouring column pairs of a tile. The mma allows any order of rows
 *    and columns as long as the inputs and results follow it. The four trellis states of a lane then lie within three
 *    words, so a tile takes three shuffles.
 *  - A warp reads eight tiles with TW / 4 loads that fill every lane (128 bytes each), and requests a register's next
 *    words as soon as its present ones are used up: many bytes on their way for few registers.
 *  - Every lane reads its inputs straight from the L2, no two lanes the same, and none for absent tokens.
 *  - Blocks fetch items (job, tile rows) from a counter until none are left, one ahead; the first two are dealt out.
 */

#include "ftq_cuda_moe_few.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace ftq_cuda_internal;
using namespace ftq_few;

namespace {

constexpr unsigned MMA_THREADS = 128u, MMA_WARPS = 4u;
constexpr unsigned JOB_TOKENS = 8u, PLAN_PAIRS = 512u, PLAN_EXPERTS = 256u;
constexpr unsigned NO_TOKEN = 0xffffu;
constexpr unsigned LUT_ENTRIES = 1024u;

struct MmaBank {
    const uint8_t *payload;
    ptrdiff_t payload_stride;
    const float *scales;
    ptrdiff_t scales_stride;
    size_t row_pitch;
};
/* One pass over an expert: up to eight of its pairs (token * top_k + slot). */
struct MmaJob {
    int32_t id; /* -1: the pair has no valid expert, its result is zero */
    uint32_t unused[3];
    uint16_t p[JOB_TOKENS]; /* NO_TOKEN = none */
};
static_assert(sizeof(MmaJob) == 32u, "a job is one sector");
struct MmaPlan { uint32_t n_jobs, next; };
struct MmaWork {
    MmaPlan *plan;
    MmaJob *jobs;
    float *xs;     /* scale of every input row */
    uint16_t *x16; /* input rows, 32 columns after 32 columns; see few_mma_prep_kernel */
};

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

/* ---------- Before each step: the jobs (block 0) and the inputs (a block per row) ---------- */

/* The pairs of one expert make jobs of eight, and the jobs of an expert follow each other: the second one finds the weights in the L2. */
static __device__ __forceinline__ void plan_mma_jobs(const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, uint32_t n_pairs,
                                                     uint32_t top_k, uint32_t n_experts, uint32_t dealt, const MmaWork &out) {
    constexpr unsigned GROUPS = PLAN_PAIRS / 32u, EACH = PLAN_PAIRS / MMA_THREADS;
    __shared__ uint32_t masks[GROUPS][PLAN_EXPERTS]; /* bit i of masks[g][e]: pair 32 * g + i uses expert e */
    __shared__ uint32_t jobs[GROUPS];                /* how many jobs start at the pairs of a group */
    const unsigned tid = threadIdx.x, lane = tid & 31u, groups = (n_pairs + 31u) / 32u;
    const uint32_t below = (1u << lane) - 1u;
    for (unsigned i = tid; i < groups * PLAN_EXPERTS; i += MMA_THREADS) masks[i / PLAN_EXPERTS][i % PLAN_EXPERTS] = 0u;
    if (tid < GROUPS) jobs[tid] = 0u;
    __syncthreads();
    int32_t id[EACH];
    #pragma unroll
    for (unsigned k = 0; k < EACH; ++k) {
        const unsigned p = k * MMA_THREADS + tid;
        id[k] = p < n_pairs ? d_ids[ptrdiff_t(p / top_k) * ids_tok_s + ptrdiff_t(p % top_k) * ids_slot_s] : -1;
        if (uint32_t(id[k]) >= n_experts) id[k] = -1;
        else atomicOr(&masks[p >> 5][id[k]], 1u << lane);
    }
    __syncthreads();
    __shared__ uint16_t base[PLAN_EXPERTS]; /* the first job of an expert */
    unsigned before[EACH], all[EACH], mine[EACH], rank[EACH]; /* pairs before this one with the same expert, all of them; the first one counts the jobs */
    #pragma unroll
    for (unsigned k = 0; k < EACH; ++k) {
        const unsigned p = k * MMA_THREADS + tid, g = p >> 5;
        before[k] = all[k] = 0u;
        if (id[k] >= 0) {
            #pragma unroll 4
            for (unsigned i = 0; i < groups; ++i) {
                const uint32_t w = masks[i][id[k]];
                all[k] += __popc(w);
                before[k] += i < g ? __popc(w) : i == g ? __popc(w & below) : 0u;
            }
        }
        mine[k] = p >= n_pairs || before[k] ? 0u : id[k] < 0 ? 1u : (all[k] + JOB_TOKENS - 1u) / JOB_TOKENS;
        rank[k] = 0u;
        unsigned total = 0u;
        for (unsigned l = 0;; ++l) {
            const uint32_t b = __ballot_sync(0xffffffffu, mine[k] > l);
            if (!b) break;
            rank[k] += __popc(b & below);
            total += __popc(b);
        }
        if (lane == 0u) jobs[g] = total;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned k = 0; k < EACH; ++k) {
        const unsigned g = (k * MMA_THREADS + tid) >> 5;
        #pragma unroll 4
        for (unsigned i = 0; i < g; ++i) rank[k] += jobs[i];
        if (mine[k] && id[k] >= 0) base[id[k]] = uint16_t(rank[k]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned k = 0; k < EACH; ++k) {
        const unsigned p = k * MMA_THREADS + tid;
        if (p >= n_pairs) continue;
        /* every pair writes itself into its job; the first one of a job the expert, the last one of an expert the empty places */
        const bool ok = id[k] >= 0;
        MmaJob *job = out.jobs + (ok ? base[id[k]] + before[k] / JOB_TOKENS : rank[k]);
        const unsigned at = before[k] % JOB_TOKENS;
        job->p[at] = uint16_t(p);
        if (at == 0u) job->id = id[k];
        if (!ok || before[k] + 1u == all[k])
            for (unsigned l = at + 1u; l < JOB_TOKENS; ++l) job->p[l] = uint16_t(NO_TOKEN);
    }
    if (tid < 32u) {
        unsigned n = lane < GROUPS ? jobs[lane] : 0u;
        #pragma unroll
        for (int d = 16; d; d >>= 1) n += __shfl_xor_sync(0xffffffffu, n, d);
        if (lane == 0u) {
            out.plan->n_jobs = n;
            out.plan->next = dealt; /* the items before are dealt out by block number */
        }
    }
}

/*
 * Blocks 1 and up: input rows in FP16, times a power of two when their largest value is above 8; a warp per 512 columns. A group of 32 columns are
 * two tiles; lane t of a group of four reads 16 bytes of it: columns 4t to 4t + 3 of the first tile, then of the second.
 */
__global__ void __launch_bounds__(MMA_THREADS) few_mma_prep_kernel(
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, uint32_t n_pairs, uint32_t top_k, uint32_t n_experts, uint32_t dealt,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, uint32_t n_x_slots, uint32_t cols, MmaWork out) {
    wait_for_previous_kernel();
    allow_next_kernel();
    if (blockIdx.x == 0u) {
        plan_mma_jobs(d_ids, ids_slot_s, ids_tok_s, n_pairs, top_k, n_experts, dealt, out);
        return;
    }
    __shared__ uint32_t largest[MMA_WARPS];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, warps = cols / 512u; /* 1, 2 or 4 */
    const unsigned row = (blockIdx.x - 1u) * (MMA_WARPS / warps) + warp / warps, part = warp % warps;
    const bool some = row < n_pairs / top_k * n_x_slots;
    const float4 *x = reinterpret_cast<const float4 *>(d_x + ptrdiff_t(row / n_x_slots) * x_tok_s + ptrdiff_t(row % n_x_slots) * x_slot_s);
    float4 v[4];
    uint32_t m = 0u; /* as integers: a NaN or infinity is larger than any number */
    #pragma unroll
    for (unsigned k = 0; k < 4u; ++k) {
        v[k] = some ? x[(part * 4u + k) * 32u + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m = max(max(m, __float_as_uint(v[k].x) & 0x7fffffffu), max(__float_as_uint(v[k].y) & 0x7fffffffu,
            max(__float_as_uint(v[k].z) & 0x7fffffffu, __float_as_uint(v[k].w) & 0x7fffffffu)));
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (warps > 1u) {
        if (lane == 0u) largest[warp] = m;
        __syncthreads();
        for (unsigned w = 0; w < warps; ++w) m = max(m, largest[warp - part + w]);
    }
    if (!some) return;
    float scale = 1.0f, inv = 1.0f;
    if (m < 0x7f800000u) fp16_row_scale_from_amax(__uint_as_float(m), 8.0f, scale, inv);
    if (lane == 0u && part == 0u) out.xs[row] = scale;
    uint2 *y = reinterpret_cast<uint2 *>(out.x16 + size_t(row) * cols);
    #pragma unroll
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned i = (part * 4u + k) * 32u + lane;
        y[(i & ~7u) + (i & 3u) * 2u + ((i >> 2) & 1u)] = make_uint2(pack_pair(v[k].x * inv, v[k].y * inv), pack_pair(v[k].z * inv, v[k].w * inv));
    }
}

/* ---------- Weights ---------- */

/*
 * Where a lane finds its four trellis states in a tile of TW words. Lane 4g + t has rows 2g and 2g + 1, column pairs 2t and 2t + 1.
 * State (row r, pair i) is the 16 bits from bit NC * r + NB * (i + 1) - 16 of the ring, counted from the top of word 0.
 * The two states of a row lie within 16 + NB bits, those of the next row NC bits further: words k, k + 1 and k + 2 hold them all.
 */
template<int NC> struct Lane {
    static constexpr unsigned NB = NC / 8, TW = NC / 2, REGS = TW / 4u; /* registers for eight tiles */
    unsigned k0, k1, k2, s0, s1;
    bool far; /* the second row starts in word k + 2 */
    __device__ __forceinline__ explicit Lane(unsigned lane) {
        const unsigned g = lane >> 2, t = lane & 3u;
        const unsigned at = (2u * unsigned(NC) * g + 2u * NB * t + NB + 16u * unsigned(NC) - 16u) % (16u * unsigned(NC));
        k0 = at >> 5;
        k1 = (k0 + 1u) % TW;
        k2 = (k0 + 2u) % TW;
        s0 = at & 31u;
        s1 = (at + unsigned(NC)) & 31u;
        far = ((at + unsigned(NC)) >> 5) - k0 == 2u;
    }
};

static __device__ __forceinline__ uint32_t entry(const uint32_t *lut, uint32_t state) {
    const uint32_t h = state * 0x61C88647u;
    return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(lut) + ((h >> 19) & 0xffcu)) ^ (h & 0x80008000u);
}

/* Tile J (0 to 7) of the eight whose words the warp holds in w, as the A fragment of m16n8k16. */
template<int NC, unsigned J>
static __device__ __forceinline__ void decode_tile(const uint32_t (&w)[Lane<NC>::REGS], const Lane<NC> &at, unsigned lane, const uint32_t *lut,
                                                   uint32_t (&a)[4]) {
    using L = Lane<NC>;
    constexpr unsigned first = L::TW * J, reg = first >> 5, off = first & 31u;
    uint32_t v = w[reg];
    if constexpr (off + L::TW > 32u) v = lane < off ? w[reg + 1u] : v;
    const uint32_t w0 = __shfl_sync(0xffffffffu, v, at.k0 + off); /* the shuffle takes the low five bits */
    const uint32_t w1 = __shfl_sync(0xffffffffu, v, at.k1 + off);
    const uint32_t w2 = __shfl_sync(0xffffffffu, v, at.k2 + off);
    const uint32_t r0 = __funnelshift_l(w1, w0, at.s0), r1 = __funnelshift_l(w2, at.far ? w2 : w1, at.s1);
    a[0] = entry(lut, r0 >> 16);
    a[1] = entry(lut, r1 >> 16);
    a[2] = entry(lut, (r0 >> (16u - L::NB)) & 0xffffu);
    a[3] = entry(lut, (r1 >> (16u - L::NB)) & 0xffffu);
}

/* After tiles 2 * PAIR and 2 * PAIR + 1: request the next words of every register that is used up. */
template<int NC, unsigned PAIR>
static __device__ __forceinline__ void refill(uint32_t (&w)[Lane<NC>::REGS], const uint32_t *next, unsigned lane) {
    #pragma unroll
    for (unsigned r = 0; r < Lane<NC>::REGS; ++r)
        if ((r * 32u + 31u) / Lane<NC>::TW / 2u == PAIR) w[r] = next[r * 32u + lane];
}
template<int NC>
static __device__ __forceinline__ void fill(uint32_t (&w)[Lane<NC>::REGS], const uint32_t *next, unsigned lane) {
    #pragma unroll
    for (unsigned r = 0; r < Lane<NC>::REGS; ++r) w[r] = next[r * 32u + lane];
}

static __device__ __forceinline__ void load_lut(uint4 *dst, const uint32_t *src) {
    const uint4 *s = reinterpret_cast<const uint4 *>(src);
    for (unsigned i = threadIdx.x; i < LUT_ENTRIES / 4u; i += MMA_THREADS) dst[i] = s[i];
}

static __device__ __forceinline__ float glu(uint32_t op, float g, float u, float limit) {
    if (op == FTQ_GLU_SWIGLU_CLAMP) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

template<unsigned I> using Num = std::integral_constant<unsigned, I>;

/*
 * Gate and up. An item is (job, tile row); the four warps take the runs of 128 columns in turn, and at the end each adds up a quarter of
 * the results over the warps.
 */
template<int NC, int MIN_BLOCKS>
__global__ void __launch_bounds__(MMA_THREADS, MIN_BLOCKS) few_mma_glu_kernel(
    MmaBank bg, MmaBank bu, const uint32_t *lut_src, MmaWork in, uint32_t top_k, uint32_t cols, uint32_t tile_rows,
    uint32_t glu_op, float glu_limit, float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    using L = Lane<NC>;
    __shared__ uint4 lut_vec[LUT_ENTRIES / 4u];
    __shared__ float part[MMA_WARPS][8][32];
    __shared__ uint32_t s_item;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, gid = lane >> 2, t = lane & 3u;

    load_lut(lut_vec, lut_src);
    wait_for_previous_kernel();
    allow_next_kernel();
    const uint32_t items = in.plan->n_jobs * tile_rows;
    uint32_t item = blockIdx.x, next = item + gridDim.x; /* the first two are dealt out, the others fetched */
    if (item >= items) return;
    __syncthreads(); /* the lookup table is complete */

    const L at(lane);
    const unsigned runs = cols / 512u; /* runs of 128 columns per warp */
    constexpr unsigned RUN = 8u * L::TW;
    auto words = [&](const MmaBank &b, int32_t id, unsigned tr) {
        return reinterpret_cast<const uint32_t *>(b.payload + ptrdiff_t(id < 0 ? 0 : id) * b.payload_stride + size_t(tr) * b.row_pitch) + warp * RUN;
    };
    int32_t id = in.jobs[item / tile_rows].id;
    const uint32_t *pg = words(bg, id, item % tile_rows), *pu = words(bu, id, item % tile_rows);
    uint32_t wg[L::REGS], wu[L::REGS];
    fill<NC>(wg, pg, lane);
    fill<NC>(wu, pu, lane);

    for (;;) {
        const MmaJob *job = in.jobs + item / tile_rows;
        const bool more = next < items;
        const int32_t next_id = more ? in.jobs[next / tile_rows].id : -1;
        uint32_t after = 0u;
        if (tid == 0u && more) after = atomicAdd(&in.plan->next, 1u);
        /* the result this thread writes at the end: row 2 * gid + (warp >> 1) of token 2 * t + (warp & 1) */
        const unsigned q = job->p[2u * t + (warp & 1u)], row = (item % tile_rows) * 16u + 2u * gid + (warp >> 1);
        float fg = 0.0f, fu = 0.0f;
        if (q != NO_TOKEN && id >= 0) {
            const float xs = in.xs[q / top_k];
            fg = bg.scales[ptrdiff_t(id) * bg.scales_stride + ptrdiff_t(row)] * xs;
            fu = bu.scales[ptrdiff_t(id) * bu.scales_stride + ptrdiff_t(row)] * xs;
        }
        const unsigned mine = job->p[gid];
        const bool present = mine != NO_TOKEN;
        const uint4 *x = reinterpret_cast<const uint4 *>(in.x16 + size_t(present ? mine / top_k : 0u) * cols) + warp * 16u + t;
        uint4 xn = make_uint4(0u, 0u, 0u, 0u);
        if (present) xn = x[0];

        float c[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = 0.0f;
        for (unsigned k = 0; k < runs; ++k) {
            const bool last = k + 1u == runs;
            if (!last) {
                pg += MMA_WARPS * RUN;
                pu += MMA_WARPS * RUN;
            } else if (more) {
                pg = words(bg, next_id, next % tile_rows);
                pu = words(bu, next_id, next % tile_rows);
            }
            auto two_tiles = [&](auto pair) {
                constexpr unsigned P = decltype(pair)::value;
                const uint4 xc = xn;
                if (present && !(P == 3u && last)) xn = x[P == 3u ? MMA_WARPS * 16u : (P + 1u) * 4u];
                uint32_t a[4];
                decode_tile<NC, 2u * P>(wg, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], xc.x, xc.y);
                decode_tile<NC, 2u * P>(wu, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[4], c[5], c[6], c[7], a[0], a[1], a[2], a[3], xc.x, xc.y);
                decode_tile<NC, 2u * P + 1u>(wg, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], xc.z, xc.w);
                decode_tile<NC, 2u * P + 1u>(wu, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[4], c[5], c[6], c[7], a[0], a[1], a[2], a[3], xc.z, xc.w);
                refill<NC, P>(wg, pg, lane);
                refill<NC, P>(wu, pu, lane);
            };
            two_tiles(Num<0>{});
            two_tiles(Num<1>{});
            two_tiles(Num<2>{});
            two_tiles(Num<3>{});
            x += MMA_WARPS * 16u;
        }
        __syncthreads(); /* all have read `part` and s_item of the item before */
        #pragma unroll
        for (int i = 0; i < 8; ++i) part[warp][i][lane] = c[i];
        if (tid == 0u) s_item = after;
        __syncthreads();
        if (q != NO_TOKEN) {
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (unsigned w = 0; w < MMA_WARPS; ++w) {
                g += part[w][warp][lane];
                u += part[w][4u + warp][lane];
            }
            d_y[ptrdiff_t(q / top_k) * y_tok_s + ptrdiff_t(q % top_k) * y_slot_s + ptrdiff_t(row)] =
                id >= 0 ? glu(glu_op, g * fg, u * fu, glu_limit) : 0.0f;
        }
        if (!more) return;
        item = next;
        next = s_item;
        id = next_id;
    }
}

/* One matrix. An item is (job, four tile rows), a tile row per warp. */
template<int NC, int MIN_BLOCKS>
__global__ void __launch_bounds__(MMA_THREADS, MIN_BLOCKS) few_mma_mat_kernel(
    MmaBank bank, const uint32_t *lut_src, MmaWork in, uint32_t top_k, uint32_t n_x_slots, uint32_t cols, uint32_t row_groups,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    using L = Lane<NC>;
    __shared__ uint4 lut_vec[LUT_ENTRIES / 4u];
    __shared__ uint32_t s_item[2];
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vec);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, gid = lane >> 2, t = lane & 3u;

    load_lut(lut_vec, lut_src);
    wait_for_previous_kernel();
    allow_next_kernel();
    const uint32_t items = in.plan->n_jobs * row_groups;
    uint32_t item = blockIdx.x, next = item + gridDim.x; /* the first two are dealt out, the others fetched */
    if (item >= items) return;
    __syncthreads(); /* the lookup table is complete */

    const L at(lane);
    const unsigned runs = cols / 128u;
    constexpr unsigned RUN = 8u * L::TW;
    auto words = [&](int32_t id, uint32_t it) {
        const unsigned tr = (it % row_groups) * MMA_WARPS + warp;
        return reinterpret_cast<const uint32_t *>(bank.payload + ptrdiff_t(id < 0 ? 0 : id) * bank.payload_stride + size_t(tr) * bank.row_pitch);
    };
    int32_t id = in.jobs[item / row_groups].id;
    const uint32_t *pw = words(id, item);
    uint32_t w[L::REGS];
    fill<NC>(w, pw, lane);

    for (unsigned turn = 1u;; turn ^= 1u) {
        const MmaJob *job = in.jobs + item / row_groups;
        const bool more = next < items;
        const int32_t next_id = more ? in.jobs[next / row_groups].id : -1;
        uint32_t after = 0u;
        if (tid == 0u && more) after = atomicAdd(&in.plan->next, 1u);
        /* c[0], c[1]: row 2 * gid of tokens 2 * t and 2 * t + 1; c[2], c[3]: the next row */
        const unsigned row = ((item % row_groups) * MMA_WARPS + warp) * 16u + 2u * gid;
        const unsigned q0 = job->p[2u * t], q1 = job->p[2u * t + 1u];
        auto x_row = [&](unsigned p) { return (p / top_k) * n_x_slots + p % top_k % n_x_slots; };
        float sc0 = 0.0f, sc1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
        if (id >= 0) {
            const float *sc = bank.scales + ptrdiff_t(id) * bank.scales_stride + ptrdiff_t(row);
            sc0 = sc[0];
            sc1 = sc[1];
            if (q0 != NO_TOKEN) xs0 = in.xs[x_row(q0)];
            if (q1 != NO_TOKEN) xs1 = in.xs[x_row(q1)];
        }
        const unsigned mine = job->p[gid];
        const bool present = mine != NO_TOKEN;
        const uint4 *x = reinterpret_cast<const uint4 *>(in.x16 + size_t(present ? x_row(mine) : 0u) * cols) + t;
        uint4 xn = make_uint4(0u, 0u, 0u, 0u);
        if (present) xn = x[0];

        float c[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = 0.0f;
        for (unsigned k = 0; k < runs; ++k) {
            const bool last = k + 1u == runs;
            if (!last) pw += RUN;
            else if (more) pw = words(next_id, next);
            auto two_tiles = [&](auto pair) {
                constexpr unsigned P = decltype(pair)::value;
                const uint4 xc = xn;
                if (present && !(P == 3u && last)) xn = x[(P + 1u) * 4u];
                uint32_t a[4];
                decode_tile<NC, 2u * P>(w, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], xc.x, xc.y);
                decode_tile<NC, 2u * P + 1u>(w, at, lane, lut, a);
                mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], xc.z, xc.w);
                refill<NC, P>(w, pw, lane);
            };
            two_tiles(Num<0>{});
            two_tiles(Num<1>{});
            two_tiles(Num<2>{});
            two_tiles(Num<3>{});
            x += 16u;
        }
        if (q0 != NO_TOKEN) {
            float *y = d_y + ptrdiff_t(q0 / top_k) * y_tok_s + ptrdiff_t(q0 % top_k) * y_slot_s + ptrdiff_t(row);
            y[0] = id >= 0 ? c[0] * sc0 * xs0 : 0.0f;
            y[1] = id >= 0 ? c[2] * sc1 * xs0 : 0.0f;
        }
        if (q1 != NO_TOKEN) {
            float *y = d_y + ptrdiff_t(q1 / top_k) * y_tok_s + ptrdiff_t(q1 % top_k) * y_slot_s + ptrdiff_t(row);
            y[0] = id >= 0 ? c[1] * sc0 * xs1 : 0.0f;
            y[1] = id >= 0 ? c[3] * sc1 * xs1 : 0.0f;
        }
        if (!more) return;
        if (tid == 0u) s_item[turn] = after;
        __syncthreads();
        item = next;
        next = s_item[turn];
        id = next_id;
    }
}

/* ---------- Host side ---------- */

int env_int(const char *name, int otherwise) {
    const char *v = std::getenv(name);
    return v ? std::atoi(v) : otherwise;
}

MmaBank bank_of(const ::ftq_cuda_moe_table *t) {
    return MmaBank{t->few_payload, t->few_payload_stride, t->few_scales, t->few_scales_stride, t->few_row_pitch};
}

/* As in ftq_cuda_moe_few.cu: a dependent launch only when the machine code the driver picked contains the wait. */
template<class... P, class... A>
ftq_status launch(const ftq_cuda_ctx *ctx, void (*kernel)(P...), unsigned blocks, cudaStream_t stream, A... args) {
    bool dependent = ctx->prop.major >= 9 && env_int("FTQ_MOE_FEW_PDL", 1) != 0;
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
        cfg.gridDim = dim3(blocks);
        cfg.blockDim = dim3(MMA_THREADS);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return status(cudaLaunchKernelEx(&cfg, kernel, P(args)...));
    }
    kernel<<<dim3(blocks), MMA_THREADS, 0, stream>>>(P(args)...);
    return status(cudaGetLastError());
}

/* FTQ_MOE_FEW_MMA: 0 off, 1 gate/up and the single matrix, 2 only gate/up, 3 only the single matrix. Not set: 1 on DGX Spark, where it was measured. */
bool mma_on(const ftq_cuda_ctx *ctx, int part) {
    if (!ctx || ctx->prop.major < 8 || env_int("FTQ_MOE_FEW", 1) == 0) return false;
    const int v = env_int("FTQ_MOE_FEW_MMA", ctx->prop.major == 12 && ctx->prop.minor == 1);
    return v == 1 || v == 1 + part;
}

/* FTQ_MOE_FEW_MMA_BLOCKS (4, 6, 8): blocks per SM, for measurements; they all run at the same time. */
unsigned blocks_per_sm() {
    const int n = env_int("FTQ_MOE_FEW_MMA_BLOCKS", 6);
    return n == 4 || n == 8 ? unsigned(n) : 6u;
}

bool shape_ok(const ::ftq_cuda_moe_table *t, uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, const float *x, ptrdiff_t x_tok_s) {
    const uint64_t pairs = uint64_t(n_tokens) * top_k;
    /* FTQ_MOE_FEW_MMA_MIN: fewest pairs, for measurements. Two tokens gain a little, one does not. */
    return table_ok(t) && t->has_mma && pairs >= uint64_t(std::max(env_int("FTQ_MOE_FEW_MMA_MIN", 9), 1)) && pairs <= PLAN_PAIRS &&
           uint64_t(n_tokens) * n_x_slots <= PLAN_PAIRS &&
           t->max_slots <= PLAN_EXPERTS && (t->cols == 512u || t->cols == 1024u || t->cols == 2048u) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (x_tok_s & 3) == 0 &&
           (reinterpret_cast<uintptr_t>(t->uniform_lut_h2) & 15u) == 0u;
}

/* ok: false when there is no room for the inputs. Nothing has been launched then, and the kernels without them can take the step. */
ftq_status prepare(bool &ok, const ftq_cuda_ctx *ctx, CudaScratchArena *arena, uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_experts, uint32_t cols,
                   const int32_t *ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const float *x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
                   unsigned blocks, cudaStream_t stream, MmaWork &w) {
    const size_t pairs = size_t(n_tokens) * top_k, x_rows = size_t(n_tokens) * n_x_slots;
    const size_t jobs_at = 256u, xs_at = jobs_at + ((pairs * sizeof(MmaJob) + 255u) & ~size_t(255u));
    const size_t x_at = xs_at + ((x_rows * sizeof(float) + 255u) & ~size_t(255u));
    void *p = nullptr;
    ok = arena->alloc(x_at + x_rows * cols * sizeof(uint16_t), &p) == FTQ_OK;
    if (!ok) return FTQ_OK;
    uint8_t *b = static_cast<uint8_t *>(p);
    w = MmaWork{reinterpret_cast<MmaPlan *>(b), reinterpret_cast<MmaJob *>(b + jobs_at), reinterpret_cast<float *>(b + xs_at), reinterpret_cast<uint16_t *>(b + x_at)};
    return launch(ctx, few_mma_prep_kernel, unsigned(x_rows * cols + 2047u) / 2048u + 1u, stream, ids, ids_slot_s, ids_tok_s, uint32_t(pairs), top_k, n_experts,
                  2u * blocks, x, x_slot_s, x_tok_s, n_x_slots, cols, w);
}

} // namespace

namespace ftq_few {

bool launch_glu_mma(const ftq_cuda_ctx *ctx, const GluCall &c, cudaStream_t stream, ftq_status *st) {
    const ::ftq_cuda_moe_table *g = c.gate, *u = c.up;
    if (!mma_on(ctx, 1) || !c.arena || !u || !shape_ok(u, c.n_tokens, c.top_k, 1u, c.x, c.x_tok_s) || u->cols % 512u != 0u || !table_ok(g) ||
        g->uniform_nc != u->uniform_nc || g->uniform_lut_h2 != u->uniform_lut_h2 || g->max_slots != u->max_slots || g->rows != u->rows || g->cols != u->cols ||
        (c.glu_op != FTQ_GLU_SWIGLU && c.glu_op != FTQ_GLU_SWIGLU_CLAMP)) return false;
    const unsigned per_sm = blocks_per_sm(), blocks = unsigned(ctx->sm_count) * per_sm;
    MmaWork w{};
    bool ok = false;
    *st = prepare(ok, ctx, c.arena, c.n_tokens, c.top_k, 1u, u->max_slots, u->cols, c.ids, c.ids_slot_s, c.ids_tok_s, c.x, 0, c.x_tok_s, blocks, stream, w);
    if (!ok) return false;
    if (*st != FTQ_OK) return true;
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(u->uniform_nc, 0u, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        auto go = [&](auto kernel) {
            *st = launch(ctx, kernel, blocks, stream, bank_of(g), bank_of(u), u->uniform_lut_h2, w, c.top_k, u->cols, u->rows / 16u,
                         c.glu_op, c.glu_limit, c.y, c.y_slot_s, c.y_tok_s);
        };
        if (per_sm == 4u) go(few_mma_glu_kernel<NC, 4>);
        else if (per_sm == 8u) go(few_mma_glu_kernel<NC, 8>);
        else go(few_mma_glu_kernel<NC, 6>);
    });
    return true;
}

bool launch_mat_mma(const ftq_cuda_ctx *ctx, const MatCall &c, cudaStream_t stream, ftq_status *st) {
    const ::ftq_cuda_moe_table *t = c.tbl;
    if (!mma_on(ctx, 2) || env_int("FTQ_MOE_FEW_MAT", 1) == 0 || !c.arena || !t || !shape_ok(t, c.n_tokens, c.top_k, c.n_x_slots, c.x, c.x_tok_s) ||
        (c.x_slot_s & 3) != 0 || t->cols % 128u != 0u || t->rows % 64u != 0u) return false;
    const unsigned per_sm = blocks_per_sm(), blocks = unsigned(ctx->sm_count) * per_sm;
    MmaWork w{};
    bool ok = false;
    *st = prepare(ok, ctx, c.arena, c.n_tokens, c.top_k, c.n_x_slots, t->max_slots, t->cols, c.ids, c.ids_slot_s, c.ids_tok_s, c.x, c.x_slot_s, c.x_tok_s, blocks, stream, w);
    if (!ok) return false;
    if (*st != FTQ_OK) return true;
    dispatch_rate<RateList<RateTag<32, 0>, RateTag<40, 0>>>(t->uniform_nc, 0u, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        auto go = [&](auto kernel) {
            *st = launch(ctx, kernel, blocks, stream, bank_of(t), t->uniform_lut_h2, w, c.top_k, c.n_x_slots, t->cols, t->rows / 64u,
                         c.y, c.y_slot_s, c.y_tok_s);
        };
        if (per_sm == 4u) go(few_mma_mat_kernel<NC, 4>);
        else if (per_sm == 8u) go(few_mma_mat_kernel<NC, 8>);
        else go(few_mma_mat_kernel<NC, 6>);
    });
    return true;
}

} // namespace ftq_few
