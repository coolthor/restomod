// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_moe_prefill_fast.cuh"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace ftq_cuda_internal {
namespace {

using PfTile = MoePrefillFastTile;

/* ---------- cp.async primitives (synchronous 16-byte copies below sm_80) ---------- */

__device__ __forceinline__ bool pf_aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ void pf_copy16(void *smem_dst, const void *gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void pf_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pf_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pf_zero16(void *smem_dst) {
    *reinterpret_cast<uint4 *>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
}

/* ---------- Epilogue helpers (bit-identical to the unfused GEMM + MoE epilogue route) ---------- */

struct PfGluDev {
    uint32_t glu_op;
    float alpha, limit;
    uint32_t bias_kind, gate_bias_kind;
    const float *bias;
    const float *gate_bias;
    ptrdiff_t bias_row_s, gate_bias_row_s;
    const int32_t *d_ids;
    ptrdiff_t ids_slot_s, ids_tok_s;
    unsigned out_tr;
    bool swapped;
};

__device__ __forceinline__ float pf_apply_glu(uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            float a = (alpha != 0.0f) ? alpha : 1.702f;
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g * a))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            float act = (alpha * tanhf(g * (1.0f / alpha))) * (1.0f / (1.0f + expf(-g)));
            float lin = (limit > 0.0f) ? (limit * tanhf(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

__device__ __forceinline__ float pf_bias(uint32_t kind, const float *b, ptrdiff_t row_s, int32_t raw_id, unsigned row) {
    if (kind == FTQ_BIAS_BCAST) return b[row];
    if (kind == FTQ_BIAS_EXPERT) return b[ptrdiff_t(raw_id) * row_s + ptrdiff_t(row)];
    return 0.0f;
}

/* acc * (1/64) * ws * xs + bias with explicit non-FTZ rounding: matches "GEMM store, then epilogue add". */
__device__ __forceinline__ float pf_glu_out(const PfGluDev &glu, float acc_g, float ws_g, float acc_u, float ws_u,
                                            float xs, int32_t raw_id, unsigned row) {
    const float g = add_ieee(scale_w8a8_acc(acc_g, ws_g, xs),
                             pf_bias(glu.gate_bias_kind, glu.gate_bias, glu.gate_bias_row_s, raw_id, row));
    const float u = add_ieee(scale_w8a8_acc(acc_u, ws_u, xs),
                             pf_bias(glu.bias_kind, glu.bias, glu.bias_row_s, raw_id, row));
    return pf_apply_glu(glu.glu_op, g, u, glu.alpha, glu.limit);
}

__device__ __forceinline__ size_t pf_x_row(uint32_t pos, uint32_t p, uint32_t top_k, uint32_t n_x_slots, bool sorted) {
    if (sorted) return size_t(pos);
    const uint32_t t = p / top_k;
    const uint32_t s = p - t * top_k;
    return size_t(t) * n_x_slots + size_t(s % n_x_slots);
}

/* Per-pair metadata shared by both kernels: y destination, routing raw id (EXPERT bias). */
__device__ __forceinline__ void pf_pair_meta(uint32_t p, uint32_t top_k, const PfGluDev &glu, float *d_y,
                                             ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *&y_ptr, int32_t &raw_id) {
    const uint32_t t = p / top_k;
    const uint32_t s = p - t * top_k;
    y_ptr = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
    raw_id = glu.d_ids ? glu.d_ids[ptrdiff_t(t) * glu.ids_tok_s + ptrdiff_t(s) * glu.ids_slot_s] : 0;
}

/* ---------- Register-only W8A8 fine-bit decode ---------- */

/* Wide-signed addition of coarse int8x4 and FB=1/2 fine residuals, clamped to [-127, 127]. */
struct PfRowW8 {
    const uint32_t *words;
    unsigned nc, n_coarse, fb, tw;
    int fine_base, fine_step;
    uint32_t f_neg1_4, f_xor1_4, f_neg2_4, f_xor2_4;
    bool fine_i8_ok;
};

template<int FB>
__device__ __forceinline__ uint32_t pf_add_fine_sat127(
    uint32_t c_i8x4, FineRowWords fr, unsigned t, const PfRowW8 &rd, const uint32_t *sm_fine4 = nullptr) {
    static_assert(FB == 1 || FB == 2, "register fine-bit arithmetic covers FB 1 and 2");
    const unsigned bits = (FB == 1) ? ((fr.one >> (4u * t)) & 15u) : ((fr.two >> (8u * t)) & 0xFFu);
    if (rd.fine_i8_ok) {
        uint32_t fine;
        if constexpr (FB == 1) {
            const uint32_t m = ((bits * 0x00204081u) & 0x01010101u) * 255u;
            fine = rd.f_neg1_4 ^ (m & rd.f_xor1_4);
        } else if (sm_fine4 != nullptr) {
            fine = sm_fine4[bits];
        } else {
            const uint32_t m0 = (((bits & 0x55u) * 0x00041041u) & 0x01010101u) * 255u;
            const uint32_t m1 = ((((bits >> 1) & 0x55u) * 0x00041041u) & 0x01010101u) * 255u;
            const uint32_t f0 = rd.f_neg1_4 ^ (m0 & rd.f_xor1_4);
            const uint32_t f1 = rd.f_neg2_4 ^ (m1 & rd.f_xor2_4);
            fine = __vaddss4(f1, f0);
        }
        return __vmaxs4(__vaddss4(c_i8x4, fine), 0x81818181u);
    }
    const unsigned mask = (FB == 1) ? 1u : 3u;
    const unsigned shift = unsigned(FB);
    int a0 = max(-127, min(127, int(int8_t(c_i8x4 & 0xFFu))         + rd.fine_base + int((bits >> (0u * shift)) & mask) * rd.fine_step));
    int a1 = max(-127, min(127, int(int8_t((c_i8x4 >> 8) & 0xFFu))  + rd.fine_base + int((bits >> (1u * shift)) & mask) * rd.fine_step));
    int a2 = max(-127, min(127, int(int8_t((c_i8x4 >> 16) & 0xFFu)) + rd.fine_base + int((bits >> (2u * shift)) & mask) * rd.fine_step));
    int a3 = max(-127, min(127, int(int8_t(c_i8x4 >> 24))           + rd.fine_base + int((bits >> (3u * shift)) & mask) * rd.fine_step));
    return uint32_t(uint8_t(int8_t(a0))) |
           (uint32_t(uint8_t(int8_t(a1))) << 8) |
           (uint32_t(uint8_t(int8_t(a2))) << 16) |
           (uint32_t(uint8_t(int8_t(a3))) << 24);
}

template<int NC, int FB>
__device__ __forceinline__ PfRowW8 pf_make_row_w8(const Weights &w, unsigned tr) {
    PfRowW8 r{};
    size_t off = 0u;
    float delta = 0.0f;
    if constexpr (NC > 0 && FB >= 0) {
        r.nc = unsigned(NC);
        r.fb = unsigned(FB);
        r.tw = unsigned(NC / 2 + 8 * FB);
        off = size_t(tr) * w.tile_row_pitch_bytes;
        delta = w.fixed.fine_delta;
    } else {
        const TileRowRate rate = tile_row_rate(w, tr);
        r.nc = rate.nc;
        r.fb = (FB >= 0) ? unsigned(FB) : rate.fine_bits;
        r.tw = rate.tile_bytes / 4u;
        off = rate.byte_offset;
        delta = rate.fine_delta;
    }
    r.n_coarse = r.nc >> 1;
    const int hs = r.fb ? __float2int_rn(delta * 32.0f) : 0;
    const int lf_m1 = r.fb ? int((1u << r.fb) - 1u) : 0;
    r.fine_base = -lf_m1 * hs;
    r.fine_step = 2 * hs;
    const int abs_hs = (hs >= 0) ? hs : -hs;
    r.fine_i8_ok = (r.fb == 1u || r.fb == 2u) && (abs_hs * lf_m1 <= 127);
    if (r.fine_i8_ok) {
        auto splat4 = [](int v) -> uint32_t {
            return uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
        };
        const uint32_t p1 = splat4(hs), n1 = splat4(-hs);
        r.f_neg1_4 = n1;
        r.f_xor1_4 = p1 ^ n1;
        if (r.fb == 2u) {
            const uint32_t p2 = splat4(2 * hs), n2 = splat4(-2 * hs);
            r.f_neg2_4 = n2;
            r.f_xor2_4 = p2 ^ n2;
        }
    }
    r.words = reinterpret_cast<const uint32_t *>(w.payload + off);
    return r;
}

/* Rows gid / gid + 8, columns 4t..4t+3 of one tile -> two packed int8x4 MMA A registers. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_rows(uint32_t w_lane, const PfRowW8 &rd, FineRowWords fr0, FineRowWords fr1,
                                           const uint16_t *lut, unsigned lut_shift, unsigned lut_mask,
                                           unsigned gid, unsigned t, uint32_t &o0, uint32_t &o1,
                                           const uint32_t *sm_fine4 = nullptr) {
    unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
    extract_state_pair_warp_t<NC>(w_lane, rd.nc, rd.n_coarse, 8u * gid + 2u * t, s0_lo, s0_hi);
    extract_state_pair_warp_t<NC>(w_lane, rd.nc, rd.n_coarse, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
    if constexpr (FB >= 0 && FB <= 2) {
        auto lk = [&](unsigned s) -> uint32_t {
            const uint32_t h = s * 0x61C88647u;
            const unsigned idx = (h >> lut_shift) & lut_mask;
            const unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
            return uint32_t(lut[(idx << 2) | sg]);
        };
        const uint32_t c0 = lk(s0_lo) | (lk(s0_hi) << 16);
        const uint32_t c1 = lk(s1_lo) | (lk(s1_hi) << 16);
        if constexpr (FB == 0) {
            (void)fr0; (void)fr1; (void)sm_fine4;
            o0 = c0;
            o1 = c1;
        } else {
            o0 = pf_add_fine_sat127<FB>(c0, fr0, t, rd, sm_fine4);
            o1 = pf_add_fine_sat127<FB>(c1, fr1, t, rd, sm_fine4);
        }
    } else {
        /* FB 3..6 and dynamic FB: already register-only in the shared helper. */
        const uint16_t p0_lo = decode_mma_i8_pair_fast_u16<FB>(lut, s0_lo, fr0, rd.fb, 2u * t,      lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p0_hi = decode_mma_i8_pair_fast_u16<FB>(lut, s0_hi, fr0, rd.fb, 2u * t + 1u, lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p1_lo = decode_mma_i8_pair_fast_u16<FB>(lut, s1_lo, fr1, rd.fb, 2u * t,      lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p1_hi = decode_mma_i8_pair_fast_u16<FB>(lut, s1_hi, fr1, rd.fb, 2u * t + 1u, lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        o0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
        o1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);
    }
}

/*
 * The payload words of one k32 step (two tiles), one part of them per lane. A load only stops the warp when its value is
 * used, so the kernel asks for the words of the next 64 columns before it works on the current ones.
 */
struct PfWords {
    uint32_t v0, v1, v2;
};

/* A value, not a function: device code may not call a host constexpr function. */
template<int NC, int FB>
struct PfPairFits {
    static constexpr bool value = NC > 0 && FB >= 0 && (2 * (NC / 2 + 8 * FB)) <= 96;
};

template<int NC, int FB>
__device__ __forceinline__ PfWords pf_load_words(const uint32_t *w0, unsigned lane) {
    constexpr unsigned TW2 = (unsigned(NC >> 1) + 8u * unsigned(FB)) * 2u;
    PfWords v;
    v.v0 = (TW2 >= 32u || lane < TW2) ? w0[lane] : 0u;
    v.v1 = 0u;
    v.v2 = 0u;
    if constexpr (TW2 > 32u) v.v1 = (TW2 >= 64u || (32u + lane) < TW2) ? w0[32u + lane] : 0u;
    if constexpr (TW2 > 64u) v.v2 = ((64u + lane) < TW2) ? w0[64u + lane] : 0u;
    return v;
}

/* Coalesced 2-tile sweep (tc2, tc2 + 1) for static (NC, FB) whose tile pair fits 3 warp loads. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_pair_2x(const PfWords &words, const PfRowW8 &rd, const uint16_t *lut,
                                              unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                              unsigned t, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
                                              const uint32_t *sm_fine4 = nullptr) {
    constexpr unsigned N_C = unsigned(NC >> 1);
    constexpr unsigned TW = N_C + 8u * unsigned(FB);
    constexpr unsigned TW2 = TW * 2u;
    static_assert(TW2 <= 96u, "tile pair exceeds the 3-load register sweep");
    const uint32_t v0 = words.v0, v1 = words.v1, v2 = words.v2;
    auto fetch_span = [&](auto lo_tag, auto hi_tag, unsigned idx) -> uint32_t {
        constexpr unsigned LO = decltype(lo_tag)::value;
        constexpr unsigned HI = decltype(hi_tag)::value;
        constexpr unsigned B0 = LO >> 5;
        constexpr unsigned B1 = (HI - 1u) >> 5;
        if constexpr (B0 == B1) {
            if constexpr (B0 == 0u) return __shfl_sync(full, v0, idx & 31u);
            else if constexpr (B0 == 1u) return __shfl_sync(full, v1, idx & 31u);
            else return __shfl_sync(full, v2, idx & 31u);
        } else if constexpr (B0 == 0u && B1 == 1u) {
            const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            return (idx < 32u) ? r0 : r1;
        } else if constexpr (B0 == 1u && B1 == 2u) {
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
            return (idx < 64u) ? r1 : r2;
        } else {
            const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
            return (idx < 32u) ? r0 : ((idx < 64u) ? r1 : r2);
        }
    };
    auto tile = [&](auto f_base_tag, uint32_t w_lane, uint32_t &o0, uint32_t &o1) {
        constexpr unsigned F_BASE = decltype(f_base_tag)::value;
        constexpr unsigned F2_BASE = F_BASE + ((FB & 4) ? 32u : 0u);
        [[maybe_unused]] constexpr unsigned F1_BASE = F2_BASE + ((FB & 2) ? 16u : 0u);
        FineRowWords fr0{}, fr1{};
        if constexpr (FB != 0) {
            if constexpr ((FB & 4) != 0) {
                const unsigned hi = (t >= 2u) ? 16u : 0u;
                fr0.lh_lo = fetch_span(
                    std::integral_constant<unsigned, F_BASE>{},
                    std::integral_constant<unsigned, F_BASE + 24u>{}, F_BASE + hi + gid);
                fr1.lh_lo = fetch_span(
                    std::integral_constant<unsigned, F_BASE + 8u>{},
                    std::integral_constant<unsigned, F_BASE + 32u>{}, F_BASE + hi + 8u + gid);
            }
            if constexpr ((FB & 2) != 0) {
                fr0.two = fetch_span(
                    std::integral_constant<unsigned, F2_BASE>{},
                    std::integral_constant<unsigned, F2_BASE + 8u>{}, F2_BASE + gid);
                fr1.two = fetch_span(
                    std::integral_constant<unsigned, F2_BASE + 8u>{},
                    std::integral_constant<unsigned, F2_BASE + 16u>{}, F2_BASE + 8u + gid);
            }
            if constexpr ((FB & 1) != 0) {
                const unsigned sh = (gid & 1u) * 16u;
                fr0.one = (fetch_span(
                    std::integral_constant<unsigned, F1_BASE>{},
                    std::integral_constant<unsigned, F1_BASE + 4u>{}, F1_BASE + (gid >> 1)) >> sh) & 0xffffu;
                fr1.one = (fetch_span(
                    std::integral_constant<unsigned, F1_BASE + 4u>{},
                    std::integral_constant<unsigned, F1_BASE + 8u>{}, F1_BASE + ((gid + 8u) >> 1)) >> sh) & 0xffffu;
            }
        }
        pf_w8_rows<NC, FB>(w_lane, rd, fr0, fr1, lut, lut_shift, lut_mask, gid, t, o0, o1, sm_fine4);
    };
    tile(std::integral_constant<unsigned, N_C>{}, v0, a0, a1);
    const uint32_t w_lane1 = (TW == 32u && N_C <= 32u) ? v1 : fetch_span(
        std::integral_constant<unsigned, TW>{}, std::integral_constant<unsigned, TW + N_C>{}, min(TW + lane, TW + N_C - 1u));
    tile(std::integral_constant<unsigned, TW + N_C>{}, w_lane1, a2, a3);
}

/* Single-tile decode (odd tail tile, wide static rates, and dynamic rates). */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_tile(const uint32_t *words, const PfRowW8 &rd, const uint16_t *lut,
                                           unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                           unsigned t, uint32_t &o0, uint32_t &o1, const uint32_t *sm_fine4 = nullptr) {
    const uint32_t w_lane = load_coarse_word_warp_t<NC>(words, rd.n_coarse, lane);
    FineRowWords fr0{}, fr1{};
    if constexpr (FB != 0) {
        if (rd.fb != 0u) {
            const FineWarpWords fw = load_fine_warp_t<FB>(words + rd.n_coarse, rd.fb, lane);
            fr0 = load_fine_row_warp_t<FB, false>(fw, rd.fb, gid, t >= 2u);
            fr1 = load_fine_row_warp_t<FB, false>(fw, rd.fb, gid + 8u, t >= 2u);
        }
    }
    pf_w8_rows<NC, FB>(w_lane, rd, fr0, fr1, lut, lut_shift, lut_mask, gid, t, o0, o1, sm_fine4);
}

/* One m16n8k32 A fragment from words that are already here. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_k32_words(const PfWords &words, const PfRowW8 &rd, const uint16_t *lut,
                                                unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                                unsigned t, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
                                                const uint32_t *sm_fine4) {
    if constexpr (NC == 32 && FB == 0) {
        decode_w8_tile_pair_2x_nc32_fb0_word(words.v0, lut, lut_shift, lut_mask, gid, t, a0, a1, a2, a3);
    } else {
        pf_w8_pair_2x<NC, FB>(words, rd, lut, lut_shift, lut_mask, lane, gid, t, a0, a1, a2, a3, sm_fine4);
    }
}

/* One m16n8k32 A fragment = FTQ tiles (tc2, tc2 + 1) of a 16-row tile row. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_k32(const PfRowW8 &rd, unsigned tc2, unsigned tiles, const uint16_t *lut,
                                          unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                          unsigned t, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
                                          const uint32_t *sm_fine4 = nullptr) {
    const uint32_t *w0 = rd.words + size_t(tc2) * rd.tw;
    const bool two = (tc2 + 1u < tiles);
    if constexpr (PfPairFits<NC, FB>::value) {
        if (two) {
            pf_w8_k32_words<NC, FB>(pf_load_words<NC, FB>(w0, lane), rd, lut, lut_shift, lut_mask, lane, gid, t,
                                    a0, a1, a2, a3, sm_fine4);
            return;
        }
    }
    pf_w8_tile<NC, FB>(w0, rd, lut, lut_shift, lut_mask, lane, gid, t, a0, a1, sm_fine4);
    if (two) {
        pf_w8_tile<NC, FB>(w0 + rd.tw, rd, lut, lut_shift, lut_mask, lane, gid, t, a2, a3, sm_fine4);
    } else {
        a2 = 0u;
        a3 = 0u;
    }
}

/* ---------- Kernel: grouped W8A8 MMA (plain or packed gate/up + GLU) ---------- */

/*
 * grid = (tiles of bucket 0, ceil(tile_rows / 8)); 8 warps, one 16-row tile row per warp.
 * PackedGlu: tile_rows = out_tr = (rows / 2) / 16; each warp accumulates gate row tr_g and up row tr_u
 * against the same activation tile and applies bias + GLU in registers. With d_gate the gate is a table of its own.
 * Pre: K is a multiple of 64 and the payload words of the next 64 columns are asked for one stage ahead.
 * sm_b holds K_STEP = 64 int8 per activation row = 4 x 16-byte chunks; chunk q of row m is stored at
 * chunk q ^ ((m >> 1) & 3): two 64-byte rows share the 32 banks, so this XOR keeps both the 16-byte
 * cp.async stores and the per-lane MMA fragment reads conflict-free.
 */
template<int NC, int FB, int M_TILE, bool PackedGlu, bool Pre>
__global__ void __launch_bounds__(256, 2) moe_grouped_w8a8_mma_fast_kernel(
    const Weights *d_experts, const Weights *d_gate, const unsigned *d_expert_pr,
    const PfTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, PfGluDev glu) {
    static_assert(M_TILE == 32 || M_TILE == 64, "M_TILE must be 32 or 64");
    constexpr int N_CHUNKS = M_TILE / 8;
    alignas(16) __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    alignas(16) __shared__ uint32_t sm_fine4[(NC > 0 && FB == 2) ? 256 : 1];
    alignas(16) __shared__ uint32_t sm_b[2][M_TILE][16];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ int32_t sm_raw_ids[PackedGlu ? M_TILE : 1];

    if (blockIdx.x >= d_bucket_count[0]) return;
    const PfTile td = d_tiles[d_bucket_begin[0] + blockIdx.x];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned ny = PackedGlu ? glu.out_tr * 16u : (d_y_rot ? d_expert_pr[td.slot] : rows);
    const unsigned total_yc = PackedGlu
        ? (glu.out_tr / WARPS + ((glu.out_tr % WARPS) != 0u ? 1u : 0u))
        : (ny / 128u + ((ny % 128u) != 0u ? 1u : 0u));
    if (blockIdx.y >= total_yc) return;
    const Weights w = d_experts[td.slot];
    const bool dual = PackedGlu && d_gate != nullptr;
    Weights wg = w; /* same rate, pitch and lookup table as up: the host checks it */
    if constexpr (PackedGlu) {
        if (dual) {
            wg.payload = d_gate[td.slot].payload;
            wg.scales = d_gate[td.slot].scales;
        }
    }

    /* Stage-0 prefetch is issued before the LUT build; each loader owns one row and one 16-byte chunk. */
    const unsigned b_row = tid >> 2, b_q = tid & 3u;
    const bool b_live = (b_row < unsigned(M_TILE)) && (b_row < td.count);
    const int8_t *b_src = q_x;
    if (b_live) {
        const uint32_t pos = td.pair_begin + b_row;
        b_src = q_x + pf_x_row(pos, d_pair_ids[pos], top_k, n_x_slots, x_is_sorted) * k_pad32 + b_q * 16u;
    }
    auto load_b = [&](unsigned stage, unsigned k0) {
        if (b_row >= unsigned(M_TILE)) return;
        uint32_t *dst = &sm_b[stage][b_row][(b_q ^ ((b_row >> 1) & 3u)) * 4u];
        const int8_t *src = b_src + k0;
        const bool in_k = (k0 + b_q * 16u + 16u <= k_pad32);
        if (b_live && in_k && pf_aligned16(src)) {
            pf_copy16(dst, src);
        } else if (b_live && in_k) {
            uint32_t v[4];
            #pragma unroll
            for (unsigned q = 0u; q < 4u; ++q) {
                v[q] = uint32_t(uint8_t(src[4u * q])) | (uint32_t(uint8_t(src[4u * q + 1u])) << 8) |
                       (uint32_t(uint8_t(src[4u * q + 2u])) << 16) | (uint32_t(uint8_t(src[4u * q + 3u])) << 24);
            }
            *reinterpret_cast<uint4 *>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            pf_zero16(dst);
        }
    };
    load_b(0u, 0u);
    pf_commit();

    {
        const unsigned entries = w.lut_mask + 1u;
        for (unsigned m = tid; m < entries; m += gemv_threads) {
            const uint16_t raw = w.lut_i8[m];
            const int qa = int(raw & 0xFFu);
            const int qb = int(raw >> 8);
            lut_signed[(m << 2) | 0u] = pack_i8x2(qa, qb);
            lut_signed[(m << 2) | 1u] = pack_i8x2(-qa, qb);
            lut_signed[(m << 2) | 2u] = pack_i8x2(qa, -qb);
            lut_signed[(m << 2) | 3u] = pack_i8x2(-qa, -qb);
        }
    }
    if constexpr (NC > 0 && FB == 2) {
        const int hs = __float2int_rn(w.fixed.fine_delta * 32.0f);
        const int f0 = (-3 + 2 * int(tid & 3u)) * hs;
        const int f1 = (-3 + 2 * int((tid >> 2) & 3u)) * hs;
        const int f2 = (-3 + 2 * int((tid >> 4) & 3u)) * hs;
        const int f3 = (-3 + 2 * int((tid >> 6) & 3u)) * hs;
        sm_fine4[tid] = uint32_t(uint8_t(int8_t(f0))) |
                        (uint32_t(uint8_t(int8_t(f1))) << 8) |
                        (uint32_t(uint8_t(int8_t(f2))) << 16) |
                        (uint32_t(uint8_t(int8_t(f3))) << 24);
    }
    if (tid < td.count) {
        const uint32_t pos = td.pair_begin + tid;
        const uint32_t p = d_pair_ids[pos];
        sm_x_scales[tid] = x_scales[pf_x_row(pos, p, top_k, n_x_slots, x_is_sorted)];
        if constexpr (PackedGlu) {
            pf_pair_meta(p, top_k, glu, d_y, y_slot_stride, y_token_stride, sm_y_ptrs[tid], sm_raw_ids[tid]);
        } else if (d_y_rot) {
            sm_y_ptrs[tid] = d_y_rot + size_t(pos) * pr_max;
        } else {
            const uint32_t t_idx = p / top_k;
            const uint32_t s_idx = p - t_idx * top_k;
            sm_y_ptrs[tid] = d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(s_idx) * y_slot_stride;
        }
    }
    pf_wait_all();
    __syncthreads();

    const unsigned tiles = w.pc / 16u;
    const unsigned active_chunks = (td.count + 7u) >> 3;
    const unsigned b_sw = (gid >> 1) & 3u; /* == (m >> 1) & 3 for m = ch * 8 + gid */
    for (unsigned yc = blockIdx.y; yc < total_yc; yc += gridDim.y) {
        if (yc != blockIdx.y) {
            __syncthreads();
            load_b(0u, 0u);
            pf_commit();
            pf_wait_all();
            __syncthreads();
        }
        const unsigned tr = yc * WARPS + warp;
        const bool active_n = PackedGlu ? (tr < glu.out_tr) : (tr * 16u < ny);
        const unsigned tr_g = (PackedGlu && !dual && glu.swapped) ? (tr + glu.out_tr) : tr;
        const unsigned tr_u = (PackedGlu && !dual && !glu.swapped) ? (tr + glu.out_tr) : tr;
        PfRowW8 rg{}, ru{};
        if (active_n) {
            rg = pf_make_row_w8<NC, FB>(wg, tr_g);
            if constexpr (PackedGlu) ru = pf_make_row_w8<NC, FB>(w, tr_u);
        }

        int32_t cg[N_CHUNKS][4];
        int32_t cu[PackedGlu ? N_CHUNKS : 1][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            cg[ch][0] = 0; cg[ch][1] = 0; cg[ch][2] = 0; cg[ch][3] = 0;
            if constexpr (PackedGlu) { cu[ch][0] = 0; cu[ch][1] = 0; cu[ch][2] = 0; cu[ch][3] = 0; }
        }
        if constexpr (!PackedGlu) { cu[0][0] = 0; cu[0][1] = 0; cu[0][2] = 0; cu[0][3] = 0; }

        PfWords g_now[2] = {}, g_next[2] = {}, u_now[2] = {}, u_next[2] = {};
        auto ask = [&](PfWords *g_to, PfWords *u_to, unsigned tc) {
            if constexpr (Pre) {
                if (!active_n) return;
                #pragma unroll
                for (unsigned s = 0u; s < 2u; ++s) {
                    g_to[s] = pf_load_words<NC, FB>(rg.words + size_t(tc + 2u * s) * rg.tw, lane);
                    if constexpr (PackedGlu) u_to[s] = pf_load_words<NC, FB>(ru.words + size_t(tc + 2u * s) * ru.tw, lane);
                }
            } else {
                (void)g_to; (void)u_to; (void)tc;
            }
        };
        ask(g_now, u_now, 0u);

        unsigned cur = 0u;
        for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
            const bool has_next = (k0 + 64u < w.pc);
            if (has_next) {
                load_b(cur ^ 1u, k0 + 64u);
                pf_commit();
                ask(g_next, u_next, (k0 + 64u) >> 4);
            }
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                const unsigned tc_end = min(tiles, tc_beg + 4u);
                const uint32_t *f4_ptr = (NC > 0 && FB == 2) ? sm_fine4 : nullptr;
                for (unsigned tc2 = tc_beg; tc2 < tc_end; tc2 += 2u) {
                    uint32_t g0, g1, g2, g3;
                    uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                    if constexpr (Pre) {
                        const bool second = tc2 != tc_beg;
                        pf_w8_k32_words<NC, FB>(second ? g_now[1] : g_now[0], rg, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, g0, g1, g2, g3, f4_ptr);
                        if constexpr (PackedGlu) {
                            pf_w8_k32_words<NC, FB>(second ? u_now[1] : u_now[0], ru, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, u0, u1, u2, u3, f4_ptr);
                        }
                    } else {
                        pf_w8_k32<NC, FB>(rg, tc2, tiles, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, g0, g1, g2, g3, f4_ptr);
                        if constexpr (PackedGlu) {
                            pf_w8_k32<NC, FB>(ru, tc2, tiles, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, u0, u1, u2, u3, f4_ptr);
                        }
                    }
                    const unsigned ck = tc2 - tc_beg; /* 0 or 2: chunk holding k 0..15 of this k32 step */
                    const unsigned c0 = ((ck ^ b_sw) << 2) + t;
                    const unsigned c1 = (((ck + 1u) ^ b_sw) << 2) + t;
                    #pragma unroll
                    for (int ch = 0; ch < N_CHUNKS; ++ch) {
                        if (unsigned(ch) >= active_chunks) break;
                        const unsigned m = unsigned(ch) * 8u + gid;
                        const uint32_t b0 = sm_b[cur][m][c0];
                        const uint32_t b1 = sm_b[cur][m][c1];
                        mma_m16n8k32_s8_s32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3], g0, g1, g2, g3, b0, b1);
                        if constexpr (PackedGlu) {
                            mma_m16n8k32_s8_s32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
            }
            if (has_next) {
                pf_wait_all();
                __syncthreads();
                cur ^= 1u;
                if constexpr (Pre) {
                    #pragma unroll
                    for (unsigned s = 0u; s < 2u; ++s) {
                        g_now[s] = g_next[s];
                        u_now[s] = u_next[s];
                    }
                }
            }
        }
        if (active_n) {
            const unsigned row0 = tr * 16u + gid;
            const unsigned row1 = row0 + 8u;
            if constexpr (!PackedGlu) {
                const float ws0 = (row0 < ny) ? w.scales[row0] : 0.0f;
                const float ws1 = (row1 < ny) ? w.scales[row1] : 0.0f;
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    if (unsigned(ch) >= active_chunks) break;
                    const unsigned m_even = unsigned(ch) * 8u + 2u * t;
                    const unsigned m_odd = m_even + 1u;
                    if (m_even < td.count) {
                        const float xs = sm_x_scales[m_even];
                        float *yp = sm_y_ptrs[m_even];
                        if (row0 < ny) yp[row0] = scale_w8a8_acc(float(cg[ch][0]), ws0, xs);
                        if (row1 < ny) yp[row1] = scale_w8a8_acc(float(cg[ch][2]), ws1, xs);
                    }
                    if (m_odd < td.count) {
                        const float xs = sm_x_scales[m_odd];
                        float *yp = sm_y_ptrs[m_odd];
                        if (row0 < ny) yp[row0] = scale_w8a8_acc(float(cg[ch][1]), ws0, xs);
                        if (row1 < ny) yp[row1] = scale_w8a8_acc(float(cg[ch][3]), ws1, xs);
                    }
                }
            } else {
                /* out_rows % 16 == 0, so every row of an active tile row is in range. */
                const float wg0 = wg.scales[tr_g * 16u + gid];
                const float wg1 = wg.scales[tr_g * 16u + gid + 8u];
                const float wu0 = w.scales[tr_u * 16u + gid];
                const float wu1 = w.scales[tr_u * 16u + gid + 8u];
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    if (unsigned(ch) >= active_chunks) break;
                    const unsigned m_even = unsigned(ch) * 8u + 2u * t;
                    const unsigned m_odd = m_even + 1u;
                    if (m_even < td.count) {
                        const float xs = sm_x_scales[m_even];
                        float *yp = sm_y_ptrs[m_even];
                        const int32_t rid = sm_raw_ids[m_even];
                        yp[row0] = pf_glu_out(glu, float(cg[ch][0]), wg0, float(cu[ch][0]), wu0, xs, rid, row0);
                        yp[row1] = pf_glu_out(glu, float(cg[ch][2]), wg1, float(cu[ch][2]), wu1, xs, rid, row1);
                    }
                    if (m_odd < td.count) {
                        const float xs = sm_x_scales[m_odd];
                        float *yp = sm_y_ptrs[m_odd];
                        const int32_t rid = sm_raw_ids[m_odd];
                        yp[row0] = pf_glu_out(glu, float(cg[ch][1]), wg0, float(cu[ch][1]), wu0, xs, rid, row0);
                        yp[row1] = pf_glu_out(glu, float(cg[ch][3]), wg1, float(cu[ch][3]), wu1, xs, rid, row1);
                    }
                }
            }
        }
    }
}

/* ---------- Short decode for FB = 0 and NC a multiple of 8 ---------- */

/*
 * A 16 x 16 tile is a stream of NC / 2 words, NC / 8 bits per state, a state is the last 16 bits up to its end. A thread always needs the states
 * j = 8 gid + 2 t and j + 1 of row gid, and the same ones 64 states (NC / 4 words) later for row gid + 8, so the words and the shift are the same
 * for every tile. Both states of a row lie in one 32-bit window. The table is stored by the upper bits of the hash (sign of the second value on
 * top), then the sign of the first value, so an address takes two shifts and two logic operations. Needs lut_shift = 31 - log2(entries).
 */
template<int NC, int FB> struct PfShortFits {
    static constexpr bool value = FB == 0 && NC % 8 == 0 && NC >= 32 && NC <= 64;
};
struct PfPick {
    unsigned hi, lo, r, load;
};
template<int NC>
__device__ __forceinline__ PfPick pf_pick(unsigned lane, unsigned gid, unsigned t) {
    static_assert(PfShortFits<NC, 0>::value, "one warp load per tile, whole bits per state");
    constexpr unsigned D = unsigned(NC) / 8u, NW = unsigned(NC) / 2u;
    const unsigned end = (8u * gid + 2u * t + 2u) * D, w = (end - 1u) >> 5;
    return {w, w ? w - 1u : NW - 1u, (32u - end) & 31u, min(lane, NW - 1u)};
}
__device__ __forceinline__ void pf_short_table(uint16_t *tab, const Weights &w, unsigned tid) {
    const unsigned entries = w.lut_mask + 1u;
    for (unsigned m = tid; m < entries; m += gemv_threads) {
        const uint16_t raw = w.lut_i8[m];
        const int qa = int(raw & 0xFFu), qb = int(raw >> 8);
        tab[m * 2u] = pack_i8x2(qa, qb);
        tab[m * 2u + 1u] = pack_i8x2(-qa, qb);
        tab[(m + entries) * 2u] = pack_i8x2(qa, -qb);
        tab[(m + entries) * 2u + 1u] = pack_i8x2(-qa, -qb);
    }
}
/* Rows gid and gid + 8, columns 4 t .. 4 t + 3 of one tile. shift_m2 = lut_shift - 2 */
template<int NC>
__device__ __forceinline__ void pf_short_tile(uint32_t word, const PfPick &p, const uint16_t *tab, unsigned shift_m2, uint32_t &o0, uint32_t &o1) {
    constexpr unsigned D = unsigned(NC) / 8u, ROW8 = unsigned(NC) / 4u;
    auto lk = [&](uint32_t st) -> uint32_t {
        const uint32_t h = st * 0x61C88647u;
        return *reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(tab) + (((h >> shift_m2) & ~3u) | ((h >> 14) & 2u)));
    };
    auto row = [&](unsigned hi, unsigned lo) -> uint32_t {
        const uint32_t a = __shfl_sync(full, word, hi), b = __shfl_sync(full, word, lo);
        const uint32_t x = __funnelshift_r(a, b, p.r);
        return lk((x >> D) & 0xffffu) + (lk(x & 0xffffu) << 16);
    };
    o0 = row(p.hi, p.lo);
    o1 = row(p.hi + ROW8, p.hi + ROW8 - 1u);
}
/* The words of four tiles in a row (64 columns) */
template<int NC>
__device__ __forceinline__ void pf_short_load(uint32_t to[4], const uint32_t *words, unsigned tc, const PfPick &p) {
    const uint32_t *w = words + size_t(tc) * (NC / 2) + p.load;
    #pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) to[i] = w[i * (NC / 2)];
}

/* ---------- Decode between the matrix instructions (FB = 0, NC = 32 or 40, tables of 1024 entries) ---------- */

/*
 * The sum over the columns does not depend on their order, so a thread takes 8 columns in a row of a pair of tiles: its 4 states of a row lie in
 * one 32-bit window. Lanes 0..15 load the words of the first tile, 16..31 those of the second one.
 * Address of a table entry: keep the index bits and bit 15 of the hash, times 1 + 2^(shift - 16) puts bit 15 right below the index (and permutes
 * the index, the table is stored in that order), one shift takes it down. With a constant shift "start of the table plus address" is one
 * instruction, so the size of the table is fixed here and checked on the host.
 * The card runs integer and matrix instructions side by side: the kernels decode the next 32 columns between the matrix instructions of these.
 * Off: FTQ_MOE_READ_MIXED=0
 */
template<int NC, int FB> struct PfMixedFits {
    static constexpr bool value = FB == 0 && (NC == 32 || NC == 40);
};
constexpr unsigned PF_MIXED_LUT_BITS = 10u, PF_MIXED_SHIFT = 31u - PF_MIXED_LUT_BITS;
struct PfPick4 {
    unsigned hi, lo, r, la, lb;
};
template<int NC>
__device__ __forceinline__ PfPick4 pf_pick4(unsigned lane, unsigned gid, unsigned t) {
    static_assert(PfMixedFits<NC, 0>::value, "4 states in 32 bits");
    constexpr unsigned D = unsigned(NC) / 8u, NW = 4u * D;
    const unsigned end = (8u * gid + 4u * (t & 1u) + 4u) * D, w = (end - 1u) >> 5, half = (t >> 1) * 16u, l = min(lane & 15u, 2u * D), tile = (lane >> 4) * NW;
    return {half + w + 1u, half + w, (32u - end) & 31u, tile + (l ? l - 1u : NW - 1u), tile + 2u * D - 1u + l};
}
__device__ __forceinline__ void pf_mixed_table(uint16_t *tab, const Weights &w, unsigned tid) {
    constexpr unsigned N = 1u << PF_MIXED_LUT_BITS, F = 1u + (1u << (PF_MIXED_SHIFT - 16u)), MASK = 2u * N - 1u;
    for (unsigned m = tid; m < N; m += gemv_threads) {
        const uint16_t raw = w.lut_i8[m];
        const int qa = int(raw & 0xFFu), qb = int(raw >> 8);
        const unsigned p = ((m * F) & MASK) * 2u, n = (((m + N) * F) & MASK) * 2u;
        tab[p] = pack_i8x2(qa, qb);
        tab[p + 1u] = pack_i8x2(-qa, qb);
        tab[n] = pack_i8x2(qa, -qb);
        tab[n + 1u] = pack_i8x2(-qa, -qb);
    }
}
/* The window of a word register, and table entry k of its 4 (tab: address in shared memory) */
__device__ __forceinline__ uint32_t pf_window(uint32_t word, const PfPick4 &p) {
    const uint32_t a = __shfl_sync(full, word, p.hi), b = __shfl_sync(full, word, p.lo);
    return __funnelshift_r(a, b, p.r);
}
template<int NC>
__device__ __forceinline__ uint32_t pf_entry(uint32_t window, unsigned k, uint32_t tab) {
    const uint32_t st = (window >> ((3u - k) * (unsigned(NC) / 8u))) & 0xffffu;
    const uint32_t h = ((st * 0x61C88647u) & (~((1u << PF_MIXED_SHIFT) - 1u) | 0x8000u)) * (1u + (1u << (PF_MIXED_SHIFT - 16u)));
    uint32_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(tab + (h >> (PF_MIXED_SHIFT - 2u)))); /* volatile: stays behind the barrier after the table */
    return v;
}
/* The 4 registers of the A operand from the entries of two windows (32 columns) */
__device__ __forceinline__ void pf_pack4(uint32_t a[4], const uint32_t e[8]) {
    a[0] = e[0] + (e[1] << 16);
    a[2] = e[2] + (e[3] << 16);
    a[1] = e[4] + (e[5] << 16);
    a[3] = e[6] + (e[7] << 16);
}
template<int NC>
__device__ __forceinline__ void pf_first4(uint32_t a[4], uint32_t w0, uint32_t w1, const PfPick4 &p, uint32_t tab) {
    const uint32_t x[2] = {pf_window(w0, p), pf_window(w1, p)};
    uint32_t e[8];
    #pragma unroll
    for (unsigned k = 0u; k < 8u; ++k) e[k] = pf_entry<NC>(x[k / 4u], k & 3u, tab);
    pf_pack4(a, e);
}
template<int NC>
__device__ __forceinline__ void pf_load4(uint32_t to[4], const uint32_t *words, unsigned tc, const PfPick4 &p) {
    const uint32_t *w = words + size_t(tc) * (NC / 2);
    to[0] = w[p.la];
    to[1] = w[p.lb];
    to[2] = w[NC + p.la];
    to[3] = w[NC + p.lb];
}
/* f(number of chunks of 8 input rows as a constant) */
template<class F>
__device__ __forceinline__ void pf_with_chunks(unsigned n, F &&f) {
    switch (n) {
        case 1u: f(std::integral_constant<unsigned, 1u>{}); break;
        case 2u: f(std::integral_constant<unsigned, 2u>{}); break;
        case 3u: f(std::integral_constant<unsigned, 3u>{}); break;
        case 4u: f(std::integral_constant<unsigned, 4u>{}); break;
        case 5u: f(std::integral_constant<unsigned, 5u>{}); break;
        case 6u: f(std::integral_constant<unsigned, 6u>{}); break;
        case 7u: f(std::integral_constant<unsigned, 7u>{}); break;
        default: f(std::integral_constant<unsigned, 8u>{}); break;
    }
}

/* ---------- Kernel: gate and up of a tile, the input in stages of 256 columns ---------- */

/*
 * Same integer sums and the same output as moe_grouped_w8a8_mma_fast_kernel with PackedGlu, and the same grid. The warps meet every 256 columns
 * instead of every 64, the words of the weights are read one step of 64 columns ahead (Mixed: two), and the decode is the short one or the mixed one.
 * Off: FTQ_MOE_READ_WIDE=0
 */
constexpr unsigned PF_WIDE_STAGE = 256u;
template<int NC, int M_TILE, bool Mixed>
__global__ void __launch_bounds__(256, 2) moe_glu_wide_kernel(
    const Weights *d_experts, const Weights *d_gate, const PfTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted, const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, PfGluDev glu) {
    static_assert(M_TILE == 64 || (M_TILE == 32 && !Mixed), "M_TILE must be 32 or 64, and 64 for the mixed decode");
    constexpr unsigned N_CHUNKS = unsigned(M_TILE) / 8u, Q = PF_WIDE_STAGE / 16u, UNITS = PF_WIDE_STAGE / 64u, SW = PF_WIDE_STAGE / 4u;
    constexpr unsigned AHEAD = Mixed ? 2u : 1u;
    alignas(16) __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    alignas(16) __shared__ uint32_t sm_b[2][M_TILE][SW]; /* 16 columns q of row m are at q ^ (m & 7): the 8 rows of a fragment lie in different banks */
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ int32_t sm_raw_ids[M_TILE];

    if (blockIdx.x >= d_bucket_count[0]) return;
    const PfTile td = d_tiles[d_bucket_begin[0] + blockIdx.x];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned total_yc = (glu.out_tr + WARPS - 1u) / WARPS;
    if (blockIdx.y >= total_yc) return;
    const Weights wu = d_experts[td.slot], wg = d_gate ? d_gate[td.slot] : wu;
    const unsigned n_stage = wu.pc / PF_WIDE_STAGE, n_unit = wu.pc / 64u;
    auto load_b = [&](unsigned buf, unsigned stage) {
        #pragma unroll 1
        for (unsigned i = tid; i < td.count * Q; i += gemv_threads) {
            const unsigned row = i / Q, q = i % Q;
            const uint32_t pos = td.pair_begin + row;
            const size_t x = x_is_sorted ? size_t(pos) : pf_x_row(pos, d_pair_ids[pos], top_k, n_x_slots, false);
            pf_copy16(&sm_b[buf][row][(q ^ (row & 7u)) * 4u], q_x + x * k_pad32 + stage * PF_WIDE_STAGE + q * 16u);
        }
        pf_commit();
    };
    load_b(0u, 0u);
    if constexpr (Mixed) pf_mixed_table(lut_signed, wu, tid);
    else pf_short_table(lut_signed, wu, tid);
    const auto pick = [&] { if constexpr (Mixed) return pf_pick4<NC>(lane, gid, t); else return pf_pick<NC>(lane, gid, t); }();
    const unsigned shift_m2 = wu.lut_shift - 2u;
    const uint32_t tab = uint32_t(__cvta_generic_to_shared(lut_signed));
    if (tid < td.count) {
        const uint32_t pos = td.pair_begin + tid;
        const uint32_t p = d_pair_ids[pos];
        sm_x_scales[tid] = x_scales[pf_x_row(pos, p, top_k, n_x_slots, x_is_sorted)];
        pf_pair_meta(p, top_k, glu, d_y, y_slot_stride, y_token_stride, sm_y_ptrs[tid], sm_raw_ids[tid]);
    }
    const unsigned active_chunks = (td.count + 7u) >> 3;
    unsigned cur = 0u;
    #pragma unroll 1
    for (unsigned yc = blockIdx.y; yc < total_yc; yc += gridDim.y) {
        if (yc != blockIdx.y) { __syncthreads(); load_b(cur, 0u); }
        const unsigned tr = yc * WARPS + warp;
        const bool on = tr < glu.out_tr;
        const unsigned tr_g = (on ? tr : 0u) + ((!d_gate && glu.swapped) ? glu.out_tr : 0u);
        const unsigned tr_u = (on ? tr : 0u) + ((!d_gate && !glu.swapped) ? glu.out_tr : 0u);
        const uint32_t *g_words = pf_make_row_w8<NC, 0>(wg, tr_g).words, *u_words = pf_make_row_w8<NC, 0>(wu, tr_u).words;
        uint32_t g[AHEAD + 1u][4], u[AHEAD + 1u][4]; /* words of the weights: 64 columns each, from the current ones on */
        auto ask = [&](unsigned to, unsigned unit) {
            if (unit >= n_unit) return;
            if constexpr (Mixed) {
                pf_load4<NC>(g[to], g_words, unit * 4u, pick);
                pf_load4<NC>(u[to], u_words, unit * 4u, pick);
            } else {
                pf_short_load<NC>(g[to], g_words, unit * 4u, pick);
                pf_short_load<NC>(u[to], u_words, unit * 4u, pick);
            }
        };
        auto step = [&] {
            #pragma unroll
            for (unsigned q = 0u; q < AHEAD; ++q) {
                #pragma unroll
                for (unsigned i = 0u; i < 4u; ++i) { g[q][i] = g[q + 1u][i]; u[q][i] = u[q + 1u][i]; }
            }
        };
        #pragma unroll
        for (unsigned q = 0u; q < AHEAD; ++q) ask(q, q);
        int32_t cg[N_CHUNKS][4] = {}, cu[N_CHUNKS][4] = {};
        pf_wait_all();
        __syncthreads();
        uint32_t ag[4], au[4]; /* Mixed: the decoded weights of the next 32 columns */
        if constexpr (Mixed) {
            pf_first4<NC>(ag, g[0][0], g[0][1], pick, tab);
            pf_first4<NC>(au, u[0][0], u[0][1], pick, tab);
        }
        #pragma unroll 1
        for (unsigned stage = 0u; stage < n_stage; ++stage) {
            const bool more = stage + 1u < n_stage;
            if (more) load_b(cur ^ 1u, stage + 1u);
            if (on) {
                const uint32_t *b = &sm_b[0][0][0] + cur * unsigned(M_TILE) * SW + gid * SW;
                if constexpr (Mixed) {
                    pf_with_chunks(active_chunks, [&](auto chunks) {
                        constexpr unsigned AC = decltype(chunks)::value;
                        #pragma unroll 1
                        for (unsigned unit = 0u; unit < UNITS; ++unit) {
                            ask(AHEAD, stage * UNITS + unit + AHEAD);
                            #pragma unroll
                            for (unsigned h = 0u; h < 2u; ++h) {
                                const uint32_t *gw = h ? &g[1][0] : &g[0][2], *uw = h ? &u[1][0] : &u[0][2];
                                const uint32_t x[4] = {pf_window(gw[0], pick), pf_window(gw[1], pick), pf_window(uw[0], pick), pf_window(uw[1], pick)};
                                const unsigned c0 = (((unit * 4u + 2u * h) ^ gid ^ (t >> 1)) << 2) + (t & 1u) * 2u;
                                uint32_t e[16];
                                #pragma unroll
                                for (unsigned ch = 0u; ch < 8u; ++ch) {
                                    uint2 v{};
                                    if (ch < AC) {
                                        v = *reinterpret_cast<const uint2 *>(b + c0 + ch * 8u * SW);
                                        mma_m16n8k32_s8_s32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3], ag[0], ag[1], ag[2], ag[3], v.x, v.y);
                                    }
                                    e[2u * ch] = pf_entry<NC>(x[ch / 2u], (2u * ch) & 3u, tab);
                                    if (ch < AC) mma_m16n8k32_s8_s32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3], au[0], au[1], au[2], au[3], v.x, v.y);
                                    e[2u * ch + 1u] = pf_entry<NC>(x[ch / 2u], (2u * ch + 1u) & 3u, tab);
                                }
                                pf_pack4(ag, e);
                                pf_pack4(au, e + 8);
                            }
                            step();
                        }
                    });
                } else {
                    auto units = [&](auto full_tile) {
                        constexpr bool Full = decltype(full_tile)::value;
                        #pragma unroll 1
                        for (unsigned unit = 0u; unit < UNITS; ++unit) {
                            ask(AHEAD, stage * UNITS + unit + AHEAD);
                            #pragma unroll
                            for (unsigned h = 0u; h < 2u; ++h) {
                                uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
                                pf_short_tile<NC>(g[0][2u * h], pick, lut_signed, shift_m2, g0, g1);
                                pf_short_tile<NC>(g[0][2u * h + 1u], pick, lut_signed, shift_m2, g2, g3);
                                pf_short_tile<NC>(u[0][2u * h], pick, lut_signed, shift_m2, u0, u1);
                                pf_short_tile<NC>(u[0][2u * h + 1u], pick, lut_signed, shift_m2, u2, u3);
                                const unsigned c0 = (((unit * 4u + 2u * h) ^ gid) << 2) + t, c1 = (((unit * 4u + 2u * h + 1u) ^ gid) << 2) + t;
                                #pragma unroll
                                for (unsigned ch = 0u; ch < N_CHUNKS; ++ch) {
                                    if (!Full && ch >= active_chunks) break;
                                    const uint32_t b0 = b[c0 + ch * 8u * SW], b1 = b[c1 + ch * 8u * SW];
                                    mma_m16n8k32_s8_s32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3], g0, g1, g2, g3, b0, b1);
                                    mma_m16n8k32_s8_s32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3], u0, u1, u2, u3, b0, b1);
                                }
                            }
                            step();
                        }
                    };
                    if (active_chunks == N_CHUNKS) units(std::true_type{});
                    else units(std::false_type{});
                }
            }
            if (more) { pf_wait_all(); __syncthreads(); cur ^= 1u; }
        }
        if (on) {
            const unsigned row0 = tr * 16u + gid, row1 = row0 + 8u;
            const float wg0 = wg.scales[tr_g * 16u + gid], wg1 = wg.scales[tr_g * 16u + gid + 8u];
            const float wu0 = wu.scales[tr_u * 16u + gid], wu1 = wu.scales[tr_u * 16u + gid + 8u];
            #pragma unroll
            for (unsigned ch = 0u; ch < N_CHUNKS; ++ch) {
                if (ch >= active_chunks) break;
                #pragma unroll
                for (unsigned odd = 0u; odd < 2u; ++odd) {
                    const unsigned m = ch * 8u + 2u * t + odd;
                    if (m < td.count) {
                        const float xs = sm_x_scales[m];
                        float *yp = sm_y_ptrs[m];
                        const int32_t rid = sm_raw_ids[m];
                        yp[row0] = pf_glu_out(glu, float(cg[ch][odd]), wg0, float(cu[ch][odd]), wu0, xs, rid, row0);
                        yp[row1] = pf_glu_out(glu, float(cg[ch][2u + odd]), wg1, float(cu[ch][2u + odd]), wu1, xs, rid, row1);
                    }
                }
            }
        }
    }
}

/* ---------- Kernel: down matrix of a tile with the whole input in shared memory ---------- */

/*
 * grid = (tiles of bucket 0, y), a block takes every y-th group of 8 tile rows. The input of the tile (up to 64 rows of up to 512 int8) is
 * loaded once, after that no warp waits for another one. Same integer sums and the same output as moe_grouped_w8a8_mma_fast_kernel.
 * Off: FTQ_MOE_READ_WHOLE=0
 * Chunk q of row m is at chunk q ^ (m & 7), so the 8 rows of an MMA fragment lie in different banks.
 * Sum: add the outputs, times d_fac of the pair, to the row of the token in d_acc instead of writing them to d_y.
 * Mixed: the decode between the matrix instructions, see above.
 */
constexpr unsigned PF_WHOLE_K = 512u;
template<int NC, int FB, int M_TILE, bool Sum, bool Mixed>
__global__ void __launch_bounds__(256, 2) moe_down_whole_kernel(
    const Weights *d_experts, const PfTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count, const uint32_t *d_pair_ids,
    uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted, const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows, const float *d_fac, int32_t *d_acc) {
    static_assert(PfPairFits<NC, FB>::value && FB != 2, "static rate whose tile pair fits the register sweep");
    static_assert(M_TILE == 64 || (M_TILE == 32 && !Mixed), "M_TILE must be 32 or 64, and 64 for the mixed decode");
    constexpr unsigned N_CHUNKS = unsigned(M_TILE) / 8u;
    constexpr bool Short = PfShortFits<NC, FB>::value;
    alignas(16) __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    alignas(16) __shared__ uint32_t sm_b[M_TILE][PF_WHOLE_K / 4u];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];

    if (blockIdx.x >= d_bucket_count[0]) return;
    const PfTile td = d_tiles[d_bucket_begin[0] + blockIdx.x];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned n_tr = rows / 16u; /* rows is a multiple of 16; the last group of 8 can have fewer tile rows */
    const unsigned total_yc = (n_tr + WARPS - 1u) / WARPS;
    if (blockIdx.y >= total_yc) return;
    const Weights w = d_experts[td.slot];
    const unsigned n_q = w.pc / 16u;
    #pragma unroll 1
    for (unsigned i = tid; i < td.count * n_q; i += 256u) {
        const unsigned row = i / n_q, q = i % n_q;
        const uint32_t pos = td.pair_begin + row;
        const size_t x = x_is_sorted ? size_t(pos) : pf_x_row(pos, d_pair_ids[pos], top_k, n_x_slots, false);
        pf_copy16(&sm_b[row][(q ^ (row & 7u)) * 4u], q_x + x * k_pad32 + q * 16u);
    }
    pf_commit();
    if constexpr (Mixed) pf_mixed_table(lut_signed, w, tid);
    else if constexpr (Short) pf_short_table(lut_signed, w, tid);
    else {
        const unsigned entries = w.lut_mask + 1u;
        for (unsigned m = tid; m < entries; m += gemv_threads) {
            const uint16_t raw = w.lut_i8[m];
            const int qa = int(raw & 0xFFu);
            const int qb = int(raw >> 8);
            lut_signed[(m << 2) | 0u] = pack_i8x2(qa, qb);
            lut_signed[(m << 2) | 1u] = pack_i8x2(-qa, qb);
            lut_signed[(m << 2) | 2u] = pack_i8x2(qa, -qb);
            lut_signed[(m << 2) | 3u] = pack_i8x2(-qa, -qb);
        }
    }
    if (tid < td.count) {
        const uint32_t pos = td.pair_begin + tid;
        const uint32_t p = d_pair_ids[pos];
        const uint32_t t_idx = p / top_k;
        if constexpr (Sum) {
            sm_x_scales[tid] = d_fac[p]; /* with the scale of the input */
            sm_y_ptrs[tid] = reinterpret_cast<float *>(d_acc + size_t(t_idx) * rows);
        } else {
            sm_x_scales[tid] = x_scales[pf_x_row(pos, p, top_k, n_x_slots, x_is_sorted)];
            sm_y_ptrs[tid] = d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(p - t_idx * top_k) * y_slot_stride;
        }
    }

    const unsigned active_chunks = (td.count + 7u) >> 3;
    PfRowW8 rd = pf_make_row_w8<NC, FB>(w, min(blockIdx.y * WARPS + warp, n_tr - 1u));
    struct Step { PfWords w[2]; uint32_t v[4]; } now{}, next{}; /* the words of 64 columns; v with the short or mixed decode, w with the general one */
    const auto pick = [&] {
        if constexpr (Mixed) return pf_pick4<NC>(lane, gid, t);
        else if constexpr (Short) return pf_pick<NC>(lane, gid, t);
        else return PfPick{};
    }();
    const uint32_t tab = uint32_t(__cvta_generic_to_shared(lut_signed));
    auto ask = [&](Step &to, const PfRowW8 &r, unsigned tc) {
        if constexpr (Mixed) {
            pf_load4<NC>(to.v, r.words, tc, pick);
        } else if constexpr (Short) {
            pf_short_load<NC>(to.v, r.words, tc, pick);
        } else {
            to.w[0] = pf_load_words<NC, FB>(r.words + size_t(tc) * r.tw, lane);
            to.w[1] = pf_load_words<NC, FB>(r.words + size_t(tc + 2u) * r.tw, lane);
        }
    };
    ask(now, rd, 0u);
    pf_wait_all();
    __syncthreads();
    uint32_t a[4]; /* Mixed: the decoded weights of the next 32 columns */
    if constexpr (Mixed) pf_first4<NC>(a, now.v[0], now.v[1], pick, tab);

    #pragma unroll 1
    for (unsigned yc = blockIdx.y; yc < total_yc; yc += gridDim.y) {
        const unsigned tr = yc * WARPS + warp;
        if (tr >= n_tr) break;
        const PfRowW8 rn = pf_make_row_w8<NC, FB>(w, yc + gridDim.y < total_yc ? min(tr + gridDim.y * WARPS, n_tr - 1u) : tr);
        int32_t c[N_CHUNKS][4] = {};
        if constexpr (Mixed) {
            pf_with_chunks(active_chunks, [&](auto chunks) {
                constexpr unsigned AC = decltype(chunks)::value;
                #pragma unroll 1
                for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
                    const bool last = k0 + 64u >= w.pc;
                    ask(next, last ? rn : rd, last ? 0u : (k0 + 64u) >> 4);
                    #pragma unroll
                    for (unsigned s = 0u; s < 2u; ++s) {
                        const uint32_t *src = s ? &next.v[0] : &now.v[2];
                        const uint32_t x[2] = {pf_window(src[0], pick), pf_window(src[1], pick)};
                        const unsigned c0 = (((k0 / 16u + 2u * s) ^ gid ^ (t >> 1)) << 2) + (t & 1u) * 2u;
                        uint32_t e[8];
                        #pragma unroll
                        for (unsigned ch = 0u; ch < 8u; ++ch) {
                            if (ch < AC) {
                                const uint2 v = *reinterpret_cast<const uint2 *>(&sm_b[ch * 8u + gid][c0]);
                                mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a[0], a[1], a[2], a[3], v.x, v.y);
                            }
                            e[ch] = pf_entry<NC>(x[ch / 4u], ch & 3u, tab);
                        }
                        pf_pack4(a, e);
                    }
                    #pragma unroll
                    for (unsigned i = 0u; i < 4u; ++i) now.v[i] = next.v[i];
                }
            });
        }
        #pragma unroll 1
        for (unsigned k0 = Mixed ? w.pc : 0u; k0 < w.pc; k0 += 64u) {
            const bool last = k0 + 64u >= w.pc;
            ask(next, last ? rn : rd, last ? 0u : (k0 + 64u) >> 4);
            #pragma unroll
            for (unsigned s = 0u; s < 2u; ++s) {
                uint32_t a0, a1, a2, a3;
                if constexpr (Mixed) {
                    a0 = a1 = a2 = a3 = 0u; /* never runs */
                } else if constexpr (Short) {
                    pf_short_tile<NC>(now.v[2u * s], pick, lut_signed, w.lut_shift - 2u, a0, a1);
                    pf_short_tile<NC>(now.v[2u * s + 1u], pick, lut_signed, w.lut_shift - 2u, a2, a3);
                } else {
                    pf_w8_k32_words<NC, FB>(now.w[s], rd, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, a0, a1, a2, a3, nullptr);
                }
                const unsigned q0 = k0 / 16u + 2u * s;
                const unsigned c0 = ((q0 ^ gid) << 2) + t, c1 = (((q0 + 1u) ^ gid) << 2) + t;
                #pragma unroll
                for (unsigned ch = 0u; ch < N_CHUNKS; ++ch) {
                    if (ch >= active_chunks) break;
                    const unsigned m = ch * 8u + gid;
                    mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, sm_b[m][c0], sm_b[m][c1]);
                }
            }
            now = next;
        }
        const unsigned row0 = tr * 16u + gid, row1 = row0 + 8u;
        const float ws0 = w.scales[row0], ws1 = w.scales[row1];
        #pragma unroll
        for (unsigned ch = 0u; ch < N_CHUNKS; ++ch) {
            if (ch >= active_chunks) break;
            #pragma unroll
            for (unsigned odd = 0u; odd < 2u; ++odd) {
                const unsigned m = ch * 8u + 2u * t + odd;
                if (m < td.count) {
                    const float xs = sm_x_scales[m];
                    float *yp = sm_y_ptrs[m];
                    const float v0 = scale_w8a8_acc(float(c[ch][odd]), ws0, xs), v1 = scale_w8a8_acc(float(c[ch][2u + odd]), ws1, xs);
                    if constexpr (Sum) {
                        atomicAdd(reinterpret_cast<int *>(yp) + row0, __float2int_rn(v0));
                        atomicAdd(reinterpret_cast<int *>(yp) + row1, __float2int_rn(v1));
                    } else {
                        yp[row0] = v0;
                        yp[row1] = v1;
                    }
                }
            }
        }
        rd = rn;
    }
}

/* ---------- Kernels: before and after the sum inside the kernel above ---------- */

/* An output is at most cols * 127 * 127 / 64 * scale of the row * scale of the input (scale_w8a8_acc); unit is all but the last factor. The
   bound of a token goes below 2^30, the second bit is for rounding. NaN and infinity: the whole row becomes NaN. Unrouted pairs do not count.
   Without any routed pair the scales of the input were never written. */
__global__ void moe_sum_factors_kernel(
    const uint32_t *d_n_tiles, const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const int32_t *d_expert_to_slot,
    uint32_t n_logical_experts, uint32_t max_slots, const uint8_t *d_slot_valid,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *x_scales, double unit, float *d_fac, float *d_inv) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    const float *p = d_probs + ptrdiff_t(t) * probs_tok_s;
    const auto routed = [&](uint32_t s) {
        return resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s], d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid) >= 0;
    };
    if (*d_n_tiles == 0u) {
        d_inv[t] = 1.0f;
        return;
    }
    double b = 0.0;
    for (uint32_t s = 0u; s < top_k; ++s) {
        if (!routed(s)) continue;
        b += fabs(double(p[ptrdiff_t(s) * probs_slot_s]) * double(x_scales[size_t(t) * n_x_slots + s % n_x_slots]));
    }
    b *= unit;
    const bool ok = b < 1e36; /* false for NaN */
    const int e = ok && b > 0.0 ? min(29 - ilogb(b), 100) : 0;
    for (uint32_t s = 0u; s < top_k; ++s) {
        d_fac[size_t(t) * top_k + s] = ok && routed(s) ? float(ldexp(double(p[ptrdiff_t(s) * probs_slot_s]) * double(x_scales[size_t(t) * n_x_slots + s % n_x_slots]), e)) : 0.0f;
    }
    d_inv[t] = ok ? ldexpf(1.0f, -e) : __uint_as_float(0x7fc00000u);
}

template<bool Bf16>
__global__ void moe_sum_finish_kernel(
    uint32_t n_tokens, unsigned rows, const int32_t *d_acc, const float *d_inv, void *d_y, ptrdiff_t y_tok_s) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (i >= size_t(n_tokens) * rows) return;
    const uint32_t t = uint32_t(i / rows);
    const size_t to = size_t(ptrdiff_t(t) * y_tok_s) + (i - size_t(t) * rows);
    const int4 v = *reinterpret_cast<const int4 *>(d_acc + i);
    const float s = d_inv[t];
    if constexpr (Bf16) {
        ushort4 o;
        o.x = __bfloat16_as_ushort(__float2bfloat16(float(v.x) * s));
        o.y = __bfloat16_as_ushort(__float2bfloat16(float(v.y) * s));
        o.z = __bfloat16_as_ushort(__float2bfloat16(float(v.z) * s));
        o.w = __bfloat16_as_ushort(__float2bfloat16(float(v.w) * s));
        *reinterpret_cast<ushort4 *>(static_cast<uint16_t *>(d_y) + to) = o;
    } else {
        *reinterpret_cast<float4 *>(static_cast<float *>(d_y) + to) = make_float4(float(v.x) * s, float(v.y) * s, float(v.z) * s, float(v.w) * s);
    }
}

/* ---------- Zero unrouted pairs (out_rows wide; never touches strided padding) ---------- */

__global__ void moe_prefill_fast_zero_missing_kernel(
    const uint32_t *d_num_valid, uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, unsigned out_rows) {
    if (*d_num_valid == n_pairs) return;
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        const uint32_t t = uint32_t(p / top_k);
        const uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        const int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s],
                                              d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
        for (unsigned r = threadIdx.x; r < out_rows; r += blockDim.x) y_slot[r] = 0.0f;
    }
}

/* ---------- Host dispatch ---------- */

struct PfW8Launch {
    const Weights *d_experts;
    const Weights *d_gate; /* gate as a table of its own, or nullptr */
    const unsigned *d_expert_pr;
    const PfTile *d_tiles;
    const uint32_t *d_bucket_begin;
    const uint32_t *d_bucket_count;
    const uint32_t *d_pair_ids;
    uint32_t top_k, n_x_slots;
    bool x_is_sorted;
    const int8_t *d_qx;
    unsigned k_pad32;
    const float *d_xsc;
    float *d_y_rot;
    unsigned pr_max;
    float *d_y;
    ptrdiff_t y_slot_s, y_tok_s;
    unsigned rows;
};

bool pf_switch_on(const char *name) {
    const char *v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}

/* As above, but on by default only where it was measured: compute capability 9.0 and up. "1" turns it on elsewhere. */
bool pf_switch_whole(const char *name, const ::ftq_cuda_moe_table *tbl) {
    const int s = !std::strcmp(name, "FTQ_MOE_READ_SUM") ? 0 : !std::strcmp(name, "FTQ_MOE_READ_WHOLE") ? 1 : 2;
    static const std::array<int, 3> set = [] {
        std::array<int, 3> a{};
        const char *names[3] = {"FTQ_MOE_READ_SUM", "FTQ_MOE_READ_WHOLE", "FTQ_MOE_READ_WIDE"};
        for (int i = 0; i < 3; ++i) { const char *v = std::getenv(names[i]); a[size_t(i)] = v == nullptr ? -1 : v[0] != '0'; }
        return a;
    }();
    return set[size_t(s)] < 0 ? tbl->whole_default : set[size_t(s)] != 0;
}

/* Every matrix of the table has the same width and rate, and the width is a whole number of 64-column stages. */
bool pf_can_prefetch(const ::ftq_cuda_moe_table *tbl) {
    static const bool on = pf_switch_on("FTQ_MOE_READ_PREFETCH");
    return on && tbl->few_ok && tbl->uniform_fixed && tbl->cols == tbl->pc_max && (tbl->pc_max % 64u) == 0u;
}

/* The decode between the matrix instructions: tables of 1024 entries and full tiles. */
template<int NC, int FB, int M_TILE>
bool pf_can_mix(const ::ftq_cuda_moe_table *tbl) {
    static const bool on = pf_switch_on("FTQ_MOE_READ_MIXED");
    return PfMixedFits<NC, FB>::value && M_TILE == 64 && on && tbl->uniform_fixed && tbl->uniform_lut_bits == PF_MIXED_LUT_BITS;
}

/* f(can the mixed decode be used, as a constant) */
template<int NC, int FB, int M_TILE, class F>
void pf_with_mix(const ::ftq_cuda_moe_table *tbl, F &&f) {
    if constexpr (PfMixedFits<NC, FB>::value && M_TILE == 64) {
        if (pf_can_mix<NC, FB, M_TILE>(tbl)) { f(std::true_type{}); return; }
    }
    f(std::false_type{});
}

/* The down matrix with its whole input in shared memory. false: launch the general kernel. */
constexpr uint32_t PF_WHOLE_BLOCKS = 4u;
template<int NC, int FB, int M_TILE>
bool pf_launch_down_whole(const ::ftq_cuda_moe_table *tbl, const PfW8Launch &a, dim3 g, cudaStream_t stream) {
    if (!pf_switch_whole("FTQ_MOE_READ_WHOLE", tbl) || a.d_y_rot || tbl->pc_max > PF_WHOLE_K || (a.rows % 16u) != 0u || a.k_pad32 < tbl->pc_max || (a.k_pad32 % 16u) != 0u ||
        reinterpret_cast<uintptr_t>(a.d_qx) % 16u != 0u || a.rows > tbl->pr_max) {
        return false;
    }
    g.y = std::min<uint32_t>(g.y, PF_WHOLE_BLOCKS);
    pf_with_mix<NC, FB, M_TILE>(tbl, [&](auto mixed) {
        moe_down_whole_kernel<NC, FB, M_TILE, false, decltype(mixed)::value><<<g, gemv_threads, 0, stream>>>(
            a.d_experts, a.d_tiles, a.d_bucket_begin, a.d_bucket_count, a.d_pair_ids, a.top_k, a.n_x_slots, a.x_is_sorted, a.d_qx, a.k_pad32,
            a.d_xsc, a.d_y, a.y_slot_s, a.y_tok_s, a.rows, nullptr, nullptr);
    });
    return true;
}

/* Gate and up with the input in wide stages. false: launch the general kernel. */
template<int NC, int FB, int M_TILE>
bool pf_launch_glu_wide(const ::ftq_cuda_moe_table *tbl, const PfW8Launch &a, const PfGluDev &glu, dim3 g, cudaStream_t stream) {
    if (!pf_switch_whole("FTQ_MOE_READ_WIDE", tbl) || (tbl->pc_max % PF_WIDE_STAGE) != 0u || a.k_pad32 < tbl->pc_max || (a.k_pad32 % 16u) != 0u ||
        reinterpret_cast<uintptr_t>(a.d_qx) % 16u != 0u) {
        return false;
    }
    pf_with_mix<NC, FB, M_TILE>(tbl, [&](auto mixed) {
        moe_glu_wide_kernel<NC, M_TILE, decltype(mixed)::value><<<g, gemv_threads, 0, stream>>>(
            a.d_experts, a.d_gate, a.d_tiles, a.d_bucket_begin, a.d_bucket_count, a.d_pair_ids, a.top_k, a.n_x_slots, a.x_is_sorted, a.d_qx, a.k_pad32,
            a.d_xsc, a.d_y, a.y_slot_s, a.y_tok_s, glu);
    });
    return true;
}

template<int NC, int FB, int M_TILE, bool PackedGlu, bool Pre>
void pf_launch_w8_one(const PfW8Launch &a, const PfGluDev &glu, dim3 g, cudaStream_t stream) {
    moe_grouped_w8a8_mma_fast_kernel<NC, FB, M_TILE, PackedGlu, Pre><<<g, gemv_threads, 0, stream>>>(
        a.d_experts, a.d_gate, a.d_expert_pr, a.d_tiles, a.d_bucket_begin, a.d_bucket_count,
        a.d_pair_ids, a.top_k, a.n_x_slots, a.x_is_sorted, a.d_qx, a.k_pad32, a.d_xsc,
        a.d_y_rot, a.pr_max, a.d_y, a.y_slot_s, a.y_tok_s, a.rows, glu);
}

template<int M_TILE, bool PackedGlu>
void pf_launch_w8(const ::ftq_cuda_moe_table *tbl, const PfW8Launch &a, const PfGluDev &glu, dim3 g,
                  cudaStream_t stream) {
    if (!tbl->uniform_fixed) {
        pf_launch_w8_one<0, -1, M_TILE, PackedGlu, false>(a, glu, g, stream);
        return;
    }
    const bool matched = dispatch_rate<Rate20>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        if constexpr (PfPairFits<NC, FB>::value) {
            if (pf_can_prefetch(tbl)) {
                if constexpr (!PackedGlu && FB != 2) {
                    if (pf_launch_down_whole<NC, FB, M_TILE>(tbl, a, g, stream)) return;
                }
                if constexpr (PackedGlu && PfShortFits<NC, FB>::value) {
                    if (pf_launch_glu_wide<NC, FB, M_TILE>(tbl, a, glu, g, stream)) return;
                }
                pf_launch_w8_one<NC, FB, M_TILE, PackedGlu, true>(a, glu, g, stream);
                return;
            }
        }
        pf_launch_w8_one<NC, FB, M_TILE, PackedGlu, false>(a, glu, g, stream);
    });
    if (!matched) {
        if (tbl->uniform_fb == 0u) pf_launch_w8_one<0, 0, M_TILE, PackedGlu, false>(a, glu, g, stream);
        else pf_launch_w8_one<0, -1, M_TILE, PackedGlu, false>(a, glu, g, stream);
    }
}

inline bool pf_bias_kind_ok(uint32_t k) {
    return k == FTQ_BIAS_NONE || k == FTQ_BIAS_BCAST || k == FTQ_BIAS_EXPERT;
}

} // namespace

ftq_status launch_moe_grouped_w8a8_fast(
    const ::ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoePrefillFastTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *d_qx, unsigned k_pad32, const float *d_xsc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned eff_rows, cudaStream_t stream) {
    if (!tbl || !d_tiles || !d_bucket_begin || !d_bucket_count || !d_pair_ids || !d_qx || !d_xsc) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (!d_y_rot && !d_y) return FTQ_ERROR_INVALID_ARG;
    if (g_tiles.x == 0u || g_tiles.y == 0u) return FTQ_OK;
    const PfW8Launch a{tbl->d_experts.p, nullptr, tbl->d_expert_pr.p, d_tiles, d_bucket_begin, d_bucket_count,
                       d_pair_ids, top_k, n_x_slots, x_is_sorted, d_qx, k_pad32, d_xsc,
                       d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, eff_rows};
    const PfGluDev glu{};
    if (mma_tile_m <= 32u) pf_launch_w8<32, false>(tbl, a, glu, g_tiles, stream);
    else pf_launch_w8<64, false>(tbl, a, glu, g_tiles, stream);
    return status(cudaGetLastError());
}

bool moe_prefill_sum_shape_ok(const ::ftq_cuda_moe_table *tbl) {
    if (!tbl || !pf_switch_whole("FTQ_MOE_READ_SUM", tbl) || !tbl->has_mma || !tbl->few_ok || !tbl->uniform_fixed || !tbl->all_w8a8_eligible || tbl->has_rot_in || tbl->has_rot_out ||
        tbl->cols != tbl->pc_max || tbl->rows != tbl->pr_max || tbl->pc_max > PF_WHOLE_K || (tbl->pc_max % 64u) != 0u || (tbl->rows % 16u) != 0u) {
        return false;
    }
    bool fits = false;
    dispatch_rate<Rate20>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) {
        fits = PfPairFits<decltype(rate)::nc, decltype(rate)::fb>::value && decltype(rate)::fb == 0;
    });
    return fits;
}

bool moe_prefill_sum_supported(const ::ftq_cuda_moe_table *tbl) {
    return moe_prefill_sum_shape_ok(tbl) && tbl->max_abs_scale > 0.0f;
}

ftq_status launch_moe_grouped_sum(
    const ::ftq_cuda_moe_table *tbl, const MoePrefillFastPlan &plan, const MoePrefillFastActs &acts,
    const MoePrefillFastSum &sum, uint32_t n_tokens, cudaStream_t stream) {
    if (!moe_prefill_sum_supported(tbl) || !plan.want_w8a8 || plan.need_f16_mma || plan.need_simt || plan.x_is_sorted) return FTQ_ERROR_UNSUPPORTED;
    if (!sum.d_probs || !sum.d_y || !sum.d_acc || !sum.d_fac || !sum.d_inv || !sum.d_ids || !acts.d_qx || !acts.d_xsc) return FTQ_ERROR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(sum.d_y) % 16u) != 0u || (sum.y_tok_s % 4) != 0) return FTQ_ERROR_UNSUPPORTED;
    const unsigned rows = tbl->rows;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(sum.d_acc, 0, size_t(n_tokens) * rows * sizeof(int32_t), stream));
    moe_sum_factors_kernel<<<(n_tokens + 127u) / 128u, 128u, 0, stream>>>(
        plan.d_bucket_count, sum.d_ids, sum.ids_slot_s, sum.ids_tok_s, sum.d_expert_to_slot, sum.n_logical_experts, tbl->max_slots, tbl->d_slot_valid.p,
        n_tokens, plan.top_k, plan.n_x_slots, sum.d_probs, sum.probs_slot_s, sum.probs_tok_s, acts.d_xsc,
        double(tbl->max_abs_scale) * (127.0 * 127.0 / 64.0) * double(tbl->pc_max), sum.d_fac, sum.d_inv);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    const dim3 g(std::max<uint32_t>(1u, plan.max_tiles), std::min<uint32_t>(PF_WHOLE_BLOCKS, std::max(1u, (rows / 16u + WARPS - 1u) / WARPS)));
    bool launched = false;
    dispatch_rate<Rate20>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        if constexpr (PfPairFits<NC, FB>::value && FB == 0) {
            auto run = [&](auto m_tile) {
                pf_with_mix<NC, FB, decltype(m_tile)::value>(tbl, [&](auto mixed) {
                    moe_down_whole_kernel<NC, FB, decltype(m_tile)::value, true, decltype(mixed)::value><<<g, gemv_threads, 0, stream>>>(
                        tbl->d_experts.p, plan.d_tiles, plan.d_bucket_begin, plan.d_bucket_count, plan.d_pair_ids, plan.top_k, plan.n_x_slots, false,
                        acts.d_qx, acts.k_pad32, acts.d_xsc, nullptr, 0, 0, rows, sum.d_fac, sum.d_acc);
                });
            };
            if (plan.mma_tile_m <= 32u) run(std::integral_constant<int, 32>{});
            else run(std::integral_constant<int, 64>{});
            launched = true;
        }
    });
    if (!launched) return FTQ_ERROR_UNSUPPORTED;
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    const uint32_t blocks = uint32_t((size_t(n_tokens) * rows / 4u + 255u) / 256u);
    if (sum.y_bf16) moe_sum_finish_kernel<true><<<blocks, 256u, 0, stream>>>(n_tokens, rows, sum.d_acc, sum.d_inv, sum.d_y, sum.y_tok_s);
    else moe_sum_finish_kernel<false><<<blocks, 256u, 0, stream>>>(n_tokens, rows, sum.d_acc, sum.d_inv, sum.d_y, sum.y_tok_s);
    return status(cudaGetLastError());
}

bool moe_packed_glu_prefill_supported(
    const ::ftq_cuda_moe_table *tbl, bool want_w8a8, bool need_f16_mma, bool need_simt,
    uint32_t glu_op, uint32_t bias_kind, uint32_t gate_bias_kind) {
    if (!moe_table_is_packed_glu_prefill_eligible(tbl)) return false;
    if (glu_op == FTQ_GLU_NONE || glu_op > FTQ_GLU_SITU) return false;
    /* FP16 packed GLU hits 193 regs/1-CTA-per-SM vs the unfused moe_grouped_f16_mma_kernel, so keep packed GLU W8A8-only. */
    if (need_simt || need_f16_mma || !want_w8a8) return false;
    return pf_bias_kind_ok(bias_kind) && pf_bias_kind_ok(gate_bias_kind);
}

bool moe_dual_glu_prefill_supported(const ::ftq_cuda_moe_table *g, const ::ftq_cuda_moe_table *u) {
    static const bool on = pf_switch_on("FTQ_MOE_READ_DUAL");
    return on && moe_table_is_packed_glu_prefill_eligible(g) && moe_table_is_packed_glu_prefill_eligible(u) &&
           g->few_ok && u->few_ok && !g->has_rot_in && !u->has_rot_in && g->uniform_fixed && u->uniform_fixed &&
           g->uniform_fb == 0u && u->uniform_fb == 0u && g->uniform_nc == u->uniform_nc &&
           g->uniform_lut_h2 != nullptr && g->uniform_lut_h2 == u->uniform_lut_h2 && g->uniform_lut_bits == u->uniform_lut_bits &&
           g->max_slots == u->max_slots && g->rows == u->rows && g->cols == u->cols && g->pc_max == u->pc_max &&
           g->few_row_pitch == u->few_row_pitch;
}

ftq_status launch_moe_grouped_packed_glu_prefill(
    const ::ftq_cuda_moe_table *tbl, const MoePrefillFastPlan &plan, const MoePrefillFastActs &acts,
    const MoePrefillFastGlu &glu, bool *handled, cudaStream_t stream) {
    if (!handled) return FTQ_ERROR_INVALID_ARG;
    *handled = false;
    if (!moe_packed_glu_prefill_supported(tbl, plan.want_w8a8, plan.need_f16_mma, plan.need_simt,
                                          glu.glu_op, glu.bias_kind, glu.gate_bias_kind)) {
        return FTQ_OK;
    }
    if (!plan.d_tiles || !plan.d_bucket_begin || !plan.d_bucket_count || !plan.d_pair_ids || !glu.d_y) return FTQ_OK;
    if (plan.top_k == 0u || plan.n_x_slots == 0u) return FTQ_OK;
    if ((glu.bias_kind != FTQ_BIAS_NONE && !glu.d_bias) || (glu.gate_bias_kind != FTQ_BIAS_NONE && !glu.d_gate_bias)) {
        return FTQ_OK;
    }
    const bool any_expert_bias = (glu.bias_kind == FTQ_BIAS_EXPERT) || (glu.gate_bias_kind == FTQ_BIAS_EXPERT);
    if ((any_expert_bias || !glu.skip_missing) && !glu.d_ids) return FTQ_OK;
    if (!glu.skip_missing && !plan.d_num_valid) return FTQ_OK;
    if (!acts.d_qx || !acts.d_xsc) return FTQ_OK;

    if (glu.gate_tbl && !moe_dual_glu_prefill_supported(glu.gate_tbl, tbl)) return FTQ_OK;

    const unsigned out_rows = glu.gate_tbl ? tbl->rows : tbl->rows / 2u;
    const unsigned out_tr = out_rows / 16u;
    const uint32_t y_chunks = std::max<uint32_t>(1u, std::min<uint32_t>(65535u, (out_tr + WARPS - 1u) / WARPS));
    const dim3 g(std::max<uint32_t>(1u, plan.max_tiles), y_chunks);
    PfGluDev dev{};
    dev.glu_op = glu.glu_op;
    dev.alpha = glu.glu_alpha;
    dev.limit = glu.glu_limit;
    dev.bias_kind = glu.bias_kind;
    dev.gate_bias_kind = glu.gate_bias_kind;
    dev.bias = glu.d_bias;
    dev.gate_bias = glu.d_gate_bias;
    dev.bias_row_s = glu.bias_row_s;
    dev.gate_bias_row_s = glu.gate_bias_row_s;
    dev.d_ids = glu.d_ids;
    dev.ids_slot_s = glu.ids_slot_s;
    dev.ids_tok_s = glu.ids_tok_s;
    dev.out_tr = out_tr;
    dev.swapped = glu.packed_swapped;

    *handled = true;
    const bool m32 = (plan.mma_tile_m <= 32u);
    const PfW8Launch a{tbl->d_experts.p, glu.gate_tbl ? glu.gate_tbl->d_experts.p : nullptr, tbl->d_expert_pr.p, plan.d_tiles, plan.d_bucket_begin,
                       plan.d_bucket_count, plan.d_pair_ids, plan.top_k, plan.n_x_slots, plan.x_is_sorted,
                       acts.d_qx, acts.k_pad32, acts.d_xsc, nullptr, tbl->pr_max,
                       glu.d_y, glu.y_slot_s, glu.y_tok_s, tbl->rows};
    if (m32) pf_launch_w8<32, true>(tbl, a, dev, g, stream);
    else pf_launch_w8<64, true>(tbl, a, dev, g, stream);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    if (!glu.skip_missing) {
        const unsigned sm = (tbl->owner_ctx && tbl->owner_ctx->sm_count) ? tbl->owner_ctx->sm_count : 64u;
        const unsigned z_blocks = std::max<unsigned>(1u, std::min<unsigned>(plan.n_pairs, sm * 2u));
        moe_prefill_fast_zero_missing_kernel<<<z_blocks, threads, 0, stream>>>(
            plan.d_num_valid, plan.n_pairs, plan.top_k, tbl->max_slots, glu.n_logical_experts,
            glu.d_ids, glu.ids_slot_s, glu.ids_tok_s, glu.d_expert_to_slot, tbl->d_slot_valid.p,
            glu.d_y, glu.y_slot_s, glu.y_tok_s, out_rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace ftq_cuda_internal
