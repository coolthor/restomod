// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/* FTQ_MOE_OUT_WEIGHTED_REDUCE for many tokens: the sum over the experts made inside the kernel of the matrix */

#include <limits>
#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

namespace {

int create_static_moe_table_1part(
    ftq_ctx *ctx, uint32_t n_slots, const void *d_blobs, uint64_t blob_bytes,
    uint64_t stride_bytes, const uint8_t *host_headers64, ftq_moe_table **out_tbl) {
    ftq_moe_part_desc part{};
    ftq_moe_part_desc_init(&part);
    part.base = ftq_buf_ptr(d_blobs, blob_bytes);
    part.stride_bytes = stride_bytes;

    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 1u;
    td.parts = &part;
    td.host_headers64 = host_headers64;
    return (ftq_moe_table_create(ctx, &td, out_tbl) == FTQ_OK && *out_tbl != nullptr) ? 0 : 1;
}

} // namespace

int ftq_test_cuda_moe_sum(void) {
    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "moe sum ctx_create_cuda");
    cudaDeviceProp prop{};
    CCHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "moe sum device");
    if (prop.major < 9) {
        std::printf("[SKIP] MoE weighted sum inside the kernel: off by default below compute capability 9.0\n");
        ftq_ctx_destroy(ctx);
        return 0;
    }
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "moe sum stream create");
    ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
    ftq::ThreadPool pool(8);
    ftq_encode_opts eo = fast_test_encode_opts();

    /* Many tokens: the sum is made inside the kernel of the matrix. Same as the outputs of the slots added up here, F32 and BF16, same
       bits in every run; unrouted pairs, a token of zeros and one with a NaN */
    const struct SumCase { uint16_t rate; uint32_t R, C, TK, B; bool nx1; const char *tag; } sum_cases[] = {
        {16u, 128u, 512u, 4u, 300u, false, "sum 2.0 bit, tiles of 64"},
        {20u, 256u, 512u, 8u, 520u, false, "sum 2.5 bit, top 8"},
        {20u, 128u, 512u, 8u, 1025u, false, "sum 2.5 bit, top 8, fused plan with partial tiles"},
        {20u, 128u, 128u, 4u, 48u, true, "sum 2.5 bit, tiles of 32, one input per token"},
        {20u, 144u, 256u, 4u, 300u, false, "sum 2.5 bit, rows not a multiple of 128"},
        {16u, 48u, 128u, 4u, 40u, false, "sum 2.0 bit, fewer rows than one group"},
    };
    for (const auto &sc : sum_cases) {
        const uint32_t E = 16u, nx = sc.nx1 ? 1u : sc.TK;
        std::mt19937 rng(77u + sc.R + sc.rate);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<ftq::OwnedTensor> holders;
        std::vector<uint8_t> headers(size_t(E) * 64u);
        std::vector<std::vector<uint8_t>> blobs(E);
        size_t max_b = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            std::vector<float> W(size_t(sc.R) * sc.C);
            for (float &v : W) v = 0.25f * nd(rng);
            holders.push_back(ftq::encode_f32(W.data(), sc.R, sc.C, sc.rate, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
            if (serialize_blob(holders.back().view(), blobs[e]) != 0) return 1;
            std::memcpy(headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
            max_b = std::max(max_b, blobs[e].size());
        }
        const uint64_t bstride = (uint64_t(max_b) + 63ull) & ~63ull;
        std::vector<uint8_t> h_blobs(size_t(E) * size_t(bstride), 0u);
        for (uint32_t e = 0; e < E; ++e) std::memcpy(h_blobs.data() + size_t(e) * size_t(bstride), blobs[e].data(), blobs[e].size());
        const size_t n_pairs = size_t(sc.B) * sc.TK, n_y = size_t(sc.B) * sc.R;
        std::vector<int32_t> h_ids(n_pairs);
        std::vector<float> h_x(size_t(sc.B) * nx * sc.C), h_p(n_pairs), h_slots(n_pairs * sc.R), h_f(n_y), h_f2(n_y);
        std::vector<uint16_t> h_b(n_y);
        for (float &v : h_x) v = nd(rng);
        for (size_t i = 0; i < n_pairs; ++i) {
            h_ids[i] = (i % 97u == 5u) ? -1 : int32_t(std::min<uint32_t>(rng() % E, rng() % E)); /* some experts get many tokens */
            h_p[i] = h_ids[i] < 0 ? std::numeric_limits<float>::quiet_NaN() : float(rng() % 1000u) / 1000.0f; /* the weight of an unrouted pair is not looked at */
        }
        for (size_t i = 0; i < size_t(nx) * sc.C; ++i) h_x[7u * nx * sc.C + i] = 0.0f;
        h_x[9u * nx * sc.C + 3u] = std::numeric_limits<float>::quiet_NaN();
        for (uint32_t s = 0; s < sc.TK; ++s) h_ids[9u * sc.TK + s] = int32_t(s); /* the NaN is routed */
        /* tiny inputs with huge weights: each factor alone would leave the range of a float */
        for (size_t i = 0; i < size_t(nx) * sc.C; ++i) h_x[11u * nx * sc.C + i] *= 1e-34f;
        for (uint32_t s = 0; s < sc.TK; ++s) { h_ids[11u * sc.TK + s] = int32_t(s); h_p[11u * sc.TK + s] = 1e15f; }
        for (uint32_t s = 0; s < sc.TK; ++s) if (std::isnan(h_p[9u * sc.TK + s])) h_p[9u * sc.TK + s] = 0.5f;

        uint8_t *d_blobs = nullptr; int32_t *d_ids = nullptr; float *d_x = nullptr, *d_p = nullptr, *d_slots = nullptr, *d_f = nullptr; uint16_t *d_b = nullptr;
        CCHECK(cudaMalloc(&d_blobs, h_blobs.size()) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_ids, n_pairs * sizeof(int32_t)) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_p, n_pairs * sizeof(float)) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(float)) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_f, n_y * sizeof(float)) == cudaSuccess, sc.tag);
        CCHECK(cudaMalloc(&d_b, n_y * sizeof(uint16_t)) == cudaSuccess, sc.tag);
        CCHECK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess, sc.tag);
        CCHECK(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, sc.tag);
        CCHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, sc.tag);
        CCHECK(cudaMemcpy(d_p, h_p.data(), n_pairs * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, sc.tag);
        ftq_moe_table *tbl = nullptr;
        CCHECK(create_static_moe_table_1part(ctx, E, d_blobs, h_blobs.size(), bstride, headers.data(), &tbl) == 0, sc.tag);
        ftq_moe_table_info info{};
        ftq_moe_table_info_init(&info);
        CCHECK(ftq_moe_table_get_info(tbl, 0u, &info) == FTQ_OK, sc.tag);
        CCHECK((info.caps & FTQ_MOE_CAP_GROUPED_SUM) != 0u, sc.tag);

        ftq_moe_routed_op d{};
        ftq_moe_routed_op_init(&d);
        d.n_tokens = sc.B;
        d.top_k = sc.TK;
        d.n_x_slots = nx;
        d.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
        d.ids = ftq_buf_ptr(d_ids, n_pairs * sizeof(int32_t));
        d.x = ftq_buf_ptr(d_x, h_x.size() * sizeof(float));
        d.y = ftq_buf_ptr(d_slots, h_slots.size() * sizeof(float));
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, sc.tag);
        d.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
        d.probs = ftq_buf_ptr(d_p, n_pairs * sizeof(float));
        d.y = ftq_buf_ptr(d_f, n_y * sizeof(float));
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, sc.tag);
        CCHECK(cudaMemcpyAsync(h_f.data(), d_f, n_y * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, sc.tag);
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, sc.tag);
        CCHECK(cudaMemcpyAsync(h_f2.data(), d_f, n_y * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, sc.tag);
        d.y = ftq_buf_ptr(d_b, n_y * sizeof(uint16_t));
        d.y_dtype = FTQ_DTYPE_BF16; /* only the grouped sum has it, so this also shows that it ran */
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, sc.tag);
        CCHECK(cudaMemcpyAsync(h_b.data(), d_b, n_y * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, sc.tag);
        CCHECK(cudaMemcpyAsync(h_slots.data(), d_slots, h_slots.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, sc.tag);
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, sc.tag);
        d.n_tokens = 8u;
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_ERROR_UNSUPPORTED, "sum: BF16 for few tokens");

        CCHECK(std::memcmp(h_f.data(), h_f2.data(), n_y * sizeof(float)) == 0, sc.tag);
        double e2 = 0.0, n2 = 0.0, big = 0.0;
        for (uint32_t t = 0; t < sc.B; ++t) {
            for (uint32_t r = 0; r < sc.R; ++r) {
                const size_t i = size_t(t) * sc.R + r;
                double ref = 0.0;
                for (uint32_t s = 0; s < sc.TK; ++s) {
                    if (h_ids[size_t(t) * sc.TK + s] >= 0) ref += double(h_p[size_t(t) * sc.TK + s]) * double(h_slots[(size_t(t) * sc.TK + s) * sc.R + r]);
                }
                const uint32_t bits = uint32_t(h_b[i]) << 16;
                float b;
                std::memcpy(&b, &bits, sizeof(b));
                if (t == 9u) {
                    CCHECK(std::isnan(h_f[i]) && std::isnan(b), "sum: NaN of the input");
                    continue;
                }
                if (t == 11u) CCHECK(std::isfinite(h_f[i]) && std::fabs(double(h_f[i]) - ref) < 1e-23, "sum: tiny inputs, huge weights"); /* outputs of about 1e-19 */
                if (t == 7u) CCHECK(h_f[i] == 0.0f && b == 0.0f, "sum: input of zeros");
                const double diff = double(h_f[i]) - ref;
                e2 += diff * diff;
                n2 += ref * ref;
                big = std::max(big, std::fabs(diff));
                CCHECK(std::fabs(double(b) - double(h_f[i])) <= std::fabs(double(h_f[i])) / 256.0, "sum: BF16 is the rounded F32");
            }
        }
        const double rms = std::sqrt(n2 / double(n_y));
        CCHECK(rms > 0.0 && e2 / n2 < 1e-11 && big < 1e-4 * rms, sc.tag);
        /* not one routed pair: zeros, whatever is in the scratch memory */
        std::fill(h_ids.begin(), h_ids.end(), -1);
        CCHECK(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, sc.tag);
        d.n_tokens = sc.B;
        d.y = ftq_buf_ptr(d_f, n_y * sizeof(float));
        d.y_dtype = FTQ_DTYPE_F32;
        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, sc.tag);
        CCHECK(cudaMemcpyAsync(h_f.data(), d_f, n_y * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, sc.tag);
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, sc.tag);
        for (float v : h_f) CCHECK(v == 0.0f, "sum: no routed pair at all");
        ftq_moe_table_destroy(tbl);
        cudaFree(d_blobs); cudaFree(d_ids); cudaFree(d_x); cudaFree(d_p); cudaFree(d_slots); cudaFree(d_f); cudaFree(d_b);
    }

    /* More than 4,096 pairs are planned by a block of 1,024 threads. Every slot has the bits it has when the tokens come in groups of 256,
       which 256 threads plan. 300 experts: the scan needs a second round. prec 0: the planner sorts the experts into buckets itself */
    {
        const uint32_t E = 300u, R = 32u, C = 128u, TK = 8u, part = 256u;
        std::mt19937 rng(4711u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint8_t> headers(size_t(E) * 64u);
        std::vector<std::vector<uint8_t>> blobs(E);
        size_t max_b = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            std::vector<float> W(size_t(R) * C);
            for (float &v : W) v = 0.25f * nd(rng);
            const auto t = ftq::encode_f32(W.data(), R, C, 20u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            if (serialize_blob(t.view(), blobs[e]) != 0) return 1;
            std::memcpy(headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
            max_b = std::max(max_b, blobs[e].size());
        }
        const uint64_t bstride = (uint64_t(max_b) + 63ull) & ~63ull;
        std::vector<uint8_t> h_blobs(size_t(E) * size_t(bstride), 0u);
        for (uint32_t e = 0; e < E; ++e) std::memcpy(h_blobs.data() + size_t(e) * size_t(bstride), blobs[e].data(), blobs[e].size());
        uint8_t *d_blobs = nullptr;
        CCHECK(cudaMalloc(&d_blobs, h_blobs.size()) == cudaSuccess, "plan blobs");
        CCHECK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess, "plan blobs copy");
        ftq_moe_table *tbl = nullptr;
        CCHECK(create_static_moe_table_1part(ctx, E, d_blobs, h_blobs.size(), bstride, headers.data(), &tbl) == 0, "plan table");
        for (const uint32_t B : {1100u, 2300u}) { /* 8,800 pairs: the threads keep the slots; 18,400: they read them again */
            const size_t n_pairs = size_t(B) * TK, n_x = size_t(B) * C, n_y = n_pairs * R;
            std::vector<int32_t> h_ids(n_pairs);
            std::vector<float> h_x(n_x), h_y(n_y), h_ref(n_y);
            for (float &v : h_x) v = nd(rng);
            for (size_t i = 0; i < n_pairs; ++i) h_ids[i] = (i % 89u == 3u) ? -1 : int32_t(std::min<uint32_t>(rng() % E, rng() % E));
            int32_t *d_ids = nullptr; float *d_x = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_ids, n_pairs * sizeof(int32_t)) == cudaSuccess && cudaMalloc(&d_x, n_x * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_y, n_y * sizeof(float)) == cudaSuccess, "plan buffers");
            CCHECK(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "plan ids");
            CCHECK(cudaMemcpy(d_x, h_x.data(), n_x * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "plan x");
            for (const uint32_t prec : {uint32_t(FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16), 0u}) {
                for (const uint32_t step : {B, part}) {
                    CCHECK(cudaMemsetAsync(d_y, 0x7f, n_y * sizeof(float), stream) == cudaSuccess, "plan fill");
                    for (uint32_t t = 0; t < B; t += step) {
                        ftq_moe_routed_op d{};
                        ftq_moe_routed_op_init(&d);
                        d.n_tokens = std::min(step, B - t);
                        d.top_k = TK;
                        d.n_x_slots = 1u;
                        d.prec_flags = prec;
                        d.ids = ftq_buf_ptr(d_ids + size_t(t) * TK, size_t(d.n_tokens) * TK * sizeof(int32_t));
                        d.x = ftq_buf_ptr(d_x + size_t(t) * C, size_t(d.n_tokens) * C * sizeof(float));
                        d.y = ftq_buf_ptr(d_y + size_t(t) * TK * R, size_t(d.n_tokens) * TK * R * sizeof(float));
                        CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &d) == FTQ_OK, "plan routed");
                    }
                    CCHECK(cudaMemcpyAsync((step == B ? h_y : h_ref).data(), d_y, n_y * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "plan read");
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "plan sync");
                CCHECK(std::memcmp(h_y.data(), h_ref.data(), n_y * sizeof(float)) == 0, prec ? "plan of many pairs, integer inputs" : "plan of many pairs, F32");
                double n2 = 0.0;
                for (size_t i = 0; i < n_pairs; ++i) {
                    for (uint32_t r = 0; r < R; ++r) {
                        const float v = h_y[i * R + r];
                        CCHECK(std::isfinite(v) && (h_ids[i] >= 0 || v == 0.0f), "plan: every slot written, zeros without an expert");
                        n2 += double(v) * double(v);
                    }
                }
                CCHECK(n2 > 0.0 && n2 < 1e12, "plan: sizes of the outputs");
            }
            cudaFree(d_ids); cudaFree(d_x); cudaFree(d_y);
        }
        ftq_moe_table_destroy(tbl);
        cudaFree(d_blobs);
    }

    /* BF16 inputs: the same bits as the same values given as F32. Gate and up as tables of their own (read as they are from 32 tokens on),
       few tokens and no epilogue (these take an F32 copy); rows that do not start at 8 bytes, one input per slot, zeros, a NaN */
    {
        const uint32_t E = 16u, R = 128u, C = 256u, TK = 4u;
        std::mt19937 rng(99u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint8_t> headers[2];
        std::vector<std::vector<uint8_t>> blobs[2];
        size_t max_b = 0u;
        for (int g = 0; g < 2; ++g) {
            headers[g].resize(size_t(E) * 64u);
            blobs[g].resize(E);
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<float> W(size_t(R) * C);
                for (float &v : W) v = 0.25f * nd(rng);
                const auto t = ftq::encode_f32(W.data(), R, C, 20u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                if (serialize_blob(t.view(), blobs[g][e]) != 0) return 1;
                std::memcpy(headers[g].data() + size_t(e) * 64u, blobs[g][e].data(), 64u);
                max_b = std::max(max_b, blobs[g][e].size());
            }
        }
        const uint64_t bstride = (uint64_t(max_b) + 63ull) & ~63ull;
        uint8_t *d_blobs[2] = {};
        ftq_moe_table *tbl[2] = {};
        for (int g = 0; g < 2; ++g) {
            std::vector<uint8_t> h_blobs(size_t(E) * size_t(bstride), 0u);
            for (uint32_t e = 0; e < E; ++e) std::memcpy(h_blobs.data() + size_t(e) * size_t(bstride), blobs[g][e].data(), blobs[g][e].size());
            CCHECK(cudaMalloc(&d_blobs[g], h_blobs.size()) == cudaSuccess, "bf16 blobs");
            CCHECK(cudaMemcpy(d_blobs[g], h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess, "bf16 blobs copy");
            CCHECK(create_static_moe_table_1part(ctx, E, d_blobs[g], h_blobs.size(), bstride, headers[g].data(), &tbl[g]) == 0, "bf16 table");
        }
        for (const uint32_t B : {300u, 32u, 4u}) {
            for (const uint32_t nx : {1u, TK}) {
                for (const uint32_t pad : {0u, 1u}) { /* values between the rows */
                    const uint32_t ld = C + pad;
                    const size_t n_pairs = size_t(B) * TK, n_x = size_t(B) * nx * ld, n_y = n_pairs * R;
                    std::vector<int32_t> h_ids(n_pairs);
                    std::vector<float> h_x(n_x);
                    std::vector<uint16_t> h_b(n_x);
                    std::vector<float> h_y[2] = {std::vector<float>(n_y), std::vector<float>(n_y)};
                    for (size_t i = 0; i < n_x; ++i) {
                        float v = i / (size_t(nx) * ld) == 1u ? 0.0f : nd(rng);
                        uint32_t bits;
                        std::memcpy(&bits, &v, sizeof(bits));
                        h_b[i] = uint16_t(bits >> 16);
                        if (i == size_t(2u) * nx * ld + 3u) h_b[i] = 0x7FC0u;
                        bits = uint32_t(h_b[i]) << 16;
                        std::memcpy(&h_x[i], &bits, sizeof(bits));
                    }
                    for (size_t i = 0; i < n_pairs; ++i) h_ids[i] = (i % 97u == 5u) ? -1 : int32_t(rng() % E);
                    int32_t *d_ids = nullptr; float *d_x = nullptr, *d_y = nullptr; uint16_t *d_b = nullptr;
                    CCHECK(cudaMalloc(&d_ids, n_pairs * sizeof(int32_t)) == cudaSuccess && cudaMalloc(&d_x, n_x * sizeof(float)) == cudaSuccess &&
                           cudaMalloc(&d_b, n_x * sizeof(uint16_t)) == cudaSuccess && cudaMalloc(&d_y, n_y * sizeof(float)) == cudaSuccess, "bf16 buffers");
                    CCHECK(cudaMemcpy(d_ids, h_ids.data(), n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_x, h_x.data(), n_x * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                           cudaMemcpy(d_b, h_b.data(), n_x * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "bf16 copy");
                    for (const bool glu : {true, false}) {
                        for (int bf = 0; bf < 2; ++bf) {
                            const size_t es = bf ? sizeof(uint16_t) : sizeof(float);
                            ftq_epilogue ep{};
                            ftq_epilogue_init(&ep);
                            ep.glu_op = FTQ_GLU_SWIGLU;
                            ep.gate_proj = ftq_proj(tbl[0], 0u);
                            ftq_moe_routed_op d{};
                            ftq_moe_routed_op_init(&d);
                            d.n_tokens = B;
                            d.top_k = TK;
                            d.n_x_slots = nx;
                            d.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                            d.x_dtype = bf ? FTQ_DTYPE_BF16 : FTQ_DTYPE_F32;
                            d.x_slot_stride_bytes = uint64_t(ld) * es;
                            d.x_token_stride_bytes = uint64_t(nx) * ld * es;
                            d.ids = ftq_buf_ptr(d_ids, n_pairs * sizeof(int32_t));
                            d.x = bf ? ftq_buf_ptr(d_b, n_x * es) : ftq_buf_ptr(d_x, n_x * es);
                            d.y = ftq_buf_ptr(d_y, n_y * sizeof(float));
                            d.epilogue = glu ? &ep : nullptr;
                            CCHECK(cudaMemsetAsync(d_y, 0x7f, n_y * sizeof(float), stream) == cudaSuccess, "bf16 fill");
                            CCHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(tbl[1], 0u), &d) == FTQ_OK, bf ? "routed, BF16 inputs" : "routed, F32 inputs");
                            CCHECK(cudaMemcpyAsync(h_y[bf].data(), d_y, n_y * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "bf16 read");
                        }
                        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "bf16 sync");
                        CCHECK(std::memcmp(h_y[0].data(), h_y[1].data(), n_y * sizeof(float)) == 0, "BF16 inputs: same bits as F32");
                        double n2 = 0.0;
                        size_t n_nan = 0u;
                        for (float v : h_y[1]) { if (std::isnan(v)) ++n_nan; else n2 += double(v) * double(v); }
                        CCHECK(n2 > 0.0 && n2 < 1e12 && n_nan > 0u && n_nan <= size_t(TK) * R, "BF16 inputs: sizes of the outputs, NaN of one token");
                    }
                    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_b); cudaFree(d_y);
                }
            }
        }
        for (int g = 0; g < 2; ++g) { ftq_moe_table_destroy(tbl[g]); cudaFree(d_blobs[g]); }
    }

    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] MoE weighted sum inside the kernel (F32, BF16, same bits in every run, unrouted, zeros, NaN), plans of many pairs and BF16 inputs verified\n");
    return 0;
}
