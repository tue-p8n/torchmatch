// Stable-ABI PyTorch op wrappers for the CPU Jonker-Volgenant solver.
//
// Ops registered under the `assignment` library:
//   jonker_dense(cost) -> Tensor                 (2-D, rectangular allowed)
//   jonker_dense_batch(costs) -> Tensor          (3-D (B, N, M) -> (B, N))
//   jonker_dense_batch_unpacked(costs) -> (matches, ur, uc, n_matched)
//
// All ops accept float32 or float64 inputs and return int64 row-to-col
// mappings. Entries pointing into padded columns, or along a +inf cell
// of the input, normalize to -1. NaN and -inf inputs are rejected.

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

#include "jonker_dense_core.h"

namespace ts = torch::stable;
using ScT = torch::headeronly::ScalarType;
using Tensor = ts::Tensor;

namespace {

inline int solve_square(const double *cost, int n, int64_t *rtc, int64_t *ctr) {
    return match_jonker::detail::jonker_dense_solve_square(cost, n, rtc, ctr);
}

inline int solve_square(const float *cost, int n, int64_t *rtc, int64_t *ctr) {
    return match_jonker::detail::jonker_dense_solve_square_f32(cost, n, rtc, ctr);
}

// One pass rejects NaN and -inf and computes the per-problem +inf sentinel so
// the solver maximizes allowed matches first and minimizes their cost second.
template <typename scalar_t>
inline scalar_t compute_sentinel(const scalar_t *data, int64_t count, int K) {
    // Seed bounds with 0 because rectangular padding cells have cost 0.
    scalar_t lo = static_cast<scalar_t>(0);
    scalar_t hi = static_cast<scalar_t>(0);
    bool has_nan = false;
    bool has_neg_inf = false;
    for (int64_t i = 0; i < count; ++i) {
        const scalar_t v = data[i];
        if (std::isnan(v)) {
            has_nan = true;
        } else if (v == -std::numeric_limits<scalar_t>::infinity()) {
            has_neg_inf = true;
        } else if (std::isfinite(v)) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    STD_TORCH_CHECK(!has_nan,
                    "jonker: cost matrix contains NaN. Use +inf for forbidden pairs; "
                    "NaN signals an upstream bug.");
    STD_TORCH_CHECK(!has_neg_inf,
                    "jonker: cost matrix contains -inf. Use +inf for forbidden pairs; "
                    "-inf has no forbidden-edge meaning.");
    const scalar_t sentinel =
        lo + static_cast<scalar_t>(K + 1) * (hi - lo + static_cast<scalar_t>(1));
    STD_TORCH_CHECK(std::isfinite(sentinel),
                    "jonker: cost range too large for the +inf sentinel to stay finite "
                    "in this dtype; rescale the costs or use float64.");
    return sentinel;
}

template <typename scalar_t>
std::vector<scalar_t> problem_sentinels(const scalar_t *data, int64_t B, int64_t stride,
                                        int K) {
    std::vector<scalar_t> sentinels(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) {
        sentinels[b] = compute_sentinel(data + b * stride, stride, K);
    }
    return sentinels;
}

template <typename scalar_t>
inline void fill_padded_square(const scalar_t *src, int n_rows, int n_cols, int K,
                               scalar_t sentinel, scalar_t *dst) {
    if (n_rows == K && n_cols == K) {
        const int64_t total = static_cast<int64_t>(K) * K;
        for (int64_t k = 0; k < total; ++k) {
            const scalar_t v = src[k];
            dst[k] = std::isfinite(v) ? v : sentinel;
        }
        return;
    }
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            if (i < n_rows && j < n_cols) {
                const scalar_t v = src[static_cast<int64_t>(i) * n_cols + j];
                dst[static_cast<int64_t>(i) * K + j] = std::isfinite(v) ? v : sentinel;
            } else {
                dst[static_cast<int64_t>(i) * K + j] = static_cast<scalar_t>(0);
            }
        }
    }
}

template <typename scalar_t>
inline void repack_allowed(const scalar_t *problem, int n_rows, int n_cols,
                           const int64_t *rtc, int64_t *out) {
    for (int i = 0; i < n_rows; ++i) {
        const int64_t j = rtc[i];
        out[i] = (j >= 0 && j < n_cols &&
                  std::isfinite(problem[static_cast<int64_t>(i) * n_cols + j]))
                     ? j
                     : -1;
    }
}

template <typename scalar_t>
void solve_single_typed(const scalar_t *src, int n_rows, int n_cols, int64_t *out_ptr) {
    const int K = std::max(n_rows, n_cols);
    const scalar_t sentinel =
        compute_sentinel(src, static_cast<int64_t>(n_rows) * n_cols, K);

    static thread_local std::vector<scalar_t> tl_padded;
    static thread_local std::vector<int64_t> tl_rtc, tl_ctr;
    tl_padded.resize(static_cast<size_t>(K) * K);
    tl_rtc.resize(static_cast<size_t>(K));
    tl_ctr.resize(static_cast<size_t>(K));

    fill_padded_square(src, n_rows, n_cols, K, sentinel, tl_padded.data());
    const int rc = solve_square(tl_padded.data(), K, tl_rtc.data(), tl_ctr.data());
    STD_TORCH_CHECK(rc == 0, "jonker solver failed with code ", rc);
    repack_allowed(src, n_rows, n_cols, tl_rtc.data(), out_ptr);
}

template <typename scalar_t>
void solve_batch_typed(const scalar_t *src, int64_t B, int n_rows, int n_cols,
                       int64_t out_stride, int64_t *out_ptr) {
    const int K = std::max(n_rows, n_cols);
    const int64_t stride_b = static_cast<int64_t>(n_rows) * n_cols;
    // Validate and compute per-problem sentinels serially so rejections raise
    // deterministically before entering parallel_for.
    const std::vector<scalar_t> sentinels = problem_sentinels(src, B, stride_b, K);

    ts::parallel_for(0, B, /*grain_size=*/1, [&](int64_t b0, int64_t b1) {
        static thread_local std::vector<scalar_t> tl_padded;
        static thread_local std::vector<int64_t> tl_rtc, tl_ctr;
        tl_padded.resize(static_cast<size_t>(K) * K);
        tl_rtc.resize(static_cast<size_t>(K));
        tl_ctr.resize(static_cast<size_t>(K));

        for (int64_t b = b0; b < b1; ++b) {
            const scalar_t *problem = src + b * stride_b;
            fill_padded_square(problem, n_rows, n_cols, K, sentinels[b],
                               tl_padded.data());
            const int rc =
                solve_square(tl_padded.data(), K, tl_rtc.data(), tl_ctr.data());
            int64_t *out_b = out_ptr + b * out_stride;
            if (rc != 0) {
                std::fill_n(out_b, n_rows, int64_t{-1});
                continue;
            }
            repack_allowed(problem, n_rows, n_cols, tl_rtc.data(), out_b);
        }
    });
}

Tensor jonker_dense_cpu(const Tensor &cost) {
    STD_TORCH_CHECK(cost.is_cpu(), "cost must be a CPU tensor");
    STD_TORCH_CHECK(cost.dim() == 2, "cost must be 2D, got ", cost.dim());
    STD_TORCH_CHECK(cost.scalar_type() == ScT::Double ||
                        cost.scalar_type() == ScT::Float,
                    "cost must be float32 or float64");

    const int n_rows = static_cast<int>(cost.size(0));
    const int n_cols = static_cast<int>(cost.size(1));
    auto out = ts::full({static_cast<int64_t>(n_rows)}, -1.0, ScT::Long);
    if (n_rows == 0 || n_cols == 0) {
        return out;
    }

    const auto cost_c = ts::contiguous(cost);
    int64_t *out_ptr = out.mutable_data_ptr<int64_t>();
    if (cost.scalar_type() == ScT::Double) {
        solve_single_typed(cost_c.const_data_ptr<double>(), n_rows, n_cols, out_ptr);
    } else {
        solve_single_typed(cost_c.const_data_ptr<float>(), n_rows, n_cols, out_ptr);
    }
    return out;
}

Tensor jonker_dense_batch_cpu(const Tensor &costs) {
    STD_TORCH_CHECK(costs.is_cpu(), "costs must be a CPU tensor");
    STD_TORCH_CHECK(costs.dim() == 3, "costs must be 3D (B, N, M), got ", costs.dim());
    STD_TORCH_CHECK(costs.scalar_type() == ScT::Double ||
                        costs.scalar_type() == ScT::Float,
                    "costs must be float32 or float64");

    const int64_t B = costs.size(0);
    const int n_rows = static_cast<int>(costs.size(1));
    const int n_cols = static_cast<int>(costs.size(2));
    auto out = ts::full({B, static_cast<int64_t>(n_rows)}, -1.0, ScT::Long);
    if (B == 0 || n_rows == 0 || n_cols == 0) {
        return out;
    }

    const auto costs_c = ts::contiguous(costs);
    int64_t *out_ptr = out.mutable_data_ptr<int64_t>();
    if (costs.scalar_type() == ScT::Double) {
        solve_batch_typed(costs_c.const_data_ptr<double>(), B, n_rows, n_cols, n_rows,
                          out_ptr);
    } else {
        solve_batch_typed(costs_c.const_data_ptr<float>(), B, n_rows, n_cols, n_rows,
                          out_ptr);
    }
    return out;
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
jonker_dense_batch_unpacked_cpu(const Tensor &costs) {
    STD_TORCH_CHECK(costs.is_cpu(), "costs must be a CPU tensor");
    STD_TORCH_CHECK(costs.dim() == 3, "costs must be 3D (B, N, M), got ", costs.dim());
    STD_TORCH_CHECK(costs.scalar_type() == ScT::Double ||
                        costs.scalar_type() == ScT::Float,
                    "costs must be float32 or float64");

    const int64_t B = costs.size(0);
    const int n_rows = static_cast<int>(costs.size(1));
    const int n_cols = static_cast<int>(costs.size(2));

    if (B == 0 || n_rows == 0 || n_cols == 0) {
        auto empty_matches =
            ts::empty({B, static_cast<int64_t>(n_rows), int64_t{2}}, ScT::Long);
        auto empty_ur = ts::empty({B, static_cast<int64_t>(n_rows)}, ScT::Long);
        auto empty_uc = ts::empty({B, static_cast<int64_t>(n_cols)}, ScT::Long);
        auto zero_nm = ts::full({B}, 0.0, ScT::Long);
        return {empty_matches, empty_ur, empty_uc, zero_nm};
    }

    const auto costs_c = ts::contiguous(costs);
    auto raw = ts::full({B, static_cast<int64_t>(n_rows)}, -1.0, ScT::Long);
    int64_t *raw_ptr = raw.mutable_data_ptr<int64_t>();

    if (costs.scalar_type() == ScT::Double) {
        solve_batch_typed(costs_c.const_data_ptr<double>(), B, n_rows, n_cols, n_rows,
                          raw_ptr);
    } else {
        solve_batch_typed(costs_c.const_data_ptr<float>(), B, n_rows, n_cols, n_rows,
                          raw_ptr);
    }

    auto matches_t =
        ts::full({B, static_cast<int64_t>(n_rows), int64_t{2}}, -1.0, ScT::Long);
    auto ur_t = ts::full({B, static_cast<int64_t>(n_rows)}, -1.0, ScT::Long);
    auto uc_t = ts::full({B, static_cast<int64_t>(n_cols)}, -1.0, ScT::Long);
    auto nm_t = ts::full({B}, 0.0, ScT::Long);

    int64_t *m_ptr = matches_t.mutable_data_ptr<int64_t>();
    int64_t *ur_ptr = ur_t.mutable_data_ptr<int64_t>();
    int64_t *uc_ptr = uc_t.mutable_data_ptr<int64_t>();
    int64_t *nm_ptr = nm_t.mutable_data_ptr<int64_t>();

    std::vector<uint8_t> col_used(static_cast<size_t>(n_cols), 0);
    for (int64_t b = 0; b < B; ++b) {
        const int64_t *rtc = raw_ptr + b * n_rows;
        int64_t *mb = m_ptr + b * n_rows * 2;
        int64_t *urb = ur_ptr + b * n_rows;
        int64_t *ucb = uc_ptr + b * n_cols;

        std::fill(col_used.begin(), col_used.end(), uint8_t{0});
        int64_t nm = 0;
        int64_t nur = 0;
        for (int i = 0; i < n_rows; ++i) {
            const int64_t j = rtc[i];
            if (j >= 0 && j < n_cols) {
                mb[nm * 2] = i;
                mb[nm * 2 + 1] = j;
                ++nm;
                col_used[static_cast<size_t>(j)] = 1;
            } else {
                urb[nur++] = i;
            }
        }
        nm_ptr[b] = nm;
        int64_t nuc = 0;
        for (int j = 0; j < n_cols; ++j) {
            if (!col_used[static_cast<size_t>(j)]) {
                ucb[nuc++] = j;
            }
        }
    }

    return {matches_t, ur_t, uc_t, nm_t};
}

} // namespace

// Source digest this binary was compiled from. The build passes it as
// -DTORCHMATCH_SOURCE_DIGEST=sha256_<hex>, and the Python loader reads the
// marked string before loading so stale binaries are never registered.
#ifndef TORCHMATCH_SOURCE_DIGEST
#define TORCHMATCH_SOURCE_DIGEST unstamped
#endif
#define TORCHMATCH_DIGEST_STR_(x) #x
#define TORCHMATCH_DIGEST_STR(x) TORCHMATCH_DIGEST_STR_(x)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used)) static const char
#else
__declspec(dllexport) extern const char
#endif
    torchmatch_assignment_cpu_source_digest[] =
        "torchmatch-source-digest:" TORCHMATCH_DIGEST_STR(TORCHMATCH_SOURCE_DIGEST);

STABLE_TORCH_LIBRARY_FRAGMENT(assignment, m) {
    m.def("jonker_dense(Tensor cost) -> Tensor");
    m.def("jonker_dense_batch(Tensor costs) -> Tensor");
    m.def("jonker_dense_batch_unpacked(Tensor costs) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
}

STABLE_TORCH_LIBRARY_IMPL(assignment, CPU, m) {
    m.impl("jonker_dense", TORCH_BOX(&jonker_dense_cpu));
    m.impl("jonker_dense_batch", TORCH_BOX(&jonker_dense_batch_cpu));
    m.impl("jonker_dense_batch_unpacked", TORCH_BOX(&jonker_dense_batch_unpacked_cpu));
}
