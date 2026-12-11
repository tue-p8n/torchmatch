// Flat-layout square Jonker-Volgenant solver entry points.

#include "jonker_dense_core.h"
#include "jonker_dense_flat.h"

#include <cstdint>
#include <vector>

namespace match_jonker::detail {

namespace {

template <typename scalar_t>
int solve_square_impl(const scalar_t *cost_flat, int n, int64_t *row_to_col,
                      int64_t *col_to_row) {
    if (n <= 0) {
        return 0;
    }

    static thread_local std::vector<int32_t> tl_row_to_col, tl_col_to_row, tl_free,
        tl_pred, tl_cols;
    static thread_local std::vector<scalar_t> tl_col_dual, tl_dist;
    static thread_local std::vector<uint8_t> tl_unique;

    auto ensure_size = [n](auto &buf) {
        if (static_cast<int>(buf.size()) < n) {
            buf.resize(static_cast<size_t>(n));
        }
    };
    ensure_size(tl_row_to_col);
    ensure_size(tl_col_to_row);
    ensure_size(tl_free);
    ensure_size(tl_pred);
    ensure_size(tl_cols);
    ensure_size(tl_dist);
    ensure_size(tl_col_dual);
    ensure_size(tl_unique);

    flat::solve_square_flat<scalar_t>(
        static_cast<uint32_t>(n), cost_flat, static_cast<uint32_t>(n),
        tl_row_to_col.data(), tl_col_to_row.data(), tl_unique.data(), tl_free.data(),
        tl_col_dual.data(), tl_pred.data(), tl_cols.data(), tl_dist.data());

    for (int i = 0; i < n; ++i) {
        row_to_col[i] = static_cast<int64_t>(tl_row_to_col[static_cast<size_t>(i)]);
    }
    for (int j = 0; j < n; ++j) {
        col_to_row[j] = static_cast<int64_t>(tl_col_to_row[static_cast<size_t>(j)]);
    }
    return 0;
}

} // namespace

int jonker_dense_solve_square(const double *cost_flat, int n, int64_t *row_to_col,
                              int64_t *col_to_row) {
    return solve_square_impl<double>(cost_flat, n, row_to_col, col_to_row);
}

int jonker_dense_solve_square_f32(const float *cost_flat, int n, int64_t *row_to_col,
                                  int64_t *col_to_row) {
    return solve_square_impl<float>(cost_flat, n, row_to_col, col_to_row);
}

} // namespace match_jonker::detail
