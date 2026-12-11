// Flat row-major Jonker-Volgenant shortest-augmenting-path solver.
//
// Operates on a contiguous (n, stride) cost buffer in float32 or float64,
// optionally accelerating float64 distance initialization with AVX2.
#pragma once

#include "simd.h"

#ifdef TORCHMATCH_AVX2
#include "jonker_dense_avx2.h"
#endif

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace match_jonker::detail::flat {

template <typename scalar_t>
inline void init_row_distances(uint32_t n, const scalar_t *row,
                               const scalar_t *col_dual, scalar_t *dist,
                               int32_t start_row, int32_t *pred) {
#ifdef TORCHMATCH_AVX2
    if constexpr (std::is_same_v<scalar_t, double>) {
        if (__builtin_cpu_supports("avx2")) {
            init_distances_avx2(n, row, col_dual, dist, start_row, pred);
            return;
        }
    }
#endif
    for (uint32_t j = 0; j < n; ++j) {
        dist[j] = row[j] - col_dual[j];
        pred[j] = start_row;
    }
}

// Partition cols[lo..n) so every column achieving the minimum distance sits
// in cols[lo..hi), returning the new `hi`.
template <typename scalar_t>
inline uint32_t find_minimum_columns(uint32_t n, uint32_t lo, const scalar_t *dist,
                                     int32_t *cols) {
    uint32_t hi = lo + 1;
    scalar_t best = dist[cols[lo]];
    for (uint32_t k = hi; k < n; ++k) {
        const int32_t j = cols[k];
        if (dist[j] <= best) {
            if (dist[j] < best) {
                hi = lo;
                best = dist[j];
            }
            cols[k] = cols[hi];
            cols[hi++] = j;
        }
    }
    return hi;
}

// Expand every tight column in cols[lo..hi) and relax remaining columns in
// cols[hi..n). Returns an unmatched sink column if one becomes tight, else -1.
// Only commits the advanced `lo`/`hi` bounds when no sink is found, keeping
// `cols[lo]` pointing at a column with the current shortest-path distance so
// the caller can read `min_dist = dist[cols[lo]]` for the dual update.
template <typename scalar_t>
inline int32_t scan_tight_columns(uint32_t n, const scalar_t *cost, uint32_t stride,
                                  uint32_t &lo, uint32_t &hi, scalar_t *dist,
                                  int32_t *cols, int32_t *pred,
                                  const int32_t *col_to_row, const scalar_t *col_dual) {
    uint32_t scan_lo = lo;
    uint32_t scan_hi = hi;
    while (scan_lo != scan_hi) {
        const int32_t cur_col = cols[scan_lo++];
        const int32_t row_idx = col_to_row[cur_col];
        const scalar_t min_dist = dist[cur_col];
        const scalar_t *row_ptr = cost + static_cast<size_t>(row_idx) * stride;
        const scalar_t row_dual = row_ptr[cur_col] - col_dual[cur_col] - min_dist;
        for (uint32_t k = scan_hi; k < n; ++k) {
            const int32_t j = cols[k];
            const scalar_t reduced = row_ptr[j] - col_dual[j] - row_dual;
            if (reduced < dist[j]) {
                dist[j] = reduced;
                pred[j] = row_idx;
                if (reduced == min_dist) {
                    if (col_to_row[j] < 0) {
                        return j;
                    }
                    cols[k] = cols[scan_hi];
                    cols[scan_hi++] = j;
                }
            }
        }
    }
    lo = scan_lo;
    hi = scan_hi;
    return -1;
}

// Run Dijkstra shortest-augmenting-path search from `start_row`, updating
// column duals over settled columns and returning the sink column index.
template <typename scalar_t>
inline int32_t find_augmenting_path(uint32_t n, const scalar_t *cost, uint32_t stride,
                                    int32_t start_row, const int32_t *col_to_row,
                                    scalar_t *col_dual, int32_t *pred, int32_t *cols,
                                    scalar_t *dist) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t n_settled = 0;
    int32_t sink = -1;
    const scalar_t *row_ptr = cost + static_cast<size_t>(start_row) * stride;

    for (uint32_t j = 0; j < n; ++j) {
        cols[j] = static_cast<int32_t>(j);
    }
    init_row_distances<scalar_t>(n, row_ptr, col_dual, dist, start_row, pred);

    while (sink < 0) {
        if (lo == hi) {
            n_settled = lo;
            hi = find_minimum_columns<scalar_t>(n, lo, dist, cols);
            for (uint32_t k = lo; k < hi; ++k) {
                if (col_to_row[cols[k]] < 0) {
                    sink = cols[k];
                }
            }
        }
        if (sink < 0) {
            sink = scan_tight_columns<scalar_t>(n, cost, stride, lo, hi, dist, cols,
                                                pred, col_to_row, col_dual);
        }
    }

    const scalar_t min_dist = dist[cols[lo]];
    for (uint32_t k = 0; k < n_settled; ++k) {
        const int32_t j = cols[k];
        col_dual[j] += dist[j] - min_dist;
    }
    return sink;
}

// Phase 1: column reduction and reduction transfer. Returns the count of
// unmatched rows written into `free_rows`.
template <typename scalar_t>
inline int32_t column_reduction_and_transfer(uint32_t n, const scalar_t *cost,
                                             uint32_t stride, int32_t *free_rows,
                                             int32_t *row_to_col, int32_t *col_to_row,
                                             scalar_t *col_dual, uint8_t *unique_row) {
    const scalar_t kMaxCost = std::numeric_limits<scalar_t>::max();
    std::fill_n(unique_row, n, uint8_t{1});
    std::fill_n(row_to_col, n, int32_t{-1});
    std::fill_n(col_dual, n, kMaxCost);
    std::fill_n(col_to_row, n, int32_t{0});

    for (uint32_t i = 0; i < n; ++i) {
        const scalar_t *row = cost + static_cast<size_t>(i) * stride;
        for (uint32_t j = 0; j < n; ++j) {
            if (row[j] < col_dual[j]) {
                col_dual[j] = row[j];
                col_to_row[j] = static_cast<int32_t>(i);
            }
        }
    }

    for (int32_t j = static_cast<int32_t>(n) - 1; j >= 0; --j) {
        const int32_t i = col_to_row[j];
        if (row_to_col[i] < 0) {
            row_to_col[i] = j;
        } else {
            unique_row[i] = 0;
            col_to_row[j] = -1;
        }
    }

    int32_t n_free = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (row_to_col[i] < 0) {
            free_rows[n_free++] = static_cast<int32_t>(i);
        } else if (unique_row[i]) {
            const int32_t matched_col = row_to_col[i];
            scalar_t second_min = kMaxCost;
            const scalar_t *row = cost + static_cast<size_t>(i) * stride;
            for (uint32_t j = 0; j < n; ++j) {
                if (j == static_cast<uint32_t>(matched_col)) {
                    continue;
                }
                const scalar_t reduced = row[j] - col_dual[j];
                if (reduced < second_min) {
                    second_min = reduced;
                }
            }
            col_dual[matched_col] -= second_min;
        }
    }
    return n_free;
}

// Phase 2: one pass of augmenting row reduction over `free_rows[0..n_free)`.
template <typename scalar_t>
inline int32_t augmenting_row_reduction(uint32_t n, const scalar_t *cost,
                                        uint32_t stride, uint32_t n_free,
                                        int32_t *free_rows, int32_t *row_to_col,
                                        int32_t *col_to_row, scalar_t *col_dual) {
    const scalar_t kMaxCost = std::numeric_limits<scalar_t>::max();
    uint32_t cursor = 0;
    int32_t next_free = 0;
    uint32_t steps = 0;

    while (cursor < n_free) {
        ++steps;
        const int32_t row_idx = free_rows[cursor++];
        const scalar_t *row = cost + static_cast<size_t>(row_idx) * stride;

        int32_t j_best = 0;
        int32_t j_second = -1;
        scalar_t v_best = row[0] - col_dual[0];
        scalar_t v_second = kMaxCost;
        for (uint32_t j = 1; j < n; ++j) {
            const scalar_t reduced = row[j] - col_dual[j];
            if (reduced < v_second) {
                if (reduced >= v_best) {
                    v_second = reduced;
                    j_second = static_cast<int32_t>(j);
                } else {
                    v_second = v_best;
                    v_best = reduced;
                    j_second = j_best;
                    j_best = static_cast<int32_t>(j);
                }
            }
        }

        int32_t prev_owner = col_to_row[j_best];
        const scalar_t updated_dual = col_dual[j_best] - (v_second - v_best);
        const bool dual_lowered = updated_dual < col_dual[j_best];

        if (steps < cursor * n) {
            if (dual_lowered) {
                col_dual[j_best] = updated_dual;
            } else if (prev_owner >= 0 && j_second >= 0) {
                j_best = j_second;
                prev_owner = col_to_row[j_second];
            }
            if (prev_owner >= 0) {
                if (dual_lowered) {
                    free_rows[--cursor] = prev_owner;
                } else {
                    free_rows[next_free++] = prev_owner;
                }
            }
        } else if (prev_owner >= 0) {
            free_rows[next_free++] = prev_owner;
        }

        row_to_col[row_idx] = j_best;
        col_to_row[j_best] = row_idx;
    }
    return next_free;
}

// Phase 3: shortest-augmenting-path completion for all remaining free rows.
template <typename scalar_t>
inline void
augment_free_rows(uint32_t n, const scalar_t *cost, uint32_t stride, uint32_t n_free,
                  const int32_t *free_rows, int32_t *row_to_col, int32_t *col_to_row,
                  scalar_t *col_dual, int32_t *pred, int32_t *cols, scalar_t *dist) {
    for (uint32_t f = 0; f < n_free; ++f) {
        const int32_t start_row = free_rows[f];
        int32_t j = find_augmenting_path<scalar_t>(
            n, cost, stride, start_row, col_to_row, col_dual, pred, cols, dist);
        int32_t i = -1;
        uint32_t hops = 0;
        do {
            i = pred[j];
            col_to_row[j] = i;
            const int32_t prev_col = row_to_col[i];
            row_to_col[i] = j;
            j = prev_col;
            if (++hops >= n) {
                break;
            }
        } while (i != start_row);
    }
}

template <typename scalar_t>
inline void solve_square_flat(uint32_t n, const scalar_t *cost, uint32_t stride,
                              int32_t *row_to_col, int32_t *col_to_row,
                              uint8_t *unique_row, int32_t *free_rows,
                              scalar_t *col_dual, int32_t *pred, int32_t *cols,
                              scalar_t *dist) {
    int32_t n_free = column_reduction_and_transfer<scalar_t>(
        n, cost, stride, free_rows, row_to_col, col_to_row, col_dual, unique_row);
    for (int pass = 0; pass < 2 && n_free > 0; ++pass) {
        n_free = augmenting_row_reduction<scalar_t>(
            n, cost, stride, static_cast<uint32_t>(n_free), free_rows, row_to_col,
            col_to_row, col_dual);
    }
    if (n_free > 0) {
        augment_free_rows<scalar_t>(n, cost, stride, static_cast<uint32_t>(n_free),
                                    free_rows, row_to_col, col_to_row, col_dual, pred,
                                    cols, dist);
    }
}

} // namespace match_jonker::detail::flat
