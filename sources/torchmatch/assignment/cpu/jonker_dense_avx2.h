// AVX2 row-distance initialization for the flat Jonker-Volgenant solver.
// Compiled only when simd.h selects the AVX2 paths.
#pragma once

#include "simd.h"
#ifdef TORCHMATCH_AVX2

#include <cstdint>
#include <immintrin.h>

namespace match_jonker::detail::flat {

// Initialize shortest-path distances `dist[j] = row[j] - col_dual[j]` and
// predecessor `pred[j] = start_row` for j in [0, n).
inline void init_distances_avx2(uint32_t n, const double *row, const double *col_dual,
                                double *dist, int32_t start_row, int32_t *pred) {
    uint32_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const __m256d r4 = _mm256_loadu_pd(row + j);
        const __m256d v4 = _mm256_loadu_pd(col_dual + j);
        _mm256_storeu_pd(dist + j, _mm256_sub_pd(r4, v4));
        pred[j] = start_row;
        pred[j + 1] = start_row;
        pred[j + 2] = start_row;
        pred[j + 3] = start_row;
    }
    for (; j < n; ++j) {
        dist[j] = row[j] - col_dual[j];
        pred[j] = start_row;
    }
}

} // namespace match_jonker::detail::flat
#endif // TORCHMATCH_AVX2
