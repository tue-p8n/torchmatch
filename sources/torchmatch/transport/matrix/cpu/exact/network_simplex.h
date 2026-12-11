// Bipartite network-simplex solver for exact optimal transport (EMD).
#pragma once

#include <cstdint>

namespace torchmatch::transport::exact {

enum class SimplexStatus : int {
    Infeasible = 0,
    Optimal = 1,
    Unbounded = 2,
    MaxIterReached = 3,
};

// Solve the balanced bipartite transportation LP:
//   minimize   sum_{i,j} cost[i * n_cols + j] * plan[i * n_cols + j]
//   subject to sum_j plan[i, j] = supply[i], sum_i plan[i, j] = demand[j],
//              plan[i, j] >= 0.
//
// `plan` must point to an n_rows * n_cols row-major buffer. `u` (n_rows),
// `v` (n_cols), and `total_cost` are optional and may be nullptr.
SimplexStatus solve_transport(int n_rows, int n_cols, const double *supply,
                              const double *demand, const double *cost, double *plan,
                              double *u, double *v, double *total_cost,
                              uint64_t max_iter);

} // namespace torchmatch::transport::exact
