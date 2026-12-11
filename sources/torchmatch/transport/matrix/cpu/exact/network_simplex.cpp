// Bipartite network-simplex solver for exact discrete optimal transport.
//
// Solves the uncapacitated transportation LP on a compressed positive-support
// complete bipartite graph using Cunningham's strongly feasible spanning tree
// (thread/rev-thread preorder representation) and block-search pricing.

#include "network_simplex.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace torchmatch::transport::exact {

namespace {

constexpr double kBalanceTol = 1e-5;
constexpr double kPricingTol = 1e-12;
constexpr double kFlowTol = 1e-10;
constexpr int64_t kMinBlockSize = 25;

// Spanning-tree state for V = n + m + 1 nodes:
//   [0, n)         active supply nodes
//   [n, n + m)     active demand nodes
//   root = n + m   artificial root node
//
// Real arcs are indexed [0, n * m) with arc `a = i * m + j` directed i -> n + j.
// Artificial arcs are indexed [n * m, n * m + n + m):
//   M + i       directed i -> root   (pred_dir = +1)
//   M + n + j   directed root -> n+j (pred_dir = -1)
//
// Strong feasibility invariant: every tree arc with zero flow is oriented
// away from `root` (pred_dir == -1).
class BipartiteSimplex {
  public:
    BipartiteSimplex(int n, int m, const double *cost_data)
        : n_(n), m_(m), root_(n + m), num_nodes_(n + m + 1),
          num_arcs_(static_cast<int64_t>(n) * m), cost_(cost_data),
          parent_(num_nodes_, -1), pred_arc_(num_nodes_, -1), pred_dir_(num_nodes_, 0),
          thread_(num_nodes_, 0), rev_thread_(num_nodes_, 0), succ_num_(num_nodes_, 1),
          last_succ_(num_nodes_, 0), tree_flow_(num_nodes_, 0.0), pi_(num_nodes_, 0.0),
          in_tree_(static_cast<size_t>(num_arcs_), 0) {
        stem_.reserve(static_cast<size_t>(num_nodes_));
        old_arc_.reserve(static_cast<size_t>(num_nodes_));
        old_dir_.reserve(static_cast<size_t>(num_nodes_));
        old_flow_.reserve(static_cast<size_t>(num_nodes_));
        block_size_ =
            std::max(kMinBlockSize,
                     static_cast<int64_t>(std::sqrt(static_cast<double>(num_arcs_))));
        if (block_size_ > num_arcs_) {
            block_size_ = num_arcs_;
        }
    }

    bool init(const std::vector<double> &supply, const std::vector<double> &demand) {
        double max_abs_cost = 0.0;
        for (int64_t a = 0; a < num_arcs_; ++a) {
            const double c = cost_[a];
            if (!std::isfinite(c)) {
                return false;
            }
            max_abs_cost = std::max(max_abs_cost, std::fabs(c));
        }

        const double scale = std::max(1.0, max_abs_cost);
        art_cost_ = scale * static_cast<double>(n_ + m_) * 16.0;
        if (!std::isfinite(art_cost_)) {
            return false;
        }
        rc_tol_ = kPricingTol * scale;

        total_mass_ = 0.0;
        for (double s : supply) {
            total_mass_ += s;
        }

        // Initial artificial basis: every active node attaches directly to root.
        parent_[root_] = -1;
        pred_arc_[root_] = -1;
        pred_dir_[root_] = 0;
        pi_[root_] = 0.0;
        succ_num_[root_] = num_nodes_;
        last_succ_[root_] = n_ + m_ - 1;
        thread_[root_] = 0;
        rev_thread_[0] = root_;

        for (int u = 0; u < n_ + m_; ++u) {
            parent_[u] = root_;
            pred_arc_[u] = num_arcs_ + u;
            if (u < n_) {
                pred_dir_[u] = 1;
                tree_flow_[u] = supply[static_cast<size_t>(u)];
                pi_[u] = -art_cost_;
            } else {
                pred_dir_[u] = -1;
                tree_flow_[u] = demand[static_cast<size_t>(u - n_)];
                pi_[u] = art_cost_;
            }
            succ_num_[u] = 1;
            last_succ_[u] = u;
            const int nxt = (u + 1 < n_ + m_) ? (u + 1) : root_;
            thread_[u] = nxt;
            rev_thread_[nxt] = u;
        }
        return true;
    }

    SimplexStatus run(uint64_t max_iter) {
        uint64_t iter = 0;
        while (true) {
            const int64_t e_in = find_entering_arc();
            if (e_in < 0) {
                break;
            }
            if (iter >= max_iter) {
                return SimplexStatus::MaxIterReached;
            }
            ++iter;
            pivot(e_in);
        }

        // Reject if any artificial arc still carries positive residual flow.
        const double art_tol = kFlowTol * std::max(1.0, total_mass_);
        for (int u = 0; u < n_ + m_; ++u) {
            if (pred_arc_[u] >= num_arcs_ && tree_flow_[u] > art_tol) {
                return SimplexStatus::Infeasible;
            }
        }
        return SimplexStatus::Optimal;
    }

    void extract(int n_cols, const std::vector<int> &active_rows,
                 const std::vector<int> &active_cols, const double *orig_cost,
                 double *plan, double *u_out, double *v_out, double *total_cost) const {
        if (u_out != nullptr) {
            for (int i = 0; i < n_; ++i) {
                u_out[active_rows[static_cast<size_t>(i)]] = -pi_[i];
            }
        }
        if (v_out != nullptr) {
            for (int j = 0; j < m_; ++j) {
                v_out[active_cols[static_cast<size_t>(j)]] = pi_[n_ + j];
            }
        }
        double cost_sum = 0.0;
        for (int node = 0; node < n_ + m_; ++node) {
            const int64_t arc = pred_arc_[node];
            if (arc >= num_arcs_) {
                continue;
            }
            const double flow = tree_flow_[node];
            if (flow <= 0.0) {
                continue;
            }
            const int i = static_cast<int>(arc / m_);
            const int j = static_cast<int>(arc % m_);
            const int64_t idx =
                static_cast<int64_t>(active_rows[static_cast<size_t>(i)]) * n_cols +
                active_cols[static_cast<size_t>(j)];
            plan[idx] = flow;
            cost_sum += flow * orig_cost[idx];
        }
        if (total_cost != nullptr) {
            *total_cost = cost_sum;
        }
    }

  private:
    // Block-search pricing over all real arcs (cyclic scan).
    int64_t find_entering_arc() {
        int64_t scanned = 0;
        int64_t a = next_arc_;
        while (scanned < num_arcs_) {
            const int64_t limit = std::min(block_size_, num_arcs_ - scanned);
            int64_t best_arc = -1;
            double best_rc = -rc_tol_;

            for (int64_t step = 0; step < limit; ++step) {
                if (!in_tree_[static_cast<size_t>(a)]) {
                    const int i = static_cast<int>(a / m_);
                    const int j = static_cast<int>(a % m_);
                    const double rc = cost_[a] + pi_[i] - pi_[n_ + j];
                    if (rc < best_rc) {
                        best_rc = rc;
                        best_arc = a;
                    }
                }
                if (++a == num_arcs_) {
                    a = 0;
                }
            }
            scanned += limit;
            if (best_arc >= 0) {
                next_arc_ = a;
                return best_arc;
            }
        }
        return -1;
    }

    // Lowest common ancestor of `u` and `v` in the spanning tree.
    int find_join(int u, int v) const {
        while (u != v) {
            if (succ_num_[u] < succ_num_[v]) {
                u = parent_[u];
            } else {
                v = parent_[v];
            }
        }
        return u;
    }

    void pivot(int64_t e_in) {
        const int src_in = static_cast<int>(e_in / m_);
        const int tgt_in = n_ + static_cast<int>(e_in % m_);
        const int join = find_join(src_in, tgt_in);

        // Select leaving arc using Cunningham's strong-feasibility rule:
        //   - On the target side (tgt_in -> join), backward arcs have pred_dir == -1;
        //     pick the first minimum closest to tgt_in (strict `<`).
        //   - On the source side (src_in -> join), backward arcs have pred_dir == +1;
        //     pick the last minimum closest to join (`<=`), which also breaks
        //     positive-delta ties in favor of the source side.
        double delta = std::numeric_limits<double>::infinity();
        int out_node = -1;
        bool out_on_src_side = false;

        for (int w = tgt_in; w != join; w = parent_[w]) {
            if (pred_dir_[w] == -1 && tree_flow_[w] < delta) {
                delta = tree_flow_[w];
                out_node = w;
                out_on_src_side = false;
            }
        }
        for (int w = src_in; w != join; w = parent_[w]) {
            if (pred_dir_[w] == 1 && tree_flow_[w] <= delta) {
                delta = tree_flow_[w];
                out_node = w;
                out_on_src_side = true;
            }
        }

        // Update flow along the fundamental cycle.
        if (delta > 0.0) {
            for (int w = src_in; w != join; w = parent_[w]) {
                tree_flow_[w] -= pred_dir_[w] * delta;
                if (tree_flow_[w] < 0.0) {
                    tree_flow_[w] = 0.0;
                }
            }
            for (int w = tgt_in; w != join; w = parent_[w]) {
                tree_flow_[w] += pred_dir_[w] * delta;
                if (tree_flow_[w] < 0.0) {
                    tree_flow_[w] = 0.0;
                }
            }
        }

        const int64_t leaving_arc = pred_arc_[out_node];
        if (leaving_arc < num_arcs_) {
            in_tree_[static_cast<size_t>(leaving_arc)] = 0;
        }
        in_tree_[static_cast<size_t>(e_in)] = 1;

        const int u_in = out_on_src_side ? src_in : tgt_in;
        const int v_in = out_on_src_side ? tgt_in : src_in;
        const int8_t new_dir = out_on_src_side ? 1 : -1;

        // 1. Detach the subtree rooted at `out_node` from its current parent.
        const int old_parent = parent_[out_node];
        const int sub_size = succ_num_[out_node];
        const int prev_of_out = rev_thread_[out_node];
        const int old_tail = last_succ_[out_node];
        const int after_out = thread_[old_tail];

        // Excise [out_node .. old_tail] from the main preorder ring and close
        // it into its own self-contained ring so spine reversal cannot touch
        // nodes outside the detached subtree.
        thread_[prev_of_out] = after_out;
        rev_thread_[after_out] = prev_of_out;
        thread_[old_tail] = out_node;
        rev_thread_[out_node] = old_tail;

        for (int w = old_parent; w != -1; w = parent_[w]) {
            succ_num_[w] -= sub_size;
            if (last_succ_[w] == old_tail) {
                last_succ_[w] = prev_of_out;
            }
        }

        // 2. Re-root the detached subtree at `u_in` by reversing the spine
        //    u_in -> ... -> out_node.
        if (u_in != out_node) {
            stem_.clear();
            old_arc_.clear();
            old_dir_.clear();
            old_flow_.clear();
            for (int w = u_in;; w = parent_[w]) {
                stem_.push_back(w);
                if (w == out_node) {
                    break;
                }
                old_arc_.push_back(pred_arc_[w]);
                old_dir_.push_back(pred_dir_[w]);
                old_flow_.push_back(tree_flow_[w]);
            }

            const size_t k = stem_.size();
            // Detach each spine node from its parent inside the subtree so
            // stem_[0..k-1] become disjoint preorder blocks.
            for (size_t r = 0; r + 1 < k; ++r) {
                const int s = stem_[r];
                const int p = rev_thread_[s];
                const int tail_s = last_succ_[s];
                const int nxt = thread_[tail_s];
                thread_[p] = nxt;
                rev_thread_[nxt] = p;
                const int sz_s = succ_num_[s];
                for (size_t q = r + 1; q < k; ++q) {
                    const int anc = stem_[q];
                    succ_num_[anc] -= sz_s;
                    if (last_succ_[anc] == tail_s) {
                        last_succ_[anc] = p;
                    }
                }
            }

            // Reconnect the blocks in reversed parent order: s_0 -> s_1 -> ... ->
            // s_{k-1}.
            for (size_t r = 0; r + 1 < k; ++r) {
                const int s_cur = stem_[r];
                const int s_nxt = stem_[r + 1];
                const int tail_cur = last_succ_[s_cur];
                thread_[tail_cur] = s_nxt;
                rev_thread_[s_nxt] = tail_cur;
                parent_[s_nxt] = s_cur;
                pred_arc_[s_nxt] = old_arc_[r];
                pred_dir_[s_nxt] = static_cast<int8_t>(-old_dir_[r]);
                tree_flow_[s_nxt] = old_flow_[r];
            }

            for (size_t r = k - 1; r > 0; --r) {
                const int s_parent = stem_[r - 1];
                const int s_child = stem_[r];
                succ_num_[s_parent] += succ_num_[s_child];
                last_succ_[s_parent] = last_succ_[s_child];
            }
        }

        // 3. Attach the re-rooted subtree as the first child of `v_in`.
        parent_[u_in] = v_in;
        pred_arc_[u_in] = e_in;
        pred_dir_[u_in] = new_dir;
        tree_flow_[u_in] = delta;

        const int new_tail = last_succ_[u_in];
        const int after_vin = thread_[v_in];
        thread_[v_in] = u_in;
        rev_thread_[u_in] = v_in;
        thread_[new_tail] = after_vin;
        rev_thread_[after_vin] = new_tail;

        for (int w = v_in; w != -1; w = parent_[w]) {
            succ_num_[w] += sub_size;
            if (last_succ_[w] == v_in) {
                last_succ_[w] = new_tail;
            }
        }

        // 4. Shift dual potentials uniformly across the re-rooted subtree.
        const double c_in = cost_[e_in];
        const double target_pi =
            (new_dir == 1) ? (pi_[v_in] - c_in) : (pi_[v_in] + c_in);
        const double pi_delta = target_pi - pi_[u_in];
        for (int x = u_in;; x = thread_[x]) {
            pi_[x] += pi_delta;
            if (x == new_tail) {
                break;
            }
        }
    }

    int n_;
    int m_;
    int root_;
    int num_nodes_;
    int64_t num_arcs_;
    const double *cost_;
    double art_cost_ = 0.0;
    double rc_tol_ = 0.0;
    double total_mass_ = 0.0;
    int64_t block_size_ = 0;
    int64_t next_arc_ = 0;

    std::vector<int> parent_;
    std::vector<int64_t> pred_arc_;
    std::vector<int8_t> pred_dir_;
    std::vector<int> thread_;
    std::vector<int> rev_thread_;
    std::vector<int> succ_num_;
    std::vector<int> last_succ_;
    std::vector<double> tree_flow_;
    std::vector<double> pi_;
    std::vector<uint8_t> in_tree_;

    // Reusable scratch for spine reversal.
    std::vector<int> stem_;
    std::vector<int64_t> old_arc_;
    std::vector<int8_t> old_dir_;
    std::vector<double> old_flow_;
};

} // namespace

SimplexStatus solve_transport(int n_rows, int n_cols, const double *supply,
                              const double *demand, const double *cost, double *plan,
                              double *u, double *v, double *total_cost,
                              uint64_t max_iter) {
    if (n_rows < 0 || n_cols < 0) {
        return SimplexStatus::Infeasible;
    }

    std::fill_n(plan, static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols), 0.0);
    if (u != nullptr) {
        std::fill_n(u, static_cast<size_t>(n_rows), 0.0);
    }
    if (v != nullptr) {
        std::fill_n(v, static_cast<size_t>(n_cols), 0.0);
    }
    if (total_cost != nullptr) {
        *total_cost = 0.0;
    }

    std::vector<int> active_rows;
    std::vector<double> active_supply;
    active_rows.reserve(static_cast<size_t>(n_rows));
    active_supply.reserve(static_cast<size_t>(n_rows));
    double sum_supply = 0.0;
    for (int i = 0; i < n_rows; ++i) {
        const double val = supply[i];
        if (!std::isfinite(val) || val < 0.0) {
            return SimplexStatus::Infeasible;
        }
        if (val > 0.0) {
            active_rows.push_back(i);
            active_supply.push_back(val);
            sum_supply += val;
        }
    }

    std::vector<int> active_cols;
    std::vector<double> active_demand;
    active_cols.reserve(static_cast<size_t>(n_cols));
    active_demand.reserve(static_cast<size_t>(n_cols));
    double sum_demand = 0.0;
    for (int j = 0; j < n_cols; ++j) {
        const double val = demand[j];
        if (!std::isfinite(val) || val < 0.0) {
            return SimplexStatus::Infeasible;
        }
        if (val > 0.0) {
            active_cols.push_back(j);
            active_demand.push_back(val);
            sum_demand += val;
        }
    }

    const int n = static_cast<int>(active_rows.size());
    const int m = static_cast<int>(active_cols.size());
    if (n == 0 && m == 0) {
        return SimplexStatus::Optimal;
    }
    if (n == 0 || m == 0) {
        return SimplexStatus::Infeasible;
    }

    const double mass_diff = sum_supply - sum_demand;
    const double max_mass = std::max(sum_supply, sum_demand);
    if (std::fabs(mass_diff) > kBalanceTol * max_mass) {
        return SimplexStatus::Infeasible;
    }
    if (mass_diff != 0.0) {
        const double scale = sum_supply / sum_demand;
        double rescaled_demand = 0.0;
        for (double &d : active_demand) {
            d *= scale;
            rescaled_demand += d;
        }
        auto max_it = std::max_element(active_demand.begin(), active_demand.end());
        *max_it += sum_supply - rescaled_demand;
        if (*max_it <= 0.0) {
            return SimplexStatus::Infeasible;
        }
    }

    const bool full_support = (n == n_rows && m == n_cols);
    std::vector<double> compressed_cost;
    const double *cost_data = cost;
    if (!full_support) {
        compressed_cost.resize(static_cast<size_t>(n) * static_cast<size_t>(m));
        for (int i = 0; i < n; ++i) {
            const double *src_row =
                cost +
                static_cast<int64_t>(active_rows[static_cast<size_t>(i)]) * n_cols;
            double *dst_row = compressed_cost.data() + static_cast<int64_t>(i) * m;
            for (int j = 0; j < m; ++j) {
                dst_row[j] = src_row[active_cols[static_cast<size_t>(j)]];
            }
        }
        cost_data = compressed_cost.data();
    }

    BipartiteSimplex solver(n, m, cost_data);
    if (!solver.init(active_supply, active_demand)) {
        return SimplexStatus::Infeasible;
    }

    const SimplexStatus status = solver.run(max_iter);
    if (status == SimplexStatus::Optimal || status == SimplexStatus::MaxIterReached) {
        solver.extract(n_cols, active_rows, active_cols, cost, plan, u, v, total_cost);
    }
    return status;
}

} // namespace torchmatch::transport::exact
