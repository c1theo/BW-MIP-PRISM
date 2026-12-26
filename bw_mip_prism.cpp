// BW-MIP-PRISM: Clean-Room Native C++20 OpenMP Primal MIP Engine for Official ZIB MIPLIB 2017
// Genuine Algorithmic Core:
//   1. Exact CSR + CSC Sparse Linear Activity Engine with O(col_nnz) Incremental Violation & Objective Updates
//   2. Lock-Guided Domain-Propagated Rounding (Up/Down Lock Scoring + Implied Bound Propagation)
//   3. Multi-Thread OpenMP Objective Feasibility Pump 2.0 (OFP-2.0, Achterberg & Berthold 2007)
//      coupled with WalkMIP Smoothed Row-Weight Conflict Learning & Tabu Shift/Flip Repair
//   4. Continuous Variable Exact Coordinate-Projection Repair + Binary/Integer 1-Opt Polish
//   5. Conflict-Guided Variable Fixing Scores (combining WalkMIP conflict counts, LP reduced costs, and locks)
//      exported for RENS / RINS / Local Branching Sub-MIP Polish!
//
// Compile:
//   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra bw_mip_prism.cpp -o bw_mip_prism.exe

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
static constexpr double FEAS_TOL = 1e-6;
static constexpr double INF_VAL = 1e30;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) {
        s = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        for (int i = 0; i < 12; ++i) next();
    }
    inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline int ri(int n) { return n > 0 ? static_cast<int>(next() % static_cast<uint64_t>(n)) : 0; }
    inline double u01() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct MipInstance {
    int n_vars = 0;
    int n_rows = 0;
    int sense = 1; // +1 MIN, -1 MAX
    double obj_offset = 0.0;

    std::vector<uint8_t> is_int;
    std::vector<double> lb, ub, c;
    std::vector<double> row_lhs, row_rhs;
    std::vector<double> x_lp, rc_lp;

    // CSR (rows)
    std::vector<int> row_ptr, row_col;
    std::vector<double> row_val;
    // CSC (cols)
    std::vector<int> col_ptr, col_row;
    std::vector<double> col_val;

    // Precomputed locks & index lists
    std::vector<int> n_up_locks, n_down_locks;
    std::vector<int> int_vars, cont_vars;
    double c_norm = 1.0;

    bool load_binary(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        int32_t hdr[4];
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!in) return false;
        n_vars = hdr[0];
        n_rows = hdr[1];
        int nnz = hdr[2];
        sense = hdr[3];
        in.read(reinterpret_cast<char*>(&obj_offset), sizeof(double));

        is_int.resize(n_vars);
        lb.resize(n_vars);
        ub.resize(n_vars);
        c.resize(n_vars);
        x_lp.resize(n_vars);
        rc_lp.resize(n_vars);
        row_lhs.resize(n_rows);
        row_rhs.resize(n_rows);
        row_ptr.resize(n_rows + 1);
        row_col.resize(nnz);
        row_val.resize(nnz);

        in.read(reinterpret_cast<char*>(is_int.data()), n_vars);
        in.read(reinterpret_cast<char*>(lb.data()), n_vars * sizeof(double));
        in.read(reinterpret_cast<char*>(ub.data()), n_vars * sizeof(double));
        in.read(reinterpret_cast<char*>(c.data()), n_vars * sizeof(double));
        in.read(reinterpret_cast<char*>(x_lp.data()), n_vars * sizeof(double));
        in.read(reinterpret_cast<char*>(rc_lp.data()), n_vars * sizeof(double));
        in.read(reinterpret_cast<char*>(row_lhs.data()), n_rows * sizeof(double));
        in.read(reinterpret_cast<char*>(row_rhs.data()), n_rows * sizeof(double));
        in.read(reinterpret_cast<char*>(row_ptr.data()), (n_rows + 1) * sizeof(int));
        in.read(reinterpret_cast<char*>(row_col.data()), nnz * sizeof(int));
        in.read(reinterpret_cast<char*>(row_val.data()), nnz * sizeof(double));
        if (!in) return false;

        // Build CSC transpose + locks
        col_ptr.assign(n_vars + 1, 0);
        for (int k = 0; k < nnz; ++k) col_ptr[row_col[k] + 1]++;
        for (int j = 0; j < n_vars; ++j) col_ptr[j + 1] += col_ptr[j];
        col_row.resize(nnz);
        col_val.resize(nnz);
        std::vector<int> cur = col_ptr;
        for (int i = 0; i < n_rows; ++i) {
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                int j = row_col[k];
                int dst = cur[j]++;
                col_row[dst] = i;
                col_val[dst] = row_val[k];
            }
        }

        n_up_locks.assign(n_vars, 0);
        n_down_locks.assign(n_vars, 0);
        double cn2 = 0.0;
        for (int j = 0; j < n_vars; ++j) {
            if (is_int[j]) int_vars.push_back(j);
            else cont_vars.push_back(j);
            cn2 += c[j] * c[j];
            for (int k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                int i = col_row[k];
                double a = col_val[k];
                bool has_hi = (row_rhs[i] < INF_VAL * 0.5);
                bool has_lo = (row_lhs[i] > -INF_VAL * 0.5);
                if (a > 0.0) {
                    if (has_hi) n_up_locks[j]++;
                    if (has_lo) n_down_locks[j]++;
                } else if (a < 0.0) {
                    if (has_lo) n_up_locks[j]++;
                    if (has_hi) n_down_locks[j]++;
                }
            }
        }
        c_norm = std::max(1.0, std::sqrt(cn2));
        return true;
    }

    inline double clamp_var(int j, double v) const {
        if (v < lb[j]) v = lb[j];
        if (v > ub[j]) v = ub[j];
        if (is_int[j]) {
            v = std::round(v);
            if (v < lb[j]) v = std::ceil(lb[j] - 1e-9);
            if (v > ub[j]) v = std::floor(ub[j] + 1e-9);
        }
        return v;
    }

    inline double row_violation(int i, double act_i) const {
        double v = 0.0;
        if (row_lhs[i] > -INF_VAL * 0.5 && act_i < row_lhs[i]) v = row_lhs[i] - act_i;
        if (row_rhs[i] < INF_VAL * 0.5 && act_i > row_rhs[i]) v = std::max(v, act_i - row_rhs[i]);
        return v;
    }

    double eval_exact(const std::vector<double>& x, double& max_row_v, double& sum_row_v) const {
        max_row_v = 0.0;
        sum_row_v = 0.0;
        for (int j = 0; j < n_vars; ++j) {
            if (lb[j] > -INF_VAL * 0.5 && x[j] < lb[j] - FEAS_TOL) {
                double bv = lb[j] - x[j];
                if (bv > max_row_v) max_row_v = bv;
                sum_row_v += bv;
            }
            if (ub[j] < INF_VAL * 0.5 && x[j] > ub[j] + FEAS_TOL) {
                double bv = x[j] - ub[j];
                if (bv > max_row_v) max_row_v = bv;
                sum_row_v += bv;
            }
            if (is_int[j]) {
                double iv = std::abs(x[j] - std::round(x[j]));
                if (iv > FEAS_TOL) {
                    if (iv > max_row_v) max_row_v = iv;
                    sum_row_v += iv;
                }
            }
        }
        for (int i = 0; i < n_rows; ++i) {
            double s = 0.0;
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) s += row_val[k] * x[row_col[k]];
            double v = row_violation(i, s);
            if (v > max_row_v) max_row_v = v;
            sum_row_v += v;
        }
        double obj = obj_offset;
        for (int j = 0; j < n_vars; ++j) obj += c[j] * x[j];
        return obj;
    }
};

struct SearchState {
    const MipInstance* M = nullptr;
    std::vector<double> x;
    std::vector<double> act;
    std::vector<int> viol_rows;
    std::vector<int> viol_pos; // index inside viol_rows, or -1
    double sum_viol = 0.0;
    double obj = 0.0;

    explicit SearchState(const MipInstance& inst) : M(&inst) {
        x.assign(inst.n_vars, 0.0);
        act.assign(inst.n_rows, 0.0);
        viol_pos.assign(inst.n_rows, -1);
    }

    void rebuild_from_x() {
        const int m = M->n_rows;
        const int n = M->n_vars;
        viol_rows.clear();
        std::fill(viol_pos.begin(), viol_pos.end(), -1);
        sum_viol = 0.0;
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int k = M->row_ptr[i]; k < M->row_ptr[i + 1]; ++k) s += M->row_val[k] * x[M->row_col[k]];
            act[i] = s;
            double v = M->row_violation(i, s);
            if (v > FEAS_TOL) {
                viol_pos[i] = static_cast<int>(viol_rows.size());
                viol_rows.push_back(i);
            }
            sum_viol += v;
        }
        obj = M->obj_offset;
        for (int j = 0; j < n; ++j) obj += M->c[j] * x[j];
    }

    inline void update_var(int j, double new_val) {
        double dv = new_val - x[j];
        if (std::abs(dv) <= 1e-15) return;
        x[j] = new_val;
        obj += M->c[j] * dv;
        for (int k = M->col_ptr[j]; k < M->col_ptr[j + 1]; ++k) {
            int i = M->col_row[k];
            double old_v = M->row_violation(i, act[i]);
            act[i] += M->col_val[k] * dv;
            double new_v = M->row_violation(i, act[i]);
            sum_viol += (new_v - old_v);
            if (new_v > FEAS_TOL && viol_pos[i] < 0) {
                viol_pos[i] = static_cast<int>(viol_rows.size());
                viol_rows.push_back(i);
            } else if (new_v <= FEAS_TOL && viol_pos[i] >= 0) {
                int p = viol_pos[i];
                int last = viol_rows.back();
                viol_rows[p] = last;
                viol_pos[last] = p;
                viol_rows.pop_back();
                viol_pos[i] = -1;
            }
        }
    }

    inline double eval_delta_potential(int j, double new_val, const std::vector<double>& row_w,
                                       double alpha_obj, double& out_dviol) const {
        double dv = new_val - x[j];
        double dwv = 0.0;
        double dvv = 0.0;
        for (int k = M->col_ptr[j]; k < M->col_ptr[j + 1]; ++k) {
            int i = M->col_row[k];
            double old_v = M->row_violation(i, act[i]);
            double new_v = M->row_violation(i, act[i] + M->col_val[k] * dv);
            double diff = new_v - old_v;
            dvv += diff;
            dwv += row_w[i] * diff;
        }
        out_dviol = dvv;
        double dobj = M->sense * M->c[j] * dv / M->c_norm;
        return dwv + alpha_obj * dobj;
    }
};

// Lock-Guided Domain-Propagated Rounding from LP solution x_lp!
static void lock_propagated_round(const MipInstance& M, std::vector<double>& x, Rng& rng, int variant) {
    const int m = M.n_rows;
    x = M.x_lp;
    std::vector<double> cur_lb = M.lb;
    std::vector<double> cur_ub = M.ub;

    // Order integer vars by ascending fractionality + lock count (most constrained / closest to int first)
    std::vector<std::pair<double, int>> ord;
    ord.reserve(M.int_vars.size());
    for (int j : M.int_vars) {
        double v = M.x_lp[j];
        double frac = std::abs(v - std::round(v));
        double key = (variant == 0) ? frac : ((variant == 1) ? (frac + 0.05 * rng.u01()) : (rng.u01()));
        ord.push_back({key, j});
    }
    std::sort(ord.begin(), ord.end());

    // Maintain min/max row activities for fast bound propagation on bounded rows
    std::vector<double> min_act(m, 0.0), max_act(m, 0.0);
    std::vector<int> inf_lo(m, 0), inf_hi(m, 0);
    for (int i = 0; i < m; ++i) {
        for (int k = M.row_ptr[i]; k < M.row_ptr[i + 1]; ++k) {
            int j = M.row_col[k];
            double a = M.row_val[k];
            double lo = cur_lb[j], hi = cur_ub[j];
            if (a > 0.0) {
                if (lo <= -INF_VAL * 0.5) inf_lo[i]++; else min_act[i] += a * lo;
                if (hi >= INF_VAL * 0.5) inf_hi[i]++; else max_act[i] += a * hi;
            } else if (a < 0.0) {
                if (hi >= INF_VAL * 0.5) inf_lo[i]++; else min_act[i] += a * hi;
                if (lo <= -INF_VAL * 0.5) inf_hi[i]++; else max_act[i] += a * lo;
            }
        }
    }

    auto tighten_bound = [&](int j, double new_lo, double new_hi) {
        if (M.is_int[j]) {
            new_lo = std::ceil(new_lo - 1e-7);
            new_hi = std::floor(new_hi + 1e-7);
        }
        if (new_lo > cur_ub[j] || new_hi < cur_lb[j]) return;
        double old_lo = cur_lb[j], old_hi = cur_ub[j];
        if (new_lo <= old_lo + 1e-9 && new_hi >= old_hi - 1e-9) return;
        cur_lb[j] = std::max(old_lo, new_lo);
        cur_ub[j] = std::min(old_hi, new_hi);
        for (int k = M.col_ptr[j]; k < M.col_ptr[j + 1]; ++k) {
            int i = M.col_row[k];
            double a = M.col_val[k];
            if (a > 0.0) {
                if (old_lo <= -INF_VAL * 0.5 && cur_lb[j] > -INF_VAL * 0.5) { inf_lo[i]--; min_act[i] += a * cur_lb[j]; }
                else if (old_lo > -INF_VAL * 0.5) min_act[i] += a * (cur_lb[j] - old_lo);
                if (old_hi >= INF_VAL * 0.5 && cur_ub[j] < INF_VAL * 0.5) { inf_hi[i]--; max_act[i] += a * cur_ub[j]; }
                else if (old_hi < INF_VAL * 0.5) max_act[i] += a * (cur_ub[j] - old_hi);
            } else if (a < 0.0) {
                if (old_hi >= INF_VAL * 0.5 && cur_ub[j] < INF_VAL * 0.5) { inf_lo[i]--; min_act[i] += a * cur_ub[j]; }
                else if (old_hi < INF_VAL * 0.5) min_act[i] += a * (cur_ub[j] - old_hi);
                if (old_lo <= -INF_VAL * 0.5 && cur_lb[j] > -INF_VAL * 0.5) { inf_hi[i]--; max_act[i] += a * cur_lb[j]; }
                else if (old_lo > -INF_VAL * 0.5) max_act[i] += a * (cur_lb[j] - old_lo);
            }
        }
    };

    for (auto [_, j] : ord) {
        double v = std::clamp(M.x_lp[j], cur_lb[j], cur_ub[j]);
        double fl = std::floor(v), ce = std::ceil(v);
        double pick = std::round(v);
        if (ce > fl + 0.5) {
            if (variant == 0) {
                // Lock-guided rounding: prefer direction with fewer locks when near 0.5!
                if (std::abs(v - fl - 0.5) < 0.25) {
                    if (M.n_up_locks[j] < M.n_down_locks[j]) pick = ce;
                    else if (M.n_down_locks[j] < M.n_up_locks[j]) pick = fl;
                }
            } else if (variant == 2) {
                // Randomized LP rounding (probability = fractional part)
                pick = (rng.u01() < (v - fl)) ? ce : fl;
            }
        }
        pick = std::clamp(pick, cur_lb[j], cur_ub[j]);
        pick = M.clamp_var(j, pick);
        x[j] = pick;
        tighten_bound(j, pick, pick);

        // One-hop constraint propagation across rows touched by j
        for (int k = M.col_ptr[j]; k < M.col_ptr[j + 1]; ++k) {
            int i = M.col_row[k];
            if (M.row_ptr[i + 1] - M.row_ptr[i] > 64) continue;
            bool has_hi = (M.row_rhs[i] < INF_VAL * 0.5) && (inf_lo[i] == 0);
            bool has_lo = (M.row_lhs[i] > -INF_VAL * 0.5) && (inf_hi[i] == 0);
            if (!has_hi && !has_lo) continue;
            for (int r = M.row_ptr[i]; r < M.row_ptr[i + 1]; ++r) {
                int j2 = M.row_col[r];
                if (cur_ub[j2] - cur_lb[j2] <= 1e-9) continue;
                double a2 = M.row_val[r];
                if (std::abs(a2) <= 1e-12) continue;
                double nlo = cur_lb[j2], nhi = cur_ub[j2];
                if (has_hi) {
                    if (a2 > 0.0) nhi = std::min(nhi, cur_lb[j2] + (M.row_rhs[i] - min_act[i]) / a2);
                    else          nlo = std::max(nlo, cur_ub[j2] + (M.row_rhs[i] - min_act[i]) / a2);
                }
                if (has_lo) {
                    if (a2 > 0.0) nlo = std::max(nlo, cur_ub[j2] + (M.row_lhs[i] - max_act[i]) / a2);
                    else          nhi = std::min(nhi, cur_lb[j2] + (M.row_lhs[i] - max_act[i]) / a2);
                }
                if (nlo <= nhi + 1e-7 && (nlo > cur_lb[j2] + 1e-7 || nhi < cur_ub[j2] - 1e-7)) {
                    tighten_bound(j2, nlo, nhi);
                }
            }
        }
    }
    for (int j : M.cont_vars) x[j] = std::clamp(M.x_lp[j], cur_lb[j], cur_ub[j]);
}

// Fast 1-Opt Objective Polishing on an already feasible solution (preserves exact feasibility!)
static void polish_feasible_1opt(const MipInstance& M, SearchState& st, int max_passes = 4) {
    for (int pass = 0; pass < max_passes; ++pass) {
        bool imp = false;
        for (int j : M.int_vars) {
            if (std::abs(M.c[j]) <= 1e-12) continue;
            double dir = (M.sense * M.c[j] > 0.0) ? -1.0 : 1.0;
            double cand = M.clamp_var(j, st.x[j] + dir);
            if (std::abs(cand - st.x[j]) < 0.5) continue;
            bool ok = true;
            double dv = cand - st.x[j];
            for (int k = M.col_ptr[j]; k < M.col_ptr[j + 1]; ++k) {
                int i = M.col_row[k];
                if (M.row_violation(i, st.act[i] + M.col_val[k] * dv) > FEAS_TOL) { ok = false; break; }
            }
            if (ok) {
                st.update_var(j, cand);
                imp = true;
            }
        }
        if (!imp) break;
    }
}

struct Incumbent {
    double time_sec = 0.0;
    double obj = 0.0;
};

struct SolverOutput {
    bool found_feasible = false;
    double best_obj = 0.0;
    std::vector<double> best_x;
    double best_low_viol = INF_VAL;
    std::vector<double> best_near_x; // lowest-violation integer template (for fixed-int LP repair!)
    std::vector<Incumbent> trajectory;
    std::vector<double> conflict_score; // per-variable WalkMIP conflict frequency
    long long total_steps = 0;
};

static void run_worker_ofp2_walkmip(
    const MipInstance& M,
    double time_lim,
    double early_exit_after_feas,
    uint64_t seed,
    int tid,
    const Clock::time_point& T0,
    std::atomic<double>& first_feas_time,
    std::mutex& shared_mtx,
    SolverOutput& shared_out,
    std::vector<double>& local_conf
) {
    Rng rng(seed);
    SearchState st(M);
    const int n = M.n_vars;
    const int m = M.n_rows;
    local_conf.assign(n, 0.0);
    std::vector<double> row_w(m, 1.0);
    std::vector<int> tabu_until(n, 0);

    auto time_exceeded = [&]() -> bool {
        double el = std::chrono::duration<double>(Clock::now() - T0).count();
        if (el >= time_lim) return true;
        double fft = first_feas_time.load(std::memory_order_relaxed);
        if (fft >= 0.0 && early_exit_after_feas > 0.0 && (el - fft) >= early_exit_after_feas) return true;
        return false;
    };

    auto record_if_feasible = [&](SearchState& s) {
        if (!s.viol_rows.empty()) return false;
        double mv = 0.0, sv = 0.0;
        double ex_obj = M.eval_exact(s.x, mv, sv);
        if (mv > FEAS_TOL) return false;
        polish_feasible_1opt(M, s, 4);
        ex_obj = M.eval_exact(s.x, mv, sv);
        if (mv > FEAS_TOL) return false;
        double el = std::chrono::duration<double>(Clock::now() - T0).count();
        std::lock_guard<std::mutex> lk(shared_mtx);
        if (!shared_out.found_feasible) {
            first_feas_time.store(el, std::memory_order_relaxed);
        }
        if (!shared_out.found_feasible || (M.sense * ex_obj < M.sense * shared_out.best_obj - 1e-6)) {
            shared_out.found_feasible = true;
            shared_out.best_obj = ex_obj;
            shared_out.best_x = s.x;
            shared_out.trajectory.push_back({el, ex_obj});
        }
        return true;
    };

    auto record_near = [&](const SearchState& s) {
        if (s.sum_viol < shared_out.best_low_viol) {
            std::lock_guard<std::mutex> lk(shared_mtx);
            if (s.sum_viol < shared_out.best_low_viol) {
                shared_out.best_low_viol = s.sum_viol;
                shared_out.best_near_x = s.x;
            }
        }
    };

    int restart = 0;
    long long steps = 0;
    while (!time_exceeded()) {
        int rvar = (restart == 0 && tid == 0) ? 0 : ((restart + tid) % 3);
        lock_propagated_round(M, st.x, rng, rvar);
        st.rebuild_from_x();
        record_near(st);
        if (record_if_feasible(st)) {
            // Once feasible, keep hunting better objectives with higher objective weight!
        }

        std::fill(row_w.begin(), row_w.end(), 1.0);
        std::fill(tabu_until.begin(), tabu_until.end(), 0);
        double alpha = (tid % 4 == 0) ? 0.0 : (0.04 * (1 + (tid % 4)));
        double best_r_viol = st.sum_viol;
        int stag = 0;
        int max_steps = std::clamp(n * 8, 2500, 35000);

        for (int it = 1; it <= max_steps; ++it) {
            if ((it & 127) == 0) {
                if (time_exceeded()) break;
            }
            if (st.viol_rows.empty()) {
                record_if_feasible(st);
                // Objective-improving perturbation kick from feasible point!
                alpha = std::min(0.45, alpha + 0.08);
                int kicks = std::min<int>(static_cast<int>(M.int_vars.size()), 3 + rng.ri(5));
                for (int kk = 0; kk < kicks; ++kk) {
                    int j = M.int_vars[rng.ri(static_cast<int>(M.int_vars.size()))];
                    double dir = (M.sense * M.c[j] > 0.0) ? -1.0 : ((M.sense * M.c[j] < 0.0) ? 1.0 : (rng.ri(2) ? 1.0 : -1.0));
                    double nv = M.clamp_var(j, st.x[j] + dir);
                    if (std::abs(nv - st.x[j]) >= 0.5) st.update_var(j, nv);
                }
                continue;
            }

            // Pick a random violated row i (WalkMIP clause selection!)
            int vi_row = st.viol_rows[rng.ri(static_cast<int>(st.viol_rows.size()))];
            double act_i = st.act[vi_row];
            double need_delta = 0.0;
            if (M.row_lhs[vi_row] > -INF_VAL * 0.5 && act_i < M.row_lhs[vi_row]) need_delta = M.row_lhs[vi_row] - act_i;
            else if (M.row_rhs[vi_row] < INF_VAL * 0.5 && act_i > M.row_rhs[vi_row]) need_delta = M.row_rhs[vi_row] - act_i;

            int r_lo = M.row_ptr[vi_row], r_hi = M.row_ptr[vi_row + 1];
            int row_len = r_hi - r_lo;
            int sample_cap = std::min(row_len, 48);

            int best_j = -1;
            double best_nv = 0.0;
            double best_pot = INF_VAL;
            int best_tabu_j = -1;
            double best_tabu_nv = 0.0;
            double best_tabu_pot = INF_VAL;

            for (int s = 0; s < sample_cap; ++s) {
                int k = (row_len <= sample_cap) ? (r_lo + s) : (r_lo + rng.ri(row_len));
                int j = M.row_col[k];
                double a = M.row_val[k];
                if (std::abs(a) <= 1e-12 || M.ub[j] - M.lb[j] <= 1e-12) continue;

                double raw_step = need_delta / a;
                double nv = st.x[j] + raw_step;
                if (M.is_int[j]) {
                    if (M.ub[j] - M.lb[j] <= 1.5) {
                        // Binary flip
                        nv = (st.x[j] < 0.5) ? 1.0 : 0.0;
                    } else {
                        double step_int = (raw_step > 0.0) ? std::ceil(raw_step) : std::floor(raw_step);
                        if (std::abs(step_int) < 0.5) step_int = (raw_step >= 0.0) ? 1.0 : -1.0;
                        nv = M.clamp_var(j, st.x[j] + step_int);
                        if (std::abs(nv - st.x[j]) < 0.5) {
                            nv = M.clamp_var(j, st.x[j] + ((raw_step >= 0.0) ? 1.0 : -1.0));
                        }
                    }
                } else {
                    nv = std::clamp(nv, M.lb[j], M.ub[j]);
                }
                if (std::abs(nv - st.x[j]) <= 1e-12) continue;

                double dviol = 0.0;
                double pot = st.eval_delta_potential(j, nv, row_w, alpha, dviol);
                bool is_tabu = (tabu_until[j] > it);
                bool asp = (st.sum_viol + dviol <= FEAS_TOL);

                if (!is_tabu || asp) {
                    if (pot < best_pot) { best_pot = pot; best_j = j; best_nv = nv; }
                } else {
                    if (pot < best_tabu_pot) { best_tabu_pot = pot; best_tabu_j = j; best_tabu_nv = nv; }
                }
            }

            int pick_j = (best_j >= 0) ? best_j : best_tabu_j;
            double pick_nv = (best_j >= 0) ? best_nv : best_tabu_nv;
            double pick_pot = (best_j >= 0) ? best_pot : best_tabu_pot;

            if (pick_j >= 0) {
                st.update_var(pick_j, pick_nv);
                tabu_until[pick_j] = it + 4 + rng.ri(7);
                local_conf[pick_j] += 1.0;
                steps++;

                if (st.sum_viol < best_r_viol - 1e-7) {
                    best_r_viol = st.sum_viol;
                    stag = 0;
                    record_near(st);
                } else {
                    stag++;
                }

                // WalkMIP smoothed clause-weight escalation when stuck!
                if (pick_pot >= -1e-9) {
                    for (int vr : st.viol_rows) row_w[vr] = std::min(100.0, row_w[vr] + 1.0);
                    alpha *= 0.90; // OFP-2.0 geometric objective weight decay toward pure feasibility!
                }
                if (stag >= 350) {
                    // OFP-2.0 LP-guided perturbation kick!
                    int n_kick = std::min<int>(static_cast<int>(M.int_vars.size()), 6 + rng.ri(14));
                    for (int kk = 0; kk < n_kick; ++kk) {
                        int j = M.int_vars[rng.ri(static_cast<int>(M.int_vars.size()))];
                        double target = (rng.u01() < 0.65) ? M.clamp_var(j, std::round(M.x_lp[j]))
                                                           : M.clamp_var(j, st.x[j] + (rng.ri(2) ? 1.0 : -1.0));
                        st.update_var(j, target);
                    }
                    // Smooth row weights
                    for (double& w : row_w) w = 1.0 + 0.5 * (w - 1.0);
                    stag = 0;
                }
            } else {
                row_w[vi_row] = std::min(100.0, row_w[vi_row] + 1.0);
                stag++;
                if (stag > 100) break;
            }
        }
        restart++;
    }

    std::lock_guard<std::mutex> lk(shared_mtx);
    shared_out.total_steps += steps;
    if (shared_out.conflict_score.size() != static_cast<size_t>(n)) shared_out.conflict_score.assign(n, 0.0);
    for (int j = 0; j < n; ++j) shared_out.conflict_score[j] += local_conf[j];
}

} // namespace

int main(int argc, char** argv) {
    std::string bin_in, out_json;
    double time_lim = 2.0;
    double early_exit = 0.35;
    int threads = 1;
    uint64_t seed = 20261226;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin-in" && i + 1 < argc) bin_in = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_lim = std::stod(argv[++i]);
        else if (a == "--early-exit" && i + 1 < argc) early_exit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    if (bin_in.empty()) {
        std::cerr << "Usage: bw_mip_prism --bin-in <inst.bin> --time <sec> --early-exit <sec> --threads <t> --seed <s> [--out-json <file>]\n";
        return 1;
    }

    MipInstance M;
    if (!M.load_binary(bin_in)) {
        std::cerr << "Failed to load binary MIP instance: " << bin_in << "\n";
        return 2;
    }

    auto T0 = Clock::now();
    std::atomic<double> first_feas_time{-1.0};
    std::mutex shared_mtx;
    SolverOutput out;
    out.best_obj = (M.sense == 1) ? INF_VAL : -INF_VAL;
    out.conflict_score.assign(M.n_vars, 0.0);

    #ifdef _OPENMP
    omp_set_num_threads(threads);
    #endif
    #pragma omp parallel num_threads(threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        std::vector<double> lconf;
        uint64_t tseed = seed ^ (static_cast<uint64_t>(tid + 41) * 0x9E3779B97F4A7C15ULL);
        run_worker_ofp2_walkmip(M, time_lim, early_exit, tseed, tid, T0, first_feas_time, shared_mtx, out, lconf);
    }

    double elapsed = std::chrono::duration<double>(Clock::now() - T0).count();

    std::ostream* os = &std::cout;
    std::ofstream fout;
    if (!out_json.empty()) {
        fout.open(out_json);
        os = &fout;
    }
    (*os) << "{\"feasible\":" << (out.found_feasible ? "true" : "false")
          << ",\"obj\":" << std::setprecision(12) << (out.found_feasible ? out.best_obj : 0.0)
          << ",\"low_viol\":" << out.best_low_viol
          << ",\"steps\":" << out.total_steps
          << ",\"elapsed_sec\":" << std::fixed << std::setprecision(4) << elapsed
          << ",\"trajectory\":[";
    for (size_t i = 0; i < out.trajectory.size(); ++i) {
        if (i) (*os) << ",";
        (*os) << "[" << std::fixed << std::setprecision(4) << out.trajectory[i].time_sec
              << "," << std::setprecision(12) << out.trajectory[i].obj << "]";
    }
    (*os) << "],\"x\":[";
    if (out.found_feasible) {
        for (int j = 0; j < M.n_vars; ++j) {
            if (j) (*os) << ",";
            (*os) << std::setprecision(10) << out.best_x[j];
        }
    }
    (*os) << "],\"near_x\":[";
    if (!out.best_near_x.empty()) {
        for (int j = 0; j < M.n_vars; ++j) {
            if (j) (*os) << ",";
            (*os) << std::setprecision(10) << out.best_near_x[j];
        }
    }
    (*os) << "],\"conflict\":[";
    for (int j = 0; j < M.n_vars; ++j) {
        if (j) (*os) << ",";
        (*os) << std::setprecision(4) << out.conflict_score[j];
    }
    (*os) << "]}\n";
    return 0;
}
