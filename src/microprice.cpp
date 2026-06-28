#include "microprice.hpp"
#include "linalg.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>

int MicroPriceModel::state(double imbalance, int spread_ticks) const {
    imbalance = std::clamp(imbalance, 0.0, 1.0 - 1e-9);
    int ib = std::clamp(static_cast<int>(imbalance * n_imb), 0, n_imb - 1);
    int sb = std::clamp(spread_ticks - 1, 0, n_spread - 1);
    return ib * n_spread + sb;
}

double MicroPriceModel::adjust(double imbalance, int spread_ticks) const {
    return adjustment[state(imbalance, spread_ticks)];
}

double MicroPriceModel::micro_price(double mid, double imbalance, int spread_ticks) const {
    return mid + adjust(imbalance, spread_ticks);
}

// Fixed-point iteration: g = G1 + B*g until ||dg||_inf < tol.
// Caller must ensure pi^T G1 = 0 exactly (project beforehand).
static std::vector<double> fixed_point(
    const Matrix&              B,
    const std::vector<double>& G1,
    const std::vector<double>& pi,
    int    max_iter = 20000,
    double tol      = 1e-11)
{
    int n = static_cast<int>(G1.size());
    std::vector<double> g(n, 0.0);
    for (int iter = 0; iter < max_iter; ++iter) {
        std::vector<double> gn = matvec(B, g);
        double max_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            gn[i] += G1[i];
            max_diff = std::max(max_diff, std::abs(gn[i] - g[i]));
        }
        g = std::move(gn);

        // Re-project after each step: removes any residual drift due to
        // floating-point imprecision accumulating over many iterations.
        double drift = 0.0;
        for (int i = 0; i < n; ++i) drift += pi[i] * g[i];
        for (int i = 0; i < n; ++i) g[i] -= drift;

        if (max_diff < tol) break;
    }
    return g;
}

void MicroPriceModel::calibrate(const std::vector<BookSample>& samples) {
    const int N = n_imb * n_spread;
    adjustment.assign(N, 0.0);

    Matrix Q_cnt(N, N, 0.0);
    Matrix R2_cnt(N, N, 0.0);
    std::vector<double> G1_sum(N, 0.0);
    std::vector<double> total(N, 0.0);

    for (int t = 0; t + 1 < static_cast<int>(samples.size()); ++t) {
        const BookSample& cur = samples[t];
        const BookSample& nxt = samples[t + 1];

        double imb   = cur.bid_size / (cur.bid_size + cur.ask_size);
        double imb_n = nxt.bid_size / (nxt.bid_size + nxt.ask_size);
        int s   = state(imb,   cur.spread_ticks);
        int s_n = state(imb_n, nxt.spread_ticks);

        double dM = nxt.mid - cur.mid;
        total[s] += 1.0;

        if (dM == 0.0) {
            Q_cnt(s, s_n)  += 1.0;
        } else {
            R2_cnt(s, s_n) += 1.0;
            G1_sum[s]      += dM;
        }
    }

    // State visit frequencies -> stationary distribution proxy
    double total_all = std::accumulate(total.begin(), total.end(), 0.0);
    std::vector<double> pi(N, 1.0 / N);
    if (total_all > 0.0)
        for (int s = 0; s < N; ++s) pi[s] = total[s] / total_all;

    // Normalize transition matrices
    Matrix Q(N, N, 0.0);
    Matrix R2(N, N, 0.0);
    std::vector<double> G1_raw(N, 0.0);

    for (int s = 0; s < N; ++s) {
        if (total[s] < 1.0) {
            // Unvisited state: near-absorbing self-loop; G1 and R2 stay zero.
            Q(s, s) = 0.99;
            continue;
        }
        double inv = 1.0 / total[s];
        for (int s2 = 0; s2 < N; ++s2) {
            Q(s, s2)  = Q_cnt(s, s2)  * inv;
            R2(s, s2) = R2_cnt(s, s2) * inv;
        }
        G1_raw[s] = G1_sum[s] * inv;
    }

    // Fundamental matrix N = (I - Q)^{-1}; well-conditioned since Q is sub-stochastic.
    Matrix Nmat = solve_mat(Matrix::eye(N) - Q, Matrix::eye(N));

    // G1 = N * G1_raw (expected mid change until next price event from each state).
    std::vector<double> G1 = matvec(Nmat, G1_raw);

    // B = N * R2; B is stochastic: B*1 = (I-Q)^{-1}*(1 - Q*1) = 1.
    Matrix B = matmul(Nmat, R2);

    // The system g = G1 + B*g has a unique pi-centered solution iff pi^T G1 = 0.
    // Finite-sample estimation introduces a small violation; project G1 into the
    // range of (I - B) to prevent drift in the fixed-point iteration.
    double bias = 0.0;
    for (int s = 0; s < N; ++s) bias += pi[s] * G1[s];
    for (int s = 0; s < N; ++s) G1[s] -= bias;

    adjustment = fixed_point(B, G1, pi);
}
