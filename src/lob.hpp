#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>

struct BookSample {
    double bid, ask, bid_size, ask_size, mid;
    int spread_ticks;
};

// Synthetic L1 order-book driven by an AR(1) latent flow signal.
// The flow predicts the direction of the next mid-price move, and is
// also observable via bid/ask size imbalance -- giving the micro-price
// genuine out-of-sample signal to exploit.
class LOBSimulator {
    // AR(1) flow parameters
    static constexpr double kRho      = 0.85;   // autocorrelation
    static constexpr double kSigmaF   = 0.40;   // innovation std
    // Price-move model
    static constexpr double kKappa    = 2.50;   // flow-to-direction sensitivity
    static constexpr double kPMove    = 0.30;   // per-step mid-move probability
    // Size model
    static constexpr double kAlpha    = 0.45;   // imbalance sensitivity to flow
    static constexpr double kBaseSize = 100.0;
    // Spread
    static constexpr double kPSpread2 = 0.30;   // P(spread = 2 ticks)

    double delta_, flow_, mid_;
    std::mt19937 rng_;
    std::normal_distribution<double>  norm_{0.0, 1.0};
    std::uniform_real_distribution<double> unif_{0.0, 1.0};

    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

public:
    explicit LOBSimulator(uint64_t seed = 42, double delta = 1.0)
        : delta_(delta), flow_(0.0), mid_(1000.0), rng_(seed) {}

    BookSample next() {
        flow_ = kRho * flow_ + kSigmaF * norm_(rng_);

        double p_up   = kPMove * sigmoid( kKappa * flow_);
        double p_down = kPMove * sigmoid(-kKappa * flow_);
        double u = unif_(rng_);
        if      (u < p_up)            mid_ += delta_ * 0.5;
        else if (u < p_up + p_down)   mid_ -= delta_ * 0.5;

        int spr  = (unif_(rng_) < kPSpread2) ? 2 : 1;
        double h = spr * delta_ * 0.5;

        // Bid/ask sizes reflect directional pressure from flow
        double bsz = std::max(1.0, kBaseSize * (1.0 + kAlpha * std::tanh(flow_)));
        double asz = std::max(1.0, kBaseSize * (1.0 - kAlpha * std::tanh(flow_)));

        return { mid_ - h, mid_ + h, bsz, asz, mid_, spr };
    }

    std::vector<BookSample> generate(int n) {
        std::vector<BookSample> out;
        out.reserve(n);
        for (int i = 0; i < n; ++i) out.push_back(next());
        return out;
    }
};
