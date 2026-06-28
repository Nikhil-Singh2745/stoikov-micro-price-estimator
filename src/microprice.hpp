#pragma once
#include <vector>
#include "lob.hpp"

// Stoikov (2018) micro-price model.
// Calibration builds the fundamental matrix N = (I - Q)^{-1} from empirical
// order-book transitions, then solves the fixed-point equation g = G1 + B*g
// for the per-state fair-value adjustment.
struct MicroPriceModel {
    int    n_imb    = 10;  // imbalance bins, equally spaced on [0, 1)
    int    n_spread = 2;   // spread bins: 1-tick and 2-tick
    double delta    = 1.0; // tick size

    // Calibrated per-state adjustment (length n_imb * n_spread).
    std::vector<double> adjustment;

    // Build Q, R2, G1_raw from samples and compute adjustments.
    void calibrate(const std::vector<BookSample>& samples);

    // Map (imbalance, spread_ticks) -> flat state index.
    int state(double imbalance, int spread_ticks) const;

    double adjust(double imbalance, int spread_ticks) const;
    double micro_price(double mid, double imbalance, int spread_ticks) const;
};
