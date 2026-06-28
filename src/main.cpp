#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <vector>
#include <string>
#include <array>
#include "lob.hpp"
#include "microprice.hpp"

static double rmse(const std::vector<double>& errs) {
    double s = 0.0;
    for (double e : errs) s += e * e;
    return std::sqrt(s / static_cast<double>(errs.size()));
}

int main() {
    constexpr double kDelta  = 1.0;
    constexpr int    kNTrain = 100000;
    constexpr int    kNTest  = 50000;

    // Calibrate on training stream (seed 42)
    LOBSimulator sim_train(42, kDelta);
    MicroPriceModel model;
    model.n_imb    = 10;
    model.n_spread = 2;
    model.delta    = kDelta;
    model.calibrate(sim_train.generate(kNTrain));

    // Print calibrated adjustment table
    std::cout << "\nCalibrated micro-price adjustment (ticks)\n"
              << std::string(56, '-') << "\n"
              << std::left << std::setw(20) << "  Imbalance Bin";
    for (int sp = 1; sp <= model.n_spread; ++sp)
        std::cout << std::right << std::setw(18)
                  << ("Spread=" + std::to_string(sp) + " tick");
    std::cout << "\n" << std::string(56, '-') << "\n";

    for (int ib = 0; ib < model.n_imb; ++ib) {
        double lo = ib * 0.1;
        std::cout << std::fixed << std::setprecision(1)
                  << "  [" << lo << ", " << lo + 0.1 << ")";
        for (int sp = 1; sp <= model.n_spread; ++sp)
            std::cout << std::right << std::setw(18) << std::setprecision(5)
                      << model.adjustment[model.state(lo + 0.05, sp)];
        std::cout << "\n";
    }

    // Out-of-sample evaluation (seed 99, independent of training)
    constexpr int kHorizons[] = {1, 5, 10};
    constexpr int kNHorizons  = 3;
    constexpr int kHMax       = 10;

    LOBSimulator sim_test(99, kDelta);
    auto test = sim_test.generate(kNTest + kHMax + 1);

    // Pre-compute predictors for each test snapshot
    struct Row { double mid, wmid, mp; };
    std::vector<Row> pred(kNTest);
    for (int t = 0; t < kNTest; ++t) {
        const BookSample& b = test[t];
        double imb = b.bid_size / (b.bid_size + b.ask_size);
        pred[t] = {
            b.mid,
            b.bid * (1.0 - imb) + b.ask * imb,
            model.micro_price(b.mid, imb, b.spread_ticks)
        };
    }

    // RMSE[predictor][horizon_index]
    double R[3][kNHorizons] = {};
    for (int hi = 0; hi < kNHorizons; ++hi) {
        int H = kHorizons[hi];
        std::vector<double> em, ew, ep;
        em.reserve(kNTest - H);
        ew.reserve(kNTest - H);
        ep.reserve(kNTest - H);
        for (int t = 0; t < kNTest - H; ++t) {
            double fut = test[t + H].mid;
            em.push_back(pred[t].mid  - fut);
            ew.push_back(pred[t].wmid - fut);
            ep.push_back(pred[t].mp   - fut);
        }
        R[0][hi] = rmse(em);
        R[1][hi] = rmse(ew);
        R[2][hi] = rmse(ep);
    }

    // Print RMSE table
    std::cout << "\nOut-of-sample RMSE vs realized future mid\n"
              << std::string(56, '-') << "\n"
              << std::left << std::setw(18) << "Predictor";
    for (int H : kHorizons)
        std::cout << std::right << std::setw(13) << ("H=" + std::to_string(H));
    std::cout << "\n" << std::string(56, '-') << "\n";

    const char* labels[] = { "Mid", "Weighted Mid", "Micro-Price" };
    for (int p = 0; p < 3; ++p) {
        std::cout << std::left << std::setw(18) << labels[p];
        for (int hi = 0; hi < kNHorizons; ++hi)
            std::cout << std::right << std::setw(13) << std::fixed
                      << std::setprecision(6) << R[p][hi];
        std::cout << "\n";
    }
    std::cout << std::string(56, '-') << "\n";

    return 0;
}
