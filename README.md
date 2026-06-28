# Stoikov Micro-Price Estimator

## Overview

This project implements the Stoikov (2018) micro-price: a fair-value estimator
for limit order book markets derived from the stationary dynamics of an absorbing
Markov chain over order-book state space. The micro-price adjusts the mid-price
by an amount that reflects the predictive information carried by the current
imbalance and spread, producing a theoretically grounded estimate of the future
mid-price.

The implementation is self-contained C++17 with no external dependencies.
Calibration and evaluation run on a synthetic L1 order-book stream designed so
that imbalance contains genuine directional signal, allowing a reproducible
demonstration that the micro-price outperforms both the mid and the
volume-weighted mid at intermediate and longer prediction horizons.

## Background

### Motivation

The mid-price `m = (bid + ask) / 2` is an unbiased estimate of the future
mid-price only in the absence of informative order-book features. In practice,
bid-ask imbalance `I = bid_vol / (bid_vol + ask_vol)` predicts the direction of
the next mid-price move: a bid-heavy book tends to precede an upward move.
Volume-weighted mid (wmid) makes a linear correction for imbalance, but it does
not account for the Markov structure of consecutive book snapshots.

### State space

Each L1 snapshot is mapped to a discrete state `s = (imbalance_bin, spread_bin)`.
Imbalance is discretized into `n_imb = 10` equal-width bins on `[0, 1)`.
Spread is capped at `n_spread = 2` ticks (1-tick and 2-tick bins). Total states:
`N = n_imb * n_spread = 20`.

### Transition matrices

From a sequence of `T` consecutive snapshots, three empirical objects are
estimated for each state `s`:

- `Q[s, s']` : probability of transitioning to state `s'` with no mid-price change.
- `R2[s, s']` : probability of transitioning to state `s'` on a mid-price change.
- `G1_raw[s]` : expected signed mid-price change per step from state `s`.

Since a mid-price change occurs with non-zero probability from every visited
state, `Q` is strictly sub-stochastic. Unvisited states are regularized with a
near-absorbing self-loop.

### Fundamental matrix

Because `Q` is strictly sub-stochastic, `I - Q` is invertible and the
fundamental matrix

    N = (I - Q)^{-1}

exists. `N[s, s']` gives the expected number of visits to state `s'` before
the first mid-price move, starting from state `s`. `N` is computed via
Gaussian elimination with partial pivoting.

### Micro-price adjustment

Define:

    G1 = N * G1_raw       (expected mid change accumulated until first price event)
    B  = N * R2           (post-event state distribution, starting from each state)

`B` is stochastic (`B * 1 = 1`), which follows from `(Q + R2)` being a stochastic
transition matrix. The per-state adjustment vector `g` satisfies the fixed-point
equation:

    g = G1 + B * g

Since `B` is stochastic, `I - B` is rank-deficient; the unique solution with
`pi^T g = 0` (zero mean under the stationary distribution `pi`) is obtained by
fixed-point iteration. Due to finite-sample estimation, `pi^T G1` may be
non-zero; `G1` is projected onto the range of `I - B` before iteration, and
`g` is re-centered at each step to prevent drift.

### Micro-price

For a book at state `s = (imb_bin, spread_bin)` with mid `m`:

    micro_price = m + g[s]

`g[s]` represents the total expected future mid change, discounting all
subsequent state transitions through the Markov structure. The adjustment is
therefore most accurate as a fair-value estimate at intermediate to long
prediction horizons (order of the flow signal decay time), not at H=1 where
it over-predicts the realized single-step move.

## Architecture

```
src/
  linalg.hpp       Dense matrix; Gaussian elimination solver (solve, solve_mat).
  lob.hpp          Seeded synthetic L1 order-book simulator (AR(1) flow model).
  microprice.hpp   MicroPriceModel struct declaration.
  microprice.cpp   Calibration: transition matrix construction, fundamental
                   matrix inversion, G1 projection, fixed-point iteration.
  main.cpp         Driver: calibrate on 100k steps, print adjustment table,
                   evaluate on 50k out-of-sample steps at H = 1, 5, 10.
```

### Synthetic data generator

The `LOBSimulator` maintains a latent AR(1) flow signal:

    flow_{t+1} = 0.85 * flow_t + 0.40 * N(0, 1)

Bid and ask sizes are functions of the flow:

    bid_size = max(1, 100 * (1 + 0.45 * tanh(flow)))
    ask_size = max(1, 100 * (1 - 0.45 * tanh(flow)))

The mid-price moves up with probability `p_move * sigmoid(2.5 * flow)` and
down with probability `p_move * sigmoid(-2.5 * flow)`, where `p_move = 0.30`.
Spread is sampled independently (1 tick with probability 0.70, 2 ticks with
probability 0.30). Since imbalance is a measurable function of the flow, and
the flow predicts the next mid move direction, imbalance carries genuine
predictive signal that the micro-price model is designed to capture.

## Build

Requires g++ 13 or later with C++17 support.

```
make
```

The binary is compiled with `-O2 -Wall -Wextra`. No external libraries are used.

## Usage

```
make run
```

or equivalently:

```
./microprice
```

Expected runtime: under one second on any modern hardware.

## Output Interpretation

### Adjustment table

The calibrated adjustment should be monotone in imbalance: negative (below mid)
for ask-heavy states, near zero at balanced states, and positive (above mid) for
bid-heavy states. Adjustments for extreme imbalance bins ([0.0, 0.1) and
[0.9, 1.0)) are near zero because those states are rarely or never visited under
the stationary distribution of the AR(1) flow; their adjustment is effectively
not identified from data.

The spread dimension shows minor differentiation in this simulator because
spread is sampled independently of the flow signal. In a real order book, wider
spreads correlate with lower liquidity and altered signal strength; the state
representation accommodates this once present in training data.

### RMSE table

The RMSE table compares three predictors against the realized future mid at
horizons H = 1, 5, 10 steps:

- **Mid**: no adjustment; predicts mid stays flat.
- **Weighted Mid (wmid)**: linear correction `mid + half_spread * (2I - 1)`.
- **Micro-Price**: mid plus the Stoikov Markov chain adjustment.

At H = 1, both wmid and the micro-price over-adjust relative to the single-step
optimal correction, resulting in higher RMSE than the unadjusted mid. This is
expected: the Stoikov adjustment `g[s]` integrates expected mid changes over all
future time steps (with exponential decay set by the AR(1) mixing rate), not
just the next step. At H = 5 and H = 10, the micro-price delivers lower RMSE
than both alternatives as the cumulative directional bias constitutes a larger
fraction of the total realized move.

## Limitations

- Stationarity is assumed. Non-stationary regimes (trending markets, liquidity
  crises, regime changes) require rolling recalibration.
- Only L1 information (best bid and ask) is used. Deeper order-book levels carry
  additional signal not captured here.
- The adjustment integrates the full future expected mid change. For horizon-
  specific prediction, the adjustment should be scaled to the target horizon.
- The synthetic simulator uses a simplified unimodal flow model. Real crypto
  order books exhibit heavier tails, intraday seasonality, and more complex
  cross-asset correlation structure.

## Reference

Stoikov, S. (2018). The Micro-Price: A High-Frequency Estimator of Future
Prices. *Quantitative Finance*, 18(12), 1959-1966.
