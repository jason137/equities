# Country ETF Cross-Sectional Reversal via Kalman Filter

Adaptive cross-sectional reversal signal on iShares MSCI country ETFs.
A local-level Kalman filter decomposes vol-normalized cumulative returns
into a filtered trend state and observation noise. Countries with the
highest filtered state (strongest risk-adjusted trend) are shorted;
countries with the lowest (weakest trend) are bought. The single tunable
parameter, q/r, controls the filter's smoothing bandwidth.

## Model

Per-country local-level state-space model on vol-normalized cumulative returns:

```
State:        θ_t = θ_{t-1} + w_t,    w_t ~ N(0, q)
Observation:  y_t = θ_t + v_t,        v_t ~ N(0, r)
```

where `y_{i,t} = Σ_{s=1}^{t} (r_{i,s} / σ_{i,s-1})` is the cumulative
EWMA-vol-normalized log return for country *i*. One independent filter
per country. The signal is `-θ_hat` ranked cross-sectionally: long
laggards, short leaders.

### Filter recursion

**Predict:**

$$\hat{\theta}_{t|t-1} = \hat{\theta}_{t-1|t-1}$$

$$P_{t|t-1} = P_{t-1|t-1} + q$$

**Innovation:**

$e_t = y_t - \hat{\theta}_{t|t-1}$

$$S_t = P_{t|t-1} + r$$

**Update:**

$$K_t = \frac{P_{t|t-1}}{S_t}$$

$$\hat{\theta}_{t|t} = \hat{\theta}_{t|t-1} + K_t \, e_t$$

$$P_{t|t} = (1 - K_t) \, P_{t|t-1}$$

**Initialization:** $\hat{\theta}_{0|0} = y_0$, $P_{0|0} = r$.

At steady state, $K \to \frac{-1 + \sqrt{1 + 4(q/r)}}{2} \approx \sqrt{q/r}$
for small $q/r$, giving an effective exponential lookback of $\sim 1/K$ days.

**Parameters:**
- `r` — observation noise variance, estimated once from a 252-day
  burn-in period (pooled across all countries), then fixed.
- `q` — state noise variance, the single tunable parameter. Searched
  over a grid of `q/r` ratios.
- `λ` — EWMA decay factor for vol normalization (hardcoded 0.94).

## What q/r controls

The ratio q/r maps directly to the filter's effective smoothing horizon.
At steady state the Kalman gain converges to K ≈ √(q/r), which gives
an effective exponential lookback window of ~1/K days:

| q/r   | K ≈ √(q/r) | Effective lookback |
|-------|-------------|--------------------|
| 1e-8  | 1e-4        | ~10,000 days       |
| 1e-6  | 1e-3        | ~1,000 days (4y)   |
| 1e-4  | 1e-2        | ~100 days           |
| 1e-2  | 1e-1        | ~10 days            |

The empirically optimal q/r ≈ 1e-6 corresponds to a ~4 year smoothing
window: countries whose risk-adjusted relative performance over the past
~4 years has been strongest tend to underperform over the next 3–6
months. This is the country-level value/reversal effect. At lower q/r
the filter smooths over more history than is relevant; at higher q/r it
tracks recent returns and loses the long-horizon structure.

## Universe

20 iShares MSCI single-country ETFs with history back to mid-2000:

EWA (Australia), EWC (Canada), EWD (Sweden), EWG (Germany),
EWH (Hong Kong), EWI (Italy), EWJ (Japan), EWK (Belgium),
EWL (Switzerland), EWM (Malaysia), EWN (Netherlands), EWO (Austria),
EWP (Spain), EWQ (France), EWS (Singapore), EWT (Taiwan),
EWU (UK), EWW (Mexico), EWY (South Korea), EWZ (Brazil)

Country ETFs avoid survivorship and point-in-time index membership bias:
each ETF tracks a fixed country exposure regardless of underlying
constituent performance.

## Evaluation

All metrics are out-of-sample (post-2015). The output is a single
heatmap figure (`heatmaps.png`) with four panels:

- **Mean IC** — Spearman rank correlation between signal and forward
  k-day return, cross-sectionally, averaged across days.
- **ICIR** — mean(IC) / std(IC). Measures signal consistency.
- **NW t-stat** — Newey-West corrected t-statistic for mean IC ≠ 0,
  with lag set to the forward horizon to account for overlapping returns.
- **IC decay** — IC as a function of forward horizon for each q/r value.

## Usage

```bash
pip install polars numpy yfinance numba matplotlib
python sector_kalman.py
```

Outputs `heatmaps.png` in the current working directory.

## Results (OOS, 2016–2026)

At q/r = 1e-6:

| Horizon | IC    | ICIR | NW t-stat |
|---------|-------|------|-----------|
| 5d      | 0.025 | 0.11 | 3.04      |
| 20d     | 0.034 | 0.16 | 2.46      |
| 60d     | 0.074 | 0.36 | 3.06      |
| 120d    | 0.113 | 0.56 | 3.26      |
| 180d    | 0.124 | 0.60 | 2.81      |

## Design decisions

- **Vol normalization before filtering.** Raw log prices let high-vol
  countries dominate cross-sectional rank mechanically. EWMA-vol-normed
  returns put all countries on a risk-adjusted basis before cumulating.
- **Pooled r, single q.** One global q/r ratio across all countries.
  Per-country q would add 19 parameters for minimal gain on N=20.
- **No portfolio construction.** This is a signal generation project.
  IC, ICIR, and NW t-stat are the deliverables. Position sizing, risk
  management, and execution are downstream.
- **No lookahead.** Kalman update is causal by construction. r is
  estimated from burn-in only. q is tuned on the train period. EWMA vol
  uses strictly lagged variance.
# adaptive_filter_data
