#!/usr/bin/env python3
"""
country_reversal.py
───────────────────
Cross-sectional reversal signal on iShares country ETFs.

Each day, for each country:
    1. PREDICT  — carry forward prior trend and vol estimates (no dynamics)
    2. OBSERVE  — vol-normalize today's return using lagged vol
    3. UPDATE   — blend new observation into trend and vol via EWMA

Signal:  -mu_{i,t}  ranked cross-sectionally (long laggards, short leaders)

Parameters:
    halflife  — EWMA decay for trend estimate (grid-searched)
    lam       — EWMA decay for vol estimate (fixed, 0.94)

Evaluation:
    IC, ICIR, NW t-stat over (halflife × forward horizon)
    IC decay curves

Usage:  python country_reversal.py
Deps:   pip install polars numpy yfinance numba matplotlib
"""

import numpy as np
import polars as pl
import yfinance as yf
import matplotlib.pyplot as plt
from numba import njit
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

TICKERS = [
    "EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL",
    "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWT", "EWU", "EWW",
    "EWY", "EWZ",
]
START = "2000-08-01"
N_TICKERS = len(TICKERS)

TRAIN_END = datetime(2015, 12, 31)

VOL_LAMBDA = 0.94                  # EWMA decay for vol (fixed)

# halflife in days → alpha = 1 - exp(-ln2 / halflife)
HL_GRID = [1, 2, 3, 4, 5, 10, 20]
HORIZONS = [10, 20, 30, 40, 50, 60, 90, 120]


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def fetch_data() -> pl.DataFrame:
    """Download daily adjusted closes → log returns."""
    raw = yf.download(TICKERS, start=START, auto_adjust=True)["Close"]
    if hasattr(raw.columns, "levels"):
        raw.columns = raw.columns.get_level_values(-1)
    pdf = raw.reset_index()
    pdf = pdf.rename(columns={"Date": "date", "Datetime": "date"})

    df = (
        pl.from_pandas(pdf)
        .unpivot(index="date", variable_name="ticker", value_name="close")
        .with_columns(pl.col("date").cast(pl.Date))
        .sort(["ticker", "date"])
        .drop_nulls("close")
    )

    df = df.with_columns(
        pl.col("close").log().diff().over("ticker").alias("log_ret"),
    ).drop_nulls("log_ret")

    return df.select(["date", "ticker", "log_ret"])


# ═══════════════════════════════════════════════════════════════════════════
# CORE FILTER
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _filter(
    ret: np.ndarray,
    alpha: float,
    vol_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    EWMA filter on vol-normalized returns.

    For each day t:
        PREDICT:  mu_prior  = mu_{t-1}       (trend carries forward)
                  var_prior = var_{t-1}      (vol carries forward)

        OBSERVE:  sigma_t   = sqrt(var_prior)
                  z_t       = ret_t / sigma_t    (vol-normalized return)

        UPDATE:   mu_t      = alpha * z_t + (1 - alpha) * mu_prior
                  var_t     = vol_lambda * var_prior + (1 - vol_lambda) * ret_t^2

    All estimates at time t use only data up to and including t.
    Vol estimate in the OBSERVE step uses var_{t-1} — strictly lagged.

    Args:
        ret:        array of log returns
        alpha:      trend EWMA weight on new observation (from halflife)
        vol_lambda: vol EWMA decay factor (e.g. 0.94)

    Returns:
        mu:  trend estimate (EWMA of vol-normed returns), length = len(ret)
        z:   vol-normalized returns, length = len(ret)
    """
    n = len(ret)
    mu = np.empty(n)
    z = np.empty(n)

    # ── initialize from first 20 observations ──
    warmup = min(20, n)
    var = 0.0
    for i in range(warmup):
        var += ret[i] * ret[i]
    var /= warmup
    var = max(var, 1e-16)

    mu_prev = 0.0

    for t in range(n):
        # ── PREDICT ──
        mu_prior = mu_prev
        var_prior = var

        # ── OBSERVE ──
        sigma = max(np.sqrt(var_prior), 1e-8)
        z[t] = ret[t] / sigma

        # ── UPDATE ──
        mu[t] = alpha * z[t] + (1.0 - alpha) * mu_prior
        var = vol_lambda * var_prior + (1.0 - vol_lambda) * ret[t] * ret[t]

        mu_prev = mu[t]

    return mu, z


def halflife_to_alpha(halflife: float) -> float:
    """Convert halflife (days) to EWMA alpha."""
    return 1.0 - np.exp(-np.log(2.0) / halflife)


# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL
# ═══════════════════════════════════════════════════════════════════════════

def extract_signals(
    df: pl.DataFrame, halflife: float, vol_lambda: float
) -> pl.DataFrame:
    """
    Run EWMA filter per country.
    Signal = -mu (reversal: long laggards, short leaders).
    """
    alpha = halflife_to_alpha(halflife)
    frames = []
    for ticker in TICKERS:
        sub = df.filter(pl.col("ticker") == ticker).sort("date")
        ret_arr = sub["log_ret"].to_numpy()
        mu, _ = _filter(ret_arr, alpha, vol_lambda)
        frames.append(sub.with_columns(
            pl.Series("signal", -mu),
        ))
    return pl.concat(frames).sort(["date", "ticker"])


# ═══════════════════════════════════════════════════════════════════════════
# FORWARD RETURNS
# ═══════════════════════════════════════════════════════════════════════════

def add_forward_returns(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    """fwd_kd = raw log return over next k days."""
    df = df.with_columns(
        pl.col("log_ret").cum_sum().over("ticker").alias("_cum")
    )
    for k in horizons:
        df = df.with_columns(
            (pl.col("_cum").shift(-k).over("ticker") - pl.col("_cum")).alias(
                f"fwd_{k}d"
            )
        )
    return df.drop("_cum")


# ═══════════════════════════════════════════════════════════════════════════
# IC + NW T-STAT
# ═══════════════════════════════════════════════════════════════════════════

def cross_sectional_ic(
    df: pl.DataFrame, signal_col: str, fwd_col: str
) -> np.ndarray:
    """Daily cross-sectional Spearman IC."""
    valid = df.filter(pl.col(fwd_col).is_not_null())
    ranked = valid.with_columns(
        pl.col(signal_col).rank().over("date").alias("_sr"),
        pl.col(fwd_col).rank().over("date").alias("_fr"),
    )
    ic_series = (
        ranked.group_by("date")
        .agg(pl.corr("_sr", "_fr").alias("ic"))
        .drop_nulls("ic")
        .sort("date")
    )
    return ic_series["ic"].to_numpy()


def newey_west_tstat(ic_arr: np.ndarray, max_lag: int) -> float:
    """
    Newey-West t-statistic for mean(IC) != 0.
    Lag set to forward horizon to account for overlapping returns.
    """
    n = len(ic_arr)
    if n < 2:
        return 0.0
    mu = np.mean(ic_arr)
    demean = ic_arr - mu

    gamma = np.zeros(max_lag + 1)
    for j in range(max_lag + 1):
        gamma[j] = np.dot(demean[:n - j], demean[j:]) / n

    nw_var = gamma[0]
    for j in range(1, max_lag + 1):
        w = 1.0 - j / (max_lag + 1.0)
        nw_var += 2.0 * w * gamma[j]

    se = np.sqrt(nw_var / n) if nw_var > 0 else 1e-8
    return mu / se


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def _heatmap(ax, data, title, fmt, cmap="Greens", vmin=0.0):
    vmax = np.max(data) if np.max(data) > vmin else vmin + 1e-6
    im = ax.imshow(data.T, aspect="auto", cmap=cmap, origin="lower",
                    vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("halflife (d)")
    ax.set_ylabel("forward horizon (d)")
    ax.set_xticks(range(n_hl))
    ax.set_xticklabels(HL_GRID, rotation=45, fontsize=7)
    ax.set_yticks(range(n_h))
    ax.set_yticklabels(HORIZONS)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(i, j, fmt.format(data[i, j]),
                    ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 62)
    print("  COUNTRY ETF REVERSAL — EWMA FILTER (VOL-NORMED)")
    print("=" * 62)

    # ── data ──
    print("\nFetching data...")
    df = fetch_data()
    date_range = df.select(
        pl.col("date").min().alias("start"),
        pl.col("date").max().alias("end"),
    )
    print(f"  {date_range[0,0]} to {date_range[0,1]}  "
          f"({df.n_unique('date')} trading days, {N_TICKERS} tickers)")

    print(f"  vol lambda: {VOL_LAMBDA}")
    print(f"  train: through {TRAIN_END.date()}")
    print(f"  test:  after {TRAIN_END.date()}")

    test_mask = pl.col("date") > TRAIN_END

    # ── grid search over halflife ──
    n_hl = len(HL_GRID)
    n_h = len(HORIZONS)

    ic_map = np.zeros((n_hl, n_h))
    icir_map = np.zeros((n_hl, n_h))
    tstat_map = np.zeros((n_hl, n_h))

    print(f"\n  Grid: {n_hl} halflife × {n_h} horizons")
    print("  Scanning...\n")

    for hi_l, hl in enumerate(HL_GRID):
        signals = extract_signals(df, hl, VOL_LAMBDA)
        signals = add_forward_returns(signals, HORIZONS)
        sig_oos = signals.filter(test_mask)

        for hi, h in enumerate(HORIZONS):
            ic_arr = cross_sectional_ic(sig_oos, "signal", f"fwd_{h}d")
            if len(ic_arr) == 0:
                continue
            mean_ic = np.mean(ic_arr)
            std_ic = np.std(ic_arr, ddof=1)
            icir = mean_ic / std_ic if std_ic > 0 else 0.0
            tstat = newey_west_tstat(ic_arr, max(h, 1))

            ic_map[hi_l, hi] = mean_ic
            icir_map[hi_l, hi] = icir
            tstat_map[hi_l, hi] = tstat

        alpha = halflife_to_alpha(hl)
        print(f"  hl={hl:>4d}d  α={alpha:.4f}  "
              f"IC@{HORIZONS[-1]}d={ic_map[hi_l, -1]:.4f}")

    # ── summary table ──
    print(f"\n{'─' * 78}")
    print(f"  {'halflife':>8}", end="")
    for h in HORIZONS:
        print(f"  IC@{h:>3d}d", end="")
    print()
    print(f"{'─' * 78}")
    for hi_l, hl in enumerate(HL_GRID):
        print(f"  {hl:>6d}d", end="")
        for hi in range(n_h):
            print(f"  {ic_map[hi_l, hi]:>7.3f}", end="")
        print()

    # ── heatmaps ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Country ETF Reversal (EWMA, vol-normed) — OOS  |  "
        f"vol λ={VOL_LAMBDA}",
        fontsize=12, fontweight="bold",
    )

    _heatmap(axes[0, 0], ic_map, "Mean IC", "{:.3f}")
    _heatmap(axes[0, 1], icir_map, "ICIR", "{:.2f}")
    _heatmap(axes[1, 0], tstat_map, "NW t-stat", "{:.2f}")

    # bottom right: IC decay curves
    ax3 = axes[1, 1]
    for hi_l, hl in enumerate(HL_GRID):
        ax3.plot(HORIZONS, ic_map[hi_l, :], marker="o", markersize=3,
                 label=f"hl={hl}")
    ax3.axhline(0, color="gray", linewidth=0.5)
    ax3.set_xlabel("forward horizon (d)")
    ax3.set_ylabel("mean IC (OOS)")
    ax3.set_title("IC Decay", fontsize=11)
    ax3.legend(fontsize=6, ncol=2)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("heatmaps.png", dpi=150, bbox_inches="tight")
    print("\n  Saved: heatmaps.png")

    print(f"\n{'=' * 62}")
    print("  DONE")
    print(f"{'=' * 62}\n")


if __name__ == "__main__":
    main()
