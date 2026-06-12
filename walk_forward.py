"""
walk_forward.py — the gold-standard validation: WALK-FORWARD analysis.

A single train/test split (optimize.py) still picks ONE setting for all of the
future. Real trading isn't like that — you'd periodically re-tune as new data
arrives. Walk-forward simulates exactly that, and it's the most honest backtest
short of trading live:

    [---- in-sample (tune here) ----][-- out-of-sample (trade here) --]
                  roll forward by the out-of-sample length, repeat:
            [---- in-sample ----][-- out-of-sample --]
                          [---- in-sample ----][-- out-of-sample --]

At each step we choose the best setting using ONLY the in-sample window, then
record performance on the next out-of-sample window the optimiser never saw.
We stitch every out-of-sample window into one continuous "walk-forward" equity
curve. That curve is the closest thing to "what you'd actually have earned,
re-tuning as you went". No hindsight, no single lucky parameter.

We also print which setting got chosen at each step: if it jumps around wildly,
the strategy is unstable (a red flag); if it's fairly steady, more trustworthy.
"""

import numpy as np

from backtest import prepare, compute_scores, compute_trend

FEE = 0.001
IN_SAMPLE = 365     # candles to tune on (~1 year of daily data)
OUT_SAMPLE = 90     # candles to then trade unseen (~3 months)
TREND_PERIODS = [100, 150, 200, 250]
THRESHOLDS = [2, 3]


def desired_positions(scores, trend, threshold):
    """Combo rule: ride uptrends (trend True -> long), else defer to the signal."""
    signal_long = (scores >= threshold).astype(float)
    return np.where(trend, 1.0, signal_long)


def returns_from_positions(closes, desired):
    """
    Turn a desired-position array into per-candle strategy returns, applying the
    one-candle delay (act next candle) and a fee on every position change.
    Returns an array the same length as closes (first element 0).
    """
    n = len(closes)
    position = np.zeros(n)
    position[1:] = desired[:-1]                 # one-candle execution delay

    price_ret = np.zeros(n)
    price_ret[1:] = closes[1:] / closes[:-1] - 1
    strat_ret = position * price_ret

    trades = np.zeros(n, dtype=bool)
    trades[1:] = position[1:] != position[:-1]
    return strat_ret - trades * FEE


def perf(strat_ret):
    """Total return % and max drawdown % for a return series."""
    eq = np.cumprod(1 + strat_ret)
    total = (eq[-1] - 1) * 100
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    return total, dd, eq


def risk_score(total, dd):
    """Rank settings by return plus a penalty for deep drawdowns (same as optimize.py)."""
    return total + 0.5 * dd


def walk_forward(symbol="BTCUSDT", interval="1d", candles=3000, verbose=True):
    df = prepare(symbol, interval, candles)
    closes = df["close"].values
    scores = compute_scores(df)
    # Precompute the trend regime for every candidate look-back, on the FULL
    # series (so each one's 200-ish-candle lookback is continuous).
    trends = {p: compute_trend(df, period=p) for p in TREND_PERIODS}

    n = len(df)
    wf_desired = np.full(n, np.nan)   # the position we'll actually trade, OOS only
    choices = []

    seg_start = 0
    while seg_start + IN_SAMPLE + 1 < n:
        is_lo, is_hi = seg_start, seg_start + IN_SAMPLE          # in-sample range
        oos_lo, oos_hi = is_hi, min(is_hi + OUT_SAMPLE, n)       # out-of-sample range

        # --- tune on in-sample only ---
        best = None
        for period in TREND_PERIODS:
            for thr in THRESHOLDS:
                des = desired_positions(scores[is_lo:is_hi], trends[period][is_lo:is_hi], thr)
                total, dd, _ = perf(returns_from_positions(closes[is_lo:is_hi], des))
                rscore = risk_score(total, dd)
                if best is None or rscore > best["rscore"]:
                    best = {"period": period, "thr": thr, "rscore": rscore}

        # --- apply chosen setting to the unseen out-of-sample window ---
        wf_desired[oos_lo:oos_hi] = desired_positions(
            scores[oos_lo:oos_hi], trends[best["period"]][oos_lo:oos_hi], best["thr"])
        choices.append((df.index[oos_lo], df.index[min(oos_hi, n) - 1], best["period"], best["thr"]))

        seg_start += OUT_SAMPLE

    # --- Build the stitched walk-forward result over the OOS region ----------
    traded = ~np.isnan(wf_desired)
    first = np.argmax(traded)                 # first index we actually traded
    region = slice(first, n)
    desired_region = np.nan_to_num(wf_desired[region])   # NaN tail (if any) -> flat
    closes_region = closes[region]

    wf_ret = returns_from_positions(closes_region, desired_region)
    wf_total, wf_dd, _ = perf(wf_ret)

    hold_total = (closes_region[-1] / closes_region[0] - 1) * 100
    hold_eq = closes_region / closes_region[0]
    hold_dd = (hold_eq / np.maximum.accumulate(hold_eq) - 1).min() * 100

    if verbose:
        print(f"=== Walk-forward: {symbol} {interval} "
              f"({df.index[first]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}) ===")
        print(f"  Tuning window {IN_SAMPLE}, trading window {OUT_SAMPLE}, "
              f"{len(choices)} steps\n")
        print(f"  Walk-forward strategy : {wf_total:+8.1f}%   max DD {wf_dd:7.1f}%")
        print(f"  Buy & hold            : {hold_total:+8.1f}%   max DD {hold_dd:7.1f}%")
        edge = wf_total - hold_total
        print(f"  Edge (return)         : {edge:+8.1f} points")
        print(f"  Drawdown improvement  : {hold_dd - wf_dd:+8.1f} points "
              f"({'shallower' if wf_dd > hold_dd else 'deeper'} than hold)\n")

        # Show how stable the chosen settings were over time.
        from collections import Counter
        combo_counts = Counter((p, t) for _, _, p, t in choices)
        print("  Settings chosen over time (period, threshold) -> times picked:")
        for (p, t), c in combo_counts.most_common():
            print(f"    trend={p:<3} thr={t}  ->  {c}")

    return {
        "symbol": symbol, "wf_return_pct": wf_total, "wf_max_dd_pct": wf_dd,
        "hold_return_pct": hold_total, "hold_max_dd_pct": hold_dd, "choices": choices,
    }


if __name__ == "__main__":
    print("Walk-forward across several coins (this runs a few thousand sims, give it a moment):\n")
    results = []
    for sym in ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "SOLUSDT"]:
        r = walk_forward(sym, "1d", 3000)
        results.append(r)
        print()

    print("=" * 64)
    print("SUMMARY (walk-forward = honest out-of-sample, re-tuned as you go):")
    print(f"  {'symbol':<9} {'WF ret%':>9} {'hold%':>9} {'WF DD%':>8} {'holdDD%':>8} {'DD better?':>11}")
    dd_better = 0
    for r in results:
        better = r["wf_max_dd_pct"] > r["hold_max_dd_pct"]
        dd_better += better
        print(f"  {r['symbol']:<9} {r['wf_return_pct']:>8.0f}% {r['hold_return_pct']:>8.0f}% "
              f"{r['wf_max_dd_pct']:>7.0f}% {r['hold_max_dd_pct']:>7.0f}% {('YES' if better else 'no'):>11}")
    print(f"\n  Drawdown was shallower than buy & hold on {dd_better}/{len(results)} coins,")
    print("  using ONLY past data to choose settings. If that holds, the risk benefit")
    print("  is real and tradeable — not hindsight. Returns vs hold stay patchy (expected).")
