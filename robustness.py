"""
robustness.py — does the trend edge hold BEYOND BTC?

A result on one asset proves little — it might be a quirk of Bitcoin's history.
Robustness testing repeats the same experiment across many assets and asks:
does the effect show up CONSISTENTLY? If trend-following only helps on BTC, it's
noise. If it reliably tames drawdowns across coins, it's a real property.

For each coin we compare three strategies on daily candles:
    Buy & hold      -- benchmark
    Trend only      -- pure 200-MA timing (long in uptrend, cash in downtrend)
    Signal + Trend  -- the combo our dashboard uses
and report return AND max drawdown. We care most about DRAWDOWN: our backtests
suggested trend-following's real value is risk reduction, not bigger returns.
"""

from backtest import prepare, compute_scores, compute_trend, simulate

# A spread of coins with reasonably long histories (newer coins just return
# fewer candles — the harness handles that automatically).
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "LTCUSDT", "XRPUSDT",
           "ADAUSDT", "SOLUSDT", "DOGEUSDT"]
INTERVAL, CANDLES = "1d", 3000
THRESHOLD = 3
NEVER = 99   # impossible threshold => signal never fires => pure trend strategy


def main():
    print(f"Robustness test — {INTERVAL} candles, trend=200-MA, signal threshold={THRESHOLD}\n")
    header = (f"{'symbol':<9} {'years':>5} | {'hold%':>8} {'holdDD%':>8} | "
              f"{'trend%':>8} {'trendDD%':>8} | {'combo%':>8} {'comboDD%':>8} | {'trend edge':>10}")
    print(header)
    print("-" * len(header))

    beat_count = 0          # how many coins where Trend-only beat buy & hold on return
    dd_improved = 0         # how many coins where Trend-only had a SHALLOWER drawdown
    rows = 0

    for sym in SYMBOLS:
        try:
            df = prepare(sym, INTERVAL, CANDLES)
            if len(df) < 300:          # not enough history to be meaningful
                print(f"{sym:<9}  (skipped — only {len(df)} candles)")
                continue
            scores = compute_scores(df)
            trend = compute_trend(df, period=200)

            hold = simulate(df, scores, entry_threshold=THRESHOLD)  # for hold stats
            tr = simulate(df, scores, entry_threshold=NEVER, trend=trend)
            combo = simulate(df, scores, entry_threshold=THRESHOLD, trend=trend)

            years = len(df) / 365
            edge = tr["strategy_return_pct"] - hold["buy_hold_return_pct"]
            if edge > 0:
                beat_count += 1
            if tr["strategy_max_drawdown_pct"] > hold["buy_hold_max_drawdown_pct"]:
                dd_improved += 1   # less negative == shallower drop == better
            rows += 1

            print(f"{sym:<9} {years:>5.1f} | "
                  f"{hold['buy_hold_return_pct']:>7.0f}% {hold['buy_hold_max_drawdown_pct']:>7.0f}% | "
                  f"{tr['strategy_return_pct']:>7.0f}% {tr['strategy_max_drawdown_pct']:>7.0f}% | "
                  f"{combo['strategy_return_pct']:>7.0f}% {combo['strategy_max_drawdown_pct']:>7.0f}% | "
                  f"{edge:>+9.0f}")
        except Exception as e:
            print(f"{sym:<9}  (error: {e})")

    # --- Verdict across all coins -------------------------------------------
    print("\nSummary across", rows, "coins:")
    print(f"  Trend-only BEAT buy & hold on RETURN:   {beat_count}/{rows} coins")
    print(f"  Trend-only had a SHALLOWER drawdown:    {dd_improved}/{rows} coins")
    print("\nHow to read this:")
    print("  * If drawdown improves on MOST coins, trend-following's risk benefit is")
    print("    robust (the result we'd expect and trust).")
    print("  * Returns beating hold will be patchier — in strong bull coins, sitting")
    print("    out any downtrend costs upside. That's expected, not a failure.")
    print("  * This is still full-period (in-sample). A truly cautious next step is")
    print("    walk-forward testing per coin.")


if __name__ == "__main__":
    main()
