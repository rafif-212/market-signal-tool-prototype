"""
compare_strategies.py — does a trend filter turn "avoid bad markets" into a
real edge that also CAPTURES bull runs?

We compare four approaches on the same data:
  1. Buy & hold              -- the benchmark
  2. Signal only             -- our indicator votes (hops in and out)
  3. Trend only              -- pure 200-MA timing: long in uptrends, cash in
                                downtrends, ignoring the short-term signal
  4. Signal + Trend (combo)  -- ride confirmed uptrends, use the signal to pick
                                spots only during downtrends

Then we validate the combo OUT-OF-SAMPLE (train/test) so we don't fool ourselves.

We use DAILY candles because they span years here — long enough to include real
bull markets, which is exactly where the old signal-only strategy failed.
"""

from backtest import prepare, compute_scores, compute_trend, simulate
from optimize import split_train_test

SYMBOL, INTERVAL, CANDLES = "BTCUSDT", "1d", 3000
THRESHOLD = 3          # our best entry threshold from earlier experiments
NEVER = 99            # an impossible threshold => "signal never goes long" (trend-only)


def row(name, r):
    edge = r["strategy_return_pct"] - r["buy_hold_return_pct"]
    print(f"  {name:<20} {r['strategy_return_pct']:>10.1f}% {r['strategy_max_drawdown_pct']:>9.1f}% "
          f"{r['n_trades']:>7} {r['time_in_market_pct']:>8.1f}% {edge:>+9.1f}")


def main():
    df = prepare(SYMBOL, INTERVAL, CANDLES)
    scores = compute_scores(df)
    trend = compute_trend(df, period=200)

    print(f"=== {SYMBOL} {INTERVAL}  ({df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}, "
          f"{len(df)} candles) ===\n")
    print(f"  {'strategy':<20} {'return':>11} {'maxDD':>10} {'trades':>7} {'in mkt':>9} {'edge':>10}")
    print("  " + "-" * 70)

    # 1 & benchmark is embedded in every result's buy_hold_return_pct.
    hold = simulate(df, scores, entry_threshold=THRESHOLD)  # any call gives hold stats
    print(f"  {'Buy & hold':<20} {hold['buy_hold_return_pct']:>10.1f}% "
          f"{hold['buy_hold_max_drawdown_pct']:>9.1f}% {1:>7} {100.0:>8.1f}% {0.0:>+9.1f}")
    row("Signal only", simulate(df, scores, entry_threshold=THRESHOLD))
    row("Trend only", simulate(df, scores, entry_threshold=NEVER, trend=trend))
    row("Signal + Trend", simulate(df, scores, entry_threshold=THRESHOLD, trend=trend))

    # --- Out-of-sample check for the combo ----------------------------------
    (tr_df, tr_sc), (te_df, te_sc) = split_train_test(df, scores)
    tr_trend, te_trend = trend[: len(tr_df)], trend[len(tr_df):]

    print(f"\n--- Out-of-sample validation of 'Signal + Trend' ---")
    print(f"TRAIN {tr_df.index[0]:%Y-%m-%d}..{tr_df.index[-1]:%Y-%m-%d}, "
          f"TEST {te_df.index[0]:%Y-%m-%d}..{te_df.index[-1]:%Y-%m-%d}\n")
    tr = simulate(tr_df, tr_sc, entry_threshold=THRESHOLD, trend=tr_trend)
    te = simulate(te_df, te_sc, entry_threshold=THRESHOLD, trend=te_trend)
    print(f"  TRAIN: strategy {tr['strategy_return_pct']:+.1f}% vs hold {tr['buy_hold_return_pct']:+.1f}%  "
          f"(edge {tr['strategy_return_pct']-tr['buy_hold_return_pct']:+.1f})")
    print(f"  TEST : strategy {te['strategy_return_pct']:+.1f}% vs hold {te['buy_hold_return_pct']:+.1f}%  "
          f"(edge {te['strategy_return_pct']-te['buy_hold_return_pct']:+.1f})")

    print("\nWhat to look for:")
    print("  * Did 'Signal + Trend' capture more upside than 'Signal only' while")
    print("    keeping a smaller drawdown than 'Buy & hold'? That's the goal.")
    print("  * Did the TEST edge stay positive? If it collapsed, the filter was")
    print("    overfit. Risk-adjusted (return vs drawdown) matters more than raw return.")


if __name__ == "__main__":
    main()
