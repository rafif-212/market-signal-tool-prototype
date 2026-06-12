"""
survivorship_test.py — the honesty check: how does trend-following behave on a
coin that DIED?

Our walk-forward looked great, but only on coins that survived and mooned
(survivorship bias). The real test of a risk-management strategy is a disaster.
Terra LUNA is the textbook case: ~$116 in April 2022, then a near-total collapse
to ~$0 in May 2022 — a -99.96% wipeout that destroyed many portfolios.

We slice Binance's LUNAUSDT data to BEFORE 2022-07-01 so we only see the original
token's life (after that the ticker was reused by Terra 2.0). Then we compare:
    Buy & hold        -- you held LUNA through the collapse
    Trend-following   -- you exited to cash when price fell below its moving average
for a few trend look-backs. If trend-following exited before the worst of the
crash, that is the clearest possible demonstration of its real value: not bigger
gains, but not going to zero.
"""

import numpy as np

from data_feed import get_history
from indicators import add_all_indicators
from backtest import compute_trend, simulate

CUTOFF = "2022-07-01"   # keep only the ORIGINAL LUNA (pre-collapse + collapse)


def main():
    raw = get_history("LUNAUSDT", "1d", 3000)
    raw = raw[raw.index <= CUTOFF]                  # original-token life only
    df = add_all_indicators(raw).dropna()
    closes = df["close"].values
    zeros = np.zeros(len(df))                        # trend-only ignores the signal

    peak_date = df["close"].idxmax()
    print(f"LUNA data: {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    print(f"Peak ${df['close'].max():.2f} on {peak_date:%Y-%m-%d}, "
          f"ended ${closes[-1]:.4f}  (a {(closes[-1]/df['close'].max()-1)*100:.1f}% collapse)\n")

    # Buy & hold stats come out of any simulate() call.
    hold = simulate(df, zeros, entry_threshold=99)
    print(f"  {'strategy':<22} {'return':>10} {'max drawdown':>14} {'exited crash?':>16}")
    print("  " + "-" * 64)
    print(f"  {'Buy & hold':<22} {hold['buy_hold_return_pct']:>9.1f}% "
          f"{hold['buy_hold_max_drawdown_pct']:>13.1f}% {'NO — rode to ~0':>16}")

    # Trend-following with a few look-backs. NEVER threshold => pure trend rule.
    for period in [50, 100, 200]:
        trend = compute_trend(df, period=period)
        r = simulate(df, zeros, entry_threshold=99, trend=trend)

        # Find when it last exited to cash (position 0 after having been long),
        # to show it stepped aside before the collapse bottomed.
        position = np.zeros(len(df))
        desired = trend.astype(float)
        position[1:] = desired[:-1]
        in_mkt = position == 1
        last_long = df.index[in_mkt][-1] if in_mkt.any() else None
        exited = "YES" if (last_long is not None and last_long < df.index[-1]) else "no"
        when = f" (last long {last_long:%Y-%m-%d})" if last_long is not None else ""

        print(f"  {'Trend-following ' + str(period) + 'MA':<22} {r['strategy_return_pct']:>9.1f}% "
              f"{r['strategy_max_drawdown_pct']:>13.1f}% {exited + when:>16}")

    print("\nThe point:")
    print("  Buy & hold lost essentially everything. If trend-following's drawdown is")
    print("  dramatically smaller, it did its ONE job — capping the loss on a coin that")
    print("  went to zero. THIS is the survivorship-bias-free evidence for the strategy.")
    print("  (A coin can still gap down overnight below your exit — trend-following caps")
    print("  losses, it does not eliminate them.)")


if __name__ == "__main__":
    main()
