"""
leverage_experiment.py — completing the vol-targeting lesson.

We found that vol-targeting CAPPED at 1.0 reliably cut risk but didn't lift the
Sharpe ratio, because it could only ever scale DOWN. The textbook claim is that
the Sharpe benefit comes from also scaling UP (levering) in calm periods to keep
risk at the target. Let's test that directly: rerun the SAME strategy with the
size cap raised to 1x, 2x, 3x and watch the metrics.

What we expect if the theory holds:
  * annual vol should climb toward our ~50% target (the 1x version under-shot it)
  * return should rise as we hold more during calm uptrends
  * Sharpe should improve — the whole point
  * BUT max drawdown should also deepen — leverage cuts both ways.

IMPORTANT: this is a LEARNING demonstration only. Real leverage adds margin calls
and liquidation risk we do NOT model here, and we'd never wire it to a live bot.
"""

from vol_targeting import analyse, TARGET_ANN_VOL

CAPS = [1.0, 2.0, 3.0]
COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]


def main():
    print(f"Leverage sweep — target {TARGET_ANN_VOL:.0%} ann. vol, trend-gated vol-targeting.")
    print("Reference Sharpe (buy & hold / binary trend) shown first per coin.\n")

    sharpe_by_cap = {c: [] for c in CAPS}

    for sym in COINS:
        base = analyse(sym, max_leverage=1.0)
        print(f"  {sym}:  buy&hold Sharpe {base['hold']['sharpe']:.2f}   "
              f"binary-trend Sharpe {base['trend']['sharpe']:.2f}")
        print(f"    {'cap':>4} {'return':>9} {'maxDD':>8} {'annVol':>8} {'Sharpe':>8} {'avgExp':>8}")
        for cap in CAPS:
            v = analyse(sym, max_leverage=cap)["voltarget"]
            sharpe_by_cap[cap].append(v["sharpe"])
            print(f"    {cap:>3.0f}x {v['return_pct']:>8.0f}% {v['max_dd_pct']:>7.0f}% "
                  f"{v['ann_vol_pct']:>7.0f}% {v['sharpe']:>8.2f} {v['avg_exposure']*100:>7.0f}%")
        print()

    print("Average Sharpe across coins by leverage cap:")
    for cap in CAPS:
        avg = sum(sharpe_by_cap[cap]) / len(sharpe_by_cap[cap])
        print(f"  {cap:.0f}x  ->  {avg:.2f}")
    print("\nRead it: if average Sharpe rises from 1x to 2-3x, that confirms the missing")
    print("Sharpe came from being unable to lever UP. If drawdowns balloon at the same")
    print("time, that's the price — and exactly why leverage is dangerous in practice.")


if __name__ == "__main__":
    main()
