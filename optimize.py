"""
optimize.py — the antidote to overfitting: TRAIN/TEST validation.

Earlier we found that on one slice of data, a particular setting "beat the
market." The danger: if you try enough settings, ONE will look great by pure
luck. That's overfitting, and it's how beginners blow up real accounts.

The professional fix is an out-of-sample test:
  1. Split history into TRAIN (older data) and TEST (newer data).
  2. Find the best setting using ONLY the train data.
  3. Lock it in, then judge it on the test data it has never seen.
If the edge survives on unseen data, it *might* be real. If it evaporates
(it usually does), the edge was a mirage. Either way you've learned the truth
instead of fooling yourself.

This also demonstrates stop-losses: we search over both the entry threshold and
an optional stop-loss level.
"""

import numpy as np

from backtest import prepare, compute_scores, simulate

# The settings we'll search over.
THRESHOLDS = [1, 2, 3]
STOP_LOSSES = [None, 0.03, 0.05, 0.10]   # None = no stop, or 3% / 5% / 10%


def split_train_test(df, scores, train_frac: float = 0.7):
    """Older `train_frac` of the data is TRAIN; the newer remainder is TEST."""
    cut = int(len(df) * train_frac)
    return (df.iloc[:cut], scores[:cut]), (df.iloc[cut:], scores[cut:])


def score_of(result: dict) -> float:
    """How we rank a setting: return minus a penalty for deep drawdowns.

    Pure return rewards reckless strategies that just got lucky in an uptrend.
    Subtracting the drawdown nudges us toward settings that were also less
    painful to hold — a crude but useful 'risk-adjusted' preference.
    """
    return result["strategy_return_pct"] + 0.5 * result["strategy_max_drawdown_pct"]


def optimize(symbol: str = "BTCUSDT", interval: str = "4h", candles: int = 3000):
    # Fetch + score ONCE, then reuse for every setting and both splits.
    df = prepare(symbol, interval, candles)
    scores = compute_scores(df)
    (train_df, train_scores), (test_df, test_scores) = split_train_test(df, scores)

    print(f"=== Optimising {symbol} {interval} ===")
    print(f"TRAIN: {train_df.index[0]:%Y-%m-%d} .. {train_df.index[-1]:%Y-%m-%d}  ({len(train_df)} candles)")
    print(f"TEST : {test_df.index[0]:%Y-%m-%d} .. {test_df.index[-1]:%Y-%m-%d}  ({len(test_df)} candles)\n")

    # --- 1. Search every setting on TRAIN, keep the best by our ranking ------
    print("Searching settings on TRAIN data...")
    print(f"  {'thresh':>6} {'stop':>6} {'return%':>9} {'maxDD%':>8} {'trades':>7} {'rank':>8}")
    best = None
    for thr in THRESHOLDS:
        for sl in STOP_LOSSES:
            r = simulate(train_df, train_scores, entry_threshold=thr, stop_loss_pct=sl)
            rank = score_of(r)
            sl_label = "none" if sl is None else f"{sl:.0%}"
            print(f"  {thr:>6} {sl_label:>6} {r['strategy_return_pct']:>8.1f}% "
                  f"{r['strategy_max_drawdown_pct']:>7.1f}% {r['n_trades']:>7} {rank:>8.1f}")
            if best is None or rank > best["rank"]:
                best = {"thr": thr, "sl": sl, "rank": rank, "train": r}

    sl_label = "none" if best["sl"] is None else f"{best['sl']:.0%}"
    print(f"\nBest on TRAIN: threshold={best['thr']}, stop_loss={sl_label}  "
          f"(train return {best['train']['strategy_return_pct']:+.1f}%)")

    # --- 2. The moment of truth: apply it to unseen TEST data ----------------
    test = simulate(test_df, test_scores, entry_threshold=best["thr"], stop_loss_pct=best["sl"])
    hold_test = test["buy_hold_return_pct"]

    print("\n--- OUT-OF-SAMPLE RESULT (data the optimiser never saw) ---")
    print(f"  Strategy return : {test['strategy_return_pct']:+8.2f}%")
    print(f"  Buy & hold      : {hold_test:+8.2f}%")
    print(f"  Strategy max DD : {test['strategy_max_drawdown_pct']:8.2f}%")
    print(f"  Trades          : {test['n_trades']}")

    edge = test["strategy_return_pct"] - hold_test
    print()
    if edge > 0:
        print(f"  => Edge SURVIVED out-of-sample: beat buy & hold by {edge:+.2f} points.")
        print("     Encouraging — but test more symbols/periods before believing it.")
    else:
        print(f"  => Edge VANISHED out-of-sample: lost to buy & hold by {edge:.2f} points.")
        print("     This is the normal result. The 'winning' setting was overfit to")
        print("     the past. THIS is the lesson — you just avoided a real-money trap.")


if __name__ == "__main__":
    optimize("BTCUSDT", "4h", candles=3000)
