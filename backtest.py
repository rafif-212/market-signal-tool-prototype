"""
backtest.py — Phase 5: would our signal actually have made money?

We replay history candle by candle. At each step we compute the SAME signal
our live tool uses, decide a position, and track a pretend portfolio. Then we
compare it against the dumbest possible strategy: buy and hold.

THE GOLDEN RULE: no lookahead bias. When deciding what to do at candle i, we
may only use information available AT candle i. We enforce this by acting on
the signal from the PREVIOUS candle (you can't trade on a candle's close until
it has closed), and by only ever feeding the model data up to that point.

Architecture note: computing the signal SCORE at every candle is the slow part,
and the score doesn't depend on our threshold or stop-loss. So we split the work:
    compute_scores()  -> slow, run ONCE per dataset
    simulate()        -> fast, run many times with different settings
This is what makes the train/test validation in optimize.py quick.

Honest limitations:
  * Indicators only — news sentiment can't be backtested without a timestamped
    historical headline archive, which the free feeds don't give us.
  * We model a trading fee but ignore slippage and market impact. Real results
    are usually WORSE than a backtest.
  * Winning on past data never guarantees future profit.
"""

import numpy as np
import pandas as pd

from data_feed import get_history
from indicators import add_all_indicators
from signals import generate_signal

FEE = 0.001  # 0.1% per trade, Binance's typical spot taker fee


def prepare(symbol: str = "BTCUSDT", interval: str = "1h", candles: int = 3000) -> pd.DataFrame:
    """Fetch history and attach indicators, dropping warm-up rows with NaNs."""
    df = add_all_indicators(get_history(symbol, interval, candles))
    return df.dropna()


def compute_scores(df: pd.DataFrame, warmup: int = 60) -> np.ndarray:
    """
    The SLOW step (run once): the raw signal score at every candle, using only
    data available up to that candle. Before `warmup` we output 0 (not enough
    history for the indicators to be meaningful).
    """
    n = len(df)
    scores = np.zeros(n)
    for i in range(warmup, n):
        window = df.iloc[: i + 1]            # only data up to & including candle i
        scores[i] = generate_signal(window)["score"]
    return scores


def compute_trend(df: pd.DataFrame, period: int = 200) -> np.ndarray:
    """
    The long-term market REGIME: True where price is above its `period`-candle
    average (an uptrend), False otherwise (a downtrend). This is the classic
    "200-MA" regime gauge. Computed on the full dataset so the lookback is
    continuous (don't compute it on a tiny slice). NaN warm-up rows -> False.
    """
    sma_long = df["close"].rolling(window=period).mean()
    return (df["close"] > sma_long).fillna(False).values


def simulate(df: pd.DataFrame, scores: np.ndarray, entry_threshold: int = 1,
             stop_loss_pct: float | None = None, trend: np.ndarray | None = None,
             fee: float = FEE) -> dict:
    """
    The FAST step (run many times): given precomputed scores, simulate a
    long/flat strategy and return stats + equity curves.

    entry_threshold: hold the asset only when score >= this. Higher = pickier,
                     fewer trades, fewer fees.
    stop_loss_pct:   if set (e.g. 0.05 = 5%), exit immediately when price falls
                     this far below our entry price — caps the loss per trade.
    trend:           optional regime array from compute_trend. When given, we
                     RIDE confirmed uptrends (hold long whenever trend is True,
                     ignoring the short-term signal) and fall back to the signal
                     only in downtrends. This is what lets us capture bull runs
                     instead of hopping in and out of them.
    """
    closes = df["close"].values
    n = len(df)

    # Desired position (1 = hold asset, 0 = cash), acted on with a one-candle
    # delay so we never trade on information we couldn't have had.
    signal_long = (scores >= entry_threshold).astype(float)
    if trend is None:
        desired = signal_long
    else:
        # Uptrend -> ride it (always long). Downtrend -> defer to the signal.
        desired = np.where(trend, 1.0, signal_long)
    position = np.zeros(n)
    position[1:] = desired[:-1]

    # Apply a stop-loss by walking the series: once in a position we remember our
    # entry price; if price drops stop_loss_pct below it, we force-exit (0) until
    # the signal makes us re-enter. This needs a loop (it's path-dependent).
    if stop_loss_pct is not None:
        entry_price = None
        for i in range(1, n):
            if position[i] == 1:
                if entry_price is None:
                    entry_price = closes[i - 1]            # entered at prev close
                elif closes[i] <= entry_price * (1 - stop_loss_pct):
                    position[i] = 0                        # stopped out
                    entry_price = None
            else:
                entry_price = None

    # Returns: we only earn the price move on candles we actually held.
    price_ret = np.zeros(n)
    price_ret[1:] = closes[1:] / closes[:-1] - 1
    strat_ret = position * price_ret

    # Charge a fee every time the position changes (a trade).
    trades_mask = np.zeros(n, dtype=bool)
    trades_mask[1:] = position[1:] != position[:-1]
    strat_ret = strat_ret - trades_mask * fee

    strat_equity = np.cumprod(1 + strat_ret)
    hold_equity = closes / closes[0]

    def total_return(eq):
        return (eq[-1] - 1) * 100

    def max_drawdown(eq):
        running_max = np.maximum.accumulate(eq)
        return (eq / running_max - 1).min() * 100

    invested = position == 1
    wins = (price_ret[invested] > 0).sum()
    win_rate = (wins / invested.sum() * 100) if invested.sum() else 0.0

    return {
        "candles_tested": n,
        "period": f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}",
        "strategy_return_pct": total_return(strat_equity),
        "buy_hold_return_pct": total_return(hold_equity),
        "strategy_max_drawdown_pct": max_drawdown(strat_equity),
        "buy_hold_max_drawdown_pct": max_drawdown(hold_equity),
        "n_trades": int(trades_mask.sum()),
        "win_rate_pct": win_rate,
        "time_in_market_pct": invested.mean() * 100,
        "equity_curve": strat_equity,
        "hold_curve": hold_equity,
        "index": df.index,
    }


def run_backtest(symbol: str = "BTCUSDT", interval: str = "1h", candles: int = 3000,
                 warmup: int = 60, entry_threshold: int = 1,
                 stop_loss_pct: float | None = None) -> dict:
    """Convenience: prepare data, compute scores, and simulate in one call."""
    df = prepare(symbol, interval, candles)
    scores = compute_scores(df, warmup)
    result = simulate(df, scores, entry_threshold, stop_loss_pct)
    result["symbol"] = symbol
    result["interval"] = interval
    return result


def print_report(r: dict) -> None:
    print(f"Backtest: {r.get('symbol','?')} {r.get('interval','?')}  "
          f"({r['period']}, {r['candles_tested']} candles)\n")
    print(f"  Strategy return : {r['strategy_return_pct']:+8.2f}%")
    print(f"  Buy & hold      : {r['buy_hold_return_pct']:+8.2f}%   <- the benchmark to beat")
    print(f"  Strategy max DD : {r['strategy_max_drawdown_pct']:8.2f}%  (biggest drop you'd have endured)")
    print(f"  Buy & hold max DD: {r['buy_hold_max_drawdown_pct']:7.2f}%")
    print(f"  Trades          : {r['n_trades']}")
    print(f"  Win rate        : {r['win_rate_pct']:.1f}%  (of candles while invested)")
    print(f"  Time in market  : {r['time_in_market_pct']:.1f}%")

    edge = r["strategy_return_pct"] - r["buy_hold_return_pct"]
    print()
    if edge > 0:
        print(f"  => Strategy BEAT buy & hold by {edge:+.2f} percentage points on this slice.")
    else:
        print(f"  => Strategy LOST to buy & hold by {edge:.2f} points here. Very common!")
    print("  Reminder: one historical slice proves nothing. Validate out-of-sample")
    print("  (see optimize.py) before trusting any of it.")


if __name__ == "__main__":
    result = run_backtest("BTCUSDT", "1h", candles=3000)
    print_report(result)
