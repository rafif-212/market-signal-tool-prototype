"""
vol_targeting.py — position sizing by VOLATILITY (risk targeting).

Until now our position was binary: fully in (1) or fully out (0). But a calm
market and a chaotic market are not equally risky to hold at full size. Pros
size positions to target a CONSTANT amount of risk:

    position_size = target_volatility / recent_realized_volatility   (capped)

When the asset is quiet (low realized vol) you hold more; when it's wild you
automatically hold less, so every period contributes a similar amount of risk.
This usually doesn't raise raw return — it RAISES THE SHARPE RATIO (return per
unit of risk) and smooths the ride, which is what lets you actually stick with
a strategy instead of bailing at the worst moment.

We gate sizing with our validated trend regime: size-by-vol while in an uptrend,
sit in cash during a downtrend. We compare three strategies on each coin:
    Buy & hold
    Trend (binary)        -- our validated 0/1 strategy
    Trend + vol-target    -- continuous sizing, this file's contribution
and judge them mainly by SHARPE and drawdown, not raw return.

No leverage: size is capped at 1.0, so we only ever scale DOWN from full. (Real
vol-targeting funds lever UP calm periods; we skip that — leverage adds
liquidation risk that's out of scope for a learning project.)
"""

import numpy as np

from data_feed import get_history
from indicators import add_all_indicators
from backtest import compute_trend

FEE = 0.001              # charged on TURNOVER (size of each position change)
PERIODS_PER_YEAR = 365   # crypto trades every day
VOL_WINDOW = 20          # candles used to estimate recent realized volatility
TARGET_ANN_VOL = 0.50    # aim for ~50% annualised vol (tame *for crypto*)


def realized_vol(closes: np.ndarray, window: int = VOL_WINDOW) -> np.ndarray:
    """Rolling standard deviation of daily returns — our 'how wild is it lately' gauge."""
    ret = np.zeros(len(closes))
    ret[1:] = closes[1:] / closes[:-1] - 1
    vol = np.full(len(closes), np.nan)
    for i in range(window, len(closes)):
        vol[i] = ret[i - window:i].std()
    return vol


def simulate_sized(closes: np.ndarray, desired: np.ndarray, fee: float = FEE) -> dict:
    """
    Simulate a strategy whose desired position is a CONTINUOUS fraction in [0,1]
    (not just 0/1). Fees scale with turnover = |change in position|.
    """
    n = len(closes)
    position = np.zeros(n)
    position[1:] = desired[:-1]              # one-candle execution delay
    position = np.nan_to_num(position)

    price_ret = np.zeros(n)
    price_ret[1:] = closes[1:] / closes[:-1] - 1

    turnover = np.zeros(n)
    turnover[1:] = np.abs(position[1:] - position[:-1])
    strat_ret = position * price_ret - turnover * fee

    eq = np.cumprod(1 + strat_ret)
    total = (eq[-1] - 1) * 100
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100

    # Sharpe: average return / volatility of return, annualised. The headline
    # metric for risk-adjusted performance.
    sd = strat_ret.std()
    sharpe = (strat_ret.mean() / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else 0.0

    ann_vol = sd * np.sqrt(PERIODS_PER_YEAR) * 100
    return {"return_pct": total, "max_dd_pct": dd, "sharpe": sharpe,
            "ann_vol_pct": ann_vol, "avg_exposure": position.mean(),
            "equity": eq, "strat_ret": strat_ret}


def buy_hold_stats(closes: np.ndarray) -> dict:
    """Same metrics for buy & hold, so the comparison is apples-to-apples."""
    return simulate_sized(closes, np.ones(len(closes)), fee=0.0)


def analyse(symbol: str, interval: str = "1d", candles: int = 3000,
            max_leverage: float = 1.0) -> dict:
    df = add_all_indicators(get_history(symbol, interval, candles)).dropna()
    closes = df["close"].values
    trend = compute_trend(df, period=150).astype(float)   # responsive regime
    vol = realized_vol(closes)

    # Volatility-targeted size, gated by the trend regime. max_leverage lets the
    # dial scale ABOVE 1.0 in calm periods (borrowing to hold more) instead of
    # only scaling down — that's the half of the mechanism a 1.0 cap removes.
    target_daily = TARGET_ANN_VOL / np.sqrt(PERIODS_PER_YEAR)
    raw_size = np.divide(target_daily, vol, out=np.zeros_like(vol), where=~np.isnan(vol) & (vol > 0))
    size = np.clip(raw_size, 0.0, max_leverage)
    vt_desired = np.where(trend > 0, size, 0.0)           # size in uptrend, cash in downtrend

    return {
        "symbol": symbol,
        "hold": buy_hold_stats(closes),
        "trend": simulate_sized(closes, trend),            # binary 0/1
        "voltarget": simulate_sized(closes, vt_desired),   # continuous sizing
    }


def main():
    print(f"Volatility targeting — {VOL_WINDOW}-candle vol, target {TARGET_ANN_VOL:.0%} ann. vol, "
          f"trend gate=150MA, no leverage (cap 1.0)\n")
    print(f"  {'coin':<8} {'strategy':<18} {'return':>9} {'maxDD':>8} {'annVol':>8} {'Sharpe':>8} {'avgExp':>8}")
    print("  " + "-" * 70)

    sharpe_win = 0
    coins = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
    for sym in coins:
        a = analyse(sym)
        for label, key in [("Buy & hold", "hold"), ("Trend (binary)", "trend"),
                           ("Trend + vol-target", "voltarget")]:
            s = a[key]
            exp = "100%" if key == "hold" else f"{s['avg_exposure']*100:.0f}%"
            print(f"  {sym if label=='Buy & hold' else '':<8} {label:<18} "
                  f"{s['return_pct']:>8.0f}% {s['max_dd_pct']:>7.0f}% "
                  f"{s['ann_vol_pct']:>7.0f}% {s['sharpe']:>8.2f} {exp:>8}")
        if a["voltarget"]["sharpe"] > a["trend"]["sharpe"]:
            sharpe_win += 1
        print()

    print(f"Vol-targeting improved Sharpe vs the binary trend strategy on "
          f"{sharpe_win}/{len(coins)} coins.")
    print("What to look for: vol-targeting should show LOWER annual vol and a SMOOTHER")
    print("ride (smaller drawdown) with a BETTER or similar Sharpe — even if raw return")
    print("drops (we never lever up, so average exposure is below 100%). Higher Sharpe")
    print("with less pain is the win; raw return is not the goal here.")


if __name__ == "__main__":
    main()
