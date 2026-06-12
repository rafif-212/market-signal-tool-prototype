"""
indicators.py — Phase 2: turn raw prices into technical indicators.

Each function takes the OHLCV DataFrame from data_feed.py and ADDS new columns.
The goal isn't just to compute numbers — it's to understand what each one tells
you about whether momentum is turning bullish (up) or bearish (down).

None of these are crystal balls. They describe what price has *already* done and
hint at momentum. Traders combine several so a single noisy one doesn't fool them
— which is exactly what we'll do in signals.py.
"""

import pandas as pd


def add_moving_averages(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    """
    Simple Moving Average (SMA) = the average closing price over the last N candles.

    It smooths out noise so you can see the underlying trend. The classic read:
    when the FAST average crosses ABOVE the SLOW average, recent momentum is
    stronger than the longer trend -> bullish ("golden cross"). The opposite
    cross is bearish ("death cross").
    """
    df[f"sma_{fast}"] = df["close"].rolling(window=fast).mean()
    df[f"sma_{slow}"] = df["close"].rolling(window=slow).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    RSI (Relative Strength Index) = momentum oscillator from 0 to 100.

    It compares the size of recent gains to recent losses:
        RSI > 70  -> "overbought"  (price rose a lot fast; may pull back)
        RSI < 30  -> "oversold"    (price fell a lot fast; may bounce)
    It's a contrarian gauge — extremes often (not always!) precede reversals.
    """
    delta = df["close"].diff()                      # price change candle-to-candle
    gain = delta.clip(lower=0)                       # keep only the up moves
    loss = -delta.clip(upper=0)                      # keep only the down moves (as positive)

    # Wilder's smoothing (an exponential-style average) is the standard for RSI.
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / avg_loss                         # relative strength
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    MACD (Moving Average Convergence Divergence) — the one you asked about.

    It measures momentum as the gap between a fast and a slow EMA (exponential
    moving average — like SMA but weights recent prices more):

        macd      = EMA(12) - EMA(26)      -> momentum line
        signal    = EMA(9) of the macd     -> a smoothed version of it
        histogram = macd - signal          -> the gap between them

    How traders read it:
      * macd crosses ABOVE signal  -> momentum turning up   -> bullish
      * macd crosses BELOW signal  -> momentum turning down -> bearish
      * histogram growing  = momentum accelerating; shrinking = fading.
    The histogram flipping from negative to positive is a classic early
    "bull starting" hint (and vice-versa for bear).
    """
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()

    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """
    Bollinger Bands = a moving average with an envelope of +/- N standard
    deviations around it.

    The bands widen when the market is volatile and pinch in when it's quiet.
        price riding the UPPER band -> strong upward push (but maybe stretched)
        price riding the LOWER band -> strong downward push
        a very tight "squeeze"      -> calm before a potential big move
    """
    mid = df["close"].rolling(window=period).mean()
    std = df["close"].rolling(window=period).std()

    df["bb_mid"] = mid
    df["bb_upper"] = mid + num_std * std
    df["bb_lower"] = mid - num_std * std
    return df


def add_trend(df: pd.DataFrame, period: int = 200) -> pd.DataFrame:
    """
    The long-term market REGIME — the one thing our backtests showed actually
    matters. We compute a slow `period`-candle average and flag whether price is
    above it:
        trend_up = True   -> long-term UPTREND  (bias: ride it, stay long)
        trend_up = False  -> long-term DOWNTREND (bias: be defensive / cash)
    This single line (the classic "200-MA") did more for risk-adjusted returns
    in testing than all the other indicators combined.
    """
    df[f"sma_{period}"] = df["close"].rolling(window=period).mean()
    df["trend_up"] = df["close"] > df[f"sma_{period}"]
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience: apply every indicator above in one call."""
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_trend(df)
    return df


if __name__ == "__main__":
    # Quick self-test: fetch real data and show the latest indicator values.
    from data_feed import get_klines

    data = get_klines("BTCUSDT", "1m", 200)
    data = add_all_indicators(data)

    cols = ["close", "sma_20", "sma_50", "rsi", "macd", "macd_signal", "macd_hist"]
    print("Latest indicator readings (last 3 candles):")
    print(data[cols].tail(3).round(2))
