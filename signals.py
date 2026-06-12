"""
signals.py — Phase 3: combine indicators into ONE bull/bear signal.

Philosophy: no single indicator is trustworthy alone — each is noisy and gives
false alarms. So we let several indicators "vote". Each contributes a score:
    +1 / +2  = bullish (favours buying / a bull move starting)
    -1 / -2  = bearish (favours selling / a bear move starting)
We sum the votes into a total score and translate it into a plain-English
verdict. Crucially we also return the REASONS, so you learn what drove it and
never trade a number you don't understand.

This is intentionally simple and rule-based. Later (Phase 5) we'll BACKTEST it
to see whether these rules would actually have made money — that's the only
honest way to judge a signal.
"""

import pandas as pd


def generate_signal(df: pd.DataFrame, sentiment_score: float | None = None,
                    trend_up: bool | None = None) -> dict:
    """
    Look at the most recent candle's indicators and produce a signal.

    Expects a DataFrame that already has indicators (run add_all_indicators).
    sentiment_score: optional news-mood number from news_sentiment.analyze_news
                     (-1 bearish .. +1 bullish). If given, it adds one more vote.
    trend_up:        optional long-term regime (from indicators' trend_up column).
                     When provided, the VERDICT becomes regime-first — matching
                     the strategy our backtests showed actually works: ride
                     uptrends, stay defensive in downtrends, and let the
                     short-term score only matter inside a downtrend.

    Returns a dict with: score (the tactical indicator vote), verdict (the
    recommended stance), regime, and human-readable reasons.
    """
    last = df.iloc[-1]       # the most recent (current) candle
    prev = df.iloc[-2]       # the one before it (to detect crossovers)

    score = 0
    reasons = []

    # --- 1. MACD crossover (momentum turning) -------------------------------
    # A crossover THIS candle is a fresh, strong signal -> weight it 2.
    macd_cross_up = prev["macd"] <= prev["macd_signal"] and last["macd"] > last["macd_signal"]
    macd_cross_down = prev["macd"] >= prev["macd_signal"] and last["macd"] < last["macd_signal"]
    if macd_cross_up:
        score += 2
        reasons.append("MACD just crossed UP (bullish momentum starting) [+2]")
    elif macd_cross_down:
        score -= 2
        reasons.append("MACD just crossed DOWN (bearish momentum starting) [-2]")
    elif last["macd"] > last["macd_signal"]:
        score += 1
        reasons.append("MACD above its signal line (momentum up) [+1]")
    else:
        score -= 1
        reasons.append("MACD below its signal line (momentum down) [-1]")

    # --- 2. Moving-average trend --------------------------------------------
    if last["sma_20"] > last["sma_50"]:
        score += 1
        reasons.append("Fast MA above slow MA (uptrend) [+1]")
    else:
        score -= 1
        reasons.append("Fast MA below slow MA (downtrend) [-1]")

    # --- 3. RSI extremes (contrarian) ---------------------------------------
    # Overbought/oversold hint at a possible reversal AGAINST the recent move.
    rsi = last["rsi"]
    if rsi < 30:
        score += 1
        reasons.append(f"RSI {rsi:.0f} < 30 (oversold, may bounce up) [+1]")
    elif rsi > 70:
        score -= 1
        reasons.append(f"RSI {rsi:.0f} > 70 (overbought, may pull back) [-1]")
    else:
        reasons.append(f"RSI {rsi:.0f} (neutral) [0]")

    # --- 4. Bollinger position ----------------------------------------------
    if last["close"] < last["bb_lower"]:
        score += 1
        reasons.append("Price below lower Bollinger band (stretched down, may rebound) [+1]")
    elif last["close"] > last["bb_upper"]:
        score -= 1
        reasons.append("Price above upper Bollinger band (stretched up, may fall) [-1]")

    # --- 5. News sentiment (optional extra vote) ----------------------------
    # Only counts when sentiment is clearly one-sided (|score| >= 0.05, VADER's
    # own neutral threshold). News is noisy, so we give it a modest weight of 1.
    if sentiment_score is not None:
        if sentiment_score >= 0.05:
            score += 1
            reasons.append(f"News mood positive ({sentiment_score:+.2f}) [+1]")
        elif sentiment_score <= -0.05:
            score -= 1
            reasons.append(f"News mood negative ({sentiment_score:+.2f}) [-1]")
        else:
            reasons.append(f"News mood neutral ({sentiment_score:+.2f}) [0]")

    # --- Translate into a verdict -------------------------------------------
    # Two modes:
    #  (a) No regime given  -> the original tactical score verdict. Used by the
    #      backtester's compute_scores, which only needs the raw score.
    #  (b) Regime given      -> REGIME-FIRST verdict. This is the evidence-based
    #      stance: the long-term trend leads, the tactical score is secondary.
    if trend_up is None:
        regime = "UNKNOWN"
        if score >= 3:
            verdict = "STRONG BUY"
        elif score >= 1:
            verdict = "BUY / LEAN BULLISH"
        elif score <= -3:
            verdict = "STRONG SELL"
        elif score <= -1:
            verdict = "SELL / LEAN BEARISH"
        else:
            verdict = "NEUTRAL / WAIT"
    elif trend_up:
        regime = "UPTREND"
        reasons.insert(0, "Long-term regime: UPTREND (price above 200-MA) -> bias LONG")
        if score <= -3:
            verdict = "LONG, BUT CAUTION (strong bearish momentum in an uptrend)"
        else:
            verdict = "LONG — ride the uptrend"
    else:
        regime = "DOWNTREND"
        reasons.insert(0, "Long-term regime: DOWNTREND (price below 200-MA) -> be defensive")
        if score >= 3:
            verdict = "TACTICAL LONG (strong bounce signal in a downtrend — risky)"
        else:
            verdict = "CASH / STAY OUT — defensive (downtrend)"

    return {"score": score, "verdict": verdict, "regime": regime, "reasons": reasons}


if __name__ == "__main__":
    from data_feed import get_klines
    from indicators import add_all_indicators

    data = add_all_indicators(get_klines("BTCUSDT", "1m", 300))
    trend_up = bool(data["trend_up"].iloc[-1])
    sig = generate_signal(data, trend_up=trend_up)

    print(f"Regime: {sig['regime']}")
    print(f"Verdict: {sig['verdict']}   (tactical score {sig['score']:+d})")
    print("Why:")
    for r in sig["reasons"]:
        print(f"  - {r}")
    print("\nReminder: this is a hypothesis, not a guarantee. Backtest before trusting it.")
