r"""
app.py — the live web dashboard (Streamlit + Plotly).

Run it with:
    .\.venv\Scripts\streamlit.exe run app.py

It opens in your browser, fetches live Binance data, computes the indicators,
shows the bull/bear verdict with reasons, and draws an interactive chart.
Use the sidebar to change the symbol / timeframe and the auto-refresh rate.
"""

import time

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_feed import get_klines, get_price
from indicators import add_all_indicators
from signals import generate_signal
from news_sentiment import analyze_news

st.set_page_config(page_title="Market Signal Tool", layout="wide")

# ----- Sidebar controls -----------------------------------------------------
st.sidebar.title("Settings")
symbol = st.sidebar.text_input("Symbol", "BTCUSDT").upper()
interval = st.sidebar.selectbox("Timeframe", ["1m", "5m", "15m", "1h", "4h", "1d"], index=0)
# Minimum 250 so the 200-candle trend regime is valid, not all-NaN.
limit = st.sidebar.slider("Candles to load", 250, 1000, 300, step=50)
refresh_sec = st.sidebar.slider("Auto-refresh (seconds)", 5, 120, 30)
st.sidebar.caption(
    "Learning project. Signals are hypotheses, NOT financial advice. "
    "Markets are not reliably predictable."
)

# News changes slowly and feeds dislike being hammered, so cache it for 5 min
# instead of refetching on every 30s price refresh.
@st.cache_data(ttl=300)
def load_news():
    return analyze_news()


# ----- Fetch + compute ------------------------------------------------------
try:
    df = add_all_indicators(get_klines(symbol, interval, limit))
    price = get_price(symbol)
    news = load_news()
    trend_up = bool(df["trend_up"].iloc[-1])   # long-term regime, latest candle
    sig = generate_signal(df, sentiment_score=news["avg_score"], trend_up=trend_up)
except Exception as e:  # network hiccup, bad symbol, etc.
    st.error(f"Could not load data for {symbol}: {e}")
    st.stop()

# ----- Header: price + verdict ---------------------------------------------
st.title(f"{symbol} — Live Signal")

# The regime LEADS — it's the thing our backtests showed actually matters.
# A big green/red banner so the long-term context is the first thing you see.
if sig["regime"] == "UPTREND":
    st.success(f"📈 **Long-term regime: UPTREND** — price is above its 200-{interval} average. "
               f"Bias: ride it / stay long.")
else:
    st.error(f"📉 **Long-term regime: DOWNTREND** — price is below its 200-{interval} average. "
             f"Bias: be defensive / mostly cash.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Price", f"${price:,.2f}")
c2.metric("Recommended stance", sig["verdict"])
c3.metric("Tactical score", f"{sig['score']:+d}", help="Short-term indicator votes. Secondary to the regime.")
c4.metric("News mood", news["mood"].split(" (")[0], f"{news['avg_score']:+.2f} over {news['n']} stories")

with st.expander("Why this verdict? (regime first, then the indicator + news votes)", expanded=True):
    for r in sig["reasons"]:
        st.write("•", r)
    st.caption("Lesson from backtesting: the long-term regime drove almost all of the "
               "risk-adjusted performance. The tactical votes below barely added value — "
               "so treat them as context, not commands.")

with st.expander(f"📰 Latest news ({news['n']} headlines, sorted bearish → bullish)"):
    for score, title in news["headlines"]:
        tag = "🔴" if score <= -0.05 else "🟢" if score >= 0.05 else "⚪"
        st.write(f"{tag} **{score:+.2f}** — {title}")

# ----- Chart: candles + MAs + Bollinger, with RSI and MACD panels ----------
fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03,
    subplot_titles=("Price + Moving Averages + Bollinger Bands", "RSI", "MACD"),
)

# Row 1: candlesticks
fig.add_trace(
    go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="Price",
    ),
    row=1, col=1,
)
fig.add_trace(go.Scatter(x=df.index, y=df["sma_20"], name="SMA 20", line=dict(width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["sma_50"], name="SMA 50", line=dict(width=1)), row=1, col=1)
# The 200-MA regime line — the single most important line on the chart. Price
# above it = uptrend (ride), below it = downtrend (defensive).
fig.add_trace(go.Scatter(x=df.index, y=df["sma_200"], name="SMA 200 (regime)",
                         line=dict(width=2.5, color="black")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"], name="BB upper",
                         line=dict(width=1, dash="dot", color="gray")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"], name="BB lower",
                         line=dict(width=1, dash="dot", color="gray"),
                         fill="tonexty", fillcolor="rgba(128,128,128,0.1)"), row=1, col=1)

# Row 2: RSI with 70/30 guide lines
fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], name="RSI", line=dict(color="purple")), row=2, col=1)
fig.add_hline(y=70, line=dict(color="red", dash="dash"), row=2, col=1)
fig.add_hline(y=30, line=dict(color="green", dash="dash"), row=2, col=1)

# Row 3: MACD line, signal line, histogram
fig.add_trace(go.Scatter(x=df.index, y=df["macd"], name="MACD", line=dict(color="blue")), row=3, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"], name="Signal", line=dict(color="orange")), row=3, col=1)
fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"], name="Histogram",
                     marker_color=["green" if v >= 0 else "red" for v in df["macd_hist"]]), row=3, col=1)

fig.update_layout(height=800, xaxis_rangeslider_visible=False, showlegend=True)
st.plotly_chart(fig, use_container_width=True)

st.caption(f"Last updated: {time.strftime('%H:%M:%S')} — auto-refreshing every {refresh_sec}s")

# ----- Auto-refresh ---------------------------------------------------------
# Simplest possible live loop: wait, then rerun the whole script (which re-pulls
# fresh data). For a learning project this is perfectly fine.
time.sleep(refresh_sec)
st.rerun()
