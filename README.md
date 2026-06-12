# Market Signal & Paper-Trading Tool

A learning project that builds a crypto market **signal engine** and an autonomous
**paper-trading bot**, from live data all the way to (fake-money) trade execution.

> ⚠️ **Not financial advice. Educational only.** Markets are not reliably
> predictable. This project's real lesson is that disciplined *risk management*
> (trend-following's drawdown control) is robust, while "prediction" is not.
> Everything trades on the **Binance testnet with fake money**.

## What it does

- Pulls live price data from Binance's public market-data API
- Computes indicators by hand: MACD, RSI, Bollinger Bands, moving averages, and a
  200-period **trend regime**
- Combines them into a transparent, regime-first bull/bear signal (with reasons)
- Scores crypto news headlines for sentiment (VADER) as an extra input
- Backtests and **rigorously validates** the strategy (train/test split,
  cross-asset robustness, walk-forward, survivorship-bias test)
- Explores position sizing (volatility targeting, leverage)
- Shows everything on a live **Streamlit dashboard**
- Runs an autonomous **paper-trading bot** on the Binance testnet

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (use source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

## Usage

| Command | What it does |
|---------|--------------|
| `streamlit run app.py` | Live regime dashboard (http://localhost:8501) |
| `python backtest.py` | Backtest the strategy |
| `python optimize.py` | Train/test out-of-sample validation |
| `python robustness.py` | Test across many coins |
| `python walk_forward.py` | Walk-forward validation (gold standard) |
| `python survivorship_test.py` | Behaviour on a coin that collapsed (LUNA) |
| `python vol_targeting.py` | Volatility-based position sizing |
| `python paper_trader.py --dry-run` | Show the live trade decision (no order) |
| `python paper_trader.py --loop 300` | Run the paper-trading bot continuously |

## Paper trading (testnet)

Trading needs free **testnet** API keys (fake money, no real account):

1. Log in at https://testnet.binance.vision with GitHub
2. Generate an HMAC-SHA256 key with `TRADE` + `USER_DATA` permissions
3. Copy `testnet_keys.example.json` to `testnet_keys.json` and paste your keys

`testnet_keys.json` is gitignored and must never be committed.

## Project layout

```
data_feed.py        live market data (Binance public API)
indicators.py       MACD / RSI / Bollinger / moving averages / trend regime
news_sentiment.py   crypto news headlines -> VADER sentiment
signals.py          combine everything into a regime-first verdict
app.py              live Streamlit dashboard
backtest.py         backtesting engine (no lookahead)
optimize.py         train/test out-of-sample validation
robustness.py       cross-asset robustness
walk_forward.py     walk-forward validation
survivorship_test.py survivorship-bias check (LUNA collapse)
vol_targeting.py    volatility-based position sizing
leverage_experiment.py  leverage sweep
testnet_client.py   signed Binance testnet API client
paper_trader.py     the paper-trading bot
```

Built as a step-by-step learning project.
