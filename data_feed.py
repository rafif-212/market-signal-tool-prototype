"""
data_feed.py — Phase 1: pull live market data from Binance.

Binance exposes PUBLIC market data with no account or API key required.
We use the "klines" (candlestick) endpoint. Each candle (kline) summarises
price over a fixed interval (e.g. 1 minute) with 4 numbers:
    Open  = price at the start of the interval
    High  = highest price during the interval
    Low   = lowest price during the interval
    Close = price at the end of the interval
Plus Volume = how much was traded. These OHLCV numbers are the raw material
for every indicator we'll build later.
"""

import requests
import pandas as pd

# Binance public market-data endpoint.
#
# We deliberately use data-api.binance.vision instead of api.binance.com:
# the main api.binance.com host is geo-blocked in several regions (it times
# out from here), but data-api.binance.vision is Binance's official PUBLIC
# market-data mirror — identical klines/ticker data, no account needed, and
# reachable from more locations. It only serves read-only market data
# (no trading), which is exactly what Phases 1-6 require.
BASE_URL = "https://data-api.binance.vision"


def get_klines(symbol: str = "BTCUSDT", interval: str = "1m", limit: int = 200) -> pd.DataFrame:
    """
    Fetch recent candlesticks for a trading pair.

    symbol:   e.g. "BTCUSDT" = price of Bitcoin quoted in USDT (a USD stablecoin).
    interval: candle size. "1m", "5m", "15m", "1h", "4h", "1d", etc.
    limit:    how many candles to fetch (max 1000). 200 one-minute candles
              = the last ~3.3 hours.

    Returns a pandas DataFrame indexed by time, with columns:
    open, high, low, close, volume.
    """
    url = f"{BASE_URL}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()  # raise an error if the request failed
    raw = response.json()

    # Binance returns each candle as a list of 12 fields. We only need the
    # first 6. See: https://developers.binance.com/docs/binance-spot-api-docs
    df = pd.DataFrame(
        raw,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )

    # The price/volume fields arrive as strings — convert them to numbers.
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    # open_time is a Unix timestamp in milliseconds — make it a real datetime
    # and use it as the index so charts and indicators line up on time.
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("open_time")

    return df[["open", "high", "low", "close", "volume"]]


def get_history(symbol: str = "BTCUSDT", interval: str = "1h", total: int = 5000) -> pd.DataFrame:
    """
    Fetch a LONG history by paginating (Binance caps each request at 1000 candles).

    We walk backwards in time: grab 1000 candles, note the oldest timestamp,
    then ask for 1000 more ending just before it, and repeat until we have
    `total` candles. Used by the backtester, which needs lots of past data.
    """
    all_chunks = []
    end_time = None  # None = "up to now"; we move this earlier each loop

    while total > 0:
        batch = min(1000, total)
        params = {"symbol": symbol, "interval": interval, "limit": batch}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(f"{BASE_URL}/api/v3/klines", params=params, timeout=10)
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            break  # ran out of history

        all_chunks.append(raw)
        # The oldest candle's open_time, minus 1ms, becomes the next end_time.
        end_time = raw[0][0] - 1
        total -= len(raw)
        if len(raw) < batch:
            break  # no more data available

    # Flatten oldest-first and reuse the same parsing as get_klines.
    rows = [candle for chunk in reversed(all_chunks) for candle in chunk]
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("open_time")
    # Pagination can overlap at the seams — drop any duplicate timestamps.
    df = df[~df.index.duplicated(keep="first")]
    return df[["open", "high", "low", "close", "volume"]]


def get_price(symbol: str = "BTCUSDT") -> float:
    """Get the single latest traded price for a symbol (handy for sanity checks)."""
    url = f"{BASE_URL}/api/v3/ticker/price"
    response = requests.get(url, params={"symbol": symbol}, timeout=10)
    response.raise_for_status()
    return float(response.json()["price"])


# Running this file directly (python data_feed.py) prints a quick sample so you
# can confirm live data is flowing before we build anything on top of it.
if __name__ == "__main__":
    print(f"Latest BTC price: ${get_price('BTCUSDT'):,.2f}")
    candles = get_klines("BTCUSDT", "1m", 5)
    print("\nLast 5 one-minute candles:")
    print(candles)
