"""
testnet_client.py — Phase 7: place FAKE-money orders on the Binance Spot Testnet.

The testnet is a full copy of Binance's trading engine that uses play money. It
has its OWN API keys (separate from any real account) generated at
https://testnet.binance.vision. Nothing here can ever touch real funds.

Private endpoints (your balances, placing orders) must be SIGNED: you attach a
HMAC-SHA256 signature of the request, proving you hold the secret key without
sending it. Public market data needs no signature. This module wraps both.

Your keys are read from testnet_keys.json (which you create from the template
and never share). We deliberately keep this minimal and readable rather than
pulling in a big exchange library, so you can see exactly what each call does.
"""

import json
import time
import hmac
import hashlib
from pathlib import Path
from urllib.parse import urlencode

import requests

BASE_URL = "https://testnet.binance.vision"
KEYS_FILE = Path(__file__).with_name("testnet_keys.json")


class TestnetClient:
    def __init__(self):
        if not KEYS_FILE.exists():
            raise FileNotFoundError(
                f"{KEYS_FILE.name} not found. Copy testnet_keys.example.json to "
                f"{KEYS_FILE.name} and paste in your testnet API key + secret."
            )
        keys = json.loads(KEYS_FILE.read_text())
        self.api_key = keys["api_key"].strip()
        self.api_secret = keys["api_secret"].strip()
        self.session = requests.Session()
        self.session.headers.update({"X-MBX-APIKEY": self.api_key})
        # Binance rejects requests whose timestamp drifts from its server clock,
        # so we measure the offset once and apply it to every signed request.
        self._time_offset = self._measure_time_offset()

    # ----- low-level helpers ------------------------------------------------
    def _measure_time_offset(self) -> int:
        server = self.session.get(f"{BASE_URL}/api/v3/time", timeout=10).json()["serverTime"]
        return server - int(time.time() * 1000)

    def _signed_request(self, method: str, path: str, params: dict | None = None) -> dict:
        params = dict(params or {})
        params["timestamp"] = int(time.time() * 1000) + self._time_offset
        params["recvWindow"] = 5000
        query = urlencode(params)
        # The signature is HMAC-SHA256 of the exact query string, keyed by the secret.
        signature = hmac.new(self.api_secret.encode(), query.encode(), hashlib.sha256).hexdigest()
        url = f"{BASE_URL}{path}?{query}&signature={signature}"

        resp = self.session.request(method, url, timeout=10)
        if resp.status_code != 200:
            # Surface Binance's error body — it's far more useful than a bare 400.
            raise RuntimeError(f"{method} {path} failed [{resp.status_code}]: {resp.text}")
        return resp.json()

    # ----- account ----------------------------------------------------------
    def get_balances(self) -> dict[str, float]:
        """Return non-zero balances as {asset: free_amount}."""
        account = self._signed_request("GET", "/api/v3/account")
        return {b["asset"]: float(b["free"]) for b in account["balances"] if float(b["free"]) > 0}

    def get_price(self, symbol: str) -> float:
        data = self.session.get(f"{BASE_URL}/api/v3/ticker/price",
                                params={"symbol": symbol}, timeout=10).json()
        return float(data["price"])

    # ----- symbol rules (needed to size orders correctly) -------------------
    def get_lot_step(self, symbol: str) -> float:
        """
        Each symbol has a LOT_SIZE filter: order quantities must be a multiple of
        `stepSize` (e.g. 0.00001 BTC). We fetch it so we can round correctly —
        an unrounded quantity gets rejected.
        """
        info = self.session.get(f"{BASE_URL}/api/v3/exchangeInfo",
                                params={"symbol": symbol}, timeout=10).json()
        for f in info["symbols"][0]["filters"]:
            if f["filterType"] == "LOT_SIZE":
                return float(f["stepSize"])
        return 0.00001

    def round_qty(self, symbol: str, qty: float) -> float:
        step = self.get_lot_step(symbol)
        # Floor to the nearest step, then trim float noise to the step's precision.
        n = int(qty / step)
        decimals = max(0, len(f"{step:.10f}".rstrip("0").split(".")[1])) if "." in f"{step:.10f}" else 0
        return round(n * step, decimals)

    # ----- orders -----------------------------------------------------------
    def market_buy(self, symbol: str, quote_amount: float) -> dict:
        """BUY using a USDT amount (quoteOrderQty) — convenient for 'spend $X'."""
        return self._signed_request("POST", "/api/v3/order", {
            "symbol": symbol, "side": "BUY", "type": "MARKET",
            "quoteOrderQty": round(quote_amount, 2),
        })

    def market_sell(self, symbol: str, quantity: float) -> dict:
        """SELL a base-asset quantity (e.g. sell 0.001 BTC)."""
        qty = self.round_qty(symbol, quantity)
        return self._signed_request("POST", "/api/v3/order", {
            "symbol": symbol, "side": "SELL", "type": "MARKET", "quantity": qty,
        })


if __name__ == "__main__":
    # Once your keys are in place, this confirms the signed connection works and
    # shows your fake balances. It does NOT place any orders.
    client = TestnetClient()
    print("Signed connection OK. Your testnet balances:")
    for asset, amount in client.get_balances().items():
        print(f"  {asset:<6} {amount}")
