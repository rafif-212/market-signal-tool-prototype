r"""
paper_trader.py — Phase 7 capstone: trade the VALIDATED strategy with fake money.

This connects everything we built. Each decision cycle:
  1. Pull live market data (data_feed) and compute indicators + the trend regime.
  2. Decide a TARGET position using our validated rule:
        in an uptrend  -> hold the asset (long)
        in a downtrend -> hold cash, unless the tactical signal is strongly
                          bullish (score >= 3), the one case we take a tactical long.
     (This is exactly the "Signal + Trend" combo from compare_strategies.py.)
  3. Look at what we ACTUALLY hold on the testnet (BTC vs USDT).
  4. If they differ, place a market order on the testnet to fix it.

Single pair, all-in / all-out, no leverage — deliberately simple and safe.
Everything is FAKE money on the Binance testnet.

    # one decision, no order placed:
    .\.venv\Scripts\python.exe paper_trader.py --dry-run

    # one decision, trades if needed:
    .\.venv\Scripts\python.exe paper_trader.py

    # run forever, re-checking every 5 minutes (the always-on bot):
    .\.venv\Scripts\python.exe paper_trader.py --loop 300
"""

import sys
import time
import argparse
from datetime import datetime

from data_feed import get_klines
from indicators import add_all_indicators
from signals import generate_signal
from testnet_client import TestnetClient

SYMBOL = "BTCUSDT"
INTERVAL = "1h"          # the regime works on any timeframe; 1h keeps the demo lively
QUOTE = "USDT"
BASE = SYMBOL[:-len(QUOTE)]      # "BTC"
USDT_BUFFER = 0.97       # spend 97% of cash on a buy, leaving room for fees/slippage
MIN_TRADE_USDT = 10      # ignore dust; below this we treat a balance as "empty"


def decide_target(df) -> tuple[bool, dict]:
    """Return (want_to_be_long, signal_info) from our validated regime rule."""
    trend_up = bool(df["trend_up"].iloc[-1])
    sig = generate_signal(df, trend_up=trend_up)
    # Validated combo: long in uptrend; in downtrend only on a strong (>=3) signal.
    want_long = trend_up or sig["score"] >= 3
    return want_long, sig


def run_cycle(client: TestnetClient, dry_run: bool) -> float:
    """Run one decide-and-reconcile cycle. Returns current total account value (USDT)."""
    # --- 1. Market view ------------------------------------------------------
    df = add_all_indicators(get_klines(SYMBOL, INTERVAL, 300))
    want_long, sig = decide_target(df)

    # --- 2. What we currently hold on the testnet ---------------------------
    price = client.get_price(SYMBOL)
    balances = client.get_balances()
    base_free = balances.get(BASE, 0.0)
    quote_free = balances.get(QUOTE, 0.0)
    base_value = base_free * price
    total_value = base_value + quote_free
    holds_base = base_value >= MIN_TRADE_USDT       # meaningful BTC on hand?
    holds_cash = quote_free >= MIN_TRADE_USDT       # meaningful idle USDT on hand?

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    target = f"LONG ({BASE})" if want_long else f"CASH ({QUOTE})"
    print(f"[{stamp}] {sig['regime']:<9} score {sig['score']:+d} -> target {target:<11} "
          f"| {base_free:.5f} {BASE} + {quote_free:,.0f} {QUOTE} | {BASE} ${price:,.0f} | "
          f"total ${total_value:,.0f}")

    # --- 3. Reconcile holdings to the target ---------------------------------
    # LONG  -> deploy any idle cash into BASE.   CASH -> sell any BASE back to cash.
    if want_long and holds_cash:
        spend = quote_free * USDT_BUFFER
        if dry_run:
            print(f"    would BUY ~${spend:,.2f} of {BASE} (dry run)")
        else:
            order = client.market_buy(SYMBOL, spend)
            print(f"    BOUGHT {order.get('executedQty')} {BASE} (order {order.get('orderId')})")

    elif not want_long and holds_base:
        if dry_run:
            print(f"    would SELL {base_free:.5f} {BASE} (~${base_value:,.2f}) (dry run)")
        else:
            order = client.market_sell(SYMBOL, base_free)
            print(f"    SOLD {order.get('executedQty')} {BASE} (order {order.get('orderId')})")

    else:
        print(f"    hold — already matches target")

    return total_value


def main():
    parser = argparse.ArgumentParser(description="Testnet paper trader for the regime strategy.")
    parser.add_argument("--dry-run", action="store_true", help="decide but never place orders")
    parser.add_argument("--loop", type=int, metavar="SECONDS",
                        help="run forever, re-checking every SECONDS (e.g. --loop 300)")
    parser.add_argument("--max-cycles", type=int, default=None,
                        help="stop after N cycles (mainly for testing)")
    args = parser.parse_args()

    mode = "DRY RUN" if args.dry_run else "LIVE TESTNET"
    print(f"=== Paper trader — {SYMBOL} {INTERVAL} ({mode}) ===")
    client = TestnetClient()

    # One-shot mode.
    if args.loop is None:
        run_cycle(client, args.dry_run)
        return

    # Continuous mode: the always-on bot.
    print(f"Looping every {args.loop}s. Press Ctrl+C to stop.\n")
    start_value = None
    cycle = 0
    while True:
        try:
            total = run_cycle(client, args.dry_run)
            if start_value is None:
                start_value = total
            pnl = total - start_value
            print(f"    session P&L: ${pnl:+,.2f} ({pnl / start_value * 100:+.2f}%)")
        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            # A network blip or transient API error must NOT kill the bot — log and retry.
            print(f"    cycle error (will retry): {e}")

        cycle += 1
        if args.max_cycles and cycle >= args.max_cycles:
            print(f"\nReached {args.max_cycles} cycles, stopping.")
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
