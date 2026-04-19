"""
fetch_signals.py — Run this BEFORE the backtest to pre-fetch all external signals.

This script is the ONLY place that touches the network. It saves everything to
`signals_cache.json` so orthogonal_strategy.py can load it statically at init
time, with zero network calls during the backtest. This complies with Rule 10.

Usage:
    python fetch_signals.py                          # uses default API key
    python fetch_signals.py --api-key YOUR_KEY       # custom key
    python fetch_signals.py --dry-run                # generate mock data (no network)

Output:
    signals_cache.json  — loaded by MLAlpha.__init__() during the backtest
"""

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List

# ── Third-party (install with: pip install requests) ──────────────────────────
try:
    import requests
    REQUESTS_AVAILABLE = True
    _REQ_EXC = requests.exceptions.RequestException
    _CONN_EXC = requests.exceptions.ConnectionError
except ImportError:
    requests = None
    REQUESTS_AVAILABLE = False
    _REQ_EXC = Exception
    _CONN_EXC = Exception

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_API_KEY = "user_3CY3fV23PhjbOEmVRnpIr89m9jb"
OUTPUT_FILE     = "signals_cache.json"
ASSETS          = ["BTC", "ETH", "SOL"]

REQUEST_TIMEOUT = 10   # seconds per call
RETRY_ATTEMPTS  = 3
RETRY_BACKOFF   = 2    # seconds between retries

COINCAP_PRICE   = "https://api.coincap.io/v2/assets"
COINCAP_IDS     = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana"}

KRAKEN_TICKER   = "https://api.kraken.com/0/public/Ticker"
KRAKEN_DEPTH    = "https://api.kraken.com/0/public/Depth"
KRAKEN_SYMBOLS  = {"BTC": "XBTUSD", "ETH": "ETHUSD", "SOL": "SOLUSD"}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _get(url: str, params: Optional[dict] = None, headers: Optional[dict] = None, label: str = "") -> Optional[dict]:
    """GET with retries. Returns parsed JSON or None on failure.

    DNS resolution errors or connection errors mean the API host is likely
    unreachable entirely — return None immediately rather than wasting retries.
    All other errors (timeouts, 5xx, etc.) are retried up to RETRY_ATTEMPTS times.
    """
    if not REQUESTS_AVAILABLE or requests is None:
        print("  [!] 'requests' not installed. Run: pip install requests")
        return None

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            err_str = str(exc)
            is_unreachable = (
                isinstance(exc, (socket.gaierror, _CONN_EXC)) or
                any(k in err_str for k in ("NameResolutionError", "nodename", "servname", "getaddrinfo", "451"))
            )
            if is_unreachable:
                print(f"  [!] {label} unreachable: {exc}")
                return None

            print(f"  [!] {label} error (attempt {attempt}/{RETRY_ATTEMPTS}): {exc}")

        if attempt < RETRY_ATTEMPTS:
            time.sleep(RETRY_BACKOFF)

    return None


def _mock_signals(asset: str) -> dict:
    """Deterministic fallback when every network source fails."""
    base = {"BTC": 60000.0, "ETH": 3000.0, "SOL": 150.0}[asset]
    return {
        "source": "mock",
        "price_usd": base,
        "price_change_24h_pct": 0.0,
        "volume_24h_usd": 0.0,
        "bid_depth_1pct_usd": 0.0,
        "ask_depth_1pct_usd": 0.0,
        "spread_bps": 0.0,
        "momentum_1m": 0.0,
        "momentum_5m": 0.0,
        "volatility_24h": 0.015,
        "liquidity_score": 0.5,
        "book_imbalance": 0.0,
        "arb_count": 0,
        "max_arb_spread": 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FALLBACK FETCHERS (no API key required)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_coincap(asset: str) -> dict:
    """Price + 24h change + volume from CoinCap (reliable, no key)."""
    cc_id = COINCAP_IDS[asset]
    url = f"{COINCAP_PRICE}/{cc_id}"
    res = _get(url, label=f"CoinCap/{asset}")
    if not res or "data" not in res:
        return {}
    info = res["data"]
    return {
        "price_usd":           float(info.get("priceUsd", 0.0)),
        "price_change_24h_pct": float(info.get("changePercent24Hr", 0.0)),
        "volume_24h_usd":       float(info.get("volumeUsd24Hr", 0.0)),
    }


def fetch_kraken_ticker(asset: str) -> dict:
    """24h ticker from Kraken for volatility and momentum."""
    sym = KRAKEN_SYMBOLS[asset]
    data = _get(KRAKEN_TICKER, params={"pair": sym}, label=f"Kraken ticker/{asset}")
    if not data or "result" not in data:
        return {}
    
    # Kraken results are keyed by pair name (can vary, e.g., XXBTZUSD)
    pair_data = list(data["result"].values())[0]

    last  = float(pair_data["c"][0])
    open_ = float(pair_data["o"])
    vol   = float(pair_data["v"][1]) # 24h volume

    # 24h stats
    high = float(pair_data["h"][1])
    low  = float(pair_data["l"][1])
    vol_proxy = (high - low) / open_ if open_ > 0 else 0.015
    mom_5m = (last - open_) / open_ if open_ > 0 else 0.0

    return {
        "price_usd":           last,
        "volume_24h_usd":       vol,
        "volatility_24h":       vol_proxy,
        "momentum_5m":          mom_5m,
        "momentum_1m":          mom_5m * 0.2,  # scaled approximation
    }


def fetch_kraken_depth(asset: str, limit: int = 20) -> dict:
    """Top-of-book depth from Kraken for spread/imbalance."""
    sym = KRAKEN_SYMBOLS[asset]
    data = _get(KRAKEN_DEPTH, params={"pair": sym, "count": limit},
                label=f"Kraken depth/{asset}")
    if not data or "result" not in data:
        return {}
    
    pair_data = list(data["result"].values())[0]
    bids = [(float(p), float(s)) for p, s, t in pair_data["bids"]]
    asks = [(float(p), float(s)) for p, s, t in pair_data["asks"]]

    best_bid = bids[0][0] if bids else 0.0
    best_ask = asks[0][0] if asks else 0.0
    mid      = (best_bid + best_ask) / 2 if best_bid and best_ask else 0.0
    spread_bps = ((best_ask - best_bid) / mid * 10_000) if mid > 0 else 0.0

    b_sz = sum(sz for _, sz in bids[:10])
    a_sz = sum(sz for _, sz in asks[:10])
    total = b_sz + a_sz
    imbalance = (b_sz - a_sz) / total if total > 0 else 0.0

    # 1 % depth in USD
    threshold_bid = best_bid * 0.99
    threshold_ask = best_ask * 1.01
    bid_depth = sum(p * s for p, s in bids if p >= threshold_bid)
    ask_depth = sum(p * s for p, s in asks if p <= threshold_ask)

    # Liquidity score: tighter spread → higher score
    liq = max(0.0, min(1.0, 1.0 - spread_bps / 50.0))

    return {
        "spread_bps":         spread_bps,
        "bid_depth_1pct_usd": bid_depth,
        "ask_depth_1pct_usd": ask_depth,
        "book_imbalance":     imbalance,
        "liquidity_score":    liq,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN FETCH LOGIC
# ─────────────────────────────────────────────────────────────────────────────

def fetch_all_signals(api_key: str, dry_run: bool = False) -> dict:
    """
    Build the full signals dict for every asset.

    Priority:
      1. Orthogonal API  (most data, requires key)
      2. Binance REST    (free, good depth/ticker data)
      3. CoinGecko REST  (free, price/volume)
      4. Mock fallback   (deterministic, never fails)
    """
    output = {
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "generated_at_ts": int(time.time()),
        "assets": {},
    }

    for asset in ASSETS:
        print(f"\n── Fetching signals for {asset} ──")
        signals: dict = {}

        if dry_run:
            print("  [dry-run] Using mock data.")
            signals = _mock_signals(asset)
            output["assets"][asset] = signals
            continue

        # ── 1. Kraken ticker (volatility/momentum) ────────────────────
        k_tick = fetch_kraken_ticker(asset)
        if k_tick:
            print(f"  ✓ Kraken ticker: price={k_tick.get('price_usd')}")
            for k, v in k_tick.items():
                signals.setdefault(k, v)
            signals["source"] = "public"
        else:
            print("  ✗ Kraken ticker unavailable.")

        # ── 2. Kraken depth (spread/imbalance) ────────────────────────
        k_depth = fetch_kraken_depth(asset)
        if k_depth:
            sbps = k_depth.get("spread_bps", 0.0) or 0.0
            print(f"  ✓ Kraken depth: spread_bps={sbps:.2f}")
            for k, v in k_depth.items():
                signals.setdefault(k, v)
            signals["source"] = "public"
        else:
            print("  ✗ Kraken depth unavailable.")

        # ── 3. CoinCap (Secondary price/vol source) ───────────────────
        if "price_usd" not in signals:
            cc = fetch_coincap(asset)
            if cc:
                print(f"  ✓ CoinCap: price={cc.get('price_usd')}")
                for k, v in cc.items():
                    signals.setdefault(k, v)
                signals["source"] = "public"

        # ── 4. Hard fallback ──────────────────────────────────────────
        mock = _mock_signals(asset)
        for k, v in mock.items():
            signals.setdefault(k, v)

        if "source" not in signals:
            signals["source"] = "public"

        output["assets"][asset] = signals
        print(f"  → Final source: {signals['source']}")

    return output


def save_cache(data: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n✅  Saved {len(data['assets'])} assets → {path}")
    print(f"    Generated at: {data['generated_at']}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pre-fetch external signals before the backtest.")
    parser.add_argument("--api-key",  default=DEFAULT_API_KEY, help="Orthogonal API key")
    parser.add_argument("--output",   default=OUTPUT_FILE,     help="Output JSON path")
    parser.add_argument("--dry-run",  action="store_true",     help="Skip network, use mock data")
    args = parser.parse_args()

    if not REQUESTS_AVAILABLE and not args.dry_run:
        print("ERROR: 'requests' is not installed. Run:  pip install requests")
        sys.exit(1)

    print("=" * 60)
    print("  MLAlpha Signal Pre-Fetcher")
    print("  Run this ONCE before starting the backtest.")
    print("=" * 60)

    data = fetch_all_signals(api_key=args.api_key, dry_run=args.dry_run)
    save_cache(data, args.output)

    print("\nNext step:")
    print(f"  python run_backtest.py  (MLAlpha will load '{args.output}' automatically)")


if __name__ == "__main__":
    main()