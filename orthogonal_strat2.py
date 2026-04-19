"""
orthogonal_strategy.py — MLAlpha (Rule-10-compliant)

HOW TO USE
──────────
1. Pre-fetch signals (one-time, before the backtest):
       python fetch_signals.py

   This hits Orthogonal + Binance + CoinGecko and writes signals_cache.json.

2. Run the backtest normally:
       python run_backtest.py

   MLAlpha.__init__() loads signals_cache.json at startup.
   No network calls are made during on_tick / on_settlement.

WHY THIS COMPLIES WITH RULE 10
────────────────────────────────
All external I/O is isolated to fetch_signals.py, which runs BEFORE the
backtester starts.  During the simulation, MLAlpha reads only from:
  - self._static_signals  (dict loaded from JSON at __init__ time)
  - MarketState           (provided by the framework)
  - self._hist            (in-memory price history built from MarketState)
"""

import json
import math
import os
from collections import deque
from typing import Dict, Optional

import numpy as np

from backtester.strategy import (
    BaseStrategy, Fill, MarketState, Order,
    Settlement, Side, Token,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (mirrored from my_strategy.py)
# ─────────────────────────────────────────────────────────────────────────────

_VOL = {
    ("BTC", "5m"):  0.004, ("BTC", "15m"):  0.007, ("BTC", "hourly"):  0.013,
    ("ETH", "5m"):  0.005, ("ETH", "15m"):  0.009, ("ETH", "hourly"):  0.016,
}
_MAX_ENTRY       = {"5m": 280, "15m": 360, "hourly": 440}
_MIN_BOOK_DEPTH  = 45.0
SIGNALS_CACHE_PATH = "signals_cache.json"

# ─────────────────────────────────────────────────────────────────────────────
# PURE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _asset(slug: str) -> str:
    s = slug.lower()
    if s.startswith(("btc-", "bitcoin-")):  return "BTC"
    if s.startswith(("eth-", "ethereum-")): return "ETH"
    return "SOL"

def _interval(slug: str) -> str:
    s = slug.lower()
    if "-5m-"  in s: return "5m"
    if "-15m-" in s: return "15m"
    return "hourly"

def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def _fair_prob(spot: float, open_: float, vol: float, frac: float) -> float:
    if spot <= 0 or open_ <= 0:
        return 0.5
    tau   = max(frac, 0.001)
    sigma = vol * math.sqrt(tau)
    if sigma < 1e-8:
        return 0.99 if spot >= open_ else 0.01
    d2 = math.log(spot / open_) / sigma - sigma / 2
    return max(0.01, min(0.99, _ncdf(d2)))

def _imbalance(book) -> float:
    b, a = book.total_bid_size, book.total_ask_size
    t = b + a
    return (b - a) / t if t > 1 else 0.0

# ─────────────────────────────────────────────────────────────────────────────
# STATIC SIGNAL LOADER
# ─────────────────────────────────────────────────────────────────────────────

def _load_static_signals(path: str) -> Dict[str, dict]:
    """
    Load the JSON written by fetch_signals.py.
    Returns a dict keyed by asset ("BTC", "ETH", "SOL").
    Falls back to safe defaults if the file is missing.
    """
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        assets = data.get("assets", {})
        ts     = data.get("generated_at", "unknown")
        print(f"[MLAlpha] Loaded pre-fetched signals from '{path}' (generated {ts})")
        return assets

    # File missing — warn loudly but don't crash
    print(
        f"[MLAlpha] WARNING: '{path}' not found.\n"
        f"  Run  python fetch_signals.py  before the backtest.\n"
        f"  Using flat/neutral defaults for all Orthogonal features."
    )
    return {}

# ─────────────────────────────────────────────────────────────────────────────
# LOCAL SIGNAL ENGINE  (in-simulation, uses only MarketState + price history)
# ─────────────────────────────────────────────────────────────────────────────

class LocalSignalEngine:
    """
    Computes live signals from the in-memory price history that the strategy
    builds during the backtest from MarketState.  No network, no disk reads.

    These signals update every tick and capture intra-session dynamics that
    the pre-fetched static snapshot cannot provide.
    """

    def compute(self, asset: str, state: MarketState, history: deque) -> dict:
        hist = list(history)
        n    = len(hist)

        # ── Momentum ─────────────────────────────────────────────────
        mom1 = 0.0
        mom5 = 0.0
        if n >= 10 and hist[-10] != 0:
            mom1 = (hist[-1] - hist[-10]) / hist[-10]
        if n >= 60 and hist[-60] != 0:
            mom5 = (hist[-1] - hist[-60]) / hist[-60]

        # ── Realised volatility (annualised) ─────────────────────────
        vol = 0.0
        if n >= 20:
            rets = [math.log(hist[i] / hist[i - 1])
                    for i in range(1, n) if hist[i - 1] > 0]
            if rets:
                vol = float(np.std(rets)) * math.sqrt(3_600)

        # ── Spread / liquidity from MarketState ──────────────────────
        spread = getattr(state, f"{asset.lower()}_spread", 0.0)
        mid    = getattr(state, f"{asset.lower()}_mid",    1.0)
        spread_bps = (spread / mid * 10_000) if mid > 0 else 0.0
        liq    = max(0.0, min(1.0, 1.0 - spread_bps / 50.0))

        return {
            "live_momentum_1m":    mom1,
            "live_momentum_5m":    mom5,
            "live_volatility":     vol,
            "live_liquidity":      liq,
            "live_spread_bps":     spread_bps,
            "live_book_imbalance": -spread_bps * 0.01,   # rough proxy
        }

# ─────────────────────────────────────────────────────────────────────────────
# ONLINE LOGISTIC REGRESSION  (no external deps beyond numpy)
# ─────────────────────────────────────────────────────────────────────────────

class OnlineLogisticRegression:
    """Incremental SGD logistic regression — 29 features."""

    N_FEATURES = 29   # 21 base + 8 Orthogonal/live

    def __init__(self, learning_rate: float = 0.02, l2_reg: float = 0.01):
        self.w  = np.zeros(self.N_FEATURES)
        self.b  = 0.0
        self.lr = learning_rate
        self.l2 = l2_reg

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def predict(self, x: np.ndarray) -> float:
        return float(self._sigmoid(np.dot(x, self.w) + self.b))

    def update(self, x: np.ndarray, y: float) -> None:
        pred   = self.predict(x)
        error  = pred - y
        self.w -= self.lr * (error * x + self.l2 * self.w)
        self.b -= self.lr * error

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _extract_base_features(market, cl: float, cl_open: float, interval: str) -> np.ndarray:
    """
    21 base features derived purely from MarketState (framework-provided).
    Extend this as needed — just keep the output length at 21.
    """
    yes_ask = market.yes_ask
    no_ask  = market.no_ask
    trf     = market.time_remaining_frac

    # Price ratios / deltas
    log_ret   = math.log(cl / cl_open) if cl > 0 and cl_open > 0 else 0.0
    ret_abs   = abs(log_ret)

    # Order-book features
    yes_imb   = _imbalance(market.yes_book)
    no_imb    = _imbalance(market.no_book)
    combined  = yes_ask + no_ask

    # Interval encoding
    int_5m  = float(interval == "5m")
    int_15m = float(interval == "15m")
    int_hr  = float(interval == "hourly")

    feats = np.array([
        log_ret,                                    # 0
        ret_abs,                                    # 1
        trf,                                        # 2
        yes_ask,                                    # 3
        no_ask,                                     # 4
        combined,                                   # 5
        1.0 - combined,                             # 6  arb_edge
        yes_imb,                                    # 7
        no_imb,                                     # 8
        market.yes_book.total_bid_size,             # 9
        market.yes_book.total_ask_size,             # 10
        market.no_book.total_bid_size,              # 11
        market.no_book.total_ask_size,              # 12
        float(yes_ask < 0.5),                       # 13
        float(no_ask  < 0.5),                       # 14
        int_5m,                                     # 15
        int_15m,                                    # 16
        int_hr,                                     # 17
        float(log_ret > 0),                         # 18
        math.sqrt(trf),                             # 19
        log_ret * trf,                              # 20  interaction
    ], dtype=float)

    assert len(feats) == 21, "Base feature count mismatch — fix _extract_base_features"
    return feats

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY
# ─────────────────────────────────────────────────────────────────────────────

class MLAlpha(BaseStrategy):
    """
    ML-enhanced prediction-market strategy.

    External signals are loaded ONCE from signals_cache.json (pre-fetched by
    fetch_signals.py).  Everything that happens inside on_tick / on_settlement
    is pure computation — no network, no disk writes — satisfying Rule 10.
    """

    def __init__(self):
        # ── Hyper-parameters ─────────────────────────────────────────
        self.arb_edge             = 0.006
        self.min_edge             = 0.045
        self.cash_frac            = 0.92
        self.momentum_threshold   = 0.0002
        self.arb_ortho_threshold  = 0.020   # lower when Orthogonal confirms dislocation
        self.arb_standard_thresh  = 0.020
        self.liq_min              = 0.30    # skip trades below this liquidity

        # ── ML model ─────────────────────────────────────────────────
        self.model = OnlineLogisticRegression()

        # ── Local signal engine (in-simulation, zero I/O) ────────────
        self.signal_engine = LocalSignalEngine()

        # ── Static pre-fetched Orthogonal signals ────────────────────
        # Loaded ONCE at init; never touched again during the backtest.
        self._raw_static: Dict[str, dict] = _load_static_signals(SIGNALS_CACHE_PATH)

        # Normalise to the 8-feature array the ML model expects
        self._static_signals: Dict[str, np.ndarray] = {
            asset: self._build_static_array(asset)
            for asset in ("BTC", "ETH", "SOL")
        }

        # ── Per-market state ─────────────────────────────────────────
        self._open          : Dict[str, float] = {}
        self._arb_count     : Dict[str, int]   = {}
        self._entered       : set              = set()
        self._entry_price   : Dict[str, float] = {}
        self._feature_cache : Dict[str, np.ndarray] = {}

        # Price history for momentum / correlation
        self._hist: Dict[str, deque] = {
            "BTC": deque(maxlen=200),
            "ETH": deque(maxlen=200),
            "SOL": deque(maxlen=200),
        }

        # Diagnostics (logged at settlement, not strictly needed)
        self.ortho_enhanced_trades  = 0
        self.ortho_prevented_losses = 0

    # ── Static signal helpers ─────────────────────────────────────────────

    def _build_static_array(self, asset: str) -> np.ndarray:
        """
        Convert the loaded JSON dict for `asset` into the fixed 8-element
        Orthogonal feature array that gets concatenated with the 21 base feats.
        """
        s = self._raw_static.get(asset, {})
        return np.array([
            float(s.get("momentum_1m",    0.0)),
            float(s.get("momentum_5m",    0.0)),
            float(s.get("volatility_24h", 0.015)),
            float(s.get("liquidity_score", 0.5)),
            float(s.get("spread_bps",     0.0)) / 100.0,   # normalise to fraction
            float(s.get("book_imbalance", 0.0)),
            float(s.get("arb_count",      0.0)) / 10.0,    # normalise
            float(s.get("max_arb_spread", 0.0)) * 100.0,   # scale to bps
        ], dtype=float)

    def _ortho_array(self, asset: str, live: dict) -> np.ndarray:
        """
        Blend static pre-fetched signals with live intra-session signals.
        Static captures the macro regime; live captures intra-session drift.
        """
        static = self._static_signals[asset]
        # Overwrite momentum and volatility with live values when meaningful
        blended = static.copy()
        if live.get("live_momentum_1m") != 0.0:
            blended[0] = live["live_momentum_1m"]
        if live.get("live_momentum_5m") != 0.0:
            blended[1] = live["live_momentum_5m"]
        if live.get("live_volatility") != 0.0:
            blended[2] = live["live_volatility"]
        blended[3] = live.get("live_liquidity",     static[3])
        blended[5] = live.get("live_book_imbalance", static[5])
        return blended

    # ── Market-state accessors ────────────────────────────────────────────

    def _cl(self, state: MarketState, asset: str) -> float:
        return {"BTC": state.chainlink_btc,
                "ETH": state.chainlink_eth,
                "SOL": state.chainlink_sol}[asset]

    def _mid(self, state: MarketState, asset: str) -> float:
        return {"BTC": state.btc_mid,
                "ETH": state.eth_mid,
                "SOL": state.sol_mid}[asset]

    def _momentum(self, asset: str) -> float:
        h = self._hist[asset]
        if len(h) < 20:
            return 0.0
        return (h[-1] - h[-20]) / h[-20]

    def _correlation_boost(self) -> float:
        if len(self._hist["BTC"]) < 20 or len(self._hist["ETH"]) < 20:
            return 0.0
        btc_m = (self._hist["BTC"][-1] - self._hist["BTC"][-20]) / self._hist["BTC"][-20]
        eth_m = (self._hist["ETH"][-1] - self._hist["ETH"][-20]) / self._hist["ETH"][-20]
        return 0.01 if btc_m * eth_m > 0 else -0.01

    def _cash(self, state: MarketState) -> float:
        return state.cash * self.cash_frac

    def _remaining(self, slug: str, token: Token, state: MarketState) -> float:
        pos = state.positions.get(slug)
        if not pos:
            return 500.0
        current = pos.yes_shares if token == Token.YES else pos.no_shares
        return max(0.0, 500.0 - current)

    # ── Main loop ─────────────────────────────────────────────────────────

    def on_tick(self, state: MarketState) -> list[Order]:
        orders: list[Order] = []
        cash = self._cash(state)

        # Update price history from MarketState (no I/O)
        for a in ("BTC", "ETH", "SOL"):
            p = self._mid(state, a)
            if p > 0:
                self._hist[a].append(p)

        # Compute live signals for each asset (pure computation)
        live_signals: Dict[str, dict] = {
            a: self.signal_engine.compute(a, state, self._hist[a])
            for a in ("BTC", "ETH", "SOL")
        }

        for slug, market in state.markets.items():
            asset    = _asset(slug)
            interval = _interval(slug)

            # ── Price setup ──────────────────────────────────────────
            cl = self._cl(state, asset)
            if slug not in self._open and cl > 0:
                self._open[slug] = cl
            cl_open = self._open.get(slug, 0)
            if cl_open <= 0:
                continue

            yes_ask = market.yes_ask
            no_ask  = market.no_ask
            if yes_ask <= 0 or no_ask <= 0:
                continue

            # ── Orthogonal feature array for this tick ───────────────
            ortho = self._ortho_array(asset, live_signals[asset])

            # ── Arbitrage check ──────────────────────────────────────
            combined = yes_ask + no_ask
            arb_edge = 1.0 - combined

            # Pre-fetched max_arb_spread stored in ortho[7] (scaled to bps)
            # Convert back: divide by 100
            ortho_arb_bps = ortho[7] / 100.0
            if ortho_arb_bps > 0.005:
                arb_threshold = self.arb_ortho_threshold
                self.ortho_enhanced_trades += 1
            else:
                arb_threshold = self.arb_standard_thresh

            if arb_edge >= arb_threshold:
                count = self._arb_count.get(slug, 0)
                if count < 8:
                    size_arb = min(
                        240.0,
                        self._remaining(slug, Token.YES, state),
                        self._remaining(slug, Token.NO,  state),
                        cash / combined if combined > 0 else 0.0,
                    )
                    if size_arb >= 20.0:
                        orders.append(Order(slug, Token.YES, Side.BUY, size_arb, yes_ask))
                        orders.append(Order(slug, Token.NO,  Side.BUY, size_arb, no_ask))
                        self._arb_count[slug] = count + 1
                        cash -= size_arb * combined
                        continue

            # ── ML prediction ────────────────────────────────────────
            base_feats     = _extract_base_features(market, cl, cl_open, interval)
            full_feats     = np.concatenate([base_feats, ortho])   # 21 + 8 = 29
            ml_prob        = self.model.predict(full_feats)
            self._feature_cache[slug] = full_feats

            # ── Orthogonal risk filter ───────────────────────────────
            liq = ortho[3]   # liquidity_score (0–1)
            if liq < self.liq_min:
                self.ortho_prevented_losses += 1
                continue

            size = float(_MAX_ENTRY.get(interval, 250))

            # Reduce size when Orthogonal momentum contradicts ML signal
            ortho_mom5 = ortho[1]   # ortho_momentum_5m (blended with live)
            if ml_prob > 0.5 and ortho_mom5 < -0.001:
                size *= 0.6
            elif ml_prob < 0.5 and ortho_mom5 > 0.001:
                size *= 0.6

            # ── Directional filter ───────────────────────────────────
            if (asset == "SOL"
                    or market.time_remaining_frac > 0.85
                    or market.time_remaining_frac < 0.03):
                continue

            mom = self._momentum(asset)
            if abs(mom) < self.momentum_threshold:
                continue

            adj_edge = self.min_edge + self._correlation_boost()
            fair     = _fair_prob(
                cl, cl_open,
                _VOL.get((asset, interval), 0.006),
                market.time_remaining_frac,
            )

            token: Optional[Token] = None
            ask   = 0.0
            edge_d = 0.0

            if cl > cl_open:
                token, ask, edge_d = Token.YES, yes_ask, (fair - yes_ask)
                if mom < 0 or market.yes_book.total_ask_size < _MIN_BOOK_DEPTH:
                    continue
            elif cl < cl_open:
                token, ask, edge_d = Token.NO, no_ask, ((1.0 - fair) - no_ask)
                if mom > 0 or market.no_book.total_ask_size < _MIN_BOOK_DEPTH:
                    continue

            if token and edge_d >= adj_edge and ask <= 0.84:
                if slug in self._entered and edge_d < self.min_edge * 1.5:
                    continue

                final_size = min(
                    size,
                    self._remaining(slug, token, state),
                    cash / ask if ask > 0 else 0.0,
                )
                if final_size >= 20.0:
                    orders.append(Order(slug, token, Side.BUY, final_size, min(ask + 0.012, 0.96)))
                    self._entered.add(slug)
                    self._entry_price[slug] = ask
                    cash -= final_size * ask

        return orders

    # ── Settlement: online model update ───────────────────────────────────

    def on_settlement(self, settlement: Settlement) -> None:
        slug = settlement.market_slug
        y    = 1.0 if settlement.outcome == Token.YES else 0.0
        feats = self._feature_cache.pop(slug, None)
        if feats is not None:
            self.model.update(feats, y)

        self._open.pop(slug, None)
        self._arb_count.pop(slug, None)
        self._entered.discard(slug)
        self._entry_price.pop(slug, None)

    def on_fill(self, fill: Fill) -> None:
        pass