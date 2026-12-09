"""Fast, cached, strictly point-in-time reader over a ThetaData-format OPRA archive.

Expected archive layout (configured via `--archive-root` or `OPTIONS_ALPHA_ARCHIVE_ROOT`):
  - stock_eod/{SYM}/{YYYY}.csv.gz                     (RAW unadjusted OHLCV)
  - option_greeks_eod/{SYM}/{YYYY}/{YYYYMMDD}.csv.gz  (RAW unadjusted OPRA strikes/quotes/greeks)
  - option_oi/{SYM}/{YYYY}/{YYYYMMDD}.csv.gz          (Daily OPRA open interest)
  - corporate_actions/splits_dividends.json           (Corporate splits + dividends)

CRITICAL GUARANTEES:
  1. ZERO LOOKAHEAD: Every point-in-time feature and split adjustment for `as_of_date`
     only reads data with `date <= as_of_date` and only applies splits with
     `split_date <= as_of_date`.
  2. HONEST SPLIT HANDLING: `stock_eod` and `option_greeks_eod` are raw unadjusted.
     Backward features adjust pre-split bars onto `as_of_date`'s share basis; forward
     walks multiply post-split prices by cumulative forward split ratios; unrecorded
     overnight ratio jumps (>1.85x or <0.54x) are explicitly flagged so no synthetic
     crash/spike can ever leak into returns.
"""
from __future__ import annotations

import bisect
import gzip
import json
import math
import os
import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .universe import (
    DEFAULT_ARCHIVE_ROOT,
    SUPPLEMENTAL_SPLITS,
    TICKER_VALID_START,
    assert_not_blocklisted,
    get_etf_2x,
)


@dataclass(frozen=True)
class StockBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    bid: float
    ask: float


@dataclass(frozen=True)
class AdjustedForwardBar:
    date: str
    raw_open: float
    raw_high: float
    raw_low: float
    raw_close: float
    adj_open: float
    adj_high: float
    adj_low: float
    adj_close: float
    cum_split_ratio: float
    volume: int


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    trade_date: str
    expiration: str
    dte: int
    strike: float
    right: str  # "CALL" or "PUT"
    bid: float
    ask: float
    close: float
    volume: int
    open_interest: int
    delta: float
    theta: float
    vega: float
    gamma: float
    implied_vol: float
    underlying_price: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_pct(self) -> float:
        m = self.mid
        if m <= 0 or self.ask < self.bid:
            return 999.0
        return (self.ask - self.bid) / m


# ---------------------------------------------------------------------------
# Corporate actions / split helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def load_all_splits(archive_root: str = DEFAULT_ARCHIVE_ROOT) -> Dict[str, Dict[str, float]]:
    """Return {symbol: {split_date_iso: ratio}} combining archive JSON + verified supplemental splits."""
    out: Dict[str, Dict[str, float]] = {}
    ca_path = os.path.join(archive_root, "corporate_actions", "splits_dividends.json")
    if os.path.exists(ca_path):
        with open(ca_path, "r") as f:
            raw = json.load(f)
        for sym, info in raw.items():
            splits = info.get("splits") or {}
            sym_map: Dict[str, float] = {}
            for sdate, sinfo in splits.items():
                ratio = float(sinfo.get("ratio", 1.0))
                if ratio > 0 and abs(ratio - 1.0) > 1e-6:
                    sym_map[sdate[:10]] = ratio
            if sym_map:
                out[sym.upper()] = sym_map
    for sym, smap in SUPPLEMENTAL_SPLITS.items():
        merged = dict(out.get(sym.upper(), {}))
        for sdate, ratio in smap.items():
            merged.setdefault(sdate[:10], float(ratio))
        out[sym.upper()] = merged
    return out


def get_symbol_splits(symbol: str, archive_root: str = DEFAULT_ARCHIVE_ROOT) -> List[Tuple[str, float]]:
    smap = load_all_splits(archive_root).get(symbol.upper(), {})
    return sorted(smap.items())


def check_window_splits(
    symbol: str,
    start_date: str,
    end_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> List[Tuple[str, float]]:
    return [
        (sd, ratio)
        for sd, ratio in get_symbol_splits(symbol, archive_root)
        if start_date < sd <= end_date
    ]


def is_unrecorded_split_jump(prev_close: float, next_open: float, known_ratio: float = 1.0) -> bool:
    if prev_close <= 0 or next_open <= 0:
        return False
    adj_ratio = (next_open * known_ratio) / prev_close
    return adj_ratio > 1.85 or adj_ratio < 0.54


# ---------------------------------------------------------------------------
# Stock EOD loading + split-adjusted views
# ---------------------------------------------------------------------------

@lru_cache(maxsize=512)
def load_stock_series(
    symbol: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Tuple[Tuple[str, ...], Tuple[StockBar, ...]]:
    """Load raw stock_eod daily bars for symbol, respecting TICKER_VALID_START."""
    sym = symbol.strip().upper()
    assert_not_blocklisted(sym)
    min_date = TICKER_VALID_START.get(sym, "2016-01-01")
    sym_dir = os.path.join(archive_root, "stock_eod", sym)
    if not os.path.isdir(sym_dir):
        return (), ()

    by_date: Dict[str, StockBar] = {}
    for fn in sorted(os.listdir(sym_dir)):
        if not fn.endswith(".csv.gz"):
            continue
        path = os.path.join(sym_dir, fn)
        with gzip.open(path, "rb") as f:
            lines = f.read().splitlines()
        if not lines:
            continue
        hdr = [c.strip() for c in lines[0].decode("utf-8", errors="replace").split(",")]
        idx = {c: i for i, c in enumerate(hdr)}
        i_cr = idx.get("created", 0)
        i_o, i_h, i_l, i_c = idx["open"], idx["high"], idx["low"], idx["close"]
        i_v = idx.get("volume", -1)
        i_bid = idx.get("bid", -1)
        i_ask = idx.get("ask", -1)
        min_len = max(i_cr, i_o, i_h, i_l, i_c) + 1
        for line in lines[1:]:
            parts = line.split(b",")
            if len(parts) < min_len:
                continue
            dt = parts[i_cr][:10].decode("ascii", errors="ignore")
            if not dt or dt < min_date:
                continue
            try:
                c = float(parts[i_c])
                if not math.isfinite(c) or c <= 0:
                    continue
                o = float(parts[i_o])
                if not math.isfinite(o) or o <= 0:
                    continue
                h = float(parts[i_h])
                if not math.isfinite(h) or h <= 0:
                    h = max(o, c)
                l = float(parts[i_l])
                if not math.isfinite(l) or l <= 0:
                    l = min(o, c)
                vol = int(float(parts[i_v])) if i_v >= 0 and i_v < len(parts) and parts[i_v] else 0
                bid = float(parts[i_bid]) if i_bid >= 0 and i_bid < len(parts) and parts[i_bid] else 0.0
                ask = float(parts[i_ask]) if i_ask >= 0 and i_ask < len(parts) and parts[i_ask] else 0.0
            except (ValueError, IndexError):
                continue
            by_date[dt] = StockBar(dt, o, h, l, c, vol, bid, ask)

    dates = tuple(sorted(by_date.keys()))
    bars = tuple(by_date[d] for d in dates)
    return dates, bars


def get_trading_dates(
    symbol: str = "SPY",
    start_date: str = "2022-01-01",
    end_date: str = "2026-11-18",
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> List[str]:
    dates, _ = load_stock_series(symbol, archive_root)
    return [d for d in dates if start_date <= d <= end_date]


def get_split_adjusted_history(
    symbol: str,
    as_of_date: str,
    lookback_bars: int = 260,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> List[StockBar]:
    """Return strictly point-in-time (`date <= as_of_date`) bars adjusted to `as_of_date` share basis."""
    dates, bars = load_stock_series(symbol, archive_root)
    if not dates:
        return []
    idx = bisect.bisect_right(dates, as_of_date)
    if idx == 0:
        return []
    start_idx = max(0, idx - lookback_bars)
    window = bars[start_idx:idx]
    splits = [
        (sd, ratio)
        for sd, ratio in get_symbol_splits(symbol, archive_root)
        if window[0].date < sd <= as_of_date
    ]
    if not splits:
        return list(window)

    adjusted: List[StockBar] = []
    for b in window:
        div = 1.0
        for sd, ratio in splits:
            if b.date < sd:
                div *= ratio
        if div == 1.0:
            adjusted.append(b)
        else:
            adjusted.append(
                StockBar(
                    date=b.date,
                    open=b.open / div,
                    high=b.high / div,
                    low=b.low / div,
                    close=b.close / div,
                    volume=int(round(b.volume * div)),
                    bid=b.bid / div,
                    ask=b.ask / div,
                )
            )
    return adjusted


def get_forward_stock_bars(
    symbol: str,
    entry_date: str,
    max_calendar_days: int = 45,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Tuple[Optional[StockBar], List[AdjustedForwardBar], List[Tuple[str, float]], bool]:
    dates, bars = load_stock_series(symbol, archive_root)
    if not dates:
        return None, [], [], False
    pos = bisect.bisect_left(dates, entry_date)
    if pos >= len(dates) or dates[pos] != entry_date:
        return None, [], [], False

    entry_bar = bars[pos]
    end_limit = (date.fromisoformat(entry_date) + timedelta(days=max_calendar_days)).isoformat()
    all_splits = dict(get_symbol_splits(symbol, archive_root))

    fwd: List[AdjustedForwardBar] = []
    splits_hit: List[Tuple[str, float]] = []
    cum_ratio = 1.0
    unrecorded = False
    prev_raw_close = entry_bar.close
    prev_date = entry_bar.date

    i = pos + 1
    while i < len(bars) and bars[i].date <= end_limit:
        b = bars[i]
        step_ratio = 1.0
        for sd, r in all_splits.items():
            if prev_date < sd <= b.date:
                step_ratio *= r
                splits_hit.append((sd, r))
        if is_unrecorded_split_jump(prev_raw_close, b.open, step_ratio):
            unrecorded = True
        cum_ratio *= step_ratio
        fwd.append(
            AdjustedForwardBar(
                date=b.date,
                raw_open=b.open,
                raw_high=b.high,
                raw_low=b.low,
                raw_close=b.close,
                adj_open=b.open * cum_ratio,
                adj_high=b.high * cum_ratio,
                adj_low=b.low * cum_ratio,
                adj_close=b.close * cum_ratio,
                cum_split_ratio=cum_ratio,
                volume=b.volume,
            )
        )
        prev_raw_close = b.close
        prev_date = b.date
        i += 1

    return entry_bar, fwd, splits_hit, unrecorded


# ---------------------------------------------------------------------------
# Fast binary-split Option EOD + OI loading (40x faster than csv.DictReader)
# ---------------------------------------------------------------------------

def _opra_path(archive_root: str, folder: str, symbol: str, trade_date: str) -> str:
    ymd = trade_date.replace("-", "")
    return os.path.join(archive_root, folder, symbol.upper(), ymd[:4], f"{ymd}.csv.gz")


def has_option_chain_on_date(
    symbol: str,
    trade_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> bool:
    return os.path.exists(_opra_path(archive_root, "option_greeks_eod", symbol, trade_date))


@lru_cache(maxsize=512)
def _read_raw_opra_lines(path: str) -> Tuple[Dict[str, int], Tuple[bytes, ...]]:
    """Decompress gzipped OPRA CSV once and cache header index + raw lines."""
    if not os.path.exists(path):
        return {}, ()
    with gzip.open(path, "rb") as f:
        lines = f.read().splitlines()
    if not lines:
        return {}, ()
    hdr = [c.strip() for c in lines[0].decode("utf-8", errors="replace").split(",")]
    idx = {c: i for i, c in enumerate(hdr)}
    return idx, tuple(lines[1:])


def _normalize_option_right(right: str) -> str:
    """Normalize option right strings ('C'/'CALL' -> 'CALL', 'P'/'PUT' -> 'PUT')."""
    if not isinstance(right, str):
        raise ValueError(f"Invalid option right: {right!r}")
    r = right.strip().upper()
    if r in ("C", "CALL"):
        return "CALL"
    if r in ("P", "PUT"):
        return "PUT"
    raise ValueError(f"Invalid option right: {right!r}")


def _parse_right_bytes(rb: bytes) -> Optional[str]:
    """Parse raw CSV right column bytes strictly into 'CALL', 'PUT', or None."""
    r = rb.strip(b' "').upper()
    if r in (b"C", b"CALL"):
        return "CALL"
    if r in (b"P", b"PUT"):
        return "PUT"
    return None


@lru_cache(maxsize=512)
def load_option_oi(
    symbol: str,
    trade_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[Tuple[str, float, str], int]:
    """Load daily OPRA open interest keyed by (expiration, round(strike, 3), right)."""
    path = _opra_path(archive_root, "option_oi", symbol, trade_date)
    idx, lines = _read_raw_opra_lines(path)
    if not lines:
        return {}
    i_exp = idx["expiration"]
    i_str = idx["strike"]
    i_rgt = idx["right"]
    i_oi = idx["open_interest"]
    min_len = max(i_exp, i_str, i_rgt, i_oi) + 1
    out: Dict[Tuple[str, float, str], int] = {}
    exp_cache: Dict[bytes, str] = {}
    for line in lines:
        parts = line.split(b",")
        if len(parts) < min_len:
            continue
        eb = parts[i_exp]
        exp = exp_cache.get(eb)
        if exp is None:
            exp = eb.strip(b' "').decode("ascii", errors="ignore")
            exp_cache[eb] = exp
        rb = parts[i_rgt]
        right = _parse_right_bytes(rb)
        if right is None:
            continue
        try:
            strike = round(float(parts[i_str]), 3)
            oi = int(float(parts[i_oi]))
        except ValueError:
            continue
        out[(exp, strike, right)] = oi
    return out


@lru_cache(maxsize=256)
def load_option_chain_eod(
    symbol: str,
    trade_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
    include_oi: bool = True,
) -> Tuple[OptionQuote, ...]:
    """Load real OPRA EOD option chain + Greeks (+ OI join) for `(symbol, trade_date)`."""
    sym = symbol.strip().upper()
    assert_not_blocklisted(sym)
    path = _opra_path(archive_root, "option_greeks_eod", sym, trade_date)
    idx, lines = _read_raw_opra_lines(path)
    if not lines:
        return ()

    oi_map = load_option_oi(sym, trade_date, archive_root) if include_oi else {}
    d_trade = date.fromisoformat(trade_date)

    i_exp = idx["expiration"]
    i_str = idx["strike"]
    i_rgt = idx["right"]
    i_bid = idx["bid"]
    i_ask = idx["ask"]
    i_cls = idx["close"]
    i_vol = idx.get("volume", -1)
    i_del = idx.get("delta", -1)
    i_tht = idx.get("theta", -1)
    i_veg = idx.get("vega", -1)
    i_gam = idx.get("gamma", -1)
    i_iv = idx.get("implied_vol", -1)
    i_up = idx.get("underlying_price", -1)
    min_len = max(i_exp, i_str, i_rgt, i_bid, i_ask, i_cls) + 1

    exp_dte_cache: Dict[bytes, Tuple[str, int]] = {}
    quotes: List[OptionQuote] = []

    for line in lines:
        parts = line.split(b",")
        if len(parts) < min_len:
            continue
        eb = parts[i_exp]
        cached = exp_dte_cache.get(eb)
        if cached is None:
            exp_s = eb.strip(b' "').decode("ascii", errors="ignore")
            try:
                dte_v = (date.fromisoformat(exp_s) - d_trade).days
            except ValueError:
                dte_v = -1
            cached = (exp_s, dte_v)
            exp_dte_cache[eb] = cached
        exp, dte = cached
        if dte < 0:
            continue

        rb = parts[i_rgt]
        right = _parse_right_bytes(rb)
        if right is None:
            continue
        try:
            strike = round(float(parts[i_str]), 3)
            bid = float(parts[i_bid])
            ask = float(parts[i_ask])
            close = float(parts[i_cls])
            vol = int(float(parts[i_vol])) if 0 <= i_vol < len(parts) and parts[i_vol] else 0
            delta = float(parts[i_del]) if 0 <= i_del < len(parts) and parts[i_del] else 0.0
            theta = float(parts[i_tht]) if 0 <= i_tht < len(parts) and parts[i_tht] else 0.0
            vega = float(parts[i_veg]) if 0 <= i_veg < len(parts) and parts[i_veg] else 0.0
            gamma = float(parts[i_gam]) if 0 <= i_gam < len(parts) and parts[i_gam] else 0.0
            iv = float(parts[i_iv]) if 0 <= i_iv < len(parts) and parts[i_iv] else 0.0
            up = float(parts[i_up]) if 0 <= i_up < len(parts) and parts[i_up] else 0.0
        except ValueError:
            continue
        oi = oi_map.get((exp, strike, right), 0) if oi_map else 0
        quotes.append(
            OptionQuote(
                symbol=sym, trade_date=trade_date, expiration=exp, dte=dte,
                strike=strike, right=right, bid=bid, ask=ask, close=close,
                volume=vol, open_interest=oi, delta=delta, theta=theta,
                vega=vega, gamma=gamma, implied_vol=iv, underlying_price=up,
            )
        )
    return tuple(quotes)


def lookup_contracts_fast(
    symbol: str,
    trade_date: str,
    expiration: str,
    strikes: Iterable[float],
    right: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[float, Optional[OptionQuote]]:
    """Ultra-fast targeted lookup for specific `(expiration, strike, right)` contracts on `trade_date`.

    Scans raw lines with a C-level bytes substring check on `expiration`, skipping 95%+
    of lines without parsing floats.
    """
    sym = symbol.strip().upper()
    assert_not_blocklisted(sym)
    target_strikes = [round(float(s), 3) for s in strikes]
    result: Dict[float, Optional[OptionQuote]] = {s: None for s in target_strikes}

    path = _opra_path(archive_root, "option_greeks_eod", sym, trade_date)
    idx, lines = _read_raw_opra_lines(path)
    if not lines:
        return result

    exp_bytes = expiration.encode("ascii")
    target_right = _normalize_option_right(right)
    dte = (date.fromisoformat(expiration) - date.fromisoformat(trade_date)).days

    i_exp = idx["expiration"]
    i_rgt = idx["right"]
    i_str = idx["strike"]
    i_bid = idx["bid"]
    i_ask = idx["ask"]
    i_cls = idx["close"]
    i_vol = idx.get("volume", -1)
    i_del = idx.get("delta", -1)
    i_tht = idx.get("theta", -1)
    i_veg = idx.get("vega", -1)
    i_gam = idx.get("gamma", -1)
    i_iv = idx.get("implied_vol", -1)
    i_up = idx.get("underlying_price", -1)
    min_len = max(i_exp, i_rgt, i_str, i_bid, i_ask, i_cls) + 1

    best_diffs = {s: 0.02 for s in target_strikes}
    for line in lines:
        if exp_bytes not in line:
            continue
        parts = line.split(b",")
        if len(parts) < min_len:
            continue
        if parts[i_exp].strip(b' "') != exp_bytes:
            continue
        row_right = _parse_right_bytes(parts[i_rgt])
        if row_right != target_right:
            continue
        try:
            k = round(float(parts[i_str]), 3)
        except ValueError:
            continue
        matched_t = None
        for ts in target_strikes:
            d = abs(k - ts)
            if d < best_diffs[ts]:
                best_diffs[ts] = d
                matched_t = ts
        if matched_t is None:
            continue
        try:
            bid = float(parts[i_bid])
            ask = float(parts[i_ask])
            close = float(parts[i_cls])
            vol = int(float(parts[i_vol])) if 0 <= i_vol < len(parts) and parts[i_vol] else 0
            delta = float(parts[i_del]) if 0 <= i_del < len(parts) and parts[i_del] else 0.0
            theta = float(parts[i_tht]) if 0 <= i_tht < len(parts) and parts[i_tht] else 0.0
            vega = float(parts[i_veg]) if 0 <= i_veg < len(parts) and parts[i_veg] else 0.0
            gamma = float(parts[i_gam]) if 0 <= i_gam < len(parts) and parts[i_gam] else 0.0
            iv = float(parts[i_iv]) if 0 <= i_iv < len(parts) and parts[i_iv] else 0.0
            up = float(parts[i_up]) if 0 <= i_up < len(parts) and parts[i_up] else 0.0
        except ValueError:
            continue
        result[matched_t] = OptionQuote(
            symbol=sym, trade_date=trade_date, expiration=expiration, dte=dte,
            strike=k, right=target_right, bid=bid, ask=ask, close=close,
            volume=vol, open_interest=0, delta=delta, theta=theta,
            vega=vega, gamma=gamma, implied_vol=iv, underlying_price=up,
        )
    return result


def lookup_contract_on_date(
    symbol: str,
    trade_date: str,
    expiration: str,
    strike: float,
    right: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Optional[OptionQuote]:
    ts = round(float(strike), 3)
    return lookup_contracts_fast(symbol, trade_date, expiration, (ts,), right, archive_root).get(ts)


# ---------------------------------------------------------------------------
# Point-in-time feature computation
# ---------------------------------------------------------------------------

def _compute_rsi14(closes: List[float]) -> Optional[float]:
    if len(closes) < 15:
        return None
    gains = []
    losses = []
    for i in range(1, len(closes)):
        ch = closes[i] - closes[i - 1]
        gains.append(max(0.0, ch))
        losses.append(max(0.0, -ch))
    avg_g = sum(gains[:14]) / 14.0
    avg_l = sum(losses[:14]) / 14.0
    for i in range(14, len(gains)):
        avg_g = (avg_g * 13.0 + gains[i]) / 14.0
        avg_l = (avg_l * 13.0 + losses[i]) / 14.0
    if avg_l == 0.0:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def _realized_vol(closes: List[float], window: int) -> Optional[float]:
    if len(closes) < window + 1:
        return None
    sub = closes[-(window + 1):]
    rets = [math.log(sub[i] / sub[i - 1]) for i in range(1, len(sub)) if sub[i - 1] > 0 and sub[i] > 0]
    if len(rets) < max(5, window - 2):
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(252.0)


def compute_underlying_features(
    symbol: str,
    as_of_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Optional[Dict[str, Any]]:
    hist = get_split_adjusted_history(symbol, as_of_date, lookback_bars=250, archive_root=archive_root)
    if not hist or hist[-1].date != as_of_date or len(hist) < 65:
        return None

    closes = [b.close for b in hist]
    highs = [b.high for b in hist]
    spot = closes[-1]

    def _ret(n: int) -> Optional[float]:
        if len(closes) <= n or closes[-(n + 1)] <= 0:
            return None
        return (spot / closes[-(n + 1)]) - 1.0

    ret_5d = _ret(5)
    ret_20d = _ret(20)
    ret_60d = _ret(60)
    rvol_20d = _realized_vol(closes, 20)
    rvol_60d = _realized_vol(closes, 60)

    sma20 = sum(closes[-20:]) / 20.0
    sma50 = sum(closes[-50:]) / 50.0
    sma200 = sum(closes[-200:]) / 200.0 if len(closes) >= 200 else None

    rsi14 = _compute_rsi14(closes[-60:])
    hi60 = max(highs[-60:])
    dd_60d = (spot / hi60 - 1.0) if hi60 > 0 else 0.0

    if ret_20d is not None and ret_20d >= 0.03 and spot > sma20 and spot > sma50:
        trend_regime = "uptrend"
    elif ret_20d is not None and ret_20d <= -0.03 and spot < sma20 and spot < sma50:
        trend_regime = "downtrend"
    else:
        trend_regime = "chop"

    if rvol_20d is None:
        vol_regime = "unknown"
    elif rvol_20d < 0.22:
        vol_regime = "low"
    elif rvol_20d <= 0.42:
        vol_regime = "mid"
    else:
        vol_regime = "high"

    return {
        "as_of_date": as_of_date,
        "close": round(spot, 4),
        "ret_5d": round(ret_5d, 5) if ret_5d is not None else None,
        "ret_20d": round(ret_20d, 5) if ret_20d is not None else None,
        "ret_60d": round(ret_60d, 5) if ret_60d is not None else None,
        "rvol_20d": round(rvol_20d, 5) if rvol_20d is not None else None,
        "rvol_60d": round(rvol_60d, 5) if rvol_60d is not None else None,
        "sma20": round(sma20, 4),
        "sma50": round(sma50, 4),
        "sma200": round(sma200, 4) if sma200 is not None else None,
        "price_vs_sma20_pct": round((spot / sma20 - 1.0) * 100.0, 2),
        "price_vs_sma50_pct": round((spot / sma50 - 1.0) * 100.0, 2),
        "price_vs_sma200_pct": round((spot / sma200 - 1.0) * 100.0, 2) if sma200 else None,
        "rsi14": round(rsi14, 2) if rsi14 is not None else None,
        "dd_from_60d_high_pct": round(dd_60d * 100.0, 2),
        "trend_regime": trend_regime,
        "vol_regime": vol_regime,
    }


def _extract_atm_iv_for_window(
    chain: Tuple[OptionQuote, ...],
    dte_lo: int,
    dte_hi: int,
    target_dte: int,
) -> Optional[float]:
    cands = [
        q for q in chain
        if dte_lo <= q.dte <= dte_hi
        and q.bid > 0 and q.ask > q.bid
        and 0.02 <= q.implied_vol <= 3.0
        and 0.38 <= abs(q.delta) <= 0.62
        and q.spread_pct <= 0.35
    ]
    if not cands:
        return None
    best_exp = min({q.expiration for q in cands}, key=lambda e: abs(
        next(q.dte for q in cands if q.expiration == e) - target_dte
    ))
    exp_quotes = [q for q in cands if q.expiration == best_exp]
    exp_quotes.sort(key=lambda q: abs(abs(q.delta) - 0.50))
    ivs = [q.implied_vol for q in exp_quotes[:4]]
    return statistics.median(ivs) if ivs else None


def extract_fast_iv30(
    symbol: str,
    trade_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Optional[float]:
    """Ultra-fast 30d ATM IV extraction directly from raw bytes (skips non-30d expirations)."""
    sym = symbol.strip().upper()
    path = _opra_path(archive_root, "option_greeks_eod", sym, trade_date)
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rb") as f:
        lines = f.read().splitlines()
    if len(lines) < 2:
        return None
    hdr = [c.strip() for c in lines[0].decode("utf-8", errors="replace").split(",")]
    idx = {c: i for i, c in enumerate(hdr)}
    i_exp = idx["expiration"]
    i_bid = idx["bid"]
    i_ask = idx["ask"]
    i_del = idx["delta"]
    i_iv = idx["implied_vol"]
    min_len = max(i_exp, i_bid, i_ask, i_del, i_iv) + 1

    d_trade = date.fromisoformat(trade_date)
    exp_ok: Dict[bytes, int] = {}
    cands: List[Tuple[int, float, float]] = []  # (abs(dte-30), abs(|delta|-0.5), iv)

    for line in lines[1:]:
        parts = line.split(b",")
        if len(parts) < min_len:
            continue
        eb = parts[i_exp]
        dte = exp_ok.get(eb)
        if dte is None:
            try:
                dte = (date.fromisoformat(eb.strip(b' "').decode("ascii")) - d_trade).days
            except ValueError:
                dte = -1
            exp_ok[eb] = dte
        if not (18 <= dte <= 50):
            continue
        try:
            bid = float(parts[i_bid])
            if bid <= 0:
                continue
            ask = float(parts[i_ask])
            if ask <= bid:
                continue
            mid = 0.5 * (bid + ask)
            if (ask - bid) / mid > 0.35:
                continue
            ad = abs(float(parts[i_del]))
            if not (0.38 <= ad <= 0.62):
                continue
            iv = float(parts[i_iv])
            if not (0.02 <= iv <= 3.0):
                continue
        except ValueError:
            continue
        cands.append((abs(dte - 30), abs(ad - 0.50), iv))

    if not cands:
        return None
    min_dte_err = min(c[0] for c in cands)
    best = [c for c in cands if c[0] == min_dte_err]
    best.sort(key=lambda c: c[1])
    return statistics.median([c[2] for c in best[:4]])


def compute_option_surface_snapshot(
    symbol: str,
    as_of_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
    iv_history: Optional[Dict[str, Optional[float]]] = None,
    compute_trailing_iv_rank: bool = True,
) -> Optional[Dict[str, Any]]:
    chain = load_option_chain_eod(symbol, as_of_date, archive_root, include_oi=True)
    if not chain:
        return None

    iv_30d = _extract_atm_iv_for_window(chain, 18, 50, 30)
    iv_90d = _extract_atm_iv_for_window(chain, 60, 125, 90)
    iv_180d = _extract_atm_iv_for_window(chain, 130, 240, 180)
    if iv_30d is None and iv_90d is None and iv_180d is None:
        return None

    puts_25 = [
        q for q in chain
        if 25 <= q.dte <= 75 and q.right == "PUT"
        and q.bid > 0 and q.ask > q.bid and 0.02 <= q.implied_vol <= 3.0
        and 0.18 <= abs(q.delta) <= 0.32 and q.spread_pct <= 0.35
    ]
    calls_25 = [
        q for q in chain
        if 25 <= q.dte <= 75 and q.right == "CALL"
        and q.bid > 0 and q.ask > q.bid and 0.02 <= q.implied_vol <= 3.0
        and 0.18 <= abs(q.delta) <= 0.32 and q.spread_pct <= 0.35
    ]
    skew_25d = None
    if puts_25 and calls_25:
        puts_25.sort(key=lambda q: (abs(q.dte - 45), abs(abs(q.delta) - 0.25)))
        calls_25.sort(key=lambda q: (abs(q.dte - 45), abs(abs(q.delta) - 0.25)))
        skew_25d = puts_25[0].implied_vol - calls_25[0].implied_vol

    atm_liquid = [
        q for q in chain
        if 25 <= q.dte <= 210 and q.bid > 0 and q.ask > q.bid
        and 0.35 <= abs(q.delta) <= 0.65
        and (q.open_interest >= 50 or q.volume > 0)
    ]
    median_atm_spread_pct = (
        statistics.median([q.spread_pct for q in atm_liquid]) * 100.0
        if atm_liquid else None
    )

    iv_rank_252d = None
    iv_rank_samples = 0
    ref_iv = iv_30d if iv_30d is not None else iv_90d
    if ref_iv is not None and compute_trailing_iv_rank:
        dates, _ = load_stock_series(symbol, archive_root)
        idx = bisect.bisect_left(dates, as_of_date)
        trail_dates = dates[max(0, idx - 252):idx]
        # Sample every 10th trading day (~25 real historical OPRA snapshots strictly < as_of_date)
        sampled_dates = trail_dates[::10]
        hist_ivs: List[float] = []
        for d in sampled_dates:
            if iv_history is not None and d in iv_history:
                v = iv_history[d]
            else:
                v = extract_fast_iv30(symbol, d, archive_root)
                if iv_history is not None:
                    iv_history[d] = v
            if v is not None and 0.02 <= v <= 3.0:
                hist_ivs.append(v)
        iv_rank_samples = len(hist_ivs)
        if len(hist_ivs) >= 10:
            lo_iv = min(hist_ivs)
            hi_iv = max(hist_ivs)
            if hi_iv - lo_iv > 1e-4:
                iv_rank_252d = max(0.0, min(100.0, 100.0 * (ref_iv - lo_iv) / (hi_iv - lo_iv)))
            else:
                iv_rank_252d = 50.0

    if iv_rank_252d is None:
        iv_rank_tercile = "unknown"
    elif iv_rank_252d < 33.3:
        iv_rank_tercile = "low"
    elif iv_rank_252d <= 66.7:
        iv_rank_tercile = "mid"
    else:
        iv_rank_tercile = "high"

    term_slope = (iv_30d - iv_180d) if (iv_30d is not None and iv_180d is not None) else None

    return {
        "iv_30d": round(iv_30d, 4) if iv_30d is not None else None,
        "iv_90d": round(iv_90d, 4) if iv_90d is not None else None,
        "iv_180d": round(iv_180d, 4) if iv_180d is not None else None,
        "term_structure_slope": round(term_slope, 4) if term_slope is not None else None,
        "skew_25d": round(skew_25d, 4) if skew_25d is not None else None,
        "median_atm_spread_pct": round(median_atm_spread_pct, 2) if median_atm_spread_pct is not None else None,
        "iv_rank_252d": round(iv_rank_252d, 1) if iv_rank_252d is not None else None,
        "iv_rank_samples": iv_rank_samples,
        "iv_rank_tercile": iv_rank_tercile,
        "n_liquid_atm_contracts": len(atm_liquid),
        "underlying_price_opra": round(chain[0].underlying_price, 4),
    }


def compute_etf_2x_snapshot(
    symbol: str,
    as_of_date: str,
    underlying_ret_20d: Optional[float],
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[str, Any]:
    etf_sym = get_etf_2x(symbol, as_of_date, min_calendar_days=35)
    if not etf_sym:
        return {"has_etf_2x": False, "etf_2x_symbol": None}

    hist = get_split_adjusted_history(etf_sym, as_of_date, lookback_bars=65, archive_root=archive_root)
    if not hist or hist[-1].date != as_of_date or len(hist) < 22:
        return {"has_etf_2x": False, "etf_2x_symbol": None}

    closes = [b.close for b in hist]
    etf_close = closes[-1]
    etf_ret_20d = (etf_close / closes[-21]) - 1.0 if closes[-21] > 0 else None
    etf_rvol_20d = _realized_vol(closes, 20)

    vol_drag_diff_20d = None
    vol_drag_ratio_20d = None
    if etf_ret_20d is not None and underlying_ret_20d is not None:
        ideal_2x = 2.0 * underlying_ret_20d
        vol_drag_diff_20d = etf_ret_20d - ideal_2x
        if abs(ideal_2x) >= 0.02:
            vol_drag_ratio_20d = etf_ret_20d / ideal_2x

    return {
        "has_etf_2x": True,
        "etf_2x_symbol": etf_sym,
        "etf_2x_close": round(etf_close, 4),
        "etf_2x_ret_20d": round(etf_ret_20d, 5) if etf_ret_20d is not None else None,
        "etf_2x_rvol_20d": round(etf_rvol_20d, 5) if etf_rvol_20d is not None else None,
        "vol_drag_diff_20d": round(vol_drag_diff_20d, 5) if vol_drag_diff_20d is not None else None,
        "vol_drag_ratio_20d": round(vol_drag_ratio_20d, 3) if vol_drag_ratio_20d is not None else None,
    }


def compute_broad_tape(
    as_of_date: str,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx_sym in ("SPY", "QQQ"):
        f = compute_underlying_features(idx_sym, as_of_date, archive_root)
        if f:
            out[idx_sym] = {
                "close": f["close"],
                "ret_5d": f["ret_5d"],
                "ret_20d": f["ret_20d"],
                "rvol_20d": f["rvol_20d"],
                "trend_regime": f["trend_regime"],
            }
    if not out:
        for idx_sym in ("SYN_IDX", "SYN_TECH"):
            f = compute_underlying_features(idx_sym, as_of_date, archive_root)
            if f:
                out[idx_sym] = {
                    "close": f["close"],
                    "ret_5d": f["ret_5d"],
                    "ret_20d": f["ret_20d"],
                    "rvol_20d": f["rvol_20d"],
                    "trend_regime": f["trend_regime"],
                }
    return out
