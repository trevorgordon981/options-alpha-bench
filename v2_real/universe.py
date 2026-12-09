"""Curated liquid OPRA + 2x ETF universe and archive configuration for options-alpha-bench v2.1.

Configure your local ThetaData-format OPRA archive root via `--archive-root` or the
`OPTIONS_ALPHA_ARCHIVE_ROOT` environment variable (defaults to `./data/opra_archive`).
Optional symbol exclusions may be configured via `OPTIONS_ALPHA_BLOCKLIST` (comma-separated
symbols) and `OPTIONS_ALPHA_BLOCKLIST_PREFIXES` (comma-separated prefixes).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Set, Tuple

ARCHIVE_ROOT_ENV_VAR = "OPTIONS_ALPHA_ARCHIVE_ROOT"
DEFAULT_ARCHIVE_ROOT = os.environ.get(ARCHIVE_ROOT_ENV_VAR, "./data/opra_archive")

# Optional symbol exclusions (empty by default; configurable via env vars or programmatic override).
BLOCKLIST_EXACT: Set[str] = set()
BLOCKLIST_PREFIXES: Tuple[str, ...] = ()

# Verified 1:1 underlying -> (2x bull ETF symbol, verified inception YYYY-MM-DD).
# Inception dates guard against historical ticker reuse (e.g. NVDL 2016-2017 prior ticker).
ETF_2X_INFO: Dict[str, Tuple[str, str]] = {
    # Index / Commodity / Crypto ETFs (6)
    "SPY": ("SSO", "2017-01-03"),
    "QQQ": ("QLD", "2017-01-03"),
    "DIA": ("DDM", "2017-01-03"),
    "GLD": ("UGL", "2017-01-03"),
    "USO": ("UCO", "2017-01-03"),
    "BITO": ("BITX", "2023-06-27"),
    # Single-stock 2x ETFs (14)
    "NVDA": ("NVDL", "2022-12-13"),
    "AAPL": ("AAPU", "2022-08-09"),
    "AMZN": ("AMZU", "2022-09-07"),
    "MSFT": ("MSFU", "2022-09-07"),
    "GOOGL": ("GGLL", "2022-09-07"),
    "COIN": ("CONL", "2022-08-09"),
    "AMD": ("AMDL", "2024-03-18"),
    "META": ("METU", "2024-06-05"),
    "TSM": ("TSMX", "2024-10-03"),
    "MU": ("MUU", "2024-10-10"),
    "AVGO": ("AVL", "2024-10-10"),
    "PLTR": ("PLTU", "2024-12-11"),
    "ARM": ("ARMG", "2025-01-14"),
    "ANET": ("ANEL", "2025-09-04"),
}

# Synthetic demo fixture 2x ETF pairings (used solely by fixtures/v21_synthetic/ offline tests/demo).
SYNTHETIC_ETF_2X_INFO: Dict[str, Tuple[str, str]] = {
    "SYN_IDX": ("SYN_IDX2X", "2023-01-03"),
    "SYN_A": ("SYN_A2X", "2023-06-01"),
    "SYN_B": ("SYN_B2X", "2023-06-01"),
    "SYN_C": ("SYN_C2X", "2024-06-05"),
}

ETF_2X_MAP: Dict[str, str] = {u: pair[0] for u, pair in ETF_2X_INFO.items()}

# Valid start dates for symbols whose ticker was reused historically in stock_eod.
TICKER_VALID_START: Dict[str, str] = {
    "NVDL": "2022-12-13",
    "META": "2022-06-09",  # Prior 2021-2022 rows tracked a different ETF ticker
    "IBIT": "2024-01-11",
    "ARM": "2024-01-02",   # OPRA coverage starts 2024
    "CEG": "2022-02-02",
    "SYN_A2X": "2023-06-01",
    "SYN_C2X": "2024-06-05",
}

# Verified corporate splits observed in raw stock_eod that may be absent from
# corporate_actions/splits_dividends.json (ratio = new_shares / old_shares).
SUPPLEMENTAL_SPLITS: Dict[str, Dict[str, float]] = {
    "WMT": {"2024-02-26": 3.0},
    "CMG": {"2024-06-26": 50.0},
    "LRCX": {"2024-10-03": 10.0},
    "KLAC": {"2026-06-12": 10.0},
    "SHOP": {"2022-06-29": 10.0},
    "XLY": {"2025-12-05": 2.0},
    "GE": {"2021-08-02": 0.125},
}


@dataclass(frozen=True)
class TickerMeta:
    symbol: str
    sector: str
    is_etf: bool
    etf_2x: Optional[str] = None
    etf_2x_inception: Optional[str] = None


# 48 liquid OPRA underlyings spanning indices, commodities, crypto, semis, megacap tech,
# software, financials, industrials, power/utilities, energy, and consumer leaders.
UNIVERSE_META: Dict[str, TickerMeta] = {
    # --- 20 paired 2x ETF underlyings ---
    "SPY": TickerMeta("SPY", "index", True, "SSO", "2017-01-03"),
    "QQQ": TickerMeta("QQQ", "index", True, "QLD", "2017-01-03"),
    "DIA": TickerMeta("DIA", "index", True, "DDM", "2017-01-03"),
    "GLD": TickerMeta("GLD", "commodity", True, "UGL", "2017-01-03"),
    "USO": TickerMeta("USO", "commodity", True, "UCO", "2017-01-03"),
    "BITO": TickerMeta("BITO", "crypto", True, "BITX", "2023-06-27"),
    "NVDA": TickerMeta("NVDA", "semis", False, "NVDL", "2022-12-13"),
    "AAPL": TickerMeta("AAPL", "megacap_tech", False, "AAPU", "2022-08-09"),
    "AMZN": TickerMeta("AMZN", "megacap_tech", False, "AMZU", "2022-09-07"),
    "MSFT": TickerMeta("MSFT", "megacap_tech", False, "MSFU", "2022-09-07"),
    "GOOGL": TickerMeta("GOOGL", "megacap_tech", False, "GGLL", "2022-09-07"),
    "META": TickerMeta("META", "megacap_tech", False, "METU", "2024-06-05"),
    "MU": TickerMeta("MU", "semis", False, "MUU", "2024-10-10"),
    "AMD": TickerMeta("AMD", "semis", False, "AMDL", "2024-03-18"),
    "COIN": TickerMeta("COIN", "crypto", False, "CONL", "2022-08-09"),
    "AVGO": TickerMeta("AVGO", "semis", False, "AVL", "2024-10-10"),
    "PLTR": TickerMeta("PLTR", "software", False, "PLTU", "2024-12-11"),
    "ARM": TickerMeta("ARM", "semis", False, "ARMG", "2025-01-14"),
    "TSM": TickerMeta("TSM", "semis", False, "TSMX", "2024-10-03"),
    "ANET": TickerMeta("ANET", "networking", False, "ANEL", "2025-09-04"),
    # --- 28 broad liquid OPRA names across uncorrelated sectors ---
    "IWM": TickerMeta("IWM", "index", True),
    "SMH": TickerMeta("SMH", "semis", True),
    "SLV": TickerMeta("SLV", "commodity", True),
    "TLT": TickerMeta("TLT", "rates", True),
    "XLF": TickerMeta("XLF", "financials", True),
    "XLE": TickerMeta("XLE", "energy", True),
    "XLI": TickerMeta("XLI", "industrials", True),
    "GDX": TickerMeta("GDX", "commodity", True),
    "NFLX": TickerMeta("NFLX", "media_tech", False),
    "ORCL": TickerMeta("ORCL", "software", False),
    "CRM": TickerMeta("CRM", "software", False),
    "CRWD": TickerMeta("CRWD", "software", False),
    "PANW": TickerMeta("PANW", "software", False),
    "QCOM": TickerMeta("QCOM", "semis", False),
    "AMAT": TickerMeta("AMAT", "semis", False),
    "MRVL": TickerMeta("MRVL", "semis", False),
    "JPM": TickerMeta("JPM", "financials", False),
    "GS": TickerMeta("GS", "financials", False),
    "CAT": TickerMeta("CAT", "industrials", False),
    "XOM": TickerMeta("XOM", "energy", False),
    "COST": TickerMeta("COST", "consumer", False),
    "WMT": TickerMeta("WMT", "consumer", False),
    "UBER": TickerMeta("UBER", "tech_platform", False),
    "HOOD": TickerMeta("HOOD", "fintech", False),
    "MSTR": TickerMeta("MSTR", "crypto", False),
    "CEG": TickerMeta("CEG", "power_utilities", False),
    "VST": TickerMeta("VST", "power_utilities", False),
    "APP": TickerMeta("APP", "adtech", False),
}

UNIVERSE: List[str] = list(UNIVERSE_META.keys())


def resolve_archive_root(archive_root: Optional[str] = None) -> str:
    """Resolve the OPRA archive directory from explicit arg, env var, or default."""
    raw = archive_root if archive_root is not None else os.environ.get(ARCHIVE_ROOT_ENV_VAR, DEFAULT_ARCHIVE_ROOT)
    return os.path.abspath(os.path.expanduser(raw))


def require_archive_root(archive_root: Optional[str] = None) -> str:
    """Verify that the configured OPRA archive root exists and contains stock_eod/."""
    resolved = resolve_archive_root(archive_root)
    if not os.path.isdir(resolved) or not os.path.isdir(os.path.join(resolved, "stock_eod")):
        raise FileNotFoundError(
            f"OPRA archive not found at {resolved!r}. "
            f"Provide a ThetaData-format OPRA archive via --archive-root or "
            f"export {ARCHIVE_ROOT_ENV_VAR}=/path/to/opra_archive, or use the "
            f"bundled offline synthetic fixture at fixtures/v21_synthetic/opra_archive."
        )
    return resolved


def _env_blocklist_exact() -> Set[str]:
    raw = os.environ.get("OPTIONS_ALPHA_BLOCKLIST", "").strip()
    if not raw:
        return set()
    return {tok.strip().upper() for tok in raw.split(",") if tok.strip()}


def _env_blocklist_prefixes() -> Tuple[str, ...]:
    raw = os.environ.get("OPTIONS_ALPHA_BLOCKLIST_PREFIXES", "").strip()
    if not raw:
        return ()
    return tuple(tok.strip().upper() for tok in raw.split(",") if tok.strip())


def is_blocklisted(symbol: str) -> bool:
    """Return True if symbol matches configured exact or prefix exclusions."""
    s = (symbol or "").strip().upper()
    if not s:
        return False
    if s in BLOCKLIST_EXACT or s in _env_blocklist_exact():
        return True
    prefixes = BLOCKLIST_PREFIXES + _env_blocklist_prefixes()
    return any(s.startswith(pfx) for pfx in prefixes)


def assert_not_blocklisted(symbol: str) -> None:
    if is_blocklisted(symbol):
        raise ValueError(f"Symbol {symbol!r} is excluded by the configured symbol blocklist.")


def validate_universe() -> None:
    """Verify no blocklisted symbols exist in UNIVERSE or ETF_2X_MAP."""
    for sym in UNIVERSE:
        assert_not_blocklisted(sym)
    for u, etf in ETF_2X_MAP.items():
        assert_not_blocklisted(u)
        assert_not_blocklisted(etf)
        if u not in UNIVERSE_META:
            raise ValueError(f"ETF_2X_MAP key {u} missing from UNIVERSE_META")
        if UNIVERSE_META[u].etf_2x != etf:
            raise ValueError(f"ETF_2X_MAP mismatch for {u}: {etf} vs {UNIVERSE_META[u].etf_2x}")


def get_etf_2x(symbol: str, as_of_date: str, min_calendar_days: int = 35) -> Optional[str]:
    """Return paired 2x ETF symbol iff it is live on as_of_date with trailing history."""
    s = symbol.strip().upper()
    assert_not_blocklisted(s)
    info = ETF_2X_INFO.get(s) or SYNTHETIC_ETF_2X_INFO.get(s)
    if not info:
        return None
    etf_sym, inception = info
    assert_not_blocklisted(etf_sym)
    d_asof = date.fromisoformat(as_of_date)
    d_inc = date.fromisoformat(inception)
    if (d_asof - d_inc).days < min_calendar_days:
        return None
    return etf_sym


def get_ticker_meta(symbol: str) -> TickerMeta:
    s = symbol.strip().upper()
    assert_not_blocklisted(s)
    if s not in UNIVERSE_META:
        raise KeyError(f"Unknown universe symbol: {s}")
    return UNIVERSE_META[s]


validate_universe()
