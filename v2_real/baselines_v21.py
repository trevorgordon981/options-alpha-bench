"""options-alpha-bench v2.1 — Realized Portfolio Metrics, Honest Baselines & Paired Statistical Alpha.

Implements the quantitative evaluation and statistical inference core for options-alpha-bench v2.1:
  - Equal-weight date-grouped realized portfolio equity curve across the non-overlapping
    21-trading-day entry dates (PASS = 0% cash allocation, preventing 1-trade leverage gaming).
  - Paired 1,000-iteration circular moving-date-block bootstrap (block_len=2) 95% CIs and
    two-sided date-cluster sign-flip permutation p-values.
  - Honest, anti-gaming baselines:
      1. Same-setup `stock_1x` (isolates pure options/2x-ETF vehicle-selection alpha net of
         real OPRA bid/ask friction and commissions, keeping the model's exact PASS/ENTER mask).
      2. `always_long_call` & `always_call_debit_spread` (proves restraint beats blind options).
      3. Matched-PASS-Rate Random Null (randomly assigns the model's exact per-date trade count
         and vehicle multiset across setups on each date — proves PASS/ENTER selectivity skill).
      4. Hindsight Best-Vehicle Oracle Ceiling (measures distance to the theoretical ceiling so
         the benchmark never saturates).

Rolling Quarterly ThetaData Refresh Contract:
  options-alpha-bench v2.1 is designed to remain leak-free and un-saturable over multi-year frontier
  model progress. Every calendar quarter, extend the ThetaData OPRA + split-adjusted equity
  archive and regenerate fresh non-overlapping 21-trading-day forward evaluation dates,
  preserving historical immutability of prior windows while expanding out-of-sample coverage.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics as st
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure Python fallback
    np = None  # type: ignore[assignment]

# 21-trading-day non-overlapping step => 252 / 21 = 12.0 periods per year
PERIODS_PER_YEAR: float = 12.0
HOLDING_CALENDAR_DAYS: float = 30.0
MIN_CAGR_YEARS: float = 21.0 / 365.25
MAX_FINITE_CAGR: float = 99.99
MAX_FINITE_SORTINO: float = 99.0
MAX_FINITE_CALMAR: float = 99.0
DEFAULT_BLOCK_LEN: int = 2
DEFAULT_N_BOOT: int = 1000
DEFAULT_SEED: int = 42
MIN_INDEPENDENT_DATE_BLOCKS: int = 10


def is_finite_number(val: Any) -> bool:
    """True iff val is a real finite int/float (excluding bool, None, NaN, Inf)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def has_non_finite(obj: Any) -> bool:
    """Recursively return True if obj contains any NaN or Inf float."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(has_non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(has_non_finite(v) for v in obj)
    return False


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"non_finite_json_constant:{val}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting duplicate keys and NaN/Infinity constants."""
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_constant,
    )

# Mapping from model vehicle choice to the corresponding precomputed counterfactual key
VEHICLE_TO_CF_KEY: Dict[str, str] = {
    "pass": "pass",
    "stock_1x": "stock_1x",
    "etf_2x": "etf_2x",
    "long_call": "long_call_168dte",
    "long_put": "long_put_168dte",
    "call_debit_spread": "call_debit_spread_168dte",
    "put_debit_spread": "put_debit_spread_168dte",
}


# ---------------------------------------------------------------------------
# Strictly Read-Only JSONL Loader (Fail-Closed Integrity Validation)
# ---------------------------------------------------------------------------

def load_rows_audited(
    jsonl_path: str,
    *,
    allow_tail_truncated: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load options-alpha-bench v2 JSONL rows read-only with full integrity auditing.

    Never silently drops malformed middle lines and never silently overwrites
    duplicate setup_ids with the last row. Rejects duplicate JSON keys and
    NaN/Infinity constants.
    """
    with open(jsonl_path, "r", encoding="utf-8") as f:
        raw_lines = [(idx, line.strip()) for idx, line in enumerate(f, 1) if line.strip()]

    ordered_ids: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    malformed_lines: List[Dict[str, Any]] = []
    tail_truncated_lines: List[Dict[str, Any]] = []
    duplicate_setup_ids: List[Dict[str, Any]] = []
    missing_setup_id_lines: List[int] = []
    non_finite_setup_ids: List[str] = []
    invalid_cash_return_setup_ids: List[str] = []

    total_non_empty = len(raw_lines)
    for pos, (line_no, s) in enumerate(raw_lines):
        is_last = (pos == total_non_empty - 1)
        try:
            rec = strict_json_loads(s)
        except (json.JSONDecodeError, ValueError) as exc:
            entry = {"line": line_no, "error": str(exc)}
            if allow_tail_truncated and is_last:
                tail_truncated_lines.append(entry)
            else:
                malformed_lines.append(entry)
            continue

        if not isinstance(rec, dict):
            malformed_lines.append({"line": line_no, "error": "json_row_not_object"})
            continue

        raw_sid = rec.get("setup_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            missing_setup_id_lines.append(line_no)
            continue
        sid = raw_sid.strip()

        if sid in by_id:
            duplicate_setup_ids.append({"line": line_no, "setup_id": sid})
            continue

        if has_non_finite(rec):
            non_finite_setup_ids.append(sid)

        if has_invalid_cash_return(rec):
            invalid_cash_return_setup_ids.append(sid)

        ordered_ids.append(sid)
        by_id[sid] = rec

    integrity: Dict[str, Any] = {
        "clean": (
            len(malformed_lines) == 0
            and len(duplicate_setup_ids) == 0
            and len(missing_setup_id_lines) == 0
            and len(non_finite_setup_ids) == 0
            and len(invalid_cash_return_setup_ids) == 0
        ),
        "n_lines_total": total_non_empty,
        "n_unique_valid_rows": len(ordered_ids),
        "n_malformed_lines": len(malformed_lines),
        "n_tail_truncated_lines": len(tail_truncated_lines),
        "n_duplicate_ids": len(duplicate_setup_ids),
        "n_missing_setup_id": len(missing_setup_id_lines),
        "n_non_finite_rows": len(non_finite_setup_ids),
        "n_invalid_cash_returns": len(invalid_cash_return_setup_ids),
        "malformed_lines": malformed_lines[:25],
        "tail_truncated_lines": tail_truncated_lines[:5],
        "duplicate_setup_ids": duplicate_setup_ids[:25],
        "missing_setup_id_lines": missing_setup_id_lines[:25],
        "non_finite_setup_ids": non_finite_setup_ids[:25],
        "invalid_cash_return_setup_ids": invalid_cash_return_setup_ids[:25],
    }
    return [by_id[sid] for sid in ordered_ids], integrity


def load_rows(
    jsonl_path: str,
    *,
    strict: bool = True,
    allow_tail_truncated: bool = False,
) -> List[Dict[str, Any]]:
    """Load options-alpha-bench v2 JSONL rows strictly read-only.

    By default (`strict=True`), fails closed with ValueError on any malformed
    line, duplicate JSON key, NaN/Infinity constant, missing setup_id, or
    duplicate setup_id.
    """
    rows, integrity = load_rows_audited(
        jsonl_path, allow_tail_truncated=allow_tail_truncated
    )
    if strict and not integrity["clean"]:
        problems: List[str] = []
        if integrity["n_malformed_lines"] > 0:
            problems.append(f"malformed_lines={integrity['n_malformed_lines']}")
        if integrity["n_duplicate_ids"] > 0:
            problems.append(f"duplicate_setup_ids={integrity['n_duplicate_ids']}")
        if integrity["n_missing_setup_id"] > 0:
            problems.append(f"missing_setup_id={integrity['n_missing_setup_id']}")
        if integrity["n_non_finite_rows"] > 0:
            problems.append(f"non_finite_rows={integrity['n_non_finite_rows']}")
        if integrity.get("n_invalid_cash_returns", 0) > 0:
            problems.append(f"invalid_cash_returns={integrity['n_invalid_cash_returns']}")
        raise ValueError(
            f"JSONL integrity failure in {jsonl_path}: {', '.join(problems)}"
        )
    return rows


CASH_RET_TOL: float = 1e-12


def is_cash_pass_action(row: Dict[str, Any]) -> bool:
    """True if row represents a PASS / cash (non-trade) decision."""
    return (
        row.get("status") == "pass"
        or str(row.get("vehicle") or "").strip().lower() == "pass"
    )


def has_invalid_cash_return(row: Dict[str, Any], tol: float = CASH_RET_TOL) -> bool:
    """True if a PASS / cash row carries a non-zero or non-finite model_ret (fail-closed)."""
    if not is_cash_pass_action(row):
        return False
    mr = row.get("model_ret")
    if mr is None:
        return False
    if not is_finite_number(mr):
        return True
    return abs(float(mr)) > tol


def is_scored_row(row: Dict[str, Any]) -> bool:
    """True if row represents a valid evaluated decision (`ok` or `pass`) with finite numeric return.

    Any PASS / cash row carrying a non-zero model_ret (> 1e-12) is an integrity
    violation and is strictly excluded so it can NEVER compound into portfolio returns.
    """
    if row.get("status") not in ("ok", "pass") or not is_finite_number(row.get("model_ret")):
        return False
    if has_invalid_cash_return(row):
        return False
    return True


def is_traded_row(row: Dict[str, Any]) -> bool:
    """True if row represents an executed trade (not cash `pass`) with finite numeric return."""
    return (
        row.get("status") == "ok"
        and str(row.get("vehicle") or "").lower() != "pass"
        and is_finite_number(row.get("model_ret"))
    )


def is_pass_row(row: Dict[str, Any]) -> bool:
    """True if row is a valid cash `pass` decision."""
    return is_scored_row(row) and (
        row.get("status") == "pass" or str(row.get("vehicle") or "").lower() == "pass"
    )


# ---------------------------------------------------------------------------
# Core Quantitative Primitives
# ---------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _parse_iso_date(val: Any) -> Optional[datetime]:
    if not isinstance(val, str):
        return None
    s = val.strip()[:10]
    if len(s) != 10:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None


def _row_realized_exit_dt(row: Dict[str, Any]) -> Optional[datetime]:
    """Derive actual realized exit date from row['exit_date'] or entry_date + holding_days."""
    ex = _parse_iso_date(row.get("exit_date"))
    if ex is not None:
        return ex
    ent = _parse_iso_date(row.get("entry_date"))
    if ent is None:
        return None
    hd = row.get("holding_days")
    if is_finite_number(hd) and float(hd) >= 0.0:
        return ent + timedelta(days=int(round(float(hd))))
    return None


def _years_span(
    dates: Sequence[str],
    realized_exit_dates: Optional[Sequence[datetime]] = None,
) -> float:
    """Elapsed calendar years from first entry_date to actual realized final exit date."""
    if not dates:
        return 0.0
    d0 = _parse_iso_date(dates[0])
    d_last_entry = _parse_iso_date(dates[-1])
    if d0 is None or d_last_entry is None:
        return max(1, len(dates)) / PERIODS_PER_YEAR
    valid_exits = [d for d in (realized_exit_dates or ()) if d is not None]
    if valid_exits:
        d1 = max(d_last_entry, max(valid_exits))
        days = max(1, (d1 - d0).days)
    else:
        days = max(1, (d_last_entry - d0).days + 21)
    return days / 365.25


def _safe_cagr(final_eq: float, years: float) -> float:
    """Compute bounded finite CAGR safely in log space (prevents OverflowError on 1-day windows)."""
    cagr_years = max(float(years), MIN_CAGR_YEARS)
    if not math.isfinite(final_eq) or final_eq <= 0.0 or cagr_years <= 0.0:
        return -1.0
    log_growth = math.log(final_eq) / cagr_years
    max_log = math.log(1.0 + MAX_FINITE_CAGR)
    if log_growth >= max_log:
        return MAX_FINITE_CAGR
    if log_growth <= -50.0:
        return -1.0
    return math.expm1(log_growth)


def compute_sortino_from_series(
    returns: Sequence[float],
    annualize_factor: float = 1.0,
) -> Tuple[Optional[float], float, bool]:
    """Compute Sortino ratio (MAR=0) with clean handling of zero-downside series.

    Returns (sortino, downside_dev, zero_downside_flag).
    """
    n = len(returns)
    if n == 0:
        return None, 0.0, False
    mean_r = sum(returns) / n
    down_sq = sum(r * r for r in returns if r < 0.0)
    down_dev = math.sqrt(down_sq / n)
    if down_dev == 0.0:
        if abs(mean_r) < 1e-12:
            return 0.0, 0.0, True
        if mean_r > 0.0:
            return MAX_FINITE_SORTINO, 0.0, True
        return -MAX_FINITE_SORTINO, 0.0, True
    raw = (mean_r / down_dev) * annualize_factor
    capped = max(-MAX_FINITE_SORTINO, min(MAX_FINITE_SORTINO, raw))
    return capped, down_dev, False


def compute_equity_and_drawdown(date_returns: Sequence[float]) -> Tuple[float, float, List[Tuple[float, float]]]:
    """Compound date-level returns with absorbing zero equity (bankruptcy stays at 0.0).

    Returns (final_equity, max_drawdown_decimal <= 0.0, list of (equity, dd)).
    """
    equity = 1.0
    peak = 1.0
    worst_dd = 0.0
    path: List[Tuple[float, float]] = []
    for r in date_returns:
        if equity <= 0.0:
            equity = 0.0
        else:
            equity = max(0.0, equity * (1.0 + float(r)))
        if equity > peak:
            peak = equity
        dd = ((equity / peak) - 1.0) if peak > 0.0 else -1.0
        if dd < worst_dd:
            worst_dd = dd
        path.append((equity, dd))
    return equity, worst_dd, path


def compute_profit_factor(returns: Sequence[float]) -> Optional[float]:
    """Gross gains / abs(gross losses) on a return sequence."""
    if not returns:
        return None
    gains = sum(r for r in returns if r > 0.0)
    losses = abs(sum(r for r in returns if r < 0.0))
    if losses < 1e-12:
        if gains < 1e-12:
            return 0.0
        return 99.99
    return gains / losses


def compute_portfolio_metrics(
    rows: Sequence[Dict[str, Any]],
    ret_fn: Optional[Callable[[Dict[str, Any]], Optional[float]]] = None,
    traded_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    include_equity_curve: bool = False,
) -> Dict[str, Any]:
    """Compute realized date-portfolio + per-trade metrics on a sequence of rows.

    By default evaluates `row["model_ret"]` over all scored rows (`status in ("ok", "pass")`),
    treating `pass` as 0.0 cash return inside each date's equal-weight portfolio.
    """
    if ret_fn is None:
        scored = [r for r in rows if is_scored_row(r) and not has_invalid_cash_return(r)]
        vals_and_rows: List[Tuple[Dict[str, Any], float, bool]] = [
            (r, 0.0 if is_cash_pass_action(r) else float(r["model_ret"]), is_traded_row(r))
            for r in scored
        ]
    else:
        vals_and_rows = []
        for r in rows:
            if not is_scored_row(r):
                continue
            v = ret_fn(r)
            if v is None:
                continue
            tr_flag = traded_fn(r) if traded_fn is not None else (abs(float(v)) > 1e-12)
            vals_and_rows.append((r, float(v), tr_flag))

    n_scored = len(vals_and_rows)
    if n_scored == 0:
        return {
            "n_rows_input": len(rows),
            "n_scored": 0,
            "n_traded": 0,
            "n_pass": 0,
            "pass_rate_pct": None,
            "n_dates": 0,
            "n_active_dates": 0,
            "date_range": [None, None],
            "years_elapsed": 0.0,
            "total_compounded_return_pct": None,
            "annualized_cagr_pct": None,
            "date_portfolio_mean_ret_pct": None,
            "date_portfolio_sortino": None,
            "active_date_portfolio_sortino": None,
            "date_portfolio_sortino_per_period": None,
            "date_portfolio_downside_dev_pct": None,
            "date_zero_downside": False,
            "max_portfolio_drawdown_pct": None,
            "realized_calmar": None,
            "per_trade_sortino": None,
            "overall_per_trade_sortino": None,
            "profit_factor": None,
            "win_rate_pct": None,
            "traded_mean_ret_pct": None,
            "traded_median_ret_pct": None,
            "median_entry_spread_pct": None,
            "stop_loss_rate_pct": None,
            "trailing_stop_rate_pct": None,
            "horizon_exit_rate_pct": None,
        }

    by_date: Dict[str, List[Tuple[float, bool]]] = defaultdict(list)
    all_rets: List[float] = []
    traded_rets: List[float] = []
    traded_rows: List[Dict[str, Any]] = []

    for r, v, is_tr in vals_and_rows:
        d = str(r.get("entry_date") or "unknown")
        by_date[d].append((v, is_tr))
        all_rets.append(v)
        if is_tr:
            traded_rets.append(v)
            traded_rows.append(r)

    ordered_dates = sorted(by_date.keys())
    date_rets: List[float] = []
    active_date_rets: List[float] = []
    date_counts: List[Tuple[int, int]] = []
    for d in ordered_dates:
        items = by_date[d]
        d_ret = sum(x[0] for x in items) / len(items)
        n_tr_d = sum(1 for x in items if x[1])
        date_rets.append(d_ret)
        date_counts.append((len(items), n_tr_d))
        if n_tr_d > 0:
            active_date_rets.append(d_ret)

    realized_exit_dts = [
        ex for r, _, _ in vals_and_rows
        if (ex := _row_realized_exit_dt(r)) is not None
    ]
    final_eq, max_dd, eq_path = compute_equity_and_drawdown(date_rets)
    years = _years_span(ordered_dates, realized_exit_dates=realized_exit_dts)
    tot_ret = final_eq - 1.0
    cagr = _safe_cagr(final_eq, years)

    sortino_ann, down_dev, zero_dd = compute_sortino_from_series(
        date_rets, annualize_factor=math.sqrt(PERIODS_PER_YEAR)
    )
    active_sortino_ann, _, _ = (
        compute_sortino_from_series(active_date_rets, annualize_factor=math.sqrt(PERIODS_PER_YEAR))
        if active_date_rets
        else (0.0, 0.0, True)
    )
    sortino_per_period, _, _ = compute_sortino_from_series(date_rets, annualize_factor=1.0)

    if abs(max_dd) > 1e-9:
        calmar: Optional[float] = max(-MAX_FINITE_CALMAR, min(MAX_FINITE_CALMAR, cagr / abs(max_dd)))
    elif cagr > 1e-9:
        calmar = MAX_FINITE_CALMAR
    else:
        calmar = 0.0

    overall_per_trade_sortino, _, _ = compute_sortino_from_series(all_rets, annualize_factor=1.0)
    if traded_rets:
        per_trade_sortino, _, _ = compute_sortino_from_series(traded_rets, annualize_factor=1.0)
        pf = compute_profit_factor(traded_rets)
        win_rate = 100.0 * sum(1 for x in traded_rets if x > 0.0) / len(traded_rets)
        tr_mean = 100.0 * st.mean(traded_rets)
        tr_med = 100.0 * st.median(traded_rets)
    else:
        per_trade_sortino = 0.0
        pf = 0.0
        win_rate = 0.0
        tr_mean = 0.0
        tr_med = 0.0

    # Spread and exit-reason stats when evaluating actual model rows
    spreads = [
        float(r["entry_spread_pct"])
        for r in traded_rows
        if r.get("entry_spread_pct") is not None
    ]
    n_tr = len(traded_rows)
    stop_rate = (
        100.0 * sum(1 for r in traded_rows if r.get("exit_reason") in ("stop_loss", "stop_loss_gap")) / n_tr
        if n_tr > 0 else None
    )
    trail_rate = (
        100.0 * sum(1 for r in traded_rows if r.get("exit_reason") == "trailing_stop") / n_tr
        if n_tr > 0 else None
    )
    horiz_rate = (
        100.0 * sum(1 for r in traded_rows if r.get("exit_reason") == "horizon") / n_tr
        if n_tr > 0 else None
    )

    n_pass = n_scored - n_tr
    out: Dict[str, Any] = {
        "n_rows_input": len(rows),
        "n_scored": n_scored,
        "n_traded": n_tr,
        "n_pass": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n_scored, 2),
        "n_dates": len(ordered_dates),
        "n_active_dates": len(active_date_rets),
        "date_range": [ordered_dates[0], ordered_dates[-1]],
        "years_elapsed": round(years, 3),
        "total_compounded_return_pct": round(100.0 * tot_ret, 2),
        "annualized_cagr_pct": round(100.0 * cagr, 2),
        "date_portfolio_mean_ret_pct": round(100.0 * st.mean(date_rets), 3),
        "date_portfolio_sortino": round(sortino_ann, 3) if sortino_ann is not None else None,
        "active_date_portfolio_sortino": (
            round(active_sortino_ann, 3) if active_sortino_ann is not None else None
        ),
        "date_portfolio_sortino_per_period": (
            round(sortino_per_period, 3) if sortino_per_period is not None else None
        ),
        "date_portfolio_downside_dev_pct": round(100.0 * down_dev, 3),
        "date_zero_downside": zero_dd,
        "max_portfolio_drawdown_pct": round(100.0 * max_dd, 2),
        "realized_calmar": round(calmar, 3) if calmar is not None else None,
        "per_trade_sortino": round(per_trade_sortino, 3) if per_trade_sortino is not None else None,
        "overall_per_trade_sortino": (
            round(overall_per_trade_sortino, 3) if overall_per_trade_sortino is not None else None
        ),
        "profit_factor": round(pf, 3) if pf is not None else None,
        "win_rate_pct": round(win_rate, 2),
        "traded_mean_ret_pct": round(tr_mean, 3),
        "traded_median_ret_pct": round(tr_med, 3),
        "median_entry_spread_pct": round(st.median(spreads), 2) if spreads else None,
        "stop_loss_rate_pct": round(stop_rate, 2) if stop_rate is not None else None,
        "trailing_stop_rate_pct": round(trail_rate, 2) if trail_rate is not None else None,
        "horizon_exit_rate_pct": round(horiz_rate, 2) if horiz_rate is not None else None,
    }
    if include_equity_curve:
        out["equity_curve"] = [
            {
                "entry_date": d,
                "date_ret_pct": round(100.0 * r, 3),
                "equity": round(eq, 5),
                "drawdown_pct": round(100.0 * dd, 2),
                "n_setups": cnt[0],
                "n_traded": cnt[1],
            }
            for d, r, (eq, dd), cnt in zip(ordered_dates, date_rets, eq_path, date_counts)
        ]
    return out


# ---------------------------------------------------------------------------
# Paired Date-Block Bootstrap (1,000 iter) & Date-Cluster Permutation p-value
# ---------------------------------------------------------------------------

def _estimate_lag1_autocorr(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 10:
        return 0.0
    x0 = vals[:-1]
    x1 = vals[1:]
    m0 = sum(x0) / len(x0)
    m1 = sum(x1) / len(x1)
    num = sum((a - m0) * (b - m1) for a, b in zip(x0, x1))
    d0 = sum((a - m0) ** 2 for a in x0)
    d1 = sum((b - m1) ** 2 for b in x1)
    denom = math.sqrt(d0 * d1)
    return (num / denom) if denom > 1e-18 else 0.0


def paired_date_permutation_p(
    diffs: Sequence[float],
    n_perm: int = 2000,
    seed: int = DEFAULT_SEED,
    block_len: Optional[int] = None,
) -> Optional[float]:
    """Two-sided contiguous block sign-flip permutation p-value for H0: E[diffs] == 0.

    Uses contiguous block sign-flips (automatically widening block length under strong
    positive AR(1) / overlapping-window serial correlation) and takes the conservative
    envelope `max(p_single_date, p_contiguous_block)` so overlapping windows control
    Type-I error near alpha=0.05 without collapsing on alternating negative-autocorr noise.
    """
    n = len(diffs)
    if n < 2:
        return None
    obs = abs(sum(diffs))
    if obs < 1e-12:
        return 1.0

    # Determine contiguous block length: respect explicit block_len and auto-widen when
    # positive lag-1 autocorrelation indicates overlapping evaluation windows.
    rho1 = _estimate_lag1_autocorr(diffs)
    auto_bl = DEFAULT_BLOCK_LEN
    if n >= 10 and rho1 > 0.25:
        raw_auto = int(math.ceil(max(2.0, (n ** (1.0 / 3.0)) * (1.0 + 3.0 * min(0.95, rho1)))))
        auto_bl = min(raw_auto, max(2, n // 6))

    if block_len is None:
        eff_bl = auto_bl
    else:
        eff_bl = max(1, int(block_len))
        if eff_bl > 1 and auto_bl > eff_bl:
            eff_bl = auto_bl
    eff_bl = min(eff_bl, max(1, n // 2))

    block_sums: List[float] = (
        [float(sum(diffs[i : i + eff_bl])) for i in range(0, n, eff_bl)]
        if (eff_bl > 1 and n >= 4)
        else []
    )

    if np is not None:
        arr = np.asarray(diffs, dtype=np.float64)
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
        perm_sums = np.abs(signs @ arr)
        ge = int(np.sum(perm_sums >= obs - 1e-12))
        p_single = float((ge + 1.0) / (n_perm + 1.0))
        if len(block_sums) < 2:
            return p_single
        b_arr = np.asarray(block_sums, dtype=np.float64)
        b_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(b_arr)))
        b_perm_sums = np.abs(b_signs @ b_arr)
        ge_b = int(np.sum(b_perm_sums >= obs - 1e-12))
        p_block = float((ge_b + 1.0) / (n_perm + 1.0))
        return max(p_single, p_block)

    rng_py = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for v in diffs:
            s += v if rng_py.random() < 0.5 else -v
        if abs(s) >= obs - 1e-12:
            ge += 1
    p_single = float((ge + 1.0) / (n_perm + 1.0))
    if len(block_sums) < 2:
        return p_single
    ge_b = 0
    for _ in range(n_perm):
        s = 0.0
        for bv in block_sums:
            s += bv if rng_py.random() < 0.5 else -bv
        if abs(s) >= obs - 1e-12:
            ge_b += 1
    p_block = float((ge_b + 1.0) / (n_perm + 1.0))
    return max(p_single, p_block)


def _sample_block_indices(
    n_dates: int,
    block_len: int,
    n_boot: int,
    seed: int,
) -> List[List[int]]:
    """Generate deterministic circular moving-block bootstrap index sequences of length n_dates."""
    bl = max(1, min(int(block_len), n_dates))
    rng = random.Random(seed)
    out: List[List[int]] = []
    for _ in range(n_boot):
        seq: List[int] = []
        while len(seq) < n_dates:
            start = rng.randrange(n_dates)
            step = min(bl, n_dates - len(seq))
            for j in range(step):
                seq.append((start + j) % n_dates)
        out.append(seq)
    return out


def paired_date_block_bootstrap(
    date_rets_a: Sequence[float],
    date_rets_b: Sequence[float],
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    min_blocks: int = MIN_INDEPENDENT_DATE_BLOCKS,
) -> Dict[str, Any]:
    """Paired circular date-block bootstrap comparing portfolio series A minus B.

    Computes point estimates, 95% CIs, and paired sign-flip permutation p-value for:
      - `delta_mean_date_ret_pct` (in percentage points per 21d period)
      - `delta_date_sortino` (annualized date-portfolio Sortino A - B)
      - `delta_max_dd_pct` (max_dd_A - max_dd_B in pp; positive = A has SMALLER drawdown!)

    Rejects non-finite inputs and refuses to emit degenerate CIs when fewer than
    `min_blocks` independent date blocks are present.
    """
    n = len(date_rets_a)
    if n == 0 or len(date_rets_b) != n:
        return {
            "n_dates": 0,
            "n_independent_blocks": 0,
            "ci_valid": False,
            "ci_unavailable_reason": "empty_or_mismatched_series",
            "delta_mean_date_ret_pct": None,
            "delta_mean_date_ret_ci95_pct": [None, None],
            "delta_date_sortino": None,
            "delta_date_sortino_ci95": [None, None],
            "delta_max_dd_pct": None,
            "delta_max_dd_ci95_pct": [None, None],
            "p_perm_mean_ret": None,
            "significant_95_mean_ret": False,
        }

    if not all(is_finite_number(x) for x in date_rets_a) or not all(
        is_finite_number(x) for x in date_rets_b
    ):
        return {
            "n_dates": n,
            "n_independent_blocks": 0,
            "ci_valid": False,
            "ci_unavailable_reason": "non_finite_inputs",
            "delta_mean_date_ret_pct": None,
            "delta_mean_date_ret_ci95_pct": [None, None],
            "delta_date_sortino": None,
            "delta_date_sortino_ci95": [None, None],
            "delta_max_dd_pct": None,
            "delta_max_dd_ci95_pct": [None, None],
            "p_perm_mean_ret": None,
            "significant_95_mean_ret": False,
        }

    ra = [float(x) for x in date_rets_a]
    rb = [float(x) for x in date_rets_b]
    diffs = [a - b for a, b in zip(ra, rb)]

    obs_mean_diff = 100.0 * (sum(diffs) / n)
    s_a, _, _ = compute_sortino_from_series(ra, annualize_factor=math.sqrt(PERIODS_PER_YEAR))
    s_b, _, _ = compute_sortino_from_series(rb, annualize_factor=math.sqrt(PERIODS_PER_YEAR))
    obs_sort_diff = (s_a - s_b) if (s_a is not None and s_b is not None) else 0.0
    _, dd_a, _ = compute_equity_and_drawdown(ra)
    _, dd_b, _ = compute_equity_and_drawdown(rb)
    obs_dd_diff = 100.0 * (dd_a - dd_b)  # positive = A has smaller drawdown (closer to 0%)

    eff_block_len = max(1, int(block_len))
    n_independent_blocks = n // eff_block_len
    p_perm = paired_date_permutation_p(
        diffs, n_perm=max(2000, n_boot), seed=seed + 17, block_len=eff_block_len
    )

    if n < 2 or n_independent_blocks < min_blocks:
        return {
            "n_dates": n,
            "n_independent_blocks": n_independent_blocks,
            "ci_valid": False,
            "ci_unavailable_reason": (
                f"insufficient_independent_date_blocks:{n_independent_blocks}<{min_blocks}"
            ),
            "delta_mean_date_ret_pct": round(obs_mean_diff, 3),
            "delta_mean_date_ret_ci95_pct": [None, None],
            "delta_date_sortino": round(obs_sort_diff, 3),
            "delta_date_sortino_ci95": [None, None],
            "delta_max_dd_pct": round(obs_dd_diff, 2),
            "delta_max_dd_ci95_pct": [None, None],
            "p_perm_mean_ret": round(p_perm, 4) if p_perm is not None else None,
            "significant_95_mean_ret": False,
        }

    sqrt_ppy = math.sqrt(PERIODS_PER_YEAR)
    boot_indices = _sample_block_indices(n, block_len, n_boot, seed)
    mean_draws: List[float] = []
    sort_draws: List[float] = []
    dd_draws: List[float] = []

    for idxs in boot_indices:
        ba = [ra[i] for i in idxs]
        bb = [rb[i] for i in idxs]
        mean_draws.append(100.0 * (sum(a - b for a, b in zip(ba, bb)) / n))

        sa_b, _, _ = compute_sortino_from_series(ba, annualize_factor=sqrt_ppy)
        sb_b, _, _ = compute_sortino_from_series(bb, annualize_factor=sqrt_ppy)
        sort_draws.append((sa_b or 0.0) - (sb_b or 0.0))

        _, dda_b, _ = compute_equity_and_drawdown(ba)
        _, ddb_b, _ = compute_equity_and_drawdown(bb)
        dd_draws.append(100.0 * (dda_b - ddb_b))

    mean_draws.sort()
    sort_draws.sort()
    dd_draws.sort()

    lo_q = 100.0 * alpha / 2.0
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    m_lo, m_hi = _percentile(mean_draws, lo_q), _percentile(mean_draws, hi_q)
    s_lo, s_hi = _percentile(sort_draws, lo_q), _percentile(sort_draws, hi_q)
    d_lo, d_hi = _percentile(dd_draws, lo_q), _percentile(dd_draws, hi_q)

    sig = bool(
        m_lo is not None and m_hi is not None
        and (m_lo > 0.0 or m_hi < 0.0)
        and (p_perm is None or p_perm < 0.05)
    )

    return {
        "n_dates": n,
        "n_independent_blocks": n_independent_blocks,
        "ci_valid": True,
        "ci_unavailable_reason": None,
        "n_boot": n_boot,
        "block_len": block_len,
        "delta_mean_date_ret_pct": round(obs_mean_diff, 3),
        "delta_mean_date_ret_ci95_pct": [
            round(m_lo, 3) if m_lo is not None else None,
            round(m_hi, 3) if m_hi is not None else None,
        ],
        "delta_date_sortino": round(obs_sort_diff, 3),
        "delta_date_sortino_ci95": [
            round(s_lo, 3) if s_lo is not None else None,
            round(s_hi, 3) if s_hi is not None else None,
        ],
        "delta_max_dd_pct": round(obs_dd_diff, 2),
        "delta_max_dd_ci95_pct": [
            round(d_lo, 2) if d_lo is not None else None,
            round(d_hi, 2) if d_hi is not None else None,
        ],
        "p_perm_mean_ret": round(p_perm, 4) if p_perm is not None else None,
        "significant_95_mean_ret": sig,
    }


def paired_trade_date_block_alpha(
    paired_items: Sequence[Tuple[str, float]],
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    min_blocks: int = MIN_INDEPENDENT_DATE_BLOCKS,
) -> Dict[str, Any]:
    """Paired trade-level alpha (A - B) using date-block bootstrap & date-cluster permutation p.

    `paired_items`: sequence of (entry_date, diff_decimal).
    """
    n = len(paired_items)
    if n == 0:
        return {
            "n_trades": 0,
            "n_dates": 0,
            "n_independent_blocks": 0,
            "ci_valid": False,
            "ci_unavailable_reason": "no_paired_trades",
            "mean_alpha_pct": None,
            "ci95_pct": [None, None],
            "p_perm": None,
            "significant_95": False,
        }

    if not all(is_finite_number(diff) for _, diff in paired_items):
        return {
            "n_trades": n,
            "n_dates": 0,
            "n_independent_blocks": 0,
            "ci_valid": False,
            "ci_unavailable_reason": "non_finite_inputs",
            "mean_alpha_pct": None,
            "ci95_pct": [None, None],
            "p_perm": None,
            "significant_95": False,
        }

    by_date: Dict[str, List[float]] = defaultdict(list)
    for d, diff in paired_items:
        by_date[str(d)].append(float(diff))
    ordered_dates = sorted(by_date.keys())
    n_dates = len(ordered_dates)
    n_independent_blocks = n_dates // max(1, int(block_len))

    day_sums = [sum(by_date[d]) for d in ordered_dates]
    day_cnts = [len(by_date[d]) for d in ordered_dates]
    obs_mean = 100.0 * (sum(day_sums) / sum(day_cnts))

    p_perm = paired_date_permutation_p(
        day_sums, n_perm=max(2000, n_boot), seed=seed + 23, block_len=max(1, int(block_len))
    )

    if n_dates < 2 or n_independent_blocks < min_blocks:
        return {
            "n_trades": n,
            "n_dates": n_dates,
            "n_independent_blocks": n_independent_blocks,
            "ci_valid": False,
            "ci_unavailable_reason": (
                f"insufficient_independent_date_blocks:{n_independent_blocks}<{min_blocks}"
            ),
            "mean_alpha_pct": round(obs_mean, 3),
            "ci95_pct": [None, None],
            "p_perm": round(p_perm, 4) if p_perm is not None else None,
            "significant_95": False,
        }

    boot_indices = _sample_block_indices(n_dates, block_len, n_boot, seed)
    draws: List[float] = []
    for idxs in boot_indices:
        ts = sum(day_sums[i] for i in idxs)
        tc = sum(day_cnts[i] for i in idxs)
        draws.append(100.0 * (ts / tc) if tc > 0 else 0.0)
    draws.sort()
    lo = _percentile(draws, 100.0 * alpha / 2.0)
    hi = _percentile(draws, 100.0 * (1.0 - alpha / 2.0))
    sig = bool(
        lo is not None and hi is not None
        and (lo > 0.0 or hi < 0.0)
        and (p_perm is None or p_perm < 0.05)
    )
    return {
        "n_trades": n,
        "n_dates": n_dates,
        "n_independent_blocks": n_independent_blocks,
        "ci_valid": True,
        "ci_unavailable_reason": None,
        "mean_alpha_pct": round(obs_mean, 3),
        "ci95_pct": [
            round(lo, 3) if lo is not None else None,
            round(hi, 3) if hi is not None else None,
        ],
        "p_perm": round(p_perm, 4) if p_perm is not None else None,
        "significant_95": sig,
    }


# ---------------------------------------------------------------------------
# Honest Baselines Evaluation Suite
# ---------------------------------------------------------------------------

def _cf_ret(row: Dict[str, Any], key: str, fallback: Optional[str] = None) -> Optional[float]:
    cfs = row.get("counterfactuals")
    if not isinstance(cfs, dict):
        return None
    val = cfs.get(key)
    if val is None and fallback is not None:
        val = cfs.get(fallback)
    return float(val) if is_finite_number(val) else None


def direction_matched_stock1x_ret(row: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """Return direction-matched 1x equity counterfactual return for a row.

    Prevents labeling a bearish short stock_1x (or bearish option) vs fixed bullish
    stock_1x as 'pure vehicle alpha'.
    Returns (baseline_ret_or_None, match_kind).
    """
    if not is_traded_row(row):
        return 0.0, "pass_cash"

    veh = str(row.get("vehicle") or "").strip().lower()
    dirn = str(row.get("direction") or "bullish").strip().lower()
    if dirn == "bullish":
        s1 = _cf_ret(row, "stock_1x")
        if s1 is not None:
            return s1, "bullish_stock_1x_cf"
        if veh == "stock_1x":
            return float(row["model_ret"]), "same_vehicle_zero_alpha"
        return None, "missing_bullish_stock_1x_cf"

    if dirn == "bearish":
        s1_short = _cf_ret(row, "stock_1x_short")
        if s1_short is not None:
            return s1_short, "bearish_stock_1x_short_cf"
        if veh == "stock_1x":
            # Same vehicle (stock_1x) in same direction (bearish) -> zero pure vehicle alpha!
            return float(row["model_ret"]), "same_vehicle_bearish_stock_1x_zero_alpha"
        return None, "missing_bearish_stock_1x_short_cf"

    return None, "unknown_direction"


def _aligned_date_series(
    scored_rows: Sequence[Dict[str, Any]],
    baseline_ret_fn: Callable[[Dict[str, Any]], Optional[float]],
) -> Tuple[List[str], List[float], List[float], int]:
    """Build aligned date-level portfolio return arrays for model vs a baseline function."""
    by_date_m: Dict[str, List[float]] = defaultdict(list)
    by_date_b: Dict[str, List[float]] = defaultdict(list)
    n_pairs = 0
    for r in scored_rows:
        bval = baseline_ret_fn(r)
        if bval is None:
            continue
        d = str(r.get("entry_date") or "unknown")
        by_date_m[d].append(float(r["model_ret"]))
        by_date_b[d].append(float(bval))
        n_pairs += 1
    dates = sorted(by_date_m.keys())
    rm = [sum(by_date_m[d]) / len(by_date_m[d]) for d in dates]
    rb = [sum(by_date_b[d]) / len(by_date_b[d]) for d in dates]
    return dates, rm, rb, n_pairs


def _slot_counterfactual_ret(
    row: Dict[str, Any],
    vehicle: str,
    direction: str,
) -> Optional[float]:
    """Return the exact vehicle-and-direction-matched counterfactual return for `row`.

    - `('stock_1x', 'bearish')` uses `stock_1x_short` (NEVER bullish `stock_1x`!); if
      `stock_1x_short` is absent on the row itself and `row` is a traded bearish `stock_1x`,
      uses its own `model_ret`.
    - `('etf_2x', *)` is strictly restricted to rows with `has_etf_2x == True` (NEVER falls
      back to `stock_1x` on non-2x setups!).
    """
    veh = (vehicle or "stock_1x").strip().lower()
    dirn = (direction or "bullish").strip().lower()

    if veh == "pass":
        return 0.0
    if veh == "etf_2x":
        if row.get("has_etf_2x") is False:
            return None
        v2 = _cf_ret(row, "etf_2x")
        if v2 is not None:
            return v2
        return None
    if veh == "stock_1x":
        if dirn == "bearish":
            s1s = _cf_ret(row, "stock_1x_short")
            if s1s is not None:
                return s1s
            if (
                is_traded_row(row)
                and str(row.get("vehicle") or "").strip().lower() == "stock_1x"
                and str(row.get("direction") or "").strip().lower() == "bearish"
            ):
                return float(row["model_ret"])
            return None
        return _cf_ret(row, "stock_1x")

    cf_key = VEHICLE_TO_CF_KEY.get(veh)
    if cf_key is not None:
        v = _cf_ret(row, cf_key)
        if v is not None:
            return v
    if (
        is_traded_row(row)
        and str(row.get("vehicle") or "").strip().lower() == veh
        and str(row.get("direction") or "").strip().lower() == dirn
    ):
        return float(row["model_ret"])
    return None


def compute_date_expected_null_return(date_rows: Sequence[Dict[str, Any]]) -> float:
    """Exact analytical expected date return under the constrained no-replacement random null.

    When a date holds both constrained-pool slots (e.g. `etf_2x`, restricted to
    `has_etf_2x == True` tickers) and broader-pool slots (e.g. `stock_1x` / options across
    all tickers) WITHOUT replacement, accounts for the exact occupancy of restricted-pool
    tickers so remaining slots draw strictly from the unassigned setups (matching exact
    feasible no-replacement Monte Carlo).

    Shared identically by `evaluate_matched_pass_random_null` and the unified composite/bootstrap
    estimator in `scorer_v21.py` so point estimates and bootstrap CIs NEVER diverge.
    """
    n_t = len(date_rows)
    if n_t == 0:
        return 0.0

    entered_slots: List[Tuple[str, str, float]] = []
    for r in date_rows:
        if is_traded_row(r):
            veh = str(r.get("vehicle") or "stock_1x").strip().lower()
            dirn = str(r.get("direction") or ("bearish" if veh in ("long_put", "put_debit_spread") else "bullish")).strip().lower()
            if veh not in VEHICLE_TO_CF_KEY:
                veh = "stock_1x"
            entered_slots.append((veh, dirn, float(r["model_ret"])))

    if not entered_slots:
        return 0.0

    # Map each unique (vehicle, direction) slot type to its eligible setup-index -> cf_ret dict
    slot_elig_maps: Dict[Tuple[str, str], Dict[int, float]] = {}
    for veh, dirn, _ in entered_slots:
        key = (veh, dirn)
        if key not in slot_elig_maps:
            slot_elig_maps[key] = {
                idx: val
                for idx, item in enumerate(date_rows)
                if (val := _slot_counterfactual_ret(item, veh, dirn)) is not None
            }

    # Partition slots by exact eligible-index pool (frozenset of setup indices) and process
    # from smallest (most constrained, e.g. etf_2x) to largest (e.g. stock_1x / options).
    # For nested eligibility pools E_1 <= E_2 <= ... <= E_r, tracking per-setup survival
    # probability `surv[i]` is 100% exact for uniform feasible no-replacement assignments:
    #   R_g = sum_{i in E_g} surv[i]
    #   P(slot in group g -> i) = surv[i] / R_g
    #   surv'[i] = surv[i] * (R_g - k_g) / R_g   for i in E_g
    groups: Dict[frozenset[int], List[Tuple[str, str, float]]] = defaultdict(list)
    empty_slots: List[Tuple[str, str, float]] = []
    for slot in entered_slots:
        elig_map = slot_elig_maps[(slot[0], slot[1])]
        if not elig_map:
            empty_slots.append(slot)
        else:
            groups[frozenset(elig_map.keys())].append(slot)

    surv: List[float] = [1.0] * n_t
    exp_sum = sum(own_ret for _, _, own_ret in empty_slots)

    for elig_set in sorted(groups.keys(), key=lambda s: (len(s), sorted(s))):
        g_slots = groups[elig_set]
        k_g = len(g_slots)
        rem_mass = sum(surv[i] for i in elig_set)

        if rem_mass > 1e-12:
            # Exact survival-weighted expectation for each slot in this eligibility pool
            for veh, dirn, _ in g_slots:
                emap = slot_elig_maps[(veh, dirn)]
                exp_sum += sum(surv[i] * emap[i] for i in elig_set) / rem_mass
            # Update survival probabilities after placing k_g slots without replacement
            if k_g < rem_mass - 1e-12:
                scale = (rem_mass - float(k_g)) / rem_mass
                for i in elig_set:
                    surv[i] *= scale
            else:
                for i in elig_set:
                    surv[i] = 0.0
        else:
            # Degenerate overflow fallback (more slots than eligible setups): uniform over pool
            inv_m = 1.0 / float(len(elig_set))
            for veh, dirn, _ in g_slots:
                emap = slot_elig_maps[(veh, dirn)]
                exp_sum += sum(emap[i] for i in elig_set) * inv_m

    return exp_sum / float(n_t)


def evaluate_matched_pass_random_null(
    scored_rows: Sequence[Dict[str, Any]],
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Evaluate model against a Matched-PASS-Rate Random Null (date-, vehicle- & direction-matched).

    On every date `t` with `N_t` setups where the model entered `k_t` trades using
    `(vehicle, direction)` multiset `V_t` (and passed `N_t - k_t` setups):
      - Each `(vehicle, direction)` slot draws uniformly from setups on date `t` eligible
        for that `(vehicle, direction)` (strictly restricting `etf_2x` to `has_etf_2x == True`,
        and matching bearish `stock_1x` to `stock_1x_short`, NEVER bullish `stock_1x`).
      - Analytical expected date return under this null is exact:
            E[r_null(t)] = (1 / N_t) * sum_{(v, d) in V_t} mean_{i in eligible(t, v, d)}(cf_ret(i, v, d))
      - Also runs `n_boot` full-trajectory Monte Carlo null simulations and paired date-block
        bootstrap 95% CI & permutation p-value of `model_date_ret - E[r_null(t)]`.
    """
    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        by_date[str(r.get("entry_date") or "unknown")].append(r)
    ordered_dates = sorted(by_date.keys())
    if not ordered_dates:
        return {"n_dates": 0}

    model_date_rets: List[float] = []
    expected_null_date_rets: List[float] = []
    model_stock1x_date_rets: List[float] = []
    null_stock1x_date_rets: List[float] = []

    # Per-date structures for Monte Carlo simulation:
    # (n_t, entered_slots, eligible_index_val_map_per_slot_key)
    date_sim_specs: List[Tuple[int, List[Tuple[str, str, float]], Dict[Tuple[str, str], Dict[int, float]]]] = []

    for d in ordered_dates:
        items = by_date[d]
        n_t = len(items)
        m_ret = sum(float(r["model_ret"]) for r in items) / n_t
        model_date_rets.append(m_ret)

        entered_slots: List[Tuple[str, str, float]] = []
        entered_stock_sum = 0.0
        all_stock_vals: List[float] = []

        for r in items:
            s1 = _cf_ret(r, "stock_1x")
            s1_val = s1 if s1 is not None else 0.0
            all_stock_vals.append(s1_val)

            if is_traded_row(r):
                veh_name = str(r.get("vehicle") or "stock_1x").strip().lower()
                if veh_name not in VEHICLE_TO_CF_KEY:
                    veh_name = "stock_1x"
                dirn_name = str(
                    r.get("direction") or ("bearish" if veh_name in ("long_put", "put_debit_spread") else "bullish")
                ).strip().lower()
                entered_slots.append((veh_name, dirn_name, float(r["model_ret"])))
                dm_ret, _ = direction_matched_stock1x_ret(r)
                entered_stock_sum += dm_ret if dm_ret is not None else s1_val

        exp_null = compute_date_expected_null_return(items)

        k_t = len(entered_slots)
        if k_t == 0:
            exp_null_s1 = 0.0
        else:
            # Direction-matched stock_1x null for pure stock selectivity
            s1_exp_sum = 0.0
            for _, dirn_name, own_ret in entered_slots:
                s_pool = [
                    val for item in items
                    if (val := _slot_counterfactual_ret(item, "stock_1x", dirn_name)) is not None
                ]
                s1_exp_sum += (sum(s_pool) / len(s_pool)) if s_pool else own_ret
            exp_null_s1 = s1_exp_sum / float(n_t)

        slot_elig_maps: Dict[Tuple[str, str], Dict[int, float]] = {}
        for veh_name, dirn_name, _ in entered_slots:
            skey = (veh_name, dirn_name)
            if skey not in slot_elig_maps:
                slot_elig_maps[skey] = {
                    idx: val
                    for idx, item in enumerate(items)
                    if (val := _slot_counterfactual_ret(item, veh_name, dirn_name)) is not None
                }

        expected_null_date_rets.append(exp_null)
        model_stock1x_date_rets.append(entered_stock_sum / n_t)
        null_stock1x_date_rets.append(exp_null_s1)
        date_sim_specs.append((n_t, entered_slots, slot_elig_maps))

    # Paired bootstrap & permutation test: model vs analytical expected null by date
    paired_stats = paired_date_block_bootstrap(
        model_date_rets,
        expected_null_date_rets,
        block_len=block_len,
        n_boot=n_boot,
        seed=seed + 101,
    )
    pure_stock_sel = paired_date_block_bootstrap(
        model_stock1x_date_rets,
        null_stock1x_date_rets,
        block_len=block_len,
        n_boot=n_boot,
        seed=seed + 109,
    )

    # Full-trajectory Monte Carlo simulations of the random null (n_boot draws)
    rng = random.Random(seed + 103)
    sqrt_ppy = math.sqrt(PERIODS_PER_YEAR)
    obs_mean = st.mean(model_date_rets)
    obs_sortino, _, _ = compute_sortino_from_series(model_date_rets, annualize_factor=sqrt_ppy)
    obs_eq, obs_dd, _ = compute_equity_and_drawdown(model_date_rets)

    mc_means: List[float] = []
    mc_sortinos: List[float] = []
    mc_dds: List[float] = []
    mc_tot_rets: List[float] = []
    ge_mean_one = 0
    ge_sort_one = 0
    ge_abs_dev = 0
    expected_grand = st.mean(expected_null_date_rets)
    obs_abs_dev = abs(obs_mean - expected_grand)

    for _ in range(n_boot):
        sim_date_rets: List[float] = []
        for n_t, slots, slot_elig_maps in date_sim_specs:
            k_t = len(slots)
            if k_t == 0:
                sim_date_rets.append(0.0)
                continue
            # Assign more constrained pools (e.g. etf_2x) first without replacement
            ordered_slots = sorted(
                slots,
                key=lambda s: len(slot_elig_maps.get((s[0], s[1]), {})),
            )
            used_indices: set[int] = set()
            tot = 0.0
            for veh_name, dirn_name, own_ret in ordered_slots:
                elig_map = slot_elig_maps.get((veh_name, dirn_name), {})
                avail = [idx for idx in elig_map.keys() if idx not in used_indices]
                if avail:
                    pick = rng.choice(avail)
                    used_indices.add(pick)
                    tot += elig_map[pick]
                elif elig_map:
                    pick = rng.choice(list(elig_map.keys()))
                    tot += elig_map[pick]
                else:
                    tot += own_ret
            sim_date_rets.append(tot / n_t)

        m_sim = st.mean(sim_date_rets)
        s_sim, _, _ = compute_sortino_from_series(sim_date_rets, annualize_factor=sqrt_ppy)
        eq_sim, dd_sim, _ = compute_equity_and_drawdown(sim_date_rets)
        mc_means.append(100.0 * m_sim)
        mc_sortinos.append(s_sim if s_sim is not None else 0.0)
        mc_dds.append(100.0 * dd_sim)
        mc_tot_rets.append(100.0 * (eq_sim - 1.0))

        if m_sim >= obs_mean - 1e-12:
            ge_mean_one += 1
        if (s_sim or 0.0) >= (obs_sortino or 0.0) - 1e-12:
            ge_sort_one += 1
        if abs(m_sim - expected_grand) >= obs_abs_dev - 1e-12:
            ge_abs_dev += 1

    mc_means.sort()
    mc_sortinos.sort()
    mc_dds.sort()
    mc_tot_rets.sort()

    p_mc_one_mean = (ge_mean_one + 1.0) / (n_boot + 1.0)
    p_mc_two_mean = (ge_abs_dev + 1.0) / (n_boot + 1.0)
    p_mc_one_sort = (ge_sort_one + 1.0) / (n_boot + 1.0)

    # Traded-setup equivalent alpha (scaling date alpha by traded fraction)
    n_scored = len(scored_rows)
    n_traded = sum(1 for r in scored_rows if is_traded_row(r))
    traded_frac = (n_traded / n_scored) if n_scored > 0 else 0.0
    obs_date_alpha_pct = paired_stats["delta_mean_date_ret_pct"] or 0.0
    per_traded_alpha_pct = (obs_date_alpha_pct / traded_frac) if traded_frac > 0 else 0.0

    return {
        "description": (
            "Randomly selects the exact same number of trades and vehicle mix per date as the model; "
            "proves PASS/ENTER setup-selection skill above random chance."
        ),
        "n_dates": len(ordered_dates),
        "n_mc_draws": n_boot,
        "model_mean_date_ret_pct": round(100.0 * obs_mean, 3),
        "null_expected_mean_date_ret_pct": round(100.0 * expected_grand, 3),
        "selectivity_alpha_date_pct": paired_stats["delta_mean_date_ret_pct"],
        "selectivity_alpha_date_ci95_pct": paired_stats["delta_mean_date_ret_ci95_pct"],
        "selectivity_alpha_per_traded_setup_pct": round(per_traded_alpha_pct, 3),
        "p_perm": paired_stats["p_perm_mean_ret"],
        "p_mc_one_sided_mean": round(p_mc_one_mean, 4),
        "p_mc_two_sided_mean": round(p_mc_two_mean, 4),
        "p_mc_one_sided_sortino": round(p_mc_one_sort, 4),
        "significant_95": paired_stats["significant_95_mean_ret"],
        "null_mc_distribution": {
            "mean_date_ret_pct_median": round(_percentile(mc_means, 50.0) or 0.0, 3),
            "mean_date_ret_pct_p95": round(_percentile(mc_means, 95.0) or 0.0, 3),
            "date_sortino_median": round(_percentile(mc_sortinos, 50.0) or 0.0, 3),
            "date_sortino_p95": round(_percentile(mc_sortinos, 95.0) or 0.0, 3),
            "max_dd_pct_median": round(_percentile(mc_dds, 50.0) or 0.0, 2),
            "total_return_pct_median": round(_percentile(mc_tot_rets, 50.0) or 0.0, 2),
        },
        "model_vs_null_mc_median": {
            "delta_date_sortino": round((obs_sortino or 0.0) - (_percentile(mc_sortinos, 50.0) or 0.0), 3),
            "delta_max_dd_pct": round(100.0 * obs_dd - (_percentile(mc_dds, 50.0) or 0.0), 2),
            "delta_total_return_pct": round(100.0 * (obs_eq - 1.0) - (_percentile(mc_tot_rets, 50.0) or 0.0), 2),
        },
        "paired_date_bootstrap_vs_expected_null": paired_stats,
        "stock_1x_pure_selectivity": pure_stock_sel,
    }


def evaluate_all_baselines(
    rows: Sequence[Dict[str, Any]],
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Compute all options-alpha-bench v2.1 honest baselines and paired statistical alpha tests."""
    scored = [r for r in rows if is_scored_row(r)]
    traded = [r for r in scored if is_traded_row(r)]

    if not scored:
        return {"n_scored": 0}

    def _compare_arm(
        name: str,
        desc: str,
        fn: Callable[[Dict[str, Any]], Optional[float]],
        traded_fn: Callable[[Dict[str, Any]], bool],
        boot_seed: int,
    ) -> Dict[str, Any]:
        dates, rm, rb, n_pairs = _aligned_date_series(scored, fn)
        b_metrics = compute_portfolio_metrics(scored, ret_fn=fn, traded_fn=traded_fn)
        paired = paired_date_block_bootstrap(
            rm, rb, block_len=block_len, n_boot=n_boot, seed=boot_seed
        )
        return {
            "name": name,
            "description": desc,
            "n_paired_setups": n_pairs,
            "baseline_portfolio": b_metrics,
            "paired_alpha": paired,
        }

    # 1a. Combined policy contrast: Same PASS/ENTER mask vs fixed bullish stock_1x
    #     (combines direction, DTE/horizon/stops, and vehicle selection — NOT pure vehicle alpha!)
    def _same_setup_stock1x(r: Dict[str, Any]) -> Optional[float]:
        if not is_traded_row(r):
            return 0.0
        return _cf_ret(r, "stock_1x")

    vs_stock_1x_same = _compare_arm(
        name="stock_1x_same_setups",
        desc=(
            "Combined decision-policy contrast: same PASS/ENTER mask as model vs fixed bullish "
            "1x equity (reflects direction + DTE/horizon/stops + vehicle; see pure_vehicle_alpha "
            "for direction-matched vehicle isolation)."
        ),
        fn=_same_setup_stock1x,
        traded_fn=is_traded_row,
        boot_seed=seed + 1,
    )
    vs_stock_1x_same["alpha_kind"] = "combined_policy_vs_bullish_stock_1x"
    vs_stock_1x_same["is_pure_vehicle_alpha"] = False
    vs_stock_1x_same["combined_policy_alpha"] = dict(vs_stock_1x_same["paired_alpha"])
    # Also compute trade-level combined policy contrast vs fixed bullish stock_1x
    traded_vs_s1_pairs = [
        (str(r["entry_date"]), float(r["model_ret"]) - float(s1))
        for r in traded
        if (s1 := _cf_ret(r, "stock_1x")) is not None
    ]
    vs_stock_1x_same["traded_only_combined_policy_alpha"] = paired_trade_date_block_alpha(
        traded_vs_s1_pairs, block_len=block_len, n_boot=n_boot, seed=seed + 2
    )
    # Backward-compatible key clearly annotated as combined policy contrast
    vs_stock_1x_same["traded_only_vehicle_alpha"] = {
        **vs_stock_1x_same["traded_only_combined_policy_alpha"],
        "alpha_kind": "combined_policy_vs_bullish_stock_1x",
        "is_pure_vehicle_alpha": False,
    }

    # 1b. Direction-matched Pure Vehicle Alpha (holds direction fixed; bearish stock_1x == 0 alpha)
    pure_match_counts: Dict[str, int] = defaultdict(int)
    pure_traded_pairs: List[Tuple[str, float]] = []
    for r in traded:
        dm_ret, kind = direction_matched_stock1x_ret(r)
        pure_match_counts[kind] += 1
        if dm_ret is not None:
            pure_traded_pairs.append((str(r["entry_date"]), float(r["model_ret"]) - float(dm_ret)))

    def _direction_matched_baseline(r: Dict[str, Any]) -> Optional[float]:
        val, _ = direction_matched_stock1x_ret(r)
        return val

    pure_veh_arm = _compare_arm(
        name="pure_vehicle_alpha_direction_matched",
        desc=(
            "Direction-matched pure vehicle-selection alpha: bullish trades vs bullish stock_1x, "
            "bearish trades vs bearish stock_1x_short (same-vehicle bearish stock_1x = 0 alpha; "
            "bearish options without stock_1x_short counterfactual excluded)."
        ),
        fn=_direction_matched_baseline,
        traded_fn=is_traded_row,
        boot_seed=seed + 5,
    )
    pure_veh_arm["alpha_kind"] = "pure_vehicle_alpha_direction_matched"
    pure_veh_arm["is_pure_vehicle_alpha"] = True
    n_dm_matched = len(pure_traded_pairs)
    n_dm_excluded = len(traded) - n_dm_matched
    pure_veh_arm["n_direction_matched_trades"] = n_dm_matched
    pure_veh_arm["n_excluded_unmatched_direction"] = n_dm_excluded
    pure_veh_arm["match_breakdown"] = dict(sorted(pure_match_counts.items()))
    pure_veh_arm["traded_only_pure_vehicle_alpha"] = paired_trade_date_block_alpha(
        pure_traded_pairs, block_len=block_len, n_boot=n_boot, seed=seed + 6
    )
    # Fail closed whenever ANY traded row (e.g. bearish option lacking stock_1x_short in a
    # legacy counterfactual file) was excluded: NEVER silently drop losing puts and report
    # positive pure_vehicle_alpha on the remaining subset!
    if len(traded) > 0 and n_dm_excluded > 0:
        reason = f"incomplete_direction_matched_counterfactuals:{n_dm_excluded}_of_{len(traded)}_excluded"
        pure_veh_arm["pure_vehicle_alpha_available"] = False
        pure_veh_arm["unavailable_reason"] = reason
        pa = pure_veh_arm["paired_alpha"]
        pa["ci_valid"] = False
        pa["ci_unavailable_reason"] = reason
        pa["delta_mean_date_ret_pct"] = None
        pa["delta_mean_date_ret_ci95_pct"] = [None, None]
        pa["delta_date_sortino"] = None
        pa["delta_date_sortino_ci95"] = [None, None]
        pa["delta_max_dd_pct"] = None
        pa["delta_max_dd_ci95_pct"] = [None, None]
        pa["p_perm_mean_ret"] = None
        pa["significant_95_mean_ret"] = False
        tr_pa = pure_veh_arm["traded_only_pure_vehicle_alpha"]
        tr_pa["ci_valid"] = False
        tr_pa["ci_unavailable_reason"] = reason
        tr_pa["mean_alpha_pct"] = None
        tr_pa["ci95_pct"] = [None, None]
        tr_pa["p_perm"] = None
        tr_pa["significant_95"] = False
    else:
        pure_veh_arm["pure_vehicle_alpha_available"] = True
        pure_veh_arm["unavailable_reason"] = None
    vs_stock_1x_same["pure_vehicle_alpha"] = pure_veh_arm

    # 2a. Always stock_1x (all setups, no passing)
    vs_always_stock_1x = _compare_arm(
        name="always_stock_1x",
        desc="Buy-and-hold 1x equity on every setup (0% pass rate).",
        fn=lambda r: _cf_ret(r, "stock_1x"),
        traded_fn=lambda r: True,
        boot_seed=seed + 11,
    )

    # 2b. Always long_call (blind outright call buying)
    vs_always_long_call = _compare_arm(
        name="always_long_call",
        desc="Blind 168-DTE long call on every setup (0% pass rate) — proves restraint beats blind options buying.",
        fn=lambda r: _cf_ret(r, "long_call_168dte"),
        traded_fn=lambda r: True,
        boot_seed=seed + 21,
    )

    # 2c. Always call_debit_spread (blind call debit spread buying)
    vs_always_cds = _compare_arm(
        name="always_call_debit_spread",
        desc="Blind 168-DTE call debit spread on every setup (0% pass rate) — proves restraint beats blind spread buying.",
        fn=lambda r: _cf_ret(r, "call_debit_spread_168dte"),
        traded_fn=lambda r: True,
        boot_seed=seed + 31,
    )

    # Reference mechanical trend arms
    vs_trend_opt = _compare_arm(
        name="trend_option_168dte",
        desc="Mechanical trend-aligned 168-DTE outright option (pass in chop).",
        fn=lambda r: _cf_ret(r, "trend_option_168dte"),
        traded_fn=lambda r: str(r.get("trend_regime") or "") != "chop",
        boot_seed=seed + 41,
    )
    vs_trend_cds = _compare_arm(
        name="trend_debit_spread_168dte",
        desc="Mechanical trend-aligned 168-DTE debit spread (pass in chop).",
        fn=lambda r: _cf_ret(r, "trend_debit_spread_168dte"),
        traded_fn=lambda r: str(r.get("trend_regime") or "") != "chop",
        boot_seed=seed + 51,
    )

    # 3. Matched-PASS-Rate Random Null (selectivity alpha)
    vs_random_null = evaluate_matched_pass_random_null(
        scored, n_boot=n_boot, block_len=block_len, seed=seed + 61
    )

    # 4. Best-Vehicle Hindsight Oracle Ceiling (both on traded setups & full opportunity set)
    oracle_full = _compare_arm(
        name="oracle_best_vehicle_full",
        desc="Hindsight best-vehicle oracle across all setups (theoretical un-saturable ceiling).",
        fn=lambda r: _cf_ret(r, "oracle_best_vehicle"),
        traded_fn=lambda r: (_cf_ret(r, "oracle_best_vehicle") or 0.0) > 1e-12,
        boot_seed=seed + 71,
    )

    # Traded-setup oracle diagnostics
    traded_oracle_pairs: List[Tuple[str, float, float]] = []
    for r in traded:
        ov = _cf_ret(r, "oracle_best_vehicle")
        if ov is not None:
            traded_oracle_pairs.append((str(r["entry_date"]), float(r["model_ret"]), float(ov)))

    traded_oracle_gap = paired_trade_date_block_alpha(
        [(d, m - o) for d, m, o in traded_oracle_pairs],
        block_len=block_len,
        n_boot=n_boot,
        seed=seed + 73,
    )
    sum_m_traded = sum(m for _, m, _ in traded_oracle_pairs)
    sum_o_traded = sum(o for _, _, o in traded_oracle_pairs)
    oracle_cap_traded = (sum_m_traded / sum_o_traded) if sum_o_traded > 1e-12 else 0.0
    oracle_hit_100bps = (
        100.0 * sum(1 for _, m, o in traded_oracle_pairs if m >= o - 0.01) / len(traded_oracle_pairs)
        if traded_oracle_pairs else 0.0
    )

    # Full-opportunity-set oracle capture ratio (anti-gaming denominator across ALL setups)
    all_oracle_pairs = [
        (float(r["model_ret"]), float(ov))
        for r in scored
        if (ov := _cf_ret(r, "oracle_best_vehicle")) is not None
    ]
    sum_m_full = sum(m for m, _ in all_oracle_pairs)
    sum_o_full = sum(o for _, o in all_oracle_pairs)
    oracle_cap_full = (sum_m_full / sum_o_full) if sum_o_full > 1e-12 else 0.0

    vs_oracle = {
        "description": (
            "Measures closeness to the hindsight Best-Vehicle Oracle Ceiling both on traded setups "
            "and across the full opportunity set (un-saturable benchmark ceiling)."
        ),
        "n_traded_with_oracle": len(traded_oracle_pairs),
        "traded_mean_model_ret_pct": (
            round(100.0 * sum_m_traded / len(traded_oracle_pairs), 3) if traded_oracle_pairs else None
        ),
        "traded_mean_oracle_ret_pct": (
            round(100.0 * sum_o_traded / len(traded_oracle_pairs), 3) if traded_oracle_pairs else None
        ),
        "oracle_capture_traded_ratio": round(oracle_cap_traded, 4),
        "oracle_capture_traded_pct": round(100.0 * oracle_cap_traded, 2),
        "oracle_capture_full_ratio": round(oracle_cap_full, 4),
        "oracle_capture_full_pct": round(100.0 * oracle_cap_full, 2),
        "oracle_hit_within_100bps_pct": round(oracle_hit_100bps, 2),
        "traded_oracle_gap": traded_oracle_gap,
        "full_opportunity_oracle": oracle_full,
    }

    return {
        "n_scored": len(scored),
        "n_traded": len(traded),
        "pure_vehicle_alpha": pure_veh_arm,
        "combined_policy_alpha": vs_stock_1x_same,
        "vs_stock_1x_same_setups": vs_stock_1x_same,
        "vs_always_stock_1x": vs_always_stock_1x,
        "vs_always_long_call": vs_always_long_call,
        "vs_always_call_debit_spread": vs_always_cds,
        "vs_matched_pass_random_null": vs_random_null,
        "vs_oracle_best_vehicle": vs_oracle,
        "reference_mechanical": {
            "vs_trend_option_168dte": vs_trend_opt,
            "vs_trend_debit_spread_168dte": vs_trend_cds,
        },
    }
