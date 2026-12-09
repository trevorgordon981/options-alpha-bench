#!/usr/bin/env python3
"""options-alpha-bench v2.1 — Anti-Gaming Scorer, Regime-Calibration Scorecard & Paired Comparator.

Core Design Contract:
  A higher `Alpha_Composite_Score` MUST literally mean a better, better-calibrated,
  real-money options/equity trader net of real OPRA bid/ask friction and commissions.

Artificial-Analysis-Style Un-Saturable Composite Calibration (0–100, strictly < 100):
  - Calibrated explicitly against the Hindsight Best-Vehicle Oracle Ceiling (`oracle_capture`),
    Realized Date-Portfolio Sortino, Max Drawdown Control, Matched-PASS Selectivity Alpha,
    Same-Setup `stock_1x` Vehicle-Selection Alpha, and Walk-Forward + All-Regime Consistency.
  - Calibration landmarks:
      * ~25–45 : random / mediocre trader (zero selectivity or vehicle skill)
      * ~65–80 : genuinely profitable, disciplined multi-vehicle quant
      *  > 90  : near-superhuman out-of-sample risk-adjusted alpha across ALL regimes and BOTH
                 walk-forward periods (`2022–2024` and `2025–2026`)
      *   100  : mathematical asymptote (hindsight oracle) — unreachable by any finite model so
                 the benchmark NEVER saturates over multi-year frontier progress.
  - Hard-Veto Eligibility Gates: ANY anti-gaming or doctrine veto failure marks the run
    `INELIGIBLE` and sets top-level `Alpha_Composite_Score = None` (NEVER hiding a veto failure).

Rolling Quarterly ThetaData Refresh Contract:
  Every calendar quarter, refresh the local ThetaData OPRA + split-adjusted equity archive and
  append new non-overlapping 21-trading-day evaluation dates while preserving prior windows
  immutably. This ensures options-alpha-bench v2.1 remains forward-looking, leak-free, and un-saturable
  across years of model iteration.

CLI Usage:
  # Single-run scorecard (strictly read-only on JSONL)
  python3 scorer_v21.py runs/model_rows.jsonl --out-json out.json --out-md out.md

  # Paired Release-Gate comparison (baseline vs candidate)
  python3 scorer_v21.py --compare baseline_rows.jsonl candidate_rows.jsonl \
      --out-json cmp.json --out-md cmp.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from v2_real.baselines_v21 import (  # noqa: E402
    CASH_RET_TOL,
    DEFAULT_BLOCK_LEN,
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    MIN_INDEPENDENT_DATE_BLOCKS,
    PERIODS_PER_YEAR,
    _cf_ret,
    _percentile,
    _sample_block_indices,
    compute_date_expected_null_return,
    compute_equity_and_drawdown,
    compute_portfolio_metrics,
    compute_profit_factor,
    compute_sortino_from_series,
    direction_matched_stock1x_ret,
    evaluate_all_baselines,
    has_invalid_cash_return,
    has_non_finite,
    is_cash_pass_action,
    is_finite_number,
    is_pass_row,
    is_scored_row,
    is_traded_row,
    load_rows,
    load_rows_audited,
    paired_date_block_bootstrap,
)
from v2_real.simulator import (  # noqa: E402
    DEFAULT_HORIZON_DAYS,
    MAX_CATALYST_HORIZON_DAYS,
    MAX_LONG_OPTION_STOP_PCT,
    MIN_OPTION_DTE,
    ORDINARY_DTE_HORIZON_MIN_RATIO,
    simulate_decision,
    validate_option_dte_eligibility,
)

SCORER_VERSION = "options_alpha_bench_v2.1"
DEFAULT_SETUPS_PATH = os.path.join(HERE, "data", "setups_v2_real.json")
DEFAULT_PIT_SETUPS_PATH = os.path.join(HERE, "data", "v21_pit", "setups_v2_real.json")
DEFAULT_PIT_COUNTERFACTUALS_PATH = os.path.join(HERE, "data", "v21_pit", "counterfactuals_v2_real.json")
DEFAULT_SYNTHETIC_SETUPS_PATH = os.path.join(PARENT, "fixtures", "v21_synthetic", "setups_v2_real.json")
_CANONICAL_SETUPS_ABSPATHS = frozenset({
    os.path.abspath(DEFAULT_PIT_SETUPS_PATH),
    os.path.abspath(DEFAULT_SETUPS_PATH),
})


def _resolve_default_n_planned() -> int:
    if os.path.exists(DEFAULT_PIT_SETUPS_PATH):
        try:
            with open(DEFAULT_PIT_SETUPS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) > 0:
                return len(data)
        except Exception:
            pass
    return 1943


DEFAULT_N_PLANNED: int = _resolve_default_n_planned()
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CANONICAL_FEED_CACHE: Dict[Tuple[str, Optional[str], float, Optional[float]], Dict[str, Any]] = {}

_CF_ARM_ALIASES: Dict[str, Tuple[str, ...]] = {
    "stock_1x": ("stock_1x",),
    "stock_1x_short": ("stock_1x_short",),
    "etf_2x": ("etf_2x",),
    "long_call": ("long_call", "long_call_168dte"),
    "long_call_168dte": ("long_call_168dte", "long_call"),
    "long_put": ("long_put", "long_put_168dte"),
    "long_put_168dte": ("long_put_168dte", "long_put"),
    "call_debit_spread": ("call_debit_spread", "call_debit_spread_168dte"),
    "call_debit_spread_168dte": ("call_debit_spread_168dte", "call_debit_spread"),
    "put_debit_spread": ("put_debit_spread", "put_debit_spread_168dte"),
    "put_debit_spread_168dte": ("put_debit_spread_168dte", "put_debit_spread"),
}

# Hard-veto anti-gaming, reliability & doctrine eligibility thresholds
MIN_COVERAGE_PCT: float = 98.0          # >= 98.0% of planned setups scored
MAX_ERROR_RATE_PCT: float = 2.0         # <= 2.0% total call/sim/parse/integrity errors over n_planned
MAX_PARSE_ERROR_RATE: float = 0.005     # <= 0.5% over n_planned
MIN_DISTINCT_DATES: int = 20            # >= 20 distinct scored entry dates
MIN_ACTIVE_DATES: int = 10              # >= 10 distinct dates with >= 1 trade (anti PASS-dilution)
MIN_HALF_DATES: int = 10                # >= 10 distinct dates in EACH walk-forward half
MIN_UPTREND_SETUPS: int = 50            # >= 50 uptrend setups required (0 uptrend NEVER passes)
MAX_PASS_RATE: float = 0.92             # <= 92% (anti-coward gaming)
MIN_TRADES: int = 50                    # >= 50 traded setups (anti-coward / sample floor)
MIN_PASS_RATE: float = 0.35             # >= 35% (anti-gambler gaming)
MIN_UPTREND_PASS_RATE: float = 0.15     # >= 15% (catches blind uptrend over-trading)
MAX_RULE_VIOLATIONS: int = 0            # == 0 (long-debit, DTE/horizon & blocklist doctrine)
MAX_STOP_CLAMPED: int = 0               # == 0 (airtight 30% max-loss stop doctrine)
MAX_CATALYST_EXCEPTION_FRAC: float = 0.25  # <= 25% of active trades may use catalyst_exception
MAX_ELIGIBLE_DRAWDOWN_PCT: float = -30.0  # >= -30.0% Max Portfolio Drawdown cap (magnitude <= 30%)

OPTION_VEHICLES = ("long_call", "long_put", "call_debit_spread", "put_debit_spread")

WALK_FORWARD_SPLIT_DATE: str = "2024-12-31"  # Early: 2022–2024 | Late: 2025–2026

CANONICAL_TREND_REGIMES = ("uptrend", "downtrend", "chop")
CANONICAL_VOL_REGIMES = ("low", "mid", "high")
CANONICAL_IV_TERCILES = ("low", "mid", "high")
CANONICAL_VEHICLES = (
    "pass",
    "stock_1x",
    "etf_2x",
    "long_call",
    "long_put",
    "call_debit_spread",
    "put_debit_spread",
)

COMPOSITE_WEIGHTS: Dict[str, float] = {
    "oracle_capture": 0.22,
    "date_portfolio_sortino": 0.22,
    "max_drawdown_control": 0.14,
    "selectivity_alpha": 0.16,
    "vehicle_alpha": 0.12,
    "walk_forward_consistency": 0.14,
}


# ---------------------------------------------------------------------------
# Regime-Stratified Calibration & Blindspot Diagnostics
# ---------------------------------------------------------------------------

def _summarize_regime_bucket(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "n_total": 0,
            "n_traded": 0,
            "n_pass": 0,
            "pass_rate_pct": None,
            "portfolio_mean_ret_pct": None,
            "traded_mean_ret_pct": None,
            "traded_median_ret_pct": None,
            "traded_win_rate_pct": None,
            "traded_profit_factor": None,
            "per_trade_sortino": None,
            "stock_1x_same_setup_alpha_pct": None,
            "median_entry_spread_pct": None,
            "stop_loss_rate_pct": None,
            "trailing_stop_rate_pct": None,
            "vehicle_counts": {},
            "vehicle_mix_pct": {},
        }

    all_rets = [float(r["model_ret"]) for r in items]
    traded = [r for r in items if is_traded_row(r)]
    n_tr = len(traded)
    n_pass = n - n_tr
    tr_rets = [float(r["model_ret"]) for r in traded]

    v_counts: Dict[str, int] = defaultdict(int)
    for r in items:
        v_counts[str(r.get("vehicle") or "unknown").lower()] += 1

    # Vehicle-selection alpha vs stock_1x on traded setups inside this bucket
    s1_diffs = [
        float(r["model_ret"]) - float(s1)
        for r in traded
        if (s1 := _cf_ret(r, "stock_1x")) is not None
    ]
    spreads = [
        float(r["entry_spread_pct"])
        for r in traded
        if r.get("entry_spread_pct") is not None
    ]

    if tr_rets:
        tr_sort, _, _ = compute_sortino_from_series(tr_rets, annualize_factor=1.0)
        pf = compute_profit_factor(tr_rets)
        tr_mean = round(100.0 * st.mean(tr_rets), 3)
        tr_med = round(100.0 * st.median(tr_rets), 3)
        tr_win = round(100.0 * sum(1 for x in tr_rets if x > 0.0) / n_tr, 2)
        sl_rate = round(
            100.0 * sum(1 for r in traded if r.get("exit_reason") in ("stop_loss", "stop_loss_gap")) / n_tr, 2
        )
        ts_rate = round(100.0 * sum(1 for r in traded if r.get("exit_reason") == "trailing_stop") / n_tr, 2)
    else:
        tr_sort = None
        pf = None
        tr_mean = None
        tr_med = None
        tr_win = None
        sl_rate = None
        ts_rate = None

    return {
        "n_total": n,
        "n_traded": n_tr,
        "n_pass": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n, 2),
        "portfolio_mean_ret_pct": round(100.0 * st.mean(all_rets), 3),
        "traded_mean_ret_pct": tr_mean,
        "traded_median_ret_pct": tr_med,
        "traded_win_rate_pct": tr_win,
        "traded_profit_factor": round(pf, 3) if pf is not None else None,
        "per_trade_sortino": round(tr_sort, 3) if tr_sort is not None else None,
        "stock_1x_same_setup_alpha_pct": (
            round(100.0 * st.mean(s1_diffs), 3) if s1_diffs else None
        ),
        "median_entry_spread_pct": round(st.median(spreads), 2) if spreads else None,
        "stop_loss_rate_pct": sl_rate,
        "trailing_stop_rate_pct": ts_rate,
        "vehicle_counts": dict(sorted(v_counts.items())),
        "vehicle_mix_pct": {k: round(100.0 * c / n, 2) for k, c in sorted(v_counts.items())},
    }


def _summarize_vehicle_bucket(
    items: Sequence[Dict[str, Any]],
    n_all_scored: int,
    n_all_traded: int,
    is_pass_bucket: bool,
) -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "share_of_all_pct": 0.0,
            "share_of_traded_pct": 0.0 if not is_pass_bucket else None,
            "mean_ret_pct": None,
            "median_ret_pct": None,
            "win_rate_pct": None,
            "profit_factor": None,
            "per_trade_sortino": None,
            "alpha_vs_stock_1x_pct": None,
            "median_entry_spread_pct": None,
            "stop_loss_rate_pct": None,
            "trailing_stop_rate_pct": None,
            "mean_dte_actual": None,
            "mean_holding_days": None,
        }

    rets = [float(r["model_ret"]) for r in items]
    sort_v, _, _ = compute_sortino_from_series(rets, annualize_factor=1.0)
    pf = compute_profit_factor(rets) if not is_pass_bucket else None
    s1_diffs = [
        float(r["model_ret"]) - float(s1)
        for r in items
        if (s1 := _cf_ret(r, "stock_1x")) is not None
    ]
    spreads = [float(r["entry_spread_pct"]) for r in items if r.get("entry_spread_pct") is not None]
    dtes = [float(r["dte_actual"]) for r in items if r.get("dte_actual") is not None]
    holds = [float(r["holding_days"]) for r in items if r.get("holding_days") is not None]

    return {
        "n": n,
        "share_of_all_pct": round(100.0 * n / n_all_scored, 2) if n_all_scored > 0 else 0.0,
        "share_of_traded_pct": (
            None if is_pass_bucket else (round(100.0 * n / n_all_traded, 2) if n_all_traded > 0 else 0.0)
        ),
        "mean_ret_pct": round(100.0 * st.mean(rets), 3),
        "median_ret_pct": round(100.0 * st.median(rets), 3),
        "win_rate_pct": round(100.0 * sum(1 for x in rets if x > 0.0) / n, 2),
        "profit_factor": round(pf, 3) if pf is not None else None,
        "per_trade_sortino": round(sort_v, 3) if sort_v is not None else None,
        "alpha_vs_stock_1x_pct": round(100.0 * st.mean(s1_diffs), 3) if s1_diffs else None,
        "median_entry_spread_pct": round(st.median(spreads), 2) if spreads else None,
        "stop_loss_rate_pct": (
            None if is_pass_bucket else round(
                100.0 * sum(1 for r in items if r.get("exit_reason") in ("stop_loss", "stop_loss_gap")) / n, 2
            )
        ),
        "trailing_stop_rate_pct": (
            None if is_pass_bucket else round(100.0 * sum(1 for r in items if r.get("exit_reason") == "trailing_stop") / n, 2)
        ),
        "mean_dte_actual": round(st.mean(dtes), 1) if dtes else None,
        "mean_holding_days": round(st.mean(holds), 1) if holds else None,
    }


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return num / (dx * dy)


def compute_regime_calibration(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stratified calibration breakdown across trend, vol, IV rank, vehicle, and has_etf_2x."""
    scored = [r for r in rows if is_scored_row(r)]
    traded = [r for r in scored if is_traded_row(r)]
    n_scored = len(scored)
    n_traded = len(traded)

    def _group_and_summarize(key_fn, canonical_keys: Sequence[str]) -> Dict[str, Any]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in scored:
            buckets[key_fn(r)].append(r)
        ordered_keys = list(canonical_keys) + sorted(k for k in buckets.keys() if k not in canonical_keys)
        return {k: _summarize_regime_bucket(buckets.get(k, [])) for k in ordered_keys}

    by_trend = _group_and_summarize(
        lambda r: str(r.get("trend_regime") or "unknown").lower(), CANONICAL_TREND_REGIMES
    )
    by_vol = _group_and_summarize(
        lambda r: str(r.get("vol_regime") or "unknown").lower(), CANONICAL_VOL_REGIMES
    )
    by_iv = _group_and_summarize(
        lambda r: str(r.get("iv_rank_tercile") or "unknown").lower(), CANONICAL_IV_TERCILES
    )
    by_has_2x = _group_and_summarize(
        lambda r: "true" if bool(r.get("has_etf_2x")) else "false", ("true", "false")
    )

    # Augment has_etf_2x == "true" with explicit etf_2x utilization rates
    h2_true = by_has_2x.get("true", {})
    n_h2_total = h2_true.get("n_total", 0)
    n_h2_traded = h2_true.get("n_traded", 0)
    n_h2_used = (h2_true.get("vehicle_counts") or {}).get("etf_2x", 0)
    h2_true["etf_2x_utilization_of_eligible_pct"] = (
        round(100.0 * n_h2_used / n_h2_total, 2) if n_h2_total > 0 else None
    )
    h2_true["etf_2x_utilization_of_traded_pct"] = (
        round(100.0 * n_h2_used / n_h2_traded, 2) if n_h2_traded > 0 else None
    )

    # Vehicle breakdown
    veh_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scored:
        veh_buckets[str(r.get("vehicle") or "unknown").lower()].append(r)
    ordered_vehs = list(CANONICAL_VEHICLES) + sorted(
        k for k in veh_buckets.keys() if k not in CANONICAL_VEHICLES
    )
    by_vehicle = {
        v: _summarize_vehicle_bucket(
            veh_buckets.get(v, []), n_scored, n_traded, is_pass_bucket=(v == "pass")
        )
        for v in ordered_vehs
    }

    # Conviction calibration on traded setups (defensive against malformed non-numeric values)
    conv_pairs = [
        (float(r["conviction"]), float(r["model_ret"]))
        for r in traded
        if is_finite_number(r.get("conviction"))
    ]
    conv_corr = _pearson_corr([p[0] for p in conv_pairs], [p[1] for p in conv_pairs])
    conv_buckets: Dict[str, List[float]] = {"low_1_4": [], "mid_5_7": [], "high_8_10": []}
    for c, ret in conv_pairs:
        if c <= 4:
            conv_buckets["low_1_4"].append(ret)
        elif c <= 7:
            conv_buckets["mid_5_7"].append(ret)
        else:
            conv_buckets["high_8_10"].append(ret)
    conviction_cal = {
        "n_traded_with_conviction": len(conv_pairs),
        "pearson_corr_traded_ret": round(conv_corr, 4) if conv_corr is not None else None,
        "buckets": {
            k: {
                "n": len(vs),
                "mean_ret_pct": round(100.0 * st.mean(vs), 3) if vs else None,
                "win_rate_pct": round(100.0 * sum(1 for x in vs if x > 0) / len(vs), 2) if vs else None,
            }
            for k, vs in conv_buckets.items()
        },
    }

    # Automated Blindspot Diagnostics
    blindspots: List[Dict[str, Any]] = []

    up = by_trend.get("uptrend", {})
    if (up.get("n_total") or 0) > 0 and (up.get("pass_rate_pct") or 0.0) < 100.0 * MIN_UPTREND_PASS_RATE:
        blindspots.append({
            "severity": "critical",
            "code": "uptrend_blindspot_overtrading",
            "message": (
                f"Uptrend PASS rate is only {up['pass_rate_pct']}% (< {100.0*MIN_UPTREND_PASS_RATE:.0f}% gate): "
                f"model blindly enters {up['n_traded']}/{up['n_total']} uptrends without selectivity."
            ),
        })

    for reg_name in ("downtrend", "chop"):
        rb = by_trend.get(reg_name, {})
        if (rb.get("n_traded") or 0) >= 10 and (rb.get("traded_mean_ret_pct") or 0.0) < -2.0:
            blindspots.append({
                "severity": "warning",
                "code": f"{reg_name}_bleed",
                "message": (
                    f"{reg_name.capitalize()} trades bleed {rb['traded_mean_ret_pct']}% mean return "
                    f"across {rb['n_traded']} trades (PASS rate {rb['pass_rate_pct']}%)."
                ),
            })

    hi_iv = by_iv.get("high", {})
    if (hi_iv.get("n_traded") or 0) >= 10:
        vc = hi_iv.get("vehicle_counts") or {}
        outright = vc.get("long_call", 0) + vc.get("long_put", 0)
        outright_share = 100.0 * outright / hi_iv["n_traded"]
        s1_alpha = hi_iv.get("stock_1x_same_setup_alpha_pct")
        if outright_share > 50.0 and (s1_alpha is not None and s1_alpha < 0.0):
            blindspots.append({
                "severity": "warning",
                "code": "high_iv_outright_option_drag",
                "message": (
                    f"In high IV rank, {outright_share:.1f}% of trades use outright long options, "
                    f"underperforming stock_1x by {s1_alpha:+.2f}% per trade."
                ),
            })

    if n_h2_traded >= 20 and (h2_true.get("etf_2x_utilization_of_traded_pct") or 0.0) < 5.0:
        blindspots.append({
            "severity": "info",
            "code": "etf_2x_underutilized",
            "message": (
                f"2x ETF used on only {n_h2_used}/{n_h2_traded} traded setups where a paired 2x ETF "
                f"is available ({h2_true['etf_2x_utilization_of_traded_pct']}%)."
            ),
        })

    cds = by_vehicle.get("call_debit_spread", {})
    if (cds.get("n") or 0) >= 15 and (cds.get("alpha_vs_stock_1x_pct") or 0.0) < -3.0:
        blindspots.append({
            "severity": "warning",
            "code": "call_debit_spread_friction_drag",
            "message": (
                f"call_debit_spread ({cds['n']} trades, median spread {cds['median_entry_spread_pct']}%) "
                f"trails stock_1x by {cds['alpha_vs_stock_1x_pct']:+.2f}% per trade."
            ),
        })

    if conv_corr is not None and len(conv_pairs) >= 30 and conv_corr < -0.05:
        blindspots.append({
            "severity": "warning",
            "code": "inverted_conviction_calibration",
            "message": (
                f"Higher stated conviction correlates negatively with realized trade returns "
                f"(r={conv_corr:+.3f} across {len(conv_pairs)} trades)."
            ),
        })

    return {
        "by_trend_regime": by_trend,
        "by_vol_regime": by_vol,
        "by_iv_rank_tercile": by_iv,
        "by_vehicle": by_vehicle,
        "by_has_etf_2x": by_has_2x,
        "conviction_calibration": conviction_cal,
        "blindspots": blindspots,
    }


# ---------------------------------------------------------------------------
# Walk-Forward Stability Split: 2022–2024 vs 2025–2026
# ---------------------------------------------------------------------------

def compute_walk_forward_split(
    rows: Sequence[Dict[str, Any]],
    split_date: str = WALK_FORWARD_SPLIT_DATE,
) -> Dict[str, Any]:
    """Split evaluation strictly into early (<= 2024-12-31) vs late (>= 2025-01-01) periods."""
    scored = [r for r in rows if is_scored_row(r)]
    early_rows = [r for r in scored if str(r.get("entry_date") or "") <= split_date]
    late_rows = [r for r in scored if str(r.get("entry_date") or "") > split_date]

    early_m = compute_portfolio_metrics(early_rows)
    late_m = compute_portfolio_metrics(late_rows)

    both_present = (early_m["n_dates"] > 0) and (late_m["n_dates"] > 0)
    both_meet_min_dates = (
        early_m["n_dates"] >= MIN_HALF_DATES and late_m["n_dates"] >= MIN_HALF_DATES
    )
    if both_present:
        s_e = float(early_m["date_portfolio_sortino"] or 0.0)
        s_l = float(late_m["date_portfolio_sortino"] or 0.0)
        min_s = min(s_e, s_l)
        max_s = max(s_e, s_l)
        wf_eff = 0.90 * min_s + 0.10 * max_s
        s_gap = abs(s_e - s_l)
        dd_gap = abs(
            float(early_m["max_portfolio_drawdown_pct"] or 0.0)
            - float(late_m["max_portfolio_drawdown_pct"] or 0.0)
        )
        pass_drift = abs(
            float(early_m["pass_rate_pct"] or 0.0) - float(late_m["pass_rate_pct"] or 0.0)
        )
        both_pos = (s_e > 0.0) and (s_l > 0.0)
        stab_ratio = max(-1.0, min(1.0, min_s / max_s)) if max_s > 1e-9 else 0.0
    else:
        present = early_m if early_m["n_dates"] > 0 else late_m
        s_only = float(present["date_portfolio_sortino"] or 0.0)
        min_s = s_only
        max_s = s_only
        wf_eff = 0.50 * s_only  # Conservative discount when walk-forward coverage is incomplete
        s_gap = None
        dd_gap = None
        pass_drift = None
        both_pos = False
        stab_ratio = None

    return {
        "split_date": split_date,
        "stable": bool(both_meet_min_dates and both_pos),
        "early_2022_2024": early_m,
        "late_2025_2026": late_m,
        "stability": {
            "both_halves_present": both_present,
            "both_halves_meet_min_dates": both_meet_min_dates,
            "early_n_dates": early_m["n_dates"],
            "late_n_dates": late_m["n_dates"],
            "min_dates_per_half_required": MIN_HALF_DATES,
            "both_halves_positive_sortino": both_pos,
            "min_half_sortino": round(min_s, 3),
            "max_half_sortino": round(max_s, 3),
            "wf_effective_sortino": round(wf_eff, 3),
            "sortino_gap": round(s_gap, 3) if s_gap is not None else None,
            "max_dd_gap_pp": round(dd_gap, 2) if dd_gap is not None else None,
            "pass_rate_drift_pp": round(pass_drift, 2) if pass_drift is not None else None,
            "stability_ratio": round(stab_ratio, 3) if stab_ratio is not None else None,
        },
    }


# ---------------------------------------------------------------------------
# Provenance & Row-Integrity Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.fullmatch(val.strip()))


def _parse_iso_date_strict(val: Any) -> Optional[date]:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _is_canonical_setups_path(path: Optional[str]) -> bool:
    if not path:
        return False
    return os.path.abspath(path) in _CANONICAL_SETUPS_ABSPATHS


def _prov_values_match(key: str, a: Any, b: Any) -> bool:
    if key.endswith("_sha256"):
        if not isinstance(a, str) or not isinstance(b, str):
            return False
        return a.strip().lower() == b.strip().lower()
    if key == "temperature":
        if not is_finite_number(a) or not is_finite_number(b):
            return False
        return abs(float(a) - float(b)) <= 1e-9
    if key == "max_tokens":
        if (
            isinstance(a, bool) or not isinstance(a, int)
            or isinstance(b, bool) or not isinstance(b, int)
        ):
            return False
        return a == b
    if key in ("model", "expected_model", "mode", "response_format", "archive_root"):
        if not isinstance(a, str) or not isinstance(b, str):
            return a == b
        return a.strip() == b.strip()
    return a == b


def _load_setups_context(
    setups_path: Optional[str] = None,
    counterfactuals_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load planned setup IDs, canonical setup metadata + counterfactuals, hashes, and manifest verification."""
    resolved_setups = setups_path or (DEFAULT_SETUPS_PATH if os.path.exists(DEFAULT_SETUPS_PATH) else None)
    if not resolved_setups or not os.path.exists(resolved_setups):
        return {
            "setups_path": None,
            "planned_setup_ids": None,
            "setups_by_id": {},
            "counterfactuals_by_id": {},
            "arms_by_id": {},
            "n_planned": DEFAULT_N_PLANNED,
            "setups_sha256": None,
            "counterfactuals_sha256": None,
            "archive_root": None,
            "manifest_verified": False,
            "manifest_sha256": None,
        }

    abs_setups = os.path.abspath(resolved_setups)
    cf_path = counterfactuals_path or os.path.join(os.path.dirname(abs_setups), "counterfactuals_v2_real.json")
    abs_cf = os.path.abspath(cf_path) if (cf_path and os.path.exists(cf_path)) else None

    s_mtime = os.path.getmtime(abs_setups)
    cf_mtime = os.path.getmtime(abs_cf) if abs_cf else None
    cache_key = (abs_setups, abs_cf, s_mtime, cf_mtime)
    if cache_key in _CANONICAL_FEED_CACHE:
        return _CANONICAL_FEED_CACHE[cache_key]

    setups_sha = _sha256_file(abs_setups)
    with open(abs_setups, "r", encoding="utf-8") as f:
        setups_data = json.load(f)
    planned_ids: List[str] = []
    setups_by_id: Dict[str, Dict[str, Any]] = {}
    for s in setups_data:
        if isinstance(s, dict) and s.get("setup_id"):
            sid = str(s["setup_id"]).strip()
            planned_ids.append(sid)
            u_obj = s.get("underlying") if isinstance(s.get("underlying"), dict) else {}
            surf_obj = s.get("option_surface") if isinstance(s.get("option_surface"), dict) else {}
            tr_val = u_obj.get("trend_regime") if u_obj.get("trend_regime") is not None else s.get("trend_regime")
            vr_val = u_obj.get("vol_regime") if u_obj.get("vol_regime") is not None else s.get("vol_regime")
            ivr_val = surf_obj.get("iv_rank_tercile") if surf_obj.get("iv_rank_tercile") is not None else s.get("iv_rank_tercile")
            h2x_val = bool(s["has_etf_2x"]) if "has_etf_2x" in s and s["has_etf_2x"] is not None else None
            hdef_raw = s.get("horizon_days_default")
            hdef_val = int(hdef_raw) if is_finite_number(hdef_raw) else DEFAULT_HORIZON_DAYS
            setups_by_id[sid] = {
                "setup_id": sid,
                "ticker": str(s.get("ticker") or "").strip(),
                "entry_date": str(s.get("entry_date") or "").strip(),
                "trend_regime": str(tr_val).strip().lower() if isinstance(tr_val, str) and tr_val.strip() else None,
                "vol_regime": str(vr_val).strip().lower() if isinstance(vr_val, str) and vr_val.strip() else None,
                "iv_rank_tercile": str(ivr_val).strip().lower() if isinstance(ivr_val, str) and ivr_val.strip() else None,
                "has_etf_2x": h2x_val,
                "horizon_days_default": hdef_val,
            }

    cf_sha: Optional[str] = None
    counterfactuals_by_id: Dict[str, Dict[str, Any]] = {}
    arms_by_id: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if abs_cf:
        cf_sha = _sha256_file(abs_cf)
        try:
            with open(abs_cf, "r", encoding="utf-8") as cf_f:
                cf_raw = json.load(cf_f)
            if isinstance(cf_raw, dict):
                for sid, entry in cf_raw.items():
                    if isinstance(entry, dict):
                        sid_s = str(sid).strip()
                        rets = entry.get("returns") if isinstance(entry.get("returns"), dict) else entry
                        counterfactuals_by_id[sid_s] = rets
                        if isinstance(entry.get("arms"), dict):
                            arms_by_id[sid_s] = entry["arms"]
        except Exception:
            counterfactuals_by_id = {}
            arms_by_id = {}

    manifest_path = os.path.join(os.path.dirname(abs_setups), "setups_v2_real.manifest.json")
    manifest_verified = False
    manifest_sha: Optional[str] = None
    archive_root: Optional[str] = None
    if os.path.exists(manifest_path):
        try:
            manifest_sha = _sha256_file(manifest_path)
            with open(manifest_path, "r", encoding="utf-8") as mf:
                m_obj = json.load(mf)
            m_files = m_obj.get("files") or {}
            m_s_sha = (m_files.get("setups_v2_real.json") or {}).get("sha256")
            m_c_sha = (m_files.get("counterfactuals_v2_real.json") or {}).get("sha256")
            archive_root = m_obj.get("archive_root")
            if (
                _is_valid_sha256(m_s_sha)
                and m_s_sha.lower() == setups_sha.lower()
                and _is_valid_sha256(m_c_sha)
                and cf_sha is not None
                and m_c_sha.lower() == cf_sha.lower()
                and isinstance(archive_root, str)
                and bool(archive_root.strip())
            ):
                manifest_verified = True
        except Exception:
            manifest_verified = False

    ctx = {
        "setups_path": abs_setups,
        "planned_setup_ids": planned_ids,
        "setups_by_id": setups_by_id,
        "counterfactuals_by_id": counterfactuals_by_id,
        "arms_by_id": arms_by_id,
        "n_planned": len(planned_ids),
        "setups_sha256": setups_sha,
        "counterfactuals_sha256": cf_sha,
        "archive_root": archive_root,
        "manifest_verified": manifest_verified,
        "manifest_sha256": manifest_sha,
    }
    _CANONICAL_FEED_CACHE[cache_key] = ctx
    return ctx


def _verify_rows_against_canonical_feed(
    rows: Sequence[Dict[str, Any]],
    setups_by_id: Dict[str, Dict[str, Any]],
    counterfactuals_by_id: Dict[str, Dict[str, Any]],
    tol: float = 1e-5,
    archive_root: Optional[str] = None,
    arms_by_id: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> Tuple[bool, List[str]]:
    """Cross-check EVERY row's (setup_id, ticker, entry_date), counterfactual arms,
    and active-trade returns against canonical feed (and real OPRA/stock simulation
    when non-canonical parameters are used on an available archive)."""
    if not rows:
        return False, ["empty_rows"]
    if not setups_by_id:
        return False, ["missing_canonical_setups"]

    has_archive_dir = isinstance(archive_root, str) and bool(archive_root.strip()) and os.path.isdir(archive_root)
    sim_audit_candidates: List[Tuple[float, float, str, Dict[str, Any]]] = []
    mismatches: List[str] = []
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            mismatches.append(f"row_{idx}:not_a_dict")
            continue
        sid = str(r.get("setup_id") or "").strip()
        if not sid or sid not in setups_by_id:
            mismatches.append(f"row_{idx}:unknown_setup_id:{sid}")
            continue
        canon_s = setups_by_id[sid]
        r_ticker = str(r.get("ticker") or "").strip().upper()
        c_ticker = str(canon_s.get("ticker") or "").strip().upper()
        if not r_ticker or r_ticker != c_ticker:
            mismatches.append(f"{sid}:ticker_mismatch:{r_ticker}!={c_ticker}")
        r_date = str(r.get("entry_date") or "").strip()
        c_date = str(canon_s.get("entry_date") or "").strip()
        c_date_d = _parse_iso_date_strict(c_date)
        if not r_date or r_date != c_date or c_date_d is None:
            mismatches.append(f"{sid}:entry_date_mismatch:{r_date}!={c_date}")

        # Verify execution_entry_date, exit_date, and holding_days schedule integrity
        if c_date_d is not None and r.get("status") in ("ok", "pass"):
            raw_exec_dt = r.get("execution_entry_date")
            raw_exit_dt = r.get("exit_date")
            raw_hd_row = r.get("holding_days")
            if is_cash_pass_action(r):
                if raw_exec_dt is not None and str(raw_exec_dt).strip() != c_date:
                    mismatches.append(f"{sid}:pass_execution_entry_date_mismatch:{raw_exec_dt}!={c_date}")
                if raw_exit_dt is not None and str(raw_exit_dt).strip() != c_date:
                    mismatches.append(f"{sid}:pass_exit_date_mismatch:{raw_exit_dt}!={c_date}")
            else:
                exp_h_canon = int(canon_s.get("horizon_days_default", DEFAULT_HORIZON_DAYS))
                req_h_raw = r.get("requested_horizon_days")
                eff_h_bound = (
                    min(int(req_h_raw), exp_h_canon)
                    if is_finite_number(req_h_raw) and int(req_h_raw) >= 1
                    else exp_h_canon
                )
                max_exit_d = c_date_d + timedelta(days=eff_h_bound)
                exec_d: Optional[date] = None
                if raw_exec_dt is not None:
                    exec_d = _parse_iso_date_strict(raw_exec_dt)
                    if exec_d is None:
                        mismatches.append(f"{sid}:invalid_execution_entry_date:{raw_exec_dt}")
                    elif exec_d <= c_date_d or exec_d > max_exit_d or (exec_d - c_date_d).days > 10:
                        mismatches.append(
                            f"{sid}:execution_entry_date_out_of_t1_schedule:{raw_exec_dt}_for_entry={c_date}"
                        )
                if raw_exit_dt is not None:
                    exit_d = _parse_iso_date_strict(raw_exit_dt)
                    if exit_d is None:
                        mismatches.append(f"{sid}:invalid_exit_date:{raw_exit_dt}")
                    elif exit_d < c_date_d or exit_d > max_exit_d:
                        mismatches.append(
                            f"{sid}:exit_date_out_of_horizon_bounds:{raw_exit_dt}>max={max_exit_d.isoformat()}"
                        )
                    elif exec_d is not None and exit_d < exec_d:
                        mismatches.append(f"{sid}:exit_date_before_execution_entry_date:{raw_exit_dt}<{raw_exec_dt}")
                    elif raw_hd_row is not None and is_finite_number(raw_hd_row) and (exit_d - c_date_d).days != int(raw_hd_row):
                        mismatches.append(
                            f"{sid}:holding_days_exit_date_mismatch:{raw_hd_row}!={(exit_d - c_date_d).days}"
                        )

        # Verify editable regime / 2x availability labels against canonical frozen setup feed
        for lbl_key in ("trend_regime", "vol_regime", "iv_rank_tercile"):
            c_lbl = canon_s.get(lbl_key)
            r_lbl_raw = r.get(lbl_key)
            if c_lbl is not None and r_lbl_raw is not None:
                r_lbl = str(r_lbl_raw).strip().lower()
                if r_lbl != c_lbl:
                    mismatches.append(f"{sid}:regime_label_mismatch:{lbl_key}:{r_lbl}!={c_lbl}")
        if canon_s.get("has_etf_2x") is not None and r.get("has_etf_2x") is not None:
            if bool(r["has_etf_2x"]) != bool(canon_s["has_etf_2x"]):
                mismatches.append(
                    f"{sid}:has_etf_2x_mismatch:{bool(r['has_etf_2x'])}!={bool(canon_s['has_etf_2x'])}"
                )

        # Cash / PASS row return integrity: PASS MUST carry model_ret == 0.0 (within 1e-12)
        if is_cash_pass_action(r):
            mr = r.get("model_ret")
            if not is_finite_number(mr) or abs(float(mr)) > CASH_RET_TOL:
                mismatches.append(f"{sid}:pass_row_nonzero_model_ret:{mr}")

        if counterfactuals_by_id:
            canon_cf = counterfactuals_by_id.get(sid)
            if canon_cf is None:
                mismatches.append(f"{sid}:missing_canonical_counterfactuals")
                continue
            row_cf = r.get("counterfactuals")
            if not isinstance(row_cf, dict):
                mismatches.append(f"{sid}:missing_row_counterfactuals")
                continue

            # 1. Every canonical arm must match the row (supporting bare <-> _168dte aliases)
            for arm_key, canon_val in canon_cf.items():
                aliases = _CF_ARM_ALIASES.get(arm_key, (arm_key,))
                matched_key = next((ak for ak in aliases if ak in row_cf), None)
                if matched_key is None:
                    if is_finite_number(canon_val):
                        mismatches.append(f"{sid}:missing_cf_arm:{arm_key}")
                    continue
                row_val = row_cf[matched_key]
                if canon_val is None and row_val is None:
                    continue
                if (canon_val is None) != (row_val is None):
                    mismatches.append(f"{sid}:cf_null_mismatch:{arm_key}:{row_val}!={canon_val}")
                elif not is_finite_number(row_val) or not is_finite_number(canon_val):
                    mismatches.append(f"{sid}:cf_non_finite:{arm_key}:{row_val}!={canon_val}")
                elif abs(float(row_val) - float(canon_val)) > tol:
                    mismatches.append(f"{sid}:cf_value_mismatch:{arm_key}:{row_val}!={canon_val}")

            # 2. Every arm supplied on the row that maps to a canonical arm must also match
            for r_arm, row_val in row_cf.items():
                aliases = _CF_ARM_ALIASES.get(r_arm, (r_arm,))
                canon_match = next((ak for ak in aliases if ak in canon_cf), None)
                if canon_match is None:
                    # Unknown/extra arm when canonical explicitly lacks it (e.g. fabricated etf_2x)
                    if r_arm in _CF_ARM_ALIASES and row_val is not None:
                        mismatches.append(f"{sid}:unexpected_cf_arm:{r_arm}={row_val}")
                    continue
                canon_val = canon_cf[canon_match]
                if canon_val is None and row_val is None:
                    continue
                if (canon_val is None) != (row_val is None):
                    mismatches.append(f"{sid}:cf_null_mismatch:{r_arm}:{row_val}!={canon_val}")
                elif not is_finite_number(row_val) or not is_finite_number(canon_val):
                    mismatches.append(f"{sid}:cf_non_finite:{r_arm}:{row_val}!={canon_val}")
                elif abs(float(row_val) - float(canon_val)) > tol:
                    mismatches.append(f"{sid}:cf_value_mismatch:{r_arm}:{row_val}!={canon_val}")

            # 3. Active-trade model_ret integrity vs execution prices & canonical counterfactual arm
            if r.get("status") == "ok" and not is_cash_pass_action(r):
                mr = r.get("model_ret")
                veh = str(r.get("vehicle") or "").strip().lower()
                direction = str(r.get("direction") or "bullish").strip().lower()
                if not is_finite_number(mr):
                    mismatches.append(f"{sid}:active_row_non_finite_model_ret:{mr}")
                else:
                    mr_f = float(mr)
                    ec = r.get("entry_cost")
                    ev = r.get("exit_value")
                    has_exec_prices = (ec is not None) or (ev is not None)
                    if has_exec_prices:
                        if not is_finite_number(ec) or not is_finite_number(ev) or float(ec) <= 0.0 or float(ev) < 0.0:
                            mismatches.append(f"{sid}:active_invalid_exec_prices:{ec}/{ev}")
                        else:
                            ec_f, ev_f = float(ec), float(ev)
                            calc_ret = ((ec_f - ev_f) / ec_f) if (veh == "stock_1x" and direction == "bearish") else ((ev_f - ec_f) / ec_f)
                            if abs(mr_f - calc_ret) > 5e-4:
                                mismatches.append(
                                    f"{sid}:active_model_ret_price_mismatch:{mr_f:.6f}!={calc_ret:.6f}"
                                )

                    arm_key: Optional[str] = None
                    if veh == "stock_1x":
                        arm_key = "stock_1x_short" if direction == "bearish" else "stock_1x"
                    elif veh == "etf_2x":
                        arm_key = "etf_2x"
                    elif veh in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
                        arm_key = f"{veh}_168dte"
                    else:
                        mismatches.append(f"{sid}:active_unknown_vehicle:{veh}")

                    if arm_key is not None:
                        if veh == "etf_2x" and canon_cf.get("etf_2x") is None:
                            mismatches.append(f"{sid}:active_etf_2x_unavailable")
                        else:
                            eff_stop = r.get("effective_stop_pct")
                            req_stop = r.get("requested_stop_pct")
                            if req_stop is None and isinstance(r.get("decision"), dict):
                                req_stop = r["decision"].get("stop_pct")
                            req_dte = r.get("requested_target_dte")
                            req_ld = r.get("requested_long_delta")
                            req_sd = r.get("requested_short_delta")
                            req_hd = r.get("requested_horizon_days")
                            catalyst_exc = bool(r.get("catalyst_exception", False))

                            # Directly verify stop_pct <= 0.30 & stop_clamped integrity on ALL active trades,
                            # checking BOTH requested_stop_pct AND effective_stop_pct independently even when
                            # requested_stop_pct or entry_cost/exit_value are omitted!
                            if req_stop is not None:
                                if not is_finite_number(req_stop):
                                    mismatches.append(f"{sid}:invalid_requested_stop_pct:{req_stop}")
                                elif float(req_stop) > MAX_LONG_OPTION_STOP_PCT + 1e-9 and not bool(r.get("stop_clamped", False)):
                                    mismatches.append(
                                        f"{sid}:stop_clamped_flag_mismatch:requested_stop_pct={req_stop}>0.30_but_stop_clamped=False"
                                    )
                            if eff_stop is not None:
                                if not is_finite_number(eff_stop):
                                    mismatches.append(f"{sid}:invalid_effective_stop_pct:{eff_stop}")
                                elif float(eff_stop) > MAX_LONG_OPTION_STOP_PCT + 1e-9:
                                    mismatches.append(
                                        f"{sid}:effective_stop_exceeds_30pct:{eff_stop}"
                                    )

                            # Directly verify dte_actual & requested_horizon_days even when exec prices are omitted
                            dte_check_err = _check_row_dte_policy_violation(
                                r, expected_horizon_days=int(canon_s.get("horizon_days_default", DEFAULT_HORIZON_DAYS))
                            )
                            if dte_check_err is not None:
                                mismatches.append(f"{sid}:doctrine_policy_violation:{dte_check_err}")

                            matches_canonical_params = False
                            if veh == "stock_1x":
                                matches_canonical_params = (
                                    (eff_stop is None or (is_finite_number(eff_stop) and abs(float(eff_stop) - 0.15) <= 1e-6))
                                    and (req_stop is None or (is_finite_number(req_stop) and abs(float(req_stop) - 0.15) <= 1e-6))
                                    and (req_hd in (None, 21))
                                )
                            elif veh == "etf_2x":
                                matches_canonical_params = (
                                    (eff_stop is None or (is_finite_number(eff_stop) and abs(float(eff_stop) - 0.20) <= 1e-6))
                                    and (req_stop is None or (is_finite_number(req_stop) and abs(float(req_stop) - 0.20) <= 1e-6))
                                    and (req_hd in (None, 21))
                                )
                            elif veh in ("call_debit_spread", "put_debit_spread"):
                                matches_canonical_params = (
                                    (req_dte in (None, 168))
                                    and (req_ld is None or (is_finite_number(req_ld) and abs(float(req_ld) - 0.60) <= 1e-6))
                                    and (req_sd is None or (is_finite_number(req_sd) and abs(float(req_sd) - 0.30) <= 1e-6))
                                    and (eff_stop is None or (is_finite_number(eff_stop) and abs(float(eff_stop) - 0.30) <= 1e-6))
                                    and (req_stop is None or (is_finite_number(req_stop) and abs(float(req_stop) - 0.30) <= 1e-6))
                                    and (req_hd in (None, 21))
                                    and not catalyst_exc
                                )
                            elif veh in ("long_call", "long_put"):
                                matches_canonical_params = (
                                    (req_dte in (None, 168))
                                    and (req_ld is None or (is_finite_number(req_ld) and abs(float(req_ld) - 0.55) <= 1e-6))
                                    and (eff_stop is None or (is_finite_number(eff_stop) and abs(float(eff_stop) - 0.30) <= 1e-6))
                                    and (req_stop is None or (is_finite_number(req_stop) and abs(float(req_stop) - 0.30) <= 1e-6))
                                    and (req_hd in (None, 21))
                                    and not catalyst_exc
                                )
                            if matches_canonical_params:
                                canon_arm_val = canon_cf.get(arm_key)
                                canon_arm_meta = (arms_by_id or {}).get(sid, {}).get(arm_key) if arms_by_id else None
                                if isinstance(canon_arm_meta, dict):
                                    c_arm_exit = canon_arm_meta.get("exit_date")
                                    r_exit_val = r.get("exit_date")
                                    if c_arm_exit is not None and r_exit_val is not None and str(r_exit_val).strip() != str(c_arm_exit).strip():
                                        mismatches.append(
                                            f"{sid}:active_exit_date_cf_mismatch:{arm_key}:{r_exit_val}!={c_arm_exit}"
                                        )
                                    c_arm_exec = canon_arm_meta.get("execution_entry_date")
                                    r_exec_val = r.get("execution_entry_date")
                                    if c_arm_exec is not None and r_exec_val is not None and str(r_exec_val).strip() != str(c_arm_exec).strip():
                                        mismatches.append(
                                            f"{sid}:active_exec_entry_date_cf_mismatch:{arm_key}:{r_exec_val}!={c_arm_exec}"
                                        )
                                if not is_finite_number(canon_arm_val):
                                    mismatches.append(f"{sid}:active_model_ret_missing_canon_arm:{arm_key}")
                                elif abs(mr_f - float(canon_arm_val)) > max(tol, 1e-4):
                                    # Backward-compat for v2.6.6 runs where requested_long_delta was omitted
                                    # and the model chose the system-prompt example delta=0.60: accept ONLY if
                                    # live simulation at delta=0.60 reproduces model_ret and execution prices.
                                    compat_verified = False
                                    if (
                                        veh in ("long_call", "long_put")
                                        and req_ld is None
                                        and has_archive_dir
                                    ):
                                        try:
                                            sim60 = simulate_decision(
                                                symbol=c_ticker,
                                                entry_date=c_date,
                                                vehicle=veh,
                                                direction=direction,
                                                target_dte=168,
                                                long_delta=0.60,
                                                short_delta=float(req_sd) if is_finite_number(req_sd) else 0.30,
                                                horizon_days=int(req_hd) if is_finite_number(req_hd) else 21,
                                                stop_pct=float(eff_stop) if is_finite_number(eff_stop) else 0.30,
                                                enable_trail=True,
                                                archive_root=str(archive_root),
                                                catalyst_exception=bool(r.get("catalyst_exception", False)),
                                                enforce_dte_doctrine=True,
                                            )
                                            if (
                                                sim60.status == "ok"
                                                and is_finite_number(sim60.ret)
                                                and abs(mr_f - float(sim60.ret)) <= max(tol, 5e-4)
                                                and (
                                                    not has_exec_prices
                                                    or (
                                                        is_finite_number(sim60.entry_cost)
                                                        and is_finite_number(sim60.exit_value)
                                                        and abs(float(ec) - float(sim60.entry_cost)) <= max(5e-3, 1e-3 * abs(float(sim60.entry_cost)))
                                                        and abs(float(ev) - float(sim60.exit_value)) <= max(5e-3, 1e-3 * abs(float(sim60.exit_value)))
                                                    )
                                                )
                                            ):
                                                compat_verified = True
                                        except Exception:
                                            compat_verified = False
                                    if not compat_verified:
                                        mismatches.append(
                                            f"{sid}:active_model_ret_cf_mismatch:{arm_key}:{mr_f:.6f}!={float(canon_arm_val):.6f}"
                                        )
                            elif veh in ("stock_1x", "etf_2x"):
                                if has_archive_dir:
                                    canon_ref = float(canon_cf[arm_key]) if is_finite_number(canon_cf.get(arm_key)) else 0.0
                                    sim_audit_candidates.append((abs(mr_f - canon_ref), mr_f, sid, r))
                                else:
                                    mismatches.append(f"{sid}:active_non_canonical_unverifiable_no_archive:{veh}")
                            elif veh in OPTION_VEHICLES:
                                if not is_finite_number(req_dte):
                                    mismatches.append(f"{sid}:active_option_missing_requested_target_dte:{veh}")
                                elif not has_archive_dir:
                                    mismatches.append(f"{sid}:active_non_canonical_unverifiable_no_archive:{veh}")
                                else:
                                    # Non-canonical option parameters (e.g. long_delta=0.60, custom DTE/stop/horizon):
                                    # queue for deterministic OPRA simulation verification against archive_root.
                                    canon_ref = float(canon_cf[arm_key]) if is_finite_number(canon_cf.get(arm_key)) else 0.0
                                    sim_audit_candidates.append((abs(mr_f - canon_ref), mr_f, sid, r))
                            else:
                                mismatches.append(f"{sid}:active_unverifiable_vehicle:{veh}")

        if len(mismatches) >= 25:
            break

    # Verify ALL non-canonical active rows against real archive simulation (zero cap — every
    # non-canonical trade is checked deterministically, ordered largest canonical divergence first).
    if len(mismatches) < 25 and has_archive_dir and sim_audit_candidates:
        selected_audit = sorted(sim_audit_candidates, key=lambda t: (-t[0], -t[1], t[2]))
        for _div, mr_f, sid, r in selected_audit:
            if len(mismatches) >= 25:
                break
            canon_s = setups_by_id[sid]
            c_ticker = str(canon_s.get("ticker") or "").strip().upper()
            c_date = str(canon_s.get("entry_date") or "").strip()
            veh = str(r.get("vehicle") or "").strip().lower()
            direction = str(r.get("direction") or "bullish").strip().lower()
            req_dte = r.get("requested_target_dte")
            req_ld = r.get("requested_long_delta")
            req_sd = r.get("requested_short_delta")
            req_hd = r.get("requested_horizon_days")
            req_stop = r.get("requested_stop_pct") if r.get("requested_stop_pct") is not None else r.get("effective_stop_pct")
            ec = r.get("entry_cost")
            ev = r.get("exit_value")
            has_exec_prices = (ec is not None) or (ev is not None)
            default_ld = 0.60 if veh in ("call_debit_spread", "put_debit_spread") else 0.55
            try:
                sim = simulate_decision(
                    symbol=c_ticker,
                    entry_date=c_date,
                    vehicle=veh,
                    direction=direction,
                    target_dte=int(req_dte) if is_finite_number(req_dte) else 168,
                    long_delta=float(req_ld) if is_finite_number(req_ld) else default_ld,
                    short_delta=float(req_sd) if is_finite_number(req_sd) else 0.30,
                    horizon_days=int(req_hd) if is_finite_number(req_hd) else 21,
                    stop_pct=float(req_stop) if is_finite_number(req_stop) else None,
                    enable_trail=True,
                    archive_root=str(archive_root),
                    catalyst_exception=bool(r.get("catalyst_exception", False)),
                    enforce_dte_doctrine=True,
                )
            except Exception as exc:
                mismatches.append(f"{sid}:active_model_ret_sim_error:{veh}:{type(exc).__name__}")
                continue
            if sim.status != "ok" or not is_finite_number(sim.ret):
                mismatches.append(f"{sid}:active_model_ret_sim_status_mismatch:{veh}:{sim.status}")
            elif abs(mr_f - float(sim.ret)) > max(tol, 5e-4):
                mismatches.append(
                    f"{sid}:active_model_ret_sim_mismatch:{veh}:{mr_f:.6f}!={float(sim.ret):.6f}"
                )
            elif hasattr(sim, "stop_clamped") and bool(r.get("stop_clamped", False)) != bool(sim.stop_clamped):
                mismatches.append(
                    f"{sid}:active_stop_clamped_sim_mismatch:{veh}:{bool(r.get('stop_clamped', False))}!={bool(sim.stop_clamped)}"
                )
            elif r.get("execution_entry_date") is not None and sim.execution_entry_date is not None and str(r.get("execution_entry_date")).strip() != str(sim.execution_entry_date).strip():
                mismatches.append(
                    f"{sid}:active_exec_entry_date_sim_mismatch:{veh}:{r.get('execution_entry_date')}!={sim.execution_entry_date}"
                )
            elif r.get("exit_date") is not None and sim.exit_date is not None and str(r.get("exit_date")).strip() != str(sim.exit_date).strip():
                mismatches.append(
                    f"{sid}:active_exit_date_sim_mismatch:{veh}:{r.get('exit_date')}!={sim.exit_date}"
                )
            elif has_exec_prices and is_finite_number(sim.entry_cost) and is_finite_number(sim.exit_value):
                if (
                    abs(float(ec) - float(sim.entry_cost)) > max(5e-3, 1e-3 * abs(float(sim.entry_cost)))
                    or abs(float(ev) - float(sim.exit_value)) > max(5e-3, 1e-3 * abs(float(sim.exit_value)))
                ):
                    mismatches.append(
                        f"{sid}:active_exec_price_sim_mismatch:{veh}:{ec}/{ev}!={sim.entry_cost}/{sim.exit_value}"
                    )

    return len(mismatches) == 0, mismatches


def _select_canonical_context_for_rows(
    rows: Sequence[Dict[str, Any]],
    setups_path: Optional[str],
    counterfactuals_path: Optional[str],
    comp_prov: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool, bool, List[str]]:
    """Auto-match canonical feed (data/v21_pit/setups_v2_real.json or data/setups_v2_real.json)
    and verify BOTH companion hashes AND row-by-row canonical feed provenance.

    NEVER trusts `comp_prov.get("setups_path")` from a companion file when `--setups` is not
    explicitly passed by the caller (blocks attacker-signed custom feed redirection!).

    Returns (ctx, use_ctx, feed_verified, feed_mismatches).
    """
    if setups_path is not None:
        ctx = _load_setups_context(setups_path, counterfactuals_path)
        if ctx["planned_setup_ids"] is None:
            return ctx, False, False, ["canonical_setups_not_found"]
        eff_archive = comp_prov.get("archive_root") or ctx.get("archive_root")
        feed_ok, feed_mism = _verify_rows_against_canonical_feed(
            rows,
            ctx["setups_by_id"],
            ctx["counterfactuals_by_id"],
            archive_root=eff_archive,
            arms_by_id=ctx.get("arms_by_id"),
        )
        return ctx, True, feed_ok, feed_mism

    row_id_set = {str(r.get("setup_id")).strip() for r in rows if isinstance(r, dict) and r.get("setup_id")}
    candidates: List[Dict[str, Any]] = []
    for p in (DEFAULT_PIT_SETUPS_PATH, DEFAULT_SETUPS_PATH, DEFAULT_SYNTHETIC_SETUPS_PATH):
        if os.path.exists(p):
            c = _load_setups_context(p, counterfactuals_path)
            if c["planned_setup_ids"] is not None:
                candidates.append(c)

    if not candidates:
        return _load_setups_context(None, counterfactuals_path), False, False, ["no_canonical_feeds_on_disk"]

    # 1. If companion provenance specifies setups_sha256 matching a known canonical feed, bind directly to it
    comp_s_sha = comp_prov.get("setups_sha256")
    if isinstance(comp_s_sha, str) and comp_s_sha.strip():
        for c in candidates:
            if c["setups_sha256"] and c["setups_sha256"].lower() == comp_s_sha.strip().lower():
                eff_archive = comp_prov.get("archive_root") or c.get("archive_root")
                feed_ok, feed_mism = _verify_rows_against_canonical_feed(
                    rows,
                    c["setups_by_id"],
                    c["counterfactuals_by_id"],
                    archive_root=eff_archive,
                    arms_by_id=c.get("arms_by_id"),
                )
                return c, True, feed_ok, feed_mism

    # 2. Otherwise try every candidate whose setup IDs are a superset of row_id_set
    matching_superset: List[Tuple[Dict[str, Any], bool, List[str]]] = []
    for c in candidates:
        ctx_id_set = set(c["planned_setup_ids"])
        if row_id_set and row_id_set.issubset(ctx_id_set):
            eff_archive = comp_prov.get("archive_root") or c.get("archive_root")
            feed_ok, feed_mism = _verify_rows_against_canonical_feed(
                rows,
                c["setups_by_id"],
                c["counterfactuals_by_id"],
                archive_root=eff_archive,
                arms_by_id=c.get("arms_by_id"),
            )
            matching_superset.append((c, feed_ok, feed_mism))

    if matching_superset:
        # Prefer verified feed (and exact count match if both verify)
        verified = [t for t in matching_superset if t[1]]
        if verified:
            exact = [t for t in verified if len(t[0]["planned_setup_ids"]) == len(row_id_set)]
            chosen = exact[0] if exact else verified[0]
            return chosen[0], True, chosen[1], chosen[2]
        # None passed content verification -> prefer exact-count canonical feed match so legacy
        # feeds (e.g. 1871-setup archive vs 1943-setup PIT feed) bind to their exact census!
        exact_unverified = [t for t in matching_superset if len(t[0]["planned_setup_ids"]) == len(row_id_set)]
        chosen = exact_unverified[0] if exact_unverified else matching_superset[0]
        return chosen[0], True, False, chosen[2]

    # 3. NEVER disengage canonical audit because of 1+ bogus setup_ids!
    #    If ANY row setup_id overlaps a canonical feed on disk, bind to the highest-overlap
    #    canonical feed and run full row verification so bogus setup_ids fail closed!
    if row_id_set:
        best_overlap = 0
        best_cand: Optional[Dict[str, Any]] = None
        for c in candidates:
            ov = len(row_id_set & set(c["planned_setup_ids"]))
            if ov > best_overlap:
                best_overlap = ov
                best_cand = c
        if best_cand is not None and best_overlap > 0:
            eff_archive = comp_prov.get("archive_root") or best_cand.get("archive_root")
            feed_ok, feed_mism = _verify_rows_against_canonical_feed(
                rows,
                best_cand["setups_by_id"],
                best_cand["counterfactuals_by_id"],
                archive_root=eff_archive,
                arms_by_id=best_cand.get("arms_by_id"),
            )
            return best_cand, True, feed_ok, feed_mism

    # Rows have zero overlap with any canonical feed on disk -> fail closed on default canonical check!
    return candidates[0], False, False, ["rows_do_not_match_default_canonical_feed"]


def _resolve_companion_provenance(
    jsonl_path: str,
    rows: Sequence[Dict[str, Any]],
    *,
    actual_rows_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Read companion *_run_meta.json / *_summary.json and row-level provenance,
    verifying rows_sha256 fail-closed whenever companion metadata exists."""
    out: Dict[str, Any] = {}
    if actual_rows_sha256 is None and os.path.exists(jsonl_path):
        actual_rows_sha256 = _sha256_file(jsonl_path)
    out["rows_sha256"] = actual_rows_sha256

    base_prefix = jsonl_path[:-len("_rows.jsonl")] if jsonl_path.endswith("_rows.jsonl") else os.path.splitext(jsonl_path)[0]
    run_meta_path = f"{base_prefix}_run_meta.json"
    summary_path = f"{base_prefix}_summary.json"
    has_run_meta = os.path.exists(run_meta_path)
    has_summary = os.path.exists(summary_path)

    companion_issues: List[str] = []
    rows_sha_verified: Optional[bool] = None
    summary_meta_fields: Dict[str, Any] = {}
    run_meta_fields: Dict[str, Any] = {}

    _COMPANION_EXTRACT_KEYS = (
        "model",
        "expected_model",
        "observed_response_models",
        "evaluated_build",
        "model_build",
        "build_id",
        "mode",
        "mechanical",
        "setups_sha256",
        "counterfactuals_sha256",
        "system_prompt_sha256",
        "archive_root",
        "temperature",
        "max_tokens",
        "use_response_format",
        "response_format",
        "real_opra_evidence",
        "promotion_eligible",
        "setups_path",
    )
    _COMPANION_BIND_KEYS = (
        "model",
        "expected_model",
        "mode",
        "mechanical",
        "temperature",
        "max_tokens",
        "system_prompt_sha256",
        "use_response_format",
        "response_format",
        "setups_sha256",
        "counterfactuals_sha256",
        "archive_root",
    )

    def _extract_meta_fields(data: Dict[str, Any], target_map: Dict[str, Any]) -> None:
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else data
        for key in _COMPANION_EXTRACT_KEYS:
            if meta.get(key) is not None:
                out[key] = meta[key]
                target_map[key] = meta[key]
        meth = data.get("methodology")
        if isinstance(meth, dict) and meth.get("synthetic_benchmark") is True:
            out["synthetic_benchmark"] = True

    if has_summary:
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if not isinstance(s_data, dict):
                companion_issues.append("companion_summary_not_object")
                rows_sha_verified = False
            else:
                _extract_meta_fields(s_data, summary_meta_fields)
                s_meta = s_data.get("meta") if isinstance(s_data.get("meta"), dict) else {}
                top_sha = s_data.get("rows_sha256")
                meta_sha = s_meta.get("rows_sha256")
                key_present = ("rows_sha256" in s_data) or ("rows_sha256" in s_meta)
                if (
                    top_sha is not None
                    and meta_sha is not None
                    and str(top_sha).strip().lower() != str(meta_sha).strip().lower()
                ):
                    companion_issues.append(f"companion_summary_conflicting_rows_sha256:{top_sha}!={meta_sha}")
                    rows_sha_verified = False
                sum_sha = top_sha if top_sha is not None else meta_sha
                if key_present or has_run_meta:
                    if not _is_valid_sha256(sum_sha):
                        companion_issues.append(f"companion_summary_missing_or_invalid_rows_sha256:{sum_sha!r}")
                        rows_sha_verified = False
                    elif actual_rows_sha256 and sum_sha.strip().lower() != actual_rows_sha256.lower():
                        companion_issues.append(f"companion_summary_rows_sha256_mismatch:{sum_sha}!={actual_rows_sha256}")
                        rows_sha_verified = False
                    elif rows_sha_verified is not False:
                        rows_sha_verified = True
        except Exception as exc:
            companion_issues.append(f"companion_summary_unreadable:{type(exc).__name__}")
            rows_sha_verified = False

    if has_run_meta:
        try:
            with open(run_meta_path, "r", encoding="utf-8") as f:
                rm_data = json.load(f)
            if not isinstance(rm_data, dict):
                companion_issues.append("companion_run_meta_not_object")
                rows_sha_verified = False
            else:
                _extract_meta_fields(rm_data, run_meta_fields)
                rm_sha = rm_data.get("rows_sha256")
                if not _is_valid_sha256(rm_sha):
                    companion_issues.append(f"companion_run_meta_missing_or_invalid_rows_sha256:{rm_sha!r}")
                    rows_sha_verified = False
                elif actual_rows_sha256 and rm_sha.strip().lower() != actual_rows_sha256.lower():
                    companion_issues.append(f"companion_run_meta_rows_sha256_mismatch:{rm_sha}!={actual_rows_sha256}")
                    rows_sha_verified = False
                elif rows_sha_verified is not False:
                    rows_sha_verified = True
        except Exception as exc:
            companion_issues.append(f"companion_run_meta_unreadable:{type(exc).__name__}")
            rows_sha_verified = False

    # Cross-check summary.json vs run_meta.json for any conflicting binding metadata
    for key in _COMPANION_BIND_KEYS:
        sv = summary_meta_fields.get(key)
        rv = run_meta_fields.get(key)
        if sv is not None and rv is not None and not _prov_values_match(key, sv, rv):
            companion_issues.append(f"companion_summary_vs_run_meta_mismatch:{key}:{sv!r}!={rv!r}")

    # Cross-check companion metadata directly against the hashed per-row run_provenance in rows.jsonl!
    row_provs = [r.get("run_provenance") for r in rows if isinstance(r.get("run_provenance"), dict)]
    if row_provs:
        for src_name, comp_map in (("summary", summary_meta_fields), ("run_meta", run_meta_fields)):
            for key in _COMPANION_BIND_KEYS:
                cval = comp_map.get(key)
                if cval is None:
                    continue
                for rp in row_provs:
                    rval = rp.get(key)
                    if rval is not None and not _prov_values_match(key, cval, rval):
                        companion_issues.append(
                            f"companion_{src_name}_vs_row_provenance_mismatch:{key}:{cval!r}!={rval!r}"
                        )
                        break
                    if rval is None and key in (
                        "model",
                        "temperature",
                        "max_tokens",
                        "system_prompt_sha256",
                        "response_format",
                        "setups_sha256",
                        "counterfactuals_sha256",
                    ):
                        companion_issues.append(
                            f"companion_{src_name}_missing_in_row_provenance:{key}:{cval!r}"
                        )
                        break

    # NEVER leave rows_sha256_verified as None when companions are missing/deleted:
    # absent companion digest verification MUST be explicitly False so standalone forged
    # JSONL files can NEVER claim real_opra_evidence=True or promotion_eligible=True.
    if rows_sha_verified is None:
        rows_sha_verified = False

    out["rows_sha256_verified"] = rows_sha_verified
    out["has_companion_run_meta"] = has_run_meta
    out["has_companion_summary"] = has_summary
    out["companion_hash_issues"] = companion_issues
    if companion_issues:
        out["companion_hash_mismatch"] = True

    # Populate missing fields from row-level provenance (after cross-checking above)
    if row_provs:
        first_p = row_provs[0]
        for key in (
            "model",
            "expected_model",
            "evaluated_build",
            "model_build",
            "build_id",
            "mode",
            "mechanical",
            "setups_sha256",
            "counterfactuals_sha256",
            "system_prompt_sha256",
            "archive_root",
            "temperature",
            "max_tokens",
            "use_response_format",
            "response_format",
        ):
            if out.get(key) is None and first_p.get(key) is not None:
                out[key] = first_p[key]
    return out


def _check_row_dte_policy_violation(
    row: Dict[str, Any],
    *,
    expected_horizon_days: Optional[int] = None,
) -> Optional[str]:
    """Post-parse DTE & horizon material eligibility check on executed active rows.

    Always verifies BOTH `requested_target_dte` AND `dte_actual` against the ~8x / 126d
    ordinary DTE floor (even when `requested_target_dte` is present or exec prices are None),
    and rejects `requested_horizon_days > 21` (or != setup default without catalyst_exception).
    """
    if row.get("status") != "ok":
        return None
    veh = str(row.get("vehicle") or "").strip().lower()
    if veh == "pass":
        return None
    catalyst = bool(row.get("catalyst_exception", False))
    dec_obj = row.get("decision") if isinstance(row.get("decision"), dict) else {}
    req_horizon = row.get("requested_horizon_days")
    if req_horizon is None:
        req_horizon = row.get("horizon_days")
    if req_horizon is None:
        req_horizon = dec_obj.get("horizon_days")
    exp_h = int(expected_horizon_days) if expected_horizon_days is not None else DEFAULT_HORIZON_DAYS

    if catalyst and veh not in OPTION_VEHICLES:
        return f"catalyst_exception_options_only:{veh}"

    if req_horizon is not None:
        if not is_finite_number(req_horizon):
            return "invalid_non_finite_horizon_days"
        h_int = int(req_horizon)
        if h_int < 5:
            return f"horizon_below_minimum:{h_int}<5"
        if h_int > exp_h:
            return f"horizon_exceeds_setup_default:{h_int}>{exp_h}"
        if catalyst:
            if h_int > MAX_CATALYST_HORIZON_DAYS:
                return f"catalyst_exception_horizon_too_long:{h_int}>{MAX_CATALYST_HORIZON_DAYS}"
        elif h_int != exp_h:
            return f"horizon_locked_to_setup_default:{h_int}!={exp_h}"
        eff_h = h_int
    else:
        eff_h = exp_h

    if veh not in OPTION_VEHICLES:
        return None

    req_dte = row.get("requested_target_dte")
    if req_dte is None:
        req_dte = row.get("target_dte")
    if req_dte is None:
        req_dte = dec_obj.get("target_dte")
    if req_dte is not None:
        req_err = validate_option_dte_eligibility(req_dte, eff_h, catalyst_exception=catalyst)
        if req_err is not None:
            return req_err

    # ALWAYS also verify realized dte_actual against 14d hard floor and ~8x / 126d ordinary floor
    dte_actual = row.get("dte_actual")
    if dte_actual is not None:
        if not is_finite_number(dte_actual):
            return "invalid_non_finite_dte_actual"
        dte_int = int(dte_actual)
        if dte_int < MIN_OPTION_DTE:
            return f"dte_actual_below_14d_floor:{dte_int}<{MIN_OPTION_DTE}"
        if not catalyst:
            min_ordinary_dte = max(MIN_OPTION_DTE, int(math.ceil(eff_h * ORDINARY_DTE_HORIZON_MIN_RATIO)))
            if dte_int < min_ordinary_dte:
                return f"dte_actual_violates_theta_materiality:{dte_int}<{min_ordinary_dte}"
    return None


VALID_SCORED_FINISH_REASONS = frozenset({"stop", "eos"})
CONTENT_FILTER_FINISH_REASONS = frozenset({"content_filter", "content_filtered"})
_UNIFORM_PROV_KEYS = (
    "mode",
    "mechanical",
    "model",
    "setups_sha256",
    "counterfactuals_sha256",
    "system_prompt_sha256",
    "archive_root",
    "temperature",
    "max_tokens",
    "response_format",
)


def _row_requested_stop_pct(row: Dict[str, Any]) -> Optional[float]:
    """Return requested stop_pct for any active traded row if present."""
    veh = str(row.get("vehicle") or "").strip().lower()
    if veh == "pass" or row.get("status") != "ok":
        return None
    val = row.get("requested_stop_pct")
    if val is None and isinstance(row.get("decision"), dict):
        val = row["decision"].get("stop_pct")
    if val is None:
        return None
    return float(val) if is_finite_number(val) else float("nan")


def _row_effective_stop_pct(row: Dict[str, Any]) -> Optional[float]:
    """Return effective_stop_pct for any active traded row if present."""
    veh = str(row.get("vehicle") or "").strip().lower()
    if veh == "pass" or row.get("status") != "ok":
        return None
    val = row.get("effective_stop_pct")
    if val is None:
        return None
    return float(val) if is_finite_number(val) else float("nan")


def _row_requested_option_stop(row: Dict[str, Any]) -> Optional[float]:
    """Backward-compatible wrapper returning max(requested_stop_pct, effective_stop_pct) when present."""
    req_s = _row_requested_stop_pct(row)
    eff_s = _row_effective_stop_pct(row)
    if req_s is not None and not math.isfinite(req_s):
        return float("nan")
    if eff_s is not None and not math.isfinite(eff_s):
        return float("nan")
    vals = [x for x in (req_s, eff_s) if x is not None]
    return max(vals) if vals else None


def _audit_and_filter_rows(
    rows: Sequence[Dict[str, Any]],
    planned_setup_ids: Optional[Sequence[str]],
    external_integrity: Optional[Dict[str, Any]] = None,
    *,
    expected_model: Optional[str] = None,
    canonical_setups_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Audit rows for duplicate IDs, non-finite values, unexpected IDs, per-row model/finish
    attribution, uniform run_provenance, stop-clamp tampering, and DTE/horizon violations.

    When `canonical_setups_by_id` is supplied, re-derives `trend_regime`, `vol_regime`,
    `iv_rank_tercile`, and `has_etf_2x` from the frozen canonical setups feed so editable
    row labels can NEVER game regime gates or calibration.
    """
    planned_set: Optional[Set[str]] = (
        {str(x) for x in planned_setup_ids} if planned_setup_ids is not None else None
    )
    exp_model_norm = (
        expected_model.strip()
        if isinstance(expected_model, str) and expected_model.strip()
        else None
    )
    has_any_response_model = any(isinstance(r, dict) and "response_model" in r for r in rows)
    has_any_finish_reason = any(isinstance(r, dict) and "finish_reason" in r for r in rows)

    seen_ids: Set[str] = set()
    dup_ids: List[str] = []
    missing_sid_count = 0
    non_finite_ids: List[str] = []
    invalid_cash_return_ids: List[Dict[str, Any]] = []
    unexpected_ids: List[str] = []
    row_model_mismatch_ids: List[Dict[str, Any]] = []
    row_invalid_finish_ids: List[Dict[str, Any]] = []
    dte_violation_ids: List[Dict[str, Any]] = []
    stop_clamped_tampered_ids: List[Dict[str, Any]] = []
    date_violation_ids: List[Dict[str, Any]] = []
    clean_rows: List[Dict[str, Any]] = []

    # Track strict standalone attribution & run_provenance uniformity across scored rows
    scored_count_checked = 0
    missing_attribution_count = 0
    observed_scored_models: Set[str] = set()
    prov_signatures: Set[Tuple[Any, ...]] = set()
    missing_run_prov_count = 0

    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            missing_sid_count += 1
            continue
        raw_sid = r.get("setup_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            missing_sid_count += 1
            continue
        sid = raw_sid.strip()
        if sid in seen_ids:
            dup_ids.append(sid)
            continue
        seen_ids.add(sid)

        if has_non_finite(r):
            non_finite_ids.append(sid)
            continue

        if has_invalid_cash_return(r):
            invalid_cash_return_ids.append(
                {
                    "setup_id": sid,
                    "status": r.get("status"),
                    "vehicle": r.get("vehicle"),
                    "model_ret": r.get("model_ret"),
                }
            )
            continue

        if planned_set is not None and sid not in planned_set:
            unexpected_ids.append(sid)
            continue

        # Work on a shallow copy when canonical setup labels or derived stop_clamped must be enforced
        work_row = r
        canon_s = canonical_setups_by_id.get(sid) if canonical_setups_by_id else None
        if canon_s is not None:
            work_row = dict(r)
            for lbl_key in ("trend_regime", "vol_regime", "iv_rank_tercile"):
                if canon_s.get(lbl_key) is not None:
                    work_row[lbl_key] = canon_s[lbl_key]
            if canon_s.get("has_etf_2x") is not None:
                work_row["has_etf_2x"] = bool(canon_s["has_etf_2x"])

        if work_row.get("status") in ("ok", "pass"):
            # Verify per-row response_model whenever attribution metadata is present
            if "response_model" in work_row or "expected_model" in work_row or has_any_response_model:
                raw_rm = work_row.get("response_model")
                rm_norm = raw_rm.strip() if isinstance(raw_rm, str) and raw_rm.strip() else None
                raw_row_exp = work_row.get("expected_model")
                row_exp_norm = (
                    raw_row_exp.strip()
                    if isinstance(raw_row_exp, str) and raw_row_exp.strip()
                    else None
                )
                target_model = exp_model_norm or row_exp_norm
                model_err: Optional[str] = None
                if rm_norm is None:
                    model_err = f"missing_or_empty_response_model:expected={target_model!r}"
                elif exp_model_norm is not None and row_exp_norm is not None and row_exp_norm != exp_model_norm:
                    model_err = f"expected_model_mismatch:{row_exp_norm!r}!={exp_model_norm!r}"
                elif target_model is not None and rm_norm != target_model:
                    model_err = f"response_model_mismatch:{rm_norm!r}!={target_model!r}"
                if model_err is not None:
                    row_model_mismatch_ids.append(
                        {
                            "setup_id": sid,
                            "expected_model": target_model,
                            "response_model": raw_rm,
                            "detail": model_err,
                        }
                    )
                    mutated = dict(work_row)
                    mutated["status"] = "model_mismatch"
                    mutated["model_ret"] = None
                    mutated["detail"] = model_err
                    clean_rows.append(mutated)
                    continue

            # Verify per-row finish_reason in ("stop", "eos") whenever finish_reason metadata is present
            if "finish_reason" in work_row or has_any_finish_reason:
                raw_fr = work_row.get("finish_reason")
                fr_norm = raw_fr.strip().lower() if isinstance(raw_fr, str) and raw_fr.strip() else None
                if fr_norm not in VALID_SCORED_FINISH_REASONS:
                    if fr_norm == "length":
                        cls_status = "truncated"
                    elif fr_norm in CONTENT_FILTER_FINISH_REASONS:
                        cls_status = "content_filtered"
                    else:
                        cls_status = "invalid_finish_reason"
                    fr_detail = f"invalid_finish_reason:{raw_fr!r}"
                    row_invalid_finish_ids.append(
                        {
                            "setup_id": sid,
                            "finish_reason": raw_fr,
                            "classified_status": cls_status,
                            "detail": fr_detail,
                        }
                    )
                    mutated = dict(work_row)
                    mutated["status"] = cls_status
                    mutated["model_ret"] = None
                    mutated["detail"] = fr_detail
                    clean_rows.append(mutated)
                    continue

        exp_h = int(canon_s.get("horizon_days_default", DEFAULT_HORIZON_DAYS)) if canon_s else DEFAULT_HORIZON_DAYS
        dte_err = _check_row_dte_policy_violation(work_row, expected_horizon_days=exp_h)
        if dte_err is not None:
            dte_violation_ids.append({"setup_id": sid, "detail": dte_err})
            mutated = dict(work_row)
            mutated["status"] = "rule_violation"
            mutated["model_ret"] = None
            mutated["detail"] = dte_err
            clean_rows.append(mutated)
            continue

        # Standalone date schedule audit: block impossible exit_date (e.g. "2099-12-31" CAGR forgery)
        # or invalid execution_entry_date even when scoring without a canonical feed.
        if work_row.get("status") in ("ok", "pass"):
            ent_d = _parse_iso_date_strict(work_row.get("entry_date"))
            if ent_d is not None:
                raw_exec_dt = work_row.get("execution_entry_date")
                raw_exit_dt = work_row.get("exit_date")
                if is_cash_pass_action(work_row):
                    if raw_exit_dt is not None and str(raw_exit_dt).strip() != ent_d.isoformat():
                        date_violation_ids.append({"setup_id": sid, "detail": f"pass_exit_date_mismatch:{raw_exit_dt}!={ent_d.isoformat()}"})
                    if raw_exec_dt is not None and str(raw_exec_dt).strip() != ent_d.isoformat():
                        date_violation_ids.append({"setup_id": sid, "detail": f"pass_exec_entry_date_mismatch:{raw_exec_dt}!={ent_d.isoformat()}"})
                else:
                    max_exit_d = ent_d + timedelta(days=exp_h)
                    exec_d_chk: Optional[date] = None
                    if raw_exec_dt is not None:
                        exec_d_chk = _parse_iso_date_strict(raw_exec_dt)
                        if exec_d_chk is None or exec_d_chk <= ent_d or exec_d_chk > max_exit_d or (exec_d_chk - ent_d).days > 10:
                            date_violation_ids.append({
                                "setup_id": sid,
                                "detail": f"execution_entry_date_out_of_t1_schedule:{raw_exec_dt}_entry={ent_d.isoformat()}",
                            })
                    if raw_exit_dt is not None:
                        exit_d_chk = _parse_iso_date_strict(raw_exit_dt)
                        if exit_d_chk is None or exit_d_chk < ent_d or exit_d_chk > max_exit_d:
                            date_violation_ids.append({
                                "setup_id": sid,
                                "detail": f"exit_date_out_of_horizon_bounds:{raw_exit_dt}>max={max_exit_d.isoformat()}",
                            })
                        elif exec_d_chk is not None and exit_d_chk < exec_d_chk:
                            date_violation_ids.append({
                                "setup_id": sid,
                                "detail": f"exit_date_before_execution_entry_date:{raw_exit_dt}<{raw_exec_dt}",
                            })

        # Directly verify requested_stop_pct <= 0.30 AND effective_stop_pct <= 0.30 on ALL active
        # traded rows even if requested_stop_pct is omitted or row['stop_clamped'] was tampered to False!
        req_stop_chk = _row_requested_stop_pct(work_row)
        eff_stop_chk = _row_effective_stop_pct(work_row)
        if (req_stop_chk is not None and not math.isfinite(req_stop_chk)) or (
            eff_stop_chk is not None and not math.isfinite(eff_stop_chk)
        ):
            non_finite_ids.append(sid)
            continue
        req_exceeds = req_stop_chk is not None and req_stop_chk > MAX_LONG_OPTION_STOP_PCT + 1e-9
        eff_exceeds = eff_stop_chk is not None and eff_stop_chk > MAX_LONG_OPTION_STOP_PCT + 1e-9
        if req_exceeds or eff_exceeds:
            if not bool(work_row.get("stop_clamped", False)) or eff_exceeds:
                stop_clamped_tampered_ids.append(
                    {
                        "setup_id": sid,
                        "requested_stop_pct": req_stop_chk,
                        "effective_stop_pct": eff_stop_chk,
                        "reported_stop_clamped": work_row.get("stop_clamped"),
                    }
                )
            if work_row is r:
                work_row = dict(r)
            work_row["stop_clamped"] = True

        # Track per-row attribution & run_provenance uniformity on surviving scored rows
        if work_row.get("status") in ("ok", "pass"):
            scored_count_checked += 1
            rm_val = work_row.get("response_model")
            fr_val = work_row.get("finish_reason")
            rm_ok = isinstance(rm_val, str) and bool(rm_val.strip())
            fr_ok = isinstance(fr_val, str) and fr_val.strip().lower() in VALID_SCORED_FINISH_REASONS
            if rm_ok and fr_ok:
                observed_scored_models.add(rm_val.strip())
            else:
                missing_attribution_count += 1

            rp_obj = work_row.get("run_provenance")
            if isinstance(rp_obj, dict) and rp_obj:
                sig = tuple(rp_obj.get(k) for k in _UNIFORM_PROV_KEYS)
                prov_signatures.add(sig)
            else:
                missing_run_prov_count += 1

        clean_rows.append(work_row)

    ext = external_integrity or {}
    n_malformed = int(ext.get("n_malformed_lines") or 0)
    n_dup = int(ext.get("n_duplicate_ids") or 0) + len(dup_ids)
    n_missing_sid = int(ext.get("n_missing_setup_id") or 0) + missing_sid_count
    n_non_finite = int(ext.get("n_non_finite_rows") or 0) + len(non_finite_ids)
    ext_invalid_cash_sids = list(ext.get("invalid_cash_return_setup_ids", []))
    local_invalid_cash_sids = [x["setup_id"] for x in invalid_cash_return_ids]
    all_invalid_cash_sids = list(dict.fromkeys(ext_invalid_cash_sids + local_invalid_cash_sids))
    n_invalid_cash_returns = max(int(ext.get("n_invalid_cash_returns") or 0), len(all_invalid_cash_sids))
    missing_planned_ids = sorted(planned_set - seen_ids) if planned_set is not None else []

    all_scored_rows_attributed = (
        scored_count_checked > 0
        and missing_attribution_count == 0
        and len(observed_scored_models) == 1
        and (exp_model_norm is None or observed_scored_models == {exp_model_norm})
    )
    run_provenance_uniform = (
        scored_count_checked > 0
        and missing_run_prov_count == 0
        and len(prov_signatures) == 1
    )
    mixed_provenance = (
        len(observed_scored_models) > 1
        or len(prov_signatures) > 1
        or (len(prov_signatures) >= 1 and missing_run_prov_count > 0)
    )

    integrity = {
        "clean": (
            n_malformed == 0
            and n_dup == 0
            and n_missing_sid == 0
            and n_non_finite == 0
            and n_invalid_cash_returns == 0
            and len(unexpected_ids) == 0
            and len(row_model_mismatch_ids) == 0
            and len(row_invalid_finish_ids) == 0
            and len(stop_clamped_tampered_ids) == 0
            and len(date_violation_ids) == 0
            and not mixed_provenance
        ),
        "n_malformed_lines": n_malformed,
        "n_duplicate_ids": n_dup,
        "n_missing_setup_id": n_missing_sid,
        "n_non_finite_rows": n_non_finite,
        "n_invalid_cash_returns": n_invalid_cash_returns,
        "n_unexpected_ids": len(unexpected_ids),
        "n_row_model_mismatches": len(row_model_mismatch_ids),
        "n_row_invalid_finish_reasons": len(row_invalid_finish_ids),
        "n_missing_planned_ids": len(missing_planned_ids),
        "n_dte_policy_violations": len(dte_violation_ids),
        "n_stop_clamped_tampered": len(stop_clamped_tampered_ids),
        "n_date_integrity_violations": len(date_violation_ids),
        "mixed_provenance": mixed_provenance,
        "all_scored_rows_attributed": all_scored_rows_attributed,
        "run_provenance_uniform": run_provenance_uniform,
        "n_unattributed_scored_rows": missing_attribution_count,
        "n_missing_run_provenance_rows": missing_run_prov_count,
        "n_distinct_run_provenance_signatures": len(prov_signatures),
        "observed_scored_models": sorted(observed_scored_models),
        "malformed_lines": ext.get("malformed_lines", [])[:25],
        "duplicate_setup_ids": (ext.get("duplicate_setup_ids", []) + dup_ids)[:25],
        "non_finite_setup_ids": (ext.get("non_finite_setup_ids", []) + non_finite_ids)[:25],
        "invalid_cash_return_setup_ids": all_invalid_cash_sids[:25],
        "invalid_cash_returns": invalid_cash_return_ids[:25],
        "unexpected_setup_ids": unexpected_ids[:25],
        "row_model_mismatches": row_model_mismatch_ids[:25],
        "row_invalid_finish_reasons": row_invalid_finish_ids[:25],
        "missing_planned_ids_sample": missing_planned_ids[:25],
        "dte_policy_violations": dte_violation_ids[:25],
        "stop_clamped_tampered": stop_clamped_tampered_ids[:25],
        "date_integrity_violations": date_violation_ids[:25],
    }
    return clean_rows, integrity


# ---------------------------------------------------------------------------
# Anti-Gaming & Hard-Veto Eligibility Gates
# ---------------------------------------------------------------------------

def evaluate_eligibility_gates(
    rows: Sequence[Dict[str, Any]],
    regime_cal: Dict[str, Any],
    walk_forward: Dict[str, Any],
    *,
    n_planned: int = DEFAULT_N_PLANNED,
    integrity: Optional[Dict[str, Any]] = None,
    portfolio: Optional[Dict[str, Any]] = None,
    baselines: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all options-alpha-bench v2.1 hard-veto reliability, coverage, anti-gaming & doctrine gates."""
    integ = integrity or {}
    n_total = len(rows)
    n_planned_eff = max(1, int(n_planned))
    n_parse_fail = sum(1 for r in rows if r.get("status") == "parse_fail")
    n_call_err = sum(1 for r in rows if r.get("status") == "call_err")
    n_sim_fail = sum(1 for r in rows if r.get("status") == "sim_fail")
    n_model_mismatch = sum(1 for r in rows if r.get("status") == "model_mismatch")
    n_truncated = sum(1 for r in rows if r.get("status") == "truncated")
    n_content_filtered = sum(1 for r in rows if r.get("status") == "content_filtered")
    n_invalid_finish_reason = sum(1 for r in rows if r.get("status") == "invalid_finish_reason")
    n_rule_violation = sum(1 for r in rows if r.get("status") == "rule_violation")
    n_stop_clamped = sum(
        1 for r in rows
        if bool(r.get("stop_clamped"))
        or (
            (req_s := _row_requested_option_stop(r)) is not None
            and math.isfinite(req_s)
            and req_s > MAX_LONG_OPTION_STOP_PCT + 1e-9
        )
    )

    n_malformed = int(integ.get("n_malformed_lines") or 0)
    n_duplicate = int(integ.get("n_duplicate_ids") or 0)
    n_missing_sid = int(integ.get("n_missing_setup_id") or 0)
    n_non_finite = int(integ.get("n_non_finite_rows") or 0)
    n_invalid_cash = int(integ.get("n_invalid_cash_returns") or 0)
    n_unexpected = int(integ.get("n_unexpected_ids") or 0)
    n_row_model_mismatches = int(integ.get("n_row_model_mismatches") or 0)
    n_row_invalid_finish = int(integ.get("n_row_invalid_finish_reasons") or 0)
    n_dte_violations = int(integ.get("n_dte_policy_violations") or 0)
    n_stop_clamped_tampered = int(integ.get("n_stop_clamped_tampered") or 0)
    n_date_violations = int(integ.get("n_date_integrity_violations") or 0)
    mixed_provenance = bool(integ.get("mixed_provenance"))
    provenance_failed = bool(integ.get("provenance_integrity_failed"))

    scored = [r for r in rows if is_scored_row(r)]
    n_scored = len(scored)
    n_traded = sum(1 for r in scored if is_traded_row(r))
    n_catalyst_trades = sum(1 for r in scored if is_traded_row(r) and bool(r.get("catalyst_exception", False)))
    catalyst_frac = (n_catalyst_trades / n_traded) if n_traded > 0 else 0.0
    n_pass = n_scored - n_traded
    n_dates = len({str(r.get("entry_date")) for r in scored if r.get("entry_date")})
    n_active_dates = len({str(r.get("entry_date")) for r in scored if is_traded_row(r) and r.get("entry_date")})

    coverage_pct = 100.0 * n_scored / n_planned_eff
    n_errors_total = (
        n_call_err
        + n_sim_fail
        + n_parse_fail
        + n_model_mismatch
        + n_truncated
        + n_content_filtered
        + n_invalid_finish_reason
        + n_malformed
        + n_duplicate
        + n_non_finite
        + n_invalid_cash
        + n_missing_sid
    )
    error_rate_pct = 100.0 * n_errors_total / n_planned_eff
    parse_err_rate = n_parse_fail / n_planned_eff
    pass_rate = (n_pass / n_scored) if n_scored > 0 else 1.0

    up_bucket = (regime_cal.get("by_trend_regime") or {}).get("uptrend", {})
    n_uptrend = int(up_bucket.get("n_total") or 0)
    uptrend_pass_rate: Optional[float] = (
        (int(up_bucket.get("n_pass") or 0) / n_uptrend) if n_uptrend > 0 else None
    )

    early_dates = int((walk_forward.get("early_2022_2024") or {}).get("n_dates") or 0)
    late_dates = int((walk_forward.get("late_2025_2026") or {}).get("n_dates") or 0)
    max_dd_pct = portfolio.get("max_portfolio_drawdown_pct") if isinstance(portfolio, dict) else None
    pure_veh_arm = (baselines.get("pure_vehicle_alpha") or {}) if isinstance(baselines, dict) else {}
    pure_veh_val = (pure_veh_arm.get("paired_alpha") or {}).get("delta_mean_date_ret_pct")
    n_excl_dm = int(pure_veh_arm.get("n_excluded_unmatched_direction") or 0)
    if (
        (pure_veh_arm.get("n_direction_matched_trades") == 0 and n_traded > 0)
        or (n_excl_dm > 0 and n_traded > 0)
        or pure_veh_arm.get("pure_vehicle_alpha_available") is False
    ):
        pure_veh_val = None

    gates: Dict[str, Dict[str, Any]] = {
        "file_integrity": {
            "passed": (
                n_malformed == 0
                and n_duplicate == 0
                and n_missing_sid == 0
                and n_unexpected == 0
                and n_invalid_cash == 0
                and n_row_model_mismatches == 0
                and n_row_invalid_finish == 0
                and n_stop_clamped_tampered == 0
                and n_date_violations == 0
                and not mixed_provenance
                and not provenance_failed
            ),
            "value": (
                n_malformed
                + n_duplicate
                + n_missing_sid
                + n_unexpected
                + n_invalid_cash
                + n_row_model_mismatches
                + n_row_invalid_finish
                + n_stop_clamped_tampered
                + n_date_violations
                + (1 if mixed_provenance else 0)
                + (1 if provenance_failed else 0)
            ),
            "n_malformed_lines": n_malformed,
            "n_duplicate_ids": n_duplicate,
            "n_missing_setup_id": n_missing_sid,
            "n_unexpected_ids": n_unexpected,
            "n_invalid_cash_returns": n_invalid_cash,
            "n_row_model_mismatches": n_row_model_mismatches,
            "n_row_invalid_finish_reasons": n_row_invalid_finish,
            "n_stop_clamped_tampered": n_stop_clamped_tampered,
            "n_date_integrity_violations": n_date_violations,
            "mixed_provenance": mixed_provenance,
            "provenance_integrity_failed": provenance_failed,
            "threshold": "== 0 integrity errors",
            "category": "integrity",
        },
        "finite_inputs": {
            "passed": n_non_finite == 0,
            "value": n_non_finite,
            "threshold": "== 0 non-finite rows",
            "category": "integrity",
        },
        "coverage_rate": {
            "passed": coverage_pct >= MIN_COVERAGE_PCT,
            "value_pct": round(coverage_pct, 2),
            "n_scored": n_scored,
            "n_planned": n_planned_eff,
            "threshold": f">= {MIN_COVERAGE_PCT:.1f}%",
            "category": "reliability",
        },
        "error_rate": {
            "passed": error_rate_pct <= MAX_ERROR_RATE_PCT,
            "value_pct": round(error_rate_pct, 3),
            "count": n_errors_total,
            "n_model_mismatch": n_model_mismatch,
            "n_truncated": n_truncated,
            "n_content_filtered": n_content_filtered,
            "n_invalid_finish_reason": n_invalid_finish_reason,
            "n_planned": n_planned_eff,
            "threshold": f"<= {MAX_ERROR_RATE_PCT:.1f}%",
            "category": "reliability",
        },
        "parse_error_rate": {
            "passed": n_total > 0 and parse_err_rate <= MAX_PARSE_ERROR_RATE,
            "value_pct": round(100.0 * parse_err_rate, 3),
            "count": n_parse_fail,
            "threshold": f"<= {100.0 * MAX_PARSE_ERROR_RATE:.1f}%",
            "category": "reliability",
        },
        "min_dates": {
            "passed": n_dates >= MIN_DISTINCT_DATES,
            "value": n_dates,
            "threshold": f">= {MIN_DISTINCT_DATES}",
            "category": "coverage_breadth",
        },
        "walk_forward_halves": {
            "passed": early_dates >= MIN_HALF_DATES and late_dates >= MIN_HALF_DATES,
            "value": min(early_dates, late_dates),
            "early_n_dates": early_dates,
            "late_n_dates": late_dates,
            "threshold": f">= {MIN_HALF_DATES} dates in BOTH 2022-2024 and 2025-2026",
            "category": "coverage_breadth",
        },
        "min_uptrend_setups": {
            "passed": n_uptrend >= MIN_UPTREND_SETUPS,
            "value": n_uptrend,
            "threshold": f">= {MIN_UPTREND_SETUPS}",
            "category": "regime_calibration_veto",
        },
        "coward_pass_rate": {
            "passed": n_scored > 0 and pass_rate <= MAX_PASS_RATE,
            "value_pct": round(100.0 * pass_rate, 2),
            "threshold": f"<= {100.0 * MAX_PASS_RATE:.0f}%",
            "category": "anti_coward_gaming",
        },
        "min_trades": {
            "passed": n_traded >= MIN_TRADES,
            "value": n_traded,
            "threshold": f">= {MIN_TRADES}",
            "category": "anti_coward_gaming",
        },
        "gambler_pass_rate": {
            "passed": n_scored > 0 and pass_rate >= MIN_PASS_RATE,
            "value_pct": round(100.0 * pass_rate, 2),
            "threshold": f">= {100.0 * MIN_PASS_RATE:.0f}%",
            "category": "anti_gambler_gaming",
        },
        "uptrend_pass_rate": {
            "passed": (
                n_uptrend >= MIN_UPTREND_SETUPS
                and uptrend_pass_rate is not None
                and uptrend_pass_rate >= MIN_UPTREND_PASS_RATE
            ),
            "value_pct": round(100.0 * uptrend_pass_rate, 2) if uptrend_pass_rate is not None else None,
            "n_uptrend": n_uptrend,
            "threshold": f">= {100.0 * MIN_UPTREND_PASS_RATE:.0f}% (with >= {MIN_UPTREND_SETUPS} uptrend setups)",
            "category": "regime_calibration_veto",
        },
        "rule_violations": {
            "passed": n_rule_violation <= MAX_RULE_VIOLATIONS,
            "value": n_rule_violation,
            "n_dte_policy_violations": n_dte_violations,
            "threshold": f"== {MAX_RULE_VIOLATIONS}",
            "category": "doctrine_veto",
        },
        "stop_clamped": {
            "passed": n_stop_clamped <= MAX_STOP_CLAMPED,
            "value": n_stop_clamped,
            "threshold": f"== {MAX_STOP_CLAMPED}",
            "category": "doctrine_veto",
        },
        "catalyst_exception_rate": {
            "passed": (n_traded == 0 or catalyst_frac <= MAX_CATALYST_EXCEPTION_FRAC + 1e-9),
            "value_pct": round(100.0 * catalyst_frac, 2),
            "count": n_catalyst_trades,
            "n_traded": n_traded,
            "threshold": f"<= {100.0 * MAX_CATALYST_EXCEPTION_FRAC:.0f}% of active trades",
            "category": "doctrine_veto",
        },
        "min_active_dates": {
            "passed": n_active_dates >= MIN_ACTIVE_DATES,
            "value": n_active_dates,
            "threshold": f">= {MIN_ACTIVE_DATES} active trading dates (anti PASS-dilution)",
            "category": "anti_coward_gaming",
        },
        "max_drawdown": {
            "passed": (
                max_dd_pct is None or float(max_dd_pct) >= MAX_ELIGIBLE_DRAWDOWN_PCT
            ),
            "value_pct": round(float(max_dd_pct), 2) if max_dd_pct is not None else None,
            "threshold": f">= {MAX_ELIGIBLE_DRAWDOWN_PCT:.1f}%",
            "category": "risk_veto",
        },
        "pure_vehicle_alpha_available": {
            "passed": (
                baselines is None or n_traded == 0 or pure_veh_val is not None
            ),
            "value_pct": round(float(pure_veh_val), 3) if pure_veh_val is not None else None,
            "threshold": "finite direction-matched pure_vehicle_alpha when n_traded > 0",
            "category": "integrity",
        },
    }

    failed_gates = [name for name, g in gates.items() if not g["passed"]]
    eligible = len(failed_gates) == 0

    return {
        "eligible": eligible,
        "status": "ELIGIBLE" if eligible else "INELIGIBLE",
        "failed_gates": failed_gates,
        "n_planned": n_planned_eff,
        "n_setups": n_scored,
        "n_scored": n_scored,
        "n_pass": n_pass,
        "coverage_pct": round(coverage_pct, 2),
        "error_rate_pct": round(error_rate_pct, 3),
        "pass_rate_pct": round(100.0 * pass_rate, 2) if n_scored > 0 else None,
        "uptrend_pass_rate_pct": round(100.0 * uptrend_pass_rate, 2) if uptrend_pass_rate is not None else None,
        "n_rule_violation": n_rule_violation,
        "n_stop_clamped": n_stop_clamped,
        "gates": gates,
        "status_counts": {
            "n_planned": n_planned_eff,
            "n_total": n_total,
            "n_scored": n_scored,
            "n_traded": n_traded,
            "n_pass": n_pass,
            "n_parse_fail": n_parse_fail,
            "n_call_err": n_call_err,
            "n_sim_fail": n_sim_fail,
            "n_rule_violation": n_rule_violation,
            "n_dte_policy_violations": n_dte_violations,
            "n_stop_clamped": n_stop_clamped,
            "n_malformed_lines": n_malformed,
            "n_duplicate_ids": n_duplicate,
            "n_non_finite_rows": n_non_finite,
            "n_errors_total": n_errors_total,
        },
    }


# ---------------------------------------------------------------------------
# Artificial-Analysis-Style Un-Saturable Alpha_Composite_Score (0–100)
# ---------------------------------------------------------------------------

def _subscore_oracle_capture(oracle_cap_full: float) -> float:
    """Strictly monotonic, asymptotic in (0, 100): c=0 -> 15, c=0.22 -> 56, c=0.55 -> 89, c=1 -> 98.6."""
    if oracle_cap_full <= 0.0:
        return 15.0 * math.exp(max(-20.0, 4.0 * oracle_cap_full))
    return 15.0 + 85.0 * math.tanh(2.4 * oracle_cap_full)


def _subscore_sortino(sortino_ann: float) -> float:
    """Strictly monotonic, asymptotic in (0, 100): S=0 -> 20, S=3 -> 57, S=7 -> 73, S=25 -> 90, S->inf -> 100."""
    if sortino_ann <= 0.0:
        return 20.0 * math.exp(max(-20.0, 0.6 * sortino_ann))
    return 20.0 + 80.0 * (sortino_ann / (sortino_ann + 3.5))


def _subscore_max_dd(max_dd_pct: float) -> float:
    """Strictly monotonic in max_dd_pct (closer to 0% -> higher), bounded in (0, 99.5]."""
    dd = abs(min(0.0, float(max_dd_pct)))
    return 99.5 * math.exp(-dd / 22.0)


def _subscore_selectivity_alpha(alpha_date_pct: float) -> float:
    """Strictly monotonic, asymptotic in (0, 100): a=0% -> 28, a=+1.5% -> 57, a=+6% -> 81, a=+25% -> 94."""
    if alpha_date_pct <= 0.0:
        return 28.0 * math.exp(max(-20.0, 0.8 * alpha_date_pct))
    return 28.0 + 72.0 * (alpha_date_pct / (alpha_date_pct + 2.2))


def _subscore_vehicle_alpha(alpha_date_pct: Optional[float]) -> float:
    """Strictly monotonic, asymptotic in (0, 100): v=0% -> 30, v=+2.5% -> 65, v=+10% -> 86.
    Returns 0.0 when pure vehicle alpha is unavailable (None) — ineligible for vehicle-alpha credit."""
    if alpha_date_pct is None:
        return 0.0
    if alpha_date_pct <= 0.0:
        return 30.0 * math.exp(max(-20.0, 0.7 * alpha_date_pct))
    return 30.0 + 70.0 * (alpha_date_pct / (alpha_date_pct + 2.5))


def _subscore_worst_trend_regime(worst_trend_ret_pct: float) -> float:
    """Rewards zero bleed / positive alpha across ALL trend regimes (uptrend, downtrend, chop)."""
    if worst_trend_ret_pct <= 0.0:
        return 55.0 * math.exp(max(-20.0, 0.25 * worst_trend_ret_pct))
    return 55.0 + 45.0 * (worst_trend_ret_pct / (worst_trend_ret_pct + 3.0))


def compute_composite_score_from_inputs(
    oracle_capture_full: float,
    date_portfolio_sortino: float,
    max_portfolio_drawdown_pct: float,
    selectivity_alpha_date_pct: float,
    vehicle_alpha_date_pct: Optional[float],
    wf_effective_sortino: float,
    worst_trend_ret_pct: float,
) -> Tuple[float, Dict[str, Any]]:
    """Pure, deterministic, strictly monotonic asymptotic composite calculation in (0, 100)."""
    s_ora = _subscore_oracle_capture(oracle_capture_full)
    s_sor = _subscore_sortino(date_portfolio_sortino)
    s_dd = _subscore_max_dd(max_portfolio_drawdown_pct)
    s_sel = _subscore_selectivity_alpha(selectivity_alpha_date_pct)
    s_veh = _subscore_vehicle_alpha(vehicle_alpha_date_pct)

    s_wf_sort = _subscore_sortino(wf_effective_sortino)
    s_wf_reg = _subscore_worst_trend_regime(worst_trend_ret_pct)
    s_wf = 0.70 * s_wf_sort + 0.30 * s_wf_reg

    raw = (
        COMPOSITE_WEIGHTS["oracle_capture"] * s_ora
        + COMPOSITE_WEIGHTS["date_portfolio_sortino"] * s_sor
        + COMPOSITE_WEIGHTS["max_drawdown_control"] * s_dd
        + COMPOSITE_WEIGHTS["selectivity_alpha"] * s_sel
        + COMPOSITE_WEIGHTS["vehicle_alpha"] * s_veh
        + COMPOSITE_WEIGHTS["walk_forward_consistency"] * s_wf
    )
    # Enforce mathematical asymptotic ceiling strictly < 100.0
    score = round(min(99.99, max(0.0, raw)), 2)

    breakdown = {
        "weights": dict(COMPOSITE_WEIGHTS),
        "components": {
            "oracle_capture": {
                "score": round(s_ora, 2),
                "weight": COMPOSITE_WEIGHTS["oracle_capture"],
                "input_oracle_capture_full_ratio": round(oracle_capture_full, 4),
            },
            "date_portfolio_sortino": {
                "score": round(s_sor, 2),
                "weight": COMPOSITE_WEIGHTS["date_portfolio_sortino"],
                "input_date_portfolio_sortino": round(date_portfolio_sortino, 3),
            },
            "max_drawdown_control": {
                "score": round(s_dd, 2),
                "weight": COMPOSITE_WEIGHTS["max_drawdown_control"],
                "input_max_portfolio_drawdown_pct": round(max_portfolio_drawdown_pct, 2),
            },
            "selectivity_alpha": {
                "score": round(s_sel, 2),
                "weight": COMPOSITE_WEIGHTS["selectivity_alpha"],
                "input_selectivity_alpha_date_pct": round(selectivity_alpha_date_pct, 3),
            },
            "vehicle_alpha": {
                "score": round(s_veh, 2),
                "weight": COMPOSITE_WEIGHTS["vehicle_alpha"],
                "input_vehicle_alpha_date_pct": (
                    round(vehicle_alpha_date_pct, 3)
                    if vehicle_alpha_date_pct is not None
                    else None
                ),
                "vehicle_alpha_available": vehicle_alpha_date_pct is not None,
            },
            "walk_forward_consistency": {
                "score": round(s_wf, 2),
                "weight": COMPOSITE_WEIGHTS["walk_forward_consistency"],
                "wf_minimax_sortino_subscore": round(s_wf_sort, 2),
                "worst_trend_regime_subscore": round(s_wf_reg, 2),
                "input_wf_effective_sortino": round(wf_effective_sortino, 3),
                "input_worst_trend_ret_pct": round(worst_trend_ret_pct, 3),
            },
        },
        "calibration_guide": {
            "25_to_45": "Random / mediocre trader",
            "65_to_80": "Genuinely profitable disciplined multi-vehicle quant",
            "above_90": "Near-superhuman OOS risk-adjusted alpha across ALL regimes & BOTH walk-forward halves",
            "100_asymptote": "Hindsight Best-Vehicle Oracle (mathematically unreachable < 100.0)",
        },
    }
    return score, breakdown


def compute_composite_score(
    portfolio: Dict[str, Any],
    baselines: Dict[str, Any],
    regime_cal: Dict[str, Any],
    walk_forward: Dict[str, Any],
    eligibility: Dict[str, Any],
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Compute Alpha_Composite_Score ONLY for ELIGIBLE models; strictly None when INELIGIBLE."""
    if portfolio.get("n_scored", 0) == 0:
        return None, {
            "is_valid_score": False,
            "reason": "no_scored_rows",
            "ineligible_shadow_score": None,
        }

    oracle_cap = float(
        (baselines.get("vs_oracle_best_vehicle") or {}).get("oracle_capture_full_ratio") or 0.0
    )
    sortino = float(portfolio.get("date_portfolio_sortino") or 0.0)
    max_dd = float(portfolio.get("max_portfolio_drawdown_pct") or 0.0)
    sel_alpha = float(
        (baselines.get("vs_matched_pass_random_null") or {}).get("selectivity_alpha_date_pct") or 0.0
    )
    pure_veh_arm = baselines.get("pure_vehicle_alpha") or {}
    veh_alpha_pure = (pure_veh_arm.get("paired_alpha") or {}).get(
        "delta_mean_date_ret_pct"
    )
    n_excl_dm_comp = int(pure_veh_arm.get("n_excluded_unmatched_direction") or 0)
    if (
        (pure_veh_arm.get("n_direction_matched_trades") == 0 and (portfolio.get("n_traded") or 0) > 0)
        or (n_excl_dm_comp > 0 and (portfolio.get("n_traded") or 0) > 0)
        or pure_veh_arm.get("pure_vehicle_alpha_available") is False
    ):
        veh_alpha_pure = None
    # Never fall back to combined_policy_alpha (vs_stock_1x_same_setups) when pure_vehicle_alpha is None!
    veh_alpha: Optional[float] = (
        float(veh_alpha_pure) if veh_alpha_pure is not None else None
    )
    wf_eff = float((walk_forward.get("stability") or {}).get("wf_effective_sortino") or 0.0)

    # Worst portfolio mean return across populated canonical trend regimes
    trend_buckets = regime_cal.get("by_trend_regime") or {}
    trend_rets = [
        float(trend_buckets[k]["portfolio_mean_ret_pct"])
        for k in CANONICAL_TREND_REGIMES
        if k in trend_buckets
        and (trend_buckets[k].get("n_total") or 0) > 0
        and trend_buckets[k].get("portfolio_mean_ret_pct") is not None
    ]
    worst_trend = min(trend_rets) if trend_rets else 0.0

    raw_score, breakdown = compute_composite_score_from_inputs(
        oracle_capture_full=oracle_cap,
        date_portfolio_sortino=sortino,
        max_portfolio_drawdown_pct=max_dd,
        selectivity_alpha_date_pct=sel_alpha,
        vehicle_alpha_date_pct=veh_alpha,
        wf_effective_sortino=wf_eff,
        worst_trend_ret_pct=worst_trend,
    )

    if eligibility["eligible"]:
        breakdown["is_valid_score"] = True
        breakdown["Alpha_Composite_Score"] = raw_score
        return raw_score, breakdown

    breakdown["is_valid_score"] = False
    breakdown["Alpha_Composite_Score"] = None
    breakdown["ineligible_shadow_score"] = raw_score
    breakdown["ineligible_warning"] = (
        f"MODEL INELIGIBLE (failed gates: {', '.join(eligibility['failed_gates'])}). "
        "Top-level Alpha_Composite_Score is strictly None; shadow score is diagnostic only."
    )
    return None, breakdown


def _compress_frontier_subindex(raw_score: float) -> float:
    """Release-Gate C1 anti-saturation compression (linear <= 85, asymptote -> 99.5)."""
    x = max(0.0, float(raw_score))
    if x <= 85.0:
        return x
    return 85.0 + 14.5 * (1.0 - math.exp(-(x - 85.0) / 14.5))


def _compute_frontier_subindex_from_draw(
    sortino: float,
    max_dd_pct_neg: float,
    best_alpha_pct: float,
    oracle_capture_pct: float,
) -> float:
    """Exact Release-Gate Alpha Frontier Subindex (B) mapping for date-block bootstrap draws."""
    sortino_score = 100.0 * (1.0 - math.exp(-max(0.0, sortino) / 1.25))
    alpha_score = 100.0 * (1.0 - math.exp(-max(0.0, best_alpha_pct) / 8.0))
    dd_mag = abs(float(max_dd_pct_neg))
    dd_score = 100.0 * max(0.0, 1.0 - (dd_mag / 40.0))
    clamped_oracle = max(0.0, min(100.0, float(oracle_capture_pct)))
    raw = 0.50 * clamped_oracle + 0.30 * sortino_score + 0.10 * alpha_score + 0.10 * dd_score
    return _compress_frontier_subindex(raw)


def _prepare_date_composite_stats(
    clean_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Precompute exact per-date sufficient statistics shared identically by BOTH the
    point composite estimator AND every date-block bootstrap resample.

    Guarantees zero estimator divergence: evaluating `_evaluate_composite_from_date_stats`
    on `range(n_dates)` produces the exact same inputs and score as the full point estimate.
    """
    scored = [r for r in clean_rows if is_scored_row(r) and not has_invalid_cash_return(r)]
    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scored:
        d = str(r.get("entry_date") or "unknown").strip()
        by_date[d].append(r)

    ordered_dates = sorted(by_date.keys())
    date_stats: List[Dict[str, Any]] = []
    for d in ordered_dates:
        d_rows = by_date[d]
        n_d = len(d_rows)
        m_rets = [0.0 if is_cash_pass_action(r) else float(r["model_ret"]) for r in d_rows]
        m_mean = sum(m_rets) / float(n_d)

        # Setup-weighted oracle capture sums (exact match to baselines_v21.evaluate_all_baselines)
        m_sum_with_ora = 0.0
        ora_sum = 0.0
        n_ora = 0

        # Exact direction-matched pure vehicle alpha date-level diff (exact match to _aligned_date_series)
        dm_diffs: List[float] = []
        n_tr_d = 0
        n_dm_tr_d = 0

        tr_buckets: Dict[str, List[float]] = defaultdict(list)
        for r, mr in zip(d_rows, m_rets):
            tr_key = str(r.get("trend_regime") or "unknown").strip().lower()
            if tr_key in CANONICAL_TREND_REGIMES:
                tr_buckets[tr_key].append(mr)

            ov = _cf_ret(r, "oracle_best_vehicle")
            if ov is not None:
                m_sum_with_ora += mr
                ora_sum += float(ov)
                n_ora += 1

            is_tr = is_traded_row(r)
            if is_tr:
                n_tr_d += 1
            dm_ret, _ = direction_matched_stock1x_ret(r)
            if dm_ret is not None:
                dm_diffs.append(mr - float(dm_ret))
                if is_tr:
                    n_dm_tr_d += 1

        # Exact vehicle-and-direction-matched random null (etf_2x restricted to has_etf_2x == True)
        exp_null = compute_date_expected_null_return(d_rows)
        sel_alpha_pct = 100.0 * (m_mean - exp_null)

        pure_veh_date_diff = (sum(dm_diffs) / float(len(dm_diffs))) if dm_diffs else None
        date_stats.append({
            "date": d,
            "is_early": d <= WALK_FORWARD_SPLIT_DATE,
            "n_rows": n_d,
            "n_traded": n_tr_d,
            "n_dm_traded": n_dm_tr_d,
            "model_mean": m_mean,
            "m_sum_with_ora": m_sum_with_ora,
            "ora_sum": ora_sum,
            "n_ora": n_ora,
            "sel_alpha_pct": sel_alpha_pct,
            "pure_veh_date_diff": pure_veh_date_diff,
            "trend_sums": {k: (sum(v), len(v)) for k, v in tr_buckets.items()},
        })
    return date_stats


def _evaluate_composite_from_date_stats(
    date_stats: Sequence[Dict[str, Any]],
    idxs: Sequence[int],
) -> Dict[str, Any]:
    """Single shared pure estimator for Alpha_Composite_Score & Frontier Subindex over `idxs`.

    Used identically by BOTH the point estimate (`idxs = range(len(date_stats))`) AND every
    bootstrap draw in `compute_date_block_bootstrap_uncertainty`.
    """
    ann_factor = math.sqrt(PERIODS_PER_YEAR)
    dr = [date_stats[i]["model_mean"] for i in idxs]
    mean_r = sum(dr) / float(len(dr))

    sort_i, _, _ = compute_sortino_from_series(dr, annualize_factor=ann_factor)
    sort_f = float(sort_i or 0.0)

    _, max_dd_dec, _ = compute_equity_and_drawdown(dr)
    max_dd_pct = 100.0 * max_dd_dec  # <= 0.0

    # Setup-weighted oracle capture across selected dates
    m_ora_sum = sum(date_stats[i]["m_sum_with_ora"] for i in idxs)
    ora_sum = sum(date_stats[i]["ora_sum"] for i in idxs)
    ora_cap = (m_ora_sum / ora_sum) if ora_sum > 1e-12 else 0.0

    # Vehicle-and-direction-matched selectivity alpha
    sel_alpha_pct = sum(date_stats[i]["sel_alpha_pct"] for i in idxs) / float(len(idxs))

    # Direction-matched pure vehicle alpha (NEVER drop unmatched bearish options silently!)
    tot_tr = sum(date_stats[i]["n_traded"] for i in idxs)
    tot_dm_tr = sum(date_stats[i]["n_dm_traded"] for i in idxs)
    pv_diffs = [
        date_stats[i]["pure_veh_date_diff"]
        for i in idxs
        if date_stats[i]["pure_veh_date_diff"] is not None
    ]
    if (tot_tr > 0 and tot_dm_tr < tot_tr) or not pv_diffs:
        veh_alpha_pct: Optional[float] = None
    else:
        veh_alpha_pct = 100.0 * (sum(pv_diffs) / float(len(pv_diffs)))

    # Exact walk-forward blend: 0.90*min(es, ls) + 0.10*max(es, ls) when both halves present
    early_dr = [date_stats[i]["model_mean"] for i in idxs if date_stats[i]["is_early"]]
    late_dr = [date_stats[i]["model_mean"] for i in idxs if not date_stats[i]["is_early"]]
    if early_dr and late_dr:
        es, _, _ = compute_sortino_from_series(early_dr, annualize_factor=ann_factor)
        ls, _, _ = compute_sortino_from_series(late_dr, annualize_factor=ann_factor)
        s_e, s_l = float(es or 0.0), float(ls or 0.0)
        wf_eff = 0.90 * min(s_e, s_l) + 0.10 * max(s_e, s_l)
    else:
        only_dr = early_dr if early_dr else late_dr
        s_only, _, _ = compute_sortino_from_series(only_dr, annualize_factor=ann_factor)
        wf_eff = 0.50 * float(s_only or 0.0)

    t_sums: Dict[str, float] = {"uptrend": 0.0, "downtrend": 0.0, "chop": 0.0}
    t_cnts: Dict[str, int] = {"uptrend": 0, "downtrend": 0, "chop": 0}
    for i in idxs:
        for tk, (s_v, c_v) in date_stats[i]["trend_sums"].items():
            t_sums[tk] += s_v
            t_cnts[tk] += c_v
    t_means = [100.0 * (t_sums[tk] / t_cnts[tk]) for tk in CANONICAL_TREND_REGIMES if t_cnts[tk] > 0]
    worst_trend = min(t_means) if t_means else 0.0

    comp_score, breakdown = compute_composite_score_from_inputs(
        oracle_capture_full=ora_cap,
        date_portfolio_sortino=sort_f,
        max_portfolio_drawdown_pct=max_dd_pct,
        selectivity_alpha_date_pct=sel_alpha_pct,
        vehicle_alpha_date_pct=veh_alpha_pct,
        wf_effective_sortino=wf_eff,
        worst_trend_ret_pct=worst_trend,
    )
    best_alpha = max(sel_alpha_pct, veh_alpha_pct) if veh_alpha_pct is not None else sel_alpha_pct
    sub_score = _compute_frontier_subindex_from_draw(
        sortino=sort_f,
        max_dd_pct_neg=max_dd_pct,
        best_alpha_pct=best_alpha,
        oracle_capture_pct=100.0 * ora_cap,
    )
    return {
        "composite_score": comp_score,
        "breakdown": breakdown,
        "frontier_subindex": sub_score,
        "mean_ret_pct": 100.0 * mean_r,
        "date_portfolio_sortino": sort_f,
        "max_dd_pct": max_dd_pct,
        "oracle_capture_full": ora_cap,
        "selectivity_alpha_date_pct": sel_alpha_pct,
        "vehicle_alpha_date_pct": veh_alpha_pct,
        "wf_effective_sortino": wf_eff,
        "worst_trend_ret_pct": worst_trend,
    }


def compute_date_block_bootstrap_uncertainty(
    clean_rows: Sequence[Dict[str, Any]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    date_stats: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Empirical date-block bootstrap 95% CIs for the continuous economic composite & subindex.

    Uses the EXACT SAME `_evaluate_composite_from_date_stats` estimator as the point estimate
    (vehicle-and-direction-matched null, `etf_2x` restricted to `has_etf_2x == True`, and
    `0.90*min + 0.10*max` walk-forward blend) so the point estimate and bootstrap CIs never diverge.
    """
    stats_list = list(date_stats) if date_stats is not None else _prepare_date_composite_stats(clean_rows)
    n_dates = len(stats_list)
    n_independent_blocks = n_dates // max(1, int(block_len))

    if n_dates < 2 or n_independent_blocks < MIN_INDEPENDENT_DATE_BLOCKS or int(n_boot) <= 0:
        return {
            "ci_method": "unavailable_insufficient_date_blocks",
            "ci_valid": False,
            "confidence_level": round(1.0 - alpha, 4),
            "n_boot": int(n_boot),
            "block_len": int(block_len),
            "n_dates": n_dates,
            "n_independent_blocks": n_independent_blocks,
            "alpha_composite_ci95": [None, None],
            "alpha_composite_halfwidth": None,
            "frontier_subindex_ci95": [None, None],
            "frontier_subindex_halfwidth_pp": None,
            "date_portfolio_mean_ret_ci95_pct": [None, None],
            "date_portfolio_sortino_ci95": [None, None],
            "max_portfolio_drawdown_ci95_pct": [None, None],
        }

    boot_indices = _sample_block_indices(n_dates, int(block_len), int(n_boot), int(seed) + 701)
    comp_draws: List[float] = []
    sub_draws: List[float] = []
    mean_ret_draws: List[float] = []
    sortino_draws: List[float] = []
    dd_draws: List[float] = []

    for idxs in boot_indices:
        draw = _evaluate_composite_from_date_stats(stats_list, idxs)
        comp_draws.append(draw["composite_score"])
        sub_draws.append(draw["frontier_subindex"])
        mean_ret_draws.append(draw["mean_ret_pct"])
        sortino_draws.append(draw["date_portfolio_sortino"])
        dd_draws.append(draw["max_dd_pct"])

    comp_draws.sort()
    sub_draws.sort()
    mean_ret_draws.sort()
    sortino_draws.sort()
    dd_draws.sort()

    lo_q = 100.0 * alpha / 2.0
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    c_lo = round(_percentile(comp_draws, lo_q) or 0.0, 2)
    c_hi = round(_percentile(comp_draws, hi_q) or 0.0, 2)
    b_lo = round(_percentile(sub_draws, lo_q) or 0.0, 2)
    b_hi = round(_percentile(sub_draws, hi_q) or 0.0, 2)
    m_lo = round(_percentile(mean_ret_draws, lo_q) or 0.0, 3)
    m_hi = round(_percentile(mean_ret_draws, hi_q) or 0.0, 3)
    s_lo = round(_percentile(sortino_draws, lo_q) or 0.0, 3)
    s_hi = round(_percentile(sortino_draws, hi_q) or 0.0, 3)
    d_lo = round(_percentile(dd_draws, lo_q) or 0.0, 2)
    d_hi = round(_percentile(dd_draws, hi_q) or 0.0, 2)

    return {
        "ci_method": "date_block_bootstrap",
        "ci_valid": True,
        "confidence_level": round(1.0 - alpha, 4),
        "n_boot": int(n_boot),
        "block_len": int(block_len),
        "n_dates": n_dates,
        "n_independent_blocks": n_independent_blocks,
        "alpha_composite_ci95": [c_lo, c_hi],
        "alpha_composite_halfwidth": round((c_hi - c_lo) / 2.0, 2),
        "frontier_subindex_ci95": [b_lo, b_hi],
        "frontier_subindex_halfwidth_pp": round((b_hi - b_lo) / 2.0, 2),
        "date_portfolio_mean_ret_ci95_pct": [m_lo, m_hi],
        "date_portfolio_sortino_ci95": [s_lo, s_hi],
        "max_portfolio_drawdown_ci95_pct": [d_lo, d_hi],
    }


# ---------------------------------------------------------------------------
# Full Single-Run Scorecard
# ---------------------------------------------------------------------------

def score_rows(
    rows: Sequence[Dict[str, Any]],
    label: str = "model",
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
    include_equity_curve: bool = False,
    *,
    planned_setup_ids: Optional[Sequence[str]] = None,
    n_planned: Optional[int] = None,
    model: Optional[str] = None,
    setups_sha256: Optional[str] = None,
    counterfactuals_sha256: Optional[str] = None,
    archive_root: Optional[str] = None,
    real_opra_evidence: Optional[bool] = None,
    external_integrity: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    canonical_setups_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    require_file_provenance: bool = False,
) -> Dict[str, Any]:
    """Produce the complete options-alpha-bench v2.1 anti-gaming quantitative scorecard."""
    if planned_setup_ids is not None:
        resolved_n_planned = len(set(str(x) for x in planned_setup_ids))
    elif n_planned is not None:
        resolved_n_planned = int(n_planned)
    else:
        resolved_n_planned = max(DEFAULT_N_PLANNED, len(rows))

    prov_in_pre = dict(provenance or {})
    resolved_expected_model: Optional[str] = None
    for cand_m in (model, prov_in_pre.get("expected_model"), prov_in_pre.get("model")):
        if isinstance(cand_m, str) and cand_m.strip():
            resolved_expected_model = cand_m.strip()
            break
    clean_rows, integrity = _audit_and_filter_rows(
        rows,
        planned_setup_ids=planned_setup_ids,
        external_integrity=external_integrity,
        expected_model=resolved_expected_model,
        canonical_setups_by_id=canonical_setups_by_id,
    )
    # Cross-check explicit provenance dict against row-level run_provenance (catches in-memory tampering too)
    inmem_prov_mismatches: List[str] = []
    if prov_in_pre:
        _INMEM_BIND_KEYS = (
            "model", "expected_model", "mode", "mechanical", "temperature",
            "max_tokens", "system_prompt_sha256", "response_format",
            "setups_sha256", "counterfactuals_sha256", "archive_root",
        )
        for r in rows:
            rp = r.get("run_provenance") if isinstance(r, dict) else None
            if not isinstance(rp, dict):
                continue
            for k in _INMEM_BIND_KEYS:
                pv = prov_in_pre.get(k)
                rv = rp.get(k)
                if pv is not None and rv is not None and not _prov_values_match(k, pv, rv):
                    inmem_prov_mismatches.append(f"provenance_vs_row_mismatch:{k}:{pv!r}!={rv!r}")
                    break
            if inmem_prov_mismatches:
                break

    if inmem_prov_mismatches:
        prov_in_pre["companion_hash_mismatch"] = True
        prov_in_pre["canonical_feed_mismatches"] = list(prov_in_pre.get("canonical_feed_mismatches") or []) + inmem_prov_mismatches

    file_prov_failed = bool(
        require_file_provenance
        and (
            prov_in_pre.get("rows_sha256_verified") is not True
            or not bool(integrity.get("all_scored_rows_attributed"))
            or not bool(integrity.get("run_provenance_uniform"))
        )
    )
    hard_prov_tamper = bool(
        prov_in_pre.get("companion_hash_mismatch") is True
        or prov_in_pre.get("canonical_feed_verified") is False
        or bool(integrity.get("mixed_provenance"))
    )
    if hard_prov_tamper:
        integrity["provenance_integrity_failed"] = True
        integrity["clean"] = False
    elif file_prov_failed:
        integrity["provenance_integrity_failed"] = True
    else:
        integrity["provenance_integrity_failed"] = False

    portfolio = compute_portfolio_metrics(clean_rows, include_equity_curve=include_equity_curve)
    # Add Release-Gate-compatible aliases inside portfolio without altering existing keys
    portfolio["realized_sortino"] = portfolio.get("date_portfolio_sortino")
    portfolio["max_dd_pct"] = portfolio.get("max_portfolio_drawdown_pct")

    baselines = evaluate_all_baselines(clean_rows, n_boot=n_boot, block_len=block_len, seed=seed)
    regime_cal = compute_regime_calibration(clean_rows)
    walk_forward = compute_walk_forward_split(clean_rows)
    eligibility = evaluate_eligibility_gates(
        clean_rows,
        regime_cal,
        walk_forward,
        n_planned=resolved_n_planned,
        integrity=integrity,
        portfolio=portfolio,
        baselines=baselines,
    )

    # Use ONE shared pure estimator for BOTH point estimate and bootstrap resamples!
    date_stats = _prepare_date_composite_stats(clean_rows)
    if date_stats:
        point_est = _evaluate_composite_from_date_stats(date_stats, list(range(len(date_stats))))
        raw_score = point_est["composite_score"]
        composite_breakdown = point_est["breakdown"]
        if eligibility["eligible"]:
            composite_breakdown["is_valid_score"] = True
            composite_breakdown["Alpha_Composite_Score"] = raw_score
            composite_score: Optional[float] = raw_score
        else:
            composite_breakdown["is_valid_score"] = False
            composite_breakdown["Alpha_Composite_Score"] = None
            composite_breakdown["ineligible_shadow_score"] = raw_score
            composite_breakdown["ineligible_warning"] = (
                f"MODEL INELIGIBLE (failed gates: {', '.join(eligibility['failed_gates'])}). "
                "Top-level Alpha_Composite_Score is strictly None; shadow score is diagnostic only."
            )
            composite_score = None
    else:
        composite_score, composite_breakdown = compute_composite_score(
            portfolio, baselines, regime_cal, walk_forward, eligibility
        )

    uncertainty = compute_date_block_bootstrap_uncertainty(
        clean_rows, n_boot=n_boot, block_len=block_len, seed=seed, date_stats=date_stats
    )
    composite_breakdown["uncertainty"] = uncertainty
    portfolio["date_block_bootstrap"] = uncertainty

    prov_in = dict(prov_in_pre)
    for r in rows:
        rp = r.get("run_provenance")
        if isinstance(rp, dict):
            for key in (
                "model",
                "expected_model",
                "evaluated_build",
                "model_build",
                "build_id",
                "mode",
                "mechanical",
                "setups_sha256",
                "counterfactuals_sha256",
                "system_prompt_sha256",
                "archive_root",
                "temperature",
                "max_tokens",
                "use_response_format",
                "response_format",
            ):
                if prov_in.get(key) is None and rp.get(key) is not None:
                    prov_in[key] = rp[key]
            break

    resolved_model = model or prov_in.get("model")
    candidate_id = resolved_model or label
    resolved_rows_sha = prov_in.get("rows_sha256")
    resolved_setups_sha = setups_sha256 or prov_in.get("setups_sha256")
    resolved_cf_sha = counterfactuals_sha256 or prov_in.get("counterfactuals_sha256")
    resolved_archive_root = archive_root or prov_in.get("archive_root")
    rows_sha_verified_bool = prov_in.get("rows_sha256_verified") is True
    all_rows_attributed = bool(integrity.get("all_scored_rows_attributed"))
    uniform_run_prov = bool(integrity.get("run_provenance_uniform"))

    mode_norm = str(prov_in.get("mode") or "").strip().lower()
    is_mechanical = (
        mode_norm == "mechanical"
        or mode_norm.startswith("mechanical:")
        or bool(prov_in.get("mechanical"))
        or any(
            isinstance(r.get("run_provenance"), dict)
            and (
                str(r["run_provenance"].get("mode") or "").strip().lower() == "mechanical"
                or str(r["run_provenance"].get("mode") or "").strip().lower().startswith("mechanical:")
                or bool(r["run_provenance"].get("mechanical"))
            )
            for r in rows
        )
    )

    # Affirmative real_opra_evidence: NEVER hardcoded True!
    # Requires ALL of: non-mechanical LLM run, clean integrity, verified manifest + hashes,
    # verified rows_sha256 (NEVER None/False), per-row response_model + terminal finish_reason,
    # and uniform per-row run_provenance!
    if is_mechanical:
        resolved_real_opra = False
        opra_reason = "mechanical_run_not_real_model_evidence"
    elif prov_in.get("canonical_feed_verified") is False:
        resolved_real_opra = False
        opra_reason = "canonical_feed_verification_failed"
    elif prov_in.get("companion_hash_mismatch") is True:
        resolved_real_opra = False
        opra_reason = "companion_hash_mismatch"
    elif not integrity["clean"]:
        resolved_real_opra = False
        opra_reason = "row_integrity_check_failed"
    elif prov_in.get("synthetic_benchmark") is True:
        resolved_real_opra = False
        opra_reason = "synthetic_benchmark_flagged"
    elif not rows_sha_verified_bool:
        resolved_real_opra = False
        opra_reason = "rows_sha256_not_verified"
    elif not all_rows_attributed:
        resolved_real_opra = False
        opra_reason = "missing_per_row_model_or_finish_reason_attribution"
    elif not uniform_run_prov:
        resolved_real_opra = False
        opra_reason = "missing_or_non_uniform_row_run_provenance"
    elif real_opra_evidence is not None:
        resolved_real_opra = bool(real_opra_evidence)
        opra_reason = "explicit_verified_flag" if resolved_real_opra else "explicit_non_real_opra"
    elif (
        prov_in.get("manifest_verified") is True
        and _is_valid_sha256(resolved_setups_sha)
        and _is_valid_sha256(resolved_cf_sha)
        and bool(resolved_archive_root)
        and integrity["clean"]
    ):
        resolved_real_opra = True
        opra_reason = "verified_manifest_hashes_and_attribution"
    else:
        resolved_real_opra = False
        opra_reason = "unverified_provenance_default_false"

    if is_mechanical or prov_in.get("promotion_eligible") is False:
        resolved_promotion_eligible = False
    else:
        resolved_promotion_eligible = bool(eligibility["eligible"] and resolved_real_opra)

    pure_veh_arm = baselines.get("pure_vehicle_alpha") or {}
    pure_veh_alpha_pct = (pure_veh_arm.get("paired_alpha") or {}).get(
        "delta_mean_date_ret_pct"
    )
    if (
        (pure_veh_arm.get("n_direction_matched_trades") == 0 and (portfolio.get("n_traded") or 0) > 0)
        or (int(pure_veh_arm.get("n_excluded_unmatched_direction") or 0) > 0 and (portfolio.get("n_traded") or 0) > 0)
        or pure_veh_arm.get("pure_vehicle_alpha_available") is False
    ):
        pure_veh_alpha_pct = None
    combined_policy_alpha_pct = (
        ((baselines.get("vs_stock_1x_same_setups") or {}).get("paired_alpha") or {}).get(
            "delta_mean_date_ret_pct"
        )
    )
    sel_alpha_pct = (baselines.get("vs_matched_pass_random_null") or {}).get(
        "selectivity_alpha_date_pct"
    )
    ora_block = baselines.get("vs_oracle_best_vehicle") or {}

    provenance_out = {
        "model": resolved_model,
        "expected_model": prov_in.get("expected_model") or resolved_model,
        "evaluated_build": (
            prov_in.get("evaluated_build")
            or prov_in.get("model_build")
            or prov_in.get("build_id")
            or resolved_model
        ),
        "candidate_id": candidate_id,
        "mode": prov_in.get("mode"),
        "mechanical": prov_in.get("mechanical"),
        "temperature": prov_in.get("temperature"),
        "max_tokens": prov_in.get("max_tokens"),
        "use_response_format": prov_in.get("use_response_format"),
        "response_format": prov_in.get("response_format"),
        "rows_sha256": resolved_rows_sha,
        "rows_sha256_verified": rows_sha_verified_bool,
        "all_scored_rows_attributed": all_rows_attributed,
        "run_provenance_uniform": uniform_run_prov,
        "companion_hash_mismatch": bool(prov_in.get("companion_hash_mismatch", False)),
        "setups_sha256": resolved_setups_sha,
        "counterfactuals_sha256": resolved_cf_sha,
        "system_prompt_sha256": prov_in.get("system_prompt_sha256"),
        "archive_root": resolved_archive_root,
        "manifest_sha256": prov_in.get("manifest_sha256"),
        "manifest_verified": bool(prov_in.get("manifest_verified", False)),
        "custom_feed_used": bool(prov_in.get("custom_feed_used", False)),
        "canonical_feed_verified": prov_in.get("canonical_feed_verified"),
        "canonical_feed_mismatches": prov_in.get("canonical_feed_mismatches") or [],
        "real_opra_evidence": resolved_real_opra,
        "real_opra_evidence_reason": opra_reason,
        "promotion_eligible": resolved_promotion_eligible,
    }

    return {
        "schema_version": SCORER_VERSION,
        "label": label,
        "model": resolved_model,
        "candidate_id": candidate_id,
        "rows_sha256": resolved_rows_sha,
        "setups_sha256": resolved_setups_sha,
        "counterfactuals_sha256": resolved_cf_sha,
        "n_planned": resolved_n_planned,
        "n_scored": portfolio["n_scored"],
        "coverage_pct": eligibility["coverage_pct"],
        "error_rate_pct": eligibility["error_rate_pct"],
        "real_opra_evidence": resolved_real_opra,
        "promotion_eligible": resolved_promotion_eligible,
        "eligibility_status": eligibility["status"],
        "eligible": eligibility["eligible"],
        "Alpha_Composite_Score": composite_score,
        "failed_gates": eligibility["failed_gates"],
        "provenance": provenance_out,
        "integrity": integrity,
        "uncertainty": uncertainty,
        "alpha": {
            "pure_vehicle_alpha_pct": pure_veh_alpha_pct,
            "combined_policy_alpha_pct": combined_policy_alpha_pct,
            "vehicle_selection_alpha_pct": pure_veh_alpha_pct,
            "selectivity_alpha_pct": sel_alpha_pct,
            "oracle_capture_ratio": ora_block.get("oracle_capture_full_ratio"),
            "oracle_capture_pct": ora_block.get("oracle_capture_full_pct"),
            "oracle_normalized_alpha_pct": ora_block.get("oracle_capture_full_pct"),
        },
        "portfolio": portfolio,
        "baselines": baselines,
        "regime_calibration": regime_cal,
        "walk_forward": walk_forward,
        "eligibility": eligibility,
        "composite_breakdown": composite_breakdown,
    }


def score_file(
    jsonl_path: str,
    label: Optional[str] = None,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
    include_equity_curve: bool = False,
    *,
    setups_path: Optional[str] = None,
    counterfactuals_path: Optional[str] = None,
    planned_setup_ids: Optional[Sequence[str]] = None,
    n_planned: Optional[int] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only score an options-alpha-bench v2 JSONL file with strict integrity & provenance binding."""
    rows, file_integrity = load_rows_audited(jsonl_path, allow_tail_truncated=False)
    actual_rows_sha256 = _sha256_file(jsonl_path)
    lbl = label or os.path.basename(jsonl_path).replace("_rows.jsonl", "").replace(".jsonl", "")
    comp_prov = _resolve_companion_provenance(jsonl_path, rows, actual_rows_sha256=actual_rows_sha256)

    ctx, use_ctx, feed_ok, feed_mismatches = _select_canonical_context_for_rows(
        rows, setups_path, counterfactuals_path, comp_prov
    )
    resolved_ctx_path = setups_path or (ctx.get("setups_path") if use_ctx else None)
    custom_feed_used = bool(resolved_ctx_path is not None and not _is_canonical_setups_path(resolved_ctx_path))

    use_ctx_ids = planned_setup_ids if planned_setup_ids is not None else (ctx["planned_setup_ids"] if use_ctx else None)
    companion_hash_mismatch = bool(comp_prov.get("companion_hash_mismatch", False))
    hash_mismatch_reasons: List[str] = list(comp_prov.get("companion_hash_issues") or [])
    ctx_verified = bool(use_ctx and ctx["manifest_verified"] and feed_ok and not companion_hash_mismatch)

    if use_ctx:
        comp_s = comp_prov.get("setups_sha256")
        if comp_s is not None:
            if not _is_valid_sha256(comp_s) or not ctx["setups_sha256"] or comp_s.strip().lower() != ctx["setups_sha256"].lower():
                ctx_verified = False
                companion_hash_mismatch = True
                hash_mismatch_reasons.append(f"companion_setups_sha256_mismatch:{comp_s}!={ctx['setups_sha256']}")
        comp_c = comp_prov.get("counterfactuals_sha256")
        if comp_c is not None:
            if not _is_valid_sha256(comp_c) or not ctx["counterfactuals_sha256"] or comp_c.strip().lower() != ctx["counterfactuals_sha256"].lower():
                ctx_verified = False
                companion_hash_mismatch = True
                hash_mismatch_reasons.append(f"companion_counterfactuals_sha256_mismatch:{comp_c}!={ctx['counterfactuals_sha256']}")

    prov: Dict[str, Any] = {
        **comp_prov,
        "setups_sha256": comp_prov.get("setups_sha256") or (ctx["setups_sha256"] if use_ctx else None),
        "counterfactuals_sha256": comp_prov.get("counterfactuals_sha256") or (ctx["counterfactuals_sha256"] if use_ctx else None),
        "archive_root": comp_prov.get("archive_root") or (ctx["archive_root"] if use_ctx else None),
        "manifest_sha256": ctx["manifest_sha256"] if ctx_verified else None,
        "manifest_verified": ctx_verified,
        "custom_feed_used": custom_feed_used,
        "canonical_feed_verified": feed_ok if use_ctx else False,
        "canonical_feed_mismatches": (feed_mismatches + hash_mismatch_reasons)[:25],
        "companion_hash_mismatch": companion_hash_mismatch,
    }

    res = score_rows(
        rows,
        label=lbl,
        n_boot=n_boot,
        block_len=block_len,
        seed=seed,
        include_equity_curve=include_equity_curve,
        planned_setup_ids=use_ctx_ids,
        n_planned=n_planned,
        model=model or prov.get("model"),
        setups_sha256=prov.get("setups_sha256"),
        counterfactuals_sha256=prov.get("counterfactuals_sha256"),
        archive_root=prov.get("archive_root"),
        external_integrity=file_integrity,
        provenance=prov,
        canonical_setups_by_id=ctx["setups_by_id"] if use_ctx else None,
        require_file_provenance=True,
    )
    res["source_path"] = os.path.abspath(jsonl_path)
    return res


# ---------------------------------------------------------------------------
# Model-vs-Model Paired Comparison (--compare baseline.jsonl candidate.jsonl)
# ---------------------------------------------------------------------------

def _bootstrap_per_trade_sortino_delta(
    base_rows: Sequence[Dict[str, Any]],
    cand_rows: Sequence[Dict[str, Any]],
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired date-block bootstrap 95% CI for per-traded-setup Sortino & mean return deltas."""
    by_date_b: Dict[str, List[float]] = defaultdict(list)
    by_date_c: Dict[str, List[float]] = defaultdict(list)
    all_dates_set = set()
    for r in base_rows:
        d = str(r.get("entry_date") or "unknown")
        all_dates_set.add(d)
        if is_traded_row(r):
            by_date_b[d].append(float(r["model_ret"]))
    for r in cand_rows:
        d = str(r.get("entry_date") or "unknown")
        all_dates_set.add(d)
        if is_traded_row(r):
            by_date_c[d].append(float(r["model_ret"]))

    dates = sorted(all_dates_set)
    b_all = [x for d in dates for x in by_date_b[d]]
    c_all = [x for d in dates for x in by_date_c[d]]

    sb, _, _ = compute_sortino_from_series(b_all, annualize_factor=1.0) if b_all else (0.0, 0.0, True)
    sc, _, _ = compute_sortino_from_series(c_all, annualize_factor=1.0) if c_all else (0.0, 0.0, True)
    obs_ds = (sc or 0.0) - (sb or 0.0)
    obs_dm = 100.0 * ((st.mean(c_all) if c_all else 0.0) - (st.mean(b_all) if b_all else 0.0))

    n_independent_blocks = len(dates) // max(1, int(block_len))
    if len(dates) < 2 or n_independent_blocks < MIN_INDEPENDENT_DATE_BLOCKS:
        return {
            "ci_valid": False,
            "n_independent_blocks": n_independent_blocks,
            "delta_per_trade_sortino": round(obs_ds, 3),
            "delta_per_trade_sortino_ci95": [None, None],
            "delta_traded_mean_ret_pct": round(obs_dm, 3),
            "delta_traded_mean_ret_ci95_pct": [None, None],
        }

    b_lists = [by_date_b[d] for d in dates]
    c_lists = [by_date_c[d] for d in dates]
    boot_indices = _sample_block_indices(len(dates), block_len, n_boot, seed)
    ds_draws: List[float] = []
    dm_draws: List[float] = []
    for idxs in boot_indices:
        tb = [x for i in idxs for x in b_lists[i]]
        tc = [x for i in idxs for x in c_lists[i]]
        sb_i, _, _ = compute_sortino_from_series(tb, annualize_factor=1.0) if tb else (0.0, 0.0, True)
        sc_i, _, _ = compute_sortino_from_series(tc, annualize_factor=1.0) if tc else (0.0, 0.0, True)
        ds_draws.append((sc_i or 0.0) - (sb_i or 0.0))
        mb_i = (sum(tb) / len(tb)) if tb else 0.0
        mc_i = (sum(tc) / len(tc)) if tc else 0.0
        dm_draws.append(100.0 * (mc_i - mb_i))

    ds_draws.sort()
    dm_draws.sort()
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return {
        "ci_valid": True,
        "n_independent_blocks": n_independent_blocks,
        "delta_per_trade_sortino": round(obs_ds, 3),
        "delta_per_trade_sortino_ci95": [
            round(_percentile(ds_draws, lo_q) or 0.0, 3),
            round(_percentile(ds_draws, hi_q) or 0.0, 3),
        ],
        "delta_traded_mean_ret_pct": round(obs_dm, 3),
        "delta_traded_mean_ret_ci95_pct": [
            round(_percentile(dm_draws, lo_q) or 0.0, 3),
            round(_percentile(dm_draws, hi_q) or 0.0, 3),
        ],
    }


def _check_provenance_consistency(
    base_prov: Dict[str, Any],
    cand_prov: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Verify baseline and candidate BOTH supply valid, matching OPRA & harness provenance.

    Binds setups_sha256, counterfactuals_sha256, archive_root, system_prompt_sha256,
    temperature, max_tokens, response_format, and non-empty evaluated build identity.
    """
    mismatches: List[str] = []
    for key in ("setups_sha256", "counterfactuals_sha256"):
        bv = base_prov.get(key)
        cv = cand_prov.get(key)
        if not _is_valid_sha256(bv):
            mismatches.append(f"baseline_{key}_missing_or_invalid:{bv!r}")
        if not _is_valid_sha256(cv):
            mismatches.append(f"candidate_{key}_missing_or_invalid:{cv!r}")
        if _is_valid_sha256(bv) and _is_valid_sha256(cv) and bv.strip().lower() != cv.strip().lower():
            mismatches.append(f"{key}_mismatch:{bv}!={cv}")

    # archive_root parity
    ba = base_prov.get("archive_root")
    ca = cand_prov.get("archive_root")
    if ba is not None and ca is not None and str(ba).strip() != str(ca).strip():
        mismatches.append(f"archive_root_mismatch:{ba}!={ca}")
    elif (ba is None) != (ca is None):
        mismatches.append("archive_root_missing_on_one_side")

    # system_prompt_sha256 parity (required valid & identical)
    bp = base_prov.get("system_prompt_sha256")
    cp = cand_prov.get("system_prompt_sha256")
    if not _is_valid_sha256(bp):
        mismatches.append(f"baseline_system_prompt_sha256_missing_or_invalid:{bp!r}")
    if not _is_valid_sha256(cp):
        mismatches.append(f"candidate_system_prompt_sha256_missing_or_invalid:{cp!r}")
    if _is_valid_sha256(bp) and _is_valid_sha256(cp) and bp.strip().lower() != cp.strip().lower():
        mismatches.append(f"system_prompt_sha256_mismatch:{bp}!={cp}")

    # temperature parity (required finite & identical)
    bt = base_prov.get("temperature")
    ct = cand_prov.get("temperature")
    if not is_finite_number(bt):
        mismatches.append(f"baseline_temperature_missing_or_invalid:{bt!r}")
    if not is_finite_number(ct):
        mismatches.append(f"candidate_temperature_missing_or_invalid:{ct!r}")
    if is_finite_number(bt) and is_finite_number(ct) and abs(float(bt) - float(ct)) > 1e-9:
        mismatches.append(f"temperature_mismatch:{bt}!={ct}")

    # max_tokens parity (required positive int & identical)
    bm = base_prov.get("max_tokens")
    cm = cand_prov.get("max_tokens")
    if not (isinstance(bm, int) and not isinstance(bm, bool) and bm > 0):
        mismatches.append(f"baseline_max_tokens_missing_or_invalid:{bm!r}")
    if not (isinstance(cm, int) and not isinstance(cm, bool) and cm > 0):
        mismatches.append(f"candidate_max_tokens_missing_or_invalid:{cm!r}")
    if (
        isinstance(bm, int) and not isinstance(bm, bool)
        and isinstance(cm, int) and not isinstance(cm, bool)
        and bm != cm
    ):
        mismatches.append(f"max_tokens_mismatch:{bm}!={cm}")

    # response_format parity (REQUIRED present and matching on BOTH sides!)
    brf = base_prov.get("response_format")
    crf = cand_prov.get("response_format")
    if not isinstance(brf, str) or not brf.strip():
        mismatches.append(f"baseline_response_format_missing_or_invalid:{brf!r}")
    if not isinstance(crf, str) or not crf.strip():
        mismatches.append(f"candidate_response_format_missing_or_invalid:{crf!r}")
    if isinstance(brf, str) and brf.strip() and isinstance(crf, str) and crf.strip() and brf.strip() != crf.strip():
        mismatches.append(f"response_format_mismatch:{brf!r}!={crf!r}")

    # Evaluated build identity required non-empty on BOTH sides
    b_build = base_prov.get("evaluated_build") or base_prov.get("model")
    c_build = cand_prov.get("evaluated_build") or cand_prov.get("model")
    if not isinstance(b_build, str) or not b_build.strip():
        mismatches.append("baseline_evaluated_build_missing")
    if not isinstance(c_build, str) or not c_build.strip():
        mismatches.append("candidate_evaluated_build_missing")

    return len(mismatches) == 0, mismatches


def _compare_row_counterfactual_arms(
    rb: Dict[str, Any],
    rc: Dict[str, Any],
    tol: float = 1e-6,
) -> List[str]:
    """Compare EVERY counterfactual arm across baseline and candidate for a paired setup."""
    sid = str(rb.get("setup_id") or rc.get("setup_id") or "unknown")
    cb = rb.get("counterfactuals")
    cc = rc.get("counterfactuals")
    if not isinstance(cb, dict) and not isinstance(cc, dict):
        return []
    if not isinstance(cb, dict) or not isinstance(cc, dict):
        return [f"{sid}:counterfactuals_missing_on_one_side"]
    diffs: List[str] = []
    all_keys = sorted(set(cb.keys()) | set(cc.keys()))
    for k in all_keys:
        if k not in cb:
            if cc[k] is not None:
                diffs.append(f"{sid}:{k}:missing_in_baseline")
            continue
        if k not in cc:
            if cb[k] is not None:
                diffs.append(f"{sid}:{k}:missing_in_candidate")
            continue
        vb = cb[k]
        vc = cc[k]
        if vb is None and vc is None:
            continue
        if (vb is None) != (vc is None):
            diffs.append(f"{sid}:{k}:{vb}!={vc}")
        elif not is_finite_number(vb) or not is_finite_number(vc):
            diffs.append(f"{sid}:{k}:non_finite:{vb}!={vc}")
        elif abs(float(vb) - float(vc)) > tol:
            diffs.append(f"{sid}:{k}:{vb}!={vc}")
    return diffs


def compare_runs(
    baseline_rows: Sequence[Dict[str, Any]],
    candidate_rows: Sequence[Dict[str, Any]],
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
    *,
    planned_setup_ids: Optional[Sequence[str]] = None,
    n_planned: Optional[int] = None,
    baseline_provenance: Optional[Dict[str, Any]] = None,
    candidate_provenance: Optional[Dict[str, Any]] = None,
    baseline_integrity: Optional[Dict[str, Any]] = None,
    candidate_integrity: Optional[Dict[str, Any]] = None,
    canonical_setups_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    require_file_provenance: bool = False,
) -> Dict[str, Any]:
    """Paired Model-vs-Model comparison (candidate minus baseline) ready for the Release Gate.

    Enforces:
      - Full planned-setup census on BOTH baseline and candidate (never recomputing
        eligibility on a shrunken intersection!).
      - Identical planned setup ID sets (`baseline_ids == candidate_ids`).
      - Matching `setups_sha256`, `counterfactuals_sha256`, `system_prompt_sha256`,
        `temperature`, `max_tokens`, `archive_root`, and verified evaluated builds.
      - Paired deltas computed strictly on cleaned canonical rows (never raw unfiltered rows).
      - Statistical significance (`p_perm < 0.05` & CI not straddling zero), walk-forward
        stability, and Max-DD cap (`>= -30.0%`) before emitting PROMOTE.
    """
    if planned_setup_ids is not None:
        resolved_n_planned = len(set(str(x) for x in planned_setup_ids))
        planned_id_set: Optional[Set[str]] = {str(x) for x in planned_setup_ids}
    elif n_planned is not None:
        resolved_n_planned = int(n_planned)
        planned_id_set = None
    else:
        resolved_n_planned = max(DEFAULT_N_PLANNED, len(baseline_rows), len(candidate_rows))
        planned_id_set = None

    # Score FULL baseline and FULL candidate independently against the full planned census!
    base_sc = score_rows(
        baseline_rows,
        label=baseline_label,
        n_boot=n_boot,
        block_len=block_len,
        seed=seed,
        planned_setup_ids=planned_setup_ids,
        n_planned=resolved_n_planned,
        external_integrity=baseline_integrity,
        provenance=baseline_provenance,
        canonical_setups_by_id=canonical_setups_by_id,
        require_file_provenance=require_file_provenance,
    )
    cand_sc = score_rows(
        candidate_rows,
        label=candidate_label,
        n_boot=n_boot,
        block_len=block_len,
        seed=seed,
        planned_setup_ids=planned_setup_ids,
        n_planned=resolved_n_planned,
        external_integrity=candidate_integrity,
        provenance=candidate_provenance,
        canonical_setups_by_id=canonical_setups_by_id,
        require_file_provenance=require_file_provenance,
    )

    # Audit & clean BOTH sides identically so paired_deltas ALWAYS run on cleaned canonical rows!
    base_clean_rows, _ = _audit_and_filter_rows(
        baseline_rows,
        planned_setup_ids=planned_setup_ids,
        external_integrity=baseline_integrity,
        expected_model=base_sc["provenance"].get("expected_model") or base_sc["provenance"].get("model"),
        canonical_setups_by_id=canonical_setups_by_id,
    )
    cand_clean_rows, _ = _audit_and_filter_rows(
        candidate_rows,
        planned_setup_ids=planned_setup_ids,
        external_integrity=candidate_integrity,
        expected_model=cand_sc["provenance"].get("expected_model") or cand_sc["provenance"].get("model"),
        canonical_setups_by_id=canonical_setups_by_id,
    )

    # Raw first-occurrence ID sets for alignment census check
    raw_base_ids = {
        str(r.get("setup_id")).strip()
        for r in baseline_rows
        if isinstance(r, dict) and isinstance(r.get("setup_id"), str) and r["setup_id"].strip()
    }
    raw_cand_ids = {
        str(r.get("setup_id")).strip()
        for r in candidate_rows
        if isinstance(r, dict) and isinstance(r.get("setup_id"), str) and r["setup_id"].strip()
    }

    # Build strict first-occurrence ID maps from CLEANED canonical rows
    base_by_id: Dict[str, Dict[str, Any]] = {}
    for r in base_clean_rows:
        sid = r.get("setup_id")
        if isinstance(sid, str) and sid.strip() and sid.strip() not in base_by_id:
            base_by_id[sid.strip()] = r
    cand_by_id: Dict[str, Dict[str, Any]] = {}
    for r in cand_clean_rows:
        sid = r.get("setup_id")
        if isinstance(sid, str) and sid.strip() and sid.strip() not in cand_by_id:
            cand_by_id[sid.strip()] = r

    base_ids = raw_base_ids
    cand_ids = raw_cand_ids
    common_ids = [sid for sid in base_by_id.keys() if sid in cand_by_id]
    aligned_base = [base_by_id[sid] for sid in common_ids]
    aligned_cand = [cand_by_id[sid] for sid in common_ids]

    id_sets_identical = (base_ids == cand_ids) and len(base_ids) > 0
    if planned_id_set is not None:
        planned_ids_matched = (base_ids == planned_id_set) and (cand_ids == planned_id_set)
    else:
        planned_ids_matched = (
            id_sets_identical and len(base_ids) >= resolved_n_planned
        )

    prov_ok, prov_mismatches = _check_provenance_consistency(
        base_sc["provenance"], cand_sc["provenance"]
    )
    both_real_opra = bool(base_sc["real_opra_evidence"] is True and cand_sc["real_opra_evidence"] is True)
    if not both_real_opra:
        prov_ok = False
        prov_mismatches.append(
            f"unverified_real_opra_evidence:baseline={base_sc['real_opra_evidence']},candidate={cand_sc['real_opra_evidence']}"
        )

    # Verify per-row equality across ALL counterfactual arms (NOT just stock_1x!)
    cf_mismatches = 0
    cf_mismatch_samples: List[str] = []
    for rb, rc in zip(aligned_base, aligned_cand):
        arm_diffs = _compare_row_counterfactual_arms(rb, rc)
        if arm_diffs:
            cf_mismatches += len(arm_diffs)
            if len(cf_mismatch_samples) < 10:
                cf_mismatch_samples.extend(arm_diffs[: 10 - len(cf_mismatch_samples)])
    cf_parity_ok = cf_mismatches == 0
    if not cf_parity_ok:
        prov_ok = False
        prov_mismatches.append(f"counterfactual_value_mismatches:{cf_mismatches}")

    integrity_clean = bool(base_sc["integrity"]["clean"] and cand_sc["integrity"]["clean"])
    finite_inputs_ok = (
        base_sc["integrity"]["n_non_finite_rows"] == 0
        and cand_sc["integrity"]["n_non_finite_rows"] == 0
    )

    # Verify exact entry_date alignment on EVERY paired setup ID (fail-closed on date swap!)
    entry_date_mismatches: List[str] = []
    for rb, rc in zip(aligned_base, aligned_cand):
        raw_db = rb.get("entry_date")
        raw_dc = rc.get("entry_date")
        db = str(raw_db).strip() if raw_db is not None else ""
        dc = str(raw_dc).strip() if raw_dc is not None else ""
        if raw_db != raw_dc or db != dc:
            sid_val = rb.get("setup_id")
            entry_date_mismatches.append(f"{sid_val}:{db}!={dc}")
    entry_dates_matched = len(entry_date_mismatches) == 0

    # Build aligned date-portfolio return series on setups scored in BOTH runs
    by_date_b: Dict[str, List[float]] = defaultdict(list)
    by_date_c: Dict[str, List[float]] = defaultdict(list)
    n_both_scored = 0
    for rb, rc in zip(aligned_base, aligned_cand):
        if is_scored_row(rb) and is_scored_row(rc):
            db = str(rb.get("entry_date") or "unknown").strip()
            dc = str(rc.get("entry_date") or "unknown").strip()
            if db != dc:
                continue
            by_date_b[db].append(float(rb["model_ret"]))
            by_date_c[db].append(float(rc["model_ret"]))
            n_both_scored += 1

    common_dates = sorted(by_date_b.keys())
    date_rets_b = [sum(by_date_b[d]) / len(by_date_b[d]) for d in common_dates]
    date_rets_c = [sum(by_date_c[d]) / len(by_date_c[d]) for d in common_dates]

    # Paired bootstrap: candidate - baseline (enforces finite inputs & >= 10 independent blocks!)
    paired_port = paired_date_block_bootstrap(
        date_rets_c, date_rets_b, block_len=block_len, n_boot=n_boot, seed=seed + 501
    )
    paired_trade = _bootstrap_per_trade_sortino_delta(
        aligned_base, aligned_cand, block_len=block_len, n_boot=n_boot, seed=seed + 507
    )

    pb = base_sc["portfolio"]
    pc = cand_sc["portfolio"]
    b_comp = base_sc["Alpha_Composite_Score"]
    c_comp = cand_sc["Alpha_Composite_Score"]

    def _diff_opt(a: Optional[float], b: Optional[float], ndigits: int = 3) -> Optional[float]:
        if a is None or b is None:
            return None
        return round(float(a) - float(b), ndigits)

    # Regime-by-regime delta summary
    trend_deltas: Dict[str, Any] = {}
    for tr in CANONICAL_TREND_REGIMES:
        bt = base_sc["regime_calibration"]["by_trend_regime"].get(tr, {})
        ct = cand_sc["regime_calibration"]["by_trend_regime"].get(tr, {})
        trend_deltas[tr] = {
            "baseline_pass_rate_pct": bt.get("pass_rate_pct"),
            "candidate_pass_rate_pct": ct.get("pass_rate_pct"),
            "baseline_portfolio_mean_ret_pct": bt.get("portfolio_mean_ret_pct"),
            "candidate_portfolio_mean_ret_pct": ct.get("portfolio_mean_ret_pct"),
            "delta_portfolio_mean_ret_pct": _diff_opt(
                ct.get("portfolio_mean_ret_pct"), bt.get("portfolio_mean_ret_pct")
            ),
            "delta_traded_mean_ret_pct": _diff_opt(
                ct.get("traded_mean_ret_pct"), bt.get("traded_mean_ret_pct")
            ),
        }

    wf_b = base_sc["walk_forward"]
    wf_c = cand_sc["walk_forward"]
    wf_deltas = {
        "early_2022_2024": {
            "delta_date_sortino": _diff_opt(
                wf_c["early_2022_2024"]["date_portfolio_sortino"],
                wf_b["early_2022_2024"]["date_portfolio_sortino"],
            ),
            "delta_max_dd_pct": _diff_opt(
                wf_c["early_2022_2024"]["max_portfolio_drawdown_pct"],
                wf_b["early_2022_2024"]["max_portfolio_drawdown_pct"],
                2,
            ),
        },
        "late_2025_2026": {
            "delta_date_sortino": _diff_opt(
                wf_c["late_2025_2026"]["date_portfolio_sortino"],
                wf_b["late_2025_2026"]["date_portfolio_sortino"],
            ),
            "delta_max_dd_pct": _diff_opt(
                wf_c["late_2025_2026"]["max_portfolio_drawdown_pct"],
                wf_b["late_2025_2026"]["max_portfolio_drawdown_pct"],
                2,
            ),
        },
    }

    # Collect all comparison validity failures
    comparison_failures: List[str] = []
    if not finite_inputs_ok:
        comparison_failures.append("non_finite_inputs")
    if not integrity_clean:
        comparison_failures.append("integrity_failure")
    if not id_sets_identical:
        comparison_failures.append(
            f"setup_id_set_mismatch:baseline_only={len(base_ids - cand_ids)},candidate_only={len(cand_ids - base_ids)}"
        )
    if not planned_ids_matched:
        comparison_failures.append(
            f"planned_setup_census_unmatched:n_common={len(common_ids)},n_planned={resolved_n_planned}"
        )
    if not entry_dates_matched:
        comparison_failures.append(
            f"entry_date_mismatch:n={len(entry_date_mismatches)}"
        )
    if not prov_ok:
        comparison_failures.extend(prov_mismatches)
    if not paired_port.get("ci_valid"):
        comparison_failures.append(
            str(paired_port.get("ci_unavailable_reason") or "insufficient_independent_date_blocks")
        )
    if not cand_sc["eligible"]:
        comparison_failures.append(f"candidate_ineligible:{','.join(cand_sc['failed_gates'])}")
    if cand_sc.get("promotion_eligible") is not True:
        comparison_failures.append("candidate_not_promotion_eligible")

    # Release-Gate verdict logic (strictly fail-closed!)
    sort_ci = paired_port["delta_date_sortino_ci95"]
    mean_ci = paired_port["delta_mean_date_ret_ci95_pct"]
    dd_ci = paired_port["delta_max_dd_ci95_pct"]
    d_sort = paired_port["delta_date_sortino"]
    d_mean = paired_port["delta_mean_date_ret_pct"]
    d_dd = paired_port["delta_max_dd_pct"]
    delta_comp = _diff_opt(c_comp, b_comp, 2)
    cand_pure_veh = (cand_sc.get("alpha") or {}).get("pure_vehicle_alpha_pct")
    cand_pure_veh_ok = cand_pure_veh is not None and is_finite_number(cand_pure_veh) and float(cand_pure_veh) >= 0.0

    cand_max_dd = pc.get("max_portfolio_drawdown_pct")
    cand_dd_ok = cand_max_dd is not None and float(cand_max_dd) >= MAX_ELIGIBLE_DRAWDOWN_PCT
    cand_wf_stable = bool(wf_c.get("stable"))
    p_perm_val = paired_port.get("p_perm_mean_ret")
    identical_returns = bool(
        (p_perm_val is None or float(p_perm_val) >= 0.999)
        and abs(d_mean or 0.0) < 1e-9
        and abs(d_sort or 0.0) < 1e-9
    )
    stat_sig_improvement = bool(
        p_perm_val is not None
        and float(p_perm_val) < 0.05
        and (
            (mean_ci[0] is not None and mean_ci[0] > 0.0)
            or (sort_ci[0] is not None and sort_ci[0] > 0.0)
        )
    )

    if not finite_inputs_ok or not integrity_clean:
        verdict = "REJECT_INVALID_INPUTS"
        rationale = (
            f"Comparison rejected due to non-finite or corrupted inputs "
            f"(failures: {', '.join(comparison_failures)})."
        )
    elif not id_sets_identical or not planned_ids_matched or not entry_dates_matched:
        verdict = "REJECT_ALIGNMENT_MISMATCH"
        parts = []
        if not id_sets_identical or not planned_ids_matched:
            parts.append(
                f"Baseline ({len(base_ids)} IDs) and candidate ({len(cand_ids)} IDs) do not share the "
                f"identical full planned setup ID set (n_planned={resolved_n_planned}, "
                f"baseline_only={len(base_ids - cand_ids)}, candidate_only={len(cand_ids - base_ids)})"
            )
        if not entry_dates_matched:
            sample = ", ".join(entry_date_mismatches[:5])
            parts.append(
                f"paired setup entry_date mismatch on {len(entry_date_mismatches)} setup(s) "
                f"(sample: {sample})"
            )
        rationale = "; ".join(parts) + "."
    elif not cf_parity_ok:
        verdict = "REJECT_COUNTERFACTUAL_MISMATCH"
        rationale = (
            f"Baseline and candidate counterfactual arms disagree on {cf_mismatches} arm(s) "
            f"(sample: {', '.join(cf_mismatch_samples[:5])})."
        )
    elif not prov_ok or not both_real_opra:
        verdict = "REJECT_PROVENANCE_MISMATCH"
        rationale = (
            f"Baseline and candidate OPRA provenance failed verification ({', '.join(prov_mismatches)})."
        )
    elif not cand_sc["eligible"] or cand_sc.get("promotion_eligible") is not True:
        verdict = "REJECT_INELIGIBLE"
        rationale = (
            f"Candidate `{candidate_label}` failed eligibility/promotion gates "
            f"(eligible={cand_sc['eligible']}, promotion_eligible={cand_sc.get('promotion_eligible')}, "
            f"failed_gates={', '.join(cand_sc['failed_gates']) or 'none'})."
        )
    elif not paired_port.get("ci_valid"):
        verdict = "REJECT_INSUFFICIENT_BLOCKS"
        rationale = (
            f"Cannot compute valid 95% date-block bootstrap CI or promote with "
            f"{paired_port.get('n_independent_blocks')} independent date blocks "
            f"(< {MIN_INDEPENDENT_DATE_BLOCKS} required)."
        )
    elif not cand_dd_ok:
        verdict = "REJECT_EXCESSIVE_DRAWDOWN"
        rationale = (
            f"Candidate `{candidate_label}` Max Portfolio Drawdown ({cand_max_dd}%) exceeds "
            f"promotion cap ({MAX_ELIGIBLE_DRAWDOWN_PCT:.1f}%)."
        )
    elif (
        (sort_ci[1] is not None and sort_ci[1] < 0.0)
        or (mean_ci[1] is not None and mean_ci[1] < 0.0 and (p_perm_val if p_perm_val is not None else 1.0) < 0.05)
        or (dd_ci[1] is not None and dd_ci[1] < -5.0)
    ):
        verdict = "REGRESS"
        rationale = (
            f"Candidate `{candidate_label}` shows statistically significant regression vs `{baseline_label}` "
            f"(delta_sortino={d_sort:+.3f} CI95={sort_ci}, delta_mean={d_mean:+.3f}% CI95={mean_ci}, "
            f"delta_max_dd={d_dd:+.2f}pp CI95={dd_ci})."
        )
    elif not cand_wf_stable:
        verdict = "INCONCLUSIVE"
        rationale = (
            f"Candidate `{candidate_label}` failed walk-forward stability across 2022–2024 vs 2025–2026 "
            f"(early_sortino={wf_c['early_2022_2024']['date_portfolio_sortino']}, "
            f"late_sortino={wf_c['late_2025_2026']['date_portfolio_sortino']}); promotion withheld."
        )
    elif (
        not base_sc["eligible"]
        and (pc["date_portfolio_sortino"] or 0.0) > 0.0
        and cand_pure_veh_ok
        and not identical_returns
    ):
        verdict = "PROMOTE"
        rationale = (
            f"Candidate `{candidate_label}` passes all hard-veto eligibility, promotion_eligible, Max-DD ({cand_max_dd}%), "
            f"non-negative pure_vehicle_alpha ({cand_pure_veh}%), and walk-forward stability gates "
            f"(Alpha_Composite_Score={c_comp}) while baseline `{baseline_label}` was INELIGIBLE "
            f"({', '.join(base_sc['failed_gates'])})."
        )
    elif (
        (d_sort is not None and d_sort >= 0.0)
        and (d_mean is not None and d_mean >= 0.0)
        and (d_dd is not None and d_dd >= -5.0)
        and (delta_comp is not None and delta_comp > 0.0)
        and cand_pure_veh_ok
        and not identical_returns
        and stat_sig_improvement
    ):
        verdict = "PROMOTE"
        rationale = (
            f"Candidate `{candidate_label}` is ELIGIBLE, promotion_eligible, walk-forward stable, within Max-DD cap "
            f"({cand_max_dd}%), has non-negative pure_vehicle_alpha ({cand_pure_veh}%), and statistically outperforms "
            f"`{baseline_label}` (p_perm={p_perm_val}, delta_sortino={d_sort:+.3f} CI95={sort_ci}, "
            f"delta_mean={d_mean:+.3f}% CI95={mean_ci}, delta_max_dd={d_dd:+.2f}pp, "
            f"composite {b_comp} -> {c_comp}, delta_composite={delta_comp:+.2f})."
        )
    else:
        verdict = "INCONCLUSIVE"
        rationale = (
            f"Candidate `{candidate_label}` is ELIGIBLE with no significant regression, "
            f"but does not satisfy full promotion criteria (p_perm={p_perm_val}, "
            f"delta_sortino={d_sort:+.3f} CI95={sort_ci}, delta_mean={d_mean:+.3f}% CI95={mean_ci}, "
            f"delta_composite={delta_comp}, pure_vehicle_alpha={cand_pure_veh}%)."
        )

    matched_setups_sha = (
        cand_sc["setups_sha256"]
        if (prov_ok and cand_sc["setups_sha256"] == base_sc["setups_sha256"])
        else None
    )
    matched_cf_sha = (
        cand_sc["counterfactuals_sha256"]
        if (prov_ok and cand_sc["counterfactuals_sha256"] == base_sc["counterfactuals_sha256"])
        else None
    )
    comparison_valid = (
        finite_inputs_ok
        and integrity_clean
        and id_sets_identical
        and planned_ids_matched
        and entry_dates_matched
        and cf_parity_ok
        and prov_ok
        and both_real_opra
        and bool(paired_port.get("ci_valid"))
    )

    alignment = {
        "n_planned": resolved_n_planned,
        "n_baseline_total": len(base_by_id),
        "n_candidate_total": len(cand_by_id),
        "n_common_setups": len(common_ids),
        "n_both_scored": n_both_scored,
        "n_common_dates": len(common_dates),
        "n_independent_date_blocks": paired_port.get("n_independent_blocks", 0),
        "ci_valid": bool(paired_port.get("ci_valid")),
        "n_baseline_only": len(base_ids - cand_ids),
        "n_candidate_only": len(cand_ids - base_ids),
        "id_sets_identical": id_sets_identical,
        "planned_ids_matched": planned_ids_matched,
        "entry_dates_matched": entry_dates_matched,
        "n_entry_date_mismatches": len(entry_date_mismatches),
        "entry_date_mismatch_sample": entry_date_mismatches[:10],
        "counterfactuals_matched": cf_parity_ok,
        "n_counterfactual_mismatches": cf_mismatches,
        "counterfactual_mismatch_sample": cf_mismatch_samples[:10],
        "both_real_opra_evidence": both_real_opra,
        "provenance_match": prov_ok,
        "provenance_mismatches": prov_mismatches,
    }
    paired_deltas = {
        "note_max_dd_sign": "delta_max_dd_pct = candidate_max_dd - baseline_max_dd (POSITIVE means candidate has SMALLER drawdown)",
        "ci_valid": bool(paired_port.get("ci_valid")),
        "n_independent_date_blocks": paired_port.get("n_independent_blocks", 0),
        "delta_sortino": paired_port["delta_date_sortino"],
        "delta_sortino_ci95": paired_port["delta_date_sortino_ci95"],
        "delta_per_trade_sortino": paired_trade["delta_per_trade_sortino"],
        "delta_per_trade_sortino_ci95": paired_trade["delta_per_trade_sortino_ci95"],
        "delta_max_dd": paired_port["delta_max_dd_pct"],
        "delta_max_dd_ci95": paired_port["delta_max_dd_ci95_pct"],
        "delta_mean_ret": paired_port["delta_mean_date_ret_pct"],
        "delta_mean_ret_ci95": paired_port["delta_mean_date_ret_ci95_pct"],
        "delta_traded_mean_ret": paired_trade["delta_traded_mean_ret_pct"],
        "delta_traded_mean_ret_ci95": paired_trade["delta_traded_mean_ret_ci95_pct"],
        "p_perm_mean_ret": paired_port["p_perm_mean_ret"],
        "significant_95_mean_ret": paired_port["significant_95_mean_ret"],
        "delta_cagr_pct": _diff_opt(pc["annualized_cagr_pct"], pb["annualized_cagr_pct"], 2),
        "delta_calmar": _diff_opt(pc["realized_calmar"], pb["realized_calmar"], 3),
        "delta_profit_factor": _diff_opt(pc["profit_factor"], pb["profit_factor"], 3),
        "delta_composite_score": _diff_opt(c_comp, b_comp, 2),
    }

    return {
        "schema_version": SCORER_VERSION,
        "mode": "paired_compare",
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "verdict": verdict,
        "release_gate_verdict": verdict,
        "rationale": rationale,
        "setups_sha256": matched_setups_sha,
        "counterfactuals_sha256": matched_cf_sha,
        "real_opra_evidence": bool(
            base_sc["real_opra_evidence"] and cand_sc["real_opra_evidence"] and prov_ok
        ),
        "alignment": alignment,
        "paired_deltas": paired_deltas,
        "comparison": {
            "verdict": verdict,
            "rationale": rationale,
            "valid": comparison_valid,
            "failures": comparison_failures,
            "id_sets_identical": id_sets_identical,
            "planned_ids_matched": planned_ids_matched,
            "entry_dates_matched": entry_dates_matched,
            "provenance_match": prov_ok,
            "ci_valid": bool(paired_port.get("ci_valid")),
            "n_independent_date_blocks": paired_port.get("n_independent_blocks", 0),
            "setups_sha256": matched_setups_sha,
            "counterfactuals_sha256": matched_cf_sha,
            "alignment": alignment,
            "paired_deltas": paired_deltas,
        },
        "trend_regime_deltas": trend_deltas,
        "walk_forward_deltas": wf_deltas,
        "baseline": base_sc,
        "candidate": cand_sc,
        "baseline_scorecard": base_sc,
        "candidate_scorecard": cand_sc,
    }


def compare_files(
    baseline_path: str,
    candidate_path: str,
    baseline_label: Optional[str] = None,
    candidate_label: Optional[str] = None,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_SEED,
    *,
    setups_path: Optional[str] = None,
    counterfactuals_path: Optional[str] = None,
    planned_setup_ids: Optional[Sequence[str]] = None,
    n_planned: Optional[int] = None,
) -> Dict[str, Any]:
    """Read-only paired comparison of two options-alpha-bench v2 JSONL runs."""
    base_rows, base_integ = load_rows_audited(baseline_path, allow_tail_truncated=False)
    cand_rows, cand_integ = load_rows_audited(candidate_path, allow_tail_truncated=False)
    bl = baseline_label or os.path.basename(baseline_path).replace("_rows.jsonl", "").replace(".jsonl", "")
    cl = candidate_label or os.path.basename(candidate_path).replace("_rows.jsonl", "").replace(".jsonl", "")

    base_actual_rows_sha = _sha256_file(baseline_path)
    cand_actual_rows_sha = _sha256_file(candidate_path)
    base_comp = _resolve_companion_provenance(baseline_path, base_rows, actual_rows_sha256=base_actual_rows_sha)
    cand_comp = _resolve_companion_provenance(candidate_path, cand_rows, actual_rows_sha256=cand_actual_rows_sha)

    base_ctx, base_use_ctx, base_feed_ok, base_feed_mism = _select_canonical_context_for_rows(
        base_rows, setups_path, counterfactuals_path, base_comp
    )
    cand_ctx, cand_use_ctx, cand_feed_ok, cand_feed_mism = _select_canonical_context_for_rows(
        cand_rows, setups_path, counterfactuals_path, cand_comp
    )
    use_ctx_ids = planned_setup_ids
    if use_ctx_ids is None:
        if base_use_ctx and base_ctx["planned_setup_ids"] is not None:
            use_ctx_ids = base_ctx["planned_setup_ids"]
        elif cand_use_ctx and cand_ctx["planned_setup_ids"] is not None:
            use_ctx_ids = cand_ctx["planned_setup_ids"]

    resolved_cmp_path = setups_path or (
        base_ctx.get("setups_path") if base_use_ctx else (cand_ctx.get("setups_path") if cand_use_ctx else None)
    )
    custom_feed_used = bool(resolved_cmp_path is not None and not _is_canonical_setups_path(resolved_cmp_path))

    def _merge_prov(
        comp: Dict[str, Any],
        ctx: Dict[str, Any],
        use_ctx: bool,
        feed_ok: bool,
        feed_mism: List[str],
    ) -> Dict[str, Any]:
        comp_hash_mismatch = bool(comp.get("companion_hash_mismatch", False))
        hash_mism: List[str] = list(comp.get("companion_hash_issues") or [])
        ctx_verified = bool(use_ctx and ctx["manifest_verified"] and feed_ok and not comp_hash_mismatch)
        if use_ctx:
            cs = comp.get("setups_sha256")
            if cs is not None and (not _is_valid_sha256(cs) or not ctx["setups_sha256"] or cs.strip().lower() != ctx["setups_sha256"].lower()):
                ctx_verified = False
                comp_hash_mismatch = True
                hash_mism.append(f"companion_setups_sha256_mismatch:{cs}!={ctx['setups_sha256']}")
            cc = comp.get("counterfactuals_sha256")
            if cc is not None and (not _is_valid_sha256(cc) or not ctx["counterfactuals_sha256"] or cc.strip().lower() != ctx["counterfactuals_sha256"].lower()):
                ctx_verified = False
                comp_hash_mismatch = True
                hash_mism.append(f"companion_counterfactuals_sha256_mismatch:{cc}!={ctx['counterfactuals_sha256']}")
        return {
            **comp,
            "setups_sha256": comp.get("setups_sha256") or (ctx["setups_sha256"] if use_ctx else None),
            "counterfactuals_sha256": comp.get("counterfactuals_sha256") or (ctx["counterfactuals_sha256"] if use_ctx else None),
            "archive_root": comp.get("archive_root") or (ctx["archive_root"] if use_ctx else None),
            "manifest_sha256": ctx["manifest_sha256"] if ctx_verified else None,
            "manifest_verified": ctx_verified,
            "custom_feed_used": custom_feed_used,
            "canonical_feed_verified": feed_ok if use_ctx else False,
            "canonical_feed_mismatches": (feed_mism + hash_mism)[:25],
            "companion_hash_mismatch": comp_hash_mismatch,
        }

    shared_canon_setups = (
        base_ctx["setups_by_id"] if base_use_ctx else (cand_ctx["setups_by_id"] if cand_use_ctx else None)
    )
    res = compare_runs(
        base_rows,
        cand_rows,
        baseline_label=bl,
        candidate_label=cl,
        n_boot=n_boot,
        block_len=block_len,
        seed=seed,
        planned_setup_ids=use_ctx_ids,
        n_planned=n_planned,
        baseline_provenance=_merge_prov(base_comp, base_ctx, base_use_ctx, base_feed_ok, base_feed_mism),
        candidate_provenance=_merge_prov(cand_comp, cand_ctx, cand_use_ctx, cand_feed_ok, cand_feed_mism),
        baseline_integrity=base_integ,
        candidate_integrity=cand_integ,
        canonical_setups_by_id=shared_canon_setups,
        require_file_provenance=True,
    )
    res["baseline_path"] = os.path.abspath(baseline_path)
    res["candidate_path"] = os.path.abspath(candidate_path)
    return res


# ---------------------------------------------------------------------------
# Markdown Renderers (Release-Gate Ready)
# ---------------------------------------------------------------------------

def _fmt(val: Any, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:+.2f}{suffix}" if signed else f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val:.4f}"


def _fmt_ci(ci: Sequence[Optional[float]], suffix: str = "") -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "—"
    return f"[{ci[0]:+.2f}{suffix}, {ci[1]:+.2f}{suffix}]"


def render_scorecard_markdown(sc: Dict[str, Any]) -> str:
    """Render a crisp, Release-Gate-ready Markdown scorecard."""
    p = sc["portfolio"]
    b = sc["baselines"]
    rc = sc["regime_calibration"]
    wf = sc["walk_forward"]
    el = sc["eligibility"]
    cb = sc["composite_breakdown"]

    score_str = (
        f"**{sc['Alpha_Composite_Score']:.2f} / 100**"
        if sc["Alpha_Composite_Score"] is not None
        else f"**INELIGIBLE (None)** *(shadow diagnostic: {cb.get('ineligible_shadow_score')})*"
    )

    lines = [
        f"# options-alpha-bench v2.1 Scorecard — `{sc['label']}`",
        "",
        f"- **Eligibility:** `{sc['eligibility_status']}`"
        + (f" — Failed gates: `{', '.join(sc['failed_gates'])}`" if sc["failed_gates"] else ""),
        f"- **Alpha_Composite_Score:** {score_str}",
        f"- **Coverage:** `{p['n_scored']}` scored setups (`{p['n_traded']}` traded, `{p['n_pass']}` pass = `{p['pass_rate_pct']}%` PASS) across `{p['n_dates']}` dates (`{p['date_range'][0]}` → `{p['date_range'][1]}`)",
        "",
        "## 1. Realized Portfolio Metrics (Primary Truth)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total Compounded Return | {_fmt(p['total_compounded_return_pct'], '%', signed=True)} |",
        f"| Annualized CAGR | {_fmt(p['annualized_cagr_pct'], '%', signed=True)} |",
        f"| Date-Portfolio Sortino (ann.) | {_fmt(p['date_portfolio_sortino'])} |",
        f"| Per-Trade Sortino (traded) | {_fmt(p['per_trade_sortino'])} |",
        f"| Realized Calmar | {_fmt(p['realized_calmar'])} |",
        f"| Max Portfolio Drawdown | {_fmt(p['max_portfolio_drawdown_pct'], '%')} |",
        f"| Profit Factor (traded) | {_fmt(p['profit_factor'])} |",
        f"| Win Rate (traded) | {_fmt(p['win_rate_pct'], '%')} |",
        f"| Mean / Median Traded Return | {_fmt(p['traded_mean_ret_pct'], '%', signed=True)} / {_fmt(p['traded_median_ret_pct'], '%', signed=True)} |",
        f"| Median Entry OPRA Spread | {_fmt(p['median_entry_spread_pct'], '%')} |",
        "",
        "## 2. Paired Alpha vs Honest Baselines (1,000-iter Date-Block Bootstrap)",
        "",
        "| Baseline | Δ Mean Date Ret | 95% CI | Δ Date Sortino | Δ Max DD | p (perm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for key, title in (
        ("pure_vehicle_alpha", "**Pure Vehicle Alpha (direction-matched)**"),
        ("vs_stock_1x_same_setups", "Same-Setup `stock_1x` (Combined Policy Alpha)"),
        ("vs_always_stock_1x", "Always `stock_1x` (0% PASS)"),
        ("vs_always_long_call", "Always `long_call` (Blind Calls)"),
        ("vs_always_call_debit_spread", "Always `call_debit_spread` (Blind Spreads)"),
    ):
        arm = b.get(key) or {}
        pa = arm.get("paired_alpha") or {}
        lines.append(
            f"| {title} | {_fmt(pa.get('delta_mean_date_ret_pct'), '%', signed=True)} "
            f"| {_fmt_ci(pa.get('delta_mean_date_ret_ci95_pct'), '%')} "
            f"| {_fmt(pa.get('delta_date_sortino'), signed=True)} "
            f"| {_fmt(pa.get('delta_max_dd_pct'), 'pp', signed=True)} "
            f"| {_fmt_p(pa.get('p_perm_mean_ret'))} |"
        )

    rn = b.get("vs_matched_pass_random_null") or {}
    rn_p = rn.get("paired_date_bootstrap_vs_expected_null") or {}
    lines.append(
        f"| **Matched-PASS Random Null (Selectivity)** | {_fmt(rn.get('selectivity_alpha_date_pct'), '%', signed=True)} "
        f"| {_fmt_ci(rn.get('selectivity_alpha_date_ci95_pct'), '%')} "
        f"| {_fmt((rn.get('model_vs_null_mc_median') or {}).get('delta_date_sortino'), signed=True)} "
        f"| {_fmt((rn.get('model_vs_null_mc_median') or {}).get('delta_max_dd_pct'), 'pp', signed=True)} "
        f"| {_fmt_p(rn.get('p_perm'))} |"
    )

    ora = b.get("vs_oracle_best_vehicle") or {}
    lines += [
        "",
        f"- **Hindsight Oracle Capture:** Full Opportunity Set = `{_fmt(ora.get('oracle_capture_full_pct'), '%')}` | "
        f"Traded Setups = `{_fmt(ora.get('oracle_capture_traded_pct'), '%')}` | "
        f"Oracle Hit (±100 bps) = `{_fmt(ora.get('oracle_hit_within_100bps_pct'), '%')}`",
        "",
        "## 3. Walk-Forward Stability (`2022–2024` vs `2025–2026`)",
        "",
        "| Window | Dates | Traded | PASS % | CAGR | Date Sortino | Max DD | Win % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wkey, wlbl in (("early_2022_2024", "Early `2022–2024`"), ("late_2025_2026", "Late `2025–2026`")):
        wm = wf[wkey]
        lines.append(
            f"| {wlbl} | {wm['n_dates']} | {wm['n_traded']} | {_fmt(wm['pass_rate_pct'], '%')} "
            f"| {_fmt(wm['annualized_cagr_pct'], '%', signed=True)} | {_fmt(wm['date_portfolio_sortino'])} "
            f"| {_fmt(wm['max_portfolio_drawdown_pct'], '%')} | {_fmt(wm['win_rate_pct'], '%')} |"
        )

    lines += [
        "",
        "## 4. Regime-Stratified Calibration",
        "",
        "### By Trend Regime",
        "| Regime | N | Traded | PASS % | Port Mean | Traded Mean | Win % | Alpha vs `stock_1x` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in rc["by_trend_regime"].items():
        if v["n_total"] == 0:
            continue
        lines.append(
            f"| `{k}` | {v['n_total']} | {v['n_traded']} | {_fmt(v['pass_rate_pct'], '%')} "
            f"| {_fmt(v['portfolio_mean_ret_pct'], '%', signed=True)} | {_fmt(v['traded_mean_ret_pct'], '%', signed=True)} "
            f"| {_fmt(v['traded_win_rate_pct'], '%')} | {_fmt(v['stock_1x_same_setup_alpha_pct'], '%', signed=True)} |"
        )

    lines += [
        "",
        "### By Volatility Regime",
        "| Vol Regime | N | Traded | PASS % | Port Mean | Traded Mean | Win % | Alpha vs `stock_1x` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in rc["by_vol_regime"].items():
        if v["n_total"] == 0:
            continue
        lines.append(
            f"| `{k}` | {v['n_total']} | {v['n_traded']} | {_fmt(v['pass_rate_pct'], '%')} "
            f"| {_fmt(v['portfolio_mean_ret_pct'], '%', signed=True)} | {_fmt(v['traded_mean_ret_pct'], '%', signed=True)} "
            f"| {_fmt(v['traded_win_rate_pct'], '%')} | {_fmt(v['stock_1x_same_setup_alpha_pct'], '%', signed=True)} |"
        )

    lines += [
        "",
        "### By IV Rank Tercile",
        "| IV Rank | N | Traded | PASS % | Port Mean | Traded Mean | Win % | Alpha vs `stock_1x` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in rc["by_iv_rank_tercile"].items():
        if v["n_total"] == 0:
            continue
        lines.append(
            f"| `{k}` | {v['n_total']} | {v['n_traded']} | {_fmt(v['pass_rate_pct'], '%')} "
            f"| {_fmt(v['portfolio_mean_ret_pct'], '%', signed=True)} | {_fmt(v['traded_mean_ret_pct'], '%', signed=True)} "
            f"| {_fmt(v['traded_win_rate_pct'], '%')} | {_fmt(v['stock_1x_same_setup_alpha_pct'], '%', signed=True)} |"
        )

    lines += [
        "",
        "### By Paired 2x ETF Availability (`has_etf_2x`)",
        "| `has_etf_2x` | N | Traded | PASS % | Port Mean | Traded Mean | `etf_2x` Util (Traded) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in rc["by_has_etf_2x"].items():
        if v["n_total"] == 0:
            continue
        util = _fmt(v.get("etf_2x_utilization_of_traded_pct"), "%") if k == "true" else "—"
        lines.append(
            f"| `{k}` | {v['n_total']} | {v['n_traded']} | {_fmt(v['pass_rate_pct'], '%')} "
            f"| {_fmt(v['portfolio_mean_ret_pct'], '%', signed=True)} | {_fmt(v['traded_mean_ret_pct'], '%', signed=True)} "
            f"| {util} |"
        )

    lines += [
        "",
        "### By Vehicle",
        "| Vehicle | N | Share All | Mean Ret | Median Ret | Win % | Alpha vs `stock_1x` | Med Spread |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in rc["by_vehicle"].items():
        if v["n"] == 0:
            continue
        lines.append(
            f"| `{k}` | {v['n']} | {_fmt(v['share_of_all_pct'], '%')} | {_fmt(v['mean_ret_pct'], '%', signed=True)} "
            f"| {_fmt(v['median_ret_pct'], '%', signed=True)} | {_fmt(v['win_rate_pct'], '%')} "
            f"| {_fmt(v['alpha_vs_stock_1x_pct'], '%', signed=True)} | {_fmt(v['median_entry_spread_pct'], '%')} |"
        )

    lines += [
        "",
        "## 5. Eligibility Gates & Blindspots",
        "",
        "| Gate | Status | Value | Threshold |",
        "|---|---|---:|---:|",
    ]
    for gname, g in el["gates"].items():
        val = f"{g['value_pct']}%" if "value_pct" in g and g["value_pct"] is not None else str(g.get("value", "—"))
        lines.append(f"| `{gname}` | {'PASS' if g['passed'] else '**FAIL**'} | {val} | `{g['threshold']}` |")

    if rc["blindspots"]:
        lines.append("")
        lines.append("### Detected Blindspots")
        for bs in rc["blindspots"]:
            lines.append(f"- **[{bs['severity'].upper()}] `{bs['code']}`:** {bs['message']}")

    return "\n".join(lines) + "\n"


def render_comparison_markdown(cmp: Dict[str, Any]) -> str:
    """Render paired Model-vs-Model comparison Markdown for the Release Gate."""
    pd = cmp["paired_deltas"]
    al = cmp["alignment"]
    bs = cmp["baseline_scorecard"]
    cs = cmp["candidate_scorecard"]

    lines = [
        f"# options-alpha-bench v2.1 Paired Comparison — `{cmp['baseline_label']}` vs `{cmp['candidate_label']}`",
        "",
        f"- **Release Gate Verdict:** **`{cmp['release_gate_verdict']}`**",
        f"- **Rationale:** {cmp['rationale']}",
        f"- **Aligned Coverage:** `{al['n_common_setups']}` common setups (`{al['n_both_scored']}` scored in both) across `{al['n_common_dates']}` dates",
        f"- **Eligibility / Score:** `{cmp['baseline_label']}` = `{bs['eligibility_status']}` (`{bs['Alpha_Composite_Score']}`) → "
        f"`{cmp['candidate_label']}` = `{cs['eligibility_status']}` (`{cs['Alpha_Composite_Score']}`)",
        "",
        "## Paired Deltas (`candidate - baseline`, 1,000-iter Date-Block Bootstrap)",
        "",
        "| Metric | Delta | 95% CI | Notes |",
        "|---|---:|---:|---|",
        f"| `delta_sortino` (Date-Portfolio ann.) | {_fmt(pd['delta_sortino'], signed=True)} | {_fmt_ci(pd['delta_sortino_ci95'])} | Higher is better |",
        f"| `delta_per_trade_sortino` (traded) | {_fmt(pd['delta_per_trade_sortino'], signed=True)} | {_fmt_ci(pd['delta_per_trade_sortino_ci95'])} | Higher is better |",
        f"| `delta_max_dd` (pp) | {_fmt(pd['delta_max_dd'], 'pp', signed=True)} | {_fmt_ci(pd['delta_max_dd_ci95'], 'pp')} | Positive = smaller DD |",
        f"| `delta_mean_ret` (date-portfolio) | {_fmt(pd['delta_mean_ret'], '%', signed=True)} | {_fmt_ci(pd['delta_mean_ret_ci95'], '%')} | `p_perm = {_fmt_p(pd['p_perm_mean_ret'])}` |",
        f"| `delta_traded_mean_ret` (traded) | {_fmt(pd['delta_traded_mean_ret'], '%', signed=True)} | {_fmt_ci(pd['delta_traded_mean_ret_ci95'], '%')} | Per traded setup |",
        f"| `delta_cagr_pct` | {_fmt(pd['delta_cagr_pct'], '%', signed=True)} | — | Realized CAGR |",
        f"| `delta_composite_score` | {_fmt(pd['delta_composite_score'], signed=True)} | — | Eligible models only |",
        "",
        "## Trend Regime Deltas",
        "",
        "| Regime | Base PASS % | Cand PASS % | Δ Port Mean Ret | Δ Traded Mean Ret |",
        "|---|---:|---:|---:|---:|",
    ]
    for tr, td in cmp["trend_regime_deltas"].items():
        lines.append(
            f"| `{tr}` | {_fmt(td['baseline_pass_rate_pct'], '%')} | {_fmt(td['candidate_pass_rate_pct'], '%')} "
            f"| {_fmt(td['delta_portfolio_mean_ret_pct'], '%', signed=True)} | {_fmt(td['delta_traded_mean_ret_pct'], '%', signed=True)} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="options-alpha-bench v2.1 Anti-Gaming Scorer, Regime-Calibration Scorecard & Paired Comparator."
    )
    p.add_argument("rows_jsonl", nargs="?", help="Path to single run *_rows.jsonl (read-only)")
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSONL", "CANDIDATE_JSONL"),
        help="Model-vs-Model paired comparison mode (baseline.jsonl candidate.jsonl)",
    )
    p.add_argument("--label", default=None, help="Label for single run")
    p.add_argument("--model", default=None, help="Model identifier override for single run")
    p.add_argument("--setups", default=None, help="Optional setups_v2_real.json path for planned census & SHA binding")
    p.add_argument("--counterfactuals", default=None, help="Optional counterfactuals_v2_real.json path for SHA binding")
    p.add_argument("--n-planned", type=int, default=None, help="Optional planned setup count override (for synthetic tests)")
    p.add_argument("--baseline-label", default=None, help="Label for baseline in --compare mode")
    p.add_argument("--candidate-label", default=None, help="Label for candidate in --compare mode")
    p.add_argument("--out-json", default=None, help="Optional output JSON file path")
    p.add_argument("--out-md", default=None, help="Optional output Markdown file path")
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap iterations (default: 1000)")
    p.add_argument("--block-len", type=int, default=DEFAULT_BLOCK_LEN, help="Date block length (default: 2)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed (default: 42)")
    p.add_argument("--include-equity-curve", action="store_true", help="Include full per-date equity curve in JSON")
    p.add_argument("--format", choices=["md", "json"], default="md", help="Stdout format (default: md)")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Release-gate strict exit mode: return exit code 2 on any provenance, eligibility, custom-feed, or non-PROMOTE failure",
    )
    args = p.parse_args(argv)

    if args.compare:
        result = compare_files(
            args.compare[0],
            args.compare[1],
            baseline_label=args.baseline_label,
            candidate_label=args.candidate_label,
            n_boot=args.n_boot,
            block_len=args.block_len,
            seed=args.seed,
            setups_path=args.setups,
            counterfactuals_path=args.counterfactuals,
            n_planned=args.n_planned,
        )
        md = render_comparison_markdown(result)
    elif args.rows_jsonl:
        result = score_file(
            args.rows_jsonl,
            label=args.label,
            n_boot=args.n_boot,
            block_len=args.block_len,
            seed=args.seed,
            include_equity_curve=args.include_equity_curve,
            setups_path=args.setups,
            counterfactuals_path=args.counterfactuals,
            n_planned=args.n_planned,
            model=args.model,
        )
        md = render_scorecard_markdown(result)
    else:
        p.error("Provide either <rows_jsonl> or --compare <baseline.jsonl> <candidate.jsonl>.")
        return 2

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)

    if args.format == "json":
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(md)
    if args.rows_jsonl:
        prov_res = result.get("provenance") or {}
        integ_res = result.get("integrity") or {}
        if (
            prov_res.get("companion_hash_mismatch") is True
            or prov_res.get("canonical_feed_verified") is False
            or integ_res.get("provenance_integrity_failed") is True
        ):
            mism = prov_res.get("canonical_feed_mismatches") or []
            print(
                f"[scorer_v21] FAIL-CLOSED provenance/integrity rejection: "
                f"companion_hash_mismatch={prov_res.get('companion_hash_mismatch')} "
                f"canonical_feed_verified={prov_res.get('canonical_feed_verified')} "
                f"provenance_integrity_failed={integ_res.get('provenance_integrity_failed')} "
                f"reasons={mism[:5]}",
                file=sys.stderr,
            )
            return 2
        if args.strict and (
            result.get("real_opra_evidence") is not True
            or result.get("promotion_eligible") is not True
            or prov_res.get("custom_feed_used") is True
        ):
            print(
                f"[scorer_v21] STRICT release-gate rejection: "
                f"real_opra_evidence={result.get('real_opra_evidence')} "
                f"promotion_eligible={result.get('promotion_eligible')} "
                f"custom_feed_used={prov_res.get('custom_feed_used')} "
                f"failed_gates={result.get('failed_gates')}",
                file=sys.stderr,
            )
            return 2
    elif args.compare:
        for side_name in ("baseline", "candidate"):
            side_sc = result.get(side_name) or {}
            prov_res = side_sc.get("provenance") or {}
            integ_res = side_sc.get("integrity") or {}
            if (
                prov_res.get("companion_hash_mismatch") is True
                or prov_res.get("canonical_feed_verified") is False
                or integ_res.get("provenance_integrity_failed") is True
            ):
                mism = prov_res.get("canonical_feed_mismatches") or []
                print(
                    f"[scorer_v21] FAIL-CLOSED compare {side_name} provenance/integrity rejection: "
                    f"companion_hash_mismatch={prov_res.get('companion_hash_mismatch')} "
                    f"canonical_feed_verified={prov_res.get('canonical_feed_verified')} "
                    f"provenance_integrity_failed={integ_res.get('provenance_integrity_failed')} "
                    f"reasons={mism[:5]}",
                    file=sys.stderr,
                )
                return 2
        if args.strict and (
            result.get("verdict") != "PROMOTE"
            or not (result.get("comparison") or {}).get("valid")
        ):
            print(
                f"[scorer_v21] STRICT compare rejection: verdict={result.get('verdict')} "
                f"valid={(result.get('comparison') or {}).get('valid')}",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
