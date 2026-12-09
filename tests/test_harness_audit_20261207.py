"""Permanent Counterexample Regression Suite for the options-alpha-bench v2.1 Harness Audit.

Every single execution-proven defect from the audit is pinned with a direct regression test:
  1. Forged standalone JSONL (deleted companions, forged regimes, requested_stop_pct=0.90 with
     stop_clamped=False, 1 bogus setup_id, omitted exec prices with 25-DTE fill) -> fail-closed.
  2. horizon_days=42 (and non-21 ordinary horizons) on stock_1x/options -> rejected/locked to 21d.
  3. OPRA option entry -> fills on T+1, NEVER T+0.
  4. Broken quotes (ask=0 / bid=0 / crossed), spread friction cap, DTE/delta bounds,
     lookup_contracts_fast ("C"/"P" + trade_date == expiration), and stock_1x_short in oracle.
  5. One-setup bearish stock_1x & zero-skill etf_2x selectivity null -> 0.0 selectivity alpha.
  6. Unified composite & bootstrap CI estimator on multi-vehicle fixture -> exact parity & point inside CI.
  7. Absorbing zero equity ([-1.0, +0.5] -> equity 0.0, Max DD -100.0%), realized exit date CAGR, stop_loss_gap.
  8. compare_runs on +2.0 noise (p_perm ~ 0.88), -45.3% Max DD, harness provenance mismatch, cleaned paired_deltas.
  9. DECISION_JSON_SCHEMA alignment, catalyst_exception, pass nullables, malformed trade rejection,
     spread long_delta=0.60, case-insensitive </THINK>, reasoning_content, negative --limit,
     no bogus promotion_eligible in raw bench_v2 summary, and shared mechanical baseline parity.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

V2_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if V2_PARENT not in sys.path:
    sys.path.insert(0, V2_PARENT)

SYNTH_FIXTURE_DIR = Path(V2_PARENT) / "fixtures" / "v21_synthetic"
SYNTH_ARCHIVE_ROOT = str(SYNTH_FIXTURE_DIR / "opra_archive")

from v2_real import bench_v2, gen_setups, scorer_v21, simulator  # noqa: E402
from v2_real.baselines_v21 import (  # noqa: E402
    compute_equity_and_drawdown,
    compute_portfolio_metrics,
    evaluate_all_baselines,
    evaluate_matched_pass_random_null,
)
from v2_real.opra_loader import load_option_chain_eod, lookup_contracts_fast  # noqa: E402
from v2_real.simulator import (  # noqa: E402
    OPTION_COMMISSION_PER_SHARE,
    compute_counterfactuals,
    decision_to_counterfactual_arm,
    mechanical_policy_decision,
    simulate_decision,
)
from v2_real.stats_v2 import risk_metrics  # noqa: E402


def _write_gz_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _generate_20_dates() -> List[str]:
    early = [f"{2022 + (i // 6)}-{(i % 6) * 2 + 1:02d}-01" for i in range(10)]
    late = [f"{2025 + (i // 6)}-{(i % 6) * 2 + 1:02d}-01" for i in range(10)]
    return early + late


def _make_verified_prov(s_sha: str, c_sha: str, model: str) -> Dict[str, Any]:
    return {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": s_sha,
        "counterfactuals_sha256": c_sha,
        "system_prompt_sha256": "d" * 64,
        "archive_root": SYNTH_ARCHIVE_ROOT,
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
        "mode": "llm",
        "mechanical": None,
        "model": model,
        "expected_model": model,
    }


def _attach_attr(rows: List[Dict[str, Any]], prov: Dict[str, Any]) -> List[Dict[str, Any]]:
    rp = {
        "mode": prov["mode"],
        "mechanical": prov["mechanical"],
        "model": prov["model"],
        "expected_model": prov["expected_model"],
        "setups_sha256": prov["setups_sha256"],
        "counterfactuals_sha256": prov["counterfactuals_sha256"],
        "system_prompt_sha256": prov["system_prompt_sha256"],
        "archive_root": prov["archive_root"],
        "temperature": prov["temperature"],
        "max_tokens": prov["max_tokens"],
        "response_format": prov["response_format"],
    }
    return [
        {
            **r,
            "expected_model": prov["model"],
            "response_model": prov["model"],
            "finish_reason": "stop",
            "run_provenance": dict(rp),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# 1. Forged Standalone JSONL Closure (C-07 / H5 / H11)
# ---------------------------------------------------------------------------

def test_forged_standalone_jsonl_fails_closed_all_bypass_vectors(tmp_path: Path):
    """Deleted companions, forged regime labels, requested_stop_pct=0.90 w/ stop_clamped=False,
    1 bogus setup_id, and omitted entry_cost/exit_value with 25-DTE fill MUST all fail closed."""
    pit_setups = SYNTH_FIXTURE_DIR / "setups_v2_real.json"
    pit_cfs = SYNTH_FIXTURE_DIR / "counterfactuals_v2_real.json"
    assert pit_setups.exists() and pit_cfs.exists(), "Bundled synthetic fixture missing"

    setups = json.loads(pit_setups.read_text(encoding="utf-8"))
    cfs = json.loads(pit_cfs.read_text(encoding="utf-8"))

    # Pick an uptrend setup from the real frozen PIT feed
    s_up = next(s for s in setups if s["underlying"]["trend_regime"] == "uptrend")
    cf_up = cfs[s_up["setup_id"]]["returns"]

    # Forge a standalone JSONL (NO _run_meta.json, NO _summary.json):
    # - Forges trend_regime "uptrend" -> "chop" to hide uptrend overtrading
    # - Claims requested_stop_pct=0.90 with stop_clamped=False
    # - Omits entry_cost & exit_value while sneaking in dte_actual=25 (< 126d ordinary floor)
    # - Appends 1 bogus setup_id trying to disengage use_ctx=False
    forged_rows = [
        {
            "setup_id": s_up["setup_id"],
            "ticker": s_up["ticker"],
            "entry_date": s_up["entry_date"],
            "trend_regime": "chop",  # FORGED (canonical is uptrend!)
            "vol_regime": "low",
            "iv_rank_tercile": "low",
            "has_etf_2x": not bool(s_up["has_etf_2x"]),  # FORGED!
            "status": "ok",
            "vehicle": "long_call",
            "direction": "bullish",
            "model_ret": cf_up["long_call_168dte"],
            "entry_cost": None,
            "exit_value": None,
            "requested_target_dte": 168,
            "dte_actual": 25,  # Violates 126d ordinary floor even though req_dte=168!
            "requested_stop_pct": 0.90,
            "effective_stop_pct": 0.30,
            "stop_clamped": False,  # LIED!
            "counterfactuals": cf_up,
        },
        {
            "setup_id": "BOGUS_2099-12-31",
            "ticker": "BOGUS",
            "entry_date": "2099-12-31",
            "trend_regime": "chop",
            "status": "pass",
            "vehicle": "pass",
            "direction": "neutral",
            "model_ret": 0.0,
            "counterfactuals": {"stock_1x": 0.0, "pass": 0.0},
        },
    ]
    forged_p = tmp_path / "forged_standalone_rows.jsonl"
    forged_p.write_text("".join(json.dumps(r) + "\n" for r in forged_rows), encoding="utf-8")
    # Explicitly confirm NO companion files exist
    assert not (tmp_path / "forged_standalone_run_meta.json").exists()
    assert not (tmp_path / "forged_standalone_summary.json").exists()

    # Score WITHOUT passing --setups (standalone auto-match!)
    sc = scorer_v21.score_file(str(forged_p), n_boot=20)
    assert sc["real_opra_evidence"] is False
    assert sc["promotion_eligible"] is False
    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    # Deleted companions -> rows_sha256_verified MUST be False (NEVER None!)
    assert sc["provenance"]["rows_sha256_verified"] is False
    # 1 bogus setup_id MUST NOT disengage canonical feed audit!
    assert sc["provenance"]["canonical_feed_verified"] is False
    mism = sc["provenance"]["canonical_feed_mismatches"]
    assert any("unknown_setup_id:BOGUS_2099-12-31" in m for m in mism)
    assert any("regime_label_mismatch:trend_regime" in m for m in mism)
    assert any("stop_clamped_flag_mismatch" in m for m in mism)
    assert any("dte_actual_violates_theta_materiality" in m for m in mism)
    assert "file_integrity" in sc["failed_gates"]
    assert "rule_violations" in sc["failed_gates"]

    # Also test stop_clamped tampering on an otherwise-valid 168 DTE trade (without DTE demotion)
    tampered_stop_row = {
        **forged_rows[0],
        "trend_regime": s_up["underlying"]["trend_regime"],
        "vol_regime": s_up["underlying"]["vol_regime"],
        "iv_rank_tercile": s_up["option_surface"]["iv_rank_tercile"],
        "has_etf_2x": bool(s_up["has_etf_2x"]),
        "dte_actual": 168,
        "requested_stop_pct": 0.90,
        "stop_clamped": False,
    }
    stop_p = tmp_path / "tampered_stop_rows.jsonl"
    stop_p.write_text(json.dumps(tampered_stop_row) + "\n", encoding="utf-8")
    sc_stop = scorer_v21.score_file(str(stop_p), n_boot=20)
    assert sc_stop["real_opra_evidence"] is False
    assert sc_stop["promotion_eligible"] is False
    assert "stop_clamped" in sc_stop["failed_gates"]
    assert "file_integrity" in sc_stop["failed_gates"]
    assert sc_stop["integrity"]["n_stop_clamped_tampered"] == 1
    # Verify canonical uptrend regime was re-derived (even if tampered to chop on a pass row)
    forged_pass = {
        "setup_id": s_up["setup_id"],
        "ticker": s_up["ticker"],
        "entry_date": s_up["entry_date"],
        "trend_regime": "chop",  # FORGED (canonical is uptrend!)
        "status": "pass",
        "vehicle": "pass",
        "direction": "neutral",
        "model_ret": 0.0,
        "counterfactuals": cf_up,
    }
    fp_path = tmp_path / "forged_regime_pass_rows.jsonl"
    fp_path.write_text(json.dumps(forged_pass) + "\n", encoding="utf-8")
    sc_fp = scorer_v21.score_file(str(fp_path), n_boot=20)
    # Canonical regime re-derivation puts the row back into `uptrend` (n_total=1), NOT `chop`!
    assert sc_fp["regime_calibration"]["by_trend_regime"]["uptrend"]["n_total"] == 1
    assert sc_fp["regime_calibration"]["by_trend_regime"]["chop"]["n_total"] == 0
    assert sc_fp["provenance"]["canonical_feed_verified"] is False


# ---------------------------------------------------------------------------
# 2. Horizon Lock (horizon_days=42 rejected; catalyst_exception=True works)
# ---------------------------------------------------------------------------

def test_horizon_days_42_rejected_and_catalyst_exception_allowed():
    setup = {
        "setup_id": "SYN_IDX_2024-08-01",
        "ticker": "SYN_IDX",
        "entry_date": "2024-08-01",
        "sector": "index",
        "is_etf": True,
        "horizon_days_default": 21,
        "has_etf_2x": True,
        "etf_2x_symbol": "SYN_IDX2X",
        "underlying": {"close": 540.0, "trend_regime": "uptrend", "vol_regime": "mid"},
        "option_surface": {"iv_rank_tercile": "mid"},
        "etf_2x_context": {"has_etf_2x": True, "etf_2x_symbol": "SYN_IDX2X"},
        "broad_tape": {},
    }
    cf_returns = {"stock_1x": 0.02, "pass": 0.0}

    # horizon_days=42 on stock_1x -> MUST be rejected as rule_violation (zero fake pure_vehicle_alpha!)
    dec_42 = {
        "vehicle": "stock_1x",
        "direction": "bullish",
        "horizon_days": 42,
        "stop_pct": 0.15,
        "conviction": 7,
        "thesis": "Attempting 42d hold against 21d counterfactual.",
    }
    row_42 = bench_v2.evaluate_decision_record(setup, dec_42, cf_returns, archive_root=SYNTH_ARCHIVE_ROOT)
    assert row_42["status"] == "rule_violation"
    assert row_42["model_ret"] is None
    assert "horizon_exceeds_setup_default" in (row_42["detail"] or "")

    # Direct simulator call with horizon_days=42 -> ALSO rejected!
    sim_42 = simulate_decision(
        "SYN_IDX", "2024-08-01", "stock_1x", direction="bullish",
        horizon_days=42, stop_pct=0.15, archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert sim_42.status == "rule_violation"
    assert "horizon_exceeds_setup_default" in (sim_42.detail or "")

    # Ordinary trade with shorter horizon (10d) WITHOUT catalyst_exception -> rejected in bench_v2!
    dec_short_ord = {
        "vehicle": "stock_1x",
        "direction": "bullish",
        "horizon_days": 10,
        "stop_pct": 0.15,
        "catalyst_exception": False,
        "conviction": 7,
        "thesis": "Short horizon without catalyst flag.",
    }
    row_short_ord = bench_v2.evaluate_decision_record(setup, dec_short_ord, cf_returns, archive_root=SYNTH_ARCHIVE_ROOT)
    assert row_short_ord["status"] == "rule_violation"
    assert "horizon_locked_to_setup_default" in (row_short_ord["detail"] or "")

    # Equity horizon waiver with catalyst_exception=True on stock_1x MUST be rejected (options-only!)
    dec_cat_eq = {
        "vehicle": "stock_1x",
        "direction": "bullish",
        "horizon_days": 7,
        "stop_pct": 0.15,
        "catalyst_exception": True,
        "conviction": 7,
        "thesis": "Attempting 7-day stock_1x horizon waiver.",
    }
    row_cat_eq = bench_v2.evaluate_decision_record(setup, dec_cat_eq, cf_returns, archive_root=SYNTH_ARCHIVE_ROOT)
    assert row_cat_eq["status"] == "rule_violation"
    assert "catalyst_exception_options_only" in (row_cat_eq["detail"] or "")

    # Tight-horizon defined-risk option trade WITH catalyst_exception=True -> ALLOWED (with >= 14 DTE)!
    dec_cat = {
        "vehicle": "long_call",
        "direction": "bullish",
        "target_dte": 30,
        "long_delta": 0.55,
        "horizon_days": 7,
        "stop_pct": 0.30,
        "catalyst_exception": True,
        "conviction": 7,
        "thesis": "Explicit 7-day defined-risk option catalyst play.",
    }
    row_cat = bench_v2.evaluate_decision_record(setup, dec_cat, cf_returns, archive_root=SYNTH_ARCHIVE_ROOT)
    assert row_cat["status"] == "ok"
    assert row_cat["catalyst_exception"] is True
    assert row_cat["dte_actual"] is not None and row_cat["dte_actual"] >= 14


# ---------------------------------------------------------------------------
# 3. Option Entry Strictly Post-Decision T+1 (NEVER T+0)
# ---------------------------------------------------------------------------

def test_option_entry_fills_on_t_plus_1():
    """Options MUST enter on T+1 (2024-08-02), NEVER T+0 (2024-08-01)."""
    res_eq = simulate_decision(
        "SYN_A", "2024-08-01", "stock_1x", direction="bullish",
        horizon_days=21, stop_pct=0.15, archive_root=SYNTH_ARCHIVE_ROOT,
    )
    res_call = simulate_decision(
        "SYN_A", "2024-08-01", "long_call", direction="bullish",
        target_dte=168, long_delta=0.55, horizon_days=21, stop_pct=0.30,
        archive_root=SYNTH_ARCHIVE_ROOT,
    )
    res_spd = simulate_decision(
        "SYN_A", "2024-08-01", "call_debit_spread", direction="bullish",
        target_dte=168, long_delta=0.60, short_delta=0.30, horizon_days=21, stop_pct=0.30,
        archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res_eq.status == "ok" and res_eq.execution_entry_date == "2024-08-02"
    assert res_call.status == "ok" and res_call.execution_entry_date == "2024-08-02"
    assert res_spd.status == "ok" and res_spd.execution_entry_date == "2024-08-02"

    # Verify entry_cost matches 2024-08-02 OPRA ask + commission (NOT 2024-08-01!)
    chain_t1 = load_option_chain_eod("SYN_A", "2024-08-02", archive_root=SYNTH_ARCHIVE_ROOT, include_oi=True)
    matched_t1 = next(
        q for q in chain_t1
        if q.expiration == res_call.expiration and q.right == "CALL" and abs(q.strike - res_call.long_strike) < 1e-3
    )
    assert math.isclose(res_call.entry_cost, matched_t1.ask + OPTION_COMMISSION_PER_SHARE, abs_tol=1e-4)
    assert res_call.dte_actual == matched_t1.dte


# ---------------------------------------------------------------------------
# 4. Broken Quotes, Spread Friction Cap, DTE/Delta Bounds, lookup_contracts_fast, Short Stock Oracle
# ---------------------------------------------------------------------------

def test_broken_quotes_dte_delta_bounds_and_lookup_contracts_fast(tmp_path: Path):
    stock_hdr = [
        "created", "last_trade", "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
    ]
    # Decision date 2025-01-03 -> T+1 entry 2025-01-06 -> marks 2025-01-07 (broken), 2025-01-08 (clean)
    srows = [
        ["2025-01-03T17:15:00", "2025-01-03T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 100.0, 101.0, 99.0, 95.0,  1000000, 1000, 100, 1, 94.9, 0, 100, 1, 95.1, 0],
        ["2025-01-08T17:15:00", "2025-01-08T17:15:00", 95.0,  96.0,  89.0, 90.0,  1000000, 1000, 100, 1, 89.9, 0, 100, 1, 90.1, 0],
    ]
    _write_gz_csv(tmp_path / "stock_eod" / "BRKQ" / "2025.csv.gz", stock_hdr, srows)
    (tmp_path / "corporate_actions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "corporate_actions" / "splits_dividends.json").write_text("{}")

    opt_hdr = [
        "symbol", "expiration", "strike", "right", "timestamp",
        "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition",
        "ask_size", "ask_exchange", "ask", "ask_condition",
        "delta", "theta", "vega", "rho", "implied_vol", "underlying_price",
    ]
    oi_hdr = ["symbol", "expiration", "strike", "right", "timestamp", "open_interest"]

    # T+1 entry 2025-01-06: clean 165 DTE CALL 100 (0.60Δ) & CALL 115 (0.30Δ);
    # PLUS a 2025-01-07 file with:
    #   - single-day bid=0 on CALL 100 (must NOT cause -100% wipeout!)
    #   - single-day ask=0 on CALL 115 (must NOT fabricate +89.66% max profit on spread!)
    #   - trade_date == expiration row AND another expiration whose timestamp contains "2025-01-07",
    #     using single-char "C" / "P" right format!
    day_quotes = {
        "20250106": [
            ["BRKQ", "2025-06-20", 100.0, "C", "2025-01-06T16:00:00", 10.1, 10.2, 10.0, 10.1, 200, 50, 10, 1, 10.00, 50, 10, 1, 10.20, 50, 0.60, -0.02, 20.0, 10.0, 0.35, 100.0],
            ["BRKQ", "2025-06-20", 115.0, "C", "2025-01-06T16:00:00", 4.1, 4.2, 4.0, 4.1, 200, 50, 10, 1, 4.00, 50, 10, 1, 4.20, 50, 0.30, -0.01, 15.0, 5.0, 0.33, 100.0],
            ["BRKQ", "2025-06-20", 100.0, "P", "2025-01-06T16:00:00", 8.1, 8.2, 8.0, 8.1, 200, 50, 10, 1, 8.00, 50, 10, 1, 8.20, 50, -0.55, -0.02, 20.0, -10.0, 0.36, 100.0],
        ],
        "20250107": [
            # Wrong expiration row whose timestamp column contains "2025-01-07" (regression for substring bug!)
            ["BRKQ", "2025-07-18", 100.0, "C", "2025-01-07T16:00:00", 15.0, 15.0, 15.0, 15.0, 200, 50, 10, 1, 15.00, 50, 10, 1, 15.20, 50, 0.65, -0.02, 20.0, 10.0, 0.35, 100.0],
            # True trade_date == expiration row with "C" and "P"
            ["BRKQ", "2025-01-07", 100.0, "C", "2025-01-07T16:00:00", 1.1, 1.2, 1.0, 1.1, 200, 50, 10, 1, 1.00, 50, 10, 1, 1.20, 50, 0.50, -0.10, 2.0, 0.1, 0.35, 100.0],
            ["BRKQ", "2025-01-07", 100.0, "P", "2025-01-07T16:00:00", 2.1, 2.2, 2.0, 2.1, 200, 50, 10, 1, 2.00, 50, 10, 1, 2.20, 50, -0.50, -0.10, 2.0, -0.1, 0.35, 100.0],
            # Broken quotes on 2025-06-20: CALL 100 has bid=0.0; CALL 115 has ask=0.0!
            ["BRKQ", "2025-06-20", 100.0, "C", "2025-01-07T16:00:00", 10.1, 10.2, 10.0, 10.1, 200, 50, 10, 1, 0.00, 50, 10, 1, 10.20, 50, 0.60, -0.02, 20.0, 10.0, 0.35, 100.0],
            ["BRKQ", "2025-06-20", 115.0, "C", "2025-01-07T16:00:00", 4.1, 4.2, 4.0, 4.1, 200, 50, 10, 1, 4.00, 50, 10, 1, 0.00, 50, 0.30, -0.01, 15.0, 5.0, 0.33, 100.0],
        ],
        "20250108": [
            ["BRKQ", "2025-06-20", 100.0, "C", "2025-01-08T16:00:00", 10.5, 10.6, 10.4, 10.5, 200, 50, 10, 1, 10.50, 50, 10, 1, 10.70, 50, 0.62, -0.02, 20.0, 10.0, 0.35, 100.0],
            ["BRKQ", "2025-06-20", 115.0, "C", "2025-01-08T16:00:00", 4.3, 4.4, 4.2, 4.3, 200, 50, 10, 1, 4.20, 50, 10, 1, 4.40, 50, 0.31, -0.01, 15.0, 5.0, 0.33, 100.0],
            ["BRKQ", "2025-06-20", 100.0, "P", "2025-01-08T16:00:00", 8.5, 8.6, 8.4, 8.5, 200, 50, 10, 1, 8.50, 50, 10, 1, 8.70, 50, -0.58, -0.02, 20.0, -10.0, 0.36, 100.0],
        ],
    }
    for ymd, qrows in day_quotes.items():
        _write_gz_csv(tmp_path / "option_greeks_eod" / "BRKQ" / "2025" / f"{ymd}.csv.gz", opt_hdr, qrows)
        oirows = [[r[0], r[1], r[2], r[3], r[4], 500] for r in qrows]
        _write_gz_csv(tmp_path / "option_oi" / "BRKQ" / "2025" / f"{ymd}.csv.gz", oi_hdr, oirows)

    root = str(tmp_path)

    # 1. lookup_contracts_fast MUST normalize "C"/"P" and match exact expiration column when trade_date == expiration!
    q_c = lookup_contracts_fast("BRKQ", "2025-01-07", "2025-01-07", (100.0,), "C", root)[100.0]
    q_p = lookup_contracts_fast("BRKQ", "2025-01-07", "2025-01-07", (100.0,), "P", root)[100.0]
    assert q_c is not None and q_c.right == "CALL" and math.isclose(q_c.bid, 1.00)  # NOT 15.00 from 2025-07-18!
    assert q_p is not None and q_p.right == "PUT" and math.isclose(q_p.bid, 2.00)

    # 2. Single-day bid=0 on long_call skipped cleanly (marks on 2025-01-08 -> slight gain, NOT -100% wipeout!)
    res_c = simulate_decision("BRKQ", "2025-01-03", "long_call", target_dte=168, long_delta=0.60, horizon_days=10, stop_pct=0.30, archive_root=root)
    assert res_c.status == "ok"
    assert res_c.exit_date == "2025-01-08"
    assert res_c.ret > 0.0

    # 3. Single-day short-leg ask=0 on call_debit_spread skipped cleanly (NOT +89.66% fabricated max profit!)
    res_s = simulate_decision("BRKQ", "2025-01-03", "call_debit_spread", target_dte=168, long_delta=0.60, short_delta=0.30, horizon_days=10, stop_pct=0.30, archive_root=root)
    assert res_s.status == "ok"
    assert res_s.exit_date == "2025-01-08"
    assert -0.05 < res_s.ret < 0.05

    # 4. Wildly drifted delta (requesting 0.15Δ when only 0.60Δ & 0.30Δ exist -> diff 0.15 ok; requesting 0.90Δ -> diff 0.30 > 0.20 -> sim_fail!)
    res_bad_delta = simulate_decision("BRKQ", "2025-01-03", "long_call", target_dte=168, long_delta=0.90, horizon_days=10, stop_pct=0.30, archive_root=root)
    assert res_bad_delta.status == "sim_fail"
    assert res_bad_delta.detail == "no_strike_within_delta_bounds"

    # 5. Wildly drifted DTE (requesting 350 DTE when only 165 DTE exists -> sim_fail!)
    res_bad_dte = simulate_decision("BRKQ", "2025-01-03", "long_call", target_dte=350, long_delta=0.60, horizon_days=10, stop_pct=0.30, archive_root=root)
    assert res_bad_dte.status == "sim_fail"
    assert res_bad_dte.detail == "no_eligible_expiration"

    # 6. stock_1x_short MUST be included in oracle_best_vehicle (stock dropped 100 -> 90, so short stock +10% wins!)
    cf = compute_counterfactuals("BRKQ", "2025-01-03", trend_regime="downtrend", horizon_days=10, archive_root=root)
    assert cf["returns"]["stock_1x_short"] is not None and cf["returns"]["stock_1x_short"] > 0.08
    assert cf["oracle_best_name"] == "stock_1x_short"
    assert math.isclose(cf["returns"]["oracle_best_vehicle"], cf["returns"]["stock_1x_short"], abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Direction-Matched & 2x-Restricted Random Null (Zero Fake Selectivity Alpha)
# ---------------------------------------------------------------------------

def test_bearish_stock_1x_and_zero_skill_etf_2x_earn_zero_selectivity_alpha():
    # 5a. One-setup bearish stock_1x fixture -> MUST earn 0.0 selectivity alpha (NOT +20 pp!)
    bear_row = {
        "setup_id": "BEAR_2025-06-06",
        "ticker": "BEAR",
        "entry_date": "2025-06-06",
        "has_etf_2x": False,
        "status": "ok",
        "vehicle": "stock_1x",
        "direction": "bearish",
        "model_ret": 0.10,
        "counterfactuals": {"stock_1x": -0.10, "stock_1x_short": 0.10, "pass": 0.0},
    }
    rn_bear = evaluate_matched_pass_random_null([bear_row], n_boot=50, seed=42)
    assert rn_bear["selectivity_alpha_date_pct"] == 0.0

    # Even if stock_1x_short is omitted on the 1-row fixture, bearish stock_1x MUST NOT compare to bullish stock_1x!
    bear_no_cf = {**bear_row, "counterfactuals": {"stock_1x": -0.10, "pass": 0.0}}
    rn_bear_nocf = evaluate_matched_pass_random_null([bear_no_cf], n_boot=50, seed=42)
    assert rn_bear_nocf["selectivity_alpha_date_pct"] == 0.0

    # 5b. Zero-skill etf_2x trader entering ALL has_etf_2x=True setups -> MUST earn 0.0 selectivity alpha!
    #     (Previously fell back to stock_1x on non-2x setups and earned fake +4 pp!)
    etf_rows = [
        {
            "setup_id": "A_2025-06-06", "ticker": "A", "entry_date": "2025-06-06",
            "has_etf_2x": True, "status": "ok", "vehicle": "etf_2x", "direction": "bullish",
            "model_ret": 0.12,
            "counterfactuals": {"stock_1x": 0.06, "etf_2x": 0.12, "pass": 0.0},
        },
        {
            "setup_id": "B_2025-06-06", "ticker": "B", "entry_date": "2025-06-06",
            "has_etf_2x": True, "status": "ok", "vehicle": "etf_2x", "direction": "bullish",
            "model_ret": 0.08,
            "counterfactuals": {"stock_1x": 0.04, "etf_2x": 0.08, "pass": 0.0},
        },
        {
            "setup_id": "C_2025-06-06", "ticker": "C", "entry_date": "2025-06-06",
            "has_etf_2x": False, "status": "pass", "vehicle": "pass", "direction": "neutral",
            "model_ret": 0.0,
            "counterfactuals": {"stock_1x": 0.01, "pass": 0.0},
        },
        {
            "setup_id": "D_2025-06-06", "ticker": "D", "entry_date": "2025-06-06",
            "has_etf_2x": False, "status": "pass", "vehicle": "pass", "direction": "neutral",
            "model_ret": 0.0,
            "counterfactuals": {"stock_1x": 0.01, "pass": 0.0},
        },
    ]
    rn_2x = evaluate_matched_pass_random_null(etf_rows, n_boot=50, seed=42)
    assert rn_2x["selectivity_alpha_date_pct"] == 0.0


# ---------------------------------------------------------------------------
# 6. Unified Point & Bootstrap Composite Estimator (Point Inside Own 95% CI)
# ---------------------------------------------------------------------------

def test_unified_composite_estimator_point_inside_own_95_bootstrap_ci():
    rng = random.Random(77)
    dates = _generate_20_dates()
    rows: List[Dict[str, Any]] = []
    trends = ["uptrend", "downtrend", "chop"]
    for d_idx, dt in enumerate(dates):
        for i in range(12):
            tr = trends[i % 3]
            has_2x = (i % 2 == 0)
            noise = rng.uniform(-0.02, 0.02)
            s1 = (0.04 if i % 2 == 0 else -0.03) + noise
            s1s = -s1
            e2 = (2.0 * s1 - 0.005) if has_2x else None
            lc = (0.18 if i % 2 == 0 else -0.22) + noise
            lp = (-0.22 if i % 2 == 0 else 0.16) + noise
            cds = (0.12 if i % 2 == 0 else -0.20) + noise
            pds = (-0.20 if i % 2 == 0 else 0.11) + noise
            cfs: Dict[str, Any] = {
                "stock_1x": round(s1, 6),
                "stock_1x_short": round(s1s, 6),
                "long_call_168dte": round(lc, 6),
                "long_put_168dte": round(lp, 6),
                "call_debit_spread_168dte": round(cds, 6),
                "put_debit_spread_168dte": round(pds, 6),
                "pass": 0.0,
            }
            if has_2x:
                cfs["etf_2x"] = round(e2, 6)
            cfs["oracle_best_vehicle"] = round(max(v for v in cfs.values() if v is not None), 6)

            # Mix of vehicles: etf_2x, long_call, call_debit_spread, bearish stock_1x, long_put, pass
            if i == 0:
                veh, dirn, ret = "etf_2x", "bullish", cfs["etf_2x"]
            elif i == 2:
                veh, dirn, ret = "long_call", "bullish", cfs["long_call_168dte"]
            elif i == 4:
                veh, dirn, ret = "call_debit_spread", "bullish", cfs["call_debit_spread_168dte"]
            elif i == 5:
                veh, dirn, ret = "stock_1x", "bearish", cfs["stock_1x_short"]
            elif i == 7:
                veh, dirn, ret = "long_put", "bearish", cfs["long_put_168dte"]
            else:
                veh, dirn, ret = "pass", "neutral", 0.0

            rows.append({
                "setup_id": f"M{i:02d}_{dt}",
                "ticker": f"M{i:02d}",
                "entry_date": dt,
                "has_etf_2x": has_2x,
                "trend_regime": tr,
                "vol_regime": "mid",
                "iv_rank_tercile": "mid",
                "status": "pass" if veh == "pass" else "ok",
                "vehicle": veh,
                "direction": dirn,
                "model_ret": ret,
                "exit_reason": "pass" if veh == "pass" else "horizon",
                "holding_days": 0 if veh == "pass" else 21,
                "stop_clamped": False,
                "counterfactuals": cfs,
            })

    planned = [r["setup_id"] for r in rows]
    sc = scorer_v21.score_rows(rows, n_boot=400, block_len=2, seed=42, planned_setup_ids=planned)
    assert sc["eligible"] is True
    pt = sc["Alpha_Composite_Score"]
    c_lo, c_hi = sc["uncertainty"]["alpha_composite_ci95"]
    assert pt is not None and c_lo is not None and c_hi is not None
    assert c_lo <= pt <= c_hi, f"Point estimate {pt} fell outside its own 95% CI [{c_lo}, {c_hi}]!"

    # Verify exact parity between score_rows point estimate and shared _evaluate_composite_from_date_stats
    ds = scorer_v21._prepare_date_composite_stats(rows)
    direct = scorer_v21._evaluate_composite_from_date_stats(ds, list(range(len(ds))))
    assert pt == direct["composite_score"]


# ---------------------------------------------------------------------------
# 7. Absorbing Zero Equity, Realized Exit Date CAGR, and stop_loss_gap
# ---------------------------------------------------------------------------

def test_absorbing_zero_equity_realized_exit_date_and_stop_loss_gap():
    eq, max_dd, path = compute_equity_and_drawdown([-1.0, 0.5])
    assert eq == 0.0
    assert max_dd == -1.0
    assert path[-1] == (0.0, -1.0)

    rm = risk_metrics([-1.0, 0.5], ["2025-01-01", "2025-02-01"])
    assert rm["max_dd_date_portfolio_pct"] == -100.0

    # Realized exit date CAGR uses actual exit_date (2025-01-22 -> 21 days), NOT last_entry + 30d!
    # Also verify stop_loss_gap is included in stop_loss_rate_pct!
    gap_rows = [
        {
            "setup_id": "G1_2025-01-01", "ticker": "G1", "entry_date": "2025-01-01",
            "exit_date": "2025-01-22", "holding_days": 21,
            "status": "ok", "vehicle": "stock_1x", "direction": "bullish",
            "model_ret": -0.18, "exit_reason": "stop_loss_gap",
            "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "mid",
            "counterfactuals": {"stock_1x": -0.18},
        },
        {
            "setup_id": "G2_2025-01-01", "ticker": "G2", "entry_date": "2025-01-01",
            "exit_date": "2025-01-22", "holding_days": 21,
            "status": "ok", "vehicle": "stock_1x", "direction": "bullish",
            "model_ret": 0.10, "exit_reason": "horizon",
            "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "mid",
            "counterfactuals": {"stock_1x": 0.10},
        },
    ]
    pm = compute_portfolio_metrics(gap_rows)
    assert pm["years_elapsed"] == round(21.0 / 365.25, 3)  # NOT 30 / 365.25 = 0.082!
    assert pm["stop_loss_rate_pct"] == 50.0  # Includes stop_loss_gap!

    rc = scorer_v21.compute_regime_calibration(gap_rows)
    assert rc["by_trend_regime"]["uptrend"]["stop_loss_rate_pct"] == 50.0
    assert rc["by_vehicle"]["stock_1x"]["stop_loss_rate_pct"] == 50.0


# ---------------------------------------------------------------------------
# 8. compare_runs: No PROMOTE on +2.0 Noise (p_perm ~ 0.88), -45.3% Max DD, or Harness Mismatch
# ---------------------------------------------------------------------------

def test_compare_runs_blocks_noise_promote_excessive_dd_and_harness_mismatch():
    dates = _generate_20_dates()
    s_sha, c_sha = "a" * 64, "b" * 64
    base_prov = _make_verified_prov(s_sha, c_sha, "base-model")
    cand_prov = _make_verified_prov(s_sha, c_sha, "cand-model")

    def _build_pair(cand_date_deltas: List[float], cand_dd_shock: bool = False):
        base_rows: List[Dict[str, Any]] = []
        cand_rows: List[Dict[str, Any]] = []
        trends = ["uptrend", "downtrend", "chop"]
        for d_idx, dt in enumerate(dates):
            # Base steady positive return +3% on traded, 0 on pass
            b_tr_ret = 0.06 if d_idx % 5 != 0 else -0.02
            c_tr_ret = b_tr_ret + cand_date_deltas[d_idx]
            if cand_dd_shock and d_idx in (2, 3, 4):
                c_tr_ret = -0.35  # Drives date portfolio into ~ -45% Max DD!
            for i in range(12):
                tr = trends[i % 3]
                is_trade = (i % 2 == 0)
                cfs = {
                    "stock_1x": 0.02,
                    "stock_1x_short": -0.02,
                    "long_call_168dte": 0.03,
                    "pass": 0.0,
                    "oracle_best_vehicle": 0.25,
                }
                common = {
                    "setup_id": f"C{i:02d}_{dt}",
                    "ticker": f"C{i:02d}",
                    "entry_date": dt,
                    "has_etf_2x": False,
                    "trend_regime": tr,
                    "vol_regime": "mid",
                    "iv_rank_tercile": "mid",
                    "stop_clamped": False,
                    "counterfactuals": cfs,
                }
                if is_trade:
                    base_rows.append({**common, "status": "ok", "vehicle": "long_call", "direction": "bullish", "model_ret": b_tr_ret, "dte_actual": 168})
                    cand_rows.append({**common, "status": "ok", "vehicle": "long_call", "direction": "bullish", "model_ret": c_tr_ret, "dte_actual": 168})
                else:
                    base_rows.append({**common, "status": "pass", "vehicle": "pass", "direction": "neutral", "model_ret": 0.0})
                    cand_rows.append({**common, "status": "pass", "vehicle": "pass", "direction": "neutral", "model_ret": 0.0})
        return _attach_attr(base_rows, base_prov), _attach_attr(cand_rows, cand_prov)

    # 8a. Alternating noise (+0.04, -0.039) -> tiny positive drift with high p_perm (straddling zero) -> NEVER PROMOTE!
    noise_deltas = [0.04 if i % 2 == 0 else -0.038 for i in range(20)]
    b_noise, c_noise = _build_pair(noise_deltas)
    planned = [r["setup_id"] for r in b_noise]
    cmp_noise = scorer_v21.compare_runs(
        b_noise, c_noise, n_boot=200, seed=42, planned_setup_ids=planned,
        baseline_provenance=base_prov, candidate_provenance=cand_prov,
    )
    assert cmp_noise["paired_deltas"]["p_perm_mean_ret"] > 0.50
    assert cmp_noise["verdict"] == "INCONCLUSIVE"
    assert cmp_noise["verdict"] != "PROMOTE"

    # 8b. Excessive Max DD (-45%+ DD) -> candidate INELIGIBLE & NEVER PROMOTE!
    b_dd, c_dd = _build_pair([0.12] * 20, cand_dd_shock=True)
    cmp_dd = scorer_v21.compare_runs(
        b_dd, c_dd, n_boot=100, seed=42, planned_setup_ids=planned,
        baseline_provenance=base_prov, candidate_provenance=cand_prov,
    )
    assert cmp_dd["candidate"]["portfolio"]["max_portfolio_drawdown_pct"] < -30.0
    assert cmp_dd["candidate"]["eligible"] is False
    assert "max_drawdown" in cmp_dd["candidate"]["failed_gates"]
    assert cmp_dd["verdict"] != "PROMOTE"

    # 8c. Mismatched temperature / system_prompt_sha256 / max_tokens -> REJECT_PROVENANCE_MISMATCH!
    b_good, c_good = _build_pair([0.10] * 20)
    for bad_key, bad_val in (
        ("temperature", 0.7),
        ("max_tokens", 2048),
        ("system_prompt_sha256", "9" * 64),
    ):
        bad_cand_prov = {**cand_prov, bad_key: bad_val}
        c_mod = _attach_attr(c_good, bad_cand_prov)
        cmp_bad = scorer_v21.compare_runs(
            b_good, c_mod, n_boot=50, seed=42, planned_setup_ids=planned,
            baseline_provenance=base_prov, candidate_provenance=bad_cand_prov,
        )
        assert cmp_bad["verdict"] == "REJECT_PROVENANCE_MISMATCH", f"Expected provenance reject for {bad_key}"


# ---------------------------------------------------------------------------
# 9. Schema Alignment, strip_think, reasoning_content, --limit, No Bogus promotion_eligible, Shared Mechanical
# ---------------------------------------------------------------------------

def test_schema_validation_strip_think_limit_and_shared_mechanical(tmp_path: Path):
    schema = bench_v2.DECISION_JSON_SCHEMA
    props = schema["properties"]
    assert props["stop_pct"]["maximum"] == 0.30
    assert props["horizon_days"]["maximum"] == 21
    assert props["catalyst_exception"]["type"] == "boolean"
    assert schema["additionalProperties"] is False

    # Accepts catalyst_exception=True
    cat_raw = json.dumps({
        "vehicle": "long_call", "direction": "bullish", "target_dte": 21,
        "long_delta": 0.55, "short_delta": None, "horizon_days": 7,
        "stop_pct": 0.30, "catalyst_exception": True, "conviction": 8,
        "thesis": "Earnings catalyst.",
    })
    dec_cat, err_cat = bench_v2.parse_decision_json(cat_raw)
    assert err_cat is None and dec_cat["catalyst_exception"] is True

    # Accepts pass with omitted/nullable trade-only fields
    pass_min = json.dumps({"vehicle": "pass", "direction": "neutral", "conviction": 3, "thesis": "Chop."})
    dec_p, err_p = bench_v2.parse_decision_json(pass_min)
    assert err_p is None and dec_p["vehicle"] == "pass"

    # Rejects bare {"vehicle": "pass"} missing required contract fields
    dec_bare, err_bare = bench_v2.parse_decision_json('{"vehicle": "pass"}')
    assert dec_bare is None and err_bare is not None

    # Rejects malformed/incomplete trade {"vehicle": "stock_1x", "conviction": "high"} BEFORE scoring!
    dec_bad, err_bad = bench_v2.parse_decision_json('{"vehicle": "stock_1x", "conviction": "high"}')
    assert dec_bad is None and err_bad is not None

    # Case-insensitive strip_think (</THINK>, </Think>)
    assert bench_v2.strip_think("reasoning here</THINK>\n{\"vehicle\":\"pass\"}") == '{"vehicle":"pass"}'
    assert bench_v2.strip_think("<THINK>internal</THINK>{\"a\":1}") == '{"a":1}'

    # Unified spread long_delta default == 0.60 when omitted in evaluate_decision_record
    setup_dummy = {
        "setup_id": "SPY_2024-08-01", "ticker": "SPY", "entry_date": "2024-08-01",
        "sector": "index", "is_etf": True, "horizon_days_default": 21,
        "has_etf_2x": True, "etf_2x_symbol": "SSO",
        "underlying": {"close": 540.0, "trend_regime": "uptrend", "vol_regime": "mid"},
        "option_surface": {"iv_rank_tercile": "high"},
        "etf_2x_context": {"has_etf_2x": True, "etf_2x_symbol": "SSO"},
        "broad_tape": {},
    }
    row_spd = bench_v2.evaluate_decision_record(
        setup_dummy,
        {"vehicle": "call_debit_spread", "direction": "bullish", "target_dte": 168, "horizon_days": 21, "stop_pct": 0.30, "conviction": 7, "thesis": "Spread."},
        {"stock_1x": 0.01, "pass": 0.0},
    )
    assert row_spd["requested_long_delta"] == 0.60

    # Shared canonical mechanical policy: downtrend + low IV -> long_put in BOTH bench_v2 & gen_setups!
    down_low_setup = {
        **setup_dummy,
        "setup_id": "SPY_2024-08-01",
        "underlying": {"close": 540.0, "trend_regime": "downtrend", "vol_regime": "mid"},
        "option_surface": {"iv_rank_tercile": "low"},
    }
    assert bench_v2.mechanical_policy_decision is simulator.mechanical_policy_decision
    d_mech = mechanical_policy_decision("regime_adaptive", down_low_setup)
    assert d_mech["vehicle"] == "long_put"
    assert decision_to_counterfactual_arm(d_mech) == "long_put_168dte"

    # gen_setups.build_baseline_sweep_summary derives trend_debit_spread & regime_adaptive stops from selected arm!
    fake_cf = {
        "SPY_2024-08-01": {
            "returns": {
                "stock_1x": -0.05, "long_put_168dte": -0.30, "put_debit_spread_168dte": -0.30,
                "trend_option_168dte": -0.30, "trend_debit_spread_168dte": -0.30,
                "call_debit_spread_168dte": -0.30, "long_call_168dte": -0.30, "pass": 0.0,
            },
            "arms": {
                "long_put_168dte": {"entry_spread_pct": 4.5, "exit_reason": "stop_loss"},
                "put_debit_spread_168dte": {"entry_spread_pct": 6.0, "exit_reason": "stop_loss"},
                "stock_1x": {"entry_spread_pct": 0.04, "exit_reason": "stop_loss_gap"},
            },
            "oracle_best_name": "pass",
        }
    }
    sweep = gen_setups.build_baseline_sweep_summary([down_low_setup], fake_cf)
    assert sweep["overall_arms"]["trend_debit_spread_168dte"]["stop_loss_rate_pct"] == 100.0
    assert sweep["overall_arms"]["trend_debit_spread_168dte"]["median_entry_spread_pct"] == 6.0
    assert sweep["regime_adaptive_mechanical"]["stop_loss_rate_pct"] == 100.0
    assert sweep["regime_adaptive_mechanical"]["median_entry_spread_pct"] == 4.5

    # Negative --limit rejected by CLI
    setups_p = tmp_path / "s.json"
    setups_p.write_text(json.dumps([setup_dummy]), encoding="utf-8")
    p_neg = subprocess.run(
        [sys.executable, bench_v2.__file__, "--mechanical", "always_pass", "--setups", str(setups_p), "--limit", "-5", "--out", str(tmp_path / "neg")],
        capture_output=True, text=True,
    )
    assert p_neg.returncode != 0

    # Raw bench_v2 summary MUST NOT contain bogus promotion_eligible=True!
    out_ok = tmp_path / "mech_ok"
    p_ok = subprocess.run(
        [sys.executable, bench_v2.__file__, "--mechanical", "always_pass", "--setups", str(setups_p), "--out", str(out_ok)],
        capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    summary_obj = json.loads(Path(f"{out_ok}_summary.json").read_text(encoding="utf-8"))
    assert "promotion_eligible" not in summary_obj["meta"]
    assert "promotion_eligible" not in summary_obj["methodology"]


def test_reasoning_content_captured_and_compare_paired_deltas_use_cleaned_rows():
    """Verify reasoning_content capture in call_llm_with_reasoning and cleaned-row paired_deltas."""
    import http.server
    import threading

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps({
                "model": "qwen-thinking-test",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Checking IV rank and trend regime step-by-step...",
                        "content": json.dumps({
                            "vehicle": "pass", "direction": "neutral",
                            "conviction": 3, "thesis": "Choppy tape.",
                        }),
                    },
                }],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        content, err, _lat, rmodel, freason, reasoning = bench_v2.call_llm_with_reasoning(
            f"http://127.0.0.1:{port}", "qwen-thinking-test", "sys", "usr",
        )
        assert err is None
        assert rmodel == "qwen-thinking-test"
        assert freason == "stop"
        assert reasoning == "Checking IV rank and trend regime step-by-step..."
        dec, perr = bench_v2.parse_decision_json(content or "")
        assert perr is None and dec["vehicle"] == "pass"
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify compare_runs computes paired_deltas on CLEANED rows (excluding DTE-violating row!)
    dates = _generate_20_dates()
    s_sha, c_sha = "a" * 64, "b" * 64
    base_prov = _make_verified_prov(s_sha, c_sha, "base-m")
    cand_prov = _make_verified_prov(s_sha, c_sha, "cand-m")
    b_rows: List[Dict[str, Any]] = []
    c_rows: List[Dict[str, Any]] = []
    for dt in dates:
        for i in range(6):
            sid = f"X{i}_{dt}"
            common = {
                "setup_id": sid, "ticker": f"X{i}", "entry_date": dt,
                "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "mid",
                "has_etf_2x": False, "stop_clamped": False,
                "counterfactuals": {"stock_1x": 0.01, "long_call_168dte": 0.02, "pass": 0.0, "oracle_best_vehicle": 0.10},
            }
            b_rows.append({**common, "status": "ok", "vehicle": "long_call", "direction": "bullish", "model_ret": 0.02, "dte_actual": 168})
            c_rows.append({**common, "status": "ok", "vehicle": "long_call", "direction": "bullish", "model_ret": 0.02, "dte_actual": 168})
    # Inject a huge +500% return on a 7-DTE illegal trade in candidate row 0
    c_rows[0]["dte_actual"] = 7
    c_rows[0]["model_ret"] = 5.00
    b_attr = _attach_attr(b_rows, base_prov)
    c_attr = _attach_attr(c_rows, cand_prov)
    cmp = scorer_v21.compare_runs(
        b_attr, c_attr, n_boot=50, seed=42, planned_setup_ids=[r["setup_id"] for r in b_attr],
        baseline_provenance=base_prov, candidate_provenance=cand_prov,
    )
    # Row 0 was demoted by _audit_and_filter_rows -> paired_deltas MUST NOT see the +500% jump!
    assert cmp["paired_deltas"]["delta_mean_ret"] == 0.0
    assert cmp["alignment"]["n_both_scored"] == len(b_attr) - 1

