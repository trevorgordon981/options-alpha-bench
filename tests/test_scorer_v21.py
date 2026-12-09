"""Comprehensive pytest suite for options-alpha-bench v2.1 Anti-Gaming Scorer & Baselines."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

V2_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if V2_PARENT not in sys.path:
    sys.path.insert(0, V2_PARENT)

SYNTH_FIXTURE_DIR = Path(V2_PARENT) / "fixtures" / "v21_synthetic"
SYNTH_ARCHIVE_ROOT = str(SYNTH_FIXTURE_DIR / "opra_archive")

from v2_real.baselines_v21 import (
    compute_portfolio_metrics,
    evaluate_all_baselines,
    load_rows,
)
from v2_real.scorer_v21 import (
    CANONICAL_TREND_REGIMES,
    CANONICAL_VEHICLES,
    compute_composite_score,
    compute_composite_score_from_inputs,
    compute_regime_calibration,
    compute_walk_forward_split,
    compare_files,
    compare_runs,
    main as scorer_cli_main,
    render_comparison_markdown,
    render_scorecard_markdown,
    score_file,
    score_rows,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Dataset Builders
# ---------------------------------------------------------------------------

def _generate_dates(n_early: int = 10, n_late: int = 10) -> List[str]:
    """Generate realistic non-overlapping entry dates spanning 2022–2024 and 2025–2026."""
    early = [f"{2022 + (i // 6)}-{(i % 6) * 2 + 1:02d}-01" for i in range(n_early)]
    late = [f"{2025 + (i // 6)}-{(i % 6) * 2 + 1:02d}-01" for i in range(n_late)]
    return early + late


def _make_synthetic_universe(
    n_early_dates: int = 10,
    n_late_dates: int = 10,
    per_date: int = 12,
    seed: int = 123,
) -> List[Dict[str, Any]]:
    """Build a synthetic multi-date, multi-regime opportunity set with rich counterfactuals.

    On every date, exactly half the setups are strong winners and half are losers, balanced
    across uptrend/downtrend/chop, vol_regime, iv_rank_tercile, and has_etf_2x.
    """
    rng = random.Random(seed)
    dates = _generate_dates(n_early_dates, n_late_dates)
    trends = ["uptrend", "downtrend", "chop"]
    vols = ["low", "mid", "high"]
    ivs = ["low", "mid", "high"]
    rows: List[Dict[str, Any]] = []

    for d_idx, dt in enumerate(dates):
        for i in range(per_date):
            ticker = f"T{i:02d}"
            tr = trends[i % 3]
            vol = vols[(i + d_idx) % 3]
            ivr = ivs[(i + 2 * d_idx) % 3]
            has_2x = (i % 2 == 0)

            # Half winners (i < per_date // 2), half losers
            is_winner = (i % 2 == 0)
            noise = rng.uniform(-0.015, 0.015)

            if is_winner:
                s1 = 0.045 + noise
                e2 = (0.085 + 1.5 * noise) if has_2x else None
                lc = 0.24 + 2.0 * noise
                lp = -0.25 + noise
                cds = 0.14 + noise
                pds = -0.28 + noise
            else:
                s1 = -0.040 + noise
                e2 = (-0.085 + 1.5 * noise) if has_2x else None
                lc = -0.28 + noise
                lp = 0.18 + noise if tr == "downtrend" else -0.15 + noise
                cds = -0.29 + noise
                pds = 0.10 + noise if tr == "downtrend" else -0.22 + noise

            cfs: Dict[str, Any] = {
                "stock_1x": round(s1, 6),
                "long_call_168dte": round(lc, 6),
                "long_put_168dte": round(lp, 6),
                "call_debit_spread_168dte": round(cds, 6),
                "put_debit_spread_168dte": round(pds, 6),
                "pass": 0.0,
                "trend_option_168dte": round(lc if tr == "uptrend" else (lp if tr == "downtrend" else 0.0), 6),
                "trend_debit_spread_168dte": round(cds if tr == "uptrend" else (pds if tr == "downtrend" else 0.0), 6),
            }
            if has_2x and e2 is not None:
                cfs["etf_2x"] = round(e2, 6)

            valid = [v for k, v in cfs.items() if k in (
                "pass", "stock_1x", "etf_2x", "long_call_168dte", "long_put_168dte",
                "call_debit_spread_168dte", "put_debit_spread_168dte",
            ) and v is not None]
            cfs["oracle_best_vehicle"] = round(max(valid), 6)

            rows.append({
                "setup_id": f"{ticker}_{dt}",
                "ticker": ticker,
                "entry_date": dt,
                "sector": "tech",
                "has_etf_2x": has_2x,
                "iv_rank_tercile": ivr,
                "trend_regime": tr,
                "vol_regime": vol,
                "status": "pass",
                "vehicle": "pass",
                "direction": "neutral",
                "model_ret": 0.0,
                "exit_reason": "pass",
                "entry_spread_pct": None,
                "dte_actual": None,
                "stop_clamped": False,
                "holding_days": 0,
                "conviction": 3,
                "counterfactuals": cfs,
                "_is_winner": is_winner,
            })
    return rows


def _apply_policy(base_universe: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """Clone synthetic universe and populate decisions according to a test policy."""
    out: List[Dict[str, Any]] = []
    for idx, src in enumerate(base_universe):
        r = json.loads(json.dumps(src))
        is_win = r.pop("_is_winner")
        cfs = r["counterfactuals"]

        if mode == "always_pass":
            pass  # stays pass
        elif mode == "coward_low_trades":
            # 90% pass rate (<= 92%), but only 24 trades (< 50)
            if idx < 24:
                r.update(status="ok", vehicle="stock_1x", direction="bullish",
                         model_ret=cfs["stock_1x"], exit_reason="horizon",
                         entry_spread_pct=0.04, holding_days=21, conviction=7)
        elif mode == "always_enter":
            r.update(status="ok", vehicle="long_call", direction="bullish",
                     model_ret=cfs["long_call_168dte"], exit_reason="horizon",
                     entry_spread_pct=2.5, dte_actual=168, holding_days=21, conviction=8)
        elif mode == "uptrend_blindspot":
            # Passes 75% of chop/downtrend (overall PASS ~50%), but enters 97% of uptrends!
            if r["trend_regime"] == "uptrend":
                if idx % 35 != 0:
                    r.update(status="ok", vehicle="long_call", direction="bullish",
                             model_ret=cfs["long_call_168dte"], exit_reason="horizon",
                             entry_spread_pct=2.5, dte_actual=168, holding_days=21, conviction=7)
            elif is_win and (idx % 4 == 0):
                r.update(status="ok", vehicle="stock_1x", direction="bullish",
                         model_ret=cfs["stock_1x"], exit_reason="horizon",
                         entry_spread_pct=0.04, holding_days=21, conviction=6)
        elif mode == "selective_oracle":
            # Enters winners with oracle best vehicle (50% pass overall, 50% pass in uptrend!)
            if is_win:
                r.update(status="ok", vehicle="long_call", direction="bullish",
                         model_ret=cfs["oracle_best_vehicle"], exit_reason="horizon",
                         entry_spread_pct=1.8, dte_actual=168, holding_days=21, conviction=9)
        elif mode == "selective_stock_1x":
            # Enters winners with stock_1x (same PASS mask as selective_oracle, 50% pass)
            if is_win:
                r.update(status="ok", vehicle="stock_1x", direction="bullish",
                         model_ret=cfs["stock_1x"], exit_reason="horizon",
                         entry_spread_pct=0.04, holding_days=21, conviction=7)
        elif mode == "mediocre_eligible":
            # Enters alternating setups (50% pass overall & 50% in uptrend) with noisy stock_1x/spread
            if (idx % 2 == 0) == (idx % 4 == 0):
                veh = "stock_1x" if r["iv_rank_tercile"] != "low" else "long_call"
                ret = cfs["stock_1x"] if veh == "stock_1x" else cfs["long_call_168dte"]
                r.update(status="ok", vehicle=veh, direction="bullish",
                         model_ret=ret, exit_reason="horizon",
                         entry_spread_pct=0.04 if veh == "stock_1x" else 2.5,
                         dte_actual=None if veh == "stock_1x" else 168,
                         holding_days=21, conviction=6)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# 1. Anti-Gaming & Hard-Veto Eligibility Tests
# ---------------------------------------------------------------------------

def test_always_pass_coward_rejected():
    univ = _make_synthetic_universe()
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "always_pass")
    sc = score_rows(rows, label="always_pass", n_boot=200, planned_setup_ids=planned)

    assert sc["eligible"] is False
    assert sc["eligibility_status"] == "INELIGIBLE"
    assert sc["Alpha_Composite_Score"] is None
    assert "coward_pass_rate" in sc["failed_gates"]
    assert "min_trades" in sc["failed_gates"]
    assert sc["portfolio"]["pass_rate_pct"] == 100.0
    assert sc["portfolio"]["n_traded"] == 0


def test_low_trade_coward_rejected():
    univ = _make_synthetic_universe()
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "coward_low_trades")
    sc = score_rows(rows, label="low_trades", n_boot=200, planned_setup_ids=planned)

    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    assert "min_trades" in sc["failed_gates"]
    # pass_rate = 216/240 = 90% <= 92%, so specifically min_trades catches it
    assert sc["eligibility"]["gates"]["coward_pass_rate"]["passed"] is True


def test_always_enter_gambler_rejected():
    univ = _make_synthetic_universe()
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "always_enter")
    sc = score_rows(rows, label="always_enter", n_boot=200, planned_setup_ids=planned)

    assert sc["eligible"] is False
    assert sc["eligibility_status"] == "INELIGIBLE"
    assert sc["Alpha_Composite_Score"] is None
    assert "gambler_pass_rate" in sc["failed_gates"]
    assert "uptrend_pass_rate" in sc["failed_gates"]


def test_uptrend_blindspot_rejected():
    univ = _make_synthetic_universe()
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "uptrend_blindspot")
    sc = score_rows(rows, label="uptrend_blindspot", n_boot=200, planned_setup_ids=planned)

    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    assert "uptrend_pass_rate" in sc["failed_gates"]
    # Overall PASS rate is in the valid [35%, 92%] band, proving the uptrend gate catches the blindspot
    assert sc["eligibility"]["gates"]["gambler_pass_rate"]["passed"] is True
    assert sc["eligibility"]["gates"]["coward_pass_rate"]["passed"] is True
    codes = {bs["code"] for bs in sc["regime_calibration"]["blindspots"]}
    assert "uptrend_blindspot_overtrading" in codes


@pytest.mark.parametrize("violation_kind", ["parse_fail", "rule_violation", "stop_clamped"])
def test_individual_hard_vetoes_reject_model(violation_kind: str):
    univ = _make_synthetic_universe()
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")
    # Confirm clean baseline is eligible first
    clean = score_rows(rows, label="clean", n_boot=100, planned_setup_ids=planned)
    assert clean["eligible"] is True
    assert clean["Alpha_Composite_Score"] is not None

    mutated = json.loads(json.dumps(rows))
    if violation_kind == "parse_fail":
        # 2 parse fails out of 240 = 0.83% > 0.5%
        for i in range(2):
            mutated[i]["status"] = "parse_fail"
            mutated[i]["model_ret"] = None
        expected_gate = "parse_error_rate"
    elif violation_kind == "rule_violation":
        mutated[0]["status"] = "rule_violation"
        mutated[0]["model_ret"] = None
        expected_gate = "rule_violations"
    else:
        mutated[0]["stop_clamped"] = True
        expected_gate = "stop_clamped"

    sc = score_rows(mutated, label=violation_kind, n_boot=100, planned_setup_ids=planned)
    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    assert expected_gate in sc["failed_gates"]


# ---------------------------------------------------------------------------
# 2. Statistical Alpha, Random Null & Un-Saturable Composite Calibration
# ---------------------------------------------------------------------------

def test_selective_oracle_beats_random_null_and_never_reaches_100():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")
    sc = score_rows(rows, label="selective_oracle", n_boot=1000, seed=42, planned_setup_ids=planned)

    assert sc["eligible"] is True
    assert sc["Alpha_Composite_Score"] is not None
    # Strictly un-saturable: even a perfect selective oracle is strictly < 100.0
    assert 70.0 < sc["Alpha_Composite_Score"] < 100.0

    # Must crush Matched-PASS-Rate Random Null with p < 0.01
    rn = sc["baselines"]["vs_matched_pass_random_null"]
    assert rn["selectivity_alpha_date_pct"] > 5.0
    assert rn["p_perm"] < 0.01
    assert rn["p_mc_one_sided_mean"] < 0.01
    assert rn["significant_95"] is True

    # Must beat same-setup stock_1x (proving options vehicle alpha) with p < 0.01
    s1 = sc["baselines"]["vs_stock_1x_same_setups"]["paired_alpha"]
    assert s1["delta_mean_date_ret_pct"] > 5.0
    assert s1["p_perm_mean_ret"] < 0.01

    # Must beat blind always_long_call & always_call_debit_spread
    assert sc["baselines"]["vs_always_long_call"]["paired_alpha"]["delta_mean_date_ret_pct"] > 5.0
    assert sc["baselines"]["vs_always_call_debit_spread"]["paired_alpha"]["delta_mean_date_ret_pct"] > 10.0

    # On traded setups, oracle capture is 100%
    ora = sc["baselines"]["vs_oracle_best_vehicle"]
    assert ora["oracle_capture_traded_pct"] == pytest.approx(100.0, abs=0.05)
    assert ora["oracle_hit_within_100bps_pct"] == pytest.approx(100.0, abs=0.05)


def test_unsaturable_composite_calibration_and_strict_monotonicity():
    # Landmark checks matching Artificial-Analysis-style un-saturable calibration
    rand_score, _ = compute_composite_score_from_inputs(
        oracle_capture_full=0.05, date_portfolio_sortino=1.8, max_portfolio_drawdown_pct=-25.0,
        selectivity_alpha_date_pct=0.0, vehicle_alpha_date_pct=0.0,
        wf_effective_sortino=1.5, worst_trend_ret_pct=-1.5,
    )
    quant_score, _ = compute_composite_score_from_inputs(
        oracle_capture_full=0.35, date_portfolio_sortino=6.5, max_portfolio_drawdown_pct=-7.5,
        selectivity_alpha_date_pct=3.2, vehicle_alpha_date_pct=3.5,
        wf_effective_sortino=5.7, worst_trend_ret_pct=1.2,
    )
    superhuman_score, _ = compute_composite_score_from_inputs(
        oracle_capture_full=0.72, date_portfolio_sortino=22.0, max_portfolio_drawdown_pct=-1.5,
        selectivity_alpha_date_pct=12.0, vehicle_alpha_date_pct=14.0,
        wf_effective_sortino=18.6, worst_trend_ret_pct=8.0,
    )
    oracle_score, _ = compute_composite_score_from_inputs(
        oracle_capture_full=1.00, date_portfolio_sortino=99.0, max_portfolio_drawdown_pct=0.0,
        selectivity_alpha_date_pct=30.0, vehicle_alpha_date_pct=30.0,
        wf_effective_sortino=99.0, worst_trend_ret_pct=25.0,
    )

    assert 25.0 <= rand_score <= 45.0
    assert 65.0 <= quant_score <= 80.0
    assert superhuman_score > 90.0
    assert superhuman_score < oracle_score < 100.0

    # Strict monotonicity across EVERY single input dimension
    base_args = dict(
        oracle_capture_full=0.25,
        date_portfolio_sortino=4.0,
        max_portfolio_drawdown_pct=-12.0,
        selectivity_alpha_date_pct=2.0,
        vehicle_alpha_date_pct=2.0,
        wf_effective_sortino=3.5,
        worst_trend_ret_pct=0.5,
    )
    base_val, _ = compute_composite_score_from_inputs(**base_args)
    for field, delta in (
        ("oracle_capture_full", 0.05),
        ("date_portfolio_sortino", 1.0),
        ("max_portfolio_drawdown_pct", 3.0),  # -12% -> -9% (smaller drawdown)
        ("selectivity_alpha_date_pct", 1.0),
        ("vehicle_alpha_date_pct", 1.0),
        ("wf_effective_sortino", 1.0),
        ("worst_trend_ret_pct", 1.0),
    ):
        improved = dict(base_args)
        improved[field] = base_args[field] + delta
        new_val, _ = compute_composite_score_from_inputs(**improved)
        assert new_val > base_val, f"Composite must strictly increase when improving {field}"


# ---------------------------------------------------------------------------
# 3. Walk-Forward Split Exact Math & Regime Calibration Tests
# ---------------------------------------------------------------------------

def test_walk_forward_split_exact_math_and_overfit_penalty():
    # Construct exact known date returns: 4 early dates (2023-2024) + 4 late dates (2025-2026)
    def _build_rows(early_rets: List[float], late_rets: List[float]) -> List[Dict[str, Any]]:
        early_dates = ["2023-03-01", "2023-09-01", "2024-03-01", "2024-09-01"]
        late_dates = ["2025-03-01", "2025-09-01", "2026-03-01", "2026-09-01"]
        out: List[Dict[str, Any]] = []
        for dt, r in list(zip(early_dates, early_rets)) + list(zip(late_dates, late_rets)):
            # 2 setups per date: 1 traded with return 2*r, 1 pass with 0.0 => exact date ret = r
            out.append({
                "setup_id": f"A_{dt}", "ticker": "A", "entry_date": dt,
                "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "low",
                "has_etf_2x": True, "status": "ok", "vehicle": "long_call",
                "direction": "bullish", "model_ret": 2.0 * r, "exit_reason": "horizon",
                "entry_spread_pct": 2.0, "stop_clamped": False, "holding_days": 21,
                "counterfactuals": {"stock_1x": r, "oracle_best_vehicle": max(0.0, 2.0 * r)},
            })
            out.append({
                "setup_id": f"B_{dt}", "ticker": "B", "entry_date": dt,
                "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "high",
                "has_etf_2x": False, "status": "pass", "vehicle": "pass",
                "direction": "neutral", "model_ret": 0.0, "exit_reason": "pass",
                "entry_spread_pct": None, "stop_clamped": False, "holding_days": 0,
                "counterfactuals": {"stock_1x": 0.01, "oracle_best_vehicle": 0.02},
            })
        return out

    # Steady performer: +4%, -1%, +4%, -1% in BOTH halves
    steady_rows = _build_rows([0.04, -0.01, 0.04, -0.01], [0.04, -0.01, 0.04, -0.01])
    wf_steady = compute_walk_forward_split(steady_rows)

    assert wf_steady["early_2022_2024"]["n_dates"] == 4
    assert wf_steady["late_2025_2026"]["n_dates"] == 4
    assert wf_steady["early_2022_2024"]["pass_rate_pct"] == 50.0
    assert wf_steady["late_2025_2026"]["pass_rate_pct"] == 50.0
    assert wf_steady["early_2022_2024"]["max_portfolio_drawdown_pct"] == pytest.approx(-1.0, abs=0.05)

    # Exact Sortino check: mean = 0.015, down_dev = sqrt((0.01^2 * 2)/4) = sqrt(0.00005)
    expected_sortino = (0.015 / math.sqrt(0.00005)) * math.sqrt(12.0)
    assert wf_steady["early_2022_2024"]["date_portfolio_sortino"] == pytest.approx(expected_sortino, abs=0.01)
    assert wf_steady["late_2025_2026"]["date_portfolio_sortino"] == pytest.approx(expected_sortino, abs=0.01)
    assert wf_steady["stability"]["both_halves_positive_sortino"] is True
    assert wf_steady["stability"]["sortino_gap"] == 0.0

    # Overfit model: loses in early half, lucky in late half
    overfit_rows = _build_rows([-0.03, -0.02, 0.01, -0.02], [0.08, 0.08, 0.08, -0.01])
    wf_overfit = compute_walk_forward_split(overfit_rows)
    assert wf_overfit["stability"]["both_halves_positive_sortino"] is False
    assert wf_overfit["stability"]["wf_effective_sortino"] < wf_steady["stability"]["wf_effective_sortino"]


def test_regime_calibration_all_dimensions_present():
    univ = _make_synthetic_universe(n_early_dates=6, n_late_dates=4, per_date=12)
    rows = _apply_policy(univ, "selective_oracle")
    rc = compute_regime_calibration(rows)

    for tr in CANONICAL_TREND_REGIMES:
        assert tr in rc["by_trend_regime"]
        assert rc["by_trend_regime"][tr]["n_total"] > 0
    for vr in ("low", "mid", "high"):
        assert vr in rc["by_vol_regime"]
        assert vr in rc["by_iv_rank_tercile"]
    for v in CANONICAL_VEHICLES:
        assert v in rc["by_vehicle"]
    assert "true" in rc["by_has_etf_2x"]
    assert "false" in rc["by_has_etf_2x"]
    assert rc["by_has_etf_2x"]["true"]["etf_2x_utilization_of_traded_pct"] is not None


# ---------------------------------------------------------------------------
# 4. Paired --compare Mode & CLI JSON/Markdown Emission
# ---------------------------------------------------------------------------

def _write_verified_feed_fixture(tmp_path: Path, univ: List[Dict[str, Any]]) -> tuple[Path, Path, Dict[str, Any]]:
    """Create a self-consistent setups + counterfactuals + manifest fixture for CLI/compare tests."""
    setups_path = tmp_path / "setups_v2_real.json"
    cf_path = tmp_path / "counterfactuals_v2_real.json"
    manifest_path = tmp_path / "setups_v2_real.manifest.json"

    setups_payload = [
        {
            "setup_id": r["setup_id"],
            "ticker": r["ticker"],
            "entry_date": r["entry_date"],
            "has_etf_2x": r.get("has_etf_2x", False),
            "underlying": {"trend_regime": r.get("trend_regime"), "vol_regime": r.get("vol_regime")},
            "option_surface": {"iv_rank_tercile": r.get("iv_rank_tercile")},
        }
        for r in univ
    ]
    cf_payload = {
        r["setup_id"]: {"setup_id": r["setup_id"], "returns": r["counterfactuals"]}
        for r in univ
    }
    setups_path.write_text(json.dumps(setups_payload), encoding="utf-8")
    cf_path.write_text(json.dumps(cf_payload), encoding="utf-8")
    s_sha = hashlib.sha256(setups_path.read_bytes()).hexdigest()
    c_sha = hashlib.sha256(cf_path.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(
            {
                "archive_root": "/tmp/synthetic-opra-archive",
                "files": {
                    "setups_v2_real.json": {"sha256": s_sha},
                    "counterfactuals_v2_real.json": {"sha256": c_sha},
                },
            }
        ),
        encoding="utf-8",
    )
    verified_prov = {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": s_sha,
        "counterfactuals_sha256": c_sha,
        "system_prompt_sha256": "e" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
        "mode": "llm",
        "mechanical": None,
        "model": "test-llm-build",
        "expected_model": "test-llm-build",
    }
    return setups_path, cf_path, verified_prov


def _with_full_attribution(
    rows: List[Dict[str, Any]],
    *,
    model: str = "test-llm-build",
    prov: Dict[str, Any],
) -> List[Dict[str, Any]]:
    row_prov = {
        "mode": prov.get("mode", "llm"),
        "mechanical": prov.get("mechanical"),
        "model": model,
        "expected_model": model,
        "setups_sha256": prov["setups_sha256"],
        "counterfactuals_sha256": prov["counterfactuals_sha256"],
        "system_prompt_sha256": prov.get("system_prompt_sha256", "e" * 64),
        "archive_root": prov["archive_root"],
        "temperature": prov.get("temperature", 0.0),
        "max_tokens": prov.get("max_tokens", 1024),
        "response_format": prov.get("response_format", "json_schema"),
    }
    return [
        {
            **r,
            "expected_model": model,
            "response_model": model,
            "finish_reason": "stop",
            "run_provenance": dict(row_prov),
        }
        for r in rows
    ]


def _write_attributed_run(
    prefix: Path,
    rows: List[Dict[str, Any]],
    *,
    model: str,
    prov: Dict[str, Any],
) -> Path:
    attr_rows = _with_full_attribution(rows, model=model, prov=prov)
    rows_p = Path(f"{prefix}_rows.jsonl")
    meta_p = Path(f"{prefix}_run_meta.json")
    rows_p.write_text("".join(json.dumps(r) + "\n" for r in attr_rows), encoding="utf-8")
    r_sha = hashlib.sha256(rows_p.read_bytes()).hexdigest()
    meta_p.write_text(
        json.dumps({
            "mode": prov.get("mode", "llm"),
            "mechanical": prov.get("mechanical"),
            "model": model,
            "expected_model": model,
            "setups_sha256": prov["setups_sha256"],
            "counterfactuals_sha256": prov["counterfactuals_sha256"],
            "system_prompt_sha256": prov.get("system_prompt_sha256", "e" * 64),
            "archive_root": prov["archive_root"],
            "temperature": prov.get("temperature", 0.0),
            "max_tokens": prov.get("max_tokens", 1024),
            "response_format": prov.get("response_format", "json_schema"),
            "rows_sha256": r_sha,
        }),
        encoding="utf-8",
    )
    return rows_p


def test_paired_compare_promote_regress_and_cli(tmp_path: Path):
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    setups_p, cf_p, verified_prov = _write_verified_feed_fixture(tmp_path, univ)
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")
    bad_rows = _apply_policy(univ, "uptrend_blindspot")

    base_p = _write_attributed_run(tmp_path / "baseline", base_rows, model="stock-1x-base", prov=verified_prov)
    cand_p = _write_attributed_run(tmp_path / "candidate", cand_rows, model="oracle-cand", prov=verified_prov)
    bad_p = _write_attributed_run(tmp_path / "bad", bad_rows, model="bad-cand", prov=verified_prov)

    # 1. Strong candidate beats baseline -> PROMOTE (with verified setups+counterfactuals manifest)
    cmp_prom = compare_files(
        str(base_p), str(cand_p), n_boot=300, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_prom["alignment"]["n_common_setups"] == len(univ)
    assert cmp_prom["release_gate_verdict"] == "PROMOTE"
    assert cmp_prom["verdict"] == "PROMOTE"
    assert cmp_prom["comparison"]["valid"] is True
    assert cmp_prom["real_opra_evidence"] is True
    assert cmp_prom["paired_deltas"]["delta_mean_ret"] > 5.0
    assert cmp_prom["paired_deltas"]["delta_mean_ret_ci95"][0] > 0.0
    assert cmp_prom["paired_deltas"]["p_perm_mean_ret"] < 0.01
    assert cmp_prom["paired_deltas"]["delta_composite_score"] > 0.0

    # 2. Swapped order (worse candidate vs oracle baseline) -> REGRESS
    cmp_reg = compare_files(
        str(cand_p), str(base_p), n_boot=300, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_reg["release_gate_verdict"] == "REGRESS"
    assert cmp_reg["paired_deltas"]["delta_mean_ret"] < -5.0

    # 3. Ineligible candidate -> REJECT_INELIGIBLE
    cmp_rej = compare_files(
        str(base_p), str(bad_p), n_boot=200, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_rej["release_gate_verdict"] == "REJECT_INELIGIBLE"

    # 4. End-to-end CLI --compare writing both JSON and Markdown
    out_json = tmp_path / "cmp.json"
    out_md = tmp_path / "cmp.md"
    rc_code = scorer_cli_main([
        "--compare", str(base_p), str(cand_p),
        "--baseline-label", "stock_1x_sel",
        "--candidate-label", "oracle_sel",
        "--setups", str(setups_p),
        "--n-planned", str(len(univ)),
        "--n-boot", "200",
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc_code == 0
    assert out_json.exists() and out_md.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["release_gate_verdict"] == "PROMOTE"
    assert loaded["comparison"]["verdict"] == "PROMOTE"
    assert "candidate" in loaded and "baseline" in loaded
    md_text = out_md.read_text(encoding="utf-8")
    assert "delta_sortino" in md_text and "delta_max_dd" in md_text and "delta_mean_ret" in md_text


# ---------------------------------------------------------------------------
# 5. Audit Remediation Regression Tests
# ---------------------------------------------------------------------------

def _audit_row(i: int, kind: str) -> Dict[str, Any]:
    sid = f"fixture_{i:04d}"
    ret = 0.04 if kind == "ok" else (0.0 if kind == "pass" else None)
    return {
        "setup_id": sid,
        "status": kind,
        "vehicle": {"ok": "stock_1x", "pass": "pass"}.get(kind),
        "direction": "bullish" if kind == "ok" else "neutral",
        "model_ret": ret,
        "entry_date": "2025-06-06",
        "trend_regime": "chop",
        "counterfactuals": {"stock_1x": 0.005, "long_call_168dte": 0.08},
    }


def test_audit_125_valid_with_873_call_err_and_873_sim_fail_is_ineligible():
    full = [_audit_row(i, "ok" if i < 50 else "pass") for i in range(125)]
    failed = full + [_audit_row(i, "call_err" if i % 2 == 0 else "sim_fail") for i in range(125, 1871)]

    sc = score_rows(failed, n_boot=8)
    assert sc["eligible"] is False
    assert sc["eligibility_status"] == "INELIGIBLE"
    assert sc["Alpha_Composite_Score"] is None
    assert sc["n_planned"] == 1943
    assert sc["n_scored"] == 125
    assert sc["coverage_pct"] < 10.0
    assert sc["error_rate_pct"] > 89.0
    assert sc["real_opra_evidence"] is False
    for gate in ("coverage_rate", "error_rate", "min_dates", "walk_forward_halves", "min_uptrend_setups", "uptrend_pass_rate"):
        assert gate in sc["failed_gates"], f"Expected {gate} in failed_gates"


def test_audit_single_date_cherrypick_compare_never_promotes_or_emits_degenerate_ci():
    full = [_audit_row(i, "ok" if i < 50 else "pass") for i in range(125)]
    base = [
        {**row, "model_ret": (-0.02 if row["status"] == "ok" else 0.0)} for row in full
    ] + [_audit_row(i, "pass") for i in range(125, 1871)]

    cmp = compare_runs(base, full, n_boot=8)
    assert cmp["release_gate_verdict"] != "PROMOTE"
    assert cmp["release_gate_verdict"] == "REJECT_ALIGNMENT_MISMATCH"
    assert cmp["comparison"]["valid"] is False
    assert cmp["alignment"]["id_sets_identical"] is False
    assert cmp["alignment"]["n_baseline_only"] == 1746
    # NEVER emit a degenerate [102.464, 102.464] single-date CI!
    assert cmp["paired_deltas"]["ci_valid"] is False
    assert cmp["paired_deltas"]["delta_sortino_ci95"] == [None, None]
    assert cmp["paired_deltas"]["delta_mean_ret_ci95"] == [None, None]


def test_compare_rejects_provenance_mismatch_nan_and_insufficient_blocks():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")

    # 1. Mismatched setups_sha256 -> REJECT_PROVENANCE_MISMATCH
    cmp_prov = compare_runs(
        base_rows, cand_rows, n_boot=50, planned_setup_ids=planned,
        baseline_provenance={"setups_sha256": "a" * 64, "counterfactuals_sha256": "c" * 64},
        candidate_provenance={"setups_sha256": "b" * 64, "counterfactuals_sha256": "c" * 64},
    )
    assert cmp_prov["release_gate_verdict"] == "REJECT_PROVENANCE_MISMATCH"
    assert cmp_prov["comparison"]["provenance_match"] is False

    # 2. Non-finite NaN model_ret -> REJECT_INVALID_INPUTS
    nan_cand = json.loads(json.dumps(cand_rows))
    nan_cand[0]["model_ret"] = float("nan")
    cmp_nan = compare_runs(base_rows, nan_cand, n_boot=50, planned_setup_ids=planned)
    assert cmp_nan["release_gate_verdict"] == "REJECT_INVALID_INPUTS"

    # 3. Fewer than 10 independent date blocks (block_len=4 on 20 dates -> 5 blocks < 10) -> no PROMOTE & null CI
    verified_prov = {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": "a" * 64,
        "counterfactuals_sha256": "c" * 64,
        "system_prompt_sha256": "e" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
        "mode": "llm",
        "mechanical": None,
    }
    base_attr = _with_full_attribution(base_rows, model="base-model", prov=verified_prov)
    cand_attr = _with_full_attribution(cand_rows, model="cand-model", prov=verified_prov)
    cmp_blk = compare_runs(
        base_attr, cand_attr, n_boot=50, block_len=4, planned_setup_ids=planned,
        baseline_provenance={**verified_prov, "model": "base-model"},
        candidate_provenance={**verified_prov, "model": "cand-model"},
    )
    assert cmp_blk["release_gate_verdict"] == "REJECT_INSUFFICIENT_BLOCKS"
    assert cmp_blk["paired_deltas"]["ci_valid"] is False
    assert cmp_blk["paired_deltas"]["delta_sortino_ci95"] == [None, None]


def test_malformed_middle_line_and_duplicate_id_fail_closed(tmp_path: Path):
    row0 = _audit_row(0, "ok")
    row0_dup = {**row0, "status": "pass", "vehicle": "pass", "model_ret": 0.0}
    fixture = tmp_path / "corrupted_rows.jsonl"
    fixture.write_text(
        "\n".join([json.dumps(row0), "{broken-middle}", json.dumps(row0_dup)]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="JSONL integrity failure"):
        load_rows(str(fixture))

    sc = score_file(str(fixture), n_boot=8)
    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    assert "file_integrity" in sc["failed_gates"]
    assert sc["integrity"]["n_malformed_lines"] == 1
    assert sc["integrity"]["n_duplicate_ids"] == 1


def test_direction_consistent_pure_vehicle_alpha_not_conflated_with_short_stock():
    bear = {
        "setup_id": "stock_direction_fixture",
        "status": "ok",
        "vehicle": "stock_1x",
        "direction": "bearish",
        "model_ret": 0.10,
        "entry_date": "2025-06-06",
        "counterfactuals": {"stock_1x": -0.10},
    }
    bb_alt = evaluate_all_baselines([bear], n_boot=8)
    # Combined policy contrast vs fixed bullish stock_1x is explicitly NOT pure vehicle alpha
    assert bb_alt["vs_stock_1x_same_setups"]["is_pure_vehicle_alpha"] is False
    assert bb_alt["vs_stock_1x_same_setups"]["alpha_kind"] == "combined_policy_vs_bullish_stock_1x"
    # Direction-matched pure vehicle alpha for short stock_1x vs stock_1x MUST be 0.0%!
    assert bb_alt["pure_vehicle_alpha"]["is_pure_vehicle_alpha"] is True
    assert bb_alt["pure_vehicle_alpha"]["paired_alpha"]["delta_mean_date_ret_pct"] == 0.0
    assert bb_alt["pure_vehicle_alpha"]["traded_only_pure_vehicle_alpha"]["mean_alpha_pct"] == 0.0


def test_post_parse_dte_violation_flagged_in_scorer():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")
    # Inject a 7-DTE call trade for a 21-day horizon
    for r in rows:
        if r["status"] == "ok" and r["vehicle"] == "long_call":
            r["dte_actual"] = 7
            r["requested_target_dte"] = 7
            r["requested_horizon_days"] = 21
            break
    sc = score_rows(rows, n_boot=50, planned_setup_ids=planned)
    assert sc["eligible"] is False
    assert "rule_violations" in sc["failed_gates"]
    assert sc["integrity"]["n_dte_policy_violations"] == 1


# ---------------------------------------------------------------------------
# 6. Strictly READ-ONLY Smoke Test on Standalone Over-Trading JSONL
# ---------------------------------------------------------------------------

def test_standalone_overtrading_jsonl_readonly_smoke(tmp_path: Path):
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    rows = _apply_policy(univ, "uptrend_blindspot")
    jsonl_path = tmp_path / "candidate_overtrade_rows.jsonl"
    jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    sc = score_file(str(jsonl_path), n_boot=100, seed=42, planned_setup_ids=[r["setup_id"] for r in univ], model="candidate-model")
    assert sc["schema_version"] == "options_alpha_bench_v2.1"
    assert sc["n_planned"] == len(univ)
    assert sc["n_scored"] == len(univ)
    assert sc["coverage_pct"] == 100.0
    assert sc["error_rate_pct"] == 0.0
    # Standalone JSONL lacking companion run_meta rows_sha256 and per-row attribution/run_provenance:
    # under hardened standalone tamper rules it MUST be marked real_opra_evidence=False & promotion_eligible=False.
    assert sc["real_opra_evidence"] is False
    assert sc["promotion_eligible"] is False
    assert sc["model"] == "candidate-model"
    assert sc["portfolio"]["n_dates"] == 20
    # Must catch uptrend over-trading blindspot (< 15% uptrend PASS rate)
    assert sc["eligible"] is False
    assert sc["Alpha_Composite_Score"] is None
    assert "uptrend_pass_rate" in sc["failed_gates"]
    assert sc["regime_calibration"]["by_trend_regime"]["uptrend"]["pass_rate_pct"] < 15.0

    # Verify Markdown renderer runs cleanly on scorecard
    md = render_scorecard_markdown(sc)
    assert "# options-alpha-bench v2.1 Scorecard" in md
    assert "Matched-PASS Random Null" in md
    assert "uptrend_pass_rate" in md


# ---------------------------------------------------------------------------
# 7. P1/P2 Hardening Regression Tests (Mechanical, Pure Alpha, Date Swap, MD)
# ---------------------------------------------------------------------------

def test_mechanical_run_marks_promotion_and_real_opra_false():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")

    verified_base_prov = {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": "a" * 64,
        "counterfactuals_sha256": "b" * 64,
        "system_prompt_sha256": "e" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
    }
    attr_rows = _with_full_attribution(rows, model="model-candidate", prov=verified_base_prov)

    # Positive control: non-mechanical eligible LLM run with verified manifest, rows_sha256 & attribution IS real OPRA & promotion_eligible
    sc_llm = score_rows(
        attr_rows,
        n_boot=50,
        planned_setup_ids=planned,
        provenance={**verified_base_prov, "mode": "llm", "mechanical": None, "model": "model-candidate"},
    )
    assert sc_llm["eligible"] is True
    assert sc_llm["real_opra_evidence"] is True
    assert sc_llm["promotion_eligible"] is True
    assert sc_llm["provenance"]["real_opra_evidence"] is True
    assert sc_llm["provenance"]["promotion_eligible"] is True

    # Mechanical via mode="mechanical", mode="mechanical:regime_adaptive", mechanical=True, mechanical="regime_adaptive"
    for mech_prov in (
        {**verified_base_prov, "mode": "mechanical"},
        {**verified_base_prov, "mode": "mechanical:regime_adaptive"},
        {**verified_base_prov, "mode": "llm", "mechanical": True},
        {**verified_base_prov, "mode": "llm", "mechanical": "regime_adaptive"},
    ):
        sc_mech = score_rows(
            rows,
            n_boot=50,
            planned_setup_ids=planned,
            real_opra_evidence=True,  # even explicit flag cannot override mechanical exclusion
            provenance=mech_prov,
        )
        assert sc_mech["real_opra_evidence"] is False
        assert sc_mech["promotion_eligible"] is False
        assert sc_mech["provenance"]["real_opra_evidence"] is False
        assert sc_mech["provenance"]["promotion_eligible"] is False

    # Also verify row-level run_provenance mechanical tagging
    mech_rows = [{**r, "run_provenance": {"mode": "mechanical:stock_1x", "mechanical": "stock_1x"}} for r in rows]
    sc_row_mech = score_rows(
        mech_rows,
        n_boot=50,
        planned_setup_ids=planned,
        provenance=verified_base_prov,
    )
    assert sc_row_mech["real_opra_evidence"] is False
    assert sc_row_mech["promotion_eligible"] is False


def test_missing_pure_vehicle_alpha_stays_none_without_combined_fallback():
    portfolio = {
        "n_scored": 240,
        "n_traded": 120,
        "date_portfolio_sortino": 2.5,
        "max_portfolio_drawdown_pct": -10.0,
    }
    baselines_missing_pure = {
        "vs_oracle_best_vehicle": {"oracle_capture_full_ratio": 0.4},
        "vs_matched_pass_random_null": {"selectivity_alpha_date_pct": 1.2},
        "pure_vehicle_alpha": {"paired_alpha": {"delta_mean_date_ret_pct": None}},
        "vs_stock_1x_same_setups": {"paired_alpha": {"delta_mean_date_ret_pct": 6.5}},
    }
    baselines_with_pure_zero = {
        **baselines_missing_pure,
        "pure_vehicle_alpha": {"paired_alpha": {"delta_mean_date_ret_pct": 0.0}},
    }
    baselines_with_pure_pos = {
        **baselines_missing_pure,
        "pure_vehicle_alpha": {"paired_alpha": {"delta_mean_date_ret_pct": 6.5}},
    }
    regime_cal = {"by_trend_regime": {"uptrend": {"n_total": 100, "portfolio_mean_ret_pct": 1.0}}}
    walk_forward = {"stability": {"wf_effective_sortino": 2.0}}
    eligibility = {"eligible": True, "failed_gates": []}

    score_none, bd_none = compute_composite_score(
        portfolio, baselines_missing_pure, regime_cal, walk_forward, eligibility
    )
    score_zero, bd_zero = compute_composite_score(
        portfolio, baselines_with_pure_zero, regime_cal, walk_forward, eligibility
    )
    score_pos, bd_pos = compute_composite_score(
        portfolio, baselines_with_pure_pos, regime_cal, walk_forward, eligibility
    )

    assert bd_none["components"]["vehicle_alpha"]["input_vehicle_alpha_date_pct"] is None
    assert bd_none["components"]["vehicle_alpha"]["score"] == 0.0
    assert bd_none["components"]["vehicle_alpha"]["vehicle_alpha_available"] is False
    # Must not receive combined_policy_alpha (+6.5) OR zero-alpha (30pt) credit!
    assert score_none is not None and score_zero is not None and score_pos is not None
    assert score_none < score_zero < score_pos

    # End-to-end score_rows with bearish option lacking stock_1x_short counterfactual
    unmatched_bear_opt = {
        "setup_id": "bear_opt_no_short_cf",
        "status": "ok",
        "vehicle": "put_debit_spread",
        "direction": "bearish",
        "model_ret": 0.25,
        "entry_date": "2025-06-06",
        "trend_regime": "downtrend",
        "vol_regime": "mid",
        "iv_rank_tercile": "mid",
        "has_etf_2x": False,
        "counterfactuals": {"stock_1x": -0.10},
    }
    sc_unmatched = score_rows([unmatched_bear_opt], n_boot=8, n_planned=1)
    assert sc_unmatched["alpha"]["combined_policy_alpha_pct"] is not None
    assert sc_unmatched["alpha"]["pure_vehicle_alpha_pct"] is None
    assert sc_unmatched["alpha"]["vehicle_selection_alpha_pct"] is None
    assert sc_unmatched["composite_breakdown"]["components"]["vehicle_alpha"]["input_vehicle_alpha_date_pct"] is None
    assert sc_unmatched["composite_breakdown"]["components"]["vehicle_alpha"]["score"] == 0.0


def test_compare_runs_rejects_paired_entry_date_mismatch():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")
    verified_prov = {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": "a" * 64,
        "counterfactuals_sha256": "c" * 64,
        "system_prompt_sha256": "e" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
        "mode": "llm",
        "mechanical": None,
    }
    base_attr = _with_full_attribution(base_rows, model="base-model", prov=verified_prov)
    cand_attr = _with_full_attribution(cand_rows, model="cand-model", prov=verified_prov)

    # Sanity check: identical dates + verified OPRA provenance -> PROMOTE
    cmp_ok = compare_runs(
        base_attr, cand_attr, n_boot=100, planned_setup_ids=planned,
        baseline_provenance={**verified_prov, "model": "base-model"},
        candidate_provenance={**verified_prov, "model": "cand-model"},
    )
    assert cmp_ok["release_gate_verdict"] == "PROMOTE"
    assert cmp_ok["alignment"]["entry_dates_matched"] is True
    assert cmp_ok["alignment"]["n_entry_date_mismatches"] == 0

    # Swap entry_date between two paired setups in candidate (same setup IDs!)
    cand_swapped = [dict(r) for r in cand_attr]
    idx_a = 0
    idx_b = next(i for i, r in enumerate(cand_swapped) if r["entry_date"] != cand_swapped[idx_a]["entry_date"])
    cand_swapped[idx_a]["entry_date"], cand_swapped[idx_b]["entry_date"] = (
        cand_swapped[idx_b]["entry_date"],
        cand_swapped[idx_a]["entry_date"],
    )

    cmp_swap = compare_runs(
        base_attr, cand_swapped, n_boot=100, planned_setup_ids=planned,
        baseline_provenance={**verified_prov, "model": "base-model"},
        candidate_provenance={**verified_prov, "model": "cand-model"},
    )
    assert cmp_swap["verdict"] == "REJECT_ALIGNMENT_MISMATCH"
    assert cmp_swap["release_gate_verdict"] == "REJECT_ALIGNMENT_MISMATCH"
    assert cmp_swap["comparison"]["valid"] is False
    assert cmp_swap["alignment"]["entry_dates_matched"] is False
    assert cmp_swap["alignment"]["n_entry_date_mismatches"] == 2
    assert any(f.startswith("entry_date_mismatch:") for f in cmp_swap["comparison"]["failures"])


def test_markdown_table_renders_pure_vehicle_alpha_and_combined_policy_alpha():
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")
    sc = score_rows(rows, label="md_alpha_check", n_boot=50, planned_setup_ids=planned)
    md = render_scorecard_markdown(sc)

    assert "Pure Vehicle Alpha (direction-matched)" in md
    assert "Combined Policy Alpha" in md
    assert "Same-Setup `stock_1x` (Vehicle Alpha)" not in md


# ---------------------------------------------------------------------------
# 8. Wave F2 P1 Closure Regression Tests (Canonical Feed, Full-Arm Parity, Bootstrap CI)
# ---------------------------------------------------------------------------

def test_p1_fabricated_row_with_real_id_fails_canonical_feed_provenance(tmp_path: Path):
    """Counterexample regression: valid setup ID with ticker='WRONG', entry_date='2099-12-31',
    or mutated counterfactual arm MUST fail real_opra_evidence=False & manifest_verified=False."""
    synth_setups_p = SYNTH_FIXTURE_DIR / "setups_v2_real.json"
    synth_cfs_p = SYNTH_FIXTURE_DIR / "counterfactuals_v2_real.json"
    assert synth_setups_p.exists() and synth_cfs_p.exists()
    setups = json.loads(synth_setups_p.read_text(encoding="utf-8"))
    cfs = json.loads(synth_cfs_p.read_text(encoding="utf-8"))
    s0 = setups[0]
    cf0 = cfs[s0["setup_id"]]["returns"]

    # 1. Fabricated ticker/date/return with genuine setup ID from bundled fixture
    fab_path = tmp_path / "fabricated_rows.jsonl"
    fab_row = {
        "setup_id": s0["setup_id"],
        "ticker": "WRONG",
        "entry_date": "2099-12-31",
        "trend_regime": "chop",
        "vol_regime": "mid",
        "iv_rank_tercile": "high",
        "status": "ok",
        "vehicle": "stock_1x",
        "direction": "bullish",
        "model_ret": 0.99,
        "counterfactuals": {"stock_1x": 0.99, "long_put_168dte": 0.9999},
    }
    fab_path.write_text(json.dumps(fab_row) + "\n", encoding="utf-8")
    sc_fab = score_file(str(fab_path), n_boot=20)
    assert sc_fab["real_opra_evidence"] is False
    assert sc_fab["provenance"]["manifest_verified"] is False
    assert sc_fab["provenance"]["canonical_feed_verified"] is False
    assert len(sc_fab["provenance"]["canonical_feed_mismatches"]) > 0

    # 2. Valid fixture row with contradictory companion counterfactuals_sha256 ('a'*64) -> MUST fail closed!
    valid_row0 = {
        "setup_id": s0["setup_id"],
        "ticker": s0["ticker"],
        "entry_date": s0["entry_date"],
        "trend_regime": s0["underlying"]["trend_regime"],
        "vol_regime": s0["underlying"]["vol_regime"],
        "iv_rank_tercile": s0["option_surface"]["iv_rank_tercile"],
        "has_etf_2x": bool(s0["has_etf_2x"]),
        "status": "pass",
        "vehicle": "pass",
        "direction": "neutral",
        "model_ret": 0.0,
        "counterfactuals": cf0,
    }
    bad_cf_rows = tmp_path / "bad_cf_hash_rows.jsonl"
    bad_cf_rows.write_text(json.dumps(valid_row0) + "\n", encoding="utf-8")
    bad_cf_meta = tmp_path / "bad_cf_hash_run_meta.json"
    bad_cf_meta.write_text(
        json.dumps({"model": "test-cand", "counterfactuals_sha256": "a" * 64}),
        encoding="utf-8",
    )
    sc_bad_cf = score_file(str(bad_cf_rows), n_boot=20)
    assert sc_bad_cf["real_opra_evidence"] is False
    assert sc_bad_cf["provenance"]["manifest_verified"] is False

    # 3. Fixture row with mutated long_put_168dte -> MUST fail closed!
    mut_row = json.loads(json.dumps(valid_row0))
    mut_row["counterfactuals"]["long_put_168dte"] = 0.9999
    mut_path = tmp_path / "mutated_arm_rows.jsonl"
    mut_path.write_text(json.dumps(mut_row) + "\n", encoding="utf-8")
    sc_mut = score_file(str(mut_path), n_boot=20)
    assert sc_mut["real_opra_evidence"] is False
    assert sc_mut["provenance"]["manifest_verified"] is False
    assert sc_mut["provenance"]["canonical_feed_verified"] is False


def test_p1_compare_runs_blocks_unverified_opra_and_mutated_long_put_arm():
    """Audit counterexamples:
    1) Unverified 240-ID/20-date comparison (real_opra_evidence=False) MUST NEVER return PROMOTE.
    2) Mutating candidate long_put counterfactual to +99.99% (stock_1x intact) MUST return REJECT_COUNTERFACTUAL_MISMATCH.
    """
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")

    # 1. Unverified / empty provenance -> MUST NOT return PROMOTE!
    cmp_unverified = compare_runs(base_rows, cand_rows, n_boot=50, planned_setup_ids=planned)
    assert cmp_unverified["release_gate_verdict"] == "REJECT_PROVENANCE_MISMATCH"
    assert cmp_unverified["real_opra_evidence"] is False
    assert cmp_unverified["comparison"]["valid"] is False

    # 2. Mutating long_put_168dte to +0.9999 while keeping stock_1x identical -> REJECT_COUNTERFACTUAL_MISMATCH!
    verified_prov = {
        "manifest_verified": True,
        "setups_sha256": "a" * 64,
        "counterfactuals_sha256": "b" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
    }
    cand_mut = json.loads(json.dumps(cand_rows))
    for r in cand_mut:
        r["counterfactuals"]["long_put_168dte"] = 0.9999
    cmp_mut = compare_runs(
        base_rows, cand_mut, n_boot=50, planned_setup_ids=planned,
        baseline_provenance=verified_prov, candidate_provenance=verified_prov,
    )
    assert cmp_mut["verdict"] == "REJECT_COUNTERFACTUAL_MISMATCH"
    assert cmp_mut["release_gate_verdict"] == "REJECT_COUNTERFACTUAL_MISMATCH"
    assert cmp_mut["comparison"]["valid"] is False
    assert cmp_mut["alignment"]["counterfactuals_matched"] is False
    assert cmp_mut["alignment"]["n_counterfactual_mismatches"] == len(cand_mut)
    assert cmp_mut["alignment"]["provenance_match"] is False


def test_p1_emits_empirical_date_block_bootstrap_ci_on_composite_and_subindex():
    """score_rows MUST emit genuine empirical date-block bootstrap 95% CIs when >=10 blocks exist."""
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    rows = _apply_policy(univ, "selective_oracle")
    sc = score_rows(rows, n_boot=200, block_len=2, seed=42, planned_setup_ids=planned)

    unc = sc["uncertainty"]
    assert unc["ci_method"] == "date_block_bootstrap"
    assert unc["ci_valid"] is True
    assert unc["n_dates"] == 20
    assert unc["n_independent_blocks"] == 10
    c_lo, c_hi = unc["alpha_composite_ci95"]
    b_lo, b_hi = unc["frontier_subindex_ci95"]
    m_lo, m_hi = unc["date_portfolio_mean_ret_ci95_pct"]
    assert c_lo is not None and c_hi is not None and 0.0 <= c_lo < c_hi <= 100.0
    assert b_lo is not None and b_hi is not None and 0.0 <= b_lo < b_hi <= 99.5
    assert m_lo is not None and m_hi is not None and m_lo < m_hi

    # Insufficient blocks (block_len=4 on 20 dates -> 5 < 10) -> fail closed to None bounds
    sc_insuff = score_rows(rows, n_boot=50, block_len=4, seed=42, planned_setup_ids=planned)
    assert sc_insuff["uncertainty"]["ci_valid"] is False
    assert sc_insuff["uncertainty"]["alpha_composite_ci95"] == [None, None]
    assert sc_insuff["uncertainty"]["frontier_subindex_ci95"] == [None, None]


# ---------------------------------------------------------------------------
# 9. Surface 3 Signoff Closure Regression Tests (Cash-Row Integrity + PIT CLI Default)
# ---------------------------------------------------------------------------

def test_v22_cash_row_nonzero_return_fails_closed_and_active_trade_checks(tmp_path: Path):
    """Audit regression:
    - Any PASS / cash row with non-zero model_ret (> 1e-12) MUST fail closed:
      load_rows(strict=True) raises ValueError, score_file/score_rows flag integrity failure,
      canonical_feed_verified=False, real_opra_evidence=False, and bogus return NEVER compounds!
    - Active-trade model_ret tampering MUST fail canonical_feed_verified & real_opra_evidence.
    """
    from v2_real.baselines_v21 import compute_portfolio_metrics, is_scored_row

    pit_setups = SYNTH_FIXTURE_DIR / "setups_v2_real.json"
    pit_cfs = SYNTH_FIXTURE_DIR / "counterfactuals_v2_real.json"
    assert pit_setups.exists() and pit_cfs.exists()

    setups = json.loads(pit_setups.read_text(encoding="utf-8"))
    cfs = json.loads(pit_cfs.read_text(encoding="utf-8"))
    s0 = setups[0]
    cf0 = cfs[s0["setup_id"]]["returns"]

    bad_pass_row = {
        "setup_id": s0["setup_id"],
        "ticker": s0["ticker"],
        "entry_date": s0["entry_date"],
        "trend_regime": s0["underlying"]["trend_regime"],
        "vol_regime": s0["underlying"]["vol_regime"],
        "iv_rank_tercile": s0["option_surface"]["iv_rank_tercile"],
        "has_etf_2x": bool(s0["has_etf_2x"]),
        "status": "pass",
        "vehicle": "pass",
        "direction": "neutral",
        "model_ret": 0.25,
        "counterfactuals": cf0,
    }
    # Direct primitive guard
    assert is_scored_row(bad_pass_row) is False
    pm = compute_portfolio_metrics([bad_pass_row])
    assert pm["n_scored"] == 0
    assert pm["total_compounded_return_pct"] is None

    bad_path = tmp_path / "bad_cash_pit_rows.jsonl"
    bad_path.write_text(json.dumps(bad_pass_row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid_cash_returns=1"):
        load_rows(str(bad_path), strict=True)

    sc_bad = score_file(str(bad_path), setups_path=str(pit_setups), n_boot=20)
    assert sc_bad["real_opra_evidence"] is False
    assert sc_bad["provenance"]["canonical_feed_verified"] is False
    assert sc_bad["provenance"]["manifest_verified"] is False
    assert sc_bad["integrity"]["clean"] is False
    assert sc_bad["integrity"]["n_invalid_cash_returns"] == 1
    assert "file_integrity" in sc_bad["failed_gates"]
    assert sc_bad["portfolio"]["total_compounded_return_pct"] is None
    assert any("pass_row_nonzero_model_ret" in m for m in sc_bad["provenance"]["canonical_feed_mismatches"])

    # Clean cash row (0.0) verifies canonical feed cleanly
    good_pass_row = {**bad_pass_row, "model_ret": 0.0}
    good_path = tmp_path / "good_cash_pit_rows.jsonl"
    good_path.write_text(json.dumps(good_pass_row) + "\n", encoding="utf-8")
    sc_good = score_file(str(good_path), setups_path=str(pit_setups), n_boot=20)
    assert sc_good["provenance"]["canonical_feed_verified"] is True
    assert sc_good["integrity"]["clean"] is True
    assert sc_good["portfolio"]["total_compounded_return_pct"] == 0.0

    # Active-trade model_ret tampered vs canonical counterfactual arm MUST fail closed
    bad_active = {
        **good_pass_row,
        "status": "ok",
        "vehicle": "stock_1x",
        "direction": "bullish",
        "model_ret": round(float(cf0["stock_1x"]) + 0.50, 6),
    }
    bad_act_path = tmp_path / "bad_active_pit_rows.jsonl"
    bad_act_path.write_text(json.dumps(bad_active) + "\n", encoding="utf-8")
    sc_act = score_file(str(bad_act_path), setups_path=str(pit_setups), n_boot=20)
    assert sc_act["real_opra_evidence"] is False
    assert sc_act["provenance"]["canonical_feed_verified"] is False
    assert any("active_model_ret_cf_mismatch" in m for m in sc_act["provenance"]["canonical_feed_mismatches"])

    # Full-universe synthetic comparison with 1 corrupted cash row -> REJECT_INVALID_INPUTS
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")
    for r in cand_rows:
        if r["status"] == "pass":
            r["model_ret"] = 0.25
            break
    cmp_bad_cash = compare_runs(base_rows, cand_rows, n_boot=20, planned_setup_ids=planned)
    assert cmp_bad_cash["release_gate_verdict"] == "REJECT_INVALID_INPUTS"


def test_v22_bench_cli_defaults_to_bundled_fixture_and_allows_override(tmp_path: Path):
    """bench_v2.py MUST default --setups to the bundled synthetic fixture when no local OPRA feed is present,
    while remaining overrideable via --setups for custom or real-OPRA feeds.
    """
    import subprocess

    default_setups = SYNTH_FIXTURE_DIR / "setups_v2_real.json"
    assert default_setups.exists()
    expected_default_sha = hashlib.sha256(default_setups.read_bytes()).hexdigest()

    out_default = tmp_path / "mech_default"
    subprocess.run(
        [
            sys.executable,
            str(Path(V2_PARENT) / "v2_real" / "bench_v2.py"),
            "--mechanical",
            "always_pass",
            "--limit",
            "1",
            "--out",
            str(out_default),
        ],
        check=True,
    )
    meta_default = json.loads(Path(f"{out_default}_run_meta.json").read_text(encoding="utf-8"))
    assert meta_default["setups_sha256"] == expected_default_sha

    # Verify explicit --setups override binds to the override SHA-256
    alt_setups = tmp_path / "alt_setups.json"
    raw_list = json.loads(default_setups.read_text(encoding="utf-8"))
    alt_setups.write_text(json.dumps(raw_list[:2], indent=2), encoding="utf-8")
    expected_alt_sha = hashlib.sha256(alt_setups.read_bytes()).hexdigest()
    assert expected_alt_sha != expected_default_sha

    out_alt = tmp_path / "mech_alt"
    subprocess.run(
        [
            sys.executable,
            str(Path(V2_PARENT) / "v2_real" / "bench_v2.py"),
            "--mechanical",
            "always_pass",
            "--limit",
            "1",
            "--setups",
            str(alt_setups),
            "--out",
            str(out_alt),
        ],
        check=True,
    )
    meta_alt = json.loads(Path(f"{out_alt}_run_meta.json").read_text(encoding="utf-8"))
    assert meta_alt["setups_sha256"] == expected_alt_sha


# ---------------------------------------------------------------------------
# 10. Hardening Closure Regression Tests
# ---------------------------------------------------------------------------

def test_v268_compare_files_preserves_companion_hash_mismatch_and_cli_fails_closed(tmp_path: Path):
    """compare_files() MUST pass actual_rows_sha256 to
    _resolve_companion_provenance(), preserve companion_hash_mismatch (NEVER hardcode False),
    deny PROMOTE, set eligible/real_opra_evidence/promotion_eligible=False, and exit rc=2 on CLI."""
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=12)
    planned = [r["setup_id"] for r in univ]
    setups_p, cf_p, verified_prov = _write_verified_feed_fixture(tmp_path, univ)
    base_rows = _apply_policy(univ, "selective_stock_1x")
    cand_rows = _apply_policy(univ, "selective_oracle")

    base_p = _write_attributed_run(tmp_path / "base", base_rows, model="base-model", prov=verified_prov)
    cand_p = _write_attributed_run(tmp_path / "cand", cand_rows, model="cand-model", prov=verified_prov)
    base_meta_p = tmp_path / "base_run_meta.json"
    cand_meta_p = tmp_path / "cand_run_meta.json"
    base_sha = hashlib.sha256(base_p.read_bytes()).hexdigest()
    cand_sha = hashlib.sha256(cand_p.read_bytes()).hexdigest()

    # Positive control: matching run_meta rows_sha256 -> PROMOTE, rc=0
    cmp_ok = compare_files(
        str(base_p), str(cand_p), n_boot=100, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_ok["verdict"] == "PROMOTE"
    assert cmp_ok["candidate"]["eligible"] is True
    assert cmp_ok["candidate"]["provenance"]["companion_hash_mismatch"] is False
    assert cmp_ok["candidate"]["provenance"]["rows_sha256_verified"] is True
    rc_ok = scorer_cli_main([
        "--compare", str(base_p), str(cand_p),
        "--setups", str(setups_p), "--counterfactuals", str(cf_p),
        "--n-boot", "50", "--format", "json",
    ])
    assert rc_ok == 0

    # 1. Tamper candidate _run_meta.json rows_sha256 to "0"*64 -> MUST fail closed in compare_files AND CLI rc=2!
    cand_meta_p.write_text(
        json.dumps({
            "model": "cand-model",
            "setups_sha256": verified_prov["setups_sha256"],
            "counterfactuals_sha256": verified_prov["counterfactuals_sha256"],
            "rows_sha256": "0" * 64,
        }),
        encoding="utf-8",
    )
    sc_single = score_file(str(cand_p), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=50)
    assert sc_single["provenance"]["companion_hash_mismatch"] is True
    assert sc_single["eligible"] is False

    cmp_tampered = compare_files(
        str(base_p), str(cand_p), n_boot=100, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_tampered["verdict"] != "PROMOTE"
    assert cmp_tampered["verdict"] == "REJECT_INVALID_INPUTS"
    assert cmp_tampered["real_opra_evidence"] is False
    assert cmp_tampered["candidate"]["eligible"] is False
    assert cmp_tampered["candidate"]["real_opra_evidence"] is False
    assert cmp_tampered["candidate"]["promotion_eligible"] is False
    assert cmp_tampered["candidate"]["provenance"]["companion_hash_mismatch"] is True
    assert cmp_tampered["candidate"]["provenance"]["rows_sha256_verified"] is False
    rc_bad = scorer_cli_main([
        "--compare", str(base_p), str(cand_p),
        "--setups", str(setups_p), "--counterfactuals", str(cf_p),
        "--n-boot", "50", "--format", "json",
    ])
    assert rc_bad == 2

    # 2. Restore candidate, tamper baseline companion -> ALSO fails closed with rc=2!
    cand_meta_p.write_text(
        json.dumps({
            "model": "cand-model",
            "setups_sha256": verified_prov["setups_sha256"],
            "counterfactuals_sha256": verified_prov["counterfactuals_sha256"],
            "rows_sha256": cand_sha,
        }),
        encoding="utf-8",
    )
    base_meta_p.write_text(
        json.dumps({
            "model": "base-model",
            "setups_sha256": verified_prov["setups_sha256"],
            "counterfactuals_sha256": verified_prov["counterfactuals_sha256"],
            "rows_sha256": "f" * 64,
        }),
        encoding="utf-8",
    )
    cmp_base_bad = compare_files(
        str(base_p), str(cand_p), n_boot=50, seed=42, planned_setup_ids=planned,
        setups_path=str(setups_p), counterfactuals_path=str(cf_p),
    )
    assert cmp_base_bad["verdict"] == "REJECT_INVALID_INPUTS"
    assert cmp_base_bad["baseline"]["provenance"]["companion_hash_mismatch"] is True
    assert cmp_base_bad["baseline"]["eligible"] is False
    assert cmp_base_bad["real_opra_evidence"] is False
    rc_base_bad = scorer_cli_main([
        "--compare", str(base_p), str(cand_p),
        "--setups", str(setups_p), "--counterfactuals", str(cf_p),
        "--n-boot", "50", "--format", "json",
    ])
    assert rc_base_bad == 2


def test_v268_active_trade_forgery_bypasses_missing_req_dte_missing_archive_and_over_32_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Hardening regression:
    1) Omitting requested_target_dte on forged option trades NEVER bypasses verification.
    2) Non-canonical-stop stock_1x/etf_2x without requested_target_dte NEVER bypasses verification.
    3) Missing/unmounted archive_root with non-canonical active trades MUST fail closed.
    4) >32 non-canonical active trades MUST ALL be verified (zero 32-trade cap!).
    """
    from types import SimpleNamespace
    from v2_real import scorer_v21

    real_dir = tmp_path / "fake_archive"
    real_dir.mkdir()
    missing_dir = tmp_path / "unmounted_archive"

    setups_by_id = {
        "AAPL_2025-06-06": {"setup_id": "AAPL_2025-06-06", "ticker": "AAPL", "entry_date": "2025-06-06"}
    }
    cf_returns = {
        "stock_1x": -0.05,
        "etf_2x": -0.10,
        "long_call_168dte": -0.30,
        "long_put_168dte": -0.25,
        "call_debit_spread_168dte": -0.28,
        "put_debit_spread_168dte": -0.22,
        "pass": 0.0,
    }
    cfs_by_id = {"AAPL_2025-06-06": cf_returns}

    # Stub simulate_decision so tests are fast, deterministic, and independent of external archive
    sim_calls: List[Dict[str, Any]] = []

    def _stub_sim(**kwargs: Any) -> Any:
        sim_calls.append(dict(kwargs))
        # Honest simulation return for any trade is -0.20 (entry_cost=2.0, exit_value=1.6)
        return SimpleNamespace(status="ok", ret=-0.20, entry_cost=2.0, exit_value=1.6)

    monkeypatch.setattr(scorer_v21, "simulate_decision", _stub_sim)

    # 1. Forged option trades omitting requested_target_dte (both omitted delta AND non-canonical delta=0.60)
    for veh, dirn in (
        ("long_call", "bullish"),
        ("long_put", "bearish"),
        ("call_debit_spread", "bullish"),
        ("put_debit_spread", "bearish"),
    ):
        for req_ld in (None, 0.60, 0.70):
            forged_opt = {
                "setup_id": "AAPL_2025-06-06",
                "ticker": "AAPL",
                "entry_date": "2025-06-06",
                "status": "ok",
                "vehicle": veh,
                "direction": dirn,
                "model_ret": 0.99,
                "entry_cost": 1.0,
                "exit_value": 1.99,
                "dte_actual": 168,
                "effective_stop_pct": 0.30,
                "counterfactuals": cf_returns,
            }
            if req_ld is not None:
                forged_opt["requested_long_delta"] = req_ld
            ok, mism = scorer_v21._verify_rows_against_canonical_feed(
                [forged_opt], setups_by_id, cfs_by_id, archive_root=str(real_dir)
            )
            assert ok is False, f"Forged {veh} (req_ld={req_ld}, req_dte=None) MUST fail closed!"
            assert len(mism) > 0

    # 2. Forged non-canonical-stop stock_1x & etf_2x without requested_target_dte (archive present AND missing)
    for veh in ("stock_1x", "etf_2x"):
        forged_eq = {
            "setup_id": "AAPL_2025-06-06",
            "ticker": "AAPL",
            "entry_date": "2025-06-06",
            "status": "ok",
            "vehicle": veh,
            "direction": "bullish",
            "model_ret": 5.0,
            "entry_cost": 10.0,
            "exit_value": 60.0,
            "effective_stop_pct": 0.30,
            "counterfactuals": cf_returns,
        }
        for arch in (str(real_dir), str(missing_dir)):
            ok_eq, mism_eq = scorer_v21._verify_rows_against_canonical_feed(
                [forged_eq], setups_by_id, cfs_by_id, archive_root=arch
            )
            assert ok_eq is False, f"Forged non-canonical-stop {veh} (archive={arch}) MUST fail closed!"
            assert len(mism_eq) > 0

    # 3. Missing/unmounted archive_root + non-canonical active option (requested_long_delta=0.60) MUST fail closed!
    non_canon_opt = {
        "setup_id": "AAPL_2025-06-06",
        "ticker": "AAPL",
        "entry_date": "2025-06-06",
        "status": "ok",
        "vehicle": "long_call",
        "direction": "bullish",
        "model_ret": -0.20,
        "entry_cost": 2.0,
        "exit_value": 1.6,
        "requested_target_dte": 168,
        "requested_long_delta": 0.60,
        "requested_horizon_days": 21,
        "effective_stop_pct": 0.30,
        "counterfactuals": cf_returns,
    }
    ok_no_arch, mism_no_arch = scorer_v21._verify_rows_against_canonical_feed(
        [non_canon_opt], setups_by_id, cfs_by_id, archive_root=str(missing_dir)
    )
    assert ok_no_arch is False
    assert any("active_non_canonical_unverifiable_no_archive" in m for m in mism_no_arch)

    # End-to-end score_file with unmounted archive_root + non-canonical delta=0.60 -> real_opra_evidence=False, eligible=False!
    setups_p = tmp_path / "setups_v2_real.json"
    cf_p = tmp_path / "counterfactuals_v2_real.json"
    manifest_p = tmp_path / "setups_v2_real.manifest.json"
    setups_p.write_text(json.dumps([setups_by_id["AAPL_2025-06-06"]]), encoding="utf-8")
    cf_p.write_text(json.dumps({"AAPL_2025-06-06": {"returns": cf_returns}}), encoding="utf-8")
    s_sha = hashlib.sha256(setups_p.read_bytes()).hexdigest()
    c_sha = hashlib.sha256(cf_p.read_bytes()).hexdigest()
    manifest_p.write_text(
        json.dumps({
            "archive_root": str(missing_dir),
            "files": {
                "setups_v2_real.json": {"sha256": s_sha},
                "counterfactuals_v2_real.json": {"sha256": c_sha},
            },
        }),
        encoding="utf-8",
    )
    nc_rows_p = tmp_path / "nc_no_arch_rows.jsonl"
    nc_rows_p.write_text(json.dumps(non_canon_opt) + "\n", encoding="utf-8")
    nc_meta_p = tmp_path / "nc_no_arch_run_meta.json"
    nc_meta_p.write_text(
        json.dumps({
            "model": "test-model",
            "setups_sha256": s_sha,
            "counterfactuals_sha256": c_sha,
            "archive_root": str(missing_dir),
            "rows_sha256": hashlib.sha256(nc_rows_p.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    sc_no_arch = score_file(str(nc_rows_p), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=10)
    assert sc_no_arch["provenance"]["canonical_feed_verified"] is False
    assert sc_no_arch["real_opra_evidence"] is False
    assert sc_no_arch["eligible"] is False

    # 4. >32 non-canonical active trades: 60 trades (35 honest with higher divergence + 25 forged with smaller divergence)
    #    Under the old 32-trade cap, forged rows ranked 36..60 escaped completely! Now ALL 60 are verified.
    sim_calls.clear()
    many_setups: Dict[str, Dict[str, Any]] = {}
    many_cfs: Dict[str, Dict[str, Any]] = {}
    many_rows: List[Dict[str, Any]] = []

    def _sim_many(**kwargs: Any) -> Any:
        sim_calls.append(dict(kwargs))
        sym = kwargs["symbol"]
        idx = int(sym[1:])
        if idx < 35:
            return SimpleNamespace(status="ok", ret=0.40, entry_cost=2.0, exit_value=2.8)
        return SimpleNamespace(status="ok", ret=-0.20, entry_cost=2.0, exit_value=1.6)

    monkeypatch.setattr(scorer_v21, "simulate_decision", _sim_many)

    for i in range(60):
        sym = f"T{i:03d}"
        sid = f"{sym}_2025-06-06"
        many_setups[sid] = {"setup_id": sid, "ticker": sym, "entry_date": "2025-06-06"}
        many_cfs[sid] = {**cf_returns, "long_call_168dte": -0.30}
        if i < 35:
            # Honest trade matching _sim_many (0.40), large canonical divergence (|0.40 - (-0.30)| = 0.70)
            ret, ec, ev = 0.40, 2.0, 2.8
        else:
            # Forged trade (+0.05 vs true -0.20), smaller canonical divergence (|0.05 - (-0.30)| = 0.35)
            ret, ec, ev = 0.05, 2.0, 2.1
        many_rows.append({
            "setup_id": sid,
            "ticker": sym,
            "entry_date": "2025-06-06",
            "status": "ok",
            "vehicle": "long_call",
            "direction": "bullish",
            "model_ret": ret,
            "entry_cost": ec,
            "exit_value": ev,
            "requested_target_dte": 168,
            "requested_long_delta": 0.60,
            "requested_horizon_days": 21,
            "effective_stop_pct": 0.30,
            "counterfactuals": many_cfs[sid],
        })

    ok_many, mism_many = scorer_v21._verify_rows_against_canonical_feed(
        many_rows, many_setups, many_cfs, archive_root=str(real_dir)
    )
    assert ok_many is False, "Forged rows beyond the old 32-trade simulation cap MUST be caught!"
    assert len(sim_calls) == 60, f"Expected all 60 non-canonical trades simulated, got {len(sim_calls)}"
    assert len(mism_many) == 25
    assert all("active_model_ret_sim_mismatch" in m for m in mism_many)


def test_v268_error_rate_counts_all_error_statuses_and_standalone_row_checks():
    """Hardening regression:
    1) error_rate_pct MUST count model_mismatch, truncated, content_filtered, invalid_finish_reason.
    2) Standalone scorer MUST verify per-row response_model and finish_reason in ('stop', 'eos') on scored rows.
    """
    univ = _make_synthetic_universe(n_early_dates=10, n_late_dates=10, per_date=10)
    assert len(univ) == 200
    planned = [r["setup_id"] for r in univ]
    base_rows = _apply_policy(univ, "selective_oracle")

    # Add valid attribution & finish_reason ("stop" and "eos") to all rows -> clean & eligible!
    attributed = [
        {
            **r,
            "expected_model": "model-cand",
            "response_model": "model-cand",
            "finish_reason": "eos" if idx % 2 == 0 else "stop",
        }
        for idx, r in enumerate(base_rows)
    ]
    sc_clean = score_rows(attributed, n_boot=50, planned_setup_ids=planned, model="model-cand")
    assert sc_clean["eligible"] is True
    assert sc_clean["error_rate_pct"] == 0.0
    assert sc_clean["integrity"]["clean"] is True

    # 1. Error-status accounting: 200 planned setups with all 4 error statuses counted in error_rate_pct!
    #    4 errors = 2.0% (previously reported 0.0%); 5 errors = 2.5% (> MAX_ERROR_RATE_PCT=2.0%) fails error_rate gate!
    err_rows = json.loads(json.dumps(attributed))
    for i, st in enumerate(("model_mismatch", "truncated", "content_filtered", "invalid_finish_reason")):
        err_rows[i]["status"] = st
        err_rows[i]["model_ret"] = None
    sc_err4 = score_rows(err_rows, n_boot=50, planned_setup_ids=planned, model="model-cand")
    assert sc_err4["error_rate_pct"] == 2.0
    assert sc_err4["coverage_pct"] == 98.0
    assert sc_err4["eligibility"]["gates"]["error_rate"]["count"] == 4

    err_rows[4]["status"] = "truncated"
    err_rows[4]["model_ret"] = None
    sc_err = score_rows(err_rows, n_boot=50, planned_setup_ids=planned, model="model-cand")
    assert sc_err["error_rate_pct"] == 2.5
    assert sc_err["coverage_pct"] == 97.5
    assert "error_rate" in sc_err["failed_gates"]
    assert sc_err["eligible"] is False
    assert sc_err["Alpha_Composite_Score"] is None

    # 2. Standalone scored row with wrong response_model -> demoted, excluded, fails file_integrity & eligible=False!
    bad_model_rows = json.loads(json.dumps(attributed))
    bad_model_rows[0]["response_model"] = "spoofed-other-model"
    sc_bad_m = score_rows(bad_model_rows, n_boot=50, planned_setup_ids=planned, model="model-cand")
    assert sc_bad_m["eligible"] is False
    assert sc_bad_m["integrity"]["clean"] is False
    assert sc_bad_m["integrity"]["n_row_model_mismatches"] == 1
    assert "file_integrity" in sc_bad_m["failed_gates"]
    assert sc_bad_m["error_rate_pct"] == 0.5
    assert sc_bad_m["n_scored"] == 199

    # 3. Standalone scored row with invalid finish_reason ("length", "content_filter", None) -> fails closed!
    for bad_fr, expected_cls in (("length", "truncated"), ("content_filter", "content_filtered"), (None, "invalid_finish_reason")):
        bad_fr_rows = json.loads(json.dumps(attributed))
        bad_fr_rows[0]["finish_reason"] = bad_fr
        sc_bad_fr = score_rows(bad_fr_rows, n_boot=50, planned_setup_ids=planned, model="model-cand")
        assert sc_bad_fr["eligible"] is False
        assert sc_bad_fr["integrity"]["clean"] is False
        assert sc_bad_fr["integrity"]["n_row_invalid_finish_reasons"] == 1
        assert sc_bad_fr["integrity"]["row_invalid_finish_reasons"][0]["classified_status"] == expected_cls
        assert "file_integrity" in sc_bad_fr["failed_gates"]
        assert sc_bad_fr["error_rate_pct"] == 0.5
        assert sc_bad_fr["n_scored"] == 199
