"""Permanent Round-2 Remediation Regression Suite (options-alpha-bench v2.1 Audit Closure).

Pins every execution-proven defect from Round-2 re-audits:
  1. Standalone `setups_path` companion override blocked; `custom_feed_used` flagged;
     companion `run_meta.json`/`summary.json` cross-checked against hashed per-row
     `run_provenance`; mixed-provenance & standalone unattributed runs fail closed
     (`eligible=False`, `Alpha_Composite_Score=None`, CLI `--strict` rc=2); standalone
     stop audit catches `effective_stop_pct > 0.30` even when `requested_stop_pct` omitted.
  2. `entry_date`, `execution_entry_date` (T+1), and `exit_date` bound in canonical &
     standalone verification (blocking `exit_date="2099-12-31"` CAGR forgery); 1-day
     window CAGR guarded against `OverflowError`.
  3. Bearish options NEVER silently dropped from `pure_vehicle_alpha` when `stock_1x_short`
     is absent; exact constrained no-replacement `etf_2x` + `stock_1x` analytic null
     matching feasible Monte Carlo (`0.0%` on 2-setup fixture); contiguous block-permutation
     controlling Type-I error under AR(1) rho=0.7 overlapping windows.
  4. Prompt <-> Schema <-> Scorer alignment on `horizon_days=21`, `catalyst_exception`
     (options-only + <=25% cap + 11..20 forbidden), unified `min_dte >= 14`, unified
     canonical `long_delta` (`0.55` outright / `0.60`+`0.30` spreads).
  5. Separate entry vs mark quote validity (`$0.00 x $0.05` worthless/far-OTM valid mark);
     zero-open equity bars skipped (no silent close fallback); `--no-json-schema` blocks
     `stock_1x direction="neutral"` coercion and records `stop_clamped=True` on `stock_1x`/
     `etf_2x` `stop_pct=0.90`; completed runs refuse cherry-picking retry unless
     `--force-overwrite` (fresh restart), and `parse_fail`/`truncated` stay immutable on
     crash-resume (retrying only transient `call_err`).
  6. Hardened `compare_runs`/`compare_files`: require `promotion_eligible=True`, required
     matching `response_format`, `delta_composite_score > 0`, non-negative `pure_vehicle_alpha`,
     and non-identical returns (`p_perm != 1.0`) for `PROMOTE`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import http.server
import json
import math
import os
import random
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

V2_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if V2_PARENT not in sys.path:
    sys.path.insert(0, V2_PARENT)

from v2_real import bench_v2, scorer_v21, simulator  # noqa: E402
from v2_real.baselines_v21 import (  # noqa: E402
    compute_date_expected_null_return,
    compute_portfolio_metrics,
    evaluate_all_baselines,
    evaluate_matched_pass_random_null,
    paired_date_permutation_p,
)
from v2_real.opra_loader import load_stock_series  # noqa: E402
from v2_real.simulator import simulate_decision  # noqa: E402
from v2_real.stats_v2 import paired_cluster_permutation_p  # noqa: E402


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def _make_240_verified_universe(
    tmp_path: Path,
    *,
    subdir: str = "feed",
) -> Tuple[Path, Path, List[Dict[str, Any]], Dict[str, Any]]:
    """Build a 20-date x 12-ticker = 240-setup fixture with verified manifest."""
    fdir = tmp_path / subdir
    fdir.mkdir(parents=True, exist_ok=True)
    dates = _generate_20_dates()
    trends = ["uptrend", "downtrend", "chop"]
    setups: List[Dict[str, Any]] = []
    cfs: Dict[str, Any] = {}
    rows_tpl: List[Dict[str, Any]] = []
    rng = random.Random(2026)

    for d_idx, dt in enumerate(dates):
        for i in range(12):
            sym = f"R{i:02d}"
            sid = f"{sym}_{dt}"
            tr = trends[i % 3]
            is_win = (i % 2 == 0)
            noise = rng.uniform(-0.01, 0.01)
            s1 = (0.04 if is_win else -0.04) + noise
            s1s = -s1
            lc = (0.18 if is_win else -0.25) + noise
            lp = (-0.25 if is_win else 0.16) + noise
            cds = (0.12 if is_win else -0.22) + noise
            pds = (-0.22 if is_win else 0.10) + noise
            rets = {
                "stock_1x": round(s1, 6),
                "stock_1x_short": round(s1s, 6),
                "long_call_168dte": round(lc, 6),
                "long_put_168dte": round(lp, 6),
                "call_debit_spread_168dte": round(cds, 6),
                "put_debit_spread_168dte": round(pds, 6),
                "pass": 0.0,
            }
            rets["oracle_best_vehicle"] = round(max(rets.values()), 6)
            setups.append({
                "setup_id": sid,
                "ticker": sym,
                "entry_date": dt,
                "sector": "tech",
                "is_etf": False,
                "horizon_days_default": 21,
                "has_etf_2x": False,
                "underlying": {"close": 100.0, "trend_regime": tr, "vol_regime": "mid"},
                "option_surface": {"iv_rank_tercile": "mid"},
            })
            cfs[sid] = {"setup_id": sid, "ticker": sym, "entry_date": dt, "returns": rets}
            rows_tpl.append({
                "setup_id": sid,
                "ticker": sym,
                "entry_date": dt,
                "trend_regime": tr,
                "vol_regime": "mid",
                "iv_rank_tercile": "mid",
                "has_etf_2x": False,
                "stop_clamped": False,
                "counterfactuals": rets,
                "_is_win": is_win,
            })

    setups_p = fdir / "setups_v2_real.json"
    cf_p = fdir / "counterfactuals_v2_real.json"
    manifest_p = fdir / "setups_v2_real.manifest.json"
    setups_p.write_text(json.dumps(setups), encoding="utf-8")
    cf_p.write_text(json.dumps(cfs), encoding="utf-8")
    s_sha = _sha256_bytes(setups_p.read_bytes())
    c_sha = _sha256_bytes(cf_p.read_bytes())
    manifest_p.write_text(json.dumps({
        "archive_root": "/tmp/synthetic-opra-archive",
        "files": {
            "setups_v2_real.json": {"sha256": s_sha},
            "counterfactuals_v2_real.json": {"sha256": c_sha},
        },
    }), encoding="utf-8")
    prov = {
        "manifest_verified": True,
        "rows_sha256_verified": True,
        "setups_sha256": s_sha,
        "counterfactuals_sha256": c_sha,
        "system_prompt_sha256": "c" * 64,
        "archive_root": "/tmp/synthetic-opra-archive",
        "temperature": 0.0,
        "max_tokens": 1024,
        "response_format": "json_schema",
        "mode": "llm",
        "mechanical": None,
    }
    return setups_p, cf_p, rows_tpl, prov


def _materialize_run(
    prefix: Path,
    rows_tpl: List[Dict[str, Any]],
    *,
    model: str,
    prov: Dict[str, Any],
    trade_vehicle: str = "long_call",
    ret_key: str = "long_call_168dte",
    setups_path_in_summary: Optional[str] = None,
    row_overrides: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    meta_overrides: Optional[Dict[str, Any]] = None,
    summary_overrides: Optional[Dict[str, Any]] = None,
) -> Path:
    row_prov = {
        "mode": prov["mode"],
        "mechanical": prov["mechanical"],
        "model": model,
        "expected_model": model,
        "setups_sha256": prov["setups_sha256"],
        "counterfactuals_sha256": prov["counterfactuals_sha256"],
        "system_prompt_sha256": prov["system_prompt_sha256"],
        "archive_root": prov["archive_root"],
        "temperature": prov["temperature"],
        "max_tokens": prov["max_tokens"],
        "response_format": prov["response_format"],
    }
    out_rows: List[Dict[str, Any]] = []
    for idx, src in enumerate(rows_tpl):
        r = json.loads(json.dumps(src))
        is_win = r.pop("_is_win")
        if is_win:
            r.update({
                "status": "ok",
                "vehicle": trade_vehicle,
                "direction": "bullish",
                "model_ret": r["counterfactuals"][ret_key],
                "dte_actual": 168 if trade_vehicle in scorer_v21.OPTION_VEHICLES else None,
                "requested_target_dte": 168 if trade_vehicle in scorer_v21.OPTION_VEHICLES else None,
                "requested_long_delta": 0.55 if trade_vehicle == "long_call" else None,
                "requested_horizon_days": 21,
                "effective_stop_pct": 0.30 if trade_vehicle in scorer_v21.OPTION_VEHICLES else 0.15,
                "holding_days": 21,
            })
        else:
            r.update({
                "status": "pass",
                "vehicle": "pass",
                "direction": "neutral",
                "model_ret": 0.0,
                "holding_days": 0,
            })
        r["expected_model"] = model
        r["response_model"] = model
        r["finish_reason"] = "stop"
        r["run_provenance"] = dict(row_prov)
        if row_overrides is not None:
            row_overrides(idx, r)
        out_rows.append(r)

    rows_p = Path(f"{prefix}_rows.jsonl")
    meta_p = Path(f"{prefix}_run_meta.json")
    sum_p = Path(f"{prefix}_summary.json")
    rows_p.write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    r_sha = _sha256_bytes(rows_p.read_bytes())

    meta_obj = {**row_prov, "rows_sha256": r_sha}
    if meta_overrides:
        meta_obj.update(meta_overrides)
    meta_p.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    if setups_path_in_summary is not None or summary_overrides is not None:
        s_meta = {**row_prov, "rows_sha256": r_sha}
        if setups_path_in_summary is not None:
            s_meta["setups_path"] = setups_path_in_summary
        if summary_overrides:
            s_meta.update(summary_overrides)
        sum_p.write_text(json.dumps({"meta": s_meta, "rows_sha256": r_sha}, indent=2), encoding="utf-8")
    return rows_p


# ---------------------------------------------------------------------------
# 1. Companion setups_path override, companion <-> row_provenance binding,
#    mixed provenance, standalone fail-closed, and effective_stop_pct > 0.30
# ---------------------------------------------------------------------------

def test_r2_companion_setups_path_override_blocked_and_custom_feed_flagged(tmp_path: Path):
    """Attacker-signed companion setups_path MUST be ignored when --setups is not passed."""
    evil_setups, evil_cf, rows_tpl, prov = _make_240_verified_universe(tmp_path, subdir="evil_feed")
    evil_rows = _materialize_run(
        tmp_path / "evil_run",
        rows_tpl,
        model="evil-model",
        prov=prov,
        setups_path_in_summary=str(evil_setups),
    )

    # Without explicit --setups: MUST NOT trust companion summary.json's setups_path!
    sc_default = scorer_v21.score_file(str(evil_rows), n_boot=30)
    assert sc_default["real_opra_evidence"] is False
    assert sc_default["promotion_eligible"] is False
    assert sc_default["eligible"] is False
    assert sc_default["Alpha_Composite_Score"] is None
    assert sc_default["provenance"]["canonical_feed_verified"] is False
    assert sc_default["provenance"]["custom_feed_used"] is False

    rc_default = scorer_v21.main([str(evil_rows), "--n-boot", "20", "--format", "json"])
    assert rc_default == 2

    # With explicit --setups pointing to non-default feed: custom_feed_used=True, --strict rejects!
    sc_custom = scorer_v21.score_file(
        str(evil_rows), setups_path=str(evil_setups), counterfactuals_path=str(evil_cf), n_boot=30
    )
    assert sc_custom["provenance"]["custom_feed_used"] is True
    rc_strict = scorer_v21.main([
        str(evil_rows), "--setups", str(evil_setups), "--counterfactuals", str(evil_cf),
        "--n-boot", "20", "--format", "json", "--strict",
    ])
    assert rc_strict == 2


def test_r2_companion_metadata_bound_to_row_run_provenance(tmp_path: Path):
    """Tampering run_meta.json or summary.json metadata vs hashed row run_provenance MUST fail closed."""
    setups_p, cf_p, rows_tpl, prov = _make_240_verified_universe(tmp_path)
    for field, spoof_val in (
        ("temperature", 0.7),
        ("max_tokens", 4096),
        ("system_prompt_sha256", "9" * 64),
        ("response_format", "none"),
        ("model", "spoofed-model-name"),
    ):
        run_p = _materialize_run(
            tmp_path / f"tamper_meta_{field}",
            rows_tpl,
            model="cand-model",
            prov=prov,
            meta_overrides={field: spoof_val},
        )
        sc = scorer_v21.score_file(str(run_p), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=20)
        assert sc["real_opra_evidence"] is False, field
        assert sc["promotion_eligible"] is False, field
        assert sc["eligible"] is False, field
        assert sc["Alpha_Composite_Score"] is None, field
        assert sc["provenance"]["companion_hash_mismatch"] is True, field
        assert "file_integrity" in sc["failed_gates"], field

    # Also verify compare_files fails comparison.valid=False when candidate run_meta lies about temperature
    base_p = _materialize_run(tmp_path / "base_ok", rows_tpl, model="base-m", prov=prov, trade_vehicle="stock_1x", ret_key="stock_1x")
    cand_bad_p = _materialize_run(
        tmp_path / "cand_bad_meta", rows_tpl, model="cand-m", prov=prov,
        meta_overrides={"temperature": 0.9},
    )
    cmp_res = scorer_v21.compare_files(
        str(base_p), str(cand_bad_p), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=20
    )
    assert cmp_res["comparison"]["valid"] is False
    assert cmp_res["verdict"] != "PROMOTE"
    assert cmp_res["candidate"]["eligible"] is False


def test_r2_mixed_provenance_and_standalone_effective_stop_above_30pct(tmp_path: Path):
    """Mixed per-row run_provenance and omitted requested_stop_pct with effective_stop_pct=0.90 MUST fail closed."""
    setups_p, cf_p, rows_tpl, prov = _make_240_verified_universe(tmp_path)

    # 1. Mixed run_provenance inside rows.jsonl (row 0 has temperature=0.7 vs 0.0)
    def _mix_row0(idx: int, r: Dict[str, Any]) -> None:
        if idx == 0:
            r["run_provenance"]["temperature"] = 0.7

    mixed_p = _materialize_run(tmp_path / "mixed_prov", rows_tpl, model="mix-m", prov=prov, row_overrides=_mix_row0)
    sc_mix = scorer_v21.score_file(str(mixed_p), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=20)
    assert sc_mix["integrity"]["mixed_provenance"] is True
    assert sc_mix["integrity"]["clean"] is False
    assert sc_mix["eligible"] is False
    assert sc_mix["Alpha_Composite_Score"] is None
    assert sc_mix["real_opra_evidence"] is False

    # 2. Standalone stop audit: effective_stop_pct=0.90 with requested_stop_pct OMITTED & stop_clamped=False
    bad_stop_rows = [json.loads(line) for line in Path(mixed_p).read_text(encoding="utf-8").splitlines()]
    for r in bad_stop_rows:
        r["run_provenance"]["temperature"] = 0.0
    for r in bad_stop_rows:
        if r["status"] == "ok":
            r.pop("requested_stop_pct", None)
            r["effective_stop_pct"] = 0.90
            r["stop_clamped"] = False
            break
    sc_stop = scorer_v21.score_rows(bad_stop_rows, planned_setup_ids=[r["setup_id"] for r in bad_stop_rows], n_boot=20)
    assert sc_stop["eligible"] is False
    assert sc_stop["Alpha_Composite_Score"] is None
    assert sc_stop["eligibility"]["n_stop_clamped"] >= 1
    assert "stop_clamped" in sc_stop["failed_gates"]
    assert "file_integrity" in sc_stop["failed_gates"]


# ---------------------------------------------------------------------------
# 2. entry_date / execution_entry_date / exit_date binding & 1-day CAGR guard
# ---------------------------------------------------------------------------

def test_r2_exit_date_2099_forgery_and_t0_exec_date_blocked_plus_1day_cagr_safe(tmp_path: Path):
    setups_p, cf_p, rows_tpl, prov = _make_240_verified_universe(tmp_path)

    # 2a. Impossible exit_date="2099-12-31" blocked BOTH in canonical score_file AND standalone score_rows
    def _forge_exit_2099(idx: int, r: Dict[str, Any]) -> None:
        if r["status"] == "ok" and idx == 0:
            r["exit_date"] = "2099-12-31"

    p_2099 = _materialize_run(tmp_path / "exit_2099", rows_tpl, model="cagr-forger", prov=prov, row_overrides=_forge_exit_2099)
    sc_2099 = scorer_v21.score_file(str(p_2099), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=20)
    assert sc_2099["eligible"] is False
    assert sc_2099["Alpha_Composite_Score"] is None
    assert sc_2099["real_opra_evidence"] is False
    assert sc_2099["integrity"]["n_date_integrity_violations"] >= 1
    assert any("exit_date_out_of_horizon_bounds" in m for m in sc_2099["provenance"]["canonical_feed_mismatches"])

    # Standalone score_rows ALSO catches exit_date="2099-12-31"!
    rows_2099 = [json.loads(line) for line in p_2099.read_text(encoding="utf-8").splitlines()]
    sc_2099_standalone = scorer_v21.score_rows(rows_2099, planned_setup_ids=[r["setup_id"] for r in rows_2099], n_boot=20)
    assert sc_2099_standalone["eligible"] is False
    assert "file_integrity" in sc_2099_standalone["failed_gates"]

    # 2b. T+0 execution_entry_date == entry_date blocked on active trade
    def _forge_t0_exec(idx: int, r: Dict[str, Any]) -> None:
        if r["status"] == "ok" and idx == 0:
            r["execution_entry_date"] = r["entry_date"]

    p_t0 = _materialize_run(tmp_path / "exec_t0", rows_tpl, model="t0-forger", prov=prov, row_overrides=_forge_t0_exec)
    sc_t0 = scorer_v21.score_file(str(p_t0), setups_path=str(setups_p), counterfactuals_path=str(cf_p), n_boot=20)
    assert sc_t0["eligible"] is False
    assert sc_t0["integrity"]["n_date_integrity_violations"] >= 1

    # 2c. 1-day huge-gain window MUST NOT raise OverflowError in baselines_v21 CAGR!
    one_day_rows = [{
        "setup_id": "FAST_2025-01-02",
        "ticker": "FAST",
        "entry_date": "2025-01-02",
        "exit_date": "2025-01-03",
        "holding_days": 1,
        "status": "ok",
        "vehicle": "long_call",
        "direction": "bullish",
        "model_ret": 10.0,  # +1000% in 1 day -> 11.0 ** 365.25 previously raised OverflowError!
        "counterfactuals": {"stock_1x": 0.05},
    }]
    pm = compute_portfolio_metrics(one_day_rows)
    assert pm["annualized_cagr_pct"] is not None
    assert math.isfinite(pm["annualized_cagr_pct"])


# ---------------------------------------------------------------------------
# 3. Pure vehicle alpha bearish-option drop bug, constrained no-replacement
#    analytic null, and block-permutation AR(1) Type-I error control
# ---------------------------------------------------------------------------

def test_r2_bearish_options_never_silently_dropped_from_pure_vehicle_alpha():
    """Missing stock_1x_short on bearish puts MUST NOT drop 71 losing puts and report positive alpha."""
    dates = _generate_20_dates()
    rows_legacy: List[Dict[str, Any]] = []
    for d_idx, dt in enumerate(dates):
        # 1 slightly positive bullish call per date
        rows_legacy.append({
            "setup_id": f"BULL_{dt}", "ticker": "BULL", "entry_date": dt,
            "trend_regime": "uptrend", "vol_regime": "mid", "iv_rank_tercile": "mid",
            "status": "ok", "vehicle": "long_call", "direction": "bullish",
            "model_ret": 0.05, "dte_actual": 168, "stop_clamped": False,
            "counterfactuals": {"stock_1x": 0.04, "long_call_168dte": 0.05, "pass": 0.0, "oracle_best_vehicle": 0.10},
        })
        # 4 losing bearish puts per date (80 total) WITHOUT stock_1x_short in legacy counterfactual!
        for j in range(4):
            rows_legacy.append({
                "setup_id": f"PUT{j}_{dt}", "ticker": f"PUT{j}", "entry_date": dt,
                "trend_regime": "downtrend", "vol_regime": "mid", "iv_rank_tercile": "mid",
                "status": "ok", "vehicle": "long_put", "direction": "bearish",
                "model_ret": -0.25, "dte_actual": 168, "stop_clamped": False,
                "counterfactuals": {"stock_1x": 0.03, "long_put_168dte": -0.25, "pass": 0.0, "oracle_best_vehicle": 0.10},
            })

    bb = evaluate_all_baselines(rows_legacy, n_boot=50, seed=42)
    pva = bb["pure_vehicle_alpha"]
    assert pva["pure_vehicle_alpha_available"] is False
    assert pva["n_excluded_unmatched_direction"] == 80
    assert pva["paired_alpha"]["delta_mean_date_ret_pct"] is None
    assert pva["traded_only_pure_vehicle_alpha"]["mean_alpha_pct"] is None

    sc = scorer_v21.score_rows(rows_legacy, planned_setup_ids=[r["setup_id"] for r in rows_legacy], n_boot=30)
    assert sc["alpha"]["pure_vehicle_alpha_pct"] is None
    assert "pure_vehicle_alpha_available" in sc["failed_gates"]
    assert sc["eligible"] is False

    # With stock_1x_short present, ALL 80 losing puts are included and pure_vehicle_alpha is deeply negative!
    rows_complete = json.loads(json.dumps(rows_legacy))
    for r in rows_complete:
        r["counterfactuals"]["stock_1x_short"] = -r["counterfactuals"]["stock_1x"]
    bb_ok = evaluate_all_baselines(rows_complete, n_boot=50, seed=42)
    assert bb_ok["pure_vehicle_alpha"]["pure_vehicle_alpha_available"] is True
    assert bb_ok["pure_vehicle_alpha"]["n_excluded_unmatched_direction"] == 0
    assert bb_ok["pure_vehicle_alpha"]["paired_alpha"]["delta_mean_date_ret_pct"] < -10.0


def test_r2_constrained_no_replacement_etf_stock_analytic_null_exact():
    """Exact 2-setup ETF+stock constrained no-replacement null MUST give 0.0% alpha (NOT -5%/-10%)."""
    two_rows = [
        {
            "setup_id": "ETF1_2025-06-06", "ticker": "ETF1", "entry_date": "2025-06-06",
            "has_etf_2x": True, "status": "ok", "vehicle": "etf_2x", "direction": "bullish",
            "model_ret": 0.20,
            "counterfactuals": {"stock_1x": 0.10, "etf_2x": 0.20, "pass": 0.0},
        },
        {
            "setup_id": "STK1_2025-06-06", "ticker": "STK1", "entry_date": "2025-06-06",
            "has_etf_2x": False, "status": "ok", "vehicle": "stock_1x", "direction": "bullish",
            "model_ret": -0.10,
            "counterfactuals": {"stock_1x": -0.10, "pass": 0.0},
        },
    ]
    exp_null = compute_date_expected_null_return(two_rows)
    assert math.isclose(exp_null, 0.05, abs_tol=1e-12)
    rn = evaluate_matched_pass_random_null(two_rows, n_boot=200, seed=42)
    assert rn["selectivity_alpha_date_pct"] == 0.0
    assert math.isclose(rn["null_mc_distribution"]["mean_date_ret_pct_median"], 5.0, abs_tol=1e-6)

    # Multi-ticker mixed pool: 3 etf_2x-eligible + 3 stock-only; 2 etf_2x + 2 stock_1x trades
    mixed_rows = [
        {"setup_id": f"E{i}_2025-06-06", "ticker": f"E{i}", "entry_date": "2025-06-06",
         "has_etf_2x": True, "status": "ok" if i < 2 else "pass",
         "vehicle": "etf_2x" if i < 2 else "pass", "direction": "bullish" if i < 2 else "neutral",
         "model_ret": (0.20 + 0.02 * i) if i < 2 else 0.0,
         "counterfactuals": {"stock_1x": 0.10 + 0.01 * i, "etf_2x": 0.20 + 0.02 * i, "pass": 0.0}}
        for i in range(3)
    ] + [
        {"setup_id": f"S{i}_2025-06-06", "ticker": f"S{i}", "entry_date": "2025-06-06",
         "has_etf_2x": False, "status": "ok" if i < 2 else "pass",
         "vehicle": "stock_1x" if i < 2 else "pass", "direction": "bullish" if i < 2 else "neutral",
         "model_ret": (-0.10 - 0.02 * i) if i < 2 else 0.0,
         "counterfactuals": {"stock_1x": -0.10 - 0.02 * i, "pass": 0.0}}
        for i in range(3)
    ]
    analytic = compute_date_expected_null_return(mixed_rows)
    # Exact combinatorics: E-pool m=3, k_A=2 -> P(stock -> i in E) = (3-2)/(3*4) = 1/12;
    # P(stock -> j in S) = 1/4!
    e_etf_mean = (0.20 + 0.22 + 0.24) / 3.0
    s_slot_exp = (1.0 / 12.0) * (0.10 + 0.11 + 0.12) + (1.0 / 4.0) * (-0.10 - 0.12 - 0.14)
    exact_expected = (2.0 * e_etf_mean + 2.0 * s_slot_exp) / 6.0
    assert math.isclose(analytic, exact_expected, abs_tol=1e-12)


def test_r2_block_permutation_controls_type1_error_under_ar1_overlap():
    """Contiguous block sign-flip MUST control AR(1) rho=0.7 Type-I error well below the old ~40%."""
    rng = random.Random(20261207)
    n_trials = 120
    n_len = 120
    rejects_base = 0
    rejects_stats = 0
    fake_dates = [f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_len)]
    for t in range(n_trials):
        x = [0.0] * n_len
        for i in range(1, n_len):
            x[i] = 0.7 * x[i - 1] + rng.gauss(0.0, 1.0)
        p_b = paired_date_permutation_p(x, n_perm=300, seed=t)
        if p_b is not None and p_b < 0.05:
            rejects_base += 1
        p_s = paired_cluster_permutation_p(x, fake_dates, b=300, seed=t, block_len=2, ordered_blocks=True)
        if p_s is not None and p_s < 0.05:
            rejects_stats += 1

    # Old i.i.d. sign-flip had ~40% Type-I error; block sign-flip MUST stay <= 15%!
    assert rejects_base / n_trials <= 0.15, f"AR(1) Type-I error too high: {rejects_base}/{n_trials}"
    assert rejects_stats / n_trials <= 0.15, f"stats_v2 AR(1) Type-I error too high: {rejects_stats}/{n_trials}"


# ---------------------------------------------------------------------------
# 4. Horizon/catalyst alignment, <=25% cap, unified min_dte=14, canonical deltas
# ---------------------------------------------------------------------------

def test_r2_horizon_catalyst_cap_and_unified_min_dte_14(tmp_path: Path):
    # Prompt documents horizon_days=21, catalyst_exception=false, 0.55 outright vs 0.60/0.30 spreads
    assert "horizon_days = 21" in bench_v2.DEFAULT_SYSTEM_PROMPT
    assert "0.55" in bench_v2.DEFAULT_SYSTEM_PROMPT and "0.60" in bench_v2.DEFAULT_SYSTEM_PROMPT

    # Schema/parser explicitly rejects horizon_days in 11..20
    dec_15, err_15 = bench_v2.parse_decision_json(json.dumps({
        "vehicle": "long_call", "direction": "bullish", "target_dte": 168,
        "long_delta": 0.55, "short_delta": None, "horizon_days": 15,
        "stop_pct": 0.30, "catalyst_exception": False, "conviction": 7, "thesis": "Forbidden 15d.",
    }))
    assert dec_15 is None and "schema_forbidden_horizon_days_range" in (err_15 or "")

    # 100% 5d stock_1x with catalyst_exception=True MUST be rejected (cannot score eligible=True!)
    _, _, rows_tpl, _ = _make_240_verified_universe(tmp_path)
    cat_eq_rows = []
    for src in rows_tpl:
        r = json.loads(json.dumps(src))
        is_win = r.pop("_is_win")
        if is_win:
            r.update({
                "status": "ok", "vehicle": "stock_1x", "direction": "bullish",
                "model_ret": r["counterfactuals"]["stock_1x"],
                "requested_horizon_days": 5, "catalyst_exception": True,
                "effective_stop_pct": 0.15, "holding_days": 5,
            })
        else:
            r.update({"status": "pass", "vehicle": "pass", "direction": "neutral", "model_ret": 0.0, "holding_days": 0})
        cat_eq_rows.append(r)
    sc_cat_eq = scorer_v21.score_rows(cat_eq_rows, planned_setup_ids=[r["setup_id"] for r in cat_eq_rows], n_boot=20)
    assert sc_cat_eq["eligible"] is False
    assert sc_cat_eq["Alpha_Composite_Score"] is None
    assert "rule_violations" in sc_cat_eq["failed_gates"]

    # >25% catalyst_exception on options MUST fail catalyst_exception_rate gate
    cat_opt_rows = []
    for idx, src in enumerate(rows_tpl):
        r = json.loads(json.dumps(src))
        is_win = r.pop("_is_win")
        if is_win:
            r.update({
                "status": "ok", "vehicle": "long_call", "direction": "bullish",
                "model_ret": r["counterfactuals"]["long_call_168dte"],
                "requested_target_dte": 21, "dte_actual": 21,
                "requested_horizon_days": 7, "catalyst_exception": True,
                "effective_stop_pct": 0.30, "holding_days": 7,
            })
        else:
            r.update({"status": "pass", "vehicle": "pass", "direction": "neutral", "model_ret": 0.0, "holding_days": 0})
        cat_opt_rows.append(r)
    sc_cat_cap = scorer_v21.score_rows(cat_opt_rows, planned_setup_ids=[r["setup_id"] for r in cat_opt_rows], n_boot=20)
    assert sc_cat_cap["eligible"] is False
    assert "catalyst_exception_rate" in sc_cat_cap["failed_gates"]

    # simulator.py MUST NEVER pick a 10-DTE contract when catalyst_exception=True (unified 14d floor!)
    stock_hdr = [
        "created", "last_trade", "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
    ]
    srows = [
        ["2025-01-03T17:15:00", "2025-01-03T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 100.0, 101.0, 99.0, 101.0, 1000000, 1000, 100, 1, 100.9, 0, 100, 1, 101.1, 0],
    ]
    _write_gz_csv(tmp_path / "arch" / "stock_eod" / "CATX" / "2025.csv.gz", stock_hdr, srows)
    (tmp_path / "arch" / "corporate_actions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "arch" / "corporate_actions" / "splits_dividends.json").write_text("{}")
    opt_hdr = [
        "symbol", "expiration", "strike", "right", "timestamp",
        "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition",
        "ask_size", "ask_exchange", "ask", "ask_condition",
        "delta", "theta", "vega", "rho", "implied_vol", "underlying_price",
    ]
    oi_hdr = ["symbol", "expiration", "strike", "right", "timestamp", "open_interest"]
    # Only a 10-DTE expiry (2025-01-16 from T+1 2025-01-06) exists on the chain!
    q10 = [["CATX", "2025-01-16", 100.0, "CALL", "2025-01-06T16:00:00", 2.0, 2.1, 1.9, 2.0, 200, 50, 10, 1, 1.95, 50, 10, 1, 2.05, 50, 0.55, -0.05, 5.0, 1.0, 0.35, 100.0]]
    _write_gz_csv(tmp_path / "arch" / "option_greeks_eod" / "CATX" / "2025" / "20250106.csv.gz", opt_hdr, q10)
    _write_gz_csv(tmp_path / "arch" / "option_oi" / "CATX" / "2025" / "20250106.csv.gz", oi_hdr, [["CATX", "2025-01-16", 100.0, "CALL", "2025-01-06T16:00:00", 500]])
    sim_10 = simulate_decision(
        "CATX", "2025-01-03", "long_call", direction="bullish",
        target_dte=15, long_delta=0.55, horizon_days=7, stop_pct=0.30,
        catalyst_exception=True, archive_root=str(tmp_path / "arch"),
    )
    assert sim_10.status == "sim_fail"
    assert sim_10.detail == "no_eligible_expiration"


# ---------------------------------------------------------------------------
# 5. $0.00 bid mark validity, zero-open equity skip, --no-json-schema guards,
#    completed-run cherry-picking block & immutable parse_fail/truncated
# ---------------------------------------------------------------------------

def test_r2_zero_bid_mark_valid_zero_open_skipped_and_equity_clamping(tmp_path: Path):
    root = tmp_path / "sim_arch"
    stock_hdr = [
        "created", "last_trade", "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
    ]
    # Symbol ZBID: normal stock bars; long_call crashes to $0.00 x $0.05; spread short leg goes $0.00 x $0.05!
    srows = [
        ["2025-01-03T17:15:00", "2025-01-03T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 98.0,  99.0,  95.0, 96.0,  1000000, 1000, 100, 1, 95.9, 0, 100, 1, 96.1, 0],
    ]
    _write_gz_csv(root / "stock_eod" / "ZBID" / "2025.csv.gz", stock_hdr, srows)
    # Symbol ZOPN: T+1 bar has open=0.0 -> MUST be skipped, NOT substituted with close=100.0!
    zopn_rows = [
        ["2025-01-03T17:15:00", "2025-01-03T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 0.0,   101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
    ]
    _write_gz_csv(root / "stock_eod" / "ZOPN" / "2025.csv.gz", stock_hdr, zopn_rows)
    (root / "corporate_actions").mkdir(parents=True, exist_ok=True)
    (root / "corporate_actions" / "splits_dividends.json").write_text("{}")

    opt_hdr = [
        "symbol", "expiration", "strike", "right", "timestamp",
        "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition",
        "ask_size", "ask_exchange", "ask", "ask_condition",
        "delta", "theta", "vega", "rho", "implied_vol", "underlying_price",
    ]
    oi_hdr = ["symbol", "expiration", "strike", "right", "timestamp", "open_interest"]
    day0 = [
        ["ZBID", "2025-06-20", 100.0, "CALL", "2025-01-06T16:00:00", 5.0, 5.1, 4.9, 5.0, 200, 50, 10, 1, 4.90, 50, 10, 1, 5.10, 50, 0.55, -0.02, 10.0, 2.0, 0.35, 100.0],
        ["ZBID", "2025-06-20", 115.0, "CALL", "2025-01-06T16:00:00", 1.5, 1.6, 1.4, 1.5, 200, 50, 10, 1, 1.45, 50, 10, 1, 1.55, 50, 0.30, -0.01, 5.0, 1.0, 0.33, 100.0],
        ["ZBID", "2025-06-20", 100.0, "PUT",  "2025-01-06T16:00:00", 5.0, 5.1, 4.9, 5.0, 200, 50, 10, 1, 4.90, 50, 10, 1, 5.10, 50, -0.55, -0.02, 10.0, -2.0, 0.35, 100.0],
    ]
    # Day 1: CALL 100 crashes to $0.00 x $0.05 (worthless wipeout!); CALL 115 goes $0.00 x $0.05 (far-OTM short leg!)
    # PUT 100 goes $6.00 x $6.20 while PUT 85 (not used) - test CALL spread with long=5.50x5.70 and short=0.00x0.05!
    day1 = [
        ["ZBID", "2025-06-20", 100.0, "CALL", "2025-01-07T16:00:00", 0.01, 0.05, 0.0, 0.01, 200, 50, 10, 1, 0.00, 50, 10, 1, 0.05, 50, 0.02, -0.01, 1.0, 0.0, 0.35, 96.0],
        ["ZBID", "2025-06-20", 115.0, "CALL", "2025-01-07T16:00:00", 0.01, 0.05, 0.0, 0.01, 200, 50, 10, 1, 0.00, 50, 10, 1, 0.05, 50, 0.01, -0.01, 1.0, 0.0, 0.33, 96.0],
        ["ZBID", "2025-06-20", 100.0, "PUT",  "2025-01-07T16:00:00", 6.0, 6.2, 5.9, 6.0, 200, 50, 10, 1, 6.00, 50, 10, 1, 6.20, 50, -0.65, -0.02, 10.0, -2.0, 0.35, 96.0],
    ]
    for ymd, qrows in (("20250106", day0), ("20250107", day1)):
        _write_gz_csv(root / "option_greeks_eod" / "ZBID" / "2025" / f"{ymd}.csv.gz", opt_hdr, qrows)
        _write_gz_csv(root / "option_oi" / "ZBID" / "2025" / f"{ymd}.csv.gz", oi_hdr, [[r[0], r[1], r[2], r[3], r[4], 500] for r in qrows])

    # 1. Worthless long_call ($0.00 x $0.05) -> valid mark quote -> stop_loss at -100% (NOT sim_fail!)
    res_wipe = simulate_decision("ZBID", "2025-01-03", "long_call", target_dte=168, long_delta=0.55, horizon_days=21, stop_pct=0.30, archive_root=str(root))
    assert res_wipe.status == "ok"
    assert res_wipe.exit_reason == "stop_loss"
    assert res_wipe.ret == -1.0

    # 2. Spread with far-OTM $0.00 x $0.05 short leg -> valid mark quote (NOT broken_spread_quote_in_walk!)
    res_spd = simulate_decision("ZBID", "2025-01-03", "call_debit_spread", target_dte=168, long_delta=0.55, short_delta=0.30, horizon_days=21, stop_pct=0.30, archive_root=str(root))
    assert res_spd.status == "ok"
    assert res_spd.exit_reason == "stop_loss"

    # 3. Zero-open equity bar skipped cleanly (no close substitution!)
    z_dates, _ = load_stock_series("ZOPN", str(root))
    assert "2025-01-06" not in z_dates
    res_zopn = simulate_decision("ZOPN", "2025-01-03", "stock_1x", direction="bullish", horizon_days=21, stop_pct=0.15, archive_root=str(root))
    assert res_zopn.status == "sim_fail"

    # 4. --no-json-schema guards: stock_1x direction="neutral" -> rule_violation; stop_pct=0.90 -> stop_clamped=True!
    res_neut = simulate_decision("ZBID", "2025-01-03", "stock_1x", direction="neutral", horizon_days=21, stop_pct=0.15, archive_root=str(root))
    assert res_neut.status == "rule_violation"
    assert "stock_1x_requires_directional_stance" in (res_neut.detail or "")

    res_clamp = simulate_decision("ZBID", "2025-01-03", "stock_1x", direction="bullish", horizon_days=21, stop_pct=0.90, archive_root=str(root))
    assert res_clamp.status == "ok"
    assert res_clamp.effective_stop_pct == 0.30
    assert res_clamp.stop_clamped is True


def test_r2_completed_run_blocks_cherry_pick_and_parse_fail_immutable(tmp_path: Path):
    """Completed runs refuse overwrite without --force-overwrite; crash-resume keeps parse_fail/truncated immutable."""
    model_id = "r2-test-model"
    phase = {"mode": "initial"}
    calls: List[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            user_txt = req["messages"][-1]["content"]
            tick = next((ln.split()[1] for ln in user_txt.splitlines() if ln.startswith("TICKER: ")), "?")
            calls.append(tick)
            pass_json = json.dumps({"vehicle": "pass", "direction": "neutral", "conviction": 3, "thesis": "Pass."})
            if phase["mode"] == "initial":
                if tick == "T1":
                    content, fr = "UNPARSEABLE_PROSE", "stop"
                elif tick == "T2":
                    content, fr = pass_json, "length"
                else:
                    content, fr = pass_json, "stop"
            else:
                content, fr = pass_json, "stop"
            body = json.dumps({
                "id": f"cmpl-{len(calls)}", "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": fr}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        setups = [
            {
                "setup_id": f"{t}_2025-06-06", "ticker": t, "entry_date": "2025-06-06",
                "sector": "tech", "is_etf": False, "horizon_days_default": 21, "has_etf_2x": False,
                "underlying": {"close": 100.0, "trend_regime": "chop", "vol_regime": "mid"},
                "option_surface": {"iv_rank_tercile": "mid"}, "etf_2x_context": {"has_etf_2x": False}, "broad_tape": {},
            }
            for t in ("T0", "T1", "T2")
        ]
        sp = tmp_path / "setups.json"
        cp = tmp_path / "cfs.json"
        sp.write_text(json.dumps(setups), encoding="utf-8")
        cp.write_text(json.dumps({s["setup_id"]: {"returns": {"stock_1x": 0.01, "pass": 0.0}} for s in setups}), encoding="utf-8")
        out_p = tmp_path / "run"

        def _run(extra: Optional[List[str]] = None) -> subprocess.CompletedProcess:
            cmd = [
                sys.executable, bench_v2.__file__,
                "--endpoint", f"http://127.0.0.1:{port}", "--model", model_id,
                "--setups", str(sp), "--counterfactuals", str(cp),
                "--archive-root", str(tmp_path / "no_arch"), "--out", str(out_p),
            ] + (extra or [])
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        # 1. Initial run completes: T0=pass, T1=parse_fail, T2=truncated
        p1 = _run()
        assert p1.returncode == 0, p1.stderr + p1.stdout
        assert len(calls) == 3

        # 2. Attempting to re-run completed run without --force-overwrite MUST REFUSE (0 new calls)!
        phase["mode"] = "healed"
        p2 = _run()
        assert p2.returncode != 0
        assert "REFUSING TO OVERWRITE COMPLETED RUN" in (p2.stderr + p2.stdout)
        assert len(calls) == 3

        # 3. Crash-resume (without summary.json) MUST keep parse_fail & truncated IMMUTABLE (0 new calls)!
        Path(f"{out_p}_summary.json").unlink()
        p3 = _run()
        assert p3.returncode == 0, p3.stderr + p3.stdout
        assert len(calls) == 3
        rows_after_resume = [json.loads(ln) for ln in Path(f"{out_p}_rows.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["status"] for r in rows_after_resume] == ["pass", "parse_fail", "truncated"]

        # 4. Explicit --force-overwrite wipes everything and re-runs ALL 3 setups fresh (NOT cherry-picking)!
        p4 = _run(["--force-overwrite"])
        assert p4.returncode == 0, p4.stderr + p4.stdout
        assert len(calls) == 6
        rows_fresh = [json.loads(ln) for ln in Path(f"{out_p}_rows.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["status"] for r in rows_fresh] == ["pass", "pass", "pass"]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 6. Hardened compare_runs / compare_files promotion gates
# ---------------------------------------------------------------------------

def test_r2_compare_runs_hardened_promotion_gates(tmp_path: Path):
    """Block PROMOTE on: missing response_format, promotion_eligible=False, identical returns,
    delta_composite_score <= 0, or negative pure_vehicle_alpha."""
    _, _, rows_tpl, prov = _make_240_verified_universe(tmp_path)
    planned = [r["setup_id"] for r in rows_tpl]

    def _build_rows(model: str, p: Dict[str, Any], ret_fn: Callable[[Dict[str, Any]], float], vehicle: str = "long_call", pass_uptrend: bool = True) -> List[Dict[str, Any]]:
        rp = {
            "mode": p.get("mode", "llm"), "mechanical": p.get("mechanical"),
            "model": model, "expected_model": model,
            "setups_sha256": p["setups_sha256"], "counterfactuals_sha256": p["counterfactuals_sha256"],
            "system_prompt_sha256": p["system_prompt_sha256"], "archive_root": p["archive_root"],
            "temperature": p["temperature"], "max_tokens": p["max_tokens"],
            "response_format": p.get("response_format"),
        }
        out = []
        for src in rows_tpl:
            r = json.loads(json.dumps(src))
            is_win = r.pop("_is_win")
            enter = is_win if pass_uptrend else (r["trend_regime"] == "uptrend" or is_win)
            if enter:
                r.update({
                    "status": "ok", "vehicle": vehicle, "direction": "bullish",
                    "model_ret": ret_fn(r),
                    "dte_actual": 168 if vehicle in scorer_v21.OPTION_VEHICLES else None,
                    "holding_days": 21,
                })
            else:
                r.update({"status": "pass", "vehicle": "pass", "direction": "neutral", "model_ret": 0.0, "holding_days": 0})
            r.update({"expected_model": model, "response_model": model, "finish_reason": "stop", "run_provenance": dict(rp)})
            out.append(r)
        return out

    base_p = {**prov, "model": "base-m", "expected_model": "base-m"}
    cand_p = {**prov, "model": "cand-m", "expected_model": "cand-m"}

    # 6a. Omitting response_format on BOTH sides -> REJECT_PROVENANCE_MISMATCH!
    bp_norf = {k: v for k, v in base_p.items() if k != "response_format"}
    cp_norf = {k: v for k, v in cand_p.items() if k != "response_format"}
    b_norf = _build_rows("base-m", bp_norf, lambda r: r["counterfactuals"]["stock_1x"], vehicle="stock_1x")
    c_norf = _build_rows("cand-m", cp_norf, lambda r: r["counterfactuals"]["long_call_168dte"], vehicle="long_call")
    cmp_norf = scorer_v21.compare_runs(
        b_norf, c_norf, n_boot=50, planned_setup_ids=planned,
        baseline_provenance=bp_norf, candidate_provenance=cp_norf,
    )
    assert cmp_norf["verdict"] == "REJECT_PROVENANCE_MISMATCH"
    assert any("response_format_missing" in m for m in cmp_norf["alignment"]["provenance_mismatches"])

    # 6b. Candidate with promotion_eligible=False -> REJECT_INELIGIBLE (even against ineligible baseline!)
    b_inel = _build_rows("base-m", base_p, lambda r: r["counterfactuals"]["stock_1x"], vehicle="stock_1x", pass_uptrend=False)
    c_no_prom = _build_rows("cand-m", cand_p, lambda r: r["counterfactuals"]["long_call_168dte"], vehicle="long_call")
    cmp_noprom = scorer_v21.compare_runs(
        b_inel, c_no_prom, n_boot=50, planned_setup_ids=planned,
        baseline_provenance=base_p, candidate_provenance={**cand_p, "promotion_eligible": False},
    )
    assert cmp_noprom["candidate"]["promotion_eligible"] is False
    assert cmp_noprom["verdict"] == "REJECT_INELIGIBLE"

    # 6c. Candidate with NEGATIVE pure_vehicle_alpha (< 0) MUST NOT earn PROMOTE!
    b_neg_base = _build_rows("base-m", base_p, lambda r: 0.01, vehicle="long_call")
    c_neg_veh = _build_rows("cand-m", cand_p, lambda r: 0.025, vehicle="long_call")  # beats base (+1.5%), but below stock_1x (~4%)!
    cmp_neg_veh = scorer_v21.compare_runs(
        b_neg_base, c_neg_veh, n_boot=100, planned_setup_ids=planned,
        baseline_provenance=base_p, candidate_provenance=cand_p,
    )
    assert cmp_neg_veh["candidate"]["alpha"]["pure_vehicle_alpha_pct"] < 0.0
    assert cmp_neg_veh["verdict"] != "PROMOTE"

    # 6d. Identical returns (p_perm = 1.0) against ineligible baseline MUST NOT earn PROMOTE!
    b_same_inel = _build_rows("base-m", base_p, lambda r: r["counterfactuals"]["long_call_168dte"], vehicle="long_call")
    # Inject 1 stop_clamped on baseline only so baseline is ineligible while return stream is 100% identical
    for r in b_same_inel:
        if r["status"] == "ok":
            r["stop_clamped"] = True
            break
    c_same = _build_rows("cand-m", cand_p, lambda r: r["counterfactuals"]["long_call_168dte"], vehicle="long_call")
    cmp_same = scorer_v21.compare_runs(
        b_same_inel, c_same, n_boot=50, planned_setup_ids=planned,
        baseline_provenance=base_p, candidate_provenance=cand_p,
    )
    assert cmp_same["paired_deltas"]["p_perm_mean_ret"] == 1.0
    assert cmp_same["verdict"] != "PROMOTE"

    # 6e. Candidate with higher mean return (+1.5%/date, p < 0.05) & d_sort >= 0 & d_dd == 0,
    # yet NEGATIVE delta_composite_score (from deep downtrend bleed) MUST NOT earn PROMOTE!
    b_comp = _build_rows("base-m", base_p, lambda r: 0.15, vehicle="long_call")
    c_comp = _build_rows("cand-m", cand_p, lambda r: 0.15, vehicle="long_call")
    for r in c_comp:
        if r["status"] == "ok":
            # (0.36 + 0.36 - 0.18) / 3 = +0.18 > +0.15 on every date -> delta_mean_ret = +1.5%, p < 0.01,
            # while worst_trend_regime drops from +7.5% to -9.0% -> delta_composite_score < 0!
            r["model_ret"] = -0.18 if r["trend_regime"] == "downtrend" else 0.36
    cmp_neg_comp = scorer_v21.compare_runs(
        b_comp, c_comp, n_boot=100, planned_setup_ids=planned,
        baseline_provenance=base_p, candidate_provenance=cand_p,
    )
    assert cmp_neg_comp["paired_deltas"]["delta_mean_ret"] > 0.0
    assert cmp_neg_comp["paired_deltas"]["p_perm_mean_ret"] < 0.05
    assert cmp_neg_comp["paired_deltas"]["delta_composite_score"] < 0.0
    assert cmp_neg_comp["verdict"] != "PROMOTE"
