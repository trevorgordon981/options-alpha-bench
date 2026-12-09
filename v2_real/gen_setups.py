#!/usr/bin/env python3
"""Deterministic point-in-time setup generator & mechanical counterfactual sweep for options-alpha-bench v2.1.

Produces:
  - v2_real/data/setups_v2_real.json          (strictly point-in-time, ZERO lookahead)
  - v2_real/data/counterfactuals_v2_real.json (real OPRA + 2x ETF outcomes for all baselines)
  - v2_real/data/baseline_sweep_summary.json  (IV-regime breakdown, bid/ask drag, realized MDE)
  - v2_real/data/setups_v2_real.manifest.json (SHA-256 checksums + audit metadata)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics as st
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from v2_real.opra_loader import (  # noqa: E402
    compute_broad_tape,
    compute_etf_2x_snapshot,
    compute_option_surface_snapshot,
    compute_underlying_features,
    get_trading_dates,
    has_option_chain_on_date,
)
from v2_real.simulator import (  # noqa: E402
    DEFAULT_HORIZON_DAYS,
    compute_counterfactuals,
    decision_to_counterfactual_arm,
    mechanical_policy_decision,
)
from v2_real.stats_v2 import conservative_alpha_stats, risk_metrics  # noqa: E402
from v2_real.universe import (  # noqa: E402
    ARCHIVE_ROOT_ENV_VAR,
    DEFAULT_ARCHIVE_ROOT,
    ETF_2X_INFO,
    UNIVERSE,
    UNIVERSE_META,
    assert_not_blocklisted,
    require_archive_root,
    validate_universe,
)

DEFAULT_OUT_DIR = os.path.join(HERE, "data")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_decision_dates(
    start_date: str = "2022-07-01",
    end_date: str = "2026-10-23",
    step_trading_days: int = 21,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> List[str]:
    """Select evenly spaced, non-overlapping real trading dates from SPY stock_eod."""
    all_dates = get_trading_dates("SPY", start_date, end_date, archive_root)
    if not all_dates:
        return []
    # Pick every `step_trading_days` trading day (~1 month -> zero horizon overlap at 21 cal days)
    return all_dates[::step_trading_days]


def _ticker_dates_for_schedule(
    symbol: str,
    decision_dates: List[str],
    broad_subset_per_date: int = 18,
) -> List[str]:
    """Deterministically assign decision dates to a ticker.

    All 20 paired-2x underlyings are evaluated on EVERY decision date; the 28 broad
    OPRA names rotate evenly across dates so all 48 tickers have balanced coverage
    while keeping total setups in the ~1,500-2,000 target range.
    """
    if symbol in ETF_2X_INFO:
        return list(decision_dates)
    broad = [s for s in UNIVERSE if s not in ETF_2X_INFO]
    idx = broad.index(symbol)
    n_broad = len(broad)
    chosen: List[str] = []
    for d_idx, dt in enumerate(decision_dates):
        # Deterministic staggered rotation covering `broad_subset_per_date` of `n_broad` each date
        pos = (idx + d_idx * 7) % n_broad
        if pos < broad_subset_per_date:
            chosen.append(dt)
    return chosen


def _process_one_ticker(
    args: Tuple[str, List[str], Dict[str, Any], int, str]
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any], Dict[str, int]]:
    """Worker: compute point-in-time setups + real counterfactuals for one ticker across its dates."""
    symbol, dates_for_sym, broad_tape_by_date, horizon_days, archive_root = args
    assert_not_blocklisted(symbol)
    meta = UNIVERSE_META[symbol]

    iv_history: Dict[str, Optional[float]] = {}
    setups: List[Dict[str, Any]] = []
    cfs: Dict[str, Any] = {}
    skip_reasons: Dict[str, int] = defaultdict(int)

    for dt in dates_for_sym:
        if not has_option_chain_on_date(symbol, dt, archive_root):
            skip_reasons["no_opra_file"] += 1
            continue

        u_feat = compute_underlying_features(symbol, dt, archive_root)
        if u_feat is None:
            skip_reasons["insufficient_stock_history"] += 1
            continue

        surf = compute_option_surface_snapshot(
            symbol, dt, archive_root, iv_history=iv_history, compute_trailing_iv_rank=True
        )
        if surf is None:
            skip_reasons["no_liquid_surface"] += 1
            continue

        etf_snap = compute_etf_2x_snapshot(symbol, dt, u_feat.get("ret_20d"), archive_root)

        # Compute forward counterfactuals strictly AFTER point-in-time eligibility is finalized.
        # NEVER exclude a setup or mutate visible point-in-time features (like `has_etf_2x`)
        # based on future forward-walk simulation completion!
        cf = compute_counterfactuals(
            symbol, dt, trend_regime=u_feat["trend_regime"],
            horizon_days=horizon_days, archive_root=archive_root,
        )
        rets = cf.get("returns") or {}

        # Record any unobservable future outcome arms separately in the counterfactual record
        unobservable_outcome_reasons: Dict[str, str] = {}
        for arm_name in (
            "stock_1x",
            "long_call_168dte",
            "call_debit_spread_168dte",
            "long_put_168dte",
            "put_debit_spread_168dte",
        ):
            if rets.get(arm_name) is None:
                unobservable_outcome_reasons[arm_name] = f"future_{arm_name}_sim_unobservable"
        if etf_snap.get("has_etf_2x") and rets.get("etf_2x") is None:
            unobservable_outcome_reasons["etf_2x"] = "future_etf_2x_sim_unobservable"

        setup_id = f"{symbol}_{dt}"
        # STRICTLY POINT-IN-TIME SETUP RECORD (ZERO FUTURE FIELDS OR LOOKAHEAD MUTATION!)
        setup_rec = {
            "setup_id": setup_id,
            "ticker": symbol,
            "entry_date": dt,
            "sector": meta.sector,
            "is_etf": meta.is_etf,
            "horizon_days_default": horizon_days,
            "has_etf_2x": bool(etf_snap.get("has_etf_2x")),
            "etf_2x_symbol": etf_snap.get("etf_2x_symbol"),
            "underlying": u_feat,
            "option_surface": surf,
            "etf_2x_context": etf_snap,
            "broad_tape": broad_tape_by_date.get(dt, {}),
        }
        setups.append(setup_rec)
        cfs[setup_id] = {
            "setup_id": setup_id,
            "ticker": symbol,
            "entry_date": dt,
            "iv_rank_tercile": surf.get("iv_rank_tercile"),
            "trend_regime": u_feat.get("trend_regime"),
            "vol_regime": u_feat.get("vol_regime"),
            "has_etf_2x": bool(etf_snap.get("has_etf_2x")),
            "etf_2x_symbol": etf_snap.get("etf_2x_symbol"),
            "unobservable_outcome_reasons": unobservable_outcome_reasons,
            "all_core_arms_observable": len(unobservable_outcome_reasons) == 0,
            **cf,
        }

    return symbol, setups, cfs, dict(skip_reasons)


def build_baseline_sweep_summary(
    setups: List[Dict[str, Any]],
    counterfactuals: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute mechanical counterfactual sanity sweep: returns by IV regime, bid/ask drag, and realized MDE."""
    arm_names = [
        "stock_1x",
        "etf_2x",
        "long_call_168dte",
        "long_put_168dte",
        "call_debit_spread_168dte",
        "put_debit_spread_168dte",
        "trend_option_168dte",
        "trend_debit_spread_168dte",
    ]

    def _resolve_selected_arm_detail(arm_name: str, setup: Dict[str, Any], cf: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Resolve the actual executed counterfactual arm dict for composite trend arms."""
        arms_dict = cf.get("arms") or {}
        if arm_name in arms_dict:
            return arms_dict.get(arm_name)
        if arm_name == "trend_option_168dte":
            dec = mechanical_policy_decision("trend_option", setup)
            sel_arm = decision_to_counterfactual_arm(dec)
            return arms_dict.get(sel_arm)
        if arm_name == "trend_debit_spread_168dte":
            dec = mechanical_policy_decision("trend_debit_spread", setup)
            sel_arm = decision_to_counterfactual_arm(dec)
            return arms_dict.get(sel_arm)
        return None

    overall: Dict[str, Any] = {}
    for arm in arm_names:
        vals, dates = [], []
        spreads = []
        stop_hits = 0
        trail_hits = 0
        for s in setups:
            cf = counterfactuals[s["setup_id"]]
            r = cf["returns"].get(arm)
            if r is not None:
                vals.append(float(r))
                dates.append(s["entry_date"])
                arm_detail = _resolve_selected_arm_detail(arm, s, cf)
                if arm_detail:
                    if arm_detail.get("entry_spread_pct") is not None:
                        spreads.append(float(arm_detail["entry_spread_pct"]))
                    er = arm_detail.get("exit_reason") or ""
                    if "stop_loss" in er:
                        stop_hits += 1
                    elif er == "trailing_stop":
                        trail_hits += 1
        rm = risk_metrics(vals, dates)
        rm["median_entry_spread_pct"] = round(st.median(spreads), 2) if spreads else None
        rm["stop_loss_rate_pct"] = round(100.0 * stop_hits / len(vals), 1) if vals else None
        rm["trailing_stop_rate_pct"] = round(100.0 * trail_hits / len(vals), 1) if vals else None
        overall[arm] = rm

    # Breakdown by IV-rank tercile (low / mid / high)
    by_iv_tercile: Dict[str, Dict[str, Any]] = {}
    for tercile in ("low", "mid", "high", "unknown"):
        subset = [s for s in setups if s["option_surface"].get("iv_rank_tercile") == tercile]
        if not subset:
            continue
        t_arms: Dict[str, Any] = {}
        winner_counts: Dict[str, int] = defaultdict(int)
        for s in subset:
            cf = counterfactuals[s["setup_id"]]
            w = cf.get("oracle_best_name")
            if w:
                winner_counts[w] += 1
        for arm in ("stock_1x", "etf_2x", "long_call_168dte", "call_debit_spread_168dte", "trend_option_168dte", "trend_debit_spread_168dte"):
            vals = [float(counterfactuals[s["setup_id"]]["returns"][arm])
                    for s in subset if counterfactuals[s["setup_id"]]["returns"].get(arm) is not None]
            if vals:
                t_arms[arm] = {
                    "n": len(vals),
                    "mean_ret_pct": round(100.0 * st.mean(vals), 2),
                    "median_ret_pct": round(100.0 * st.median(vals), 2),
                    "win_rate_pct": round(100.0 * sum(1 for x in vals if x > 0) / len(vals), 1),
                }
        by_iv_tercile[tercile] = {
            "n": len(subset),
            "arms": t_arms,
            "oracle_winner_pct": {
                k: round(100.0 * v / len(subset), 1) for k, v in sorted(winner_counts.items())
            },
        }

    # Breakdown by trend regime
    by_trend: Dict[str, Dict[str, Any]] = {}
    for regime in ("uptrend", "chop", "downtrend"):
        subset = [s for s in setups if s["underlying"].get("trend_regime") == regime]
        if not subset:
            continue
        r_arms: Dict[str, Any] = {}
        for arm in ("stock_1x", "etf_2x", "long_call_168dte", "long_put_168dte",
                    "call_debit_spread_168dte", "put_debit_spread_168dte",
                    "trend_option_168dte", "trend_debit_spread_168dte"):
            vals = [float(counterfactuals[s["setup_id"]]["returns"][arm])
                    for s in subset if counterfactuals[s["setup_id"]]["returns"].get(arm) is not None]
            if vals:
                r_arms[arm] = {
                    "n": len(vals),
                    "mean_ret_pct": round(100.0 * st.mean(vals), 2),
                    "win_rate_pct": round(100.0 * sum(1 for x in vals if x > 0) / len(vals), 1),
                }
        by_trend[regime] = {"n": len(subset), "arms": r_arms}

    # Realized dual-axis MDE @ 80% power across key paired comparisons
    mde_checks: Dict[str, Any] = {}
    comparisons = [
        ("trend_debit_spread_vs_stock_1x", "trend_debit_spread_168dte", "stock_1x"),
        ("trend_option_vs_stock_1x", "trend_option_168dte", "stock_1x"),
        ("call_spread_vs_long_call_168dte", "call_debit_spread_168dte", "long_call_168dte"),
        ("etf_2x_vs_stock_1x", "etf_2x", "stock_1x"),
        ("trend_debit_spread_vs_long_call_168dte", "trend_debit_spread_168dte", "long_call_168dte"),
    ]
    for label, a_arm, b_arm in comparisons:
        paired = [
            (
                float(counterfactuals[s["setup_id"]]["returns"][a_arm])
                - float(counterfactuals[s["setup_id"]]["returns"][b_arm]),
                s["ticker"],
                s["entry_date"],
            )
            for s in setups
            if counterfactuals[s["setup_id"]]["returns"].get(a_arm) is not None
            and counterfactuals[s["setup_id"]]["returns"].get(b_arm) is not None
        ]
        if paired:
            mde_checks[label] = conservative_alpha_stats(
                [p[0] for p in paired],
                [p[1] for p in paired],
                [p[2] for p in paired],
                block_len=2,
                b=4000,
            )

    # Canonical shared regime-adaptive mechanical baseline (EXACT same function as bench_v2.py,
    # strictly point-in-time, with stops/spreads derived from the selected arm's actual outcome).
    adapt_diffs_stock, adapt_diffs_spread, adapt_tickers, adapt_dates, adapt_rets = [], [], [], [], []
    adapt_spreads: List[float] = []
    adapt_stop_hits = 0
    adapt_trail_hits = 0
    adapt_traded = 0
    for s in setups:
        cf_entry = counterfactuals[s["setup_id"]]
        cf = cf_entry["returns"]
        arms_dict = cf_entry.get("arms") or {}
        dec = mechanical_policy_decision("regime_adaptive", s)
        sel_arm = decision_to_counterfactual_arm(dec)
        r = 0.0 if sel_arm == "pass" else cf.get(sel_arm)
        if r is None:
            continue
        adapt_rets.append(float(r))
        if sel_arm != "pass":
            adapt_traded += 1
            arm_detail = arms_dict.get(sel_arm)
            if arm_detail:
                if arm_detail.get("entry_spread_pct") is not None:
                    adapt_spreads.append(float(arm_detail["entry_spread_pct"]))
                er = arm_detail.get("exit_reason") or ""
                if "stop_loss" in er:
                    adapt_stop_hits += 1
                elif er == "trailing_stop":
                    adapt_trail_hits += 1
        if cf.get("stock_1x") is not None:
            adapt_diffs_stock.append(float(r) - float(cf["stock_1x"]))
        if cf.get("trend_debit_spread_168dte") is not None:
            adapt_diffs_spread.append(float(r) - float(cf["trend_debit_spread_168dte"]))
        adapt_tickers.append(s["ticker"])
        adapt_dates.append(s["entry_date"])

    if len(adapt_diffs_stock) == len(adapt_tickers) and adapt_diffs_stock:
        mde_checks["regime_adaptive_vs_stock_1x"] = conservative_alpha_stats(
            adapt_diffs_stock, adapt_tickers, adapt_dates, block_len=2, b=4000
        )
    if len(adapt_diffs_spread) == len(adapt_tickers) and adapt_diffs_spread:
        mde_checks["regime_adaptive_vs_trend_debit_spread"] = conservative_alpha_stats(
            adapt_diffs_spread, adapt_tickers, adapt_dates, block_len=2, b=4000
        )

    adapt_rm = risk_metrics(adapt_rets, adapt_dates)
    adapt_rm["n_traded"] = adapt_traded
    adapt_rm["median_entry_spread_pct"] = round(st.median(adapt_spreads), 2) if adapt_spreads else None
    adapt_rm["stop_loss_rate_pct"] = round(100.0 * adapt_stop_hits / adapt_traded, 1) if adapt_traded else None
    adapt_rm["trailing_stop_rate_pct"] = round(100.0 * adapt_trail_hits / adapt_traded, 1) if adapt_traded else None

    return {
        "n_setups": len(setups),
        "n_tickers": len({s["ticker"] for s in setups}),
        "n_dates": len({s["entry_date"] for s in setups}),
        "n_with_etf_2x": sum(1 for s in setups if s["has_etf_2x"]),
        "date_range": [
            min(s["entry_date"] for s in setups) if setups else None,
            max(s["entry_date"] for s in setups) if setups else None,
        ],
        "overall_arms": overall,
        "regime_adaptive_mechanical": adapt_rm,
        "by_iv_rank_tercile": by_iv_tercile,
        "by_trend_regime": by_trend,
        "mde_and_alpha_checks": mde_checks,
    }


def generate_dataset(
    start_date: str = "2022-07-01",
    end_date: str = "2026-10-23",
    step_trading_days: int = 21,
    broad_subset_per_date: int = 18,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    workers: int = 8,
    out_dir: str = DEFAULT_OUT_DIR,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[str, Any]:
    validate_universe()
    archive_root = require_archive_root(archive_root)
    t0 = time.time()

    decision_dates = select_decision_dates(start_date, end_date, step_trading_days, archive_root)
    if not decision_dates:
        raise RuntimeError(
            f"No trading dates found in {archive_root!r} for range {start_date}..{end_date}. "
            f"Check your OPRA archive stock_eod/SPY data or pass --archive-root."
        )
    print(f"[gen_setups] {len(decision_dates)} decision dates: {decision_dates[0]} .. {decision_dates[-1]}", flush=True)

    # Precompute broad tape (SPY/QQQ) once per decision date
    broad_tape_by_date = {
        dt: compute_broad_tape(dt, archive_root) for dt in decision_dates
    }

    work_items = [
        (
            sym,
            _ticker_dates_for_schedule(sym, decision_dates, broad_subset_per_date),
            broad_tape_by_date,
            horizon_days,
            archive_root,
        )
        for sym in UNIVERSE
    ]

    all_setups: List[Dict[str, Any]] = []
    all_cfs: Dict[str, Any] = {}
    all_skips: Dict[str, int] = defaultdict(int)

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_one_ticker, item) for item in work_items]
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                sym, setups, cfs, skips = fut.result()
                done_cnt += 1
                all_setups.extend(setups)
                all_cfs.update(cfs)
                for k, v in skips.items():
                    all_skips[k] += v
                print(f"  [{done_cnt:2d}/{len(work_items)} {sym:5s}] +{len(setups):2d} setups ({time.time()-t0:.1f}s, skips={dict(skips)})", flush=True)
    else:
        for item in work_items:
            sym, setups, cfs, skips = _process_one_ticker(item)
            all_setups.extend(setups)
            all_cfs.update(cfs)
            for k, v in skips.items():
                all_skips[k] += v
            print(f"  [{sym:5s}] +{len(setups):2d} setups (skips={dict(skips)})", flush=True)

    # Canonical deterministic order: (entry_date, ticker)
    all_setups.sort(key=lambda s: (s["entry_date"], s["ticker"]))
    ordered_cfs = {s["setup_id"]: all_cfs[s["setup_id"]] for s in all_setups}

    os.makedirs(out_dir, exist_ok=True)
    setups_path = os.path.join(out_dir, "setups_v2_real.json")
    cfs_path = os.path.join(out_dir, "counterfactuals_v2_real.json")
    sweep_path = os.path.join(out_dir, "baseline_sweep_summary.json")
    manifest_path = os.path.join(out_dir, "setups_v2_real.manifest.json")

    with open(setups_path, "w") as f:
        json.dump(all_setups, f, indent=2)
    with open(cfs_path, "w") as f:
        json.dump(ordered_cfs, f, indent=2)

    sweep = build_baseline_sweep_summary(all_setups, ordered_cfs)
    with open(sweep_path, "w") as f:
        json.dump(sweep, f, indent=2)

    manifest = {
        "schema_version": "options_alpha_bench_v2_real_1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "archive_root": archive_root,
        "parameters": {
            "start_date": start_date,
            "end_date": end_date,
            "step_trading_days": step_trading_days,
            "broad_subset_per_date": broad_subset_per_date,
            "horizon_days": horizon_days,
        },
        "counts": {
            "n_setups": len(all_setups),
            "n_tickers": len({s["ticker"] for s in all_setups}),
            "n_dates": len({s["entry_date"] for s in all_setups}),
            "n_with_etf_2x": sum(1 for s in all_setups if s["has_etf_2x"]),
            "date_range": sweep["date_range"],
            "skip_reasons": dict(all_skips),
        },
        "files": {
            "setups_v2_real.json": {
                "sha256": _sha256_file(setups_path),
                "bytes": os.path.getsize(setups_path),
            },
            "counterfactuals_v2_real.json": {
                "sha256": _sha256_file(cfs_path),
                "bytes": os.path.getsize(cfs_path),
            },
            "baseline_sweep_summary.json": {
                "sha256": _sha256_file(sweep_path),
                "bytes": os.path.getsize(sweep_path),
            },
        },
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[gen_setups] DONE in {manifest['elapsed_sec']}s: "
        f"{len(all_setups)} setups, {manifest['counts']['n_tickers']} tickers, "
        f"{manifest['counts']['n_dates']} dates, {manifest['counts']['n_with_etf_2x']} with 2x ETF.",
        flush=True,
    )
    return {"manifest": manifest, "sweep": sweep}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate options-alpha-bench v2.1 real-market setup dataset from a ThetaData-format OPRA archive."
    )
    p.add_argument("--start", default="2022-07-01")
    p.add_argument("--end", default="2026-10-23")
    p.add_argument("--step-days", type=int, default=21)
    p.add_argument("--broad-per-date", type=int, default=18)
    p.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--archive-root",
        default=None,
        help=f"Path to ThetaData-format OPRA archive (defaults to ${ARCHIVE_ROOT_ENV_VAR} or {DEFAULT_ARCHIVE_ROOT})",
    )
    args = p.parse_args()

    generate_dataset(
        start_date=args.start,
        end_date=args.end,
        step_trading_days=args.step_days,
        broad_subset_per_date=args.broad_per_date,
        horizon_days=args.horizon_days,
        workers=args.workers,
        out_dir=args.out_dir,
        archive_root=args.archive_root,
    )


if __name__ == "__main__":
    main()
