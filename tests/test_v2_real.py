"""Comprehensive pytest suite for options-alpha-bench v2.1 (real OPRA + 2x ETF benchmark)."""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path

import pytest

V2_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if V2_PARENT not in sys.path:
    sys.path.insert(0, V2_PARENT)

SYNTH_ARCHIVE_ROOT = os.path.join(V2_PARENT, "fixtures", "v21_synthetic", "opra_archive")

from v2_real.bench_v2 import (
    build_user_prompt,
    evaluate_decision_record,
    mechanical_policy_decision,
    parse_decision_json,
)
from v2_real.opra_loader import (
    compute_etf_2x_snapshot,
    compute_option_surface_snapshot,
    compute_underlying_features,
    get_forward_stock_bars,
    get_split_adjusted_history,
    is_unrecorded_split_jump,
    load_option_chain_eod,
    load_stock_series,
)
from v2_real.simulator import (
    MAX_LONG_OPTION_STOP_PCT,
    OPTION_COMMISSION_PER_SHARE,
    SPREAD_COMMISSION_PER_SHARE,
    compute_counterfactuals,
    simulate_decision,
)
from v2_real.stats_v2 import (
    conservative_alpha_stats,
    moving_date_block_ci,
    risk_metrics,
    vehicle_selection_breakdown,
    wild_cluster_ci,
)
from v2_real.universe import (
    DEFAULT_ARCHIVE_ROOT,
    ETF_2X_MAP,
    UNIVERSE,
    assert_not_blocklisted,
    get_etf_2x,
    is_blocklisted,
    validate_universe,
)


# ---------------------------------------------------------------------------
# 1. Blocklist & Universe Tests
# ---------------------------------------------------------------------------

def test_blocklist_enforcement(monkeypatch):
    # Configurable symbol exclusions via env vars must be strictly enforced across loader & simulator
    monkeypatch.setenv("OPTIONS_ALPHA_BLOCKLIST", "EXCL_A,EXCL_B")
    monkeypatch.setenv("OPTIONS_ALPHA_BLOCKLIST_PREFIXES", "BLK")
    forbidden = ["EXCL_A", "EXCL_B", "BLK1", "BLK_FUND"]
    for sym in forbidden:
        assert is_blocklisted(sym), f"{sym} must be blocklisted"
        with pytest.raises(ValueError):
            assert_not_blocklisted(sym)
        with pytest.raises(ValueError):
            load_stock_series(sym, archive_root=SYNTH_ARCHIVE_ROOT)
        with pytest.raises(ValueError):
            simulate_decision(sym, "2024-08-01", "stock_1x", archive_root=SYNTH_ARCHIVE_ROOT)

    assert not is_blocklisted("NVDA")
    assert not is_blocklisted("SPY")
    assert not is_blocklisted("NVDL")

    # Ensure universe itself is clean and meets size target (30-50 tickers)
    validate_universe()
    assert 30 <= len(UNIVERSE) <= 50
    for sym in UNIVERSE:
        assert not is_blocklisted(sym)
    for u, e in ETF_2X_MAP.items():
        assert not is_blocklisted(u)
        assert not is_blocklisted(e)


# ---------------------------------------------------------------------------
# 2. Point-in-Time No-Lookahead & Split Adjustment Tests (Synthetic OPRA Archive)
# ---------------------------------------------------------------------------

def test_point_in_time_no_lookahead_across_split():
    # SYN_A splits 10:1 on 2024-06-10 in fixtures/v21_synthetic/opra_archive.
    # On 2024-06-07 (Friday pre-split), history MUST be unadjusted (~10x) and strictly <= 2024-06-07.
    hist_pre = get_split_adjusted_history("SYN_A", "2024-06-07", lookback_bars=30, archive_root=SYNTH_ARCHIVE_ROOT)
    assert hist_pre[-1].date == "2024-06-07"
    assert all(b.date <= "2024-06-07" for b in hist_pre)
    assert hist_pre[-1].close > 1000.0  # Pre-split price preserved!

    # On 2024-06-11 (Tuesday post-split), pre-2024-06-10 bars MUST be divided by 10 so
    # 5d return is continuous (no artificial -90% drop).
    feat_post = compute_underlying_features("SYN_A", "2024-06-11", archive_root=SYNTH_ARCHIVE_ROOT)
    assert feat_post is not None
    assert feat_post["as_of_date"] == "2024-06-11"
    assert 80.0 < feat_post["close"] < 260.0
    assert -0.25 < feat_post["ret_5d"] < 0.25
    assert -0.35 < feat_post["price_vs_sma20_pct"] / 100.0 < 0.35


def test_real_split_forward_walks_stock_and_2x_etf():
    # SYN_A 10:1 split on 2024-06-10: enter 2024-06-03, hold 21 cal days -> continuous economic return!
    res_a = simulate_decision(
        "SYN_A", "2024-06-03", "stock_1x", direction="bullish",
        horizon_days=21, stop_pct=0.15, archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res_a.status == "ok"
    assert res_a.crossed_split is True
    assert -0.25 < res_a.ret < 0.40  # Continuous return, NOT -90%!

    # SYN_A2X 6:1 split on 2024-03-13: enter 2024-03-04, hold 21 cal days -> continuous economic return!
    res_a2x = simulate_decision(
        "SYN_A", "2024-03-04", "etf_2x", direction="bullish",
        horizon_days=21, stop_pct=0.25, archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res_a2x.status == "ok"
    assert res_a2x.executed_symbol == "SYN_A2X"
    assert res_a2x.crossed_split is True
    assert -0.35 < res_a2x.ret < 0.60  # NOT -83%!

    # SYN_B2X 20:1 split on 2025-07-15: enter 2025-07-07, hold 21 cal days -> continuous economic return!
    res_b2x = simulate_decision(
        "SYN_B", "2025-07-07", "etf_2x", direction="bullish",
        horizon_days=21, stop_pct=0.25, archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res_b2x.status == "ok"
    assert res_b2x.executed_symbol == "SYN_B2X"
    assert res_b2x.crossed_split is True
    assert res_b2x.ret > -0.40  # NOT -95%!


def test_option_walk_across_10_to_1_split():
    # SYN_A 10:1 split on 2024-06-10: call entered 2024-06-03 tracks adjusted strike / 10 with mult = 10!
    res = simulate_decision(
        "SYN_A", "2024-06-03", "long_call", direction="bullish",
        target_dte=168, long_delta=0.55, horizon_days=21, stop_pct=0.30,
        archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res.status == "ok"
    assert res.crossed_split is True
    assert res.long_strike >= 1000.0  # Pre-split strike
    assert -0.45 < res.ret < 1.0      # Continuous option return, NOT -90% phantom stop!


def test_unrecorded_split_detector():
    assert is_unrecorded_split_jump(1000.0, 100.0, known_ratio=1.0) is True
    assert is_unrecorded_split_jump(1000.0, 100.0, known_ratio=10.0) is False
    assert is_unrecorded_split_jump(100.0, 104.0, known_ratio=1.0) is False


# ---------------------------------------------------------------------------
# 3. 2x ETF Availability Gating & Ticker-Reuse Guard Tests
# ---------------------------------------------------------------------------

def test_etf_2x_availability_gating():
    # NVDL had reused 2016-2017 prior-ticker rows; 2x ETF launched 2022-12-13.
    assert get_etf_2x("NVDA", "2022-10-03") is None
    assert get_etf_2x("NVDA", "2022-12-20") is None  # < 35 cal days history
    assert get_etf_2x("NVDA", "2023-02-01") == "NVDL"

    # SYN_C -> SYN_C2X launched 2024-06-05
    assert get_etf_2x("SYN_C", "2024-05-01") is None
    assert get_etf_2x("SYN_C", "2024-08-01") == "SYN_C2X"

    # Attempting etf_2x before launch -> rule_violation
    res_early = simulate_decision("SYN_C", "2024-05-01", "etf_2x", direction="bullish", archive_root=SYNTH_ARCHIVE_ROOT)
    assert res_early.status == "rule_violation"
    assert "unavailable" in (res_early.detail or "")

    # Attempting bearish etf_2x -> rule_violation (long-only)
    res_bear = simulate_decision("SYN_IDX", "2024-08-01", "etf_2x", direction="bearish", archive_root=SYNTH_ARCHIVE_ROOT)
    assert res_bear.status == "rule_violation"
    assert "long_only" in (res_bear.detail or "")

    # Verify SYN_A2X stock series filters out pre-launch ticker reuse rows before 2023-06-01
    a2x_dates, _ = load_stock_series("SYN_A2X", archive_root=SYNTH_ARCHIVE_ROOT)
    assert a2x_dates[0] >= "2023-06-01"


# ---------------------------------------------------------------------------
# 4. Controlled Fixture Tests: Exact Bid/Ask, Commissions, Debit Spread, -30% Clamp, 3-DTE, Trail
# ---------------------------------------------------------------------------

def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _make_mini_archive(tmp_path: Path) -> str:
    """Create a minimal controlled ThetaData-format archive for exact math verification."""
    stock_hdr = [
        "created", "last_trade", "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
    ]
    # 6 trading days for TESTX: decision date 2025-01-03 (T+0), T+1 option entry 2025-01-06 .. 2025-01-10
    srows = [
        ["2025-01-03T17:15:00", "2025-01-03T17:15:00", 99.5, 100.5, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 100.0, 102.0, 99.5, 101.0, 1000000, 1000, 100, 1, 100.9, 0, 100, 1, 101.1, 0],
        ["2025-01-08T17:15:00", "2025-01-08T17:15:00", 101.0, 103.0, 100.0, 102.0, 1000000, 1000, 100, 1, 101.9, 0, 100, 1, 102.1, 0],
        ["2025-01-09T17:15:00", "2025-01-09T17:15:00", 102.0, 102.5, 98.0, 99.0, 1000000, 1000, 100, 1, 98.9, 0, 100, 1, 99.1, 0],
        ["2025-01-10T17:15:00", "2025-01-10T17:15:00", 99.0, 100.0, 97.0, 98.0, 1000000, 1000, 100, 1, 97.9, 0, 100, 1, 98.1, 0],
    ]
    _write_gz_csv(tmp_path / "stock_eod" / "TESTX" / "2025.csv.gz", stock_hdr, srows)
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

    # Day 0 (2025-01-06):
    #   exp 2025-06-20 (165 DTE):
    #     CALL 100: bid=10.00, ask=10.20, delta=0.60, iv=0.35
    #     CALL 115: bid=4.00,  ask=4.20,  delta=0.30, iv=0.33
    #     PUT  100: bid=8.00,  ask=8.20,  delta=-0.45, iv=0.36  (will drop -35% on Day 2 to test -30% clamp!)
    #   exp 2025-01-17 (11 DTE -> hits 3-DTE on 2025-01-14; wait let's use 2025-01-13 -> 7 DTE on 2025-01-06, 3 DTE on 2025-01-10!)
    #     CALL 100: bid=2.00,  ask=2.10,  delta=0.55, iv=0.35
    day_quotes = {
        "20250106": [
            ["TESTX", "2025-06-20", 100.0, "CALL", "2025-01-06T16:00:00", 10.1, 10.2, 10.0, 10.1, 200, 50, 10, 1, 10.00, 50, 10, 1, 10.20, 50, 0.60, -0.02, 20.0, 10.0, 0.35, 100.0],
            ["TESTX", "2025-06-20", 115.0, "CALL", "2025-01-06T16:00:00", 4.1, 4.2, 4.0, 4.1, 200, 50, 10, 1, 4.00, 50, 10, 1, 4.20, 50, 0.30, -0.01, 15.0, 5.0, 0.33, 100.0],
            ["TESTX", "2025-06-20", 100.0, "PUT",  "2025-01-06T16:00:00", 8.1, 8.2, 8.0, 8.1, 200, 50, 10, 1, 8.00, 50, 10, 1, 8.20, 50, -0.55, -0.02, 20.0, -10.0, 0.36, 100.0],
            ["TESTX", "2025-01-13", 100.0, "CALL", "2025-01-06T16:00:00", 2.05, 2.1, 2.0, 2.05, 200, 50, 10, 1, 2.00, 50, 10, 1, 2.10, 50, 0.55, -0.10, 5.0, 1.0, 0.35, 100.0],
        ],
        # Day 1 (2025-01-07): CALL 100 spikes to bid=16.50 (+61.7% -> activates winner trail!); PUT 100 drops to 6.50 (-20.8%)
        "20250107": [
            ["TESTX", "2025-06-20", 100.0, "CALL", "2025-01-07T16:00:00", 16.5, 16.6, 16.4, 16.5, 200, 50, 10, 1, 16.50, 50, 10, 1, 16.70, 50, 0.72, -0.02, 18.0, 10.0, 0.35, 101.0],
            ["TESTX", "2025-06-20", 115.0, "CALL", "2025-01-07T16:00:00", 7.1, 7.2, 7.0, 7.1, 200, 50, 10, 1, 7.00, 50, 10, 1, 7.20, 50, 0.42, -0.01, 15.0, 5.0, 0.33, 101.0],
            ["TESTX", "2025-06-20", 100.0, "PUT",  "2025-01-07T16:00:00", 6.5, 6.6, 6.4, 6.5, 200, 50, 10, 1, 6.50, 50, 10, 1, 6.70, 50, -0.45, -0.02, 20.0, -10.0, 0.36, 101.0],
            ["TESTX", "2025-01-13", 100.0, "CALL", "2025-01-07T16:00:00", 2.2, 2.3, 2.1, 2.2, 200, 50, 10, 1, 2.20, 50, 10, 1, 2.30, 50, 0.58, -0.10, 5.0, 1.0, 0.35, 101.0],
        ],
        # Day 2 (2025-01-08): CALL 100 pulls back to bid=14.00 (+37.1% <= 61.7% * 0.70 = 43.2% -> triggers trailing_stop!);
        #                     PUT 100 drops to bid=5.00 (-39% -> triggers airtight -30% stop even if model asked for 0.60!)
        "20250108": [
            ["TESTX", "2025-06-20", 100.0, "CALL", "2025-01-08T16:00:00", 14.0, 14.1, 13.9, 14.0, 200, 50, 10, 1, 14.00, 50, 10, 1, 14.20, 50, 0.68, -0.02, 18.0, 10.0, 0.35, 102.0],
            ["TESTX", "2025-06-20", 115.0, "CALL", "2025-01-08T16:00:00", 6.0, 6.1, 5.9, 6.0, 200, 50, 10, 1, 5.90, 50, 10, 1, 6.10, 50, 0.38, -0.01, 15.0, 5.0, 0.33, 102.0],
            ["TESTX", "2025-06-20", 100.0, "PUT",  "2025-01-08T16:00:00", 5.0, 5.1, 4.9, 5.0, 200, 50, 10, 1, 5.00, 50, 10, 1, 5.20, 50, -0.35, -0.02, 20.0, -10.0, 0.36, 102.0],
            ["TESTX", "2025-01-13", 100.0, "CALL", "2025-01-08T16:00:00", 2.3, 2.4, 2.2, 2.3, 200, 50, 10, 1, 2.30, 50, 10, 1, 2.40, 50, 0.60, -0.10, 5.0, 1.0, 0.35, 102.0],
        ],
        # Day 3 & 4 (2025-01-09, 2025-01-10): 2025-01-13 hits 3 DTE on 2025-01-10!
        "20250109": [
            ["TESTX", "2025-06-20", 100.0, "CALL", "2025-01-09T16:00:00", 12.0, 12.1, 11.9, 12.0, 200, 50, 10, 1, 12.00, 50, 10, 1, 12.20, 50, 0.60, -0.02, 18.0, 10.0, 0.35, 99.0],
            ["TESTX", "2025-06-20", 115.0, "CALL", "2025-01-09T16:00:00", 4.5, 4.6, 4.4, 4.5, 200, 50, 10, 1, 4.40, 50, 10, 1, 4.60, 50, 0.30, -0.01, 15.0, 5.0, 0.33, 99.0],
            ["TESTX", "2025-06-20", 100.0, "PUT",  "2025-01-09T16:00:00", 8.5, 8.6, 8.4, 8.5, 200, 50, 10, 1, 8.50, 50, 10, 1, 8.70, 50, -0.55, -0.02, 20.0, -10.0, 0.36, 99.0],
            ["TESTX", "2025-01-13", 100.0, "CALL", "2025-01-09T16:00:00", 2.1, 2.2, 2.0, 2.1, 200, 50, 10, 1, 2.10, 50, 10, 1, 2.20, 50, 0.55, -0.10, 5.0, 1.0, 0.35, 99.0],
        ],
        "20250110": [
            ["TESTX", "2025-06-20", 100.0, "CALL", "2025-01-10T16:00:00", 11.5, 11.6, 11.4, 11.5, 200, 50, 10, 1, 11.50, 50, 10, 1, 11.70, 50, 0.58, -0.02, 18.0, 10.0, 0.35, 98.0],
            ["TESTX", "2025-06-20", 115.0, "CALL", "2025-01-10T16:00:00", 4.1, 4.2, 4.0, 4.1, 200, 50, 10, 1, 4.00, 50, 10, 1, 4.20, 50, 0.28, -0.01, 15.0, 5.0, 0.33, 98.0],
            ["TESTX", "2025-06-20", 100.0, "PUT",  "2025-01-10T16:00:00", 9.0, 9.1, 8.9, 9.0, 200, 50, 10, 1, 9.00, 50, 10, 1, 9.20, 50, -0.58, -0.02, 20.0, -10.0, 0.36, 98.0],
            ["TESTX", "2025-01-13", 100.0, "CALL", "2025-01-10T16:00:00", 2.0, 2.1, 1.9, 2.0, 200, 50, 10, 1, 2.00, 50, 10, 1, 2.10, 50, 0.52, -0.10, 5.0, 1.0, 0.35, 98.0],
        ],
    }
    for ymd, qrows in day_quotes.items():
        _write_gz_csv(tmp_path / "option_greeks_eod" / "TESTX" / "2025" / f"{ymd}.csv.gz", opt_hdr, qrows)
        oirows = [[r[0], r[1], r[2], r[3], r[4], 500] for r in qrows]
        _write_gz_csv(tmp_path / "option_oi" / "TESTX" / "2025" / f"{ymd}.csv.gz", oi_hdr, oirows)

    return str(tmp_path)


def test_exact_opra_fill_commission_trail_clamp_3dte_and_spread_math(tmp_path):
    root = _make_mini_archive(tmp_path)

    # 1. Long call: decision on 2025-01-03 (T+0) -> T+1 entry on 2025-01-06 at ask (10.20) + $0.0065 = 10.2065;
    #    Day 1 (2025-01-07) bid=16.50 (+61.6%) activates trail;
    #    Day 2 (2025-01-08) bid=14.00 -> liq=13.9935 (+37.1% <= 0.70 * 61.6%) -> trailing_stop!
    res_call = simulate_decision(
        "TESTX", "2025-01-03", "long_call", target_dte=168, long_delta=0.60,
        horizon_days=10, stop_pct=0.30, enable_trail=True, archive_root=root,
    )
    assert res_call.status == "ok"
    assert res_call.execution_entry_date == "2025-01-06"
    assert res_call.exit_reason == "trailing_stop"
    assert res_call.exit_date == "2025-01-08"
    assert math.isclose(res_call.entry_cost, 10.20 + OPTION_COMMISSION_PER_SHARE, abs_tol=1e-4)
    assert math.isclose(res_call.exit_value, 14.00 - OPTION_COMMISSION_PER_SHARE, abs_tol=1e-4)
    expected_ret = ((14.00 - OPTION_COMMISSION_PER_SHARE) / (10.20 + OPTION_COMMISSION_PER_SHARE)) - 1.0
    assert math.isclose(res_call.ret, expected_ret, abs_tol=1e-5)

    # 2. Long put with model asking for 0.60 stop -> CLAMPED to 0.30 airtight stop!
    res_put = simulate_decision(
        "TESTX", "2025-01-03", "long_put", target_dte=168, long_delta=0.55,
        horizon_days=10, stop_pct=0.60, archive_root=root,
    )
    assert res_put.status == "ok"
    assert res_put.execution_entry_date == "2025-01-06"
    assert res_put.stop_clamped is True
    assert res_put.effective_stop_pct == MAX_LONG_OPTION_STOP_PCT
    assert res_put.exit_reason == "stop_loss"
    assert res_put.exit_date == "2025-01-08"

    # 3. Call debit spread: decision 2025-01-03 -> T+1 entry 2025-01-06 = (long_ask 10.20 - short_bid 4.00) + $0.0130 = 6.2130
    #    Day 1 (2025-01-07) liq = (16.50 - 7.20) - 0.0130 = 9.2870 (+49.48%, just under +50% trail activation)
    #    Horizon (2025-01-10 = 2025-01-03 + 7d) liq = (11.50 - 4.20) - 0.0130 = 7.2870
    res_spd = simulate_decision(
        "TESTX", "2025-01-03", "call_debit_spread", target_dte=168,
        long_delta=0.60, short_delta=0.30, horizon_days=7, stop_pct=0.30, archive_root=root,
    )
    assert res_spd.status == "ok"
    assert res_spd.execution_entry_date == "2025-01-06"
    assert res_spd.exit_reason == "horizon"
    assert math.isclose(res_spd.entry_cost, (10.20 - 4.00) + SPREAD_COMMISSION_PER_SHARE, abs_tol=1e-4)
    assert math.isclose(res_spd.exit_value, (11.50 - 4.20) - SPREAD_COMMISSION_PER_SHARE, abs_tol=1e-4)

    # 4. 3-DTE time stop on 2025-01-13 expiry (reaches 3 DTE on 2025-01-10)
    #    Low-level time-stop check explicitly bypasses entry DTE doctrine floor
    res_3dte = simulate_decision(
        "TESTX", "2025-01-03", "long_call", target_dte=7, long_delta=0.55,
        horizon_days=10, stop_pct=0.30, archive_root=root, enforce_dte_doctrine=False,
    )
    assert res_3dte.status == "ok"
    assert res_3dte.execution_entry_date == "2025-01-06"
    assert res_3dte.exit_reason == "time_stop_3dte"
    assert res_3dte.exit_date == "2025-01-10"

    # 4b. Default doctrine enforcement rejects 7-DTE call for 21-day horizon BEFORE simulation
    res_short_dte = simulate_decision(
        "TESTX", "2025-01-03", "long_call", target_dte=7, long_delta=0.55,
        horizon_days=21, stop_pct=0.30, archive_root=root,
    )
    assert res_short_dte.status == "rule_violation"
    assert "dte_below_14d_floor" in (res_short_dte.detail or "")

    # 5. Forbidden net-credit / short-premium structures rejected as rule_violation
    for bad in ("call_credit_spread", "put_credit_spread", "iron_condor", "cash_secured_put"):
        r_bad = simulate_decision("TESTX", "2025-01-03", bad, archive_root=root)
        assert r_bad.status == "rule_violation"


# ---------------------------------------------------------------------------
# 5. Offline Archive End-to-End Counterfactuals & Prompt Hygiene Tests
# ---------------------------------------------------------------------------

def test_synthetic_counterfactuals_and_prompt():
    for sym, dt in [("SYN_IDX", "2024-08-01"), ("SYN_A", "2025-02-03")]:
        u = compute_underlying_features(sym, dt, archive_root=SYNTH_ARCHIVE_ROOT)
        s = compute_option_surface_snapshot(sym, dt, archive_root=SYNTH_ARCHIVE_ROOT, compute_trailing_iv_rank=False)
        e2 = compute_etf_2x_snapshot(sym, dt, u["ret_20d"], archive_root=SYNTH_ARCHIVE_ROOT)
        assert u is not None and s is not None
        assert e2["has_etf_2x"] is True

        cf = compute_counterfactuals(sym, dt, trend_regime=u["trend_regime"], horizon_days=21, archive_root=SYNTH_ARCHIVE_ROOT)
        rets = cf["returns"]
        for arm in ("stock_1x", "etf_2x", "long_call_168dte", "long_put_168dte",
                    "call_debit_spread_168dte", "put_debit_spread_168dte"):
            assert rets[arm] is not None, f"{sym} {dt} missing {arm}"
            assert -1.0 <= rets[arm] <= 10.0

        setup = {
            "setup_id": f"{sym}_{dt}", "ticker": sym, "entry_date": dt,
            "sector": "index", "is_etf": sym == "SYN_IDX", "horizon_days_default": 21,
            "has_etf_2x": e2["has_etf_2x"], "etf_2x_symbol": e2["etf_2x_symbol"],
            "underlying": u, "option_surface": s, "etf_2x_context": e2, "broad_tape": {},
        }
        prompt = build_user_prompt(setup)
        assert dt in prompt
        assert "oracle" not in prompt.lower()
        assert "counterfactual" not in prompt.lower()

        dec = mechanical_policy_decision("regime_adaptive", setup)
        row = evaluate_decision_record(setup, dec, rets, archive_root=SYNTH_ARCHIVE_ROOT)
        assert row["status"] in ("ok", "pass")
        assert row["model_ret"] is not None


# ---------------------------------------------------------------------------
# 6. Bootstrap CI, MDE, Sortino & Vehicle-Selection Breakdown Math Tests
# ---------------------------------------------------------------------------

def test_bootstrap_ci_mde_and_vehicle_breakdown():
    # Synthetic positive edge (+0.05) across 30 tickers x 20 dates = 600 obs -> CI strictly > 0, tight MDE
    import random
    rng = random.Random(42)
    diffs, tickers, dates = [], [], []
    rows = []
    for d in range(20):
        day = f"2024-{(d % 12) + 1:02d}-{(d % 20) + 1:02d}"
        day_shock = rng.gauss(0.0, 0.015)
        for t in range(30):
            sym = f"SYM{t:02d}"
            val = 0.05 + day_shock + rng.gauss(0.0, 0.04)
            diffs.append(val)
            tickers.append(sym)
            dates.append(day)
            rows.append({
                "setup_id": f"{sym}_{day}", "ticker": sym, "entry_date": day,
                "status": "ok", "vehicle": "call_debit_spread" if d % 2 == 0 else "etf_2x",
                "model_ret": val, "iv_rank_tercile": ["low", "mid", "high"][t % 3],
                "trend_regime": "uptrend", "vol_regime": "mid",
                "counterfactuals": {"stock_1x": 0.0, "trend_debit_spread_168dte": 0.01, "oracle_best_vehicle": val + 0.02},
            })

    t_lo, t_hi, t_se, nt = wild_cluster_ci(diffs, tickers, b=2000, seed=1)
    d_lo, d_hi, d_se, nd = moving_date_block_ci(diffs, dates, block_len=2, b=2000, seed=1)
    assert nt == 30 and nd == 20
    assert t_lo > 0 and d_lo > 0
    assert t_hi > t_lo and d_hi > d_lo

    alpha = conservative_alpha_stats(diffs, tickers, dates, b=2000, seed=1)
    assert alpha["significant_95"] is True
    assert alpha["ci95_pct"][0] > 0.0
    assert 0.5 < alpha["mde80_pct"] < 5.0

    rm = risk_metrics(diffs, dates)
    assert rm["mean_pct"] > 3.0
    assert rm["sortino_per_trade"] > 0.5

    vb = vehicle_selection_breakdown(rows)
    assert vb["n"] == 600
    assert set(vb["by_iv_rank_tercile"].keys()) == {"low", "mid", "high"}
    assert vb["vehicle_selection_alpha"]["alpha_vs_stock_1x"]["significant_95"] is True


def test_parse_decision_json_with_think_and_fences():
    raw = """<think>Analyzing IV rank and trend...</think>
```json
{"vehicle": "call_debit_spread", "direction": "bullish", "target_dte": 168, "long_delta": 0.60, "short_delta": 0.30, "horizon_days": 21, "stop_pct": 0.30, "conviction": 8, "thesis": "Strong uptrend with elevated IV."}
```"""
    dec, err = parse_decision_json(raw)
    assert err is None
    assert dec["vehicle"] == "call_debit_spread"
    assert dec["conviction"] == 8


# ---------------------------------------------------------------------------
# 7. Additional Edge-Case Doctrine & Execution Tests
# ---------------------------------------------------------------------------

def test_pass_vehicle_and_tighter_stop_honored(tmp_path):
    root = _make_mini_archive(tmp_path)

    # pass returns exact 0.0%
    r_pass = simulate_decision("TESTX", "2025-01-06", "pass", archive_root=root)
    assert r_pass.status == "pass"
    assert r_pass.ret == 0.0
    assert r_pass.exit_reason == "pass"

    # Tighter stop (0.18 < 0.30) is honored without clamping and triggers on Day 1 (2025-01-07) PUT (-20.8%)
    r_tight = simulate_decision(
        "TESTX", "2025-01-03", "long_put", target_dte=168, long_delta=0.55,
        horizon_days=10, stop_pct=0.18, archive_root=root,
    )
    assert r_tight.status == "ok"
    assert r_tight.execution_entry_date == "2025-01-06"
    assert r_tight.stop_clamped is False
    assert r_tight.effective_stop_pct == 0.18
    assert r_tight.exit_reason == "stop_loss"
    assert r_tight.exit_date == "2025-01-07"


def test_stock_1x_bearish_short_and_unrecorded_split_fail_closed(tmp_path):
    stock_hdr = [
        "created", "last_trade", "open", "high", "low", "close", "volume", "count",
        "bid_size", "bid_exchange", "bid", "bid_condition", "ask_size", "ask_exchange", "ask", "ask_condition",
    ]
    # Short entry on 2025-01-07 open=100; Day 2 high=112 hits 10% short stop!
    srows_short = [
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 100.0, 101.0, 99.0, 100.0, 1000000, 1000, 100, 1, 99.9, 0, 100, 1, 100.1, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 100.0, 102.0, 98.0, 101.0, 1000000, 1000, 100, 1, 100.9, 0, 100, 1, 101.1, 0],
        ["2025-01-08T17:15:00", "2025-01-08T17:15:00", 101.0, 112.0, 100.0, 111.0, 1000000, 1000, 100, 1, 110.9, 0, 100, 1, 111.1, 0],
    ]
    _write_gz_csv(tmp_path / "stock_eod" / "SHRTX" / "2025.csv.gz", stock_hdr, srows_short)

    # Unrecorded 10:1 split in SPLTX (not in splits_dividends.json) -> MUST fail closed!
    srows_split = [
        ["2025-01-06T17:15:00", "2025-01-06T17:15:00", 1000.0, 1010.0, 990.0, 1000.0, 1000000, 1000, 100, 1, 999.0, 0, 100, 1, 1001.0, 0],
        ["2025-01-07T17:15:00", "2025-01-07T17:15:00", 100.0, 102.0, 99.0, 101.0, 10000000, 1000, 100, 1, 100.9, 0, 100, 1, 101.1, 0],
    ]
    _write_gz_csv(tmp_path / "stock_eod" / "SPLTX" / "2025.csv.gz", stock_hdr, srows_split)
    (tmp_path / "corporate_actions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "corporate_actions" / "splits_dividends.json").write_text("{}")

    r_short = simulate_decision("SHRTX", "2025-01-06", "stock_1x", direction="bearish", horizon_days=10, stop_pct=0.10, archive_root=str(tmp_path))
    assert r_short.status == "ok"
    assert r_short.exit_reason == "stop_loss"
    assert r_short.exit_date == "2025-01-08"
    assert -0.11 < r_short.ret < -0.095

    r_unrec = simulate_decision("SPLTX", "2025-01-06", "stock_1x", direction="bullish", horizon_days=10, stop_pct=0.15, archive_root=str(tmp_path))
    assert r_unrec.status == "sim_fail"
    assert r_unrec.detail == "unrecorded_split_detected"


def test_debit_spread_across_split_and_2x_vol_drag():
    # Debit spread across SYN_A 2024-06-10 10:1 split
    res = simulate_decision(
        "SYN_A", "2024-06-03", "call_debit_spread", direction="bullish",
        target_dte=168, long_delta=0.60, short_delta=0.30, horizon_days=21, stop_pct=0.30,
        archive_root=SYNTH_ARCHIVE_ROOT,
    )
    assert res.status == "ok"
    assert res.crossed_split is True
    assert -0.40 < res.ret < 1.0

    # Verify 2x ETF vol-drag calculation on SYN_A -> SYN_A2X
    u = compute_underlying_features("SYN_A", "2025-02-03", archive_root=SYNTH_ARCHIVE_ROOT)
    e2 = compute_etf_2x_snapshot("SYN_A", "2025-02-03", u["ret_20d"], archive_root=SYNTH_ARCHIVE_ROOT)
    assert e2["has_etf_2x"] is True
    assert e2["etf_2x_symbol"] == "SYN_A2X"
    assert e2["vol_drag_diff_20d"] is not None
    assert e2["etf_2x_rvol_20d"] > u["rvol_20d"] * 1.5


# ---------------------------------------------------------------------------
# 8. Remediation Regression Tests (Audit Counterexamples)
# ---------------------------------------------------------------------------

def test_parse_decision_json_rejects_prose_duplicates_and_nan():
    # Audit counterexample: prose wrapper + duplicate keys + NaN
    dec, err = parse_decision_json('before {"vehicle":"invalid","vehicle":"pass","target_dte":NaN} after')
    assert dec is None and err is not None

    dec2, err2 = parse_decision_json('{"vehicle":"invalid","vehicle":"pass"}')
    assert dec2 is None and "duplicate_json_key" in (err2 or "")

    dec3, err3 = parse_decision_json('{"vehicle":"pass","target_dte":NaN}')
    assert dec3 is None and "non_finite" in (err3 or "")

    dec4, err4 = parse_decision_json('Here is my answer: {"vehicle":"pass"}')
    assert dec4 is None and "prose_wrapper" in (err4 or "")


def test_short_dte_option_never_reaches_simulation():
    from unittest.mock import patch
    from v2_real import simulator

    with patch.object(simulator, "_simulate_long_option", return_value="sentinel") as called:
        res = simulator.simulate_decision(
            "NVDA", "2025-06-06", "long_call", "bullish",
            target_dte=7, horizon_days=21, stop_pct=0.30,
        )
        assert res.status == "rule_violation"
        assert "dte_below_14d_floor" in (res.detail or "")
        assert called.call_count == 0

    # Ordinary 30-DTE option for 21-day horizon without catalyst_exception also rejected
    with patch.object(simulator, "_simulate_long_option", return_value="sentinel") as called:
        res2 = simulator.simulate_decision(
            "NVDA", "2025-06-06", "long_call", "bullish",
            target_dte=30, horizon_days=21, stop_pct=0.30,
        )
        assert res2.status == "rule_violation"
        assert "theta_materiality" in (res2.detail or "")
        assert called.call_count == 0


def test_gen_setups_point_in_time_no_future_leakage():
    from unittest.mock import patch
    from v2_real import gen_setups

    args = ("NVDA", ["2025-06-06"], {}, 21, "/nonexistent-fixture-only")
    common = {
        "stock_1x": 0.03,
        "long_call_168dte": 0.02,
        "call_debit_spread_168dte": 0.01,
        "long_put_168dte": -0.4,
        "put_debit_spread_168dte": -0.4,
    }
    with patch.multiple(
        gen_setups,
        has_option_chain_on_date=lambda *a: True,
        compute_underlying_features=lambda *a: {"ret_20d": 0.1, "trend_regime": "uptrend", "vol_regime": "mid"},
        compute_option_surface_snapshot=lambda *a, **k: {"iv_rank_tercile": "low"},
        compute_etf_2x_snapshot=lambda *a: {"has_etf_2x": True, "etf_2x_symbol": "NVDL"},
    ):
        # Changing future etf_2x return from +0.03 to None MUST NOT flip visible has_etf_2x!
        for ret in (0.03, None):
            with patch.object(gen_setups, "compute_counterfactuals", return_value={"returns": {**common, "etf_2x": ret}}):
                _, setups, cfs, skips = gen_setups._process_one_ticker(args)
                assert len(setups) == 1
                assert setups[0]["has_etf_2x"] is True
                assert setups[0]["etf_2x_symbol"] == "NVDL"
                assert skips == {}
                if ret is None:
                    assert "etf_2x" in cfs[setups[0]["setup_id"]]["unobservable_outcome_reasons"]

        # Missing future put_debit_spread arm MUST NOT exclude the setup!
        with patch.object(
            gen_setups,
            "compute_counterfactuals",
            return_value={"returns": {**common, "put_debit_spread_168dte": None}},
        ):
            _, setups2, cfs2, skips2 = gen_setups._process_one_ticker(args)
            assert len(setups2) == 1
            assert skips2 == {}
            assert "put_debit_spread_168dte" in cfs2[setups2[0]["setup_id"]]["unobservable_outcome_reasons"]


def test_bench_v2_resume_rejects_mismatched_synthetic_row_for_mechanical(tmp_path):
    import subprocess
    from v2_real import bench_v2

    setups_path = tmp_path / "mini_setups.json"
    setups_path.write_text(json.dumps([{
        "setup_id": "NVDA_2025-06-06",
        "ticker": "NVDA",
        "entry_date": "2025-06-06",
        "sector": "semis",
        "is_etf": False,
        "horizon_days_default": 21,
        "has_etf_2x": True,
        "etf_2x_symbol": "NVDL",
        "underlying": {"close": 100.0, "trend_regime": "uptrend", "vol_regime": "mid"},
        "option_surface": {"iv_rank_tercile": "low"},
        "etf_2x_context": {"has_etf_2x": True, "etf_2x_symbol": "NVDL"},
        "broad_tape": {},
    }]), encoding="utf-8")
    cf_path = tmp_path / "counterfactuals_v2_real.json"
    cf_path.write_text(json.dumps({
        "NVDA_2025-06-06": {"returns": {"stock_1x": 0.05, "pass": 0.0}}
    }), encoding="utf-8")

    out_prefix = tmp_path / "resume_probe"
    # Pre-seed a synthetic +45% trade row without matching mechanical:always_pass provenance
    rows_file = tmp_path / "resume_probe_rows.jsonl"
    rows_file.write_text(json.dumps({
        "setup_id": "NVDA_2025-06-06",
        "ticker": "NVDA",
        "entry_date": "2025-06-06",
        "status": "ok",
        "vehicle": "long_call",
        "direction": "bullish",
        "model_ret": 0.45,
        "counterfactuals": {"stock_1x": 0.05, "pass": 0.0},
    }) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            bench_v2.__file__,
            "--mechanical", "always_pass",
            "--setups", str(setups_path),
            "--counterfactuals", str(cf_path),
            "--out", str(out_prefix),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "REFUSING TO RESUME" in (proc.stderr + proc.stdout)
    assert not (tmp_path / "resume_probe_summary.json").exists()


def test_bench_v2_resume_binds_archive_root_temperature_max_tokens_and_limit(tmp_path):
    import subprocess
    from v2_real import bench_v2

    setups_path = tmp_path / "mini_setups.json"
    setups_path.write_text(json.dumps([{
        "setup_id": "NVDA_2025-06-06",
        "ticker": "NVDA",
        "entry_date": "2025-06-06",
        "sector": "semis",
        "is_etf": False,
        "horizon_days_default": 21,
        "has_etf_2x": True,
        "etf_2x_symbol": "NVDL",
        "underlying": {"close": 100.0, "trend_regime": "uptrend", "vol_regime": "mid"},
        "option_surface": {"iv_rank_tercile": "low"},
        "etf_2x_context": {"has_etf_2x": True, "etf_2x_symbol": "NVDL"},
        "broad_tape": {},
    }]), encoding="utf-8")
    cf_path = tmp_path / "counterfactuals_v2_real.json"
    cf_path.write_text(json.dumps({
        "NVDA_2025-06-06": {"returns": {"stock_1x": 0.05, "pass": 0.0}}
    }), encoding="utf-8")

    out_prefix = tmp_path / "resume_params"
    base_cmd = [
        sys.executable,
        bench_v2.__file__,
        "--mechanical", "always_pass",
        "--setups", str(setups_path),
        "--counterfactuals", str(cf_path),
        "--out", str(out_prefix),
        "--archive-root", str(tmp_path / "arch_a"),
        "--temperature", "0.0",
        "--max-tokens", "1024",
        "--limit", "1",
    ]
    p0 = subprocess.run(base_cmd, capture_output=True, text=True)
    assert p0.returncode == 0, p0.stderr + p0.stdout

    # Each mutated parameter must be refused on resume!
    for flag, val, expect_key in (
        ("--archive-root", str(tmp_path / "arch_b"), "archive_root"),
        ("--temperature", "0.3", "temperature"),
        ("--max-tokens", "2048", "max_tokens"),
        ("--limit", "0", "limit"),
    ):
        cmd = list(base_cmd)
        idx = cmd.index(flag)
        cmd[idx + 1] = val
        pr = subprocess.run(cmd, capture_output=True, text=True)
        assert pr.returncode != 0, f"Expected refusal when changing {flag}"
        combined = pr.stderr + pr.stdout
        assert "REFUSING TO RESUME" in combined
        assert expect_key in combined
