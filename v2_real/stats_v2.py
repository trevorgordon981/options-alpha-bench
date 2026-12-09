"""Dependence-aware bootstrap CIs, MDE @ 80% power, Sortino/Sharpe, and vehicle-selection analytics.

Implements conservative dual-axis clustering methodology:
  - Ticker wild-cluster bootstrap (Rademacher +-1 weights)
  - Chronological moving-date-block bootstrap (block_len=2 for overlapping horizons)
  - Conservative envelope across both clustering axes (widest 95% CI, largest SE)
  - MDE @ 80% power = (Z95 + Z80) * SE = 2.8016 * SE
  - Paired cluster sign-flip permutation p-value
"""
from __future__ import annotations

import math
import random
import statistics as st
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

Z95 = 1.959963985
Z80 = 0.8416212336
Z_MDE80 = Z95 + Z80  # 2.801585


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


def wild_cluster_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    b: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """Wild cluster bootstrap CI for the mean of `values`, Rademacher (+-1) weights.

    Returns (lo, hi, se, n_clusters).
    """
    n = len(values)
    if n == 0 or len(clusters) != n:
        return None, None, None, 0
    mean = sum(values) / n
    resid_sum: Dict[str, float] = defaultdict(float)
    for v, c in zip(values, clusters):
        resid_sum[str(c)] += float(v) - mean
    sums = list(resid_sum.values())
    n_clusters = len(sums)
    if n_clusters < 2:
        return None, None, None, n_clusters

    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(b):
        s = 0.0
        for rs in sums:
            s += rs if rng.random() < 0.5 else -rs
        draws.append(mean + s / n)
    draws.sort()
    se = st.pstdev(draws) if len(draws) > 1 else 0.0
    return (
        _percentile(draws, 100.0 * alpha / 2.0),
        _percentile(draws, 100.0 * (1.0 - alpha / 2.0)),
        se,
        n_clusters,
    )


def moving_date_block_ci(
    values: Sequence[float],
    dates: Sequence[str],
    block_len: int = 2,
    b: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """Moving-block bootstrap across ordered decision dates preserving cross-section & overlap.

    Returns (lo, hi, se, n_dates).
    """
    n = len(values)
    if n == 0 or len(dates) != n:
        return None, None, None, 0
    grouped: Dict[str, List[float]] = defaultdict(list)
    for v, d in zip(values, dates):
        grouped[str(d)].append(float(v))
    ordered = sorted(grouped.keys())
    n_dates = len(ordered)
    if n_dates < 2:
        return None, None, None, n_dates

    bl = max(1, min(int(block_len), n_dates))
    # Precompute date sums and counts so each draw is O(n_dates) instead of O(n)
    day_sums = [sum(grouped[d]) for d in ordered]
    day_cnts = [len(grouped[d]) for d in ordered]

    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(b):
        tot_s = 0.0
        tot_c = 0
        taken = 0
        while taken < n_dates:
            start = rng.randrange(n_dates)
            step = min(bl, n_dates - taken)
            for j in range(step):
                idx = (start + j) % n_dates
                tot_s += day_sums[idx]
                tot_c += day_cnts[idx]
            taken += step
        draws.append(tot_s / tot_c)
    draws.sort()
    se = st.pstdev(draws) if len(draws) > 1 else 0.0
    return (
        _percentile(draws, 100.0 * alpha / 2.0),
        _percentile(draws, 100.0 * (1.0 - alpha / 2.0)),
        se,
        n_dates,
    )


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


def paired_cluster_permutation_p(
    diffs: Sequence[float],
    clusters: Sequence[str],
    b: int = 10000,
    seed: int = 7,
    block_len: int = 1,
    ordered_blocks: bool = False,
) -> Optional[float]:
    """Two-sided cluster-level sign-flip permutation p-value for H0: E[diffs] == 0.

    When `ordered_blocks=True` or `block_len > 1` (e.g. chronologically ordered dates with
    overlapping windows / positive AR(1) serial correlation), partitions chronologically
    sorted cluster sums into contiguous blocks and returns the conservative envelope
    `max(p_single_cluster, p_contiguous_block)` to control Type-I error under overlap.
    """
    n = len(diffs)
    if n == 0 or len(clusters) != n:
        return None
    csums: Dict[str, float] = defaultdict(float)
    for d, c in zip(diffs, clusters):
        csums[str(c)] += float(d)
    keys = sorted(csums.keys()) if (ordered_blocks or int(block_len) > 1) else list(csums.keys())
    vals = [csums[k] for k in keys]
    n_c = len(vals)
    if n_c < 2:
        return None
    obs = abs(sum(vals))
    if obs < 1e-12:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(b):
        s = 0.0
        for v in vals:
            s += v if rng.random() < 0.5 else -v
        if abs(s) >= obs - 1e-12:
            ge += 1
    p_single = (ge + 1.0) / (b + 1.0)

    eff_bl = max(1, int(block_len))
    if ordered_blocks and n_c >= 10:
        rho1 = _estimate_lag1_autocorr(vals)
        if rho1 > 0.25:
            auto_bl = int(math.ceil(max(2.0, (n_c ** (1.0 / 3.0)) * (1.0 + 3.0 * min(0.95, rho1)))))
            eff_bl = max(eff_bl, min(auto_bl, max(2, n_c // 6)))
    eff_bl = min(eff_bl, max(1, n_c // 2))
    if eff_bl <= 1 or n_c < 4:
        return p_single

    block_sums = [sum(vals[i : i + eff_bl]) for i in range(0, n_c, eff_bl)]
    if len(block_sums) < 2:
        return p_single
    ge_b = 0
    for _ in range(b):
        s = 0.0
        for bv in block_sums:
            s += bv if rng.random() < 0.5 else -bv
        if abs(s) >= obs - 1e-12:
            ge_b += 1
    p_block = (ge_b + 1.0) / (b + 1.0)
    return max(p_single, p_block)


def icc_neff(values: Sequence[float], clusters: Sequence[str]) -> Tuple[Optional[float], float, int]:
    """One-way random-effects ICC and design-effect effective sample size."""
    n = len(values)
    groups: Dict[str, List[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[str(c)].append(float(v))
    k = len(groups)
    if n == 0:
        return None, 0.0, 0
    if k < 2 or n - k < 1:
        return None, float(n), k
    grand = sum(values) / n
    ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups.values())
    ssw = sum((x - sum(g) / len(g)) ** 2 for g in groups.values() for x in g)
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    m0 = (n - sum(len(g) ** 2 for g in groups.values()) / n) / (k - 1)
    denom = msb + (m0 - 1.0) * msw
    icc = 0.0 if denom <= 0 else max(0.0, min(1.0, (msb - msw) / denom))
    mbar = n / k
    deff = 1.0 + (mbar - 1.0) * icc
    return icc, (n / deff if deff > 0 else float(n)), k


def conservative_alpha_stats(
    diffs: Sequence[float],
    tickers: Sequence[str],
    dates: Sequence[str],
    block_len: int = 2,
    b: int = 5000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute mean alpha, dual-axis conservative 95% CI, permutation p, and 80%-power MDE."""
    n = len(diffs)
    if n == 0:
        return {
            "n": 0, "mean_pct": None, "ci95_pct": [None, None],
            "mde80_pct": None, "p_perm": None,
        }
    mean_d = sum(diffs) / n
    t_lo, t_hi, t_se, n_tickers = wild_cluster_ci(diffs, tickers, b=b, seed=seed)
    d_lo, d_hi, d_se, n_dates = moving_date_block_ci(diffs, dates, block_len=block_len, b=b, seed=seed + 1)

    lows = [x for x in (t_lo, d_lo) if x is not None]
    highs = [x for x in (t_hi, d_hi) if x is not None]
    ses = [x for x in (t_se, d_se) if x is not None and x > 0]

    ci_lo = min(lows) if lows else None
    ci_hi = max(highs) if highs else None
    se = max(ses) if ses else None
    mde80 = Z_MDE80 * se if se is not None else None

    p_t = paired_cluster_permutation_p(diffs, tickers, b=min(b, 5000), seed=seed + 2)
    p_d = paired_cluster_permutation_p(
        diffs, dates, b=min(b, 5000), seed=seed + 3, block_len=block_len, ordered_blocks=True
    )
    p_vals = [p for p in (p_t, p_d) if p is not None]
    p_cons = max(p_vals) if p_vals else None

    icc_t, neff_t, _ = icc_neff(diffs, tickers)
    icc_d, neff_d, _ = icc_neff(diffs, dates)

    return {
        "n": n,
        "mean_pct": round(100.0 * mean_d, 2),
        "ci95_pct": [
            round(100.0 * ci_lo, 2) if ci_lo is not None else None,
            round(100.0 * ci_hi, 2) if ci_hi is not None else None,
        ],
        "ticker_ci95_pct": [
            round(100.0 * t_lo, 2) if t_lo is not None else None,
            round(100.0 * t_hi, 2) if t_hi is not None else None,
        ],
        "date_block_ci95_pct": [
            round(100.0 * d_lo, 2) if d_lo is not None else None,
            round(100.0 * d_hi, 2) if d_hi is not None else None,
        ],
        "se_pct": round(100.0 * se, 3) if se is not None else None,
        "mde80_pct": round(100.0 * mde80, 2) if mde80 is not None else None,
        "p_perm": round(p_cons, 4) if p_cons is not None else None,
        "n_tickers": n_tickers,
        "n_dates": n_dates,
        "icc_ticker": round(icc_t, 4) if icc_t is not None else None,
        "icc_date": round(icc_d, 4) if icc_d is not None else None,
        "n_eff_ticker": round(neff_t, 1),
        "n_eff_date": round(neff_d, 1),
        "significant_95": bool(
            ci_lo is not None and ci_hi is not None
            and (ci_lo > 0 or ci_hi < 0)
            and (p_cons is None or p_cons < 0.05)
        ),
    }


def risk_metrics(returns: Sequence[float], dates: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compute mean, median, win rate, Sharpe-like ratio, Sortino ratio, and date-grouped max DD."""
    if not returns:
        return {
            "n": 0, "mean_pct": None, "median_pct": None, "win_rate_pct": None,
            "sd_pct": None, "sharpe_per_trade": None, "sortino_per_trade": None,
            "max_dd_date_portfolio_pct": None,
        }
    vals = [float(x) for x in returns]
    mean = st.mean(vals)
    med = st.median(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    downside = [min(0.0, x) for x in vals]
    down_dev = math.sqrt(sum(d * d for d in downside) / len(vals))
    sharpe = (mean / sd) if sd > 0 else None
    sortino = (mean / down_dev) if down_dev > 0 else None

    max_dd = None
    if dates and len(dates) == len(vals):
        by_day: Dict[str, List[float]] = defaultdict(list)
        for d, r in zip(dates, vals):
            by_day[str(d)].append(r)
        equity = 1.0
        peak = 1.0
        worst_dd = 0.0
        for day in sorted(by_day.keys()):
            day_ret = sum(by_day[day]) / len(by_day[day])
            if equity <= 0.0:
                equity = 0.0
            else:
                equity = max(0.0, equity * (1.0 + day_ret))
            if equity > peak:
                peak = equity
            dd = ((equity / peak) - 1.0) if peak > 0.0 else -1.0
            if dd < worst_dd:
                worst_dd = dd
        max_dd = round(100.0 * worst_dd, 2)

    return {
        "n": len(vals),
        "mean_pct": round(100.0 * mean, 2),
        "median_pct": round(100.0 * med, 2),
        "win_rate_pct": round(100.0 * sum(1 for x in vals if x > 0) / len(vals), 1),
        "sd_pct": round(100.0 * sd, 2),
        "sharpe_per_trade": round(sharpe, 3) if sharpe is not None else None,
        "sortino_per_trade": round(sortino, 3) if sortino is not None else None,
        "max_dd_date_portfolio_pct": max_dd,
    }


def vehicle_selection_breakdown(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze what vehicle the model chooses across IV-rank, trend, and vol regimes,
    plus vehicle-selection alpha vs stock_1x, etf_2x, trend_debit_spread_168dte, and oracle."""
    eligible = [r for r in rows if r.get("status") in ("ok", "pass") and r.get("model_ret") is not None]
    if not eligible:
        return {"n": 0}

    def _bucket_table(key: str) -> Dict[str, Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in eligible:
            buckets[str(r.get(key) or "unknown")].append(r)
        out: Dict[str, Dict[str, Any]] = {}
        for bname, items in sorted(buckets.items()):
            counts: Dict[str, int] = defaultdict(int)
            for it in items:
                counts[str(it.get("vehicle") or "unknown")] += 1
            n = len(items)
            rets = [float(it["model_ret"]) for it in items]
            out[bname] = {
                "n": n,
                "mean_ret_pct": round(100.0 * st.mean(rets), 2),
                "vehicle_pct": {v: round(100.0 * c / n, 1) for v, c in sorted(counts.items())},
                "vehicle_counts": dict(sorted(counts.items())),
            }
        return out

    overall_counts: Dict[str, int] = defaultdict(int)
    per_vehicle_rets: Dict[str, List[float]] = defaultdict(list)
    for r in eligible:
        v = str(r.get("vehicle") or "unknown")
        overall_counts[v] += 1
        per_vehicle_rets[v].append(float(r["model_ret"]))

    # Vehicle-selection alpha vs mechanical baselines & oracle best vehicle
    vs_baselines: Dict[str, Any] = {}
    for bkey in (
        "stock_1x",
        "etf_2x",
        "long_call_168dte",
        "call_debit_spread_168dte",
        "trend_option_168dte",
        "trend_debit_spread_168dte",
        "oracle_best_vehicle",
    ):
        paired = [
            (float(r["model_ret"]) - float(r["counterfactuals"][bkey]), r["ticker"], r["entry_date"])
            for r in eligible
            if isinstance(r.get("counterfactuals"), dict) and r["counterfactuals"].get(bkey) is not None
        ]
        if paired:
            vs_baselines[f"alpha_vs_{bkey}"] = conservative_alpha_stats(
                [p[0] for p in paired],
                [p[1] for p in paired],
                [p[2] for p in paired],
                b=4000,
            )

    n = len(eligible)
    return {
        "n": n,
        "overall_vehicle_pct": {v: round(100.0 * c / n, 1) for v, c in sorted(overall_counts.items())},
        "overall_vehicle_counts": dict(sorted(overall_counts.items())),
        "per_vehicle_mean_ret_pct": {
            v: round(100.0 * st.mean(rs), 2) for v, rs in sorted(per_vehicle_rets.items())
        },
        "by_iv_rank_tercile": _bucket_table("iv_rank_tercile"),
        "by_trend_regime": _bucket_table("trend_regime"),
        "by_vol_regime": _bucket_table("vol_regime"),
        "vehicle_selection_alpha": vs_baselines,
    }
