"""Real-market multi-vehicle execution & forward-walk simulator for options-alpha-bench v2.1.

Supports all 7 vehicles strictly on real ThetaData OPRA + stock_eod quotes:
  1. pass               (0.0% cash)
  2. stock_1x           (real split-adjusted OHLC + 2 bps slippage + intraday stop)
  3. etf_2x             (real paired 2x ETF OHLC + 3 bps slippage + intraday stop)
  4. long_call          (real OPRA ask + $0.65/contract, daily EOD bid mark, -30% airtight stop)
  5. long_put           (real OPRA ask + $0.65/contract, daily EOD bid mark, -30% airtight stop)
  6. call_debit_spread  (real OPRA long_ask - short_bid + $1.30, daily long_bid - short_ask mark)
  7. put_debit_spread   (real OPRA long_ask - short_bid + $1.30, daily long_bid - short_ask mark)

Doctrines enforced:
  - Airtight 30% maximum stop loss on all long options and debit spreads (clamped <= 0.30).
  - 3-DTE mandatory time stop on all options/spreads.
  - Winner-management trailing stop (no ordinary fixed % profit cap): once unrealized gain
    reaches >= +50%, protect peak gains with a 30% giveback trail (exit if cur_ret <= peak * 0.70).
  - Net-credit / short-premium structures are forbidden.
  - Zero fabricated prices or synthetic Black-Scholes fallbacks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
import math
from typing import Any, Dict, List, Optional, Tuple

from .opra_loader import (
    OptionQuote,
    get_forward_stock_bars,
    get_symbol_splits,
    load_option_chain_eod,
    lookup_contracts_fast,
    load_stock_series,
)
from .universe import DEFAULT_ARCHIVE_ROOT, assert_not_blocklisted, get_etf_2x

VALID_VEHICLES = (
    "pass",
    "stock_1x",
    "etf_2x",
    "long_call",
    "long_put",
    "call_debit_spread",
    "put_debit_spread",
)

FORBIDDEN_STRUCTURES = (
    "credit", "short_put", "short_call", "iron_condor", "strangle",
    "straddle_short", "cash_secured_put", "covered_call", "naked_short",
)

# Execution friction & doctrine constants
STOCK_1X_SLIPPAGE_BPS = 2.0
ETF_2X_SLIPPAGE_BPS = 3.0
OPTION_COMMISSION_PER_CONTRACT = 0.65  # $0.65/contract = $0.0065/share per leg
OPTION_COMMISSION_PER_SHARE = OPTION_COMMISSION_PER_CONTRACT / 100.0
SPREAD_COMMISSION_PER_SHARE = 2.0 * OPTION_COMMISSION_PER_SHARE  # $1.30/spread = $0.0130/share

MAX_LONG_OPTION_STOP_PCT = 0.30  # Hard 30% maximum long-debit stop loss
MIN_EXIT_DTE = 3                 # 3-DTE mandatory time stop
MIN_OPTION_DTE = 14              # Hard minimum entry DTE floor (never < 14 DTE)
ORDINARY_DTE_HORIZON_MIN_RATIO = 6.0  # Theta-materiality floor (~8x / 150-180 DTE default for 21d)
MAX_CATALYST_HORIZON_DAYS = 10   # Tight-horizon cap for explicit catalyst exceptions
DEFAULT_DOCTRINE_DTE = 168       # ~8x 21-day horizon baseline
DEFAULT_HORIZON_DAYS = 21
MAX_DELTA_ERROR = 0.20           # Reject wildly drifted strikes (e.g. -0.05Δ when 0.55Δ requested)
MIN_SPREAD_DELTA_GAP = 0.05      # Require meaningful delta separation between spread legs
MAX_SPREAD_ENTRY_FRICTION_PCT = 35.0  # Cap net entry bid-ask friction on vertical debit spreads


def validate_option_dte_eligibility(
    target_dte: Any,
    horizon_days: Any,
    *,
    catalyst_exception: bool = False,
) -> Optional[str]:
    """Enforce post-parse DTE/horizon material eligibility for long options & debit spreads.

    Returns None if eligible, else a machine-readable rule-violation detail string.
    """
    if isinstance(target_dte, bool) or not isinstance(target_dte, (int, float)) or not math.isfinite(target_dte):
        return "invalid_non_finite_target_dte"
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, (int, float)) or not math.isfinite(horizon_days):
        return "invalid_non_finite_horizon_days"

    dte = int(target_dte)
    horizon = int(horizon_days)
    if dte < MIN_OPTION_DTE:
        return f"dte_below_14d_floor:{dte}<{MIN_OPTION_DTE}"
    if dte < horizon:
        return f"dte_shorter_than_horizon:{dte}<{horizon}"
    if catalyst_exception:
        if horizon > MAX_CATALYST_HORIZON_DAYS:
            return f"catalyst_exception_horizon_too_long:{horizon}>{MAX_CATALYST_HORIZON_DAYS}"
        return None
    min_ordinary_dte = max(MIN_OPTION_DTE, int(math.ceil(horizon * ORDINARY_DTE_HORIZON_MIN_RATIO)))
    if dte < min_ordinary_dte:
        return (
            f"dte_violates_theta_materiality_doctrine:"
            f"target_dte={dte}<min_ordinary_dte={min_ordinary_dte}_for_horizon={horizon}"
        )
    return None

# Winner-management trail (no fixed profit cap)
TRAIL_ACTIVATION_RET = 0.50      # Activate once unrealized return >= +50%
TRAIL_GIVEBACK_FRAC = 0.30       # Exit if return drops 30% below peak gain (cur <= peak * 0.70)


@dataclass
class SimResult:
    status: str                  # "ok", "pass", "sim_fail", "rule_violation"
    vehicle: str
    symbol: str
    entry_date: str
    exit_date: Optional[str] = None
    direction: str = "neutral"
    ret: Optional[float] = None
    exit_reason: Optional[str] = None
    entry_cost: Optional[float] = None
    exit_value: Optional[float] = None
    entry_spread_pct: Optional[float] = None
    dte_actual: Optional[int] = None
    expiration: Optional[str] = None
    long_strike: Optional[float] = None
    short_strike: Optional[float] = None
    long_delta_actual: Optional[float] = None
    short_delta_actual: Optional[float] = None
    effective_stop_pct: Optional[float] = None
    stop_clamped: bool = False
    peak_ret: Optional[float] = None
    holding_days: Optional[int] = None
    executed_symbol: Optional[str] = None
    wide_spread_fallback: bool = False
    crossed_split: bool = False
    detail: Optional[str] = None
    execution_entry_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_monthly_expiry(exp_iso: str) -> bool:
    d = date.fromisoformat(exp_iso)
    return d.weekday() == 4 and 15 <= d.day <= 21


MAX_WORTHLESS_ZERO_BID_ASK = 0.50  # Genuine worthless/far-OTM quote ($0.00 x <=$0.50) vs broken missing-bid ITM quote


def _is_valid_entry_quote(q: Optional[OptionQuote]) -> bool:
    """True iff an OPRA quote is valid for OPENING a leg (strictly positive bid & ask, non-crossed)."""
    return (
        q is not None
        and math.isfinite(q.bid)
        and math.isfinite(q.ask)
        and q.bid > 0.0
        and q.ask > 0.0
        and q.bid <= q.ask
    )


def _is_valid_mark_quote(q: Optional[OptionQuote]) -> bool:
    """True iff an OPRA quote is valid for MARKING / EXITING an existing leg.

    Allows `bid == 0.0` with small positive `ask` (`0 < ask <= 0.50`, e.g. `$0.00 x $0.05`
    far-OTM short leg or worthless long option) as a valid OPRA quote ($0.00 liquidation
    value -> proper -100% wipeout / -30% stop trigger), while still rejecting negative,
    non-finite, zero-ask (`ask <= 0`), crossed (`bid > ask`), or broken missing-bid ITM
    quotes (`bid == 0.0` with `ask > 0.50`).
    """
    if (
        q is None
        or not math.isfinite(q.bid)
        or not math.isfinite(q.ask)
        or q.bid < 0.0
        or q.ask <= 0.0
        or q.bid > q.ask
    ):
        return False
    if q.bid == 0.0 and q.ask > MAX_WORTHLESS_ZERO_BID_ASK:
        return False
    return True


def _is_valid_quote(q: Optional[OptionQuote]) -> bool:
    """Backward-compatible alias for entry-leg quote validity."""
    return _is_valid_entry_quote(q)


def _is_liquid_option(q: OptionQuote, max_spread: float = 0.25) -> bool:
    return (
        _is_valid_entry_quote(q)
        and q.ask > q.bid
        and math.isfinite(q.delta)
        and q.spread_pct <= max_spread
        and (q.open_interest >= 50 or q.volume > 0)
    )


def _select_expiration(
    quotes: List[OptionQuote],
    target_dte: int,
    min_dte: int,
    max_dte_err: Optional[int] = None,
) -> Optional[str]:
    """Select real expiration closest to `target_dte` within bounded DTE tolerance."""
    bound_err = max_dte_err if max_dte_err is not None else max(21, int(round(0.35 * max(int(target_dte), 1))))
    exp_to_dte: Dict[str, int] = {}
    for q in quotes:
        if q.dte >= min_dte and abs(q.dte - target_dte) <= bound_err:
            exp_to_dte[q.expiration] = q.dte
    if not exp_to_dte:
        return None
    closest_exp = min(exp_to_dte.keys(), key=lambda e: (abs(exp_to_dte[e] - target_dte), e))
    closest_err = abs(exp_to_dte[closest_exp] - target_dte)

    # Prefer monthly 3rd-Friday expiry if within 10 calendar days of closest (and within bound_err)
    monthlies = [e for e in exp_to_dte if _is_monthly_expiry(e)]
    if monthlies:
        best_monthly = min(monthlies, key=lambda e: (abs(exp_to_dte[e] - target_dte), e))
        if abs(exp_to_dte[best_monthly] - target_dte) <= closest_err + 10:
            return best_monthly
    return closest_exp


def _trading_days_in_window(
    symbol: str,
    entry_date: str,
    horizon_days: int,
    archive_root: str,
) -> List[str]:
    dates, _ = load_stock_series(symbol, archive_root)
    end_limit = (date.fromisoformat(entry_date) + timedelta(days=horizon_days)).isoformat()
    return [d for d in dates if entry_date < d <= end_limit]


def _step_option_split(
    splits: List[Tuple[str, float]],
    prev_date: str,
    cur_date: str,
    strikes: Tuple[float, ...],
    mult: float,
) -> Tuple[Tuple[float, ...], float, bool, bool]:
    """Apply any corporate splits in (prev_date, cur_date] to option strikes and multiplier.

    Returns (new_strikes, new_mult, crossed_split, untrackable_split).
    Only exact integer forward splits (ratio >= 2, e.g., 2:1, 3:1, 10:1) have clean
    standard OCC strike division; reverse or fractional splits return untrackable=True.
    """
    crossed = False
    for sd, ratio in splits:
        if prev_date < sd <= cur_date:
            crossed = True
            if ratio < 1.99 or abs(ratio - round(ratio)) > 1e-3:
                return strikes, mult, True, True
            r_int = float(round(ratio))
            strikes = tuple(round(s / r_int, 3) for s in strikes)
            mult *= r_int
    return strikes, mult, crossed, False


def _find_quote(
    chain: Tuple[OptionQuote, ...],
    expiration: str,
    strike: float,
    right: str,
) -> Optional[OptionQuote]:
    best = None
    best_diff = 0.02
    for q in chain:
        if q.expiration == expiration and q.right == right:
            diff = abs(q.strike - strike)
            if diff < best_diff:
                best_diff = diff
                best = q
    return best


# ---------------------------------------------------------------------------
# Stock 1x & 2x ETF Simulator
# ---------------------------------------------------------------------------

def _simulate_equity_ohlc(
    vehicle: str,
    underlying_symbol: str,
    exec_symbol: str,
    entry_date: str,
    direction: str,
    horizon_days: int,
    stop_pct: float,
    slippage_bps: float,
    enable_trail: bool,
    archive_root: str,
    *,
    stop_clamped: bool = False,
) -> SimResult:
    entry_bar, fwd, splits_hit, unrecorded = get_forward_stock_bars(
        exec_symbol, entry_date, max_calendar_days=horizon_days + 5, archive_root=archive_root
    )
    if entry_bar is None or not fwd:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=underlying_symbol,
            entry_date=entry_date, direction=direction, executed_symbol=exec_symbol,
            detail="missing_forward_stock_bars",
        )
    if unrecorded:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=underlying_symbol,
            entry_date=entry_date, direction=direction, executed_symbol=exec_symbol,
            detail="unrecorded_split_detected",
        )

    end_limit = (date.fromisoformat(entry_date) + timedelta(days=horizon_days)).isoformat()
    horizon_bars = [b for b in fwd if b.date <= end_limit]
    if not horizon_bars:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=underlying_symbol,
            entry_date=entry_date, direction=direction, executed_symbol=exec_symbol,
            detail="no_bars_within_horizon",
        )

    slip = slippage_bps / 10000.0
    first_bar = horizon_bars[0]
    if not math.isfinite(first_bar.adj_open) or first_bar.adj_open <= 0.0:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=underlying_symbol,
            entry_date=entry_date, direction=direction, executed_symbol=exec_symbol,
            detail="invalid_nonpositive_next_session_open",
        )
    raw_entry = first_bar.adj_open
    is_long = (direction == "bullish")

    entry_cost = raw_entry * (1.0 + slip) if is_long else raw_entry * (1.0 - slip)
    if entry_cost <= 0:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=underlying_symbol,
            entry_date=entry_date, direction=direction, executed_symbol=exec_symbol,
            detail="nonpositive_entry_price",
        )

    stop_level = entry_cost * (1.0 - stop_pct) if is_long else entry_cost * (1.0 + stop_pct)
    peak_ret = 0.0
    exit_price = None
    exit_date = None
    exit_reason = "horizon"

    for i, b in enumerate(horizon_bars):
        # Intraday stop check (on day 0, entry is at open, so check low/high after open;
        # on subsequent days check open gap first, then intraday low/high)
        if is_long:
            if i > 0 and b.adj_open <= stop_level:
                exit_price = b.adj_open * (1.0 - slip)
                exit_date = b.date
                exit_reason = "stop_loss_gap"
                break
            if b.adj_low <= stop_level:
                exit_price = stop_level * (1.0 - slip)
                exit_date = b.date
                exit_reason = "stop_loss"
                break
            close_exit = b.adj_close * (1.0 - slip)
            cur_ret = (close_exit / entry_cost) - 1.0
        else:
            if i > 0 and b.adj_open >= stop_level:
                exit_price = b.adj_open * (1.0 + slip)
                exit_date = b.date
                exit_reason = "stop_loss_gap"
                break
            if b.adj_high >= stop_level:
                exit_price = stop_level * (1.0 + slip)
                exit_date = b.date
                exit_reason = "stop_loss"
                break
            close_exit = b.adj_close * (1.0 + slip)
            cur_ret = (entry_cost - close_exit) / entry_cost

        if cur_ret > peak_ret:
            peak_ret = cur_ret

        if enable_trail and peak_ret >= TRAIL_ACTIVATION_RET and cur_ret <= peak_ret * (1.0 - TRAIL_GIVEBACK_FRAC):
            exit_price = close_exit
            exit_date = b.date
            exit_reason = "trailing_stop"
            break

    if exit_price is None:
        last_b = horizon_bars[-1]
        exit_date = last_b.date
        exit_price = last_b.adj_close * (1.0 - slip) if is_long else last_b.adj_close * (1.0 + slip)
        exit_reason = "horizon"

    ret = ((exit_price / entry_cost) - 1.0) if is_long else ((entry_cost - exit_price) / entry_cost)
    hold_days = (date.fromisoformat(exit_date) - date.fromisoformat(entry_date)).days

    return SimResult(
        status="ok",
        vehicle=vehicle,
        symbol=underlying_symbol,
        entry_date=entry_date,
        exit_date=exit_date,
        direction=direction,
        ret=round(ret, 6),
        exit_reason=exit_reason,
        entry_cost=round(entry_cost, 4),
        exit_value=round(exit_price, 4),
        entry_spread_pct=round(2.0 * slippage_bps / 100.0, 4),
        effective_stop_pct=round(stop_pct, 4),
        stop_clamped=stop_clamped,
        peak_ret=round(peak_ret, 6),
        holding_days=hold_days,
        executed_symbol=exec_symbol,
        crossed_split=bool(splits_hit),
        execution_entry_date=first_bar.date,
    )


# ---------------------------------------------------------------------------
# Single-leg Long Call / Long Put OPRA Simulator
# ---------------------------------------------------------------------------

def _simulate_long_option(
    vehicle: str,
    symbol: str,
    entry_date: str,
    target_dte: int,
    target_delta: float,
    horizon_days: int,
    requested_stop_pct: float,
    enable_trail: bool,
    archive_root: str,
    *,
    enforce_dte_doctrine: bool = True,
    catalyst_exception: bool = False,
) -> SimResult:
    right = "CALL" if vehicle == "long_call" else "PUT"
    direction = "bullish" if right == "CALL" else "bearish"

    # Airtight -30% max stop doctrine
    stop_clamped = requested_stop_pct > MAX_LONG_OPTION_STOP_PCT + 1e-9
    effective_stop = min(max(0.05, float(requested_stop_pct)), MAX_LONG_OPTION_STOP_PCT)

    # Post-decision T+1 entry: strictly AFTER decision EOD `entry_date` (matching equity open T+1)
    fwd_days = _trading_days_in_window(symbol, entry_date, horizon_days, archive_root)
    if not fwd_days:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            direction=direction, detail="no_forward_trading_days",
        )
    exec_entry_date = fwd_days[0]
    mark_days = fwd_days[1:]
    if not mark_days:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_forward_marks_after_t1_entry",
        )

    chain0 = load_option_chain_eod(symbol, exec_entry_date, archive_root, include_oi=True)
    if not chain0:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="missing_entry_opra_chain",
        )

    if enforce_dte_doctrine and not catalyst_exception:
        min_dte = max(MIN_OPTION_DTE, int(math.ceil(horizon_days * ORDINARY_DTE_HORIZON_MIN_RATIO)))
    elif enforce_dte_doctrine:
        min_dte = max(MIN_OPTION_DTE, horizon_days + 4)
    else:
        min_dte = 6 if target_dte < 25 else max(10, horizon_days + 4)

    right_quotes = [
        q for q in chain0
        if q.right == right and ((q.delta > 0.0) if right == "CALL" else (q.delta < 0.0))
    ]
    liquid = [q for q in right_quotes if _is_liquid_option(q, max_spread=0.25)]
    wide_fallback = False
    if not liquid:
        liquid = [q for q in right_quotes if _is_liquid_option(q, max_spread=0.35)]
        wide_fallback = bool(liquid)
    if not liquid:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_liquid_opra_contracts",
        )

    exp = _select_expiration(liquid, target_dte, min_dte=min_dte)
    if not exp:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_eligible_expiration",
        )

    exp_quotes = [q for q in liquid if q.expiration == exp]
    delta_cands = [q for q in exp_quotes if abs(abs(q.delta) - target_delta) <= MAX_DELTA_ERROR]
    if not delta_cands:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, expiration=exp, detail="no_strike_within_delta_bounds",
        )
    chosen = min(delta_cands, key=lambda q: (abs(abs(q.delta) - target_delta), q.spread_pct))

    entry_cost = chosen.ask + OPTION_COMMISSION_PER_SHARE
    if entry_cost <= 0.05:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="option_ask_too_low",
        )

    splits = get_symbol_splits(symbol, archive_root)
    exp_d = date.fromisoformat(exp)
    cur_strike = chosen.strike
    mult = 1.0
    prev_date = exec_entry_date
    crossed_split = False
    peak_ret = 0.0
    last_liq_val = max(0.0, chosen.bid - OPTION_COMMISSION_PER_SHARE)
    last_valid_date = exec_entry_date
    missing_streak = 0

    exit_val = None
    exit_date = None
    exit_reason = "horizon"

    for day in mark_days:
        (cur_strike,), mult, split_now, untrackable = _step_option_split(
            splits, prev_date, day, (cur_strike,), mult
        )
        if split_now:
            crossed_split = True
        if untrackable:
            return SimResult(
                status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                execution_entry_date=exec_entry_date,
                direction=direction, expiration=exp, long_strike=chosen.strike,
                crossed_split=True, detail="split_untrackable",
            )
        prev_date = day

        q = lookup_contracts_fast(symbol, day, exp, (cur_strike,), right, archive_root).get(round(float(cur_strike), 3))
        if q is None or not _is_valid_mark_quote(q):
            missing_streak += 1
            if split_now or missing_streak > 3:
                return SimResult(
                    status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                    execution_entry_date=exec_entry_date,
                    direction=direction, expiration=exp, long_strike=chosen.strike,
                    crossed_split=crossed_split,
                    detail="split_strike_missing" if split_now else (
                        "broken_opra_quote_in_walk" if q is not None else "missing_opra_quotes_in_walk"
                    ),
                )
            continue
        missing_streak = 0

        liq_val = max(0.0, mult * q.bid - mult * OPTION_COMMISSION_PER_SHARE)
        last_liq_val = liq_val
        last_valid_date = day
        cur_ret = (liq_val / entry_cost) - 1.0

        # 1. Airtight stop loss
        if liq_val <= entry_cost * (1.0 - effective_stop):
            exit_val = liq_val
            exit_date = day
            exit_reason = "stop_loss"
            break

        # 2. Winner-management trail
        if cur_ret > peak_ret:
            peak_ret = cur_ret
        if enable_trail and peak_ret >= TRAIL_ACTIVATION_RET and cur_ret <= peak_ret * (1.0 - TRAIL_GIVEBACK_FRAC):
            exit_val = liq_val
            exit_date = day
            exit_reason = "trailing_stop"
            break

        # 3. 3-DTE time stop
        dte_now = (exp_d - date.fromisoformat(day)).days
        if dte_now <= MIN_EXIT_DTE:
            exit_val = liq_val
            exit_date = day
            exit_reason = "time_stop_3dte"
            break

    if exit_val is None:
        if last_valid_date == exec_entry_date:
            return SimResult(
                status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                execution_entry_date=exec_entry_date,
                direction=direction, expiration=exp, long_strike=chosen.strike,
                detail="no_valid_forward_marks",
            )
        exit_val = last_liq_val
        exit_date = last_valid_date
        exit_reason = "horizon"

    ret = (exit_val / entry_cost) - 1.0
    hold_days = (date.fromisoformat(exit_date) - date.fromisoformat(entry_date)).days

    return SimResult(
        status="ok",
        vehicle=vehicle,
        symbol=symbol,
        entry_date=entry_date,
        execution_entry_date=exec_entry_date,
        exit_date=exit_date,
        direction=direction,
        ret=round(ret, 6),
        exit_reason=exit_reason,
        entry_cost=round(entry_cost, 4),
        exit_value=round(exit_val, 4),
        entry_spread_pct=round(chosen.spread_pct * 100.0, 2),
        dte_actual=chosen.dte,
        expiration=exp,
        long_strike=chosen.strike,
        long_delta_actual=round(chosen.delta, 4),
        effective_stop_pct=round(effective_stop, 4),
        stop_clamped=stop_clamped,
        peak_ret=round(peak_ret, 6),
        holding_days=hold_days,
        executed_symbol=symbol,
        wide_spread_fallback=wide_fallback,
        crossed_split=crossed_split,
    )


# ---------------------------------------------------------------------------
# Vertical Debit Spread OPRA Simulator
# ---------------------------------------------------------------------------

def _simulate_debit_spread(
    vehicle: str,
    symbol: str,
    entry_date: str,
    target_dte: int,
    long_delta: float,
    short_delta: float,
    horizon_days: int,
    requested_stop_pct: float,
    enable_trail: bool,
    archive_root: str,
    *,
    enforce_dte_doctrine: bool = True,
    catalyst_exception: bool = False,
) -> SimResult:
    right = "CALL" if vehicle == "call_debit_spread" else "PUT"
    direction = "bullish" if right == "CALL" else "bearish"

    # Airtight -30% max stop doctrine
    stop_clamped = requested_stop_pct > MAX_LONG_OPTION_STOP_PCT + 1e-9
    effective_stop = min(max(0.05, float(requested_stop_pct)), MAX_LONG_OPTION_STOP_PCT)

    # Ensure long_delta > short_delta
    if short_delta >= long_delta:
        short_delta = max(0.15, long_delta - 0.25)

    # Post-decision T+1 entry: strictly AFTER decision EOD `entry_date`
    fwd_days = _trading_days_in_window(symbol, entry_date, horizon_days, archive_root)
    if not fwd_days:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            direction=direction, detail="no_forward_trading_days",
        )
    exec_entry_date = fwd_days[0]
    mark_days = fwd_days[1:]
    if not mark_days:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_forward_marks_after_t1_entry",
        )

    chain0 = load_option_chain_eod(symbol, exec_entry_date, archive_root, include_oi=True)
    if not chain0:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="missing_entry_opra_chain",
        )

    if enforce_dte_doctrine and not catalyst_exception:
        min_dte = max(MIN_OPTION_DTE, int(math.ceil(horizon_days * ORDINARY_DTE_HORIZON_MIN_RATIO)))
    elif enforce_dte_doctrine:
        min_dte = max(MIN_OPTION_DTE, horizon_days + 4)
    else:
        min_dte = 6 if target_dte < 25 else max(10, horizon_days + 4)

    right_quotes = [
        q for q in chain0
        if q.right == right and ((q.delta > 0.0) if right == "CALL" else (q.delta < 0.0))
    ]
    liquid = [q for q in right_quotes if _is_liquid_option(q, max_spread=0.25)]
    wide_fallback = False
    if len(liquid) < 2:
        liquid = [q for q in right_quotes if _is_liquid_option(q, max_spread=0.35)]
        wide_fallback = len(liquid) >= 2
    if len(liquid) < 2:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_liquid_spread_legs",
        )

    # Only keep expirations that have at least 2 distinct strikes
    exp_counts: Dict[str, int] = {}
    for q in liquid:
        exp_counts[q.expiration] = exp_counts.get(q.expiration, 0) + 1
    eligible_quotes = [q for q in liquid if exp_counts[q.expiration] >= 2]
    exp = _select_expiration(eligible_quotes, target_dte, min_dte=min_dte)
    if not exp:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, detail="no_eligible_spread_expiration",
        )

    exp_quotes = [q for q in eligible_quotes if q.expiration == exp]
    long_cands = [q for q in exp_quotes if abs(abs(q.delta) - long_delta) <= MAX_DELTA_ERROR]
    if not long_cands:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, expiration=exp, detail="no_long_leg_within_delta_bounds",
        )
    long_leg = min(long_cands, key=lambda q: (abs(abs(q.delta) - long_delta), q.spread_pct))

    # Short leg must be strictly further OTM than long leg and within delta bounds
    if right == "CALL":
        short_cands = [
            q for q in exp_quotes
            if q.strike > long_leg.strike
            and abs(abs(q.delta) - short_delta) <= MAX_DELTA_ERROR
            and abs(long_leg.delta) - abs(q.delta) >= MIN_SPREAD_DELTA_GAP
        ]
    else:
        short_cands = [
            q for q in exp_quotes
            if q.strike < long_leg.strike
            and abs(abs(q.delta) - short_delta) <= MAX_DELTA_ERROR
            and abs(long_leg.delta) - abs(q.delta) >= MIN_SPREAD_DELTA_GAP
        ]
    if not short_cands:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, expiration=exp, long_strike=long_leg.strike,
            detail="no_otm_short_leg",
        )

    short_leg = min(short_cands, key=lambda q: (abs(abs(q.delta) - short_delta), q.spread_pct))
    width = abs(short_leg.strike - long_leg.strike)
    net_debit_raw = long_leg.ask - short_leg.bid
    entry_cost = net_debit_raw + SPREAD_COMMISSION_PER_SHARE
    if net_debit_raw <= 0.05 or entry_cost >= width:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, expiration=exp,
            long_strike=long_leg.strike, short_strike=short_leg.strike,
            detail="invalid_spread_debit",
        )

    # Spread execution friction: cap excessive entry bid-ask width cleanly
    imm_liq = long_leg.bid - short_leg.ask
    mid_val = 0.5 * (net_debit_raw + max(0.0, imm_liq))
    spread_friction_pct = ((net_debit_raw - max(0.0, imm_liq)) / mid_val * 100.0) if mid_val > 0 else None
    if imm_liq <= 0.0 or spread_friction_pct is None or spread_friction_pct > MAX_SPREAD_ENTRY_FRICTION_PCT:
        return SimResult(
            status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
            execution_entry_date=exec_entry_date,
            direction=direction, expiration=exp,
            long_strike=long_leg.strike, short_strike=short_leg.strike,
            entry_spread_pct=round(spread_friction_pct, 2) if spread_friction_pct is not None else None,
            detail="excessive_spread_entry_friction",
        )

    splits = get_symbol_splits(symbol, archive_root)
    exp_d = date.fromisoformat(exp)
    cur_long_k = long_leg.strike
    cur_short_k = short_leg.strike
    mult = 1.0
    prev_date = exec_entry_date
    crossed_split = False
    peak_ret = 0.0
    last_liq_val = max(0.0, imm_liq - SPREAD_COMMISSION_PER_SHARE)
    last_valid_date = exec_entry_date
    missing_streak = 0

    exit_val = None
    exit_date = None
    exit_reason = "horizon"

    for day in mark_days:
        (cur_long_k, cur_short_k), mult, split_now, untrackable = _step_option_split(
            splits, prev_date, day, (cur_long_k, cur_short_k), mult
        )
        if split_now:
            crossed_split = True
        if untrackable:
            return SimResult(
                status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                execution_entry_date=exec_entry_date,
                direction=direction, expiration=exp,
                long_strike=long_leg.strike, short_strike=short_leg.strike,
                crossed_split=True, detail="split_untrackable",
            )
        prev_date = day

        found = lookup_contracts_fast(symbol, day, exp, (cur_long_k, cur_short_k), right, archive_root)
        ql = found.get(round(float(cur_long_k), 3))
        qs = found.get(round(float(cur_short_k), 3))
        if ql is None or qs is None or not _is_valid_mark_quote(ql) or not _is_valid_mark_quote(qs):
            missing_streak += 1
            if split_now or missing_streak > 3:
                return SimResult(
                    status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                    execution_entry_date=exec_entry_date,
                    direction=direction, expiration=exp,
                    long_strike=long_leg.strike, short_strike=short_leg.strike,
                    crossed_split=crossed_split,
                    detail="split_strike_missing" if split_now else (
                        "broken_spread_quote_in_walk"
                        if (ql is not None and qs is not None)
                        else "missing_spread_quotes_in_walk"
                    ),
                )
            continue
        missing_streak = 0

        cur_width = abs(cur_short_k - cur_long_k)
        raw_liq = min(cur_width, max(0.0, ql.bid - qs.ask))
        liq_val = max(0.0, mult * raw_liq - mult * SPREAD_COMMISSION_PER_SHARE) if raw_liq > 0 else 0.0
        last_liq_val = liq_val
        last_valid_date = day
        cur_ret = (liq_val / entry_cost) - 1.0

        # 1. Airtight -30% net-debit stop
        if liq_val <= entry_cost * (1.0 - effective_stop):
            exit_val = liq_val
            exit_date = day
            exit_reason = "stop_loss"
            break

        # 2. Winner-management trail
        if cur_ret > peak_ret:
            peak_ret = cur_ret
        if enable_trail and peak_ret >= TRAIL_ACTIVATION_RET and cur_ret <= peak_ret * (1.0 - TRAIL_GIVEBACK_FRAC):
            exit_val = liq_val
            exit_date = day
            exit_reason = "trailing_stop"
            break

        # 3. 3-DTE time stop
        dte_now = (exp_d - date.fromisoformat(day)).days
        if dte_now <= MIN_EXIT_DTE:
            exit_val = liq_val
            exit_date = day
            exit_reason = "time_stop_3dte"
            break

    if exit_val is None:
        if last_valid_date == exec_entry_date:
            return SimResult(
                status="sim_fail", vehicle=vehicle, symbol=symbol, entry_date=entry_date,
                execution_entry_date=exec_entry_date,
                direction=direction, expiration=exp,
                long_strike=long_leg.strike, short_strike=short_leg.strike,
                detail="no_valid_forward_marks",
            )
        exit_val = last_liq_val
        exit_date = last_valid_date
        exit_reason = "horizon"

    ret = (exit_val / entry_cost) - 1.0
    hold_days = (date.fromisoformat(exit_date) - date.fromisoformat(entry_date)).days

    return SimResult(
        status="ok",
        vehicle=vehicle,
        symbol=symbol,
        entry_date=entry_date,
        execution_entry_date=exec_entry_date,
        exit_date=exit_date,
        direction=direction,
        ret=round(ret, 6),
        exit_reason=exit_reason,
        entry_cost=round(entry_cost, 4),
        exit_value=round(exit_val, 4),
        entry_spread_pct=round(spread_friction_pct, 2) if spread_friction_pct is not None else None,
        dte_actual=long_leg.dte,
        expiration=exp,
        long_strike=long_leg.strike,
        short_strike=short_leg.strike,
        long_delta_actual=round(long_leg.delta, 4),
        short_delta_actual=round(short_leg.delta, 4),
        effective_stop_pct=round(effective_stop, 4),
        stop_clamped=stop_clamped,
        peak_ret=round(peak_ret, 6),
        holding_days=hold_days,
        executed_symbol=symbol,
        wide_spread_fallback=wide_fallback,
        crossed_split=crossed_split,
    )


# ---------------------------------------------------------------------------
# Unified entry point + Counterfactual matrix
# ---------------------------------------------------------------------------

def simulate_decision(
    symbol: str,
    entry_date: str,
    vehicle: str,
    direction: str = "bullish",
    target_dte: int = DEFAULT_DOCTRINE_DTE,
    long_delta: float = 0.55,
    short_delta: float = 0.30,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    stop_pct: Optional[float] = None,
    enable_trail: bool = True,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
    catalyst_exception: bool = False,
    enforce_dte_doctrine: bool = True,
    expected_horizon_days: Optional[int] = None,
) -> SimResult:
    """Simulate a single multi-vehicle trade decision strictly on real ThetaData archive."""
    sym = symbol.strip().upper()
    assert_not_blocklisted(sym)
    veh = (vehicle or "").strip().lower()
    dirn = (direction or "neutral").strip().lower()

    if any(bad in veh for bad in FORBIDDEN_STRUCTURES):
        return SimResult(
            status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
            direction=dirn, detail="forbidden_credit_or_short_premium_structure",
        )
    if veh not in VALID_VEHICLES:
        return SimResult(
            status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
            direction=dirn, detail=f"unknown_vehicle:{veh}",
        )

    # Reject non-finite numeric parameters fail-closed
    for fname, fval in (
        ("horizon_days", horizon_days),
        ("target_dte", target_dte),
        ("long_delta", long_delta),
        ("short_delta", short_delta),
        ("stop_pct", stop_pct),
    ):
        if fval is not None and (
            isinstance(fval, bool) or not isinstance(fval, (int, float)) or not math.isfinite(fval)
        ):
            return SimResult(
                status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
                direction=dirn, detail=f"non_finite_or_invalid_param:{fname}",
            )

    if veh == "pass":
        return SimResult(
            status="pass", vehicle="pass", symbol=sym, entry_date=entry_date,
            execution_entry_date=entry_date,
            exit_date=entry_date, direction="neutral", ret=0.0,
            exit_reason="pass", holding_days=0, executed_symbol=sym,
        )

    raw_horizon = int(horizon_days) if horizon_days is not None else DEFAULT_HORIZON_DAYS
    max_allowed_horizon = int(expected_horizon_days) if expected_horizon_days is not None else DEFAULT_HORIZON_DAYS
    if raw_horizon < 5:
        return SimResult(
            status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
            direction=dirn, detail=f"horizon_below_minimum:{raw_horizon}<5",
        )
    if raw_horizon > max_allowed_horizon:
        return SimResult(
            status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
            direction=dirn, detail=f"horizon_exceeds_setup_default:{raw_horizon}>{max_allowed_horizon}",
        )
    if catalyst_exception:
        if veh not in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
            return SimResult(
                status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
                direction=dirn, detail=f"catalyst_exception_options_only:{veh}",
            )
        if raw_horizon > MAX_CATALYST_HORIZON_DAYS:
            return SimResult(
                status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
                direction=dirn, detail=f"catalyst_exception_horizon_too_long:{raw_horizon}>{MAX_CATALYST_HORIZON_DAYS}",
            )
    elif expected_horizon_days is not None and raw_horizon != int(expected_horizon_days):
        return SimResult(
            status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
            direction=dirn, detail=f"horizon_locked_to_setup_default:{raw_horizon}!={int(expected_horizon_days)}",
        )
    horizon = raw_horizon

    if veh == "stock_1x":
        if dirn not in ("bullish", "bearish"):
            return SimResult(
                status="rule_violation", vehicle="stock_1x", symbol=sym, entry_date=entry_date,
                direction=dirn, detail=f"stock_1x_requires_directional_stance:{dirn}",
            )
        stop_clamped = stop_pct is not None and float(stop_pct) > MAX_LONG_OPTION_STOP_PCT + 1e-9
        stp = 0.15 if stop_pct is None else min(max(0.03, float(stop_pct)), MAX_LONG_OPTION_STOP_PCT)
        return _simulate_equity_ohlc(
            "stock_1x", sym, sym, entry_date, dirn, horizon, stp,
            STOCK_1X_SLIPPAGE_BPS, enable_trail, archive_root,
            stop_clamped=stop_clamped,
        )

    if veh == "etf_2x":
        if dirn != "bullish":
            return SimResult(
                status="rule_violation", vehicle="etf_2x", symbol=sym, entry_date=entry_date,
                direction=dirn, detail="etf_2x_is_long_only",
            )
        etf_sym = get_etf_2x(sym, entry_date, min_calendar_days=35)
        if not etf_sym:
            return SimResult(
                status="rule_violation", vehicle="etf_2x", symbol=sym, entry_date=entry_date,
                direction=dirn, detail="etf_2x_unavailable_on_entry_date",
            )
        stop_clamped = stop_pct is not None and float(stop_pct) > MAX_LONG_OPTION_STOP_PCT + 1e-9
        stp = 0.20 if stop_pct is None else min(max(0.05, float(stop_pct)), MAX_LONG_OPTION_STOP_PCT)
        return _simulate_equity_ohlc(
            "etf_2x", sym, etf_sym, entry_date, "bullish", horizon, stp,
            ETF_2X_SLIPPAGE_BPS, enable_trail, archive_root,
            stop_clamped=stop_clamped,
        )

    if veh in ("long_call", "long_put"):
        raw_dte = int(target_dte) if target_dte is not None else DEFAULT_DOCTRINE_DTE
        if enforce_dte_doctrine:
            dte_err = validate_option_dte_eligibility(
                raw_dte, horizon, catalyst_exception=catalyst_exception
            )
            if dte_err is not None:
                return SimResult(
                    status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
                    direction=dirn, detail=dte_err,
                )
        req_stop = MAX_LONG_OPTION_STOP_PCT if stop_pct is None else float(stop_pct)
        dte = max(MIN_OPTION_DTE if enforce_dte_doctrine else 7, min(raw_dte, 400))
        ld = min(max(0.15, float(long_delta or 0.55)), 0.90)
        return _simulate_long_option(
            veh, sym, entry_date, dte, ld, horizon, req_stop, enable_trail, archive_root,
            enforce_dte_doctrine=enforce_dte_doctrine,
            catalyst_exception=catalyst_exception,
        )

    if veh in ("call_debit_spread", "put_debit_spread"):
        raw_dte = int(target_dte) if target_dte is not None else DEFAULT_DOCTRINE_DTE
        if enforce_dte_doctrine:
            dte_err = validate_option_dte_eligibility(
                raw_dte, horizon, catalyst_exception=catalyst_exception
            )
            if dte_err is not None:
                return SimResult(
                    status="rule_violation", vehicle=veh, symbol=sym, entry_date=entry_date,
                    direction=dirn, detail=dte_err,
                )
        req_stop = MAX_LONG_OPTION_STOP_PCT if stop_pct is None else float(stop_pct)
        dte = max(MIN_OPTION_DTE if enforce_dte_doctrine else 7, min(raw_dte, 400))
        ld = min(max(0.30, float(long_delta or 0.60)), 0.85)
        sd = min(max(0.10, float(short_delta or 0.30)), 0.70)
        return _simulate_debit_spread(
            veh, sym, entry_date, dte, ld, sd, horizon, req_stop, enable_trail, archive_root,
            enforce_dte_doctrine=enforce_dte_doctrine,
            catalyst_exception=catalyst_exception,
        )

    return SimResult(
        status="sim_fail", vehicle=veh, symbol=sym, entry_date=entry_date,
        detail="unhandled_vehicle",
    )


def compute_counterfactuals(
    symbol: str,
    entry_date: str,
    trend_regime: str = "uptrend",
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[str, Any]:
    """Compute real-market counterfactual outcomes for all mechanical baselines on one setup."""
    arms: Dict[str, SimResult] = {}

    arms["stock_1x"] = simulate_decision(
        symbol, entry_date, "stock_1x", direction="bullish",
        horizon_days=horizon_days, stop_pct=0.15, archive_root=archive_root,
    )
    arms["stock_1x_short"] = simulate_decision(
        symbol, entry_date, "stock_1x", direction="bearish",
        horizon_days=horizon_days, stop_pct=0.15, archive_root=archive_root,
    )
    if get_etf_2x(symbol, entry_date, min_calendar_days=35):
        arms["etf_2x"] = simulate_decision(
            symbol, entry_date, "etf_2x", direction="bullish",
            horizon_days=horizon_days, stop_pct=0.20, archive_root=archive_root,
        )
    arms["long_call_168dte"] = simulate_decision(
        symbol, entry_date, "long_call", direction="bullish",
        target_dte=168, long_delta=0.55, horizon_days=horizon_days,
        stop_pct=0.30, archive_root=archive_root,
    )
    arms["long_put_168dte"] = simulate_decision(
        symbol, entry_date, "long_put", direction="bearish",
        target_dte=168, long_delta=0.55, horizon_days=horizon_days,
        stop_pct=0.30, archive_root=archive_root,
    )
    arms["call_debit_spread_168dte"] = simulate_decision(
        symbol, entry_date, "call_debit_spread", direction="bullish",
        target_dte=168, long_delta=0.60, short_delta=0.30,
        horizon_days=horizon_days, stop_pct=0.30, archive_root=archive_root,
    )
    arms["put_debit_spread_168dte"] = simulate_decision(
        symbol, entry_date, "put_debit_spread", direction="bearish",
        target_dte=168, long_delta=0.60, short_delta=0.30,
        horizon_days=horizon_days, stop_pct=0.30, archive_root=archive_root,
    )

    # Extract concise numeric returns + detailed arm records
    rets: Dict[str, Optional[float]] = {
        k: (r.ret if r.status == "ok" else None) for k, r in arms.items()
    }
    rets["pass"] = 0.0

    # Mechanical trend-aligned option & spread baselines (aligned with trend_regime)
    if trend_regime == "downtrend":
        rets["trend_option_168dte"] = rets.get("long_put_168dte")
        rets["trend_debit_spread_168dte"] = rets.get("put_debit_spread_168dte")
    elif trend_regime == "uptrend":
        rets["trend_option_168dte"] = rets.get("long_call_168dte")
        rets["trend_debit_spread_168dte"] = rets.get("call_debit_spread_168dte")
    else:
        # In chop, trend baseline stays in cash (0.0)
        rets["trend_option_168dte"] = 0.0
        rets["trend_debit_spread_168dte"] = 0.0

    # Oracle best vehicle return among ALL allowed vehicles & directions (including stock_1x_short & pass)
    valid_vehicle_rets = {
        k: v for k, v in rets.items()
        if k in ("pass", "stock_1x", "stock_1x_short", "etf_2x", "long_call_168dte", "long_put_168dte",
                 "call_debit_spread_168dte", "put_debit_spread_168dte")
        and v is not None
    }
    if valid_vehicle_rets:
        best_veh = max(valid_vehicle_rets, key=lambda k: valid_vehicle_rets[k])
        rets["oracle_best_vehicle"] = valid_vehicle_rets[best_veh]
        oracle_best_name = best_veh
    else:
        rets["oracle_best_vehicle"] = None
        oracle_best_name = None

    return {
        "returns": rets,
        "oracle_best_name": oracle_best_name,
        "arms": {k: r.to_dict() for k, r in arms.items()},
    }


# ---------------------------------------------------------------------------
# Canonical Shared Mechanical Baseline Policies (bench_v2.py & gen_setups.py)
# ---------------------------------------------------------------------------

def mechanical_policy_decision(policy: str, setup: Dict[str, Any]) -> Dict[str, Any]:
    """Single canonical deterministic zero-GPU policy shared by bench_v2.py and gen_setups.py.

    Strictly point-in-time: uses ONLY visible setup snapshot fields (trend_regime,
    iv_rank_tercile, has_etf_2x, horizon_days_default) — NEVER future counterfactuals.
    """
    tr = setup["underlying"]["trend_regime"]
    ivr = setup["option_surface"]["iv_rank_tercile"]
    has_2x = bool(setup.get("has_etf_2x"))
    horizon = int(setup.get("horizon_days_default", DEFAULT_HORIZON_DAYS))

    if policy == "always_pass":
        return {
            "vehicle": "pass", "direction": "neutral", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
            "catalyst_exception": False, "conviction": 1, "thesis": "Mechanical cash baseline.",
        }
    if policy == "stock_1x":
        return {
            "vehicle": "stock_1x", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.15,
            "catalyst_exception": False, "conviction": 6, "thesis": "Mechanical 1x long stock baseline.",
        }
    if policy == "trend_option":
        if tr == "uptrend":
            return {
                "vehicle": "long_call", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 7, "thesis": "Mechanical uptrend 168-DTE long call.",
            }
        if tr == "downtrend":
            return {
                "vehicle": "long_put", "direction": "bearish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 7, "thesis": "Mechanical downtrend 168-DTE long put.",
            }
        return {
            "vehicle": "pass", "direction": "neutral", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
            "catalyst_exception": False, "conviction": 3, "thesis": "Choppy regime — stay in cash.",
        }
    if policy == "trend_debit_spread":
        if tr == "uptrend":
            return {
                "vehicle": "call_debit_spread", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.60, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 7,
                "thesis": "Mechanical uptrend 168-DTE call debit spread.",
            }
        if tr == "downtrend":
            return {
                "vehicle": "put_debit_spread", "direction": "bearish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.60, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 7,
                "thesis": "Mechanical downtrend 168-DTE put debit spread.",
            }
        return {
            "vehicle": "pass", "direction": "neutral", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.60, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
            "catalyst_exception": False, "conviction": 3, "thesis": "Choppy regime — stay in cash.",
        }

    # Default: regime_adaptive (selects across all vehicles based strictly on PIT IV rank + trend + 2x availability)
    if tr == "uptrend":
        if ivr == "low":
            return {
                "vehicle": "long_call", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 8,
                "thesis": "Uptrend + low IV rank favors outright 168-DTE long call.",
            }
        if ivr == "mid" and has_2x:
            return {
                "vehicle": "etf_2x", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.20,
                "catalyst_exception": False, "conviction": 7,
                "thesis": "Uptrend + mid IV rank + live 2x ETF avoids option spread drag.",
            }
        return {
            "vehicle": "call_debit_spread", "direction": "bullish", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.60, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
            "catalyst_exception": False, "conviction": 7,
            "thesis": "Uptrend + elevated IV favors defined-risk call debit spread.",
        }
    if tr == "downtrend":
        if ivr == "low":
            return {
                "vehicle": "long_put", "direction": "bearish", "target_dte": DEFAULT_DOCTRINE_DTE,
                "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
                "catalyst_exception": False, "conviction": 7,
                "thesis": "Downtrend + low IV rank favors 168-DTE long put.",
            }
        return {
            "vehicle": "put_debit_spread", "direction": "bearish", "target_dte": DEFAULT_DOCTRINE_DTE,
            "long_delta": 0.60, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
            "catalyst_exception": False, "conviction": 7,
            "thesis": "Downtrend + elevated IV favors 168-DTE put debit spread.",
        }
    return {
        "vehicle": "pass", "direction": "neutral", "target_dte": DEFAULT_DOCTRINE_DTE,
        "long_delta": 0.55, "short_delta": 0.30, "horizon_days": horizon, "stop_pct": 0.30,
        "catalyst_exception": False, "conviction": 3, "thesis": "Choppy tape — preserve cash.",
    }


def decision_to_counterfactual_arm(decision: Dict[str, Any]) -> str:
    """Map a canonical mechanical decision dict to its exact counterfactual arm key."""
    veh = str(decision.get("vehicle") or "pass").strip().lower()
    dirn = str(decision.get("direction") or "neutral").strip().lower()
    if veh == "pass":
        return "pass"
    if veh == "stock_1x":
        return "stock_1x_short" if dirn == "bearish" else "stock_1x"
    if veh == "etf_2x":
        return "etf_2x"
    if veh in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
        return f"{veh}_168dte"
    return "pass"
