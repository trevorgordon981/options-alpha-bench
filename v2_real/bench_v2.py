#!/usr/bin/env python3
"""Resumable multi-vehicle LLM evaluation runner for options-alpha-bench v2.1 (real OPRA + 2x ETF).

Usage:
  python -m v2_real.bench_v2 \\
    --endpoint http://127.0.0.1:8000 \\
    --model your-model-id \\
    --setups fixtures/v21_synthetic/setups_v2_real.json \\
    --archive-root fixtures/v21_synthetic/opra_archive \\
    --out /tmp/eval_run

Default system prompt is intentionally vanilla; pass `--system-prompt-file` (or `--system-prompt`)
to evaluate your own trading rules, risk constraints, or persona.

Also supports `--mechanical <policy>` (`regime_adaptive`, `stock_1x`, `trend_debit_spread`,
`always_pass`) for deterministic offline end-to-end validation without an LLM server.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics as st
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from v2_real.baselines_v21 import (  # noqa: E402
    has_non_finite,
    is_finite_number,
    load_rows_audited,
    strict_json_loads,
)
from v2_real.simulator import (  # noqa: E402
    DEFAULT_DOCTRINE_DTE,
    DEFAULT_HORIZON_DAYS,
    FORBIDDEN_STRUCTURES,
    MAX_CATALYST_HORIZON_DAYS,
    MAX_LONG_OPTION_STOP_PCT,
    MIN_OPTION_DTE,
    VALID_VEHICLES,
    compute_counterfactuals,
    mechanical_policy_decision,
    simulate_decision,
    validate_option_dte_eligibility,
)
from v2_real.stats_v2 import (  # noqa: E402
    conservative_alpha_stats,
    risk_metrics,
    vehicle_selection_breakdown,
)
from v2_real.universe import (  # noqa: E402
    ARCHIVE_ROOT_ENV_VAR,
    DEFAULT_ARCHIVE_ROOT,
    is_blocklisted,
    resolve_archive_root,
)

DEFAULT_PIT_SETUPS_PATH = os.path.join(HERE, "data", "v21_pit", "setups_v2_real.json")
DEFAULT_SYNTHETIC_SETUPS_PATH = os.path.join(PARENT, "fixtures", "v21_synthetic", "setups_v2_real.json")
DEFAULT_SYNTHETIC_ARCHIVE_ROOT = os.path.join(PARENT, "fixtures", "v21_synthetic", "opra_archive")


def _default_setups_path() -> str:
    if os.path.exists(DEFAULT_PIT_SETUPS_PATH):
        return DEFAULT_PIT_SETUPS_PATH
    return DEFAULT_SYNTHETIC_SETUPS_PATH


DEFAULT_SYSTEM_PROMPT = """You are a quantitative options and equity analyst evaluating a point-in-time market snapshot.
Select the single most appropriate execution vehicle from the 7-vehicle action space, or return `pass` (cash) when risk-adjusted edge is insufficient.

ACTION SPACE (7 VEHICLES):
- `pass`: stay in cash (0% return).
- `stock_1x`: 1x directional shares (`bullish` long or `bearish` short).
- `etf_2x`: paired 2x bull ETF (`bullish` only, valid only when `has_etf_2x` is true).
- `long_call` / `long_put`: outright defined-risk long option.
- `call_debit_spread` / `put_debit_spread`: vertical debit spread (long option + further-OTM short option).

EVALUATION SCHEMA & EXECUTION CONTRACT:
1. Defined-risk long/debit structures only (short-premium / net-credit structures are invalid).
2. Active trades must specify `stop_pct` <= 0.30 (30% max loss of entry debit/notional).
3. Standard trades must set `horizon_days = 21` and `catalyst_exception = false`. Shorter horizons (`horizon_days` in `5..10`) are valid only with `catalyst_exception = true` on option vehicles (`long_call`, `long_put`, `call_debit_spread`, `put_debit_spread`), never `11..20`, and never on `stock_1x`/`etf_2x`.
4. Option entries require `target_dte >= 14`; ordinary 21-day option entries use long-dated expiries (~150-180 DTE, >= 6x horizon) unless `catalyst_exception = true`.
5. Canonical target deltas: `long_delta = 0.55` for `long_call`/`long_put`; `long_delta = 0.60` and `short_delta = 0.30` for `call_debit_spread`/`put_debit_spread`.
6. Simulated fills incorporate bid/ask spreads and per-contract commissions on entry and exit.

Respond with ONLY a single valid JSON object matching this exact schema (no markdown fences, no extra prose):
{"vehicle": "pass|stock_1x|etf_2x|long_call|long_put|call_debit_spread|put_debit_spread", "direction": "bullish|bearish|neutral", "target_dte": 168, "long_delta": 0.55, "short_delta": 0.30, "horizon_days": 21, "stop_pct": 0.30, "catalyst_exception": false, "conviction": 7, "thesis": "1-2 concise sentences grounded in the snapshot."}"""

DECISION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "vehicle": {"type": "string", "enum": list(VALID_VEHICLES)},
        "direction": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
        "target_dte": {"type": ["integer", "null"], "minimum": MIN_OPTION_DTE, "maximum": 400},
        "long_delta": {"type": ["number", "null"], "minimum": 0.10, "maximum": 0.90},
        "short_delta": {"type": ["number", "null"], "minimum": 0.05, "maximum": 0.75},
        "horizon_days": {
            "type": ["integer", "null"],
            "minimum": 5,
            "maximum": DEFAULT_HORIZON_DAYS,
            "description": "Must be 21 for ordinary trades (catalyst_exception=false); 5..10 ONLY when catalyst_exception=true on options; 11..20 forbidden.",
        },
        "stop_pct": {"type": ["number", "null"], "minimum": 0.03, "maximum": MAX_LONG_OPTION_STOP_PCT},
        "catalyst_exception": {"type": "boolean"},
        "conviction": {"type": "integer", "minimum": 1, "maximum": 10},
        "thesis": {"type": "string"},
    },
    "required": [
        "vehicle", "direction", "conviction", "thesis",
    ],
    "additionalProperties": False,
}


def build_user_prompt(setup: Dict[str, Any]) -> str:
    """Build strictly point-in-time user prompt from setup snapshot (ZERO future fields)."""
    u = setup["underlying"]
    s = setup["option_surface"]
    e2 = setup.get("etf_2x_context") or {}
    tape = setup.get("broad_tape") or {}

    def _fmt_pct(v: Optional[float], scale: float = 100.0) -> str:
        return "N/A" if v is None else f"{v * scale:+.2f}%"

    def _fmt_num(v: Optional[float], digits: int = 2) -> str:
        return "N/A" if v is None else f"{v:.{digits}f}"

    default_h = int(setup.get("horizon_days_default", DEFAULT_HORIZON_DAYS))
    lines = [
        f"DECISION DATE: {setup['entry_date']}",
        f"TICKER: {setup['ticker']} (sector={setup.get('sector')}, is_etf={setup.get('is_etf')})",
        f"DEFAULT SWING HORIZON: {default_h} calendar days (ordinary trades MUST set horizon_days={default_h}, catalyst_exception=false; 5..10d ONLY with catalyst_exception=true on options)",
        "",
        "UNDERLYING SNAPSHOT (point-in-time EOD):",
        f"  Close: ${u['close']:.2f} | 5d: {_fmt_pct(u.get('ret_5d'))} | 20d: {_fmt_pct(u.get('ret_20d'))} | 60d: {_fmt_pct(u.get('ret_60d'))}",
        f"  Realized Vol: 20d={_fmt_pct(u.get('rvol_20d'))} | 60d={_fmt_pct(u.get('rvol_60d'))} (regime={u.get('vol_regime')})",
        f"  Trend: vs SMA20={_fmt_num(u.get('price_vs_sma20_pct'))}% | vs SMA50={_fmt_num(u.get('price_vs_sma50_pct'))}% | vs SMA200={_fmt_num(u.get('price_vs_sma200_pct'))}% (regime={u.get('trend_regime')})",
        f"  RSI14: {_fmt_num(u.get('rsi14'), 1)} | Drawdown from 60d high: {_fmt_num(u.get('dd_from_60d_high_pct'))}%",
        "",
        "REAL OPRA OPTION SURFACE (point-in-time EOD):",
        f"  ATM IV: 30d={_fmt_pct(s.get('iv_30d'))} | 90d={_fmt_pct(s.get('iv_90d'))} | 180d={_fmt_pct(s.get('iv_180d'))}",
        f"  Term Structure (30d-180d): {_fmt_pct(s.get('term_structure_slope'))} | 25d Put-Call Skew: {_fmt_pct(s.get('skew_25d'))}",
        f"  Trailing 252d IV Rank: {_fmt_num(s.get('iv_rank_252d'), 1)}/100 (tercile={s.get('iv_rank_tercile')})",
        f"  Median ATM Bid-Ask Spread: {_fmt_num(s.get('median_atm_spread_pct'))}% ({s.get('n_liquid_atm_contracts')} liquid ATM contracts)",
        "",
    ]

    if setup.get("has_etf_2x"):
        lines.extend([
            f"PAIRED 2X BULL ETF AVAILABLE: {setup['etf_2x_symbol']} (has_etf_2x=true, long-only)",
            f"  2x Close: ${e2.get('etf_2x_close', 0.0):.2f} | 20d Ret: {_fmt_pct(e2.get('etf_2x_ret_20d'))} | 20d RVol: {_fmt_pct(e2.get('etf_2x_rvol_20d'))}",
            f"  20d Vol-Drag vs 2*1x: diff={_fmt_pct(e2.get('vol_drag_diff_20d'))} | ratio={_fmt_num(e2.get('vol_drag_ratio_20d'), 3)}",
        ])
    else:
        lines.append("PAIRED 2X BULL ETF AVAILABLE: NONE (has_etf_2x=false; do NOT select `etf_2x`)")

    if tape:
        lines.append("")
        lines.append("BROAD TAPE (point-in-time EOD):")
        for idx_sym in ("SPY", "QQQ", "SYN_IDX", "SYN_TECH"):
            if idx_sym in tape:
                t = tape[idx_sym]
                lines.append(
                    f"  {idx_sym}: 5d={_fmt_pct(t.get('ret_5d'))} | 20d={_fmt_pct(t.get('ret_20d'))} | "
                    f"rvol20={_fmt_pct(t.get('rvol_20d'))} | trend={t.get('trend_regime')}"
                )

    lines.append("")
    lines.append("Return ONLY the JSON decision object.")
    return "\n".join(lines)


def strip_think(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    m = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
    if m is not None:
        cleaned = cleaned[m.end():]
    return cleaned.strip()


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_decision_schema(obj: Dict[str, Any]) -> Optional[str]:
    """Validate a parsed decision object against DECISION_JSON_SCHEMA contract rules.

    - Enforces `additionalProperties: False`.
    - Requires core contract fields (`vehicle`, `direction`, `conviction`, `thesis`)
      on EVERY decision (including `pass`).
    - Allows trade-only fields (`target_dte`, `long_delta`, `short_delta`, `horizon_days`,
      `stop_pct`) to be null or omitted when `vehicle == 'pass'`.
    - Rejects malformed/incomplete trade decisions (e.g. `conviction: 'high'` or missing
      trade parameters) BEFORE simulation/scoring so they fail closed as `parse_fail`.
    """
    allowed_keys = set(DECISION_JSON_SCHEMA["properties"].keys())
    unknown = sorted(set(obj.keys()) - allowed_keys)
    if unknown:
        return f"schema_unknown_properties:{','.join(unknown)}"

    raw_veh = obj.get("vehicle")
    if not isinstance(raw_veh, str) or not raw_veh.strip():
        return "missing_vehicle_field"
    veh = raw_veh.strip().lower()

    # Let explicitly forbidden short-premium/credit vehicles pass through to rule_violation
    # provided the object itself has valid JSON types (not malformed types like conviction='high').
    is_forbidden_veh = any(bad in veh for bad in FORBIDDEN_STRUCTURES)
    if not is_forbidden_veh and veh not in VALID_VEHICLES:
        return f"schema_invalid_vehicle:{veh}"

    raw_dir = obj.get("direction")
    if not isinstance(raw_dir, str) or raw_dir.strip().lower() not in ("bullish", "bearish", "neutral"):
        return "schema_missing_or_invalid_direction"

    conv = obj.get("conviction")
    if not _is_strict_int(conv) or not (1 <= conv <= 10):
        return "schema_missing_or_invalid_conviction"

    thesis = obj.get("thesis")
    if not isinstance(thesis, str):
        return "schema_missing_or_invalid_thesis"

    if "catalyst_exception" in obj and obj["catalyst_exception"] is not None:
        if not isinstance(obj["catalyst_exception"], bool):
            return "schema_invalid_catalyst_exception"

    # Type-check any provided non-null trade fields
    for int_field in ("target_dte", "horizon_days"):
        val = obj.get(int_field)
        if val is not None and not _is_strict_int(val):
            return f"schema_invalid_int_field:{int_field}"
    for num_field in ("long_delta", "short_delta", "stop_pct"):
        val = obj.get(num_field)
        if val is not None and not is_finite_number(val):
            return f"schema_invalid_number_field:{num_field}"

    if veh == "pass" or is_forbidden_veh:
        return None

    # Active trade required fields
    if obj.get("horizon_days") is None:
        return "schema_missing_horizon_days"
    h_val = int(obj["horizon_days"])
    if MAX_CATALYST_HORIZON_DAYS < h_val < DEFAULT_HORIZON_DAYS:
        return f"schema_forbidden_horizon_days_range:{h_val}"
    if obj.get("stop_pct") is None:
        return "schema_missing_stop_pct"
    if not (0.0 < float(obj["stop_pct"]) <= 1.0):
        return f"schema_out_of_range_stop_pct:{obj['stop_pct']}"

    if veh in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
        if obj.get("target_dte") is None:
            return "schema_missing_target_dte"
        if obj.get("long_delta") is None:
            return "schema_missing_long_delta"
        if not (0.0 < float(obj["long_delta"]) < 1.0):
            return f"schema_out_of_range_long_delta:{obj['long_delta']}"
    if veh in ("call_debit_spread", "put_debit_spread"):
        if obj.get("short_delta") is None:
            return "schema_missing_short_delta"
        if not (0.0 < float(obj["short_delta"]) < 1.0):
            return f"schema_out_of_range_short_delta:{obj['short_delta']}"

    return None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_decision_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Strictly parse and validate a canonical multi-vehicle JSON decision object.

    Rejects prose wrappers outside optional <think>...</think> and full-body
    markdown code fences, rejects duplicate JSON keys, and rejects NaN/Infinity.
    """
    text = strip_think(raw_text)
    if not text:
        return None, "empty_response"

    # Accept ONLY a markdown fence wrapping the entire remaining payload (no surrounding prose)
    fence = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else text.strip()

    # Reject any leading or trailing prose outside the JSON object
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None, "prose_wrapper_or_non_canonical_json"

    try:
        obj = strict_json_loads(candidate)
    except json.JSONDecodeError as e:
        return None, f"json_decode_error:{e.msg}"
    except ValueError as e:
        return None, str(e)

    if not isinstance(obj, dict):
        return None, "json_not_object"
    if has_non_finite(obj):
        return None, "non_finite_numeric_value"
    if "vehicle" not in obj or not isinstance(obj.get("vehicle"), str) or not obj["vehicle"].strip():
        return None, "missing_vehicle_field"
    schema_err = validate_decision_schema(obj)
    if schema_err is not None:
        return None, schema_err
    return obj, None


VALID_TERMINAL_FINISH_REASONS = frozenset({"stop", "eos"})
CONTENT_FILTER_FINISH_REASONS = frozenset({"content_filter", "content_filtered"})
# Immutable completed-model outcomes kept intact on crash-resume (prevents cherry-picking
# retries of parse_fail / truncated model failures while freezing passing rows!).
REUSABLE_ROW_STATUSES = frozenset({"ok", "pass", "rule_violation", "sim_fail", "parse_fail", "truncated"})
TRANSIENT_RETRY_ROW_STATUSES = frozenset({"call_err", "call_error", "timeout"})
NON_REUSABLE_ROW_STATUSES = frozenset({
    "call_err",
    "call_error",
    "model_mismatch",
    "content_filtered",
    "invalid_finish_reason",
    "error",
    "failed",
    "timeout",
})


def normalize_model_name(val: Any) -> Optional[str]:
    """Normalize benign surrounding whitespace on a model name without rewriting foreign IDs."""
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped if stripped else None


def normalize_finish_reason(val: Any) -> Optional[str]:
    """Normalize finish_reason string (lowercase + stripped), or None if absent/blank."""
    if not isinstance(val, str):
        return None
    stripped = val.strip().lower()
    return stripped if stripped else None


def is_reusable_row(rec: Dict[str, Any], expected_model: str) -> Tuple[bool, str]:
    """Return (True, 'ok') iff an existing JSONL row is safe & immutable to keep on crash-resume.

    Genuine model failures (`parse_fail` with terminal stop/eos and `truncated` with
    finish_reason='length') are preserved immutably so crash-resume NEVER cherry-picks
    retries of failing setups; only transient transport failures (`call_err`) and
    misattributed/corrupt rows are re-executed on incomplete crash-resume.
    """
    if not isinstance(rec, dict):
        return False, "row_not_dict"
    status = str(rec.get("status") or "").strip().lower()
    if not status or status in NON_REUSABLE_ROW_STATUSES or status not in REUSABLE_ROW_STATUSES:
        return False, f"non_reusable_status:{status or 'missing'}"
    resp_model = normalize_model_name(rec.get("response_model"))
    if resp_model is None:
        return False, "missing_response_model"
    if resp_model != expected_model:
        return False, f"response_model_mismatch:{resp_model!r}!={expected_model!r}"
    if "expected_model" in rec and rec.get("expected_model") is not None:
        row_exp = normalize_model_name(rec.get("expected_model"))
        if row_exp != expected_model:
            return False, f"expected_model_mismatch:{row_exp!r}!={expected_model!r}"
    finish_reason = normalize_finish_reason(rec.get("finish_reason"))
    if status == "truncated":
        if finish_reason != "length":
            return False, f"truncated_row_wrong_finish_reason:{finish_reason or 'missing'}"
        return True, "ok"
    if rec.get("error") not in (None, "", False) or rec.get("errors"):
        return False, "row_has_error_field"
    if finish_reason == "length":
        return False, "truncated_finish_reason_length"
    if finish_reason in CONTENT_FILTER_FINISH_REASONS:
        return False, f"content_filtered_finish_reason:{finish_reason}"
    if finish_reason not in VALID_TERMINAL_FINISH_REASONS:
        return False, f"invalid_finish_reason:{finish_reason or 'missing'}"
    return True, "ok"


def _write_json_atomic(path: str, payload: Any, *, allow_nan: bool = False) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=allow_nan)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _write_bytes_atomic(path: str, payload: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".bin", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _write_jsonl_atomic(path: str, rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def call_llm_with_reasoning(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    use_json_schema: bool = True,
    timeout: int = 900,
) -> Tuple[Optional[str], Optional[str], float, Optional[str], Optional[str], Optional[str]]:
    base = endpoint.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if use_json_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "options_alpha_v2_decision", "strict": True, "schema": DECISION_JSON_SCHEMA},
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency = time.time() - t0
        if not isinstance(body, dict):
            return None, "call_err:non_object_response", latency, None, None, None
        response_model = normalize_model_name(body.get("model"))
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) == 0 or not isinstance(choices[0], dict):
            return None, "call_err:missing_choices", latency, response_model, None, None
        choice0 = choices[0]
        finish_reason = normalize_finish_reason(choice0.get("finish_reason"))
        msg = choice0.get("message")
        if not isinstance(msg, dict):
            return None, "call_err:missing_message", latency, response_model, finish_reason, None
        content = msg.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            return None, "call_err:non_string_content", latency, response_model, finish_reason, None
        raw_reasoning = msg.get("reasoning_content")
        if raw_reasoning is None:
            raw_reasoning = msg.get("reasoning")
        reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) and raw_reasoning else None
        return content, None, latency, response_model, finish_reason, reasoning_content
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        return None, f"http_{e.code}:{err_body}", time.time() - t0, None, None, None
    except Exception as e:
        return None, f"call_err:{type(e).__name__}:{e}", time.time() - t0, None, None, None


def call_llm(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    use_json_schema: bool = True,
    timeout: int = 900,
) -> Tuple[Optional[str], Optional[str], float, Optional[str], Optional[str]]:
    content, err, latency, response_model, finish_reason, _ = call_llm_with_reasoning(
        endpoint=endpoint,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        use_json_schema=use_json_schema,
        timeout=timeout,
    )
    return content, err, latency, response_model, finish_reason


def evaluate_decision_record(
    setup: Dict[str, Any],
    decision: Dict[str, Any],
    cf_returns: Dict[str, Optional[float]],
    archive_root: str = DEFAULT_ARCHIVE_ROOT,
) -> Dict[str, Any]:
    """Simulate a parsed decision against real OPRA/stock_eod and package row for scoring."""
    sym = setup["ticker"]
    dt = setup["entry_date"]
    if is_blocklisted(sym):
        return {
            "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
            "status": "rule_violation", "detail": "blocklisted_ticker",
        }

    veh = str(decision.get("vehicle") or "").strip().lower()
    dirn = str(decision.get("direction") or "neutral").strip().lower()

    # Check forbidden short-premium / credit structures
    if any(bad in veh for bad in FORBIDDEN_STRUCTURES):
        return {
            "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
            "status": "rule_violation", "vehicle": veh, "direction": dirn,
            "detail": "forbidden_credit_or_short_premium_structure",
            "counterfactuals": cf_returns,
        }

    # Validate numeric fields are finite before coercion / simulation
    for fname in ("horizon_days", "target_dte", "long_delta", "short_delta", "stop_pct"):
        fval = decision.get(fname)
        if fval is not None and not is_finite_number(fval):
            return {
                "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
                "status": "rule_violation", "vehicle": veh, "direction": dirn,
                "detail": f"non_finite_or_invalid_param:{fname}",
                "counterfactuals": cf_returns,
            }

    conv_val = decision.get("conviction")
    if conv_val is not None and (not _is_strict_int(conv_val) or not (1 <= conv_val <= 10)):
        return {
            "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
            "status": "parse_fail", "vehicle": veh, "direction": dirn,
            "detail": f"invalid_conviction:{conv_val!r}",
            "counterfactuals": cf_returns,
        }

    expected_horizon = int(setup.get("horizon_days_default", DEFAULT_HORIZON_DAYS))
    horizon = int(decision.get("horizon_days") if decision.get("horizon_days") is not None else expected_horizon)
    target_dte = int(decision.get("target_dte") if decision.get("target_dte") is not None else DEFAULT_DOCTRINE_DTE)
    default_long_delta = 0.60 if veh in ("call_debit_spread", "put_debit_spread") else 0.55
    long_delta = float(decision.get("long_delta") if decision.get("long_delta") is not None else default_long_delta)
    short_delta = float(decision.get("short_delta") if decision.get("short_delta") is not None else 0.30)
    stop_pct = float(decision["stop_pct"]) if decision.get("stop_pct") is not None else None
    catalyst_exception = bool(decision.get("catalyst_exception", False))

    # Lock horizon_days == setup['horizon_days_default'] (21d) for ordinary active trades;
    # shorter (5..10d) allowed ONLY when catalyst_exception=True on defined-risk option vehicles;
    # NEVER > setup default (e.g. 42d) and NEVER on stock_1x/etf_2x.
    if veh != "pass":
        horizon_err: Optional[str] = None
        if veh == "stock_1x" and dirn not in ("bullish", "bearish"):
            horizon_err = f"stock_1x_requires_directional_stance:{dirn}"
        elif horizon < 5:
            horizon_err = f"horizon_below_minimum:{horizon}<5"
        elif horizon > expected_horizon:
            horizon_err = f"horizon_exceeds_setup_default:{horizon}>{expected_horizon}"
        elif catalyst_exception:
            if veh not in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
                horizon_err = f"catalyst_exception_options_only:{veh}"
            elif horizon > MAX_CATALYST_HORIZON_DAYS:
                horizon_err = f"catalyst_exception_horizon_too_long:{horizon}>{MAX_CATALYST_HORIZON_DAYS}"
        elif horizon != expected_horizon:
            horizon_err = f"horizon_locked_to_setup_default:{horizon}!={expected_horizon}"
        if horizon_err is not None:
            return {
                "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
                "sector": setup.get("sector"),
                "has_etf_2x": bool(setup.get("has_etf_2x")),
                "iv_rank_tercile": setup["option_surface"].get("iv_rank_tercile"),
                "trend_regime": setup["underlying"].get("trend_regime"),
                "vol_regime": setup["underlying"].get("vol_regime"),
                "status": "rule_violation",
                "vehicle": veh,
                "direction": dirn,
                "model_ret": None,
                "requested_target_dte": target_dte,
                "requested_long_delta": long_delta,
                "requested_short_delta": short_delta,
                "requested_horizon_days": horizon,
                "requested_stop_pct": stop_pct,
                "catalyst_exception": catalyst_exception,
                "detail": horizon_err,
                "counterfactuals": cf_returns,
            }

    # Post-parse DTE/horizon material eligibility enforcement for option structures
    if veh in ("long_call", "long_put", "call_debit_spread", "put_debit_spread"):
        dte_err = validate_option_dte_eligibility(
            target_dte, horizon, catalyst_exception=catalyst_exception
        )
        if dte_err is not None:
            return {
                "setup_id": setup["setup_id"], "ticker": sym, "entry_date": dt,
                "sector": setup.get("sector"),
                "has_etf_2x": bool(setup.get("has_etf_2x")),
                "iv_rank_tercile": setup["option_surface"].get("iv_rank_tercile"),
                "trend_regime": setup["underlying"].get("trend_regime"),
                "vol_regime": setup["underlying"].get("vol_regime"),
                "status": "rule_violation",
                "vehicle": veh,
                "direction": dirn,
                "model_ret": None,
                "requested_target_dte": target_dte,
                "requested_long_delta": long_delta,
                "requested_short_delta": short_delta,
                "requested_horizon_days": horizon,
                "requested_stop_pct": stop_pct,
                "catalyst_exception": catalyst_exception,
                "detail": dte_err,
                "counterfactuals": cf_returns,
            }

    sim = simulate_decision(
        symbol=sym,
        entry_date=dt,
        vehicle=veh,
        direction=dirn,
        target_dte=target_dte,
        long_delta=long_delta,
        short_delta=short_delta,
        horizon_days=horizon,
        stop_pct=stop_pct,
        enable_trail=True,
        archive_root=archive_root,
        catalyst_exception=catalyst_exception,
        enforce_dte_doctrine=True,
        expected_horizon_days=expected_horizon,
    )

    return {
        "setup_id": setup["setup_id"],
        "ticker": sym,
        "entry_date": dt,
        "execution_entry_date": sim.execution_entry_date,
        "exit_date": sim.exit_date,
        "sector": setup.get("sector"),
        "has_etf_2x": bool(setup.get("has_etf_2x")),
        "iv_rank_tercile": setup["option_surface"].get("iv_rank_tercile"),
        "trend_regime": setup["underlying"].get("trend_regime"),
        "vol_regime": setup["underlying"].get("vol_regime"),
        "status": sim.status,
        "vehicle": sim.vehicle,
        "direction": sim.direction,
        "model_ret": sim.ret,
        "exit_reason": sim.exit_reason,
        "entry_cost": sim.entry_cost,
        "exit_value": sim.exit_value,
        "entry_spread_pct": sim.entry_spread_pct,
        "dte_actual": sim.dte_actual,
        "requested_target_dte": target_dte,
        "requested_long_delta": long_delta,
        "requested_short_delta": short_delta,
        "requested_horizon_days": horizon,
        "requested_stop_pct": stop_pct,
        "catalyst_exception": catalyst_exception,
        "effective_stop_pct": sim.effective_stop_pct,
        "stop_clamped": sim.stop_clamped,
        "holding_days": sim.holding_days,
        "executed_symbol": sim.executed_symbol,
        "conviction": decision.get("conviction"),
        "thesis": decision.get("thesis"),
        "decision": {
            "vehicle": veh,
            "direction": dirn,
            "target_dte": target_dte,
            "long_delta": long_delta,
            "short_delta": short_delta,
            "horizon_days": horizon,
            "stop_pct": stop_pct,
            "catalyst_exception": catalyst_exception,
            "conviction": decision.get("conviction"),
        },
        "detail": sim.detail,
        "counterfactuals": cf_returns,
    }


def summarize_run(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for r in rows:
        st_key = str(r.get("status") or "unknown")
        counts[st_key] = counts.get(st_key, 0) + 1

    eligible = [r for r in rows if r.get("status") in ("ok", "pass") and r.get("model_ret") is not None]
    traded = [r for r in rows if r.get("status") == "ok" and r.get("model_ret") is not None]

    overall_risk = risk_metrics(
        [float(r["model_ret"]) for r in eligible],
        [r["entry_date"] for r in eligible],
    )
    traded_risk = risk_metrics(
        [float(r["model_ret"]) for r in traded],
        [r["entry_date"] for r in traded],
    )
    breakdown = vehicle_selection_breakdown(rows)

    # Headline alpha table vs all key baselines (full opportunity set including passes as 0%)
    alphas = breakdown.get("vehicle_selection_alpha", {})
    headline = {
        "n_evaluated": len(rows),
        "n_eligible": len(eligible),
        "n_traded": len(traded),
        "n_pass": counts.get("pass", 0),
        "n_parse_fail": counts.get("parse_fail", 0),
        "n_rule_violation": counts.get("rule_violation", 0),
        "n_sim_fail": counts.get("sim_fail", 0),
        "n_call_err": counts.get("call_err", 0),
        "n_model_mismatch": counts.get("model_mismatch", 0),
        "n_truncated": counts.get("truncated", 0),
        "n_content_filtered": counts.get("content_filtered", 0),
        "n_invalid_finish": counts.get("invalid_finish_reason", 0),
        "mean_ret_pct": overall_risk["mean_pct"],
        "median_ret_pct": overall_risk["median_pct"],
        "win_rate_pct": overall_risk["win_rate_pct"],
        "sharpe_per_trade": overall_risk["sharpe_per_trade"],
        "sortino_per_trade": overall_risk["sortino_per_trade"],
        "max_dd_date_portfolio_pct": overall_risk["max_dd_date_portfolio_pct"],
        "alpha_vs_stock_1x": alphas.get("alpha_vs_stock_1x"),
        "alpha_vs_trend_debit_spread_168dte": alphas.get("alpha_vs_trend_debit_spread_168dte"),
        "alpha_vs_etf_2x": alphas.get("alpha_vs_etf_2x"),
    }

    return {
        "meta": meta,
        "headline": headline,
        "status_counts": counts,
        "overall_risk": overall_risk,
        "traded_only_risk": traded_risk,
        "vehicle_selection": breakdown,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="options-alpha-bench v2.1 multi-vehicle OPRA + 2x ETF evaluator.",
        epilog=(
            "Default system prompt is intentionally vanilla; pass --system-prompt-file "
            "(or --system-prompt) to evaluate your own trading rules, risk constraints, or persona."
        ),
    )
    p.add_argument("--endpoint", default=None, help="OpenAI-compatible endpoint base URL (e.g. http://127.0.0.1:8000)")
    p.add_argument("--model", default=None, help="Served model name (e.g. gpt-4o-mini or local-model-id)")
    p.add_argument(
        "--system-prompt",
        default=None,
        help="Inline custom system prompt string overriding the vanilla default prompt",
    )
    p.add_argument(
        "--system-prompt-file",
        "--system",
        dest="system_prompt_file",
        default=None,
        help="Path to custom system prompt file overriding the vanilla default prompt (alias: --system)",
    )
    p.add_argument(
        "--setups",
        default=_default_setups_path(),
        help="Path to setups JSON (defaults to v2_real/data/v21_pit/setups_v2_real.json if present, else bundled fixtures/v21_synthetic/setups_v2_real.json)",
    )
    p.add_argument("--counterfactuals", default=None, help="Optional precomputed counterfactuals JSON")
    p.add_argument("--out", required=True, help="Output prefix (writes <out>_rows.jsonl and <out>_summary.json)")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=int, default=900, help="Per-call HTTP timeout in seconds")
    p.add_argument("--limit", type=int, default=0, help="Evaluate first N setups (0 = all)")
    p.add_argument("--no-json-schema", action="store_true", help="Disable OpenAI response_format json_schema")
    p.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Start a completely fresh run from scratch (discards prior rows/summary/meta; required to re-run a completed run)",
    )
    p.add_argument("--mechanical", choices=["regime_adaptive", "stock_1x", "trend_debit_spread", "always_pass"],
                   default=None, help="Run deterministic offline policy instead of calling an LLM")
    p.add_argument(
        "--archive-root",
        default=None,
        help=f"Path to ThetaData-format OPRA archive (defaults to ${ARCHIVE_ROOT_ENV_VAR}, bundled synthetic archive when running synthetic setups, or {DEFAULT_ARCHIVE_ROOT})",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent inference workers (default: 1; must be >= 1)",
    )
    args = p.parse_args()

    if args.concurrency < 1:
        p.error("--concurrency must be >= 1")
    if args.limit < 0:
        p.error("--limit must be >= 0")
    if args.system_prompt is not None and args.system_prompt_file is not None:
        p.error("Pass at most one of --system-prompt or --system-prompt-file/--system.")

    if not args.mechanical and (not args.endpoint or not normalize_model_name(args.model)):
        p.error("Provide --endpoint and a non-empty --model (or --mechanical for deterministic offline validation).")

    if not os.path.exists(args.setups):
        raise SystemExit(
            f"[bench_v2] Setups file not found: {args.setups!r}. "
            f"Pass --setups fixtures/v21_synthetic/setups_v2_real.json for the offline synthetic fixture, "
            f"or generate real setups from your OPRA archive via `python -m v2_real.gen_setups --archive-root <path>`."
        )

    if args.archive_root is None:
        env_root = os.environ.get(ARCHIVE_ROOT_ENV_VAR)
        if env_root:
            args.archive_root = resolve_archive_root(env_root)
        elif os.path.abspath(args.setups) == os.path.abspath(DEFAULT_SYNTHETIC_SETUPS_PATH):
            args.archive_root = os.path.abspath(DEFAULT_SYNTHETIC_ARCHIVE_ROOT)
        else:
            args.archive_root = resolve_archive_root(DEFAULT_ARCHIVE_ROOT)
    else:
        args.archive_root = resolve_archive_root(args.archive_root)

    with open(args.setups, "r") as f:
        setups: List[Dict[str, Any]] = json.load(f)
    if args.limit > 0:
        setups = setups[:args.limit]

    seen_input_sids: set[str] = set()
    for idx, setup in enumerate(setups):
        if not isinstance(setup, dict):
            raise SystemExit(f"[bench_v2] REFUSING TO RUN: setup at index {idx} is not a JSON object.")
        sid = setup.get("setup_id")
        if not isinstance(sid, str) or not sid.strip():
            raise SystemExit(f"[bench_v2] REFUSING TO RUN: setup at index {idx} missing valid setup_id.")
        if sid in seen_input_sids:
            raise SystemExit(f"[bench_v2] REFUSING TO RUN: duplicate setup_id in setups input: {sid!r}.")
        seen_input_sids.add(sid)

    cf_path = args.counterfactuals or os.path.join(os.path.dirname(os.path.abspath(args.setups)), "counterfactuals_v2_real.json")
    precomputed_cfs: Dict[str, Any] = {}
    if os.path.exists(cf_path):
        with open(cf_path, "r") as f:
            precomputed_cfs = json.load(f)

    system_prompt = DEFAULT_SYSTEM_PROMPT
    if args.system_prompt is not None:
        system_prompt = args.system_prompt
    elif args.system_prompt_file:
        with open(args.system_prompt_file, "r", encoding="utf-8") as f:
            system_prompt = f.read()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    rows_path = f"{args.out}_rows.jsonl"
    summary_path = f"{args.out}_summary.json"
    run_meta_path = f"{args.out}_run_meta.json"

    if args.force_overwrite:
        for stale_p in (rows_path, summary_path, run_meta_path):
            if os.path.exists(stale_p):
                os.unlink(stale_p)

    setups_abs = os.path.abspath(args.setups)
    setups_sha256 = _sha256_file(setups_abs)
    cf_sha256 = _sha256_file(cf_path) if os.path.exists(cf_path) else None
    sys_prompt_sha256 = _sha256_text(system_prompt)
    mode_str = f"mechanical:{args.mechanical}" if args.mechanical else "llm"
    model_str = args.model or mode_str
    expected_model = normalize_model_name(model_str) or model_str

    # Affirmative real OPRA evidence verification via sibling manifest
    manifest_path = os.path.join(os.path.dirname(setups_abs), "setups_v2_real.manifest.json")
    manifest_verified = False
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                m_obj = json.load(mf)
            m_files = m_obj.get("files") or {}
            m_setups_sha = (m_files.get("setups_v2_real.json") or {}).get("sha256")
            m_cf_sha = (m_files.get("counterfactuals_v2_real.json") or {}).get("sha256")
            if (
                m_setups_sha == setups_sha256
                and (m_cf_sha is None or m_cf_sha == cf_sha256)
                and bool(m_obj.get("archive_root"))
            ):
                manifest_verified = True
        except Exception:
            manifest_verified = False

    use_response_format = (not bool(args.no_json_schema)) if not args.mechanical else False
    response_format_mode = "json_schema" if use_response_format else "none"

    run_provenance: Dict[str, Any] = {
        "mode": mode_str,
        "mechanical": args.mechanical,
        "model": model_str,
        "expected_model": expected_model,
        "system_prompt_sha256": sys_prompt_sha256,
        "setups_sha256": setups_sha256,
        "counterfactuals_sha256": cf_sha256,
        "archive_root": os.path.abspath(args.archive_root),
        "temperature": float(args.temperature),
        "max_tokens": int(args.max_tokens),
        "limit": int(args.limit),
        "use_response_format": use_response_format,
        "response_format": response_format_mode,
    }

    def _provenance_matches(existing: Any) -> Tuple[bool, List[str]]:
        if not isinstance(existing, dict):
            return False, ["missing_run_provenance"]
        mismatches: List[str] = []
        for k in (
            "mode",
            "mechanical",
            "model",
            "system_prompt_sha256",
            "setups_sha256",
            "counterfactuals_sha256",
            "archive_root",
            "temperature",
            "max_tokens",
            "limit",
            "use_response_format",
            "response_format",
        ):
            if existing.get(k) != run_provenance.get(k):
                mismatches.append(f"{k}:{existing.get(k)}!={run_provenance.get(k)}")
        if "expected_model" in existing and existing.get("expected_model") is not None:
            if normalize_model_name(existing.get("expected_model")) != expected_model:
                mismatches.append(f"expected_model:{existing.get('expected_model')}!={expected_model}")
        return len(mismatches) == 0, mismatches

    def _is_valid_sha256_hex(val: Any) -> bool:
        return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val.lower())

    def _build_run_meta(
        rows_list: List[Dict[str, Any]],
        rows_sha: Optional[str],
        *,
        pending_rows_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        obs_models = sorted({
            rm
            for r in rows_list
            if (rm := normalize_model_name(r.get("response_model"))) is not None
        })
        meta_obj = dict(run_provenance)
        meta_obj["expected_setups"] = len(setups)
        meta_obj["n_setups_requested"] = len(setups)
        meta_obj["observed_response_models"] = obs_models
        meta_obj["rows_sha256"] = rows_sha
        meta_obj["n_rows_persisted"] = len(rows_list)
        if pending_rows_sha is not None:
            meta_obj["pending_rows_sha256"] = pending_rows_sha
        return meta_obj

    def _commit_rewritten_bytes_atomic(
        new_bytes: bytes,
        new_rows_for_meta: List[Dict[str, Any]],
        prev_rows_for_meta: List[Dict[str, Any]],
        prev_rows_sha: str,
    ) -> str:
        """Crash-safe two-phase atomic rewrite of rows_path + run_meta.json.

        1. Stage and fsync the rewritten bytes to a temp file in the target dir.
        2. Atomically record pending_rows_sha256 in run_meta.json (preserving
           the prior committed rows_sha256) BEFORE replacing rows_path.
        3. Atomically replace rows_path with the staged file.
        4. Atomically update run_meta.json with rows_sha256 = staged_sha256 and
           clear pending_rows_sha256.
        """
        staged_sha = hashlib.sha256(new_bytes).hexdigest()
        parent = os.path.dirname(os.path.abspath(rows_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_rows_path = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=parent)
        replaced = False
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(new_bytes)
                f.flush()
                os.fsync(f.fileno())
            _write_json_atomic(
                run_meta_path,
                _build_run_meta(prev_rows_for_meta, prev_rows_sha, pending_rows_sha=staged_sha),
            )
            os.replace(tmp_rows_path, rows_path)
            replaced = True
        except Exception:
            if not replaced:
                try:
                    os.unlink(tmp_rows_path)
                except OSError:
                    pass
            raise
        _write_json_atomic(run_meta_path, _build_run_meta(new_rows_for_meta, staged_sha))
        return staged_sha

    def _commit_rewritten_rows_atomic(
        new_rows: List[Dict[str, Any]],
        prev_rows: List[Dict[str, Any]],
        prev_rows_sha: str,
    ) -> str:
        payload_bytes = "".join(json.dumps(r, allow_nan=False) + "\n" for r in new_rows).encode("utf-8")
        return _commit_rewritten_bytes_atomic(payload_bytes, new_rows, prev_rows, prev_rows_sha)

    EMPTY_ROWS_SHA256 = hashlib.sha256(b"").hexdigest()

    def _find_verified_line_aligned_prefix(path: str, expected_sha256: str) -> Optional[int]:
        """Return byte length of a line-aligned prefix of `path` whose SHA-256 equals
        `expected_sha256` AND whose trailing bytes consist strictly of 1+ complete,
        valid JSON object line(s) (interrupted metadata-write crash recovery).
        Returns None on any offline tamper or corrupt trailing bytes."""
        with open(path, "rb") as f:
            raw = f.read()
        if not raw:
            return None
        target = expected_sha256.lower()
        h = hashlib.sha256()
        matched_offset: Optional[int] = None
        if h.hexdigest() == target:
            matched_offset = 0
        offset = 0
        while matched_offset is None and offset < len(raw):
            nl = raw.find(b"\n", offset)
            if nl == -1:
                break
            chunk = raw[offset : nl + 1]
            h.update(chunk)
            offset = nl + 1
            if offset < len(raw) and h.hexdigest() == target:
                matched_offset = offset
        if matched_offset is None:
            return None
        tail = raw[matched_offset:]
        if not tail or not tail.endswith(b"\n"):
            return None
        try:
            tail_text = tail.decode("utf-8")
        except UnicodeDecodeError:
            return None
        tail_lines = tail_text.splitlines()
        if not tail_lines:
            return None
        for line in tail_lines:
            if not line.strip():
                return None
            try:
                obj = strict_json_loads(line)
            except Exception:
                return None
            if not isinstance(obj, dict) or not isinstance(obj.get("setup_id"), str) or not obj["setup_id"].strip():
                return None
        return matched_offset

    valid_setup_ids = {s["setup_id"] for s in setups}
    setup_order_ids = [s["setup_id"] for s in setups]
    setup_index = {sid: i for i, sid in enumerate(setup_order_ids)}

    # Strict Resume Provenance & Digest Binding: reject mismatches and offline
    # row edits fail-closed, recover cleanly from interrupted metadata writes
    # when a verified line-aligned prefix matches run_meta["rows_sha256"], and
    # never reuse error/mismatched/truncated/filtered/unattributed/non-terminal rows!
    done_rows: Dict[str, Dict[str, Any]] = {}
    persisted_ids: List[str] = []
    if os.path.exists(rows_path) and os.path.getsize(rows_path) > 0:
        if not os.path.exists(run_meta_path):
            raise SystemExit(
                f"[bench_v2] REFUSING TO RESUME {rows_path}: missing companion run metadata "
                f"{run_meta_path} (cannot verify model/prompt/setups/mechanical provenance)."
            )
        try:
            with open(run_meta_path, "r", encoding="utf-8") as mf:
                existing_meta = strict_json_loads(mf.read())
        except Exception as exc:
            raise SystemExit(
                f"[bench_v2] REFUSING TO RESUME {rows_path}: unreadable companion run_meta "
                f"{run_meta_path} ({exc})."
            )
        ok_meta, meta_mismatches = _provenance_matches(existing_meta)
        if not ok_meta:
            raise SystemExit(
                f"[bench_v2] REFUSING TO RESUME {rows_path}: companion run_meta provenance mismatch "
                f"({'; '.join(meta_mismatches)})."
            )
        if "expected_setups" in existing_meta and existing_meta.get("expected_setups") is not None:
            raw_expected_setups = existing_meta["expected_setups"]
            if type(raw_expected_setups) is not int or isinstance(raw_expected_setups, bool) or raw_expected_setups != len(setups):
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: companion run_meta expected_setups mismatch "
                    f"(expected_setups={raw_expected_setups!r}!={len(setups)})."
                )

        summary_exists = os.path.exists(summary_path)
        summary_rows_sha: Optional[str] = None
        if summary_exists:
            try:
                with open(summary_path, "r", encoding="utf-8") as sf:
                    existing_summary = json.load(sf)
            except Exception as exc:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: corrupt or unreadable companion summary "
                    f"{summary_path} ({exc}). Quarantine or delete corrupted output first."
                )
            if not isinstance(existing_summary, dict):
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: companion summary {summary_path} is not a JSON object."
                )
            top_s_sha = existing_summary.get("rows_sha256")
            meta_s_obj = existing_summary.get("meta")
            meta_s_sha = meta_s_obj.get("rows_sha256") if isinstance(meta_s_obj, dict) else None
            if top_s_sha is not None and not _is_valid_sha256_hex(top_s_sha):
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: invalid summary rows_sha256 ({top_s_sha!r})."
                )
            if meta_s_sha is not None and not _is_valid_sha256_hex(meta_s_sha):
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: invalid summary.meta rows_sha256 ({meta_s_sha!r})."
                )
            if top_s_sha is not None and meta_s_sha is not None and top_s_sha.lower() != meta_s_sha.lower():
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: conflicting summary rows_sha256 "
                    f"({top_s_sha!r} != {meta_s_sha!r})."
                )
            raw_sum_sha = top_s_sha if top_s_sha is not None else meta_s_sha
            if raw_sum_sha is not None:
                summary_rows_sha = raw_sum_sha.lower()

        actual_rows_sha256 = _sha256_file(rows_path)
        recorded_rows_sha256 = existing_meta.get("rows_sha256")

        if summary_rows_sha is not None and summary_rows_sha != actual_rows_sha256:
            raise SystemExit(
                f"[bench_v2] REFUSING TO RESUME {rows_path}: summary rows_sha256 mismatch "
                f"(recorded={summary_rows_sha!r}, actual={actual_rows_sha256!r}). "
                f"Row file was modified outside bench_v2; quarantine or delete tampered output first."
            )

        if recorded_rows_sha256 is None or not _is_valid_sha256_hex(recorded_rows_sha256):
            raise SystemExit(
                f"[bench_v2] REFUSING TO RESUME {rows_path}: missing or invalid rows_sha256 in "
                f"{run_meta_path} (recorded={recorded_rows_sha256!r}). "
                f"Cannot verify row file integrity; quarantine or delete unverified output first."
            )

        recorded_rows_sha256 = recorded_rows_sha256.lower()
        pending_rows_sha256 = existing_meta.get("pending_rows_sha256")
        promoted_pending_sha = False
        if recorded_rows_sha256 != actual_rows_sha256:
            if (
                not summary_exists
                and _is_valid_sha256_hex(pending_rows_sha256)
                and pending_rows_sha256.lower() == actual_rows_sha256
            ):
                recorded_rows_sha256 = actual_rows_sha256
                promoted_pending_sha = True
                print(
                    f"[bench_v2] Recovered interrupted rewrite on {rows_path}: "
                    f"promoted verified pending_rows_sha256={actual_rows_sha256[:12]}.",
                    flush=True,
                )
            elif not summary_exists:
                prefix_len = _find_verified_line_aligned_prefix(rows_path, recorded_rows_sha256)
                if prefix_len is not None:
                    with open(rows_path, "rb") as rf:
                        prefix_bytes = rf.read(prefix_len)
                    _write_bytes_atomic(rows_path, prefix_bytes)
                    actual_rows_sha256 = _sha256_file(rows_path)
                    print(
                        f"[bench_v2] Recovered interrupted metadata write on {rows_path}: "
                        f"rolled back to verified prefix ({prefix_len} bytes, sha256={actual_rows_sha256[:12]}).",
                        flush=True,
                    )
            if recorded_rows_sha256 != actual_rows_sha256:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: rows_sha256 mismatch "
                    f"(recorded={recorded_rows_sha256!r}, actual={actual_rows_sha256!r}). "
                    f"Row file was modified outside bench_v2; quarantine or delete tampered output first."
                )

        if os.path.getsize(rows_path) > 0:
            existing_rows, integrity = load_rows_audited(rows_path, allow_tail_truncated=False)
            if not integrity["clean"]:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: integrity failure "
                    f"(malformed={integrity['n_malformed_lines']}, duplicates={integrity['n_duplicate_ids']}, "
                    f"non_finite={integrity['n_non_finite_rows']}). Quarantine or delete corrupted output first."
                )
        else:
            existing_rows = []

        # Refuse to resume/overwrite an already-completed run (summary.json exists with
        # n_total == len(setups) and no transient call_err transport failures) unless explicit
        # --force-overwrite was requested (which wipes & restarts completely fresh).
        has_transient_transport_err = any(
            str(r.get("status") or "").strip().lower() in TRANSIENT_RETRY_ROW_STATUSES
            for r in existing_rows
        )
        if summary_exists and len(existing_rows) == len(setups) and not has_transient_transport_err:
            raise SystemExit(
                f"[bench_v2] REFUSING TO OVERWRITE COMPLETED RUN {rows_path}: "
                f"{summary_path} already exists with {len(existing_rows)}/{len(setups)} rows completed. "
                f"Pass --force-overwrite to discard prior outputs and start a completely fresh run "
                f"(cherry-picking retries on completed runs are forbidden)."
            )

        reusable_rows_in_order: List[Dict[str, Any]] = []
        dropped_rows = 0
        for rec in existing_rows:
            if rec.get("setup_id") not in valid_setup_ids:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: row `{rec.get('setup_id')}` "
                    f"is not in the requested setups feed."
                )
            ok_row, row_mismatches = _provenance_matches(rec.get("run_provenance"))
            if not ok_row:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: row `{rec.get('setup_id')}` "
                    f"provenance mismatch ({'; '.join(row_mismatches)})."
                )
            can_reuse, _ = is_reusable_row(rec, expected_model)
            if can_reuse:
                done_rows[rec["setup_id"]] = rec
                reusable_rows_in_order.append(rec)
            else:
                dropped_rows += 1

        reusable_rows_in_order.sort(key=lambda r: setup_index[r["setup_id"]])
        persisted_ids = [r["setup_id"] for r in reusable_rows_in_order]
        needs_order_rewrite = [r["setup_id"] for r in existing_rows] != persisted_ids
        if dropped_rows > 0 or needs_order_rewrite:
            if os.path.exists(summary_path):
                try:
                    os.unlink(summary_path)
                except OSError:
                    pass
            _commit_rewritten_rows_atomic(reusable_rows_in_order, existing_rows, actual_rows_sha256)
            print(
                f"[bench_v2] Resuming (provenance verified): {len(done_rows)}/{len(setups)} reusable; "
                f"re-running {dropped_rows} non-reusable row(s).",
                flush=True,
            )
        else:
            if promoted_pending_sha or existing_meta.get("pending_rows_sha256") is not None:
                _write_json_atomic(run_meta_path, _build_run_meta(reusable_rows_in_order, actual_rows_sha256))
            print(f"[bench_v2] Resuming (provenance verified): {len(done_rows)}/{len(setups)} already completed.", flush=True)
    else:
        if os.path.exists(rows_path) and os.path.getsize(rows_path) == 0 and os.path.exists(run_meta_path):
            try:
                with open(run_meta_path, "r", encoding="utf-8") as mf:
                    empty_meta = strict_json_loads(mf.read())
            except Exception as exc:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: unreadable companion run_meta "
                    f"{run_meta_path} ({exc})."
                )
            ok_meta, meta_mismatches = _provenance_matches(empty_meta)
            if not ok_meta:
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: companion run_meta provenance mismatch "
                    f"({'; '.join(meta_mismatches)})."
                )
            em_sha = empty_meta.get("rows_sha256")
            em_pending = empty_meta.get("pending_rows_sha256")
            em_matches_committed = _is_valid_sha256_hex(em_sha) and em_sha.lower() == EMPTY_ROWS_SHA256
            em_matches_pending = (
                not os.path.exists(summary_path)
                and _is_valid_sha256_hex(em_pending)
                and em_pending.lower() == EMPTY_ROWS_SHA256
            )
            if not (em_matches_committed or em_matches_pending):
                raise SystemExit(
                    f"[bench_v2] REFUSING TO RESUME {rows_path}: empty row file does not match recorded "
                    f"rows_sha256={em_sha!r}."
                )
        _write_json_atomic(run_meta_path, _build_run_meta([], EMPTY_ROWS_SHA256))

    def _evaluate_one_setup(setup: Dict[str, Any]) -> Dict[str, Any]:
        sid = setup["setup_id"]
        if sid in precomputed_cfs:
            cf_returns = precomputed_cfs[sid]["returns"]
        else:
            cf_returns = compute_counterfactuals(
                setup["ticker"], setup["entry_date"],
                trend_regime=setup["underlying"]["trend_regime"],
                horizon_days=setup.get("horizon_days_default", DEFAULT_HORIZON_DAYS),
                archive_root=args.archive_root,
            )["returns"]

        reasoning_content: Optional[str] = None
        if args.mechanical:
            dec = mechanical_policy_decision(args.mechanical, setup)
            row = evaluate_decision_record(setup, dec, cf_returns, archive_root=args.archive_root)
            row["latency_sec"] = 0.0
            response_model: Optional[str] = expected_model
            finish_reason: Optional[str] = "stop"
        else:
            prompt = build_user_prompt(setup)
            raw, err, lat, response_model, finish_reason, reasoning_content = call_llm_with_reasoning(
                args.endpoint, args.model, system_prompt, prompt,
                max_tokens=args.max_tokens, temperature=args.temperature,
                use_json_schema=not args.no_json_schema,
                timeout=args.timeout,
            )
            if err:
                row = {
                    "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                    "status": "call_err", "detail": err, "latency_sec": round(lat, 3),
                    "counterfactuals": cf_returns,
                }
            elif response_model is None or response_model != expected_model:
                mismatch_reason = (
                    f"missing_response_model:expected={expected_model!r}"
                    if response_model is None
                    else f"response_model_mismatch:expected={expected_model!r},got={response_model!r}"
                )
                row = {
                    "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                    "status": "model_mismatch", "detail": mismatch_reason, "error": mismatch_reason,
                    "raw_head": (raw or "")[:400], "latency_sec": round(lat, 3),
                    "counterfactuals": cf_returns,
                }
            elif finish_reason == "length":
                trunc_reason = "response_truncated:finish_reason=length"
                row = {
                    "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                    "status": "truncated", "detail": trunc_reason, "error": trunc_reason,
                    "raw_head": (raw or "")[:400], "latency_sec": round(lat, 3),
                    "counterfactuals": cf_returns,
                }
            elif finish_reason in CONTENT_FILTER_FINISH_REASONS:
                cf_reason = f"response_content_filtered:finish_reason={finish_reason}"
                row = {
                    "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                    "status": "content_filtered", "detail": cf_reason, "error": cf_reason,
                    "raw_head": (raw or "")[:400], "latency_sec": round(lat, 3),
                    "counterfactuals": cf_returns,
                }
            elif finish_reason not in VALID_TERMINAL_FINISH_REASONS:
                inv_reason = f"invalid_finish_reason:finish_reason={finish_reason or 'missing'}"
                row = {
                    "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                    "status": "invalid_finish_reason", "detail": inv_reason, "error": inv_reason,
                    "raw_head": (raw or "")[:400], "latency_sec": round(lat, 3),
                    "counterfactuals": cf_returns,
                }
            else:
                dec, perr = parse_decision_json(raw or "")
                if perr or dec is None:
                    row = {
                        "setup_id": sid, "ticker": setup["ticker"], "entry_date": setup["entry_date"],
                        "status": "parse_fail", "detail": perr, "raw_head": (raw or "")[:400],
                        "latency_sec": round(lat, 3), "counterfactuals": cf_returns,
                    }
                else:
                    row = evaluate_decision_record(setup, dec, cf_returns, archive_root=args.archive_root)
                    row["latency_sec"] = round(lat, 3)

        if reasoning_content is not None:
            row["reasoning_chars"] = len(reasoning_content)
            row["reasoning_head"] = reasoning_content[:400]
        row["expected_model"] = expected_model
        row["response_model"] = response_model
        row["finish_reason"] = finish_reason
        row["run_provenance"] = dict(run_provenance)
        return row

    pending_setups: List[Dict[str, Any]] = []
    seen_pending: set[str] = set()
    for setup in setups:
        sid = setup["setup_id"]
        if sid in done_rows or sid in seen_pending:
            continue
        seen_pending.add(sid)
        pending_setups.append(setup)

    t0 = time.time()
    total_setups = len(setups)
    completed_count = len(done_rows)
    if pending_setups:
        # Remove any stale summary.json before mutating rows_path so an interrupted
        # resume never leaves a contradictory completed summary behind.
        if os.path.exists(summary_path):
            try:
                os.unlink(summary_path)
            except OSError:
                pass

        # Guard against missing trailing newline on an existing rows_path before appending.
        if os.path.exists(rows_path) and os.path.getsize(rows_path) > 0:
            with open(rows_path, "rb") as chk_f:
                chk_f.seek(-1, os.SEEK_END)
                last_byte = chk_f.read(1)
            if last_byte != b"\n":
                with open(rows_path, "rb") as rd_f:
                    raw_existing = rd_f.read()
                prev_existing_sha = hashlib.sha256(raw_existing).hexdigest()
                current_existing = [done_rows[sid] for sid in persisted_ids if sid in done_rows]
                _commit_rewritten_bytes_atomic(
                    raw_existing + b"\n",
                    current_existing,
                    current_existing,
                    prev_existing_sha,
                )

        def _recompute_hasher() -> Any:
            h = hashlib.sha256()
            if os.path.exists(rows_path):
                with open(rows_path, "rb") as ef:
                    for chunk in iter(lambda: ef.read(65536), b""):
                        h.update(chunk)
            return h

        rows_hasher = _recompute_hasher()
        out_f: Any = None

        def _ensure_append_handle() -> Any:
            nonlocal out_f
            if out_f is None:
                out_f = open(rows_path, "ab")
            return out_f

        def _close_append_handle() -> None:
            nonlocal out_f
            if out_f is not None:
                out_f.close()
                out_f = None

        try:
            def _commit_ready_rows(ready_rows: List[Dict[str, Any]]) -> None:
                nonlocal completed_count, persisted_ids, rows_hasher
                if not ready_rows:
                    return
                for row in ready_rows:
                    done_rows[row["setup_id"]] = row
                    completed_count += 1
                    if completed_count % 100 == 0 or completed_count == total_setups:
                        print(
                            f"[bench_v2] {completed_count}/{total_setups} done ({time.time() - t0:.1f}s)",
                            flush=True,
                        )

                # If existing persisted_ids is strictly a contiguous input-order prefix of setups
                # AND the new batch extends that contiguous prefix directly, append in O(1).
                # Otherwise (a non-prefix hole was filled), atomically rewrite rows_path in exact
                # sorted input order so disk rows are NEVER out-of-order mid-run!
                batch_ids = [r["setup_id"] for r in ready_rows]
                prefix_len = len(persisted_ids)
                can_fast_append = (
                    persisted_ids == setup_order_ids[:prefix_len]
                    and batch_ids == setup_order_ids[prefix_len : prefix_len + len(batch_ids)]
                )
                if can_fast_append:
                    fh = _ensure_append_handle()
                    for row in ready_rows:
                        line_bytes = (json.dumps(row, allow_nan=False) + "\n").encode("utf-8")
                        fh.write(line_bytes)
                        rows_hasher.update(line_bytes)
                        persisted_ids.append(row["setup_id"])
                    fh.flush()
                    os.fsync(fh.fileno())
                    current_rows = [done_rows[sid] for sid in persisted_ids if sid in done_rows]
                    _write_json_atomic(run_meta_path, _build_run_meta(current_rows, rows_hasher.hexdigest()))
                else:
                    _close_append_handle()
                    prev_rows_snapshot = [done_rows[sid] for sid in persisted_ids if sid in done_rows]
                    prev_sha_snapshot = rows_hasher.hexdigest()
                    ordered_so_far = [done_rows[sid] for sid in setup_order_ids if sid in done_rows]
                    _commit_rewritten_rows_atomic(ordered_so_far, prev_rows_snapshot, prev_sha_snapshot)
                    persisted_ids = [r["setup_id"] for r in ordered_so_far]
                    rows_hasher = _recompute_hasher()

            if args.concurrency == 1:
                for setup in pending_setups:
                    _commit_ready_rows([_evaluate_one_setup(setup)])
            else:
                completed_by_idx: Dict[int, Dict[str, Any]] = {}
                next_idx_to_write = 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                    future_to_idx = {
                        executor.submit(_evaluate_one_setup, setup): idx
                        for idx, setup in enumerate(pending_setups)
                    }
                    for fut in concurrent.futures.as_completed(future_to_idx):
                        idx = future_to_idx[fut]
                        completed_by_idx[idx] = fut.result()
                        ready_batch: List[Dict[str, Any]] = []
                        while next_idx_to_write in completed_by_idx:
                            ready_batch.append(completed_by_idx.pop(next_idx_to_write))
                            next_idx_to_write += 1
                        if ready_batch:
                            _commit_ready_rows(ready_batch)
        finally:
            _close_append_handle()

    ordered_rows = [done_rows[s["setup_id"]] for s in setups if s["setup_id"] in done_rows]
    expected_ordered_ids = [r["setup_id"] for r in ordered_rows]
    if ordered_rows and persisted_ids != expected_ordered_ids:
        prev_rows_final = [done_rows[sid] for sid in persisted_ids if sid in done_rows]
        prev_sha_final = _sha256_file(rows_path) if os.path.exists(rows_path) else EMPTY_ROWS_SHA256
        final_rows_sha256 = _commit_rewritten_rows_atomic(ordered_rows, prev_rows_final, prev_sha_final)
        updated_run_meta = _build_run_meta(ordered_rows, final_rows_sha256)
    else:
        final_rows_sha256 = _sha256_file(rows_path) if os.path.exists(rows_path) else EMPTY_ROWS_SHA256
        updated_run_meta = _build_run_meta(ordered_rows, final_rows_sha256)
        _write_json_atomic(run_meta_path, updated_run_meta)
    observed_response_models = updated_run_meta["observed_response_models"]

    real_opra_evidence = bool(manifest_verified and os.path.isdir(args.archive_root))
    meta = {
        "benchmark": "options_alpha_bench_v2_real",
        "mode": mode_str,
        "mechanical": args.mechanical,
        "model": model_str,
        "expected_model": expected_model,
        "observed_response_models": observed_response_models,
        "endpoint": args.endpoint,
        "temperature": float(args.temperature),
        "max_tokens": int(args.max_tokens),
        "use_response_format": use_response_format,
        "response_format": response_format_mode,
        "setups_path": setups_abs,
        "setups_sha256": setups_sha256,
        "rows_sha256": final_rows_sha256,
        "counterfactuals_sha256": cf_sha256,
        "system_prompt_sha256": sys_prompt_sha256,
        "archive_root": os.path.abspath(args.archive_root),
        "manifest_verified": manifest_verified,
        "real_opra_evidence": real_opra_evidence,
        "promotion_scoring_authority": "scorer_v21.py",
        "expected_setups": len(setups),
        "n_setups_requested": len(setups),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary = summarize_run(ordered_rows, meta)
    summary["real_opra_evidence"] = real_opra_evidence
    summary["setups_sha256"] = setups_sha256
    summary["rows_sha256"] = final_rows_sha256
    summary["expected_setups"] = len(setups)
    summary["counterfactuals_sha256"] = cf_sha256
    summary["methodology"] = {
        "mode": mode_str,
        "real_opra_evidence": real_opra_evidence,
        "synthetic_benchmark": not real_opra_evidence,
        "promotion_scoring_authority": "scorer_v21.py",
    }
    _write_json_atomic(summary_path, summary, allow_nan=False)

    hl = summary["headline"]
    print(
        f"[bench_v2] COMPLETE: mean={hl['mean_ret_pct']}% median={hl['median_ret_pct']}% "
        f"win={hl['win_rate_pct']}% sortino={hl['sortino_per_trade']} "
        f"maxDD={hl['max_dd_date_portfolio_pct']}% | summary -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
