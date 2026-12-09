#!/usr/bin/env python3
"""Unit and integration tests for options-alpha-bench v2 response attribution, truncation, resume, and concurrency."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from v2_real import bench_v2  # noqa: E402
from v2_real.baselines_v21 import load_rows_audited  # noqa: E402


VALID_PASS_JSON = json.dumps({
    "vehicle": "pass",
    "direction": "neutral",
    "target_dte": 168,
    "long_delta": 0.60,
    "short_delta": 0.30,
    "horizon_days": 21,
    "stop_pct": 0.30,
    "conviction": 3,
    "thesis": "Choppy tape; remain in cash.",
})


def _make_setup(setup_id: str = "NVDA_2025-06-06", ticker: str = "NVDA", entry_date: str = "2025-06-06") -> Dict[str, Any]:
    return {
        "setup_id": setup_id,
        "ticker": ticker,
        "entry_date": entry_date,
        "sector": "semis",
        "is_etf": False,
        "horizon_days_default": 21,
        "has_etf_2x": True,
        "etf_2x_symbol": "NVDL",
        "underlying": {
            "close": 140.0,
            "ret_5d": 0.01,
            "ret_20d": 0.05,
            "ret_60d": 0.12,
            "rvol_20d": 0.35,
            "rvol_60d": 0.40,
            "vol_regime": "mid",
            "price_vs_sma20_pct": 2.0,
            "price_vs_sma50_pct": 5.0,
            "price_vs_sma200_pct": 10.0,
            "trend_regime": "uptrend",
            "rsi14": 55.0,
            "dd_from_60d_high_pct": -3.0,
        },
        "option_surface": {
            "iv_30d": 0.45,
            "iv_90d": 0.42,
            "iv_180d": 0.40,
            "term_structure_slope": 0.05,
            "skew_25d": 0.04,
            "iv_rank_252d": 40.0,
            "iv_rank_tercile": "mid",
            "median_atm_spread_pct": 1.2,
            "n_liquid_atm_contracts": 12,
        },
        "etf_2x_context": {
            "has_etf_2x": True,
            "etf_2x_symbol": "NVDL",
            "etf_2x_close": 50.0,
            "etf_2x_ret_20d": 0.09,
            "etf_2x_rvol_20d": 0.70,
            "vol_drag_diff_20d": -0.01,
            "vol_drag_ratio_20d": 1.8,
        },
        "broad_tape": {},
    }


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _MockLLMServer:
    """Ephemeral local OpenAI-compatible HTTP server with concurrency instrumentation."""

    def __init__(self, handler_fn: Callable[[Dict[str, Any], int], Tuple[int, Dict[str, Any]]]) -> None:
        self.handler_fn = handler_fn
        self.lock = threading.Lock()
        self.call_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.requests: List[Dict[str, Any]] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req_json = json.loads(raw)
                with parent.lock:
                    parent.call_count += 1
                    idx = parent.call_count
                    parent.requests.append(req_json)
                    parent.in_flight += 1
                    if parent.in_flight > parent.max_in_flight:
                        parent.max_in_flight = parent.in_flight
                try:
                    code, payload = parent.handler_fn(req_json, idx)
                finally:
                    with parent.lock:
                        parent.in_flight -= 1
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockLLMServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


class TestBenchV2IdentityAndConcurrency(unittest.TestCase):
    def _write_fixture_files(
        self,
        tmpdir: str,
        setups: List[Dict[str, Any]],
    ) -> Tuple[str, str, str]:
        setups_path = os.path.join(tmpdir, "setups_fixture.json")
        cf_path = os.path.join(tmpdir, "counterfactuals_v2_real.json")
        out_prefix = os.path.join(tmpdir, "eval_run")
        with open(setups_path, "w", encoding="utf-8") as f:
            json.dump(setups, f)
        cfs = {
            s["setup_id"]: {"returns": {"stock_1x": 0.04, "pass": 0.0}}
            for s in setups
        }
        with open(cf_path, "w", encoding="utf-8") as f:
            json.dump(cfs, f)
        return setups_path, cf_path, out_prefix

    def _run_bench(
        self,
        endpoint: str,
        model: str,
        setups_path: str,
        cf_path: str,
        out_prefix: str,
        extra_args: Optional[List[str]] = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            bench_v2.__file__,
            "--endpoint", endpoint,
            "--model", model,
            "--setups", setups_path,
            "--counterfactuals", cf_path,
            "--out", out_prefix,
            "--archive-root", os.path.join(os.path.dirname(out_prefix), "no_archive"),
        ]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    def test_valid_matching_model_pass_and_native_resume_preserves_digest(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-ok",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            rows_path = f"{out_prefix}_rows.jsonl"
            summary_path = f"{out_prefix}_summary.json"
            meta_path = f"{out_prefix}_run_meta.json"

            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["status"], "pass")
            self.assertEqual(row["model_ret"], 0.0)
            self.assertEqual(row["expected_model"], model_id)
            self.assertEqual(row["response_model"], model_id)
            self.assertEqual(row["finish_reason"], "stop")

            with open(meta_path, "r", encoding="utf-8") as f:
                run_meta = json.load(f)
            self.assertEqual(run_meta["expected_model"], model_id)
            self.assertEqual(run_meta["observed_response_models"], [model_id])

            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["headline"]["n_eligible"], 1)
            self.assertEqual(summary["headline"]["n_pass"], 1)
            self.assertEqual(summary["headline"]["n_model_mismatch"], 0)
            self.assertEqual(summary["headline"]["n_truncated"], 0)
            self.assertEqual(summary["meta"]["expected_model"], model_id)
            self.assertEqual(summary["meta"]["observed_response_models"], [model_id])

            # Re-running over an already-completed run MUST refuse without --force-overwrite (0 calls, digest intact).
            rows_sha_before = _sha256_file(rows_path)
            p2 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p2.returncode, 0, "Completed run must refuse overwrite without --force-overwrite")
            self.assertIn("REFUSING TO OVERWRITE COMPLETED RUN", p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 1)
            self.assertEqual(_sha256_file(rows_path), rows_sha_before)

            # Crash-resume (without summary.json) over a valid attributed prefix makes 0 calls & preserves digest.
            os.unlink(summary_path)
            p3 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, 1)
            self.assertEqual(_sha256_file(rows_path), rows_sha_before)

    def test_benign_whitespace_normalized_without_rewriting_foreign_model(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-ws",
                "model": f"  {model_id} \n",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": " STOP "}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            rows, integrity = load_rows_audited(f"{out_prefix}_rows.jsonl")
            self.assertTrue(integrity["clean"])
            self.assertEqual(rows[0]["status"], "pass")
            self.assertEqual(rows[0]["response_model"], model_id)
            self.assertEqual(rows[0]["finish_reason"], "stop")

    def test_model_mismatch_rejected_not_credited_and_not_reused_on_resume(self) -> None:
        expected_id = "deepseek-v4-flash-0731"
        served_model = {"name": "other-fixture-model"}

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-wrong",
                "model": served_model["name"],
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            summary_path = f"{out_prefix}_summary.json"
            meta_path = f"{out_prefix}_run_meta.json"

            # Run 1: foreign model response must be rejected as model_mismatch and never credited.
            p1 = self._run_bench(srv.endpoint, expected_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "model_mismatch")
            self.assertEqual(rows[0]["expected_model"], expected_id)
            self.assertEqual(rows[0]["response_model"], "other-fixture-model")
            self.assertEqual(rows[0]["finish_reason"], "stop")
            self.assertIsNone(rows[0].get("model_ret"))
            self.assertIn("other-fixture-model", rows[0].get("detail", ""))

            with open(summary_path, "r", encoding="utf-8") as f:
                s1 = json.load(f)
            self.assertEqual(s1["headline"]["n_eligible"], 0)
            self.assertEqual(s1["headline"]["n_traded"], 0)
            self.assertEqual(s1["headline"]["n_pass"], 0)
            self.assertEqual(s1["headline"]["n_model_mismatch"], 1)

            with open(meta_path, "r", encoding="utf-8") as f:
                m1 = json.load(f)
            self.assertEqual(m1["expected_model"], expected_id)
            self.assertEqual(m1["observed_response_models"], ["other-fixture-model"])

            # Run 2: crash-resume (incomplete run without summary.json) must NOT reuse model_mismatch row.
            os.unlink(summary_path)
            p2 = self._run_bench(srv.endpoint, expected_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 2)
            rows2, integrity2 = load_rows_audited(rows_path)
            self.assertTrue(integrity2["clean"], integrity2)
            self.assertEqual(len(rows2), 1)
            self.assertEqual(rows2[0]["status"], "model_mismatch")

            # Run 3: once endpoint serves the expected model, crash-resume re-runs and heals cleanly.
            os.unlink(summary_path)
            served_model["name"] = expected_id
            p3 = self._run_bench(srv.endpoint, expected_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, 3)

            rows3, integrity3 = load_rows_audited(rows_path)
            self.assertTrue(integrity3["clean"], integrity3)
            self.assertEqual(len(rows3), 1)
            self.assertEqual(rows3[0]["status"], "pass")
            self.assertEqual(rows3[0]["response_model"], expected_id)

            with open(meta_path, "r", encoding="utf-8") as f:
                m3 = json.load(f)
            self.assertEqual(m3["observed_response_models"], [expected_id])

    def test_missing_or_blank_response_model_rejected_and_not_reused(self) -> None:
        expected_id = "deepseek-v4-flash-0731"
        mode = {"value": "missing"}

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            body: Dict[str, Any] = {
                "id": "chatcmpl-nomodel",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }
            if mode["value"] == "blank":
                body["model"] = "   "
            return 200, body

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            p1 = self._run_bench(srv.endpoint, expected_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)
            rows1, integrity1 = load_rows_audited(f"{out_prefix}_rows.jsonl")
            self.assertTrue(integrity1["clean"])
            self.assertEqual(rows1[0]["status"], "model_mismatch")
            self.assertIsNone(rows1[0]["response_model"])

            mode["value"] = "blank"
            os.unlink(f"{out_prefix}_summary.json")
            p2 = self._run_bench(srv.endpoint, expected_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 2)
            rows2, integrity2 = load_rows_audited(f"{out_prefix}_rows.jsonl")
            self.assertTrue(integrity2["clean"])
            self.assertEqual(rows2[0]["status"], "model_mismatch")
            self.assertIsNone(rows2[0]["response_model"])

    def test_truncated_length_reply_with_parseable_json_rejected_and_not_reused(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        finish_state = {"reason": "length"}

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-trunc",
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": VALID_PASS_JSON},
                        "finish_reason": finish_state["reason"],
                    }
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            summary_path = f"{out_prefix}_summary.json"

            # Run 1: finish_reason="length" with parseable JSON must be rejected as truncated!
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            rows1, integrity1 = load_rows_audited(rows_path)
            self.assertTrue(integrity1["clean"], integrity1)
            self.assertEqual(len(rows1), 1)
            self.assertEqual(rows1[0]["status"], "truncated")
            self.assertEqual(rows1[0]["finish_reason"], "length")
            self.assertEqual(rows1[0]["expected_model"], model_id)
            self.assertEqual(rows1[0]["response_model"], model_id)
            self.assertIsNone(rows1[0].get("model_ret"))

            with open(summary_path, "r", encoding="utf-8") as f:
                s1 = json.load(f)
            self.assertEqual(s1["headline"]["n_eligible"], 0)
            self.assertEqual(s1["headline"]["n_pass"], 0)
            self.assertEqual(s1["headline"]["n_truncated"], 1)

            # Run 2: completed run refuses overwrite without --force-overwrite (blocks cherry-picking!).
            p2 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("REFUSING TO OVERWRITE COMPLETED RUN", p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 1)

            # Run 2b: crash-resume (without summary.json) keeps genuine truncated row IMMUTABLE (0 calls!).
            os.unlink(summary_path)
            p2b = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p2b.returncode, 0, p2b.stderr + p2b.stdout)
            self.assertEqual(srv.call_count, 1)
            rows2, integrity2 = load_rows_audited(rows_path)
            self.assertTrue(integrity2["clean"], integrity2)
            self.assertEqual(len(rows2), 1)
            self.assertEqual(rows2[0]["status"], "truncated")

            # Run 3: explicit --force-overwrite starts completely fresh and completes as pass once endpoint stops truncating.
            finish_state["reason"] = "stop"
            p3 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix, extra_args=["--force-overwrite"])
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, 2)
            rows3, integrity3 = load_rows_audited(rows_path)
            self.assertTrue(integrity3["clean"], integrity3)
            self.assertEqual(len(rows3), 1)
            self.assertEqual(rows3[0]["status"], "pass")
            self.assertEqual(rows3[0]["finish_reason"], "stop")

    def test_unattributed_legacy_row_not_reused_on_native_resume(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-fresh",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setup = _make_setup()
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [setup])
            archive_root = os.path.abspath(os.path.join(tmpdir, "no_archive"))
            legacy_prov = {
                "mode": "llm",
                "mechanical": None,
                "model": model_id,
                "system_prompt_sha256": bench_v2._sha256_text(bench_v2.DEFAULT_SYSTEM_PROMPT),
                "setups_sha256": bench_v2._sha256_file(setups_path),
                "counterfactuals_sha256": bench_v2._sha256_file(cf_path),
                "archive_root": archive_root,
                "temperature": 0.0,
                "max_tokens": 1024,
                "limit": 0,
                "use_response_format": True,
                "response_format": "json_schema",
            }
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"

            # Legacy run_meta.json + unattributed legacy row (NO response_model key!).
            legacy_row = {
                "setup_id": setup["setup_id"],
                "ticker": setup["ticker"],
                "entry_date": setup["entry_date"],
                "status": "pass",
                "vehicle": "pass",
                "direction": "neutral",
                "model_ret": 0.0,
                "counterfactuals": {"stock_1x": 0.04, "pass": 0.0},
                "run_provenance": legacy_prov,
            }
            with open(rows_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(legacy_row) + "\n")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({**legacy_prov, "rows_sha256": _sha256_file(rows_path)}, f, indent=2)

            p = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            # Legacy unattributed row MUST NOT be reused — must trigger a fresh inference call.
            self.assertEqual(srv.call_count, 1)

            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "pass")
            self.assertEqual(rows[0]["expected_model"], model_id)
            self.assertEqual(rows[0]["response_model"], model_id)
            self.assertEqual(rows[0]["finish_reason"], "stop")

            with open(meta_path, "r", encoding="utf-8") as f:
                updated_meta = json.load(f)
            self.assertEqual(updated_meta["expected_model"], model_id)
            self.assertEqual(updated_meta["observed_response_models"], [model_id])

    def test_partial_resume_reuses_valid_row_and_reruns_only_truncated_row(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-rerun",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            s1 = _make_setup("NVDA_2025-06-06", "NVDA", "2025-06-06")
            s2 = _make_setup("AAPL_2025-06-06", "AAPL", "2025-06-06")
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [s1, s2])
            archive_root = os.path.abspath(os.path.join(tmpdir, "no_archive"))
            prov = {
                "mode": "llm",
                "mechanical": None,
                "model": model_id,
                "expected_model": model_id,
                "system_prompt_sha256": bench_v2._sha256_text(bench_v2.DEFAULT_SYSTEM_PROMPT),
                "setups_sha256": bench_v2._sha256_file(setups_path),
                "counterfactuals_sha256": bench_v2._sha256_file(cf_path),
                "archive_root": archive_root,
                "temperature": 0.0,
                "max_tokens": 1024,
                "limit": 0,
                "use_response_format": True,
                "response_format": "json_schema",
            }
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"
            good_row = {
                "setup_id": s1["setup_id"],
                "ticker": s1["ticker"],
                "entry_date": s1["entry_date"],
                "status": "pass",
                "vehicle": "pass",
                "direction": "neutral",
                "model_ret": 0.0,
                "expected_model": model_id,
                "response_model": model_id,
                "finish_reason": "stop",
                "counterfactuals": {"stock_1x": 0.04, "pass": 0.0},
                "run_provenance": prov,
            }
            # Crafted row claiming status="pass" despite finish_reason="length" must NOT be reused!
            bad_trunc_row = {
                "setup_id": s2["setup_id"],
                "ticker": s2["ticker"],
                "entry_date": s2["entry_date"],
                "status": "pass",
                "vehicle": "pass",
                "direction": "neutral",
                "model_ret": 0.0,
                "expected_model": model_id,
                "response_model": model_id,
                "finish_reason": "length",
                "counterfactuals": {"stock_1x": 0.04, "pass": 0.0},
                "run_provenance": prov,
            }
            with open(rows_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(good_row) + "\n")
                f.write(json.dumps(bad_trunc_row) + "\n")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {**prov, "observed_response_models": [model_id], "rows_sha256": _sha256_file(rows_path)},
                    f,
                    indent=2,
                )

            p = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            # Only s2 should have been re-run; s1 must be reused.
            self.assertEqual(srv.call_count, 1)
            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual(len(rows), 2)
            by_id = {r["setup_id"]: r for r in rows}
            self.assertEqual(by_id[s1["setup_id"]]["finish_reason"], "stop")
            self.assertEqual(by_id[s2["setup_id"]]["finish_reason"], "stop")

    def test_concurrency_2_executes_overlapping_requests_without_corruption(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        first_pair_barrier = threading.Barrier(2, timeout=5.0)
        barrier_broken = {"flag": False}

        def _respond(_req: Dict[str, Any], idx: int) -> Tuple[int, Dict[str, Any]]:
            if idx <= 2:
                try:
                    first_pair_barrier.wait()
                except threading.BrokenBarrierError:
                    barrier_broken["flag"] = True
            else:
                time.sleep(0.03)
            return 200, {
                "id": f"chatcmpl-c-{idx}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        setups = [
            _make_setup(f"TICK{i}_2025-06-06", f"TICK{i}", "2025-06-06")
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, setups)
            p = self._run_bench(
                srv.endpoint,
                model_id,
                setups_path,
                cf_path,
                out_prefix,
                extra_args=["--concurrency", "2"],
            )
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            self.assertFalse(barrier_broken["flag"], "Expected 2 concurrent requests to overlap at barrier")
            self.assertGreaterEqual(srv.max_in_flight, 2)
            self.assertEqual(srv.call_count, 6)

            rows_path = f"{out_prefix}_rows.jsonl"
            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual(len(rows), 6)
            self.assertEqual({r["setup_id"] for r in rows}, {s["setup_id"] for s in setups})
            for r in rows:
                self.assertEqual(r["status"], "pass")
                self.assertEqual(r["expected_model"], model_id)
                self.assertEqual(r["response_model"], model_id)
                self.assertEqual(r["finish_reason"], "stop")

            with open(f"{out_prefix}_summary.json", "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["headline"]["n_evaluated"], 6)
            self.assertEqual(summary["headline"]["n_eligible"], 6)
            self.assertEqual(summary["headline"]["n_pass"], 6)

            with open(f"{out_prefix}_run_meta.json", "r", encoding="utf-8") as f:
                run_meta = json.load(f)
            self.assertEqual(run_meta["expected_model"], model_id)
            self.assertEqual(run_meta["observed_response_models"], [model_id])

    def test_concurrency_less_than_one_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            p = self._run_bench(
                "http://127.0.0.1:1",
                "deepseek-v4-flash-0731",
                setups_path,
                cf_path,
                out_prefix,
                extra_args=["--concurrency", "0"],
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("--concurrency must be >= 1", p.stderr + p.stdout)

    def test_is_reusable_row_unit_matrix(self) -> None:
        exp = "deepseek-v4-flash-0731"
        base = {
            "status": "ok",
            "expected_model": exp,
            "response_model": exp,
            "finish_reason": "stop",
        }
        for ok_status in ("ok", "pass", "rule_violation", "sim_fail", "parse_fail"):
            ok, _ = bench_v2.is_reusable_row({**base, "status": ok_status}, exp)
            self.assertTrue(ok, f"Expected status={ok_status} to be reusable/immutable on crash-resume")

        # Genuine truncated row (finish_reason='length') is immutable on crash-resume
        ok_tr, _ = bench_v2.is_reusable_row({**base, "status": "truncated", "finish_reason": "length"}, exp)
        self.assertTrue(ok_tr, "Expected genuine truncated row (finish_reason=length) to stay immutable")
        # Contradictory truncated row with finish_reason='stop' is rejected
        ok_tr_bad, _ = bench_v2.is_reusable_row({**base, "status": "truncated", "finish_reason": "stop"}, exp)
        self.assertFalse(ok_tr_bad, "Expected truncated row with non-length finish_reason to be rejected")

        for bad_status in ("call_err", "model_mismatch", "error", "failed", "timeout", ""):
            ok, _ = bench_v2.is_reusable_row({**base, "status": bad_status}, exp)
            self.assertFalse(ok, f"Expected status={bad_status!r} to be rejected")

        # Missing/blank/foreign response_model rejected
        for bad_rm in (None, "", "   ", "other-fixture-model"):
            ok, _ = bench_v2.is_reusable_row({**base, "response_model": bad_rm}, exp)
            self.assertFalse(ok, f"Expected response_model={bad_rm!r} to be rejected")

        # Missing response_model key rejected
        no_rm = dict(base)
        del no_rm["response_model"]
        self.assertFalse(bench_v2.is_reusable_row(no_rm, exp)[0])

        # Truncated finish_reason rejected regardless of case
        for bad_fr in ("length", "LENGTH", " length "):
            ok, _ = bench_v2.is_reusable_row({**base, "finish_reason": bad_fr}, exp)
            self.assertFalse(ok, f"Expected finish_reason={bad_fr!r} to be rejected")

        # Explicit error field rejected even if status claims ok
        self.assertFalse(bench_v2.is_reusable_row({**base, "error": "boom"}, exp)[0])

    def test_is_reusable_row_strict_terminal_finish_reason_allowlist(self) -> None:
        exp = "deepseek-v4-flash-0731"
        self.assertEqual(set(bench_v2.VALID_TERMINAL_FINISH_REASONS), {"stop", "eos"})
        base = {
            "status": "pass",
            "expected_model": exp,
            "response_model": exp,
            "finish_reason": "stop",
        }
        for ok_fr in ("stop", "STOP", " stop ", "eos", "EOS", " eos "):
            ok, _ = bench_v2.is_reusable_row({**base, "finish_reason": ok_fr}, exp)
            self.assertTrue(ok, f"Expected finish_reason={ok_fr!r} to be reusable")

        for bad_fr in (
            "content_filter",
            "CONTENT_FILTER",
            "content_filtered",
            "length",
            "tool_calls",
            "function_call",
            "error",
            "unknown",
            "",
            "   ",
            None,
        ):
            ok, _ = bench_v2.is_reusable_row({**base, "finish_reason": bad_fr}, exp)
            self.assertFalse(ok, f"Expected finish_reason={bad_fr!r} to be rejected")

        no_fr = dict(base)
        del no_fr["finish_reason"]
        self.assertFalse(bench_v2.is_reusable_row(no_fr, exp)[0])

        for bad_status in ("content_filtered", "invalid_finish_reason"):
            ok, _ = bench_v2.is_reusable_row({**base, "status": bad_status}, exp)
            self.assertFalse(ok, f"Expected status={bad_status!r} to be rejected")

    def test_content_filter_parseable_abstention_rejected_and_not_reused(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        finish_state = {"reason": "content_filter"}

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-cf",
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": VALID_PASS_JSON},
                        "finish_reason": finish_state["reason"],
                    }
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            summary_path = f"{out_prefix}_summary.json"

            # Run 1: content_filter with parseable abstention JSON must be rejected as content_filtered.
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            rows1, integrity1 = load_rows_audited(rows_path)
            self.assertTrue(integrity1["clean"], integrity1)
            self.assertEqual(len(rows1), 1)
            self.assertEqual(rows1[0]["status"], "content_filtered")
            self.assertEqual(rows1[0]["finish_reason"], "content_filter")
            self.assertIsNone(rows1[0].get("model_ret"))

            with open(summary_path, "r", encoding="utf-8") as f:
                s1 = json.load(f)
            self.assertEqual(s1["headline"]["n_eligible"], 0)
            self.assertEqual(s1["headline"]["n_pass"], 0)
            self.assertEqual(s1["headline"]["n_content_filtered"], 1)

            # Run 2: crash-resume (without summary.json) must NOT reuse content_filtered row (and also rejects content_filtered alias).
            os.unlink(summary_path)
            finish_state["reason"] = "content_filtered"
            p2 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 2)
            rows2, integrity2 = load_rows_audited(rows_path)
            self.assertTrue(integrity2["clean"], integrity2)
            self.assertEqual(rows2[0]["status"], "content_filtered")
            self.assertEqual(rows2[0]["finish_reason"], "content_filtered")

            # Run 3: healing on crash-resume with terminal finish_reason="eos" succeeds.
            os.unlink(summary_path)
            finish_state["reason"] = "eos"
            p3 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, 3)
            rows3, integrity3 = load_rows_audited(rows_path)
            self.assertTrue(integrity3["clean"], integrity3)
            self.assertEqual(rows3[0]["status"], "pass")
            self.assertEqual(rows3[0]["finish_reason"], "eos")

            sha_after_heal = _sha256_file(rows_path)
            p4 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p4.returncode, 0)
            self.assertIn("REFUSING TO OVERWRITE COMPLETED RUN", p4.stderr + p4.stdout)
            self.assertEqual(srv.call_count, 3)
            self.assertEqual(_sha256_file(rows_path), sha_after_heal)

    def test_missing_blank_and_unknown_finish_reason_rejected_and_not_reused(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        mode = {"value": "missing"}

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            choice: Dict[str, Any] = {
                "index": 0,
                "message": {"role": "assistant", "content": VALID_PASS_JSON},
            }
            if mode["value"] == "blank":
                choice["finish_reason"] = "   "
            elif mode["value"] == "none":
                choice["finish_reason"] = None
            elif mode["value"] == "tool_calls":
                choice["finish_reason"] = "tool_calls"
            elif mode["value"] == "stop":
                choice["finish_reason"] = "stop"
            return 200, {"id": "chatcmpl-fr", "model": model_id, "choices": [choice]}

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            summary_path = f"{out_prefix}_summary.json"

            for step_idx, bad_mode in enumerate(("missing", "blank", "none", "tool_calls"), start=1):
                if os.path.exists(summary_path):
                    os.unlink(summary_path)
                mode["value"] = bad_mode
                p = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                self.assertEqual(srv.call_count, step_idx, f"Expected re-call for mode={bad_mode}")
                rows, integrity = load_rows_audited(rows_path)
                self.assertTrue(integrity["clean"], integrity)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["status"], "invalid_finish_reason")
                self.assertIsNone(rows[0].get("model_ret"))
                with open(summary_path, "r", encoding="utf-8") as f:
                    s = json.load(f)
                self.assertEqual(s["headline"]["n_eligible"], 0)
                self.assertEqual(s["headline"]["n_pass"], 0)
                self.assertEqual(s["headline"]["n_invalid_finish"], 1)

            # Healing on crash-resume with finish_reason="stop" succeeds cleanly.
            os.unlink(summary_path)
            mode["value"] = "stop"
            p_ok = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr + p_ok.stdout)
            self.assertEqual(srv.call_count, 5)
            rows_ok, integrity_ok = load_rows_audited(rows_path)
            self.assertTrue(integrity_ok["clean"], integrity_ok)
            self.assertEqual(rows_ok[0]["status"], "pass")
            self.assertEqual(rows_ok[0]["finish_reason"], "stop")

    def test_concurrency_2_inverted_completion_with_durable_prefix_preserves_input_order(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        setups = [
            _make_setup(f"TICK{i}_2025-06-06", f"TICK{i}", "2025-06-06")
            for i in range(4)
        ]
        phase = {"name": "seed_prefix"}
        t1_entered = threading.Event()
        s3_finished = threading.Event()
        completion_order: List[str] = []
        order_lock = threading.Lock()

        def _extract_ticker(req: Dict[str, Any]) -> str:
            user_text = req["messages"][-1]["content"]
            for line in user_text.splitlines():
                if line.startswith("TICKER: "):
                    return line.split()[1]
            return "UNKNOWN"

        def _respond(req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            ticker = _extract_ticker(req)
            if phase["name"] == "seed_prefix":
                # Only TICK0 succeeds cleanly; TICK1..TICK3 fail so native resume leaves TICK0 as durable prefix.
                if ticker == "TICK0":
                    return 200, {
                        "id": "chatcmpl-seed-0",
                        "model": model_id,
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                        ],
                    }
                return 503, {"error": "temporary_unavailable"}

            # Phase 2: concurrency=2 over pending [TICK1, TICK2, TICK3].
            # Deterministic entry barrier: ensure Worker 1 enters do_POST with TICK1 before
            # Worker 2 finishes TICK2/TICK3, eliminating load-dependent max_in_flight race!
            if ticker == "TICK1":
                t1_entered.set()
                s3_finished.wait(timeout=5.0)
            elif ticker in ("TICK2", "TICK3"):
                t1_entered.wait(timeout=5.0)
            payload = {
                "id": f"chatcmpl-res-{ticker}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }
            with order_lock:
                completion_order.append(ticker)
            if ticker == "TICK3":
                s3_finished.set()
            return 200, payload

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, setups)
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"
            summary_path = f"{out_prefix}_summary.json"

            # Seed run: TICK0 succeeds, TICK1..TICK3 are call_err.
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            with open(rows_path, "r", encoding="utf-8") as f:
                prefix_line0 = f.readline()
            self.assertIn("TICK0_2025-06-06", prefix_line0)

            # Resume at concurrency=2 with inverted completion (TICK2, TICK3 finish before TICK1).
            phase["name"] = "resume_inverted"
            calls_before_resume = srv.call_count
            p2 = self._run_bench(
                srv.endpoint,
                model_id,
                setups_path,
                cf_path,
                out_prefix,
                extra_args=["--concurrency", "2"],
            )
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count - calls_before_resume, 3, "TICK0 durable prefix must not be re-called")
            self.assertGreaterEqual(srv.max_in_flight, 2)
            self.assertEqual(completion_order, ["TICK2", "TICK3", "TICK1"])

            with open(rows_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()
            self.assertEqual(len(raw_lines), 4)
            # Durable prefix row 0 must remain intact, and full JSONL order must be exact 0,1,2,3!
            self.assertEqual(raw_lines[0], prefix_line0)
            persisted_ids = [json.loads(line)["setup_id"] for line in raw_lines]
            self.assertEqual(persisted_ids, [s["setup_id"] for s in setups])

            expected_rows_sha = _sha256_file(rows_path)
            expected_setups_sha = _sha256_file(setups_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["rows_sha256"], expected_rows_sha)
            self.assertEqual(meta["setups_sha256"], expected_setups_sha)
            self.assertEqual(meta["expected_setups"], 4)

            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["meta"]["rows_sha256"], expected_rows_sha)
            self.assertEqual(summary["meta"]["setups_sha256"], expected_setups_sha)
            self.assertEqual(summary["meta"]["expected_setups"], 4)

            # Re-running on an already-completed run refuses overwrite without --force-overwrite (0 calls, digest intact).
            calls_before_noop = srv.call_count
            p3 = self._run_bench(
                srv.endpoint,
                model_id,
                setups_path,
                cf_path,
                out_prefix,
                extra_args=["--concurrency", "2"],
            )
            self.assertNotEqual(p3.returncode, 0)
            self.assertIn("REFUSING TO OVERWRITE COMPLETED RUN", p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, calls_before_noop)
            self.assertEqual(_sha256_file(rows_path), expected_rows_sha)

    def test_native_resume_rejects_edited_conviction_and_thesis_via_rows_sha256(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-digest",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"
            summary_path = f"{out_prefix}_summary.json"

            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            orig_rows_sha = _sha256_file(rows_path)
            orig_setups_sha = _sha256_file(setups_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta1 = json.load(f)
            with open(summary_path, "r", encoding="utf-8") as f:
                summary1 = json.load(f)
            self.assertEqual(meta1["rows_sha256"], orig_rows_sha)
            self.assertEqual(meta1["setups_sha256"], orig_setups_sha)
            self.assertEqual(meta1["expected_setups"], 1)
            self.assertEqual(summary1["meta"]["rows_sha256"], orig_rows_sha)
            self.assertEqual(summary1["meta"]["setups_sha256"], orig_setups_sha)
            self.assertEqual(summary1["meta"]["expected_setups"], 1)

            # Offline tamper: edit conviction 3 -> 5 and thesis text while keeping identity & provenance intact!
            with open(rows_path, "r", encoding="utf-8") as f:
                row = json.loads(f.readline())
            self.assertEqual(row["conviction"], 3)
            row["conviction"] = 5
            row["thesis"] = "Edited thesis after producer completion."
            with open(rows_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            self.assertNotEqual(_sha256_file(rows_path), orig_rows_sha)

            # Native resume MUST fail closed with non-zero exit and ZERO model calls!
            p2 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p2.returncode, 0, "Tampered rows_path MUST be rejected fail-closed on resume")
            combined = p2.stderr + p2.stdout
            self.assertIn("REFUSING TO RESUME", combined)
            self.assertIn("rows_sha256 mismatch", combined)
            self.assertEqual(srv.call_count, 1)

            # Companion metadata must remain untouched (still records original digest).
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_after = json.load(f)
            self.assertEqual(meta_after["rows_sha256"], orig_rows_sha)

            # Also test stripping rows_sha256 from run_meta.json while summary.json still holds it.
            meta_stripped = dict(meta1)
            del meta_stripped["rows_sha256"]
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta_stripped, f, indent=2)
            p3 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p3.returncode, 0, "Tampered rows_path must also fail against summary rows_sha256")
            self.assertIn("rows_sha256 mismatch", p3.stderr + p3.stdout)
            self.assertEqual(srv.call_count, 1)

    def test_v267_resume_refuses_null_or_missing_rows_sha256_and_corrupt_summary(self) -> None:
        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-nullsha",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"
            summary_path = f"{out_prefix}_summary.json"

            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)
            with open(meta_path, "r", encoding="utf-8") as f:
                orig_meta = json.load(f)

            # Tamper rows offline + set run_meta.rows_sha256 = None + delete summary.json
            with open(rows_path, "r", encoding="utf-8") as f:
                row = json.loads(f.readline())
            row["conviction"] = 9
            row["thesis"] = "TAMPERED_OFFLINE"
            with open(rows_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            os.unlink(summary_path)

            meta_null = {**orig_meta, "rows_sha256": None}
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta_null, f, indent=2)
            p_null = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_null.returncode, 0)
            self.assertIn("REFUSING TO RESUME", p_null.stderr + p_null.stdout)
            self.assertEqual(srv.call_count, 1)

            # Omitted rows_sha256 with no summary.json must also refuse
            meta_omitted = dict(orig_meta)
            del meta_omitted["rows_sha256"]
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta_omitted, f, indent=2)
            p_omit = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_omit.returncode, 0)
            self.assertIn("REFUSING TO RESUME", p_omit.stderr + p_omit.stdout)
            self.assertEqual(srv.call_count, 1)

            # Corrupt summary.json must NOT be swallowed (fail closed!)
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("{corrupt_summary_json")
            p_corrupt = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_corrupt.returncode, 0)
            self.assertIn("corrupt or unreadable companion summary", p_corrupt.stderr + p_corrupt.stdout)
            self.assertEqual(srv.call_count, 1)

    def test_v267_interrupted_metadata_write_prefix_recovery_and_tamper_refusal(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        setups = [_make_setup(f"TICK{i}_2025-06-06", f"TICK{i}", "2025-06-06") for i in range(3)]

        def _respond(_req: Dict[str, Any], idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": f"chatcmpl-rec-{idx}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }

        for conc in ("1", "2"):
            with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
                setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, setups)
                rows_path = f"{out_prefix}_rows.jsonl"
                meta_path = f"{out_prefix}_run_meta.json"
                summary_path = f"{out_prefix}_summary.json"

                # Complete a clean 3-setup run to get authentic rows & provenance
                p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
                self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
                with open(rows_path, "rb") as f:
                    raw_lines = f.readlines()
                with open(meta_path, "r", encoding="utf-8") as f:
                    full_meta = json.load(f)
                self.assertEqual(len(raw_lines), 3)

                # Simulate metadata-write crash right after row 1 was fsynced (row 0 committed in meta,
                # row 1 appended to rows.jsonl, summary.json absent).
                os.unlink(summary_path)
                prefix_sha = hashlib.sha256(raw_lines[0]).hexdigest()
                with open(rows_path, "wb") as f:
                    f.write(raw_lines[0] + raw_lines[1])
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump({**full_meta, "rows_sha256": prefix_sha, "n_rows_persisted": 1}, f, indent=2)

                calls_before = srv.call_count
                p_rec = self._run_bench(
                    srv.endpoint, model_id, setups_path, cf_path, out_prefix,
                    extra_args=["--concurrency", conc],
                )
                self.assertEqual(p_rec.returncode, 0, p_rec.stderr + p_rec.stdout)
                # Row 0 reused; rows 1 and 2 re-evaluated fresh (2 calls)!
                self.assertEqual(srv.call_count - calls_before, 2)
                self.assertIn("Recovered interrupted metadata write", p_rec.stdout + p_rec.stderr)
                with open(rows_path, "r", encoding="utf-8") as f:
                    final_rows = [json.loads(line) for line in f]
                self.assertEqual([r["setup_id"] for r in final_rows], [s["setup_id"] for s in setups])
                with open(meta_path, "r", encoding="utf-8") as f:
                    rec_meta = json.load(f)
                self.assertEqual(rec_meta["rows_sha256"], _sha256_file(rows_path))

                # Negative control: offline tamper of row 0 + extra row 1 must NEVER recover -> fail closed!
                os.unlink(summary_path)
                tampered_r0 = json.loads(raw_lines[0].decode("utf-8"))
                tampered_r0["conviction"] = 10
                with open(rows_path, "wb") as f:
                    f.write((json.dumps(tampered_r0) + "\n").encode("utf-8") + raw_lines[1])
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump({**full_meta, "rows_sha256": prefix_sha, "n_rows_persisted": 1}, f, indent=2)
                calls_before_tamper = srv.call_count
                p_bad = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
                self.assertNotEqual(p_bad.returncode, 0)
                self.assertIn("rows_sha256 mismatch", p_bad.stderr + p_bad.stdout)
                self.assertEqual(srv.call_count, calls_before_tamper)

    def test_v267_non_prefix_hole_stays_in_input_order_and_missing_newline_append_safe(self) -> None:
        model_id = "deepseek-v4-flash-0731"
        setups = [_make_setup(f"TICK{i}_2025-06-06", f"TICK{i}", "2025-06-06") for i in range(4)]
        phase = {"name": "seed_hole"}
        t1_entered = threading.Event()
        s3_done = threading.Event()

        def _extract_ticker(req: Dict[str, Any]) -> str:
            for line in req["messages"][-1]["content"].splitlines():
                if line.startswith("TICKER: "):
                    return line.split()[1]
            return "UNKNOWN"

        def _respond(req: Dict[str, Any], idx: int) -> Tuple[int, Dict[str, Any]]:
            ticker = _extract_ticker(req)
            if phase["name"] == "seed_hole":
                # TICK0 and TICK2 succeed; TICK1 and TICK3 fail -> creates non-prefix hole at TICK1!
                if ticker in ("TICK0", "TICK2"):
                    return 200, {
                        "id": f"chatcmpl-hole-{idx}",
                        "model": model_id,
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                        ],
                    }
                return 503, {"error": "temp_fail"}
            # Phase 2: resume pending [TICK1, TICK3] at concurrency=2 with inverted completion
            if ticker == "TICK1":
                t1_entered.set()
                s3_done.wait(timeout=5.0)
            elif ticker == "TICK3":
                t1_entered.wait(timeout=5.0)
            resp = {
                "id": f"chatcmpl-fill-{ticker}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": VALID_PASS_JSON}, "finish_reason": "stop"}
                ],
            }
            if ticker == "TICK3":
                s3_done.set()
            return 200, resp

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, setups)
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"

            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)

            # Resume at concurrency=2: only TICK1 & TICK3 should be called, output strictly 0,1,2,3!
            phase["name"] = "fill_hole"
            calls_before = srv.call_count
            p2 = self._run_bench(
                srv.endpoint, model_id, setups_path, cf_path, out_prefix,
                extra_args=["--concurrency", "2"],
            )
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count - calls_before, 2)
            rows, integrity = load_rows_audited(rows_path)
            self.assertTrue(integrity["clean"], integrity)
            self.assertEqual([r["setup_id"] for r in rows], [s["setup_id"] for s in setups])
            # Verify canonical decision fields persisted on evaluated rows
            self.assertEqual(rows[0]["requested_long_delta"], 0.60)
            self.assertEqual(rows[0]["requested_short_delta"], 0.30)
            self.assertEqual(rows[0]["requested_target_dte"], 168)
            self.assertIsInstance(rows[0].get("decision"), dict)

            # Missing trailing newline append safety: truncate to row 0 WITHOUT trailing \n,
            # update run_meta.rows_sha256 to match exact bytes, remove summary, and resume!
            summary_path = f"{out_prefix}_summary.json"
            os.unlink(summary_path)
            row0_no_nl = json.dumps(rows[0], allow_nan=False).encode("utf-8")
            with open(rows_path, "wb") as f:
                f.write(row0_no_nl)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["rows_sha256"] = hashlib.sha256(row0_no_nl).hexdigest()
            meta["n_rows_persisted"] = 1
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            p3 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            rows3, integrity3 = load_rows_audited(rows_path)
            self.assertTrue(integrity3["clean"], integrity3)
            self.assertEqual([r["setup_id"] for r in rows3], [s["setup_id"] for s in setups])

    def test_v267_duplicate_setup_id_boolean_expected_setups_and_uppercase_json_fence(self) -> None:
        # 1. Uppercase ```JSON fence accepted, prose & other languages still rejected
        obj, err = bench_v2.parse_decision_json(f"```JSON\n{VALID_PASS_JSON}\n```")
        self.assertIsNone(err)
        self.assertIsInstance(obj, dict)
        self.assertEqual(obj["vehicle"], "pass")
        obj_bad, err_bad = bench_v2.parse_decision_json(f"```python\n{VALID_PASS_JSON}\n```")
        self.assertIsNone(obj_bad)
        self.assertIsNotNone(err_bad)

        model_id = "deepseek-v4-flash-0731"

        def _respond(_req: Dict[str, Any], _idx: int) -> Tuple[int, Dict[str, Any]]:
            return 200, {
                "id": "chatcmpl-up",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": f"```JSON\n{VALID_PASS_JSON}\n```"}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            # 2. Duplicate setup_id in setups input rejected upfront with 0 LLM calls
            dup_setups = [_make_setup("DUP_2025-06-06"), _make_setup("DUP_2025-06-06")]
            dup_setups_path, dup_cf_path, dup_out = self._write_fixture_files(tmpdir, dup_setups)
            p_dup = self._run_bench(srv.endpoint, model_id, dup_setups_path, dup_cf_path, dup_out)
            self.assertNotEqual(p_dup.returncode, 0)
            self.assertIn("duplicate setup_id", p_dup.stderr + p_dup.stdout)
            self.assertEqual(srv.call_count, 0)

            # 3. Boolean expected_setups: true rejected fail-closed on resume
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, [_make_setup()])
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)

            meta_path = f"{out_prefix}_run_meta.json"
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["expected_setups"] = True
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            p_bool = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_bool.returncode, 0)
            self.assertIn("expected_setups mismatch", p_bool.stderr + p_bool.stdout)
            self.assertEqual(srv.call_count, 1)

    def test_v267_scorer_v21_verifies_rows_sha256_and_rejects_forged_long_call_model_ret(self) -> None:
        from v2_real import scorer_v21

        with tempfile.TemporaryDirectory() as tmpdir:
            setup = _make_setup("AAPL_2025-06-06", "AAPL", "2025-06-06")
            setups_path = os.path.join(tmpdir, "setups_v2_real.json")
            cf_path = os.path.join(tmpdir, "counterfactuals_v2_real.json")
            manifest_path = os.path.join(tmpdir, "setups_v2_real.manifest.json")
            with open(setups_path, "w", encoding="utf-8") as f:
                json.dump([setup], f)
            cf_returns = {
                "stock_1x": 0.04958,
                "long_call_168dte": 0.118579,
                "long_put_168dte": -0.25,
                "call_debit_spread_168dte": 0.09,
                "put_debit_spread_168dte": -0.15,
                "etf_2x": 0.095,
                "pass": 0.0,
            }
            with open(cf_path, "w", encoding="utf-8") as f:
                json.dump({setup["setup_id"]: {"returns": cf_returns}}, f)
            s_sha = _sha256_file(setups_path)
            c_sha = _sha256_file(cf_path)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "archive_root": os.path.join(tmpdir, "no_archive"),
                        "files": {
                            "setups_v2_real.json": {"sha256": s_sha},
                            "counterfactuals_v2_real.json": {"sha256": c_sha},
                        },
                    },
                    f,
                )

            # 1. Valid canonical long_call row with matching run_meta rows_sha256, attribution & uniform run_provenance passes!
            valid_prefix = os.path.join(tmpdir, "valid_run")
            valid_rows = f"{valid_prefix}_rows.jsonl"
            valid_meta = f"{valid_prefix}_run_meta.json"
            row_prov = {
                "mode": "llm",
                "mechanical": None,
                "model": "test-model",
                "expected_model": "test-model",
                "setups_sha256": s_sha,
                "counterfactuals_sha256": c_sha,
                "system_prompt_sha256": "d" * 64,
                "archive_root": os.path.join(tmpdir, "no_archive"),
                "temperature": 0.0,
                "max_tokens": 1024,
                "response_format": "json_schema",
            }
            valid_row = {
                "setup_id": setup["setup_id"],
                "ticker": setup["ticker"],
                "entry_date": setup["entry_date"],
                "trend_regime": "uptrend",
                "vol_regime": "mid",
                "iv_rank_tercile": "mid",
                "status": "ok",
                "vehicle": "long_call",
                "direction": "bullish",
                "model_ret": 0.118579,
                "entry_cost": 10.0,
                "exit_value": 11.18579,
                "requested_target_dte": 168,
                "requested_long_delta": 0.55,
                "requested_horizon_days": 21,
                "effective_stop_pct": 0.30,
                "expected_model": "test-model",
                "response_model": "test-model",
                "finish_reason": "stop",
                "run_provenance": row_prov,
                "counterfactuals": cf_returns,
            }
            with open(valid_rows, "w", encoding="utf-8") as f:
                f.write(json.dumps(valid_row) + "\n")
            valid_sha = _sha256_file(valid_rows)
            with open(valid_meta, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        **row_prov,
                        "rows_sha256": valid_sha,
                    },
                    f,
                )
            sc_ok = scorer_v21.score_file(valid_rows, setups_path=setups_path, counterfactuals_path=cf_path, n_boot=10)
            self.assertEqual(sc_ok["rows_sha256"], valid_sha)
            self.assertEqual(sc_ok["provenance"]["rows_sha256"], valid_sha)
            self.assertTrue(sc_ok["provenance"]["rows_sha256_verified"])
            self.assertTrue(sc_ok["provenance"]["canonical_feed_verified"])
            self.assertTrue(sc_ok["real_opra_evidence"])

            # 2. Companion run_meta missing/null rows_sha256 MUST fail closed!
            with open(valid_meta, "w", encoding="utf-8") as f:
                json.dump({"model": "test-model", "setups_sha256": s_sha, "counterfactuals_sha256": c_sha, "rows_sha256": None}, f)
            sc_null_sha = scorer_v21.score_file(valid_rows, setups_path=setups_path, counterfactuals_path=cf_path, n_boot=10)
            self.assertFalse(sc_null_sha["real_opra_evidence"])
            self.assertFalse(sc_null_sha["eligible"])
            self.assertIsNone(sc_null_sha["Alpha_Composite_Score"])
            self.assertFalse(sc_null_sha["provenance"]["rows_sha256_verified"])
            self.assertTrue(sc_null_sha["provenance"]["companion_hash_mismatch"])
            rc_null = scorer_v21.main([valid_rows, "--setups", setups_path, "--counterfactuals", cf_path, "--n-boot", "10", "--format", "json"])
            self.assertNotEqual(rc_null, 0)

            # 3. Forged long_call model_ret (+0.118579 -> +0.420000) MUST fail closed BOTH with
            #    requested_long_delta=0.55 AND with requested_long_delta omitted (regression reproducer)!
            for variant_name, req_ld in (("with_delta_055", 0.55), ("omitted_delta", None)):
                forged_prefix = os.path.join(tmpdir, f"forged_{variant_name}")
                forged_rows = f"{forged_prefix}_rows.jsonl"
                forged_meta = f"{forged_prefix}_run_meta.json"
                forged_row = {
                    **valid_row,
                    "entry_cost": 1.0,
                    "exit_value": 1.42,
                    "model_ret": 0.42,
                }
                if req_ld is None:
                    del forged_row["requested_long_delta"]
                else:
                    forged_row["requested_long_delta"] = req_ld
                with open(forged_rows, "w", encoding="utf-8") as f:
                    f.write(json.dumps(forged_row) + "\n")
                forged_sha = _sha256_file(forged_rows)
                with open(forged_meta, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "model": "test-model",
                            "setups_sha256": s_sha,
                            "counterfactuals_sha256": c_sha,
                            "rows_sha256": forged_sha,
                        },
                        f,
                    )
                sc_forged = scorer_v21.score_file(forged_rows, setups_path=setups_path, counterfactuals_path=cf_path, n_boot=10)
                self.assertFalse(sc_forged["real_opra_evidence"], variant_name)
                self.assertFalse(sc_forged["provenance"]["canonical_feed_verified"], variant_name)
                self.assertFalse(sc_forged["eligible"], variant_name)
                self.assertIsNone(sc_forged["Alpha_Composite_Score"], variant_name)
                self.assertTrue(
                    any("active_model_ret_cf_mismatch" in m for m in sc_forged["provenance"]["canonical_feed_mismatches"]),
                    sc_forged["provenance"]["canonical_feed_mismatches"],
                )
                rc_forged = scorer_v21.main([forged_rows, "--setups", setups_path, "--counterfactuals", cf_path, "--n-boot", "10", "--format", "json"])
                self.assertNotEqual(rc_forged, 0)


    def test_v268_response_format_binding_blocks_cross_setting_resume(self) -> None:
        """Audit regression: constrained vs --no-json-schema runs MUST record
        use_response_format/response_format in run_meta.json and refuse cross-setting resume."""
        model_id = "deepseek-v4-flash-0731"
        seen_rf: List[bool] = []

        def _respond(req: Dict[str, Any], idx: int) -> Tuple[int, Dict[str, Any]]:
            has_rf = "response_format" in req
            seen_rf.append(has_rf)
            # Only return valid JSON when response_format is enforced on the wire
            content = VALID_PASS_JSON if has_rf else "Unconstrained prose without JSON."
            return 200, {
                "id": f"chatcmpl-rf-{idx}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_constrained = self._write_fixture_files(tmpdir, [_make_setup()])
            meta_path = f"{out_constrained}_run_meta.json"
            summary_path = f"{out_constrained}_summary.json"

            # 1. Constrained fresh run -> pass, 1 call, response_format=True on wire & in run_meta
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_constrained)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 1)
            self.assertEqual(seen_rf, [True])
            with open(meta_path, "r", encoding="utf-8") as f:
                meta1 = json.load(f)
            self.assertIs(meta1["use_response_format"], True)
            self.assertEqual(meta1["response_format"], "json_schema")
            with open(summary_path, "r", encoding="utf-8") as f:
                sum1 = json.load(f)
            self.assertIs(sum1["meta"]["use_response_format"], True)
            self.assertEqual(sum1["meta"]["response_format"], "json_schema")

            # 2. Same-setting re-run on completed run refuses overwrite (0 new calls);
            #    crash-resume (without summary.json) succeeds with 0 new calls.
            p2_done = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_constrained)
            self.assertNotEqual(p2_done.returncode, 0)
            self.assertIn("REFUSING TO OVERWRITE COMPLETED RUN", p2_done.stderr + p2_done.stdout)
            self.assertEqual(srv.call_count, 1)
            os.unlink(summary_path)
            p2 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_constrained)
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(srv.call_count, 1)

            # 3. Cross-setting --no-json-schema resume on same prefix -> MUST REFUSE with 0 calls!
            p3 = self._run_bench(
                srv.endpoint, model_id, setups_path, cf_path, out_constrained,
                extra_args=["--no-json-schema"],
            )
            self.assertNotEqual(p3.returncode, 0)
            combined3 = p3.stderr + p3.stdout
            self.assertIn("REFUSING TO RESUME", combined3)
            self.assertIn("use_response_format", combined3)
            self.assertEqual(srv.call_count, 1)

            # 4. Stripping use_response_format from run_meta.json -> MUST REFUSE with 0 calls!
            meta_stripped = dict(meta1)
            del meta_stripped["use_response_format"]
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta_stripped, f, indent=2)
            p_strip = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_constrained)
            self.assertNotEqual(p_strip.returncode, 0)
            self.assertIn("REFUSING TO RESUME", p_strip.stderr + p_strip.stdout)
            self.assertEqual(srv.call_count, 1)

            # 5. Unconstrained fresh run -> parse_fail, 1 call, records use_response_format=False;
            #    resuming it WITHOUT --no-json-schema MUST REFUSE with 0 calls!
            out_unconstrained = os.path.join(tmpdir, "unconstrained")
            p4 = self._run_bench(
                srv.endpoint, model_id, setups_path, cf_path, out_unconstrained,
                extra_args=["--no-json-schema"],
            )
            self.assertEqual(p4.returncode, 0, p4.stderr + p4.stdout)
            self.assertEqual(srv.call_count, 2)
            self.assertEqual(seen_rf, [True, False])
            with open(f"{out_unconstrained}_run_meta.json", "r", encoding="utf-8") as f:
                meta_u = json.load(f)
            self.assertIs(meta_u["use_response_format"], False)
            self.assertEqual(meta_u["response_format"], "none")

            p5 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_unconstrained)
            self.assertNotEqual(p5.returncode, 0)
            self.assertIn("REFUSING TO RESUME", p5.stderr + p5.stdout)
            self.assertIn("use_response_format", p5.stderr + p5.stdout)
            self.assertEqual(srv.call_count, 2)

    def test_v268_middle_hole_rewrite_crash_recovery_via_pending_rows_sha256(self) -> None:
        """Crash-safety regression: an ENOSPC/crash right between os.replace(tmp_rows, rows_path)
        and the post-rewrite run_meta.json update during a middle-hole fill MUST recover cleanly
        via pending_rows_sha256 with ZERO extra LLM calls, while rejecting offline tampering."""
        model_id = "deepseek-v4-flash-0731"
        setups = [_make_setup(f"TICK{i}_2025-06-06", f"TICK{i}", "2025-06-06") for i in range(3)]
        phase = {"name": "seed_middle_fail"}

        def _extract_ticker(req: Dict[str, Any]) -> str:
            for line in req["messages"][-1]["content"].splitlines():
                if line.startswith("TICKER: "):
                    return line.split()[1]
            return "UNKNOWN"

        def _respond(req: Dict[str, Any], idx: int) -> Tuple[int, Dict[str, Any]]:
            ticker = _extract_ticker(req)
            if phase["name"] == "seed_middle_fail" and ticker == "TICK1":
                return 503, {"error": "transient_middle_hole_outage"}
            content = VALID_PASS_JSON
            return 200, {
                "id": f"chatcmpl-mh-{idx}",
                "model": model_id,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            }

        with tempfile.TemporaryDirectory() as tmpdir, _MockLLMServer(_respond) as srv:
            setups_path, cf_path, out_prefix = self._write_fixture_files(tmpdir, setups)
            rows_path = f"{out_prefix}_rows.jsonl"
            meta_path = f"{out_prefix}_run_meta.json"
            summary_path = f"{out_prefix}_summary.json"

            # 1. Seed run: TICK0=pass, TICK1=parse_fail, TICK2=pass
            p1 = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertEqual(srv.call_count, 3)

            # 2. Resume in a subprocess wrapper that injects ENOSPC on the post-replace
            #    run_meta.json write of the middle-hole fill (proving pending_rows_sha256 is
            #    actually written to disk BEFORE os.replace by bench_v2.py itself!).
            phase["name"] = "fill_middle"
            crash_driver = os.path.join(tmpdir, "crash_after_replace.py")
            with open(crash_driver, "w", encoding="utf-8") as cf:
                cf.write(
                    "import os, sys, errno\n"
                    f"sys.path.insert(0, {PARENT!r})\n"
                    "from v2_real import bench_v2\n"
                    "orig_write = bench_v2._write_json_atomic\n"
                    "orig_replace = os.replace\n"
                    "state = {'armed': False, 'replaced_rows': False}\n"
                    "def wrapped_write(path, payload, **kw):\n"
                    "    if path.endswith('_run_meta.json') and isinstance(payload, dict):\n"
                    "        if payload.get('pending_rows_sha256') and payload.get('n_rows_persisted') == 2:\n"
                    "            state['armed'] = True\n"
                    "        elif state['armed'] and state['replaced_rows'] and 'pending_rows_sha256' not in payload:\n"
                    "            raise OSError(errno.ENOSPC, 'Simulated ENOSPC after middle-hole os.replace')\n"
                    "    return orig_write(path, payload, **kw)\n"
                    "def wrapped_replace(src, dst):\n"
                    "    res = orig_replace(src, dst)\n"
                    "    if state['armed'] and str(dst).endswith('_rows.jsonl'):\n"
                    "        state['replaced_rows'] = True\n"
                    "    return res\n"
                    "bench_v2._write_json_atomic = wrapped_write\n"
                    "os.replace = wrapped_replace\n"
                    "bench_v2.main()\n"
                )

            calls_before_crash = srv.call_count
            p_crash = subprocess.run(
                [
                    sys.executable,
                    crash_driver,
                    "--endpoint", srv.endpoint,
                    "--model", model_id,
                    "--setups", setups_path,
                    "--counterfactuals", cf_path,
                    "--archive-root", os.path.join(tmpdir, "no_archive"),
                    "--out", out_prefix,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_crash.returncode, 0, "Injected ENOSPC should abort process")
            self.assertIn("ENOSPC", p_crash.stderr + p_crash.stdout)
            self.assertEqual(srv.call_count - calls_before_crash, 1)
            self.assertFalse(os.path.exists(summary_path))

            # Inspect on-disk crash state: rows.jsonl has all 3 ordered rows, while run_meta.json
            # still holds the 2-row rows_sha256 PLUS pending_rows_sha256 matching rows.jsonl!
            crashed_rows_sha = _sha256_file(rows_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                crashed_meta = json.load(f)
            self.assertNotEqual(crashed_meta["rows_sha256"], crashed_rows_sha)
            self.assertEqual(crashed_meta.get("pending_rows_sha256"), crashed_rows_sha)

            # 3. Normal CLI retry MUST promote pending_rows_sha256 cleanly with ZERO extra LLM calls!
            calls_before_retry = srv.call_count
            p_retry = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertEqual(p_retry.returncode, 0, p_retry.stderr + p_retry.stdout)
            self.assertEqual(srv.call_count, calls_before_retry, "Promoted pending rewrite must require 0 new calls")
            self.assertIn("Recovered interrupted rewrite", p_retry.stdout + p_retry.stderr)
            self.assertTrue(os.path.exists(summary_path))

            rows_final, integ_final = load_rows_audited(rows_path)
            self.assertTrue(integ_final["clean"], integ_final)
            self.assertEqual([r["setup_id"] for r in rows_final], [s["setup_id"] for s in setups])
            self.assertTrue(all(r["status"] == "pass" for r in rows_final))

            with open(meta_path, "r", encoding="utf-8") as f:
                final_meta = json.load(f)
            self.assertEqual(final_meta["rows_sha256"], _sha256_file(rows_path))
            self.assertNotIn("pending_rows_sha256", final_meta)

            # 4. Negative control A: offline tamper (rows_sha matches neither committed nor pending) MUST fail!
            os.unlink(summary_path)
            tampered_rows = list(rows_final)
            tampered_rows[1] = {**tampered_rows[1], "conviction": 10}
            with open(rows_path, "w", encoding="utf-8") as f:
                for r in tampered_rows:
                    f.write(json.dumps(r, allow_nan=False) + "\n")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(crashed_meta, f, indent=2)
            p_tamper = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_tamper.returncode, 0)
            self.assertIn("rows_sha256 mismatch", p_tamper.stderr + p_tamper.stdout)
            self.assertEqual(srv.call_count, calls_before_retry)

            # 5. Negative control B: pending_rows_sha256 MUST NOT override when summary.json exists!
            with open(rows_path, "w", encoding="utf-8") as f:
                for r in rows_final:
                    f.write(json.dumps(r, allow_nan=False) + "\n")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump({"rows_sha256": crashed_meta["rows_sha256"]}, f)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(crashed_meta, f, indent=2)
            p_sum_guard = self._run_bench(srv.endpoint, model_id, setups_path, cf_path, out_prefix)
            self.assertNotEqual(p_sum_guard.returncode, 0)
            self.assertIn("rows_sha256 mismatch", p_sum_guard.stderr + p_sum_guard.stdout)
            self.assertEqual(srv.call_count, calls_before_retry)


if __name__ == "__main__":
    unittest.main()
