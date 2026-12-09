"""Public-release contract tests for options-alpha-bench v2.1."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v2_real import bench_v2, scorer_v21
from v2_real.universe import (
    ARCHIVE_ROOT_ENV_VAR,
    require_archive_root,
    resolve_archive_root,
)


def test_default_system_prompt_is_vanilla_and_covers_all_7_vehicles():
    prompt = bench_v2.DEFAULT_SYSTEM_PROMPT
    for vehicle in (
        "pass",
        "stock_1x",
        "etf_2x",
        "long_call",
        "long_put",
        "call_debit_spread",
        "put_debit_spread",
    ):
        assert vehicle in prompt, f"DEFAULT_SYSTEM_PROMPT missing vehicle {vehicle!r}"
    assert "JSON" in prompt


def test_bench_v2_help_mentions_vanilla_prompt_and_customization():
    proc = subprocess.run(
        [sys.executable, "-m", "v2_real.bench_v2", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "--system-prompt" in out
    assert "--system-prompt-file" in out
    assert "--archive-root" in out
    assert "intentionally vanilla" in out


def test_system_prompt_inline_and_file_overrides_and_mutual_exclusion(tmp_path: Path):
    custom_inline = "Custom quantitative strategy prompt v1."
    custom_file_text = "Custom strategy prompt loaded from file v2."
    prompt_file = tmp_path / "my_prompt.txt"
    prompt_file.write_text(custom_file_text, encoding="utf-8")

    # 1. Inline --system-prompt
    out_inline = tmp_path / "run_inline"
    subprocess.run(
        [
            sys.executable, "-m", "v2_real.bench_v2",
            "--mechanical", "always_pass",
            "--limit", "1",
            "--system-prompt", custom_inline,
            "--out", str(out_inline),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    meta_inline = json.loads(Path(f"{out_inline}_run_meta.json").read_text(encoding="utf-8"))
    assert meta_inline["system_prompt_sha256"] == hashlib.sha256(custom_inline.encode("utf-8")).hexdigest()

    # 2. File --system-prompt-file
    out_file = tmp_path / "run_file"
    subprocess.run(
        [
            sys.executable, "-m", "v2_real.bench_v2",
            "--mechanical", "always_pass",
            "--limit", "1",
            "--system-prompt-file", str(prompt_file),
            "--out", str(out_file),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    meta_file = json.loads(Path(f"{out_file}_run_meta.json").read_text(encoding="utf-8"))
    assert meta_file["system_prompt_sha256"] == hashlib.sha256(custom_file_text.encode("utf-8")).hexdigest()
    assert meta_file["system_prompt_sha256"] != meta_inline["system_prompt_sha256"]

    # 3. Passing both --system-prompt and --system-prompt-file MUST fail cleanly
    proc_both = subprocess.run(
        [
            sys.executable, "-m", "v2_real.bench_v2",
            "--mechanical", "always_pass",
            "--limit", "1",
            "--system-prompt", custom_inline,
            "--system-prompt-file", str(prompt_file),
            "--out", str(tmp_path / "run_both"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_both.returncode != 0
    assert "at most one" in (proc_both.stderr + proc_both.stdout)


def test_archive_root_env_var_and_byo_opra_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    missing_dir = tmp_path / "nonexistent_opra_archive"
    monkeypatch.setenv(ARCHIVE_ROOT_ENV_VAR, str(missing_dir))
    assert resolve_archive_root() == str(missing_dir.resolve())
    with pytest.raises(FileNotFoundError) as exc_info:
        require_archive_root()
    msg = str(exc_info.value)
    assert ARCHIVE_ROOT_ENV_VAR in msg
    assert "--archive-root" in msg
    assert "fixtures/v21_synthetic/opra_archive" in msg

    # Existing archive with stock_eod/ succeeds
    synth_archive = REPO_ROOT / "fixtures" / "v21_synthetic" / "opra_archive"
    assert require_archive_root(str(synth_archive)) == str(synth_archive.resolve())


def test_offline_synthetic_quickstart_end_to_end(tmp_path: Path):
    out_prefix = tmp_path / "quickstart_demo"
    p_run = subprocess.run(
        [
            sys.executable, "-m", "v2_real.bench_v2",
            "--mechanical", "regime_adaptive",
            "--setups", str(REPO_ROOT / "fixtures" / "v21_synthetic" / "setups_v2_real.json"),
            "--archive-root", str(REPO_ROOT / "fixtures" / "v21_synthetic" / "opra_archive"),
            "--out", str(out_prefix),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "COMPLETE:" in p_run.stdout

    rows_path = f"{out_prefix}_rows.jsonl"
    sc = scorer_v21.score_file(rows_path, n_boot=50, seed=42)
    assert sc["schema_version"] == "options_alpha_bench_v2.1"
    assert sc["coverage_pct"] == 100.0
    assert sc["error_rate_pct"] == 0.0
    assert sc["integrity"]["clean"] is True
    assert sc["provenance"]["canonical_feed_verified"] is True
    assert sc["provenance"]["custom_feed_used"] is True
    assert sc["real_opra_evidence"] is False
    assert sc["promotion_eligible"] is False
