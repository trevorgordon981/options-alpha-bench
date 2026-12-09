# `options-alpha-bench` (v2.1)

A **multi-vehicle equity, 2x ETF, and real-OPRA options evaluation harness** with an anti-gaming quantitative scorecard, honest statistical baselines, and paired model comparator for evaluating OpenAI-compatible LLMs on structured trade construction and vehicle selection.

> **Vanilla default prompt:** The built-in system prompt in `v2_real/bench_v2.py` is **intentionally vanilla**. It defines only the 7-vehicle action space, simulator execution rules, and strict JSON output contract. Pass `--system-prompt-file <path>` (or inline `--system-prompt "..."`) to evaluate your own trading rules, risk constraints, or persona.

## What's in v2.1

- **7-Vehicle Multi-Asset Action Space (`v2_real/simulator.py`, `v2_real/bench_v2.py`):**
  `pass` (cash), `stock_1x` (long/short shares), `etf_2x` (paired 2x bull ETFs with inception-date & ticker-reuse guards), `long_call`, `long_put`, `call_debit_spread`, and `put_debit_spread`.
- **Real OPRA Bid/Ask Execution & Split-Safe Point-in-Time Loader (`v2_real/opra_loader.py`):**
  Strictly point-in-time (`date <= as_of_date`) stock/OPRA feature extraction, T+1 post-decision fills, real bid/ask spread + per-contract commission friction (`$0.65/contract` per leg), corporate split adjustment across forward option and equity walks, unrecorded-split fail-closed detection, 30% maximum long-debit stop clamp, 3-DTE time stop, and peak-gain trailing stop.
- **Anti-Gaming Quantitative Scorecard & Paired Comparator (`v2_real/scorer_v21.py`, `v2_real/baselines_v21.py`):**
  - Equal-weight date-grouped realized portfolio equity curve (`PASS = 0%` cash allocation), Sortino, Calmar, max drawdown, and walk-forward stability.
  - Honest baselines with circular moving-date-block bootstrap 95% CIs and cluster sign-flip permutation p-values: **Direction-Matched Pure Vehicle Alpha**, **Same-Setup `stock_1x`**, **Always `stock_1x` / `long_call` / `call_debit_spread`**, **Matched-PASS-Rate Random Null** (exact constrained selectivity test), and **Hindsight Best-Vehicle Oracle Ceiling**.
  - Un-saturable `Alpha_Composite_Score` (`0–100`, strictly `None` when any hard-veto integrity, coverage, anti-gaming, or risk gate fails).
  - Tamper-resistant provenance binding (`rows_sha256`, `setups_sha256`, `counterfactuals_sha256`, `system_prompt_sha256`, per-row model attribution & `finish_reason` verification).
- **100% Offline Synthetic Fixture (`fixtures/v21_synthetic/`):**
  Self-contained anonymized synthetic OPRA-format archive (`SYN_IDX`, `SYN_A`, `SYN_B`, `SYN_C` + paired 2x ETFs and synthetic splits), 24 pre-generated setups, counterfactuals, and manifest for zero-dependency offline demos and CI tests.
- **Backwards-Compatible v0.1.0 Synthetic Harness (`bench.py`, `book.py`, `run_model_alpha.py`):**
  Preserves the v0.1.0 Black-Scholes `construction_alpha` / `book_backtest` tracks and `python bench.py demo`.

## Prerequisites

- **Python >= 3.11** (stdlib-only runtime for both v2.1 and v0.1.0 offline workflows).
- `pytest` for running the test suite (`pip install pytest` or `pip install -e ".[dev]"`).
- Optional `yfinance` only for live uncached v0.1.0 fetches (`pip install -r requirements.txt`).

## Reproducible Offline Quickstart (No Network, No API Keys, No Licensed Data)

Run the deterministic v2.1 multi-vehicle evaluator and anti-gaming scorecard end-to-end against the bundled 100% synthetic offline fixture (`fixtures/v21_synthetic/`):

```bash
python -m v2_real.bench_v2 \
  --mechanical regime_adaptive \
  --setups fixtures/v21_synthetic/setups_v2_real.json \
  --archive-root fixtures/v21_synthetic/opra_archive \
  --out /tmp/oab_v21_demo \
  --force-overwrite

python -m v2_real.scorer_v21 /tmp/oab_v21_demo_rows.jsonl --n-boot 100
```

This runs completely offline in under a second, simulates all 24 synthetic setups (including 10:1 and 20:1 split crossings, 2x ETF inception gating, and option bid/ask friction), verifies row-by-row counterfactual integrity, and prints the Markdown v2.1 scorecard.

> **Note on synthetic vs. real OPRA evidence:** Runs evaluated on `fixtures/v21_synthetic/` (or any custom feed) are automatically tagged `real_opra_evidence: false` and `promotion_eligible: false` so synthetic demos can never be conflated with full-universe real-OPRA evaluation runs.

## Evaluating Your Own LLM (and Custom System Prompt)

Point `v2_real.bench_v2` at any OpenAI-compatible `/v1/chat/completions` endpoint (local server or hosted provider).

**Customizing the system prompt:** Default system prompt is intentionally vanilla; pass `--system-prompt-file` (or `--system-prompt`) to evaluate your own trading rules, risk constraints, or persona. The SHA-256 of the active system prompt is bound into `*_run_meta.json` and every JSONL row so cross-prompt comparisons are flagged automatically.

```bash
# 1. Evaluate with the vanilla default prompt against a local OpenAI-compatible server
python -m v2_real.bench_v2 \
  --endpoint http://127.0.0.1:8000 \
  --model your-model-id \
  --setups fixtures/v21_synthetic/setups_v2_real.json \
  --archive-root fixtures/v21_synthetic/opra_archive \
  --out runs/my_model_vanilla

# 2. Evaluate with your own strategy / risk / persona prompt file
python -m v2_real.bench_v2 \
  --endpoint http://127.0.0.1:8000 \
  --model your-model-id \
  --system-prompt-file /path/to/my_trading_prompt.txt \
  --setups v2_real/data/v21_pit/setups_v2_real.json \
  --archive-root /path/to/opra_archive \
  --out runs/my_model_custom

# 3. Score a single run (JSON + Markdown report)
python -m v2_real.scorer_v21 runs/my_model_custom_rows.jsonl \
  --out-json runs/my_model_custom_scorecard.json \
  --out-md runs/my_model_custom_scorecard.md

# 4. Paired Release-Gate comparison (baseline vs. candidate)
python -m v2_real.scorer_v21 \
  --compare runs/baseline_rows.jsonl runs/candidate_rows.jsonl \
  --out-json runs/comparison.json \
  --out-md runs/comparison.md
```

## Bring Your Own OPRA Archive (Real Market Data)

Licensed historical OPRA data is **not** distributed in this repository. To generate a real-market point-in-time evaluation dataset from your own ThetaData-format OPRA archive, configure the archive location via `--archive-root` or the `OPTIONS_ALPHA_ARCHIVE_ROOT` environment variable (defaults to `./data/opra_archive`):

```bash
export OPTIONS_ALPHA_ARCHIVE_ROOT=/path/to/opra_archive
python -m v2_real.gen_setups --out-dir v2_real/data/v21_pit --workers 8
```

Expected archive layout under `$OPTIONS_ALPHA_ARCHIVE_ROOT`:

```text
<archive_root>/
  stock_eod/{SYMBOL}/{YYYY}.csv.gz                     # Raw unadjusted daily OHLCV + bid/ask
  option_greeks_eod/{SYMBOL}/{YYYY}/{YYYYMMDD}.csv.gz  # Raw unadjusted OPRA EOD quotes & Greeks
  option_oi/{SYMBOL}/{YYYY}/{YYYYMMDD}.csv.gz          # Daily OPRA open interest
  corporate_actions/splits_dividends.json              # Corporate splits & dividends metadata
```

Optional symbol exclusions can be configured at runtime without editing code via:
- `OPTIONS_ALPHA_BLOCKLIST` (comma-separated exact symbols, e.g. `SYM1,SYM2`)
- `OPTIONS_ALPHA_BLOCKLIST_PREFIXES` (comma-separated prefixes)

## Running Tests

```bash
python -m compileall -q .
pytest -v
```

All **145 tests** run 100% offline with zero external data, network access, or API keys (covering both the v2.1 real-OPRA simulator, anti-gaming scorer, provenance/resume hardening, and public-release CLI contracts, plus all 48 backwards-compatible v0.1.0 synthetic harness tests).

## Backwards-Compatible v0.1.0 Synthetic Harness

The original v0.1.0 daily-close Black-Scholes simulation harness remains available and tested:

```bash
python bench.py demo
```

See [CHANGELOG.md](CHANGELOG.md) for the v0.1.0 and v2.1.0 release notes.

## Repository Layout

- `v2_real/`: v2.1 real-OPRA + 2x ETF evaluation package:
  - `universe.py`: 48-ticker liquid OPRA universe, 20 paired 2x ETFs, archive/blocklist config
  - `opra_loader.py`: point-in-time stock & OPRA chain reader with split adjustment
  - `simulator.py`: 7-vehicle execution & forward-walk simulator with real bid/ask & commissions
  - `gen_setups.py`: deterministic PIT setup generator & counterfactual sweep builder
  - `bench_v2.py`: resumable concurrent LLM / mechanical runner with vanilla default prompt
  - `baselines_v21.py`: realized portfolio metrics, honest baselines & date-block bootstrap
  - `scorer_v21.py`: anti-gaming scorecard (`Alpha_Composite_Score`), gates & paired comparator
  - `stats_v2.py`: dual-axis wild-cluster / moving-block CIs, MDE, and permutation tests
- `fixtures/v21_synthetic/`: 100% synthetic anonymized offline OPRA fixture & setups
- `fixtures/sample_prices.json`: pinned synthetic daily closes for v0.1.0 `bench.py demo`
- `bench.py`, `book.py`, `run_model_alpha.py`, `engine.py`, `pricing.py`, `data.py`, `schema.py`, `llm_client.py`: v0.1.0 synthetic Black-Scholes harness
- `tests/`: full offline `pytest` suite (145 tests)

## Repository & License

- Repository: https://github.com/trevorgordon981/options-alpha-bench
- License: MIT, see [LICENSE](LICENSE).
