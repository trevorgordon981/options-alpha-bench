# Changelog

All notable changes to this project will be documented in this file.

## [2.1.0] - 2026-12-09

### Added
- **Multi-vehicle real-OPRA + 2x ETF evaluation package (`v2_real/`):**
  - 7-vehicle action space (`pass`, `stock_1x`, `etf_2x`, `long_call`, `long_put`, `call_debit_spread`, `put_debit_spread`) with T+1 execution fills, real bid/ask spread + commission friction, corporate split adjustment across equity and option walks, 30% max long-debit stop clamp, 3-DTE time stop, and winner trailing stop (`v2_real/simulator.py`, `v2_real/opra_loader.py`).
  - Anti-gaming quantitative scorecard (`v2_real/scorer_v21.py`, `v2_real/baselines_v21.py`, `v2_real/stats_v2.py`) featuring un-saturable `Alpha_Composite_Score` (0–100, strictly `None` on any hard-veto gate failure), direction-matched pure vehicle alpha, constrained Matched-PASS-Rate Random Null selectivity baseline, walk-forward stability, regime-stratified calibration, and paired release-gate comparator (`--compare`).
  - Resumable, provenance-bound LLM & mechanical evaluation runner (`v2_real/bench_v2.py`) with a **vanilla, neutral default system prompt** plus `--system-prompt` and `--system-prompt-file` CLI flags for user-defined trading rules, risk constraints, or personas.
  - BYO-OPRA archive configuration via `--archive-root` and `OPTIONS_ALPHA_ARCHIVE_ROOT` (with explicit setup instructions when no local OPRA archive is configured) and optional runtime symbol exclusions via `OPTIONS_ALPHA_BLOCKLIST` / `OPTIONS_ALPHA_BLOCKLIST_PREFIXES` (`v2_real/universe.py`, `v2_real/gen_setups.py`).
  - Self-contained 100% synthetic offline fixture (`fixtures/v21_synthetic/`) including synthetic OPRA chains, split events, 2x ETF inception gating, 24 setups, counterfactuals, and manifest.
  - Packaging metadata (`pyproject.toml`) with console entry points (`options-alpha-bench`, `options-alpha-score`, `options-alpha-gen-setups`) and updated GitHub Actions CI running the full `pytest` suite and offline demos.

### Changed
- Standardized cache environment variable in the v0.1.0 synthetic harness to `OPTIONS_ALPHA_CACHE` and scrubbed all personal/local identifiers across the repository.
- Expanded offline test coverage from 48 to 145 passing `pytest` tests with zero external data or network requirements.

## [0.1.0] - 2026-11-27

### Added
- **Three-track synthetic options evaluation harness (`bench.py`, `run_model_alpha.py`, `book.py`):**
  - `construction_alpha` track scoring structured JSON defined-risk options trades against a paired 35-DTE baseline under common `-30%` stop and `3-DTE` time-stop rules.
  - `book_backtest` track simulating a `$100k` options book over configurable cadences (`--step`, `--mark-frequency step|daily`) with cash and SPY buy-and-hold comparators, CAGR, Sharpe, and drawdown metrics.
  - Deterministic offline demo (`python bench.py demo`) over pinned `fixtures/sample_prices.json` with paired DTE A/B pricing decomposition, valid mock-book scoring, and invalid-run gating.
- **Evaluation integrity & provenance:**
  - Coverage-gated validity (`verdict: "INVALID"`, `qualifying: false`, nullified alpha/performance fields) and distinct tracking of deliberate cash abstentions vs transport, parse, schema, and semantic action errors.
  - Strict typed JSON schema validation and fsynced JSONL replay checkpoints (`schema.py`).
  - Chronological trading-session decision scheduling, `exit_date >= entry_date` enforcement, and exact-date symbol close-bar requirement for new synthetic fills (`book.py`).
  - Frozen in-memory `PriceSnapshot` / `PriceSnapshotSession` bound before setup selection and hashed into `data_digest`, plus provenance-keyed atomic track caches (`bench.py`, `data.py`).
  - Centralized endpoint normalization and origin-verified `OPENROUTER_API_KEY` / `OPENAI_API_KEY` attachment (`llm_client.py`).
- **Verification & documentation:**
  - 48 offline unit tests covering cache integrity, endpoint auth, schema replay, validity gating, metrics annualization, chronology, exact-bar execution, and frozen data provenance, wired into GitHub Actions CI.
  - Explicit `Python >= 3.11` quickstart instructions and verified measured results in `README.md`.
