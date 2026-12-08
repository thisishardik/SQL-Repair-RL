# 2-baseline: zero-shot repair on BIRD-CRITIC-SQLite

`bc_eval.py` is the one-shot evaluation harness behind the 15.7% baseline for
Qwen2.5-Coder-1.5B-Instruct. It is a plain Python module (no model inside). The notebook
`notebooks/02_zero_shot_baseline.ipynb` (Steps 8 and 9) imports it, supplies `build_prompt`
and `generate`, and calls the functions below.

| Function | What it does |
|---|---|
| `download_dbs()` | Fetches the 15 SQLite databases from `birdsql/bird-critic-1.0-sqlite` (~2 GB) into `./bird-critic-sqlite` |
| `make_prompt(ex, build_prompt, informed=True)` | Runs `preprocess_sql` + `issue_sql` to capture the real error or first rows, adds the mentioned tables with 3 sample rows (≤6,000 chars) |
| `generate_all(...)` | Batched generation, cached to JSONL so a Colab disconnect only loses one batch |
| `evaluate(examples, preds, gt=None)` | Proxy metrics always; approximate success rate when `gt` (BIRD's `sol_sql`) is given |
| `grpo_signal(...)` | k samples per task at temperature 0.8 → always / mixed / never solved |

Safety: every statement runs in `BEGIN ... ROLLBACK` on a scratch copy (`./bc_work`) with a
15 s timeout; `run_preprocess` skips the 15 Postgres-only setup statements.

**Scoring is approximate.** It compares result rows with the gold SQL (and table snapshots for
write tasks). It is too lenient on about 10 Management tasks. Publish only numbers from the
official test cases (see `scripts/3-sft/sft_data.py`, which already uses them).

**Private inputs, not in this repo.** The gold answers (`gt_sqlite.jsonl`, from the BIRD team's
`sqlite_sol.zip`) and `results_full.csv` (which has a gold column) stay in Drive. See
`documents/experiments/suryansh-baseline-sft/README.md`.

Outputs of the Nov 25 run (no gold SQL) are in [`results/20261125_0847/`](results/20261125_0847/).
Results and lessons: [`LEARNINGS.md`](../../documents/experiments/suryansh-baseline-sft/LEARNINGS.md).
