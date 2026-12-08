# 3-sft: SFT distillation data from SIX-GYM-SQLite

`sft_data.py` builds verified SFT targets: BIRD-Talon-14B (served with vLLM) is the teacher,
SIX-GYM-SQLite is the data, and the **official** BIRD-CRITIC test-case functions are the
verifier. It runs on a Colab A100; the paths at the top are Colab paths:

| Constant | Expected content |
|---|---|
| `DATA_DIR = /content/six-gym-sqlite` | HF snapshot of `birdsql/six-gym-sqlite` (`train.jsonl`, `database/<db>/<db>_template.sqlite`) |
| `BIRD_RL_DIR = /content/bird-rl` | `git clone` of `bird-bench/BIRD-RL` (for `evaluation/critic/src/test_utils.py`, `db_utils.py` and the prompts) |
| `WORK_DIR = /content/sft_work` | Per-worker DB copies (templates are never touched) |

Two teacher passes:

1. **Unhinted.** Talon answers in BIRD-RL's `<thought>` + `<solution>` format, K samples per
   task, each verified with the task's test cases.
2. **Hinted fallback.** For tasks no unhinted sample solved, Talon sees the gold SQL and
   writes an 80–150-word debugging thought. The thought is kept only if Talon, given the thought
   but not the gold, regenerates SQL that passes (regeneration check). A leak regex also
   rejects thoughts that mention a "correct"/"reference"/"gold" answer.

Key functions: `load_official_helpers()` (imports and patches the official helpers so nothing
commits), `verify()` / `verify_many()` (8 threads), `schema_text()`, `unhinted_messages()`,
`hinted_messages()`, `regen_messages()`, `parse_response()`, `leaks()`.

## Running it

[`notebooks/03_sft_data_talon.ipynb`](../../notebooks/03_sft_data_talon.ipynb) drives everything
on a Colab A100. It runs setup, the gold check, the teacher load (vLLM, fp8 weight-only on
40 GB), pass 1, pass 2, the dataset build, and the **shrink** step that rewrites each verified
thought to 1–3 sentences and keeps it only if Talon can rebuild passing SQL from it. Every round
is appended to `MyDrive/rl-sql-repair/sft_data/`, so reruns skip finished tasks. Set
`PILOT_N = None` for the full run.

## Pilot results (Dec 3–4): `results/talon_pilot_20261204/`

- `pilot_ids.json`: 1,000 SIX-GYM task ids (stratified by category, seed 0).
- `gold_check.jsonl`: gold SQL of those tasks run through `verify()` with a 10 s limit
  (`gold_pass`, `gold_stage`, `gold_error`, `gold_seconds`; `buggy_pass` on a 100-task sample).
- `BIRD-Talon-14b_summary.json`: pilot yield (786 usable, 690 with a verified example,
  1,249 examples, median thought 541 tokens).
- The teacher outputs (`*_unhinted`, `*_hinted`, `*_distill_all`, `*_distill_best`, `*_short`,
  `*_distill_best_short` `.jsonl`) stay in the team Drive (see the [experiment README](../../documents/experiments/suryansh-baseline-sft/README.md)).
  `distill_best_short.jsonl` (551 tasks, ~64-token diagnoses) is the candidate S2 training set.

Results and lessons: [`LEARNINGS.md`](../../documents/experiments/suryansh-baseline-sft/LEARNINGS.md), section 5.

Never point this script at BIRD-CRITIC: it is the test set.
