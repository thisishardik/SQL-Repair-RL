# RL-SQL Repair: Project Log

Nov 25, 2026 · @Suryansh

## Overview

We are using RL (GRPO) to teach Qwen2.5-Coder-1.5B-Instruct to repair broken SQLite queries in one shot. Its zero-shot baseline on BIRD-CRITIC-SQLite is 15.7%.

- **Task:** given the relevant schema (with sample rows), the user's issue, the buggy SQL and the real SQLite error or wrong output from running it, return one corrected query. Single turn, no tool calls.
- **Reward:** run the fix and score the fraction of test cases it passes, as in BIRD-RL.
- **Model:** Qwen2.5-Coder-1.5B-Instruct (Apache 2.0). Alternatives: Qwen2.5-Coder-3B, Qwen3.5 0.8B / 2B.
- **Stack:** Hugging Face TRL (GRPO) with Unsloth, LoRA and 4-bit loading.
- **Compute:** free tiers only (Colab T4, Kaggle). Practical limits: 4 to 8 samples per prompt, 256 to 512 output tokens, a few thousand training examples.
- **Reference paper:** BIRD-RL (arXiv 2610.29426). Our setup matches its Stage 1 (SFT warm-up) plus Stage 3 (single-turn GRPO).

**Decisions made**

1. Use existing datasets only. No custom bug-injection pipeline, and data creation is not a contribution.
2. One-shot repair, not a multi-turn agent.
3. Train on SIX-GYM-SQLite, evaluate on BIRD-CRITIC-SQLite. Their databases don't overlap, so evaluation is on unseen databases.

## Datasets and evaluation setup

The evaluation side is fully built and validated. The training side (SIX-GYM-SQLite) is not set up yet.

| Dataset | Role | Size | Status |
| --- | --- | --- | --- |
| SIX-GYM-SQLite | Training | \~5,000 tasks, 13 database domains | Released with BIRD-RL. Not yet confirmed that raw tasks and test cases are public. |
| [BIRD-CRITIC-SQLite](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite) | Evaluation | 500 issues (284 Query, 141 Personalization, 75 Management), 15 databases (\~2 GB) | Ready. Answers (`sol_sql` + `test_cases`) received from the BIRD team on 2026-11-24. |

**How our evaluation harness (`bc_eval.py`) works**

- **Prompt context:** runs each task's setup SQL plus the buggy SQL to capture the real error or wrong output. Adds the tables the issue mentions, with 3 sample rows each, capped at 6,000 characters.
- **Safety:** every query runs inside BEGIN ... ROLLBACK on a scratch copy of the database, with a 15-second timeout. Nothing persists.
- **Setup quirks:** 15 setup statements are Postgres leftovers (e.g. `CREATE EXTENSION`) that SQLite rejects. They are skipped, the same way for the buggy SQL, the fix and the gold answer.
- **Scoring (approximate):** a fix passes if its result rows match the gold SQL's, ignoring row order unless gold sorts. For INSERT/UPDATE/DELETE tasks, every table the gold SQL changes must also end up identical.
- **Not used yet:** the official `test_cases` functions. Any number we publish should come from the official scorer at [bird-bench/BIRD-CRITIC-1](https://github.com/bird-bench/BIRD-CRITIC-1).

## Status at a glance

The baseline is measured. The next decision is whether to add an SFT warm-up before GRPO, and the numbers point to yes.

| Metric | Value | Notes |
| --- | --- | --- |
| BIRD-CRITIC baseline, one greedy attempt | **15.7%** | Our approximate scorer. 15.8% on the 493 tasks it scores reliably. |
| Published Qwen2.5-Coder-7B base | 27.4% | [Official scorer and prompt](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite). Rough comparison only. |
| Fixes that execute at all | 62.0% | 38% fail, mostly from writing MySQL, Postgres or SQL Server syntax. |
| GRPO signal: tasks with mixed results at 4 samples | 15% | 60 issues sampled. 83% never solved, so they give GRPO no signal. |
| Scorer check: gold / buggy SQL scored as fixes | 99.2% / 3.2% | Reliable, except Management (buggy passes 13.7%). |
| Toy demo (9 hand-made bugs) | 9 / 9 | Too easy to predict real performance. |

## Findings

The 1.5B model fixes about 1 in 6 real issues, and GRPO from the base model would learn from only about 15% of prompts.

### BIRD-CRITIC baseline (one greedy attempt, schema and real error in the prompt)

| Category | Issues | Correct | Fix executes | Returns buggy SQL unchanged |
| --- | --- | --- | --- | --- |
| Query | 284 | 14.5% | 65.8% | 3.9% |
| Personalization | 141 | 11.3% | 57.4% | 7.1% |
| Management | 75 | 28.8% (inflated) | 56.0% | 4.0% |
| All | 500 | 15.7% | 62.0% | 4.8% |

With no schema and no error in the prompt (10 issues), only 1 or 2 fixes looked right, and many just returned the buggy SQL. Giving the model real context clearly helps.

### Scorer sanity check

- **Gold SQL scored as a fix: 99.2%.** 7 of 500 miss: 3 time out even for gold (SQLite\_11, 411, 461), and 4 fail for reasons not yet checked (SQLite\_51, 104, 246, 363).
- **Buggy SQL scored as a fix: 3.2% overall, 13.7% on Management.** The table-comparison check is too lenient for about 10 write tasks, so the Management score is inflated until we use the official test cases.

### GRPO signal (60 random issues, 4 samples each at temperature 0.8)

| Category | Always solved | Mixed (learnable) | Never solved |
| --- | --- | --- | --- |
| Query | 2.9% | 8.8% | 88.2% |
| Personalization | 0% | 11.8% | 88.2% |
| Management | 0% | 44.4% | 55.6% |
| All | 1.7% | 15.0% | 83.3% |

GRPO only learns from tasks with mixed results, so about 85% of prompts would give zero gradient. The toy demo had 67% mixed, which shows toy bugs don't predict real behavior. Management had only about 9 issues in this sample, so its split is noisy.

### Why fixes fail

- **Wrong SQL dialect (the main cause):** MySQL `GROUP_CONCAT(... SEPARATOR)` (16 tasks) and `JSON_UNQUOTE`, SQL Server `DECLARE`, Postgres `json_each_text` and `information_schema`.
- **"incomplete input" errors (11 tasks):** probably answers cut off at 512 tokens. Not yet confirmed.
- **Placeholder answers (3 tasks):** queries against `your_table_name` instead of a real table.
- **Timeouts (2 tasks).**

## Done so far

Newest first. Add a row whenever something is finished.

| Date | What | Result |
| --- | --- | --- |
| 2026-11-25 | SFT research and plan (see the SFT doc linked under Plan) | SIX-GYM-SQLite is fully public on Hugging Face, with gold SQL and test cases. BIRD-RL's Stage 1 SFT data isn't released, only the script that builds it. |
| 2026-11-25 | GRPO signal check on 60 BIRD-CRITIC issues (4 samples each) | 15% mixed, 83% never solved. About 12 min on a T4. |
| 2026-11-25 | Scored the baseline against the official answers, with a scorer sanity check | 15.7% overall. Scorer validated (gold 99.2%, buggy 3.2%). |
| 2026-11-25 | Saved all results to Google Drive | Run folder `20261125_0847` |
| 2026-11-24 | Received answers and test cases from the BIRD team | All 500 SQLite tasks matched |
| 2026-11-24 | Full 500-issue generation run, schema and real errors in the prompt | \~3.3 s per issue on a Colab T4 (\~27 min) |
| 2026-11-24 | Built the evaluation harness (`bc_eval.py`) and notebook Steps 8 and 9 | Tested on mock databases. Fixed a crash on Postgres-only setup statements. |
| 2026-11-24 | Looked at 10 real issues with no schema or error in the prompt | 1 or 2 of 10 plausible, many unchanged buggy SQL |
| 2026-11-24 | Toy feasibility demo (9 hand-made bugs) | 9/9 greedy; 67% mixed at 4 samples |
| Before | Chose datasets and the one-shot setup; read the BIRD-RL main paper | Appendices not read yet |

## Plan and next steps

In priority order. The goal is to raise the share of mixed-result tasks before spending compute on GRPO.

SFT methodology and the ablation plan: [SFT Approach for RL-SQL Repair: Research and Plan](https://claude.ai/artifact/4kYbYterjMWdgQFZrTNscm).

**Evaluation**

- [ ] Wire the official `test_cases` into the scorer. This fixes the inflated Management number, and the same code becomes the GRPO reward.
- [ ] Re-run with `MAX_NEW_TOKENS` = 1024 to check whether the 11 "incomplete input" errors are truncation.
- [ ] Raise the timeout for SQLite\_11, 411 and 461, and inspect why gold fails on SQLite\_51, 104, 246 and 363.

**Training data**

- [x] Confirm that SIX-GYM-SQLite raw tasks and test cases are public in the BIRD-RL repo, and whether its Stage 1 SFT data is released.
- [ ] Build the one-shot converter for SIX-GYM tasks: run each buggy query once and store the error or result summary. Start with read-only tasks.
- [ ] Filter by difficulty: sample 4 to 8 fixes per training task and keep the ones with mixed results for GRPO.

**Training**

- [ ] Short SFT warm-up (BIRD-RL Stage 1 style) to stop the SQL dialect mix-ups. Re-measure accuracy and the mixed share afterwards.
- [ ] Compare Qwen2.5-Coder-3B: baseline plus GRPO signal check, to see whether it is worth the extra memory.
- [ ] GRPO run with TRL and Unsloth (LoRA, 4-bit), reward = fraction of test cases passed.
- [ ] Final evaluation on BIRD-CRITIC-SQLite with the official scorer, reported per category.

## Open questions

- **SFT warm-up before GRPO?** The numbers say yes. Still open: which data. BIRD-RL's Stage 1 used 4,982 teacher-written fixes. Is that set released?
- **Sparse or partial reward at 1.5B?** BIRD-RL found pass/fail beat partial-credit rewards at 7B (44.4% vs 42.8%), while Reasoning-SQL favors partial rewards. Testing this at 1.5B is a candidate research question.
- **1.5B or 3B?** It depends on the 3B signal check and what fits on free-tier GPUs.
- **Output budget:** is 512 tokens enough, or is it causing the "incomplete input" errors?
- **Write tasks during GRPO:** the rollback approach works for evaluation. Does it hold up for thousands of training rollouts, or do we need fresh database copies?
- **Official scorer:** does the SQLite path in the BIRD-CRITIC repo run without Docker, as its dataset page says?
- **Team roles:** who owns training, data and evaluation?

## Files and where things live

All run outputs are in Google Drive under `MyDrive/rl-sql-repair/bird_critic_runs/`, one timestamped folder per save.

| What | Where | Notes |
| --- | --- | --- |
| Notebook | `qwen_sql_repair_demo_v2.ipynb` | Steps 1 to 7: toy demo. Step 8: full BIRD-CRITIC eval. Step 9: GRPO signal check. |
| Eval harness | `bc_eval.py` (run folder, and the `%%writefile` cell in Step 8) | Use the patched version, which has `run_preprocess`. |
| Per-task results | `results_full.csv` | One row per issue: issue, buggy SQL, model fix, raw output, error, verdict, gold SQL. |
| Raw model outputs | `preds_qwen1.5b_informed.jsonl` | Restoring this file lets a run resume after a Colab disconnect. |
| Summary tables | `summary.csv`, `s_gold.csv`, `s_bug.csv`, `s_sig.csv`, `df_*.csv` | Category tables and per-task scorer output. |
| Answers | `gt_sqlite.jsonl` (from `sqlite_sol.zip`) | Private. See the rules below. |
| Databases | Re-download from [Hugging Face](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite) (\~2 GB) | Not saved to Drive. |

**Rules for the BIRD-CRITIC answers**

- Keep them private: no public repos, no public Kaggle datasets, no shared notebooks with them embedded.
- BIRD-CRITIC is for evaluation only. Never train on it.
- Report the official scorer's number in anything we publish.
