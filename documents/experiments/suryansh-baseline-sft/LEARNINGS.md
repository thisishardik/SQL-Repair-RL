# Learnings: RL-SQL Repair, baseline to SFT data (Nov 24 – Dec 4, 2026)

What we learned taking Qwen2.5-Coder-1.5B-Instruct from a toy demo to a validated BIRD-CRITIC
baseline, a researched SFT plan, and a 1,000-task BIRD-Talon-14B distillation pilot.

> **Sources.** The write-ups in this folder, the code in `scripts/2-baseline/`, `scripts/3-sft/` and
> `notebooks/`, the run outputs under `scripts/*/results/`, and the team Drive folder,
> including the Dec 3–4 Talon pilot. Numbers
> marked *(inference)* are derived from those files, not recorded at the time. Everything is
> indexed in this folder's [`README.md`](README.md). Author: Suryansh (baseline evaluation and
> SFT methodology).

## TL;DR

1. **The base model fixes 15.7% of real issues** (one greedy try, 500 BIRD-CRITIC-SQLite tasks),
   and **38% of its fixes don't even run**, mostly because it writes MySQL/Postgres/SQL Server
   syntax. That is a format and dialect problem, not a reasoning one.
2. **GRPO from the base model would mostly get no gradient.** With 4 samples per task, 83% of
   tasks were never solved and only 15% were "sometimes solved". So a short, verified SFT step
   goes first.
3. **Validate the grader before trusting any number.** Scoring gold-as-prediction (99.2%) and
   buggy-as-prediction (3.2%) caught a lenient Management check (buggy passes 13.7%).
4. **Toy bugs predict nothing.** 9 hand-made bugs: 9/9 fixed and 67% "sometimes solved". Real
   issues: 15.7% and 15%.
5. **21% of SIX-GYM gold SQL fails the official verifier** within 10 s in the 1,000-task pilot
   (123 test failures, 89 timeouts). Filtering shrinks the training pool, and the verifier port
   itself needs the same gold/buggy sanity check that the baseline scorer got.
6. **Talon-14B is a productive teacher.** It produced verified examples for 88% of usable pilot
   tasks (69% unhinted, plus 60% of the rest with the gold hint). But its reasoning is long
   (median ~540 tokens) and it says "correct solution" even when it never saw one. A post-hoc
   **shrink** step gets 1–3-sentence diagnoses (median 64 tokens) that still rebuild passing SQL,
   for **551 of 1,000** pilot tasks.

## 1. What the baseline taught us

Source: `scripts/2-baseline/results/20261125_0847/`, [`PROJECT_LOG.md`](PROJECT_LOG.md).

| Category | Issues | Correct | Fix executes | Returns buggy SQL unchanged |
|---|---|---|---|---|
| Query | 284 | 14.5% | 65.8% | 3.9% |
| Personalization | 141 | 11.3% | 57.4% | 7.1% |
| Management | 75 | 28.8% (inflated) | 56.0% | 4.0% |
| **All** | **500** | **15.7%** | **62.0%** | **4.8%** |

- **15.7% is in the expected range.** The published 7B base model scores 27.4%, though that
  used the official scorer and prompt, so the comparison is rough.
- **Failures are mostly dialect:** MySQL `GROUP_CONCAT(... SEPARATOR)` (16 tasks) and
  `JSON_UNQUOTE`, SQL Server `DECLARE`, Postgres `json_each_text` and `information_schema`.
  Also: 11 "incomplete input" errors (probably the 512-token cap; unconfirmed), 3 answers
  against a placeholder `your_table_name`, and 2 timeouts.
- **Context matters a lot.** With no schema and no error in the prompt, 1–2 of 10 fixes looked
  right and the model often echoed the buggy query. With schema, sample rows and the real
  error, only 4.8% are unchanged.
- **Management looks best only because of the scorer.** BIRD-RL reports that one-shot models are
  actually weakest on state-changing tasks. Treat 28.8% as an upper bound.
- **GRPO signal** (60 random issues, 4 samples at T=0.8): always 1.7%, mixed 15.0%, never 83.3%;
  pass@4 = 17%. The per-category split is noisy (only ~9 Management issues).
- **Cost:** about 3.3 s per issue on a Colab T4 (~27 min for 500); the signal check took ~12 min.

## 2. Evaluation engineering

Source: [`scripts/2-baseline/bc_eval.py`](../../../scripts/2-baseline/bc_eval.py).

- **Run every query inside `BEGIN ... ROLLBACK` on a scratch copy**, with a 15 s timeout. The
  500 tasks share 15 databases, so one destructive fix would poison every later task, and copying
  a ~600 MB database per task would take hours.
- **Put the real execution result in the prompt.** Run `preprocess_sql` + `issue_sql` first and
  include the SQLite error, or the first rows when it "ran fine but is wrong". Many issues don't
  throw an error at all.
- **The dataset has Postgres leftovers.** 15 setup statements (`CREATE EXTENSION`,
  `CREATE TYPE`, `$$` functions, duplicate `CREATE TABLE`s) fail in SQLite. Skip them the same
  way for buggy, fix and gold, or the run crashes. The list is in `run_info.json`.
- **Sanity-check the scorer with known answers.** Gold scored as a prediction passes 99.2%
  (misses: 3 timeouts, SQLite_11/411/461, and 4 unexplained, SQLite_51/104/246/363). Buggy
  passes 3.2% overall but **13.7% on Management**: comparing final table contents is too
  lenient for about 10 write tasks.
- **The approximate scorer is for iterating only.** Anything published must come from the
  official test cases (`ex_base` and friends), and those same functions should be the GRPO
  reward.
- **Colab will disconnect.** Cache model outputs to JSONL after every batch, mirror them to
  Drive, and make generation resume from the cache.
- **Strip transaction control from model output.** `BEGIN`/`COMMIT`/`END` are no-ops;
  `ROLLBACK`/`SAVEPOINT`/`VACUUM`/`ATTACH` count as failures, because they would escape the
  sandbox.

## 3. Data

- **SIX-GYM-SQLite is fully public** on Hugging Face (`birdsql/six-gym-sqlite`, CC BY-SA 4.0),
  with gold SQL and test cases: 5,000 tasks (3,094 Query / 1,087 Management / 819
  Personalization) on 13 databases that don't overlap with BIRD-CRITIC's. This was an open
  question until Nov 25.
- **BIRD-RL's Stage-1 SFT data is not released.** Only the script that builds it is. So we build
  our own targets on SIX-GYM's existing tasks, which is consistent with the team's
  "existing datasets only, no data creation" rule.
- **BIRD-CRITIC answers come by email** (bird.bench25@gmail.com, subject tag
  `[bird-critic-1 GT&Test Cases]`; auto-reply within ~30 min, check spam). All 500 SQLite tasks
  matched. **Keep them private** (no public repos, Kaggle datasets or shared notebooks with
  them embedded) and **never train on BIRD-CRITIC**.
- **Avoid the Postgres SIX-GYM** (`six-gym-pg-1.5`): it would make the dialect mixing worse.

## 4. Method: why SFT before GRPO, and what kind

Source: [`SFT_RESEARCH_PLAN.md`](SFT_RESEARCH_PLAN.md) (about 12 papers, 16 decisions).

- **RL reweights; it doesn't add.** GRPO can only sharpen fixes the model can already sample
  (Yue et al. 2025). With 83% of tasks never solved, something has to add ability first.
- **At 1.5B, SFT does most of the work.** In SLM-SQL's 1.5B ablation, removing SFT cost 8.89
  points and removing RL cost 4.17. BIRD-RL Stage 1 alone took 7B from 26.2% to 35.2%.
- **Keep reasoning short for ≤3B models** ("Small Models Struggle to Learn from Strong
  Reasoners"): 1–3 sentences, ≤200 tokens.
- **The risk is diversity collapse.** SFT raises pass@1 but can lower pass@k, which GRPO needs.
  Guards: ≤2 epochs, mix in the model's own passing samples, choose checkpoints on pass@8 and
  mixed share (not pass@1 alone), and keep WiSE-FT weight averaging as a fallback. If SFT still
  hurts, plan B is LUFFY-style teacher samples inside GRPO groups.
- **Teacher: BIRD-Talon-14B, not an API model.** It scores 48.0% on BIRD-CRITIC-SQLite, above
  Claude-Sonnet-4.5's 41.8% (BIRD-RL's own teacher), and runs free on the A100. It was trained on
  SIX-GYM, so its SIX-GYM accuracy says nothing about its quality. Its licence isn't stated
  (needs team sign-off).
- **Unhinted first, hinted only as a fallback.** An answer produced without seeing the gold
  can't leak it. For the hard tasks, hint with the gold and require the regeneration check.
- **Measure on held-out SIX-GYM databases, not BIRD-CRITIC.** Score BIRD-CRITIC only at
  milestones, so we don't tune on the test set.
- **Agree on the go/no-go bar before seeing results:** proposed ≥30% "sometimes solved" at 8
  samples (today 15% at 4).
- **Reward:** BIRD-RL found sparse pass/fail beat partial-credit rewards at 7B (44.4% vs 42.8%),
  while Reasoning-SQL favours partial rewards. Testing this at 1.5B is a candidate research
  contribution, and it fits the team's V0 binary reward.

## 5. Dec 3: building verified SFT data

Source: [`scripts/3-sft/sft_data.py`](../../../scripts/3-sft/sft_data.py), `scripts/3-sft/results/talon_pilot_20261204/`.

### Engineering lessons from wiring in the official verifier

- **The official helpers manage transactions themselves.** `db_utils`/`test_utils` from
  bird-rl commit, roll back and set PRAGMAs. `sft_data.py` swaps in its own
  `perform_query_on_sqlite_databases` and `execute_queries`, and must patch them in **both**
  module namespaces, because `ex_base` looks the names up in its own module.
- **Tests that open their own connection must see the sandbox state.** The active
  connection is kept thread-local and handed to any test that passes `conn=None`.
- **Use one private DB copy per (thread, database) plus BEGIN/ROLLBACK per candidate.** That
  gives 8 parallel workers with no per-task copy, and the templates are never touched.
- **Timeouts come from a SQLite progress handler with a deadline.** It stops runaway recursive
  CTEs, and an "interrupted" error is classified as a timeout.
- **Split statements with `sqlite3.complete_statement`**, not `split(";")`, so semicolons
  inside strings and trigger bodies survive.
- **Like the official code, ignore errors in `preprocess_sql`.**
- **Schema text follows BIRD-RL's "after preprocess" format:** CREATE statements plus first 3
  rows (temp tables included), cells clipped to 80 chars, 12,000-char cap.
- **The hinted prompt is BIRD-RL's thought-generation prompt with the length cut** from
  "300–500 words" to "80–150 words". A leak regex rejects thoughts that mention a
  correct/reference/gold answer, and the regeneration check re-asks Talon with the thought but
  without the gold.

### Pilot gold check: 1,000 SIX-GYM tasks, all 13 databases

Source: `scripts/3-sft/results/talon_pilot_20261204/gold_check.jsonl`.

| | Query | Management | Personalization | All |
|---|---|---|---|---|
| Tasks | 619 | 217 | 164 | 1,000 |
| Gold passes official verifier | 77.1% | 81.6% | 80.5% | **78.6%** |

- **Failures:** 123 `test_failed` (52 of them `ex_base returned 0 but expected 1`), 89
  timeouts, 2 execution errors.
- **Buggy SQL passes 0 of 100 sampled**, versus 3.2% (13.7% on Management) under the
  approximate scorer. The official verifier is strict, which is what a reward needs.
- **Arctic filter yield:** gold passes **and** runs in ≤5 s on 733 of 1,000 tasks. Applied to all
  5,000 that would leave roughly 3,650 *(inference: a linear extrapolation)*.
- **Per-database gold pass varies widely:** from 64% (netflix) and 66% (employees) up to 98%
  (book_publishing_company). Timeouts cluster in olympics (18), employees (15), airline (12) and
  netflix (10). This should inform which 2 databases are held out for dev.
- **The 10 s gold limit was deliberate.** The notebook gives gold 10 s because the plan drops
  tasks whose gold takes over 5 s anyway, so the 89 timeouts are tasks the filter would remove
  regardless. Candidates then get 20 s, since a correct fix runs about as fast as gold.
- **Check the verifier port before blaming the data.** BIRD-CRITIC gold passed 99.2% under the
  approximate scorer; SIX-GYM gold passes 78.6% under our port of the official one. Before
  discarding 21% of tasks, compare a sample of `test_failed` cases against the unmodified
  official harness. It is the same lesson as section 2.

### Talon-14B distillation pilot (Dec 3–4)

Source: [`notebooks/03_sft_data_talon.ipynb`](../../../notebooks/03_sft_data_talon.ipynb) (with outputs),
[`scripts/3-sft/results/talon_pilot_20261204/BIRD-Talon-14b_summary.json`](../../../scripts/3-sft/results/talon_pilot_20261204/BIRD-Talon-14b_summary.json).
The data files are in the team Drive (`sft_data/`).

**Funnel** (1,000 tasks, stratified by category, seed 0):

| Step | Tasks | Share |
|---|---|---|
| Selected | 1,000 | |
| Gold passes its own tests within 10 s ("usable") | 786 | 78.6% of selected |
| Pass 1, unhinted: solved in ≥1 of 4 samples | 545 | 69.3% of usable |
| Pass 2, hinted: recovered via gold-hinted thought + regeneration check | 145 | 60.2% of the 241 unsolved |
| **At least one verified example** (1,249 distinct examples) | **690** | **87.8% of usable** |
| **Verified example with a short (1–3 sentence) diagnosis** | **551** | 70.1% of usable, 55% of selected |

- **By category,** unhinted solve rates are Management 72.9%, Personalization 73.5% and Query
  66.9%. Tasks with any verified example: 92.1% / 87.9% / 86.2%. Management is not the weak spot
  for the teacher.
- **Of the samples, 55.3% pass.** Failures: 1,107 `test_failed`, 219 `exec_error`, 53 timeouts,
  21 empty, 6 test-code errors. Only 0.6% hit the 2,048-token limit.
- **Talon's SIX-GYM accuracy is partly memory.** It was trained on SIX-GYM, so 55% of single
  samples passing here (against 48% one-try on BIRD-CRITIC) says little about its quality on
  unseen data. That's fine for making targets, since every target is verified.
- **Throughput on a 40 GB A100:** Talon-14B ran with vLLM, **fp8 weight-only** (15.5 GiB of
  weights, 16K context, ~101K-token KV cache). bf16 (~30 GB) would leave little room for KV.
  Pass 1 took 3.2 s per task for 4 samples (42 min for 786 tasks), pass 2 about 3.6 s per task,
  and shrink about 1.7 s per row. Overlapping GPU generation with CPU verification (the next
  round generates while the current one is checked) kept the GPU busy.
- **The full run should take hours, not days.** The pilot reuses its finished tasks, so scaling
  up means setting `PILOT_N = None`. Expect roughly 2,700 short verified examples from all
  5,000 tasks *(inference: a linear extrapolation of 55%)*.

**Reasoning length.** Talon writes long thoughts. Passing unhinted thoughts have a median of
593 tokens (p90 760), and **none** are ≤200 tokens. The one-per-task "best" set has a median of
541 (min 210, p90 709). Two fixes were tried on the same 100 tasks:

| Approach | Solved in 4 tries | Samples passing | Thought tokens (median) | Leak phrases |
|---|---|---|---|---|
| Original BIRD-RL prompt | 66% | 52% | 584 | 80.6% (all of pass 1) |
| Ask for 1–3 sentences up front | 65% | 53% | 203 | 44% |
| **Shrink afterwards** (rewrite verified thought to ≤60 words, then rebuild-check) | n/a | 75.9% of rewrites rebuild passing SQL | **64** (p90 82) | stricter filter applied |

- **Asking for brevity costs no accuracy** but only gets thoughts down to ~200 tokens.
- **Shrinking afterwards gets the 1–3 sentences the 1.5B student needs**, and the rebuild check
  keeps only notes that still lead to passing SQL. 95% of rewrites produce a clean note, and 551
  of 690 tasks keep a short example (481 from unhinted, 70 from hinted).

**The leak regex does not work as a filter for Talon.** 80.6% of passing **unhinted** thoughts
(which never saw the gold) trip it, against 73.4% of hinted ones. The top phrases are
"correct solution" (893), "ground truth" (272), "the solution uses" (227) and "gold" (66). Talon
talks as if it holds a reference answer, probably because its BIRD-RL Stage-1 training thoughts
were written by a teacher that did *(inference)*. Phrase matching can't separate leakage from
style. What works is the **regeneration/rebuild check** (can the SQL be rebuilt from the thought
alone?) plus rewriting the note under a stricter phrase filter, as the shrink step does.

### Gaps between the plan and the code to settle before training

- **Output format.** The plan says `<think>` + one ```sql block. The teacher answers in
  BIRD-RL's `<thought>` + `<solution>`. Pick one format for SFT targets, and make the GRPO
  reward parser match it.
- **Prompt.** The plan says SFT, eval and GRPO all use `bc_eval`'s prompt (6,000-char schema
  plus the real execution error). The teacher's prompt is BIRD-RL's (up to 12,000-char schema,
  **no execution error**). The student prompt is to be built in the SFT notebook, re-rendering
  each input with the eval/GRPO prompt.
- **Target set.** `distill_best.jsonl` (long thoughts, 690 tasks) or
  `distill_best_short.jsonl` (short, 551 tasks)? The research favours short for ≤3B models.
  Comparing them is a cheap variant of S2.

## 6. Assumptions that changed

| Earlier assumption | What we found |
|---|---|
| SIX-GYM raw tasks and tests might not be public | They are, on HF, with gold and tests |
| Free tiers only, so LoRA + 4-bit | Colab A100 this month, so full fine-tuning in bf16 (LoRA only if back on T4) |
| SFT warm-up is optional | Needed: 83% never solved and 38% non-executing fixes |
| Reward with partial credit and a format bonus | Execution against the official test cases (BIRD-RL: fraction passed); the team's V0 is binary pass/fail |
| BIRD-RL's teacher (Claude-Sonnet-4.5) is the obvious choice | BIRD-Talon-14B is stronger on this benchmark and free |
| The toy demo shows feasibility | Toy bugs say nothing about real ones (9/9 vs 15.7%) |
| BIRD-CRITIC gold would be easy to get | It needs an email request and must stay private |
| A phrase regex catches thoughts that leak the gold | Talon says "correct solution" in ~80% of thoughts even without seeing gold; rely on the rebuild check |
| Prompting for 1–3 sentences gives short thoughts | Only down to ~200 tokens; a post-hoc shrink + rebuild check reaches ~64 |
| Talon-14B in bf16 fits the 40 GB A100 | It loads, but fp8 weight-only (15.5 GiB) leaves room for a useful KV cache |

## 7. Working practices worth keeping

- **Always flag weak numbers:** Management is inflated, the scorer is approximate, the 7B
  comparison is rough, and the signal check is small.
- **Label how deeply each paper was read** (full text / key sections / abstract / search
  excerpt only). WiSE-FT, "SFT or RL?" and the on-policy distillation blog are excerpt-only, so
  check them before citing.
- **Present proposals as proposals.** Of 16 SFT decisions, 3 need a team call: the teacher
  licence, the dev databases and the 30% bar.
- **Save every run to Drive** in its own timestamped folder (`bird_critic_runs/<YYYYMMDD_HHMM>/`),
  with the code version that produced it. Keep only shareable outputs in git.

## 8. Open questions and next steps

Team decisions:

- [ ] Approve BIRD-Talon-14B as teacher (licence not stated; fallback Qwen2.5-Coder-32B AWQ)
- [ ] Pick the 2 held-out SIX-GYM databases, using the per-database gold-pass and timeout counts above
- [ ] Agree on the GRPO go/no-go bar (proposed ≥30% mixed at 8 samples)
- [ ] Decide who ports the official verifier into `bc_eval` (evaluation, SFT and GRPO all need it)

Work:

- [x] Talon pilot on 1,000 tasks: unhinted + hinted passes, distill sets, short-diagnosis shrink
- [ ] Diff a sample of the 123 gold `test_failed` tasks against the unmodified official harness
- [ ] Full Talon run (`PILOT_N = None`) after the teacher sign-off, then the self-samples (8 per task, keep ≤2)
- [ ] Settle the target format and student prompt (section 5); build the SFT notebook
- [ ] Train S1 (gold SQL only), then S2 (long vs short thoughts), S3, S4; select on dev by pass@1, pass@8 and mixed share
- [ ] Re-score the baseline with the official test cases (fixes the Management number)
- [ ] Re-run the baseline at 1,024 tokens to confirm the truncation theory; inspect SQLite_51/104/246/363
