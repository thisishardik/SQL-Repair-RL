# **Baseline: Zero-Shot Repair on BIRD-CRITIC-SQLite**

Before any training, we measured how well the initial policy, Qwen2.5-Coder-1.5B-Instruct, repairs real user SQL issues on its own. This baseline is the number SFT and GRPO must improve. It also tells us whether execution-based RL has enough signal to start from.

Results are as of November 25, 2026\.

# **Evaluation Setup**

**Benchmark.** BIRD-CRITIC-SQLite: 500 real user SQL issues adapted from Stack Overflow, on 15 SQLite databases. There are three categories: Query (284 issues), Personalization (141) and Management, meaning INSERT/UPDATE/DELETE and schema changes (75).

Each repair task consists of:

* Database schema: the tables the issue mentions, with 3 sample rows each (capped at 6,000 characters)

* Natural-language issue description

* Broken SQL query

* Execution diagnostic: the real SQLite error, or the first rows of the wrong result

**Inference.** One greedy attempt per issue, up to 512 new tokens, on a Colab T4 GPU (about 3.3 s per issue).

**Sandbox.** Each task's setup SQL, the buggy query and the model's fix run inside a transaction that is rolled back afterwards, on a scratch copy of the database, with a 15-second timeout. Fifteen setup statements are Postgres-only leftovers that SQLite rejects. They are skipped the same way for the buggy SQL, the fix and the gold answer.

# **Scoring**

During evaluation, the gold SQL is executed first to obtain a reference result. The gold query and its result are never shown to the model. A candidate fix is correct if:

correct(ŷ) \= 1   if rows(ŷ) \= rows(y\*) as multisets (ordered if y\* has a top-level ORDER BY)  
and, for write tasks, every table changed by y\* ends in the same state  
correct(ŷ) \= 0   otherwise (no SQL extracted, execution error, timeout, wrong result)

This approximates the official test-case scorer. To check it, we scored the gold SQL as if it were a prediction (99.2% pass; 7 of 500 miss, 3 from timeouts) and the buggy SQL (3.2% pass). On Management tasks, the buggy SQL passed 13.7%, so the table-state check is too lenient for about 10 write tasks. Management scores are inflated until the official test cases are wired in. Reported numbers will use the official scorer.

# **Results**

| Category | Issues | Correct | Fix executes | Unchanged buggy SQL |
| :---- | :---- | :---- | :---- | :---- |
| Query | 284 | 14.5% | 65.8% | 3.9% |
| Personalization | 141 | 11.3% | 57.4% | 7.1% |
| Management | 75 | 28.8%\* | 56.0% | 4.0% |
| **All** | **500** | **15.7%** | **62.0%** | **4.8%** |

*\*Inflated by scorer leniency on write tasks. For reference, the published score for Qwen2.5-Coder-7B-Instruct is 27.4% (official scorer, different prompt).*

# **Failure Analysis**

* **38% of fixes do not execute.** The main cause is writing other SQL dialects: MySQL GROUP\_CONCAT(... SEPARATOR) (16 tasks) and JSON\_UNQUOTE, SQL Server DECLARE, and Postgres json\_each\_text and information\_schema.

* **11 "incomplete input" errors,** most likely answers cut off at the 512-token limit (not yet confirmed).

* **3 placeholder answers** that query your\_table\_name instead of a real table.

* **Context matters.** In a 10-issue pilot with no schema and no diagnostic in the prompt, only 1 or 2 fixes looked plausible and many returned the buggy SQL unchanged. With full context, only 4.8% are unchanged.

# **Learning Signal Available to GRPO**

GRPO samples several candidates per task and learns only from tasks where some candidates succeed and others fail. We sampled k \= 4 fixes per issue at temperature 0.8 on 60 random issues, and classified each issue by its number of correct samples cᵢ:

always solved: cᵢ \= k        mixed (learnable): 0 \< cᵢ \< k        never solved: cᵢ \= 0

| Category | Always solved | Mixed (learnable) | Never solved |
| :---- | :---- | :---- | :---- |
| Query | 2.9% | 8.8% | 88.2% |
| Personalization | 0.0% | 11.8% | 88.2% |
| Management (about 9 issues) | 0.0% | 44.4% | 55.6% |
| **All (60 issues)** | **1.7%** | **15.0%** | **83.3%** |

*pass@4 \= 17%. The Management split is based on very few issues and is noisy.*

# **Takeaways**

* The zero-shot baseline is **15.7%**. Most failures are dialect and formatting errors rather than wrong logic.

* Starting GRPO directly from the base model, only about 15% of prompts would produce a gradient. The other 85% would waste rollout compute.

* This motivates a short supervised fine-tuning (SFT) stage before GRPO, described in the next section.

# **Supervised Fine-Tuning (SFT) Methodology**

The objective of SFT is to give the policy a strong starting point for GRPO. It should fix the dialect and format errors that dominate the baseline, and raise the share of tasks where the model sometimes succeeds, which is where GRPO gets its learning signal. SFT is not meant to be the final model, so it is kept short to preserve output diversity for RL.

The design follows Stage 1 (reasoning imitation) of BIRD-RL, scaled down for a 1.5B model. The overall pipeline is:

1. **SFT warm-up:** verified repair demonstrations on SIX-GYM-SQLite

2. **GRPO V0:** binary execution reward, on tasks the SFT model solves only sometimes

3. **Evaluation:** BIRD-CRITIC-SQLite with the official scorer, at milestones only

# **Motivation**

* **On-policy RL sharpens; it does not add.** Yue et al. (2025) find that reasoning paths in RL-trained models already exist in the base model. With 83% of tasks never solved, GRPO alone cannot reach them.

* **SFT stabilizes the output format for RL** (Chu et al., 2025), which targets our 38% non-executable fixes.

* **Evidence on SQL.** In SLM-SQL's 1.5B ablation (2025), removing SFT cost 8.89 points and removing RL cost 4.17. BIRD-RL's Stage 1 alone lifted a 7B model from 26.2% to 35.2% on BIRD-CRITIC-SQLite. Arctic-Text2SQL-R1 found that stronger SFT checkpoints consistently produced better RL results.

* **The risk.** SFT can collapse diversity: pass@1 rises while pass@k falls (WiSE-FT, 2025). We limit training to 2 epochs and track pass@8 at every checkpoint.

# **Training Data**

**SIX-GYM-SQLite** (Hugging Face: birdsql/six-gym-sqlite, CC BY-SA 4.0): 5,000 repair tasks on 13 SQLite databases. There are 3,094 Query, 1,087 Management and 819 Personalization tasks. Each task has the same fields as BIRD-CRITIC (issue, buggy SQL, setup SQL, gold SQL, test cases), and its databases do not overlap with BIRD-CRITIC's.

* **Dev split:** 2 held-out databases (about 400 to 500 tasks, covering all three categories), used for checkpoint selection and ablations.

* **Filtering:** drop tasks whose gold SQL fails, runs longer than 5 seconds, or (for queries) returns an empty result (following Arctic-Text2SQL-R1).

* **BIRD-CRITIC-SQLite** is never used for training or tuning.

# **Target Construction**

Each training example pairs the exact prompt used in evaluation and GRPO with a verified target response. Targets come from three sources:

1. **Teacher, unhinted.** BIRD-Talon-14B (48.0% on BIRD-CRITIC-SQLite, rank 2 on the leaderboard, run locally on an A100) solves each training task with up to 4 samples. We keep the shortest sample that passes the test cases. Because the teacher never saw the gold SQL, its reasoning cannot leak the answer.

2. **Teacher, hinted (fallback).** For tasks the teacher never solves, it is shown the gold fix and asked for a 1 to 3 sentence diagnosis. The example is kept only if the fixed SQL can be regenerated from the diagnosis alone and passes the tests (BIRD-RL's regeneration check).

3. **Self-samples.** The base 1.5B model samples 8 fixes per task at temperature 0.8. We keep at most 2 distinct passing fixes per task. This keeps training close to the model's own output distribution (rejection-sampling fine-tuning).

A candidate target t for task x is admitted only if it passes verification:

keep(x, t) \= 1   iff   tests(x, sql(t)) pass  ∧  len(think(t)) ≤ 200 tokens  ∧  ¬leak(t)

Here leak(t) flags diagnoses that mention a "correct", "gold" or "reference" answer. Short reasoning is deliberate: models of 3B parameters or less learn worse from long teacher reasoning chains (Li et al., 2025).

# **Output Format**

Every target follows one format, which the GRPO reward parser also uses:

\<think\>  
1 to 3 sentences: what is wrong and how to fix it  
\</think\>  
\`\`\`sql  
corrected statement(s), separated by semicolons  
\`\`\`

# **Training Configuration**

| Setting | Value | Rationale |
| :---- | :---- | :---- |
| Method | Full fine-tuning, bf16, A100 | BIRD-RL and SLM-SQL fine-tuned fully; affordable at 1.5B |
| Learning rate | 1e-5, cosine schedule, 3% warm-up | BIRD-RL used 1e-5; SLM-SQL used 2e-5 |
| Epochs | 2 (checkpoint every half epoch) | Fewer epochs protect diversity for GRPO |
| Effective batch size | 16 | Same as BIRD-RL |
| Max sequence length | 4,096 tokens | Covers the schema context cap |
| Loss | Completion tokens only | Prompt tokens are not trained on |
| Prompt | Identical to evaluation and GRPO | Avoids train/test format mismatch |
| Tooling | TRL SFTTrainer; vLLM for sampling | Shared official test-case verifier |

# **Experiments**

Four ablations, one seed each, decide the final recipe before GRPO:

| Run | SFT data | Question answered |
| :---- | :---- | :---- |
| S0 | None (baseline: 15.7%) | Reference point |
| S1 | Gold SQL only, no reasoning | How much does plain format and dialect fixing give? |
| S2 | Teacher reasoning \+ fix (sources 1 and 2\) | Does short reasoning beat the bare answer at 1.5B? |
| S3 | S2 \+ self-samples (source 3\) | Does on-policy data protect pass@8 and the mixed share? |
| S4 | Best of S1 to S3 \+ 15% SynSQL-2.5M SQLite text-to-SQL data | Do the remaining dialect errors disappear? |

*A 200-task pilot of target construction runs first, to measure the yield of verified examples, reasoning length and leakage.*

# **Checkpoint Selection and Handoff to GRPO**

Every checkpoint is evaluated on the SIX-GYM dev split, per category, with these metrics: greedy pass@1, pass@8 at temperature 0.8, the mixed-result share at k \= 8, the share of fixes that execute, the dialect-error count, the no-op rate and the average output length.

* **Selection rule:** the highest greedy pass@1 among checkpoints whose pass@8 is at least the base model's. Ties go to the higher mixed share.

* **Fallback:** if pass@8 drops, average the SFT weights with an earlier checkpoint (WiSE-FT).

* **Go/no-go for GRPO:** a mixed-result share of at least 30% at k \= 8 on training tasks (baseline: 15% at k \= 4).

* **GRPO task pool:** training tasks where the selected checkpoint has mixed results at k \= 8\.

# **Open Decisions**

* Approve BIRD-Talon-14B as the teacher. Its model page does not state a licence; the BIRD-RL code repository is MIT.

* Choose the 2 held-out dev databases after counting tasks per database.

* Agree on the go/no-go threshold for GRPO before seeing results.

# **References**

* Qu et al. BIRD-RL: Scaling Agentic Reinforcement Learning over Stateful Data-Centric Environments. arXiv:2610.29426, 2026\.

* SWE-SQL: Illuminating LLM Pathways to Solve User SQL Issues in Real-World Applications. arXiv:2506.18951, 2025\.

* Sheng and Xu. SLM-SQL: An Exploration of Small Language Models for Text-to-SQL. arXiv:2507.22478, 2025\.

* Yao et al. Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL. arXiv:2505.20315, 2025\.

* Li et al. Small Models Struggle to Learn from Strong Reasoners. arXiv:2502.12143, 2025\.

* Yue et al. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? arXiv:2504.13837, 2025\.

* Chu et al. SFT Memorizes, RL Generalizes. arXiv:2501.17161, 2025\.

* Weight Ensembling Improves Reasoning in Language Models. arXiv:2504.10478, 2025\.

* Yuan et al. Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (rejection-sampling fine-tuning). arXiv:2308.01825, 2023\.

* Li et al. OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale (SynSQL-2.5M). arXiv:2503.02240, 2025\.