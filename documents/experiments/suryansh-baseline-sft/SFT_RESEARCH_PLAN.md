# SFT Approach for RL-SQL Repair: Research and Plan

Nov 25, 2026 · @Suryansh

## Recommendation

Run a short, verified SFT on SIX-GYM-SQLite before GRPO. It should be BIRD-RL's Stage 1 recipe, scaled down for a 1.5B model: brief reasoning, every target checked against test cases, and light training so GRPO still has diversity to work with.

- **Data:** SIX-GYM-SQLite. All 5,000 tasks are public on Hugging Face, with gold SQL and test cases. Hold out 1 or 2 of its 13 databases as a dev set.
- **Target format:** a 1 to 3 sentence diagnosis, then the fixed SQL in one \`\`\`sql block. Keep it short: models of 3B or less learn worse from long teacher reasoning.
- **Where targets come from:** BIRD-Talon-14B solves each task itself; only for tasks it can't solve is it shown the gold fix to write the diagnosis, as BIRD-RL and SWE-SQL did. A target is kept only if its SQL passes the task's test cases. Mix in the 1.5B model's own passing samples so training stays close to how it already writes.
- **Training:** full fine-tuning on the A100 (LoRA only on a T4), at most 2 epochs. Pick the checkpoint on the dev set by both greedy accuracy and the share of tasks with mixed results at 8 samples. The second number is what GRPO needs.
- **First experiment:** four cheap ablations (gold SQL only, short reasoning, plus self-samples, plus SQLite text-to-SQL data) before committing to one recipe.

**Why:** at 1.5B, SFT gave most of SLM-SQL's gain. BIRD-RL's Stage 1 alone lifted a 7B model from 26.2% to 35.2% on BIRD-CRITIC-SQLite. Our baseline mostly fails on dialect and format errors, which SFT fixes cheaply. GRPO alone can't, because 83% of tasks are never solved.

**Keep the dataset plan**, with one change: carve the dev set out of SIX-GYM, so BIRD-CRITIC is only scored at milestones and we don't tune on the test set.

## Decisions to lock

Three items need a team call: approving BIRD-Talon-14B as the teacher (its model page states no licence), which databases form the dev set, and the go/no-go bar for GRPO. Everything else has a proposed answer. Switch a row to Locked once agreed.

| Decision | Proposed answer | Why | Status |
| --- | --- | --- | --- |
| Student model | Qwen2.5-Coder-1.5B-Instruct (try 3B later only if time allows) | Team decision; the baseline is measured on it | Proposed |
| Teacher | BIRD-Talon-14B on the A100; Talon-7B as fallback | Best open model on BIRD-CRITIC-SQLite (48.0%), free to run. See Teacher choice. | Team call |
| How the teacher is used | Unhinted first (up to 4 samples, keep the shortest passing one); gold-hinted diagnosis only for unsolved tasks, with the regeneration check | Unhinted reasoning can't leak the answer; hints recover the hard tasks | Proposed |
| Output format | `<think>` 1 to 3 sentences `</think>`, then one \`\`\`sql block | Easy to parse; the same format the GRPO reward will check | Proposed |
| Thought length | 200 tokens at most; drop or shorten longer ones | Small models learn worse from long reasoning | Proposed |
| Self-samples | 8 samples per task from the base model at temperature 0.8 (vLLM); keep at most 2 distinct passing fixes | Keeps the model close to its own distribution | Proposed |
| Task filtering | Drop tasks whose gold SQL fails, takes over 5 s, or (for queries) returns empty results | Arctic's filter; removes noisy labels | Proposed |
| Dev split | 2 held-out SIX-GYM databases, about 400 to 500 tasks covering all 3 categories | Measures transfer to unseen schemas without touching BIRD-CRITIC. Pick after counting tasks per database. | Team call |
| Category balance | No rebalancing in the first runs; revisit if Management or Personalization lag | Keep the first runs simple | Proposed |
| Training method | Full fine-tuning in bf16 on the A100; LoRA only if we're back on a T4 | BIRD-RL and SLM-SQL fine-tuned fully; the A100 makes it cheap at 1.5B | Proposed |
| Hyperparameters | Learning rate 1e-5 (cosine, 3% warm-up), 2 epochs, effective batch 16, max length 4,096, loss on completion tokens only | BIRD-RL used 1e-5 with batch 16; at most 2 epochs protects diversity | Proposed |
| Prompt | Exactly `bc_eval`'s prompt (schema, sample rows, real error), same system prompt | SFT, evaluation and GRPO must match | Proposed |
| Experiments | S1 to S4 as planned, one seed each | Cheapest way to choose the recipe | Proposed |
| Checkpoint choice | On dev: best greedy pass@1 among checkpoints whose pass@8 is at least the base model's; ties go to the higher mixed share | Don't trade away diversity GRPO needs | Proposed |
| Go/no-go for GRPO | Mixed-result share at 8 samples of at least 30% on training tasks (today: 15% at 4 samples) | My suggested bar; agree a number before we see results | Team call |
| Tooling | vLLM for teacher and sampling; TRL `SFTTrainer`; official test-case helpers inside `bc_eval` | One verifier for SFT, evaluation and the GRPO reward | Proposed |

Check the A100's memory with `nvidia-smi` first. Colab A100s are often 40 GB, which fits Talon-14B but only just.

## Why SFT before GRPO, for us

GRPO only sharpens what the model can already sample. Our model can't yet sample a correct fix for most tasks, so something has to add that ability first.

**What our baseline says**

- 83% of tasks were never solved in 4 samples, and only 15% had mixed results. GRPO gets no gradient from the other 85%.
- 38% of fixes don't execute, mostly from writing MySQL, Postgres or SQL Server syntax. That is a format and dialect problem, which imitation fixes quickly.

**What the literature says**

- **RL reweights, it doesn't add.** [Yue et al.](https://arxiv.org/abs/2504.13837) find that the reasoning paths of RL-trained models already exist in the base model, and RL narrows coverage at large sample counts. Tasks a model never solves stay unsolved.
- **Weak models need outside examples.** [LUFFY](https://arxiv.org/abs/2504.14945) reports that adding off-policy demonstrations trains weak models where on-policy RL fails completely.
- **SFT steadies the format for RL.** [Chu et al.](https://arxiv.org/abs/2501.17161) find that SFT memorizes while RL generalizes, but SFT is still useful because it stabilizes output format so RL can make gains.
- **SQL-specific evidence.** In [SLM-SQL](https://arxiv.org/abs/2507.22478)'s 1.5B ablation on BIRD dev, removing SFT cost 8.89 points and removing RL cost 4.17. [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) found that stronger SFT starting checkpoints consistently gave better RL results.

**The counter-evidence, and how we handle it**

- **SFT collapses diversity.** Greedy accuracy rises during SFT while pass@k falls early ([WiSE-FT paper](https://arxiv.org/abs/2504.10478)), and GRPO can't easily win that diversity back. Some multimodal work even found SFT then GRPO worse than GRPO alone ([SFT or RL?](https://arxiv.org/abs/2504.11468)).
- **How we handle it:** short SFT, at most 2 epochs; track pass@8 and the mixed-result share at every checkpoint; and keep weight averaging with an earlier checkpoint (WiSE-FT) as a fallback if pass@8 drops.

## Relevant papers

The two BIRD papers give the recipe for our exact task; the rest tell us how to adapt it for 1.5B and protect GRPO.

| Paper | What they did | What we take from it |
| --- | --- | --- |
| [BIRD-RL](https://arxiv.org/abs/2610.29426) (2026) | Four-stage curriculum on SIX-GYM-SQLite. Stage 1: Claude-Sonnet-4.5 saw the gold fix and wrote a debugging thought; a pair was kept only if the SQL regenerated from that thought passed all tests (4,982 examples). SFT: 3 epochs, batch 16, lr 1e-5, max length 8,192. | Our Stage 1 template. The regeneration check is a cheap guard against rationales that merely copy the answer. The data-building script is released; the data itself is not. |
| [SWE-SQL / BIRD-CRITIC](https://arxiv.org/abs/2506.18951) (2025) | Built SIX-GYM by injecting errors into verified SQL. "f-Plan Boosting": a plan extracted from the buggy-to-gold diff guides the teacher, giving 73.7% more successful trajectories. LoRA fine-tuning on 7B to 14B models. | Conditioning the teacher on the gold fix is the efficient way to get verified targets. Their thought/SQL split (fine-tuned thoughts, base model SQL) shows fine-tuning can overfit SQL patterns. |
| [SLM-SQL](https://arxiv.org/abs/2507.22478) (2025) | Qwen2.5-Coder-0.5B/1.5B: SFT on 916K SynSQL reasoning examples (lr 2e-5, 2 epochs), then GRPO (lr 3e-6, 6 rollouts). | Closest model-size match. SFT carried most of the gain at 1.5B. Their SFT-only 1.5B checkpoint is public (non-commercial licence). |
| [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143) (2025) | Models of 3B or less don't reliably benefit from long reasoning distilled from large teachers; short reasoning works better, and mixing long and short works best. | Keep diagnoses short. Don't distill long reasoning traces into 1.5B. |
| [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) (2025) | Execution-only reward GRPO; filtered training data; started from strong SFT models (OmniSQL). | Drop examples whose gold returns empty results or runs over 5 s. Keep only examples a model solves at least once in 10 samples. A better SFT checkpoint means better RL. |
| [STaR](https://arxiv.org/abs/2203.14465) (2022) | Bootstrap rationales from the model itself: keep correct ones, and for wrong ones generate a rationale given the correct answer ("rationalization"). | A no-teacher fallback: the 1.5B model writes diagnoses with the gold fix as a hint. |
| [Rejection-sampling fine-tuning](https://arxiv.org/abs/2308.01825) (2023) | Fine-tune on a model's own correct samples; more distinct correct paths help more, and weaker models gain the most. | Mix the 1.5B model's own passing fixes into SFT to stay on its distribution. |
| [LUFFY](https://arxiv.org/abs/2504.14945) (2025) | Mixes teacher demonstrations into GRPO rollouts; trains weak models where pure on-policy RL fails. | A plan B if separate SFT hurts diversity: put teacher fixes inside the GRPO group. |
| [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (2025) | Student samples; a teacher grades every token (reverse KL). Dense signal, much cheaper than RL. | A stretch option with a Qwen2.5-Coder-family teacher such as BIRD-Talon-7B. Needs a shared tokenizer, which we must verify. |
| [WiSE-FT for reasoning](https://arxiv.org/abs/2504.10478) (2025) | SFT raises pass@1 but pass@k decays early; averaging with an early checkpoint recovers it, and RL from the averaged weights does better. | Our fix if SFT collapses diversity. |
| [OmniSQL / SynSQL-2.5M](https://arxiv.org/abs/2503.02240) (2025) | 2.5M SQLite text-to-SQL examples with reasoning, Apache 2.0. | A small slice can ground the model in SQLite syntax, which targets our dialect errors. |
| [SHARE](https://arxiv.org/abs/2506.00391) (2025) | Small models correct SQL by rewriting it as step-by-step actions; training data comes from a teacher plus self-evolution. | Supports "localize, then fix" output. Their action format is more than we need. |

## Training data options

SIX-GYM-SQLite is fully public, in the same format as BIRD-CRITIC, and on different databases. It should stay our core data. Everything else is optional support.

| Source | Size | Licence | Fit | Use |
| --- | --- | --- | --- | --- |
| [SIX-GYM-SQLite](https://huggingface.co/datasets/birdsql/six-gym-sqlite) | 5,000 tasks: 3,094 Query, 1,087 Management, 819 Personalization; 13 databases | CC BY-SA 4.0 | Same task, fields and test-case format as BIRD-CRITIC, with gold SQL and test cases public. Its databases (e.g. airline, hockey, movie\_3) don't overlap with BIRD-CRITIC's. | Core SFT and GRPO data. Hold out 1 or 2 databases as dev. |
| [BIRD-CRITIC-SQLite](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite) | 500 tasks, 15 databases | CC BY-SA 4.0 | The test set. | Milestone scoring only. Never train on it. |
| [SynSQL-2.5M](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M) | 2.54M text-to-SQL examples with reasoning, 16,583 databases | Apache 2.0 | SQLite only, so it directly targets our dialect errors. A different task (generation, not repair). | Optional: 10 to 20% of the SFT mix. |
| [SLM-SQL-Base-1.5B](https://huggingface.co/cycloneboy/SLM-SQL-Base-1.5B) | Qwen2.5-Coder-1.5B-Instruct after SFT on 916K SynSQL reasoning examples | CC BY-NC 4.0 | Already grounded in SQLite; same architecture as our model. | Optional alternative starting checkpoint for one ablation. Non-commercial licence. |
| [BIRD-Talon-7B](https://huggingface.co/birdsql/BIRD-Talon-7b) | 7B, 44.4% on BIRD-CRITIC-SQLite | Not stated on the model page | Trained on SIX-GYM-SQLite; Qwen2.5-Coder family. | Optional local teacher, if an API teacher is out of budget. |
| [SHARE data](https://huggingface.co/datasets/birdsql/share-bam) | \~16 MB of action-trajectory correction data | Not stated on the dataset page | Text-to-SQL correction in a custom action format. | Low priority. |
| [SIX-GYM PG 1.5](https://huggingface.co/datasets/birdsql/six-gym-pg-1.5) | Postgres version | Not checked | Wrong dialect. | Avoid: it would worsen the dialect mixing we already see. |

This fits the team decision to use existing datasets only. We would annotate SIX-GYM's existing tasks with short diagnoses, not create new tasks.

## Teacher choice

Use BIRD-Talon-14B, run locally on the A100. It is the strongest open model on this exact benchmark, stronger than the API model BIRD-RL used as its teacher, and it costs nothing to run.

| Teacher | BIRD-CRITIC-SQLite score | Runs on our A100? | Licence | Verdict |
| --- | --- | --- | --- | --- |
| [BIRD-Talon-14B](https://huggingface.co/birdsql/BIRD-Talon-14b) | 48.0% (rank 2) | Yes: about 30 GB of bf16 weights. Fits a 40 GB A100 with vLLM at about 8K context (tight; check `nvidia-smi`) | Not stated on the model page; the code repo is MIT | **Primary** |
| [BIRD-Talon-7B](https://huggingface.co/birdsql/BIRD-Talon-7b) | 44.4% | Easily (about 15 GB) | Same as above | Fallback, or for faster passes |
| Qwen2.5-Coder-14B-Instruct | 33.6% | Yes | Apache 2.0 | Weaker than both Talons |
| Qwen2.5-Coder-7B-Instruct | 27.4% | Yes | Apache 2.0 | Too weak: barely above our student's level |
| Qwen2.5-Coder-32B-Instruct (4-bit AWQ) | Not on the leaderboard | Yes, in 4-bit | Apache 2.0 | Only if Talon's licence is a problem |
| Claude-Sonnet-4.5 (API) | 41.8% | API | Paid | BIRD-RL's teacher. Costs money and scores below Talon-14B. |
| Gemini-3.1-Pro (API) | 48.8% (rank 1) | API | Paid | Barely ahead of Talon-14B, and costs money |

Scores are from the [BIRD-CRITIC-SQLite leaderboard](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite).

**How to use the teacher: two passes**

1. **Unhinted:** Talon-14B solves each training task in its native single-turn format (the BIRD-RL repo's single-turn mode produces a thought plus a solution). Take up to 4 samples and keep the shortest one that passes the tests. Its reasoning really led to the answer, so nothing leaks from a hidden gold fix.
2. **Hinted fallback:** for tasks it never solves, show it the gold fix and ask for a 1 to 3 sentence diagnosis. Keep it only if the regeneration check passes (the SQL can be rebuilt from the diagnosis alone).

**Caveats**

- Talon was trained on SIX-GYM-SQLite, so it will solve many training tasks partly from memory. That's fine for making targets, but its accuracy on SIX-GYM says nothing about its quality.
- Its reasoning may run long (BIRD-RL allowed 5,000-token responses). Prompt for brevity, and drop or shorten thoughts over about 200 tokens.
- **Pilot first:** run both passes on 200 training tasks and measure the verified-example yield, the median thought length and the leak rate before the full run.

## SFT recipe options compared

B is the main bet, C is a cheap add-on, and A and D are the controls. E and F are plan B if SFT hurts GRPO.

| Option | How the target is made | Strengths | Weaknesses | Cost |
| --- | --- | --- | --- | --- |
| **A. Gold SQL only** | Prompt, then the task's `sol_sql` as the whole answer. | No teacher needed; every target is correct by construction. Fixes format and dialect. | Teaches answers, not how to find the bug. Most prone to memorizing schemas and collapsing diversity. | Lowest |
| **B. Short diagnosis plus fix, from a teacher** | A teacher sees the issue, the buggy SQL, the real error and the gold fix, and writes a 1 to 3 sentence diagnosis. Keep it only if its SQL passes the tests (BIRD-RL also checks that the SQL can be regenerated from the diagnosis alone). | Same recipe as BIRD-RL Stage 1 and SWE-SQL. Teaches localization. Short enough for 1.5B. | Needs a teacher (BIRD-Talon-14B on the A100). The diagnosis can quietly lean on the hidden answer. | Medium |
| **C. Self-distillation (rejection sampling)** | Sample 8 fixes per task from the 1.5B model; keep the ones that pass. For failures, use the gold fix as a hint (STaR "rationalization"). | Free. Stays on the model's own distribution, which protects diversity for GRPO. | Mostly covers tasks the model nearly solves (pass@4 was only 17%). Hint-written diagnoses from a 1.5B model are weak. | Low (sampling time) |
| **D. Add SQLite text-to-SQL data** | Mix 10 to 20% SynSQL examples into A, B or C, or start from SLM-SQL-Base-1.5B. | Targets the dialect errors (MySQL `SEPARATOR`, `DECLARE`, etc.) directly. | A different task; could dilute repair behavior. Licence check needed for the SLM-SQL checkpoint. | Low |
| **E. Mixed-policy GRPO (LUFFY-style)** | No separate SFT: teacher fixes are placed inside GRPO groups. | Avoids SFT's diversity collapse. | More complex to implement in TRL; less proven for SQL. | Medium |
| **F. On-policy distillation** | The 1.5B model samples; a same-tokenizer teacher (e.g. BIRD-Talon-7B) scores each token. | Dense signal, cheap compared with RL, on-policy. | Needs teacher log-probs at train time (7B on a T4 is tight). Tokenizer match must be verified. | Medium to high |

**Recommended combination:** B as the main data, plus C's passing self-samples, plus a small D slice if dialect errors persist after B. A runs as the control.

## Proposed SFT plan

Five steps take raw SIX-GYM tasks to a checkpoint ready for GRPO. Run the ablations before scaling anything up.

1. **Prepare and split the data.**
   - Load SIX-GYM-SQLite. Hold out 1 or 2 databases (about 8 to 10% of tasks, covering all three categories) as dev.
   - Drop tasks whose gold SQL fails, times out (over 5 s) or returns empty results, following Arctic.
   - Run each buggy query through `bc_eval` to capture the real error or output, so SFT, evaluation and GRPO all use one prompt format.
2. **Port the official test cases.** SIX-GYM's `test_cases` are Python functions that call helpers such as `ex_base` and `remove_distinct` from the BIRD evaluation code. Wire them into `bc_eval`, so the same check verifies SFT targets, scores evaluations and becomes the GRPO reward.
3. **Build the targets.**
   - **Teacher (option B):** the teacher writes "Diagnosis: 1 to 3 sentences", then one \`\`\`sql block. Keep it only if the SQL passes the tests. Reject diagnoses that mention a "correct", "gold" or "reference" answer. Optional: BIRD-RL's check that the SQL can be regenerated from the diagnosis without the gold fix.
   - **Self-samples (option C):** sample 8 fixes per training task from the base model at temperature 0.8. Keep at most 2 distinct passing fixes per task.
4. **Train (full fine-tuning on the A100)** using the starting settings below, saving a checkpoint each half epoch.
5. **Select the checkpoint and hand it to GRPO.**
   - Score dev checkpoints by greedy pass@1, pass@8 and the mixed-result share at 8 samples.
   - If pass@8 falls below the base model's, average the weights with an earlier checkpoint (WiSE-FT).
   - For GRPO, keep the training tasks where the chosen checkpoint gets mixed results at 8 samples.

**Starting settings** (to tune on S1; not taken from any one paper)

| Setting | Start with | Reference point |
| --- | --- | --- |
| Method | Full fine-tuning in bf16 on the A100 (LoRA rank 32 only on a T4) | BIRD-RL and SLM-SQL fine-tuned fully; the A100 supports bf16 |
| Learning rate | 1e-5, cosine, 3% warm-up (1e-4 if LoRA) | Full fine-tuning used 1e-5 (BIRD-RL) and 2e-5 (SLM-SQL); LoRA usually needs higher |
| Epochs | 2 | SLM-SQL 2, BIRD-RL 3; fewer epochs protect diversity |
| Effective batch | 16 | BIRD-RL 16 |
| Max sequence length | 4,096 tokens | Our schema context is capped at 6,000 characters |
| Loss | Completion tokens only | Standard for SFT |
| Prompt | Identical to the evaluation and GRPO prompt | Arctic found the prompt format matters a lot |

**Ablation runs**

| Run | SFT data | Question it answers |
| --- | --- | --- |
| S0 | None (baseline: 15.7%) | Reference point |
| S1 | A: gold SQL only | How much is plain format and dialect fixing worth? |
| S2 | B: teacher diagnosis plus fix | Does a short diagnosis beat the bare answer at 1.5B? |
| S3 | B plus C self-samples | Does on-policy data protect pass@8 and the mixed share? |
| S4 | Best of S1 to S3, plus a 15% SynSQL slice (or starting from SLM-SQL-Base-1.5B) | Do the remaining dialect errors go away? |

**Compute notes (estimates, measure on S1)**

- **Teacher pass:** one call per training task (about 4,500), with roughly 3,000 tokens in and 300 out each. With BIRD-Talon-14B on the A100 there is no API cost.
- **Self-sampling needs vLLM.** Our Step 9 run took about 3 s per sample with plain `generate`, so 36,000 samples would take about 30 hours. vLLM should be far faster, but measure it.
- **SFT:** about 5,000 examples, full fine-tuning on the A100. Expect hours per run, not days.

## Evaluation plan changes

Add a SIX-GYM dev set for day-to-day decisions, and score BIRD-CRITIC only at milestones with the official scorer.

| Split | What | Used for |
| --- | --- | --- |
| SIX-GYM train | About 90% of tasks (11 or 12 databases) | SFT targets, then GRPO prompts |
| SIX-GYM dev | 1 or 2 held-out databases, about 400 to 500 tasks | Choosing checkpoints, ablations, hyperparameters |
| BIRD-CRITIC-SQLite | 500 tasks on different databases | Milestones only: baseline, best SFT, best GRPO. Report the official scorer's number. |

**Track at every checkpoint, per category:**

- greedy pass@1
- pass@8 at temperature 0.8: a diversity check, which must not fall below the base model
- **mixed-result share at 8 samples:** the GRPO-readiness number, currently 15% at 4 samples
- share of fixes that execute, and the dialect-error count
- no-op rate and average output length

Optional retention check: score text-to-SQL accuracy on BIRD mini-dev before and after SFT, to make sure repair training hasn't broken general SQL writing.

## Risks and open questions

**Risks**

| Risk | Sign | Mitigation |
| --- | --- | --- |
| Diversity collapse | pass@8 or the mixed share drops on dev | At most 2 epochs, self-samples in the mix (C), weight averaging with an earlier checkpoint (WiSE-FT) |
| Diagnoses that copy the hidden answer | Diagnosis says "the correct query is...", or the fix can't be regenerated without the gold SQL | Phrase filter, plus BIRD-RL's regeneration check |
| Memorizing the 13 training schemas | Dev (held-out databases) or BIRD-CRITIC lags far behind training accuracy | Held-out database dev split; stop early |
| Category imbalance | Management and Personalization trail Query | Cap Query examples or oversample the other two (1,087 Management and 819 Personalization vs 3,094 Query) |
| Answers too long or cut off | "incomplete input" errors, long outputs | Short targets; measure after S1 |
| Licences | Non-commercial or unstated licences | Fine for coursework. SLM-SQL assets are CC BY-NC 4.0; BIRD-Talon's licence isn't on its model page. |

**Open questions**

- Is the team fine with BIRD-Talon-14B as the teacher, given its model page states no licence? See Decisions to lock.
- Is S2's diagnosis worth its cost over S1's bare SQL at 1.5B? S2 vs S1 answers this.
- Does the base model's dialect mixing vanish with SIX-GYM alone, or does it need SynSQL (S4)?
- Should GRPO start from the SFT checkpoint or from its weight average with the base model?
- Does BIRD-Talon-7B share our model's tokenizer exactly? Only matters for option F.

## Sources

**Papers read** (full text or the relevant sections)

- [BIRD-RL: Scaling Agentic Reinforcement Learning over Stateful Data-Centric Environments](https://arxiv.org/abs/2610.29426), plus its [code repository](https://github.com/bird-bench/BIRD-RL)
- [SWE-SQL: Illuminating LLM Pathways to Solve User SQL Issues in Real-World Applications](https://arxiv.org/abs/2506.18951)
- [SLM-SQL: An Exploration of Small Language Models for Text-to-SQL](https://arxiv.org/abs/2507.22478)
- [Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL](https://arxiv.org/abs/2505.20315)
- [SHARE: An SLM-based Hierarchical Action CorREction Assistant for Text-to-SQL](https://arxiv.org/abs/2506.00391)

**Papers read** (abstract and introduction)

- [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143)
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)
- [Learning to Reason under Off-Policy Guidance (LUFFY)](https://arxiv.org/abs/2504.14945)
- [SFT Memorizes, RL Generalizes](https://arxiv.org/abs/2501.17161)
- [STaR: Self-Taught Reasoner](https://arxiv.org/abs/2203.14465)
- [Scaling Relationship on Learning Mathematical Reasoning with LLMs (rejection-sampling fine-tuning)](https://arxiv.org/abs/2308.01825)
- [OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale](https://arxiv.org/abs/2503.02240)

**Known only from search excerpts** (check before citing in a report)

- [Weight Ensembling Improves Reasoning in Language Models (WiSE-FT)](https://arxiv.org/abs/2504.10478)
- [SFT or RL? An Early Investigation into Training R1-Like Reasoning Large Vision-Language Models](https://arxiv.org/abs/2504.11468)
- [On-Policy Distillation (Thinking Machines blog)](https://thinkingmachines.ai/blog/on-policy-distillation/)

**Dataset and model pages**

- [birdsql/six-gym-sqlite](https://huggingface.co/datasets/birdsql/six-gym-sqlite), [birdsql/bird-critic-1.0-sqlite](https://huggingface.co/datasets/birdsql/bird-critic-1.0-sqlite), [seeklhy/SynSQL-2.5M](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M), [cycloneboy/SLM-SQL-Base-1.5B](https://huggingface.co/cycloneboy/SLM-SQL-Base-1.5B), [birdsql/BIRD-Talon-7b](https://huggingface.co/birdsql/BIRD-Talon-7b), [birdsql/share-bam](https://huggingface.co/datasets/birdsql/share-bam)
