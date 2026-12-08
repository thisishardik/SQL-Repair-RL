# SQL-Repair-RL

Reinforcement learning to train small open-source code models (1.5B–2B parameters, e.g., `Qwen2.5-Coder-1.5B-Instruct`) to repair broken SQL queries using execution-based rewards against local SQLite databases.

Given four inputs—a database schema, a plain-English question, a broken SQL query, and the real SQLite error message (or wrong execution result)—the model outputs a corrected SQL query and is rewarded based on execution match against the reference query.

## Setup

This project is meant to be run on an HPC cluster, mainly Hyak's Klone. Follow the [Hyak Klone instructions](https://hyak.uw.edu/docs/) to set up an account and `miniconda`.

Run the following commands on a compute node with at least one GPU. First, create an empty `conda` environment and activate it:

```bash
conda create -n sql-repair-rl --no-default-packages python=3.12.16
conda activate sql-repair-rl
```

Verify your CUDA version with `nvidia-smi` and install the compatible PyTorch wheel from [pytorch.org](https://download.pytorch.org/whl/torch/), for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Install the local package in editable mode:

```bash
pip install --no-build-isolation --no-deps --editable .
```

Set up your Hugging Face Hub account and redirect `HF_HOME` to `gscratch` in your `.bashrc`:

```bash
hf auth login
export HF_HOME=/gscratch/stf/{user_name}/hugging_face
```

Finally, go to `src/sql_repair_rl/config.py` and set `_user` (or add your entry to `user_info`) with your personal paths and cluster information.

## Documentation

- [`documents/DATA.md`](documents/DATA.md): Pipeline overview, dataset cleaning and auditing (`birdsql/six-gym-sqlite` and `birdsql/bird-critic-1.0-sqlite`), database-disjoint splitting strategy, and RL research tracks.
- [`documents/ENV_AND_EVAL.md`](documents/ENV_AND_EVAL.md): Experimental invariance rules, 4-input/output contract, SQLite execution sandbox mechanics, equivalence verifier spec, and evaluation metrics.
- [`documents/METHODS.md`](documents/METHODS.md): Baselines (`Zero-shot`, `SFT`, `GRPO`, `DAPO`/`Dr. GRPO`), novel RL mechanisms (`CE-GRPO`, `ARPO`, `HER-RL`, `Div-GRPO`), unified `RepairRL` composition, and ablation matrix.
- [`documents/experiments/suryansh-baseline-sft/`](documents/experiments/suryansh-baseline-sft/): Zero-shot baseline on `bird-critic-1.0-sqlite` (15.7%) and the `BIRD-Talon-14B` SFT distillation pilot on `six-gym-sqlite`: results, learnings, and where the code and data live.

## Repository Structure

> Note: The pipeline stages below reflect initial project scaffolding and may evolve as the research direction is finalized.

- `src/sql_repair_rl/`: Core package (`config.py`, `utils.py`, `data/`, `execution/`, `training/`, `evaluation/`).
- `scripts/`: Numbered pipeline stages with `slurm/` subdirectories:
  - `1-data/`: Dataset ingestion, cleaning, SQLite verification, and database-disjoint splitting (`six-gym-sqlite`, `bird-critic-1.0-sqlite`).
  - `2-baseline/`: Zero-shot baseline evaluation (`Qwen2.5-Coder-1.5B-Instruct`).
  - `3-sft/`: Optional lightweight supervised fine-tuning warm-up.
  - `4-rl/`: RL training (`GRPO`, `DAPO`/`Dr. GRPO`, and novel repair RL methods) with execution-based verification.
  - `5-evaluation/`: Held-out evaluation on unseen-DB validation splits and `bird-critic-1.0-sqlite`.
  - `6-report/`: Analysis notebooks, figures, and tables.
  - `utils/default.slurm`: Template Slurm script for Hyak Klone.
- `prompts/`: Prompt templates for SQL repair and evaluation.
- `ablations/`: Ablation experiment scripts and Slurm configs.
- `notebooks/`: Exploratory notebooks.
- `tests/`: Unit tests (`pytest`).

