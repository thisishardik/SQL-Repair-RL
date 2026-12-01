# SQL-Repair-RL

Reinforcement learning to train small open-source code models (1.5B–2B parameters, e.g., `Qwen2.5-Coder-1.5B-Instruct`) to repair broken SQL queries using execution-based rewards against local SQLite databases.

Given four inputs—a database schema, a plain-English question, a broken SQL query, and the real SQLite error message (or wrong execution result)—the model outputs a corrected SQL query and is rewarded based on execution match against the reference query.

## Setup

This project is meant to be run on an HPC cluster, mainly Hyak's Klone. Follow the [Hyak Klone instructions](https://hyak.uw.edu/docs/) to set up an account and `miniconda`.

Run the following commands on a compute node with at least one GPU. First, create an empty `conda` environment and activate it:

```bash
conda create -n sql-repair-rl --no-default-packages python=3.10.18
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

## Repository Structure

> Note: The pipeline stages below reflect initial project scaffolding and may evolve as the research direction is finalized.

- `src/sql_repair_rl/`: Core package (`config.py`, `utils.py`, `data/`, `execution/`, `training/`, `evaluation/`).
- `scripts/`: Numbered pipeline stages with `slurm/` subdirectories:
  - `1-data/`: Dataset preparation (e.g., Spider/BIRD synthetic query corruption and SQLite error capture).
  - `2-baseline/`: Zero-shot baseline evaluation (e.g., `Qwen2.5-Coder-1.5B-Instruct`).
  - `3-sft/`: Optional supervised fine-tuning warm-up.
  - `4-rl/`: GRPO RL training with TRL + Unsloth/LoRA and execution-based rewards.
  - `5-evaluation/`: Held-out execution accuracy evaluation (Spider dev, BIRD Mini-Dev, BIRD-Critic-SQLite).
  - `6-report/`: Analysis notebooks, figures, and tables.
  - `utils/default.slurm`: Template Slurm script for Hyak Klone.
- `prompts/`: Prompt templates for SQL repair and evaluation.
- `ablations/`: Ablation experiment scripts and Slurm configs.
- `notebooks/`: Exploratory notebooks.
- `tests/`: Unit tests (`pytest`).

