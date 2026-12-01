from pathlib import Path

# Important: do not expose sensitive keys publicly if added to user_info.


####################################
# Personal Information
####################################

user_info = {
    "hardiksr": {
        "user_mail": "hardiksr@uw.edu",
        "user_name": "hardiksr",
        "hf_username": "hardiksr",
        "env_name": "sql-repair-rl",
        "code_dir": Path("/mmfs1/home/hardiksr/repository/SQL-Repair-RL"),
    },
}

# Convenience aliases for existing code that expects top-level variables
_user = user_info["hardiksr"]  # Change here only.

user_name = _user["user_name"]
hf_username = _user["hf_username"]
env_name = _user["env_name"]
code_dir = _user["code_dir"]

####################################
# Slurm and Execution
####################################

log_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/logs/")

####################################
# Data
####################################

data_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/data/")
data_paths = {
    "raw": Path(data_dir, "raw/"),
    "broken": Path(data_dir, "broken/"),
    "processed": Path(data_dir, "processed/"),
    "evaluation": Path(data_dir, "evaluation/"),
}

####################################
# Models & Checkpoints
####################################

default_base_model = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

models_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/models/")
checkpoints_paths = {
    "sft": Path(models_dir, "sft/"),
    "grpo": Path(models_dir, "grpo/"),
}

####################################
# Metrics & Reporting
####################################

metrics_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/metrics/")
tables_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/tables/")
plots_dir = Path(f"/gscratch/stf/{user_name}/sql-repair-rl/plots/")

