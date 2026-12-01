from pathlib import Path
from typing import Dict

import pandas as pd


def df_to_jsonl(df: pd.DataFrame, fname: str) -> None:
    """Write a DataFrame to a JSONL file, creating parent directories if needed."""
    output_path = Path(fname)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(output_path, index=False, lines=True, orient="records", force_ascii=False)


def load_data(fname: str) -> pd.DataFrame:
    """Load a JSONL file into a DataFrame."""
    with open(fname, "r", encoding="utf-8") as file:
        return pd.read_json(file, lines=True)


def setup_dirs(paths: Dict[str, Path]) -> None:
    """Create all directories in a name -> Path mapping."""
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

