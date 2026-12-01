import pandas as pd

from src.sql_repair_rl.utils import (
    df_to_jsonl,
    load_data,
    setup_dirs,
)


def test_df_to_jsonl_and_load_data(tmp_path):
    df = pd.DataFrame([{"col1": "a", "col2": 1}, {"col1": "b", "col2": 2}])
    file_path = tmp_path / "test.jsonl"
    df_to_jsonl(df, str(file_path))

    loaded_df = load_data(str(file_path))
    pd.testing.assert_frame_equal(df, loaded_df)


def test_setup_dirs(tmp_path):
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dirs_to_create = {"dir1": dir1, "dir2": dir2}

    setup_dirs(dirs_to_create)

    assert dir1.is_dir()
    assert dir2.is_dir()

