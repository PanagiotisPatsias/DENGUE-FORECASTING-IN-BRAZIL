import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.data_loader import DataLoader


def test_load_dengue_data_rejects_header_only_csv(tmp_path):
    dengue_path = tmp_path / "empty_dengue.csv"
    dengue_path.write_text("data_iniSE,casos_est\n", encoding="utf-8")

    loader = DataLoader(dengue_path=str(dengue_path))

    with pytest.raises(ValueError, match="Dengue dataset is empty"):
        loader.load_dengue_data()


def test_load_dengue_data_processes_valid_csv(tmp_path):
    dengue_path = tmp_path / "dengue.csv"
    dengue_path.write_text(
        "data_iniSE,casos_est\n2023-05-15,42\n",
        encoding="utf-8",
    )

    loader = DataLoader(dengue_path=str(dengue_path))
    result = loader.load_dengue_data()

    assert len(result) == 1
    assert result.loc[0, "data_iniSE"].strftime("%Y-%m-%d") == "2023-05-15"
    assert result.loc[0, "casos_est"] == 42
    assert result.loc[0, "year"] == 2023
    assert result.loc[0, "quarter"] == 2
    assert result.loc[0, "year_quarter"] == "2023-Q2"
