import pandas as pd
import pytest

from src.core.data_loader import DataLoader


def test_load_dengue_data_rejects_header_only_csv(tmp_path):
    dengue_path = tmp_path / "dengue_empty.csv"
    dengue_path.write_text("data_iniSE,casos_est\n")

    loader = DataLoader(dengue_path=str(dengue_path))

    with pytest.raises(ValueError, match="Dengue dataset is empty"):
        loader.load_dengue_data()


def test_load_dengue_data_processes_valid_csv(tmp_path):
    dengue_path = tmp_path / "dengue_valid.csv"
    dengue_path.write_text("data_iniSE,casos_est\n2020-04-15,10\n")

    loader = DataLoader(dengue_path=str(dengue_path))
    result = loader.load_dengue_data()

    assert result.loc[0, "data_iniSE"] == pd.Timestamp("2020-04-15")
    assert result.loc[0, "year"] == 2020
    assert result.loc[0, "quarter"] == 2
    assert result.loc[0, "year_quarter"] == "2020-Q2"
