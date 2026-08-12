import pandas as pd
import pytest

from src.core.data_loader import DataLoader


def test_header_only_dengue_csv_raises_value_error(tmp_path):
    dengue_csv = tmp_path / "empty_dengue.csv"
    dengue_csv.write_text("data_iniSE,casos_est\n")

    loader = DataLoader(dengue_path=str(dengue_csv))

    with pytest.raises(ValueError, match="Dengue dataset is empty"):
        loader.load_dengue_data()


def test_populated_dengue_csv_loads_and_receives_derived_date_fields(tmp_path):
    dengue_csv = tmp_path / "dengue.csv"
    dengue_csv.write_text(
        "data_iniSE,casos_est,municipio\n"
        "2023-01-15,10,Example City\n"
    )

    loader = DataLoader(dengue_path=str(dengue_csv))
    dengue_df = loader.load_dengue_data()

    assert dengue_df["data_iniSE"].iloc[0] == pd.Timestamp("2023-01-15")
    assert dengue_df["casos_est"].iloc[0] == 10
    assert dengue_df["municipio"].iloc[0] == "Example City"
    assert dengue_df["year"].iloc[0] == 2023
    assert dengue_df["quarter"].iloc[0] == 1
    assert dengue_df["year_quarter"].iloc[0] == "2023-Q1"
