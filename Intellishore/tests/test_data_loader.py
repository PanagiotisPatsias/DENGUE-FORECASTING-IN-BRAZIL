import pandas as pd
import pytest

from src.core.data_loader import DataLoader


def test_load_dengue_data_rejects_header_only_csv(tmp_path):
    dengue_path = tmp_path / "dengue_empty.csv"
    dengue_path.write_text("data_iniSE,casos_est\n", encoding="utf-8")

    loader = DataLoader(dengue_path=str(dengue_path))

    with pytest.raises(ValueError, match="Dengue dataset is empty"):
        loader.load_dengue_data()


def test_load_dengue_data_processes_populated_csv(tmp_path):
    dengue_path = tmp_path / "dengue.csv"
    dengue_path.write_text(
        "data_iniSE,casos_est\n2010-04-01,12\n",
        encoding="utf-8"
    )

    loader = DataLoader(dengue_path=str(dengue_path))
    dengue_df = loader.load_dengue_data()

    assert len(dengue_df) == 1
    assert pd.api.types.is_datetime64_any_dtype(dengue_df['data_iniSE'])
    assert dengue_df.loc[0, 'data_iniSE'] == pd.Timestamp('2010-04-01')
    assert dengue_df.loc[0, 'casos_est'] == 12
    assert dengue_df.loc[0, 'year'] == 2010
    assert dengue_df.loc[0, 'quarter'] == 2
    assert dengue_df.loc[0, 'year_quarter'] == '2010-Q2'
