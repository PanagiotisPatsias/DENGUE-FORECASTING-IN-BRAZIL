import pandas as pd
import pytest

from src.core.data_loader import DataLoader


def test_load_dengue_data_rejects_header_only_csv(tmp_path):
    dengue_path = tmp_path / 'dengue_empty.csv'
    dengue_path.write_text('data_iniSE,casos_est\n')

    loader = DataLoader(dengue_path=str(dengue_path))

    with pytest.raises(ValueError, match='Dengue dataset is empty'):
        loader.load_dengue_data()


def test_load_dengue_data_processes_valid_csv_unchanged(tmp_path):
    dengue_path = tmp_path / 'dengue_valid.csv'
    dengue_path.write_text('data_iniSE,casos_est\n2023-01-15,42\n')

    loader = DataLoader(dengue_path=str(dengue_path))
    dengue_data = loader.load_dengue_data()

    assert dengue_data.loc[0, 'data_iniSE'] == pd.Timestamp('2023-01-15')
    assert dengue_data.loc[0, 'casos_est'] == 42
    assert dengue_data.loc[0, 'year'] == 2023
    assert dengue_data.loc[0, 'quarter'] == 1
    assert dengue_data.loc[0, 'year_quarter'] == '2023-Q1'
