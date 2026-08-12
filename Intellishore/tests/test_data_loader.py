import pandas as pd
import pytest

from src.core.data_loader import DataLoader


def test_load_dengue_data_rejects_header_only_csv(tmp_path):
    dengue_path = tmp_path / 'dengue.csv'
    dengue_path.write_text('data_iniSE,casos_est\n')

    loader = DataLoader(dengue_path=str(dengue_path))

    with pytest.raises(ValueError, match='Dengue dataset is empty'):
        loader.load_dengue_data()


def test_load_dengue_data_processes_valid_csv(tmp_path):
    dengue_path = tmp_path / 'dengue.csv'
    dengue_path.write_text(
        'data_iniSE,casos_est\n'
        '2020-01-05,10\n'
        '2020-04-05,20\n'
    )

    loader = DataLoader(dengue_path=str(dengue_path))
    result = loader.load_dengue_data()

    assert len(result) == 2
    assert pd.api.types.is_datetime64_any_dtype(result['data_iniSE'])
    assert result['year'].tolist() == [2020, 2020]
    assert result['quarter'].tolist() == [1, 2]
    assert result['year_quarter'].tolist() == ['2020-Q1', '2020-Q2']
