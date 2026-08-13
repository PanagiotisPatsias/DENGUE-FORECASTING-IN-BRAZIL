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
    dengue_path.write_text('data_iniSE,casos_est\n2020-04-05,12\n')

    loader = DataLoader(dengue_path=str(dengue_path))

    result = loader.load_dengue_data()

    assert result['data_iniSE'].equals(
        pd.Series([pd.Timestamp('2020-04-05')], name='data_iniSE')
    )
    assert result['casos_est'].tolist() == [12]
    assert result['year'].tolist() == [2020]
    assert result['quarter'].tolist() == [2]
    assert result['year_quarter'].tolist() == ['2020-Q2']
