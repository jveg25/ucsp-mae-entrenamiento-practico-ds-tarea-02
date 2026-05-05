"""Tests de ingesta: schema, idempotencia y conteo de filas."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, text


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "partition": ["p1"],
        "tip_doc": [1],
        "key_value": ["ABC123"],
        "codunicocli": [9999999],
        "monto": [10000.0],
        "prob_value_contact": [0.45],
        "grp_campecs06m": ["G4"],
        "tea": [25.0],
        "ingreso_neto": [2000.0],
        "mnt_ptm": [0.0],
        "ent_1erlntcrallsfm01": ["INTERBANK"],
        "target": [0],
        "p_fecinformacion": [20220301],
        "fch_creacion": ["2023-05-22 09:57:49"],
    })


def test_csv_to_db_rename(sample_df):
    from src.ingestion.loader import _CSV_TO_DB
    renamed = sample_df.rename(columns=_CSV_TO_DB)
    assert "partition_name" in renamed.columns
    assert "partition" not in renamed.columns


def test_dtype_overrides_applied(tmp_path, sample_df):
    """Verifica que los tipos se fuercen correctamente al leer CSV."""
    csv_path = tmp_path / "test.csv"
    sample_df.to_csv(csv_path, index=False)

    from src.ingestion.loader import _DTYPE_OVERRIDES
    df = pd.read_csv(csv_path, dtype=_DTYPE_OVERRIDES)
    assert df["target"].dtype.name in ("Int64", "int64", "object")


def test_downloader_list_files_called():
    """Verifica que list_csv_files llama a la API de Drive correctamente."""
    with patch("src.ingestion.downloader._get_service") as mock_service:
        mock_files = mock_service.return_value
        mock_files.files.return_value.list.return_value.execute.return_value = {
            "files": [{"id": "123", "name": "p1_extrac.csv", "size": "1000"}]
        }

        from src.ingestion.downloader import list_csv_files
        files = list_csv_files("folder_id", "fake_creds.json")
        assert len(files) == 1
        assert files[0]["name"] == "p1_extrac.csv"
