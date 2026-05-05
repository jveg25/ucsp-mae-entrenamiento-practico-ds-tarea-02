"""Tests de preprocesamiento: pipeline, features y split sin data leakage."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import (
    CATEGORICAL_COLS,
    build_preprocessor,
    get_feature_cols,
    prepare_xy,
)
from src.evaluation.metrics import ks_statistic, gini_coefficient, decile_table


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "grp_campecs06m": np.random.choice(["G1", "G2", "G3", "G4"], n),
        "ent_1erlntcrallsfm01": np.random.choice(["INTERBANK", "BCP", None], n),
        "seg_un": np.random.choice(["A", "B", None], n),
        "tea": np.random.uniform(10, 80, n),
        "ingreso_neto": np.random.uniform(500, 10000, n),
        "mnt_ptm": np.random.choice([0, 5000, 10000, None], n),
        "sldvig_tcrsrcf": np.random.uniform(0, 5000, n),
        "prob_value_contact": np.random.uniform(0, 1, n),
        "monto": np.random.uniform(5000, 50000, n),
        "codunicocli": np.arange(n),
        "key_value": [f"KEY{i}" for i in range(n)],
        "p_fecinformacion": [20220301] * n,
        "target": np.random.randint(0, 2, n),
    })


def test_get_feature_cols(sample_df):
    num_cols, cat_cols = get_feature_cols(sample_df)
    assert "target" not in num_cols
    assert "monto" not in num_cols   # es columna ID/oferta
    assert all(c in cat_cols for c in CATEGORICAL_COLS if c in sample_df.columns)


def test_preprocessor_no_nan_output(sample_df):
    X, y = prepare_xy(sample_df)
    num_cols, cat_cols = get_feature_cols(X)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_t = preprocessor.fit_transform(X)
    assert not np.isnan(X_t).any(), "La salida del preprocessor no debe tener NaN"


def test_no_data_leakage(sample_df):
    """El preprocessor debe fitearse solo en train y aplicarse a test."""
    train = sample_df.iloc[:150]
    test = sample_df.iloc[150:]

    X_train, _ = prepare_xy(train)
    X_test, _ = prepare_xy(test)

    num_cols, cat_cols = get_feature_cols(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)  # solo fit en train

    X_test_t = preprocessor.transform(X_test)
    assert X_test_t.shape[0] == 50


def test_ks_statistic_range():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    ks = ks_statistic(y_true, y_score)
    assert 0.0 <= ks <= 1.0


def test_gini_range():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    gini = gini_coefficient(y_true, y_score)
    assert -1.0 <= gini <= 1.0


def test_decile_table_structure():
    np.random.seed(0)
    y_true = np.random.randint(0, 2, 1000)
    y_score = np.random.uniform(0, 1, 1000)
    table = decile_table(y_true, y_score)
    assert "decile" in table.columns
    assert "lift" in table.columns
    assert "captura_acumulada" in table.columns
