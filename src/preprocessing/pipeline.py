"""Pipeline scikit-learn: imputación + encoding + escalado."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


CATEGORICAL_COLS = ["grp_campecs06m", "ent_1erlntcrallsfm01", "seg_un"]
ID_COLS = ["key_value", "codunicocli", "monto", "p_fecinformacion", "target"]


def get_feature_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Retorna (numeric_features, categorical_features) sin columnas ID/target."""
    exclude = set(ID_COLS)
    num_cols = [
        c for c in df.columns
        if c not in exclude and c not in CATEGORICAL_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features de target; descarta columnas ID."""
    target = df["target"].astype(int)
    feature_df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    return feature_df, target


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Retorna nombres de features en el orden que produce el transformer."""
    return list(preprocessor.get_feature_names_out())
