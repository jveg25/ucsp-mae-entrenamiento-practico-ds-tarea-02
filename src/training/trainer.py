"""Entrenamiento XGBoost con manejo de desbalanceo."""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from loguru import logger
from sklearn.pipeline import Pipeline


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """scale_pos_weight = neg / pos para manejar desbalanceo."""
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    ratio = n_neg / n_pos
    logger.info(f"Desbalanceo: {n_neg:,} neg / {n_pos:,} pos → scale_pos_weight={ratio:.1f}")
    return float(ratio)


def build_model(params: dict, scale_pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric=["auc", "aucpr"],
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def train(
    preprocessor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
) -> tuple[Pipeline, dict]:
    """Entrena pipeline completo (preprocessor + XGBoost). Retorna (pipeline, evals)."""
    scale_pos_weight = compute_scale_pos_weight(y_train)
    model = build_model(params, scale_pos_weight)

    # XGBoost early stopping requiere eval_set en el step del modelo directamente
    full_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])

    # Fit con early stopping
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_val_t = preprocessor.transform(X_val)

    model.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        verbose=False,
    )

    evals = model.evals_result()
    logger.info(f"Entrenamiento completado | best_iteration={model.best_iteration}")

    return full_pipeline, evals
