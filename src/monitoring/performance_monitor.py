"""Monitoreo de performance del modelo en producción."""

from __future__ import annotations

import pandas as pd
from loguru import logger
from sqlalchemy import Engine, text

from src.evaluation.metrics import compute_all


def evaluate_on_labeled_batch(
    engine: Engine,
    model,
    batch_fecinformacion: int,
    preprocessor_cols: list[str],
) -> dict | None:
    """
    Si existen labels para un periodo de producción, evalúa el modelo.
    Retorna métricas o None si no hay datos suficientes.
    """
    query = text("""
        SELECT * FROM raw.ec_omnicanal
        WHERE p_fecinformacion = :fec
          AND target IS NOT NULL
    """)
    df = pd.read_sql(query, engine, params={"fec": batch_fecinformacion})

    if len(df) < 100:
        logger.warning(f"Datos insuficientes para evaluar p_fecinformacion={batch_fecinformacion}")
        return None

    X = df[[c for c in preprocessor_cols if c in df.columns]]
    y = df["target"].astype(int).values
    y_score = model.predict_proba(X)[:, 1]

    metrics = compute_all(y, y_score)
    logger.info(
        f"Performance en {batch_fecinformacion}: "
        f"AUC={metrics['auc_roc']:.4f} | KS={metrics['ks_statistic']:.4f}"
    )
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}


def score_distribution_summary(scores: pd.Series) -> dict:
    return {
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "std": float(scores.std()),
        "p10": float(scores.quantile(0.10)),
        "p25": float(scores.quantile(0.25)),
        "p75": float(scores.quantile(0.75)),
        "p90": float(scores.quantile(0.90)),
        "pct_above_05": float((scores >= 0.5).mean()),
    }
