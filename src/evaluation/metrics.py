"""Métricas de evaluación para modelos de propensión bancaria."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def gini_coefficient(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc = roc_auc_score(y_true, y_score)
    return float(2 * auc - 1)


def optimal_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.argmax(tpr - fpr)
    return float(thresholds[idx])


def decile_table(y_true: np.ndarray, y_score: np.ndarray, n_deciles: int = 10) -> pd.DataFrame:
    """Tabla de lift por decil — estándar en validación de modelos bancarios."""
    df = pd.DataFrame({"score": y_score, "target": y_true})
    df["decile"] = pd.qcut(df["score"], q=n_deciles, labels=False, duplicates="drop")
    df["decile"] = n_deciles - df["decile"]  # decil 1 = mayor score

    summary = (
        df.groupby("decile")
        .agg(
            n_clientes=("target", "count"),
            n_positivos=("target", "sum"),
            score_min=("score", "min"),
            score_max=("score", "max"),
            score_medio=("score", "mean"),
        )
        .sort_index()
    )
    total_pos = summary["n_positivos"].sum()
    summary["tasa_respuesta"] = summary["n_positivos"] / summary["n_clientes"]
    summary["pct_captura"] = summary["n_positivos"] / total_pos
    summary["captura_acumulada"] = summary["pct_captura"].cumsum()
    summary["lift"] = summary["tasa_respuesta"] / (total_pos / len(df))
    return summary.reset_index()


def compute_all(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    n_deciles: int = 10,
) -> dict:
    y_pred = (y_score >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "ks_statistic": ks_statistic(y_true, y_score),
        "gini": gini_coefficient(y_true, y_score),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold_used": threshold,
        "decile_table": decile_table(y_true, y_score, n_deciles),
    }
