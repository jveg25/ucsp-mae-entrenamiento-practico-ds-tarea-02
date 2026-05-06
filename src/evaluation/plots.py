"""Generación de gráficos de evaluación y exportación a artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, output_dir: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = float(np.trapezoid(tpr, fpr))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Tasa de Falsos Positivos")
    ax.set_ylabel("Tasa de Verdaderos Positivos")
    ax.set_title("Curva ROC — EC OMNICANAL")
    ax.legend()
    ax.grid(alpha=0.3)

    path = output_dir / "roc_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_calibration(y_true: np.ndarray, y_score: np.ndarray, output_dir: Path) -> Path:
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(prob_pred, prob_true, "s-", label="Modelo")
    ax.plot([0, 1], [0, 1], "k--", label="Perfectamente calibrado")
    ax.set_xlabel("Score promedio predicho")
    ax.set_ylabel("Fracción de positivos")
    ax.set_title("Curva de Calibración")
    ax.legend()
    ax.grid(alpha=0.3)

    path = output_dir / "calibration_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_score_distribution(y_true: np.ndarray, y_score: np.ndarray, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_score[y_true == 0], bins=50, alpha=0.6, label="No convierte (0)", density=True)
    ax.hist(y_score[y_true == 1], bins=50, alpha=0.6, label="Convierte (1)", density=True)
    ax.set_xlabel("Score de Propensión")
    ax.set_ylabel("Densidad")
    ax.set_title("Distribución del Score por Clase")
    ax.legend()
    ax.grid(alpha=0.3)

    path = output_dir / "score_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_decile_lift(decile_df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(decile_df["decile"], decile_df["lift"], color="steelblue")
    axes[0].axhline(1.0, color="red", linestyle="--", label="Baseline")
    axes[0].set_xlabel("Decil (1 = mayor score)")
    axes[0].set_ylabel("Lift")
    axes[0].set_title("Lift por Decil")
    axes[0].legend()

    axes[1].plot(decile_df["decile"], decile_df["captura_acumulada"] * 100, "o-", color="steelblue")
    axes[1].set_xlabel("Decil")
    axes[1].set_ylabel("% Captura Acumulada de Positivos")
    axes[1].set_title("Curva de Ganancia Acumulada")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = output_dir / "decile_analysis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_dir: Path,
    top_n: int = 25,
) -> Path:
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(np.array(feature_names)[idx], importances[idx], color="steelblue")
    ax.set_xlabel("Importancia (gain)")
    ax.set_title(f"Top {top_n} Features — EC OMNICANAL")
    fig.tight_layout()

    path = output_dir / "feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_all(
    y_true: np.ndarray,
    y_score: np.ndarray,
    decile_df: pd.DataFrame,
    feature_names: list[str],
    importances: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_roc_curve(y_true, y_score, output_dir),
        plot_calibration(y_true, y_score, output_dir),
        plot_score_distribution(y_true, y_score, output_dir),
        plot_decile_lift(decile_df, output_dir),
        plot_feature_importance(feature_names, importances, output_dir),
    ]
    return paths
