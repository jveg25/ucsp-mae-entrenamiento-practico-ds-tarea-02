"""Genera el reporte PDF del proyecto EC OMNICANAL."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
EVAL_DIR = ROOT / "reports" / "evaluation"
IMG_DIR = ROOT / "reports" / "images"
OUT_PATH = ROOT / "reports" / "reporte_ec_omnicanal.pdf"

# ── Paleta corporativa ─────────────────────────────────────────────────────────
BLUE_DARK  = "#1a3a5c"
BLUE_MID   = "#2563a8"
BLUE_LIGHT = "#4a90d9"
ACCENT     = "#f0a500"
GRAY_BG    = "#f5f7fa"
GRAY_TEXT  = "#444444"
WHITE      = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": GRAY_TEXT,
    "axes.labelcolor": GRAY_TEXT,
    "xtick.color": GRAY_TEXT,
    "ytick.color": GRAY_TEXT,
})


def _header(fig, title: str, subtitle: str = ""):
    """Barra de cabecera azul en la parte superior de la figura."""
    ax = fig.add_axes([0, 0.93, 1, 0.07])
    ax.set_facecolor(BLUE_DARK)
    ax.axis("off")
    ax.text(0.02, 0.5, title, color=WHITE, fontsize=14, fontweight="bold",
            va="center", transform=ax.transAxes)
    if subtitle:
        ax.text(0.98, 0.5, subtitle, color=ACCENT, fontsize=9,
                va="center", ha="right", transform=ax.transAxes)


def _footer(fig, page: int):
    ax = fig.add_axes([0, 0, 1, 0.025])
    ax.set_facecolor(BLUE_DARK)
    ax.axis("off")
    ax.text(0.02, 0.5, "EC OMNICANAL — Modelo de Propensión | Tarea 02 | UCSP MAE 2026",
            color=WHITE, fontsize=7, va="center", transform=ax.transAxes)
    ax.text(0.98, 0.5, f"Pág. {page}", color=ACCENT, fontsize=7,
            va="center", ha="right", transform=ax.transAxes)


def _show_image(ax, path: Path, title: str = ""):
    img = mpimg.imread(str(path))
    ax.imshow(img)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9, color=GRAY_TEXT, pad=4)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — PORTADA
# ══════════════════════════════════════════════════════════════════════════════
def page_cover(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(BLUE_DARK)

    # Bloque central
    ax = fig.add_axes([0.1, 0.25, 0.8, 0.55])
    ax.set_facecolor(BLUE_DARK)
    ax.axis("off")

    ax.text(0.5, 0.95, "EC OMNICANAL", color=ACCENT, fontsize=32,
            fontweight="bold", ha="center", va="top", transform=ax.transAxes)
    ax.text(0.5, 0.78, "Modelo de Propensión de Compra", color=WHITE,
            fontsize=18, ha="center", va="top", transform=ax.transAxes)
    ax.text(0.5, 0.63, "Pipeline MLOps End-to-End", color=BLUE_LIGHT,
            fontsize=13, ha="center", va="top", transform=ax.transAxes,
            style="italic")

    # Línea separadora
    ax.axhline(0.52, color=ACCENT, linewidth=1.5, xmin=0.15, xmax=0.85)

    # Stack
    stack = [
        ("Ingesta", "PostgreSQL 15 · COPY FROM STDIN"),
        ("ML",       "XGBoost + Optuna HPO"),
        ("Registry", "MLflow 2.13 · MinIO S3"),
        ("API",      "FastAPI · Docker Compose"),
        ("Monitor",  "Evidently AI"),
    ]
    for i, (label, detail) in enumerate(stack):
        y = 0.46 - i * 0.09
        ax.text(0.22, y, f"▸  {label}", color=ACCENT, fontsize=10,
                fontweight="bold", transform=ax.transAxes, va="center")
        ax.text(0.40, y, detail, color=WHITE, fontsize=10,
                transform=ax.transAxes, va="center")

    # Metadata inferior
    meta = fig.add_axes([0.1, 0.08, 0.8, 0.12])
    meta.set_facecolor(BLUE_MID)
    meta.axis("off")
    meta.text(0.5, 0.65, "Maestría en Administración de Empresas — Entrenamiento Práctico en Data Science",
              color=WHITE, fontsize=9, ha="center", transform=meta.transAxes)
    meta.text(0.5, 0.25, "UCSP  ·  Tarea 02  ·  Mayo 2026",
              color=ACCENT, fontsize=9, ha="center", transform=meta.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — ARQUITECTURA Y DATOS
# ══════════════════════════════════════════════════════════════════════════════
def page_architecture(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Arquitectura del Pipeline", "Pág. 2")
    _footer(fig, 2)

    # ── Diagrama de flujo ──────────────────────────────────────────────────────
    ax = fig.add_axes([0.04, 0.12, 0.92, 0.78])
    ax.set_facecolor(GRAY_BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    stages = [
        (0.5,  4.8, "1. INGESTA",       "14 CSVs → PostgreSQL\nCOPY FROM STDIN\n4.18 M filas · 1 batch_id"),
        (2.7,  4.8, "2. SPLIT",         "Split Temporal\nTrain: p_fecha < 20230101\nTest:  p_fecha ≥ 20230101"),
        (4.9,  4.8, "3. HPO",           "Optuna TPE\n10 trials · 3 folds CV\nMuestra 20%  (576 k filas)"),
        (7.1,  4.8, "4. ENTRENAMIENTO", "XGBoost Final\nDataset completo 2.88 M\nscale_pos_weight = 29"),
        (0.5,  2.4, "5. EVALUACIÓN",    "AUC-ROC  = 0.8553\nKS       = 0.5566\nGini     = 0.7105"),
        (2.7,  2.4, "6. MLFLOW",        "Experimento loggeado\nModelo registrado v1\nEtapa: Production"),
        (4.9,  2.4, "7. MINIO",         "Artefactos S3\n2.2 MiB · 19 objetos\nBucket: mlflow-artifacts"),
        (7.1,  2.4, "8. API + MONITOR", "FastAPI :8000\n6 endpoints REST\nEvidently Drift Report"),
    ]

    for x, y, title, body in stages:
        box = FancyBboxPatch((x, y - 1.0), 1.9, 1.8,
                             boxstyle="round,pad=0.05",
                             facecolor=BLUE_DARK, edgecolor=ACCENT, linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + 0.95, y + 0.65, title, color=ACCENT, fontsize=7.5,
                fontweight="bold", ha="center", va="center")
        ax.text(x + 0.95, y - 0.15, body, color=WHITE, fontsize=6.8,
                ha="center", va="center", linespacing=1.4)

    # Flechas fila 1
    for x in [2.4, 4.6, 6.8]:
        ax.annotate("", xy=(x + 0.3, 5.3), xytext=(x, 5.3),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
    # Flecha bajada (col 4 → col 1 siguiente fila)
    ax.annotate("", xy=(8.9, 3.3), xytext=(8.9, 3.8),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
    ax.annotate("", xy=(1.4, 3.3), xytext=(8.9, 3.3),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
    ax.annotate("", xy=(1.4, 3.2), xytext=(1.4, 3.3),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
    # Flechas fila 2
    for x in [2.4, 4.6, 6.8]:
        ax.annotate("", xy=(x + 0.3, 2.9), xytext=(x, 2.9),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))

    # ── Tabla de datos ─────────────────────────────────────────────────────────
    ax.text(5.0, 0.85, "Resumen del Dataset", color=BLUE_DARK, fontsize=9,
            fontweight="bold", ha="center")
    data_rows = [
        ["Total filas", "4,181,972", "Particiones", "14 (p1 – p14)"],
        ["Train filas", "2,884,150",  "Test filas",  "1,297,822"],
        ["Target rate train", "3.335%", "Target rate test", "3.705%"],
        ["Features numéricas", "58",  "Features categóricas", "3"],
    ]
    col_x = [0.5, 2.6, 5.2, 7.3]
    for r, row in enumerate(data_rows):
        y_r = 0.55 - r * 0.18
        bg = BLUE_DARK if r % 2 == 0 else BLUE_MID
        rect = FancyBboxPatch((0.3, y_r - 0.08), 9.4, 0.18,
                              boxstyle="round,pad=0.02", facecolor=bg, linewidth=0)
        ax.add_patch(rect)
        for c, (val, cx) in enumerate(zip(row, col_x)):
            color = ACCENT if c % 2 == 1 else WHITE
            weight = "bold" if c % 2 == 1 else "normal"
            ax.text(cx, y_r + 0.01, val, color=color, fontsize=7.5,
                    fontweight=weight, va="center")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — EVALUACIÓN DEL MODELO (gráficos)
# ══════════════════════════════════════════════════════════════════════════════
def page_evaluation(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Evaluación del Modelo", "Pág. 3")
    _footer(fig, 3)

    # Métricas resumen
    ax_top = fig.add_axes([0.04, 0.84, 0.92, 0.08])
    ax_top.set_facecolor(BLUE_DARK)
    ax_top.axis("off")
    metrics = [
        ("AUC-ROC", "0.8553"),
        ("KS Statistic", "0.5566"),
        ("Gini", "0.7105"),
        ("Precisión", "0.11"),
        ("Recall", "0.80"),
        ("F1-Score", "0.20"),
    ]
    for i, (k, v) in enumerate(metrics):
        x = 0.04 + i * 0.163
        ax_top.text(x + 0.05, 0.65, v, color=ACCENT, fontsize=14,
                    fontweight="bold", transform=ax_top.transAxes, va="center")
        ax_top.text(x + 0.05, 0.18, k, color=WHITE, fontsize=7.5,
                    transform=ax_top.transAxes, va="center")

    # Cuatro gráficos
    positions = [
        [0.04, 0.44, 0.44, 0.38],
        [0.52, 0.44, 0.44, 0.38],
        [0.04, 0.04, 0.44, 0.38],
        [0.52, 0.04, 0.44, 0.38],
    ]
    plots = [
        (EVAL_DIR / "roc_curve.png",          "Curva ROC"),
        (EVAL_DIR / "score_distribution.png", "Distribución del Score por Clase"),
        (EVAL_DIR / "calibration_curve.png",  "Curva de Calibración"),
        (EVAL_DIR / "decile_analysis.png",    "Análisis por Decil — Lift & Ganancia"),
    ]
    for (l, b, w, h), (path, title) in zip(positions, plots):
        ax = fig.add_axes([l, b, w, h])
        ax.set_facecolor(WHITE)
        _show_image(ax, path, title)
        for spine in ax.spines.values():
            spine.set_edgecolor(BLUE_LIGHT)
            spine.set_linewidth(0.5)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — FEATURE IMPORTANCE + DECILE TABLE
# ══════════════════════════════════════════════════════════════════════════════
def page_features(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Importancia de Features & Tabla de Deciles", "Pág. 4")
    _footer(fig, 4)

    # Feature importance
    ax_fi = fig.add_axes([0.04, 0.10, 0.46, 0.80])
    _show_image(ax_fi, EVAL_DIR / "feature_importance.png", "Top 25 Features por Importancia (Gain)")

    # Decile table
    df = pd.read_csv(EVAL_DIR / "decile_table.csv")
    df["score_medio"] = df["score_medio"].round(3)
    df["tasa_respuesta"] = (df["tasa_respuesta"] * 100).round(2)
    df["captura_acumulada"] = (df["captura_acumulada"] * 100).round(1)
    df["lift"] = df["lift"].round(2)
    df = df.rename(columns={
        "decile": "Decil",
        "n_clientes": "N Clientes",
        "n_positivos": "Positivos",
        "score_medio": "Score Medio",
        "tasa_respuesta": "Tasa Resp. %",
        "captura_acumulada": "Captura Ac. %",
        "lift": "Lift",
    })
    show_cols = ["Decil", "N Clientes", "Positivos", "Score Medio", "Tasa Resp. %", "Captura Ac. %", "Lift"]
    df_show = df[show_cols]

    ax_tbl = fig.add_axes([0.54, 0.10, 0.43, 0.80])
    ax_tbl.axis("off")
    ax_tbl.set_facecolor(GRAY_BG)
    ax_tbl.text(0.5, 0.97, "Tabla de Deciles — Set de Test", color=BLUE_DARK,
                fontsize=9, fontweight="bold", ha="center", transform=ax_tbl.transAxes)

    tbl = ax_tbl.table(
        cellText=df_show.values,
        colLabels=df_show.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.55)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(BLUE_LIGHT)
        if r == 0:
            cell.set_facecolor(BLUE_DARK)
            cell.set_text_props(color=WHITE, fontweight="bold")
        elif r == 1:  # Decil 1 — mejor decil
            cell.set_facecolor(ACCENT + "55")
        elif r % 2 == 0:
            cell.set_facecolor("#e8f0fb")
        else:
            cell.set_facecolor(WHITE)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 5 — HPO & PARÁMETROS
# ══════════════════════════════════════════════════════════════════════════════
def page_hpo(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Búsqueda de Hiperparámetros (Optuna TPE)", "Pág. 5")
    _footer(fig, 5)

    ax = fig.add_axes([0.05, 0.10, 0.90, 0.80])
    ax.set_facecolor(GRAY_BG)
    ax.axis("off")

    # Configuración HPO
    ax.text(0.0, 0.96, "Configuración de la búsqueda", color=BLUE_DARK,
            fontsize=11, fontweight="bold", transform=ax.transAxes)

    config_items = [
        ("Algoritmo de muestreo", "TPE (Tree-structured Parzen Estimator)"),
        ("Pruner", "MedianPruner (warmup = 5 steps)"),
        ("N° de trials", "10  (smoke-test) — config. final: 30"),
        ("CV folds", "3-fold Stratified K-Fold"),
        ("Muestra de entrenamiento", "20% del train  →  576,830 filas"),
        ("Métrica objetivo", "AUC-ROC (maximizar)"),
        ("Timeout", "30 min por búsqueda"),
        ("Semilla", "42"),
    ]
    for i, (k, v) in enumerate(config_items):
        y = 0.86 - i * 0.075
        bg = BLUE_DARK if i % 2 == 0 else BLUE_MID
        rect = FancyBboxPatch((-0.01, y - 0.03), 1.02, 0.065,
                              boxstyle="round,pad=0.01", facecolor=bg, linewidth=0,
                              transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(0.01, y + 0.005, k, color=WHITE, fontsize=8.5,
                transform=ax.transAxes, va="center")
        ax.text(0.45, y + 0.005, v, color=ACCENT, fontsize=8.5,
                fontweight="bold", transform=ax.transAxes, va="center")

    ax.text(0.0, 0.30, "Mejores hiperparámetros encontrados  (trial #2 · AUC-CV = 0.8509)",
            color=BLUE_DARK, fontsize=11, fontweight="bold", transform=ax.transAxes)

    best_params = [
        ("n_estimators",    "350",                    "Número de árboles"),
        ("max_depth",       "6",                      "Profundidad máxima"),
        ("learning_rate",   "0.0293",                 "Tasa de aprendizaje"),
        ("subsample",       "0.716",                  "Fracción de filas por árbol"),
        ("colsample_bytree","0.806",                  "Fracción de columnas por árbol"),
        ("reg_alpha",       "1.395",                  "Regularización L1"),
        ("reg_lambda",      "3.275",                  "Regularización L2"),
        ("min_child_weight","4",                      "Peso mínimo en hoja"),
        ("scale_pos_weight","29.0",                   "Balance de clases (neg/pos)"),
    ]
    for i, (p, v, desc) in enumerate(best_params):
        y = 0.22 - i * 0.058
        bg = "#1a3a5c" if i % 2 == 0 else "#2563a8"
        rect = FancyBboxPatch((-0.01, y - 0.025), 1.02, 0.052,
                              boxstyle="round,pad=0.01", facecolor=bg, linewidth=0,
                              transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(0.01, y + 0.005, p, color=ACCENT, fontsize=8,
                fontweight="bold", transform=ax.transAxes, va="center",
                fontfamily="monospace")
        ax.text(0.28, y + 0.005, v, color=WHITE, fontsize=8.5,
                fontweight="bold", transform=ax.transAxes, va="center")
        ax.text(0.42, y + 0.005, desc, color="#aaccee", fontsize=8,
                transform=ax.transAxes, va="center")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 6 — MLFLOW & MINIO
# ══════════════════════════════════════════════════════════════════════════════
def page_mlflow(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "MLflow Model Registry & MinIO Artifact Store", "Pág. 6")
    _footer(fig, 6)

    imgs = [
        ([0.04, 0.50, 0.57, 0.40], IMG_DIR / "mlflow_experiment.png",   "Experimento MLflow — Lista de runs"),
        ([0.64, 0.50, 0.33, 0.40], IMG_DIR / "mlflow_run_metrics.png",  "Métricas del run activo"),
        ([0.04, 0.07, 0.44, 0.40], IMG_DIR / "mlflow_model_registry.png","Model Registry — v1 Production"),
        ([0.52, 0.07, 0.45, 0.40], IMG_DIR / "minio_bucket.png",        "MinIO — bucket mlflow-artifacts"),
    ]
    for (l, b, w, h), path, title in imgs:
        ax = fig.add_axes([l, b, w, h])
        ax.set_facecolor(WHITE)
        _show_image(ax, path, title)
        for spine in ax.spines.values():
            spine.set_edgecolor(BLUE_LIGHT)
            spine.set_linewidth(0.8)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 7 — FASTAPI & DRIFT
# ══════════════════════════════════════════════════════════════════════════════
def page_api_drift(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "FastAPI Inference API & Monitoreo de Drift", "Pág. 7")
    _footer(fig, 7)

    imgs = [
        ([0.04, 0.50, 0.44, 0.40], IMG_DIR / "api_docs.png",    "FastAPI Swagger — Endpoints disponibles"),
        ([0.52, 0.50, 0.45, 0.40], IMG_DIR / "api_health.png",  "GET /health — Respuesta exitosa"),
        ([0.04, 0.07, 0.92, 0.40], IMG_DIR / "drift_report.png","Evidently — Dataset Drift Report"),
    ]
    for (l, b, w, h), path, title in imgs:
        ax = fig.add_axes([l, b, w, h])
        ax.set_facecolor(WHITE)
        _show_image(ax, path, title)
        for spine in ax.spines.values():
            spine.set_edgecolor(BLUE_LIGHT)
            spine.set_linewidth(0.8)

    # Caja de resumen drift
    ax_info = fig.add_axes([0.04, 0.025, 0.92, 0.04])
    ax_info.set_facecolor(BLUE_DARK)
    ax_info.axis("off")
    ax_info.text(0.5, 0.5,
                 "Drift detectado en 12 / 62 columnas (19.4%)  ·  Dataset Drift: NO detectado (umbral 0.5)  ·  "
                 "Test estadístico: Wasserstein distance (num) · Jensen-Shannon (cat)",
                 color=WHITE, fontsize=7.5, ha="center", va="center",
                 transform=ax_info.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 8 — SEGMENTACIÓN TLV
# ══════════════════════════════════════════════════════════════════════════════
def page_tlv(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Segmentación TLV de Clientes", "Pág. 8")
    _footer(fig, 8)

    ax = fig.add_axes([0.05, 0.08, 0.90, 0.82])
    ax.set_facecolor(GRAY_BG)
    ax.axis("off")

    # Fórmula TLV
    ax.text(0.5, 0.97, "TLV Score  =  Propensity Score  ×  Monto  ×  0.30",
            color=BLUE_DARK, fontsize=12, fontweight="bold",
            ha="center", transform=ax.transAxes)
    ax.text(0.5, 0.90, "Umbral de propensión = 0.50  ·  Umbral TLV = percentil 50",
            color=GRAY_TEXT, fontsize=9, ha="center", transform=ax.transAxes)

    # Cuatro cuadrantes
    segments = [
        ("DIAMANTE",          "Propensión ALTA\nTLV ALTO",
         "316,398", "5,810", "0.71",  ACCENT,     0.08, 0.62),
        ("POTENCIAL",         "Propensión ALTA\nTLV BAJO",
         "64,524",  "920",   "0.68",  BLUE_LIGHT, 0.54, 0.62),
        ("PREMIUM DURMIENTE", "Propensión BAJA\nTLV ALTO",
         "332,513", "3,384", "0.29",  BLUE_MID,   0.08, 0.22),
        ("BAJO RETORNO",      "Propensión BAJA\nTLV BAJO",
         "584,387", "671",   "0.15",  "#888888",  0.54, 0.22),
    ]

    for name, desc, n, tlv, prop, color, lx, ly in segments:
        box = FancyBboxPatch((lx, ly), 0.40, 0.35,
                             boxstyle="round,pad=0.02",
                             facecolor=color, edgecolor=WHITE, linewidth=2,
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(lx + 0.20, ly + 0.315, name, color=WHITE, fontsize=10,
                fontweight="bold", ha="center", transform=ax.transAxes)
        ax.text(lx + 0.20, ly + 0.268, desc, color=WHITE, fontsize=7.5,
                ha="center", transform=ax.transAxes, linespacing=1.4)
        # Stats dentro del cuadrante
        stats = [
            ("Clientes", f"{n}"),
            ("TLV Medio", f"S/ {tlv}"),
            ("Propensión", prop),
        ]
        for j, (sk, sv) in enumerate(stats):
            y_s = ly + 0.195 - j * 0.065
            ax.text(lx + 0.10, y_s, sk + ":", color=WHITE, fontsize=8,
                    transform=ax.transAxes, va="center")
            ax.text(lx + 0.30, y_s, sv, color=WHITE, fontsize=9,
                    fontweight="bold", ha="right", transform=ax.transAxes, va="center")

    # Ejes del cuadrante (usando plot en coordenadas de axes)
    ax.plot([0.05, 0.97], [0.595, 0.595], color=BLUE_DARK, linewidth=1.5,
            linestyle="--", transform=ax.transAxes)
    ax.plot([0.51, 0.51], [0.18, 0.98], color=BLUE_DARK, linewidth=1.5,
            linestyle="--", transform=ax.transAxes)
    ax.text(0.26, 0.595, "PROPENSIÓN", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="bottom")
    ax.text(0.74, 0.595, "PROPENSIÓN", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="bottom")
    ax.text(0.26, 0.595, "ALTA ▲", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="top", fontweight="bold")
    ax.text(0.74, 0.595, "BAJA ▼", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="top", fontweight="bold")
    ax.text(0.505, 0.40, "TLV\nBAJO", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="center", style="italic")
    ax.text(0.505, 0.75, "TLV\nALTO", color=BLUE_DARK, fontsize=8,
            ha="center", transform=ax.transAxes, va="center", style="italic")

    # Total de clientes
    total = 316398 + 64524 + 332513 + 584387
    ax.text(0.5, 0.05, f"Total clientes scoring: {total:,}  |  Set de test (p_fecinformacion ≥ 20230101)",
            color=GRAY_TEXT, fontsize=8.5, ha="center", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 9 — CONCLUSIONES
# ══════════════════════════════════════════════════════════════════════════════
def page_conclusions(pdf: PdfPages):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(GRAY_BG)
    _header(fig, "Conclusiones y Logros del Proyecto", "Pág. 9")
    _footer(fig, 9)

    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    ax.set_facecolor(GRAY_BG)
    ax.axis("off")

    sections = [
        ("Rendimiento del Modelo", ACCENT, [
            "AUC-ROC de 0.8553 indica excelente poder discriminante en dataset desbalanceado (3.3% positivos).",
            "El decil 1 captura el 51.2% de todos los convertidores con un Lift de 5.12x sobre la línea base.",
            "KS = 0.556 confirma separación estadística significativa entre distribuciones de score.",
            "Gini = 0.710 equivalente a un modelo de scoring bancario de alta calidad.",
        ]),
        ("Pipeline MLOps", BLUE_LIGHT, [
            "Carga de 4.18 M filas en ~3 min usando PostgreSQL COPY FROM STDIN (20-50x más rápido que INSERT).",
            "HPO con Optuna TPE sobre 20% de muestra: 10 trials × 3 folds en ~6 min (vs. horas en dataset completo).",
            "Modelo versionado y trazable en MLflow Model Registry con artefactos en MinIO S3.",
            "API REST con FastAPI: 6 endpoints incluyendo predicción individual, batch y monitoreo.",
        ]),
        ("Monitoreo y Robustez", BLUE_MID, [
            "Evidently detecta drift en 12/62 columnas (19.4%) pero el dataset drift global NO supera el umbral 0.5.",
            "Split temporal estricto (train < 20230101 / test ≥ 20230101) evita data leakage.",
            "Idempotencia garantizada: la ingesta no re-carga archivos ya procesados (ingestion_log).",
            "Pipeline reproducible: semilla fija (42), configuración externalizada en YAML.",
        ]),
        ("Segmentación TLV", "#e67e22", [
            "316,398 clientes Diamante (alto TLV + alta propensión): objetivo prioritario de la campaña.",
            "332,513 clientes Premium Durmiente: potencial de reactivación con oferta diferenciada.",
            "Fórmula TLV = propensity × monto × margen (30%) permite priorización económica directa.",
            "Los 4 segmentos cubren 1,297,822 clientes del periodo de test para scoring en producción.",
        ]),
    ]

    y_cursor = 0.96
    for title, color, bullets in sections:
        # Título de sección
        rect = FancyBboxPatch((-0.01, y_cursor - 0.04), 1.02, 0.055,
                              boxstyle="round,pad=0.01", facecolor=BLUE_DARK,
                              linewidth=0, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(0.01, y_cursor - 0.01, f"▸  {title}", color=color,
                fontsize=10, fontweight="bold", transform=ax.transAxes)
        y_cursor -= 0.06

        for bullet in bullets:
            ax.text(0.02, y_cursor, "•", color=color, fontsize=10,
                    transform=ax.transAxes)
            ax.text(0.045, y_cursor, bullet, color=GRAY_TEXT, fontsize=8.2,
                    transform=ax.transAxes, va="top", wrap=True,
                    bbox=dict(boxstyle="round,pad=0", facecolor="none",
                              edgecolor="none", alpha=0))
            y_cursor -= 0.052

        y_cursor -= 0.01

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT_PATH) as pdf:
        page_cover(pdf)
        page_architecture(pdf)
        page_evaluation(pdf)
        page_features(pdf)
        page_hpo(pdf)
        page_mlflow(pdf)
        page_api_drift(pdf)
        page_tlv(pdf)
        page_conclusions(pdf)

        d = pdf.infodict()
        d["Title"]   = "EC OMNICANAL — Reporte del Modelo de Propensión"
        d["Author"]  = "Pipeline MLOps — UCSP MAE 2026"
        d["Subject"] = "Tarea 02 — Entrenamiento Práctico en Data Science"

    print(f"Reporte generado: {OUT_PATH}")
