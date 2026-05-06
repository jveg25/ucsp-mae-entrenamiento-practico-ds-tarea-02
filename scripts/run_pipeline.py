"""
Punto de entrada del pipeline ML EC OMNICANAL.
Uso: python -m scripts.run_pipeline [--step STEP]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import typer
import yaml
from dotenv import load_dotenv
from loguru import logger
from sqlalchemy import create_engine

# Agrega raíz del proyecto al path
sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()

app = typer.Typer(
    name="ec-omnicanal-pipeline",
    help="Pipeline ML E2E para modelo de propensión EC OMNICANAL",
)


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _get_engine():
    url = (
        f"postgresql+psycopg2://"
        f"{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ.get('POSTGRES_HOST', 'localhost')}:"
        f"{os.environ.get('POSTGRES_PORT', '5432')}"
        f"/{os.environ['POSTGRES_DB']}"
    )
    return create_engine(url, pool_pre_ping=True)


@app.command()
def ingest(
    config: str = typer.Option("configs/pipeline_config.yaml"),
    skip_download: bool = typer.Option(False, help="Usar archivos locales en data/raw"),
):
    """Fase 1: Descarga de Google Drive y carga a PostgreSQL."""
    cfg = _load_config(config)["data"]

    raw_dir = Path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        from src.ingestion.downloader import download_all
        credentials = os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS", "./secrets/google_credentials.json"
        )
        csv_paths = download_all(cfg["gdrive_folder_id"], credentials, raw_dir)
    else:
        csv_paths = sorted(raw_dir.glob("*.csv"))
        if not csv_paths:
            # Fallback: usar data/ si raw/ está vacío
            csv_paths = sorted(Path("data").glob("*.csv"))
        logger.info(f"Usando {len(csv_paths)} archivos locales.")

    engine = _get_engine()
    from src.ingestion.loader import load_all
    load_all(csv_paths, engine, chunk_size=cfg["chunk_size"])


@app.command()
def train(
    config: str = typer.Option("configs/pipeline_config.yaml"),
    model_config: str = typer.Option("configs/model_config.yaml"),
    n_trials: Optional[int] = typer.Option(None, help="Override de n_trials Optuna"),
):
    """Fases 2-6: Preprocesamiento, entrenamiento, evaluación y registro."""
    pipe_cfg = _load_config(config)
    mod_cfg = _load_config(model_config)

    engine = _get_engine()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "ec-omnicanal-propensity")
    model_name = os.environ.get("MODEL_NAME", "ec-omnicanal-propensity")

    # ── Split temporal ─────────────────────────────────────────────────────────
    from src.preprocessing.splitter import load_split
    train_df, test_df = load_split(engine, pipe_cfg["data"]["train_cutoff"])

    # ── Pipeline de preprocesamiento ───────────────────────────────────────────
    from src.preprocessing.pipeline import (
        build_preprocessor,
        get_feature_cols,
        prepare_xy,
    )
    X_train_raw, y_train = prepare_xy(train_df)
    X_test_raw, y_test = prepare_xy(test_df)

    num_cols, cat_cols = get_feature_cols(X_train_raw)
    logger.info(f"Features: {len(num_cols)} numéricas + {len(cat_cols)} categóricas")

    # ── Búsqueda de hiperparámetros (muestra 20% para velocidad) ──────────────
    from src.training.tuner import run_study
    search_space = mod_cfg["optuna"]["search_space"]
    trials = n_trials or mod_cfg["optuna"]["n_trials"]

    hpo_sample = mod_cfg["optuna"].get("hpo_sample_frac", 0.20)
    X_hpo = X_train_raw.sample(frac=hpo_sample, random_state=42)
    y_hpo = y_train.loc[X_hpo.index].values
    logger.info(
        f"HPO sobre muestra {hpo_sample:.0%}: {len(X_hpo):,} filas | "
        f"{trials} trials | {mod_cfg['optuna']['cv_folds']} folds CV"
    )
    study, best_params = run_study(
        X=X_hpo,
        y=y_hpo,
        search_space=search_space,
        n_trials=trials,
        cv_folds=mod_cfg["optuna"]["cv_folds"],
        timeout=mod_cfg["optuna"]["timeout_seconds"],
        num_cols=num_cols,
        cat_cols=cat_cols,
        study_name=experiment_name,
    )

    # ── Entrenamiento final con mejores params ──────────────────────────────────
    from src.training.trainer import compute_scale_pos_weight, build_model
    from sklearn.pipeline import Pipeline as SKPipeline

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_t = preprocessor.fit_transform(X_train_raw)
    X_test_t = preprocessor.transform(X_test_raw)

    scale_pos_w = compute_scale_pos_weight(y_train.values)
    model = build_model(best_params, scale_pos_w)
    model.fit(
        X_train_t, y_train.values,
        eval_set=[(X_test_t, y_test.values)],
        verbose=False,
    )

    full_pipeline = SKPipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])

    # ── Evaluación ─────────────────────────────────────────────────────────────
    from src.evaluation.metrics import compute_all, optimal_threshold_youden
    from src.evaluation.plots import save_all

    y_score = model.predict_proba(X_test_t)[:, 1]
    threshold = optimal_threshold_youden(y_test.values, y_score)
    metrics = compute_all(y_test.values, y_score, threshold=threshold)

    logger.info(
        f"Evaluación | AUC={metrics['auc_roc']:.4f} | "
        f"KS={metrics['ks_statistic']:.4f} | Gini={metrics['gini']:.4f}"
    )

    artifacts_dir = Path("reports/evaluation")
    feature_names = num_cols + cat_cols
    importances = model.feature_importances_

    plot_paths = save_all(
        y_test.values, y_score, metrics["decile_table"],
        feature_names, importances, artifacts_dir
    )

    # ── Registro en MLflow ─────────────────────────────────────────────────────
    from src.registry.mlflow_utils import setup_experiment, log_run, register_model

    # Obtener batch_id del último ingreso
    from sqlalchemy import text
    with engine.connect() as conn:
        row = conn.execute(text(
            "SELECT batch_id FROM raw.ingestion_log WHERE status='success' "
            "ORDER BY finished_at DESC LIMIT 1"
        )).fetchone()
        batch_id = str(row[0]) if row else "unknown"

    setup_experiment(experiment_name, tracking_uri)
    run_id = log_run(
        experiment_name=experiment_name,
        run_name=f"xgb_optuna_{trials}trials",
        params=best_params,
        metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        artifacts_dir=artifacts_dir,
        pipeline=full_pipeline,
        batch_id=batch_id,
        train_cutoff=pipe_cfg["data"]["train_cutoff"],
        feature_names=feature_names,
        decile_df=metrics["decile_table"],
    )

    register_model(run_id, model_name, tracking_uri, promote_to_production=True)

    # ── Scoring TLV ────────────────────────────────────────────────────────────
    from src.postprocessing.tlv_scorer import score_clients, save_scores
    post_cfg = pipe_cfg["postprocessing"]

    y_score_all = model.predict_proba(X_test_t)[:, 1]
    scores_df = score_clients(
        test_df,
        y_score_all,
        run_id=run_id,
        margin_factor=post_cfg["margin_factor"],
        propensity_threshold=post_cfg["propensity_threshold"],
        tlv_percentile=post_cfg["tlv_percentile"],
    )
    save_scores(scores_df, engine)

    logger.success("Pipeline completado exitosamente.")


@app.command()
def monitor(
    config: str = typer.Option("configs/pipeline_config.yaml"),
    monitoring_config: str = typer.Option("configs/monitoring_config.yaml"),
):
    """Genera reporte de drift de datos con Evidently."""
    pipe_cfg = _load_config(config)
    mon_cfg = _load_config(monitoring_config)

    from src.preprocessing.pipeline import CATEGORICAL_COLS
    from src.monitoring.drift_detector import run_drift_report

    engine = _get_engine()
    reports_dir = Path(mon_cfg["monitoring"]["reports_dir"])

    # Columnas numéricas: todas menos categóricas, ID y target
    _id = {"key_value", "codunicocli", "partition_name", "tip_doc",
           "fch_creacion", "p_fecinformacion", "target", "batch_id", "id", "monto"}
    with engine.connect() as conn:
        from sqlalchemy import text, inspect
        inspector = inspect(engine)
        all_cols = [c["name"] for c in inspector.get_columns("ec_omnicanal", schema="raw")]

    num_cols = [c for c in all_cols if c not in _id and c not in CATEGORICAL_COLS]

    run_drift_report(
        engine=engine,
        train_cutoff=pipe_cfg["data"]["train_cutoff"],
        reports_dir=reports_dir,
        numerical_cols=num_cols,
        categorical_cols=CATEGORICAL_COLS,
    )


if __name__ == "__main__":
    app()
