"""Registro y gestión de modelos en MLflow Model Registry."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
from loguru import logger
from mlflow.tracking import MlflowClient


def setup_experiment(experiment_name: str, tracking_uri: str) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    return experiment.experiment_id


def log_run(
    experiment_name: str,
    run_name: str,
    params: dict,
    metrics: dict,
    artifacts_dir: Path,
    pipeline,
    batch_id: str,
    train_cutoff: int,
    feature_names: list[str],
    decile_df: pd.DataFrame,
) -> str:
    """Loga un experimento completo y retorna el run_id."""
    with mlflow.start_run(run_name=run_name) as run:
        # Parámetros y trazabilidad
        mlflow.log_params(params)
        mlflow.log_param("batch_id", batch_id)
        mlflow.log_param("train_cutoff", train_cutoff)
        mlflow.log_param("feature_count", len(feature_names))

        # Métricas (excluyendo decile_table que es DataFrame)
        scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(scalar_metrics)

        # Artefactos visuales
        for img_path in artifacts_dir.glob("*.png"):
            mlflow.log_artifact(str(img_path), artifact_path="plots")

        # Tabla de deciles como CSV
        decile_path = artifacts_dir / "decile_table.csv"
        decile_df.to_csv(decile_path, index=False)
        mlflow.log_artifact(str(decile_path), artifact_path="evaluation")

        # Nombres de features
        feat_path = artifacts_dir / "feature_names.txt"
        feat_path.write_text("\n".join(feature_names))
        mlflow.log_artifact(str(feat_path), artifact_path="evaluation")

        # Modelo completo (pipeline scikit-learn + XGBoost)
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=None,  # se registra explícitamente después
            input_example=None,
        )

        run_id = run.info.run_id
        logger.success(f"Experimento loggeado | run_id={run_id}")
        return run_id


def register_model(
    run_id: str,
    model_name: str,
    tracking_uri: str,
    promote_to_production: bool = True,
) -> str:
    """Registra el modelo y lo promueve a Production."""
    client = MlflowClient(tracking_uri=tracking_uri)

    model_uri = f"runs:/{run_id}/model"
    model_version = mlflow.register_model(model_uri=model_uri, name=model_name)
    version_number = model_version.version

    logger.info(f"Modelo registrado | name={model_name} | version={version_number}")

    if promote_to_production:
        client.transition_model_version_stage(
            name=model_name,
            version=version_number,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.success(f"Modelo promovido a Production | version={version_number}")

    return str(version_number)


def load_production_model(model_name: str, tracking_uri: str):
    """Carga el modelo en etapa Production desde MLflow Registry."""
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{model_name}/Production"
    model = mlflow.sklearn.load_model(model_uri)
    logger.info(f"Modelo cargado desde registry | {model_uri}")
    return model
