"""Carga y cachea el modelo en Production desde MLflow Registry."""

from __future__ import annotations

import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from loguru import logger
from mlflow.tracking import MlflowClient


class ModelPredictor:
    def __init__(self):
        self._model = None
        self._model_name: str = ""
        self._model_version: str = ""
        self._run_id: str = ""
        self._metrics: dict = {}

    def load(self, model_name: str, stage: str, tracking_uri: str) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)

        versions = client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            raise RuntimeError(f"No hay modelo en stage '{stage}' para '{model_name}'")

        mv = versions[0]
        self._model_version = mv.version
        self._run_id = mv.run_id
        self._model_name = model_name

        model_uri = f"models:/{model_name}/{stage}"
        self._model = mlflow.sklearn.load_model(model_uri)

        run = client.get_run(self._run_id)
        self._metrics = run.data.metrics

        logger.success(
            f"Modelo cargado: {model_name} v{self._model_version} "
            f"({stage}) | run_id={self._run_id}"
        )

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Modelo no cargado. Llamar load() primero.")
        return self._model.predict_proba(df)[:, 1]

    @property
    def version(self) -> str:
        return self._model_version

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def metrics(self) -> dict:
        return self._metrics

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_ready(self) -> bool:
        return self._model is not None


# Singleton global — compartido por todos los workers
predictor = ModelPredictor()
