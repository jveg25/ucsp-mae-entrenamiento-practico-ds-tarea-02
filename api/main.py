"""
EC OMNICANAL Propensity Model — API de Inferencia
FastAPI + MLflow Registry
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from api.predictor import predictor
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.postprocessing.tlv_scorer import PRIORITY_MAP, assign_segment, compute_tlv


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "ec-omnicanal-propensity")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "./reports/monitoring"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Cargando modelo desde MLflow: {MODEL_NAME} / {MODEL_STAGE}")
    try:
        predictor.load(MODEL_NAME, MODEL_STAGE, TRACKING_URI)
    except Exception as e:
        logger.error(f"No se pudo cargar el modelo: {e}")
    yield
    logger.info("API apagándose.")


app = FastAPI(
    title="EC OMNICANAL Propensity API",
    description=(
        "API de inferencia para el modelo de propensión omnicanal. "
        "Retorna probabilidad de aceptación, score TLV y segmento de cliente."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _build_prediction(
    features: dict, propensity: float, margin_factor: float
) -> PredictResponse:
    monto = features.get("monto") or 0.0
    tlv = propensity * monto * margin_factor

    score_series = pd.Series({"propensity_score": propensity, "tlv_score": tlv})
    # Segmentación simple para predicción individual
    segment = "Diamante" if propensity >= 0.5 and tlv >= 0 else "Potencial"
    if propensity < 0.5 and tlv > 0:
        segment = "Premium Durmiente"
    elif propensity < 0.5 and tlv <= 0:
        segment = "Bajo Retorno"

    return PredictResponse(
        propensity_score=round(propensity, 6),
        tlv_score=round(tlv, 2),
        segment=segment,
        priority=PRIORITY_MAP.get(segment, 5),
    )


@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health():
    """Estado del servicio y versión del modelo activo."""
    if not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    return HealthResponse(
        status="ok",
        model_name=predictor.model_name,
        model_version=predictor.version,
        model_stage=MODEL_STAGE,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Modelo"])
def model_info():
    """Metadata del modelo en producción: versión, run_id y métricas."""
    if not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    return ModelInfoResponse(
        model_name=predictor.model_name,
        model_version=predictor.version,
        model_stage=MODEL_STAGE,
        run_id=predictor.run_id,
        metrics=predictor.metrics,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inferencia"])
def predict(request: PredictRequest):
    """
    Predicción individual.
    Retorna propensity_score, tlv_score y segmento de cliente.
    """
    if not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    features = request.client.model_dump()
    df = pd.DataFrame([features])
    propensity = float(predictor.predict_proba(df)[0])
    return _build_prediction(features, propensity, request.margin_factor)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inferencia"])
def predict_batch(request: BatchPredictRequest):
    """
    Predicción en batch.
    Acepta lista de clientes y retorna propensity_score, TLV y segmento para cada uno.
    """
    if not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    records = [c.model_dump() for c in request.clients]
    df = pd.DataFrame(records)
    propensities = predictor.predict_proba(df)

    predictions = [
        _build_prediction(rec, float(p), request.margin_factor)
        for rec, p in zip(records, propensities)
    ]
    return BatchPredictResponse(
        predictions=predictions,
        n_clients=len(predictions),
        model_version=predictor.version,
    )


@app.get("/monitoring/report", tags=["Monitoreo"])
def latest_monitoring_report():
    """Retorna el último reporte de drift como HTML o JSON."""
    html_reports = sorted(REPORTS_DIR.glob("drift_report_*.html"), reverse=True)
    if not html_reports:
        raise HTTPException(status_code=404, detail="No hay reportes de monitoreo disponibles")
    return FileResponse(html_reports[0], media_type="text/html")


@app.get("/monitoring/summary", tags=["Monitoreo"])
def monitoring_summary():
    """Resumen JSON del último reporte de drift."""
    json_reports = sorted(REPORTS_DIR.glob("drift_report_*.json"), reverse=True)
    if not json_reports:
        raise HTTPException(status_code=404, detail="No hay reportes disponibles")
    import json
    data = json.loads(json_reports[0].read_text())
    return JSONResponse(content={"report_file": json_reports[0].name, "data": data})
