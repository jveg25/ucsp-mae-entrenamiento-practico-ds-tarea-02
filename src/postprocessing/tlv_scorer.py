"""
Scoring TLV (Total Lifetime Value) y segmentación de clientes.

Fórmula: TLV_score = propensity_score × monto × margin_factor

Segmentos (cuadrantes):
  - Diamante:          propensión alta + TLV alto  → Prioridad 1
  - Potencial:         propensión alta + TLV bajo   → Prioridad 2
  - Premium Durmiente: propensión baja  + TLV alto  → Prioridad 3
  - Bajo Retorno:      propensión baja  + TLV bajo  → Prioridad 4
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import Engine, text


def compute_tlv(
    df: pd.DataFrame,
    propensity_col: str = "propensity_score",
    monto_col: str = "monto",
    margin_factor: float = 0.30,
) -> pd.Series:
    return df[propensity_col] * df[monto_col].fillna(0) * margin_factor


def assign_segment(
    df: pd.DataFrame,
    propensity_col: str = "propensity_score",
    tlv_col: str = "tlv_score",
    propensity_threshold: float = 0.5,
    tlv_percentile: float = 50.0,
) -> pd.Series:
    tlv_threshold = np.percentile(df[tlv_col], tlv_percentile)
    high_prop = df[propensity_col] >= propensity_threshold
    high_tlv = df[tlv_col] >= tlv_threshold

    conditions = [
        high_prop & high_tlv,
        high_prop & ~high_tlv,
        ~high_prop & high_tlv,
        ~high_prop & ~high_tlv,
    ]
    choices = ["Diamante", "Potencial", "Premium Durmiente", "Bajo Retorno"]
    return pd.Series(
        np.select(conditions, choices, default="Sin Segmento"),
        index=df.index,
    )


PRIORITY_MAP = {
    "Diamante": 1,
    "Potencial": 2,
    "Premium Durmiente": 3,
    "Bajo Retorno": 4,
    "Sin Segmento": 5,
}


def score_clients(
    df: pd.DataFrame,
    propensity_scores: np.ndarray,
    run_id: str,
    margin_factor: float = 0.30,
    propensity_threshold: float = 0.5,
    tlv_percentile: float = 50.0,
) -> pd.DataFrame:
    result = df[["codunicocli", "key_value", "monto"]].copy()
    result["propensity_score"] = propensity_scores
    result["tlv_score"] = compute_tlv(result, margin_factor=margin_factor)
    result["segment"] = assign_segment(
        result, propensity_threshold=propensity_threshold, tlv_percentile=tlv_percentile
    )
    result["priority"] = result["segment"].map(PRIORITY_MAP)
    result["run_id"] = run_id

    summary = result.groupby("segment").agg(
        n_clientes=("codunicocli", "count"),
        tlv_medio=("tlv_score", "mean"),
        propensity_media=("propensity_score", "mean"),
    )
    logger.info(f"\nSegmentación TLV:\n{summary.to_string()}")
    return result


def save_scores(scores_df: pd.DataFrame, engine: Engine) -> None:
    scores_df.to_sql(
        name="client_scores",
        schema="scoring",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=10_000,
    )
    logger.success(f"Scores guardados en scoring.client_scores: {len(scores_df):,} registros")
