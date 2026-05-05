"""Detección de drift de datos con Evidently AI."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from evidently.report import Report
from loguru import logger
from sqlalchemy import Engine, text


def _load_reference(engine: Engine, train_cutoff: int) -> pd.DataFrame:
    """Carga datos de referencia (train) desde Postgres."""
    query = text("""
        SELECT * FROM raw.ec_omnicanal
        WHERE p_fecinformacion < :cutoff
          AND batch_id = (
              SELECT batch_id FROM raw.ingestion_log
              WHERE status = 'success'
              ORDER BY finished_at DESC LIMIT 1
          )
        LIMIT 100000
    """)
    return pd.read_sql(query, engine, params={"cutoff": train_cutoff})


def _load_current(engine: Engine, train_cutoff: int) -> pd.DataFrame:
    """Carga datos del periodo de test/producción."""
    query = text("""
        SELECT * FROM raw.ec_omnicanal
        WHERE p_fecinformacion >= :cutoff
          AND batch_id = (
              SELECT batch_id FROM raw.ingestion_log
              WHERE status = 'success'
              ORDER BY finished_at DESC LIMIT 1
          )
    """)
    return pd.read_sql(query, engine, params={"cutoff": train_cutoff})


def run_drift_report(
    engine: Engine,
    train_cutoff: int,
    reports_dir: Path,
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    reference = _load_reference(engine, train_cutoff)
    current = _load_current(engine, train_cutoff)

    column_mapping = ColumnMapping(
        target="target",
        numerical_features=numerical_cols,
        categorical_features=categorical_cols,
    )

    report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=column_mapping,
    )

    report_date = date.today().isoformat()
    html_path = reports_dir / f"drift_report_{report_date}.html"
    json_path = reports_dir / f"drift_report_{report_date}.json"

    report.save_html(str(html_path))
    report.save_json(str(json_path))

    result = json.loads(json_path.read_text())
    drift_summary = _extract_summary(result)

    _save_to_db(engine, drift_summary, report_date, str(html_path))
    logger.success(f"Reporte de drift generado: {html_path}")
    return drift_summary


def _extract_summary(report_json: dict) -> dict:
    try:
        metrics = report_json.get("metrics", [])
        dataset_drift_metric = next(
            (m for m in metrics if "DatasetDriftMetric" in str(m.get("metric", ""))),
            None,
        )
        if dataset_drift_metric:
            result = dataset_drift_metric.get("result", {})
            return {
                "dataset_drift": result.get("dataset_drift", False),
                "n_drifted_features": result.get("number_of_drifted_columns", 0),
                "drift_share": result.get("share_of_drifted_columns", 0.0),
            }
    except Exception:
        pass
    return {"dataset_drift": None, "n_drifted_features": None, "drift_share": None}


def _save_to_db(engine: Engine, summary: dict, report_date: str, report_path: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO monitoring.drift_reports
                    (report_date, report_type, dataset_drift, n_drifted_cols, report_path)
                VALUES (:dt, 'data_drift', :drift, :n_cols, :path)
            """),
            {
                "dt": report_date,
                "drift": summary.get("dataset_drift"),
                "n_cols": summary.get("n_drifted_features"),
                "path": report_path,
            },
        )
