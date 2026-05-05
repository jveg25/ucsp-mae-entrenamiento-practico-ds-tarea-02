"""Carga CSVs a PostgreSQL con bulk insert y registro de metadata."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from loguru import logger
from sqlalchemy import Engine, text

# Columnas CSV → columnas DB (renombrado de 'partition' que es keyword en SQL)
_CSV_TO_DB: dict[str, str] = {"partition": "partition_name"}

# Tipos a forzar al leer CSV (evita inferencia incorrecta)
_DTYPE_OVERRIDES: dict[str, str] = {
    "tip_doc": "Int64",
    "codunicocli": "Int64",
    "target": "Int64",
    "p_fecinformacion": "Int64",
    "mnt_ptm": "float64",
}


def _already_loaded(engine: Engine, source_file: str) -> bool:
    """Verifica si el archivo ya fue cargado exitosamente."""
    with engine.connect() as conn:
        result = conn.execute(
            text(
                "SELECT 1 FROM raw.ingestion_log "
                "WHERE source_file = :f AND status = 'success' LIMIT 1"
            ),
            {"f": source_file},
        )
        return result.fetchone() is not None


def _register_log(
    engine: Engine,
    batch_id: str,
    source_file: str,
    rows: int,
    status: str,
    started_at: datetime,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO raw.ingestion_log
                    (batch_id, source_file, rows_loaded, status, started_at, finished_at)
                VALUES (:bid, :sf, :rows, :status, :started, :finished)
                """
            ),
            {
                "bid": batch_id,
                "sf": source_file,
                "rows": rows,
                "status": status,
                "started": started_at,
                "finished": datetime.now(timezone.utc),
            },
        )


def load_csv(
    csv_path: Path,
    engine: Engine,
    batch_id: str,
    chunk_size: int = 50_000,
) -> int:
    """Carga un CSV a raw.ec_omnicanal. Retorna filas insertadas."""
    file_name = csv_path.name
    started_at = datetime.now(timezone.utc)

    if _already_loaded(engine, file_name):
        logger.info(f"  {file_name}: ya cargado, omitiendo.")
        return 0

    total_rows = 0
    try:
        for chunk in pd.read_csv(
            csv_path,
            dtype=_DTYPE_OVERRIDES,
            chunksize=chunk_size,
            low_memory=False,
        ):
            chunk = chunk.rename(columns=_CSV_TO_DB)
            chunk["batch_id"] = batch_id
            chunk["fch_creacion"] = pd.to_datetime(chunk["fch_creacion"], errors="coerce")

            chunk.to_sql(
                name="ec_omnicanal",
                schema="raw",
                con=engine,
                if_exists="append",
                index=False,
                method="multi",
            )
            total_rows += len(chunk)
            logger.debug(f"  {file_name}: {total_rows:,} filas insertadas")

        _register_log(engine, batch_id, file_name, total_rows, "success", started_at)
        logger.success(f"  {file_name}: {total_rows:,} filas cargadas.")

    except Exception as exc:
        _register_log(engine, batch_id, file_name, total_rows, "error", started_at)
        logger.error(f"  {file_name}: error en carga — {exc}")
        raise

    return total_rows


def load_all(
    csv_paths: list[Path],
    engine: Engine,
    chunk_size: int = 50_000,
) -> dict[str, int]:
    """Carga todos los CSVs bajo un único batch_id. Idempotente por archivo."""
    batch_id = str(uuid.uuid4())
    logger.info(f"Iniciando ingesta | batch_id={batch_id}")

    results: dict[str, int] = {}
    for path in sorted(csv_paths):
        rows = load_csv(path, engine, batch_id, chunk_size)
        results[path.name] = rows

    total = sum(results.values())
    logger.success(f"Ingesta completa: {total:,} filas totales | batch_id={batch_id}")
    return results
