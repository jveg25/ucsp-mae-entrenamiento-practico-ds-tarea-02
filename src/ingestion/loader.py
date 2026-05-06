"""Carga CSVs a PostgreSQL usando COPY (bulk load nativo, ~20-50x más rápido que INSERT)."""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from loguru import logger
from sqlalchemy import Engine, text

_CSV_TO_DB: dict[str, str] = {"partition": "partition_name"}

_DTYPE_OVERRIDES: dict[str, str] = {
    "tip_doc": "Int64",
    "codunicocli": "Int64",
    "target": "Int64",
    "p_fecinformacion": "Int64",
    "mnt_ptm": "float64",
}

# Columnas en el orden exacto de la tabla raw.ec_omnicanal (sin 'id' que es serial)
_DB_COLUMNS = [
    "batch_id", "partition_name", "tip_doc", "key_value", "codunicocli",
    "monto", "prob_value_contact", "grp_campecs06m", "tea", "ingreso_neto",
    "mnt_ptm", "ent_1erlntcrallsfm01", "sldvig_tcrsrcf", "ant_ultprdallsf",
    "nro_configuracion_6m", "nro_transfer_6m", "nro_producto_6m",
    "cre_sldtotfinprm03", "ctd_campecsm01", "max_campecs06m",
    "ctd_camptotm01", "ctd_camptot06m", "ctd_camptototrcnl06m",
    "ctd_sms_received", "prm_cnt_fee_amt_u7d", "telefonos_6meses",
    "prom_score_acepta_12meses", "dif_no_gestionado_4meses",
    "dif_contacto_efectivo_10meses", "ctd_app_productos_m1",
    "monto_consumos_ecommerce_tc", "avg_sald_pas_3m", "act_avg6m_max12m",
    "act_1m_avg3m", "pas_avg6m_max12m", "pas_1m_avg6m", "pas_1m_avg3m",
    "prop_atm_4m", "cnl_atm_p4m_p12m", "cnl_age_p4m_p12m", "max_nact_12m",
    "nprod_1m", "senthtml_1m", "openhtml_1m", "avg_openhtml_6m",
    "bpitrx_1m", "apppag_1m", "cre_lin_tc_rccibk_m07", "lin_tcrrstsf03m",
    "max_usotcribksf06m", "max_usotcrrstsf03m", "prom_pct_saldopprcc6m",
    "prm_lintcribksf03m", "prom_sow_lintcribksf3m", "prom_uso_tc_rccsf3m",
    "dsv_svppallsf06m", "prm_svprmlibdis06m", "prm_svprmecs06m",
    "flg_saltotppe12m", "num_incrsaldispefe06m", "seg_un",
    "beta_pctusotcr12m", "rat_disefepnm01", "pct_usotcrm01",
    "beta_saltotppe12m", "ctd_entrdm01", "prm_saltotrdpj03m",
    "fch_creacion", "p_fecinformacion", "target",
]


def _already_loaded(engine: Engine, source_file: str) -> bool:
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
            text("""
                INSERT INTO raw.ingestion_log
                    (batch_id, source_file, rows_loaded, status, started_at, finished_at)
                VALUES (:bid, :sf, :rows, :status, :started, :finished)
            """),
            {
                "bid": batch_id,
                "sf": source_file,
                "rows": rows,
                "status": status,
                "started": started_at,
                "finished": datetime.now(timezone.utc),
            },
        )


def _prepare_dataframe(df: pd.DataFrame, batch_id: str) -> pd.DataFrame:
    """Renombra columnas, añade batch_id y reordena para coincidir con la tabla."""
    df = df.rename(columns=_CSV_TO_DB)
    df["batch_id"] = batch_id
    df["fch_creacion"] = pd.to_datetime(df["fch_creacion"], errors="coerce")
    # Reordenar al orden exacto de _DB_COLUMNS
    present = [c for c in _DB_COLUMNS if c in df.columns]
    return df[present]


def _copy_dataframe(df: pd.DataFrame, engine: Engine) -> None:
    """
    Inserta un DataFrame usando PostgreSQL COPY FROM STDIN.
    Mucho más rápido que INSERT: bypasea el parser SQL y escribe directamente al heap.
    """
    cols = df.columns.tolist()
    col_list = ", ".join(cols)
    copy_sql = (
        f"COPY raw.ec_omnicanal ({col_list}) "
        f"FROM STDIN WITH (FORMAT CSV, NULL '', HEADER FALSE)"
    )

    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)

    # Accede a la conexión psycopg2 subyacente para usar copy_expert
    with engine.begin() as conn:
        raw_conn = conn.connection
        with raw_conn.cursor() as cursor:
            cursor.copy_expert(copy_sql, buffer)


def load_csv(
    csv_path: Path,
    engine: Engine,
    batch_id: str,
    chunk_size: int = 200_000,
) -> int:
    """Carga un CSV a raw.ec_omnicanal usando COPY. Retorna filas insertadas."""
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
            prepared = _prepare_dataframe(chunk, batch_id)
            _copy_dataframe(prepared, engine)
            total_rows += len(prepared)
            logger.debug(f"  {file_name}: {total_rows:,} filas copiadas")

        _register_log(engine, batch_id, file_name, total_rows, "success", started_at)
        logger.success(f"  {file_name}: {total_rows:,} filas — OK")

    except Exception as exc:
        _register_log(engine, batch_id, file_name, total_rows, "error", started_at)
        logger.error(f"  {file_name}: error — {exc}")
        raise

    return total_rows


def load_all(
    csv_paths: list[Path],
    engine: Engine,
    chunk_size: int = 200_000,
) -> dict[str, int]:
    """Carga todos los CSVs bajo un único batch_id. Idempotente por archivo."""
    batch_id = str(uuid.uuid4())
    logger.info(f"Iniciando ingesta | batch_id={batch_id}")

    results: dict[str, int] = {}
    for path in sorted(csv_paths):
        rows = load_csv(path, engine, batch_id, chunk_size)
        results[path.name] = rows

    total = sum(results.values())
    logger.success(f"Ingesta completa: {total:,} filas | batch_id={batch_id}")
    return results
