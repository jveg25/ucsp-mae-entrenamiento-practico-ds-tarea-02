"""Split temporal: carga train/test desde PostgreSQL via SQL."""

from __future__ import annotations

import pandas as pd
from loguru import logger
from sqlalchemy import Engine, text


_QUERY = """
SELECT
    key_value,
    codunicocli,
    monto,
    -- Features numéricas
    prob_value_contact,
    tea,
    ingreso_neto,
    mnt_ptm,
    sldvig_tcrsrcf,
    ant_ultprdallsf,
    nro_configuracion_6m,
    nro_transfer_6m,
    nro_producto_6m,
    cre_sldtotfinprm03,
    ctd_campecsm01,
    max_campecs06m,
    ctd_camptotm01,
    ctd_camptot06m,
    ctd_camptototrcnl06m,
    ctd_sms_received,
    prm_cnt_fee_amt_u7d,
    telefonos_6meses,
    prom_score_acepta_12meses,
    dif_no_gestionado_4meses,
    dif_contacto_efectivo_10meses,
    ctd_app_productos_m1,
    monto_consumos_ecommerce_tc,
    avg_sald_pas_3m,
    act_avg6m_max12m,
    act_1m_avg3m,
    pas_avg6m_max12m,
    pas_1m_avg6m,
    pas_1m_avg3m,
    prop_atm_4m,
    cnl_atm_p4m_p12m,
    cnl_age_p4m_p12m,
    max_nact_12m,
    nprod_1m,
    senthtml_1m,
    openhtml_1m,
    avg_openhtml_6m,
    bpitrx_1m,
    apppag_1m,
    cre_lin_tc_rccibk_m07,
    lin_tcrrstsf03m,
    max_usotcribksf06m,
    max_usotcrrstsf03m,
    prom_pct_saldopprcc6m,
    prm_lintcribksf03m,
    prom_sow_lintcribksf3m,
    prom_uso_tc_rccsf3m,
    dsv_svppallsf06m,
    prm_svprmlibdis06m,
    prm_svprmecs06m,
    flg_saltotppe12m,
    num_incrsaldispefe06m,
    beta_pctusotcr12m,
    rat_disefepnm01,
    pct_usotcrm01,
    beta_saltotppe12m,
    ctd_entrdm01,
    prm_saltotrdpj03m,
    -- Features categóricas
    grp_campecs06m,
    ent_1erlntcrallsfm01,
    seg_un,
    -- Metadata y target
    p_fecinformacion,
    target
FROM raw.ec_omnicanal
WHERE batch_id = (
    SELECT batch_id FROM raw.ingestion_log
    WHERE status = 'success'
    ORDER BY finished_at DESC
    LIMIT 1
)
AND p_fecinformacion {operator} :cutoff
"""


def load_split(
    engine: Engine,
    train_cutoff: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga train y test usando SQL con split temporal.
    Train: p_fecinformacion < cutoff
    Test:  p_fecinformacion >= cutoff
    """
    logger.info(f"Cargando train (p_fecinformacion < {train_cutoff})...")
    train_df = pd.read_sql(
        text(_QUERY.format(operator="<")),
        con=engine,
        params={"cutoff": train_cutoff},
    )
    logger.info(f"Train: {len(train_df):,} filas | target rate: {train_df['target'].mean():.3%}")

    logger.info(f"Cargando test (p_fecinformacion >= {train_cutoff})...")
    test_df = pd.read_sql(
        text(_QUERY.format(operator=">=")),
        con=engine,
        params={"cutoff": train_cutoff},
    )
    logger.info(f"Test: {len(test_df):,} filas | target rate: {test_df['target'].mean():.3%}")

    return train_df, test_df
