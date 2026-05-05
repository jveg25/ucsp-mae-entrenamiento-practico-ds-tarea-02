-- =========================================================
-- Inicialización de esquemas y tablas
-- =========================================================

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS processed;
CREATE SCHEMA IF NOT EXISTS scoring;
CREATE SCHEMA IF NOT EXISTS monitoring;

-- ── Registro de ingestas ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS raw.ingestion_log (
    id          SERIAL PRIMARY KEY,
    batch_id    UUID        NOT NULL,
    source_file VARCHAR(255) NOT NULL,
    rows_loaded INTEGER,
    status      VARCHAR(20) DEFAULT 'pending',
    started_at  TIMESTAMPTZ DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

-- ── Datos crudos EC OMNICANAL ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS raw.ec_omnicanal (
    id                          BIGSERIAL PRIMARY KEY,
    batch_id                    UUID        NOT NULL,
    partition_name              VARCHAR(10),
    tip_doc                     INTEGER,
    key_value                   VARCHAR(100),
    codunicocli                 BIGINT,
    monto                       NUMERIC(15, 2),
    prob_value_contact          DOUBLE PRECISION,
    grp_campecs06m              VARCHAR(20),
    tea                         DOUBLE PRECISION,
    ingreso_neto                DOUBLE PRECISION,
    mnt_ptm                     DOUBLE PRECISION,
    ent_1erlntcrallsfm01        VARCHAR(50),
    sldvig_tcrsrcf              DOUBLE PRECISION,
    ant_ultprdallsf             DOUBLE PRECISION,
    nro_configuracion_6m        DOUBLE PRECISION,
    nro_transfer_6m             DOUBLE PRECISION,
    nro_producto_6m             DOUBLE PRECISION,
    cre_sldtotfinprm03          DOUBLE PRECISION,
    ctd_campecsm01              DOUBLE PRECISION,
    max_campecs06m              DOUBLE PRECISION,
    ctd_camptotm01              DOUBLE PRECISION,
    ctd_camptot06m              DOUBLE PRECISION,
    ctd_camptototrcnl06m        DOUBLE PRECISION,
    ctd_sms_received            DOUBLE PRECISION,
    prm_cnt_fee_amt_u7d         DOUBLE PRECISION,
    telefonos_6meses            DOUBLE PRECISION,
    prom_score_acepta_12meses   DOUBLE PRECISION,
    dif_no_gestionado_4meses    DOUBLE PRECISION,
    dif_contacto_efectivo_10meses DOUBLE PRECISION,
    ctd_app_productos_m1        DOUBLE PRECISION,
    monto_consumos_ecommerce_tc DOUBLE PRECISION,
    avg_sald_pas_3m             DOUBLE PRECISION,
    act_avg6m_max12m            DOUBLE PRECISION,
    act_1m_avg3m                DOUBLE PRECISION,
    pas_avg6m_max12m            DOUBLE PRECISION,
    pas_1m_avg6m                DOUBLE PRECISION,
    pas_1m_avg3m                DOUBLE PRECISION,
    prop_atm_4m                 DOUBLE PRECISION,
    cnl_atm_p4m_p12m            DOUBLE PRECISION,
    cnl_age_p4m_p12m            DOUBLE PRECISION,
    max_nact_12m                DOUBLE PRECISION,
    nprod_1m                    DOUBLE PRECISION,
    senthtml_1m                 DOUBLE PRECISION,
    openhtml_1m                 DOUBLE PRECISION,
    avg_openhtml_6m             DOUBLE PRECISION,
    bpitrx_1m                   DOUBLE PRECISION,
    apppag_1m                   DOUBLE PRECISION,
    cre_lin_tc_rccibk_m07       DOUBLE PRECISION,
    lin_tcrrstsf03m             DOUBLE PRECISION,
    max_usotcribksf06m          DOUBLE PRECISION,
    max_usotcrrstsf03m          DOUBLE PRECISION,
    prom_pct_saldopprcc6m       DOUBLE PRECISION,
    prm_lintcribksf03m          DOUBLE PRECISION,
    prom_sow_lintcribksf3m      DOUBLE PRECISION,
    prom_uso_tc_rccsf3m         DOUBLE PRECISION,
    dsv_svppallsf06m            DOUBLE PRECISION,
    prm_svprmlibdis06m          DOUBLE PRECISION,
    prm_svprmecs06m             DOUBLE PRECISION,
    flg_saltotppe12m            DOUBLE PRECISION,
    num_incrsaldispefe06m       DOUBLE PRECISION,
    seg_un                      VARCHAR(20),
    beta_pctusotcr12m           DOUBLE PRECISION,
    rat_disefepnm01             DOUBLE PRECISION,
    pct_usotcrm01               DOUBLE PRECISION,
    beta_saltotppe12m           DOUBLE PRECISION,
    ctd_entrdm01                DOUBLE PRECISION,
    prm_saltotrdpj03m           DOUBLE PRECISION,
    fch_creacion                TIMESTAMPTZ,
    p_fecinformacion            INTEGER,
    target                      SMALLINT
);

CREATE INDEX IF NOT EXISTS idx_raw_batch_id      ON raw.ec_omnicanal (batch_id);
CREATE INDEX IF NOT EXISTS idx_raw_fecinfo       ON raw.ec_omnicanal (p_fecinformacion);
CREATE INDEX IF NOT EXISTS idx_raw_codunicocli   ON raw.ec_omnicanal (codunicocli);

-- ── Tabla de scores TLV ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS scoring.client_scores (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              VARCHAR(64),
    scored_at           TIMESTAMPTZ DEFAULT NOW(),
    codunicocli         BIGINT,
    key_value           VARCHAR(100),
    monto               NUMERIC(15, 2),
    propensity_score    DOUBLE PRECISION,
    tlv_score           DOUBLE PRECISION,
    segment             VARCHAR(30),
    priority            SMALLINT
);

CREATE INDEX IF NOT EXISTS idx_scores_codunicocli ON scoring.client_scores (codunicocli);
CREATE INDEX IF NOT EXISTS idx_scores_segment     ON scoring.client_scores (segment);

-- ── Tabla de reportes de monitoreo ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS monitoring.drift_reports (
    id              SERIAL PRIMARY KEY,
    report_date     DATE NOT NULL,
    report_type     VARCHAR(50),
    dataset_drift   BOOLEAN,
    n_drifted_cols  INTEGER,
    report_path     VARCHAR(500),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
