"""Modelos Pydantic para request/response de la API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ClientFeatures(BaseModel):
    prob_value_contact: Optional[float] = None
    grp_campecs06m: Optional[str] = None
    tea: Optional[float] = None
    ingreso_neto: Optional[float] = None
    mnt_ptm: Optional[float] = None
    ent_1erlntcrallsfm01: Optional[str] = None
    sldvig_tcrsrcf: Optional[float] = None
    ant_ultprdallsf: Optional[float] = None
    nro_configuracion_6m: Optional[float] = None
    nro_transfer_6m: Optional[float] = None
    nro_producto_6m: Optional[float] = None
    cre_sldtotfinprm03: Optional[float] = None
    ctd_campecsm01: Optional[float] = None
    max_campecs06m: Optional[float] = None
    ctd_camptotm01: Optional[float] = None
    ctd_camptot06m: Optional[float] = None
    ctd_camptototrcnl06m: Optional[float] = None
    ctd_sms_received: Optional[float] = None
    prm_cnt_fee_amt_u7d: Optional[float] = None
    telefonos_6meses: Optional[float] = None
    prom_score_acepta_12meses: Optional[float] = None
    dif_no_gestionado_4meses: Optional[float] = None
    dif_contacto_efectivo_10meses: Optional[float] = None
    ctd_app_productos_m1: Optional[float] = None
    monto_consumos_ecommerce_tc: Optional[float] = None
    avg_sald_pas_3m: Optional[float] = None
    act_avg6m_max12m: Optional[float] = None
    act_1m_avg3m: Optional[float] = None
    pas_avg6m_max12m: Optional[float] = None
    pas_1m_avg6m: Optional[float] = None
    pas_1m_avg3m: Optional[float] = None
    prop_atm_4m: Optional[float] = None
    cnl_atm_p4m_p12m: Optional[float] = None
    cnl_age_p4m_p12m: Optional[float] = None
    max_nact_12m: Optional[float] = None
    nprod_1m: Optional[float] = None
    senthtml_1m: Optional[float] = None
    openhtml_1m: Optional[float] = None
    avg_openhtml_6m: Optional[float] = None
    bpitrx_1m: Optional[float] = None
    apppag_1m: Optional[float] = None
    cre_lin_tc_rccibk_m07: Optional[float] = None
    lin_tcrrstsf03m: Optional[float] = None
    max_usotcribksf06m: Optional[float] = None
    max_usotcrrstsf03m: Optional[float] = None
    prom_pct_saldopprcc6m: Optional[float] = None
    prm_lintcribksf03m: Optional[float] = None
    prom_sow_lintcribksf3m: Optional[float] = None
    prom_uso_tc_rccsf3m: Optional[float] = None
    dsv_svppallsf06m: Optional[float] = None
    prm_svprmlibdis06m: Optional[float] = None
    prm_svprmecs06m: Optional[float] = None
    flg_saltotppe12m: Optional[float] = None
    num_incrsaldispefe06m: Optional[float] = None
    seg_un: Optional[str] = None
    beta_pctusotcr12m: Optional[float] = None
    rat_disefepnm01: Optional[float] = None
    pct_usotcrm01: Optional[float] = None
    beta_saltotppe12m: Optional[float] = None
    ctd_entrdm01: Optional[float] = None
    prm_saltotrdpj03m: Optional[float] = None
    monto: Optional[float] = Field(None, description="Monto de la oferta (para TLV)")

    model_config = {"extra": "allow"}


class PredictRequest(BaseModel):
    client: ClientFeatures
    margin_factor: float = Field(0.30, description="Factor de margen para TLV")


class PredictResponse(BaseModel):
    propensity_score: float = Field(..., description="Probabilidad de aceptar la oferta [0-1]")
    tlv_score: float = Field(..., description="Score TLV = propensity × monto × margin_factor")
    segment: str = Field(..., description="Segmento: Diamante | Potencial | Premium Durmiente | Bajo Retorno")
    priority: int = Field(..., description="Prioridad de contacto (1=más alta)")


class BatchPredictRequest(BaseModel):
    clients: list[ClientFeatures]
    margin_factor: float = 0.30


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    n_clients: int
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str
    model_stage: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_stage: str
    run_id: str
    metrics: dict
