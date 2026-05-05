# EC OMNICANAL Propensity Model — Pipeline ML E2E

Pipeline de Machine Learning end-to-end para el modelo de propensión omnicanal, implementando principios MLOps: reproducibilidad, automatización, versionado de modelos y despliegue via API REST.

## Arquitectura

```
Google Drive CSVs
       ↓  (google-api-python-client)
PostgreSQL 15 [raw.ec_omnicanal]
       ↓  (ELT: SQL split temporal)
Preprocesamiento [scikit-learn Pipeline]
       ↓
Entrenamiento XGBoost + Optuna HPO
       ↓
MLflow Registry (artefactos en MinIO)
       ↓
Scoring TLV + Segmentación
       ↓
FastAPI API REST ←→ Evidently Monitoring
```

### Servicios Docker

| Servicio | Puerto | Descripción |
|---------|--------|-------------|
| PostgreSQL 15 | 5432 | Base de datos (datos crudos, procesados, scores) |
| MinIO | 9000 / 9001 | Artifact store S3-compatible para MLflow |
| MLflow | 5000 | Experiment tracking + Model Registry |
| FastAPI | 8000 | API de inferencia en producción |

---

## Requisitos

- Docker + Docker Compose
- Python 3.11+
- `uv` (`pip install uv`)
- Cuenta de servicio de Google Cloud con acceso a Drive

---

## Setup inicial (una sola vez)

### 1. Credenciales de Google Drive

1. Ir a [console.cloud.google.com](https://console.cloud.google.com)
2. Crear proyecto → Habilitar **Google Drive API**
3. **IAM & Admin → Service Accounts → Crear cuenta de servicio**
4. Descargar JSON de credenciales → guardar en `secrets/google_credentials.json`
5. Compartir la carpeta de Drive con el email de la service account (rol Viewer)

### 2. Variables de entorno

```bash
cp .env.example .env
# Editar .env con tus credenciales reales
```

### 3. Instalar dependencias Python

```bash
uv pip install -e ".[dev]"
```

---

## Ejecución del Pipeline

### Opción A — Comandos Make (recomendado)

```bash
# 1. Levantar infraestructura
make up

# 2. Descargar datos de Drive y cargar a PostgreSQL
make ingest

# 3. Entrenar modelo, evaluar y registrar en MLflow
make train

# 4. Generar reporte de drift
make monitor

# 5. Levantar API
make serve

# Pipeline completo de una vez
make pipeline
```

### Opción B — Script directo

```bash
python -m scripts.run_pipeline ingest
python -m scripts.run_pipeline train
python -m scripts.run_pipeline monitor
```

### Opción C — Con datos locales (sin descarga)

```bash
# Si los CSVs ya están en data/
make ingest-local
make train
```

---

## API de Inferencia

Documentación interactiva: [http://localhost:8000/docs](http://localhost:8000/docs)

### Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Estado del servicio y versión del modelo |
| GET | `/model/info` | Metadata y métricas del modelo en producción |
| POST | `/predict` | Predicción individual |
| POST | `/predict/batch` | Predicción en batch |
| GET | `/monitoring/report` | Último reporte de drift (HTML) |
| GET | `/monitoring/summary` | Resumen JSON del drift |

### Ejemplo de predicción

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "client": {
      "tea": 25.5,
      "ingreso_neto": 2500.0,
      "monto": 20000.0,
      "grp_campecs06m": "G4",
      "prob_value_contact": 0.45
    },
    "margin_factor": 0.30
  }'
```

Respuesta:
```json
{
  "propensity_score": 0.731245,
  "tlv_score": 4387.47,
  "segment": "Diamante",
  "priority": 1
}
```

---

## Estructura del Proyecto

```
ec-omnicanal-pipeline/
├── docker/
│   ├── docker-compose.yml      # 4 servicios: postgres, minio, mlflow, api
│   └── postgres/init.sql       # Esquemas: raw, processed, scoring, monitoring
├── src/
│   ├── ingestion/              # Descarga GDrive + carga PostgreSQL
│   ├── preprocessing/          # Split temporal (SQL) + pipeline scikit-learn
│   ├── training/               # XGBoost + Optuna HPO
│   ├── evaluation/             # Métricas AUC/KS/Gini + tabla de deciles
│   ├── registry/               # MLflow: log + registro + promoción
│   ├── postprocessing/         # Scoring TLV + segmentación cuadrantes
│   └── monitoring/             # Evidently: data drift + performance
├── api/
│   ├── main.py                 # FastAPI app
│   ├── schemas.py              # Pydantic models
│   ├── predictor.py            # Carga modelo desde MLflow Registry
│   └── Dockerfile              # Multi-stage build
├── configs/
│   ├── pipeline_config.yaml    # Rutas, split, postprocesamiento
│   ├── model_config.yaml       # Espacio de búsqueda Optuna
│   └── monitoring_config.yaml  # Umbrales de drift
├── scripts/run_pipeline.py     # CLI principal (typer)
├── tests/                      # pytest: ingesta, preprocesamiento, API
├── secrets/                    # google_credentials.json (NO commitear)
├── Makefile                    # Comandos de orquestación
└── pyproject.toml              # Dependencias (uv)
```

---

## Modelo: EC OMNICANAL Propensión

**Objetivo:** Predecir la probabilidad de que un cliente acepte una oferta en campaña omnicanal.

**Datos:** ~4.1M registros | 14 particiones mensuales (Mar 2022 – Jun 2023) | 65 features

**Split temporal:**
- **Train:** particiones p1–p11 (Mar 2022 – Ene 2023)
- **Test:** particiones p12–p14 (Feb 2023 – Jun 2023)

**Desbalanceo:** ~97% negativo / ~3% positivo → manejado con `scale_pos_weight`

**Métricas clave:**
- AUC-ROC (métrica principal)
- KS Statistic (estándar bancario)
- Gini Coefficient
- Tabla de deciles (lift acumulado)

### Scoring TLV

```
TLV_score = propensity_score × monto × margin_factor (0.30)
```

**Segmentación de clientes:**

| Segmento | Propensión | TLV | Prioridad |
|---------|-----------|-----|-----------|
| Diamante | Alta (≥0.5) | Alto (≥P50) | 1 |
| Potencial | Alta (≥0.5) | Bajo (<P50) | 2 |
| Premium Durmiente | Baja (<0.5) | Alto (≥P50) | 3 |
| Bajo Retorno | Baja (<0.5) | Bajo (<P50) | 4 |

---

## Versionado y Trazabilidad

Cada experimento en MLflow registra:
- `batch_id`: UUID de la ingesta usada para entrenar
- `train_cutoff`: fecha de corte del split temporal
- Hiperparámetros del modelo
- Métricas de evaluación (AUC, KS, Gini, F1)
- Artefactos: curvas ROC, calibración, importancia de features, tabla de deciles

El modelo en producción se accede via `models:/ec-omnicanal-propensity/Production`.

---

## Tests

```bash
make test
# o directamente:
pytest tests/ -v --cov=src --cov=api
```

---

## UIs disponibles

- **MLflow:** http://localhost:5000
- **MinIO Console:** http://localhost:9001
- **API Swagger:** http://localhost:8000/docs
- **API ReDoc:** http://localhost:8000/redoc
