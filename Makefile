.PHONY: help up down ingest train monitor serve logs test lint clean

DOCKER_COMPOSE = docker compose -f docker/docker-compose.yml --env-file .env
PYTHON         = python
PIPELINE       = $(PYTHON) -m scripts.run_pipeline

help:
	@echo ""
	@echo "EC OMNICANAL ML Pipeline"
	@echo "========================"
	@echo "  make up          Levanta PostgreSQL + MinIO + MLflow"
	@echo "  make down        Detiene y elimina contenedores"
	@echo "  make ingest      Descarga CSVs de Drive y carga a PostgreSQL"
	@echo "  make train       Preprocesa, entrena, evalúa y registra el modelo"
	@echo "  make monitor     Genera reporte de drift con Evidently"
	@echo "  make serve       Levanta la API FastAPI (Docker)"
	@echo "  make logs        Muestra logs de todos los servicios"
	@echo "  make test        Ejecuta tests con pytest"
	@echo "  make lint        Ejecuta ruff + black --check"
	@echo "  make clean       Elimina reportes y artefactos locales"
	@echo ""

# ── Infraestructura ────────────────────────────────────────────────────────────
up:
	@echo ">> Levantando servicios de infraestructura..."
	$(DOCKER_COMPOSE) up -d postgres minio minio-setup mlflow
	@echo ">> Esperando que MLflow esté listo..."
	@sleep 10
	@echo ">> MLflow UI: http://localhost:5000"
	@echo ">> MinIO console: http://localhost:9001"
	@echo ">> PostgreSQL: localhost:5432"

down:
	$(DOCKER_COMPOSE) down

serve:
	@echo ">> Construyendo y levantando API FastAPI..."
	$(DOCKER_COMPOSE) up -d api
	@echo ">> API: http://localhost:8000"
	@echo ">> Docs: http://localhost:8000/docs"

logs:
	$(DOCKER_COMPOSE) logs -f --tail=100

# ── Pipeline ───────────────────────────────────────────────────────────────────
ingest:
	@echo ">> Fase 1: Ingesta de datos..."
	$(PIPELINE) ingest

ingest-local:
	@echo ">> Fase 1: Ingesta desde archivos locales (sin descarga)..."
	$(PIPELINE) ingest --skip-download

train:
	@echo ">> Fases 2-6: Preprocesamiento, entrenamiento y registro..."
	$(PIPELINE) train

train-fast:
	@echo ">> Entrenamiento rápido (10 trials para pruebas)..."
	$(PIPELINE) train --n-trials 10

monitor:
	@echo ">> Generando reporte de drift..."
	$(PIPELINE) monitor

pipeline: ingest train monitor
	@echo ">> Pipeline completo ejecutado."

# ── Desarrollo ─────────────────────────────────────────────────────────────────
setup:
	@echo ">> Instalando dependencias con uv..."
	uv pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src --cov=api --cov-report=term-missing

lint:
	ruff check src/ api/ scripts/
	black --check src/ api/ scripts/

format:
	ruff check --fix src/ api/ scripts/
	black src/ api/ scripts/

clean:
	rm -rf reports/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
