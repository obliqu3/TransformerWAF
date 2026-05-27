# TransformerWAF — Makefile
# Usage: make <target>

.PHONY: help install data train evaluate engine shadow test docker clean

PYTHON  = python
UVICORN = uvicorn
CONFIG  = ./config.yaml

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ── Setup ──────────────────────────────────────────────────────────────────

install:  ## Install Python dependencies
	pip install -r requirements.txt

# ── Data ───────────────────────────────────────────────────────────────────

data:  ## Prepare training dataset (synthetic + augmented)
	$(PYTHON) data/prepare_dataset.py

data-minimal:  ## Prepare dataset without augmentation (faster)
	$(PYTHON) data/prepare_dataset.py --no-augment

# ── Training ───────────────────────────────────────────────────────────────

train:  ## Fine-tune DistilBERT on WAF dataset
	$(PYTHON) scripts/train.py --config $(CONFIG)

train-fast:  ## Quick training run (1 epoch, small batch)
	$(PYTHON) scripts/train.py --config $(CONFIG) --epochs 1 --batch-size 8

train-gpu:  ## Train with GPU (set device: cuda in config.yaml)
	$(PYTHON) scripts/train.py --config $(CONFIG)

dry-run:  ## Verify dataset without training
	$(PYTHON) scripts/train.py --dry-run

# ── Evaluation ─────────────────────────────────────────────────────────────

evaluate:  ## Evaluate model on test split
	$(PYTHON) scripts/evaluate.py --config $(CONFIG)

test-payload:  ## Test a single payload (usage: make test-payload P="' OR 1=1--")
	$(PYTHON) scripts/evaluate.py --payload "$(P)"

# ── Engine ─────────────────────────────────────────────────────────────────

engine:  ## Start the WAF AI engine (FastAPI)
	$(UVICORN) waf_engine.main:app --host 0.0.0.0 --port 8000 --reload

engine-prod:  ## Start engine in production mode (no reload, 2 workers)
	$(UVICORN) waf_engine.main:app --host 0.0.0.0 --port 8000 --workers 2

# ── Proxy ──────────────────────────────────────────────────────────────────

shadow:  ## Run shadow mode proxy (log-only, no blocking)
	$(PYTHON) scripts/shadow_mode.py --target http://localhost:3000 --verbose

shadow-silent:  ## Shadow mode without verbose request logging
	$(PYTHON) scripts/shadow_mode.py --target http://localhost:3000

certs:  ## Generate TLS certificates for the proxy
	$(PYTHON) proxy/tls_config.py --hostname localhost

# ── Testing ────────────────────────────────────────────────────────────────

test:  ## Run all unit tests
	pytest tests/ -v

test-fast:  ## Run fast tests only (skip integration)
	pytest tests/ -v -k "not Integration"

test-coverage:  ## Run tests with coverage report
	pytest tests/ --cov=waf_engine --cov-report=html --cov-report=term-missing

# ── Docker ─────────────────────────────────────────────────────────────────

docker-build:  ## Build Docker images
	docker-compose build

docker-up:  ## Start full stack (engine + proxy + prometheus + grafana)
	docker-compose up -d

docker-down:  ## Stop all services
	docker-compose down

docker-logs:  ## Tail logs from all services
	docker-compose logs -f

docker-engine:  ## Start only the WAF engine
	docker-compose up -d waf-engine

# ── Utilities ──────────────────────────────────────────────────────────────

mode-shadow:  ## Switch WAF to shadow mode at runtime
	curl -s -X PUT http://localhost:8000/config/mode \
		-H 'Content-Type: application/json' \
		-d '{"mode":"shadow"}' | python -m json.tool

mode-active:  ## Switch WAF to active blocking mode at runtime
	curl -s -X PUT http://localhost:8000/config/mode \
		-H 'Content-Type: application/json' \
		-d '{"mode":"active"}' | python -m json.tool

status:  ## Check WAF engine status
	curl -s http://localhost:8000/status | python -m json.tool

health:  ## Health check
	curl -s http://localhost:8000/health | python -m json.tool

clean:  ## Remove generated files (logs, cached data)
	rm -rf logs/ __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

clean-all: clean  ## Remove ALL generated files including model weights
	rm -rf models/distilbert-waf/ data/waf_dataset.csv data/waf_stats.json
