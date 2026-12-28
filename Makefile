# Targets from docs/ARCHITECTURE.md section 12.
# Works with GNU make using cmd.exe (Windows) or sh (Linux, macOS, Git Bash).
# Recipes call Python with double-quoted arguments only, so they behave the same in both shells.

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif

# Use the project venv when it exists, otherwise whatever `python` is on PATH
# (an activated venv, or the interpreter set up by CI).
PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)

# Extra arguments of `make loadtest`, for example LOADTEST_ARGS="--duration 30 --users 5".
LOADTEST_ARGS ?=
# Extra arguments of `make agent-eval`, for example AGENT_EVAL_ARGS="--only q03-drift-on-date" or --skip-if-no-key (CI).
AGENT_EVAL_ARGS ?=
# Extra arguments of `make demo`: --smoke (20 days, seconds) or --with-loadtest (needs Docker).
DEMO_ARGS ?=
# Address of `make serve`.
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
# Dashboard of `make ui`: address, port and extra arguments of the app, for example
# UI_ARGS=--demo (results of `make demo`) or UI_ARGS="--config path/to/config.yaml".
UI_HOST ?= 127.0.0.1
UI_PORT ?= 8501
UI_ARGS ?=
# Extra arguments of `make site`, for example SITE_ARGS=--demo or SITE_ARGS="--out path/index.html".
SITE_ARGS ?=
# Extra arguments of `make bundle`, for example BUNDLE_ARGS=--no-upload.
BUNDLE_ARGS ?=
# Extra arguments of `make release`, for example RELEASE_ARGS="--candidate v2 --champion none".
RELEASE_ARGS ?=

.PHONY: setup lint test data-synth data-check train validate release up down backfill serve \
	loadtest drift mcp agent agent-eval demo ui site bundle bq-check bq-live check-links check-repo

# Creates .venv only if it does not exist (Windows refuses to overwrite a running python.exe).
setup:
	$(if $(wildcard $(VENV_PY)),,python -m venv .venv)
	$(VENV_PY) -m pip install -e ".[dev,serving]"

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest -q

data-synth:
	$(PY) -m riskplat.data.synthetic

data-check:
	$(PY) -m riskplat.data.ingest

train:
	$(PY) -m riskplat.models.train

validate:
	$(PY) -m riskplat.release.gate

# Runs the model_release DAG in the Airflow container (make up first). Without Airflow use make validate.
release:
	$(PY) -m riskplat.release.airflow_run $(RELEASE_ARGS)

up:
	docker compose up -d --build --wait

down:
	docker compose down

backfill:
	$(PY) -m riskplat.batch.backfill

ui:
	$(PY) -m streamlit run src/riskplat/ui/app.py --server.address $(UI_HOST) --server.port $(UI_PORT) --server.headless true --browser.gatherUsageStats false -- $(UI_ARGS)
site:
	$(PY) -m riskplat.ui.site $(SITE_ARGS)
bundle:
	$(PY) -m riskplat.ui.hosted $(BUNDLE_ARGS)
bq-check:
	$(PY) -m riskplat.warehouse.bq_check
bq-live:
	$(PY) scripts/bq_live.py

serve:
	$(PY) -m uvicorn riskplat.serving.app:create_app --factory --host $(API_HOST) --port $(API_PORT)

loadtest:
	$(PY) loadtest/run.py $(LOADTEST_ARGS)

drift:
	$(PY) -m riskplat.drift.monitor

mcp:
	$(PY) -m riskplat.mcp_server.server

agent:
	$(PY) -m riskplat.agent

agent-eval:
	$(PY) -m riskplat.agent.eval $(AGENT_EVAL_ARGS)

demo:
	$(PY) scripts/demo.py $(DEMO_ARGS)

check-links:
	$(PY) scripts/check_links.py

check-repo:
	$(PY) scripts/check_repo.py
