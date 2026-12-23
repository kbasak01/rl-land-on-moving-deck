VENV ?= .venv
PY ?= python3.12

.PHONY: venv tables lint

venv:      ## install the project and both submodules
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -q -U pip
	$(VENV)/bin/pip install -e third_party/deck-motion-forecast
	$(VENV)/bin/pip install -e third_party/gym-pybullet-drones
	$(VENV)/bin/pip install -e ".[dev]"

tables:    ## result tables and figures from the shipped summaries
	$(VENV)/bin/python scripts/make_tables.py

lint:
	$(VENV)/bin/ruff check src scripts
	$(VENV)/bin/ruff format --check src scripts
