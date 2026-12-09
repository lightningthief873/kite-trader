# kite-trader tasks. Windows without make: use make.ps1 (same targets).
#   make setup && make demo        # offline demo, no Kite account needed

ifeq ($(OS),Windows_NT)
  VENV_PY := .venv/Scripts/python
  BOOT_PY ?= py -3.12
else
  VENV_PY := .venv/bin/python
  BOOT_PY ?= python3.12
endif

DEMO := --battery-config config/battery.demo.yaml --settings config/settings.demo.yaml

.PHONY: help setup lint test login download-data battery-layer1 battery-tournament report demo

help:
	@echo "setup               create .venv and install pinned dependencies (dev included)"
	@echo "lint                ruff check + ruff format --check + mypy"
	@echo "test                pytest (offline, broker mocked)"
	@echo "demo                synthetic data -> Layer 1 -> Layer 2, offline, ~1 minute"
	@echo "report              print the committed battery results (read-only)"
	@echo "login               daily Kite login (manual 2FA in the browser)   [needs Kite Connect]"
	@echo "download-data       NIFTY 500 daily + 1-minute history              [needs Kite Connect]"
	@echo "battery-layer1      Layer 1 signal battery on the downloaded data (in-sample)"
	@echo "battery-tournament  Layer 2 strategy tournament on the downloaded data (in-sample)"

setup:
	$(BOOT_PY) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements-dev.txt

lint:
	$(VENV_PY) -m ruff check .
	$(VENV_PY) -m ruff format --check .
	$(VENV_PY) -m mypy kite_trader scripts tests

test:
	$(VENV_PY) -m pytest -q

login:
	$(VENV_PY) scripts/login.py

download-data:
	$(VENV_PY) scripts/run_battery_data.py download

battery-layer1:
	$(VENV_PY) scripts/run_battery_layer1.py

battery-tournament:
	$(VENV_PY) scripts/run_battery_tournament.py --families all --universe both

report:
	$(VENV_PY) scripts/show_results.py

demo:
	$(VENV_PY) scripts/make_demo_data.py
	$(VENV_PY) scripts/run_battery_layer1.py --timeframe daily --offline $(DEMO)
	$(VENV_PY) scripts/run_battery_tournament.py --families all --universe nifty500 --no-intraday --offline --draws 20 $(DEMO)
	@echo "Demo reports: journal/demo/ (synthetic data: the numbers mean nothing)"
