PYTHON ?= python
JOBS ?= 1
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: check format test example reproduce
check:
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m ruff check .
	$(PYTHON) -m pytest -q

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

test:
	$(PYTHON) -m pytest -q

example reproduce:
	$(PYTHON) experiments/run_all.py --group coursework
