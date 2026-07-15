.PHONY: help install install-geo api web test lint metrics clean

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

help:
	@echo "SIDIF-Andes — targets disponibles"
	@echo ""
	@echo "  make install       Instala las dependencias de Python"
	@echo "  make install-geo   Instala rasterio/GDAL/pyproj (requiere libs del sistema)"
	@echo "  make api           Levanta el API en http://localhost:8000"
	@echo "  make web           Levanta el frontend en http://localhost:5173"
	@echo "  make test          Ejecuta la suite de tests"
	@echo "  make lint          Compila todos los módulos para detectar errores de sintaxis"
	@echo "  make metrics       Regenera reports/metrics/*.json"
	@echo "  make clean         Borra cachés y artefactos de build"

install:
	$(PIP) install -r requirements.txt

install-geo:
	$(PIP) install -r requirements-geo.txt

api:
	$(PYTHON) -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

web:
	cd web && npm install && npm run dev

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m compileall -q src api tests scripts

metrics:
	$(PYTHON) scripts/export_metrics.py

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	rm -rf web/node_modules web/dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
