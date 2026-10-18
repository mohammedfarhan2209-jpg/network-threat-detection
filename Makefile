# =============================================================================
# Makefile — Network Traffic Monitoring and Threat Identification
# =============================================================================
.PHONY: help install train train-real test lint format dashboard docker-build \
        docker-up clean sample-data

help:
	@echo "Available targets:"
	@echo "  install      Install Python dependencies"
	@echo "  sample-data  Generate the bundled synthetic sample dataset"
	@echo "  train        Train the full pipeline on synthetic demo data"
	@echo "  train-real   Train the full pipeline on data/raw/*.csv (real CICIDS-2017)"
	@echo "  dashboard    Launch the Streamlit dashboard"
	@echo "  test         Run the test suite with coverage"
	@echo "  lint         Run flake8 static analysis"
	@echo "  format       Auto-format code with black + isort"
	@echo "  docker-build Build the Docker image"
	@echo "  docker-up    Train (if needed) and launch the dashboard via Docker Compose"
	@echo "  clean        Remove caches, logs, and generated artifacts"

install:
	pip install -r requirements.txt

sample-data:
	python scripts/generate_sample_data.py --n-rows 5000

train:
	python -m src.pipeline --use-synthetic --n-rows 60000

train-real:
	python -m src.pipeline --data-dir data/raw

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	flake8 src/ dashboard/ tests/ scripts/ --max-line-length=100

format:
	black src/ dashboard/ tests/ scripts/
	isort src/ dashboard/ tests/ scripts/

docker-build:
	docker compose build

docker-up:
	docker compose run --rm train
	docker compose up dashboard

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage htmlcov/
	rm -f logs/*.log
	rm -f models/*.pkl models/*.json
	rm -f reports/*.json reports/figures/*.png
