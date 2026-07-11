.PHONY: install dev test lint run docker-build compose-up compose-down benchmark

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt && pip install -e .

test:
	PYTHONPATH=src pytest

lint:
	ruff check src tests

run:
	PYTHONPATH=src uvicorn router.app:app --host 0.0.0.0 --port 8080 --reload

docker-build:
	docker build -f docker/Dockerfile -t llmops-tradeoff-engine:latest .

compose-up:
	docker compose -f docker/docker-compose.yaml up --build

compose-down:
	docker compose -f docker/docker-compose.yaml down

benchmark:
	PYTHONPATH=src python benchmarks/mlflow_benchmark.py
