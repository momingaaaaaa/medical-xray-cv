.DEFAULT_GOAL := help
PY ?= python

.PHONY: help install weights data train eval api ui lint format type test check docker-build up down onnx clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with dev + ui extras (CPU torch)
	pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
	pip install -e ".[dev,ui]"

weights:  ## Download and verify the released checkpoint (~94 MB)
	$(PY) scripts/download_weights.py

data:  ## Materialise the dataset from the HuggingFace mirror (~1.2 GB)
	$(PY) scripts/prepare_data.py

train:  ## Reproduce the published model (8 epochs)
	$(PY) -m xray.train

eval:  ## Evaluate on the held-out test split, with a 20-image deletion test
	$(PY) -m xray.evaluate --split test --deletion-test 20

api:  ## Run the API on :8000 with reload
	uvicorn api.main:app --reload --port 8000

ui:  ## Run the Streamlit client (the API must be running)
	streamlit run streamlit_app.py

lint:  ## Lint
	ruff check .

format:  ## Format
	ruff format .

type:  ## Type-check
	mypy

test:  ## Test with coverage
	pytest --cov --cov-report=term-missing

check: lint type test  ## Exactly what CI runs

docker-build:  ## Build both images
	docker build --target runtime -t medical-xray-cv:local .
	docker build --target ui -t medical-xray-cv-ui:local .

up:  ## Start API + UI with docker compose
	docker compose up --build -d

down:  ## Stop the stack
	docker compose down

onnx:  ## Export ONNX and check numerical parity
	$(PY) scripts/export_onnx.py --verify

clean:  ## Remove local caches and coverage artefacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
