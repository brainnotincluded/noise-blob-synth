# Makefile for noise-blob-synth project
# GPU-accelerated procedural noise and morphing blob synthesis

.PHONY: help install install-dev test test-cov clean lint format check docker-build docker-run deploy

PYTHON := python3
PIP := pip3
PYTEST := pytest
BLACK := black
FLAKE8 := flake8

# Default target
help:
	@echo "noise-blob-synth - GPU-accelerated noise and blob synthesis"
	@echo ""
	@echo "Available targets:"
	@echo "  install       Install package and dependencies"
	@echo "  install-dev   Install package with development dependencies"
	@echo "  test          Run all tests"
	@echo "  test-cov      Run tests with coverage report"
	@echo "  lint          Run linting (flake8)"
	@echo "  format        Format code with black"
	@echo "  format-check  Check code formatting without modifying"
	@echo "  clean         Remove build artifacts and cache files"
	@echo "  check         Run all checks (lint, format-check, test)"
	@echo "  deploy        Run deployment script"
	@echo ""
	@echo "GPU Check:"
	@echo "  gpu-check     Check GPU availability and CUDA version"

# Installation targets
install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: install
	$(PIP) install -e ".[dev]"

# Testing targets
test:
	$(PYTEST) tests/ -v --tb=short

test-cov:
	$(PYTEST) tests/ -v --cov=src --cov-report=term-missing --cov-report=html

test-gpu:
	$(PYTHON) -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'GPU count: {torch.cuda.device_count()}')"

# Code quality targets
lint:
	$(FLAKE8) src/ --max-line-length=120 --extend-ignore=E203,W503

format:
	$(BLACK) src/ tests/ --line-length=100

format-check:
	$(BLACK) src/ tests/ --line-length=100 --check --diff

check: format-check lint test

# Cleanup target
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true

# GPU check
gpu-check:
	@echo "Checking GPU availability..."
	$(PYTHON) -c "\
import torch; \
print('='*50); \
print('GPU Information'); \
print('='*50); \
print(f'PyTorch version: {torch.__version__}'); \
print(f'CUDA available: {torch.cuda.is_available()}'); \
if torch.cuda.is_available(): \
    print(f'CUDA version: {torch.version.cuda}'); \
    print(f'GPU count: {torch.cuda.device_count()}'); \
    for i in range(torch.cuda.device_count()): \
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}'); \
        print(f'    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB'); \
else: \
    print('WARNING: No GPU detected. Running on CPU.'); \
print('='*50)"

# Build targets
build:
	$(PYTHON) setup.py sdist bdist_wheel

# Docker targets (optional)
docker-build:
	docker build -t noise-blob-synth:latest .

docker-run:
	docker run --gpus all -it --rm noise-blob-synth:latest

# Deployment
deploy:
	@echo "Running deployment script..."
	bash deploy.sh

# Server targets (for production)
server-install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e ".[server]"

server-start:
	@echo "Starting server (requires server dependencies)..."
	$(PYTHON) -m uvicorn server:app --host 0.0.0.0 --port 8000 --workers 4
