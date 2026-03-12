.PHONY: help install download-data train export serve test docker-build docker-up clean

PYTHON := python
DATA_DIR := data
MODEL_DIR := models
CHECKPOINT_DIR := $(MODEL_DIR)/checkpoints

help:
	@echo "CatDog Classification - Available commands:"
	@echo ""
	@echo "  Setup:"
	@echo "    make install          Install dependencies"
	@echo "    make download-data    Download Oxford-IIIT Pet dataset"
	@echo ""
	@echo "  Training:"
	@echo "    make train            Train EfficientNet-B0 model"
	@echo "    make train-resume     Resume training from checkpoint"
	@echo ""
	@echo "  Export:"
	@echo "    make export           Export model to TorchScript + ONNX"
	@echo "    make package-torchserve  Package model for TorchServe"
	@echo ""
	@echo "  Serving:"
	@echo "    make serve            Start FastAPI server (dev mode)"
	@echo "    make serve-torchserve Start TorchServe"
	@echo ""
	@echo "  Docker:"
	@echo "    make docker-build     Build all Docker images"
	@echo "    make docker-up        Start all services"
	@echo "    make docker-down      Stop all services"
	@echo ""
	@echo "  Testing:"
	@echo "    make test             Run all tests"
	@echo "    make test-api         Run API tests only"
	@echo ""
	@echo "  Utilities:"
	@echo "    make clean            Clean generated files"
	@echo "    make lint             Run linter"

install:
	pip install -r requirements.txt

download-data:
	$(PYTHON) src/data/download.py

train:
	$(PYTHON) src/train.py \
		--data-dir $(DATA_DIR)/processed \
		--checkpoint-dir $(CHECKPOINT_DIR) \
		--epochs 20 \
		--batch-size 32 \
		--lr 1e-3 \
		--backbone efficientnet_b0

train-resume:
	$(PYTHON) src/train.py \
		--data-dir $(DATA_DIR)/processed \
		--checkpoint-dir $(CHECKPOINT_DIR) \
		--resume \
		--epochs 20

export:
	$(PYTHON) src/export.py \
		--checkpoint $(CHECKPOINT_DIR)/best_model.pth \
		--output-dir $(MODEL_DIR)/exported \
		--format all

package-torchserve:
	$(PYTHON) scripts/package_torchserve.py \
		--model-path $(MODEL_DIR)/exported/model.pt \
		--handler serving/torchserve/handler.py \
		--output-dir serving/torchserve/model_store

serve:
	uvicorn serving.fastapi.app.main:app --host 0.0.0.0 --port 8000 --reload

serve-torchserve:
	torchserve --start \
		--ncs \
		--model-store serving/torchserve/model_store \
		--models catdog=catdog_classifier.mar \
		--ts-config serving/torchserve/config.properties

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

test:
	pytest tests/ -v --cov=serving --cov=src --cov-report=html

test-api:
	pytest tests/test_api.py -v

lint:
	ruff check src/ serving/ tests/
	black --check src/ serving/ tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .coverage htmlcov/ .pytest_cache/
	rm -rf logs/*.log
