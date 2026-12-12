.PHONY: install test lint format run api validate build

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests
	ruff format --check src tests
	cfn-lint template.yaml

format:
	ruff format src tests
	ruff check --fix src tests

run:
	python -m pipeline.cli examples/quarterly_update.txt

api:
	uvicorn pipeline.api.app:app --app-dir src --reload

# Needs the AWS SAM CLI. These only build and validate; nothing is deployed.
validate:
	sam validate --lint

build:
	sam build
