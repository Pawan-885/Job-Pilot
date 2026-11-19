# JobPilot developer commands. Run `make help`.
SHELL := /bin/bash
UV := uv run
SUBSET ?= 20000
PORT ?= 8000

.PHONY: help setup db-up db-down migrate ingest refresh dev api web test lint typecheck eval eval-smoke fmt

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install Python + frontend deps, copy .env template
	uv sync --all-extras
	[ -f .env ] || cp .env.example .env
	cd frontend && npm install

db-up:  ## Start Postgres+pgvector (docker compose)
	docker compose up -d --wait db
	docker exec jobpilot-db psql -U jobpilot -tc "SELECT 1 FROM pg_database WHERE datname='jobpilot_test'" | grep -q 1 || \
	  docker exec jobpilot-db psql -U jobpilot -c "CREATE DATABASE jobpilot_test"

db-down:  ## Stop Postgres (data volume kept)
	docker compose down

migrate:  ## Apply Alembic migrations
	cd backend && $(UV) alembic upgrade head

ingest:  ## Clean, embed and load SUBSET jobs (default 20000; resumable)
	$(UV) python -m ingestion.pipeline --subset $(SUBSET)

refresh:  ## Simulate new/changed/expired postings and re-embed only what changed
	$(UV) python -m ingestion.refresh

api:  ## Run the FastAPI backend with reload
	$(UV) uvicorn app.api.main:app --app-dir backend --reload --port $(PORT)

web:  ## Run the Next.js frontend
	cd frontend && npm run dev

dev:  ## Run API + frontend together
	$(MAKE) -j2 api web

test:  ## Run the test suite
	$(UV) pytest -q

lint:  ## Ruff lint + format check
	$(UV) ruff check . && $(UV) ruff format --check .

fmt:  ## Auto-format
	$(UV) ruff check --fix . && $(UV) ruff format .

typecheck:  ## mypy (strict)
	$(UV) mypy backend/app ingestion evals

eval:  ## Run all evals, write evals/results/*.md
	$(UV) python -m evals.run_all

eval-smoke:  ## 10-case smoke subset (used in CI)
	$(UV) python -m evals.run_all --smoke
