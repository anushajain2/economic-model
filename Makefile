.PHONY: setup test lint economics format schemas data-download data-parse data-build laws reality \
	web-setup web-data web-lint web-test web-e2e web \
	workers-setup workers-lint workers-test workers-evals

setup:
	uv sync --locked

test:
	uv run --locked pytest --cov=engine/ripple_engine

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked python -m tools.engine_numbers

# Once any economics test file exists, pytest failing to collect a test is an error.
economics:
	@if ls tests/economics/test_*.py >/dev/null 2>&1; then \
		uv run --locked pytest -m economics; \
	else \
		echo "No economics tests written yet."; \
	fi

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

schemas:
	uv run --locked python -m tools.write_schemas
	uv run --locked python -m tools.write_graph

data-download:
	uv run --locked python -m pipeline download

data-parse:
	uv run --locked python -m pipeline parse

data-build:
	uv run --locked python -m pipeline build

# Compares the model with past events, once the data, trials and behaviour are in place.
reality:
	uv run --locked python -m reality run

# Lists the tax, benefit and pay laws that still have to be typed in.
laws:
	uv run --locked python -m pipeline laws

# --- the website, in `web/` ---

web-setup:
	cd web && npm ci && node scripts/pyodide.mjs

# Run `ripple example` and `ripple presets build --data data/example` first, or use real data.
DATA ?= data/example
web-data:
	uv run --locked python -m tools.web_data --data $(DATA)

web-lint:
	cd web && npm run lint

# The same numbers in visitors' browsers as here, and the code the pages share.
web-test:
	cd web && npm test
	uv run --locked python -m tools.web_parity

# Visits every page. `npx playwright install chromium` gets the browser it uses.
web-e2e:
	cd web && npm run build && npm run e2e

web: web-data web-lint web-test web-e2e

# --- the online services, in `workers/`. Run `make web-data` first ---

workers-setup:
	cd workers && npm ci

workers-lint:
	cd workers && npm run data && npm run lint

workers-test:
	cd workers && npm run data && npm test

# Asks real AI models, which costs money: at most a few dollars. Needs ANTHROPIC_API_KEY.
workers-evals:
	@test -n "$$ANTHROPIC_API_KEY" || { echo "Set ANTHROPIC_API_KEY first."; exit 1; }
	cd workers && npm run data && npm run evals
