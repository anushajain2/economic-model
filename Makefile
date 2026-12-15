.PHONY: setup test lint economics format schemas data-download data-parse data-build laws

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

# Lists the tax, benefit and pay laws that still have to be typed in.
laws:
	uv run --locked python -m pipeline laws
