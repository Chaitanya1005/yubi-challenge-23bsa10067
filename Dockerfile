# syntax=docker/dockerfile:1
FROM python:3.12.8-slim@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0 AS base

WORKDIR /app

# Strict dependency pinning: requirements.txt pins every top-level and
# transitive version used during development (captured via pip freeze).
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY pyproject.toml ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir -e .

ENTRYPOINT ["bash", "-c"]
CMD ["python scripts/generate_sample_data.py && mkdir -p out && python -m pytest -q && python -m bondpricer.cli --bonds data/sample_bonds.csv --prices data/sample_prices.csv --out out/results.csv"]
