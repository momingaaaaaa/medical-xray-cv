# syntax=docker/dockerfile:1

# ------------------------------------------------------------------ api image
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# curl is only there for the HEALTHCHECK; Pillow ships its own libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU build first, otherwise pip resolves the CUDA wheel and the image grows
# by ~2 GB for no benefit on a CPU-only host.
COPY docker/requirements-api.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements-api.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
RUN pip install --no-deps . \
    && useradd --create-home --uid 10001 app \
    && chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

# Weights are NOT baked into the image: they are mounted read-only from
# ./models (see docker-compose.yml) so the image stays reproducible and small.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------------------- ui image
FROM runtime AS ui

USER root
RUN pip install "streamlit>=1.38" "httpx>=0.27"
COPY streamlit_app.py ./
RUN chown -R app:app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "streamlit_app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
