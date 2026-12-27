# Single container for Render's free plan: React UI + FastAPI + small local ONNX models.

# ---- 1. Build the React frontend ----
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. Python runtime ----
FROM python:3.13-slim

# libgomp is the OpenMP runtime ONNX Runtime needs on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
# MALLOC_ARENA_MAX: fewer glibc malloc arenas keep resident memory low on a 512 MB instance.
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    MODEL_CACHE_DIR=/home/user/app/.cache/models \
    MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

# The exact package versions tested locally.
COPY requirements.txt deploy/constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

USER user
COPY --chown=user app ./app

# Bake the 8-bit embedding and reranker models into the image (about 25 MB).
RUN python -c "import app.services.embeddings as m; m.get_text_embedding(); m.get_cross_encoder()"

# The curated demo library (built by deploy/build_demo_library.py) and the React build.
COPY --chown=user deploy/demo_library ./data/chroma
COPY --chown=user --from=frontend /build/dist ./frontend/dist

# Public-site behaviour: hidden API docs, private temporary uploads, rate limiting, warm-up.
# The models are already in the image, so runtime never needs to download them.
ENV PUBLIC_DEMO=true \
    HF_HUB_OFFLINE=1

# Render provides the port in $PORT; exec replaces the shell so uvicorn receives stop signals.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*'"]
