FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    MODEL_CACHE_DIR=/home/user/app/.cache/models \
    MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

COPY requirements.txt deploy/constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt \
    && mkdir -p /home/user/app/.cache/models /home/user/app/data \
    && chown -R user:user /home/user/app

USER user
COPY --chown=user app ./app

RUN python -c "import app.services.embeddings as m; m.get_text_embedding(); m.get_cross_encoder()"

COPY --chown=user deploy/demo_library ./data/chroma
COPY --chown=user --from=frontend /build/dist ./frontend/dist

ENV PUBLIC_DEMO=true \
    HF_HUB_OFFLINE=1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*'"]
