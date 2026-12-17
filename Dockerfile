FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/home/rag/.cache/huggingface HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    QDRANT_PATH=/var/lib/rag/qdrant MANIFEST_PATH=/var/lib/rag/ingestion.db \
    AUDIT_DB_PATH=/var/lib/rag/audit.db UPLOAD_DIR=/tmp/uploads

COPY requirements.txt ./
RUN python -m pip install --disable-pip-version-check --no-cache-dir --require-hashes \
        --only-binary=:all: -r requirements.txt \
    && python -m pip check

RUN groupadd --gid 10001 rag \
    && useradd --uid 10001 --gid rag --create-home --shell /usr/sbin/nologin rag \
    && install -d -o rag -g rag /var/lib/rag "$HF_HOME"

COPY app/ app/
COPY scripts/ scripts/
COPY static/ static/
COPY templates/ templates/
COPY data/sample_kb/ data/sample_kb/

USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/health', timeout=3).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
