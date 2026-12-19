FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROJECT_ROOT=/app \
    HOME=/home/orderpulse \
    HF_HOME=/home/orderpulse/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/* \
    && groupadd --system orderpulse \
    && useradd --system --gid orderpulse --home-dir /home/orderpulse --create-home orderpulse

COPY pyproject.toml README.md ./
COPY orderpulse/ ./orderpulse/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[ui]"

COPY dashboard/ ./dashboard/
COPY data/policies/ ./data/policies/
COPY artifacts/ ./artifacts/

RUN mkdir -p /app/data/processed /app/data/raw /app/reports /home/orderpulse/.cache/huggingface && \
    chown -R orderpulse:orderpulse /app /home/orderpulse

USER orderpulse

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health')"]

CMD ["uvicorn", "orderpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
