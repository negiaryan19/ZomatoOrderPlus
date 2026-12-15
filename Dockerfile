FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY orderpulse/ ./orderpulse/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu .

COPY data/policies/ ./data/policies/
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "orderpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
