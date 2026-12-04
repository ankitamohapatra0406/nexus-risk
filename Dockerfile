FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY models_scratch/ ./models_scratch/
COPY explainability/ ./explainability/
COPY checkpoints/ ./checkpoints/

RUN useradd --create-home --uid 10001 appuser
USER appuser

CMD exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080} --forwarded-allow-ips='*'