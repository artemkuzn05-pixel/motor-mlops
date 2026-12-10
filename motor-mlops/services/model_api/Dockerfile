# Контекст сборки — корень проекта (см. docker-compose.yml)
FROM python:3.12-slim

WORKDIR /app
COPY services/model_api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/common.py services/model_api/app.py ./

ENV PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

EXPOSE 8000
# один воркер: метрики prometheus_client живут в памяти процесса
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
