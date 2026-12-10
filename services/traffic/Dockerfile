# Контекст сборки — корень проекта (см. docker-compose.yml)
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir "numpy>=2" "pandas>=2.2" "requests>=2.32" "confluent-kafka>=2.5"

COPY src/simulator.py src/
COPY services/traffic/send_traffic.py .

ENV PYTHONUNBUFFERED=1 \
    SRC_DIR=/app/src

CMD ["python", "send_traffic.py"]
