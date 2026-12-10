# Контекст сборки — корень проекта (см. docker-compose.yml)
FROM apache/airflow:3.3.2-python3.12

# ML-зависимости ставим в ОТДЕЛЬНОЕ виртуальное окружение /opt/mlenv:
# так Evidently/MLflow/sklearn не конфликтуют с зависимостями самого Airflow.
# Задачи DAG запускают ML-код через /opt/mlenv/bin/python.
USER root
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN python -m venv /opt/mlenv \
 && PIP_USER=false /opt/mlenv/bin/pip install --no-cache-dir -r /tmp/requirements-ml.txt \
 && rm /tmp/requirements-ml.txt
USER airflow

ENV MLFLOW_DISABLE_AGENT_HINT=1
