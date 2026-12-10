FROM python:3.12-slim

RUN pip install --no-cache-dir mlflow==3.17.1

EXPOSE 5000

# --allowed-hosts: MLflow проверяет заголовок Host (защита от DNS rebinding).
# Внутри docker-сети к нему обращаются как mlflow:5000 — это имя нужно разрешить явно.
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", "--port", "5000", "--workers", "2", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--allowed-hosts", "mlflow,mlflow:5000,localhost,localhost:*,127.0.0.1,127.0.0.1:*"]
