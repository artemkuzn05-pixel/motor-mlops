"""Сервис модели: прогноз температуры обмотки двигателя.

Эндпоинты:
    POST /predict   — прогноз (модель берётся из MLflow Registry по алиасу @champion)
    POST /feedback  — «реальная» температура от датчика, приходит позже прогноза
    POST /reload    — перечитать @champion из MLflow (вызывает Airflow после переобучения)
    GET  /health    — состояние сервиса
    GET  /metrics   — метрики для Prometheus

Каждый прогноз и каждое показание датчика пишутся в JSONL-файлы в /shared/logs —
оттуда их забирает мониторинг (Evidently в задаче Airflow).
"""
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from mlflow import MlflowClient
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from common import CHAMPION_ALIAS, FEATURES, LOG_DIR, MODEL_NAME

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("model-api")

RELOAD_RETRY_SECONDS = int(os.getenv("RELOAD_RETRY_SECONDS", "15"))

# ---------------------------------------------------------------------------
# Метрики Prometheus
# ---------------------------------------------------------------------------
HTTP_REQUESTS = Counter("http_requests_total", "HTTP-запросы", ["handler", "method", "status"])
HTTP_LATENCY = Histogram("http_request_duration_seconds", "Длительность HTTP-запроса", ["handler"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
INFERENCE = Histogram("model_inference_seconds", "Время инференса модели",
                      buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.25, 0.5, 1))
PREDICTIONS = Counter("model_predictions_total", "Число прогнозов", ["model_version"])
TEMP_BUCKETS = (30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 200, 250)
PRED_VALUE = Histogram("model_prediction_celsius", "Распределение прогнозов, °C", buckets=TEMP_BUCKETS)
ACTUAL_VALUE = Histogram("model_feedback_actual_celsius", "Распределение реальных температур, °C",
                         buckets=TEMP_BUCKETS)
ABS_ERROR = Histogram("model_feedback_abs_error_celsius", "|факт - прогноз|, °C",
                      buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80))
MODEL_VERSION = Gauge("model_loaded_version", "Загруженная версия модели (0 — не загружена)")
MODEL_RELOADS = Counter("model_reloads_total", "Попытки загрузки модели", ["result"])


# ---------------------------------------------------------------------------
# Схемы запросов
# ---------------------------------------------------------------------------
class MotorFeatures(BaseModel):
    speed_rpm: float = Field(ge=0, le=6000, description="Скорость, об/мин")
    torque_nm: float = Field(ge=0, le=200, description="Момент нагрузки, Н·м")
    current_a: float = Field(gt=0, le=500, description="Ток статора, А")
    ambient_c: float = Field(ge=-40, le=80, description="Температура окружающей среды, °C")
    duty_cycle: float = Field(ge=0, le=1, description="Продолжительность включения (ПВ), 0..1")
    cooling: Literal["fan", "liquid", "natural"]


class PredictRequest(MotorFeatures):
    request_id: str | None = None


class FeedbackRequest(BaseModel):
    request_id: str
    actual: float = Field(description="Измеренная температура обмотки, °C")


# ---------------------------------------------------------------------------
# Загрузка модели из MLflow Registry
# ---------------------------------------------------------------------------
class ModelHolder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.version: int | None = None

    def get(self):
        with self._lock:
            return self.model, self.version

    def load_champion(self) -> int:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        # грузим КОНКРЕТНУЮ версию: алиас могут перевесить, пока идёт загрузка
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
        with self._lock:
            self.model, self.version = model, int(mv.version)
        MODEL_VERSION.set(int(mv.version))
        MODEL_RELOADS.labels("ok").inc()
        log.info("Загружена модель %s v%s (@%s)", MODEL_NAME, mv.version, CHAMPION_ALIAS)
        return int(mv.version)


holder = ModelHolder()


def background_loader(stop: threading.Event) -> None:
    """Пока модели нет — пытаемся загрузить её каждые N секунд.

    Так сервис можно запустить ДО первого обучения: он подхватит модель сам.
    """
    while not stop.is_set() and holder.get()[0] is None:
        try:
            holder.load_champion()
        except Exception as e:  # модели ещё нет или MLflow не поднялся
            MODEL_RELOADS.labels("error").inc()
            log.warning("Модель пока не загружена (%s). Повтор через %s с",
                        type(e).__name__, RELOAD_RETRY_SECONDS)
        stop.wait(RELOAD_RETRY_SECONDS)


# ---------------------------------------------------------------------------
# Журналы прогнозов и обратной связи (JSONL)
# ---------------------------------------------------------------------------
class JsonlWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()


pred_log = JsonlWriter(LOG_DIR / "predictions.jsonl")
feedback_log = JsonlWriter(LOG_DIR / "feedback.jsonl")

# недавние прогнозы: нужны, чтобы при /feedback посчитать ошибку
_recent: "OrderedDict[str, float]" = OrderedDict()
_recent_lock = threading.Lock()
RECENT_MAX = 50_000


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    MODEL_VERSION.set(0)
    stop = threading.Event()
    threading.Thread(target=background_loader, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Motor temperature model", version="1.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        handler = getattr(route, "path", "other")  # шаблон пути, а не сырой URL — защита от кардинальности
        if handler != "/metrics":
            HTTP_REQUESTS.labels(handler, request.method, str(status)).inc()
            HTTP_LATENCY.labels(handler).observe(time.perf_counter() - start)


@app.get("/health")
def health():
    _, version = holder.get()
    return {"status": "ok" if version else "no_model", "model_name": MODEL_NAME,
            "model_version": version}


@app.post("/predict")
def predict(req: PredictRequest):
    model, version = holder.get()
    if model is None:
        raise HTTPException(503, "Модель ещё не загружена: обучите её (dvc repro), "
                                 "сервис подхватит @champion автоматически")
    features = req.model_dump(include=set(FEATURES))
    X = pd.DataFrame([features])[FEATURES]

    t0 = time.perf_counter()
    y = float(model.predict(X)[0])
    INFERENCE.observe(time.perf_counter() - t0)
    PRED_VALUE.observe(y)
    PREDICTIONS.labels(str(version)).inc()

    rid = req.request_id or uuid.uuid4().hex
    pred_log.write({"request_id": rid, "ts": time.time(), "model_version": version,
                    **features, "prediction": round(y, 3)})
    with _recent_lock:
        _recent[rid] = y
        if len(_recent) > RECENT_MAX:
            _recent.popitem(last=False)
    return {"request_id": rid, "prediction": round(y, 2), "unit": "°C", "model_version": version}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    with _recent_lock:
        pred = _recent.pop(req.request_id, None)
    if pred is None:
        raise HTTPException(404, "Неизвестный request_id (прогноз слишком старый или не существует)")
    error = abs(req.actual - pred)
    ABS_ERROR.observe(error)
    ACTUAL_VALUE.observe(req.actual)
    feedback_log.write({"request_id": req.request_id, "ts": time.time(), "actual": req.actual})
    return {"request_id": req.request_id, "abs_error": round(error, 2)}


@app.post("/reload")
def reload():
    _, previous = holder.get()
    try:
        version = holder.load_champion()
    except Exception as e:
        MODEL_RELOADS.labels("error").inc()
        raise HTTPException(503, f"Не удалось загрузить модель: {e}")
    return {"previous_version": previous, "model_version": version}
