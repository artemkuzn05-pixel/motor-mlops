"""DAG мониторинга модели температуры двигателя.

Каждые 10 минут:

    check_model ──► decide ─┬─► notify_n8n          (алерт в Telegram через n8n)
                            ├─► retrain ──► reload_api
                            └─► all_good

Принцип: Airflow ОРКЕСТРИРУЕТ, а не считает. Тяжёлый ML-код (Evidently, sklearn,
MLflow) живёт в отдельном виртуальном окружении /opt/mlenv и запускается через
BashOperator — так зависимости модели не конфликтуют с зависимостями Airflow.

Ручной запуск с переобучением: Trigger DAG -> параметр force_retrain = true.
"""
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib import request as urlrequest

from airflow.sdk import Param, dag, task

log = logging.getLogger(__name__)

ML_PYTHON = os.getenv("ML_PYTHON", "/opt/mlenv/bin/python")
PROJECT_DIR = os.getenv("PROJECT_DIR", "/opt/project")
REPORTS = Path(os.getenv("SHARED_DIR", "/shared")) / "reports"
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "http://n8n:5678/webhook/drift-alert")
MODEL_API_URL = os.getenv("MODEL_API_URL", "http://model-api:8000")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _post_json(url: str, payload: dict | None = None, timeout: int = 15) -> dict:
    data = json.dumps(payload or {}).encode()
    req = urlrequest.Request(url, data=data, method="POST",
                             headers={"Content-Type": "application/json"})
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode() or "{}"
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body}


@dag(
    dag_id="motor_monitoring",
    schedule="*/10 * * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={"force_retrain": Param(False, type="boolean",
                                   description="Переобучить модель независимо от результатов проверки")},
    tags=["mlops", "monitoring"],
    doc_md=__doc__,
)
def motor_monitoring():

    @task.bash(env={"MONITOR_TRIGGER": "airflow"}, append_env=True)
    def check_model() -> str:
        """Evidently: дрейф данных + MAE на проде -> /shared/reports/latest.json."""
        return f"{ML_PYTHON} {PROJECT_DIR}/src/monitor.py"

    @task.branch
    def decide(**context) -> list[str] | str:
        """Выбирает ветку по результатам проверки."""
        import yaml

        summary = _read_json(REPORTS / "latest.json")
        if context["params"].get("force_retrain"):
            log.info("force_retrain=true — переобучаем принудительно")
            return ["notify_n8n", "retrain"]
        if summary.get("status") != "ok":
            log.info("Проверка не выполнена: %s", summary.get("message"))
            return "all_good"
        if not summary.get("needs_attention"):
            log.info("Дрейф %.0f%%, MAE %s — всё в норме",
                     100 * summary["drift_share"], summary.get("production_mae"))
            return "all_good"

        # защита от «шторма»: не переобучаем и не спамим чаще, чем раз в cooldown
        params = yaml.safe_load(Path(PROJECT_DIR, "params.yaml").read_text())["monitoring"]
        last = _read_json(REPORTS / "retrain_latest.json").get("finished_at")
        if last:
            since = datetime.now(timezone.utc) - datetime.fromisoformat(last)
            if since < timedelta(minutes=params["retrain_cooldown_minutes"]):
                log.info("Проблема есть, но последнее переобучение было %s назад — ждём", since)
                return "all_good"
        return ["notify_n8n", "retrain"]

    @task
    def notify_n8n() -> None:
        """Отправляет сводку в n8n (webhook). Ошибка n8n не должна ронять пайплайн."""
        s = _read_json(REPORTS / "latest.json")
        payload = {k: s.get(k) for k in (
            "checked_at", "rows", "drift_share", "drifted_columns", "production_mae",
            "champion_version", "champion_test_mae", "drift_alert", "mae_alert")}
        payload["retrain_started"] = True
        try:
            _post_json(N8N_WEBHOOK_URL, payload)
            log.info("Алерт отправлен в n8n")
        except Exception as e:
            log.warning("n8n недоступен или workflow не опубликован (%s) — пропускаем", e)

    @task.bash(env={"RETRAIN_TRIGGER": "airflow"}, append_env=True)
    def retrain() -> str:
        """Обучает кандидата на свежих данных и продвигает его, если он лучше."""
        return f"{ML_PYTHON} {PROJECT_DIR}/src/retrain.py"

    @task
    def reload_api() -> dict:
        """Если появился новый @champion — просим сервис перечитать модель."""
        result = _read_json(REPORTS / "retrain_latest.json")
        if not result.get("promoted"):
            log.info("Новый чемпион не выбран — сервис не трогаем")
            return {"reloaded": False}
        response = _post_json(f"{MODEL_API_URL}/reload")
        log.info("Сервис перезагрузил модель: %s", response)
        return {"reloaded": True, **response}

    @task
    def all_good() -> None:
        log.info("Действий не требуется")

    checked = check_model()
    branch = decide()
    retrained = retrain()
    checked >> branch >> [notify_n8n(), retrained, all_good()]
    retrained >> reload_api()


motor_monitoring()
