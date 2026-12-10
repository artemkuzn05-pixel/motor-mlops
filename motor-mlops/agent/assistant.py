"""MLOps-ассистент на LangChain: отвечает на вопросы о состоянии модели.

Агент сам решает, какие инструменты вызвать:
    get_service_status     — сводка из Prometheus (нагрузка, ошибки, задержка, онлайн-MAE)
    run_promql             — произвольный PromQL-запрос
    get_monitoring_report  — последняя проверка Evidently из Airflow (+ итог переобучения)
    get_model_registry     — версии модели в MLflow Registry и их метрики
    predict_temperature    — прогноз через сервис модели

Запуск (из корня проекта, при поднятом docker compose):
    python agent/assistant.py                         # интерактивный чат
    python agent/assistant.py "Почему выросла ошибка модели?"

LLM задаётся переменной LLM_MODEL в формате "<провайдер>:<модель>":
    ollama:qwen3:8b   (по умолчанию; локально, нужен Ollama: `ollama pull qwen3:8b`)
    openai:<модель>   (+ OPENAI_API_KEY; для OpenAI-совместимых API ещё OPENAI_BASE_URL)
"""
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
MODEL_API_URL = os.getenv("MODEL_API_URL", "http://localhost:8000")
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", Path(__file__).resolve().parents[1] / "shared" / "reports"))
LLM_MODEL = os.getenv("LLM_MODEL", "ollama:qwen3:8b")
MODEL_NAME = os.getenv("MODEL_NAME", "motor-temp-model")

SYSTEM_PROMPT = """Ты — MLOps-ассистент инженера. Ты следишь за ML-моделью, которая предсказывает
температуру обмотки асинхронного двигателя (°C) по признакам: скорость (об/мин), момент (Н·м),
ток (А), температура окружающей среды (°C), ПВ (duty_cycle, 0..1) и тип охлаждения
(fan / liquid / natural).

Инфраструктура: модель обучается DVC-пайплайном и хранится в MLflow (алиас @champion),
сервис на FastAPI отдаёт метрики в Prometheus, Airflow каждые 10 минут проверяет дрейф
и качество через Evidently и при проблемах переобучает модель, n8n шлёт алерты в Telegram.

Правила:
- Отвечай по-русски, кратко и по делу.
- Любые числа бери ТОЛЬКО из инструментов, не выдумывай их.
- Если инструмент вернул ошибку — скажи, какой сервис недоступен.
- Разбирая проблему, сравни онлайн-MAE с MAE модели на тесте, посмотри, какие признаки
  дрейфуют, какая версия модели загружена, было ли переобучение. Затем предложи действия
  (например: дождаться переобучения, запустить DAG motor_monitoring с force_retrain=true,
  проверить источник данных)."""


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def _prom_query(query: str) -> list[dict]:
    r = requests.get(f"{PROMETHEUS_URL}/api/v1/query", params={"query": query}, timeout=10)
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "success":
        raise RuntimeError(data.get("error", "ошибка Prometheus"))
    return data["data"]["result"]


def _prom_scalar(query: str) -> float | None:
    result = _prom_query(query)
    if not result:
        return None
    value = float(result[0]["value"][1])
    return None if math.isnan(value) or math.isinf(value) else round(value, 4)


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------------------
# Инструменты агента. Docstring = описание инструмента для LLM, поэтому он подробный.
# ---------------------------------------------------------------------------
@tool
def get_service_status() -> str:
    """Текущее состояние сервиса модели по метрикам Prometheus: запросов в секунду,
    доля ошибок (%), задержка инференса p95 (с), онлайн-MAE по показаниям датчиков (°C),
    загруженная версия модели и доля дрейфующих признаков из последней проверки Evidently.
    Вызывай первым, когда спрашивают, как дела у модели или сервиса."""
    queries = {
        "requests_per_second": 'sum(rate(http_requests_total{handler="/predict"}[5m]))',
        "error_rate_percent": '100 * sum(rate(http_requests_total{handler="/predict",status=~"4..|5.."}[5m]))'
                              ' / sum(rate(http_requests_total{handler="/predict"}[5m]))',
        "inference_p95_seconds": "histogram_quantile(0.95, sum by (le) (rate(model_inference_seconds_bucket[5m])))",
        "online_mae_celsius": "rate(model_feedback_abs_error_celsius_sum[10m])"
                              " / rate(model_feedback_abs_error_celsius_count[10m])",
        "champion_test_mae_celsius": "motor_champion_test_mae_celsius",
        "loaded_model_version": "model_loaded_version",
        "drift_share": "motor_drift_share",
        "service_up": 'up{job="model-api"}',
    }
    try:
        status = {name: _prom_scalar(q) for name, q in queries.items()}
    except Exception as e:
        return f"Prometheus недоступен ({PROMETHEUS_URL}): {e}"
    return json.dumps(status, ensure_ascii=False)


@tool
def run_promql(query: str) -> str:
    """Выполняет произвольный PromQL-запрос к Prometheus (до 20 рядов в ответе).
    Метрики сервиса: http_requests_total{handler,method,status}, model_inference_seconds_bucket,
    model_prediction_celsius_sum/_count, model_feedback_actual_celsius_sum/_count,
    model_feedback_abs_error_celsius_sum/_count, model_loaded_version.
    Метрики мониторинга (Evidently): motor_drift_share, motor_feature_drift_score{column},
    motor_production_mae_celsius, motor_champion_test_mae_celsius, motor_monitor_rows.
    Для счётчиков используй rate(...[5m])."""
    try:
        result = _prom_query(query)[:20]
    except Exception as e:
        return f"Ошибка запроса: {e}"
    rows = [{"labels": r["metric"], "value": r.get("value", [None, None])[1]} for r in result]
    return json.dumps(rows, ensure_ascii=False) if rows else "Пустой результат"


@tool
def get_monitoring_report() -> str:
    """Последняя проверка модели в Airflow (Evidently): когда была, сколько строк, доля
    дрейфующих признаков, оценка дрейфа по каждому признаку, MAE на проде против MAE
    на тесте, сработавшие алерты. Также итог последнего переобучения (если было)."""
    summary = _read_json(REPORTS_DIR / "latest.json")
    if summary is None:
        return f"Отчётов пока нет (папка {REPORTS_DIR}). Airflow DAG motor_monitoring ещё не отработал."
    result = {"last_check": summary, "last_retrain": _read_json(REPORTS_DIR / "retrain_latest.json")}
    return json.dumps(result, ensure_ascii=False)


@tool
def get_model_registry(limit: int = 5) -> str:
    """Версии модели в MLflow Model Registry (последние `limit`): номер версии, алиасы
    (@champion — рабочая модель), MAE на тесте, кто обучил (dvc — пайплайн разработчика,
    airflow — автоматическое переобучение) и когда."""
    try:
        from mlflow import MlflowClient

        client = MlflowClient()
        versions = client.search_model_versions(
            f"name='{MODEL_NAME}'", max_results=limit, order_by=["version_number DESC"])
        # search_model_versions не возвращает алиасы — берём их у зарегистрированной модели
        aliases = client.get_registered_model(MODEL_NAME).aliases  # {"champion": "5"}
        rows = []
        for mv in versions:
            run = client.get_run(mv.run_id)
            rows.append({
                "version": int(mv.version),
                "aliases": [a for a, v in aliases.items() if str(v) == str(mv.version)],
                "test_mae": run.data.metrics.get("test_mae"),
                "trained_by": run.data.tags.get("trigger"),
                "created": datetime.fromtimestamp(mv.creation_timestamp / 1000, timezone.utc)
                .isoformat(timespec="minutes"),
            })
    except Exception as e:
        return f"MLflow недоступен ({os.environ['MLFLOW_TRACKING_URI']}): {e}"
    return json.dumps(rows, ensure_ascii=False) if rows else "В реестре нет версий модели"


@tool
def predict_temperature(speed_rpm: float, torque_nm: float, current_a: float, ambient_c: float,
                        duty_cycle: float, cooling: str) -> str:
    """Прогноз температуры обмотки (°C) текущей рабочей моделью.
    cooling — одно из: fan, liquid, natural. duty_cycle — ПВ от 0 до 1.
    Если ток не указан пользователем, оцени его как 2 + 0.9 * torque_nm."""
    payload = {"speed_rpm": speed_rpm, "torque_nm": torque_nm, "current_a": current_a,
               "ambient_c": ambient_c, "duty_cycle": duty_cycle, "cooling": cooling}
    try:
        r = requests.post(f"{MODEL_API_URL}/predict", json=payload, timeout=10)
    except requests.RequestException as e:
        return f"Сервис модели недоступен: {e}"
    return r.text


TOOLS = [get_service_status, run_promql, get_monitoring_report, get_model_registry,
         predict_temperature]


# ---------------------------------------------------------------------------
# Агент
# ---------------------------------------------------------------------------
def build_model():
    kwargs = {"temperature": 0}
    if LLM_MODEL.startswith("ollama:"):
        kwargs["reasoning"] = False  # без «размышлений» qwen3 в тексте ответа
        if os.getenv("OLLAMA_BASE_URL"):
            kwargs["base_url"] = os.environ["OLLAMA_BASE_URL"]
    return init_chat_model(LLM_MODEL, **kwargs)


def build_agent(model=None):
    return create_agent(
        model or build_model(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),  # память диалога в рамках thread_id
    )


def ask(agent, question: str, thread_id: str = "cli") -> str:
    """Задаёт вопрос и печатает ход работы агента: какие инструменты он вызвал и что получил."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    answer = ""
    for chunk in agent.stream({"messages": [{"role": "user", "content": question}]},
                              config, stream_mode="updates"):
        for update in chunk.values():
            for msg in (update or {}).get("messages", []):
                if msg.type == "ai" and msg.tool_calls:
                    for call in msg.tool_calls:
                        args = json.dumps(call["args"], ensure_ascii=False)
                        print(f"  🔧 {call['name']}({args})")
                elif msg.type == "tool":
                    preview = msg.text.replace("\n", " ")
                    print(f"  ↳ {preview[:160]}{'…' if len(preview) > 160 else ''}")
                elif msg.type == "ai" and msg.text:
                    answer = msg.text
    print(f"\n🤖 {answer}\n")
    return answer


def main() -> None:
    print(f"MLOps-ассистент (LLM: {LLM_MODEL}). Пустая строка или Ctrl+C — выход.\n")
    agent = build_agent()
    if len(sys.argv) > 1:
        ask(agent, " ".join(sys.argv[1:]))
        return
    try:
        while question := input("Вы: ").strip():
            ask(agent, question)
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
