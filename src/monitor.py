"""Мониторинг модели с Evidently. Запускается задачей Airflow (или вручную).

Шаги:
  1. Берёт прогнозы и показания датчиков из /shared/logs за последнее окно.
  2. Отчёт о дрейфе данных: свежие признаки vs эталон (reference).
  3. Отчёт о качестве: MAE прогноза на размеченных строках.
  4. Публикует результаты:
       - HTML-отчёты и latest.json в /shared/reports
       - метрики в Prometheus через Pushgateway (-> графики в Grafana)
       - отдельный run в MLflow (эксперимент motor-monitoring)

Решение «что делать дальше» принимает Airflow, читая latest.json.
"""
import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset, RegressionPreset

from common import (CAT_FEATURES, CHAMPION_ALIAS, EXPERIMENT_MONITORING, FEATURES,
                    LOG_DIR, MODEL_NAME, NUM_FEATURES, PROJECT_DIR, REPORTS_DIR,
                    SHARED_DIR, load_params, write_json)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("monitor")

REFERENCE_DEFAULT = PROJECT_DIR / "data" / "reference.csv"   # из DVC-пайплайна
REFERENCE_CURRENT = SHARED_DIR / "reference_current.csv"      # обновляется после переобучения
SUMMARY_PATH = REPORTS_DIR / "latest.json"
PUSHGATEWAY = os.getenv("PUSHGATEWAY_URL")                    # например pushgateway:9091
KEEP_REPORTS = 10  # HTML-отчёты Evidently весят ~4 МБ, храним последние


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
def read_jsonl(path: Path, since_ts: float) -> pd.DataFrame:
    """Читает JSONL-журнал, оставляя записи новее since_ts."""
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # недописанная строка
            if rec.get("ts", 0) >= since_ts:
                rows.append(rec)
    return pd.DataFrame(rows)


def load_production(window_minutes: int) -> pd.DataFrame:
    """Прогнозы за окно + (если пришли) реальные температуры в колонке actual."""
    since = time.time() - window_minutes * 60
    preds = read_jsonl(LOG_DIR / "predictions.jsonl", since)
    if preds.empty:
        return preds
    feedback = read_jsonl(LOG_DIR / "feedback.jsonl", since)
    if feedback.empty:
        preds["actual"] = float("nan")
        return preds
    return preds.merge(feedback[["request_id", "actual"]], on="request_id", how="left")


def load_reference() -> tuple[pd.DataFrame, Path]:
    path = REFERENCE_CURRENT if REFERENCE_CURRENT.exists() else REFERENCE_DEFAULT
    return pd.read_csv(path), path


# ---------------------------------------------------------------------------
# Evidently
# ---------------------------------------------------------------------------
def run_drift_report(current: pd.DataFrame, reference: pd.DataFrame):
    definition = DataDefinition(numerical_columns=NUM_FEATURES, categorical_columns=CAT_FEATURES)
    report = Report([DataDriftPreset(columns=FEATURES), DataSummaryPreset()])
    return report.run(
        Dataset.from_pandas(current[FEATURES], data_definition=definition),
        Dataset.from_pandas(reference[FEATURES], data_definition=definition),
    )


def parse_drift(result: dict) -> dict:
    """Достаёт из словаря Evidently долю дрейфа и оценки по колонкам."""
    out = {"drift_share": None, "drifted_count": None, "columns": {}}
    for m in result["metrics"]:
        mtype = m["config"]["type"].split(":")[-1]
        if mtype == "DriftedColumnsCount":
            out["drift_share"] = float(m["value"]["share"])
            out["drifted_count"] = int(m["value"]["count"])
        elif mtype == "ValueDrift":
            method, thr, score = m["config"]["method"], m["config"]["threshold"], float(m["value"])
            # для статтестов значение — p-value (дрейф, если МЕНЬШЕ порога),
            # для метрик расстояния — расстояние (дрейф, если БОЛЬШЕ порога)
            drifted = score < thr if "p_value" in method else score >= thr
            out["columns"][m["config"]["column"]] = {
                "score": round(score, 4), "method": method, "threshold": thr, "drifted": drifted}
    return out


def run_quality_report(labeled: pd.DataFrame):
    definition = DataDefinition(
        numerical_columns=NUM_FEATURES, categorical_columns=CAT_FEATURES,
        regression=[Regression(target="actual", prediction="prediction")],
    )
    data = Dataset.from_pandas(labeled[FEATURES + ["actual", "prediction"]], data_definition=definition)
    return Report([RegressionPreset()]).run(data, None)


def parse_mae(result: dict) -> float | None:
    for m in result["metrics"]:
        if m["config"]["type"].endswith(":MAE"):
            return float(m["value"]["mean"])
    return None


# ---------------------------------------------------------------------------
# Публикация результатов
# ---------------------------------------------------------------------------
def champion_info() -> tuple[int | None, float | None]:
    """Версия @champion и его MAE на тесте (из MLflow)."""
    try:
        from mlflow import MlflowClient
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        return int(mv.version), client.get_run(mv.run_id).data.metrics.get("test_mae")
    except Exception as e:
        log.warning("Не удалось получить чемпиона из MLflow: %s", e)
        return None, None


def push_metrics(summary: dict) -> None:
    if not PUSHGATEWAY:
        log.info("PUSHGATEWAY_URL не задан — метрики в Prometheus не отправляются")
        return
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    Gauge("motor_monitor_rows", "Строк в окне мониторинга", registry=reg).set(summary["rows"])
    Gauge("motor_monitor_last_run_unixtime", "Время последней проверки", registry=reg).set_to_current_time()
    if summary.get("champion_test_mae") is not None:
        Gauge("motor_champion_test_mae_celsius", "MAE чемпиона на тесте", registry=reg).set(
            summary["champion_test_mae"])
    if summary["status"] == "ok":
        Gauge("motor_drift_share", "Доля дрейфующих признаков", registry=reg).set(summary["drift_share"])
        Gauge("motor_drifted_columns", "Число дрейфующих признаков", registry=reg).set(summary["drifted_count"])
        g = Gauge("motor_feature_drift_score", "Оценка дрейфа признака", ["column"], registry=reg)
        for col, info in summary["columns"].items():
            g.labels(col).set(info["score"])
        a = Gauge("motor_monitor_alert", "Сработавшие условия (1 — да)", ["type"], registry=reg)
        a.labels("drift").set(int(summary["drift_alert"]))
        a.labels("mae").set(int(summary["mae_alert"]))
        if summary["production_mae"] is not None:
            Gauge("motor_production_mae_celsius", "MAE на проде (Evidently)", registry=reg).set(
                summary["production_mae"])
    try:
        push_to_gateway(PUSHGATEWAY, job="motor_monitoring", registry=reg)
        log.info("Метрики отправлены в Pushgateway %s", PUSHGATEWAY)
    except Exception as e:
        log.warning("Pushgateway недоступен: %s", e)


def log_to_mlflow(summary: dict, html_files: list[Path]) -> None:
    try:
        import mlflow
        mlflow.set_experiment(EXPERIMENT_MONITORING)
        with mlflow.start_run(run_name=f"check_{summary['checked_at'][:16]}"):
            mlflow.set_tags({"trigger": os.getenv("MONITOR_TRIGGER", "manual"),
                             "champion_version": str(summary["champion_version"])})
            metrics = {k: summary[k] for k in ("rows", "labeled_rows", "drift_share", "production_mae")
                       if summary.get(k) is not None}
            mlflow.log_metrics(metrics)
            # тяжёлые HTML-отчёты кладём в MLflow только когда что-то не так
            if summary.get("needs_attention"):
                for f in html_files:
                    mlflow.log_artifact(str(f), artifact_path="evidently")
    except Exception as e:
        log.warning("Не удалось записать проверку в MLflow: %s", e)


def cleanup_old_reports() -> None:
    for pattern in ("drift_*.html", "quality_*.html"):
        files = sorted(REPORTS_DIR.glob(pattern))
        for f in files[:-KEEP_REPORTS]:
            f.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
def main() -> dict:
    p = load_params()["monitoring"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-minutes", type=int, default=p["window_minutes"])
    args = ap.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S")
    current = load_production(args.window_minutes)
    champion_version, champion_mae = champion_info()

    summary = {"checked_at": now.isoformat(timespec="seconds"), "window_minutes": args.window_minutes,
               "rows": int(len(current)), "champion_version": champion_version,
               "champion_test_mae": champion_mae}

    if len(current) < p["min_rows"]:
        summary.update(status="not_enough_data", needs_attention=False,
                       message=f"Нужно минимум {p['min_rows']} строк, есть {len(current)}")
        write_json(SUMMARY_PATH, summary)
        push_metrics(summary)
        log.info(summary["message"])
        return summary

    reference, ref_path = load_reference()
    drift_eval = run_drift_report(current, reference)
    drift = parse_drift(drift_eval.dict())
    drift_html = REPORTS_DIR / f"drift_{stamp}.html"
    drift_eval.save_html(str(drift_html))
    html_files = [drift_html]

    labeled = current.dropna(subset=["actual"])
    # качество считаем только по прогнозам ТЕКУЩЕГО чемпиона: в окне могут быть
    # прогнозы старой версии, и они исказили бы MAE сразу после переобучения
    if champion_version is not None and "model_version" in labeled:
        labeled = labeled[labeled["model_version"] == champion_version]
    production_mae = None
    if len(labeled) >= p["min_rows"] // 2:
        quality_eval = run_quality_report(labeled)
        production_mae = parse_mae(quality_eval.dict())
        quality_html = REPORTS_DIR / f"quality_{stamp}.html"
        quality_eval.save_html(str(quality_html))
        html_files.append(quality_html)

    drift_alert = drift["drift_share"] >= p["drift_share_threshold"]
    mae_alert = bool(production_mae is not None and champion_mae
                     and production_mae > p["mae_degradation_factor"] * champion_mae)
    summary.update(
        status="ok",
        labeled_rows=int(len(labeled)),
        reference=str(ref_path),
        drift_share=round(drift["drift_share"], 3),
        drifted_count=drift["drifted_count"],
        drifted_columns=[c for c, i in drift["columns"].items() if i["drifted"]],
        columns=drift["columns"],
        production_mae=None if production_mae is None else round(production_mae, 3),
        drift_alert=bool(drift_alert),
        mae_alert=mae_alert,
        needs_attention=bool(drift_alert or mae_alert),
        reports=[f.name for f in html_files],
    )
    write_json(SUMMARY_PATH, summary)
    push_metrics(summary)
    log_to_mlflow(summary, html_files)
    cleanup_old_reports()
    log.info("Итог: %s", json.dumps({k: summary[k] for k in (
        "rows", "drift_share", "drifted_columns", "production_mae", "champion_test_mae",
        "needs_attention")}, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
