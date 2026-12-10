"""Переобучение на свежих размеченных данных с прода. Запускается из Airflow.

Логика:
  1. Берём размеченные строки с прода (прогноз + показание датчика) за окно.
  2. Делим их ПО ВРЕМЕНИ: ранние 70% — в обучение, поздние 30% — holdout.
  3. Кандидат = та же модель, обученная на исходном train + ранних прод-данных.
  4. Кандидат и текущий @champion оцениваются на одном holdout.
  5. Если кандидат лучше — регистрируем, вешаем @champion, обновляем эталон
     для мониторинга (теперь «норма» — это новый режим работы).
Результат пишется в /shared/reports/retrain_latest.json — его читает Airflow.
"""
import argparse
import logging
import os
from datetime import datetime, timezone

import mlflow
import pandas as pd

from common import (EXPERIMENT_TRAINING, FEATURES, PROJECT_DIR, REPORTS_DIR, TARGET,
                    load_params, write_json)
from evaluate import champion_mae_on, regression_metrics, register
from monitor import REFERENCE_CURRENT, load_production
from train import train_and_log

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retrain")

BASE_TRAIN = PROJECT_DIR / "data" / "processed" / "train.csv"
RESULT_PATH = REPORTS_DIR / "retrain_latest.json"


def main() -> dict:
    params = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-minutes", type=int, default=params["monitoring"]["window_minutes"])
    args = ap.parse_args()

    prod = load_production(args.window_minutes)
    labeled = prod.dropna(subset=["actual"]) if not prod.empty else prod
    min_rows = params["monitoring"]["min_rows"]
    if len(labeled) < min_rows:
        result = {"status": "skipped", "promoted": False,
                  "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "message": f"Мало размеченных данных: {len(labeled)} < {min_rows}"}
        write_json(RESULT_PATH, result)
        log.info(result["message"])
        return result

    labeled = labeled.sort_values("ts").rename(columns={"actual": TARGET})
    split = int(len(labeled) * 0.7)
    prod_train, holdout = labeled.iloc[:split], labeled.iloc[split:]
    base = pd.read_csv(BASE_TRAIN)
    train = pd.concat([base[FEATURES + [TARGET]], prod_train[FEATURES + [TARGET]]], ignore_index=True)
    log.info("Обучение: base=%d + prod=%d строк, holdout=%d", len(base), len(prod_train), len(holdout))

    mlflow.set_experiment(EXPERIMENT_TRAINING)
    tags = {"trigger": os.getenv("RETRAIN_TRIGGER", "manual"), "prod_rows": str(len(prod_train)),
            "data_hash": str(pd.util.hash_pandas_object(train).sum())}
    pipe, run_id, model_uri = train_and_log(train, params["train"], "retrain_on_production", tags)

    metrics = regression_metrics(holdout[TARGET], pipe.predict(holdout[FEATURES]))
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)  # test_* здесь = качество на свежем holdout с прода

    champion_mae, champion_version = champion_mae_on(holdout)
    reg = register(model_uri, metrics, champion_mae, promote_if_better=True,
                   description="Переобучена Airflow на данных с прода")
    if reg["promoted"]:
        # новая «норма» для мониторинга дрейфа — свежие данные с прода
        labeled[FEATURES + [TARGET]].to_csv(REFERENCE_CURRENT, index=False)

    result = {"status": "ok", "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "run_id": run_id, "previous_champion": champion_version,
              "train_rows": len(train), "holdout_rows": len(holdout), **reg}
    write_json(RESULT_PATH, result)
    log.info("Кандидат MAE=%.2f, чемпион MAE=%s -> %s", metrics["test_mae"],
             f"{champion_mae:.2f}" if champion_mae else "—",
             f"v{reg['version']} стала @champion" if reg["promoted"] else "оставляем чемпиона")
    return result


if __name__ == "__main__":
    main()
