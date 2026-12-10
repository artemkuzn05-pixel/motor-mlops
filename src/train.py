"""DVC-стадия train: обучение модели с логированием в MLflow.

Что попадает в MLflow:
    - параметры из params.yaml
    - теги: git-коммит и md5 сырых данных (связь «модель <-> код <-> данные»)
    - датасет (mlflow.log_input) и сама модель с сигнатурой
"""
import json
import subprocess

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from common import (CAT_FEATURES, EXPERIMENT_TRAINING, FEATURES, NUM_FEATURES,
                    PROJECT_DIR, TARGET, file_md5, load_params, write_json)

TRAIN = PROJECT_DIR / "data" / "processed" / "train.csv"
RAW = PROJECT_DIR / "data" / "raw" / "telemetry.csv"
MODEL_DIR = PROJECT_DIR / "models"


def build_pipeline(p: dict) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", "passthrough", NUM_FEATURES),
    ])
    model = RandomForestRegressor(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"], random_state=p["seed"], n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("model", model)])


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def train_and_log(train: pd.DataFrame, params: dict, run_name: str,
                  tags: dict) -> tuple[Pipeline, str, str]:
    """Обучает пайплайн и логирует всё в активный эксперимент MLflow.

    Возвращает (модель, run_id, model_uri).
    Используется и DVC-пайплайном, и переобучением в Airflow (retrain.py).
    """
    X, y = train[FEATURES], train[TARGET]
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_input(
            mlflow.data.from_pandas(train, targets=TARGET, name="train"), context="training"
        )

        pipe = build_pipeline(params).fit(X, y)
        mlflow.log_metric("train_mae", mean_absolute_error(y, pipe.predict(X)))
        mlflow.log_metric("train_rows", len(train))

        # MLflow 3.x по умолчанию сохраняет sklearn-модели в безопасном формате skops
        # (а не pickle). Деревья случайного леса нужно явно пометить как доверенный тип.
        model_info = mlflow.sklearn.log_model(
            pipe, name="model",
            signature=infer_signature(X, pipe.predict(X.head(5))),
            input_example=X.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        # model_uri вида models:/m-... — ссылка на залогированную модель (MLflow 3)
        return pipe, run.info.run_id, model_info.model_uri


def main() -> None:
    params = load_params()["train"]
    train = pd.read_csv(TRAIN)

    mlflow.set_experiment(EXPERIMENT_TRAINING)
    tags = {"git_commit": git_commit(), "data_md5": file_md5(RAW), "trigger": "dvc"}
    run_name = f"rf_{params['n_estimators']}_d{params['max_depth']}"
    pipe, run_id, model_uri = train_and_log(train, params, run_name, tags)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "model.joblib")
    write_json(MODEL_DIR / "run_info.json",
               {"run_id": run_id, "model_uri": model_uri})
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()
