"""DVC-стадия evaluate: метрики на тесте + регистрация модели в MLflow Model Registry.

Новая версия получает алиас @champion, только если она лучше текущего чемпиона
на ТОМ ЖЕ тестовом наборе (сравниваем честно: обе модели на одних данных).
"""
import json

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import max_error, mean_absolute_error, r2_score, root_mean_squared_error

from common import (CHAMPION_ALIAS, FEATURES, MODEL_NAME, PROJECT_DIR, TARGET,
                    load_params, write_json)

TEST = PROJECT_DIR / "data" / "processed" / "test.csv"
MODEL_DIR = PROJECT_DIR / "models"
PLOTS_DIR = PROJECT_DIR / "plots"


def regression_metrics(y_true, y_pred, prefix: str = "test") -> dict:
    return {
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(root_mean_squared_error(y_true, y_pred)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
        f"{prefix}_max_error": float(max_error(y_true, y_pred)),
    }


def champion_mae_on(df: pd.DataFrame) -> tuple[float | None, str | None]:
    """MAE текущего чемпиона на переданных данных (None, если чемпиона ещё нет)."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None, None
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    return float(mean_absolute_error(df[TARGET], model.predict(df[FEATURES]))), mv.version


def register(model_uri: str, metrics: dict, champion_mae: float | None,
             promote_if_better: bool, description: str) -> dict:
    """Регистрирует версию модели и при необходимости делает её чемпионом."""
    client = MlflowClient()
    mv = mlflow.register_model(model_uri, MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "test_mae", f"{metrics['test_mae']:.3f}")
    client.update_model_version(MODEL_NAME, mv.version, description=description)

    promote = (champion_mae is None or not promote_if_better
               or metrics["test_mae"] < champion_mae - 1e-6)  # допуск на шум float
    if promote:
        client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, mv.version)
    return {"version": int(mv.version), "promoted": promote,
            "new_mae": metrics["test_mae"], "champion_mae_same_data": champion_mae}


def main() -> None:
    params = load_params()["evaluate"]
    info = json.loads((MODEL_DIR / "run_info.json").read_text())
    pipe = joblib.load(MODEL_DIR / "model.joblib")
    test = pd.read_csv(TEST)

    pred = pipe.predict(test[FEATURES])
    metrics = regression_metrics(test[TARGET], pred)
    write_json(PROJECT_DIR / "metrics.json", metrics)

    PLOTS_DIR.mkdir(exist_ok=True)
    plot_df = pd.DataFrame({"actual": test[TARGET], "predicted": np.round(pred, 2)})
    plot_df.to_csv(PLOTS_DIR / "predictions.csv", index=False)

    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(PLOTS_DIR / "predictions.csv"), artifact_path="evaluation")

    champion_mae, champion_version = champion_mae_on(test)
    result = register(info["model_uri"], metrics, champion_mae, params["promote_if_better"],
                      description="Обучена DVC-пайплайном (dvc repro)")
    result["previous_champion"] = champion_version
    write_json(MODEL_DIR / "registry.json", result)

    print(json.dumps(metrics, indent=2))
    status = "стала @champion" if result["promoted"] else "НЕ лучше чемпиона, алиас не перенесён"
    print(f"Зарегистрирована {MODEL_NAME} v{result['version']}: {status}")


if __name__ == "__main__":
    main()
