"""Общие константы и утилиты проекта.

Этот файл используется и пайплайном обучения (DVC), и сервисом модели,
и задачами Airflow — поэтому список признаков задан в одном месте.
"""
import hashlib
import json
import os
from pathlib import Path

# --- Признаки и целевая переменная -----------------------------------------
NUM_FEATURES = ["speed_rpm", "torque_nm", "current_a", "ambient_c", "duty_cycle"]
CAT_FEATURES = ["cooling"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "winding_temp_c"

# --- MLflow ----------------------------------------------------------------
# На вашем компьютере MLflow из docker compose доступен на localhost:5000;
# в контейнерах переменная задана явно (http://mlflow:5000).
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
MODEL_NAME = os.getenv("MODEL_NAME", "motor-temp-model")
CHAMPION_ALIAS = "champion"
EXPERIMENT_TRAINING = "motor-temperature"
EXPERIMENT_MONITORING = "motor-monitoring"

# --- Пути (в контейнерах переопределяются переменными окружения) -----------
PROJECT_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parents[1]))
SHARED_DIR = Path(os.getenv("SHARED_DIR", PROJECT_DIR / "shared"))
LOG_DIR = SHARED_DIR / "logs"
REPORTS_DIR = SHARED_DIR / "reports"


def load_params(path: Path | None = None) -> dict:
    """Читает params.yaml (единый источник гиперпараметров для DVC и кода)."""
    import yaml

    path = path or PROJECT_DIR / "params.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_md5(path: Path) -> str:
    """MD5 файла — тем же способом DVC считает хэш данных."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # атомарная замена: читатель никогда не увидит полфайла
