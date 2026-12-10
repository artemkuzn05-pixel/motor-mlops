"""Генератор нагрузки: имитирует двигатели на производстве.

Для каждого «замера» шлёт POST /predict, а затем POST /feedback с «реальной»
температурой (как будто термодатчик прислал показание позже).

Режим можно переключать на лету, без перезапуска контейнера:
    echo drift  > shared/traffic_mode     # лето + перегрузка -> дрейф
    echo normal > shared/traffic_mode     # обычный режим
"""
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, os.getenv("SRC_DIR", "/app/src"))
from simulator import generate, true_temperature  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
RPS = float(os.getenv("RPS", "4"))
ERROR_RATE = float(os.getenv("ERROR_RATE", "0.01"))  # доля заведомо битых запросов
MODE_FILE = Path(os.getenv("MODE_FILE", "/shared/traffic_mode"))
DEFAULT_MODE = os.getenv("TRAFFIC_MODE", "normal")

rng = np.random.default_rng()
session = requests.Session()


def current_mode() -> str:
    try:
        raw = MODE_FILE.read_bytes()
    except OSError:
        return DEFAULT_MODE
    # PowerShell `echo` пишет UTF-16 с BOM — понимаем и такой файл
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", "ignore")
    mode = text.strip().lower()
    return mode if mode in ("normal", "drift") else DEFAULT_MODE


def main() -> None:
    print(f"Трафик -> {API_URL}, {RPS} запр/с; режим берётся из {MODE_FILE}", flush=True)
    sent = ok = 0
    mode, batch = None, []
    while True:
        new_mode = current_mode()
        if new_mode != mode or not batch:
            if new_mode != mode:
                print(f"Режим: {new_mode}", flush=True)
            mode = new_mode
            batch = generate(200, regime=mode, with_target=False).to_dict("records")

        row = batch.pop()
        payload = dict(row, request_id=uuid.uuid4().hex)
        if rng.random() < ERROR_RATE:
            payload["duty_cycle"] = 7.5  # невалидное значение -> 422

        try:
            r = session.post(f"{API_URL}/predict", json=payload, timeout=5)
            sent += 1
            if r.status_code == 200:
                ok += 1
                actual = true_temperature(row, rng)
                session.post(f"{API_URL}/feedback",
                             json={"request_id": payload["request_id"], "actual": round(actual, 2)},
                             timeout=5)
            elif r.status_code == 503:
                time.sleep(5)  # модель ещё не обучена — ждём
        except requests.RequestException as e:
            print(f"API недоступен: {type(e).__name__}, ждём 5 с", flush=True)
            time.sleep(5)

        if sent and sent % 500 == 0:
            print(f"[{mode}] отправлено {sent}, успешно {ok}", flush=True)
        time.sleep(1.0 / RPS)


if __name__ == "__main__":
    main()
