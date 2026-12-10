"""Генератор нагрузки: имитирует двигатели на производстве.

Каждый «замер» публикуется в топик Kafka `motor.telemetry` (JSON). Дальше его
вычитывает n8n (workflow «Поток телеметрии»), вызывает модель и пишет журнал.
В сообщение кладётся и `actual_c` — показание термодатчика: n8n отправит его в
/feedback, чтобы сервис посчитал онлайн-ошибку модели.

Режим можно переключать на лету, без перезапуска контейнера:
    echo drift  > shared/traffic_mode     # лето + перегрузка -> дрейф
    echo normal > shared/traffic_mode     # обычный режим

Для отладки без Kafka: TRANSPORT=http — шлёт запросы прямо в model-api.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getenv("SRC_DIR", "/app/src"))
from simulator import generate, true_temperature  # noqa: E402

TRANSPORT = os.getenv("TRANSPORT", "kafka").lower()          # kafka | http
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "motor.telemetry")
API_URL = os.getenv("API_URL", "http://localhost:8000")      # нужен только для TRANSPORT=http
RPS = float(os.getenv("RPS", "4"))
ERROR_RATE = float(os.getenv("ERROR_RATE", "0.01"))  # доля заведомо битых сообщений
MODE_FILE = Path(os.getenv("MODE_FILE", "/shared/traffic_mode"))
DEFAULT_MODE = os.getenv("TRAFFIC_MODE", "normal")

rng = np.random.default_rng()


def current_mode() -> str:
    try:
        raw = MODE_FILE.read_bytes()
    except OSError:
        return DEFAULT_MODE
    # PowerShell `echo` пишет UTF-16 с BOM — понимаем и такой файл
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", "ignore")
    mode = text.strip().lower()
    return mode if mode in ("normal", "drift") else DEFAULT_MODE


class KafkaSender:
    def __init__(self) -> None:
        from confluent_kafka import Producer

        self.errors = 0
        self.producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP,
                                  "client.id": "motor-traffic",
                                  "linger.ms": 20})

    def _on_delivery(self, err, msg) -> None:
        if err is not None:
            self.errors += 1
            print(f"Kafka: не доставлено ({err})", flush=True)

    def send(self, message: dict) -> None:
        self.producer.produce(KAFKA_TOPIC, key=message["request_id"],
                              value=json.dumps(message).encode("utf-8"),
                              callback=self._on_delivery)
        self.producer.poll(0)   # обрабатываем колбэки доставки


class HttpSender:
    """Запасной вариант без Kafka: прямые вызовы /predict и /feedback."""

    def __init__(self) -> None:
        import requests

        self.session = requests.Session()

    def send(self, message: dict) -> None:
        actual = message.pop("actual_c", None)
        r = self.session.post(f"{API_URL}/predict", json=message, timeout=5)
        if r.status_code == 200 and actual is not None:
            self.session.post(f"{API_URL}/feedback",
                              json={"request_id": message["request_id"], "actual": actual},
                              timeout=5)
        elif r.status_code == 503:
            time.sleep(5)  # модель ещё не обучена — ждём


def make_sender():
    # Kafka может подняться чуть позже контейнера — пробуем несколько раз
    for attempt in range(1, 31):
        try:
            return KafkaSender() if TRANSPORT == "kafka" else HttpSender()
        except Exception as e:  # noqa: BLE001
            print(f"Не удалось создать отправителя ({e}), попытка {attempt}/30", flush=True)
            time.sleep(2)
    raise SystemExit("Отправитель не создан")


def main() -> None:
    target = KAFKA_BOOTSTRAP + "/" + KAFKA_TOPIC if TRANSPORT == "kafka" else API_URL
    print(f"Трафик [{TRANSPORT}] -> {target}, {RPS} сообщ/с; режим берётся из {MODE_FILE}", flush=True)
    sender = make_sender()
    sent = 0
    mode, batch = None, []
    while True:
        new_mode = current_mode()
        if new_mode != mode or not batch:
            if new_mode != mode:
                print(f"Режим: {new_mode}", flush=True)
            mode = new_mode
            batch = generate(200, regime=mode, with_target=False).to_dict("records")

        row = batch.pop()
        message = dict(row, request_id=uuid.uuid4().hex, ts=round(time.time(), 3),
                       actual_c=round(true_temperature(row, rng), 2))
        if rng.random() < ERROR_RATE:
            message["duty_cycle"] = 7.5  # невалидное значение -> модель вернёт 422, n8n запишет ошибку в журнал

        try:
            sender.send(message)
            sent += 1
        except Exception as e:  # noqa: BLE001
            print(f"Отправка не удалась: {type(e).__name__}: {e}; ждём 5 с", flush=True)
            time.sleep(5)

        if sent and sent % 500 == 0:
            print(f"[{mode}] отправлено {sent}", flush=True)
        time.sleep(1.0 / RPS)


if __name__ == "__main__":
    main()
