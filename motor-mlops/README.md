# Motor MLOps — учебный проект «всё в одном»

Модель предсказывает **температуру обмотки асинхронного двигателя** по телеметрии (скорость, момент, ток, температура среды, ПВ, тип охлаждения). Вокруг неё собран полный MLOps-контур из семи инструментов:

| # | Инструмент | Что делает в проекте | Где смотреть |
|---|---|---|---|
| 1 | **Grafana** | Дашборд: нагрузка, ошибки, задержки, онлайн-MAE, дрейф | `grafana/`, http://localhost:3000 |
| 2 | **MLflow** | Эксперименты, реестр моделей, алиас `@champion` | `services/mlflow/`, http://localhost:5000 |
| 2 | **DVC** | Версии данных и пайплайн `prepare → train → evaluate` | `dvc.yaml`, `params.yaml` |
| 3 | **n8n** | Алерт о дрейфе в Telegram (webhook от Airflow) | `n8n/`, http://localhost:5678 |
| 4 | **Airflow** | Каждые 10 мин: проверка → решение → переобучение | `airflow/dags/`, http://localhost:8080 |
| 5 | **Prometheus** | Метрики сервиса + метрики Evidently через Pushgateway | `prometheus/`, http://localhost:9090 |
| 6 | **Evidently** | Отчёты о дрейфе данных и качестве модели | `src/monitor.py`, `shared/reports/` |
| 7 | **LangChain** | Агент-ассистент: отвечает на вопросы о состоянии модели | `agent/assistant.py` |

```
 ваш компьютер                         docker compose
 ─────────────                         ─────────────────────────────────────────────────────
 DVC: dvc repro ──── train/evaluate ──►  MLflow (эксперименты, Registry, @champion)
                                            │ загрузка модели           ▲ новая версия
                                            ▼                           │
 traffic ──/predict, /feedback──►  model-api (FastAPI) ──/metrics──► Prometheus ──► Grafana
                                     │ логи прогнозов                    ▲
                                     ▼                                   │ Pushgateway
                                  ./shared/logs ──►  Airflow DAG: Evidently ─┘
                                                      │ дрейф / MAE выросла?
                                                      ├──► n8n webhook ──► Telegram
                                                      └──► retrain ──► MLflow ──► /reload
 LangChain-агент ──── читает Prometheus, MLflow, отчёты Evidently, вызывает /predict
```

---

## 0. Что понадобится

- **Docker Desktop** (или Docker Engine + Compose v2). Выделите Docker'у **не меньше 6 ГБ RAM**.
- **Python 3.10–3.12** и **git** — для DVC-пайплайна и агента.
- (по желанию) **Ollama** — локальная LLM для агента: https://ollama.com
- (по желанию) Telegram-бот — для алертов из n8n.

## 1. Запуск инфраструктуры

```bash
cd motor-mlops

# Linux: Airflow должен писать в ./shared от вашего пользователя
echo "AIRFLOW_UID=$(id -u)" > .env
# macOS / Windows:  cp .env.example .env   (или просто пропустите)

docker compose up -d --build     # первая сборка 5–10 минут
docker compose ps                # все сервисы должны быть Up
```

| Сервис | Адрес | Вход |
|---|---|---|
| MLflow | http://localhost:5000 | — |
| Сервис модели (Swagger) | http://localhost:8000/docs | — |
| Prometheus | http://localhost:9090 | — |
| Pushgateway | http://localhost:9091 | — |
| Grafana | http://localhost:3000 | admin / admin |
| Airflow | http://localhost:8080 | без пароля (локальный режим) |
| n8n | http://localhost:5678 | создайте аккаунт при первом входе |

Сервис модели пока отвечает `503` — модели ещё нет. Это нормально: он каждые 15 секунд проверяет MLflow и подхватит модель сам.

## 2. Данные и обучение: DVC + MLflow

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

git init && dvc init                 # DVC работает поверх git
python src/generate_data.py          # «выгрузка с производства»: 5000 строк
dvc add data/raw/telemetry.csv       # данные под контролем DVC
git add . && git commit -m "Данные v1"

# хранилище данных DVC (для учёбы — просто папка рядом; в жизни — S3/MinIO)
dvc remote add -d local ../motor-dvc-storage
dvc push

dvc repro                            # prepare -> train -> evaluate
```

Что произошло:
- `prepare` почистил данные, разбил на train/test и сохранил эталон для мониторинга `data/reference.csv`;
- `train` обучил RandomForest и залогировал в MLflow параметры, теги (git-коммит, md5 данных), датасет и модель;
- `evaluate` посчитал метрики на тесте, зарегистрировал модель `motor-temp-model` и повесил алиас `@champion`.

Через ~15 секунд `model-api` загрузит модель, генератор трафика начнёт слать запросы, а в Grafana появятся графики.

```bash
git add . && git commit -m "Модель v1" && dvc push    # dvc.lock в git, данные и модель — в хранилище DVC
curl localhost:8000/health
```

### Эксперименты DVC

```bash
dvc exp run -S train.max_depth=6         # эксперимент с другим параметром
dvc exp show                             # таблица экспериментов
dvc metrics diff                         # сравнить метрики с последним коммитом
dvc plots show                           # scatter «факт vs прогноз» (HTML)
```

Новая версия модели регистрируется всегда, а `@champion` переходит к ней **только если она лучше** текущего чемпиона на том же тестовом наборе.

Новая версия данных:

```bash
python src/generate_data.py --rows 3000 --seed 7 --append
dvc add data/raw/telemetry.csv && dvc repro
git add . && git commit -m "Данные v2" && dvc push
git log --oneline   # любую версию данных можно вернуть: git checkout <коммит> && dvc checkout
```

## 3. Сценарий «дрейф данных» — главная демонстрация

Генератор трафика умеет переключаться в режим «лето + перегрузка»: жарче, выше момент, часть вентиляторов отказала. Модель с таким режимом не знакома.

```bash
echo drift > shared/traffic_mode       # включить дрейф (обратно: echo normal > ...)
```

Что вы увидите:

1. **Grafana** (дашборд «Motor MLOps»): «Прогноз vs факт» разъезжаются, онлайн-MAE растёт с ~2 °C до 10–20 °C.
2. **Prometheus → Alerts**: через несколько минут загорится `OnlineErrorDegraded`.
3. **Airflow** (DAG `motor_monitoring`, раз в 10 минут):
   - задача `check_model` (Evidently) находит дрейф по `ambient_c`, `torque_nm`, `current_a`, …;
   - `decide` выбирает ветку `notify_n8n` + `retrain`;
   - `retrain` обучает кандидата на свежих данных, сравнивает с чемпионом и продвигает его;
   - `reload_api` просит сервис загрузить новую модель.
4. **Grafana**: фиолетовая отметка «Смена модели», MAE возвращается к норме.
5. **MLflow**: новая версия модели с тегом `trigger=airflow`; в эксперименте `motor-monitoring` — проверки и HTML-отчёты Evidently.
6. **Telegram** (если настроили n8n): сообщение о дрейфе.

HTML-отчёты Evidently лежат в `shared/reports/` — откройте их в браузере.

Не хотите ждать 10 минут? В Airflow откройте DAG → **Trigger** (▶). Или запустите с параметром `force_retrain = true` — переобучение без проверки условий. То же через REST API:

```bash
curl -X POST localhost:8080/api/v2/dags/motor_monitoring/dagRuns \
  -H "Content-Type: application/json" -d '{"logical_date": null, "conf": {"force_retrain": true}}'
```

Пороги мониторинга — в `params.yaml`, раздел `monitoring`. Airflow читает файл при каждом запуске, правки применяются сразу. Для более быстрой демонстрации уменьшите `window_minutes` до 10.

## 4. n8n: алерты в Telegram

1. Откройте http://localhost:5678, создайте аккаунт.
2. Импортируйте workflow: **Create Workflow → ⋯ → Import from File** → `n8n/drift-alert-workflow.json`. Или через CLI:
   ```bash
   docker compose exec n8n n8n import:workflow --input=/workflows/drift-alert-workflow.json
   ```
3. Создайте бота в Telegram у **@BotFather** и скопируйте токен.
4. В ноде **Telegram**:
   - Credential → Create new → вставьте токен;
   - в поле **Chat ID** замените `ВАШ_CHAT_ID` на свой ID. Как узнать ID: напишите боту любое сообщение и откройте `https://api.telegram.org/bot<ТОКЕН>/getUpdates` — там будет `chat.id`.
5. Нажмите **Publish**. В n8n 2.x продакшен-вебхук работает только у опубликованного workflow.
6. Проверка:
   ```bash
   curl -X POST localhost:5678/webhook/drift-alert -H "Content-Type: application/json" \
     -d '{"checked_at":"test","rows":1000,"drift_share":0.67,"drifted_columns":["ambient_c"],"production_mae":14.2,"champion_test_mae":2.0,"champion_version":1,"retrain_started":true}'
   ```

Без Telegram всё тоже работает: Airflow шлёт вебхук, а пришедшие данные видно в n8n → **Executions**. Ноду Telegram можно заменить на Email, Slack или Discord.

## 5. LangChain-агент

```bash
ollama pull qwen3:8b                  # один раз, ~5 ГБ
python agent/assistant.py             # интерактивный чат
python agent/assistant.py "Почему выросла ошибка модели и что делать?"
```

Агент сам выбирает инструменты: метрики Prometheus, отчёт Evidently, реестр MLflow, прогноз через API. В консоли видно каждый вызов (🔧) и его результат (↳).

Примеры вопросов:
- «Как сейчас работает модель?»
- «Какие признаки дрейфуют и насколько?»
- «Какая версия модели в проде и чем она лучше предыдущей?»
- «Какая будет температура при 1500 об/мин, моменте 40 Н·м, 38 °C, ПВ 0.9, без вентилятора?»

Другая LLM задаётся переменной `LLM_MODEL`:

```bash
LLM_MODEL=ollama:llama3.1:8b python agent/assistant.py
# любой OpenAI-совместимый API (OpenAI, OpenRouter, vLLM, LM Studio, ...):
OPENAI_API_KEY=... OPENAI_BASE_URL=https://.../v1 LLM_MODEL=openai:<модель> python agent/assistant.py
```

Маленькие модели хуже справляются с вызовом инструментов. Если агент «тупит», возьмите модель покрупнее.

## Структура проекта

```
motor-mlops/
├── docker-compose.yml        # вся инфраструктура
├── dvc.yaml, params.yaml     # DVC-пайплайн и все параметры
├── requirements-dev.txt      # для вашего компьютера (DVC, ML, LangChain)
├── requirements-ml.txt       # ML-стек (ставится и в образ Airflow)
├── src/
│   ├── common.py             # признаки, пути, константы MLflow
│   ├── simulator.py          # тепловая модель двигателя (генератор данных)
│   ├── generate_data.py      # «выгрузка» сырых данных
│   ├── prepare.py            # DVC: очистка и train/test
│   ├── train.py              # DVC: обучение + логирование в MLflow
│   ├── evaluate.py           # DVC: метрики + регистрация, @champion
│   ├── monitor.py            # Evidently: дрейф и качество -> отчёты, Pushgateway, MLflow
│   └── retrain.py            # переобучение на данных с прода
├── services/
│   ├── model_api/            # FastAPI: /predict /feedback /reload /metrics
│   ├── traffic/              # генератор нагрузки (normal / drift)
│   └── mlflow/               # образ MLflow-сервера
├── airflow/
│   ├── Dockerfile            # Airflow + отдельное окружение /opt/mlenv для ML-кода
│   └── dags/motor_monitoring.py
├── prometheus/               # prometheus.yml, alerts.yml
├── grafana/                  # provisioning (источник + дашборд как код)
├── n8n/                      # workflow для импорта
├── agent/assistant.py        # LangChain-агент
└── shared/                   # общая папка: логи прогнозов, отчёты Evidently
```

## Если что-то не работает

| Симптом | Причина и решение |
|---|---|
| `dvc repro` падает на `train` с ошибкой подключения | MLflow не запущен: `docker compose ps`, `docker compose logs mlflow` |
| Порт 5000 занят (macOS) | Его занимает AirPlay Receiver. Отключите его в настройках или замените в compose `"5050:5000"` и задайте `MLFLOW_TRACKING_URI=http://localhost:5050` |
| `/predict` отвечает 503 | Модель ещё не обучена — выполните `dvc repro` |
| Airflow: `Permission denied` в `/shared` (Linux) | Не задан `AIRFLOW_UID` в `.env` (шаг 1). Затем `docker compose up -d airflow` |
| MLflow отвечает 403 `Invalid Host header` | MLflow проверяет заголовок Host. Добавьте имя хоста в `--allowed-hosts` (`services/mlflow/Dockerfile`) |
| Сервис не грузит модель: ошибка десериализации | Версии `scikit-learn` / `mlflow` на компьютере и в `services/model_api/requirements.txt` должны совпадать |
| В Grafana «No data» у панелей дрейфа | Airflow ещё ни разу не отработал. Запустите DAG вручную |
| Всё сначала | `docker compose down -v` (удалит и данные MLflow/Grafana/n8n) |

## Идеи для развития

- **Grafana Alerting**: алерт на онлайн-MAE с contact point типа webhook → n8n.
- **Alertmanager**: маршрутизация алертов из `prometheus/alerts.yml`.
- **MinIO**: S3-хранилище для артефактов MLflow и DVC remote.
- **Агент с действием**: инструмент `trigger_retrain` (REST API Airflow) с подтверждением человеком через `HumanInTheLoopMiddleware`.
- **Тесты Evidently**: `include_tests=True` и падение задачи Airflow при провале проверки качества данных.
- **Postgres** вместо SQLite для MLflow и Airflow, CeleryExecutor вместо standalone.
