# ML-сервис ИрискИ

Python-сервис по gRPC восстанавливает дюрацию и выпуклость облигаций, даёт экспериментальную оценку для стресс-сценария и объясняет сохранённый расчёт. Go-бэкенд работает с БД и сессиями, рассчитывает DV01 и изменение стоимости портфеля. Для объяснения он передаёт в Python снимок расчёта вместе с его идентификатором.

[Запуск](#start) · [Модели и версии](#models) · [Проверка готовности](#ready) · [Подключение Go](#go) · [Дюрация и выпуклость](#metrics) · [Стресс-сценарий](#stress) · [Объяснения](#explain) · [Диагностика](#errors)

**Проверка без ключа LLM и без БД.** Распакуйте модели, запустите один экземпляр сервиса и выполните `GetReadiness`. Затем повторите [успешную оценку и отказ](#metric-examples), [стресс +100 б.п.](#stress-example) и [проверку объяснений](#llm-test). Для проверки через HTTP есть отдельный [пример с Go и сохранённым DV01](#dv01-check).

Подготовка данных, обучение и отчёты находятся рядом с ноутбуками [восстановления метрик](notebooks/price_imputation/README.md) и [стресс-сценариев](notebooks/rate_sensitivity/README.md).

<a id="start"></a>
## Запуск с готовыми моделями

Команды рассчитаны на Bash в корне репозитория. Для локального запуска нужен Python 3.12. Для Docker достаточно распаковать модели и собрать образ. Обучение и исходные CSV для запуска не требуются.

### Распаковка

В репозитории лежат [архив моделей](dist/iriski-models-v1.tar.gz) и [контрольная сумма](dist/iriski-models-v1.tar.gz.sha256). Архив уже содержит верхний уровень `models/`. Если в нём есть свои файлы, сначала сохраните их отдельно. Распаковка заменяет одноимённые файлы.

```bash
(cd dist && sha256sum -c iriski-models-v1.tar.gz.sha256) && tar -xzf dist/iriski-models-v1.tar.gz
```

Ожидается `iriski-models-v1.tar.gz: OK`. После распаковки рядом с `README.md` должны появиться `models/imputation/` и `models/scenario/`.

### Локально

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_service/requirements.txt
set -a
source .env.example
set +a
MODEL_DIR="$PWD/models" ML_GRPC_LISTEN=127.0.0.1:50051 python -m ml_service.server
```

Оставьте процесс запущенным. Во втором терминале из корня репозитория выполните [проверку готовности](#ready).

### В Docker

```bash
docker build -t iriski-ml:local .
docker run --rm --name iriski-ml \
  -p 127.0.0.1:50051:50051 \
  --mount type=bind,src="$PWD/models",dst=/models,readonly \
  -e MODEL_DIR=/models -e ML_GRPC_LISTEN=0.0.0.0:50051 \
  iriski-ml:local
```

[Образ](Dockerfile) содержит код и зависимости. Каталог моделей монтируется отдельно, целиком, с правами на чтение для UID `10001`. При запуске обоих вариантов одновременно выберите разные порты на хосте.

### Переменные окружения

Пример для локального запуска без ключей совпадает с [`.env.example`](.env.example).

```dotenv
ML_GRPC_LISTEN=127.0.0.1:50051
MODEL_DIR=./models
LLM_PROVIDER=yandex_configuration
YANDEX_FOLDER_ID=
YANDEX_API_KEY=
YANDEX_PROMPT_ID=
YANDEX_PROMPT_VERSION=
LLM_TIMEOUT_SECONDS=20
LLM_RETRIES=1
```

Сервис читает окружение процесса. Файл `.env` автоматически не загружается. Для [реального вызова LLM](#llm-config) создайте локальный `.env`, заполните его и перезапустите сервис. Храните секреты только на стороне Python.

```bash
cp -n .env.example .env
# После заполнения .env
set -a
source .env
set +a
python -m ml_service.server
```

В Docker добавьте `--env-file .env` перед параметрами `-e` в команде выше. Внутри контейнера оставьте `MODEL_DIR=/models` и `ML_GRPC_LISTEN=0.0.0.0:50051`. Без ключа LLM можно проверить готовность, возврат наблюдаемого значения, восстановление обеих метрик и стресс-модель.

### Тесты и линтер

```bash
source .venv/bin/activate
python -m pip install -r ml_service/requirements-dev.txt
python -m unittest discover -s ml_service -t . -p 'test_*.py'
ruff check .
```

[CI](.github/workflows/ci.yml) запускает тесты на Python 3.12. Зависимости для сервиса находятся в [`ml_service/requirements.txt`](ml_service/requirements.txt). Корневой [`requirements.txt`](requirements.txt) нужен для исследований. Тесты используют локальные gRPC-порты и имитируют ответы провайдера. Качество моделей оценивается отдельно в отчётах.

<a id="models"></a>
## Модели и версии

Источник каждого файла в таблице — каталог `models/` в [поставке `iriski-models-v1`](dist/iriski-models-v1.tar.gz). Для локального запуска замените `/models` на значение `MODEL_DIR`. Назначение файлов и порядок загрузки определены в [загрузчике моделей](ml_service/models.py).

| Путь внутри контейнера | Версия комплекта | Назначение |
| --- | --- | --- |
| `/models/imputation/duration_mod.cbm` | `imputation-v1` | Точечная оценка модифицированной дюрации |
| `/models/imputation/convexity.cbm` | `imputation-v1` | Точечная оценка выпуклости |
| `/models/imputation/duration_mod_quantiles.cbm` | `imputation-v1` | Границы интервала для дюрации |
| `/models/imputation/convexity_quantiles.cbm` | `imputation-v1` | Границы интервала для выпуклости |
| `/models/imputation/metadata.json` | `imputation-v1` | Порядок признаков, преобразование целей, файлы моделей и калибровка интервалов |
| `/models/imputation/deployment.json` | `imputation-v1` | Версия, валюты, пределы срока, ограничения и SHA-256 |
| `/models/scenario/scenario.cbm` | `scenario-v1` | Оценка изменения стоимости условной позиции |
| `/models/scenario/metadata.json` | `scenario-v1` | Порядок признаков, пределы применимости и единицы результата |
| `/models/scenario/training_report.json` | `scenario-v1` | Отчёт о выборках и ошибках по сдвигам |

Четыре модели восстановления и их `metadata.json` сохранены [ноутбуком CatBoost](notebooks/price_imputation/03_catboost.ipynb), `deployment.json` создан [упаковщиком](scripts/prepare_imputation_bundle.py). Сценарные `scenario.cbm` и `training_report.json` созданы [скриптом обучения](scripts/train_scenario_model.py), `metadata.json` — [упаковщиком сценария](scripts/prepare_scenario_bundle.py).

Сервис читает файлы при старте. После замены перезапустите процесс. Версии можно сверить без запуска сервера.

```bash
grep '"model_version"' models/imputation/deployment.json models/scenario/metadata.json
```

Загрузчик проверяет SHA-256 файлов `.cbm`, а для сценария ещё и привязку отчёта к модели, признакам, диапазонам и сетке сдвигов. Чтобы проверить именно работающий процесс, сверьте `model_version` в ответах обеих метрик **без** `observed_value` и сценария с ненулевым сдвигом.

<a id="ready"></a>
## Проверка готовности · `GetReadiness`

Контракт всех четырёх методов — [`proto/ml_service/v1/service.proto`](proto/ml_service/v1/service.proto), сервис `ml_service.v1.MLService`. Сервер работает без TLS и без reflection. Для примеров нужен [grpcurl](https://github.com/fullstorydev/grpcurl) в `PATH`. Если есть Go, установить его можно так.

```bash
go install github.com/fullstorydev/grpcurl/cmd/grpcurl@v1.9.3
export PATH="$(go env GOPATH)/bin:$PATH"
```

Выполните в Bash из корня `ml-service`. Функция `ml_rpc` читает JSON со стандартного ввода и используется во всех примерах ниже. В запросах указаны имена полей из proto, в ответах grpcurl выводит их в camelCase. Флаг `-emit-defaults` показывает в том числе `false` и нули.

```bash
export ML_GRPC_ADDRESS=127.0.0.1:50051
ml_rpc() {
  grpcurl -plaintext -emit-defaults -max-time "$2" \
    -import-path proto -proto ml_service/v1/service.proto \
    -d @ "$ML_GRPC_ADDRESS" "ml_service.v1.MLService/$1"
}
ml_rpc GetReadiness 5 <<< '{}'
```

У запроса нет полей. С полным архивом без ключа LLM ответ выглядит так.

```json
{
  "metricReady": true,
  "scenarioReady": true,
  "explanationReady": false,
  "reasons": ["LLM provider not configured"]
}
```

- `metric_ready` означает, что загружены **обе** точечные модели. Если нет одного из двух основных файлов, недоступны обе оценки. Отсутствие квантильного файла допускается, тогда соответствующий ответ придёт без `low` и `high`. Повреждённый файл с неверной суммой блокирует загрузку комплекта.
- `scenario_ready` показывает готовность отдельного сценарного комплекта. `explanation_ready` подтверждает создание клиента LLM. Доступность API и действительность ключа проверяются только при вызове.
- `reasons` перечисляет причины неготовности. Успешный ответ с `false` подтверждает, что gRPC доступен. Стандартный `grpc.health.v1.Health/Check` может вернуть `SERVING` даже при пустом `MODEL_DIR`. Если сам `GetReadiness` не отвечает, начните с [проверки соединения](#errors).

<a id="go"></a>
## Подключение Go

В [бэкенде на коммите `c69f359`](https://github.com/iriski-app/backend/tree/c69f359318c5332d36bdc3eb1fa059664f88c508) уже есть [клиент](https://github.com/iriski-app/backend/blob/c69f359318c5332d36bdc3eb1fa059664f88c508/internal/clients/ml/client.go) и сгенерированный пакет `internal/clients/ml/v1`. Его `proto/service.proto` совпадает с [контрактом Python](proto/ml_service/v1/service.proto). Для готовой версии генерация не требуется.

Задайте адрес **в окружении процесса Go**. При пустом `ML_GRPC_ADDRESS` бэкенд не создаёт ML-клиент. Команда запуска API предполагает настроенную БД бэкенда.

```bash
# В корне репозитория backend
export ML_GRPC_ADDRESS=127.0.0.1:50051
go run ./cmd/api
```

Если оба сервиса в одной сети Docker, используйте имя сервиса и внутренний порт, например `ML_GRPC_ADDRESS=iriski-ml:50051`. В этом случае `127.0.0.1` внутри Go-контейнера указывает на сам Go-контейнер. `ML_GRPC_LISTEN=0.0.0.0:50051` задаёт интерфейсы Python. Размещайте соединение в доверенной сети.

### Вызов из Go без БД

Чтобы проверить адрес тем же клиентом, сохраните пример в `cmd/mlcheck/main.go` внутри модуля `backend` и выполните `ML_GRPC_ADDRESS=127.0.0.1:50051 go run ./cmd/mlcheck` из его корня. Для указанной версии нужен Go 1.26.1 или новее. Создание клиента откладывает установку соединения до первого вызова.

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"
    "time"

    "github.com/iriski-app/backend/internal/clients/ml"
)

func main() {
    client, err := ml.NewClient(os.Getenv("ML_GRPC_ADDRESS"), 5*time.Second)
    if err != nil {
        log.Fatal(err)
    }
    defer client.Close()
    ready, err := client.GetReadiness(context.Background())
    if err != nil {
        log.Fatal(err)
    }
    fmt.Printf("metrics=%t scenario=%t llm=%t reasons=%v\n",
        ready.MetricReady, ready.ScenarioReady, ready.ExplanationReady, ready.Reasons)
}
```

Ожидается `metrics=true scenario=true llm=false reasons=[LLM provider not configured]`. Клиент API ограничивает обычные вызовы 5 секундами, объяснение — 25 секундами. Более короткий срок родительского контекста сохраняется.

### Общие правила запросов

Кроме `GetReadiness`, каждый RPC требует `request_id`, идентификатор объекта (`instrument_id` или `calculation_id`) и дату в формате `YYYY-MM-DD`. Для этих ID используйте от 1 до 80 символов `A–Z`, `a–z`, `0–9`, `_` или `-`. Ответ повторяет идентификаторы. На каждое сообщение действует лимит 1 МиБ. Передавайте конечные числа. Доходность `15` означает 15%. Один базисный пункт (б.п., bp) равен 0,01 процентного пункта или 0,0001 в долях.

У полей `optional` в Go проверяйте сам указатель. Например, `req.ObservedValue == nil` означает пропуск, `new(0.0)` — известный ноль. Один вызов `GetObservedValue()` вернёт ноль в обоих случаях. Сходное различие есть у `is_structured`, `ytm`, `low`, `high` и `yield_shift_bp`. Обычные скаляры proto3 без `optional` при пропуске получают значение по умолчанию.

<a id="metrics"></a>
## Восстановление метрик · `EstimateMissingMetric`

Один запрос соответствует одной метрике и одной бумаге. Go читает `market_data` и вызывает сервис только для отсутствующих значений. Если пропущены обе метрики, нужны два вызова. По одному ISIN Python не ищет данные о выпуске.

| Поле запроса | Что передать |
| --- | --- |
| `request_id`, `instrument_id`, `as_of_date` | Обязательны. Дата торгов, к которой относятся признаки |
| `metric` | Обязателен один из двух видов ниже. `UNSPECIFIED` отклоняется |
| `observed_value` | Необязательное известное значение ≥ 0 в единицах выбранной метрики. Даже `0` возвращается без изменения с `METRIC_SOURCE_OBSERVED`, пустой версией, `review_required=false` и без интервала. Модели и признаки в этом случае не нужны |
| `features` | Обязателен для оценки пропуска. Передайте [признаки на дату торгов](#features) и опустите `observed_value` |

### Модифицированная дюрация

`METRIC_KIND_DURATION_MOD` возвращает `value` в **годах**. Это чувствительность цены к небольшому изменению доходности. Для фиксированных и бескупонных выпусков `duration_mod.cbm` восстанавливает показатель, который при наличии данных вычисляется из биржевой дюрации в днях как `DURATION / 365 / (1 + YIELDCLOSE / 100)`. Ни исходная дюрация, ни выпуклость для вызова не нужны. Можно опустить доходность и остальные необязательные признаки.

### Выпуклость

`METRIC_KIND_CONVEXITY` возвращает `value` в **годах²**. Это поправка на нелинейную реакцию цены. Для тех же фиксированных и бескупонных выпусков `convexity.cbm` восстанавливает показатель, рассчитанный в исследовании по дисконтированным купонам, амортизации и погашению. Независимой биржевой метки выпуклости в эксперименте нет. Сервису достаточно тех же признаков, можно опустить доходность. Передавать график выплат или оценку дюрации не нужно.

<a id="features"></a>
### Признаки `BondFeatures` и границы применимости

[Go](https://github.com/iriski-app/backend/blob/c69f359318c5332d36bdc3eb1fa059664f88c508/internal/service/ml_estimate.go) берёт строку `bond_features` по инструменту, источнику и дате торгов. В таблице указаны происхождение данных и требования для **обеих** моделей `imputation-v1`. В CatBoost поступают 12 признаков. Флаги календаря и структуры нужны для допуска бумаги.

| Поля | Обязательность | Смысл, единицы и источник |
| --- | --- | --- |
| `settlement_calendar_exact` | `true` | Подтверждена дата расчётов по календарю НКЦ. При пропуске флаг равен `false` |
| `is_structured` | Явно `false` | Структурность по типу выпуска MOEX. Пропуск означает, что тип не подтверждён |
| `coupon_type_asof` | `fixed` или `zero` | Фиксированный купон или дисконтная бумага по `BONDTYPE` и `COUPON_DETAILS` на дату наблюдения |
| `years_to_maturity` | > 0 | Дни от даты расчётов до `MATDATE`, делённые на 365 |
| `years_to_yield_date` | От 1 до 8 347 дней включительно, в RPC передаются годы | Дни от даты расчётов до исторической `BUYBACKDATE` или, если выкупа нет, до `MATDATE`, делённые на 365 |
| `currency_asof`, `face_value` | Оба, номинал > 0 | `FACEUNIT` (`SUR` → `RUB`) и `FACEVALUE` за одну бумагу в валюте номинала. Допускаются `CHF`, `CNY`, `EUR`, `RUB`, `USD` |
| `coupon_period_days_asof`, `coupon_freq_asof` | Можно опустить каждое | Дни последнего завершившегося к дате расчётов купонного периода из графика MOEX и округлённое `365 / дни` в выплатах за год |
| `coupon_percent`, `coupon_value` | Можно опустить каждое | `COUPONPERCENT` в процентах годовых и `COUPONVALUE` в валюте номинала за один купон на бумагу |
| `ytm` | Можно опустить | `YIELDCLOSE` в процентах годовых |
| `has_buyback`, `is_government` | Можно опустить каждое | Наличие исторической даты выкупа и признак гособлигации по префиксу `SU` у `SECID` |

Пропущенные необязательные признаки преобразуются в `NaN` внутри сервиса. Не присылайте `NaN` в самом запросе. Явные `0` и `false` — известные значения. Например, при `ytm=0` выбирается калибровка с известной доходностью, при пропуске — `without_yield`.

Флоатеры и структурные бумаги для обеих моделей исключены. Для флоатеров в методике Go используется отдельное приближение `D = 1 / частота выплат`, `C = 0`. В исследование также не вошли ОФЗ-ИН (`SU52…`) и выпуски с неизвестными будущими ставками купона. RPC не проверяет эти исключения по коду бумаги. Проверьте условия выпуска до вызова.

**Ограничение для бескупонных выпусков.** RPC допускает `zero`, но в обучающей части v1 таких строк не было. [В каждом тесте был лишь один такой выпуск](notebooks/price_imputation/README.md#coupon-coverage). Кроме того, [сборщик Go](https://github.com/iriski-app/backend/blob/c69f359318c5332d36bdc3eb1fa059664f88c508/internal/collector/features.go) в указанной версии сам не присваивает `zero` в `bond_features`. Если тип не сохранён, Go остановится до RPC.

<a id="metric-examples"></a>
### Проверка на двух выпусках

Используйте функцию [`ml_rpc`](#ready) в том же терминале. Идентификаторы и признаки демонстрационные. Числовые ответы получены на файлах из `iriski-models-v1` и округлены до шести знаков после запятой.

**1. Оценка для трёхлетнего выпуска.** В запросе нет `observed_value`. Календарь подтверждён, валюта и срок входят в область модели.

```bash
ml_rpc EstimateMissingMetric 5 <<'JSON'
{
  "request_id": "metric-1", "instrument_id": "bond-1", "as_of_date": "2026-10-23",
  "metric": "METRIC_KIND_DURATION_MOD",
  "features": {
    "years_to_maturity": 3, "years_to_yield_date": 3,
    "coupon_type_asof": "fixed", "coupon_freq_asof": 2, "coupon_period_days_asof": 182,
    "coupon_percent": 12, "coupon_value": 59.84,
    "currency_asof": "RUB", "face_value": 1000, "ytm": 15,
    "has_buyback": false, "is_government": false,
    "settlement_calendar_exact": true, "is_structured": false
  }
}
JSON
```

```json
{
  "requestId": "metric-1", "instrumentId": "bond-1", "asOfDate": "2026-10-23",
  "metric": "METRIC_KIND_DURATION_MOD",
  "value": 2.227117, "low": 2.128351, "high": 2.338488,
  "source": "METRIC_SOURCE_CATBOOST", "modelVersion": "imputation-v1",
  "reviewRequired": true,
  "limitations": [
    "Only fixed or zero-coupon, non-structured bonds with exact settlement calendar are supported.",
    "Estimates require review; historical interval coverage was below its nominal target."
  ]
}
```

Повторите с `request_id="metric-2"` и `metric="METRIC_KIND_CONVEXITY"`. Для этой же бумаги Go получит `value=7.299638`, `low=7.240872`, `high=8.092281` в годах², ту же версию, источник и признак проверки. Если убрать только `ytm`, точечные оценки станут 2,196771 года и 7,249666 года².

При `OK` Go проверяет совпадение идентификаторов, даты и метрики, источник `METRIC_SOURCE_CATBOOST`, наличие версии, значение и границы. Он использует `value` в формуле и сохраняет сведения об оценке в `duration_estimate` или `convexity_estimate`. Границы `low` и `high` даны в единицах метрики и могут отсутствовать. `review_required=true` означает, что оценку нужно проверить.

**2. Отказ для выпуска со сроком 25 лет.** Обе даты согласованы, но `years_to_yield_date=25` превышает максимум `imputation-v1`, примерно 22,87 года. Купонные суммы и доходность здесь можно опустить.

```bash
ml_rpc EstimateMissingMetric 5 <<'JSON'
{
  "request_id": "metric-3", "instrument_id": "bond-2", "as_of_date": "2026-10-23",
  "metric": "METRIC_KIND_DURATION_MOD",
  "features": {
    "years_to_maturity": 25, "years_to_yield_date": 25,
    "coupon_type_asof": "fixed", "currency_asof": "RUB", "face_value": 1000,
    "has_buyback": false, "settlement_calendar_exact": true, "is_structured": false
  }
}
JSON
```

```text
Code: FailedPrecondition
Message: maturity is outside the training range
```

Go получает ошибку `codes.FailedPrecondition` без значения, границ и версии. Версию комплекта можно установить по `deployment.json` и контрольному успешному вызову. Go повторно вызывает `GetReadiness`. При `metric_ready=true` бэкенд вернёт HTTP 422 `ml_unsupported_input`. При неготовности модели или неудачной проверке готовности — HTTP 503 `ml_unavailable`, при истечении дедлайна расчёта — HTTP 504. Go прекращает расчёт, ноль в формулу не подставляет.

В HTTP-ошибке смотрите `details.isin`, `details.field` и `details.as_of_date`. Чтобы выяснить конкретное ограничение, повторите вызов RPC с признаками этого выпуска на указанную дату. Если grpcurl пишет `google.rpc.ErrorInfo is not recognized`, он не смог декодировать дополнительные сведения. Код и причина отказа остаются в `Code` и `Message`.

### Насколько точны оценки

MOEX ISS, TQOB/TQCB, 03.01.2022–23.10.2026. После фильтров обучение начинается в 2023 году. Для обеих целей даты разделены на обучение, подбор, калибровку и тест в пропорции 65/10/10/15%. Отдельно отложены 20% известных корпоративных эмитентов. На поздних датах `test_time` с доходностью получены следующие ошибки.

| Цель | MAE групповой медианы | MAE CatBoost | RMSE CatBoost | Покрытие при целевых 80% |
| --- | ---: | ---: | ---: | ---: |
| Дюрация, годы | 0,3503 | 0,0910 | 0,1445 | 74,0% |
| Выпуклость, годы² | 1,9279 | 0,4076 | 1,6756 | 75,4% |

**Влияние на DV01 измеряли.** При восстановлении обеих метрик средняя абсолютная ошибка составила 9,10 ₽ на позицию стоимостью 1 млн ₽ при +1 б.п. Это эксперимент на отдельных позициях с известными целями. Точность на реальных пропусках или на портфеле может отличаться. [Результаты без доходности, на новых эмитентах и по каждому источнику ошибки DV01](notebooks/price_imputation/README.md#results).

<a id="stress"></a>
## Стресс-сценарий · `AnalyzeScenario`

Экспериментальная `scenario-v1` оценивает изменение стоимости **условной позиции в десять номиналов** при заданном параллельном сдвиге доходности. Цель синтетическая. Для каждой исторической строки задавали `dy = shift_bp / 10000` и считали `10 × face_value × (−D × dy + 0,5 × Cиссл × dy²)`. Выпуклость `Cиссл` приближённо получена из срока и доходности. Модель не предсказывает рыночную цену или ставку ЦБ.

| Поле запроса | Обязательность и единицы |
| --- | --- |
| `request_id`, `calculation_id`, `data_date` | Обязательны. ID и дата исходного расчёта |
| `shift_bp` | Сдвиг доходности со знаком в б.п., от −200 до +200. Передавайте явно. В gRPC пропуск эквивалентен `0`, в HTTP Go поле обязательно |
| `positions` | От 1 до 1000 позиций. В каждой нужен непустой уникальный `position_id` |
| `positions[].duration_mod` | Обязательна, в годах, диапазон `[0.0002659308537231383, 6.851233106876935]` |
| `positions[].ytm` | Обязательна, в процентах, диапазон `[-99.96, 930.24]` |
| `positions[].face_value` | Обязателен, номинал одной бумаги в RUB, диапазон `[17.6, 2884.1]` |

Границы взяты из `scenario/metadata.json`. Они отражают экстремумы обучающих данных. Поля валюты в RPC нет, рублёвый номинал проверяет вызывающая сторона. У трёх чисел позиции есть `optional` в proto, но отсутствие любого из них даёт `INVALID_ARGUMENT`. Нулевая доходность допустима. Если хотя бы одна позиция не проходит проверку, отклоняется весь запрос.

Качество проверено на сдвигах **−200, −150, −100, −50, −25, 0, +25, +50, +100, +150, +200 б.п.** При нуле сервис возвращает ровно ноль. Для промежуточного сдвига, например +35, в `limitations` появляется предупреждение об интерполяции. При +201 вернётся `OUT_OF_RANGE`.

<a id="stress-example"></a>
### Проверка при +100 б.п.

```bash
ml_rpc AnalyzeScenario 5 <<'JSON'
{
  "request_id": "stress-1", "calculation_id": "calc-1", "data_date": "2026-10-23",
  "shift_bp": 100,
  "positions": [{"position_id": "p1", "duration_mod": 2, "ytm": 15, "face_value": 1000}]
}
JSON
```

Ответ округлён, массив текстовых ограничений `limitations` для краткости опущен.

```json
{
  "requestId": "stress-1", "calculationId": "calc-1", "modelVersion": "scenario-v1",
  "targetKind": "formula_proxy_reference_position", "targetUnit": "RUB_FOR_10_FACE_VALUES",
  "positions": [{"positionId": "p1", "modelValue": -193.683605}],
  "experimental": true
}
```

| Что сравниваем | Входы и результат |
| --- | --- |
| Python, `positions[].model_value` | Для десяти номиналов по 1 000 ₽ модель даёт **−193,68 ₽**. Количество бумаг, сторона, FX и выпуклость конкретной позиции в модель не входят |
| [Go, `total_change_rub`](https://github.com/iriski-app/backend/blob/c69f359318c5332d36bdc3eb1fa059664f88c508/internal/risk/dv01.go) | Для покупки стоимостью 1 000 000 ₽ с той же дюрацией 2 года и выпуклостью 6 лет² результат равен `1 000 000 × (−2 × 0,01 + 0,5 × 6 × 0,01²)` = **−19 700 ₽** |

Go проверяет смысл цели `target_kind=formula_proxy_reference_position` и единицу `target_unit=RUB_FOR_10_FACE_VALUES`. Итог портфеля он формирует по фактическим позициям. Результаты CatBoost показывайте отдельно с `experimental` и `limitations`. Не складывайте их с итогом. При ошибке модели аналитический сценарий остаётся доступен с `ml_analysis.status="unavailable"`.

В [отчёте по `scenario-v1`](notebooks/rate_sensitivity/README.md#results) использованы торги MOEX ISS с 09.01.2014 по 23.10.2026. Разделение по выпускам — 85 для обучения, 29 для валидации и 29 для теста. На тесте MAE составила 6,59 ₽, RMSE — 13,71 ₽ за десять номиналов. В [дополнительном сравнении](notebooks/rate_sensitivity/README.md#baseline) на тех же строках формула только с дюрацией дала MAE 5,00 ₽. Эти ошибки измеряют близость к синтетической цели. Влияние сценарной модели на DV01 не измеряли, она в его расчёте не участвует.

<a id="explain"></a>
## Объяснение расчёта · `ExplainCalculation`

Сначала Go сохраняет DV01. По отдельному запросу пользователя [бэкенд](https://github.com/iriski-app/backend/blob/c69f359318c5332d36bdc3eb1fa059664f88c508/internal/service/explanation.go) проверяет сессию, читает сохранённые позиции и согласует округление вкладов до копеек с итогом. Маршрут Go `/explanations` объясняет DV01. Через прямой RPC Python также принимает `STRESS_CHANGE`.

### Состав запроса

| Поля | Правила |
| --- | --- |
| `request_id`, `calculation_id`, `data_as_of` | Обязательны. ID запроса, ID сохранённого расчёта и дата его данных |
| `calculation_kind`, `currency`, `total_rub` | Обязательны. `CALCULATION_KIND_DV01` или `CALCULATION_KIND_STRESS_CHANGE`, валюта `RUB`, итог со знаком в рублях |
| `incomplete`, `estimated` | Необязательные флаги частичного расчёта и использования оценок. По умолчанию `false` |
| `positions` | От 1 до 1000 позиций. Обязательны уникальный `position_id` в формате ID, `side` (`buy` или `sell`) и `value_rub` — вклад со знаком в рублях. Сумма вкладов должна **точно** совпадать с `total_rub` |
| `positions[].change_rub` | Изменение в рублях. Для стресса обязательно, в подробном режиме равно `value_rub`. Для DV01 можно опустить |
| `positions[].estimated`, `positions[].isin` | Необязательны. Оценочный характер позиции и ISIN для отображения |
| `method`, `yield_shift_bp`, `positions[].inputs` | Для краткой сводки опустите все три. Для разбора формулы нужны `EXPLANATION_METHOD_DURATION_CONVEXITY`, явный сдвиг и входы **каждой** позиции |

Денежные суммы и FX в этом RPC передаются десятичными **строками** с точкой. При подробном объяснении DV01 требуется сдвиг `+1` б.п. Для стресса допустим `yield_shift_bp` от −10 000 до +10 000 б.п., включая явный ноль. Это предел проверки сохранённых фактов, у `AnalyzeScenario` своя более узкая область. Без метода DV01 подразумевает +1 б.п., а у стресса сдвиг неизвестен.

В подробном режиме в `inputs` обязательны следующие значения из исходного снимка.

| Поля | Единицы и ограничения |
| --- | --- |
| `current_fair_value`, `position_currency`, `fx_rate_to_rub` | Абсолютная стоимость всей позиции ≥ 0 в её валюте, трёхбуквенный код валюты, положительный курс RUB за единицу, для RUB — `"1"`. Текущий Go-клиент передаёт уже пересчитанную в RUB стоимость |
| `duration_mod`, `convexity` | Неотрицательные числа в годах и годах². Отсутствие отличается от явного нуля |
| `coupon_type`, `duration_source`, `convexity_source` | Для `fixed` и `zero` у каждой метрики свой источник `METRIC_SOURCE_OBSERVED` или `METRIC_SOURCE_CATBOOST`. Для `floating` оба источника `METRIC_SOURCE_COUPON_RULE` |
| `coupon_frequency` | Выплаты в год. Обязательно и положительно для `floating`, иначе необязательно. Ноль допустим только для `zero` |

[Перед обращением к провайдеру](ml_service/logic.py) Python сверяет каждый вклад с формулой `знак × стоимость × FX × (−D × dy + 0,5 × C × dy²)` с допуском 0,01 ₽. Знак применяется один раз, `+1` для покупки и `−1` для продажи. Для флоатера дополнительно сверяются `D = 1 / частота` и `C = 0`. Ошибка входов даёт `INVALID_ARGUMENT` до обращения к LLM.

Провайдер получает тип, ID и дату расчёта, итог, позиции, флаги качества, словари фактов и единиц, доступные параметры и ограничения. При наличии `inputs` добавляются методика и перевод сдвига в долю и процентные пункты. Источник CatBoost выставляет признак оценки позиции и расчёта. `request_id` и cookie сессии в LLM не передаются. Доступа к БД и запроса новых котировок у модели нет.

<a id="llm-test"></a>
### Проверка без ключа и пример ответа

Следующий запрос использует ту же покупку на 1 млн ₽, что и [стресс-пример](#stress-example), теперь при +1 б.п. С пустым ключом ожидается `FAILED_PRECONDITION` и сообщение «Объяснение сейчас недоступно. Попробуйте позже.». **С настроенным провайдером команда вызывает внешний API и может тарифицироваться.**

```bash
ml_rpc ExplainCalculation 25 <<'JSON'
{
  "request_id": "explain-1", "calculation_id": "calc-1",
  "calculation_kind": "CALCULATION_KIND_DV01", "currency": "RUB",
  "data_as_of": "2026-10-23", "total_rub": "-199.97",
  "method": "EXPLANATION_METHOD_DURATION_CONVEXITY", "yield_shift_bp": 1,
  "positions": [{
    "position_id": "p1", "side": "buy", "value_rub": "-199.97",
    "inputs": {
      "current_fair_value": "1000000", "position_currency": "RUB", "fx_rate_to_rub": "1",
      "duration_mod": 2, "convexity": 6, "coupon_type": "fixed",
      "duration_source": "METRIC_SOURCE_OBSERVED",
      "convexity_source": "METRIC_SOURCE_OBSERVED"
    }
  }]
}
JSON
```

**Принятый ответ с тестовым провайдером.** Формулировка и `modelVersion` у реальной LLM будут зависеть от провайдера.

```json
{
  "requestId": "explain-1", "calculationId": "calc-1",
  "text": "DV01 покупки составляет −199,97 рубля. Примерно на эту сумму снизилась бы стоимость всей позиции при росте доходности на 1 базисный пункт.",
  "factIds": [
    "total_rub", "scenario:yield_shift_bp", "position:p1:current_fair_value",
    "position:p1:duration_mod", "position:p1:convexity"
  ],
  "modelVersion": "test-provider-v1", "verified": true,
  "calculationDetailsAvailable": true,
  "limitations": ["Показана приблизительная сумма, на которую изменилась бы стоимость при заданном сдвиге рыночной доходности."]
}
```

**Отклонённый ответ провайдера.** Для тех же фактов в тексте перепутаны единицы сдвига.

```json
{
  "text": "DV01 покупки составляет −199,97 рубля при росте доходности на 1 процентный пункт.",
  "fact_ids": [
    "total_rub", "scenario:yield_shift_bp", "position:p1:current_fair_value",
    "position:p1:duration_mod", "position:p1:convexity"
  ]
}
```

Ссылка подтверждает **1 базисный пункт**, что соответствует **0,01 процентного пункта**. Для числа 1 указанная единица не подтверждена. Python возвращает `DATA_LOSS` с причиной `unverified unit for numeric claim` и не передаёт этот текст клиенту.

[Валидатор](ml_service/logic.py) требует непустой текст до 2 000 символов, уникальные существующие `fact_ids` и обозначение `DV01` в объяснении этой метрики. Он сверяет числа со знаком и распознанные единицы с указанными фактами, требует ссылки для упомянутых позиций. Для подробного разбора нужны ссылка на сдвиг и факты стоимости, дюрации и выпуклости хотя бы одной общей позиции. `verified=true` подтверждает эти проверки, но не гарантирует смысловую точность каждой фразы. При кратком ответе `calculation_details_available=false`, в `limitations` указана причина.

Без ключа и работающего API можно проверить оба исхода на локальных тестах. Запустите их из корня репозитория в активном Python-окружении.

```bash
python -m unittest -v ml_service.test_calculation_explanation \
  ml_service.test_explanation_grpc ml_service.test_logic
```

Тесты используют [примеры расчётов](examples/calculation_explanations.json), локальный gRPC и подмену HTTP-ответов. JSON в файле использует внутренние имена `id`, `BUY` и `SELL`. Для gRPC используйте `position_id` и `buy` / `sell`, как в запросе выше.

<a id="llm-config"></a>
### Настройка реального провайдера

В [шаблоне окружения](.env.example) выбран `LLM_PROVIDER=yandex_configuration`. В сохранённой конфигурации Responses API Yandex AI Studio задайте модель и [инструкцию](ml_service/explanation_prompt.txt). Заполните `YANDEX_FOLDER_ID`, `YANDEX_API_KEY`, `YANDEX_PROMPT_ID` и при необходимости `YANDEX_PROMPT_VERSION`. Нужен ID сохранённой конфигурации. Перезапустите процесс с [локальным окружением](#start) и повторите `GetReadiness` и `ExplainCalculation`.

Python отправляет факты без истории диалога с `store=false` и отключёнными инструментами. На попытки выделяется до `LLM_TIMEOUT_SECONDS=20` секунд в пределах дедлайна gRPC. `LLM_RETRIES=1` разрешает один повтор при сетевой ошибке, HTTP 429 или 5xx, максимум два повтора. Автоматической смены провайдера нет.

Для прямого вызова с локальной инструкцией поддерживаются `LLM_PROVIDER=yandex` (`YANDEX_FOLDER_ID`, `YANDEX_API_KEY`, `YANDEX_MODEL`) и `openai_compatible` (`LLM_API_URL` по HTTPS, `LLM_MODEL`, `LLM_API_KEY`). Последний выбирается, если `LLM_PROVIDER` вообще не задан.

<a id="dv01-check"></a>
### Как проверить сохранность DV01 через Go

Для проверки нужны работающий API Go с тестовой БД, `curl`, `jq` и успешный расчёт. Запустите Python без ключа, убедитесь в `explanationReady=false` и настройте [адрес Go](#go). Используйте URL своего расчёта и файл cookie той же сессии. Если расчёта ещё нет, создайте его один раз с бумагой, для которой в тестовой БД есть данные.

```bash
api=http://127.0.0.1:8000/api/v1/risk-calculations
read -r -p 'ISIN из тестовой БД: ' ISIN
cookies=$(mktemp)
id=$(curl -fsS -c "$cookies" -H 'Content-Type: application/json' \
  -d "$(jq -nc --arg isin "$ISIN" '{positions:[{isin:$isin,side:"buy",quantity:10}]}')" \
  "$api" | jq -er '.id') &&
url="$api/$id"
```

Для существующего расчёта задайте `url` и путь к файлу `cookies` напрямую. Проверяйте результат двумя чтениями одного ID. Повторный `POST` на создание расчёта дал бы новый ID.

```bash
read_dv01() {
  curl -fsS -b "$cookies" "$url" |
    jq -ec 'select(.id and (.total_dv01_rub | type == "number")) | [.id, .total_dv01_rub]'
}
before=$(read_dv01) &&
code=$(curl -sS -b "$cookies" -X POST -o /dev/null -w '%{http_code}' "$url/explanations") &&
after=$(read_dv01) &&
printf 'GET %s\nPOST explanations %s\nGET %s\n' "$before" "$code" "$after" &&
test "$code" = 503 && test "$before" = "$after" && echo 'DV01 сохранён'
```

Без ключа ожидаются два успешных GET с одинаковыми `id` и `total_dv01_rub`, между ними HTTP 503 `explanation_unavailable`. Для проверки стресса используйте тот же расчёт.

```bash
curl -fsS -b "$cookies" -H 'Content-Type: application/json' \
  -d '{"shift_bp":100,"include_ml_analysis":true}' "$url/stress-scenarios" |
  jq '{total_change_rub, ml_analysis}'
```

Для подходящих рублёвых позиций ожидается `ml_analysis.status="available"` и `model_version="scenario-v1"`. При `unavailable` смотрите `ml_analysis.reason`. Реальная сумма зависит от сохранённой позиции.

<a id="errors"></a>
## Диагностика

| Что видит клиент | Что проверить |
| --- | --- |
| `GetReadiness` не отвечает, `connection refused`, `UNAVAILABLE` или таймаут соединения | Сверьте `ML_GRPC_ADDRESS` у Go, `ML_GRPC_LISTEN` у Python, опубликованный порт и сеть контейнеров. Запустите проверку с той же машины или из той же сети, что и Go |
| `GetReadiness` успешен, но `metric_ready=false` или `scenario_ready=false` | В `reasons` найдите `imputation artifacts unavailable` или `enabled scenario artifact unavailable`. Проверьте путь, права UID 10001 и целостность архива. `FileNotFoundError` указывает на отсутствующий файл, `ValueError` возможен при неверной контрольной сумме или метаданных. После исправления перезапустите сервис |
| `FAILED_PRECONDITION` при готовых метриках | Сверьте тип купона, календарь, `is_structured`, валюту и срок с [областью модели](#features). Если Go вернул `missing_parameter` ещё до RPC, проверьте `bond_features` на дату торгов и `missing_parameters` в `GET /api/v1/instruments/{isin}` |
| `INVALID_ARGUMENT` или `OUT_OF_RANGE` | Проверьте ID, даты, обязательные поля, единицы, диапазоны и согласованность сумм. У сценария диапазон проверяется для каждой позиции |
| `UNAVAILABLE` при работающем `GetReadiness` | Посмотрите метод и текст ошибки. Возможны ошибка вывода модели или сетевой сбой провайдера LLM |
| `ExplainCalculation` возвращает `FAILED_PRECONDITION`, `UNAVAILABLE` или `DEADLINE_EXCEEDED` | Нет конфигурации, сбой провайдера или исчерпан бюджет времени. Сервер скрывает подробности за сообщением «Объяснение сейчас недоступно. Попробуйте позже.». Go отдаёт HTTP 503 или 504 при таймауте |
| `ExplainCalculation` возвращает `DATA_LOSS` | Ответ провайдера повреждён или не прошёл проверку. При отказе подробного ответа Go может один раз запросить краткий с новым `request_id` в оставшееся время. При окончательном `DATA_LOSS` — HTTP 502 `explanation_unverified` |

[Сервер](ml_service/server.py) пишет в JSON-лог `rpc_method`, `request_id`, `status` и время обработки. Для ошибок приложения в gRPC-статусе есть `google.rpc.ErrorInfo` с `reason` и метаданными `request_id`, `method`. Сопоставьте их с запросом Go. Показывайте объяснение только при совпадении ID и `verified=true`. Ошибка объяснения относится только к тексту.
