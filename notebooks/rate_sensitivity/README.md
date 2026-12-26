# Экспериментальная стресс-модель облигаций

[Запуск готового сервиса](../../README.md#start) · [Вызов AnalyzeScenario](../../README.md#stress) · [Отчёт scenario-v1](#results) · [Сборка новой версии](#bundle) · [Восстановление метрик](../price_imputation/README.md)

Для вызова RPC достаточно [готовых артефактов](../../dist/iriski-models-v1.tar.gz). Для проверки качества именно `scenario-v1` восстановите исходный CSV и выполните [сравнение на отложенных выпусках](#baseline). Обучать модель для этого не нужно.

## Восстановление данных v1

В [снимке `27b87ab`](https://github.com/iriski-app/ml-service/tree/27b87ab4c15338af80c036856b17fd0a6b32c9fc/notebooks/rate_sensitivity/data) 453 CSV. Из них 150 содержат историю торгов, 300 — купоны и амортизации. Остальные три файла — список инструментов `bonds.csv`, история ключевой ставки `bond_shock/key_rate.csv` и готовая таблица `bond_shock/full_bonds_dataset.csv`. Исходники добавлены в Git 26.10.2026, локальный архив собран 07.12.2026.

Выберите один способ восстановления. Команды выполняются из корня репозитория и заменяют одноимённые файлы. Сохраните свои данные отдельно, если они уже есть.

**Из истории Git.** В полном клоне доступен коммит со снимком. Если клонировали с `--depth` и коммита нет, сначала выполните `git fetch --unshallow origin`.

```bash
git archive 27b87ab4c15338af80c036856b17fd0a6b32c9fc \
  notebooks/rate_sensitivity/data/bonds.csv \
  notebooks/rate_sensitivity/data/bond_shock | tar -xf -
```

**Из локального архива.** Файлы `iriski-rate-sensitivity-v1.tar.gz` и `iriski-rate-sensitivity-v1.tar.gz.sha256` в текущей версии Git отсутствуют. При наличии положите их в `dist/`. SHA-256 архива — `f63874d24fed7576216138c52d5827a01f1be040c4a5b39323c0767f137c5187`.

```bash
(cd dist && sha256sum -c iriski-rate-sensitivity-v1.tar.gz.sha256) &&
  mkdir -p notebooks/rate_sensitivity/data &&
  tar -xzf dist/iriski-rate-sensitivity-v1.tar.gz -C notebooks/rate_sensitivity/data
```

Проверьте файл, на котором обучена поставляемая модель. В нём 82 567 строк без заголовка. Ожидаемый SHA-256 взят из `dataset_sha256` отчёта v1.

```bash
csv=notebooks/rate_sensitivity/data/bond_shock/full_bonds_dataset.csv
echo "07440a42e0609d2a05c155f111aa9f4cbfd6c20cd62be8981226fbecb32adc4f  $csv" | sha256sum -c -
```

## Окружение и ноутбуки

Начните в корне `ml-service`. Используйте Python 3.12 и [исследовательские зависимости](../../requirements.txt) в отдельном окружении. Если уже создали его для [восстановления метрик](../price_imputation/README.md), достаточно активировать его и доустановить `lxml`.

```bash
python3.12 -m venv build/venv-research
source build/venv-research/bin/activate
python -m pip install -r requirements.txt jupyterlab lxml
cd notebooks/rate_sensitivity
python -m jupyterlab
```

Выберите это окружение как ядро. Рабочий каталог ядра — `notebooks/rate_sensitivity/`. Выполняйте ячейки по порядку. Чтобы сохранить исходный CSV v1, пропустите первый ноутбук или запустите его на копии данных.

1. [`01_data_and_key_rate.ipynb`](01_data_and_key_rate.ipynb) читает `data/bonds.csv` (кодировка cp1251, разделитель `;`, две служебные строки). Из рублёвых выпусков с известным погашением, положительным купоном, без купонного бенчмарка и оферты, с `LIQUIDITY=2` отбирает до 150 бумаг с `random_state=42`. Использует кэш `data/bond_shock/`. При отсутствии файлов загружает историю с 2014 года и графики выплат из MOEX ISS, историю ключевой ставки с 2013 года — у Банка России. Проверьте список `failed`. После объединения по дате и очистки перезаписывается `full_bonds_dataset.csv`. Ключевая ставка участвует в подготовке таблицы, в признаки CatBoost она не входит.
2. [`02_linear_regression_catboost.ipynb`](02_linear_regression_catboost.ipynb) читает готовый CSV и строит исследовательское сравнение. В `In [9]–[10]` формируются десять **ненулевых** сдвигов и синтетическая цель. В `In [11]–[16]` выпуски разделены 80/20, тест используется и для ранней остановки. Журналы пишутся в `data/catboost_info/`. Номера `In […]` относятся к сохранённому запуску.

### Исследовательское сравнение

В `In [14]–[15]` второго ноутбука базовые методы — линейная регрессия по сдвигу и регрессия по сдвигу и его квадрату. Их MAE / RMSE равны 746,5973 / 759,2325 и 747,4850 / 1047,4861 ₽ за десять номиналов. CatBoost в том эксперименте дал 5,8735 / 14,9784 ₽. Результаты относятся к разбиению 114/29 выпусков. Для интерпретации ответа сервиса используйте следующий отчёт, у него отдельная валидация и другая сетка.

<a id="results"></a>
## Отчёт по scenario-v1

Источник чисел — `models/scenario/training_report.json` из [проверенного архива](../../README.md#models). Вывести полный отчёт с идентификаторами выпусков, диапазонами и контрольными суммами можно из корня репозитория без распаковки на диск.

```bash
tar -xOzf dist/iriski-models-v1.tar.gz models/scenario/training_report.json
```

### Цель, признаки и разбиение

[Скрипт обучения](../../scripts/train_scenario_model.py) оставляет строки с полными входами, доходностью выше −100%, сроком более 0,05 года, модифицированной дюрацией в `(0, 20]` лет и номиналом в `(0, 1 000 000]` ₽. Пара `SECID` и `TRADEDATE` должна быть уникальной. Для `y = YIELDCLOSE / 100` используются

- срок `T = (MATDATE − TRADEDATE) в днях / 365,25` и дюрация `D = DURATION / 365 / (1 + y)`,
- приближённая выпуклость `C = 0,75 × T × (T + 1) / (1 + y)²`,
- сдвиг со знаком `dy = shift_bp / 10000` и цель `10 × FACEVALUE × (−D × dy + 0,5 × C × dy²)` в рублях.

Предикторы в порядке модели — `shock_abs` (сдвиг в долях **со знаком**), `DurationMod` (годы), `YIELDCLOSE` (проценты), `FACEVALUE` (рубли). Приближённая выпуклость участвует в создании цели. Модель не получает фактическую выпуклость позиции.

За период 09.01.2014–23.10.2026 после фильтров осталось 78 313 наблюдений по 143 выпускам. Скрипт перемешивает отсортированные `SECID` с `seed=42`, делит их в пропорции 60/20/20 и только затем создаёт по 11 сценариев для каждой строки. Все даты и сценарии одной бумаги остаются в одной группе.

| Часть | Выпусков | Строк до сдвигов | Даты торгов |
| --- | ---: | ---: | --- |
| Обучение | 85 | 45 309 | 09.01.2014–23.10.2026 |
| Валидация | 29 | 17 381 | 15.11.2016–23.10.2026 |
| Тест | 29 | 15 623 | 08.11.2019–23.10.2026 |

Ранняя остановка использует только валидацию. В `scenario-v1` осталось 180 деревьев. Даты групп пересекаются. Проверяется перенос на другие выпуски в историческом периоде, будущие рыночные цены не проверялись.

### Ошибка по сдвигам

На 171 853 тестовых сценариях MAE (средняя абсолютная ошибка) равна **6,5887 ₽**, RMSE (среднеквадратическая ошибка) — **13,7069 ₽** за десять номиналов. В таблице приведены `by_shift` из отчёта. При нулевом сдвиге сервис и скрипт возвращают точный ноль по формуле. До этой поправки MAE модели при нуле составляла 0,4260 ₽.

| Сдвиг, б.п. | −200 | −150 | −100 | −50 | −25 | 0 | +25 | +50 | +100 | +150 | +200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE, ₽ | 17,0710 | 10,2396 | 7,5295 | 3,7908 | 2,3181 | 0 | 3,1819 | 2,7111 | 6,0969 | 10,2582 | 9,2782 |

<a id="baseline"></a>
### Дополнительная проверка на том же тесте

Для сравнения возьмём первый член формулы `−10 × FACEVALUE × D × dy`. Он использует известные входы и не требует обучения. На тех же 29 выпусках его MAE / RMSE равны **5,0005 / 10,8050 ₽**. Обе ошибки ниже, чем у `scenario-v1`. Этот расчёт приведён отдельно, в архивный отчёт он не входит. Повторить его можно из корня после восстановления CSV и [распаковки моделей](../../README.md#start).

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from scripts.train_scenario_model import FEATURES, prepare_data, scenarios, split_bonds

csv = Path("notebooks/rate_sensitivity/data/bond_shock/full_bonds_dataset.csv")
root = Path("models/scenario")
report = json.loads((root / "training_report.json").read_text())
model_file = root / "scenario.cbm"
assert hashlib.sha256(csv.read_bytes()).hexdigest() == report["dataset_sha256"]
assert hashlib.sha256(model_file.read_bytes()).hexdigest() == report["model_sha256"]
held_out = split_bonds(prepare_data(csv), report["seed"])["test"]
assert sorted(held_out.SECID.unique()) == report["splits"]["test"]["bonds"]
test = scenarios(held_out)
baseline = -10 * test.FACEVALUE * test.DurationMod * test.shock_abs
model = CatBoostRegressor().load_model(str(model_file))
pred = model.predict(test[FEATURES])
pred[test.shift_bp == 0] = 0
for name, values in [("duration", baseline), ("scenario-v1", pred)]:
    error = values - test.target
    print(name, "MAE", np.mean(abs(error)), "RMSE", np.sqrt(np.mean(error**2)))
PY
```

Обе оценки сравниваются с синтетической целью. Расхождение между ними не измеряет прибыль, убыток или ошибку DV01 реального портфеля. Сценарная модель не используется в расчёте DV01. [Сопоставление с формулой Go на одной позиции](../../README.md#stress-example).

<a id="bundle"></a>
## Сборка новой версии для сервиса

Для обучения достаточно восстановленного CSV. В терминале из корня репозитория с активным исследовательским окружением выполните команды ниже. Результаты попадут в `build/models/scenario/`, комплект v1 в `models/` сохранится.

```bash
out=build/models/scenario
python scripts/train_scenario_model.py \
  --dataset notebooks/rate_sensitivity/data/bond_shock/full_bonds_dataset.csv \
  --output-dir "$out" --iterations 500 --seed 42
python scripts/prepare_scenario_bundle.py \
  --model-file "$out/scenario.cbm" \
  --validation-report "$out/training_report.json" \
  --output-dir "$out" --version scenario-local --enable
```

При обучении CatBoost использует MAE, глубину 6, шаг 0,05 и раннюю остановку после 50 итераций без улучшения. [Упаковщик](../../scripts/prepare_scenario_bundle.py) сверяет SHA-256 модели, признаки, диапазоны, отсутствие пересечений выпусков между группами и наличие конечной тестовой MAE. `--enable` разрешает загрузку проверенного комплекта. Без него `enabled_for_service=false`. При замене модели нужен соответствующий ей отчёт.

В каталоге должны быть `scenario.cbm`, `training_report.json` и `metadata.json`. Из корня в окружении сервиса запустите `MODEL_DIR="$PWD/build/models" python -m ml_service.server`. Проверьте [`scenario_ready`](../../README.md#ready) и [вызов с +100 б.п.](../../README.md#stress-example). Ожидаемая версия — `scenario-local`. Если в `build/models/imputation/` нет комплекта восстановления, `metric_ready=false`.
