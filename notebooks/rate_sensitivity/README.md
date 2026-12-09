# Стресс-модель облигаций

## Входные данные

Снимок v1 содержит 453 CSV. Из них 150 содержат историю торгов, 300 — купоны и амортизации. Остальные три файла — список инструментов `bonds.csv`, история ключевой ставки `bond_shock/key_rate.csv` и готовая таблица `bond_shock/full_bonds_dataset.csv`. Последняя торговая дата в готовой таблице — 23 октября 2026 года. Исходники добавлены в Git 26 октября 2026 года. Архив собран 7 декабря 2026 года из снимка [27b87ab](https://github.com/iriski-app/ml-service/tree/27b87ab4c15338af80c036856b17fd0a6b32c9fc/notebooks/rate_sensitivity/data).

Локальный архив называется `iriski-rate-sensitivity-v1.tar.gz`. Его SHA-256 — `f63874d24fed7576216138c52d5827a01f1be040c4a5b39323c0767f137c5187`. Положите архив и одноимённый файл `.sha256` в `dist/`. Для восстановления выполните из корня репозитория:

```sh
(cd dist && sha256sum -c iriski-rate-sensitivity-v1.tar.gz.sha256) &&
  mkdir -p notebooks/rate_sensitivity/data &&
  tar -xzf dist/iriski-rate-sensitivity-v1.tar.gz -C notebooks/rate_sensitivity/data
```

Пока архив хранится локально, участник с клоном репозитория может восстановить те же CSV из истории Git следующей командой. Обе команды распаковывают данные поверх файлов с теми же именами.

```sh
git archive 27b87ab4c15338af80c036856b17fd0a6b32c9fc \
  notebooks/rate_sensitivity/data/bonds.csv \
  notebooks/rate_sensitivity/data/bond_shock | tar -xf -
```

## Запуск

В отдельном Python-окружении установите зависимости исследования и откройте Jupyter из каталога ноутбуков. Рабочий каталог ядра — `notebooks/rate_sensitivity/`.

```sh
python -m pip install -r requirements.txt jupyterlab lxml
cd notebooks/rate_sensitivity
python -m jupyterlab
```

1. `01_data_and_key_rate.ipynb` собирает и очищает таблицу. После распаковки ноутбук читает локальные историю торгов, выплаты и ключевую ставку. Для отсутствующих выгрузок он обращается к MOEX ISS или Банку России. Результат записывается в `data/bond_shock/full_bonds_dataset.csv`.
2. `02_linear_regression_catboost.ipynb` читает эту таблицу, сравнивает регрессии с CatBoost и выводит ошибки по сдвигам доходности. Журналы обучения попадают в `data/catboost_info/`. Если нужен эксперимент на готовой архивной таблице, начните сразу со второго ноутбука.
3. Для сборки модели сервиса запустите из корня репозитория команды из [раздела о сценарной модели](../../README.md#сценарная-модель). Они используют тот же CSV и пишут модель, метаданные и отчёт в `models/scenario/`. Для обычного запуска сервиса готовые модели уже есть в `dist/iriski-models-v1.tar.gz`.
