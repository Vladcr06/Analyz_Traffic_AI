# AI Traffic

Детектор сетевых вторжений (NIDS): разбирает pcap-файлы или слушает сетевой интерфейс, склеивает пакеты в сессии, считает 78 признаков потока в схеме CICFlowMeter и классифицирует поток обученной ML-моделью. Текущая модель использует 76 из этих признаков.

## Как это работает

```
pcap / сетевой интерфейс
        │
        ▼
  readers.py      — чтение пакетов (scapy PcapReader / AsyncSniffer)
        │
        ▼
  grouping.py     — склейка пакетов в сессии (оба направления = один поток)
        │
        ▼
  features.py     — 78 признаков потока (CICFlowMeter)
        │
        ▼
  detector.py     — модель + encoder + медианы → метка и уверенность
        │
        ▼
  output.py       — алерты в консоль и/или CSV
```

Сессия закрывается по простою (`SESSION_IDLE_TIMEOUT`), по длительности (`MAX_SESSION_TIMEOUT`) или по числу пакетов (`MAX_SESSION_PACKETS`).

Потоки передаются в модель пачками до `BATCH_SIZE` строк: один вызов модели на пачку вместо вызова на каждый поток. В live-режиме неполная пачка выдаётся, не дожидаясь заполнения, — по истечении `FLUSH_INTERVAL` с последней выдачи или по тику простоя `LIVE_TICK`. В офлайн-режиме пачка сбрасывается по размеру, а остаток — в конце разбора.

`features.py` рассчитывает 78 признаков, а `Detector.prepare` оставляет 76 колонок в порядке `model.feature_names_in_`. Признаки `Flow Bytes/s` и `Flow Packets/s` сейчас рассчитываются, но в модель не входят.

## Требования

- Python **3.12+**
- [Poetry](https://python-poetry.org/) 2.x
- Для режима `live`: Npcap (Windows) или libpcap (Linux/macOS) и права администратора/root

## Установка

```bash
git clone https://github.com/<user>/<repo>.git
cd AI_Traffic
poetry install
```

`poetry install` ставит и dev-группу с `pytest` и `pytest-cov`. Если нужны только runtime-зависимости:

```bash
poetry install --without dev
```

## Артефакты модели

В репозитории модели **нет** (файлы слишком большие для git). Положите их в `data/`:

| Файл | Обязателен | Назначение |
|---|---|---|
| `data/model.pkl` | да | обученный классификатор (sklearn), ~238 МБ |
| `data/encoder.pkl` | да | `LabelEncoder` для обратного преобразования меток |
| `data/medians.pkl` | нет | медианы признаков для заполнения NaN/inf; без него пропуски заменяются нулями (с предупреждением) |

Скачать модель можно из раздела **Releases** этого репозитория (или получить у автора). Пути можно переопределить флагами `--model`, `--encoder`, `--medians` — по умолчанию они берутся из `src/ai_traffic/config.py`.

Модель должна быть обучена на тех же признаках CICFlowMeter (например, на датасете CICIDS2017). Если набор или имена признаков не совпадают, `Detector` не упадёт: недостающие колонки будут добавлены как NaN и заполнены медианой (или нулём), из-за чего качество предсказаний может тихо снизиться. Поэтому набор признаков должен совпадать с `feature_names_in_` модели.

## Использование

### Офлайн-разбор pcap

```bash
# только подозрительные потоки в консоль
poetry run python -m ai_traffic offline data/capture.pcap

# все потоки в CSV + алерты в консоль
poetry run python -m ai_traffic offline data/capture.pcap --out data/out/flows.csv

# в CSV попадут все потоки, в консоль — все, включая BENIGN
poetry run python -m ai_traffic offline data/capture.pcap --out data/out/flows.csv --all

# свои таймауты сессии
poetry run python -m ai_traffic offline data/capture.pcap --idle-timeout 30 --activity-timeout 1000000

# свои артефакты модели
poetry run python -m ai_traffic offline data/capture.pcap \
  --model /path/to/model.pkl --encoder /path/to/encoder.pkl --medians /path/to/medians.pkl
```

> Без `--out` печатается только краткий предпросмотр (до 7 потоков) — для полного разбора указывайте `--out`.

Формат CSV: 84 колонки — 7 идентификаторов (`Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Protocol`, `Timestamp`), 76 признаков модели и `Label` с предсказанным классом. Каталог создаётся автоматически.

### Live-детект с интерфейса

```bash
# список интерфейсов (Windows: имена вида "Ethernet", "Wi-Fi")
poetry run python -c "from scapy.all import get_if_list; print(get_if_list())"

# захват и вывод только не-BENIGN потоков
poetry run python -m ai_traffic live --iface "Ethernet"

# свой BPF-фильтр и запись всех потоков в CSV
poetry run python -m ai_traffic live --iface "Wi-Fi" --bpf "tcp port 80 or udp" --out data/out/live.csv
```

По умолчанию BPF-фильтр — `tcp or udp` (`DEFAULT_BPF`).

### Пример вывода

```
Поток 0: BENIGN (уверенность: 99.87%)
Поток 1: DDoS (уверенность: 97.42%)
```

Уверенность — вероятность именно предсказанного класса. Для multi-output модели берётся выход, соответствующий выбранной метке, а не первый выход и не максимум по нему.

## Настройки

Все константы — в `src/ai_traffic/config.py`:

| Параметр | Значение по умолчанию | Смысл |
|---|---|---|
| `SESSION_IDLE_TIMEOUT` | 60 с | простой, после которого поток закрывается |
| `ACTIVITY_TIMEOUT` | 5 000 000 мкс | порог active/idle при расчёте признаков |
| `MAX_SESSION_TIMEOUT` | 120 с | максимальная длительность сессии |
| `MAX_SESSION_PACKETS` | 10 000 | максимальное число пакетов в сессии |
| `DEFAULT_BPF` | `tcp or udp` | фильтр для live-захвата |
| `LIVE_TICK` | 10 с | период проверки таймаутов при простое |
| `BATCH_SIZE` | 256 | размер пачки потоков для одного вызова модели |
| `FLUSH_INTERVAL` | 5 с | максимальное ожидание неполной пачки в live |

## Тесты и покрытие

`pytest` и `pytest-cov` объявлены в dev-группе `pyproject.toml` и устанавливаются вместе с проектом:

```bash
poetry install
poetry run pytest
```

Конфигурация pytest находится в `[tool.pytest.ini_options]`: `testpaths = ["tests"]` и `pythonpath = ["src"]`, поэтому тесты работают и без отдельной установки пакета в окружение.

Текущее состояние: **85 тестов, 100% покрытия строк и веток**.

### Отчёт покрытия

```bash
# в терминал, с непокрытыми строками
poetry run pytest --cov=ai_traffic --cov-report=term-missing

# HTML- и XML-отчёты
poetry run pytest --cov=ai_traffic --cov-report=html --cov-report=xml
```

- `htmlcov/index.html` — интерактивный HTML-отчёт;
- `coverage.xml` — машиночитаемый отчёт;
- `.coverage` — сырые данные coverage.

Параметры заданы в `[tool.coverage.run]` и `[tool.coverage.report]`: учитываются ветки, в отчёте видны пропущенные строки.

### Что проверяют тесты

| Файл | Что покрывает |
|---|---|
| `tests/test_packets.py` | длины заголовков и payload для TCP/UDP/ICMP, IAT, `safe_div` |
| `tests/test_grouping.py` | склейку направлений, таймауты, лимит пакетов, тики live-режима |
| `tests/test_feature.py` | расчёт признаков, bulk, subflow, active/idle, UDP, граничные случаи |
| `tests/test_detector.py` | загрузку артефактов, медианы, `prepare`/`prepare_many`, `predict`/`predict_many` |
| `tests/test_pipeline.py` | пакетную обработку, сброс пачки по размеру/времени/тику и порядок результатов |
| `tests/test_output.py` | формат алертов, запись CSV, порядок колонок |
| `tests/test_readers.py` | `PcapReader` и `LiveReader`: старт, таймауты, ошибки, очередь |
| `tests/test_main.py` | CLI: разбор аргументов, `offline`/`live`, вывод и запись CSV |

Тесты не требуют реальных pcap-файлов и модели: пакеты создаются через scapy, `Detector` проверяется на фейковой модели, pcap-фикстура пишется через `wrpcap`.

## Структура проекта

```
AI_Traffic/
├── pyproject.toml          # зависимости, dev-группа, конфиг pytest/coverage
├── poetry.lock
├── README.md
├── REFACTORING_CHECKLIST.md
├── src/ai_traffic/
│   ├── __main__.py         # CLI: offline / live
│   ├── config.py           # пути к артефактам и таймауты
│   ├── readers.py          # PcapReader и LiveReader (AsyncSniffer + очередь)
│   ├── grouping.py         # склейка пакетов в сессии
│   ├── packets.py          # длины заголовков/пейлоада, IAT, безопасное деление
│   ├── features.py         # 78 признаков потока в схеме CICFlowMeter
│   ├── pipeline.py         # поток → признаки → предсказание
│   ├── detector.py         # загрузка model/encoder/medians, predict
│   └── output.py           # консольные алерты и CSV-писатель
├── tests/
│   ├── test_packets.py
│   ├── test_grouping.py
│   ├── test_feature.py
│   ├── test_detector.py
│   ├── test_pipeline.py
│   ├── test_output.py
│   ├── test_readers.py
│   └── test_main.py
└── data/                   # датасеты, модель, результаты (в .gitignore)
```

## Что не хранится в репозитории

`.gitignore` исключает `*.pcap`, `*.csv`, `data/*.pkl`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.coverage*`, `coverage.xml`, `htmlcov/`, `.idea/`, `*.prof`. Датасеты и модель распространяются отдельно (Releases или Git LFS). Если нужна версионность модели через LFS:

```bash
git lfs install
git lfs track "data/*.pkl"
# удалить строку "data/*.pkl" из .gitignore
git add .gitattributes data/model.pkl data/encoder.pkl
```

## Ограничения

- Поддерживается только IPv4/TCP и IPv4/UDP; ICMP и прочие протоколы пропускаются.
- Направление потока определяется по первому пакету сессии: он считается forward.
- Признаки считаются на момент закрытия сессии — вердикт по потоку выдаётся не мгновенно, а после таймаута простоя/лимита пакетов.
- `medians.pkl` опционален; без него NaN и inf заменяются нулями, что может снизить точность.
- Текущая модель использует 76 из 78 рассчитанных признаков; `Flow Bytes/s` и `Flow Packets/s` в неё не входят.
- В `calc_bulk` значение `0` используется как признак «серия не начата», поэтому пакет с меткой времени ровно `0.0` не открывает bulk-серию.
- При переполнении внутренней очереди live-режима новые пакеты отбрасываются, чтобы не блокировать сниффер.
- Для live-режима нужны права на захват трафика.

## Лицензия

Не указана. Добавьте `LICENSE`, если планируете публиковать проект.
