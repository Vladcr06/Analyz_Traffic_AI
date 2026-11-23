# AI Traffic

Детектор сетевых вторжений (NIDS): разбирает pcap-файлы или слушает сетевой интерфейс, склеивает пакеты в сессии, считает 78 признаков потока в схеме CICFlowMeter и классифицирует поток обученной ML-моделью.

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

## Артефакты модели

В репозитории модели **нет** (файлы слишком большие для git). Положите их в `data/`:

| Файл | Обязателен | Назначение |
|---|---|---|
| `data/model.pkl` | да | обученный классификатор (sklearn), ~238 МБ |
| `data/encoder.pkl` | да | `LabelEncoder` для обратного преобразования меток |
| `data/medians.pkl` | нет | медианы признаков для заполнения NaN/inf; без него пропуски заменяются нулями (с предупреждением) |

Скачать модель можно из раздела **Releases** этого репозитория (или получить у автора). Пути можно переопределить флагами `--model`, `--encoder`, `--medians` — по умолчанию они берутся из `src/ai_traffic/config.py`.

Модель должна быть обучена на тех же признаках CICFlowMeter (например, на датасете CICIDS2017); иначе `Detector` упадёт на несовпадении `feature_names_in_`.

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

> Без `--out` печатается только краткий предпросмотр (первые 6 потоков) — для полного разбора указывайте `--out`.

Формат CSV: колонки-идентификаторы (`Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Protocol`, `Timestamp`), затем все признаки модели и `Label` — предсказанный класс. Каталог создаётся автоматически.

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

## Настройки

Все константы — в `src/ai_traffic/config.py`:

| Параметр | Значение по умолчанию | Смысл |
|---|---|---|
| `SESSION_IDLE_TIMEOUT` | 60 с | простой, после которого поток закрывается |
| `ACTIVITY_TIMEOUT` | 5 000 000 мкс | порог active/idle при расчёте признаков |
| `MAX_SESSION_TIMEOUT` | 120 с | максимальная длительность сессии |
| `MAX_SESSION_PACKETS` | 100 | максимальное число пакетов в сессии |
| `DEFAULT_BPF` | `tcp or udp` | фильтр для live-захвата |
| `LIVE_TICK` | 10 с | период проверки таймаутов при простое |

## Тесты

```bash
poetry add --group dev pytest
poetry run pytest
```

Тесты не требуют pcap-файлов и модели: пакеты создаются вручную через scapy, проверяются группировка сессий и расчёт признаков.

## Структура проекта

```
AI_Traffic/
├── pyproject.toml          # зависимости и сборка (Poetry)
├── poetry.lock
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
├── tests/                  # pytest: признаки и группировка
└── data/                   # датасеты, модель, результаты (в .gitignore)
```

## Что не хранится в репозитории

`.gitignore` исключает `*.pcap`, `*.csv`, `data/*.pkl`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.idea/`, `*.prof`. Датасеты и модель распространяются отдельно (Releases или Git LFS). Если нужна версионность модели через LFS:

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
- Для live-режима нужны права на захват трафика.

## Лицензия

Не указана. Добавьте `LICENSE`, если планируете публиковать проект.
