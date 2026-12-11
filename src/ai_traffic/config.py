from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

MODEL_PATH = DATA_DIR / "model.pkl"
ENCODER_PATH = DATA_DIR / "encoder.pkl"
MEDIANS_PATH = DATA_DIR / "medians.pkl"

SESSION_IDLE_TIMEOUT = 60.0   # сек.
ACTIVITY_TIMEOUT = 5_000_000  # мкс, THRESHOLD из converter.ipynb
DEFAULT_BPF = "tcp or udp"
LIVE_TICK = 10.0
MAX_SESSION_TIMEOUT = 120.0
MAX_SESSION_PACKETS = 10_000  # пакетов, предохранитель от роста памяти
BATCH_SIZE = 256
FLUSH_INTERVAL = 5.0  # сек., максимальное ожидание неполной пачки в live
