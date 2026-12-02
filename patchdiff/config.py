"""Central configuration. Everything is overridable via environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _path(name, default):
    p = Path(os.getenv(name, str(default)))
    return p if p.is_absolute() else ROOT / p


DATA_DIR = _path("PATCHDIFF_DATA_DIR", "data")
DATABASE_URL = os.getenv("DATABASE_URL", "")
DB_PATH = DATABASE_URL  # Backwards compatibility alias
DB_POOL_MIN = int(os.getenv("DB_POOL_MIN", "1"))
DB_POOL_MAX = int(os.getenv("DB_POOL_MAX", "10"))
SEGMENT_MODEL_PATH = _path("SEGMENT_MODEL_PATH", "models/segment_clf.npz")
LABELS_DIR = DATA_DIR / "labels"

# OpenAI API endpoint
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE", "8"))

# Embeddings
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_CACHE_DIR = str(_path("EMBED_CACHE_DIR", "models/embed_cache"))

# Segment-classifier cascade
SEG_LOW = float(os.getenv("SEG_LOW", "0.35"))
SEG_HIGH = float(os.getenv("SEG_HIGH", "0.45"))
CASCADE_LLM = os.getenv("CASCADE_LLM", "0") == "1"

# Job limits
MAX_POSTS_PER_GAME = int(os.getenv("MAX_POSTS_PER_GAME", "1500"))
MAX_QUEUE_DEPTH = int(os.getenv("MAX_QUEUE_DEPTH", "20"))
MAX_JOBS_PER_IP_PER_HOUR = int(os.getenv("MAX_JOBS_PER_IP_PER_HOUR", "5"))
STALE_HEARTBEAT_SECONDS = int(os.getenv("STALE_HEARTBEAT_SECONDS", "300"))
STEAM_MAX_RPS = float(os.getenv("STEAM_MAX_RPS", "2.0"))

# Search backend configuration
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "local")
SEARCH_API_URL = os.getenv("SEARCH_API_URL", "")
