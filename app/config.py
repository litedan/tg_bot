"""Единая конфигурация проекта (переменные окружения и константы)."""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

# Корень репозитория: модуль лежит в app/, поэтому поднимаемся на уровень выше.
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int_set(name: str) -> frozenset[int]:
    """Список ID через запятую/точку с запятой/пробел."""
    raw = os.getenv(name, "")
    values: set[int] = set()
    for part in re.split(r"[,;\s]+", raw.strip()):
        if not part:
            continue
        try:
            values.add(int(part))
        except ValueError:
            continue
    return frozenset(values)


def _env_list(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(
        part.strip().lower().rstrip(".")
        for part in re.split(r"[,;\s]+", raw)
        if part.strip()
    )


# --- OpenRouter / LLM ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
# Фиксированная tool-capable модель вместо openrouter/free:
# роутер free выбирает модель случайно, и агентный цикл становится нестабильным.
MODEL_NAME = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
# Резервная модель: если основная отдаёт 429/5xx после всех ретраев,
# ответ достраивается на ней. Пусто = отключено.
OPENROUTER_FALLBACK_MODEL = os.getenv("OPENROUTER_FALLBACK_MODEL", "").strip()
REQUEST_TIMEOUT = _env_int("LLM_REQUEST_TIMEOUT", 120)
MAX_AGENT_STEPS = _env_int("AGENT_MAX_STEPS", 4)
HISTORY_LIMIT = _env_int("HISTORY_LIMIT", 8)
# История хранится минимально: TTL и ограничение числа диалогов.
HISTORY_TTL_DAYS = _env_int("HISTORY_TTL_DAYS", 30)
HISTORY_MAX_CHATS = _env_int("HISTORY_MAX_CHATS", 1000)
# Общий дневной лимит вызовов LLM. 0 — без ограничения.
LLM_DAILY_LIMIT = _env_int("LLM_DAILY_LIMIT", 0)
APP_NAME = os.getenv("APP_NAME", "tg-rag-agent")

# --- Ретраи запросов к LLM (429/перегрузка провайдера/сеть) ---
LLM_RETRIES = _env_int("LLM_RETRIES", 3)
LLM_RETRY_BASE_DELAY = _env_float("LLM_RETRY_BASE_DELAY", 2.0)
LLM_RETRY_MAX_DELAY = _env_float("LLM_RETRY_MAX_DELAY", 20.0)

# --- Telegram ---
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
# Allowlist: если оба списка пусты, доступ открыт всем.
ALLOWED_USER_IDS = _env_int_set("ALLOWED_USER_IDS")
ALLOWED_CHAT_IDS = _env_int_set("ALLOWED_CHAT_IDS")

# --- RAG / индекс ---
CHROMA_DIR = str(BASE_DIR / "chroma_db")
KNOWLEDGE_FILE = BASE_DIR / "data" / "knowledge.txt"
# Коллекция под базу знаний CS2/СНГ; при смене корпуса или эмбеддингов меняйте имя.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "cs2_cis_knowledge_v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
RETRIEVAL_CANDIDATES = _env_int("RETRIEVAL_CANDIDATES", 12)
RERANKED_DOCUMENTS = _env_int("RERANKED_DOCUMENTS", 4)
# Минимальная релевантность после cross-encoder; ниже — считаем мусором.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-4.0"))

# --- Веб-поиск ---
WEB_SEARCH_ENABLED = _env_bool("WEB_SEARCH_ENABLED", True)
WEB_SEARCH_MAX_RESULTS = _env_int("WEB_SEARCH_MAX_RESULTS", 5)
WEB_SEARCH_REGION = os.getenv("WEB_SEARCH_REGION", "ru-ru")

# --- Чтение веб-страниц (инструмент read_page) ---
WEB_READ_ENABLED = _env_bool("WEB_READ_ENABLED", True)
WEB_READ_TIMEOUT = _env_int("WEB_READ_TIMEOUT", 15)
WEB_READ_MAX_CHARS = _env_int("WEB_READ_MAX_CHARS", 6000)
WEB_READ_MAX_BYTES = _env_int("WEB_READ_MAX_BYTES", 2_000_000)
WEB_READ_MAX_REDIRECTS = max(0, _env_int("WEB_READ_MAX_REDIRECTS", 3))
# Пусто — разрешены любые публичные адреса; иначе только эти домены и поддомены.
WEB_READ_ALLOWED_DOMAINS = _env_list("WEB_READ_ALLOWED_DOMAINS")
# Отдельные дневные лимиты на инструменты (0 — без ограничения).
WEB_SEARCH_DAILY_LIMIT = _env_int("WEB_SEARCH_DAILY_LIMIT", 100)
WEB_READ_DAILY_LIMIT = _env_int("WEB_READ_DAILY_LIMIT", 50)

# --- Входной слой (input_layer.py) ---
# Максимальная длина запроса после нормализации.
INPUT_MAX_CHARS = max(1, _env_int("INPUT_MAX_CHARS", 4000))
# Скользящее окно лимита частоты: не больше N сообщений за W секунд на пользователя.
INPUT_RATE_LIMIT = max(1, _env_int("INPUT_RATE_LIMIT", 10))
INPUT_RATE_WINDOW = max(1.0, _env_float("INPUT_RATE_WINDOW", 60.0))
# Если невидимых символов больше доли и сообщение длиннее порога — блокируем.
INPUT_INVISIBLE_MAX_RATIO = min(
    max(_env_float("INPUT_INVISIBLE_MAX_RATIO", 0.05), 0.0), 1.0
)
INPUT_INVISIBLE_MIN_CHARS = max(1, _env_int("INPUT_INVISIBLE_MIN_CHARS", 100))
# Персистентный лимит частоты (SQLite), переживает перезапуск.
RATE_LIMIT_PERSISTENT = _env_bool("RATE_LIMIT_PERSISTENT", True)

# --- Контентные гардрейлы (guardrails.py) ---
# Отсекают читы, ставки, личные данные, вредоносные запросы и оффтоп.
GUARDRAILS_ENABLED = _env_bool("GUARDRAILS_ENABLED", True)
# Тематический фильтр: бот отвечает только про CS2 и СНГ-сцену.
TOPIC_GUARD_ENABLED = _env_bool("TOPIC_GUARD_ENABLED", True)

# --- Перезапись поискового запроса с учётом диалога ---
QUERY_REWRITE_ENABLED = _env_bool("QUERY_REWRITE_ENABLED", True)
QUERY_REWRITE_MESSAGES = _env_int("QUERY_REWRITE_MESSAGES", 6)
QUERY_REWRITE_TIMEOUT = _env_int("QUERY_REWRITE_TIMEOUT", 30)

# --- Состояние бота ---
STATE_DIR = BASE_DIR / "state"
HISTORY_FILE = STATE_DIR / "history.json"
# Общий файл для персистентных лимитов и дневных бюджетов.
LIMITS_DB = STATE_DIR / "limits.sqlite3"
RATE_LIMIT_DB = STATE_DIR / "rate_limit.sqlite3"


def is_allowed(user_id, chat_id) -> bool:
    """Проверяет allowlist. Пустые списки означают «доступ открыт»."""
    if not ALLOWED_USER_IDS and not ALLOWED_CHAT_IDS:
        return True
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        uid = None
    try:
        cid = int(chat_id)
    except (TypeError, ValueError):
        cid = None
    return (uid is not None and uid in ALLOWED_USER_IDS) or (
        cid is not None and cid in ALLOWED_CHAT_IDS
    )


def require_secrets() -> None:
    missing = []
    if not BOT_TOKEN:
        missing.append("BOT_TOKEN")
    if not OPENROUTER_API_KEY:
        missing.append("OPENROUTER_API_KEY")
    if missing:
        raise RuntimeError(
            "Не заданы переменные окружения: " + ", ".join(missing) + ". Добавьте их в .env."
        )
