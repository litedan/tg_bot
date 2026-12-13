"""Telegram-бот с агентным RAG: инструменты, цитаты и персистентная история."""

import hashlib
import logging
import re
import threading

import openai
import telebot
from dotenv import load_dotenv

from . import agent as agent_module
from . import config
from . import prompt_layer
from . import rag

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

config.require_secrets()

bot = telebot.TeleBot(config.BOT_TOKEN)

HELP_TEXT = (
    "Я RAG-агент по Counter-Strike 2 и СНГ-сцене: команды, игроки, Major, "
    "история и особенности игры.\n\n"
    "Спросите о NAVI, Team Spirit, Virtus.pro, Gambit, BetBoom Team, "
    "PARIVISION и других командах; о s1mple, donk, m0NESY и других игроках; "
    "о результатах Major и турниров. Для свежих данных могу искать в интернете.\n\n"
    "Не помогаю с читами, ставками, личными данными и темами вне CS.\n\n"
    f"Ограничения: до {config.INPUT_MAX_CHARS} символов в запросе и не больше "
    f"{config.INPUT_RATE_LIMIT} сообщений за {int(config.INPUT_RATE_WINDOW)} с.\n\n"
    "Команды:\n"
    "/reset — очистить историю диалога\n"
    "/status — показать состояние базы знаний\n"
    "/help — эта справка"
)

_chat_locks: dict[str, threading.Lock] = {}
_chat_locks_guard = threading.Lock()


def _chat_lock(key: str) -> threading.Lock:
    with _chat_locks_guard:
        lock = _chat_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _chat_locks[key] = lock
        return lock


def _session_key(message) -> str:
    """В группах история и блокировки — отдельно для каждого пользователя."""
    chat = message.chat
    user_id = getattr(message.from_user, "id", None)
    if getattr(chat, "type", "private") in {"group", "supergroup"} and user_id:
        return f"chat:{chat.id}:user:{user_id}"
    return str(chat.id)


def _access_denied(message) -> bool:
    user_id = getattr(message.from_user, "id", None)
    if config.is_allowed(user_id, message.chat.id):
        return False
    bot.reply_to(message, "Доступ к боту ограничен.")
    return True


class TypingIndicator:
    """Держит статус «печатает», пока агент думает дольше одного действия."""

    def __init__(self, chat_id: int):
        self.chat_id = chat_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                bot.send_chat_action(self.chat_id, "typing")
            except Exception:
                pass
            self._stop.wait(4.5)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()


def clean_markdown(text: str) -> str:
    # Сохраняем URL из markdown-ссылок, чтобы источники оставались доступны.
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1: \2", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+\s", "", text)
    text = re.sub(r"`+", "", text)
    return text.strip()


def split_message(text: str, limit: int = 3900) -> list[str]:
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def send_long_message(message, text: str) -> None:
    for index, part in enumerate(split_message(text)):
        if index == 0:
            bot.reply_to(message, part)
        else:
            bot.send_message(message.chat.id, part)


def format_status(info: dict) -> str:
    return (
        "База знаний:\n"
        f"• файл: {info['file']} ({info['file_size']} байт)\n"
        f"• чанков в индексе: {info['chunks']}\n"
        f"• модель эмбеддингов: {info['embedding_model']}\n"
        f"• sha256: {info['sha256']}\n"
        f"• проиндексировано: {info['indexed_at'] or 'неизвестно'}\n\n"
        f"Модель ответа: {config.MODEL_NAME}\n"
        f"Тема: Counter-Strike 2 / СНГ-сцена\n"
        f"Веб-поиск: {'включён' if config.WEB_SEARCH_ENABLED else 'выключен'}\n"
        f"Чтение страниц: {'включено' if config.WEB_READ_ENABLED else 'выключено'}\n"
        f"Перезапись запроса: {'включена' if config.QUERY_REWRITE_ENABLED else 'выключена'}\n"
        f"Гардрейлы: {'включены' if config.GUARDRAILS_ENABLED else 'выключены'}\n"
        f"Входной слой: до {config.INPUT_MAX_CHARS} символов, "
        f"{config.INPUT_RATE_LIMIT} сообщений / {int(config.INPUT_RATE_WINDOW)} с"
    )


# --- Инициализация RAG ---
print("Запуск инициализации RAG (базы знаний)...")
vectorstore = rag.build_or_load_db()
agent = agent_module.build_agent(vectorstore)


@bot.message_handler(commands=["start", "help"])
def handle_help(message):
    if _access_denied(message):
        return
    bot.reply_to(message, HELP_TEXT)


@bot.message_handler(commands=["reset"])
def handle_reset(message):
    if _access_denied(message):
        return
    agent.reset(_session_key(message))
    bot.reply_to(message, "История диалога очищена.")


@bot.message_handler(commands=["status"])
def handle_status(message):
    if _access_denied(message):
        return
    bot.reply_to(message, format_status(agent.status()))


@bot.message_handler(func=lambda message: True)
def handle_llm_message(message):
    if _access_denied(message):
        return
    if not message.text:
        bot.reply_to(message, "Пока я умею отвечать только на текстовые сообщения.")
        return

    user_message = message.text.strip()
    if not user_message:
        return
    if user_message.startswith("/"):
        bot.reply_to(message, "Неизвестная команда. Список команд: /help")
        return

    chat_id = message.chat.id
    user_id = getattr(message.from_user, "id", None) or chat_id
    session_key = _session_key(message)
    digest = hashlib.sha256(user_message.encode("utf-8")).hexdigest()[:12]
    logger.info(
        "User chat_id=%s user_id=%s length=%s sha256=%s",
        chat_id,
        user_id,
        len(user_message),
        digest,
    )
    logger.debug(
        "User content (redacted): %s",
        prompt_layer.redact_known_secrets(user_message)[0][:500],
    )

    try:
        with _chat_lock(session_key), TypingIndicator(chat_id):
            reply = agent.reply(session_key, user_message, user_key=user_id)

        if reply.blocked:
            logger.info(
                "Запрос отклонён (chat_id=%s, user_id=%s, reason=%s)",
                chat_id,
                user_id,
                reply.block_reason,
            )
            send_long_message(message, reply.text)
            return

        clean_response = clean_markdown(reply.text)
        logger.info(
            "Bot chat_id=%s user_id=%s tools=%s steps=%s elapsed=%.1fs",
            chat_id,
            user_id,
            [event["name"] for event in reply.tool_events],
            reply.steps,
            reply.elapsed,
        )
        send_long_message(message, clean_response)
    except openai.RateLimitError:
        logger.warning("Лимит OpenRouter исчерпан (chat_id=%s)", chat_id)
        bot.reply_to(
            message,
            "Модель сейчас перегружена или исчерпаны лимиты OpenRouter. "
            "Подождите минуту-другую и повторите вопрос.",
        )
    except openai.APIError as exc:
        logger.error("Ошибка API LLM (chat_id=%s): %s", chat_id, type(exc).__name__)
        bot.reply_to(message, "Сервис моделей временно недоступен. Попробуйте позже.")
    except Exception:
        logger.exception("Ошибка обработки сообщения для chat_id=%s", chat_id)
        bot.reply_to(message, "Ошибка при генерации ответа. Попробуйте позже.")


def main() -> None:
    """Запускает Telegram-бота (long polling)."""
    print("Бот запущен и готов к работе!")
    bot.infinity_polling(timeout=60, long_polling_timeout=30)


if __name__ == "__main__":  # запуск как модуль пакета: python -m app.bot
    main()
