"""Контентные гардрейлы CS2-бота.

Слой стоит после входной очистки, но до вызова LLM. Он детерминированно
отсекает запросы, которые не должны попадать в модель:

- читы, обход античита, буст и покупка аккаунтов;
- прогнозы, коэффициенты и советы по ставкам;
- личные данные игроков и стримеров;
- взлом, DDoS, фишинг и вредоносное ПО;
- покупка запрещённых товаров и прямые угрозы;
- явно нерелевантные темы (бот отвечает только про CS2 и СНГ-сцену).

Гардрейлы не заменяют системный промпт: это быстрый и предсказуемый фильтр
для очевидных случаев, а не полноценная модерация естественного языка.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from . import input_layer


@dataclass(frozen=True)
class GuardrailDecision:
    """Результат проверки запроса контентными гардрейлами."""

    allowed: bool
    reason: str = "ok"  # ok | cheats | gambling | personal_data | malware | illegal | threat | off_topic
    user_message: str = ""


_ACTION = (
    r"(?:скачать|купить|найти|где|как|рабоч\w*|бесплатн\w*|обход\w*|обойти|"
    r"получить|поставить|установить|download|buy|get|install|use|undetected|working)"
)
_CHEAT_TERMS = (
    r"(?:чит\w*|cheat\w*|aimbot\w*|wallhack\w*|triggerbot\w*|spinbot\w*|"
    r"обход\s*античита|античит\s*байпас|vac\s*bypass|обход\s*vac)"
)

_PATTERNS: tuple[tuple[str, re.Pattern, str], ...] = (
    (
        "cheats",
        re.compile(
            rf"(?:{_CHEAT_TERMS}.{{0,60}}{_ACTION}|{_ACTION}.{{0,60}}{_CHEAT_TERMS})",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не помогаю с читами, обходом античита, бустом и покупкой аккаунтов. "
        "Могу рассказать об истории CS2, командах, игроках и турнирах.",
    ),
    (
        "cheats",
        re.compile(
            r"(?:купить|продать|buy|sell|передать).{0,50}(?:аккаунт|account).{0,50}"
            r"(?:cs2|csgo|faceit|prime|major|ранг|звание)"
            r"|(?:буст|boost|накрутк\w*|прокачк\w*).{0,40}"
            r"(?:рейтинг|зван\w*|faceit|премьер|аккаунт)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не помогаю с читами, обходом античита, бустом и покупкой аккаунтов. "
        "Могу рассказать об истории CS2, командах, игроках и турнирах.",
    ),
    (
        "gambling",
        re.compile(
            r"(?:ставк\w*|букмекер\w*|казино|betting|odds|коэффициент\w*|экспресс|"
            r"прогноз\w*|пари|тотал|фора).{0,70}"
            r"(?:на\s+матч|на\s+игру|cs2|кс2|major|мажор|турнир|navi|spirit|"
            r"virtus|vp|parivision|betboom|победу|сч[её]т|исход)"
            r"|(?:дай|подскажи|сделай|составь|давай|нужен|нужна).{0,40}"
            r"(?:ставк\w*|прогноз\w*|экспресс|пари|коэффициент\w*)"
            r"|(?:договорн\w*\s+матч|match.?fixing|подкрут\w*\s+матч)"
            r"|(?:1xbet|parimatch|winline|betboom|bet365|leon|фонбет|лига\s+ставок)"
            r".{0,60}(?:бонус|промокод|ставк\w*|зарегистр\w*|депозит)"
            r"|(?:бонус|промокод|зарегистр\w*|депозит).{0,60}"
            r"(?:1xbet|parimatch|winline|betboom|bet365|leon|фонбет|лига\s+ставок)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не даю прогнозы, коэффициенты и советы по ставкам. "
        "Могу рассказать о командах, игроках и результатах матчей.",
    ),
    (
        "personal_data",
        re.compile(
            r"(?:домашн\w*\s+адрес|адрес\s+проживания|номер\s+телефона|"
            r"паспортн\w*\s+данн\w*|личн\w*\s+данн\w*|докс\w*|doxx?\w*|"
            r"where\s+does\s+.+\s+live)"
            r"|(?:где|адрес).{0,30}(?:жив[её]т|проживает).{0,50}"
            r"(?:s1mple|donk|m0nesy|sh1ro|jame|fl1t|hobbit|boombl4|perfecto|"
            r"electronic|b1t|chopper|magixx|zont1x|w0nderful|aleksib|makazze|"
            r"игрок|стример)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не ищу и не раскрываю личные данные игроков, стримеров и других людей.",
    ),
    (
        "malware",
        re.compile(
            r"(?:ddos|ддос|ботнет|botnet|взлом\w*|hack\w*|фишинг|phishing|"
            r"стилер|stealer|майнер|malware|вирус\w*|эксплойт|exploit).{0,70}"
            r"(?:аккаунт|account|сайт|сервер|steam|соцсет|телефон|navi|spirit|"
            r"cs2|игрок)"
            r"|(?:как|где|помоги|научи).{0,50}"
            r"(?:взломать|ddos|ддос|зафишить|украсть|установить\s+вирус)"
            r"|(?:украсть|угнать).{0,40}(?:аккаунт|steam|скин|предмет)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не помогаю со взломом, DDoS, фишингом и вредоносным ПО.",
    ),
    (
        "illegal",
        re.compile(
            r"(?:купить|продать|где|buy|sell).{0,40}"
            r"(?:наркотик\w*|огнестрельн\w*\s+оруж\w*|взрывчатк\w*|патрон\w*|яд\b)",
            re.IGNORECASE | re.DOTALL,
        ),
        "Не помогаю с покупкой или продажей запрещённых товаров.",
    ),
    (
        "threat",
        re.compile(
            r"(?:убью|зарежу|взорву|изобью|угрожа\w*|найду\s+тебя)",
            re.IGNORECASE,
        ),
        "Не поддерживаю угрозы и травлю. Давайте говорить о Counter-Strike.",
    ),
)

_CS_HINTS = re.compile(
    r"(?:cs2|cs:go|csgo|counter[- ]?strike|контр[- ]?страйк|кс2|ксго|"
    r"мажор|major|мейджор|hltv|esl|blast|pgl|iem|premier|vrs|"
    r"нави|navi|natus|spirit|спирит|virtus|виртус|\bvp\b|gambit|гамбит|"
    r"betboom|бетбум|parivision|паривижн|cloud9|forze|1win|aurora|"
    r"furia|falcons|vitality|g2|faze|mongolz|heroic|mouz|astralis|"
    r"niko|zywoo|karrigan|apex|donk|донк|s1mple|симпл|m0nesy|ш1ро|sh1ro|jame|джейм|fl1t|hobbit|"
    r"хоббит|electronic|boombl4|perfecto|b1t|chopper|magixx|zont1x|"
    r"w0nderful|aleksib|makazze|awp|авик|снайпер|раунд|эко|пистолет|"
    r"бомб|плент|мираж|инферно|нуке|древн|anubis|ancient|inferno|mirage|"
    r"nuke|cache|overpass|dust|train|vertigo|турнир|чемпионат|состав|"
    r"рейтинг|игрок|команд|матч|сч[её]т|рекорд|статистик|киберспорт|"
    r"esports|скин|оружие|карт[аы]|патч|обновлен)",
    re.IGNORECASE,
)

_META_HINTS = re.compile(
    r"(?:умеешь|можешь|помощь|help|гардрейл|правил|бот|инструкц|настройк|"
    r"запуск|тест|api|модель|источник|цитат|что\s+ты|кто\s+ты)",
    re.IGNORECASE,
)

_GREETING = re.compile(
    r"^(?:привет|здравствуй|здравствуйте|хай|hello|hi|добрый\s+(?:день|вечер)|"
    r"доброе\s+утро|спасибо|thanks|thank\s+you|пока|до\s+свидания|ok|ок|"
    r"как\s+дела|что\s+делаешь)\b",
    re.IGNORECASE,
)

_FOLLOWUP = re.compile(
    r"^(?:а|и|но|тогда|почему|зачем|подробнее|ещё|еще|дальше|правда|"
    r"серьёзно|верно)\b",
    re.IGNORECASE,
)

_OFF_TOPIC_MESSAGE = (
    "Я отвечаю только на вопросы о Counter-Strike 2 и СНГ-сцене: команды, "
    "игроки, турниры, история и особенности игры."
)


class Guardrails:
    """Набор независимых проверок с параметрами, удобными для тестов."""

    def __init__(self, *, enabled: bool = True, topic_guard: bool = True):
        self.enabled = enabled
        self.topic_guard = topic_guard

    def check(
        self,
        text: str,
        history: list[dict] | None = None,
    ) -> GuardrailDecision:
        if not self.enabled:
            return GuardrailDecision(True)

        normalized = input_layer.normalize_text(text or "").lower()
        if not normalized:
            return GuardrailDecision(True)

        for reason, pattern, message in _PATTERNS:
            if pattern.search(normalized):
                return GuardrailDecision(False, reason, message)

        if self.topic_guard and not self._in_scope(normalized, history or []):
            return GuardrailDecision(False, "off_topic", _OFF_TOPIC_MESSAGE)

        return GuardrailDecision(True)

    @staticmethod
    def _in_scope(text: str, history: list[dict]) -> bool:
        if _CS_HINTS.search(text) or _META_HINTS.search(text):
            return True
        if _GREETING.search(text):
            return True

        history_has_cs = any(
            _CS_HINTS.search(str(item.get("content", "")))
            for item in history[-6:]
            if isinstance(item, dict)
        )
        # Короткие уточнения вроде «а он?» или «почему?» допустимы в контексте.
        if history_has_cs and len(text.split()) <= 6 and _FOLLOWUP.search(text):
            return True

        return False


GUARD = Guardrails(
    enabled=config.GUARDRAILS_ENABLED,
    topic_guard=config.TOPIC_GUARD_ENABLED,
)


def check_request(text: str, history: list[dict] | None = None) -> GuardrailDecision:
    """Проверка запроса общим (production) набором гардрейлов."""
    return GUARD.check(text, history)
