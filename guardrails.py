"""Совместимость: ``import guardrails`` из старых команд README.

Модуль перенесён в ``app/guardrails.py``; этот файл подменяет себя настоящим
модулем, поэтому поведение и состояние полностью совпадают.
"""

import sys

from app import guardrails as _module

sys.modules[__name__] = _module
