"""Совместимость: ``import rag`` из старых команд README.

Модуль перенесён в ``app/rag.py``; этот файл подменяет себя настоящим
модулем, поэтому поведение и состояние полностью совпадают.
"""

import sys

from app import rag as _module

sys.modules[__name__] = _module
