"""Совместимость: ``import tools`` из старых команд README.

Модуль перенесён в ``app/tools.py``; этот файл подменяет себя настоящим
модулем, поэтому поведение и состояние полностью совпадают.
"""

import sys

from app import tools as _module

sys.modules[__name__] = _module
