"""CLI-точка входа агента: ``python agent.py "вопрос"``.

Реализация живёт в пакете ``app`` (``app/agent.py``); здесь только запуск,
чтобы команды из README продолжали работать без изменений.
"""

from app.agent import main

if __name__ == "__main__":
    main()
