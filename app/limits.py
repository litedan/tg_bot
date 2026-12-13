"""Персистентные лимиты: скользящее окно и дневные счётчики в SQLite.

Нужны, чтобы лимиты не сбрасывались при перезапуске процесса и были общими
для нескольких экземпляров бота, использующих один файл состояния.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from datetime import date, timedelta
from pathlib import Path


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


class SlidingWindowLimiter:
    """Не больше ``limit`` событий на ключ за ``window`` секунд."""

    def __init__(
        self,
        path: str | Path,
        *,
        limit: int,
        window: float,
        namespace: str = "default",
    ):
        self.path = Path(path)
        self.limit = max(1, int(limit))
        self.window = max(1.0, float(window))
        self.namespace = str(namespace)
        self._lock = threading.Lock()
        _ensure_parent(self.path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path), timeout=10.0)

    def _init_db(self) -> None:
        with self._lock:
            con = self._connect()
            try:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS rate_events ("
                    "namespace TEXT NOT NULL, key TEXT NOT NULL, ts REAL NOT NULL)"
                )
                con.execute(
                    "CREATE INDEX IF NOT EXISTS idx_rate_events_lookup "
                    "ON rate_events (namespace, key, ts)"
                )
                con.commit()
            finally:
                con.close()

    def check(self, key: str, now: float | None = None) -> int:
        """Возвращает 0, если событие разрешено; иначе — сколько секунд ждать."""
        current = time.time() if now is None else float(now)
        cutoff = current - self.window
        key = str(key)

        with self._lock:
            con = self._connect()
            try:
                con.execute("DELETE FROM rate_events WHERE ts < ?", (cutoff,))
                row = con.execute(
                    "SELECT COUNT(*), MIN(ts) FROM rate_events "
                    "WHERE namespace = ? AND key = ? AND ts >= ?",
                    (self.namespace, key, cutoff),
                ).fetchone()
                count = int(row[0] or 0)
                if count >= self.limit:
                    oldest = float(row[1] or current)
                    wait = self.window - (current - oldest)
                    con.commit()
                    return max(1, math.ceil(wait))
                con.execute(
                    "INSERT INTO rate_events (namespace, key, ts) VALUES (?, ?, ?)",
                    (self.namespace, key, current),
                )
                con.commit()
                return 0
            finally:
                con.close()


class DailyCounter:
    """Дневной лимит на ключ. ``limit <= 0`` отключает ограничение."""

    def __init__(
        self,
        path: str | Path,
        *,
        limit: int,
        namespace: str = "default",
    ):
        self.path = Path(path)
        self.limit = int(limit)
        self.namespace = str(namespace)
        self._lock = threading.Lock()
        if self.limit > 0:
            _ensure_parent(self.path)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)

    def _init_db(self) -> None:
        with self._lock:
            con = self._connect()
            try:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS daily_counters ("
                    "namespace TEXT NOT NULL, day TEXT NOT NULL, key TEXT NOT NULL, "
                    "count INTEGER NOT NULL, PRIMARY KEY (namespace, day, key))"
                )
                con.commit()
            finally:
                con.close()

    @staticmethod
    def _day(now: float | None) -> str:
        stamp = time.time() if now is None else float(now)
        return date.fromtimestamp(stamp).isoformat()

    def consume(
        self,
        key: str = "global",
        *,
        amount: int = 1,
        now: float | None = None,
    ) -> bool:
        """Списывает ``amount`` из дневного лимита. True — операция разрешена."""
        if self.limit <= 0:
            return True

        key = str(key)
        day = self._day(now)
        amount = max(1, int(amount))
        stale_day = (date.fromisoformat(day) - timedelta(days=31)).isoformat()

        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                con.execute(
                    "DELETE FROM daily_counters WHERE namespace = ? AND day < ?",
                    (self.namespace, stale_day),
                )
                row = con.execute(
                    "SELECT count FROM daily_counters "
                    "WHERE namespace = ? AND day = ? AND key = ?",
                    (self.namespace, day, key),
                ).fetchone()
                current = int(row[0]) if row else 0
                if current + amount > self.limit:
                    con.execute("ROLLBACK")
                    return False
                con.execute(
                    "INSERT INTO daily_counters (namespace, day, key, count) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(namespace, day, key) "
                    "DO UPDATE SET count = count + excluded.count",
                    (self.namespace, day, key, amount),
                )
                con.execute("COMMIT")
                return True
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                con.close()
