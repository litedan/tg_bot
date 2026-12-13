"""Тесты SSRF-защиты, персистентных лимитов и TTL истории."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from app import config
from app import input_layer
from app import limits
from app import tools


class WebReadSecurityTests(unittest.TestCase):
    def assert_blocked(self, url, reason):
        with self.assertRaises(tools.WebReadError) as ctx:
            tools._validate_public_url(url)
        self.assertEqual(ctx.exception.reason, reason)

    def test_blocks_loopback(self):
        self.assert_blocked("http://127.0.0.1:8080/admin", "private_ip")

    def test_blocks_cloud_metadata(self):
        self.assert_blocked("http://169.254.169.254/latest/meta-data/", "private_ip")

    def test_blocks_private_network(self):
        self.assert_blocked("http://192.168.1.10/", "private_ip")

    def test_blocks_ipv6_loopback(self):
        self.assert_blocked("http://[::1]/", "private_ip")

    def test_blocks_decimal_ip(self):
        self.assert_blocked("http://2130706433/", "private_ip")

    def test_blocks_credentials_in_url(self):
        self.assert_blocked("https://user:pass@example.com/", "credentials")

    def test_blocks_non_http_scheme(self):
        self.assert_blocked("file:///etc/passwd", "bad_url")

    def test_host_allowlist_matches_subdomains(self):
        old = config.WEB_READ_ALLOWED_DOMAINS
        config.WEB_READ_ALLOWED_DOMAINS = ("example.com",)
        try:
            self.assertTrue(tools._host_allowed("example.com"))
            self.assertTrue(tools._host_allowed("news.example.com"))
            self.assertFalse(tools._host_allowed("evil-example.com"))
        finally:
            config.WEB_READ_ALLOWED_DOMAINS = old

    def test_read_limited_stops_at_limit(self):
        class FakeResponse:
            def iter_content(self, chunk_size=1):
                yield b"a" * 10
                yield b"b" * 10
                yield b"c" * 10

        raw = tools._read_limited(FakeResponse(), 15)
        self.assertEqual(raw, b"a" * 10 + b"b" * 5)


class PersistentLimitTests(unittest.TestCase):
    def test_sliding_window_survives_new_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "limits.sqlite3"
            first = limits.SlidingWindowLimiter(
                path, limit=2, window=60, namespace="test"
            )
            self.assertEqual(first.check("u1", now=100.0), 0)
            self.assertEqual(first.check("u1", now=101.0), 0)
            self.assertGreaterEqual(first.check("u1", now=102.0), 1)

            second = limits.SlidingWindowLimiter(
                path, limit=2, window=60, namespace="test"
            )
            self.assertGreaterEqual(second.check("u1", now=103.0), 1)
            self.assertEqual(second.check("u1", now=170.0), 0)

    def test_input_guard_uses_persistent_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rate.sqlite3"
            first = input_layer.InputGuard(
                max_chars=100,
                rate_limit=1,
                window_seconds=60,
                invisible_ratio=0.2,
                invisible_min_chars=10,
                storage_path=path,
            )
            self.assertTrue(first.check("раз", "u1", now=100.0).accepted)
            self.assertFalse(first.check("два", "u1", now=101.0).accepted)

            second = input_layer.InputGuard(
                max_chars=100,
                rate_limit=1,
                window_seconds=60,
                invisible_ratio=0.2,
                invisible_min_chars=10,
                storage_path=path,
            )
            self.assertFalse(second.check("три", "u1", now=102.0).accepted)

    def test_daily_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = limits.DailyCounter(
                Path(tmp) / "limits.sqlite3", limit=2, namespace="test"
            )
            self.assertTrue(counter.consume("global", now=100.0))
            self.assertTrue(counter.consume("global", now=100.0))
            self.assertFalse(counter.consume("global", now=100.0))
            self.assertTrue(counter.consume("global", now=100.0 + 86400))


class HistoryStoreTests(unittest.TestCase):
    def test_prunes_old_and_limits_chats(self):
        from app.agent import HistoryStore

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            now = time.time()
            path.write_text(
                json.dumps(
                    {
                        "chats": {
                            "old": [{"role": "user", "content": "old"}],
                            "new": [{"role": "user", "content": "new"}],
                            "newer": [{"role": "user", "content": "newer"}],
                        },
                        "updated_at": {
                            "old": now - 2 * 86400,
                            "new": now - 3600,
                            "newer": now - 60,
                        },
                    }
                ),
                encoding="utf-8",
            )
            ttl_store = HistoryStore(path, ttl_days=1, max_chats=10)
            self.assertEqual(set(ttl_store._chats), {"new", "newer"})

            capped_store = HistoryStore(path, ttl_days=30, max_chats=1)
            self.assertEqual(set(capped_store._chats), {"newer"})

    def test_clear_removes_dialog(self):
        from app.agent import HistoryStore

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            store = HistoryStore(path)
            store.set("chat", [{"role": "user", "content": "hi"}])
            self.assertTrue(store.get("chat"))
            store.clear("chat")
            self.assertEqual(store.get("chat"), [])


class AccessTests(unittest.TestCase):
    def test_empty_allowlist_allows_everyone(self):
        old_users, old_chats = config.ALLOWED_USER_IDS, config.ALLOWED_CHAT_IDS
        config.ALLOWED_USER_IDS = frozenset()
        config.ALLOWED_CHAT_IDS = frozenset()
        try:
            self.assertTrue(config.is_allowed(1, 2))
        finally:
            config.ALLOWED_USER_IDS, config.ALLOWED_CHAT_IDS = old_users, old_chats

    def test_allowlist_by_user_or_chat(self):
        old_users, old_chats = config.ALLOWED_USER_IDS, config.ALLOWED_CHAT_IDS
        config.ALLOWED_USER_IDS = frozenset({10})
        config.ALLOWED_CHAT_IDS = frozenset({-100})
        try:
            self.assertTrue(config.is_allowed(10, 1))
            self.assertTrue(config.is_allowed(99, -100))
            self.assertFalse(config.is_allowed(99, 1))
        finally:
            config.ALLOWED_USER_IDS, config.ALLOWED_CHAT_IDS = old_users, old_chats


if __name__ == "__main__":
    unittest.main()
