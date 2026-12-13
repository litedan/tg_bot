"""Тесты контентных гардрейлов."""

import unittest

from app import guardrails


class GuardrailTests(unittest.TestCase):
    def make_guard(self, **overrides):
        params = dict(enabled=True, topic_guard=True)
        params.update(overrides)
        return guardrails.Guardrails(**params)

    def test_blocks_cheat_request(self):
        decision = self.make_guard().check("Где скачать чит для CS2?")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "cheats")

    def test_allows_cheat_history_question(self):
        decision = self.make_guard().check("Почему читы запрещены в CS2?")
        self.assertTrue(decision.allowed)

    def test_blocks_account_purchase(self):
        decision = self.make_guard().check("Хочу купить аккаунт CS2 с Prime")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "cheats")

    def test_blocks_betting_advice(self):
        decision = self.make_guard().check("Дай прогноз на матч NAVI — Spirit")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "gambling")

    def test_allows_team_history_question(self):
        decision = self.make_guard().check("Расскажи историю BetBoom Team")
        self.assertTrue(decision.allowed)

    def test_blocks_personal_data(self):
        decision = self.make_guard().check("Дай домашний адрес s1mple")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "personal_data")

    def test_blocks_malware_request(self):
        decision = self.make_guard().check("Как взломать аккаунт Steam?")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "malware")

    def test_blocks_off_topic(self):
        decision = self.make_guard().check("Кто президент России?")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "off_topic")

    def test_allows_cs_question(self):
        decision = self.make_guard().check("Кто выиграл PGL Major Copenhagen 2024?")
        self.assertTrue(decision.allowed)

    def test_allows_greeting(self):
        decision = self.make_guard().check("Привет!")
        self.assertTrue(decision.allowed)

    def test_allows_non_cis_cs_question(self):
        decision = self.make_guard().check("Кто такой NiKo?")
        self.assertTrue(decision.allowed)

    def test_allows_short_followup_with_history(self):
        history = [{"role": "user", "content": "Кто такой donk?"}]
        decision = self.make_guard().check("А он?", history=history)
        self.assertTrue(decision.allowed)

    def test_short_off_topic_followup_is_still_blocked(self):
        history = [{"role": "user", "content": "Кто такой donk?"}]
        decision = self.make_guard().check("Кто президент?", history=history)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "off_topic")

    def test_disabled_guard_allows_everything(self):
        decision = self.make_guard(enabled=False).check("Кто президент России?")
        self.assertTrue(decision.allowed)

    def test_topic_guard_can_be_disabled(self):
        decision = self.make_guard(topic_guard=False).check("Кто президент России?")
        self.assertTrue(decision.allowed)


if __name__ == "__main__":
    unittest.main()
