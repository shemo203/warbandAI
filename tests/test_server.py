import json
import threading
import unittest
from unittest.mock import Mock
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from bridge.ai import AIBackend
from bridge.ai.openrouter import OpenRouterBackend
from bridge.server import build_dialogue_prompt, create_server
from bridge.server import FALLBACK_DIALOGUE, describe_relation


class BridgeServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = Mock(spec=AIBackend)
        cls.server = create_server(port=0, backend=cls.backend)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post_dialogue(self, relation="5"):
        request = Request(
            f"{self.base_url}/dialogue",
            data=urlencode(
                {"npc": "1", "npcname": "Firentis", "relation": relation}
            ).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        return urlopen(request)

    def test_health_and_dialogue(self):
        with urlopen(f"{self.base_url}/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})

        self.backend.generate.reset_mock(side_effect=True)
        self.backend.generate.return_value = "You have my attention."
        with self.post_dialogue() as response:
            self.assertEqual(response.headers.get_content_type(), "text/plain")
            self.assertEqual(response.read().decode("utf-8"), "You have my attention.")

        prompt = self.backend.generate.call_args.args[0]
        self.assertIn("You are Firentis", prompt)
        self.assertIn("somewhat favorable", prompt)

    def test_ai_failure_returns_safe_fallback(self):
        self.backend.generate.reset_mock(side_effect=True)
        self.backend.generate.side_effect = RuntimeError("AI backend is unavailable")

        with self.assertLogs("warband_ai.bridge", level="ERROR") as logs:
            with self.post_dialogue() as response:
                self.assertEqual(response.read().decode("utf-8"), FALLBACK_DIALOGUE)

        self.assertIn("AI backend is unavailable", "\n".join(logs.output))

    def test_missing_openrouter_key_returns_safe_fallback(self):
        original_backend = self.server.ai_backend
        self.server.ai_backend = OpenRouterBackend(api_key="")
        try:
            with self.assertLogs("warband_ai.bridge", level="ERROR") as logs:
                with self.post_dialogue() as response:
                    self.assertEqual(response.read().decode("utf-8"), FALLBACK_DIALOGUE)
        finally:
            self.server.ai_backend = original_backend

        self.assertIn("OPENROUTER_API_KEY is not set", "\n".join(logs.output))

    def test_relation_descriptions(self):
        expected = {
            -50: "hostile",
            -20: "strongly dislikes you",
            -1: "distrustful",
            0: "neutral",
            1: "somewhat favorable",
            20: "friendly",
            50: "highly favorable",
        }
        for relation, description in expected.items():
            with self.subTest(relation=relation):
                self.assertEqual(describe_relation(relation), description)

    def test_dialogue_prompt_requires_short_spoken_response(self):
        prompt = build_dialogue_prompt("Firentis", 0)

        self.assertIn("spoken dialogue only", prompt)
        self.assertIn("1 or 2 short sentences", prompt)
        self.assertIn("no more than 35 words", prompt)
        self.assertIn("narration, internal thoughts, markdown", prompt)
        self.assertIn("character-name prefix", prompt)
        self.assertIn("AI, prompts, games, stats, or numeric relations", prompt)


if __name__ == "__main__":
    unittest.main()
