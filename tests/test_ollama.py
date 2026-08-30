import io
import json
import os
import unittest
from unittest.mock import patch

from bridge.ai import create_backend_from_environment
from bridge.ai.ollama import OllamaBackend
from bridge.ai.ollama import DEFAULT_MODEL, DEFAULT_OLLAMA_URL


class FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class OllamaBackendTests(unittest.TestCase):
    def test_environment_can_select_ollama(self):
        with patch.dict(
            os.environ, {"WARBAND_AI_BACKEND": "ollama"}, clear=True
        ):
            backend = create_backend_from_environment()

        self.assertIsInstance(backend, OllamaBackend)
        self.assertEqual(backend.model, DEFAULT_MODEL)
        self.assertEqual(backend.base_url, DEFAULT_OLLAMA_URL)

    def test_environment_configures_model_and_url(self):
        environment = {
            "WARBAND_AI_BACKEND": "ollama",
            "WARBAND_AI_MODEL": "custom-model",
            "WARBAND_AI_OLLAMA_URL": "http://ollama.test:9999/",
        }
        with patch.dict(os.environ, environment, clear=True):
            backend = create_backend_from_environment()

        self.assertIsInstance(backend, OllamaBackend)
        self.assertEqual(backend.model, "custom-model")
        self.assertEqual(backend.base_url, "http://ollama.test:9999")

    @patch("bridge.ai.ollama.urlopen")
    def test_generate_uses_non_streaming_ollama_request(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(
            json.dumps({"response": "  You may speak.  "}).encode("utf-8")
        )
        backend = OllamaBackend(
            model="test-model",
            base_url="http://ollama.test:11434/",
            timeout=3.0,
        )

        result = backend.generate("Stay in character.")

        self.assertEqual(result, "You may speak.")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://ollama.test:11434/api/generate")
        self.assertEqual(mock_urlopen.call_args.kwargs["timeout"], 3.0)
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "test-model",
                "prompt": "Stay in character.",
                "stream": False,
            },
        )

    @patch("bridge.ai.ollama.urlopen")
    def test_generate_rejects_missing_response_text(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(b'{"done": true}')

        with self.assertRaisesRegex(ValueError, "did not contain generated text"):
            OllamaBackend().generate("Prompt")


if __name__ == "__main__":
    unittest.main()
