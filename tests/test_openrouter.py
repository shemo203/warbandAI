import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from bridge.ai import create_backend_from_environment
from bridge.ai.openrouter import DEFAULT_MODEL
from bridge.ai.openrouter import OPENROUTER_ENDPOINT, OpenRouterBackend


class FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class OpenRouterBackendTests(unittest.TestCase):
    def test_environment_defaults_to_openrouter(self):
        with patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True
        ):
            backend = create_backend_from_environment()

        self.assertIsInstance(backend, OpenRouterBackend)
        self.assertEqual(backend.api_key, "test-key")
        self.assertEqual(backend.model, DEFAULT_MODEL)

    def test_environment_overrides_openrouter_model(self):
        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-key",
                "WARBAND_AI_MODEL": "deepseek/deepseek-v4-flash-0731",
            },
            clear=True,
        ):
            backend = create_backend_from_environment()

        self.assertEqual(backend.model, "deepseek/deepseek-v4-flash-0731")

    @patch("bridge.ai.openrouter.urlopen")
    def test_successful_response(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": "  You may speak freely.  "}}
                    ]
                }
            ).encode("utf-8")
        )
        backend = OpenRouterBackend(
            api_key="secret-key",
            model="test/model",
            timeout=3.0,
        )

        result = backend.generate("Stay in character.")

        self.assertEqual(result, "You may speak freely.")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, OPENROUTER_ENDPOINT)
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(mock_urlopen.call_args.kwargs["timeout"], 3.0)
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "test/model",
                "messages": [{"role": "user", "content": "Stay in character."}],
                "max_tokens": 60,
                "temperature": 0.8,
                "stream": False,
            },
        )

    @patch("bridge.ai.openrouter.urlopen")
    def test_missing_api_key(self, mock_urlopen):
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY is not set"):
            OpenRouterBackend(api_key="").generate("Prompt")

        mock_urlopen.assert_not_called()

    @patch("bridge.ai.openrouter.urlopen")
    def test_http_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            OPENROUTER_ENDPOINT,
            401,
            "Unauthorized",
            hdrs=None,
            fp=FakeHTTPResponse(b'{"error":"invalid API key"}'),
        )

        with self.assertRaisesRegex(
            RuntimeError, 'OpenRouter HTTP 401: .*invalid API key'
        ):
            OpenRouterBackend(api_key="bad-key").generate("Prompt")

    @patch("bridge.ai.openrouter.urlopen")
    def test_malformed_response(self, mock_urlopen):
        mock_urlopen.return_value = FakeHTTPResponse(b'{"choices": []}')

        with self.assertRaisesRegex(ValueError, "did not contain generated text"):
            OpenRouterBackend(api_key="test-key").generate("Prompt")


if __name__ == "__main__":
    unittest.main()
