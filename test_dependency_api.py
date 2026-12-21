import inspect
import unittest

from google import genai
from google.genai import types
from telebot import TeleBot


class RuntimeDependencyApiTests(unittest.TestCase):
    def test_gemini_retry_and_timeout_options_are_supported(self):
        retry_options = types.HttpRetryOptions(
            attempts=2,
            initial_delay=0.3,
            max_delay=1.0,
            http_status_codes=[408, 500, 502, 503, 504, 529],
        )
        http_options = types.HttpOptions(
            timeout=45_000,
            retry_options=retry_options,
        )
        self.assertIsNotNone(http_options)
        self.assertTrue(callable(genai.Client(api_key="ci-placeholder").models.generate_content))

    def test_gemini_image_input_helper_is_available(self):
        part = types.Part.from_bytes(data=b"test", mime_type="image/jpeg")
        self.assertIsNotNone(part)

    def test_telegram_webhook_supports_secret_token(self):
        parameters = inspect.signature(TeleBot.set_webhook).parameters
        self.assertIn("secret_token", parameters)
        self.assertIn("max_connections", parameters)
        self.assertIn("allowed_updates", parameters)


if __name__ == "__main__":
    unittest.main(verbosity=2)
