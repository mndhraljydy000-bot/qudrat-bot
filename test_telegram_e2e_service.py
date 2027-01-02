"""Unit tests for the isolated Telegram QA runner."""
from __future__ import annotations

import base64
import hashlib
import unittest
from unittest.mock import patch

from scripts import telegram_e2e_service as qa


PNG_BYTES = b"\x89PNG\r\n\x1a\nqa-fixture-bytes"


class TelegramPhotoUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reply = {
            "message_id": 502,
            "from": {"username": "QudratHelpr_bot"},
            "text": "تم استلام الاختبار",
        }

    def test_binary_photo_is_uploaded_without_changing_its_bytes(self) -> None:
        encoded = base64.b64encode(PNG_BYTES).decode("ascii")
        with (
            patch.object(qa, "telegram_api", return_value={"message_id": 501}) as api,
            patch.object(qa, "find_reply", return_value=self.reply),
        ):
            result = qa.run_one_case({
                "id": "photo-byte-integrity",
                "photo_base64": encoded,
                "mime_type": "image/png",
                "filename": "source-page.png",
                "caption": "اختبار الصورة الأصلية",
            })

        api.assert_called_once()
        method, data = api.call_args.args
        self.assertEqual(method, "sendPhoto")
        self.assertEqual(data["chat_id"], f"@{qa.GROUP}")
        self.assertEqual(data["caption"], f"/ask@{qa.TARGET_BOT} اختبار الصورة الأصلية")
        uploaded = api.call_args.kwargs["files"]["photo"]
        self.assertEqual(uploaded[0], "source-page.png")
        self.assertEqual(uploaded[1], PNG_BYTES)
        self.assertEqual(uploaded[2], "image/png")
        self.assertEqual(result["status"], "replied")
        self.assertEqual(result["sent_message_id"], 501)
        self.assertEqual(result["answer_message_id"], 502)
        self.assertEqual(result["photo_size_bytes"], len(PNG_BYTES))
        self.assertEqual(result["photo_sha256"], hashlib.sha256(PNG_BYTES).hexdigest())

    def test_private_photo_environment_variable_uploads_exact_bytes(self) -> None:
        encoded = base64.b64encode(PNG_BYTES).decode("ascii")
        with (
            patch.dict(qa.os.environ, {"TELEGRAM_QA_PHOTO_PAGE_1_B64": encoded}),
            patch.object(qa, "telegram_api", return_value={"message_id": 701}) as api,
            patch.object(qa, "find_reply", return_value=self.reply),
        ):
            result = qa.run_one_case({
                "id": "private-photo-env",
                "photo_env_var": "TELEGRAM_QA_PHOTO_PAGE_1_B64",
                "mime_type": "image/png",
                "caption": "private QA image",
            })

        uploaded = api.call_args.kwargs["files"]["photo"]
        self.assertEqual(uploaded[1], PNG_BYTES)
        self.assertEqual(result["photo_sha256"], hashlib.sha256(PNG_BYTES).hexdigest())

    def test_photo_environment_variable_cannot_reference_secrets(self) -> None:
        with patch.object(qa, "telegram_api") as api:
            with self.assertRaisesRegex(ValueError, "TELEGRAM_QA_PHOTO_ prefix"):
                qa.run_one_case({
                    "id": "secret-env-guard",
                    "photo_env_var": "TELEGRAM_QA_BOT_TOKEN",
                    "mime_type": "image/png",
                })
        api.assert_not_called()

    def test_invalid_base64_is_rejected_before_telegram_send(self) -> None:
        with patch.object(qa, "telegram_api") as api:
            with self.assertRaisesRegex(ValueError, "not valid base64"):
                qa.run_one_case({
                    "id": "invalid-base64",
                    "photo_base64": "not*base64",
                    "mime_type": "image/png",
                })
        api.assert_not_called()

    def test_mime_type_must_match_the_uploaded_file_signature(self) -> None:
        encoded = base64.b64encode(PNG_BYTES).decode("ascii")
        with patch.object(qa, "telegram_api") as api:
            with self.assertRaisesRegex(ValueError, "do not match mime_type"):
                qa.run_one_case({
                    "id": "wrong-mime",
                    "photo_base64": encoded,
                    "mime_type": "image/jpeg",
                })
        api.assert_not_called()

    def test_expected_sha256_mismatch_is_rejected_before_telegram_send(self) -> None:
        encoded = base64.b64encode(PNG_BYTES).decode("ascii")
        with (
            patch.dict(qa.os.environ, {"TELEGRAM_QA_PHOTO_HASH_GUARD_B64": encoded}),
            patch.object(qa, "telegram_api") as api,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256 does not match expected source"):
                qa.run_one_case({
                    "id": "hash-guard",
                    "photo_env_var": "TELEGRAM_QA_PHOTO_HASH_GUARD_B64",
                    "mime_type": "image/png",
                    "expected_sha256": "0" * 64,
                })
        api.assert_not_called()

    def test_text_only_cases_keep_the_existing_send_message_path(self) -> None:
        with (
            patch.object(qa, "telegram_api", return_value={"message_id": 601}) as api,
            patch.object(qa, "find_reply", return_value=self.reply),
        ):
            result = qa.run_one_case({"id": "text-regression", "text": "اختبار نصي"})

        method, data = api.call_args.args
        self.assertEqual(method, "sendMessage")
        self.assertEqual(data["text"], f"/ask@{qa.TARGET_BOT} اختبار نصي")
        self.assertNotIn("files", api.call_args.kwargs)
        self.assertEqual(result["status"], "replied")

    def test_exactly_one_input_mode_is_required(self) -> None:
        with patch.object(qa, "telegram_api") as api:
            with self.assertRaisesRegex(ValueError, "exactly one"):
                qa.run_one_case({
                    "id": "ambiguous-input",
                    "text": "نص",
                    "photo_base64": base64.b64encode(PNG_BYTES).decode("ascii"),
                })
        api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
