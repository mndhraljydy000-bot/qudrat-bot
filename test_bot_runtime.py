import unittest
from types import SimpleNamespace

from bot_runtime import (
    sanitize_telegram_html,
    should_respond_to_message,
    strip_telegram_html,
    verify_webhook_secret,
    is_valid_webhook_secret,
)


def message(
    chat_type="private",
    text=None,
    caption=None,
    reply_to_message=None,
):
    return SimpleNamespace(
        chat=SimpleNamespace(type=chat_type),
        text=text,
        caption=caption,
        reply_to_message=reply_to_message,
    )


class TelegramRuntimeTests(unittest.TestCase):
    def test_webhook_secret_requires_strong_url_safe_value(self):
        self.assertTrue(is_valid_webhook_secret("a" * 32))
        self.assertTrue(is_valid_webhook_secret("A_b-9" * 12))
        self.assertFalse(is_valid_webhook_secret("short"))
        self.assertFalse(is_valid_webhook_secret("a" * 257))
        self.assertFalse(is_valid_webhook_secret("a" * 31 + "/"))

    def test_webhook_secret_comparison_is_exact_and_safe(self):
        self.assertTrue(verify_webhook_secret("safe_token_123", "safe_token_123"))
        self.assertFalse(verify_webhook_secret("wrong", "safe_token_123"))
        self.assertFalse(verify_webhook_secret("غير صالح", "safe_token_123"))
        self.assertFalse(verify_webhook_secret("anything", ""))

    def test_private_message_is_always_accepted(self):
        self.assertTrue(should_respond_to_message(message(), "qudrat_bot", 99))

    def test_group_requires_exact_bot_mention(self):
        self.assertTrue(
            should_respond_to_message(
                message("group", text="ممكن تساعدني يا @Qudrat_Bot؟"),
                "qudrat_bot",
                99,
            )
        )
        self.assertFalse(
            should_respond_to_message(
                message("group", text="ممكن تساعدني يا @other_bot؟"),
                "qudrat_bot",
                99,
            )
        )

    def test_group_photo_caption_mention_is_accepted(self):
        self.assertTrue(
            should_respond_to_message(
                message("supergroup", caption="حل السؤال @qudrat_bot"),
                "qudrat_bot",
                99,
            )
        )

    def test_group_reply_to_this_bot_is_accepted(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=99, is_bot=True, username="qudrat_bot")
        )
        self.assertTrue(
            should_respond_to_message(
                message("supergroup", text="اشرح أكثر", reply_to_message=replied),
                "qudrat_bot",
                99,
            )
        )

    def test_group_reply_to_other_bot_is_ignored(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=100, is_bot=True, username="other_bot")
        )
        self.assertFalse(
            should_respond_to_message(
                message("group", text="اشرح أكثر", reply_to_message=replied),
                "qudrat_bot",
                99,
            )
        )

    def test_group_without_username_can_still_accept_reply(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=99, is_bot=True, username="qudrat_bot")
        )
        self.assertTrue(
            should_respond_to_message(
                message("group", reply_to_message=replied),
                None,
                99,
            )
        )

    def test_channel_messages_are_ignored(self):
        self.assertFalse(
            should_respond_to_message(
                message("channel", text="@qudrat_bot"),
                "qudrat_bot",
                99,
            )
        )

    def test_html_sanitizer_keeps_allowed_tags_and_removes_attributes(self):
        result = sanitize_telegram_html(
            '<b class="bad">مرحبا</b><a href="https://bad.example">رابط</a>'
        )
        self.assertEqual(result, "<b>مرحبا</b>رابط")
        self.assertNotIn("href", result)
        self.assertNotIn("class=", result)

    def test_html_sanitizer_escapes_untrusted_text(self):
        result = sanitize_telegram_html("2 < 3 & 4 > 1")
        self.assertEqual(result, "2 &lt; 3 &amp; 4 &gt; 1")

    def test_html_sanitizer_closes_unbalanced_tags(self):
        result = sanitize_telegram_html("<b><i>نص</b>")
        self.assertEqual(result, "<b><i>نص</i></b>")

    def test_html_sanitizer_truncates_by_utf16_units_and_closes_tags(self):
        result = sanitize_telegram_html("<b>" + ("س" * 20) + "😀tail</b>", 21)
        self.assertTrue(result.startswith("<b>"))
        self.assertTrue(result.endswith("</b>"))
        text_part = result.removeprefix("<b>").removesuffix("</b>")
        self.assertLessEqual(len(text_part.replace("…", "").encode("utf-16-le")) // 2, 21)
        self.assertIn("…", result)
        self.assertNotIn("tail", result)

    def test_plain_text_fallback_strips_formatting(self):
        self.assertEqual(strip_telegram_html("<b>إجابة</b> &amp; شرح"), "إجابة & شرح")


if __name__ == "__main__":
    unittest.main(verbosity=2)
