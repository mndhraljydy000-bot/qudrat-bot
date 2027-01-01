import unittest
from pathlib import Path
from types import SimpleNamespace

from bot_runtime import (
    sanitize_telegram_html,
    normalize_math_output_for_telegram,
    should_respond_to_message,
    should_redirect_group_message,
    strip_telegram_html,
    strip_bot_mention,
    strip_target_bot_command,
    verify_webhook_secret,
    is_valid_webhook_secret,
    generate_with_model_fallback,
    telegram_error_summary,
    build_question_ocr_prompt,
    build_quantitative_focus_ocr_prompt,
    select_photo_question_text,
    split_numbered_question_blocks,
    _question_marker,
    _requested_question_numbers,
)

ALLOWED = ("gadrat_990", "m0m0mpoq")


def message(
    chat_type="private",
    username=None,
    text=None,
    caption=None,
    reply_to_message=None,
    from_user=None,
):
    return SimpleNamespace(
        chat=SimpleNamespace(type=chat_type, username=username),
        text=text,
        caption=caption,
        reply_to_message=reply_to_message,
        from_user=from_user,
    )


class TelegramRuntimeTests(unittest.TestCase):
    def test_render_http_port_starts_before_telegram_webhook_setup(self):
        source = Path(__file__).with_name("bot.py").read_text(encoding="utf-8")
        startup = source.split('if __name__ == "__main__":', 1)[1]

        self.assertIn("apihelper.CONNECT_TIMEOUT = 10", source)
        self.assertIn("apihelper.READ_TIMEOUT = 15", source)
        self.assertIn("def configure_telegram_webhook():", source)
        self.assertIn("target=configure_telegram_webhook", startup)
        self.assertLess(startup.index("threading.Thread"), startup.index("serve(app"))
        self.assertNotIn("bot.get_me()", startup)
        self.assertNotIn("bot.remove_webhook()", source)

    def test_answer_prompt_standardizes_quant_and_requires_verbal_option_decision(self):
        source = Path(__file__).with_name("bot.py").read_text(encoding="utf-8")
        self.assertIn("وحّد تنسيق جميع أسئلة الكمي", source)
        self.assertIn("لا تتوقف عند ذكر علاقة الزوج الأصلي", source)
        self.assertIn("إذا كان خيار واحد فقط يطابق العلاقة بوضوح", source)
        self.assertIn("لا تمتنع لمجرد غياب سجل الخيار من القاعدة", source)
        self.assertIn("source_material_to_product", source)
        self.assertIn("natural_maturation_or_dehydration", source)
        self.assertIn("requesting one schema-correction retry", source)
        self.assertIn("should_retry_structured_analogy_answer", source)
        self.assertIn("وصف العلاقة عام أو غير محدد بما يكفي للمقارنة", source)
        self.assertIn("family=material_to_derived_result", source)
        self.assertIn("mechanism=source_material_to_product", source)
        self.assertIn("الماء مادة المصدر والثلج ناتج مشتق منها", source)
        self.assertIn("بلح : تمر وعنب : زبيب", source)
        self.assertIn("لا تعمم ذلك على كل تحول", source)
        self.assertIn("في أسئلة استيعاب المقروء فقط", source)
        self.assertIn("في جميع الأنواع اللفظية الأخرى لا تذكر اسم القسم أو رقمه", source)
        self.assertIn("question_kind=question_kind", source)

    def test_verbal_prompt_requires_directional_inference_and_full_option_comparison(self):
        source = Path(__file__).with_name("bot.py").read_text(encoding="utf-8")
        self.assertIn("لا تكتب (العلاقة: غير مسجلة) وتنتهي", source)
        self.assertIn("صفحة : كتاب", source)
        self.assertIn("حكمًا صريحًا (يطابق) أو (لا يطابق)", source)
        self.assertIn("إذا كان خيار واحد فقط يطابق العلاقة بوضوح", source)
        self.assertIn("لا تمتنع لمجرد غياب سجل الخيار من القاعدة", source)

    def test_question_ocr_prompt_preserves_geometry_labels_without_solving(self):
        prompt = build_question_ocr_prompt("حل السؤال")
        self.assertIn("وصف معطيات الرسم", prompt)
        self.assertIn("الحرف الأوسط هو رأس الزاوية", prompt)
        self.assertIn("الزاوية أ ج ب = ص", prompt)
        self.assertIn("طول أ ب = 16 سم", prompt)
        self.assertIn("لا تحل السؤال", prompt)

    def test_question_ocr_prompt_preserves_verbal_analogy_choices_line_by_line(self):
        prompt = build_question_ocr_prompt()
        self.assertIn("سؤال تناظر لفظي", prompt)
        self.assertIn("كل خيار في سطر مستقل", prompt)
        self.assertIn("موزعة على عمودين أو أكثر", prompt)
        self.assertIn("بحرفه لا بموقع العمود", prompt)
        self.assertIn("مرتبة حسب حروفها الأصلية", prompt)
        self.assertIn("احتفظ بحرفه واكتب بعده [غير واضح]", prompt)
        self.assertIn("لا تحذف خيارًا", prompt)
        self.assertIn("نسب التصويت", prompt)
        self.assertIn("علامات الصح والخطأ", prompt)
        self.assertIn("لا تلحقها بنص الزوج أو الخيار", prompt)

    def test_question_ocr_prompt_separates_numbered_questions(self):
        prompt = build_question_ocr_prompt()
        self.assertIn("كتلة مستقلة", prompt)
        self.assertIn("السؤال رقم 10", prompt)
        self.assertIn("لا تضع نص السؤال التالي ضمن خيارات السؤال السابق", prompt)

    def test_photo_question_selection_keeps_question_ten_separate_from_eleven(self):
        ocr = (
            "القلوب .... السرائر\n"
            "اختر إجابة واحدة\n"
            "التناظر اللفظي\n"
            "تعليمات القسم\n"
            "10\nنوم : راحة\nأ) تعب : مدرسة\nب) اختبار : فشل\nج) صوم : جوع\nد) حرب : جيش\n"
            "11\nريال : دينار\nأ) سفينة : مسافر\nب) باب : مفتاح"
        )
        selected = select_photo_question_text(ocr, "حل السؤال رقم 10 فقط")
        self.assertEqual(selected["status"], "selected")
        self.assertEqual(selected["selected_numbers"], [10])
        self.assertIn("نوم : راحة", selected["text"])
        self.assertIn("التناظر اللفظي", selected["text"])
        self.assertNotIn("ريال : دينار", selected["text"])
        self.assertNotIn("القلوب", selected["text"])

    def test_photo_question_selection_asks_when_multiple_questions_are_unspecified(self):
        ocr = "التناظر اللفظي\n10\nنوم : راحة\nأ) خيار\n11\nريال : دينار\nأ) خيار"
        selected = select_photo_question_text(ocr, "وش الإجابة؟")
        self.assertEqual(selected["status"], "ambiguous")
        self.assertEqual(selected["visible_numbers"], [10, 11])

    def test_photo_question_selection_keeps_all_numbered_questions_separate(self):
        ocr = "التناظر اللفظي\n10\nنوم : راحة\nأ) خيار 1\n11\nريال : دينار\nأ) خيار 2"
        selected = select_photo_question_text(ocr, "حل جميع الأسئلة الواضحة في الصورة")
        self.assertEqual(selected["status"], "all")
        self.assertIn("السؤال رقم 10", selected["text"])
        self.assertIn("السؤال رقم 11", selected["text"])
        self.assertLess(selected["text"].index("السؤال رقم 10"), selected["text"].index("السؤال رقم 11"))

    def test_photo_question_selection_supports_arabic_digits_and_multiple_targets(self):
        ocr = "التناظر اللفظي\n١٠\nنوم : راحة\nأ) خيار\n١١\nريال : دينار\nأ) خيار"
        selected = select_photo_question_text(ocr, "حل السؤالين ١٠ و ١١")
        self.assertEqual(selected["status"], "selected")
        self.assertEqual(selected["selected_numbers"], [10, 11])
        self.assertIn("نوم : راحة", selected["text"])
        self.assertIn("ريال : دينار", selected["text"])

    def test_photo_question_selection_reports_a_missing_requested_number(self):
        ocr = "التناظر اللفظي\n10\nنوم : راحة\nأ) خيار\n11\nريال : دينار\nأ) خيار"
        selected = select_photo_question_text(ocr, "اشرح السؤال رقم 12")
        self.assertEqual(selected["status"], "not_found")
        self.assertEqual(selected["missing_numbers"], [12])

    def test_photo_question_split_does_not_treat_score_decimals_as_question_numbers(self):
        ocr = "الدرجات: 1.00/--\n10\nنوم : راحة\nالدرجات: 1.00/--\n11\nريال : دينار"
        self.assertEqual(
            [item["number"] for item in split_numbered_question_blocks(ocr)],
            [10, 11],
        )

    def test_numbered_question_marker_accepts_parenthesized_ocr_label(self):
        self.assertEqual(_question_marker("(السؤال رقم 10)"), (10, ""))
        self.assertEqual(_question_marker("（السؤال رقم ١١）"), (11, ""))

    def test_numbered_question_marker_accepts_markdown_bold_ocr_label(self):
        self.assertEqual(_question_marker("**(السؤال رقم 10)**"), (10, ""))
        self.assertEqual(_question_marker("**السؤال رقم ١١**"), (11, ""))

    def test_photo_question_selection_collapses_repeated_bold_number_markers(self):
        ocr = (
            "**(السؤال رقم 1)**\n"
            "**1. أسد: شبل**\n"
            "أ) خروف: كبش\nب) دجاجة: كتكوت\n"
            "**(السؤال رقم 2)**\n"
            "**2. غني: فقر**\n"
            "أ) كرم: جود\nب) ربح: خسارة"
        )
        selected = select_photo_question_text(ocr, "حل جميع الأسئلة الواضحة")
        self.assertEqual(selected["status"], "all")
        self.assertEqual(selected["visible_numbers"], [1, 2])
        self.assertEqual(
            [block["number"] for block in selected["question_blocks"]],
            [1, 2],
        )
        self.assertIn("أسد: شبل", selected["question_blocks"][0]["text"])
        self.assertIn("غني: فقر", selected["question_blocks"][1]["text"])

    def test_numbered_question_selection_ignores_negated_question_mentions(self):
        instruction = "حل السؤال رقم 10 فقط، لا تحل السؤال 11 حتى لو كان ظاهرًا"
        self.assertEqual(_requested_question_numbers(instruction), [10])
        selected = select_photo_question_text(
            "التناظر اللفظي\n(السؤال رقم 9)\nسياق سابق\n"
            "(السؤال رقم 10)\nنوم : راحة\nأ) خيار أ\nب) خيار ب\n"
            "(السؤال رقم 11)\nريال : دينار\nأ) خيار ج",
            instruction,
        )
        self.assertEqual(selected["status"], "selected")
        self.assertEqual(selected["selected_numbers"], [10])
        self.assertNotIn("ريال : دينار", selected["text"])
        self.assertNotIn("السؤال رقم 9", selected["text"])

    def test_numbered_question_selection_ignores_question_that_should_be_skipped(self):
        instruction = "اشرح السؤال رقم 11 فقط، وتجاهل السؤال 10"
        self.assertEqual(_requested_question_numbers(instruction), [11])
        selected = select_photo_question_text(
            "(عنوان القسم)\nالتناظر اللفظي\nالتعليمات\n"
            "(السؤال رقم 9)\nنص السؤال السابق\n"
            "(السؤال رقم 10)\nنوم : راحة\nأ) خيار\n"
            "(السؤال رقم 11)\nريال : دينار\nأ) خيار",
            instruction,
        )
        self.assertEqual(selected["selected_numbers"], [11])
        self.assertNotIn("نوم : راحة", selected["text"])

    def test_numbered_question_selection_preserves_explicit_two_question_request(self):
        self.assertEqual(
            _requested_question_numbers("حل السؤالين 10 و 11"),
            [10, 11],
        )

    def test_question_ocr_prompt_includes_caption(self):
        self.assertIn("تعليق الطالب: اشرح", build_question_ocr_prompt("اشرح"))

    def test_focused_ocr_prompts_request_structure_without_answering(self):
        triangle = build_quantitative_focus_ocr_prompt("triangle_similarity")
        self.assertIn("رؤوسه بالترتيب", triangle)
        self.assertIn("الأضلاع المتناظرة", triangle)
        self.assertIn("مطابقة طرفي الضلع", triangle)
        self.assertIn("لا ترتب الأضلاع حسب أطوالها", triangle)
        self.assertIn("لا تحلها", triangle)
        algebra = build_quantitative_focus_ocr_prompt("algebraic_chain_ratio")
        self.assertIn("سلسلة المساواة", algebra)
        self.assertIn("خيارات هذا السؤال فقط", algebra)
        self.assertNotIn("اختر الإجابة", algebra)

    def test_telegram_error_summary_includes_api_code_and_short_description(self):
        error = SimpleNamespace(
            error_code=400,
            description="Bad Request: can't parse entities",
        )
        summary = telegram_error_summary(error)
        self.assertIn("code=400", summary)
        self.assertIn("can't parse entities", summary)
        self.assertLessEqual(len(summary), 220)

    def test_telegram_error_summary_does_not_print_raw_exception_message(self):
        error = RuntimeError("private student message should not be logged")
        summary = telegram_error_summary(error)
        self.assertEqual(summary, "RuntimeError")
        self.assertNotIn("private student message", summary)

    def test_telegram_error_summary_redacts_bot_token_shape(self):
        token = "1234567890:" + ("A" * 35)
        error = SimpleNamespace(error_code=401, description=f"bad token {token}")
        summary = telegram_error_summary(error)
        self.assertNotIn(token, summary)
        self.assertIn("[redacted]", summary)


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

    def test_private_chat_is_never_an_answering_location(self):
        self.assertFalse(should_respond_to_message(message(), "qudrat_bot", 99, ALLOWED))

    def test_primary_group_requires_exact_bot_mention(self):
        self.assertTrue(
            should_respond_to_message(
                message("supergroup", "gadrat_990", text="حل @Qudrat_Bot"),
                "qudrat_bot", 99, ALLOWED,
            )
        )
        self.assertFalse(
            should_respond_to_message(
                message("supergroup", "gadrat_990", text="حل @other_bot"),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_test_group_is_allowed_to_answer_when_mentioned(self):
        msg = message("supergroup", "m0m0mpoq", caption="سؤال @qudrat_bot")
        self.assertTrue(should_respond_to_message(msg, "qudrat_bot", 99, ALLOWED))
        self.assertFalse(
            should_redirect_group_message(
                msg, "qudrat_bot", 99, "gadrat_990", ALLOWED
            )
        )

    def test_test_group_allows_reply_to_bot(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=99, is_bot=True, username="qudrat_bot")
        )
        msg = message("supergroup", "m0m0mpoq", text="اشرح", reply_to_message=replied)
        self.assertTrue(should_respond_to_message(msg, "qudrat_bot", 99, ALLOWED))

    def test_only_configured_qa_bot_can_send_in_test_group(self):
        qa_sender = SimpleNamespace(
            id=501,
            is_bot=True,
            username="qudrat_qa_test_bot",
        )
        msg = message(
            "supergroup",
            "m0m0mpoq",
            text="/ask@QudratHelpr_bot حرب : رجال",
            from_user=qa_sender,
        )
        self.assertTrue(
            should_respond_to_message(
                msg,
                "QudratHelpr_bot",
                99,
                ALLOWED,
                "qudrat_qa_test_bot",
                "m0m0mpoq",
            )
        )

    def test_unknown_qa_bot_is_rejected(self):
        msg = message(
            "supergroup",
            "m0m0mpoq",
            text="/ask@QudratHelpr_bot حرب : رجال",
            from_user=SimpleNamespace(is_bot=True, username="other_test_bot"),
        )
        self.assertFalse(
            should_respond_to_message(
                msg, "QudratHelpr_bot", 99, ALLOWED,
                "qudrat_qa_test_bot", "m0m0mpoq",
            )
        )

    def test_qa_bot_is_rejected_outside_test_group(self):
        msg = message(
            "supergroup",
            "gadrat_990",
            text="/ask@QudratHelpr_bot حرب : رجال",
            from_user=SimpleNamespace(is_bot=True, username="qudrat_qa_test_bot"),
        )
        self.assertFalse(
            should_respond_to_message(
                msg, "QudratHelpr_bot", 99, ALLOWED,
                "qudrat_qa_test_bot", "m0m0mpoq",
            )
        )

    def test_bot_message_is_not_authorized_without_explicit_qa_config(self):
        msg = message(
            "supergroup",
            "m0m0mpoq",
            text="/ask@QudratHelpr_bot حرب : رجال",
            from_user=SimpleNamespace(is_bot=True, username="qudrat_qa_test_bot"),
        )
        self.assertFalse(
            should_respond_to_message(msg, "QudratHelpr_bot", 99, ALLOWED)
        )

    def test_bot_messages_are_never_redirected_to_other_groups(self):
        msg = message(
            "supergroup",
            "another_group",
            text="/ask@QudratHelpr_bot حرب : رجال",
            from_user=SimpleNamespace(is_bot=True, username="qudrat_qa_test_bot"),
        )
        self.assertFalse(
            should_redirect_group_message(
                msg, "QudratHelpr_bot", 99, "gadrat_990", ALLOWED
            )
        )

    def test_target_bot_command_prefix_is_removed_only_for_exact_bot(self):
        self.assertEqual(
            strip_target_bot_command(
                "/ask@QudratHelpr_bot حرب : رجال",
                "QudratHelpr_bot",
            ),
            "حرب : رجال",
        )
        self.assertEqual(
            strip_target_bot_command(
                "/ask@OtherBot حرب : رجال",
                "QudratHelpr_bot",
            ),
            "/ask@OtherBot حرب : رجال",
        )

    def test_mentions_in_any_other_group_redirect_to_primary(self):
        msg = message("group", "another_group", text="@qudrat_bot ساعدني")
        self.assertFalse(should_respond_to_message(msg, "qudrat_bot", 99, ALLOWED))
        self.assertTrue(
            should_redirect_group_message(
                msg, "qudrat_bot", 99, "gadrat_990", ALLOWED
            )
        )

    def test_reply_to_bot_in_other_group_redirects_to_primary(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=99, is_bot=True, username="qudrat_bot")
        )
        msg = message("supergroup", "another_group", text="اشرح", reply_to_message=replied)
        self.assertFalse(should_respond_to_message(msg, "qudrat_bot", 99, ALLOWED))
        self.assertTrue(
            should_redirect_group_message(
                msg, "qudrat_bot", 99, "gadrat_990", ALLOWED
            )
        )

    def test_private_chat_is_not_group_redirect_target(self):
        msg = message("private", None, text="@qudrat_bot ساعدني")
        self.assertFalse(
            should_redirect_group_message(msg, "qudrat_bot", 99, "gadrat_990")
        )

    def test_primary_group_is_not_redirected(self):
        msg = message("supergroup", "gadrat_990", text="@qudrat_bot حل")
        self.assertFalse(
            should_redirect_group_message(
                msg, "qudrat_bot", 99, "gadrat_990", ALLOWED
            )
        )

    def test_mention_must_not_be_embedded_in_another_word(self):
        msg = message("supergroup", "gadrat_990", text="abc@qudrat_bot")
        self.assertFalse(should_respond_to_message(msg, "qudrat_bot", 99, ALLOWED))

    def test_other_group_is_denied_even_when_bot_is_mentioned(self):
        self.assertFalse(
            should_respond_to_message(
                message("supergroup", "another_group", text="@qudrat_bot حل"),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_group_without_public_username_is_denied(self):
        self.assertFalse(
            should_respond_to_message(
                message("group", None, text="@qudrat_bot حل"),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_reply_to_this_bot_is_allowed_only_in_approved_group(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=99, is_bot=True, username="qudrat_bot")
        )
        self.assertTrue(
            should_respond_to_message(
                message("supergroup", "gadrat_990", text="اشرح أكثر", reply_to_message=replied),
                "qudrat_bot", 99, ALLOWED,
            )
        )
        self.assertFalse(
            should_respond_to_message(
                message("supergroup", "another_group", text="اشرح أكثر", reply_to_message=replied),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_reply_to_other_bot_is_ignored(self):
        replied = SimpleNamespace(
            from_user=SimpleNamespace(id=100, is_bot=True, username="other_bot")
        )
        self.assertFalse(
            should_respond_to_message(
                message("supergroup", "gadrat_990", text="اشرح أكثر", reply_to_message=replied),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_channel_messages_are_ignored(self):
        self.assertFalse(
            should_respond_to_message(
                message("channel", "gadrat_990", text="@qudrat_bot"),
                "qudrat_bot", 99, ALLOWED,
            )
        )

    def test_strip_bot_mention_keeps_the_actual_question(self):
        self.assertEqual(
            strip_bot_mention("حل 7 ضرب 7 @QudratHelpr_bot", "QudratHelpr_bot"),
            "حل 7 ضرب 7",
        )

    def test_strip_bot_mention_returns_empty_for_a_bare_mention(self):
        self.assertEqual(
            strip_bot_mention("@QudratHelpr_bot", "QudratHelpr_bot"),
            "",
        )

    def test_strip_bot_mention_does_not_remove_other_or_embedded_mentions(self):
        self.assertEqual(
            strip_bot_mention("abc@QudratHelpr_bot @other_bot", "QudratHelpr_bot"),
            "abc@QudratHelpr_bot @other_bot",
        )

    def test_html_sanitizer_keeps_allowed_tags_and_removes_attributes(self):
        result = sanitize_telegram_html(
            '<b class="bad">مرحبا</b><a href="https://bad.example">رابط</a>'
        )
        self.assertEqual(result, "<b>مرحبا</b>رابط")
        self.assertNotIn("href", result)
        self.assertNotIn("class=", result)

    def test_answer_and_reason_headings_keep_a_blank_line_after_sanitizing(self):
        text = (
            "البر : صلة الرحم\n"
            "الإجابة: أ) قتال : مبارزة\n"
            "سبب الاختيار: المبارزة نوع من القتال."
        )
        rendered = sanitize_telegram_html(text)
        self.assertIn("\n\nالإجابة:", rendered)
        self.assertIn("\n\nسبب الاختيار:", rendered)
        self.assertEqual(sanitize_telegram_html(rendered), rendered)
        self.assertIn("\n\nسبب الاختيار:", strip_telegram_html(rendered))

    def test_inline_reason_heading_is_moved_to_its_own_paragraph(self):
        rendered = sanitize_telegram_html(
            "الإجابة: أ) قتال : مبارزة    سبب الاختيار: علاقة النوع."
        )
        self.assertIn(
            "الإجابة: أ) قتال : مبارزة\n\nسبب الاختيار: علاقة النوع.",
            rendered,
        )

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


    def test_latex_fractions_are_converted_to_readable_telegram_text(self):
        result = normalize_math_output_for_telegram(
            r"بما أن $\frac{٨ \times ١}{٢ \times ٤} = \frac{٨}{٨}$"
        )
        self.assertIn("(٨ × ١) ÷ (٢ × ٤)", result)
        self.assertIn("(٨) ÷ (٨)", result)
        self.assertNotIn(r"\frac", result)
        self.assertNotIn("$", result)

    def test_pre_fraction_columns_keep_spacing_and_line_breaks(self):
        source = "النسب:\n<pre> 16     24\n──── = ────\n 24     36</pre>\nانتهى."
        result = normalize_math_output_for_telegram(source)
        self.assertIn("<pre> 16     24\n──── = ────\n 24     36</pre>", result)
        self.assertIn("النسب:", result)
        self.assertIn("انتهى.", result)

    def test_telegram_html_sanitizer_preserves_fraction_pre_whitespace(self):
        source = "<pre>  ٨\n────\n  ٢</pre>"
        self.assertEqual(sanitize_telegram_html(source), source)

    def test_latex_text_and_bold_wrappers_are_unwrapped(self):
        result = normalize_math_output_for_telegram(
            r"\mathbf{٨} \times \text{س} \div \mathrm{٢}"
        )
        self.assertEqual(result, "٨ × س ÷ ٢")


class FakeGeminiServerError(Exception):
    def __init__(self, code):
        super().__init__(f"server error {code}")
        self.code = code


class FakeGeminiModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, *, model, contents, config=None):
        self.calls.append((model, contents, config))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class GeminiModelFallbackTests(unittest.TestCase):
    def test_generation_config_is_passed_to_primary_and_fallback(self):
        expected = object()
        config = object()
        models = FakeGeminiModels([FakeGeminiServerError(503), expected])

        response, used_model = generate_with_model_fallback(
            models,
            "prompt",
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite-fallback",
            FakeGeminiServerError,
            generation_config=config,
        )

        self.assertIs(response, expected)
        self.assertEqual(used_model, "gemini-3.5-flash-lite-fallback")
        self.assertEqual([call[2] for call in models.calls], [config, config])

    def test_primary_success_does_not_call_fallback(self):
        expected = object()
        models = FakeGeminiModels([expected])

        response, used_model = generate_with_model_fallback(
            models, "prompt", "gemini-3.6-flash", "gemini-3.8-flash",
            FakeGeminiServerError,
        )

        self.assertIs(response, expected)
        self.assertEqual(used_model, "gemini-3.6-flash")
        self.assertEqual([call[0] for call in models.calls], ["gemini-3.6-flash"])

    def test_transient_primary_error_uses_fallback_once(self):
        expected = object()
        models = FakeGeminiModels([FakeGeminiServerError(503), expected])

        response, used_model = generate_with_model_fallback(
            models, "prompt", "gemini-3.6-flash", "gemini-3.8-flash",
            FakeGeminiServerError,
        )

        self.assertIs(response, expected)
        self.assertEqual(used_model, "gemini-3.8-flash")
        self.assertEqual(
            [call[0] for call in models.calls],
            ["gemini-3.6-flash", "gemini-3.8-flash"],
        )

    def test_primary_429_uses_fallback_and_cools_the_primary_key(self):
        class FakeGeminiClientError(Exception):
            def __init__(self, code):
                super().__init__(f"client error {code}")
                self.code = code

        expected = object()
        models = FakeGeminiModels([FakeGeminiClientError(429), expected])
        cooldowns = []

        response, used_model = generate_with_model_fallback(
            models,
            "prompt",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            FakeGeminiServerError,
            client_error_type=FakeGeminiClientError,
            on_primary_quota=lambda: cooldowns.append(("key-a", 60)),
        )

        self.assertIs(response, expected)
        self.assertEqual(used_model, "gemini-3.5-flash-lite")
        self.assertEqual(cooldowns, [("key-a", 60)])
        self.assertEqual(
            [call[0] for call in models.calls],
            ["gemini-3.6-flash", "gemini-3.5-flash-lite"],
        )

    def test_non_quota_client_error_does_not_use_fallback(self):
        class FakeGeminiClientError(Exception):
            def __init__(self, code):
                super().__init__(f"client error {code}")
                self.code = code

        models = FakeGeminiModels([FakeGeminiClientError(400)])
        with self.assertRaises(FakeGeminiClientError):
            generate_with_model_fallback(
                models,
                "prompt",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                FakeGeminiServerError,
                client_error_type=FakeGeminiClientError,
            )
        self.assertEqual([call[0] for call in models.calls], ["gemini-3.6-flash"])

    def test_fallback_429_propagates_after_primary_key_was_cooled(self):
        class FakeGeminiClientError(Exception):
            def __init__(self, code):
                super().__init__(f"client error {code}")
                self.code = code

        models = FakeGeminiModels([
            FakeGeminiClientError(429),
            FakeGeminiClientError(429),
        ])
        cooldowns = []
        with self.assertRaises(FakeGeminiClientError):
            generate_with_model_fallback(
                models,
                "prompt",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                FakeGeminiServerError,
                client_error_type=FakeGeminiClientError,
                on_primary_quota=lambda: cooldowns.append(60),
            )
        self.assertEqual(cooldowns, [60])
        self.assertEqual(len(models.calls), 2)

    def test_non_transient_primary_error_does_not_use_fallback(self):
        models = FakeGeminiModels([FakeGeminiServerError(400)])

        with self.assertRaises(FakeGeminiServerError):
            generate_with_model_fallback(
                models, "prompt", "gemini-3.6-flash", "gemini-3.8-flash",
                FakeGeminiServerError,
            )

        self.assertEqual([call[0] for call in models.calls], ["gemini-3.6-flash"])

    def test_fallback_error_propagates_to_existing_error_handler(self):
        models = FakeGeminiModels([
            FakeGeminiServerError(503),
            FakeGeminiServerError(502),
        ])

        with self.assertRaises(FakeGeminiServerError) as raised:
            generate_with_model_fallback(
                models, "prompt", "gemini-3.6-flash", "gemini-3.8-flash",
                FakeGeminiServerError,
            )

        self.assertEqual(raised.exception.code, 502)
        self.assertEqual(len(models.calls), 2)

    def test_same_or_empty_fallback_disables_second_call(self):
        for fallback in ("", "gemini-3.6-flash"):
            models = FakeGeminiModels([FakeGeminiServerError(503)])
            with self.assertRaises(FakeGeminiServerError):
                generate_with_model_fallback(
                    models, "prompt", "gemini-3.6-flash", fallback,
                    FakeGeminiServerError,
                )
            self.assertEqual(len(models.calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
