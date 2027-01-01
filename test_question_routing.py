import unittest

from question_routing import (
    classify_question_kind,
    filter_similar_question_examples,
)


class QuestionRoutingTests(unittest.TestCase):
    def test_source_section_label_is_only_attached_to_reading_comprehension(self):
        from question_routing import should_attach_verbal_section_metadata

        self.assertTrue(should_attach_verbal_section_metadata({"subcategory": "reading_comprehension"}))
        for subtype in ("odd_one_out", "analogy", "sentence_completion", "contextual_error", "vocabulary_candidate", None):
            with self.subTest(subcategory=subtype):
                self.assertFalse(should_attach_verbal_section_metadata({"subcategory": subtype}))
        self.assertFalse(should_attach_verbal_section_metadata(None))

    def test_classifies_verbal_analogy_from_pair_structure(self):
        text = (
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "analogy")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_telegram_poll_screenshots_as_verbal_analogies(self):
        poll_result = (
            "كان : صار ⭐️\n"
            "Anonymous Quiz\n"
            "58%\n"
            "1.3K سيارة : طيارة ✓\n"
            "6%\n"
            "✕ 146 طباعة : تأليف\n"
            "8%\n"
            "204 نحو : كتابة\n"
            "28%\n"
            "662 حدث : زمان\n"
            "2,410 answered\n"
            "O 4.3K 11:12 PM"
        )
        quiz_post = (
            "ماء : ثلج 🟢\n"
            "اختبار سري\n"
            "فضة : ذهب\n"
            "خبز : دقيق\n"
            "تفاح : عصير\n"
            "مسمار : حديد\n"
            "أجاب 3,326 شخصًا\n"
            "5.1K 10:38 PM"
        )
        page_scan = (
            "١٢ صفحة : كتاب\\n"
            "أ) قرية : مدينة\\n"
            "ب) حديقة : زهور\\n"
            "ج) انكسار : انعكاس\\n"
            "د) شجاعة : قوة"
        )
        for text in (poll_result, quiz_post, page_scan):
            with self.subTest(text=text[:30]):
                result = classify_question_kind(text)
                self.assertEqual(result["category"], "verbal")
                self.assertEqual(result["subcategory"], "analogy")
                self.assertEqual(result["confidence"], "high")

    def test_classifies_reading_comprehension_before_generic_verbal(self):
        result = classify_question_kind("ماذا نستنتج من النص؟\nأ) الصبر\nب) العلم\nج) العمل")
        self.assertEqual(result["subcategory"], "reading_comprehension")

    def test_classifies_ihab_inference_from_numbered_paragraph_as_reading(self):
        # Actual Ihab verbal question 4224 on scan page 148.
        text = (
            "١٣. يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:\n"
            "أ) الاستغناء عن الطيران\n"
            "ب) الاستغناء عن الطيارين\n"
            "ج) تكريس الطيران\n"
            "د) تدريب الطيارين"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "reading_comprehension")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_relationship_phrase_as_reading_comprehension(self):
        text = (
            "في المدرسة نتعلم ثم نواجه الامتحانات، أما في الحياة فإننا "
            "نواجه الامتحانات وبعدها نتعلم الدروس.\n"
            "علاقة (أما في الحياة) بما قبلها:\n"
            "أ) نتيجة\nب) سبب\nج) تقسيم\nد) جزئية"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "reading_comprehension")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_sentence_completion_from_missing_blank(self):
        result = classify_question_kind("من جدّ وجد، ومن زرع .......\nأ) حصد\nب) نام\nج) سافر")
        self.assertEqual(result["subcategory"], "sentence_completion")

    def test_classifies_remainder_synonym_and_category_prompts_as_odd_one_out(self):
        examples = [
            (
                "الباقي ترادف\n"
                "أ) حماقة\nب) فظاظة\nج) قسوة\nد) غلظة"
            ),
            (
                "الباقي دول عربية\n"
                "أ) تركيا\nب) فلسطين\nج) العراق\nد) الأردن"
            ),
            (
                "الباقي أعمال أدبية قصة\n"
                "أ) مقال\nب) صحيفة\nج) رواية"
            ),
        ]
        for text in examples:
            with self.subTest(text=text):
                result = classify_question_kind(text)
                self.assertEqual(result["category"], "verbal")
                self.assertEqual(result["subcategory"], "odd_one_out")
                self.assertEqual(result["confidence"], "high")

    def test_remainder_wording_does_not_override_reading_or_bare_remaining_percentage(self):
        reading = classify_question_kind(
            "ما معنى نسبة ٣٠٪ الباقية في النص؟\n"
            "أ) نسبة ذائبة\nب) نسبة سلبية\nج) نسبة مهمة"
        )
        self.assertEqual(reading["subcategory"], "reading_comprehension")

        percentage = classify_question_kind(
            "نسبة ٣٠٪ الباقية:\n"
            "أ) ذائبة\nب) إيجابية\nج) سلبية"
        )
        self.assertNotEqual(percentage["subcategory"], "odd_one_out")

    def test_classifies_odd_one_out_from_explicit_instruction(self):
        result = classify_question_kind("اختر المفردة الشاذة:\nأ) كريم\nب) سخي\nج) جواد\nد) شجاع")
        self.assertEqual(result["subcategory"], "odd_one_out")

    def test_classifies_odd_one_out_from_shared_meaning_instruction(self):
        text = (
            "لا تشاركهم المعنى\n"
            "أ) حقل\n"
            "ب) سكة\n"
            "ج) درب\n"
            "د) جادة"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "odd_one_out")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_contextual_error_when_option_has_leading_waw(self):
        text = (
            "يلقى الشاعر كلمته العصماء فتحرك النفوس وتطرب الأسماع.\n"
            "أ) كلمته\nب) العصماء\nج) النفوس\nد) تطرب"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "contextual_error")

    def test_classifies_contextual_error_from_sentence_and_word_choices(self):
        result = classify_question_kind(
            "ظنونك السيئة سوف تقودك فأحسن الظن.\n"
            "أ) ظنونك\nب) سوف\nج) تقودك\nد) فأحسن"
        )
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "contextual_error")

    def test_classifies_ocean_sentence_completion_as_verbal_not_geometry(self):
        text = (
            "تهاجر الحيتان في ......... كبيرة وخاصة في موسم تكاثرها "
            "وتقطع ........ طويلة في المحيطات والبحار.\n"
            "أ) جماعات – عملاً\nب) أفواج – رحلة\n"
            "ج) أسراب – أسفاراً\nد) مجموعة – أزمنة"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "sentence_completion")

    def test_classifies_word_meaning_and_substitution_as_vocabulary(self):
        text = (
            "أي الكلمات الآتية يمكن أن نستبدل بها كلمة (الهمة)؟\n"
            "أ) الأمل\nب) النجاح\nج) العزيمة"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "vocabulary_candidate")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_synonym_question_as_vocabulary(self):
        result = classify_question_kind("ما مرادف كلمة الشجاعة؟\nأ) الجرأة\nب) الخوف")
        self.assertEqual(result["subcategory"], "vocabulary_candidate")

    def test_classifies_parenthesized_meaning_prompt_as_vocabulary(self):
        result = classify_question_kind(
            "معنى (تأزم):\nأ) تعقد\nب) تفكك"
        )
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "vocabulary_candidate")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_word_meaning_prompt_without_space_as_vocabulary(self):
        result = classify_question_kind(
            "معنى(تأزم):\nأ) تعقد\nب) تفكك"
        )
        self.assertEqual(result["subcategory"], "vocabulary_candidate")

    def test_text_anchored_meaning_question_stays_reading_comprehension(self):
        result = classify_question_kind(
            "ما معنى (لا تأبى عليك) حسب النص:\n"
            "أ) النفور منها\nب) التقرب منك"
        )
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "reading_comprehension")

    def test_word_prompt_that_says_it_indicates_meaning_is_vocabulary(self):
        result = classify_question_kind(
            "كلمة (تقلبات) تدل على:\nأ) المفاجأة\nب) التوقع"
        )
        self.assertEqual(result["subcategory"], "vocabulary_candidate")

    def test_explicit_vocabulary_marker_precedes_ocr_colon_pairs(self):
        text = (
            "معنى كلمة تأزم\n"
            "أ) تعقد\nب) تفكك\n"
            "أ - القسم : اللفظي\n"
            "ب - الإجابة : تم الالتزام بتعليمة عدم الحل"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "vocabulary_candidate")

    def test_explicit_reading_marker_precedes_ocr_colon_pairs(self):
        text = (
            "ما معنى لا تأبى عليك حسب النص\n"
            "أ) النفور منها\nب) التقرب منك\n"
            "أ - القسم : اللفظي\n"
            "ب - الإجابة : تم الالتزام بتعليمة عدم الحل"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "reading_comprehension")

    def test_temporal_decade_guidance_calculates_sixth_decade_of_seventh_century(self):
        from question_routing import temporal_decade_guidance

        question = (
            "معركة ذات الصواري كانت في:\n"
            "أ) الربع الثاني من القرن السابع\n"
            "ب) العقد السادس من القرن السابع\n"
            "ج) الربع الثالث من القرن السادس\n"
            "د) العقد الخامس من القرن السادس"
        )
        guidance = temporal_decade_guidance(question)

        self.assertIn("601 إلى 700", guidance)
        self.assertIn("651–660", guidance)
        self.assertIn("سنة 655", guidance)
        self.assertIn("لا تذكر نطاقًا يخالف السنة", guidance)

    def test_temporal_decade_guidance_is_not_added_to_regular_reading_questions(self):
        from question_routing import temporal_decade_guidance

        self.assertEqual(
            temporal_decade_guidance("الضمير في كلمة (قبلها) تعود على؟"),
            "",
        )

    def test_exact_passage_link_without_source_subtype_refines_unknown_type_to_reading(self):
        from question_routing import refine_question_kind_from_source_rows

        refined = refine_question_kind_from_source_rows(
            {"category": "verbal", "subcategory": "unknown", "confidence": "low"},
            [{
                "source_code": "ihab_verbal",
                "id": 5476,
                "passage_id": 259,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": None,
            }],
        )

        self.assertEqual(refined["category"], "verbal")
        self.assertEqual(refined["subcategory"], "reading_comprehension")
        self.assertEqual(refined["confidence"], "high")
        self.assertEqual(
            refined["reason"],
            "exact_source_question_linked_to_passage_without_subtype",
        )

    def test_explicit_source_vocabulary_subtype_wins_even_when_linked_to_passage(self):
        from question_routing import refine_question_kind_from_source_rows

        refined = refine_question_kind_from_source_rows(
            {"category": "verbal", "subcategory": "unknown", "confidence": "low"},
            [{
                "source_code": "ihab_verbal",
                "id": 7001,
                "passage_id": 300,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": "vocabulary_candidate",
            }],
        )

        self.assertEqual(refined["subcategory"], "vocabulary_candidate")
        self.assertEqual(refined["reason"], "exact_source_recorded_subcategory")

    def test_explicit_source_analogy_subtype_wins_even_when_linked_to_passage(self):
        from question_routing import refine_question_kind_from_source_rows

        refined = refine_question_kind_from_source_rows(
            {"category": "verbal", "subcategory": "unknown", "confidence": "low"},
            [{
                "source_code": "ihab_verbal",
                "id": 7002,
                "passage_id": 301,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": "analogy",
            }],
        )

        self.assertEqual(refined["subcategory"], "analogy")
        self.assertEqual(refined["reason"], "exact_source_recorded_subcategory")

    def test_exact_source_subtype_overrides_a_conflicting_lexical_guess(self):
        from question_routing import refine_question_kind_from_source_rows

        refined = refine_question_kind_from_source_rows(
            {"category": "verbal", "subcategory": "reading_comprehension", "confidence": "high"},
            [{
                "source_code": "ihab_verbal",
                "id": 7003,
                "passage_id": None,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": "contextual_error",
            }],
        )

        self.assertEqual(refined["subcategory"], "contextual_error")
        self.assertEqual(refined["reason"], "exact_source_recorded_subcategory")

    def test_similar_passage_example_does_not_refine_unknown_question_type(self):
        from question_routing import refine_question_kind_from_source_rows

        original = {
            "category": "verbal",
            "subcategory": "unknown",
            "confidence": "low",
        }
        refined = refine_question_kind_from_source_rows(
            original,
            [{
                "source_code": "ihab_verbal",
                "id": 5476,
                "passage_id": 259,
                "exact_stem_match": False,
                "exact_option_set_match": False,
            }],
        )

        self.assertEqual(refined, original)

    def test_passage_link_without_exact_option_match_does_not_become_reading(self):
        from question_routing import refine_question_kind_from_source_rows

        original = {
            "category": "verbal",
            "subcategory": "unknown",
            "confidence": "low",
        }
        refined = refine_question_kind_from_source_rows(
            original,
            [{
                "source_code": "ihab_verbal",
                "id": 5476,
                "passage_id": 259,
                "exact_stem_match": True,
                "exact_option_set_match": False,
            }],
        )

        self.assertEqual(refined, original)

    def test_explicit_question_subtype_is_not_changed_without_source_subtype(self):
        from question_routing import refine_question_kind_from_source_rows

        original = {
            "category": "verbal",
            "subcategory": "analogy",
            "confidence": "high",
        }
        refined = refine_question_kind_from_source_rows(
            original,
            [{
                "source_code": "ihab_verbal",
                "id": 5467,
                "passage_id": 259,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": None,
            }],
        )

        self.assertEqual(refined, original)

    def test_passageless_exact_ihab_question_does_not_become_reading(self):
        from question_routing import refine_question_kind_from_source_rows

        original = {
            "category": "verbal",
            "subcategory": "unknown",
            "confidence": "low",
        }
        refined = refine_question_kind_from_source_rows(
            original,
            [{
                "source_code": "ihab_verbal",
                "id": 5470,
                "passage_id": None,
                "exact_stem_match": True,
                "exact_option_set_match": True,
                "subcategory": None,
            }],
        )

        self.assertEqual(refined, original)

    def test_exact_supported_source_key_is_shown_with_caveat_for_short_unknown_stem(self):
        from question_routing import should_use_exact_source_key_without_invented_reason

        self.assertTrue(
            should_use_exact_source_key_without_invented_reason(
                {"category": "verbal", "subcategory": "unknown"},
                "مشرط\nأ) مشرط\nب) مقص\nج) سماعة\nد) مقعد",
                {
                    "status": "supported",
                    "answer_kind": "multiple_choice",
                    "label": "د",
                    "option_text": "مقعد",
                },
            )
        )

    def test_exact_short_stem_guard_does_not_override_known_vocabulary_type(self):
        from question_routing import should_use_exact_source_key_without_invented_reason

        self.assertFalse(
            should_use_exact_source_key_without_invented_reason(
                {"category": "verbal", "subcategory": "vocabulary_candidate"},
                "يتوضأ\nأ) يغتسل\nب) يتيمم\nج) يتطهر",
                {
                    "status": "supported",
                    "answer_kind": "multiple_choice",
                    "label": "ج",
                    "option_text": "يتطهر",
                },
            )
        )

    def test_exact_short_stem_guard_does_not_activate_without_supported_exact_answer(self):
        from question_routing import should_use_exact_source_key_without_invented_reason

        self.assertFalse(
            should_use_exact_source_key_without_invented_reason(
                {"category": "verbal", "subcategory": "unknown"},
                "دراجة\nأ) دراجة\nب) محرك\nج) عجلة\nد) نور",
                {"status": "conflict", "answer_kind": "multiple_choice"},
            )
        )

    def test_exact_short_stem_guard_does_not_activate_for_longer_instructional_stem(self):
        from question_routing import should_use_exact_source_key_without_invented_reason

        self.assertFalse(
            should_use_exact_source_key_without_invented_reason(
                {"category": "verbal", "subcategory": "unknown"},
                "اختر الكلمة التي لا تنتمي للمجموعة التالية:\n"
                "أ) سيارة\nب) حافلة\nج) قطار\nد) تفاحة",
                {
                    "status": "supported",
                    "answer_kind": "multiple_choice",
                    "label": "د",
                    "option_text": "تفاحة",
                },
            )
        )

    def test_classifies_question_wording_which_asks_what_is_different(self):
        text = (
            "أي الآتي مختلف ؟\n"
            "أ) متجدد\nب) متطور\nج) مقلد\nد) مبدع"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "odd_one_out")
        self.assertEqual(result["confidence"], "high")

    def test_classifies_explicit_remainder_special_wording_as_odd_one_out(self):
        text = (
            "الباقي خاص بالنساء ما عدا التاج للملوك، "
            "الباقي ترتيب لوصف اليوم ما عدا الأربعاء يوم محدد.\n"
            "أ) اليوم\nب) غداً\nج) الأربعاء"
        )
        result = classify_question_kind(text)
        self.assertEqual(result["category"], "verbal")
        self.assertEqual(result["subcategory"], "odd_one_out")
        self.assertEqual(result["confidence"], "high")

    def test_explicit_reading_context_keeps_exception_phrase_as_reading(self):
        result = classify_question_kind(
            "ما الذي يفهم من النص في الأمثلة الآتية ما عدا المثال الوارد في الفقرة؟\n"
            "أ) الصبر\nب) العمل\nج) العلم"
        )
        self.assertEqual(result["subcategory"], "reading_comprehension")

    def test_classifies_quantitative_geometry(self):
        result = classify_question_kind("احسب مساحة المثلث إذا كان طول القاعدة 8 والارتفاع 5.")
        self.assertEqual(result["category"], "quantitative")
        self.assertEqual(result["subcategory"], "geometry")

    def test_classifies_quantitative_data_analysis(self):
        result = classify_question_kind("يوضح الجدول البيانات التالية، أوجد المتوسط الحسابي.")
        self.assertEqual(result["category"], "quantitative")
        self.assertEqual(result["subcategory"], "data_analysis")

    def test_arabic_hamza_variants_do_not_break_subtype_markers(self):
        contextual = classify_question_kind(
            "الخطأ السياقي: حدد الكلمة التي لا تناسب معنى العبارة."
        )
        self.assertEqual(contextual["subcategory"], "contextual_error")

        reading = classify_question_kind(
            "استيعاب المقروء: ماذا نستنتج من القطعة؟"
        )
        self.assertEqual(reading["subcategory"], "reading_comprehension")

        data = classify_question_kind(
            "احسب الوسيط الإحصائي للقيم: ٢، ٤، ٦، ٨، ١٠."
        )
        self.assertEqual(data["category"], "quantitative")
        self.assertEqual(data["subcategory"], "data_analysis")

    def test_retrieval_keeps_only_three_same_subcategory_examples(self):
        rows = [
            {"id": 1, "category": "verbal", "subcategory": "analogy", "source_code": "ihab_verbal"},
            {"id": 2, "category": "verbal", "subcategory": "contextual_error", "source_code": "ihab_verbal"},
            {"id": 3, "category": "verbal", "subcategory": "analogy", "source_code": "ihab_verbal"},
            {"id": 4, "category": "quantitative", "subcategory": "analogy", "source_code": "einstein"},
            {"id": 5, "category": "verbal", "subcategory": "analogy", "source_code": "ihab_verbal"},
            {"id": 6, "category": "verbal", "subcategory": "analogy", "source_code": "ihab_verbal"},
        ]
        result = filter_similar_question_examples(
            rows,
            {"category": "verbal", "subcategory": "analogy"},
            limit=3,
        )
        self.assertEqual([row["id"] for row in result], [1, 3, 5])

    def test_retrieval_can_supply_eight_same_type_candidates_for_model_reranking(self):
        rows = [
            {"id": index, "category": "verbal", "subcategory": "analogy", "source_code": "ihab_verbal"}
            for index in range(1, 11)
        ]
        result = filter_similar_question_examples(
            rows,
            {"category": "verbal", "subcategory": "analogy", "confidence": "high"},
            limit=8,
        )
        self.assertEqual(len(result), 8)
        self.assertEqual([row["id"] for row in result], list(range(1, 9)))

    def test_retrieval_uses_unlabelled_same_category_rows_only_as_subtype_fallback(self):
        rows = [
            {"id": 1, "category": "verbal", "subcategory": "contextual_error", "source_code": "ihab_verbal"},
            {"id": 2, "category": "verbal", "subcategory": None, "source_code": "ihab_verbal"},
            {"id": 3, "category": None, "subcategory": None, "source_code": "ihab_verbal"},
            {"id": 4, "category": "quantitative", "subcategory": None, "source_code": "einstein"},
        ]
        result = filter_similar_question_examples(
            rows,
            {"category": "verbal", "subcategory": "analogy"},
        )
        self.assertEqual([row["id"] for row in result], [2, 3])

    def test_retrieval_does_not_mix_categories_when_classifier_is_uncertain(self):
        rows = [
            {"id": 1, "category": "verbal", "subcategory": "analogy"},
            {"id": 2, "category": "quantitative", "subcategory": "arithmetic"},
        ]
        self.assertEqual(
            filter_similar_question_examples(
                rows,
                {"category": None, "subcategory": None, "confidence": "low"},
            ),
            [],
        )
        self.assertEqual(
            filter_similar_question_examples(
                rows,
                {"category": "verbal", "subcategory": None, "confidence": "low"},
            ),
            [],
        )

    def test_retrieval_excludes_incomplete_and_review_flagged_examples(self):
        rows = [
            {"id": 1, "category": "verbal", "subcategory": "analogy"},
            {"id": 2, "category": "verbal", "subcategory": "analogy", "incomplete": True},
            {"id": 3, "category": "verbal", "subcategory": "analogy", "source_review_warning": "check"},
            {"id": 4, "category": "verbal", "subcategory": "analogy", "needs_image": True},
        ]
        result = filter_similar_question_examples(
            rows,
            {"category": "verbal", "subcategory": "analogy"},
        )
        self.assertEqual([row["id"] for row in result], [1])


if __name__ == "__main__":
    unittest.main()
