import unittest

from scripts.gemini_live_eval import (
    detect_answer,
    make_prompt,
    make_retrieval_query,
    requires_source_page_image,
)


class GeminiLiveEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.options = ["الخيار الأول", "الخيار الثاني", "الخيار الثالث", "الخيار الرابع"]

    def test_detects_final_answer_marker_after_explanation(self):
        response = (
            "قد يبدو الخيار أ مناسبًا في البداية. "
            "بعد تطبيق القاعدة، الإجابة الصحيحة هي الخيار (ج)."
        )
        self.assertEqual(detect_answer(response, self.options), 2)

    def test_detects_arabic_answer_label_with_colon(self):
        self.assertEqual(
            detect_answer("الإجابة النهائية: ب) الخيار الثاني", self.options),
            1,
        )

    def test_detects_answer_marker_with_copula_and_colon(self):
        self.assertEqual(
            detect_answer("الإجابة الصحيحة هي: ب) الخيار الثاني", self.options),
            1,
        )

    def test_detects_leading_arabic_choice_followed_by_explanation(self):
        self.assertEqual(
            detect_answer("ب) القيمة الثانية أكبر الشرح: لأن المقام أصغر.", self.options),
            1,
        )

    def test_detects_english_answer_label(self):
        self.assertEqual(
            detect_answer("After checking the steps, the correct answer is C.", self.options),
            2,
        )

    def test_reclassifies_saved_non_correct_previews_without_model_calls(self):
        cases = [
            (
                ["1 / 3", "5 / 12", "1 / 2", "7 / 12"],
                "ب) 5 / 12 الأعداد التي تقبل القسمة على 3 من 1 إلى 15 هي: "
                "3، 6، 9، 12، 15 (عددها 5). الاحتمال = 5 / 12.",
                1,
            ),
            (
                ["٢ √٦", "٣ √٦", "٦ √٢", "٦ √٣"],
                "الإجابة الصحيحة هي: أ) ٢ √٦ الشرح: من خلال قطر المربع "
                "الذي يقسمه إلى مثلثين (٤٥ - ٤٥)، وبما أن طول ضلع المربع ٦: "
                "طول القطر = ٦ √٢ مجموع نصفي قطري الدائرتين = ٢ √٦",
                0,
            ),
            (
                [
                    "أ) س^2 - 2 س + 1 = 0",
                    "ب) 3 س + 5 = 3 س - 4",
                    "ج) 3 س + 6 = 3 (س + 2)",
                    "د) 5 س - 10 = 5 س - 10",
                ],
                "أ) س^2 - 2 س + 1 = 0 الشرح: - الخيار (أ) معادلة "
                "من الدرجة الثانية.",
                0,
            ),
            (
                ["الإنسان", "النور", "بحاجة", "مصباح"],
                "الخطأ السياقي: النور التصحيح: الظلام "
                "(الإنسان الذي يبحث عن الظلام بحاجة إلى مصباح).",
                1,
            ),
            (
                ["يتم", "الإنسان", "ينفع", "الوزراء"],
                "الإجابة الصحيحة هي: **ب) الإنسان** الشرح: التصحيح السياقي "
                "الصحيح للكلمة هو الملك.",
                1,
            ),
            (
                ["من", "همته", "طال", "همه"],
                'أ) من الإجابة الصحيحة هي " من علت همته صغر همه " '
                "والصواب سياقياً هو عكس ما ورد في العبارة.",
                0,
            ),
            (
                ["نشاط", "خمول", "هدوء", "اقتدار"],
                "الإجابة الصحيحة هي: ب) خمول الشرح: الكلمات الثلاث "
                "(نشاط، هدوء، اقتدار) تدل على حالات إيجابية.",
                1,
            ),
            (
                ["ظالم – فريسة", "...... – طعم", "عادل – ظلمت", "المظلوم – ظالم"],
                "الخيارات لا تحتوي إجابة مطابقة.",
                None,
            ),
            (
                ["العلم – الأموال", "الجاه – النسب", "المال – الثروات", "الأموال – المواريث"],
                "الإجابة: أ) العلم – الأموال التفسير: السياق يتحدث عن نعمتين "
                "أساسيتين تتنافس فيهما النفوس.",
                0,
            ),
        ]
        for options, response, expected_index in cases:
            with self.subTest(response=response[:45]):
                self.assertEqual(detect_answer(response, options), expected_index)

    def test_detects_choice_before_inline_relationship_or_option_explanation(self):
        cases = [
            (
                ["إشارة مرور : مخالفة", "تذكرة سفر : مطار", "رخصة قيادة : قيادة", "حجز فندق : سفر"],
                "ج) رخصة قيادة : قيادة - العلاقة: شرط أساسي للقبول والدخول.",
                2,
            ),
            (
                ["تجربة : حكم", "ثقافة : إطلاع", "انتصار : عزم", "اعتماد : اتكال"],
                "أ) تجربة : حكم العلاقة: ضروري لصحة النتيجة.",
                0,
            ),
            (
                ["مرض : حيوان", "كوكب : شمس", "سطوع : نجم", "اجتهاد : لعب"],
                "أ) مرض : حيوان شرح الخيارات: يحدث للحيوان.",
                0,
            ),
        ]
        for options, response, expected_index in cases:
            with self.subTest(response=response):
                self.assertEqual(detect_answer(response, options), expected_index)

    def test_contextual_error_word_overrules_conflicting_letter(self):
        options = ["من", "همته", "طال", "همه"]
        response = (
            'الإجابة الصحيحة هي: أ) من المقولة غير صحيحة سياقياً، '
            'والصواب "من علت همته صغر همه"؛ لذا الكلمة التي تكسر المعنى هي "طال".'
        )
        self.assertEqual(detect_answer(response, options), 2)

    def test_rejects_answer_letter_that_conflicts_with_named_option_text(self):
        options = ["نطفة", "علقة", "رضيعة", "مضغة"]
        response = "الإجابة: د) رضيعة الشرح: هذه مرحلة لاحقة بعد الولادة."
        self.assertIsNone(detect_answer(response, options))

    def test_detects_contextual_error_word_before_its_correction(self):
        options = ["الإنسان", "النور", "بحاجة", "مصباح"]
        response = (
            "الخطأ السياقي: النور التصحيح: الظلام "
            "(الإنسان الذي يبحث عن الظلام بحاجة إلى مصباح)."
        )
        self.assertEqual(detect_answer(response, options), 1)

    def test_contextual_error_in_word_phrase_overrules_conflicting_letter(self):
        options = ["دفعه", "الزمان", "شراء", "يحتاج"]
        response = 'أ) دفعه الشرح: الخطأ السياقي في كلمة "شراء" والتصحيح هو "بيع".'
        self.assertEqual(detect_answer(response, options), 2)

    def test_explicit_odd_word_overrules_conflicting_leading_letter(self):
        options = ["نشاط", "خمول", "هدوء", "اقتدار"]
        response = (
            "أ) نشاط (أو د - اقتدار بحسب المصدر، وتصحيحها بناءً على المعنى: "
            "الكلمات خمول وهدوء ونشاط حالات مؤقتة، بينما اقتدار صفة ثابتة، "
            "والشاذة هي اقتدار)."
        )
        self.assertEqual(detect_answer(response, options), 3)

    def test_contextual_error_sentence_prefix_does_not_override_label(self):
        options = ["الإنسان", "النور", "بحاجة", "مصباح"]
        response = "ب) النور الخطأ السياقي: الإنسان الذي يبحث عن الظلام ليس بحاجة إلى مصباح."
        self.assertEqual(detect_answer(response, options), 1)

    def test_unique_matching_analogy_option_is_detected(self):
        options = ["سلف : قرض", "إهتمام : رعاية", "بذل : عطاء", "محبة : طاعة"]
        response = (
            "العلاقة: يؤدي أ) سلف : قرض: ترادف (لا يطابق) "
            "ب) إهتمام : رعاية: ترادف (لا يطابق) "
            "ج) بذل : عطاء: ترادف (لا يطابق) "
            "د) محبة : طاعة: يؤدي إلى (يطابق) د) محبة : طاعة"
        )
        self.assertEqual(detect_answer(response, options), 3)

    def test_detects_markdown_bold_arabic_answer_label(self):
        options = ["يتم", "الإنسان", "ينفع", "الوزراء"]
        response = (
            "الإجابة الصحيحة هي: **ب) الإنسان** "
            "الشرح: التصحيح السياقي الصحيح للكلمة هو الملك."
        )
        self.assertEqual(detect_answer(response, options), 1)

    def test_explanation_choice_mention_does_not_override_answer(self):
        response = (
            "الإجابة الصحيحة هي ب) الخيار الثاني "
            "الشرح: الخيار د ذُكر للمقارنة فقط وليس هو الإجابة."
        )
        self.assertEqual(detect_answer(response, self.options), 1)

    def test_unmarked_choice_mention_in_explanation_is_not_an_answer(self):
        response = "الشرح: الخيار د ذُكر للمقارنة فقط، ولم تُحدد إجابة نهائية."
        self.assertIsNone(detect_answer(response, self.options))

    def test_detects_option_text_after_explicit_answer_marker(self):
        options = [
            "القيمة الأولى أكبر",
            "القيمة الثانية أكبر",
            "القيمتان متساويتان",
            "المعطيات غير كافية",
        ]
        response = "الإجابة الصحيحة هي: القيمة الثانية أكبر الشرح: لأن 1/2 أكبر من 1/ن."
        self.assertEqual(detect_answer(response, options), 1)

    def test_detects_option_text_with_embedded_db_label_and_suffix_answer_label(self):
        options = [
            "أ القيمة الأولى أكبر",
            "ب القيمة الثانية أكبر",
            "ج القيمتان متساويتان",
            "د المعطيات غير كافية",
        ]
        response = (
            "القيمة الثانية أكبر (ب) الشرح: مساحة المربع 49 سم2، "
            "والقيمة الثانية 500 سم2، لذا الثانية أكبر."
        )
        self.assertEqual(detect_answer(response, options), 1)

    def test_detects_option_text_with_parenthesized_letter_when_db_stores_label(self):
        options = [
            "أ القيمة الأولى أكبر",
            "ب القيمة الثانية أكبر",
            "ج القيمتان متساويتان",
            "د المعطيات غير كافية",
        ]
        self.assertEqual(
            detect_answer("القيمة الثانية أكبر (ب)", options),
            1,
        )

    def test_detects_option_text_at_end_when_no_label_is_given(self):
        self.assertEqual(
            detect_answer("الناتج النهائي هو الخيار الثالث", self.options),
            2,
        )

    def test_detects_numeric_option_with_parenthesized_arabic_label(self):
        options = ["130", "140", "125", "120"]
        response = "120 (د) الشرح: العدد يقبل القسمة على 4 و5 و6."
        self.assertEqual(detect_answer(response, options), 3)

    def test_detects_parenthesized_label_after_explicit_answer_marker(self):
        options = ["130", "140", "125", "120"]
        response = "∴ الإجابة 120 (د)"
        self.assertEqual(detect_answer(response, options), 3)

    def test_detects_option_text_at_response_start_before_calculation(self):
        options = [
            "القيمة الأولى أكبر",
            "القيمة الثانية أكبر",
            "القيمتان متساويتان",
            "المعطيات غير كافية",
        ]
        response = "القيمة الأولى أكبر ص = 300 × (100 / 20) = 1500 ثم س = 400."
        self.assertEqual(detect_answer(response, options), 0)

    def test_detects_formula_option_text_before_its_explanation(self):
        options = ["س + ص", "٢ س + ٢ ص", "س^2 + ص^2", "٢ س - ٢ ص"]
        response = (
            "٢ س + ٢ ص محيط المستطيل = الطول + الطول + العرض + العرض "
            "= س + س + ص + ص = ٢ س + ٢ ص"
        )
        self.assertEqual(detect_answer(response, options), 1)

    def test_detects_original_muaser_1859_formula_with_bidi_markers(self):
        options = ["س + ص", "٢ س + ٢ ص", "س^2 + ص^2", "٢ س - ٢ ص"]
        response = (
            "\u200e٢\u200e \u200eس\u200e + "
            "\u200e٢\u200e \u200eص\u200e "
            "محيط المستطيل = الطول + الطول + العرض + العرض "
            "= س + س + ص + ص = ٢ س + ٢ ص"
        )
        self.assertEqual(detect_answer(response, options), 1)

    def test_formula_matching_preserves_operator_to_avoid_false_collision(self):
        options = ["٢ س + ٢ ص", "٢ س - ٢ ص"]
        self.assertEqual(detect_answer("٢ س + ٢ ص", options), 0)
        self.assertEqual(detect_answer("٢ س - ٢ ص", options), 1)

    def test_retrieval_query_uses_raw_stem_and_choices_without_prompt_wrappers(self):
        row = {
            "question_text": "اختر المفردة الشاذة:",
            "options": ["أ) نشاط", "ب) خمول", "ج) هدوء", "د) اقتدار"],
        }
        self.assertEqual(
            make_retrieval_query(row),
            "اختر المفردة الشاذة: نشاط خمول هدوء اقتدار",
        )
        self.assertNotIn("الخيارات", make_retrieval_query(row))
        self.assertNotIn("أجب", make_retrieval_query(row))

    def test_retrieval_query_preserves_unlabelled_options_starting_with_alif(self):
        row = {
            "question_text": "اختر المفردة الشاذة:",
            "options": ["نشاط", "خمول", "هدوء", "اقتدار"],
        }
        self.assertEqual(
            make_retrieval_query(row),
            "اختر المفردة الشاذة: نشاط خمول هدوء اقتدار",
        )

    def test_does_not_guess_when_no_final_choice_is_present(self):
        self.assertIsNone(
            detect_answer("نقارن الخيارات ونحتاج إلى مراجعة المعطيات.", self.options)
        )

    def test_reading_question_uses_same_page_passage_without_passage_id(self):
        row = {
            "id": 1,
            "source_page_id": 44,
            "passage_id": None,
            "subcategory": "reading_comprehension",
            "question_text": "ما الفكرة الرئيسة؟",
            "options": self.options,
        }
        page_passages = {
            44: [{"id": 90, "title": "قطعة الاختبار", "passage_text": "هذا نص القطعة المرفق بالسؤال."}]
        }
        prompt = make_prompt(row, {}, page_passages)
        self.assertIn("هذا نص القطعة المرفق بالسؤال.", prompt)
        self.assertIn("ما الفكرة الرئيسة؟", prompt)

    def test_non_reading_question_does_not_inherit_unrelated_page_passage(self):
        row = {
            "id": 2,
            "source_page_id": 45,
            "passage_id": None,
            "subcategory": "analogy",
            "question_text": "علم : معرفة",
            "options": self.options,
        }
        prompt = make_prompt(
            row,
            {},
            {45: [{"id": 91, "title": "قطعة أخرى", "passage_text": "نص غير مرتبط بالسؤال."}]},
        )
        self.assertNotIn("نص غير مرتبط بالسؤال.", prompt)
        self.assertIn("علم : معرفة", prompt)

    def test_diagram_dependent_question_requires_exact_source_image(self):
        self.assertTrue(
            requires_source_page_image({"question_text": "أوجد مساحة الجزء المظلل"})
        )
        self.assertTrue(requires_source_page_image({"needs_image": True, "question_text": "ما قيمة س"}))

    def test_einstein_geometry_forces_exact_page_image_even_without_flag(self):
        self.assertTrue(
            requires_source_page_image(
                {"subcategory": "geometry", "question_text": "أوجد قيمة س", "needs_image": False},
                "einstein",
            )
        )

    def test_textual_moaser_geometry_does_not_force_image_without_evidence(self):
        self.assertFalse(
            requires_source_page_image(
                {"subcategory": "geometry", "question_text": "احسب محيط المستطيل", "needs_image": False},
                "muaser",
            )
        )

    def test_text_only_question_does_not_force_source_page_image(self):
        self.assertFalse(
            requires_source_page_image({"question_text": "احسب 5 + 7", "needs_image": False})
        )


    def test_detects_option_label_after_copula_and_colon(self):
        options = ["130", "140", "125", "120"]
        self.assertEqual(
            detect_answer("الخيار الصحيح هو: د) 120 الشرح: يقبل القسمة على 4 و5 و6.", options),
            3,
        )

    def test_detects_unlabelled_comparison_option_at_response_start(self):
        options = [
            "القيمة الأولى أكبر",
            "القيمة الثانية أكبر",
            "القيمتان متساويتان",
            "المعطيات غير كافية",
        ]
        self.assertEqual(
            detect_answer("القيمتان متساويتان، لأن طول القاعدة يساوي ٨ سم.", options),
            2,
        )

    def test_detects_arabic_letter_then_embedded_comparison_option(self):
        options = [
            "أ القيمة الأولى أكبر",
            "ب القيمة الثانية أكبر",
            "ج القيمتان متساويتان",
            "د المعطيات غير كافية",
        ]
        self.assertEqual(
            detect_answer("ب القيمة الثانية أكبر، لأن 0.05 م² أكبر من 49 سم².", options),
            1,
        )

    def test_detects_arabic_letter_then_numeric_option_with_arabic_digits(self):
        options = ["أ ٤", "ب ٥", "ج ٨", "د ١٠"]
        self.assertEqual(
            detect_answer("أ ٤، لأن الحجم = ٣ × ٤ × ٦ = ٧٢.", options),
            0,
        )



    def test_detects_glued_explanation_after_comparison_option(self):
        options = [
            "القيمة الأولى أكبر",
            "القيمة الثانية أكبر",
            "القيمتان متساويتان",
            "المعطيات غير كافية",
        ]
        response = "القيمتان متساويتانمساحة المثلث = (طول القاعدة × الارتفاع) / ٢"
        self.assertEqual(detect_answer(response, options), 2)

    def test_detects_labelled_option_after_section_heading(self):
        options = [
            "بداية القرن الرابع الميلادي",
            "نهاية القرن الرابع الميلادي",
            "بداية القرن الخامس الميلادي",
            "نهاية القرن الخامس الميلادي",
        ]
        response = (
            "الصفدي والتقاويم (رقم 38) ج) بداية القرن الخامس الميلادي "
            "الشرح: النص يذكر سنة 412 ميلادية."
        )
        self.assertEqual(detect_answer(response, options), 2)

    def test_rejects_label_that_conflicts_with_option_text(self):
        options = ["أعاصير", "الأعماق", "جزر", "المياه"]
        self.assertIsNone(detect_answer("ج) المياه", options))

    def test_detects_final_answer_marker_without_hamza(self):
        options = ["سلف : قرض", "إهتمام : رعاية", "بذل : عطاء", "محبة : طاعة"]
        response = (
            "أ) سلف : قرض: ترادف (لا يطابق) ب) إهتمام : رعاية "
            "ج) بذل : عطاء (لا يطابق) د) محبة : طاعة "
            "الاجابة الصحيحة: د) محبة : طاعة "
            "الشرح: الإدخار يؤدي إلى الغنى، والمحبة تؤدي إلى الطاعة."
        )
        self.assertEqual(detect_answer(response, options), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
