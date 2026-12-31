import ast
import re
import unittest
from pathlib import Path

from quantitative_verifier import (
    solve_simple_numeric_comparison,
    solve_algebraic_chain_ratio,
    solve_triangle_similarity_from_text,
    format_quantitative_explanation,
    is_quantitative_question,
    is_triangle_similarity_question,
    is_algebraic_chain_ratio_question,
)
from bot_runtime import normalize_math_output_for_telegram


class NumericComparisonVerifierTests(unittest.TestCase):
    def setUp(self):
        self.options = [
            "أ) القيمة الأولى أكبر",
            "ب) القيمة الثانية أكبر",
            "ج) القيمتان متساويتان",
            "د) المعلومات غير كافية",
        ]

    def question(self, first, second, options=None):
        option_block = "\n".join(options if options is not None else self.options)
        return (
            "قارن بين:\n"
            f"القيمة الأولى: {first}\n"
            f"القيمة الثانية: {second}\n"
            "الخيارات:\n"
            f"{option_block}"
        )

    def test_exact_muaser_1180_prompt_with_duplicate_option_labels_is_deterministic(self):
        text = (
            "السؤال:\nقارن بين:\n"
            "القيمة الأولى: 0,2 × 0,2 × 0,002\n"
            "القيمة الثانية: 0,000008\n\n"
            "الخيارات:\n"
            "أ) أ) القيمة الأولى أكبر\n"
            "ب) ب) القيمة الثانية أكبر\n"
            "ج) ج) القيمتان متساويتان\n"
            "د) د) المعلومات غير كافية\n"
            "أجب عن السؤال واختر الإجابة الصحيحة مع شرح مختصر."
        )
        result = solve_simple_numeric_comparison(text)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ)", result)
        self.assertIn("0.00008", result)
        self.assertIn("0.000008", result)

    def test_decimal_comparison_keeps_significant_zeroes_exactly(self):
        text = self.question("0,2 × 0,2 × 0,002", "0,000008")
        result = solve_simple_numeric_comparison(text)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ)", result)
        self.assertIn("القيمة الأولى = 0,2 × 0,2 × 0,002 = 0.00008", result)
        self.assertIn("القيمة الثانية = 0,000008 = 0.000008", result)

    def test_negative_odd_power_vs_positive_even_power(self):
        result = solve_simple_numeric_comparison(
            self.question("(-6)^9", "(-5)^6")
        )
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: ب)", result)
        self.assertIn("-10077696", result)
        self.assertIn("15625", result)

    def test_power_support_is_bounded(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("2^100", "3^100")
            )
        )

    def test_non_integer_power_is_rejected(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("2^0,5", "1")
            )
        )

    def test_equal_decimal_values_choose_equal_option(self):
        text = self.question("0,1 + 0,2", "0,3")
        result = solve_simple_numeric_comparison(text)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: ج)", result)

    def test_option_label_is_resolved_from_actual_option_order(self):
        options = [
            "ج) القيمة الأولى أكبر",
            "أ) القيمة الثانية أكبر",
            "د) القيمتان متساويتان",
            "ب) المعلومات غير كافية",
        ]
        result = solve_simple_numeric_comparison(
            self.question("5 × 4", "10", options)
        )
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: ج)", result)

    def test_arabic_indic_digits_and_decimal_separator(self):
        result = solve_simple_numeric_comparison(
            self.question("٠٫٢ × ٠٫٢ × ٠٫٠٠٢", "٠٫٠٠٠٠٠٨")
        )
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ)", result)

    def test_parentheses_and_unary_negative_are_supported(self):
        result = solve_simple_numeric_comparison(
            self.question("-(2 - 5) × 3", "8")
        )
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ)", result)

    def test_question_without_options_returns_relation_without_guessing_letter(self):
        text = "قارن بين:\nالقيمة الأولى: 4 × 5\nالقيمة الثانية: 19"
        result = solve_simple_numeric_comparison(text)
        self.assertEqual(result, "القيمة الأولى أكبر\nالقيمة الأولى = 4 × 5 = 20\nالقيمة الثانية = 19 = 19")

    def test_variables_are_not_evaluated(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(self.question("س × 2", "4"))
        )

    def test_division_by_zero_is_not_evaluated(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(self.question("5 / 0", "1"))
        )

    def test_incomplete_value_pair_is_not_evaluated(self):
        self.assertIsNone(
            solve_simple_numeric_comparison("القيمة الأولى: 4 × 5")
        )

    def test_ambiguous_or_incomplete_options_are_not_guessed(self):
        incomplete = [
            "أ) القيمة الأولى أكبر",
            "ب) القيمة الثانية أكبر",
            "ج) القيمتان متساويتان",
        ]
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("5 × 4", "10", incomplete)
            )
        )

    def test_unrecognized_option_text_is_not_guessed(self):
        options = ["أ) نعم", "ب) لا", "ج) ربما", "د) لا أعلم"]
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("5 × 4", "10", options)
            )
        )

    def test_bot_skips_gemini_for_a_fully_textual_exact_comparison(self):
        tree = ast.parse(Path("bot.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "ask_gemini"
        )

        def unexpected_gemini_call(*args, **kwargs):
            raise AssertionError("Gemini should not be called for an exact numeric comparison")

        def test_fix_bidi(value):
            def process_pre(match):
                content = re.sub(
                    r"([\\u0600-\\u06FF]+)",
                    lambda item: f"\\u200E{item.group(1)}\\u200E",
                    match.group(1),
                )
                return f"<pre>{content}</pre>"
            return re.sub(r"<pre>(.*?)</pre>", process_pre, value, flags=re.DOTALL)

        namespace = {
            "solve_simple_numeric_comparison": solve_simple_numeric_comparison,
            "solve_algebraic_chain_ratio": solve_algebraic_chain_ratio,
            "solve_triangle_similarity_from_text": solve_triangle_similarity_from_text,
            "normalize_math_output_for_telegram": normalize_math_output_for_telegram,
            "format_quantitative_explanation": format_quantitative_explanation,
            "fix_bidi": test_fix_bidi,
            "sanitize_telegram_html": lambda value: value,
            "generate_gemini_content": unexpected_gemini_call,
        }
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), "bot.py", "exec"),
            namespace,
        )
        answer = namespace["ask_gemini"](
            self.question("0,2 × 0,2 × 0,002", "0,000008")
        )
        self.assertIn("الإجابة الصحيحة: أ)", answer)
        self.assertIn("0.00008", answer)
        self.assertIn("0.000008", answer)

        chain_question = (
            "إذا كان ك = ٢م = ٤ل = ٨ن، أوجد قيمة "
            "(ك × ن) ÷ (ل × م). الخيارات: أ) 8 ب) 4 ج) 2 د) 1"
        )
        chain_answer = namespace["ask_gemini"](chain_question)
        self.assertIn("الإجابة الصحيحة: د) 1", chain_answer)

    def test_code_like_expression_is_rejected(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("__import__('os').system('id')", "1")
            )
        )


    def test_algebraic_equality_chain_ratio_is_solved_and_readable(self):
        from quantitative_verifier import solve_algebraic_chain_ratio

        question = (
            "إذا كان ك=٢م=٤ل=٨ن، أوجد قيمة: "
            r"\frac{\text{ك ن}}{\text{ل م}}"
        )
        result = solve_algebraic_chain_ratio(question)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة: 1", result)
        self.assertIn("م = س ÷ 2", result)
        self.assertNotIn(r"\frac", result)
        self.assertNotIn("$", result)

    def test_algebraic_chain_ratio_accepts_division_symbol_and_resolves_option(self):
        question = (
            "إذا كان ك = ٢م = ٤ل = ٨ن، أوجد قيمة "
            "(ك × ن) ÷ (ل × م). الخيارات: أ) 8 ب) 4 ج) 2 د) 1"
        )
        result = solve_algebraic_chain_ratio(question)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: د) 1", result)
        self.assertIn("(ك × ن) ÷ (ل × م)", result)

    def test_algebraic_chain_ratio_rejects_uncancelled_common_parameter(self):
        from quantitative_verifier import solve_algebraic_chain_ratio

        self.assertIsNone(
            solve_algebraic_chain_ratio("إذا كان ك=٢م=٤ل، أوجد قيمة ك ÷ ل")
        )

    def test_universal_quantitative_format_detector_covers_multiple_quant_domains(self):
        self.assertTrue(
            is_quantitative_question(
                "احسب مساحة المثلث إذا كانت القاعدة 12 سم والارتفاع 5 سم"
            )
        )
        self.assertTrue(
            is_quantitative_question(
                "قارن بين القيمة الأولى والقيمة الثانية: 12 × 3 و 36"
            )
        )
        self.assertTrue(
            is_quantitative_question(
                "إذا كان ك = 2م، و4ل = 8ن، أوجد قيمة ك × ن ÷ ل × م"
            )
        )
        self.assertTrue(is_quantitative_question("12 + 8 = ؟"))

    def test_suitability_wording_is_not_a_quantitative_proportion_cue(self):
        self.assertFalse(
            is_quantitative_question(
                "الخطأ السياقي: حدد الكلمة التي لا تناسب معنى العبارة."
            )
        )
        self.assertTrue(
            is_quantitative_question("تتناسب كمية الماء طرديًا مع الزمن.")
        )

    def test_ocean_plural_is_not_a_quantitative_perimeter_cue(self):
        self.assertFalse(
            is_quantitative_question(
                "تهاجر الحيتان في جماعات كبيرة وتقطع مسافات طويلة في المحيطات والبحار"
            )
        )
        self.assertTrue(is_quantitative_question("احسب محيط الدائرة إذا كان نصف قطرها ٥ سم"))

    def test_verbal_options_do_not_trigger_quantitative_keywords(self):
        text = (
            "تهاجر الحيتان في ......... كبيرة وخاصة في موسم تكاثرها "
            "وتقطع ........ طويلة في المحيطات والبحار.\n"
            "أ) جماعات – عملاً\n"
            "ب) أفواج – رحلة\n"
            "ج) أسراب – أسفاراً\n"
            "د) مجموعة – أزمنة"
        )
        self.assertFalse(is_quantitative_question(text))

    def test_quantitative_detector_still_reads_math_in_the_stem(self):
        text = "احسب مساحة المثلث إذا كانت القاعدة ١٢ سم والارتفاع ٥ سم.\nأ) ٣٠\nب) ٦٠"
        self.assertTrue(is_quantitative_question(text))

    def test_photo_instruction_wrapper_does_not_replace_raw_ocr_classification(self):
        ocr_text = "احسب مساحة المثلث"
        wrapped_prompt = (
            "طلب الطالب: حل السؤال الظاهر في الصورة بإيجاز.\n"
            "النص المستخرج من الصورة للاستدلال والبحث فقط:\n"
            + ocr_text
        )
        self.assertFalse(is_quantitative_question(wrapped_prompt))
        self.assertTrue(is_quantitative_question(ocr_text))

    def test_universal_quantitative_format_detector_does_not_misclassify_verbal_word_count(self):
        self.assertFalse(
            is_quantitative_question("احسب عدد الكلمات في الفقرة 12")
        )
        self.assertFalse(
            is_quantitative_question("يفهم من النص أن الإنسان يكون مستقلاً")
        )

    def test_quantitative_fallback_is_answer_first_and_numbers_each_step(self):
        raw = (
            "الإجابة: ج (٢٠)\n"
            "مطابقة الرؤوس: (ب، أ، ج) ↔ (أ، ج، د)\n"
            "نسبة التشابه: أ ب / أ ج = أ ج / ج د = 16 / 24 = 24 / 36 = 2 / 3\n"
            "ب ج / 30 = 2 / 3\n"
            "طول ب ج = (2 / 3) × 30 = 20 سم"
        )
        formatted = format_quantitative_explanation(raw)
        lines = formatted.splitlines()
        self.assertEqual(lines[0], "الإجابة الصحيحة: ج (٢٠)")
        self.assertEqual(lines[1], "")
        self.assertEqual(lines[2], "خطوات الحل:")
        self.assertEqual(lines[3], "")
        self.assertIn("1. مطابقة الرؤوس:", formatted)
        self.assertIn("2. نسبة التشابه:", formatted)
        self.assertIn("<pre>", formatted)
        self.assertIn("16", formatted)
        self.assertIn("24", formatted)
        self.assertIn("3. ب ج / 30 = 2 / 3", formatted)
        self.assertIn("4. طول ب ج = (2 / 3) × 30 = 20 سم", formatted)

    def test_quantitative_formatter_normalizes_direct_option_answer_and_preserves_stacked_fractions(self):
        raw = (
            "ج : ٢٠\n"
            "1) من تناسب أضلاع المثلثين:\n"
            "<pre>ب ج     أ ج\n"
            "──── = ────\n"
            "أ د     ج د</pre>\n"
            "2) بالتعويض: ب ج / 30 = 24 / 36."
        )
        formatted = format_quantitative_explanation(raw)
        self.assertTrue(formatted.startswith("الإجابة الصحيحة: ج) ٢٠\n\nخطوات الحل:\n\n1. من تناسب أضلاع المثلثين:"))
        self.assertIn("<pre>ب ج     أ ج\n──── = ────\nأ د     ج د</pre>", formatted)
        self.assertIn("2. بالتعويض:", formatted)
        self.assertIn("<pre>ب ج    24", formatted)
        self.assertIn("─── = ───", formatted)
        self.assertIn(" 30    36</pre>", formatted)

    def test_fraction_chains_are_stacked_without_rewriting_non_fraction_steps(self):
        raw = (
            "الإجابة: ج (٢٠)\n"
            "نسبة التشابه: أ ب / أ ج = أ ج / ج د = 16 / 24 = 24 / 36 = 2 / 3\n"
            "طول ب ج = (2 / 3) × 30 = 20 سم"
        )
        formatted = format_quantitative_explanation(raw)
        self.assertIn("نسبة التشابه:", formatted)
        self.assertIn("<pre>", formatted)
        self.assertIn("أ ب", formatted)
        self.assertIn("أ ج", formatted)
        self.assertIn("16", formatted)
        self.assertIn("24", formatted)
        self.assertIn("2", formatted)
        self.assertIn("طول ب ج = (2 / 3) × 30 = 20 سم", formatted)

    def test_quantitative_formatter_wraps_unmarked_stacked_fraction_rows(self):
        raw = (
            "الإجابة الصحيحة: أ) 1\n"
            "2) من المعادلة 4ل = 8ن:\n"
            " ‎ن‎     4     1 \n"
            "─── = ─── = ───\n"
            " ‎ل‎     8     2 "
        )
        formatted = format_quantitative_explanation(raw)
        self.assertIn("<pre>", formatted)
        self.assertIn("─── = ─── = ───", formatted)
        self.assertIn("1. من المعادلة 4ل = 8ن:", formatted)
        self.assertEqual(formatted.count("خطوات الحل:"), 1)

    def test_quantitative_formatter_preserves_a_leading_negative_sign(self):
        formatted = format_quantitative_explanation(
            "الإجابة: ب\n-3 + 5 = 2\n1) نتحقق من الناتج"
        )
        self.assertIn("-3 + 5 = 2", formatted)
        self.assertNotIn("3 + 5 = 2", formatted.replace("-3 + 5 = 2", ""))

    def test_quantitative_formatter_accepts_fifth_and_sixth_option_labels(self):
        fifth = format_quantitative_explanation("هـ : ٢٠\nخطوة الحل")
        sixth = format_quantitative_explanation("و) ٢٠\nخطوة الحل")
        self.assertTrue(fifth.startswith("الإجابة الصحيحة: هـ) ٢٠"))
        self.assertTrue(sixth.startswith("الإجابة الصحيحة: و) ٢٠"))

    def test_triangle_similarity_matches_vertices_by_equal_angles_not_side_order(self):
        from quantitative_verifier import solve_triangle_similarity_from_text

        question = (
            "إذا كان المثلثان متشابهان، أوجد طول ب ج. "
            "في المثلث أ ب ج: الزاوية ب = س، الزاوية أ ج ب = ص، "
            "وطول أ ب = 16 سم، والضلع المشترك أ ج = 24 سم؛ "
            "وفي المثلث أ ج د: الزاوية ج أ د = س، الزاوية د = ص، "
            "وطول أ د = 30 سم، وطول ج د = 36 سم. "
            "الخيارات: أ: 15 | ب: 16 | ج: 20 | د: 30"
        )
        result = solve_triangle_similarity_from_text(question)
        self.assertIsNotNone(result)
        self.assertTrue(result.startswith("ج) 20\n\nخطوات الحل:"))
        self.assertIn("1. من تناسب أضلاع المثلثين:", result)
        self.assertIn("2. بالتعويض عن الأطوال المعلومة:", result)
        self.assertIn("3. حساب طول (ب ج):", result)
        self.assertEqual(result.count("<pre>"), 3)
        self.assertIn("ب ج", result)
        self.assertIn("أ د", result)
        self.assertIn("أ ج", result)
        self.assertIn("ج د", result)
        self.assertIn("24", result)
        self.assertIn("36", result)
        self.assertIn("20 سم", result)
        self.assertNotIn("28.8", result)

    def test_triangle_similarity_rejects_inconsistent_known_side_ratios(self):
        from quantitative_verifier import solve_triangle_similarity_from_text

        question = (
            "في المثلث أ ب ج: الزاوية ب = س، الزاوية أ ج ب = ص، "
            "وطول أ ب = 16 سم، وطول أ ج = 24 سم؛ "
            "وفي المثلث أ ج د: الزاوية ج أ د = س، الزاوية د = ص، "
            "وطول أ د = 30 سم، وطول ج د = 30 سم. أوجد طول ب ج."
        )
        self.assertIsNone(solve_triangle_similarity_from_text(question))


    def test_algebraic_ratio_supports_two_separate_equalities_and_explains_them(self):
        question = (
            "إذا كان ك = 2م، و4ل = 8ن، أوجد قيمة "
            "(ك × ن) ÷ (ل × م). الخيارات: أ) 1 ب) 2 ج) 4 د) 8"
        )
        self.assertTrue(is_algebraic_chain_ratio_question(question))
        result = solve_algebraic_chain_ratio(question)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ) 1", result)
        self.assertEqual(result.count("<pre>"), 3)
        self.assertIn("1) من المعادلة ك = 2م:", result)
        self.assertIn("2) من المعادلة 4ل = 8ن:", result)
        self.assertIn("3) تفكيك التعبير المطلوب:", result)
        self.assertIn("4) نعوّض بالقيم:", result)
        self.assertIn(" = 1\n", result)
        formatted = format_quantitative_explanation(result)
        self.assertTrue(formatted.startswith(
            "الإجابة الصحيحة: أ) 1\n\nخطوات الحل:\n\n1. من المعادلة ك = 2م:"
        ))
        self.assertIn("2. من المعادلة 4ل = 8ن:", formatted)
        self.assertIn("3. تفكيك التعبير المطلوب:", formatted)
        self.assertIn("4. نعوّض بالقيم:", formatted)

    def test_separate_ratio_explanation_uses_stacked_fractions(self):
        question = (
            "إذا كان ك = 2م، و4ل = 8ن، أوجد قيمة "
            "(ك × ن) ÷ (ل × م). الخيارات: أ) 1 ب) 2 ج) 4 د) 8"
        )
        result = solve_algebraic_chain_ratio(question)
        self.assertIsNotNone(result)
        self.assertIn("<pre>", result)
        self.assertIn("(ك ÷ م) × (ن ÷ ل)", result)
        self.assertIn("خطوات الحل:", format_quantitative_explanation(result))

    def test_triangle_similarity_supports_contiguous_latin_vertex_labels(self):
        question = (
            "في المثلث ABC: الزاوية B = س، والزاوية ACB = ص، "
            "AB = 16، AC = 24. "
            "وفي المثلث ACD: الزاوية CAD = س، والزاوية D = ص، "
            "AD = 30، CD = 36. أوجد طول BC. "
            "الخيارات: أ) 15 ب) 16 ج) 20 د) 30"
        )
        result = solve_triangle_similarity_from_text(question)
        self.assertIsNotNone(result)
        self.assertTrue(result.startswith("ج) 20\n\nخطوات الحل:"))
        self.assertIn("B C", result)
        self.assertIn("A D", result)
        self.assertIn("A C", result)
        self.assertIn("C D", result)
        self.assertIn("20 سم", result)

    def test_protected_question_detectors_cover_the_two_failure_patterns(self):
        triangle = (
            "إذا كان المثلثان متشابهان، أوجد طول ب ج. "
            "في المثلث أ ب ج: الزاوية ب = س، وفي المثلث أ ج د: الزاوية د = ص"
        )
        chain = (
            "إذا كان ك = ٢م = ٤ل = ٨ن، أوجد قيمة "
            "(ك × ن) ÷ (ل × م)"
        )
        self.assertTrue(is_triangle_similarity_question(triangle))
        self.assertFalse(is_triangle_similarity_question("أوجد مساحة المثلث"))
        self.assertTrue(is_algebraic_chain_ratio_question(chain))
        self.assertFalse(is_algebraic_chain_ratio_question("إذا كان ك = ٢م، أوجد ك"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
