import unittest

from quantitative_verifier import solve_simple_numeric_comparison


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

    def test_decimal_comparison_keeps_significant_zeroes_exactly(self):
        text = self.question("0,2 × 0,2 × 0,002", "0,000008")
        result = solve_simple_numeric_comparison(text)
        self.assertIsNotNone(result)
        self.assertIn("الإجابة الصحيحة: أ)", result)
        self.assertIn("القيمة الأولى = 0,2 × 0,2 × 0,002 = 0.00008", result)
        self.assertIn("القيمة الثانية = 0,000008 = 0.000008", result)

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

    def test_code_like_expression_is_rejected(self):
        self.assertIsNone(
            solve_simple_numeric_comparison(
                self.question("__import__('os').system('id')", "1")
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
