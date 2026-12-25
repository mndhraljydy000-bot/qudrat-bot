import unittest
from fractions import Fraction

from scripts.gemini_open_answer_eval import (
    build_open_answer_sample,
    classify_open_answer,
    extract_response_value,
    is_open_answer_row,
    make_open_answer_prompt,
    parse_expected_open_answer,
    parse_fraction,
)


class GeminiOpenAnswerEvaluationTests(unittest.TestCase):
    def row(self, record_id, subcategory, answer="7", explanation="شرح محفوظ"):
        return {
            "id": record_id,
            "source_page_id": 99,
            "question_text": "احسب الناتج",
            "options": [],
            "stored_answer": answer,
            "explanation": explanation,
            "subcategory": subcategory,
            "needs_image": False,
            "incomplete": False,
        }

    def test_parse_arabic_decimal_as_exact_fraction(self):
        self.assertEqual(parse_fraction("٥٤,٣٢١"), Fraction(54321, 1000))
        self.assertEqual(parse_fraction("٠,١١١١"), Fraction(1111, 10000))

    def test_parse_numeric_expected_answer(self):
        self.assertEqual(
            parse_expected_open_answer("٢,٥"),
            {"kind": "number", "value": Fraction(5, 2)},
        )

    def test_parse_variable_assignment_expected_answer(self):
        self.assertEqual(
            parse_expected_open_answer("س = ٤"),
            {"kind": "relation", "variable": "س", "operator": "=", "value": Fraction(4)},
        )

    def test_parse_inequality_expected_answer(self):
        self.assertEqual(
            parse_expected_open_answer("ص ≤ ٢"),
            {"kind": "relation", "variable": "ص", "operator": "≤", "value": Fraction(2)},
        )

    def test_declines_expression_with_unresolved_variable(self):
        self.assertIsNone(parse_expected_open_answer("11 / (10 س)"))

    def test_only_empty_option_arrays_are_open_answer_items(self):
        self.assertTrue(is_open_answer_row(self.row(1, "arithmetic")))
        mcq = self.row(2, "arithmetic")
        mcq["options"] = ["أ", "ب", "ج", "د"]
        self.assertFalse(is_open_answer_row(mcq))

    def test_incomplete_or_missing_answer_rows_are_excluded(self):
        row = self.row(1, "algebra")
        row["incomplete"] = True
        self.assertFalse(is_open_answer_row(row))
        row = self.row(2, "algebra", answer="")
        self.assertFalse(is_open_answer_row(row))

    def test_prompt_asks_for_open_answer_without_inventing_choices(self):
        prompt = make_open_answer_prompt(self.row(1, "arithmetic"))
        self.assertIn("إجابة مفتوحة", prompt)
        self.assertIn("الإجابة النهائية:", prompt)
        self.assertNotIn("الخيار أ", prompt)

    def test_extract_final_numeric_answer_marker(self):
        expected = {"kind": "number", "value": Fraction(5, 2)}
        response = "الإجابة النهائية: ٢,٥\nالشرح: ١ + ١,٥ = ٢,٥"
        self.assertEqual(extract_response_value(response, expected), Fraction(5, 2))

    def test_final_answer_marker_ignores_later_intermediate_numbers(self):
        expected = {"kind": "number", "value": Fraction(4)}
        response = "الإجابة النهائية: ٤\nالشرح: المثال السابق كان ١٢ ثم ٣ ثم ٤"
        self.assertEqual(extract_response_value(response, expected), Fraction(4))

    def test_explicit_final_answer_precedes_later_result_in_working(self):
        expected = {"kind": "number", "value": Fraction(36100)}
        response = (
            "الإجابة النهائية: ٣٦١٠٠\n"
            "الشرح: مجموع الأعداد = ١٩٠\n"
            "الناتج = ١٩٠ قبل التربيع"
        )
        self.assertEqual(
            extract_response_value(response, expected),
            Fraction(36100),
        )

    def test_numeric_final_value_answers_expected_equality_relation(self):
        expected = {
            "kind": "relation",
            "variable": "س",
            "operator": "=",
            "value": Fraction(10),
        }
        response = "الإجابة النهائية: ١٠\nالشرح: إذن س = ١٠"
        self.assertEqual(classify_open_answer(response, expected), "correct")

    def test_extracts_matching_variable_relation(self):
        expected = {
            "kind": "relation",
            "variable": "س",
            "operator": "=",
            "value": Fraction(4),
        }
        response = "نحل المعادلة فنحصل على س = ٤"
        self.assertEqual(
            extract_response_value(response, expected),
            ("س", "=", Fraction(4)),
        )

    def test_unlabelled_number_is_not_enough_to_confirm_inequality(self):
        expected = {
            "kind": "relation",
            "variable": "ص",
            "operator": "≤",
            "value": Fraction(2),
        }
        response = "الناتج العددي هو ٢"
        self.assertEqual(classify_open_answer(response, expected), "unclear")

    def test_classify_numeric_answers(self):
        expected = {"kind": "number", "value": Fraction(7)}
        self.assertEqual(classify_open_answer("الإجابة النهائية: ٧", expected), "correct")
        self.assertEqual(classify_open_answer("الإجابة النهائية: ٨", expected), "wrong")
        self.assertEqual(classify_open_answer("لا يمكن تحديد الناتج", expected), "unclear")

    def test_classify_variable_relations(self):
        expected = {
            "kind": "relation",
            "variable": "س",
            "operator": ">",
            "value": Fraction(9),
        }
        self.assertEqual(classify_open_answer("س > ٩", expected), "correct")
        self.assertEqual(classify_open_answer("س < ٩", expected), "wrong")
        self.assertEqual(classify_open_answer("الناتج هو ٩", expected), "unclear")

    def test_builds_balanced_sample_and_includes_missing_explanations(self):
        rows = []
        pages = {99: {"source_code": "einstein"}}
        record_id = 1
        for _ in range(12):
            rows.append(self.row(record_id, "algebra", answer="س = 4"))
            record_id += 1
        for _ in range(8):
            rows.append(self.row(record_id, "arithmetic", answer="7", explanation="شرح"))
            record_id += 1
        for _ in range(4):
            rows.append(self.row(record_id, "arithmetic", answer="7", explanation=None))
            record_id += 1

        sample = build_open_answer_sample(rows, pages)
        self.assertEqual(len(sample), 24)
        self.assertEqual(sum(row["subcategory"] == "algebra" for row in sample), 12)
        self.assertEqual(sum(row["subcategory"] == "arithmetic" for row in sample), 12)
        self.assertEqual(sum(not row.get("explanation") for row in sample), 4)
        self.assertTrue(all(row["options"] == [] for row in sample))

    def test_sample_ignores_rows_from_other_books(self):
        rows = []
        pages = {99: {"source_code": "muaser"}}
        for record_id in range(1, 25):
            rows.append(self.row(record_id, "algebra", answer="س = 4"))
        with self.assertRaises(RuntimeError):
            build_open_answer_sample(rows, pages)


    def test_includes_every_eligible_open_answer_record(self):
        rows = []
        pages = {99: {"source_code": "einstein"}}
        record_id = 1
        for _ in range(37):
            rows.append(self.row(record_id, "algebra", answer="س = 4"))
            record_id += 1
        for _ in range(47):
            rows.append(self.row(record_id, "arithmetic", answer="7", explanation="شرح"))
            record_id += 1
        for _ in range(7):
            rows.append(self.row(record_id, "arithmetic", answer="7", explanation=None))
            record_id += 1

        sample = build_open_answer_sample(rows, pages)
        self.assertEqual(len(sample), 91)
        self.assertEqual([row["id"] for row in sample], list(range(1, 92)))
        self.assertEqual(sum(row["subcategory"] == "algebra" for row in sample), 37)
        self.assertEqual(sum(row["subcategory"] == "arithmetic" for row in sample), 54)
        self.assertEqual(sum(not row.get("explanation") for row in sample), 7)



    def test_decimal_answer_with_malformed_final_marker_is_extracted(self):
        expected = parse_expected_open_answer("٩٩٩,٩٩٩٩")
        response = (
            "الجمعة النهائية: ٩٩٩,٩٩٩٩ "
            "الشرح: ١٠٠٠,٠٠٠٠ - ٠,٠٠٠١ = ٩٩٩,٩٩٩٩"
        )
        self.assertEqual(classify_open_answer(response, expected), "correct")

    def test_variable_answer_marker_ignores_later_intermediate_equation(self):
        expected = parse_expected_open_answer("س = 4")
        response = (
            "الإجابة النهائية: س = 4 طريقة الحل: "
            "5س - 2س = 9 + 3؛ 3س = 12؛ س = 12 ÷ 3 = 4"
        )
        self.assertEqual(classify_open_answer(response, expected), "correct")

    def test_numeric_answer_marker_ignores_later_same_line_calculation(self):
        expected = parse_expected_open_answer("4")
        response = (
            "الإجابة النهائية: 4 طريقة الحل: "
            "4 ÷ 2 = 2؛ 2^2 = 4؛ ولا نأخذ حالة س + ص = 2"
        )
        self.assertEqual(classify_open_answer(response, expected), "correct")

if __name__ == "__main__":
    unittest.main(verbosity=2)
