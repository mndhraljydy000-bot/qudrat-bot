import unittest
from types import SimpleNamespace

from verbal_knowledge import (
    build_verbal_analogy_context, format_analogy_section_lookup,
    parse_analogy_pairs, search_verbal_analogy_evidence,
)


class FakeRpc:
    def __init__(self, responses):
        self.responses = responses

    def rpc(self, name, args):
        rows = self.responses.get(args["query_text"], [])
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))


def row(row_id, question, options, answer=None, explanation=None,
        section_number=10, section_name="قسم تجريبي", verified=False):
    return {
        "id": row_id, "source_code": "ihab_verbal", "question_text": question,
        "options": options, "stored_answer": answer, "explanation": explanation,
        "verified": verified, "section_number": section_number,
        "section_name": section_name, "page_audit_status": "pending",
    }


class VerbalKnowledgeTests(unittest.TestCase):
    def test_parses_stem_and_bullet_options(self):
        pairs = parse_analogy_pairs("كان : صار\n* سيارة : طيارة\n* طباعة : تأليف\n* نحو : كتابة\n* حدث : زمان")
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[0]["display"], "كان : صار")
        self.assertEqual(pairs[1]["display"], "سيارة : طيارة")
        self.assertEqual(pairs[3]["display"], "نحو : كتابة")

    def test_searches_question_and_each_option_pair(self):
        query = "كان : صار\n* سيارة : طيارة\n* طباعة : تأليف\n* نحو : كتابة\n* حدث : زمان"
        exact = row(5019, "كان : صار",
                    ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
                    "سيارة : طيارة", None, 110, "الزيت")
        history = row(7001, "بندقية : رصاص", ["سيارة : طيارة", "واحة : نخلة"],
                      "واحة : نخلة", "العلاقة: احتواء", 245, "احتساب الأجر")
        responses = {
            query: [exact], "كان صار": [exact], "سيارة طيارة": [exact, history],
            "طباعة تأليف": [exact], "نحو كتابة": [exact], "حدث زمان": [exact],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertEqual(len(result["exact_rows"]), 1)
        self.assertEqual(result["exact_rows"][0]["id"], 5019)
        self.assertTrue(any(item["id"] == 7001 for item in result["rows"]))
        context = build_verbal_analogy_context(result)
        self.assertIn("ملاحظة العلاقة في ذلك السجل", context)
        self.assertIn("ليست إجابة السؤال الحالي", context)

    def test_exact_question_records_rank_before_option_only_matches(self):
        query = "كان : صار\n* سيارة : طيارة\n* طباعة : تأليف"
        exact = row(2, "كان : صار", ["سيارة : طيارة"], "سيارة : طيارة")
        option_only = row(1, "قلم : كتابة", ["كان : صار", "طباعة : تأليف"])
        responses = {
            query: [option_only, exact], "كان صار": [exact],
            "سيارة طيارة": [exact], "طباعة تأليف": [option_only, exact],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertTrue(result["rows"][0]["analogy_evidence"]["exact_stem_match"])
        self.assertEqual(result["exact_rows"][0]["id"], 2)

    def test_section_lookup_uses_exact_stem_only_and_reports_duplicates(self):
        query = "كان : صار\n* سيارة : طيارة\n* طباعة : تأليف"
        first = row(1, "كان : صار", [], section_number=110, section_name="الزيت")
        second = row(2, "كان : صار", [], section_number=112, section_name="الرازي والسفينة")
        related = row(3, "قلم : كتابة", ["كان : صار"], section_number=38, section_name="الصفدي والتقاويم")
        responses = {
            query: [first, second, related], "كان صار": [first, second, related],
            "سيارة طيارة": [], "طباعة تأليف": [],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        formatted = format_analogy_section_lookup(result)
        self.assertIn("الزيت", formatted)
        self.assertIn("الرازي والسفينة", formatted)
        self.assertNotIn("الصفدي والتقاويم", formatted)

    def test_relation_hint_is_retained_from_explanation(self):
        query = "كان : صار\n* سيارة : طيارة"
        exact = row(1, "كان : صار", ["سيارة : طيارة"], explanation="العلاقة: فئة")
        responses = {query: [exact], "كان صار": [exact], "سيارة طيارة": [exact]}
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertIn("ملاحظة العلاقة في ذلك السجل: فئة", build_verbal_analogy_context(result))

    def test_relation_hint_embedded_in_question_text_is_parsed(self):
        query = "نطفة : علقة العلاقة تصبح\n* نهر : بحر"
        exact = row(1, "نطفة : علقة العلاقة تصبح", ["نهر : بحر"])
        responses = {
            query: [exact],
            "نطفة علقة": [exact],
            "نهر بحر": [exact],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertIn(
            "ملاحظة العلاقة في ذلك السجل: تصبح",
            build_verbal_analogy_context(result),
        )

    def test_stored_answer_label_is_resolved_to_source_option_text(self):
        query = "كان : صار\n* سيارة : طيارة"
        exact = row(
            1, "كان : صار",
            [{"label": "أ", "text": "سيارة : طيارة"}, {"label": "ب", "text": "نحو : كتابة"}],
            answer="ب",
        )
        responses = {query: [exact], "كان صار": [exact], "سيارة طيارة": [exact]}
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertIn(
            "نص الخيار الذي تشير إليه الإجابة المسجلة: نحو : كتابة",
            build_verbal_analogy_context(result),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
