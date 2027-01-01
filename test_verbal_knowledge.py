import json
import unittest
from types import SimpleNamespace

from verbal_knowledge import (
    build_direct_analogy_decision,
    build_verbal_analogy_context,
    format_analogy_section_lookup,
    format_direct_analogy_answer,
    format_structured_analogy_answer,
    parse_analogy_pairs,
    search_verbal_analogy_evidence,
    should_use_direct_analogy_answer,
    format_verbal_answer_with_database_relations,
    guard_verbal_answer_consistency,
    is_verbal_analogy_question,
    direct_analogy_unresolved_reason,
    direct_analogy_source_diagnostics,
    verbal_answer_consistency_diagnostics,
    _resolved_stored_answer,
    _parse_pair_line,
    _pair_matches_with_ocr_tolerance,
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
    def test_analogy_evidence_context_does_not_disclose_source_section(self):
        pairs = parse_analogy_pairs(
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) كتابة : نحو"
        )
        source = row(
            5895,
            "كان : صار",
            ["سيارة : طيارة"],
            "سيارة : طيارة",
            section_name="سرعة البديهة",
            section_number=182,
        )
        source["analogy_evidence"] = {
            "exact_stem_match": True,
            "matched_option_indexes": [0],
            "relation_hint": "فئة",
        }
        context = build_verbal_analogy_context({
            "stem": pairs[0],
            "options": pairs[1:],
            "rows": [source],
            "exact_rows": [source],
            "option_relation_evidence": [],
        })

        self.assertNotIn("القسم:", context)
        self.assertNotIn("سرعة البديهة", context)
        self.assertNotIn("رقم 182", context)
        self.assertIn("سؤال ذلك السجل", context)

    def test_parses_stem_and_bullet_options(self):
        pairs = parse_analogy_pairs("كان : صار\n* سيارة : طيارة\n* طباعة : تأليف\n* نحو : كتابة\n* حدث : زمان")
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[0]["display"], "كان : صار")
        self.assertEqual(pairs[1]["display"], "سيارة : طيارة")
        self.assertEqual(pairs[3]["display"], "نحو : كتابة")

    def test_parses_options_collapsed_into_one_ocr_line(self):
        pairs = parse_analogy_pairs(
            "السؤال: كان : صار أ) سيارة : طيارة ب) طباعة : تأليف "
            "ج) نحو : كتابة د) حدث : زمان"
        )
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[0]["signature"], "كان␟صار")
        self.assertEqual(pairs[1]["display"], "سيارة : طيارة")
        self.assertEqual(pairs[4]["display"], "حدث : زمان")

    def test_geometry_description_is_never_retrieved_as_a_verbal_analogy(self):
        geometry_text = (
            "مثلث يضم الرؤوس : أ، ب\n"
            "المثلث الأول : أ ب ج\n"
            "المثلث الثاني : أ ج د\n"
            "أ) الزاوية الأولى : س\n"
            "ب) الزاوية الثانية : ص"
        )
        self.assertFalse(is_verbal_analogy_question(geometry_text))
        self.assertIsNone(search_verbal_analogy_evidence(FakeRpc({}), geometry_text))


    def test_telegram_poll_ocr_removes_vote_counts_and_resolves_matching_source_rows(self):
        poll_text = (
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
        pairs = parse_analogy_pairs(poll_text)
        self.assertEqual(len(pairs), 5)
        self.assertEqual(
            [pair["display"] for pair in pairs],
            [
                "كان : صار",
                "سيارة : طيارة",
                "طباعة : تأليف",
                "نحو : كتابة",
                "حدث : زمان",
            ],
        )

        first = row(
            5019, "كان : صار",
            ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "سيارة : طيارة",
        )
        second = row(
            5045, "كان : صار",
            ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "طيارة : سيارة", "فئة",
        )
        responses = {
            "كان صار": [first, second],
            "سيارة طيارة": [first, second],
            "طباعة تأليف": [first, second],
            "نحو كتابة": [first, second],
            "حدث زمان": [first, second],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), poll_text)
        self.assertEqual(len(result["options"]), 4)
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["support_count"], 2)

        answer = format_direct_analogy_answer(result)
        self.assertTrue(answer.startswith("كان : صار\nالعلاقة: فئة"))
        self.assertIn("أ) سيارة : طيارة", answer)
        self.assertIn("ب) طباعة : تأليف", answer)
        self.assertIn("ج) نحو : كتابة", answer)
        self.assertIn("د) حدث : زمان", answer)
        self.assertTrue(answer.endswith("الإجابة: أ) سيارة : طيارة"))
        self.assertNotIn("3K", answer)
        self.assertNotIn("11 : 12 PM", answer)
        self.assertNotIn("لا توجد علاقة مباشرة محفوظة", answer)
        self.assertNotIn("علاقات الخيارات حسب سجلات قاعدة البيانات", answer)


    def test_stem_only_ocr_does_not_invent_options_from_a_saved_source_row(self):
        source = row(
            3774,
            "البر : صلة الرحم",
            [
                "قتال : مبارزة",
                "إصلاح : إحسان",
                "اجتهاد : علم",
                "سحاب : نجوم",
            ],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            "البر : صلة الرحم",
            source_rows=[source],
        )
        self.assertIsNone(result)

    def test_recovers_shifted_partial_ocr_options_from_exact_source_row(self):
        ocr_text = (
            "٢. سرب : طير\n"
            "العلاقة: غير مسجلة.\n"
            "أ) أ قبيلة : رجل\n"
            "ب) ٣. صَرَة : جُلّ\n"
            "ج) ب جماعة : قوم\n"
            "د) ج إصبع : يد\n"
            "هـ) د شبل : أسد"
        )
        source = row(
            4096,
            "سرب : طير",
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({"سرب طير": [source]}),
            ocr_text,
        )
        self.assertIsNotNone(result)
        self.assertFalse(result["source_option_fallback"])
        self.assertEqual(
            [item["display"] for item in result["options"]],
            ["قبيلة : رجل"],
        )
        self.assertEqual(result["options"][0]["option_label"], "أ")
        self.assertEqual(result["exact_rows"][0]["id"], 4096)
        self.assertIsNone(build_direct_analogy_decision(result))

    def test_partial_ocr_source_fallback_rejects_an_unmatched_recognized_choice(self):
        source = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            "سرب : طير\nأ) خيار غير موجود : في المصدر",
            source_rows=[source],
        )
        self.assertIsNotNone(result)
        self.assertFalse(result["source_option_fallback"])
        self.assertEqual(len(result["options"]), 1)

    def test_source_option_fallback_abstains_when_same_stem_has_different_choice_sets(self):
        first = row(
            3774,
            "البر : صلة الرحم",
            ["قتال : مبارزة", "إصلاح : إحسان", "اجتهاد : علم", "سحاب : نجوم"],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        second = row(
            3775,
            "البر : صلة الرحم",
            ["قتال : مبارزة", "إصلاح : إحسان", "اجتهاد : معرفة", "سحاب : نجوم"],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            "البر : صلة الرحم",
            source_rows=[first, second],
        )
        self.assertIsNone(result)

    def test_partial_ocr_fallback_rejects_ambiguous_same_stem_versions(self):
        first = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        second = row(
            4097,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "غزال : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            "سرب : طير\nأ) قبيلة : رجل",
            source_rows=[first, second],
        )
        self.assertIsNotNone(result)
        self.assertFalse(result["source_option_fallback"])
        self.assertEqual(len(result["options"]), 1)

    def test_source_option_fallback_never_uses_incomplete_source_rows(self):
        incomplete = row(
            3774,
            "البر : صلة الرحم",
            ["قتال : مبارزة", "إصلاح : إحسان", "اجتهاد : علم", "سحاب : نجوم"],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        incomplete["incomplete"] = True
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            "البر : صلة الرحم",
            source_rows=[incomplete],
        )
        self.assertIsNone(result)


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

    def test_real_kan_sara_duplicates_resolve_to_category_option_without_llm_guess(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        first = row(
            3993, "كان : صار",
            ["سيارة : ناقلة", "نحو : كتابة", "نسخ : قراءة", "حدث : زمان"],
            "سيارة : ناقلة", "العلاقة: فئة", 31, "التنمية والنمو والرضاعة",
        )
        second = row(
            5019, "كان : صار",
            ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "سيارة : طيارة", None, 110, "الزيت",
        )
        third = row(
            5045, "كان : صار",
            ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "طيارة : سيارة", "فئة", 112, "الرازي والسفينة",
        )
        responses = {
            query: [first, second, third],
            "كان صار": [first, second, third],
            "سيارة طيارة": [first, second, third],
            "طباعة تأليف": [first, second, third],
            "نحو كتابة": [first, second, third],
            "حدث زمان": [first, second, third],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["relation_hint"], "فئة")
        self.assertEqual(decision["support_count"], 2)

        formatted = format_direct_analogy_answer(result)
        self.assertIn("كان : صار\nالعلاقة: فئة", formatted)
        self.assertIn("أ) سيارة : طيارة", formatted)
        self.assertNotIn("غير موثقة", formatted)


    def test_each_verbal_option_uses_its_own_source_stem_relationship(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        original = row(
            8100,
            "كان : صار",
            ["سيارة : طيارة", "طباعة : تأليف", "نحو : كتابة", "حدث : زمان"],
            "سيارة : طيارة",
            "العلاقة: فئة",
        )
        option_records = [
            row(8101, "سيارة : طيارة", [], None, "العلاقة: فئة وسائل نقل"),
            row(8102, "طباعة : تأليف", [], None, "العلاقة: ترتيب إنتاجي"),
            row(8103, "نحو : كتابة", [], None, "العلاقة: قواعد وتطبيق"),
            row(8104, "حدث : زمان", [], None, "العلاقة: ظرف زماني"),
        ]
        responses = {
            query: [original],
            "كان صار": [original],
            "سيارة طيارة": [original, option_records[0]],
            "طباعة تأليف": [original, option_records[1]],
            "نحو كتابة": [original, option_records[2]],
            "حدث زمان": [original, option_records[3]],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertEqual(
            [item["relation"] for item in result["option_relation_evidence"]],
            ["فئة وسائل نقل", "ترتيب إنتاجي", "قواعد وتطبيق", "ظرف زماني"],
        )
        answer = format_direct_analogy_answer(result)
        self.assertIn("أ) سيارة : طيارة\nب) طباعة : تأليف\nج) نحو : كتابة\nد) حدث : زمان", answer)
        self.assertNotIn("العلاقة: فئة وسائل نقل", answer)
        self.assertNotIn("ترتيب إنتاجي", answer)
        self.assertIn("الإجابة: أ) سيارة : طيارة", answer)


    def test_source_first_output_uses_database_relations_and_puts_answer_last(self):
        pairs = parse_analogy_pairs(
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        exact = row(9100, "كان : صار", [], None, "العلاقة: فئة")
        exact["analogy_evidence"] = {"relation_hint": "فئة"}
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [exact],
            "option_relation_evidence": [
                {"option_index": 0, "relation": "فئة وسائل نقل", "conflict": False,
                 "records": [{"relation": "فئة وسائل نقل", "explanation": "العلاقة: فئة وسائل نقل"}]},
                {"option_index": 1, "relation": "ترتيب إنتاجي", "conflict": False,
                 "records": [{"relation": "ترتيب إنتاجي", "explanation": "العلاقة: ترتيب إنتاجي"}]},
                {"option_index": 2, "relation": "قواعد وتطبيق", "conflict": False,
                 "records": [{"relation": "قواعد وتطبيق", "explanation": "العلاقة: قواعد وتطبيق"}]},
                {"option_index": 3, "relation": "ظرف زماني", "conflict": False,
                 "records": [{"relation": "ظرف زماني", "explanation": "العلاقة: ظرف زماني"}]},
            ],
        }
        model_answer = (
            "أ) سيارة : طيارة\n"
            "العلاقة: تحول أو تتابع مراحل\n"
            "الخيارات:\n"
            "أ) سيارة : طيارة: من فئة وسائل النقل\n"
            "ب) طباعة : تأليف: عكس الترتيب الزمني\n"
            "ج) نحو : كتابة: ارتباط علمي\n"
            "د) حدث : زمان: ظرفية\n"
            "الإجابة الصحيحة: أ) سيارة : طيارة\n"
            "سبب الاختيار: كلاهما ينتمي إلى فئة وسائل النقل."
        )
        answer = format_verbal_answer_with_database_relations(model_answer, evidence)
        self.assertTrue(answer.startswith("كان : صار\nالعلاقة: فئة"))
        self.assertLess(answer.index("العلاقة: فئة"), answer.index("أ) سيارة : طيارة"))
        self.assertLess(answer.index("د) حدث : زمان"), answer.index("الإجابة:"))
        self.assertIn("أ) سيارة : طيارة\nب) طباعة : تأليف\nج) نحو : كتابة\nد) حدث : زمان", answer)
        self.assertNotIn("العلاقة: فئة وسائل نقل", answer)
        self.assertNotIn("تتابع مراحل", answer)
        self.assertNotIn("عكس الترتيب الزمني", answer)
        self.assertIn("كلاهما ينتمي إلى فئة وسائل النقل.", answer)
        self.assertTrue(answer.endswith("كلاهما ينتمي إلى فئة وسائل النقل."))

    def test_verbal_context_never_exposes_internal_database_ids(self):
        pairs = parse_analogy_pairs("كان : صار\nأ) سيارة : طيارة\nب) حدث : زمان")
        source = row(146, "كان : صار", ["سيارة : طيارة"], "سيارة : طيارة", "العلاقة: فئة")
        result = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [source],
            "rows": [source],
            "option_relation_evidence": [],
        }
        context = build_verbal_analogy_context(result)
        self.assertNotIn("146", context)
        self.assertNotIn("معرّف السجل", context)
        self.assertNotIn("معلومة إدارية داخلية", context)

    def test_source_first_output_omits_missing_option_relations_instead_of_dumping_them(self):
        pairs = parse_analogy_pairs(
            "قلم : كتابة\n"
            "أ) كتاب : قراءة\n"
            "ب) باب : مفتاح"
        )
        exact = row(9200, "قلم : كتابة", [], None, "العلاقة: أداة واستخدام")
        exact["analogy_evidence"] = {"relation_hint": "أداة واستخدام"}
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [exact],
            "option_relation_evidence": [],
        }
        answer = format_verbal_answer_with_database_relations("أ) كتاب : قراءة", evidence)
        self.assertTrue(answer.startswith("قلم : كتابة\nالعلاقة: أداة واستخدام"))
        self.assertIn("أ) كتاب : قراءة", answer)
        self.assertIn("ب) باب : مفتاح", answer)
        self.assertNotIn("لا توجد علاقة مباشرة محفوظة", answer)
        self.assertTrue(answer.endswith("الإجابة: أ) كتاب : قراءة"))


    def test_parser_strips_repeated_trailing_option_label_without_losing_pair_text(self):
        pairs = parse_analogy_pairs(
            "صفحة : كتاب\n"
            "أ) قرية : مدينة أ\n"
            "ب) حديقة : زهور ب\n"
            "ج) انكسار : انعكاس ج\n"
            "د) شجاعة : قوة د"
        )
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[1]["display"], "قرية : مدينة")
        self.assertEqual(pairs[2]["display"], "حديقة : زهور")
        self.assertEqual(pairs[3]["display"], "انكسار : انعكاس")
        self.assertEqual(pairs[4]["display"], "شجاعة : قوة")

    def test_parser_strips_arabic_question_number_and_duplicate_option_labels(self):
        query = (
            "٢. سرب : طير\n"
            "العلاقة: غير مسجلة.\n"
            "أ) أ قبيلة : رجل\n"
            "ب) ب جماعة : قوم\n"
            "ج) ج إصبع : يد\n"
            "د) د شبل : أسد\n"
            "هـ. ٣. صَرَة : جُل"
        )
        pairs = parse_analogy_pairs(query)
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[0]["display"], "سرب : طير")
        self.assertEqual(
            [pair["display"] for pair in pairs[1:]],
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
        )

    def test_parser_ignores_arabic_timestamp_with_spaces_around_colon(self):
        pairs = parse_analogy_pairs(
            "١٢ : ٤٦\n"
            "٢. سرب : طير\n"
            "أ) أ قبيلة : رجل\n"
            "ب) ب جماعة : قوم\n"
            "ج) ج إصبع : يد\n"
            "د) د شبل : أسد"
        )
        self.assertEqual(len(pairs), 5)
        self.assertEqual(pairs[0]["display"], "سرب : طير")

    def test_numbered_arabic_analogy_retrieves_the_matching_saved_source_row(self):
        query = (
            "٢. سرب : طير\n"
            "العلاقة: غير مسجلة.\n"
            "أ) أ قبيلة : رجل\n"
            "ب) ب جماعة : قوم\n"
            "ج) ج إصبع : يد\n"
            "د) د شبل : أسد\n"
            "هـ. ٣. صَرَة : جُل"
        )
        exact = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة : مجموعة من",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({"سرب طير": [exact]}),
            query,
        )
        decision = build_direct_analogy_decision(result)
        self.assertEqual([item["display"] for item in result["options"]], [
            "قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"
        ])
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        answer = format_direct_analogy_answer(result)
        self.assertTrue(answer.startswith("سرب : طير\nالعلاقة: مجموعة من"))
        self.assertTrue(answer.endswith(
            "سبب الاختيار: القبيلة تضم رجالًا، كما أن السرب يضم طيورًا."
        ))


    def test_real_ocr_number_spacing_and_next_question_boundary_retrieves_4096(self):
        query = (
            "٢ سرب : طير\n"
            "أ) أ قبيلة : رجل\n"
            "ب) ب جماعة : قوم\n"
            "ج) ج إصبع : يد\n"
            "د) د شبل : أسد\n"
            "هـ) ٣ صَرَة : جُل"
        )
        pairs = parse_analogy_pairs(query)
        self.assertEqual(
            [pair["display"] for pair in pairs],
            [
                "سرب : طير",
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
        )
        exact = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة : مجموعة من",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            query,
            source_rows=[exact],
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["source_option_fallback"])
        self.assertEqual([item["id"] for item in result["exact_rows"]], [4096])
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        answer = format_direct_analogy_answer(result)
        self.assertTrue(answer.startswith("سرب : طير\nالعلاقة: مجموعة من"))
        self.assertTrue(answer.endswith(
            "سبب الاختيار: القبيلة تضم رجالًا، كما أن السرب يضم طيورًا."
        ))

    def test_real_ocr_unpunctuated_question_number_retrieves_3774(self):
        query = (
            "٤ البر : صلة الرحم\n"
            "أ) قتال : مبارزة\n"
            "ب) إصلاح : إحسان\n"
            "ج) اجتهاد : علم\n"
            "د) سحاب : نجوم"
        )
        exact = row(
            3774,
            "البر : صلة الرحم",
            ["قتال : مبارزة", "إصلاح : إحسان", "اجتهاد : علم", "سحاب : نجوم"],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            query,
            source_rows=[exact],
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["source_option_fallback"])
        self.assertEqual([item["id"] for item in result["exact_rows"]], [3774])
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        answer = format_direct_analogy_answer(result)
        self.assertTrue(answer.startswith("البر : صلة الرحم\nالعلاقة: من أنواعه"))
        self.assertTrue(answer.endswith(
            "سبب الاختيار: المبارزة نوع من القتال، مثلما أن صلة الرحم نوع من البر."
        ))

    def test_structured_analogy_accepts_material_to_result_with_different_intervention(self):
        pairs = parse_analogy_pairs(
            "ماء : ثلج 🟢\n"
            "اختبار سري\n"
            "فضة : ذهب\n"
            "خبز : دقيق\n"
            "تفاح : عصير\n"
            "مسمار : حديد\n"
            "أجاب 3,326 شخصًا\n"
            "5.1K 10:38 PM"
        )
        self.assertEqual(
            [pair["display"] for pair in pairs],
            [
                "ماء : ثلج",
                "فضة : ذهب",
                "خبز : دقيق",
                "تفاح : عصير",
                "مسمار : حديد",
            ],
        )
        self.assertEqual(
            [pair["option_label"] for pair in pairs[1:]],
            ["أ", "ب", "ج", "د"],
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [
                {"option_index": index, "relation": None, "records": [], "conflict": False}
                for index in range(4)
            ],
        }
        payload = {
            "stem_relation": {
                "description": "مادة أصلية تتحول إلى ناتج مشتق ذي صورة جديدة",
                "family": "material_to_derived_result",
                "direction": "source_to_result",
                "mechanism": "source_material_to_product",
                "intervention": "natural",
            },
            "options": [
                {
                    "label": "أ", "pair": "فضة : ذهب",
                    "description": "معدنان من الفئة نفسها",
                    "family": "category", "direction": "category_to_category",
                    "mechanism": "classification", "intervention": "not_applicable",
                    "matches": False, "reason": "عنصران من فئة المعادن.",
                },
                {
                    "label": "ب", "pair": "خبز : دقيق",
                    "description": "ناتج ثم مادته الأصلية",
                    "family": "material_to_source", "direction": "result_to_source",
                    "mechanism": "ingredient_origin", "intervention": "human_mediated",
                    "matches": False, "reason": "الترتيب معكوس.",
                },
                {
                    "label": "ج", "pair": "تفاح : عصير",
                    "description": "مادة أصلية تتحول إلى ناتج مشتق",
                    "family": "material_to_derived_result",
                    "direction": "source_to_result",
                    "mechanism": "source_material_to_product",
                    "intervention": "human_mediated",
                    "matches": True, "reason": "التفاح مادة أصلية والعصير ناتجها.",
                },
                {
                    "label": "د", "pair": "مسمار : حديد",
                    "description": "منتج ومادته المصنوع منها",
                    "family": "material_to_source", "direction": "result_to_source",
                    "mechanism": "composition", "intervention": "human_mediated",
                    "matches": False, "reason": "المسمار منتج والحديد مادته.",
                },
            ],
        }
        answer = format_structured_analogy_answer(json.dumps(payload, ensure_ascii=False), evidence)
        self.assertIn("ج) تفاح : عصير — العلاقة:", answer)
        self.assertIn("(يطابق)", answer)
        self.assertIn("الإجابة: ج) تفاح : عصير", answer)
        self.assertIn("تختلف وسيلة حدوثها", answer)


    def test_structured_analogy_distinguishes_natural_fruit_transition_from_material_product(self):
        pairs = parse_analogy_pairs(
            "بلح : تمر\n"
            "أ) عنب : زبيب\n"
            "ب) تفاح : عصير"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [
                {"option_index": 0, "relation": None, "records": [], "conflict": False},
                {"option_index": 1, "relation": None, "records": [], "conflict": False},
            ],
        }
        payload = {
            "stem_relation": {
                "description": "ثمرة تتحول طبيعيًا بالنضج أو التجفيف إلى صورتها اللاحقة",
                "family": "fruit_state_transition",
                "direction": "raw_fruit_to_natural_state",
                "mechanism": "natural_maturation_or_dehydration",
                "intervention": "natural",
            },
            "options": [
                {
                    "label": "أ", "pair": "عنب : زبيب",
                    "description": "العنب يتحول طبيعيًا إلى زبيب بالتجفيف",
                    "family": "fruit_state_transition",
                    "direction": "raw_fruit_to_natural_state",
                    "mechanism": "natural_maturation_or_dehydration",
                    "intervention": "natural",
                    "matches": True, "reason": "تحول طبيعي في الثمرة.",
                },
                {
                    "label": "ب", "pair": "تفاح : عصير",
                    "description": "التفاح مادة تستخدم لصنع العصير",
                    "family": "material_to_derived_result",
                    "direction": "source_to_result",
                    "mechanism": "source_material_to_product",
                    "intervention": "human_mediated",
                    "matches": False, "reason": "مادة خام إلى منتج يُصنع منها.",
                },
            ],
        }
        answer = format_structured_analogy_answer(
            json.dumps(payload, ensure_ascii=False), evidence
        )
        self.assertIn("أ) عنب : زبيب — العلاقة:", answer)
        self.assertIn("(يطابق)", answer)
        self.assertIn("ب) تفاح : عصير — العلاقة:", answer)
        self.assertIn("(لا يطابق)", answer)
        self.assertIn("الإجابة: أ) عنب : زبيب", answer)
        self.assertNotIn("الإجابة: ب)", answer)


    def test_structured_analogy_retries_schema_failures_but_not_true_ambiguity(self):
        from verbal_knowledge import should_retry_structured_analogy_answer

        self.assertTrue(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ تعذر التحقق من تحليل الخيارات المنظم."
            )
        )
        self.assertTrue(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ عدد أحكام الخيارات لا يطابق الخيارات الظاهرة."
            )
        )
        self.assertTrue(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ تحليل النموذج لا يحافظ على اتجاه وآلية العلاقة المحددة صراحة في المصدر."
            )
        )
        self.assertTrue(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ وصف العلاقة عام أو غير محدد بما يكفي للمقارنة."
            )
        )
        self.assertFalse(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ أكثر من خيار يطابق العلاقة بالمواصفات نفسها."
            )
        )
        self.assertFalse(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ لم تُقرأ جميع أحرف الخيارات بالتتابع."
            )
        )
        self.assertFalse(
            should_retry_structured_analogy_answer(
                "الإجابة: غير محسومة؛ توجد علاقات مصدرية مختلفة للزوج الأصلي."
            )
        )


    def test_structured_formatter_cannot_override_two_matching_saved_kan_sara_keys(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        options = parse_analogy_pairs(query)[1:]
        first = row(
            5019,
            "كان : صار",
            ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            answer="سيارة : طيارة",
            explanation=None,
        )
        second = row(
            5045,
            "كان : صار",
            ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            answer="طيارة : سيارة",
            explanation="العلاقة: فئة",
        )
        evidence = {
            "stem": parse_analogy_pairs(query)[0],
            "options": options,
            "exact_rows": [first, second],
            "stem_relation_evidence": {
                "relation": "فئة", "relations": ["فئة"],
                "semantic_keys": ["category"], "conflict": False,
            },
            "option_relation_evidence": [],
        }
        contradictory_model = json.dumps({
            "stem_relation": {
                "description": "انتقال إلى مرحلة تالية",
                "family": "chronological_sequence",
                "direction": "before_to_after",
                "mechanism": "temporal_progression",
                "intervention": "not_applicable",
            },
            "options": [
                {
                    "label": label, "pair": pair["display"],
                    "description": "علاقة مختلفة",
                    "family": "other_relation", "direction": "other_direction",
                    "mechanism": "other_mechanism", "intervention": "not_applicable",
                    "matches": index == 1, "reason": "تخمين من النموذج.",
                }
                for index, (label, pair) in enumerate(zip(["أ", "ب", "ج", "د"], options))
            ],
        }, ensure_ascii=False)
        answer = format_structured_analogy_answer(contradictory_model, evidence)
        self.assertIn("العلاقة: فئة", answer)
        self.assertIn("الإجابة: أ) سيارة : طيارة", answer)
        self.assertNotIn("الإجابة: ب)", answer)
        self.assertNotIn("تطور", answer)
        self.assertNotIn("مرحلة زمنية", answer)


    def test_structured_formatter_withholds_when_an_ocr_choice_is_missing(self):
        pairs = parse_analogy_pairs(
            "صفحة : كتاب\n"
            "أ) قرية : مدينة\n"
            "ب) [غير واضح]\n"
            "ج) انكسار : انعكاس\n"
            "د) شجاعة : قوة"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [],
        }
        payload = {
            "stem_relation": {
                "description": "الطرف الأول جزء من الطرف الثاني",
                "family": "part_whole",
                "direction": "part_to_whole",
                "mechanism": "part_of",
                "intervention": "not_applicable",
            },
            "options": [
                {"label": "أ", "pair": "قرية : مدينة"},
                {"label": "ج", "pair": "انكسار : انعكاس"},
                {"label": "د", "pair": "شجاعة : قوة"},
            ],
        }
        answer = format_structured_analogy_answer(
            json.dumps(payload, ensure_ascii=False), evidence
        )
        self.assertIn("لم تُقرأ جميع أحرف الخيارات بالتتابع", answer)
        self.assertIn("الإجابة: غير محسومة", answer)

    def test_structured_analogy_invalid_or_incomplete_json_never_guesses(self):
        pairs = parse_analogy_pairs(
            "ماء : ثلج\n"
            "أ) فضة : ذهب\n"
            "ب) خبز : دقيق\n"
            "ج) تفاح : عصير\n"
            "د) مسمار : حديد"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [],
        }
        answer = format_structured_analogy_answer(
            '{"stem_relation":{"description":"تحول","family":"state_transition"},'
            '"options":[]}',
            evidence,
        )
        self.assertIn("الإجابة: غير محسومة", answer)
        self.assertNotIn("الإجابة: ج)", answer)


    def test_incomplete_reversed_part_whole_record_supplies_relation_only(self):
        query = (
            "صفحة : كتاب\n"
            "أ) قرية : مدينة\n"
            "ب) حديقة : زهور\n"
            "ج) انكسار : انعكاس\n"
            "د) شجاعة : قوة"
        )
        reverse_record = row(
            4954,
            "كتاب : صفحة",
            ["مجلة : مقال", "غرفة : بيت"],
            "مجلة : مقال",
            "العلاقة: فيه",
        )
        reverse_record["incomplete"] = True
        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            query,
            source_rows=[reverse_record],
        )
        self.assertEqual(result["exact_rows"], [])
        # "فيه" is ambiguous in Arabic; preserve the source wording as a clue,
        # but do not silently convert it into a confirmed part-whole relation.
        self.assertEqual(result["stem_relation_evidence"]["relation"], "فيه")
        self.assertNotIn("contains", result["stem_relation_evidence"]["semantic_keys"])
        self.assertTrue(result["stem_relation_only"])
        self.assertIsNone(build_direct_analogy_decision(result))
        self.assertIsNone(format_direct_analogy_answer(result))
        context = build_verbal_analogy_context(result)
        self.assertIn("العلاقة المتاحة للزوج الأصلي", context)
        self.assertIn("فيه", context)
        self.assertNotIn("جزء من", context)
        self.assertIn("لا تستخدم إجابته أو خياراته كمفتاح", context)
        self.assertNotIn("مجلة : مقال", context)

        # The ambiguous reverse hint must remain relation-only, while the
        # structured language analysis may still compare the actual visible options.
        payload = {
            "stem_relation": {
                "description": "الطرف الأول جزء من الطرف الثاني",
                "family": "part_whole",
                "direction": "part_to_whole",
                "mechanism": "part_of",
                "intervention": "not_applicable",
            },
            "options": [
                {
                    "label": "أ", "pair": "قرية : مدينة",
                    "description": "القرية جزء من المدينة",
                    "family": "part_whole", "direction": "part_to_whole",
                    "mechanism": "part_of", "intervention": "not_applicable",
                    "matches": True, "reason": "جزء إلى كل.",
                },
                {
                    "label": "ب", "pair": "حديقة : زهور",
                    "description": "الحديقة تحتوي الزهور",
                    "family": "container_contents", "direction": "whole_to_contents",
                    "mechanism": "containment", "intervention": "not_applicable",
                    "matches": False, "reason": "كل إلى محتويات.",
                },
                {
                    "label": "ج", "pair": "انكسار : انعكاس",
                    "description": "ظاهرتان مختلفتان",
                    "family": "other_relation", "direction": "event_to_event",
                    "mechanism": "distinct_phenomena", "intervention": "not_applicable",
                    "matches": False, "reason": "لا توجد علاقة جزء وكل.",
                },
                {
                    "label": "د", "pair": "شجاعة : قوة",
                    "description": "صفة ودرجة",
                    "family": "property_attribute", "direction": "attribute_to_degree",
                    "mechanism": "quality", "intervention": "not_applicable",
                    "matches": False, "reason": "صفة ودرجة.",
                },
            ],
        }
        structured_answer = format_structured_analogy_answer(
            json.dumps(payload, ensure_ascii=False), result
        )
        self.assertIn(
            "العلاقة: الطرف الأول جزء من الطرف الثاني (استنتاج لغوي).",
            structured_answer,
        )
        self.assertIn("الإجابة: أ) قرية : مدينة", structured_answer)
        self.assertNotIn("الإجابة: ب)", structured_answer)


    def test_explicit_contains_label_can_be_inverted_for_reversed_relation_only_row(self):
        query = (
            "صفحة : كتاب\n"
            "أ) قرية : مدينة\n"
            "ب) حديقة : زهور"
        )
        reverse_record = row(
            4955,
            "كتاب : صفحة",
            ["مجلة : مقال", "غرفة : بيت"],
            "مجلة : مقال",
            "العلاقة: يحتوي على",
        )
        reverse_record["incomplete"] = True
        result = search_verbal_analogy_evidence(
            FakeRpc({}), query, source_rows=[reverse_record]
        )
        self.assertEqual(result["exact_rows"], [])
        self.assertEqual(result["stem_relation_evidence"]["relation"], "جزء من")
        self.assertTrue(result["stem_relation_only"])
        context = build_verbal_analogy_context(result)
        self.assertIn("جزء من", context)
        self.assertIn("لا تستخدم إجابته أو خياراته كمفتاح", context)


    def test_structured_part_whole_profile_selects_only_same_direction_option(self):
        # OCR may walk the two-column page by screen position: B, A, D, C.
        # The parser must restore the original answer-label order.
        pairs = parse_analogy_pairs(
            "صفحة : كتاب\n"
            "ب) حديقة : زهور\n"
            "أ) قرية : مدينة\n"
            "د) شجاعة : قوة\n"
            "ج) انكسار : انعكاس"
        )
        self.assertEqual(
            [pair["option_label"] for pair in pairs[1:]],
            ["أ", "ب", "ج", "د"],
        )
        self.assertEqual(
            [pair["display"] for pair in pairs[1:]],
            ["قرية : مدينة", "حديقة : زهور", "انكسار : انعكاس", "شجاعة : قوة"],
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": "جزء من", "relations": ["جزء من"],
                "semantic_keys": ["part-of"], "conflict": False,
            },
            "stem_relation_only": True,
            "option_relation_evidence": [
                {"option_index": index, "relation": None, "records": [], "conflict": False}
                for index in range(4)
            ],
        }
        payload = {
            "stem_relation": {
                "description": "الطرف الأول جزء من الطرف الثاني",
                "family": "part_whole", "direction": "part_to_whole",
                "mechanism": "part_of", "intervention": "not_applicable",
            },
            "options": [
                {
                    "label": "أ", "pair": "قرية : مدينة",
                    "description": "القرية جزء من المدينة",
                    "family": "part_whole", "direction": "part_to_whole",
                    "mechanism": "part_of", "intervention": "not_applicable",
                    "matches": True, "reason": "جزء إلى كل.",
                },
                {
                    "label": "ب", "pair": "حديقة : زهور",
                    "description": "الحديقة تحتوي الزهور",
                    "family": "container_contents", "direction": "whole_to_contents",
                    "mechanism": "containment", "intervention": "not_applicable",
                    "matches": False, "reason": "كل إلى محتويات.",
                },
                {
                    "label": "ج", "pair": "انكسار : انعكاس",
                    "description": "ظاهرتان مختلفتان",
                    "family": "other_relation", "direction": "event_to_event",
                    "mechanism": "distinct_phenomena", "intervention": "not_applicable",
                    "matches": False, "reason": "لا توجد علاقة جزء وكل.",
                },
                {
                    "label": "د", "pair": "شجاعة : قوة",
                    "description": "صفة ودرجة",
                    "family": "property_attribute", "direction": "attribute_to_degree",
                    "mechanism": "quality", "intervention": "not_applicable",
                    "matches": False, "reason": "صفة ودرجة.",
                },
            ],
        }
        answer = format_structured_analogy_answer(json.dumps(payload, ensure_ascii=False), evidence)
        self.assertIn("الإجابة: أ) قرية : مدينة", answer)
        self.assertIn("العلاقة: الطرف الأول جزء من الطرف الثاني", answer)
        self.assertIn("ب) حديقة : زهور — العلاقة:", answer)
        self.assertIn("(لا يطابق)", answer)



    def test_structured_formatter_rejects_direction_reversed_against_explicit_source(self):
        pairs = parse_analogy_pairs(
            "صفحة : كتاب\n"
            "أ) كتاب : صفحة"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": "جزء من",
                "relations": ["جزء من"],
                "semantic_keys": ["part-of"],
                "conflict": False,
            },
            "option_relation_evidence": [],
        }
        payload = {
            "stem_relation": {
                "description": "الطرف الأول كل ويأتي بعده الجزء",
                "family": "part_whole",
                "direction": "whole_to_part",
                "mechanism": "part_of",
                "intervention": "not_applicable",
            },
            "options": [
                {
                    "label": "أ",
                    "pair": "كتاب : صفحة",
                    "description": "الكتاب كل والصفحة جزء منه",
                    "family": "part_whole",
                    "direction": "whole_to_part",
                    "mechanism": "part_of",
                    "intervention": "not_applicable",
                    "matches": True,
                    "reason": "الكل إلى الجزء.",
                }
            ],
        }
        answer = format_structured_analogy_answer(
            json.dumps(payload, ensure_ascii=False), evidence
        )
        self.assertIn("لا يحافظ على اتجاه وآلية العلاقة", answer)
        self.assertIn("الإجابة: غير محسومة", answer)
        self.assertIn("(استنتاج لغوي)", answer)
        self.assertNotIn("الإجابة: أ)", answer)


    def test_review_warning_on_unrelated_candidate_does_not_block_clean_exact_answer(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        clean_one = row(
            5019, "كان : صار",
            ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "سيارة : طيارة",
        )
        clean_two = row(
            5045, "كان : صار",
            ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "طيارة : سيارة", "فئة",
        )
        unrelated = row(99001, "قلم : كتابة", [], "قلم : كتابة", "العلاقة: أداة واستخدام")
        unrelated["source_review_needs_review"] = True
        unrelated["source_review_warning"] = "warning unrelated to current question"
        responses = {
            query: [clean_one, clean_two, unrelated],
            "كان صار": [clean_one, clean_two, unrelated],
            "سيارة طيارة": [clean_one, clean_two, unrelated],
            "طباعة تأليف": [clean_one, clean_two, unrelated],
            "نحو كتابة": [clean_one, clean_two, unrelated],
            "حدث زمان": [clean_one, clean_two, unrelated],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["support_count"], 2)
        self.assertGreater(result["review_flagged_other_count"], 0)
        self.assertNotIn(99001, [item.get("id") for item in result["rows"]])

    def test_formatter_can_resolve_one_uniquely_matching_model_analysis_without_final_line(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        pairs = parse_analogy_pairs(
            "صفحة : كتاب\n"
            "أ) قرية : مدينة أ\n"
            "ب) حديقة : زهور ب\n"
            "ج) انكسار : انعكاس ج\n"
            "د) شجاعة : قوة د"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [
                {"option_index": 0, "relation": None, "records": [], "conflict": False},
                {"option_index": 1, "relation": None, "records": [], "conflict": False},
                {"option_index": 2, "relation": None, "records": [], "conflict": False},
                {"option_index": 3, "relation": None, "records": [], "conflict": False},
            ],
        }
        model_answer = (
            "العلاقة: جزء من\n"
            "أ) قرية : مدينة: جزء من مدينة (يطابق)\n"
            "ب) حديقة : زهور: كل يحتوي أجزاءً (لا يطابق)\n"
            "ج) انكسار : انعكاس: ظاهرتان مختلفتان (لا يطابق)\n"
            "د) شجاعة : قوة: صفة ودرجة (لا يطابق)"
        )
        guarded = guard_verbal_answer_consistency(model_answer)
        formatted = format_verbal_answer_with_database_relations(guarded, evidence)
        self.assertIn("العلاقة: جزء من", formatted)
        self.assertTrue(formatted.endswith("الإجابة: أ) قرية : مدينة"))
        self.assertNotIn("العلاقة: غير مسجلة.", formatted)

    def test_formatter_keeps_database_relation_ahead_of_model_inference(self):
        pairs = parse_analogy_pairs("حصان : مضمار\nأ) سيارة : شارع\nب) قدم : حذاء")
        source = row(9400, "حصان : مضمار", [], None, "العلاقة: يتحرك في")
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [source],
            "stem_relation_evidence": {
                "relation": "يتحرك في", "relations": ["يتحرك في"],
                "semantic_keys": ["movement-in"], "conflict": False,
            },
            "option_relation_evidence": [],
        }
        answer = format_verbal_answer_with_database_relations(
            "العلاقة: انتقال (استنتاج لغوي غير موثق مباشرة في القاعدة)", evidence
        )
        self.assertIn("العلاقة: يتحرك في", answer)
        self.assertNotIn("العلاقة: انتقال", answer)
        self.assertNotIn("العلاقة: انتقال", answer)

    def test_parser_preserves_duplicate_options_and_original_positions(self):
        pairs = parse_analogy_pairs(
            "قلم : كتابة\nأ) سيارة : شارع\nب) سيارة : شارع\nج) بيت : باب"
        )
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[1]["signature"], pairs[2]["signature"])
        self.assertEqual(pairs[3]["display"], "بيت : باب")

    def test_example_horse_track_uses_saved_relation_and_answers_new_options_cleanly(self):
        query = (
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        pairs = parse_analogy_pairs(query)
        saved = row(
            9801,
            "حصان : مضمار",
            ["طائرة : سماء", "سفينة : بحر", "قطار : سكة", "سيارة : طريق"],
            "قطار : سكة",
            "العلاقة: يتحرك في",
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [saved],
            "rows": [saved],
            "stem_relation_evidence": {
                "relation": "يتحرك في",
                "relations": ["يتحرك في"],
                "semantic_keys": ["movement-in"],
                "conflict": False,
            },
            "option_relation_evidence": [],
        }
        model_answer = (
            "حصان : مضمار\n"
            "العلاقة: يتحرك في\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة\n"
            "تحليل الخيارات للتحقق:\n"
            "أ) اتحاد : قوة: قوة وصفة (لا يطابق)\n"
            "ب) سيارة : شارع: تتحرك السيارة في الشارع (يطابق)\n"
            "ج) قدم : حذاء: يلبس في (لا يطابق)\n"
            "د) خشب : طاولة: مادة وصناعة (لا يطابق)\n"
            "الإجابة الصحيحة: ب) سيارة : شارع\n"
            "سبب الاختيار: السيارة تسير في شارع، كما يسير الحصان في المضمار."
        )
        from verbal_knowledge import guard_verbal_answer_consistency

        guarded = guard_verbal_answer_consistency(model_answer)
        formatted = format_verbal_answer_with_database_relations(guarded, evidence)
        self.assertEqual(
            formatted,
            "حصان : مضمار\n"
            "العلاقة: يتحرك في\n\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة\n\n"
            "الإجابة: ب) سيارة : شارع\n\n"
            "سبب الاختيار: السيارة تسير في شارع، كما يسير الحصان في المضمار.",
        )

    def test_analysis_section_can_classify_current_options_without_repeating_their_text(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        pairs = parse_analogy_pairs(
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        response = (
            "العلاقة: يتحرك في\n"
            "تحليل الخيارات للتحقق:\n"
            "أ) لا يطابق؛ علاقة صفة ووصف.\n"
            "ب) يطابق؛ السيارة تسير في الشارع.\n"
            "ج) لا يطابق؛ علاقة استعمال ولبس.\n"
            "د) لا يطابق؛ علاقة مادة وصناعة.\n"
            "الإجابة الصحيحة: ب) سيارة : شارع"
        )
        guarded = guard_verbal_answer_consistency(response, options=pairs[1:])
        self.assertEqual(guarded, response)

    def test_sparse_options_accept_explicit_judgment_markers_without_analysis_heading(self):
        pairs = parse_analogy_pairs(
            "حرب : رجال\n"
            "أ) جمال : نساء\n"
            "ب) غابة : غزال\n"
            "د) سيارة : بنزين"
        )
        response = (
            "العلاقة: يحتاج إلى (استنتاج لغوي غير موثق مباشرة في القاعدة)\n"
            "أ) [الحكم: لا يطابق] علاقة صفة ووصف.\n"
            "ب) [الحكم: لا يطابق] علاقة موطن وكائن حي.\n"
            "د) [الحكم: يطابق] السيارة تحتاج إلى البنزين.\n"
            "الإجابة الصحيحة: د) سيارة : بنزين"
        )
        diagnostics = verbal_answer_consistency_diagnostics(response, options=pairs[1:])
        self.assertTrue(diagnostics["accepted"])
        self.assertEqual(diagnostics["unique_analysis_index"], 2)
        self.assertEqual(diagnostics["selected_option_index"], 2)
        self.assertEqual(
            diagnostics["analysis_statuses"],
            {"0": "لا يطابق", "1": "لا يطابق", "2": "يطابق"},
        )
        self.assertEqual(guard_verbal_answer_consistency(response, options=pairs[1:]), response)

    def test_source_answer_variant_resolves_only_with_two_independent_exact_stem_records(self):
        pairs = parse_analogy_pairs(
            "الكف : المنع\n"
            "أ) اليد : القبض\n"
            "ب) القبض : البسط\n"
            "ج) النور : الضياء\n"
            "د) الشتاء : الخريف"
        )
        first = row(
            3965,
            "الكف : المنع",
            ["السابق : اللاحق", "النور : الضياء", "القبض : البسط", "الشتاء : الخريف"],
            "النور : الضياء",
            "العلاقة: ترادف",
        )
        second = row(
            4252,
            "الكف : المنع",
            ["السابق : اللاحق", "النور : الضياء", "القبض : البسط", "شتاء : خريف"],
            "النور : الضياء",
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [first, second],
            "stem_relation_evidence": {
                "relation": "ترادف",
                "relations": ["ترادف"],
                "semantic_keys": ["synonymy"],
                "conflict": False,
            },
            "option_relation_evidence": [],
        }

        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertTrue(decision["matched_by_source_answer_variant"])
        self.assertEqual(decision["option_index"], 2)

        formatted = format_verbal_answer_with_database_relations(
            "لا أستطيع اعتماد الخيار أ)؛ لم يثبت التطابق الوحيد.",
            evidence,
        )
        self.assertIn("الإجابة: ج) النور : الضياء", formatted)
        self.assertNotIn("غير محسومة", formatted)

    def test_direct_analogy_maps_unlabelled_source_answer_to_labelled_saved_option(self):
        query = (
            "شجر : صمغ\n"
            "أ) حوت : عنبر\n"
            "ب) كأس : ماء\n"
            "ج) سيارة : وقود\n"
            "د) مطر : غيمة"
        )
        pairs = parse_analogy_pairs(query)
        source = row(
            3797,
            "شجر : صمغ",
            [
                "أ) حوت : عنبر",
                "ب) كأس : ماء",
                "ج) سيارة : وقود",
                "د) مطر : غيمة",
            ],
            "حوت : عنبر",
            "العلاقة: نستخرج منه",
        )
        resolved_answer = _resolved_stored_answer(source)
        self.assertEqual(
            [pair["display"] for pair in pairs],
            ["شجر : صمغ", "حوت : عنبر", "كأس : ماء", "سيارة : وقود", "مطر : غيمة"],
        )
        self.assertEqual(resolved_answer, "أ) حوت : عنبر")
        self.assertTrue(
            _pair_matches_with_ocr_tolerance(
                pairs[1], _parse_pair_line(resolved_answer)
            )
        )
        match_indexes = [
            index for index, option in enumerate(pairs[1:])
            if _pair_matches_with_ocr_tolerance(
                option, _parse_pair_line(resolved_answer)
            )
        ]
        self.assertEqual(match_indexes, [0])
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [source],
            "option_relation_evidence": [],
        }

        diagnostics = direct_analogy_source_diagnostics(evidence)
        decision = build_direct_analogy_decision(evidence)

        self.assertEqual(diagnostics["resolved_answers"], 1)
        self.assertEqual(diagnostics["parsed_answers"], 1)
        self.assertEqual(diagnostics["mapped_answers"], 1)
        self.assertEqual(diagnostics["row_match_indexes"], [{"id": 3797, "indexes": [0]}])
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["option"]["display"], "حوت : عنبر")

    def test_source_answer_variant_can_resolve_from_one_exact_complete_record(self):
        pairs = parse_analogy_pairs(
            "الكف : المنع\n"
            "أ) اليد : القبض\n"
            "ب) القبض : البسط\n"
            "ج) النور : الضياء\n"
            "د) الخريف : الشتاء"
        )
        saved = row(
            3965,
            "الكف : المنع",
            ["السابق : اللاحق", "النور : الضياء", "القبض : البسط", "الشتاء : الخريف"],
            "النور : الضياء",
            "العلاقة: ترادف",
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [saved],
            "stem_relation_evidence": {
                "relation": "ترادف", "relations": ["ترادف"],
                "semantic_keys": ["synonymy"], "conflict": False,
            },
            "option_relation_evidence": [],
        }
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertTrue(decision["matched_by_source_answer_variant"])
        self.assertEqual(decision["option_index"], 2)
        diagnostics = direct_analogy_source_diagnostics(evidence)
        self.assertEqual(diagnostics["eligible_exact_rows"], 1)
        self.assertEqual(diagnostics["resolved_answers"], 1)
        self.assertEqual(diagnostics["mapped_answers"], 1)
        self.assertEqual(diagnostics["row_match_indexes"], [{"id": 3965, "indexes": [2]}])

    def test_horse_track_uses_two_real_source_versions_and_marked_route_explanation(self):
        question = (
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        explained = row(
            3600,
            "حصان : مضمار",
            ["طائرة : سماء", "سفينة : بحر", "قطار : سكة", "سيارة : طريق"],
            "قطار : سكة",
            "العلاقة: يتحرك في (الإجابة ج هي الأصح لأن المضمار والسكة مسارات محددة على عكس باقي الخيارات المفتوحة ويمكن التحرك فيها بحرية)",
        )
        explained["source_page_id"] = 327
        corroborating = row(
            6504,
            "حصان : مضمار العلاقة : يسير في",
            [
                {"text": "سواد : ليل", "label": "أ"},
                {"text": "نجم : فلك", "label": "ب"},
                {"text": "بياض : ثلج", "label": "ج"},
            ],
            "ب",
        )
        corroborating["source_page_id"] = 977

        evidence = search_verbal_analogy_evidence(
            FakeRpc({"حصان مضمار": [explained, corroborating]}),
            question,
        )
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertTrue(decision["matched_by_source_explanation"])
        self.assertEqual(decision["option_index"], 1)

        formatted = format_direct_analogy_answer(evidence)
        self.assertIn("الإجابة: ب) سيارة : شارع", formatted)
        self.assertIn(
            "سبب الاختيار: السيارة تسير في الشارع، كما أن الحصان يسير في المضمار.",
            formatted,
        )
        self.assertNotIn("الإجابة ج هي الأصح", formatted)
        self.assertNotIn("غير محسومة", formatted)

        single_page_evidence = search_verbal_analogy_evidence(
            FakeRpc({"حصان مضمار": [explained]}),
            question,
        )
        self.assertIsNone(build_direct_analogy_decision(single_page_evidence))

    def test_bidi_and_nested_duplicate_option_markers_preserve_source_answer(self):
        question = (
            "\u200fسرب : طير\n"
            "\u061cA) \u200fأ) قبيلة : رجل\n"
            "\u200fB) \u200fب) جماعة : قوم\n"
            "\u200fC) \u200fج) إصبع : يد\n"
            "\u200fD) \u200fد) شبل : أسد"
        )
        pairs = parse_analogy_pairs(question)
        self.assertEqual(
            [pair["display"] for pair in pairs],
            [
                "سرب : طير",
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
        )
        self.assertEqual(
            [pair["option_label"] for pair in pairs[1:]],
            ["أ", "ب", "ج", "د"],
        )

        source = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        source["source_page_id"] = 442
        result = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [source],
            "option_relation_evidence": [],
        }
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        formatted = format_direct_analogy_answer(result)
        self.assertIn("الإجابة: أ) قبيلة : رجل", formatted)
        self.assertNotIn("أ) أ قبيلة", formatted)
        self.assertNotIn("ب) ب جماعة", formatted)

    def test_sarb_source_matches_full_option_set_after_bounded_arabic_ocr_variants(self):
        question = (
            "\u2060سرب : طير\n"
            "A) \u2060أ) قبيله : رجل\n"
            "B) \u2060ب) جماعه : قوم\n"
            "C) \u2060ج) اصبع : يد\n"
            "D) \u2060د) شبل : أسد"
        )
        source = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        source["source_page_id"] = 442

        evidence = search_verbal_analogy_evidence(
            FakeRpc({}),
            question,
            source_rows=[source],
        )
        self.assertIsNotNone(evidence)
        self.assertTrue(evidence["source_option_fallback"])
        self.assertEqual(
            [item["display"] for item in evidence["options"]],
            [
                "قبيله : رجل",
                "جماعه : قوم",
                "اصبع : يد",
                "شبل : أسد",
            ],
        )
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        formatted = format_direct_analogy_answer(evidence)
        self.assertIn("الإجابة: أ) قبيله : رجل", formatted)
        self.assertIn("سبب الاختيار:", formatted)

    def test_war_men_analogy_accepts_latin_sparse_labels_and_explicit_synonym_judgments(self):
        question = (
            "حرب : رجال\n"
            "A) جمال : نساء\n"
            "B) غابة : غزال\n"
            "D) سيارة : بنزين"
        )
        pairs = parse_analogy_pairs(question)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(
            [pair["option_label"] for pair in pairs[1:]],
            ["أ", "ب", "د"],
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None,
                "relations": [],
                "semantic_keys": [],
                "conflict": False,
            },
            "option_relation_evidence": [],
        }
        model_answer = (
            "العلاقة: مكان مشاركة أو تواجد (استنتاج لغوي)\n"
            "تحليل الخيارات للتحقق:\n"
            "A) جمال : نساء: صفة وارتباط (لا يطابق)\n"
            "B) غابة : غزال: موطن الحيوان (ينطبق)\n"
            "D) سيارة : بنزين: وقود واحتياج (لا ينطبق)\n"
            "الإجابة الصحيحة: B) غابة : غزال\n"
            "سبب الاختيار: الغابة موطن الغزال، كما أن الحرب مكان وجود الرجال."
        )
        diagnostics = verbal_answer_consistency_diagnostics(
            model_answer, options=pairs[1:]
        )
        self.assertTrue(diagnostics["accepted"])
        self.assertEqual(diagnostics["selected_option_index"], 1)
        self.assertEqual(diagnostics["unique_analysis_index"], 1)
        self.assertEqual(diagnostics["analysis_count"], 3)

        guarded = guard_verbal_answer_consistency(
            model_answer, options=pairs[1:]
        )
        self.assertEqual(guarded, model_answer)
        formatted = format_verbal_answer_with_database_relations(
            guarded, evidence
        )
        self.assertIn("الإجابة: ب) غابة : غزال", formatted)
        self.assertIn("سبب الاختيار: الغابة موطن الغزال", formatted)
        self.assertNotIn("الإجابة: ج)", formatted)

    def test_english_ocr_labels_with_duplicate_arabic_markers_resolve_sarb_answer(self):
        question = (
            "سرب : طير\n"
            "A) أ قبيلة : رجل\n"
            "B) ب جماعة : قوم\n"
            "C) ج إصبع : يد\n"
            "D) د شبل : أسد"
        )
        source = row(
            4096,
            "سرب : طير",
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            "قبيلة : رجل",
            "العلاقة: مجموعة من",
        )
        source["source_page_id"] = 442

        evidence = search_verbal_analogy_evidence(
            FakeRpc({}),
            question,
            source_rows=[source],
        )

        self.assertIsNotNone(evidence)
        self.assertEqual(
            [item["display"] for item in evidence["options"]],
            ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
        )
        self.assertEqual(
            [item["option_label"] for item in evidence["options"]],
            ["أ", "ب", "ج", "د"],
        )
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)

        formatted = format_direct_analogy_answer(evidence)
        self.assertIn("الإجابة: أ) قبيلة : رجل", formatted)
        self.assertIn(
            "سبب الاختيار: القبيلة تضم رجالًا، كما أن السرب يضم طيورًا.",
            formatted,
        )
        self.assertNotIn("أ قبيلة", formatted)
        self.assertNotIn("ب جماعة", formatted)

    def test_kind_of_analogy_explanation_is_applied_to_both_pairs_and_separated(self):
        question = (
            "البر : صلة الرحم\n"
            "أ) قتال : مبارزة\n"
            "ب) إصلاح : إحسان\n"
            "ج) اجتهاد : علم\n"
            "د) سحاب : نجوم"
        )
        source = row(
            3774,
            "البر : صلة الرحم",
            ["قتال : مبارزة", "إصلاح : إحسان", "اجتهاد : علم", "سحاب : نجوم"],
            "قتال : مبارزة",
            "العلاقة: من أنواعه",
        )
        source["source_page_id"] = 369

        evidence = search_verbal_analogy_evidence(
            FakeRpc({}),
            question,
            source_rows=[source],
        )
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)

        formatted = format_direct_analogy_answer(evidence)
        self.assertIn("الإجابة: أ) قتال : مبارزة", formatted)
        self.assertIn(
            "\n\nسبب الاختيار: المبارزة نوع من القتال، مثلما أن صلة الرحم نوع من البر.",
            formatted,
        )
        self.assertTrue(formatted.endswith(
            "سبب الاختيار: المبارزة نوع من القتال، مثلما أن صلة الرحم نوع من البر."
        ))

    def test_source_answer_variant_survives_hamza_loss_in_ocr(self):
        question = (
            "الكف : المنع\n"
            "أ) اليد : القبض (السابق : اللاحق\n"
            "ب) القبض : البسط\n"
            "ج) النور : الضيا\n"
            "د) الشتاء : الخريف"
        )
        first = row(
            3965,
            "الكف : المنع",
            ["السابق : اللاحق", "النور : الضياء", "القبض : البسط", "الشتاء : الخريف"],
            "النور : الضياء",
            "العلاقة: ترادف",
        )
        first["source_page_id"] = 412
        second = row(
            4252,
            "الكف : المنع",
            ["السابق : اللاحق", "النور : الضياء", "القبض : البسط", "شتاء : خريف"],
            "النور : الضياء",
        )
        second["source_page_id"] = 480

        evidence = search_verbal_analogy_evidence(
            FakeRpc({"الكف المنع": [first, second]}),
            question,
        )
        decision = build_direct_analogy_decision(evidence)
        self.assertEqual(decision["status"], "supported")
        self.assertTrue(decision["matched_by_source_answer_variant"])
        self.assertEqual(decision["option_index"], 2)
        formatted = format_direct_analogy_answer(evidence)
        self.assertIn("الإجابة: ج) النور : الضيا", formatted)

    def test_parser_keeps_visible_options_and_original_labels_when_one_choice_is_unreadable(self):
        pairs = parse_analogy_pairs(
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) [غير واضح]\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        self.assertEqual(
            [pair["display"] for pair in pairs],
            [
                "حصان : مضمار",
                "اتحاد : قوة",
                "قدم : حذاء",
                "خشب : طاولة",
            ],
        )
        self.assertEqual(
            [pair["option_label"] for pair in pairs[1:]],
            ["أ", "ج", "د"],
        )
        answer = format_verbal_answer_with_database_relations(
            "العلاقة: يتحرك في (استنتاج لغوي غير موثق مباشرة في القاعدة)",
            {
                "stem": pairs[0],
                "options": pairs[1:],
                "exact_rows": [],
                "stem_relation_evidence": {
                    "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
                },
                "option_relation_evidence": [],
            },
        )
        self.assertIn("أ) اتحاد : قوة", answer)
        self.assertIn("ج) قدم : حذاء", answer)
        self.assertIn("د) خشب : طاولة", answer)
        self.assertNotIn("ب) قدم : حذاء", answer)

    def test_model_answer_label_maps_to_visible_option_when_earlier_choice_is_missing(self):
        from verbal_knowledge import _selected_option_from_answer, _model_option_analysis

        options = parse_analogy_pairs(
            "حصان : مضمار\nأ) اتحاد : قوة\nب) [غير واضح]\nج) قدم : حذاء"
        )[1:]
        response = (
            "أ) اتحاد : قوة: لا يطابق\n"
            "ج) قدم : حذاء: يتحرك في (يطابق)\n"
            "الإجابة الصحيحة: ج) قدم : حذاء"
        )
        self.assertEqual(_selected_option_from_answer(response, options), 1)
        analysis = _model_option_analysis(response, options)
        self.assertEqual(analysis[1]["status"], "يطابق")

    def test_direct_answer_is_blocked_when_relation_evidence_contradicts_the_source_key(self):
        source = row(
            7002,
            "حصان : مضمار",
            ["اتحاد : قوة", "سيارة : شارع"],
            "اتحاد : قوة",
            "العلاقة: يتحرك في",
        )
        result = {
            "exact_rows": [source],
            "options": parse_analogy_pairs(
                "حصان : مضمار\nأ) اتحاد : قوة\nب) سيارة : شارع"
            )[1:],
            "option_relation_evidence": [{
                "option_index": 0,
                "relation": "صفة وموصوف",
                "semantic_keys": ["attribute"],
                "conflict": False,
            }],
        }
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "conflict")
        self.assertEqual(
            decision["reason"],
            "stored_answer_conflicts_with_relation_evidence",
        )

    def test_incomplete_exact_source_rows_cannot_resolve_a_direct_answer(self):
        source = row(
            7001,
            "كان : صار",
            ["سيارة : شارع", "بيت : باب"],
            "سيارة : شارع",
            "العلاقة: يحتاج إلى",
        )
        source["incomplete"] = True
        result = {
            "exact_rows": [source],
            "options": parse_analogy_pairs(
                "كان : صار\nأ) سيارة : شارع\nب) بيت : باب"
            )[1:],
        }
        self.assertIsNone(build_direct_analogy_decision(result))

    def test_model_option_breakdown_without_final_answer_does_not_select_first_option(self):
        from verbal_knowledge import _selected_option_from_answer

        pairs = parse_analogy_pairs(
            "حصان : مضمار\nأ) اتحاد : قوة\nب) سيارة : شارع\nج) قدم : حذاء\nد) خشب : طاولة"
        )
        response = (
            "أ) اتحاد : قوة: قوة وصفة (لا يطابق)\n"
            "ب) سيارة : شارع: يتحرك في (يطابق)\n"
            "ج) قدم : حذاء: يلبس في (لا يطابق)\n"
            "د) خشب : طاولة: مصنوع من (لا يطابق)"
        )
        self.assertIsNone(_selected_option_from_answer(response, pairs[1:]))

    def test_model_explicit_final_answer_uses_its_final_label(self):
        from verbal_knowledge import _selected_option_from_answer

        pairs = parse_analogy_pairs(
            "حصان : مضمار\nأ) اتحاد : قوة\nب) سيارة : شارع"
        )
        response = (
            "أ) اتحاد : قوة: لا يطابق\n"
            "ب) سيارة : شارع: يطابق\n"
            "الإجابة الصحيحة: ب) سيارة : شارع"
        )
        self.assertEqual(_selected_option_from_answer(response, pairs[1:]), 1)

    def test_guard_veto_preserves_relation_analysis_for_final_formatter(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        pairs = parse_analogy_pairs(
            "ماء : ثلج\n"
            "أ) فضة : ذهب\n"
            "ب) خبز : دقيق"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": None, "relations": [], "semantic_keys": [], "conflict": False,
            },
            "option_relation_evidence": [
                {"option_index": 0, "relation": None, "records": [], "conflict": False},
                {"option_index": 1, "relation": None, "records": [], "conflict": False},
            ],
        }
        response = (
            "العلاقة: تحول من سائل إلى صلب\n"
            "أ) فضة : ذهب: تصنيف مواد (لا يطابق)\n"
            "ب) خبز : دقيق: مادة خام ومنتج (يطابق)\n"
            "الإجابة الصحيحة: أ) فضة : ذهب"
        )
        guarded = guard_verbal_answer_consistency(response)
        self.assertTrue(guarded.startswith("لا أستطيع اعتماد الخيار أ"))
        formatted = format_verbal_answer_with_database_relations(guarded, evidence)
        self.assertIn("العلاقة: تحول من سائل إلى صلب", formatted)
        self.assertIn("أ) فضة : ذهب", formatted)
        self.assertIn("ب) خبز : دقيق", formatted)
        self.assertNotIn("تصنيف مواد", formatted)
        self.assertIn("الإجابة: ب) خبز : دقيق", formatted)
        self.assertNotIn("غير محسومة", formatted)
        self.assertNotIn("الإجابة: أ) فضة : ذهب", formatted)

    def test_guard_rejects_answer_when_another_option_is_the_only_match(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        response = (
            "أ) سيارة : شارع: علاقة انتقال (لا يطابق)\n"
            "ب) حصان : مضمار: علاقة انتقال (يطابق)\n"
            "الإجابة الصحيحة: أ) سيارة : شارع"
        )
        guarded = guard_verbal_answer_consistency(response)
        self.assertIn("لا أستطيع اعتماد الخيار أ", guarded)

    def test_option_recheck_prompt_requires_complete_labelled_option_audit(self):
        from verbal_knowledge import build_verbal_option_recheck_prompt

        prompt = build_verbal_option_recheck_prompt(
            "ريال : دينار\nأ) سفينة : مسافر\nب) باب : مفتاح\nج) ساعة : حائط\nد) سوار : عقد",
            "لا يوجد سجل مباشر لكل الخيارات.",
            "العلاقة: فئة\nالإجابة: د) سوار : عقد",
        )
        self.assertIn("تحليل الخيارات للتحقق", prompt)
        self.assertIn("[الحكم: يطابق]", prompt)
        self.assertIn("[الحكم: لا يطابق]", prompt)
        self.assertIn("ريال : دينار", prompt)
        self.assertIn("لا تتمسك بإجابتك السابقة", prompt)

    def test_complete_recheck_analysis_accepts_the_unique_matching_current_option(self):
        from verbal_knowledge import (
            parse_analogy_pairs,
            verbal_answer_consistency_diagnostics,
        )

        pairs = parse_analogy_pairs(
            "ريال : دينار\n"
            "أ) سفينة : مسافر\n"
            "ب) باب : مفتاح\n"
            "ج) ساعة : حائط\n"
            "د) سوار : عقد"
        )
        response = (
            "العلاقة: كلاهما عنصر من فئة نقدية واحدة\n"
            "تحليل الخيارات للتحقق:\n"
            "أ) [الحكم: لا يطابق] علاقة وسيلة نقل بالراكب\n"
            "ب) [الحكم: لا يطابق] علاقة مدخل بأداة فتح\n"
            "ج) [الحكم: لا يطابق] علاقة ساعة بمكان تعليقها\n"
            "د) [الحكم: يطابق] كلاهما نوع من الحلي والزينة\n"
            "الإجابة الصحيحة: د) سوار : عقد\n"
            "سبب الاختيار: كلاهما اسمان لنوعين من الحلي، مثل كون الريال والدينار نوعين من العملة."
        )
        diagnostics = verbal_answer_consistency_diagnostics(response, options=pairs[1:])
        self.assertTrue(diagnostics["accepted"])
        self.assertEqual(diagnostics["selected_option_index"], 3)
        self.assertEqual(diagnostics["unique_analysis_index"], 3)

    def test_recheck_analysis_cannot_accept_multiple_matching_options(self):
        from verbal_knowledge import (
            parse_analogy_pairs,
            verbal_answer_consistency_diagnostics,
        )

        pairs = parse_analogy_pairs(
            "ريال : دينار\n"
            "أ) سفينة : مسافر\n"
            "ب) باب : مفتاح\n"
            "ج) ساعة : حائط\n"
            "د) سوار : عقد"
        )
        response = (
            "العلاقة: فئتان من أشياء مرتبطة\n"
            "تحليل الخيارات للتحقق:\n"
            "أ) [الحكم: لا يطابق] علاقة وسيلة نقل بالراكب\n"
            "ب) [الحكم: لا يطابق] علاقة مدخل بأداة فتح\n"
            "ج) [الحكم: يطابق] كلاهما مما يرتبط بالوقت\n"
            "د) [الحكم: يطابق] كلاهما من الحلي\n"
            "الإجابة الصحيحة: د) سوار : عقد"
        )
        diagnostics = verbal_answer_consistency_diagnostics(response, options=pairs[1:])
        self.assertFalse(diagnostics["accepted"])
        self.assertIsNone(diagnostics["unique_analysis_index"])

    def test_guard_rejects_answer_when_no_unique_matching_option_is_explained(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        response = (
            "أ) سيارة : شارع: علاقة انتقال (يطابق)\n"
            "ب) حصان : مضمار: علاقة انتقال (يطابق)\n"
            "الإجابة الصحيحة: أ) سيارة : شارع"
        )
        guarded = guard_verbal_answer_consistency(response)
        self.assertIn("لا أستطيع اعتماد الخيار أ", guarded)

    def test_unique_database_relation_evidence_can_resolve_after_model_guard_veto(self):
        from verbal_knowledge import format_verbal_answer_with_database_relations

        pairs = parse_analogy_pairs(
            "حصان : مضمار\nأ) اتحاد : قوة\nب) سيارة : شارع"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": "يتحرك في",
                "relations": ["يتحرك في"],
                "semantic_keys": ["movement-in"],
                "conflict": False,
            },
            "option_relation_evidence": [{
                "option_index": 1,
                "relation": "يتحرك في",
                "semantic_keys": ["movement-in"],
                "conflict": False,
            }],
        }
        guarded = "لا أستطيع اعتماد الخيار أ)؛ لم يثبت التطابق الوحيد."
        formatted = format_verbal_answer_with_database_relations(guarded, evidence)
        self.assertIn("العلاقة: يتحرك في", formatted)
        self.assertIn("الإجابة: ب) سيارة : شارع", formatted)
        self.assertNotIn("غير محسومة", formatted)

    def test_synonym_source_evidence_resolves_the_synonym_option_after_guard_veto(self):
        pairs = parse_analogy_pairs(
            "الكف : المنع\n"
            "أ) السابق : اللاحق\n"
            "ب) القبض : البسط\n"
            "ج) النور : الضياء\n"
            "د) الشتاء : الخريف"
        )
        evidence = {
            "stem": pairs[0],
            "options": pairs[1:],
            "exact_rows": [],
            "stem_relation_evidence": {
                "relation": "ترادف",
                "relations": ["ترادف"],
                "semantic_keys": ["synonymy"],
                "conflict": False,
            },
            "option_relation_evidence": [
                {"option_index": 0, "relation": "تتابع", "semantic_keys": ["sequence"], "conflict": False},
                {"option_index": 1, "relation": "تضاد", "semantic_keys": ["antonym"], "conflict": False},
                {"option_index": 2, "relation": "ترادف", "semantic_keys": ["synonymy"], "conflict": False},
                {"option_index": 3, "relation": "تتابع زمني", "semantic_keys": ["sequence"], "conflict": False},
            ],
        }
        guarded = "لا أستطيع اعتماد الخيار أ)؛ لم يثبت التطابق الوحيد."
        formatted = format_verbal_answer_with_database_relations(guarded, evidence)
        self.assertIn("الإجابة: ج) النور : الضياء", formatted)
        self.assertNotIn("غير محسومة", formatted)

    def test_model_answer_guard_accepts_bullets_bold_and_bidi_markers_with_current_options(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        pairs = parse_analogy_pairs(
            "حصان : مضمار\n"
            "أ) اتحاد : قوة\n"
            "ب) سيارة : شارع\n"
            "ج) قدم : حذاء\n"
            "د) خشب : طاولة"
        )
        response = (
            "العلاقة: يتحرك في\n"
            "• **أ) اتحاد : قوة** — قوة ووصف (لا يطابق)\n"
            "• **ب) سيارة : شارع** — تتحرك السيارة في الشارع (يطابق)\n"
            "• **ج) قدم : حذاء** — يلبس في (لا يطابق)\n"
            "• **د) خشب : طاولة** — مادة وصناعة (لا يطابق)\n"
            "الإجابة الصحيحة: **ب) سيارة : شارع**\u200e"
        )
        guarded = guard_verbal_answer_consistency(response, options=pairs[1:])
        self.assertEqual(guarded, response)

    def test_model_answer_guard_still_rejects_two_matching_options_with_current_options(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        pairs = parse_analogy_pairs(
            "حصان : مضمار\nأ) سيارة : شارع\nب) قطار : سكة"
        )
        response = (
            "• أ) سيارة : شارع: يتحرك في (يطابق)\n"
            "• ب) قطار : سكة: يتحرك في (يطابق)\n"
            "الإجابة الصحيحة: أ) سيارة : شارع"
        )
        guarded = guard_verbal_answer_consistency(response, options=pairs[1:])
        self.assertTrue(guarded.startswith("لا أستطيع اعتماد الخيار أ"))

    def test_verbal_answer_guard_rejects_choice_marked_as_nonmatching(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        response = (
            "العلاقة: تحول / تغير مرحلي\n"
            "أ) سيارة : طيارة: فئة وسائل نقل (لا يطابق)\n"
            "ب) طباعة : تأليف: تتابع مرحلي عكسي (لا يطابق)\n"
            "ج) نحو : كتابة: ارتباط علمي (لا يطابق)\n"
            "د) حدث : زمان: ظرفية واقتران (لا يطابق)\n"
            "الخيار الأقرب أو المعتمد في اختبارات التليجرام: أ) سيارة : طيارة"
        )
        guarded = guard_verbal_answer_consistency(response)
        self.assertIn("لا أستطيع اعتماد الخيار أ", guarded)
        self.assertIn("لن أختار الخيار الأقرب بالتخمين", guarded)
        self.assertNotIn("الإجابة المعتمدة: أ)", guarded)

    def test_verbal_answer_guard_keeps_a_choice_not_marked_as_nonmatching(self):
        from verbal_knowledge import guard_verbal_answer_consistency

        response = (
            "أ) سيارة : طيارة (لا يطابق)\n"
            "ب) طباعة : تأليف (يطابق)\n"
            "الإجابة الصحيحة: ب) طباعة : تأليف"
        )
        self.assertEqual(guard_verbal_answer_consistency(response), response)

    def test_direct_decision_refuses_conflicting_answers_for_same_option_set(self):
        query = "كان : صار\nأ) سيارة : طيارة\nب) طباعة : تأليف"
        first = row(
            1, "كان : صار", ["سيارة : طيارة", "طباعة : تأليف"],
            "سيارة : طيارة", "العلاقة: فئة",
        )
        second = row(
            2, "كان : صار", ["طباعة : تأليف", "سيارة : طيارة"],
            "طباعة : تأليف", "فئة",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({
                query: [first, second],
                "كان صار": [first, second],
                "سيارة طيارة": [first, second],
                "طباعة تأليف": [first, second],
            }),
            query,
        )
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "conflict")
        self.assertIn("توجد إجابات متعارضة في سجلات السؤال المطابقة", format_direct_analogy_answer(result))

    def test_bare_yamshi_relation_is_grouped_with_movement_in_variants(self):
        from verbal_knowledge import _relation_semantic_key, _summarize_relations

        self.assertEqual(_relation_semantic_key("يمشي"), "movement-in")
        summary = _summarize_relations(
            ["يتحرك في", "يسير في", "يجري في", "يمشي"]
        )
        self.assertFalse(summary["conflict"])
        self.assertEqual(summary["semantic_keys"], ["movement-in"])
        self.assertEqual(
            summary["relation"],
            "يتحرك في / يسير في / يجري في / يمشي",
        )

    def test_same_meaning_relation_variants_are_listed_together_for_stem(self):
        query = (
            "حصان : مضمار\n"
            "أ) سيارة : طريق\n"
            "ب) طائر : عش"
        )
        first = row(
            9301, "حصان : مضمار", ["سيارة : طريق", "طائر : عش"],
            None, "العلاقة: يتحرك في (المضمار مسار محدد)",
        )
        second = row(
            9302, "حصان : مضمار", [], None, "العلاقة: يسير في",
        )
        responses = {
            query: [first, second],
            "حصان مضمار": [first, second],
            "سيارة طريق": [],
            "طائر عش": [],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        answer = format_verbal_answer_with_database_relations("", result)
        self.assertIn("العلاقة: يتحرك في / يسير في", answer)
        self.assertNotIn("تسميات متعارضة", answer)

    def test_same_meaning_relation_variants_are_listed_together_for_option(self):
        query = (
            "قلم : كتابة\n"
            "أ) حصان : مضمار\n"
            "ب) طائر : عش"
        )
        first = row(9311, "حصان : مضمار", [], None, "العلاقة: يتحرك في")
        second = row(9312, "حصان : مضمار", [], None, "العلاقة: يسير في")
        responses = {
            query: [],
            "قلم كتابة": [],
            "حصان مضمار": [first, second],
            "طائر عش": [],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        answer = format_verbal_answer_with_database_relations(
            "أ) حصان : مضمار", result
        )
        evidence = result["option_relation_evidence"][0]
        self.assertEqual(evidence["relation"], "يتحرك في / يسير في")
        self.assertFalse(evidence["conflict"])
        self.assertIn("أ) حصان : مضمار", answer)
        self.assertNotIn("العلاقة: يتحرك في / يسير في", answer)
        self.assertIn("العلاقة: غير محسومة", answer)

    def test_part_whole_relation_does_not_reverse_page_book_order(self):
        query = (
            "صفحة : كتاب\n"
            "أ) قلم : كتابة\n"
            "ب) باب : مفتاح"
        )
        reversed_record = row(
            9321, "كتاب : صفحة", ["صفحة : كتاب"],
            None, "العلاقة: جزء منه",
        )
        responses = {
            query: [reversed_record],
            "صفحة كتاب": [reversed_record],
            "قلم كتابة": [],
            "باب مفتاح": [],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertEqual(result["exact_rows"], [])
        self.assertNotIn("جزء منه", format_verbal_answer_with_database_relations("", result))
        self.assertEqual(result["option_relation_evidence"][0]["records"], [])

    def test_reversed_stem_is_exact_only_for_explicit_category_relation(self):
        query = (
            "سيارة : طيارة\n"
            "أ) الزهرة : الأرض\n"
            "ب) قلم : كتابة\n"
            "ج) كتاب : مؤلف\n"
            "د) باب : مفتاح"
        )
        reversed_category_row = row(
            9101,
            "طائرة : سيارة",
            ["الزهرة : الأرض", "قلم : كتابة", "كتاب : مؤلف", "باب : مفتاح"],
            "الزهرة : الأرض",
            "العلاقة: فئة (مواصلات وكواكب)",
        )
        responses = {
            query: [reversed_category_row],
            "سيارة طيارة": [reversed_category_row],
            "الزهرة الأرض": [reversed_category_row],
            "قلم كتابة": [reversed_category_row],
            "كتاب مؤلف": [reversed_category_row],
            "باب مفتاح": [reversed_category_row],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        self.assertEqual(len(result["exact_rows"]), 1)
        self.assertTrue(
            result["exact_rows"][0]["analogy_evidence"]["reversed_stem_match"]
        )
        self.assertIn("أ) الزهرة : الأرض", format_direct_analogy_answer(result))

    def test_reversed_directional_stem_is_not_promoted_to_exact(self):
        query = "قلم : يكتب\nأ) كتاب : يقرأ\nب) باب : يفتح"
        reversed_row = row(
            9102, "يكتب : قلم",
            ["كتاب : يقرأ", "باب : يفتح"],
            "كتاب : يقرأ", "العلاقة: أداة واستخدام",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({
                query: [reversed_row],
                "قلم يكتب": [reversed_row],
                "كتاب يقرأ": [reversed_row],
                "باب يفتح": [reversed_row],
            }),
            query,
        )
        self.assertEqual(result["exact_rows"], [])
        self.assertFalse(
            result["rows"][0]["analogy_evidence"]["exact_stem_match"]
        )

    def test_single_uncontradicted_category_hint_can_resolve_duplicate_exact_stems(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) كتابة : نحو\n"
            "ج) طباعة : تأليف\n"
            "د) حدث : زمان"
        )
        first = row(
            5019, "كان : صار",
            ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "سيارة : طيارة", None,
        )
        second = row(
            5045, "كان : صار",
            ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
            "طيارة : سيارة", "فئة",
        )
        responses = {
            query: [first, second],
            "كان صار": [first, second],
            "سيارة طيارة": [first, second],
            "كتابة نحو": [first, second],
            "طباعة تأليف": [first, second],
            "حدث زمان": [first, second],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["support_count"], 2)
        formatted = format_direct_analogy_answer(result)
        self.assertIn("الإجابة: أ) سيارة : طيارة", formatted)
        self.assertIn("أ) سيارة : طيارة", formatted)
        self.assertNotIn("غير موثقة", formatted)


    def test_majority_of_exact_source_records_resolves_a_three_record_disagreement(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        rows = [
            row(9201, "كان : صار",
                ["سيارة : طيارة", "طباعة : تأليف", "نحو : كتابة", "حدث : زمان"],
                "سيارة : طيارة", "فئة"),
            row(9202, "كان : صار",
                ["طيارة : سيارة", "طباعة : تأليف", "نحو : كتابة", "حدث : زمان"],
                "طيارة : سيارة", "فئة"),
            row(9203, "كان : صار",
                ["سيارة : طيارة", "طباعة : تأليف", "نحو : كتابة", "حدث : زمان"],
                "طباعة : تأليف", "فئة"),
        ]
        responses = {
            query: rows,
            "كان صار": rows,
            "سيارة طائرة": rows,
            "طباعة تأليف": rows,
            "نحو كتابة": rows,
            "حدث زمان": rows,
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)
        self.assertEqual(decision["support_count"], 2)

    def test_direct_source_answer_is_kept_for_detailed_explanations(self):
        self.assertTrue(should_use_direct_analogy_answer("متأكد؟"))
        self.assertTrue(should_use_direct_analogy_answer("راجع إجابتك"))
        self.assertTrue(should_use_direct_analogy_answer("اشرح بالتفصيل لماذا"))
        self.assertTrue(should_use_direct_analogy_answer("قارن بين جميع الخيارات"))

    def test_generic_category_answer_uses_the_actual_stem_not_kan_sara_text(self):
        query = "نحاس : معدن\nأ) ذهب : معدن\nب) سمك : ماء"
        first = row(
            10, "نحاس : معدن", ["ذهب : معدن", "سمك : ماء"],
            "ذهب : معدن", "فئة",
        )
        second = row(
            11, "نحاس : معدن", ["سمك : ماء", "ذهب : معدن"],
            "ذهب : معدن", "العلاقة: فئة",
        )
        result = search_verbal_analogy_evidence(
            FakeRpc({
                query: [first, second],
                "نحاس معدن": [first, second],
                "ذهب معدن": [first, second],
                "سمك ماء": [first, second],
            }),
            query,
        )
        formatted = format_direct_analogy_answer(result)
        self.assertIn("نحاس : معدن", formatted)
        self.assertIn("ذهب : معدن", formatted)
        self.assertNotIn("كان» و«صار", formatted)


    def test_direct_analogy_answer_lists_every_current_option(self):
        query = (
            "كان : صار\n"
            "أ) سيارة : طيارة\n"
            "ب) طباعة : تأليف\n"
            "ج) نحو : كتابة\n"
            "د) حدث : زمان"
        )
        first = row(3993, "كان : صار",
                    ["سيارة : ناقلة", "نحو : كتابة", "نسخ : قراءة", "حدث : زمان"],
                    "سيارة : ناقلة", "العلاقة: فئة")
        second = row(5019, "كان : صار",
                     ["سيارة : طيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
                     "سيارة : طيارة", None)
        third = row(5045, "كان : صار",
                    ["طيارة : سيارة", "كتابة : نحو", "طباعة : تأليف", "حدث : زمان"],
                    "طيارة : سيارة", "فئة")
        responses = {
            query: [first, second, third],
            "كان صار": [first, second, third],
            "سيارة طيارة": [first, second, third],
            "طباعة تأليف": [first, second, third],
            "نحو كتابة": [first, second, third],
            "حدث زمان": [first, second, third],
        }
        result = search_verbal_analogy_evidence(FakeRpc(responses), query)
        formatted = format_direct_analogy_answer(result)
        # No direct source record for the individual option pairs was found;
        # the formatter should not dump repetitive "missing" notices.
        self.assertNotIn("علاقات الخيارات حسب سجلات قاعدة البيانات", formatted)
        self.assertIn("كان : صار\nالعلاقة: فئة", formatted)
        self.assertIn("أ) سيارة : طيارة", formatted)
        self.assertIn("ب) طباعة : تأليف", formatted)
        self.assertTrue(formatted.endswith("الإجابة: أ) سيارة : طيارة"))


    def test_text_handler_uses_direct_source_decision_for_analogy(self):
        import ast
        from pathlib import Path

        tree = ast.parse(Path("bot.py").read_text(encoding="utf-8"))
        handler = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "handle_text"
        )
        called = {
            node.func.id
            for node in ast.walk(handler)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("search_verbal_analogy_evidence", called)
        self.assertNotIn("format_direct_analogy_answer", called)
        self.assertNotIn("should_use_direct_analogy_answer", called)
        self.assertIn("ask_gemini", called)
        self.assertIn("guard_exact_source_answer_consistency", called)

    def test_photo_handler_uses_direct_source_analogy_before_gemini(self):
        import ast
        from pathlib import Path

        source = Path("bot.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        handler = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "process_photo_for_answer"
        )
        calls = [
            node for node in ast.walk(handler)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        ]
        called_names = {node.func.id for node in calls}
        self.assertIn("search_verbal_analogy_evidence", called_names)
        self.assertIn("format_direct_analogy_answer", called_names)
        self.assertIn("should_use_direct_analogy_answer", called_names)
        self.assertIn("ask_gemini", called_names)

        direct_call_lines = [
            node.lineno for node in calls
            if node.func.id == "format_direct_analogy_answer"
        ]
        gemini_call_lines = [
            node.lineno for node in calls
            if node.func.id == "ask_gemini"
        ]
        self.assertTrue(direct_call_lines)
        self.assertTrue(gemini_call_lines)
        self.assertLess(min(direct_call_lines), min(gemini_call_lines))


    def test_generation_model_is_pinned_to_flash_lite(self):
        import ast
        from pathlib import Path

        tree = ast.parse(Path("bot.py").read_text(encoding="utf-8"))
        assignments = {
            target.id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertEqual(assignments.get("GEMINI_MODEL"), "gemini-3.5-flash-lite")



    def test_direct_analogy_is_blocked_when_exact_source_requires_review(self):
        query = (
            "طريق : سفر\n"
            "أ) قلم : كتابة\n"
            "ب) سيف : قتال\n"
            "ج) ماء : عطش\n"
            "د) كتاب : قراءة"
        )
        pairs = parse_analogy_pairs(query)
        flagged = row(
            9501,
            "طريق : سفر",
            ["قلم : كتابة", "سيف : قتال", "ماء : عطش", "كتاب : قراءة"],
            answer="قلم : كتابة",
        )
        flagged["source_review_needs_review"] = True

        decision = build_direct_analogy_decision({
            "exact_rows": [flagged],
            "options": pairs[1:],
        })

        self.assertIsNone(decision)



    def test_direct_analogy_is_blocked_by_review_warning_even_without_boolean_flag(self):
        flagged = row(
            9502,
            "طريق : سفر",
            ["قلم : كتابة", "سيف : قتال", "ماء : عطش", "كتاب : قراءة"],
            answer="قلم : كتابة",
        )
        flagged["source_review_warning"] = "يوجد تعارض غير محسوم."

        decision = build_direct_analogy_decision({
            "exact_rows": [flagged],
            "options": parse_analogy_pairs(
                "طريق : سفر\n"
                "أ) قلم : كتابة\n"
                "ب) سيف : قتال\n"
                "ج) ماء : عطش\n"
                "د) كتاب : قراءة"
            )[1:],
        })

        self.assertIsNone(decision)


    def test_gemini_prompt_distinguishes_explicit_review_warning_from_admin_status(self):
        from pathlib import Path

        bot_text = Path("bot.py").read_text(encoding="utf-8")
        prompt_start = bot_text.index("قواعد التعامل مع المصدر والصور")
        prompt_block = bot_text[prompt_start:prompt_start + 1800]

        self.assertIn("source_review_needs_review", prompt_block)
        self.assertIn("page_audit_status", prompt_block)
        self.assertNotIn(
            "verified=false أو pending أو needs_review",
            prompt_block,
        )




    def test_multiple_source_option_versions_recover_only_the_uniquely_matching_set(self):
        first = row(
            9511,
            "سرب : طير",
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
            answer="قبيلة : رجل",
            explanation="العلاقة: مجموعة من",
        )
        second = row(
            9512,
            "سرب : طير",
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "مدينة : شارع",
            ],
            answer="مدينة : شارع",
            explanation="العلاقة: مجموعة من",
        )
        ocr_with_disambiguating_choice = (
            "سرب : طير\n"
            "أ) قبيلة : رجل\n"
            "ب) جماعة : قوم\n"
            "ج) إصبع : يد\n"
            "د) شبل : أسد"
        )

        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            ocr_with_disambiguating_choice,
            source_rows=[first, second],
        )

        self.assertIsNotNone(result)
        self.assertTrue(result["source_option_fallback"])
        self.assertEqual(
            [item["display"] for item in result["options"]],
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
        )
        self.assertEqual(
            [item["id"] for item in result["exact_rows"]],
            [9511],
        )
        decision = build_direct_analogy_decision(result)
        self.assertEqual(decision["status"], "supported")
        self.assertEqual(decision["option_index"], 0)

    def test_multiple_source_option_versions_remain_ambiguous_on_shared_subset(self):
        first = row(
            9521,
            "سرب : طير",
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "شبل : أسد",
            ],
            answer="قبيلة : رجل",
        )
        second = row(
            9522,
            "سرب : طير",
            [
                "قبيلة : رجل",
                "جماعة : قوم",
                "إصبع : يد",
                "مدينة : شارع",
            ],
            answer="مدينة : شارع",
        )
        ocr_shared_subset = (
            "سرب : طير\n"
            "أ) قبيلة : رجل\n"
            "ب) جماعة : قوم\n"
            "ج) إصبع : يد"
        )

        result = search_verbal_analogy_evidence(
            FakeRpc({}),
            ocr_shared_subset,
            source_rows=[first, second],
        )

        self.assertIsNotNone(result)
        self.assertFalse(result["source_option_fallback"])
        self.assertEqual(result["exact_rows"], [])
        self.assertIsNone(build_direct_analogy_decision(result))

    def test_unresolved_diagnostics_identify_option_set_mismatch(self):
        result = {
            "exact_rows": [
                row(
                    9531,
                    "سرب : طير",
                    ["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
                    answer="قبيلة : رجل",
                )
            ],
            "options": parse_analogy_pairs(
                "سرب : طير\n"
                "أ) قبيلة : رجل\n"
                "ب) جماعة : قوم\n"
                "ج) إصبع : يد\n"
                "د) مدينة : شارع"
            )[1:],
        }

        self.assertEqual(
            direct_analogy_unresolved_reason(result),
            "source_answer_matches_one_visible_option",
        )



if __name__ == "__main__":
    unittest.main(verbosity=2)


    