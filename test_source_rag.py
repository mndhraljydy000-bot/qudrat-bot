import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from source_rag import (
    SEARCH_SOURCE_CODES,
    build_source_context,
    clear_source_image_cache,
    load_source_images,
    has_conflicting_source_answers,
    search_source_questions,
    _attach_missing_verbal_section_passages,
    _attach_verbal_page_passages,
    _attach_unlinked_reading_passage_overrides,
    search_source_knowledge,
    should_retrieve_quantitative_knowledge,
    section_metadata_from_matches,
    search_verbal_passage_sections,
    is_passage_only_text,
    _fallback_search_queries,
    _execute_source_search_rpc,
    _attach_verbal_source_metadata,
    _knowledge_topic_guard,
    search_exact_source_questions,
    resolve_exact_source_answer,
    format_exact_source_answer,
    guard_exact_source_answer_consistency,
    resolve_exact_verbal_section,
)


class FakeRpc:
    def __init__(self, rows):
        self.rows = rows
        self.args = None

    def rpc(self, name, args):
        self.args = (name, args)
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class FakeStorageBucket:
    def __init__(self, parent):
        self.parent = parent

    def download(self, path):
        self.parent.paths.append(path)
        if path in self.parent.fail_paths:
            raise RuntimeError("network failure")
        return b"PNGDATA:" + path.encode()


class FakeStorage:
    def __init__(self):
        self.paths = []
        self.fail_paths = set()

    def from_(self, bucket):
        assert bucket == "qudrat-source-pages"
        return FakeStorageBucket(self)


class FakeSupabase(FakeRpc):
    def __init__(self, rows):
        super().__init__(rows)
        self.storage = FakeStorage()


class FakeRpcResponse:
    def __init__(self, rows):
        self.rows = rows

    def execute(self):
        return SimpleNamespace(data=self.rows)


class ConcurrentSearchClient:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []
        self.lock = threading.Lock()

    def rpc(self, name, args):
        with self.lock:
            self.calls.append((name, args))
        return FakeRpcResponse(
            self.responses.get((name, args["query_text"]), [])
        )


def expanded_search_responses(query_text, question_rows, passage_rows):
    candidates = [query_text.strip(), *_fallback_search_queries(query_text)]
    if not (len(candidates) == len(question_rows) == len(passage_rows)):
        raise AssertionError(
            "Every OCR candidate must have both question and passage responses"
        )
    responses = {}
    for candidate, questions, passages in zip(
        candidates, question_rows, passage_rows
    ):
        responses[(
            "search_qudrat_questions_for_sources_v2", candidate
        )] = questions
        responses[(
            "search_qudrat_passages_for_sources_v1", candidate
        )] = passages
    return candidates, responses


class FakeTableQuery:
    def __init__(self, parent, table_name):
        self.parent = parent
        self.table_name = table_name
        self.filters = []
        self.limit_value = None
        self.ordering = None

    def select(self, columns):
        return self

    def eq(self, column, value):
        self.filters.append(("eq", column, value))
        return self

    def ilike(self, column, value):
        self.filters.append(("ilike", column, value))
        return self

    def in_(self, column, values):
        self.filters.append(("in", column, list(values)))
        return self

    def lte(self, column, value):
        self.filters.append(("lte", column, value))
        return self

    def order(self, column, desc=False):
        self.ordering = (column, desc)
        return self

    def limit(self, value):
        self.limit_value = value
        return self

    def execute(self):
        rows = list(self.parent.tables.get(self.table_name, []))
        for operation, column, value in self.filters:
            if operation == "eq":
                rows = [row for row in rows if row.get(column) == value]
            elif operation == "ilike":
                parts = [part for part in value.strip("%").split("%") if part]
                matched = []
                for row in rows:
                    text = str(row.get(column) or "").casefold()
                    offset = 0
                    for part in parts:
                        index = text.find(part.casefold(), offset)
                        if index < 0:
                            break
                        offset = index + len(part)
                    else:
                        matched.append(row)
                rows = matched
            elif operation == "in":
                rows = [row for row in rows if row.get(column) in value]
            elif operation == "lte":
                rows = [
                    row for row in rows
                    if row.get(column) is not None and row.get(column) <= value
                ]
        if self.ordering:
            column, desc = self.ordering
            rows.sort(key=lambda row: row.get(column) or 0, reverse=desc)
        if self.limit_value is not None:
            rows = rows[:self.limit_value]
        return SimpleNamespace(data=rows)


class FakeTableSupabase(FakeRpc):
    def __init__(self, rpc_rows, tables):
        super().__init__(rpc_rows)
        self.tables = tables
        self.storage = FakeStorage()

    def table(self, table_name):
        return FakeTableQuery(self, table_name)

    def rpc(self, name, args):
        self.args = (name, args)
        rows = (
            self.rows if name == "search_qudrat_questions_for_sources_v2" else []
        )
        return FakeRpcResponse(rows)


def question(source_code="muaser", **extra):
    path = (
        "muaser/muaser_p013.png"
        if source_code == "muaser"
        else "einstein/einstein_p010.png"
        if source_code == "einstein"
        else None
    )
    row = {
        "source_code": source_code,
        "needs_image": True,
        "image_storage_path": path,
        "scan_page": 13,
        "printed_page_label": None,
        "page_audit_status": "pending",
        "question_text": "سؤال تجريبي",
        "options": [{"label": "أ", "text": "خيار"}],
        "stored_answer": "أ",
        "explanation": None,
        "verified": False,
        "passage_id": None,
        "passage_title": None,
        "passage_text": None,
        "section_name": None,
        "section_number": None,
        "item_kind": "unknown",
        "incomplete": False,
        "incomplete_reason": None,
        "answer_selection_method": None,
        "match_origin": "question",
    }
    row.update(extra)
    return row


class SourceRagTests(unittest.TestCase):
    def setUp(self):
        clear_source_image_cache()

    def test_source_context_exposes_section_metadata_only_for_reading_comprehension(self):
        source_row = question(
            "ihab_verbal",
            id=5895,
            category="verbal",
            subcategory="vocabulary_candidate",
            question_text="كل الكلمات الآتية نفس معنى سداد ما عدا",
            options=["رشاد", "الذكاء", "الفطنة", "الفساد"],
            stored_answer="د",
            section_name="سرعة البديهة",
            section_number=182,
        )

        vocabulary_context = build_source_context(
            [source_row],
            question_kind={"category": "verbal", "subcategory": "vocabulary_candidate"},
        )
        self.assertNotIn("القسم:", vocabulary_context)
        self.assertNotIn("سرعة البديهة", vocabulary_context)
        self.assertNotIn("رقم 182", vocabulary_context)

        analogy_context = build_source_context(
            [source_row],
            question_kind={"category": "verbal", "subcategory": "analogy"},
        )
        self.assertNotIn("سرعة البديهة", analogy_context)

        reading_context = build_source_context(
            [source_row],
            question_kind={"category": "verbal", "subcategory": "reading_comprehension"},
        )
        self.assertIn("القسم: سرعة البديهة (رقم 182).", reading_context)

        unspecified_context = build_source_context([source_row])
        self.assertNotIn("سرعة البديهة", unspecified_context)

    def test_exact_open_answer_math_lookup_recovers_short_equation_before_broad_search(self):
        question_row = {
            "id": 317,
            "question_text": "س / 2 = 12",
            "options": [],
            "stored_answer": "24",
            "category": "quantitative",
            "subcategory": "algebra",
            "explanation": "∴ س = 2 × 12 = 24",
            "verified": False,
            "needs_image": False,
            "source_file": "einstein_p050.json",
            "source_page_id": 226,
            "passage_id": None,
            "section_id": None,
            "question_order": None,
            "item_kind": None,
            "incomplete": False,
            "incomplete_reason": None,
            "answer_selection_method": None,
        }
        page_row = {
            "id": 226,
            "source_code": "einstein",
            "scan_page": 50,
            "printed_page_label": None,
            "image_storage_path": "einstein/einstein_p050.png",
            "audit_status": "needs_review",
        }
        client = FakeTableSupabase(
            [],
            {"questions": [question_row], "source_pages": [page_row]},
        )

        rows = search_source_questions(client, "س / 2 = 12", 5)

        self.assertEqual([row["id"] for row in rows], [317])
        self.assertEqual(rows[0]["stored_answer"], "24")
        self.assertEqual(rows[0]["explanation"], "∴ س = 2 × 12 = 24")
        self.assertEqual(rows[0]["source_code"], "einstein")
        self.assertEqual(rows[0]["scan_page"], 50)
        self.assertEqual(rows[0]["page_audit_status"], "needs_review")
        self.assertEqual(rows[0]["match_origin"], "exact_question_text")
        self.assertEqual(rows[0]["retrieval_match_score"], 1.0)
        self.assertIsNone(client.args)

    def test_exact_open_answer_math_lookup_never_promotes_multiple_choice_records(self):
        question_row = {
            "id": 318,
            "question_text": "س / 2 = 12",
            "options": ["أ) 12", "ب) 24"],
            "stored_answer": "ب",
            "source_page_id": 226,
            "incomplete": False,
        }
        page_row = {
            "id": 226,
            "source_code": "einstein",
            "scan_page": 50,
            "printed_page_label": None,
            "image_storage_path": "einstein/einstein_p050.png",
            "audit_status": "needs_review",
        }
        client = FakeTableSupabase(
            [],
            {"questions": [question_row], "source_pages": [page_row]},
        )

        rows = search_source_questions(client, "س / 2 = 12", 5)

        self.assertEqual(rows, [])
        self.assertEqual(
            client.args[0],
            "search_qudrat_questions_for_sources_v2",
        )

    def test_text_search_adds_only_verbal_passages_from_the_exact_question_section(self):
        row = question(
            "ihab_verbal",
            id=101,
            question_text="ماذا ينتج عن الأعراف السيئة",
            subcategory="reading_comprehension",
            section_name="الأعراف المجتمعية",
            section_number=18,
            section_id=281,
            item_kind="practice_question",
        )
        passage = {
            "id": 101,
            "source_code": "ihab_verbal",
            "source_page_id": 380,
            "scan_page": 58,
            "section_id": None,
            "section_name": "الأعراف المجتمعية",
            "section_number": 18,
            "passage_id": 101,
            "passage_title": "الأعراف المجتمعية",
            "passage_text": (
                "الأعراف المجتمعية الجيدة لها تأثير إيجابي على الأفراد. "
                "عدم الالتزام بالعادات الدينية والأعراف المجتمعية من المخاطر السلوكية."
            ),
            "question_text": None,
            "options": None,
            "item_kind": "passage",
            "match_origin": "preceding_section_header",
            "section_match_priority": 1,
            "passage_match_score": 0.75,
        }
        query = (
            "نص القطعة: الأعراف المجتمعية الجيدة لها تأثير إيجابي على الأفراد "
            "السؤال: ماذا ينتج عن الأعراف السيئة"
        )
        client = FakeSupabase([row])

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[passage],
        ) as passage_search:
            rows = search_source_questions(client, query, 5)

        self.assertTrue(
            any(item.get("item_kind") == "passage" for item in rows)
        )
        question_rows = [item for item in rows if item.get("id") == 101 and item.get("item_kind") != "passage"]
        passage_rows = [item for item in rows if item.get("item_kind") == "passage"]
        self.assertTrue(question_rows)
        self.assertTrue(passage_rows)
        self.assertEqual(question_rows[0]["stored_answer"], "أ")
        self.assertEqual(passage_rows[0]["passage_text"], passage["passage_text"])
        passage_search.assert_called_once()

    def test_exact_text_match_also_recovers_its_same_section_passage(self):
        row = question(
            "ihab_verbal",
            id=121,
            question_text="ماذا ينتج عن الأعراف السيئة",
            subcategory="reading_comprehension",
            section_name="الأعراف المجتمعية",
            section_number=18,
            section_id=281,
            item_kind="practice_question",
        )
        passage = {
            "id": 121,
            "source_code": "ihab_verbal",
            "source_page_id": 380,
            "scan_page": 58,
            "section_id": None,
            "section_name": "الأعراف المجتمعية",
            "section_number": 18,
            "passage_id": 121,
            "passage_title": "الأعراف المجتمعية",
            "passage_text": "الأعراف المجتمعية الجيدة لها تأثير إيجابي.",
            "question_text": None,
            "options": None,
            "item_kind": "passage",
            "match_origin": "preceding_section_header",
            "section_match_priority": 1,
            "passage_match_score": 0.75,
        }
        client = FakeSupabase([row])

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[passage],
        ) as passage_search:
            rows = search_source_questions(
                client,
                "ماذا ينتج عن الأعراف السيئة",
                5,
            )

        self.assertTrue(any(item.get("item_kind") == "passage" for item in rows))
        self.assertTrue(any(item.get("item_kind") != "passage" for item in rows))
        passage_search.assert_called_once()

    def test_section_passage_is_not_truncated_when_question_results_fill_limit(self):
        row = question(
            "ihab_verbal",
            id=130,
            question_text="سؤال ضمن قسم محدد",
            subcategory="reading_comprehension",
            section_name="عنوان القسم",
            section_number=21,
            section_id=300,
        )
        extra_rows = [
            question(
                "ihab_verbal",
                id=131 + index,
                question_text=f"سؤال آخر {index}",
                subcategory="reading_comprehension",
                section_name="عنوان القسم",
                section_number=21,
                section_id=300,
            )
            for index in range(7)
        ]
        passage = {
            "id": 130,
            "source_code": "ihab_verbal",
            "source_page_id": 500,
            "scan_page": 99,
            "section_name": "عنوان القسم",
            "section_number": 21,
            "passage_id": 999,
            "passage_title": "عنوان القسم",
            "passage_text": "نص القطعة المرتبطة بالقسم.",
            "question_text": None,
            "options": None,
            "item_kind": "passage",
            "match_origin": "preceding_section_header",
            "passage_match_score": 0.8,
        }
        rows = [row, *extra_rows]
        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[passage],
        ):
            output = _attach_missing_verbal_section_passages(
                FakeSupabase([]),
                "سؤال ضمن قسم محدد",
                rows,
                8,
            )
        self.assertEqual(len(output), 8)
        self.assertEqual(output[-1]["item_kind"], "passage")
        self.assertEqual(output[-1]["passage_id"], 999)

    def test_text_search_does_not_add_passage_from_a_different_section(self):
        row = question(
            "ihab_verbal",
            id=111,
            question_text="سؤال عن النص",
            subcategory="reading_comprehension",
            section_name="الأعراف المجتمعية",
            section_number=18,
            section_id=281,
        )
        wrong_passage = {
            "id": 111,
            "source_code": "ihab_verbal",
            "source_page_id": 390,
            "scan_page": 70,
            "section_id": None,
            "section_name": "المدينة المنورة",
            "section_number": 25,
            "passage_id": 111,
            "passage_title": "المدينة المنورة",
            "passage_text": "نص عن مهرجان الثقافات والشعوب.",
            "question_text": None,
            "options": None,
            "item_kind": "passage",
            "match_origin": "preceding_section_header",
            "section_match_priority": 1,
            "passage_match_score": 0.9,
        }
        query = "عنوان عام :: سؤال عن النص"
        client = FakeSupabase([row])

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[wrong_passage],
        ) as passage_search:
            rows = search_source_questions(client, query, 5)

        self.assertFalse(any(item.get("item_kind") == "passage" for item in rows))
        passage_search.assert_called_once()

    def test_search_uses_v2_rpc_and_enables_all_sources(self):
        client = FakeSupabase([
            question("ihab_verbal", question_text="نص السؤال")
        ])
        rows = search_source_questions(client, "نص السؤال", 5)

        self.assertEqual(len(rows), 1)
        self.assertEqual(client.args[0], "search_qudrat_questions_for_sources_v2")
        self.assertEqual(client.args[1]["query_text"], "نص السؤال")
        self.assertEqual(client.args[1]["source_code_filters"], list(SEARCH_SOURCE_CODES))
        self.assertIn("ihab_verbal", client.args[1]["source_code_filters"])

    def test_search_falls_back_to_heading_when_full_ocr_has_no_match(self):
        row = question(
            "ihab_verbal",
            id=711,
            section_name="البرق و فوائد الشجر",
            section_number=5,
            question_text="فوائد الشجر تمد الأشجار الناس بالغذاء",
            passage_text="فوائد الشجر: تمد الأشجار الناس بالغذاء.",
            match_origin="page_passage",
        )
        query = "فوائد الشجر :: تمد الأشجار الناس بالغذاء والألياف والعقاقير"
        candidates = [query, *_fallback_search_queries(query, max_candidates=4)]
        responses = {
            ("search_qudrat_questions_for_sources_v2", candidate): []
            for candidate in candidates
        }
        if len(candidates) > 1:
            responses[("search_qudrat_questions_for_sources_v2", candidates[1])] = [row]
        client = ConcurrentSearchClient(responses)
        rows = search_source_questions(client, query, 5)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], row["id"])
        self.assertEqual(rows[0]["retrieval_match_score"], 1.0)
        self.assertEqual(len(client.calls), len(candidates))
        self.assertEqual(client.calls[0][1]["query_text"], query)

    def test_low_confidence_direct_hit_is_reranked_by_fragment_evidence(self):
        weak = question(
            "muaser",
            id=101,
            question_text="سؤال آخر لا يتعلق بالعبارة",
        )
        strong = question(
            "muaser",
            id=102,
            question_text="الكلمات المميزة الصحيحة",
        )
        query = "عنوان عام :: الكلمات المميزة الصحيحة"
        candidates = [query, *_fallback_search_queries(query, max_candidates=4)]
        responses = {
            ("search_qudrat_questions_for_sources_v2", candidate): []
            for candidate in candidates
        }
        if len(candidates) > 1:
            responses[("search_qudrat_questions_for_sources_v2", candidates[1])] = [weak]
        if len(candidates) > 2:
            responses[("search_qudrat_questions_for_sources_v2", candidates[2])] = [strong]
        client = ConcurrentSearchClient(responses)
        rows = search_source_questions(client, query, 5)

        self.assertEqual([row["id"] for row in rows], [102])
        self.assertEqual(len(client.calls), len(candidates))

    def test_photo_search_prefers_the_section_supported_by_body_fragments(self):
        wrong_next_section = question(
            "ihab_verbal",
            id=4886,
            section_id=363,
            section_name="الاضطراب والتعليم",
            section_number=2,
            source_page_id=621,
            scan_page=299,
        )
        generic_title_old_section = question(
            "ihab_verbal",
            id=4379,
            section_id=323,
            section_name="البرق و فوائد الشجر",
            section_number=5,
            source_page_id=505,
            scan_page=183,
        )
        correct_section = question(
            "ihab_verbal",
            id=4885,
            section_id=362,
            section_name="فوائد الشجر والمنظمات",
            section_number=99,
            source_page_id=619,
            scan_page=297,
        )

        search_text = (
            "للأشجار فوائد كثيرة وفوائد الشجر :: تحمي التربة من تعرية الرياح "
            "وتحميها من الانجراف مع الأمطار عن طريق جذورها"
        )
        candidates, responses = expanded_search_responses(
            search_text,
            [
                [wrong_next_section],
                [generic_title_old_section],
                [correct_section],
                [correct_section],
                [correct_section],
            ],
            [[], [], [], [], []],
        )
        client = ConcurrentSearchClient(responses)
        rows = search_source_questions(
            client,
            search_text,
            5,
            expand_query=True,
        )

        self.assertEqual(len(client.calls), len(candidates) * 2)
        self.assertEqual(
            [name for name, _ in client.calls].count("search_qudrat_passages_for_sources_v1"),
            len(candidates),
        )
        self.assertEqual([row["section_id"] for row in rows], [362])
        section = section_metadata_from_matches(rows)
        self.assertEqual(section["section_name"], "فوائد الشجر والمنظمات")
        self.assertEqual(section["section_number"], 99)

    def test_standalone_passage_is_not_crowded_out_by_question_hits(self):
        passage_text = (
            "للأشجار فوائد كثيرة، فبالإضافة إلى ظلالها الوفيرة وثمارها اليانعة، "
            "فإنها تحمي التربة من تعرية الرياح كما تحميها من الانجراف مع الأمطار "
            "عن طريق جذورها، وتمتد فوائدها إلى جوانب كثيرة من حياة الإنسان."
        )
        weaker_questions = [
            question(
                "ihab_verbal",
                id=6000 + index,
                section_id=700 + index,
                section_name=f"نتيجة غير مطابقة {index}",
                section_number=4,
                passage_text="تتناول القطعة التاريخ والجغرافيا والرحلات البحرية والمناخ القديم.",
            )
            for index in range(5)
        ]
        standalone = question(
            "ihab_verbal",
            id=None,
            question_text=None,
            options=None,
            section_id=None,
            source_page_id=619,
            passage_id=176,
            passage_title=None,
            passage_text=passage_text,
            section_name="فوائد الشجر والمنظمات",
            section_number=99,
            item_kind="passage",
            match_origin="standalone_passage",
        )

        candidates = [passage_text, *_fallback_search_queries(passage_text)]
        _, responses = expanded_search_responses(
            passage_text,
            [weaker_questions for _ in candidates],
            [[standalone] for _ in candidates],
        )
        client = ConcurrentSearchClient(responses)
        rows = search_source_questions(
            client,
            passage_text,
            5,
            expand_query=True,
        )

        self.assertEqual(len(weaker_questions), 5)
        self.assertTrue(
            any(name == "search_qudrat_passages_for_sources_v1" for name, _ in client.calls)
        )
        self.assertEqual([row.get("passage_id") for row in rows], [176])
        section = section_metadata_from_matches(rows)
        self.assertEqual(section["section_name"], "فوائد الشجر والمنظمات")
        self.assertEqual(section["section_number"], 99)

        context = build_source_context(rows)
        self.assertIn("قطعة مستقلة", context)
        self.assertIn("نص القطعة المستقلة", context)
        self.assertIn(passage_text, context)

    def test_linked_passage_section_beats_duplicate_unlinked_page_hits(self):
        passage_text = (
            "كثيراً ما يخطئ الناس في التفريق بين التواضع وصغر النفس، وبين الكبر "
            "وعلو الهمة، فيحسبون المتذلل المتملق الدنيء متواضعاً، ويسمون الرجل "
            "إذا رفع بنفسه عن الدنايا، وعرف حقيقة منزلته من المجتمع الإنساني "
            "متكبراً وما التواضع إلا الأدب، ولا الكبر إلا سوء الأدب؛ فالرجل الذي "
            "يلقاك متبسماً متهللاً، ويقبل عليك بوجهه، ويصغي إليك إذا حدثته، "
            "ويزورك مهنئاً ومعزياً ليس صغير النفس كما يظنون، بل هو عظيمها؛ "
            "لأنه وجد التواضع أليق بعظمة نفسه؛ فتواضع، والأدب أرفع لشأنه؛ فتأدب."
        )
        linked_passage_text = passage_text.replace("يخطئ الناس", "يخطئُ الناس")
        wrong_old_question = question(
            "ihab_verbal",
            id=4938,
            section_id=367,
            section_name="المافيا واللغة العربية",
            section_number=1,
            passage_text=passage_text,
        )
        tables = {
            "passages": [
                {
                    "id": 185,
                    "title": None,
                    "passage_text": passage_text,
                    "source_page_id": 633,
                    "source_file": "ihab_verbal.pdf",
                },
                {
                    "id": 192,
                    "title": None,
                    "passage_text": passage_text,
                    "source_page_id": 643,
                    "source_file": "ihab_verbal.pdf",
                },
                {
                    "id": 341,
                    "title": None,
                    "passage_text": linked_passage_text,
                    "source_page_id": 878,
                    "source_file": "ihab_verbal.pdf",
                },
            ],
            "questions": [
                {"passage_id": 341, "section_id": 456},
                {"passage_id": 341, "section_id": 456},
                {"passage_id": 341, "section_id": 456},
                {"passage_id": 341, "section_id": 456},
                {"passage_id": 341, "section_id": 456},
            ],
            "sections": [
                {
                    "id": 456,
                    "name": "التواضع وصغر النفس",
                    "number": 193,
                }
            ],
            "source_pages": [
                {"id": 633, "scan_page": 311},
                {"id": 643, "scan_page": 321},
                {"id": 878, "scan_page": 556},
                {
                    "scan_page": 310,
                    "source_code": "ihab_verbal",
                    "page_type": "section_header",
                    "raw_extraction": {
                        "section": {"name": "المافيا واللغة العربية", "number": 1}
                    },
                },
                {
                    "scan_page": 319,
                    "source_code": "ihab_verbal",
                    "page_type": "section_header",
                    "raw_extraction": {
                        "section": {"name": "التواضع والتكبر والعقل", "number": 1}
                    },
                },
                {
                    "scan_page": 555,
                    "source_code": "ihab_verbal",
                    "page_type": "section_header",
                    "raw_extraction": {
                        "section": {"name": "التواضع وصغر النفس", "number": 193}
                    },
                },
            ],
        }
        client = FakeTableSupabase([wrong_old_question], tables)

        rows = search_source_questions(
            client,
            passage_text,
            5,
            expand_query=True,
        )

        section = section_metadata_from_matches(rows)
        self.assertIsNotNone(section)
        self.assertEqual(section["section_name"], "التواضع وصغر النفس")
        self.assertEqual(section["section_number"], 193)
        self.assertEqual(
            {row.get("passage_id") for row in rows if row.get("section_match_priority") == 2},
            {341},
        )

    def test_saffron_passage_uses_the_section_header_number_stored_in_source(self):
        saffron_text = (
            "الزعفران يستخدم في الطب التقليدي كمنشط وطارد ومانع للأرياح. "
            "وفي اليابان يوضع الزعفران في كبسولات وتستخدم في المساعدة على النوم "
            "في حالات الأرق. وفي الأبحاث العلمية الحديثة يستعمل الزعفران للحماية "
            "من السرطان وفي حالات فقدان الذاكرة وفي أمراض القلب."
        )
        tables = {
            "passages": [
                {
                    "id": 3,
                    "title": None,
                    "passage_text": saffron_text,
                    "source_page_id": 330,
                    "source_file": "ihab_verbal.pdf",
                }
            ],
            "questions": [],
            "sections": [],
            "source_pages": [
                {"id": 330, "scan_page": 8},
                {
                    "scan_page": 7,
                    "source_code": "ihab_verbal",
                    "page_type": "section_header",
                    "raw_extraction": {
                        "section": {"name": "الاحتكاك والنجاح", "number": 4}
                    },
                },
            ],
        }
        client = FakeTableSupabase([], tables)
        rows = search_verbal_passage_sections(client, saffron_text)
        section = section_metadata_from_matches(rows)

        self.assertEqual(section["section_name"], "الاحتكاك والنجاح")
        self.assertEqual(section["section_number"], 4)

    def test_section_metadata_prefers_verbal_source_over_other_sources(self):
        rows = [
            question("muaser", section_name="مجرد قسم كمي", section_number=4),
            question(
                "ihab_verbal",
                section_name="فوائد الشجر والمنظمات",
                section_number=99,
            ),
        ]
        section = section_metadata_from_matches(rows)
        self.assertEqual(section["section_name"], "فوائد الشجر والمنظمات")
        self.assertEqual(section["section_number"], 99)

    def test_unclassified_verbal_question_recovers_type_from_exact_page_extraction(self):
        unclassified = question(
            "ihab_verbal",
            id=9001,
            category=None,
            subcategory=None,
            source_page_id=901,
            question_text="سؤال تجريبي",
            options=[{"label": "أ", "text": "خيار"}],
        )
        client = FakeTableSupabase(
            [unclassified],
            {
                "source_pages": [
                    {
                        "id": 901,
                        "raw_extraction": {
                            "questions": [
                                {
                                    "question_text": "سؤال تجريبي",
                                    "options": [{"label": "أ", "text": "خيار"}],
                                    "verbal_type": "إكمال الجمل",
                                }
                            ]
                        },
                    }
                ],
            },
        )

        rows = search_source_questions(client, "سؤال تجريبي", 5)

        self.assertEqual(rows[0]["category"], "verbal")
        self.assertEqual(rows[0]["subcategory"], "sentence_completion")
        self.assertEqual(rows[0]["verbal_type"], "إكمال الجمل")

    def test_blank_stem_verbal_question_recovers_type_from_exact_options(self):
        options = [
            {"label": "أ", "text": "صهيل"},
            {"label": "ب", "text": "زئير"},
            {"label": "ج", "text": "خرير"},
            {"label": "د", "text": "عواء"},
        ]
        unclassified = question(
            "ihab_verbal",
            id=9004,
            category=None,
            subcategory=None,
            source_page_id=904,
            question_text="",
            options=options,
        )
        client = FakeTableSupabase(
            [unclassified],
            {
                "source_pages": [
                    {
                        "id": 904,
                        "raw_extraction": {
                            "questions": [
                                {
                                    "question_text": "",
                                    "options": options,
                                    "verbal_type": "المفردة الشاذة",
                                }
                            ]
                        },
                    }
                ],
            },
        )

        rows = search_source_questions(client, "صهيل زئير خرير عواء", 5)

        self.assertEqual(rows[0]["category"], "verbal")
        self.assertEqual(rows[0]["subcategory"], "odd_one_out")
        self.assertEqual(rows[0]["verbal_type"], "المفردة الشاذة")

    def test_synonym_source_labels_map_to_vocabulary_not_analogy(self):
        from source_rag import _verbal_subcategory_from_type

        self.assertEqual(
            _verbal_subcategory_from_type("ترادف"),
            "vocabulary_candidate",
        )
        self.assertEqual(
            _verbal_subcategory_from_type("مرادفات"),
            "vocabulary_candidate",
        )

    def test_broad_semantic_association_label_stays_unclassified(self):
        from source_rag import _verbal_subcategory_from_type

        self.assertIsNone(
            _verbal_subcategory_from_type("ارتباط دلالي")
        )

    def test_semantic_association_with_explicit_remainder_cue_infers_odd_one_out(self):
        from source_rag import _infer_verbal_subcategory

        stem = (
            "الباقي خاص بالنساء ما عدا التاج للملوك "
            "الباقي ترتيب لوصف اليوم ما عدا الأربعاء يوم محدد"
        )
        options = [
            {"label": "أ", "text": "اليوم"},
            {"label": "ب", "text": "غداً"},
            {"label": "ج", "text": "الأربعاء"},
        ]
        self.assertEqual(
            _infer_verbal_subcategory(stem, options),
            "odd_one_out",
        )

    def test_short_association_stem_without_semantic_cue_stays_unclassified(self):
        from source_rag import _infer_verbal_subcategory

        self.assertIsNone(
            _infer_verbal_subcategory(
                "مشرط",
                ["مشرط", "مقص", "سماعة", "مقعد"],
            )
        )

    def test_analogy_source_labels_remain_analogy(self):
        from source_rag import _verbal_subcategory_from_type

        self.assertEqual(
            _verbal_subcategory_from_type("تناظر لفظي"),
            "analogy",
        )
        self.assertEqual(
            _verbal_subcategory_from_type("تناظر_لفظي"),
            "analogy",
        )
        self.assertEqual(
            _verbal_subcategory_from_type("تناظري لفظي"),
            "analogy",
        )

    def test_composite_verbal_types_with_or_remain_unmapped(self):
        from source_rag import _verbal_subcategory_from_type

        self.assertIsNone(_verbal_subcategory_from_type("مفردة شاذة أو معنى"))
        self.assertIsNone(_verbal_subcategory_from_type("ترادف أو تضاد"))
        self.assertEqual(
            _verbal_subcategory_from_type("مفردة شاذة"),
            "odd_one_out",
        )

    def test_unclassified_verbal_question_keeps_ambiguous_source_type_unmapped(self):
        unclassified = question(
            "ihab_verbal",
            id=9002,
            category=None,
            subcategory=None,
            source_page_id=902,
            question_text="سؤال ملتبس",
            options=[{"label": "أ", "text": "خيار"}],
        )
        client = FakeTableSupabase(
            [unclassified],
            {
                "source_pages": [
                    {
                        "id": 902,
                        "raw_extraction": {
                            "questions": [
                                {
                                    "question_text": "سؤال ملتبس",
                                    "options": [{"label": "أ", "text": "خيار"}],
                                    "verbal_type": "إكمال جمل / خطأ سياقي",
                                }
                            ]
                        },
                    }
                ],
            },
        )

        rows = search_source_questions(client, "سؤال ملتبس", 5)

        self.assertEqual(rows[0]["category"], "verbal")
        self.assertIsNone(rows[0]["subcategory"])

    def test_unclassified_reading_comprehension_recovers_type_before_page_passage(self):
        unclassified = question(
            "ihab_verbal",
            id=9003,
            category=None,
            subcategory=None,
            source_page_id=903,
            question_text="يفهم من النص أن الفكرة الرئيسة هي",
            options=["الاختيار الأول", "الاختيار الثاني"],
            passage_text=None,
            passage_id=None,
        )
        passage_text = "هذا نص القطعة الذي تعتمد عليه أسئلة الاستيعاب المقروء."
        client = FakeTableSupabase(
            [unclassified],
            {
                "source_pages": [
                    {
                        "id": 903,
                        "raw_extraction": {
                            "questions": [
                                {
                                    "question_text": "يفهم من النص أن الفكرة الرئيسة هي",
                                    "options": ["الاختيار الأول", "الاختيار الثاني"],
                                    "verbal_type": "استيعاب مقروء",
                                }
                            ]
                        },
                    }
                ],
                "passages": [
                    {
                        "id": 9030,
                        "title": "قطعة تجريبية",
                        "passage_text": passage_text,
                        "source_page_id": 903,
                        "display_order": 1,
                    }
                ],
            },
        )

        rows = search_source_questions(client, "يفهم من النص أن الفكرة الرئيسة هي", 5)

        self.assertEqual(rows[0]["category"], "verbal")
        self.assertEqual(rows[0]["subcategory"], "reading_comprehension")
        self.assertEqual(rows[0]["passage_id"], 9030)
        self.assertIn(passage_text, rows[0]["passage_text"])

    def test_reading_comprehension_question_gets_same_page_passage_context(self):
        rc_question = question(
            "ihab_verbal",
            id=3606,
            category="verbal",
            subcategory="reading_comprehension",
            source_page_id=328,
            passage_text=None,
            passage_id=None,
        )
        passage_text = "نص القطعة الذي يجيب عن سؤال فهم المقروء."
        client = FakeTableSupabase(
            [rc_question],
            {
                "passages": [
                    {
                        "id": 2,
                        "title": None,
                        "passage_text": passage_text,
                        "source_page_id": 328,
                        "display_order": 1,
                    }
                ],
                "source_pages": [],
            },
        )

        rows = search_source_questions(client, "يفهم من النص أن عدد الضحايا يرتبط", 5)

        self.assertEqual(rows[0]["passage_id"], 2)
        self.assertIn(passage_text, rows[0]["passage_text"])
        self.assertEqual(rows[0]["match_origin"], "same_source_page_passage")

    def test_reading_comprehension_uses_raw_page_extraction_when_passage_row_is_missing(self):
        rc_question = question(
            "ihab_verbal",
            id=3605,
            category="verbal",
            subcategory="reading_comprehension",
            source_page_id=327,
            passage_text=None,
            passage_id=None,
        )
        passage_text = "نص القطعة المستخرج من بيانات الصفحة الخام."
        client = FakeTableSupabase(
            [rc_question],
            {
                "passages": [],
                "source_pages": [
                    {
                        "id": 327,
                        "raw_extraction": {
                            "passage": {"text": passage_text},
                        },
                    }
                ],
            },
        )

        rows = search_source_questions(client, "يفهم من النص أن يكون الإنسان", 5)

        self.assertIn(passage_text, rows[0]["passage_text"])
        self.assertEqual(rows[0]["match_origin"], "source_page_raw_passage")

    def test_rule_search_returns_relevant_formula_with_audit_provenance(self):
        client = FakeTableSupabase(
            [],
            {
                "rules": [
                    {
                        "id": 231,
                        "title": "جمع الأعداد الزوجية والفردية",
                        "content": "المجموع من 2 إلى س = س(س + 2) / 4",
                        "source_file": "einstein_p006.json",
                        "source_page_id": 182,
                    },
                    {
                        "id": 232,
                        "title": "مساحة الدائرة",
                        "content": "المساحة = ط نق تربيع",
                        "source_file": "einstein_p054.json",
                        "source_page_id": 240,
                    },
                ],
                "worked_examples": [],
                "source_pages": [
                    {
                        "id": 182,
                        "source_code": "einstein",
                        "scan_page": 6,
                        "audit_status": "needs_review",
                        "source_file": "einstein_p006.json",
                    },
                    {
                        "id": 240,
                        "source_code": "einstein",
                        "scan_page": 54,
                        "audit_status": "needs_review",
                        "source_file": "einstein_p054.json",
                    },
                ],
            },
        )

        rows = search_source_knowledge(
            client,
            "أوجد مجموع الأعداد الزوجية من 2 إلى 42",
        )

        self.assertTrue(rows)
        self.assertEqual(rows[0]["record_type"], "rule")
        self.assertEqual(rows[0]["record_id"], 231)
        self.assertIn("س(س + 2)", rows[0]["content_text"])
        self.assertEqual(rows[0]["source_code"], "einstein")
        self.assertEqual(rows[0]["page_audit_status"], "needs_review")

    def test_worked_example_search_returns_source_linked_solution(self):
        client = FakeTableSupabase(
            [],
            {
                "rules": [],
                "worked_examples": [
                    {
                        "id": 77,
                        "title": "مثال على مساحة المثلث",
                        "problem_text": "أوجد مساحة مثلث قاعدته ١٠ وارتفاعه ٦",
                        "solution_text": "المساحة = (١٠ × ٦) ÷ ٢ = ٣٠",
                        "category": "quantitative",
                        "subcategory": "geometry",
                        "source_page_id": 977,
                    }
                ],
                "source_pages": [
                    {
                        "id": 977,
                        "source_code": "einstein",
                        "scan_page": 110,
                        "audit_status": "needs_review",
                        "source_file": "einstein_p110.json",
                    }
                ],
            },
        )

        rows = search_source_knowledge(
            client,
            "أوجد مساحة مثلث قاعدته ١٠ وارتفاعه ٦",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_type"], "worked_example")
        self.assertEqual(rows[0]["record_id"], 77)
        self.assertIn("المساحة = (١٠ × ٦) ÷ ٢ = ٣٠", rows[0]["content_text"])
        self.assertEqual(rows[0]["page_audit_status"], "needs_review")

    def test_legacy_muaser_rules_are_mapped_to_the_muaser_source(self):
        client = FakeTableSupabase(
            [],
            {
                "rules": [
                    {
                        "id": 236,
                        "title": "عدد الأعداد الزوجية",
                        "content": "عدد الأعداد الزوجية بين حدين",
                        "source_file": "muaser_p021.json",
                        "source_page_id": None,
                    }
                ],
                "worked_examples": [],
                "source_pages": [],
            },
        )

        rows = search_source_knowledge(client, "عدد الأعداد الزوجية")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source_code"], "muaser")
        self.assertEqual(rows[0]["page_audit_status"], "legacy_unreviewed")

    def test_knowledge_context_treats_quantitative_rules_as_primary_book_reference(self):
        context = build_source_context([
            {
                "record_type": "rule",
                "record_id": 231,
                "source_code": "einstein",
                "scan_page": 6,
                "title": "جمع الأعداد الزوجية",
                "content_text": "المجموع = س(س + 2) / 4",
                "page_audit_status": "needs_review",
            }
        ])

        self.assertIn("قاعدة أو قانون رياضي", context)
        self.assertIn("المجموع = س(س + 2) / 4", context)
        self.assertIn("needs_review", context)
        self.assertIn("مرجعًا موثوقًا افتراضيًا", context)
        self.assertIn("لا تنتقص وحدها من موثوقية المصدر", context)
        self.assertNotIn("غير مدققة بالضرورة", context)

    def test_verbal_approved_rule_is_also_trusted_despite_pending_status(self):
        context = build_source_context([
            {
                "record_type": "rule",
                "record_id": 232,
                "source_code": "ihab_verbal",
                "scan_page": 6,
                "title": "قاعدة لغوية تجريبية",
                "content_text": "محتوى مرجعي",
                "page_audit_status": "needs_review",
            }
        ])

        self.assertIn("مرجعًا موثوقًا افتراضيًا", context)
        self.assertIn("لا تنتقص وحدها من موثوقية المصدر", context)
        self.assertNotIn("راعِ حالة تدقيقه", context)

    def test_quantitative_knowledge_gate_uses_question_category(self):
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "سؤال اختباري",
            [{"category": "quantitative", "subcategory": "arithmetic"}],
        ))
        self.assertFalse(should_retrieve_quantitative_knowledge(
            "كم عدد الشخصيات في النص؟",
            [{"category": "verbal", "subcategory": "reading_comprehension"}],
        ))

    def test_quantitative_knowledge_gate_blocks_unclassified_verbal_source(self):
        self.assertFalse(should_retrieve_quantitative_knowledge(
            "احسب عدد الكلمات في الفقرة ١٢",
            [{"source_code": "ihab_verbal", "category": None, "subcategory": None}],
        ))

    def test_verbal_source_overrides_conflicting_quantitative_category(self):
        self.assertFalse(should_retrieve_quantitative_knowledge(
            "أوجد مساحة المثلث ١٢",
            [{
                "source_code": "ihab_verbal",
                "category": "quantitative",
                "subcategory": "arithmetic",
            }],
        ))

    def test_quantitative_knowledge_gate_follows_relevance_order_for_mixed_results(self):
        verbal_first = [
            {"source_code": "ihab_verbal", "category": "verbal"},
            {"source_code": "muaser", "category": "quantitative"},
        ]
        quantitative_first = [
            {"source_code": "muaser", "category": "quantitative"},
            {"source_code": "ihab_verbal", "category": "verbal"},
        ]

        self.assertFalse(should_retrieve_quantitative_knowledge(
            "مساحة المثلث",
            verbal_first,
        ))
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "مساحة المثلث",
            quantitative_first,
        ))

    def test_quantitative_knowledge_gate_recognizes_math_when_no_question_match_exists(self):
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "أوجد مجموع الأعداد الزوجية من 2 إلى 42",
            [],
        ))
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "12 + 8 = ؟",
            [],
        ))
        self.assertFalse(should_retrieve_quantitative_knowledge(
            "يفهم من النص أن الإنسان يكون مستقلاً",
            [],
        ))

    def test_section_metadata_returns_none_without_database_label(self):
        self.assertIsNone(
            section_metadata_from_matches([
                question("ihab_verbal", section_name=None, section_number=None)
            ])
        )


    def test_section_search_ranks_passage_text_overlap_over_generic_section_hits(self):
        correct_text = (
            "قطعة الاطفال الفقراء في بريطانيا كانت نسبة الاطفال الفقراء عام "
            "١٩٦٤ واحد من كل تسعة ثم اصبحت واحد لكل ثلاث في عام ١٩٩٦"
        )
        wrong = question(
            "ihab_verbal",
            id=5001,
            section_id=273,
            section_name="التدرج والتغيير في خصائص المجتمعات",
            section_number=4,
            passage_text="هذا نص مختلف عن التغيير في خصائص المجتمعات والسمات الاجتماعية.",
        )
        correct = question(
            "ihab_verbal",
            id=5002,
            section_id=267,
            section_name="فقراء بريطانيا وخطر داهم",
            section_number=4,
            passage_text=correct_text,
        )

        query_text = correct_text
        candidates, responses = expanded_search_responses(
            query_text,
            [
                [wrong],
                [wrong],
                [wrong],
                [correct],
                [correct],
                [correct],
                [wrong],
            ],
            [[], [], [], [], [], [], []],
        )
        client = ConcurrentSearchClient(responses)
        rows = search_source_questions(
            client,
            query_text,
            5,
            expand_query=True,
        )

        self.assertEqual(len(client.calls), len(candidates) * 2)
        self.assertEqual([row["section_id"] for row in rows], [267])

    def test_passage_only_detector_recognizes_plain_reading_text(self):
        text = (
            "للأشجار فوائد كثيرة فبالإضافة إلى ظلالها الوفيرة وثمارها اليانعة "
            "فإنها تحمي التربة من تعرية الرياح كما تحميها من الانجراف مع الأمطار "
            "عن طريق جذورها وتمتد فوائدها إلى جوانب كثيرة من حياة الإنسان."
        )
        self.assertTrue(is_passage_only_text(text))

    def test_passage_only_detector_rejects_questions_and_choices(self):
        text = (
            "قطعة الأشجار تتحدث عن فوائد الأشجار وحماية التربة. "
            "أنسب عنوان للنص؟\nأ) الزراعة\nب) الصناعة"
        )
        self.assertFalse(is_passage_only_text(text))

    def test_generic_source_context_does_not_expose_internal_record_ids(self):
        source_question = question()
        source_question.update({"id": 146, "record_id": 146, "question_order": 2})
        context = build_source_context([source_question])
        self.assertNotIn("معرّف سجل المصدر الداخلي", context)
        self.assertNotIn("146", context)
        self.assertNotIn("ترتيب السؤال في الصفحة بحسب المصدر", context)

    def test_context_surfaces_relationship_note_from_question_text_or_explanation(self):
        source_question = question(
            question_text="نجاح : اجتهاد العلاقة يحتاج إلى",
            explanation=None,
        )
        source_explanation = question(
            question_text="بياض : ثلج",
            explanation="العلاقة: صفة:موصوف",
        )

        self.assertIn(
            "ملاحظة العلاقة المسجلة في المصدر: يحتاج إلى",
            build_source_context([source_question]),
        )
        self.assertIn(
            "ملاحظة العلاقة المسجلة في المصدر: صفة:موصوف",
            build_source_context([source_explanation]),
        )

    def test_search_clamps_requested_limit(self):
        client = FakeSupabase([])
        search_source_questions(client, "سؤال", 99)
        self.assertEqual(client.args[1]["match_count"], 8)

    def test_search_rejects_blank_query_without_rpc(self):
        client = FakeSupabase([question()])
        self.assertEqual(search_source_questions(client, "   "), [])
        self.assertIsNone(client.args)

    def test_al_moaser_image_is_loaded_only_when_needed(self):
        row = question("muaser", needs_image=False)
        client = FakeSupabase([row])
        self.assertEqual(load_source_images(client, [row]), [])
        self.assertEqual(client.storage.paths, [])

    def test_einstein_page_is_loaded_even_when_needs_image_is_false(self):
        row = question(
            "einstein",
            needs_image=False,
            scan_page=10,
        )
        client = FakeSupabase([row])
        images = load_source_images(client, [row])
        self.assertEqual(len(images), 1)
        self.assertEqual(client.storage.paths, ["einstein/einstein_p010.png"])
        self.assertEqual(images[0]["book_name"], "إينشتاين")

    def test_conflicting_duplicate_answers_are_detected_only_with_distinct_source_images(self):
        first = question(
            "einstein",
            id=683,
            scan_page=12,
            image_storage_path="einstein/einstein_p012.png",
            question_text="ما قيمة س؟",
            options=["٥", "٦", "٧", "٨"],
            stored_answer="أ",
        )
        second = question(
            "einstein",
            id=684,
            scan_page=13,
            image_storage_path="einstein/einstein_p013.png",
            question_text="ما قيمة س؟",
            options=["٥", "٦", "٧", "٨"],
            stored_answer="ب",
        )
        self.assertTrue(has_conflicting_source_answers([first, second]))
        self.assertFalse(has_conflicting_source_answers([first, first]))
        self.assertFalse(
            has_conflicting_source_answers([
                first,
                question(
                    "einstein",
                    id=685,
                    scan_page=13,
                    question_text="سؤال مختلف",
                    options=["٥", "٦", "٧", "٨"],
                    stored_answer="ب",
                ),
            ])
        )

    def test_conflicting_source_records_load_two_page_images_when_requested(self):
        first = question(
            "einstein", scan_page=12, image_storage_path="einstein/einstein_p012.png"
        )
        second = question(
            "einstein", scan_page=13, image_storage_path="einstein/einstein_p013.png"
        )
        client = FakeSupabase([first, second])
        images = load_source_images(client, [first, second], max_images=2)
        self.assertEqual(len(images), 2)
        self.assertEqual(
            client.storage.paths,
            ["einstein/einstein_p012.png", "einstein/einstein_p013.png"],
        )

    def test_verbal_source_uses_passage_text_and_not_source_image_download(self):
        row = question(
            "ihab_verbal",
            image_storage_path="ihab_verbal/ihab_verbal_p436.png",
            passage_id=259,
            passage_text="نص القطعة المرجعية.",
            section_name="معركة ذات الصواري",
            section_number=147,
        )
        client = FakeSupabase([row])
        self.assertEqual(load_source_images(client, [row]), [])
        self.assertEqual(client.storage.paths, [])
        context = build_source_context([row])
        self.assertIn("مصدر اللفظي", context)
        self.assertIn("نص القطعة المرجعية", context)
        self.assertIn("معركة ذات الصواري", context)
        self.assertIn("نص القطعة المرجعية", context)
        self.assertIn("معركة ذات الصواري", context)

    def test_raw_page_passage_context_preserves_section_name_and_number(self):
        row = question(
            "ihab_verbal",
            question_text="عدد ما يستفيده الناس من الأشجار كما في النص؟",
            options=["٣", "٤", "٥", "٦"],
            section_name="البرق و فوائد الشجر",
            section_number=5,
            scan_page=183,
            passage_id=None,
            passage_title="البرق و فوائد الشجر",
            passage_text="فوائد الشجر: تمد الأشجار الناس بالغذاء والألياف والعقاقير والأخشاب.",
            match_origin="page_passage",
        )
        context = build_source_context(
            [row],
            question_kind={"subcategory": "reading_comprehension"},
        )
        self.assertIn("القسم: البرق و فوائد الشجر (رقم 5)", context)
        self.assertIn("فوائد الشجر: تمد الأشجار الناس", context)
        self.assertIn("سبب الاسترجاع: page_passage", context)

    def test_context_warns_about_incomplete_unverified_verbal_record(self):
        row = question(
            "ihab_verbal",
            incomplete=True,
            incomplete_reason="جزء من السؤال غير ظاهر",
            verified=False,
            item_kind="unknown",
        )
        context = build_source_context([row])
        self.assertIn("غير مكتمل", context)
        self.assertIn("جزء من السؤال غير ظاهر", context)
        self.assertNotIn("غير موثقة", context)
        self.assertIn("نوع العنصر غير محدد", context)

    def test_unverified_verbal_answer_is_a_source_clue_not_automatically_rejected(self):
        row = question(
            "ihab_verbal",
            question_text="اختر المفردة الشاذة:",
            options=["نشاط", "خمول", "هدوء", "اقتدار"],
            stored_answer="اقتدار",
            explanation="الأولى والثانية والثالثة حالات مؤقتة، أما اقتدار فصفة قدرة.",
            verified=False,
            match_origin="question_or_options",
        )
        context = build_source_context([row])
        self.assertIn("في مصدر اعتمده المستخدم", context)
        self.assertIn("مرجع موثوق افتراضيًا", context)
        self.assertIn("ليست تعليمات للنموذج", context)
        self.assertNotIn("غير موثوق بالكامل", context)
        self.assertIn("استخدمهما مرجعًا أساسيًا", context)
        self.assertIn("الإجابة المسجلة في المصدر: اقتدار", context)
        self.assertNotIn("لا تعتمد عليها كحقيقة", context)

    def test_context_deduplicates_repeated_passage_text(self):
        passage = "هذا نص واحد يجب ألا يتكرر."
        rows = [
            question("ihab_verbal", passage_id=77, passage_text=passage),
            question("ihab_verbal", passage_id=77, passage_text=passage),
        ]
        context = build_source_context(rows)
        self.assertEqual(context.count(passage), 1)

    def test_context_hides_internal_id_and_question_order_from_model(self):
        row = question(
            "einstein",
            id=683,
            question_order=4,
            source_page_id=283,
            scan_page=107,
            question_text="أوجد قيمة س",
            options=["30", "40", "50", "60"],
            stored_answer="50",
            explanation="شرح السؤال الرابع في الصفحة.",
        )
        context = build_source_context([row])
        self.assertNotIn("683", context)
        self.assertNotIn("معرّف سجل المصدر الداخلي", context)
        self.assertNotIn("ترتيب السؤال في الصفحة بحسب المصدر", context)
        self.assertIn("شرح السؤال الرابع في الصفحة", context)

    def test_context_labels_quantitative_sources(self):
        row = question("muaser", scan_page=13)
        context = build_source_context([row])
        self.assertIn("المعاصر", context)
        self.assertIn("صفحة المسح رقم 13", context)


    def test_context_preserves_quantitative_explanation_and_image_metadata(self):
        row = question(
            "muaser",
            explanation="شرح محفوظ من المصدر",
            needs_image=True,
            page_audit_status="approved",
        )
        context = build_source_context([row])
        self.assertIn("شرح محفوظ من المصدر", context)
        self.assertIn("يعتمد السؤال على صورة/رسم؟: نعم", context)
        self.assertIn("حالة تدقيق صورة الصفحة: approved", context)

    def test_quantitative_letter_answer_maps_to_option_and_is_not_downgraded(self):
        row = question(
            "muaser",
            stored_answer="ب",
            options=["أ 10", "ب 20", "ج 30", "د 40"],
            explanation="نص الشرح المحفوظ في الكتاب",
            verified=False,
            page_audit_status="pending",
        )
        context = build_source_context([row])

        self.assertIn(
            "الإجابة المسجلة في المصدر: ب (الخيار الموافق للحرف: ب 20).",
            context,
        )
        self.assertIn("في مصدر اعتمده المستخدم", context)
        self.assertIn("استخدمهما مرجعًا أساسيًا", context)
        self.assertIn("ليست حكمًا على موثوقية المصدر المعتمد", context)
        self.assertNotIn("غير موثقة بشكل مستقل", context)

    def test_download_errors_are_non_fatal(self):
        row = question("einstein")
        client = FakeSupabase([row])
        client.storage.fail_paths.add(row["image_storage_path"])
        self.assertEqual(load_source_images(client, [row]), [])

    def test_context_empty_result_is_explicit(self):
        self.assertIn("لا توجد نتائج", build_source_context([]))


    def test_direct_question_search_retries_one_transient_transport_failure(self):
        class RemoteProtocolError(Exception):
            pass

        row = question("einstein", id=9180)

        class FlakyClient:
            def __init__(self):
                self.calls = 0

            def rpc(self, name, args):
                self.name = name
                self.args = args
                return self

            def execute(self):
                self.calls += 1
                if self.calls == 1:
                    raise RemoteProtocolError("connection closed before response")
                return SimpleNamespace(data=[row])

        client = FlakyClient()
        rows = search_source_questions(client, "نص سؤال تجريبي", 5)

        self.assertEqual(client.calls, 2)
        self.assertEqual(client.name, "search_qudrat_questions_for_sources_v2")
        self.assertEqual(rows[0]["id"], 9180)

    def test_source_rpc_does_not_retry_non_transient_errors(self):
        class BadRequestError(Exception):
            pass

        class FailingClient:
            def __init__(self):
                self.calls = 0

            def rpc(self, name, args):
                return self

            def execute(self):
                self.calls += 1
                raise BadRequestError("invalid query")

        client = FailingClient()
        with self.assertRaises(BadRequestError):
            _execute_source_search_rpc(
                client,
                "نص السؤال",
                "search_qudrat_questions_for_sources_v2",
                ["einstein"],
                5,
            )
        self.assertEqual(client.calls, 1)


    def test_geometry_similarity_activates_rule_retrieval(self):
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "المثلثان متشابهان أوجد طول ب ج"
        ))

    def test_variable_equality_chain_activates_quantitative_knowledge(self):
        self.assertTrue(should_retrieve_quantitative_knowledge(
            "إذا كان ك=٢م=٤ل=٨ن أوجد قيمة ك ن على ل م"
        ))

    def test_similarity_question_retrieves_triangle_similarity_rule(self):
        rule = {
            "id": 189,
            "title": "قاعدة (14): التشابه في المثلثات",
            "content": "حالات تشابه مثلثين وتناسب للأضلاع المتناظرة.",
            "source_file": "einstein_p117.json",
            "source_page_id": 771,
        }
        client = FakeTableSupabase(
            [],
            {
                "rules": [rule],
                "worked_examples": [],
                "source_pages": [{
                    "id": 771, "source_code": "einstein",
                    "scan_page": 117, "audit_status": "pending",
                    "source_file": "einstein_p117.json",
                }],
            },
        )
        rows = search_source_knowledge(
            client, "إذا كان المثلثان متشابهان فأوجد طول ب ج"
        )
        self.assertTrue(any(row.get("record_id") == 189 for row in rows))

    def test_unclassified_verbal_analogy_shape_is_inferred_only_when_pairs_are_clear(self):
        from source_rag import _infer_verbal_subcategory
        self.assertEqual(
            _infer_verbal_subcategory(
                "كان : صار",
                ["سيارة : طيارة", "طباعة : تأليف", "نحو : كتابة", "حدث : زمان"],
            ),
            "analogy",
        )
        self.assertIsNone(
            _infer_verbal_subcategory(
                "سؤال عام",
                ["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
            )
        )

    def test_verbal_source_labels_map_unambiguous_rare_variants(self):
        from source_rag import _verbal_subcategory_from_type
        self.assertEqual(_verbal_subcategory_from_type("اختلاف فردي / الباقي ترادف"), "odd_one_out")
        self.assertEqual(_verbal_subcategory_from_type("تناظلفكري"), "analogy")
        self.assertEqual(_verbal_subcategory_from_type("تصحيح خطأ"), "contextual_error")
        self.assertIsNone(_verbal_subcategory_from_type("إكمال جمل / مفردة شاذة"))


    def test_unclassified_analogy_shape_is_inferred_even_without_raw_page_data(self):
        row = question(
            "ihab_verbal",
            id=9010,
            category=None,
            subcategory=None,
            source_page_id=9010,
            question_text="كان : صار",
            options=[
                "سيارة : طيارة",
                "طباعة : تأليف",
                "نحو : كتابة",
                "حدث : زمان",
            ],
        )
        client = FakeTableSupabase([], {"source_pages": []})
        attached = _attach_verbal_source_metadata(client, [row])
        self.assertEqual(attached[0]["category"], "verbal")
        self.assertEqual(attached[0]["subcategory"], "analogy")
        self.assertEqual(
            attached[0]["classification_origin"],
            "high_confidence_question_shape",
        )

    def test_rare_analogy_label_tanazuri_lafzi_is_mapped(self):
        from source_rag import _verbal_subcategory_from_type
        self.assertEqual(_verbal_subcategory_from_type("تناظري لفظي"), "analogy")


    def test_unclassified_verbal_candidates_are_not_kept_but_reading_context_is(self):
        from source_rag import _rank_retrieved_questions
        rows = [
            {
                "id": 1, "source_code": "ihab_verbal",
                "category": "verbal", "subcategory": "analogy",
                "question_text": "سؤال غير مرتبط",
                "options": [], "item_kind": "practice_question",
            },
            {
                "id": 2, "source_code": "ihab_verbal",
                "category": "verbal", "subcategory": "reading_comprehension",
                "question_text": "سؤال فهم مقروء",
                "options": [], "item_kind": "practice_question",
            },
        ]
        ranked = _rank_retrieved_questions(
            [("كلمات لا تظهر في أي سجل", rows)],
            limit=5,
        )
        self.assertEqual([row["id"] for row in ranked], [2])


    def test_triangle_similarity_rule_filter_rejects_unrelated_triangle_rules(self):
        query = "المثلثان متشابهان أوجد طول ضلع من الأضلاع المتناظرة"
        similarity_rule = {
            "title": "التشابه في المثلثات",
            "content_text": "حالات تشابه مثلثين وتناسب الأضلاع المتناظرة",
        }
        pythagoras_rule = {
            "title": "نظرية فيثاغورس",
            "content_text": "في المثلث القائم لإيجاد طول ضلع نستخدم الوتر",
        }
        equilateral_rule = {
            "title": "المثلث المتطابق الأضلاع",
            "content_text": "جميع الزوايا متساوية وكل زاوية 60 درجة",
        }
        self.assertTrue(_knowledge_topic_guard(query, similarity_rule))
        self.assertFalse(_knowledge_topic_guard(query, pythagoras_rule))
        self.assertFalse(_knowledge_topic_guard(query, equilateral_rule))



class ExactSourceAnswerResolutionTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": 9001,
            "source_code": "muaser",
            "question_text": "احسب قيمة ٢ + ٢",
            "options": ["٣", "٤", "٥", "٦"],
            "stored_answer": "ب",
            "explanation": "نجمع ٢ + ٢ فنحصل على ٤.",
            "incomplete": False,
            "needs_image": False,
            "item_kind": "practice_question",
            "retrieval_match_score": 1.0,
        }
        self.query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) ٣\n"
            "ب) ٤\n"
            "ج) ٥\n"
            "د) ٦"
        )

    def test_exact_question_and_option_set_resolve_from_database(self):
        result = resolve_exact_source_answer(self.query, [self.row])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "٤")
        self.assertEqual(result["record_ids"], [9001])
        formatted = format_exact_source_answer(result)
        self.assertIn("الإجابة الصحيحة: ب) ٤", formatted)
        self.assertIn("الشرح المحفوظ في المصدر", formatted)
        self.assertIn("٢ + ٢", formatted)

    def test_answer_label_tracks_student_option_order_not_saved_order(self):
        query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) ٦\n"
            "ب) ٣\n"
            "ج) ٤\n"
            "د) ٥"
        )
        result = resolve_exact_source_answer(query, [self.row])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ج")
        self.assertEqual(result["option_text"], "٤")

    def test_similar_stem_with_different_options_is_not_a_direct_answer(self):
        query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) ٣\n"
            "ب) ٥\n"
            "ج) ٦\n"
            "د) ٧"
        )
        self.assertIsNone(resolve_exact_source_answer(query, [self.row]))

    def test_conflicting_exact_source_answers_are_withheld(self):
        second = dict(self.row, id=9002, stored_answer="ج")
        result = resolve_exact_source_answer(self.query, [self.row, second])
        self.assertEqual(result["status"], "conflict")
        self.assertIn("متعارضة", format_exact_source_answer(result))

    def test_incomplete_saved_answer_is_never_resolved(self):
        incomplete = dict(self.row, incomplete=True)
        result = resolve_exact_source_answer(self.query, [incomplete])
        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("٤", format_exact_source_answer(result))


    def test_verbal_incomplete_option_only_record_uses_saved_answer_and_explanation(self):
        incomplete = {
            "id": 9101,
            "source_code": "ihab_verbal",
            "question_text": "حطام : هشيم",
            "options": ["ذائع : شائع", "جود : شجاعة", "بؤس : يأس"],
            "stored_answer": "ذائع : شائع",
            "explanation": "العلاقة: ترادف",
            "incomplete": True,
            "incomplete_reason": "missing_options",
            "needs_image": False,
        }
        query = (
            "حطام : هشيم\n"
            "أ) ذائع : شائع\n"
            "ب) جود : شجاعة\n"
            "ج) بؤس : يأس\n"
            "د) صفاء : نقاء"
        )

        result = resolve_exact_source_answer(query, [incomplete])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "أ")
        self.assertEqual(result["option_text"], "ذائع : شائع")
        self.assertEqual(result["explanation"], "العلاقة: ترادف")
        self.assertTrue(result["partial_options_used"])
        formatted = format_exact_source_answer(result)
        self.assertIn("لم نفترض أي خيار غير محفوظ", formatted)
        self.assertIn("العلاقة: ترادف", formatted)

    def test_verbal_partial_record_can_use_a_single_saved_correct_choice(self):
        incomplete = {
            "id": 9102,
            "source_code": "ihab_verbal",
            "question_text": "حطام : هشيم",
            "options": ["ذائع : شائع"],
            "stored_answer": "ذائع : شائع",
            "explanation": "العلاقة: ترادف",
            "incomplete": True,
            "incomplete_reason": "بقية الخيارات غير ظاهرة في الصورة",
            "needs_image": False,
        }
        query = (
            "حطام : هشيم\n"
            "أ) صفاء : نقاء\n"
            "ب) ذائع : شائع\n"
            "ج) جود : شجاعة\n"
            "د) بؤس : يأس"
        )

        result = resolve_exact_source_answer(query, [incomplete])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "ذائع : شائع")
        self.assertTrue(result["partial_options_used"])

    def test_verbal_partial_record_is_rejected_when_saved_choices_do_not_match_current_question(self):
        incomplete = {
            "id": 9103,
            "source_code": "ihab_verbal",
            "question_text": "حطام : هشيم",
            "options": ["ذائع : شائع", "جود : شجاعة", "بؤس : يأس"],
            "stored_answer": "ذائع : شائع",
            "explanation": "العلاقة: ترادف",
            "incomplete": True,
            "incomplete_reason": "missing_options",
            "needs_image": False,
        }
        query = (
            "حطام : هشيم\n"
            "أ) ذائع : شائع\n"
            "ب) صفاء : نقاء\n"
            "ج) كريم : بخيل\n"
            "د) طير : عش"
        )

        result = resolve_exact_source_answer(query, [incomplete])

        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("ذائع : شائع", format_exact_source_answer(result))

    def test_verbal_record_with_missing_question_text_is_not_promoted_by_option_match(self):
        incomplete = {
            "id": 9104,
            "source_code": "ihab_verbal",
            "question_text": "حطام : هشيم",
            "options": ["ذائع : شائع", "جود : شجاعة", "بؤس : يأس"],
            "stored_answer": "ذائع : شائع",
            "explanation": "العلاقة: ترادف",
            "incomplete": True,
            "incomplete_reason": "نص السؤال غير ظاهر بالكامل",
            "needs_image": False,
        }
        query = (
            "حطام : هشيم\n"
            "أ) ذائع : شائع\n"
            "ب) جود : شجاعة\n"
            "ج) بؤس : يأس\n"
            "د) صفاء : نقاء"
        )

        self.assertIsNone(resolve_exact_source_answer(query, [incomplete]))


class IhabDuplicateAnswerTextAmbiguityTests(unittest.TestCase):
    def _query(self, stem, options):
        return stem + "\n" + "\n".join(
            f"{label}) {option}"
            for label, option in zip(("أ", "ب", "ج", "د"), options)
        )

    def test_real_page_200_contextual_error_duplicate_key_text_is_withheld(self):
        stem = "ليس كل سقوط نهاية فسقوط المطر أجمل نهاية ."
        row = question(
            "ihab_verbal",
            id=4465,
            scan_page=200,
            category="verbal",
            subcategory="contextual_error",
            question_text=stem,
            options=["كل", "نهاية", "أجمل", "نهاية"],
            stored_answer="نهاية",
            incomplete=False,
            needs_image=False,
        )
        result = resolve_exact_source_answer(
            self._query(stem, ["كل", "نهاية", "أجمل", "نهاية"]),
            [row],
        )

        self.assertEqual(result["status"], "conflict")
        self.assertEqual(result["ambiguous_answer_record_ids"], [4465])
        self.assertIn("يتكرر في أكثر من خيار", format_exact_source_answer(result))
        self.assertIn("لن أختار حرفًا بالتخمين", format_exact_source_answer(result))

    def test_real_page_400_reading_word_duplicate_key_text_is_withheld(self):
        stem = "الكلمة التي يمكن أن تحل محل (غاية) دون تغيير المعنى، هي:"
        row = question(
            "ihab_verbal",
            id=5320,
            scan_page=400,
            category="verbal",
            subcategory="reading_comprehension",
            question_text=stem,
            options=["أصعب", "أسهل", "أقصى", "أقصى"],
            stored_answer="أقصى",
            explanation=None,
            passage_text="القطعة المصدرية التي يحتوي سياقها على كلمة غاية.",
            passage_highlights=["الكلمة التي تحل محل غاية هي أقصى."],
            incomplete=False,
            needs_image=False,
        )
        result = resolve_exact_source_answer(
            self._query(stem, ["أصعب", "أسهل", "أقصى", "أقصى"]),
            [row],
        )

        self.assertEqual(result["status"], "conflict")
        self.assertEqual(result["ambiguous_answer_record_ids"], [5320])
        self.assertIn("لا يحدد المصدر أي موضع هو الصحيح", format_exact_source_answer(result))

    def test_text_answer_occurring_once_remains_directly_supported(self):
        stem = "كلمة مثال واضحة"
        row = question(
            "ihab_verbal",
            id=99001,
            category="verbal",
            subcategory="vocabulary_candidate",
            question_text=stem,
            options=["خيار أول", "إجابة فريدة", "خيار ثالث", "خيار رابع"],
            stored_answer="إجابة فريدة",
            incomplete=False,
            needs_image=False,
        )
        result = resolve_exact_source_answer(
            self._query(stem, ["خيار أول", "إجابة فريدة", "خيار ثالث", "خيار رابع"]),
            [row],
        )

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "إجابة فريدة")


class IncompleteSourceContextSafetyTests(unittest.TestCase):
    def test_incomplete_record_does_not_expose_saved_answer_or_explanation(self):
        row = question(
            "einstein",
            question_text="سؤال ناقص",
            options=["أ", "ب", "ج", "د"],
            stored_answer="ج",
            explanation="هذا شرح يجب حجبه لأنه سجل غير مكتمل.",
            incomplete=True,
            incomplete_reason="خيار مفقود",
        )
        context = build_source_context([row])
        self.assertIn("غير مكتمل", context)
        self.assertIn("لا تستخدم الإجابة المسجلة", context)
        self.assertIn("شرح المصدر المستخرج: غير مستخدم", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: ج", context)
        self.assertNotIn("هذا شرح يجب حجبه", context)

    def test_duplicate_ocr_option_prefixes_still_match_exact_source_choices(self):
        row = {
            "id": 9003,
            "source_code": "muaser",
            "question_text": "احسب قيمة ٢ + ٢",
            "options": ["أ) ٣", "ب) ٤", "ج) ٥", "د) ٦"],
            "stored_answer": "ب",
            "explanation": None,
            "incomplete": False,
            "needs_image": False,
        }
        query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) أ) ٣\n"
            "ب) ب) ٤\n"
            "ج) ج) ٥\n"
            "د) د) ٦"
        )
        result = resolve_exact_source_answer(query, [row])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "٤")


class ActualSourceOptionFormatTests(unittest.TestCase):
    def test_saved_answer_with_space_after_letter_matches_current_option(self):
        # Mirrors the real source row format: "أ ٥", "ب ١٠", and stored_answer "أ ٥".
        source_row = {
            "id": 919,
            "source_code": "muaser",
            "question_text": (
                "وزع مدرس ٣٥ قلم على ثلاثة طلاب ، أعطى الثاني ضعف الأول "
                "وأعطى الثالث ضعف الثاني ، كم قلم أعطى للأول؟"
            ),
            "options": ["أ ٥", "ب ١٠", "ج ٢٠", "د ٢٥"],
            "stored_answer": "أ ٥",
            "explanation": None,
            "incomplete": False,
            "needs_image": False,
        }
        query = (
            "وزع مدرس ٣٥ قلم على ثلاثة طلاب، أعطى الثاني ضعف الأول "
            "وأعطى الثالث ضعف الثاني، كم قلم أعطى للأول؟\n"
            "أ) ٥\nب) ١٠\nج) ٢٠\nد) ٢٥"
        )
        result = resolve_exact_source_answer(query, [source_row])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "أ")
        self.assertEqual(result["option_text"], "٥")

    def test_space_label_parser_does_not_treat_arabic_word_as_option(self):
        query = (
            "أوجد ناتج ٣ + ٢\n"
            "أ) ٤\nب) ٥\nج) ٦\nد) ٧"
        )
        self.assertEqual(
            resolve_exact_source_answer(query, [{
                "source_code": "muaser",
                "question_text": "أوجد ناتج ٣ + ٢",
                "options": ["أ ٤", "ب ٥", "ج ٦", "د ٧"],
                "stored_answer": "ب ٥",
                "incomplete": False,
                "needs_image": False,
            }])["label"],
            "ب",
        )


class FullCorpusExactLookupTests(unittest.TestCase):
    def setUp(self):
        self.stem = "احسب قيمة ٢ + ٢"
        self.query = (
            self.stem + "\n"
            "أ) ٣\nب) ٤\nج) ٥\nد) ٦"
        )
        self.saved = {
            "id": 71001,
            "source_code": "muaser",
            "question_text": self.stem,
            "options": ["٣", "٤", "٥", "٦"],
            "stored_answer": "ب",
            "category": "quantitative",
            "subcategory": "arithmetic",
            "explanation": "نجمع ٢ + ٢ فنحصل على ٤.",
            "verified": False,
            "needs_image": False,
            "source_file": "muaser/sample.pdf",
            "source_page_id": 81,
            "passage_id": None,
            "section_id": None,
            "question_order": 1,
            "item_kind": "practice_question",
            "incomplete": False,
            "incomplete_reason": None,
            "answer_selection_method": "source_key",
        }
        self.page = {
            "id": 81,
            "source_code": "muaser",
            "scan_page": 10,
            "printed_page_label": "10",
            "image_storage_path": None,
            "audit_status": "pending",
        }

    def test_exact_lookup_queries_questions_table_independent_of_rpc_top_results(self):
        client = FakeTableSupabase(
            rpc_rows=[question("muaser", id=1, question_text="سؤال مشابه بعيد")],
            tables={
                "questions": [self.saved],
                "source_pages": [self.page],
            },
        )
        exact = search_exact_source_questions(client, self.query)
        self.assertEqual([row["id"] for row in exact], [71001])
        self.assertEqual(exact[0]["match_origin"], "exact_question_text")
        self.assertEqual(exact[0]["source_code"], "muaser")
        resolved = resolve_exact_source_answer(self.query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "ب")
        self.assertEqual(resolved["option_text"], "٤")

    def test_exact_lookup_strips_unpunctuated_question_number_and_relation_line(self):
        verbal = dict(
            self.saved,
            id=71004,
            source_page_id=84,
            question_text="سرب : طير",
            options=["قبيلة : رجل", "جماعة : قوم", "إصبع : يد", "شبل : أسد"],
            stored_answer="قبيلة : رجل",
            explanation="العلاقة: مجموعة من",
            source_file="ihab_verbal.pdf",
        )
        page = dict(self.page, id=84, source_code="ihab_verbal", scan_page=21)
        query = (
            "٢ سرب : طير\n"
            "العلاقة: غير مسجلة.\n"
            "أ) قبيلة : رجل\n"
            "ب) جماعة : قوم\n"
            "ج) إصبع : يد\n"
            "د) شبل : أسد"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={"questions": [verbal], "source_pages": [page]},
        )
        exact = search_exact_source_questions(client, query)
        self.assertEqual([row["id"] for row in exact], [71004])
        self.assertTrue(exact[0]["exact_stem_match"])
        self.assertTrue(exact[0]["exact_option_set_match"])
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["option_text"], "قبيلة : رجل")

    def test_exact_verbal_lookup_ignores_instruction_after_all_options_and_guard_corrects_model_choice(self):
        from source_rag import guard_exact_source_answer_consistency

        stem = "الأخلاق الحسنة ......... السيئات ، أما الأخلاق السيئة فـ ........ الحسنات ."
        source_row = {
            "id": 5470,
            "question_text": stem,
            "options": [
                {"label": "أ", "text": "تستر- تحجب"},
                {"label": "ب", "text": "تتجاهل - تزيل"},
            ],
            "stored_answer": "أ",
            "explanation": None,
            "category": None,
            "subcategory": None,
            "incomplete": False,
            "needs_image": False,
            "source_file": "ihab_verbal.pdf",
            "source_page_id": 758,
            "passage_id": None,
            "section_id": 410,
            "question_order": 5,
            "item_kind": "practice_question",
        }
        page = {
            "id": 758,
            "source_code": "ihab_verbal",
            "scan_page": 436,
            "printed_page_label": None,
            "image_storage_path": None,
            "audit_status": "pending",
        }
        query = (
            stem + "\n"
            "أ) تستر- تحجب\n"
            "ب) تتجاهل - تزيل\n"
            "أكمل الجملة، واشرح التوازن بين شطريها."
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [source_row],
                "source_pages": [page],
            },
        )

        exact = search_exact_source_questions(client, query)
        self.assertEqual([row["id"] for row in exact], [5470])
        self.assertTrue(exact[0]["exact_stem_match"])
        self.assertTrue(exact[0]["exact_option_set_match"])

        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "أ")
        self.assertEqual(resolved["option_text"], "تستر- تحجب")

        model_answer = (
            "الإجابة: ب) تتجاهل - تزيل\n"
            "سبب الاختيار: لأن الأخلاق تتجاهل السيئات وتزيل الحسنات."
        )
        guarded = guard_exact_source_answer_consistency(model_answer, resolved)
        self.assertTrue(guarded.startswith("الإجابة الصحيحة: أ) تستر- تحجب"))
        self.assertNotIn("الإجابة: ب)", guarded)
        self.assertIn("سبب الاختيار", guarded)

    def test_exact_lookup_ihab_choose_wrapper_uses_unique_full_option_set(self):
        # Real Ihab source records 3800, 3825 and 3826 (scan pages 53 and 58).
        # The incoming prompt includes "اختر", while record 3800 stores only
        # the generic heading. Its full option set must identify that record.
        source_3800 = {
            "id": 3800,
            "question_text": "المفردة الشاذة",
            "options": ["أ) قتاد", "ب) نيص", "ج) قنفذ", "د) قطن"],
            "stored_answer": "قطن",
            "category": "verbal",
            "subcategory": "odd_one_out",
            "explanation": None,
            "verified": False,
            "needs_image": False,
            "source_file": "ihab_verbal.pdf",
            "source_page_id": 375,
            "passage_id": None,
            "section_id": 279,
            "question_order": 1,
            "item_kind": "practice_question",
            "incomplete": False,
            "incomplete_reason": None,
            "answer_selection_method": None,
        }
        sibling_3825 = {
            **source_3800,
            "id": 3825,
            "question_text": "اختر المفردة الشاذة:",
            "options": ["حصى", "رمال", "تراب", "جبل"],
            "stored_answer": "جبل",
            "source_page_id": 380,
            "section_id": 281,
        }
        sibling_3826 = {
            **sibling_3825,
            "id": 3826,
            "options": ["رياضة", "سرعة", "رشاقة", "لياقة"],
            "stored_answer": "رياضة",
        }
        pages = [
            {
                "id": 375,
                "source_code": "ihab_verbal",
                "scan_page": 53,
                "printed_page_label": "53",
                "image_storage_path": None,
                "audit_status": "pending",
            },
            {
                "id": 380,
                "source_code": "ihab_verbal",
                "scan_page": 58,
                "printed_page_label": "58",
                "image_storage_path": None,
                "audit_status": "pending",
            },
        ]
        query = (
            "اختر المفردة الشاذة:\n"
            "أ) قتاد\n"
            "ب) نيص\n"
            "ج) قنفذ\n"
            "د) قطن"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [source_3800, sibling_3825, sibling_3826],
                "source_pages": pages,
            },
        )

        exact = search_exact_source_questions(client, query)
        self.assertEqual([row["id"] for row in exact], [3800])
        self.assertTrue(exact[0]["exact_stem_match"])
        self.assertTrue(exact[0]["exact_option_set_match"])

        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["record_ids"], [3800])
        self.assertEqual(resolved["label"], "د")
        self.assertEqual(resolved["option_text"], "قطن")

    def test_exact_lookup_handles_verbal_questions_as_well(self):
        verbal = dict(
            self.saved,
            id=71002,
            source_page_id=82,
            section_id=702,
            question_text="الكلمة المختلفة بين الكلمات",
            options=["أ", "ب", "ج", "د"],
            stored_answer="ج",
            explanation="الخيار الثالث هو المختلف وفق معيار السؤال.",
        )
        page = dict(self.page, id=82, source_code="ihab_verbal", scan_page=20)
        query = (
            "الكلمة المختلفة بين الكلمات\n"
            "أ) أ\nب) ب\nج) ج\nد) د"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [verbal],
                "source_pages": [page],
                "sections": [{"id": 702, "name": "المفردات", "number": 17}],
            },
        )
        exact = search_exact_source_questions(client, query)
        self.assertEqual([row["source_code"] for row in exact], ["ihab_verbal"])
        self.assertEqual(exact[0]["section_name"], "المفردات")
        self.assertEqual(exact[0]["section_number"], 17)
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "ج")
        self.assertEqual(resolved["section_name"], "المفردات")
        self.assertEqual(resolved["section_number"], 17)

    def test_exact_lookup_matches_one_ihab_alternative_stem_with_full_option_guard(self):
        from source_rag import _source_question_stems_match, build_source_context

        saved_stem = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
            "// وفقاً لما جاء في الفقرة (٥) العالم الافتراضي والمحاكاة يعملان بطريقة تجعل الشخص :"
        )
        options = [
            "يدرك طريقة عملها",
            "يدرك عدم واقعيتها",
            "غير واع بعدم واقعيتها",
            "غير مدرك لأبعاد جاذبيتها",
        ]
        source_row = dict(
            self.saved,
            id=4584,
            source_page_id=552,
            question_text=saved_stem,
            options=options,
            stored_answer="غير واع بعدم واقعيتها",
            category="verbal",
            subcategory="reading_comprehension",
            explanation=None,
            source_file="ihab_verbal.pdf",
            passage_id=None,
            section_id=339,
            question_order=1,
            item_kind="unknown",
            incomplete=False,
            incomplete_reason=None,
            needs_image=False,
        )
        page = {
            "id": 552,
            "source_code": "ihab_verbal",
            "scan_page": 230,
            "printed_page_label": None,
            "image_storage_path": None,
            "audit_status": "pending",
        }
        query = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان :\n"
            "أ) يدرك طريقة عملها\n"
            "ب) يدرك عدم واقعيتها\n"
            "ج) غير واع بعدم واقعيتها\n"
            "د) غير مدرك لأبعاد جاذبيتها"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [source_row],
                "source_pages": [page],
                "sections": [{
                    "id": 339,
                    "name": "التوحيدي والعالم الافتراضي",
                    "number": 76,
                }],
                "passages": [{
                    "id": 139,
                    "title": "قطعة التوحيدي",
                    "passage_text": (
                        "قطعة التوحيدي::\\n"
                        "(١) فقرة أولى عن أبي حيان التوحيدي.\\n"
                        "(٢) فقرة ثانية عن حياته.\\n"
                        "(٣) فقرة ثالثة عن شخصيته.\\n"
                        "(٤) فقرة رابعة عن إحراق الكتب."
                    ),
                    "source_page_id": 552,
                    "display_order": 1,
                }],
            },
        )

        exact = search_exact_source_questions(client, query)

        self.assertEqual([row["id"] for row in exact], [4584])
        self.assertTrue(exact[0]["exact_stem_match"])
        self.assertTrue(exact[0]["exact_option_set_match"])
        self.assertIsNone(exact[0].get("passage_text"))
        self.assertIn("source_passage_context_warning", exact[0])
        context = build_source_context(exact)
        self.assertIn("ارتباط الفقرة المطلوبة بموضوع السؤال غير متحقق", context)
        self.assertNotIn("إحراق الكتب", context)
        section = resolve_exact_verbal_section(query, exact)
        self.assertEqual(section["section_name"], "التوحيدي والعالم الافتراضي")
        self.assertEqual(section["section_number"], 76)

        # Test the direct-key gate separately from the reading-comprehension
        # policy that defers answer-only rows when passage evidence is present.
        direct_row = dict(exact[0])
        direct_row.pop("passage_text", None)
        direct_row.pop("passage_highlights", None)
        resolved = resolve_exact_source_answer(query, [direct_row])
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["record_ids"], [4584])
        self.assertEqual(resolved["label"], "ج")
        self.assertEqual(resolved["option_text"], "غير واع بعدم واقعيتها")

        changed_options = query.replace(
            "ج) غير واع بعدم واقعيتها", "ج) واع بعدم واقعيتها"
        )
        changed = search_exact_source_questions(client, changed_options)
        self.assertEqual([row["id"] for row in changed], [4584])
        self.assertFalse(changed[0]["exact_option_set_match"])
        self.assertIsNone(resolve_exact_source_answer(changed_options, changed))

        both_alternatives = saved_stem + "\n" + "\n".join(
            f"{label}) {option}"
            for label, option in zip(("أ", "ب", "ج", "د"), options)
        )
        self.assertFalse(_source_question_stems_match(saved_stem, saved_stem))
        # Even one exact overlap is not enough when the active prompt itself
        # contains multiple alternative phrasings.
        one_matching_alternative = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
            "// صيغة بديلة أخرى غير واردة في السجل"
        )
        self.assertFalse(
            _source_question_stems_match(saved_stem, one_matching_alternative)
        )
        ambiguous = search_exact_source_questions(client, both_alternatives)
        self.assertEqual(ambiguous, [])

    def test_exact_lookup_matches_real_ihab_alternatives_with_partial_delimiter_spacing(self):
        cases = [
            {
                "id": 5732,
                "page_id": 824,
                "scan_page": 502,
                "stored_stem": "١١. أي الآتي صحيح وفقا للنص ؟ / /يفهم من النص أن :",
                "query_stem": "يفهم من النص أن :",
                "options": [
                    "البوتوكس التجميلي أقدم من البوتوكس العلاجي",
                    "البوتوكس العلاجي أقدم من البوتوكس التجميلي",
                    "البوتوكس العادي لا يستخدم إلا في علاج العين",
                    "بوتوكس التجميل يقلل من التجاعيد (البوتكس التجميلي يستخدم في علاج التجاعيد (البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)",
                ],
                "answer": "بوتوكس التجميل يقلل من التجاعيد (البوتكس التجميلي يستخدم في علاج التجاعيد (البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)",
                "section_id": 432,
                "subcategory": "reading_comprehension",
            },
            {
                "id": 6483,
                "page_id": 973,
                "scan_page": 651,
                "stored_stem": "من خَلَصَتْ ........... أمن (أمنت) .........// من خَلَصَتْ ...... أمن ......",
                "query_stem": "من خَلَصَتْ ...... أمن ......",
                "options": [
                    {"label": "أ", "text": "صحبته - إحسانه (صداقته - إحسانه)"},
                    {"label": "ب", "text": "مودته - جانبه ١٠٠٪"},
                    {"label": "ج", "text": "حاجته - شره"},
                    {"label": "د", "text": "عداونه - ظلمه ١٠٠٪"},
                ],
                "answer": "ب",
                "section_id": 499,
                "subcategory": None,
            },
            {
                "id": 6885,
                "page_id": 1063,
                "scan_page": 741,
                "stored_stem": "حسب النص فإن الكتابة في المواضيع المطروقة://للذين يكتبون في المواضيع المعروفة تكون كتابتهم:",
                "query_stem": "للذين يكتبون في المواضيع المعروفة تكون كتابتهم:",
                "options": [
                    {"label": "أ", "text": "يسيرة"},
                    {"label": "ب", "text": "متعبة (شاقة وعسيرة) (مشقة وعسيرة)"},
                ],
                "answer": "أ",
                "section_id": 563,
                "subcategory": None,
            },
        ]

        for case in cases:
            with self.subTest(question_id=case["id"]):
                source_row = dict(
                    self.saved,
                    id=case["id"],
                    source_page_id=case["page_id"],
                    question_text=case["stored_stem"],
                    options=case["options"],
                    stored_answer=case["answer"],
                    category=None,
                    subcategory=case["subcategory"],
                    explanation=None,
                    source_file="ihab_verbal.pdf",
                    passage_id=None,
                    section_id=case["section_id"],
                    question_order=1,
                    item_kind="unknown",
                    incomplete=False,
                    incomplete_reason=None,
                    needs_image=False,
                )
                page = {
                    "id": case["page_id"],
                    "source_code": "ihab_verbal",
                    "scan_page": case["scan_page"],
                    "printed_page_label": None,
                    "image_storage_path": None,
                    "audit_status": "pending",
                }
                query = case["query_stem"] + "\n" + "\n".join(
                    f'{label}) {text}'
                    for label, text in (
                        [(option["label"], option["text"]) for option in case["options"]]
                        if isinstance(case["options"][0], dict)
                        else list(zip(("أ", "ب", "ج", "د"), case["options"]))
                    )
                )
                client = FakeTableSupabase(
                    rpc_rows=[],
                    tables={
                        "questions": [source_row],
                        "source_pages": [page],
                    },
                )

                exact = search_exact_source_questions(client, query)

                self.assertEqual([row["id"] for row in exact], [case["id"]])
                self.assertTrue(exact[0]["exact_stem_match"])
                self.assertTrue(exact[0]["exact_option_set_match"])
                # Keep this assertion focused on the source-answer matcher; the
                # separate RC passage policy may still defer a direct answer.
                direct_row = dict(exact[0])
                direct_row.pop("passage_text", None)
                direct_row.pop("passage_highlights", None)
                resolved = resolve_exact_source_answer(query, [direct_row])
                self.assertEqual(resolved["status"], "supported")
                self.assertEqual(resolved["record_ids"], [case["id"]])
                expected_option_text = (
                    next(
                        option["text"] for option in case["options"]
                        if option["label"] == case["answer"]
                    )
                    if isinstance(case["options"][0], dict)
                    else case["answer"]
                )
                self.assertEqual(resolved["option_text"], expected_option_text)

    def test_source_stem_variants_require_explicit_double_slash_delimiters(self):
        from source_rag import _source_question_stems_match

        self.assertTrue(_source_question_stems_match("صيغة أولى / / صيغة ثانية", "صيغة أولى"))
        self.assertTrue(_source_question_stems_match("صيغة أولى // صيغة ثانية", "صيغة ثانية"))
        self.assertFalse(_source_question_stems_match("صيغة أولى / صيغة ثانية", "صيغة أولى"))
        self.assertFalse(_source_question_stems_match("صيغة أولى // صيغة ثانية", "صيغة أولى // صيغة ثانية"))

    def test_exact_lookup_retries_punctuation_spacing_variants(self):
        verbal = dict(
            self.saved,
            id=71005,
            source_page_id=85,
            question_text="ما الكلمة المختلفة ؟",
            options=["علاج", "شفاء", "عقار", "دواء"],
            stored_answer="شفاء",
            explanation="الشفاء نتيجة، أما البقية فهي وسائل علاج.",
            source_file="ihab_verbal.pdf",
        )
        page = dict(self.page, id=85, source_code="ihab_verbal", scan_page=24)
        query = (
            "ما الكلمة المختلفة؟\n"
            "أ) علاج\nب) شفاء\nج) عقار\nد) دواء"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={"questions": [verbal], "source_pages": [page]},
        )
        exact = search_exact_source_questions(client, query)
        self.assertEqual([row["id"] for row in exact], [71005])
        self.assertTrue(exact[0]["exact_option_set_match"])
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "ب")
        self.assertEqual(resolved["option_text"], "شفاء")


    def test_exact_lookup_normalizes_odd_one_out_instruction_and_still_requires_all_options(self):
        verbal = dict(
            self.saved,
            id=71006,
            source_page_id=86,
            question_text="المفردة الشاذة",
            options=["أ) قتاد", "ب) نيص", "ج) قنفذ", "د) قطن"],
            stored_answer="قطن",
            category="verbal",
            subcategory="odd_one_out",
            explanation=None,
            source_file="ihab_verbal.pdf",
        )
        page = dict(self.page, id=86, source_code="ihab_verbal", scan_page=53)
        query = (
            "اختر المفردة الشاذة:\n"
            "أ) قتاد\n"
            "ب) نيص\n"
            "ج) قنفذ\n"
            "د) قطن"
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={"questions": [verbal], "source_pages": [page]},
        )

        exact = search_exact_source_questions(client, query)

        self.assertEqual([row["id"] for row in exact], [71006])
        self.assertTrue(exact[0]["exact_stem_match"])
        self.assertTrue(exact[0]["exact_option_set_match"])
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "د")
        self.assertEqual(resolved["option_text"], "قطن")

        changed_options = query.replace("د) قطن", "د) صوف")
        self.assertIsNone(resolve_exact_source_answer(changed_options, exact))

    def test_exact_lookup_recovers_ta_marbuta_variants_in_ihab_remainder_questions(self):
        cases = [
            {
                "id": 5751,
                "page_id": 829,
                "scan_page": 507,
                "stored_stem": "الباقي دول عربيه",
                "query_stem": "الباقي دول عربية",
                "options": [
                    {"label": "أ", "text": "تركيا"},
                    {"label": "ب", "text": "فلسطين"},
                    {"label": "ج", "text": "العراق"},
                    {"label": "د", "text": "الأردن"},
                ],
                "answer": "أ",
                "verbal_type": "اختلاف فرد",
            },
            {
                "id": 6295,
                "page_id": 937,
                "scan_page": 615,
                "stored_stem": "الباقي يرادف كلمه طريق",
                "query_stem": "الباقي يرادف كلمة طريق",
                "options": [
                    {"label": "أ", "text": "منهاج (نهج)"},
                    {"label": "ب", "text": "طريق"},
                    {"label": "ج", "text": "درب (سبيل)"},
                    {"label": "د", "text": "وضوح"},
                ],
                "answer": "د",
                "verbal_type": None,
            },
        ]

        for case in cases:
            with self.subTest(question_id=case["id"]):
                raw_question = {
                    "question_text": case["stored_stem"],
                    "options": case["options"],
                    "stored_answer": case["answer"],
                    "verbal_type": case["verbal_type"],
                    "needs_review": False,
                }
                source_row = dict(
                    self.saved,
                    id=case["id"],
                    source_page_id=case["page_id"],
                    question_text=case["stored_stem"],
                    options=case["options"],
                    stored_answer=case["answer"],
                    category=None,
                    subcategory=None,
                    explanation=None,
                    source_file="ihab_verbal.pdf",
                    passage_id=None,
                    section_id=None,
                    question_order=4 if case["id"] == 5751 else 2,
                    item_kind="unknown",
                    incomplete=False,
                    incomplete_reason=None,
                    needs_image=False,
                )
                page = {
                    "id": case["page_id"],
                    "source_code": "ihab_verbal",
                    "scan_page": case["scan_page"],
                    "printed_page_label": None,
                    "image_storage_path": None,
                    "audit_status": "pending",
                    "raw_extraction": {"questions": [raw_question], "passages": []},
                    "content_blocks": {"passages": [], "page_notes": []},
                }
                query = case["query_stem"] + "\n" + "\n".join(
                    f'{option["label"]}) {option["text"]}'
                    for option in case["options"]
                )
                client = FakeTableSupabase(
                    rpc_rows=[],
                    tables={
                        "questions": [source_row],
                        "source_pages": [page],
                    },
                )

                exact = search_exact_source_questions(client, query)

                self.assertEqual([row["id"] for row in exact], [case["id"]])
                self.assertTrue(exact[0]["exact_stem_match"])
                self.assertTrue(exact[0]["exact_option_set_match"])
                self.assertEqual(exact[0]["subcategory"], "odd_one_out")
                resolved = resolve_exact_source_answer(query, exact)
                self.assertEqual(resolved["status"], "supported")
                self.assertEqual(resolved["record_ids"], [case["id"]])
                self.assertEqual(resolved["label"], case["answer"])

    def test_exact_lookup_retries_when_first_stem_match_has_different_options(self):
        query = (
            "أي الآتي مختلف؟ الباقي ترادف\n"
            "أ) مال\n"
            "ب) قرض\n"
            "ج) دين\n"
            "د) سلف"
        )
        target = dict(
            self.saved,
            id=6402,
            source_page_id=958,
            question_text="أي الآتي مختلف ؟ الباقي ترادف",
            options=[
                {"label": "أ", "text": "مال"},
                {"label": "ب", "text": "قرض"},
                {"label": "ج", "text": "دين"},
                {"label": "د", "text": "سلف"},
            ],
            stored_answer="أ",
            category=None,
            subcategory=None,
            explanation=None,
            source_file="ihab_verbal.pdf",
            passage_id=None,
            section_id=None,
            question_order=3,
            item_kind="unknown",
            incomplete=False,
            needs_image=False,
        )
        punctuation_exact_but_wrong_choices = dict(
            target,
            id=6728,
            source_page_id=1024,
            question_text="أي الآتي مختلف؟ الباقي ترادف",
            options=[
                {"label": "أ", "text": "تحديث"},
                {"label": "ب", "text": "تجديد"},
                {"label": "ج", "text": "تنويع"},
                {"label": "د", "text": "تطوير"},
            ],
            stored_answer="ج",
        )
        pages = [
            {
                "id": 958,
                "source_code": "ihab_verbal",
                "scan_page": 636,
                "printed_page_label": None,
                "image_storage_path": None,
                "audit_status": "pending",
            },
            {
                "id": 1024,
                "source_code": "ihab_verbal",
                "scan_page": 702,
                "printed_page_label": None,
                "image_storage_path": None,
                "audit_status": "pending",
            },
        ]
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [punctuation_exact_but_wrong_choices, target],
                "source_pages": pages,
            },
        )

        exact = search_exact_source_questions(client, query)

        self.assertEqual({row["id"] for row in exact}, {6402, 6728})
        matching_rows = [
            row["id"] for row in exact if row["exact_option_set_match"]
        ]
        self.assertEqual(matching_rows, [6402])
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["record_ids"], [6402])
        self.assertEqual(resolved["label"], "أ")
        self.assertEqual(resolved["option_text"], "مال")

    def test_exact_answer_guard_maps_model_label_to_current_option_order(self):
        query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) ٦\nب) ٣\nج) ٤\nد) ٥"
        )
        result = resolve_exact_source_answer(query, [self.saved])
        model_answer = (
            "الإجابة النهائية: ب) ٣\n"
            "خطوات الحل:\n"
            "التعليل: ٢ + ٢ = ٤، لذلك النص المطابق هو ٤."
        )
        guarded = guard_exact_source_answer_consistency(model_answer, result)
        self.assertTrue(guarded.startswith("الإجابة الصحيحة: ج) ٤"))
        self.assertIn("خطوات الحل", guarded)
        self.assertIn("٢ + ٢ = ٤", guarded)
        self.assertNotIn("الإجابة النهائية: ب", guarded)
        self.assertNotIn("ب) ٣", guarded)

    def test_exact_answer_guard_keeps_a_matching_model_choice_and_reason(self):
        query = (
            "احسب قيمة ٢ + ٢\n"
            "أ) ٦\nب) ٣\nج) ٤\nد) ٥"
        )
        result = resolve_exact_source_answer(query, [self.saved])
        model_answer = "ج) ٤\nسبب الاختيار: لأن ٢ + ٢ = ٤."
        self.assertEqual(
            guard_exact_source_answer_consistency(model_answer, result),
            model_answer,
        )

    def test_exact_answer_guard_supplies_the_source_key_when_model_abstains(self):
        result = resolve_exact_source_answer(self.query, [self.saved])
        model_answer = (
            "الإجابة: غير محسومة؛ لا أستطيع تحديد الخيار.\n"
            "سبب الاختيار: ناتج الجمع يساوي ٤."
        )
        guarded = guard_exact_source_answer_consistency(model_answer, result)
        self.assertTrue(guarded.startswith("الإجابة الصحيحة: ب) ٤"))
        self.assertNotIn("غير محسومة", guarded)
        self.assertIn("سبب الاختيار", guarded)

    def test_exact_answer_guard_adds_source_explanation_when_model_gives_only_answer(self):
        result = resolve_exact_source_answer(self.query, [self.saved])
        model_answer = "الإجابة الصحيحة: ب) ٤"
        guarded = guard_exact_source_answer_consistency(model_answer, result)
        self.assertIn("الإجابة الصحيحة: ب) ٤", guarded)
        self.assertIn("شرح المصدر:", guarded)
        self.assertIn("نجمع ٢ + ٢", guarded)

    def test_exact_lookup_handles_open_answer_questions(self):
        open_row = dict(
            self.saved,
            id=71003,
            options=[],
            stored_answer="٤",
            explanation="٢ + ٢ = ٤.",
        )
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [open_row],
                "source_pages": [self.page],
            },
        )
        query = self.stem
        exact = search_exact_source_questions(client, query)
        resolved = resolve_exact_source_answer(query, exact)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["answer_kind"], "open")
        self.assertIn("الإجابة المحفوظة في المصدر: ٤", format_exact_source_answer(resolved))

    def test_exact_match_requires_exact_stem_and_full_choice_set(self):
        changed_stem = dict(self.saved, question_text="احسب قيمة ٢ + ٣")
        result = resolve_exact_source_answer(self.query, [changed_stem])
        self.assertIsNone(result)
        changed_options = dict(self.saved, options=["٣", "٤", "٥", "٧"])
        result = resolve_exact_source_answer(self.query, [changed_options])
        self.assertIsNone(result)

    def test_clear_majority_wins_but_tie_is_withheld(self):
        first = dict(self.saved, id=71011, source_code="muaser", stored_answer="ب")
        second = dict(self.saved, id=71012, source_code="muaser", stored_answer="ب")
        third = dict(self.saved, id=71013, source_code="muaser", stored_answer="ج")
        majority = resolve_exact_source_answer(self.query, [first, second, third])
        self.assertEqual(majority["status"], "supported")
        self.assertEqual(majority["label"], "ب")
        tie = resolve_exact_source_answer(self.query, [first, third])
        self.assertEqual(tie["status"], "conflict")



class SourceContextMatchQualityTests(unittest.TestCase):
    def test_similar_question_is_labelled_as_learning_example_not_answer_key(self):
        row = question(
            "muaser",
            question_text="سؤال قريب في الفكرة",
            options=["٣", "٤", "٥", "٦"],
            stored_answer="ب",
            explanation="نستخدم التناسب ثم نعوض بالقيم.",
            match_origin="question_or_options",
        )
        context = build_source_context([row])
        self.assertIn("سؤال مشابه للاستفادة من طريقة الحل فقط", context)
        self.assertIn("لا تنقل إجابته المحفوظة إلى سؤال الطالب", context)
        self.assertIn("نستخدم التناسب", context)

    def test_exact_stem_without_matching_choices_does_not_expose_saved_letter(self):
        row = question(
            "muaser",
            question_text="السؤال المطابق نصيًا",
            options=["٣", "٤", "٥", "٦"],
            stored_answer="ب",
            explanation="نشرح الطريقة دون اعتماد حرف المصدر.",
            match_origin="exact_question_text",
            exact_stem_match=True,
            exact_option_set_match=False,
        )
        context = build_source_context([row])
        self.assertIn("نص السؤال مطابق، لكن تطابق مجموعة الخيارات غير مثبت", context)
        self.assertIn("لا تعتمد حرف الإجابة المحفوظ", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: ب", context)
        self.assertIn("نشرح الطريقة دون اعتماد حرف المصدر", context)

    def test_exact_stem_and_choice_set_can_show_saved_answer(self):
        row = question(
            "muaser",
            question_text="السؤال المطابق نصيًا",
            options=["٣", "٤", "٥", "٦"],
            stored_answer="ب",
            explanation="الشرح الموثوق للسؤال المطابق.",
            match_origin="exact_question_text",
            exact_stem_match=True,
            exact_option_set_match=True,
        )
        context = build_source_context([row])
        self.assertIn("نص السؤال ومجموعة الخيارات مطابقان", context)
        self.assertIn("الإجابة المسجلة في المصدر: ب", context)
        self.assertIn("الشرح الموثوق", context)


    def test_explicit_source_review_warning_overrides_an_exact_saved_answer(self):
        row = question(
            "ihab_verbal",
            question_text="السؤال المطابق نصيًا",
            options=["الخيار الأول", "الخيار الثاني"],
            stored_answer="ب",
            explanation="شرح محفوظ لكنه يحتاج مراجعة.",
            needs_image=False,
            exact_stem_match=True,
            exact_option_set_match=True,
            source_review_needs_review=True,
            source_review_warning="الإجابة غير محسومة في المصدر.",
        )
        query = (
            "السؤال المطابق نصيًا\n"
            "أ) الخيار الأول\n"
            "ب) الخيار الثاني"
        )

        context = build_source_context([row])
        result = resolve_exact_source_answer(query, [row])

        self.assertIn("تحذير مراجعة مرتبطًا بالسؤال", context)
        self.assertIn("الإجابة غير محسومة في المصدر", context)
        self.assertIn("لا تعتمد الإجابة أو الشرح المحفوظين كحقيقة نهائية", context)
        self.assertNotIn("الإجابة المسجلة في المصدر (غير محسومة بسبب تحذير المراجعة): ب", context)
        self.assertNotIn("شرح محفوظ لكنه يحتاج مراجعة.", context)
        self.assertEqual(result["status"], "review_required")

    def test_q6320_manual_answer_conflict_hides_saved_key_and_requires_review(self):
        row = question(
            "ihab_verbal",
            id=6320,
            question_text="الباقي عمليات تحدث للماء",
            options=[
                {"label": "أ", "text": "فوران"},
                {"label": "ب", "text": "غليان"},
                {"label": "ج", "text": "فيضان"},
                {"label": "د", "text": "انصهار"},
            ],
            stored_answer="ج",
            explanation=None,
            needs_image=False,
            incomplete=False,
            source_review_needs_review=True,
            source_review_warning=(
                "تعارض غير محسوم: تقرير الصورة يحدد الخيار د (انصهار)، "
                "بينما JSON الحالي يسجل ج. لم يتم تغيير الإجابة دون تأكيد."
            ),
        )
        query = (
            "الباقي عمليات تحدث للماء\n"
            "أ) فوران\n"
            "ب) غليان\n"
            "ج) فيضان\n"
            "د) انصهار"
        )

        result = resolve_exact_source_answer(query, [row])
        context = build_source_context([row])

        self.assertEqual(result["status"], "review_required")
        self.assertEqual(result["record_ids"], [6320])
        self.assertIn("تقرير الصورة يحدد الخيار د", context)
        self.assertIn("لا يوجد مفتاح معتمد للاستخدام", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: ج", context)
        self.assertNotIn("الإجابة المسجلة في المصدر (غير محسومة", context)

    def test_ihab_open_answer_with_correction_note_conflict_requires_review(self):
        from source_rag import build_source_context

        row = question(
            "ihab_verbal",
            id=7177,
            question_text="أشقى الناس من خالف هواه ، وابتعد عن الشهوات",
            options=[],
            stored_answer="أشقى",
            explanation="التصحيح : أسعد",
            category="verbal",
            subcategory="error_correction",
            needs_image=False,
        )

        result = resolve_exact_source_answer(
            "أشقى الناس من خالف هواه ، وابتعد عن الشهوات",
            [row],
        )

        self.assertEqual(result["status"], "review_required")
        self.assertEqual(result["record_ids"], [7177])
        self.assertTrue(row["source_review_needs_review"])
        context = build_source_context([row])
        self.assertIn("لا يوجد مفتاح معتمد للاستخدام", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: أشقى", context)

    def test_ihab_multiple_choice_error_correction_remains_eligible(self):
        row = question(
            "ihab_verbal",
            id=7178,
            question_text="لا يكون ترويج الباطل إلا في الأزمنة والأمكنة المتشبعة بالعلم",
            options=["ترويج", "المتشبعة"],
            stored_answer="ب",
            explanation="التصحيح : الخالية",
            category="verbal",
            subcategory="error_correction",
            needs_image=False,
        )
        query = (
            "لا يكون ترويج الباطل إلا في الأزمنة والأمكنة المتشبعة بالعلم\n"
            "أ) ترويج\n"
            "ب) المتشبعة"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "المتشبعة")

    def test_warning_text_alone_blocks_direct_source_answer(self):
        row = question(
            "ihab_verbal",
            question_text="السؤال المطابق نصيًا",
            options=["الخيار الأول", "الخيار الثاني"],
            stored_answer="ب",
            needs_image=False,
            source_review_warning="توجد إجابتان متعارضتان.",
        )
        query = (
            "السؤال المطابق نصيًا\n"
            "أ) الخيار الأول\n"
            "ب) الخيار الثاني"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "review_required")

    def test_administrative_page_audit_status_alone_does_not_block_source_answer(self):
        row = question(
            "ihab_verbal",
            question_text="السؤال المطابق نصيًا",
            options=["الخيار الأول", "الخيار الثاني"],
            stored_answer="ب",
            needs_image=False,
            exact_stem_match=True,
            exact_option_set_match=True,
            page_audit_status="needs_review",
        )
        query = (
            "السؤال المطابق نصيًا\n"
            "أ) الخيار الأول\n"
            "ب) الخيار الثاني"
        )

        result = resolve_exact_source_answer(query, [row])
        context = build_source_context([row])

        self.assertEqual(result["status"], "supported")
        self.assertIn("الإجابة المسجلة في المصدر: ب", context)
        self.assertIn("لا تعني وحدها وجود تحذير على إجابة السؤال", context)


class QuantitativeRetrievalStemGuardTests(unittest.TestCase):
    def test_verbal_option_word_does_not_trigger_quantitative_knowledge_retrieval(self):
        text = (
            "تهاجر الحيتان في ......... كبيرة وخاصة في موسم تكاثرها "
            "وتقطع ........ طويلة في المحيطات والبحار.\n"
            "أ) جماعات – عملاً\n"
            "ب) أفواج – رحلة\n"
            "ج) أسراب – أسفاراً\n"
            "د) مجموعة – أزمنة"
        )
        self.assertFalse(should_retrieve_quantitative_knowledge(text, []))

    def test_known_verbal_retrieval_candidate_overrides_lexical_number_cue(self):
        text = "في المدرسة نتعلم ثم نواجه الامتحانات، أما في الحياة فإننا نواجه الامتحانات وبعدها نتعلم الدروس."
        self.assertFalse(
            should_retrieve_quantitative_knowledge(
                text,
                [{"source_code": "ihab_verbal", "category": "verbal", "subcategory": "reading_comprehension"}],
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)


class VerbalPassageEvidenceTests(unittest.TestCase):
    def test_exact_verbal_match_attaches_highlights_and_question_side_notes(self):
        stem = "من خلال النص فإن صفة التروي تعتبر:"
        raw = {
            "passage": {
                "id": "P1",
                "title": "قطعة الرفق",
                "text": "يمكن تنمية صفة الرفق بالتدريب والمحاولة.",
                "highlighted_sentences": ["صفة الرفق يمكن تنميتها بالتدريب والمحاولة."],
            },
            "questions": [{
                "question_text": stem,
                "options": ["نادرة", "منتشرة", "مكتسبة", "مندثرة"],
                "stored_answer": "ج",
                "review_note": "هذه الملاحظة تخص السؤال نفسه.",
                "needs_review": False,
                "passage_id": "P1",
            }],
        }
        row = question(
            "ihab_verbal",
            id=9201,
            source_page_id=920,
            question_text=stem,
            options=[
                {"label": "أ", "text": "نادرة"},
                {"label": "ب", "text": "منتشرة"},
                {"label": "ج", "text": "مكتسبة"},
                {"label": "د", "text": "مندثرة"},
            ],
            category="verbal",
            subcategory="reading_comprehension",
            question_order=2,
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 550,
                    "title": "قطعة الرفق",
                    "passage_text": "نص القطعة المحفوظ في جدول passages.",
                    "source_page_id": 920,
                    "display_order": 1,
                }],
                "source_pages": [{
                    "id": 920,
                    "raw_extraction": raw,
                    "content_blocks": {
                        "page_notes": ["ملاحظة جانبية بجانب السؤال الثاني تخص صفة التروي."]
                    },
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertEqual(attached["passage_text"], "نص القطعة المحفوظ في جدول passages.")
        self.assertEqual(
            attached["passage_highlights"],
            ["صفة الرفق يمكن تنميتها بالتدريب والمحاولة."],
        )
        self.assertEqual(
            attached["source_review_note"],
            "هذه الملاحظة تخص السؤال نفسه.",
        )
        self.assertEqual(
            attached["source_page_notes"],
            ["ملاحظة جانبية بجانب السؤال الثاني تخص صفة التروي."],
        )
        context = build_source_context([attached])
        self.assertIn("جمل معلّمة في نص القطعة بالمصدر", context)
        self.assertIn("صفة الرفق يمكن تنميتها بالتدريب والمحاولة.", context)
        self.assertIn("ملاحظة توضيحية مرتبطة بهذا السؤال", context)
        self.assertIn("ملاحظة جانبية بجانب السؤال الثاني", context)


    def test_content_block_highlights_are_attached_to_the_exact_same_page_passage(self):
        stem = "ما الفكرة التي يؤكدها النص؟"
        passage_text = "يتناول النص أثر التدريب في اكتساب المهارات وتحسين الأداء."
        highlight = "يساعد التدريب المنتظم على إتقان المهارات."
        options = ["التدريب", "الإهمال", "التسرع", "التوقف"]
        row = question(
            "ihab_verbal",
            id=9301,
            source_page_id=930,
            passage_id=550,
            question_text=stem,
            options=options,
            category="verbal",
            subcategory="reading_comprehension",
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 550,
                    "title": "قطعة التدريب",
                    "passage_text": passage_text,
                    "source_page_id": 930,
                    "display_order": 1,
                }],
                "source_pages": [{
                    "id": 930,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": options,
                        }],
                    },
                    "content_blocks": {
                        "page_notes": [],
                        "passages": [{
                            "text": passage_text,
                            "highlighted_sentences": [highlight],
                        }],
                    },
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertEqual(attached["passage_text"], passage_text)
        self.assertEqual(attached["passage_highlights"], [highlight])
        context = build_source_context([attached])
        self.assertIn(highlight, context)
        self.assertIn("جمل معلّمة في نص القطعة بالمصدر", context)


    def test_single_content_only_passage_supplies_highlights_when_passage_row_is_missing(self):
        stem = "ما الفكرة التي يؤكدها النص؟"
        passage_text = "يعرض النص أثر التعاون في إنجاز الأعمال وتحقيق الأهداف."
        highlight = "يساعد التعاون على إنجاز العمل بصورة أفضل."
        options = ["التعاون", "الانعزال", "التأخير", "الإهمال"]
        row = question(
            "ihab_verbal",
            id=9303,
            source_page_id=932,
            question_text=stem,
            options=options,
            category="verbal",
            subcategory="reading_comprehension",
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [],
                "source_pages": [{
                    "id": 932,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": options,
                        }],
                    },
                    "content_blocks": {
                        "page_notes": [],
                        "passages": [{
                            "text": passage_text,
                            "highlighted_sentences": [highlight],
                        }],
                    },
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertEqual(attached["passage_text"], passage_text)
        self.assertEqual(attached["passage_highlights"], [highlight])


    def test_content_block_highlights_never_cross_linked_passage_boundaries(self):
        stem = "ما الفكرة التي يؤكدها النص؟"
        first_text = "النص الأول يتحدث عن الزراعة والمحاصيل."
        second_text = "النص الثاني يتحدث عن التدريب واكتساب المهارات."
        first_highlight = "تبدأ الزراعة بإعداد التربة."
        second_highlight = "يساعد التدريب المنتظم على إتقان المهارات."
        options = ["التدريب", "الإهمال", "التسرع", "التوقف"]
        row = question(
            "ihab_verbal",
            id=9302,
            source_page_id=931,
            passage_id=551,
            question_text=stem,
            options=options,
            category="verbal",
            subcategory="reading_comprehension",
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [
                    {
                        "id": 550,
                        "title": "قطعة الزراعة",
                        "passage_text": first_text,
                        "source_page_id": 931,
                        "display_order": 1,
                    },
                    {
                        "id": 551,
                        "title": "قطعة التدريب",
                        "passage_text": second_text,
                        "source_page_id": 931,
                        "display_order": 2,
                    },
                ],
                "source_pages": [{
                    "id": 931,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": options,
                            "passage_id": 551,
                        }],
                    },
                    "content_blocks": {
                        "page_notes": [],
                        "passages": [
                            {
                                "text": first_text,
                                "highlighted_sentences": [first_highlight],
                            },
                            {
                                "text": second_text,
                                "highlighted_sentences": [second_highlight],
                            },
                        ],
                    },
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertEqual(attached["passage_id"], 551)
        self.assertEqual(attached["passage_text"], second_text)
        self.assertEqual(attached["passage_highlights"], [second_highlight])
        self.assertNotIn(first_highlight, attached["passage_highlights"])

    def test_multi_paragraph_gate_uses_current_query_not_saved_alternative_stems(self):
        from source_rag import _attach_missing_verbal_section_passages

        saved_stem = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
            "// وفقاً لما جاء في الفقرة (٥) العالم الافتراضي والمحاكاة يعملان بطريقة تجعل الشخص :"
        )
        row = question(
            "ihab_verbal",
            id=4584,
            source_page_id=552,
            scan_page=230,
            section_id=339,
            section_name="التوحيدي والعالم الافتراضي",
            section_number=76,
            question_text=saved_stem,
            options=[
                "يدرك طريقة عملها",
                "يدرك عدم واقعيتها",
                "غير واع بعدم واقعيتها",
                "غير مدرك لأبعاد جاذبيتها",
            ],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=None,
            passage_text=None,
            needs_image=False,
        )
        current_query = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان :\n"
            "أ) يدرك طريقة عملها"
        )

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[],
        ), patch(
            "source_rag._attach_referenced_verbal_paragraphs"
        ) as attach_referenced:
            result = _attach_missing_verbal_section_passages(
                object(), current_query, [row], 8
            )

        self.assertIs(result[0], row)
        attach_referenced.assert_called_once()

    def test_referenced_paragraph_attachment_uses_current_query_not_saved_alternatives(self):
        from source_rag import _attach_referenced_verbal_paragraphs

        saved_stem = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
            "// وفقاً لما جاء في الفقرة (٥) العالم الافتراضي والمحاكاة يعملان بطريقة تجعل الشخص :"
        )
        row = question(
            "ihab_verbal",
            id=4584,
            source_page_id=552,
            scan_page=230,
            section_id=339,
            section_name="التوحيدي والعالم الافتراضي",
            section_number=76,
            question_text=saved_stem,
            options=[
                "يدرك طريقة عملها",
                "يدرك عدم واقعيتها",
                "غير واع بعدم واقعيتها",
                "غير مدرك لأبعاد جاذبيتها",
            ],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=None,
            passage_text=None,
            needs_image=False,
        )
        unrelated_same_section_passage = {
            "id": 139,
            "passage_id": 139,
            "source_code": "ihab_verbal",
            "source_page_id": 552,
            "scan_page": 230,
            "section_name": "التوحيدي والعالم الافتراضي",
            "section_number": 76,
            "passage_title": "قطعة التوحيدي",
            "passage_text": (
                "قطعة التوحيدي::\n"
                "(١) فقرة أولى عن أبي حيان التوحيدي.\n"
                "(٢) فقرة ثانية عن حياته.\n"
                "(٣) فقرة ثالثة عن شخصيته.\n"
                "(٤) فقرة رابعة عن إحراق الكتب.\n"
                "(٥) فقرة خامسة غير موجودة في نص المصدر."
            ),
            "passage_match_score": 1.0,
            "match_origin": "nearby_same_section_passage_row",
        }
        current_query = "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان:"

        with patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[],
        ):
            _attach_referenced_verbal_paragraphs(
                object(),
                current_query,
                [row],
                [unrelated_same_section_passage],
            )

        self.assertNotIn("related_passage_segments", row)

    def test_mozambique_paragraph_recovers_from_adjacent_page_and_discards_wrong_current_passage(self):
        from source_rag import (
            _attach_missing_verbal_section_passages,
            build_source_context,
        )

        row = question(
            "ihab_verbal",
            id=5701,
            source_page_id=815,
            scan_page=493,
            section_id=440,
            section_name="السحب وموزمبيق",
            section_number=166,
            question_text="يفهم من الفقرة (١) أن :",
            options=[
                "البحر يحد موزمبيق من الغرب",
                "تنزانيا تحد موزمبيق من الجنوب",
                "البحر يحد موزمبيق من الشرق",
                "جنوب أفريقيا تحد موزمبيق من الشمال",
            ],
            stored_answer="البحر يحد موزمبيق من الشرق",
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=292,
            passage_title="مرض الأمعاء",
            passage_text=(
                "مرض الأمعاء يصيب الأطفال الذين يتناولون الحليب الصناعي "
                "٣ أضعاف الأطفال الذين يتناولون حليب الأم."
            ),
            needs_image=False,
        )
        correct_adjacent_passage = {
            "id": 291,
            "passage_id": 291,
            "source_code": "ihab_verbal",
            "source_page_id": 814,
            "scan_page": 492,
            "section_id": 440,
            "section_name": "السحب وموزمبيق",
            "section_number": 166,
            "passage_title": None,
            "passage_text": (
                "بعض السحب ينتشر أفقياً على صورة طبقات رقيقة.\n"
                "١. موزمبيق بلد أفريقي تقع على امتداد الساحل الشرقي لأفريقيا، "
                "بين تنزانيا في الشمال وجنوب أفريقيا في الجنوب، والمرتفعات تحدها "
                "من الغرب."
            ),
            "passage_match_score": 0.8,
            "match_origin": "nearby_same_section_passage_row",
        }
        query = (
            "يفهم من الفقرة (١) أن :\n"
            "أ) البحر يحد موزمبيق من الغرب\n"
            "ب) تنزانيا تحد موزمبيق من الجنوب\n"
            "ج) البحر يحد موزمبيق من الشرق\n"
            "د) جنوب أفريقيا تحد موزمبيق من الشمال"
        )

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[correct_adjacent_passage],
        ):
            result = _attach_missing_verbal_section_passages(
                object(), query, [row], 8
            )

        self.assertIs(result[0], row)
        self.assertIsNone(row.get("passage_text"))
        self.assertNotIn("passage_id", row)
        self.assertNotIn("passage_title", row)
        self.assertEqual(len(row["related_passage_segments"]), 1)
        self.assertEqual(row["related_passage_segments"][0]["scan_page"], 492)
        self.assertIn("موزمبيق", row["related_passage_segments"][0]["passage_text"])
        self.assertNotIn("source_passage_context_warning", row)

        context = build_source_context([row])
        self.assertIn("موزمبيق", context)
        self.assertNotIn("مرض الأمعاء", context)


    def test_page_wide_aggregate_passage_is_scoped_to_each_reading_question(self):
        from source_rag import _attach_verbal_page_passages
        questions = [
            {
                "question_text": "يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط :",
                "options": ["بقوة الزلزال", "بتاريخ وقوعه", "بنوع المكان", "بتعدد حدوثه"],
                "stored_answer": "بنوع المكان",
            },
            {
                "question_text": "تعد جملة «سيشعر المصاب بالسكري ...» في النص :",
                "options": ["سبباً لما قبلها", "نتيجة لما قبلها", "تأكيداً لما بعدها", "تمهيدا لما بعدها"],
                "stored_answer": "نتيجة لما قبلها",
            },
            {
                "question_text": "نستنبط من النص أن تقنية «غمر الأرض» تؤدي إلى زيادة :",
                "options": ["هطول الأمطار", "المياه الجوفية المستهلكة", "المياه المستفاد منها", "المياه السطحية الموفرة"],
                "stored_answer": "المياه المستفاد منها",
            },
            {
                "question_text": "يفهم من الفقرة السابقة أن :",
                "options": [
                    "مشكلات البيئة تواجه عقبات",
                    "المطر له مخاطر 100%",
                    "المطر جزء من مشكلات البيئة 100%",
                    "البيئة تتأثر بالمطر 100%",
                ],
                "stored_answer": "البيئة تتأثر بالمطر 100%",
            },
        ]
        earthquake = (
            "(2) وزلزال جزر أندريانوف عام 1957م في ألاسكا أيضاً وبلغت قوته 9,1 درجات "
            "وقد دمر جزيرة أدك بصورة كاملة، كما تسبب في تدمير حوض السفن في جزيرة إنماك "
            "المجاورة، وخطوط النفط الضخمة في منطقة ساندباي. وزلزال كمتشكة عام 1952م "
            "الذي بلغت قوته تسع درجات وضرب منطقة كمتشكة على الحدود بين اليابان وروسيا "
            "وإن لم يسفر عن خسائر في الأرواح، واقتصرت أضراره على الماديات فقط."
        )
        diabetes = (
            "قطعة مرض السكري::\n"
            "يعد مرض السكري من الأمراض المنتشرة في هذا العصر، ولهذا المرض أعراض كثيرة، "
            "ومنها الشعور بالعطش وجفاف الفم والحلق؛ وبالتالي سيشعر المصاب بالسكري بالحاجة "
            "الدائمة إلى التبول."
        )
        grazing = (
            "من سبل إدارة المراعي على نحو مثمر إنشاء سدود ترابية وعقوم وحواجز من أجل "
            "توزيع مياه الأمطار والاستفادة من مياه الجريان السطحي. وقد تصل أحياناً كمية "
            "المياه المستخدمة في غمر الأرض الرعوية بهذه الطريقة إلى 5 إلى 10 أمثال "
            "الهطول المطري، مما يساعد على توفير كميات هائلة من مياه الآبار."
        )
        acid_rain = (
            "يعتبر المطر الحمضي من أخطر مشكلات البيئة التي تواجهها، ويؤثر على قطاع كبير منها."
        )
        full_text = "\n\n".join([earthquake, diabetes, grazing, acid_rain])
        highlights = [
            "تسبب في تدمير حوض السفن في جزيرة إنماك المجاورة، وخطوط النفط الضخمة في منطقة ساندباي.",
            "إن لم يسفر عن خسائر في الأرواح، واقتصرت أضراره على الماديات فقط.",
            "سيشعر المصاب بالسكري بالحاجة الدائمة إلى التبول.",
            "والاستفادة من مياه الجريان السطحي.",
            "توفير كميات هائلة من مياه الآبار.",
        ]
        raw_passage = {"id": "P1", "text": full_text, "highlighted_sentences": highlights}
        raw_questions = [dict(item) for item in questions]
        page = {
            "id": 328,
            "raw_extraction": {"passage": raw_passage, "questions": raw_questions},
            "content_blocks": {"passages": [{"text": full_text, "highlighted_sentences": highlights}]},
        }
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 2,
                    "title": None,
                    "passage_text": full_text,
                    "source_page_id": 328,
                    "display_order": 1,
                }],
                "source_pages": [page],
            },
        )
        rows = [
            question(
                "ihab_verbal",
                id=3606 + index,
                source_page_id=328,
                scan_page=6,
                question_text=item["question_text"],
                options=item["options"],
                stored_answer=item["stored_answer"],
                question_order=index + 1,
                category="verbal",
                subcategory="reading_comprehension",
                passage_id=None,
                passage_text=None,
                needs_image=False,
            )
            for index, item in enumerate(questions)
        ]

        attached = _attach_verbal_page_passages(client, rows)
        expected = [
            (earthquake, highlights[:2]),
            (diabetes, [highlights[2]]),
            (grazing, highlights[3:]),
            (acid_rain, []),
        ]
        for row, (expected_text, expected_highlights) in zip(attached, expected):
            with self.subTest(question_id=row["id"]):
                self.assertEqual(row["passage_text"], expected_text)
                self.assertEqual(row.get("passage_highlights", []), expected_highlights)
                self.assertEqual(row["match_origin"], "same_source_page_passage_segment")
                self.assertNotIn("passage_id", row)
                for other_text in (diabetes, grazing, acid_rain, earthquake):
                    if other_text != expected_text:
                        self.assertNotIn(other_text, row["passage_text"])

    def test_ambiguous_page_wide_passage_does_not_attach_full_page_or_highlights(self):
        from source_rag import _attach_verbal_page_passages
        full_text = (
            "قطعة المرض الأول::\nمعلومات عن المرض الأول وأعراضه.\n\n"
            "قطعة المرض الثاني::\nمعلومات عن المرض الثاني وأعراضه.\n\n"
            "قطعة المرض الثالث::\nمعلومات عن المرض الثالث وأعراضه."
        )
        row = question(
            "ihab_verbal",
            id=9399,
            source_page_id=939,
            scan_page=939,
            question_text="ما الفكرة العامة للنص؟",
            options=["المرض", "العلاج", "المعلومات", "الأعراض"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=None,
            passage_text=None,
            needs_image=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 939,
                    "passage_text": full_text,
                    "source_page_id": 939,
                    "display_order": 1,
                }],
                "source_pages": [{
                    "id": 939,
                    "raw_extraction": {
                        "passage": {"id": "P1", "text": full_text, "highlighted_sentences": ["معلومة مشتركة."]},
                        "questions": [{"question_text": row["question_text"], "options": row["options"]}],
                    },
                    "content_blocks": {
                        "passages": [{"text": full_text, "highlighted_sentences": ["معلومة مشتركة."]}]
                    },
                }],
            },
        )

        attached = _attach_verbal_page_passages(client, [row])[0]

        self.assertTrue(attached.get("source_passage_segment_ambiguous"))
        self.assertIsNone(attached.get("passage_text"))
        self.assertFalse(attached.get("passage_highlights"))
        self.assertIsNone(attached.get("passage_id"))

    def test_explicit_two_paragraph_question_attaches_missing_prior_paragraph_from_same_section(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=3606,
            source_page_id=328,
            scan_page=6,
            section_id=264,
            section_name="الزلازل والسكري",
            section_number=1,
            question_text="يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط:",
            options=["بقوة الزلزال", "بتاريخ وقوعه", "بنوع المكان", "بتعدد حدوثه"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=2,
            passage_text="(2) زلزال كمتشكة عام 1952م بلغت قوته تسع درجات ولم يسفر عن خسائر في الأرواح.",
            needs_image=False,
        )
        prior_passage = {
            "id": 1,
            "passage_id": 1,
            "source_code": "ihab_verbal",
            "source_page_id": 327,
            "scan_page": 5,
            "section_name": "الزلازل والسكري",
            "section_number": 1,
            "passage_title": "قطعة الزلازل",
            "passage_text": (
                "قطعة سابقة لا تخص السؤال.\n\nالزلازل ::\n"
                "(١) زلزال تشيلي عام (١٩٦٠) قتل ألفي شخص، "
                "ثم انتقلت هزاته إلى أماكن أخرى وأوقعت خسائر مختلفة."
            ),
            "passage_match_score": 0.71,
            "match_origin": "preceding_section_header",
        }
        unrelated_passage = dict(
            prior_passage,
            id=99,
            passage_id=99,
            source_page_id=400,
            scan_page=78,
            section_name="المدينة المنورة",
            section_number=25,
            passage_text="(١) فقرة من قسم آخر لا ترتبط بهذا السؤال.",
        )

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[prior_passage, unrelated_passage],
        ) as search:
            attached_rows = _attach_missing_verbal_section_passages(
                object(),
                row["question_text"] + "\nأ) بقوة الزلزال",
                [row],
                8,
            )

        self.assertIs(attached_rows[0], row)
        self.assertEqual(
            [item["paragraph_number"] for item in row["related_passage_segments"]],
            [1],
        )
        segment = row["related_passage_segments"][0]
        self.assertEqual(segment["scan_page"], 5)
        self.assertIn("(١) زلزال تشيلي", segment["passage_text"])
        self.assertNotIn("قطعة سابقة لا تخص السؤال", segment["passage_text"])
        self.assertNotIn("فقرة من قسم آخر", segment["passage_text"])
        self.assertEqual(search.call_count, 1)

        context = build_source_context([row])
        self.assertIn("نص الفقرة رقم 1 المرتبطة بالسؤال", context)
        self.assertIn("زلزال تشيلي عام", context)
        self.assertIn("زلزال كمتشكة", context)

    def test_explicit_two_paragraph_stem_does_not_require_subcategory_to_recover_passages(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=3606,
            source_page_id=328,
            scan_page=6,
            section_id=264,
            question_text="يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط:",
            options=["بقوة الزلزال", "بتاريخ وقوعه", "بنوع المكان", "بتعدد حدوثه"],
            category="verbal",
            subcategory=None,
            passage_text=None,
            needs_image=False,
        )
        paragraph_one = (
            "الزلازل ::\n"
            "(١) زلزال ألاسكا عام ١٩٦٤ وصلت قوته إلى ٩,٢ درجات."
        )
        paragraph_two = "(2) زلزال كمتشكة بلغت قوته تسع درجات ولم يسفر عن خسائر في الأرواح."
        client = FakeTableSupabase(
            [],
            {
                "sections": [{"id": 264, "name": "الزلازل والسكري", "number": 1}],
                "source_pages": [
                    {
                        "id": 326,
                        "source_code": "ihab_verbal",
                        "scan_page": 4,
                        "page_type": "section_header",
                        "raw_extraction": {"section": {"name": "الزلازل والسكري", "number": 1}},
                    },
                    {
                        "id": 327,
                        "source_code": "ihab_verbal",
                        "scan_page": 5,
                        "page_type": "questions",
                        "raw_extraction": {},
                        "content_blocks": {},
                    },
                    {
                        "id": 328,
                        "source_code": "ihab_verbal",
                        "scan_page": 6,
                        "page_type": "questions",
                        "raw_extraction": {},
                        "content_blocks": {},
                    },
                ],
                "passages": [
                    {"id": 1, "title": "الزلازل", "passage_text": paragraph_one,
                     "source_page_id": 327, "display_order": 1},
                    {"id": 2, "title": "الزلازل", "passage_text": paragraph_two,
                     "source_page_id": 328, "display_order": 1},
                ],
            },
        )

        with patch("source_rag.search_verbal_passage_sections", return_value=[]):
            _attach_missing_verbal_section_passages(
                client, row["question_text"], [row], 8
            )

        self.assertEqual(
            [item["paragraph_number"] for item in row["related_passage_segments"]],
            [1, 2],
        )
        combined = " ".join(item["passage_text"] for item in row["related_passage_segments"])
        self.assertIn("٩,٢ درجات", combined)
        self.assertIn("زلزال كمتشكة", combined)

    def test_two_paragraph_question_recovers_both_passages_when_question_row_has_no_passage_text_or_section_name(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=3606,
            source_page_id=328,
            scan_page=6,
            section_id=264,
            section_name=None,
            section_number=None,
            question_text="يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط:",
            options=["بقوة الزلزال", "بتاريخ وقوعه", "بنوع المكان", "بتعدد حدوثه"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=None,
            passage_text=None,
            needs_image=False,
        )
        paragraph_one = (
            "الزلازل ::\n"
            "(١) زلزال تشيلي سجل ٩,٥ درجات، وزلزال ألاسكا عام ١٩٦٤ وصلت قوته إلى ٩,٢ درجات."
        )
        paragraph_two = (
            "(2) زلزال كمتشكة عام 1952م بلغت قوته تسع درجات ولم يسفر عن خسائر في الأرواح، "
            "والزلزال الذي وقع قبالة سواحل سومطرة عام 2004م بلغت قوته 8,9 درجات وقضى على أكثر من 200 ألف شخص."
        )
        client = FakeTableSupabase(
            [],
            {
                "sections": [{
                    "id": 264,
                    "name": "الزلازل والسكري",
                    "number": 1,
                }],
                "source_pages": [
                    {
                        "id": 326,
                        "source_code": "ihab_verbal",
                        "scan_page": 4,
                        "page_type": "section_header",
                        "raw_extraction": {
                            "section": {"name": "الزلازل والسكري", "number": 1}
                        },
                    },
                    {
                        "id": 327,
                        "source_code": "ihab_verbal",
                        "scan_page": 5,
                        "page_type": "questions",
                        "raw_extraction": {"passages": [{"id": "raw-p1", "text": paragraph_one}]},
                        "content_blocks": {},
                    },
                    {
                        "id": 328,
                        "source_code": "ihab_verbal",
                        "scan_page": 6,
                        "page_type": "questions",
                        "raw_extraction": {"passages": [{"id": "raw-p2", "text": paragraph_two}]},
                        "content_blocks": {},
                    },
                ],
                "passages": [
                    {
                        "id": 1,
                        "title": "الزلازل",
                        "passage_text": paragraph_one,
                        "source_page_id": 327,
                        "display_order": 1,
                    },
                    {
                        "id": 2,
                        "title": "الزلازل",
                        "passage_text": paragraph_two,
                        "source_page_id": 328,
                        "display_order": 1,
                    },
                ],
            },
        )

        with patch("source_rag.search_verbal_passage_sections", return_value=[]):
            attached_rows = _attach_missing_verbal_section_passages(
                client,
                row["question_text"],
                [row],
                8,
            )

        self.assertIs(attached_rows[0], row)
        self.assertEqual(
            [item["paragraph_number"] for item in row["related_passage_segments"]],
            [1, 2],
        )
        combined = "\n".join(item["passage_text"] for item in row["related_passage_segments"])
        self.assertIn("ألاسكا عام ١٩٦٤ وصلت قوته إلى ٩,٢ درجات", combined)
        self.assertIn("زلزال كمتشكة", combined)
        self.assertIn("سومطرة", combined)
        context = build_source_context([row])
        self.assertIn("٩,٢ درجات", context)
        self.assertIn("أكثر من 200 ألف شخص", context)
        self.assertEqual(row["section_name"], "الزلازل والسكري")
        self.assertEqual(row["section_number"], 1)

    def test_explicit_prior_paragraph_loads_from_adjacent_same_section_page_when_similarity_search_misses(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=3606,
            source_page_id=328,
            scan_page=6,
            section_id=264,
            section_name="الزلازل والسكري",
            section_number=1,
            question_text="يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط:",
            options=["بقوة الزلزال", "بتاريخ وقوعه", "بنوع المكان", "بتعدد حدوثه"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=2,
            passage_text="(2) زلزال كمتشكة عام 1952م بلغت قوته تسع درجات ولم يسفر عن خسائر في الأرواح.",
            needs_image=False,
        )
        page_five_text = (
            "مقدمة بعيدة.\n\nالزلازل ::\n"
            "(١) منذ بدء تسجيل الزلازل علمياً فإن أعتى الزلازل كانت على النحو التالي: "
            "زلزال تشيلي سجل ٩,٥ درجات، وزلزال ألاسكا عام ١٩٦٤ وصلت قوته إلى ٩,٢ درجات."
        )
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [
                    {
                        "id": 326,
                        "source_code": "ihab_verbal",
                        "scan_page": 4,
                        "page_type": "section_header",
                        "raw_extraction": {
                            "section": {"name": "الزلازل والسكري", "number": 1}
                        },
                    },
                    {
                        "id": 327,
                        "source_code": "ihab_verbal",
                        "scan_page": 5,
                        "page_type": "questions",
                        "raw_extraction": {"passages": [{"id": "raw-p1", "text": page_five_text}]},
                        "content_blocks": {},
                    },
                    {
                        "id": 328,
                        "source_code": "ihab_verbal",
                        "scan_page": 6,
                        "page_type": "questions",
                        "raw_extraction": {},
                        "content_blocks": {},
                    },
                ],
                "passages": [
                    {
                        "id": 1,
                        "title": "الزلازل",
                        "passage_text": page_five_text,
                        "source_page_id": 327,
                        "display_order": 1,
                    },
                    {
                        "id": 2,
                        "title": "الزلازل",
                        "passage_text": row["passage_text"],
                        "source_page_id": 328,
                        "display_order": 1,
                    },
                ],
            },
        )

        with patch("source_rag.search_verbal_passage_sections", return_value=[]):
            attached_rows = _attach_missing_verbal_section_passages(
                client,
                row["question_text"],
                [row],
                8,
            )

        self.assertIs(attached_rows[0], row)
        self.assertEqual(len(row["related_passage_segments"]), 1)
        segment = row["related_passage_segments"][0]
        self.assertEqual(segment["paragraph_number"], 1)
        self.assertEqual(segment["scan_page"], 5)
        self.assertIn("تشيلي سجل ٩,٥ درجات", segment["passage_text"])
        self.assertIn("ألاسكا عام ١٩٦٤ وصلت قوته إلى ٩,٢ درجات", segment["passage_text"])
        self.assertNotIn("مقدمة بعيدة", segment["passage_text"])
        context = build_source_context([row])
        self.assertIn("٩,٢ درجات", context)
        self.assertIn("فقرة رقم 1", context)

    def test_referenced_paragraph_attachment_does_not_cross_verbal_section_boundary(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=3606,
            source_page_id=328,
            scan_page=6,
            section_id=264,
            section_name="الزلازل والسكري",
            section_number=1,
            question_text="يفهم من الفقرتين (1) و (2) أن عدد ضحايا الزلزال يرتبط:",
            category="verbal",
            subcategory="reading_comprehension",
            passage_text="(2) زلزال كمتشكة عام 1952م.",
            needs_image=False,
        )
        other_section = {
            "id": 99,
            "passage_id": 99,
            "source_code": "ihab_verbal",
            "source_page_id": 400,
            "scan_page": 78,
            "section_name": "المدينة المنورة",
            "section_number": 25,
            "passage_text": "(١) فقرة من قسم آخر.",
            "passage_match_score": 0.9,
        }

        with patch("source_rag.search_verbal_passage_sections", return_value=[other_section]):
            _attach_missing_verbal_section_passages(
                object(), row["question_text"], [row], 8
            )

        self.assertNotIn("related_passage_segments", row)

    def test_single_paragraph_reference_does_not_expand_to_neighbouring_passages(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            source_page_id=328,
            section_name="الزلازل والسكري",
            section_number=1,
            question_text="يفهم من الفقرة (2) أن عدد الضحايا يرتبط:",
            category="verbal",
            subcategory="reading_comprehension",
            passage_text="(2) يرتبط عدد الضحايا بنوع المكان الذي وقع فيه الزلزال.",
            needs_image=False,
        )
        with patch("source_rag.search_verbal_passage_sections") as search:
            _attach_missing_verbal_section_passages(
                object(), row["question_text"], [row], 8
            )
        search.assert_not_called()
        self.assertNotIn("related_passage_segments", row)


    def test_aggregate_page_with_alternative_stem_uses_options_to_select_japan_piece(self):
        from source_rag import _select_aggregate_verbal_passage_segment

        row = {
            "question_text": "تتكلم الفقرة (٣) عن // ماذا نستفيد من الفقرة (٣) :",
            "options": [
                "الناحية الاقتصادية أكثر أهمية من الناحية النظامية",
                "الناحية الاقتصادية أقل أهمية من الناحية النظامية",
                "الاقتصاد أهم عامل للانتقال",
                "الثقافة في اليابان هي سبب عدم انتقال الناس لها",
            ],
        }
        aggregate = (
            "قطعة الفراغ:\n"
            "ما من شيء أثقل على الانسان من الوقت الذي يقضيه بدون فعل شيء.\n\n"
            "قطعة إيطاليا واليابان:\n"
            "تقوم الدول المتقدمة خاصة أمريكا بجذب المفكرين والعلماء من الدول النامية "
            "وإغرائهم بالمال وتوفير كل سبل الراحة لهم. فالعوامل الاقتصادية أكثر ما يجعل "
            "الناس ينتقلون من بلادهم، إلا أن إيطاليا لم تستطع تحقيق ذلك بسبب مشاكل نظامية. "
            "العادات في اليابان غريبة، وكان العامل الثقافي في اليابان الأكبر تأثيراً على "
            "العلماء، وأصبحوا يتجنبون الانتقال والعمل في اليابان بسبب اختلاف الثقافات."
        )

        selected = _select_aggregate_verbal_passage_segment(row, aggregate)

        self.assertIsNotNone(selected)
        self.assertFalse(selected.get("ambiguous"))
        self.assertIn("قطعة إيطاليا واليابان", selected["text"])
        self.assertIn("العامل الثقافي في اليابان", selected["text"])
        self.assertNotIn("قطعة الفراغ", selected["text"])

    def test_japan_paragraph_recovers_unique_unumbered_section_piece(self):
        from source_rag import _attach_missing_verbal_section_passages

        query = (
            "تتكلم الفقرة ( ٣ ) عن / ماذا نستفيد من الفقرة ( ٣ ) :\n"
            "أ) الناحية الاقتصادية أكثر أهمية من الناحية النظامية\n"
            "ب) الناحية الاقتصادية أقل أهمية من الناحية النظامية\n"
            "ج) الاقتصاد أهم عامل للانتقال\n"
            "د) الثقافة في اليابان هي سبب عدم انتقال الناس لها"
        )
        row = question(
            "ihab_verbal",
            id=3672,
            source_page_id=343,
            scan_page=21,
            section_id=269,
            section_name="ثقافة اليابان والفراغ",
            section_number=6,
            question_text="تتكلم الفقرة ( ٣ ) عن // ماذا نستفيد من الفقرة ( ٣ ) :",
            options=[
                "الناحية الاقتصادية أكثر أهمية من الناحية النظامية",
                "الناحية الاقتصادية أقل أهمية من الناحية النظامية",
                "الاقتصاد أهم عامل للانتقال",
                "الثقافة في اليابان هي سبب عدم انتقال الناس لها",
            ],
            stored_answer="الثقافة في اليابان هي سبب عدم انتقال الناس لها",
            category="verbal",
            subcategory="reading_comprehension",
            passage_text=None,
            source_passage_segment_ambiguous=True,
            needs_image=False,
        )
        adjacent_aggregate = {
            "id": 11,
            "passage_id": 11,
            "source_code": "ihab_verbal",
            "source_page_id": 342,
            "scan_page": 20,
            "section_id": 269,
            "section_name": "ثقافة اليابان والفراغ",
            "section_number": 6,
            "passage_text": (
                "قطعة الفراغ:\n"
                "ما من شيء أثقل على الإنسان من الوقت الذي يقضيه بدون فعل شيء.\n\n"
                "قطعة إيطاليا واليابان:\n"
                "تقوم الدول المتقدمة خاصة أمريكا بجذب المفكرين والعلماء من الدول النامية "
                "وتوفير سبل الراحة والإمكانيات. العوامل الاقتصادية تجعل الناس ينتقلون، "
                "إلا أن إيطاليا لم تستطع تحقيق ذلك بسبب مشاكل نظامية وقوانين صارمة. "
                "العادات في اليابان غريبة، وكان العامل الثقافي في اليابان الأكبر تأثيراً "
                "على العلماء؛ إذ يتجنبون الانتقال والعمل فيها بسبب اختلاف الثقافات."
            ),
            "passage_match_score": 1.0,
            "match_origin": "nearby_same_section_passage_row",
        }

        with patch("source_rag.search_verbal_passage_sections", return_value=[]), patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[adjacent_aggregate],
        ):
            _attach_missing_verbal_section_passages(
                object(), query, [row], 8
            )

        self.assertIsNone(row.get("passage_text"))
        self.assertEqual(len(row.get("related_passage_segments") or []), 1)
        attached = row["related_passage_segments"][0]
        self.assertEqual(attached["scan_page"], 20)
        self.assertIn("قطعة إيطاليا واليابان", attached["passage_text"])
        self.assertIn("العامل الثقافي في اليابان", attached["passage_text"])
        self.assertNotIn("قطعة الفراغ", attached["passage_text"])
        self.assertNotIn("قطعة الأكسجين", str(row.get("related_passage_segments")))


    def test_single_missing_paragraph_attaches_unique_same_section_aggregate_piece(self):
        from source_rag import _attach_missing_verbal_section_passages

        query = (
            "وفقا لما ورد في الفقرة (٣) كم نسبة المياه التي توفرها السدود ؟\n"
            "أ) ٠,٥ ٪\nب) ١ ٪\nج) ٢ ٪\nد) ٢,٥ ٪"
        )
        row = question(
            "ihab_verbal",
            id=3740,
            source_page_id=361,
            scan_page=39,
            section_id=274,
            section_name="الحج والمواليد",
            section_number=11,
            question_text=(
                "كم نسبة الأراضي المروية من مياه السدود ؟ "
                "// وفقا لما ورد في الفقرة (٣) كم نسبة المياه التي توفرها السدود ؟"
            ),
            options=["٠,٥ ٪", "١ ٪", "٢ ٪", "٢,٥ ٪"],
            stored_answer="٠,٥ ٪",
            category="verbal",
            subcategory="reading_comprehension",
            passage_text=(
                "المواليد والوفيات (صيغة مشابهة )\n"
                "في مطلع الستينات بدأت فرنسا تلاحظ قلة عدد المواليد ."
            ),
            needs_image=False,
        )
        adjacent_aggregate = {
            "id": 24,
            "passage_id": 24,
            "source_code": "ihab_verbal",
            "source_page_id": 360,
            "scan_page": 38,
            "section_name": "الحج والمواليد",
            "section_number": 11,
            "passage_text": (
                "قطعة الحج\n"
                "بلغ عدد المسلمين حسب التعداد الرسمي أكثر من مليار نسمة، "
                "وعشر هذا العدد راغبون في أداء فريضة الحج.\n\n"
                "لقد قامت الدولة بحملات تنظيمية غذائية وصحية وهندسية "
                "لتوفير الظروف لأداء حج خالي من المتاعب.\n\n"
                "قطعة السدود\n"
                "يجب على البلدان أن يكون لها موارد مائية وفيرة، ويمكن أن توفر "
                "موارد مائية من خلال البحار بنسبة ٨٦٪، والمياه الجوفية بنسبة "
                "١٣.٥٪، والنسبة الباقية للسدود الطبيعية."
            ),
            "passage_match_score": 1.0,
            "match_origin": "nearby_same_section_passage_row",
        }

        with patch("source_rag.search_verbal_passage_sections", return_value=[]), patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[adjacent_aggregate],
        ):
            _attach_missing_verbal_section_passages(
                object(), query, [row], 8
            )

        self.assertEqual(len(row.get("related_passage_segments") or []), 1)
        attached = row["related_passage_segments"][0]
        self.assertEqual(attached["paragraph_number"], 3)
        self.assertEqual(attached["passage_id"], 24)
        self.assertEqual(attached["scan_page"], 38)
        self.assertIn("قطعة السدود", attached["passage_text"])
        self.assertIn("٨٦٪", attached["passage_text"])
        self.assertNotIn("قطعة الحج", attached["passage_text"])
        self.assertNotIn("المواليد والوفيات", attached["passage_text"])
        self.assertIn("النسبة الباقية للسدود الطبيعية", attached["passage_text"])

        resolved = resolve_exact_source_answer(query, [row])
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "أ")
        self.assertEqual(resolved["option_text"], "٠,٥ ٪")
        self.assertIn("الإجابة الصحيحة: أ) ٠,٥ ٪", format_exact_source_answer(resolved))

    def test_single_missing_paragraph_fails_closed_when_adjacent_aggregate_match_is_tied(self):
        from source_rag import _attach_missing_verbal_section_passages

        query = "وفقا لما ورد في الفقرة (٣) ما نسبة الموارد المائية ؟"
        row = question(
            "ihab_verbal",
            id=3740,
            source_page_id=361,
            scan_page=39,
            section_id=274,
            section_name="الحج والمواليد",
            section_number=11,
            question_text=query,
            options=["٠,٥ ٪", "١ ٪", "٢ ٪", "٢,٥ ٪"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_text="المواليد والوفيات: نص مختلف عن الموارد.",
            needs_image=False,
        )
        tied_aggregate = {
            "id": 24,
            "passage_id": 24,
            "source_code": "ihab_verbal",
            "source_page_id": 360,
            "scan_page": 38,
            "section_name": "الحج والمواليد",
            "section_number": 11,
            "passage_text": (
                "قطعة مياه\n"
                "موارد مائية ونسبة الموارد المائية، البحار والمياه الجوفية.\n\n"
                "قطعة سدود\n"
                "موارد مائية ونسبة الموارد المائية، البحار والمياه الجوفية."
            ),
            "passage_match_score": 1.0,
        }

        with patch("source_rag.search_verbal_passage_sections", return_value=[]), patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[tied_aggregate],
        ):
            _attach_missing_verbal_section_passages(
                object(), query, [row], 8
            )

        self.assertNotIn("related_passage_segments", row)

    def test_exact_saved_q5732_options_select_bluetooth_adjacent_botox_passage(self):
        from source_rag import (
            _attach_unlinked_reading_passage_overrides,
            build_source_context,
            can_apply_exact_verbal_source_answer,
            resolve_exact_source_answer,
        )

        saved_option = (
            "بوتوكس التجميل يقلل من التجاعيد "
            "(البوتكس التجميلي يستخدم في علاج التجاعيد "
            "(البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)"
        )
        query = (
            "يفهم من النص أن :\n"
            "أ) البوتوكس التجميلي أقدم من البوتوكس العلاجي\n"
            "ب) البوتوكس العلاجي أقدم من البوتوكس التجميلي\n"
            "ج) البوتوكس العادي لا يستخدم إلا في علاج العين\n"
            f"د) {saved_option}"
        )
        row = {
            "id": 5732,
            "source_code": "ihab_verbal",
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "source_page_id": 824,
            "scan_page": 502,
            "section_id": 432,
            "section_name": "القمر الصناعي والبوتوكس",
            "section_number": 169,
            "question_text": "١١. أي الآتي صحيح وفقا للنص ؟ / /يفهم من النص أن :",
            "options": [
                "البوتوكس التجميلي أقدم من البوتوكس العلاجي",
                "البوتوكس العلاجي أقدم من البوتوكس التجميلي",
                "البوتوكس العادي لا يستخدم إلا في علاج العين",
                saved_option,
            ],
            "stored_answer": saved_option,
            "passage_id": None,
            "passage_text": (
                "القمر الصناعي ::\n"
                "المحطة الفضائية عبارة عن قمر اصطناعي ضخم يدور حول الأرض مدة طويلة."
            ),
            "passage_title": None,
            "exact_stem_match": True,
            "exact_option_set_match": True,
            "incomplete": False,
            "needs_image": False,
            "explanation": None,
        }
        nearby = [{
            "id": 297,
            "passage_id": 297,
            "source_code": "ihab_verbal",
            "source_page_id": 823,
            "scan_page": 501,
            "section_id": 432,
            "section_name": "القمر الصناعي والبوتوكس",
            "section_number": 169,
            "passage_title": "قطعة البوتكس ( نص مشابه )",
            "passage_text": (
                "البوتوكس هي مادة مستخلصة من بكتيريا مطثية وشيقية، وتستخدم في "
                "الاستخدامات الطبية وتنقسم الى قسمين، البوتوكس العلاجي، والبوتوكس "
                "التجميلي. وكانت بداية استخدام البوتوكس في عام ١٩٧٣ حيث تم استخدامه "
                "في معالجة تقلص العضلات وانقباض الأجفان، ومن أبرز المعضلات التي حلها "
                "البوتوكس العلاجي علاج كسل العين: وهو مرض لا يمكن للشخص المصاب به "
                "التحكم في الجفن.\n"
                "البوتوكس التجميلي يساعد في شد تجاعيد الوجه ورفعها وقلة ظهور التجاعيد "
                "فيها ويساعد البوتوكس في علاج التجاعيد والتشنجات الحادثة في البشرة. "
                "ويتم حقن إبر البوتوكس في جلسات من ١٠ إلى ١٥ دقيقة وتصبح نتيجة حقن "
                "البوتوكس واضحة بعد حوالي من ٣ إلى ١٠ أيام من إجراء الحقن."
            ),
        }, {
            "id": 298,
            "passage_id": 298,
            "source_code": "ihab_verbal",
            "source_page_id": 824,
            "scan_page": 502,
            "section_id": 432,
            "section_name": "القمر الصناعي والبوتوكس",
            "section_number": 169,
            "passage_title": None,
            "passage_text": row["passage_text"],
        }]

        with patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=nearby,
        ):
            _attach_unlinked_reading_passage_overrides(object(), query, [row])

        override = row.get("source_passage_context_override")
        self.assertIsNotNone(override)
        self.assertEqual(override["passage_id"], 297)
        self.assertEqual(override["scan_page"], 501)
        self.assertIn("البوتوكس التجميلي", override["passage_text"])

        resolved = resolve_exact_source_answer(query, [row])
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "د")
        self.assertEqual(resolved["option_text"], saved_option)
        self.assertTrue(
            can_apply_exact_verbal_source_answer(query, resolved, [row])
        )

        context = build_source_context([row])
        self.assertIn("قطعة البوتكس", context)
        self.assertIn("البوتوكس التجميلي", context)
        self.assertNotIn("القمر الصناعي", context)
        self.assertIn("صفحة المسح رقم 501", context)

    def test_adjacent_reading_passage_override_rejects_tied_candidates(self):
        from source_rag import _attach_unlinked_reading_passage_overrides

        query = (
            "يفهم من النص أن :\\n"
            "أ) البوتوكس التجميلي أقدم من البوتوكس العلاجي\\n"
            "ب) البوتوكس العلاجي أقدم من البوتوكس التجميلي\\n"
            "ج) البوتوكس العادي لا يستخدم إلا في علاج العين\\n"
            "د) بوتوكس التجميل يقلل من التجاعيد"
        )
        row = {
            "id": 5732,
            "source_code": "ihab_verbal",
            "source_page_id": 824,
            "scan_page": 502,
            "section_id": 432,
            "section_name": "قسم اللفظي",
            "section_number": 169,
            "subcategory": "reading_comprehension",
            "question_text": "يفهم من النص أن :",
            "options": ["البوتوكس", "التجميلي", "العلاجي", "التجاعيد"],
            "passage_id": None,
            "passage_text": "القمر الصناعي والمحطة الفضائية ورواد الفضاء.",
            "exact_option_set_match": True,
            "incomplete": False,
        }
        first = {
            "id": 297,
            "passage_id": 297,
            "source_code": "ihab_verbal",
            "source_page_id": 823,
            "scan_page": 501,
            "section_id": 432,
            "section_name": "قسم اللفظي",
            "section_number": 169,
            "passage_title": "قطعة البوتكس",
            "passage_text": (
                "البوتوكس التجميلي والعلاجي يعالجان التجاعيد حول العين. "
                "البوتوكس يساعد على شد تجاعيد الوجه."
            ),
        }
        second = {
            **first,
            "id": 296,
            "passage_id": 296,
            "source_page_id": 822,
            "scan_page": 500,
            "passage_title": "قطعة أخرى عن البوتكس",
            "passage_text": (
                "البوتوكس التجميلي والعلاجي يعالجان التجاعيد حول العين. "
                "البوتوكس يساعد على شد تجاعيد الوجه."
            ),
        }
        with patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[first, second],
        ):
            _attach_unlinked_reading_passage_overrides(object(), query, [row])
        self.assertNotIn("source_passage_context_override", row)

    def test_adjacent_reading_passage_override_requires_exact_option_set(self):
        from source_rag import _attach_unlinked_reading_passage_overrides

        row = {
            "id": 5732,
            "source_code": "ihab_verbal",
            "scan_page": 502,
            "section_id": 432,
            "subcategory": "reading_comprehension",
            "passage_id": None,
            "passage_text": "القمر الصناعي والمحطة الفضائية.",
            "exact_option_set_match": False,
        }
        with patch("source_rag._nearby_verbal_passage_candidates") as nearby:
            _attach_unlinked_reading_passage_overrides(
                object(),
                "يفهم من النص أن ؟\\nأ) البوتوكس\\nب) التجميلي\\nج) العلاج\\nد) العين",
                [row],
            )
        nearby.assert_not_called()
        self.assertNotIn("source_passage_context_override", row)

    def test_unlabelled_analogy_with_relation_suffix_is_inferred(self):
        from source_rag import _infer_verbal_subcategory

        self.assertEqual(
            _infer_verbal_subcategory(
                "نحلة : حشرة العلاقة : من أنواع",
                [
                    {"text": "ببغاء : جوارح", "label": "أ"},
                    {"text": "قط : قوارض", "label": "ب"},
                    {"text": "مواصلات : حافلة", "label": "ج"},
                    {"text": "نحاس : معدن", "label": "د"},
                ],
            ),
            "analogy",
        )
        self.assertEqual(
            _infer_verbal_subcategory(
                "سنام : جمل (سنام: بعير) العلاقة : جزء من و هي أعلاه",
                ["شعر : رأس", "ساق : ركبة", "لحية : وجه", "صلاة : عبادة"],
            ),
            "analogy",
        )

    def test_unlabelled_pronoun_reference_question_is_inferred_as_reading(self):
        from source_rag import _infer_verbal_subcategory
        from question_routing import classify_question_kind

        stem = "الضمير في كلمة (قبلها) تعود على :"
        options = ["السفينة", "المعركة", "البيزنطيين"]
        self.assertEqual(
            _infer_verbal_subcategory(stem, options),
            "reading_comprehension",
        )
        self.assertEqual(
            classify_question_kind(
                stem + "\nأ) السفينة\nب) المعركة\nج) البيزنطيين"
            )["subcategory"],
            "reading_comprehension",
        )

    def test_reading_question_with_exception_wording_is_not_misclassified_as_odd_one_out(self):
        from source_rag import _infer_verbal_subcategory

        self.assertEqual(
            _infer_verbal_subcategory(
                "أي الآتي لا ينطبق على النص ما عدا:",
                ["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
            ),
            "reading_comprehension",
        )

    def test_unlabelled_contextual_error_with_explicit_correction_is_inferred(self):
        from source_rag import _infer_verbal_subcategory

        self.assertEqual(
            _infer_verbal_subcategory(
                "لا يزال المرء عالماً ما طلب العلم ، فإذا ظن أنه قد علم فقد تفوق. التصحيح : جهل",
                ["يزال", "عالماً", "ظن", "تفوق"],
            ),
            "contextual_error",
        )

    def test_equivalent_raw_type_spellings_map_to_one_source_subcategory(self):
        from source_rag import _attach_verbal_question_classification

        stem = "يفهم من النص ما معنى كلمة هجير؟"
        options = ["شدة البرودة", "شدة الحرارة", "الانتقال من مكان إلى مكان", "شدة الاعتراف"]
        row = question(
            "ihab_verbal",
            id=93001,
            source_page_id=9301,
            question_text=stem,
            options=options,
            category=None,
            subcategory=None,
            needs_image=False,
        )
        raw_question_base = {
            "question_text": stem,
            "options": options,
        }
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 9301,
                    "raw_extraction": {
                        "questions": [
                            dict(raw_question_base, verbal_type="استيعاب المقروء"),
                            dict(raw_question_base, verbal_type="استيعاب مقروء"),
                        ],
                    },
                }],
            },
        )

        classified = _attach_verbal_question_classification(client, [row])[0]

        self.assertEqual(classified["category"], "verbal")
        self.assertEqual(classified["subcategory"], "reading_comprehension")

    def test_conflicting_raw_type_labels_remain_unclassified(self):
        from source_rag import _attach_verbal_question_classification

        stem = "سؤال يحتمل نوعين مختلفين"
        options = ["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"]
        row = question(
            "ihab_verbal",
            id=93002,
            source_page_id=9302,
            question_text=stem,
            options=options,
            category=None,
            subcategory=None,
            needs_image=False,
        )
        raw_question_base = {"question_text": stem, "options": options}
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 9302,
                    "raw_extraction": {
                        "questions": [
                            dict(raw_question_base, verbal_type="استيعاب المقروء"),
                            dict(raw_question_base, verbal_type="إكمال الجمل"),
                        ],
                    },
                }],
            },
        )

        classified = _attach_verbal_question_classification(client, [row])[0]

        self.assertEqual(classified["category"], "verbal")
        self.assertIsNone(classified.get("subcategory"))

    def test_question_review_note_marked_needs_review_blocks_direct_answer(self):
        stem = "العدل : الميزان العلاقة: يمثله"
        row = question(
            "ihab_verbal",
            id=9202,
            source_page_id=921,
            question_text=stem,
            options=["المطرقة : القاضي", "السلام : الحمامة", "القوة : الشجاعة", "الليل : السواد"],
            stored_answer="ب",
            explanation=None,
            category="verbal",
            subcategory="analogy",
            needs_image=False,
            incomplete=False,
            source_review_warning="العلامة البصرية غير حاسمة بين خيارين.",
            source_review_needs_review=True,
        )
        query = (
            stem + "\n"
            "أ) المطرقة : القاضي\n"
            "ب) السلام : الحمامة\n"
            "ج) القوة : الشجاعة\n"
            "د) الليل : السواد"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "review_required")
        formatted = format_exact_source_answer(result)
        self.assertIn("يحتاج مراجعة", formatted)
        self.assertNotIn("الإجابة الصحيحة: ب)", formatted)

    def test_question_side_note_is_not_attached_when_raw_choices_do_not_match(self):
        stem = "سؤال له خيارات مختلفة"
        row = question(
            "ihab_verbal",
            id=9203,
            source_page_id=922,
            question_text=stem,
            options=["أول", "ثان", "ثالث", "رابع"],
            category="verbal",
            subcategory="analogy",
            needs_image=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 922,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": ["أول", "ثان", "ثالث", "خيار مختلف"],
                            "review_note": "ملاحظة تخص نسخة أخرى من السؤال.",
                            "needs_review": False,
                        }]
                    },
                    "content_blocks": {"page_notes": []},
                }]
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertNotIn("source_review_note", attached)
        self.assertNotIn("source_review_warning", attached)

    def test_page_note_for_another_question_is_not_attached_even_if_words_overlap(self):
        row = question(
            "ihab_verbal",
            id=9204,
            source_page_id=923,
            question_text="السؤال عن التروي والرفق.",
            options=["التدريب", "السرعة", "العنف", "الإهمال"],
            category="verbal",
            subcategory="reading_comprehension",
            question_order=3,
            needs_image=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 923,
                    "raw_extraction": {"questions": []},
                    "content_blocks": {
                        "page_notes": ["ملاحظة بجانب السؤال الثاني عن التروي والرفق."]
                    },
                }]
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertNotIn("source_page_notes", attached)

    def test_exact_reading_comprehension_key_is_supported_while_passage_reaches_gemini(self):
        from source_rag import build_source_context

        stem = "ما الفكرة التي يؤكدها النص؟"
        row = question(
            "ihab_verbal",
            id=9205,
            question_text=stem,
            options=["الرفق", "العنف", "التسرع", "الإهمال"],
            stored_answer="أ",
            explanation=None,
            category="verbal",
            subcategory="reading_comprehension",
            passage_text="يمكن تنمية الرفق بالتدريب، وله أثر جميل في العلاقات.",
            passage_highlights=["يمكن تنمية الرفق بالتدريب."],
            needs_image=False,
            incomplete=False,
        )
        query = (
            stem + "\n"
            "أ) الرفق\n"
            "ب) العنف\n"
            "ج) التسرع\n"
            "د) الإهمال"
        )

        resolved = resolve_exact_source_answer(query, [row])
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "أ")
        self.assertEqual(resolved["option_text"], "الرفق")
        self.assertIn("يمكن تنمية الرفق بالتدريب", build_source_context([row]))


    def test_raw_question_needs_review_blocks_direct_answer_without_note_text(self):
        stem = "العدل : الميزان العلاقة: يمثله"
        row = question(
            "ihab_verbal",
            id=9206,
            source_page_id=926,
            question_text=stem,
            options=[
                "المطرقة : القاضي",
                "السلام : الحمامة",
                "القوة : الشجاعة",
                "الليل : السواد",
            ],
            stored_answer="ب",
            category="verbal",
            subcategory="analogy",
            needs_image=False,
            incomplete=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 926,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": [
                                "المطرقة : القاضي",
                                "السلام : الحمامة",
                                "القوة : الشجاعة",
                                "الليل : السواد",
                            ],
                            "stored_answer": "ب",
                            "review_note": None,
                            "needs_review": True,
                        }]
                    },
                    "content_blocks": {"page_notes": []},
                }]
            },
        )
        attached = _attach_verbal_source_metadata(client, [row])[0]
        query = (
            stem + "\n"
            "أ) المطرقة : القاضي\n"
            "ب) السلام : الحمامة\n"
            "ج) القوة : الشجاعة\n"
            "د) الليل : السواد"
        )

        self.assertTrue(attached["source_review_needs_review"])
        result = resolve_exact_source_answer(query, [attached])
        self.assertEqual(result["status"], "review_required")
        self.assertIn(
            "معلّم في الاستخراج بأنه يحتاج مراجعة",
            format_exact_source_answer(result),
        )

    def test_review_required_page_note_blocks_the_numbered_question(self):
        stem = "سؤال واضح لكن توجد عبارة غير واضحة بجانبه"
        row = question(
            "ihab_verbal",
            id=9207,
            source_page_id=927,
            question_text=stem,
            options=["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
            category="verbal",
            subcategory="contextual_error",
            question_order=9,
            needs_image=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "source_pages": [{
                    "id": 927,
                    "raw_extraction": {"questions": []},
                    "content_blocks": {
                        "page_notes": [
                            "السؤال 9 يحتاج مراجعة بسبب العبارة غير الواضحة التي تظهر بعد نص السؤال."
                        ]
                    },
                }]
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertTrue(attached["source_review_needs_review"])
        self.assertIn("يحتاج مراجعة", attached["source_review_warning"])
        self.assertNotIn("source_page_notes", attached)

    def test_review_required_exact_duplicate_blocks_other_clean_direct_candidates(self):
        stem = "سرب : طير"
        options = [
            "قبيلة : رجل",
            "جماعة : قوم",
            "إصبع : يد",
            "شبل : أسد",
        ]
        clean = {
            "id": 9208,
            "source_code": "ihab_verbal",
            "question_text": stem,
            "options": options,
            "stored_answer": "قبيلة : رجل",
            "explanation": "العلاقة: مجموعة من",
            "incomplete": False,
            "needs_image": False,
        }
        flagged = dict(
            clean,
            id=9209,
            source_review_needs_review=True,
            source_review_warning="يوجد تعارض غير محسوم في المصدر.",
        )
        query = (
            stem + "\n"
            "أ) قبيلة : رجل\n"
            "ب) جماعة : قوم\n"
            "ج) إصبع : يد\n"
            "د) شبل : أسد"
        )

        result = resolve_exact_source_answer(query, [clean, flagged])

        self.assertEqual(result["status"], "review_required")


    def test_multi_passage_page_uses_only_the_question_linked_passage(self):
        stem = "يفهم من النص الثاني:"
        row = question(
            "ihab_verbal",
            id=9301,
            source_page_id=930,
            question_text=stem,
            options=[
                {"label": "أ", "text": "خيار أول"},
                {"label": "ب", "text": "خيار ثان"},
                {"label": "ج", "text": "خيار ثالث"},
                {"label": "د", "text": "خيار رابع"},
            ],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=902,
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [
                    {
                        "id": 901,
                        "title": "القطعة الأولى",
                        "passage_text": "النص الخاص بالقطعة الأولى.",
                        "source_page_id": 930,
                        "display_order": 1,
                    },
                    {
                        "id": 902,
                        "title": "القطعة الثانية",
                        "passage_text": "النص الخاص بالقطعة الثانية.",
                        "source_page_id": 930,
                        "display_order": 2,
                    },
                ],
                "source_pages": [{
                    "id": 930,
                    "raw_extraction": {
                        "passages": [
                            {
                                "id": "P1",
                                "source_order": 1,
                                "text": "نص القطعة الأولى.",
                                "highlighted_sentences": ["قرينة من القطعة الأولى."],
                            },
                            {
                                "id": "P2",
                                "source_order": 2,
                                "text": "نص القطعة الثانية.",
                                "highlighted_sentences": ["قرينة من القطعة الثانية."],
                            },
                        ],
                        "questions": [{
                            "question_text": stem,
                            "options": ["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
                            "passage_id": None,
                        }],
                    },
                    "content_blocks": {"page_notes": []},
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertEqual(attached["passage_text"], "النص الخاص بالقطعة الثانية.")
        self.assertEqual(
            attached["passage_highlights"],
            ["قرينة من القطعة الثانية."],
        )
        self.assertNotIn("قرينة من القطعة الأولى.", build_source_context([attached]))
        self.assertIn("قرينة من القطعة الثانية.", build_source_context([attached]))

    def test_ambiguous_multi_passage_page_does_not_attach_all_passages(self):
        stem = "يفهم من النص:"
        row = question(
            "ihab_verbal",
            id=9302,
            source_page_id=931,
            question_text=stem,
            options=["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=None,
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [
                    {
                        "id": 903,
                        "title": "الأولى",
                        "passage_text": "نص أول غير مرتبط.",
                        "source_page_id": 931,
                        "display_order": 1,
                    },
                    {
                        "id": 904,
                        "title": "الثانية",
                        "passage_text": "نص ثان غير مرتبط.",
                        "source_page_id": 931,
                        "display_order": 2,
                    },
                ],
                "source_pages": [{
                    "id": 931,
                    "raw_extraction": {
                        "passages": [
                            {"id": "P1", "source_order": 1, "text": "نص أول غير مرتبط."},
                            {"id": "P2", "source_order": 2, "text": "نص ثان غير مرتبط."},
                        ],
                        "questions": [{
                            "question_text": stem,
                            "options": ["خيار أول", "خيار ثان", "خيار ثالث", "خيار رابع"],
                        }],
                    },
                    "content_blocks": {"page_notes": []},
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertIsNone(attached["passage_text"])
        self.assertNotIn("passage_highlights", attached)

    def test_review_required_note_on_linked_passage_blocks_direct_answer(self):
        stem = "ماذا يفهم من القطعة؟"
        row = question(
            "ihab_verbal",
            id=9303,
            source_page_id=932,
            question_text=stem,
            options=["أول", "ثان", "ثالث", "رابع"],
            category="verbal",
            subcategory="reading_comprehension",
            passage_id=905,
            needs_image=False,
            passage_text=None,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 905,
                    "title": "قطعة غير مكتملة",
                    "passage_text": "نص يحتوي على جزء مفقود.",
                    "source_page_id": 932,
                    "display_order": 1,
                }],
                "source_pages": [{
                    "id": 932,
                    "raw_extraction": {
                        "passages": [{
                            "id": "P1",
                            "source_order": 1,
                            "text": "نص يحتوي على جزء مفقود.",
                            "review_note": "القطعة تحتوي على أجزاء مفقودة كما هو موضح بين القوسين.",
                            "needs_review": True,
                            "highlighted_sentences": [],
                        }],
                        "questions": [{
                            "question_text": stem,
                            "options": ["أول", "ثان", "ثالث", "رابع"],
                            "passage_id": None,
                        }],
                    },
                    "content_blocks": {"page_notes": []},
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertTrue(attached["source_review_needs_review"])
        self.assertIn("أجزاء مفقودة", attached["source_review_warning"])
class ExactVerbalSectionResolutionTests(unittest.TestCase):
    def setUp(self):
        self.stem = (
            "في المدرسة نتعلم ثم نواجه الامتحانات، أما في الحياة فإننا "
            "نواجه الامتحانات وبعدها نتعلم الدروس.\n"
            "علاقة (أما في الحياة) بما قبلها:"
        )
        self.query = (
            self.stem + "\n"
            "أ) نتيجة\nب) سبب\nج) تقسيم\nد) جزئية"
        )
        self.row = question(
            "ihab_verbal",
            id=5433,
            question_text=(
                "في المدرسة نتعلم ثم نواجه الامتحانات ، أما في الحياة فإننا "
                "نواجه الامتحانات وبعدها نتعلم الدروس .\n"
                "علاقة (أما في الحياة) بما قبلها :"
            ),
            options=["نتيجة", "سبب", "تقسيم", "جزئية"],
            stored_answer="تقسيم",
            category="verbal",
            subcategory="reading_comprehension",
            incomplete=False,
            needs_image=False,
            section_name="دروس الحياة وانحراف الأفراد",
            section_number=143,
            scan_page=425,
            source_page_id=747,
            source_review_needs_review=False,
        )

    def test_exact_stem_and_full_option_set_exposes_section(self):
        result = resolve_exact_verbal_section(self.query, [self.row])
        self.assertEqual(result["section_name"], "دروس الحياة وانحراف الأفراد")
        self.assertEqual(result["section_number"], 143)
        self.assertEqual(result["record_ids"], [5433])

    def test_similar_question_does_not_expose_an_unrelated_section(self):
        similar = dict(self.row, question_text="الحياء سبب في كسب الأحباب")
        self.assertIsNone(resolve_exact_verbal_section(self.query, [similar]))

    def test_option_set_must_match_completely(self):
        changed = dict(self.row, options=["نتيجة", "سبب", "تقسيم", "علاقة"])
        self.assertIsNone(resolve_exact_verbal_section(self.query, [changed]))

    def test_incomplete_or_review_flagged_record_cannot_supply_section(self):
        incomplete = dict(self.row, incomplete=True)
        flagged = dict(self.row, source_review_needs_review=True)
        self.assertIsNone(resolve_exact_verbal_section(self.query, [incomplete]))
        self.assertIsNone(resolve_exact_verbal_section(self.query, [flagged]))

    def test_conflicting_exact_records_do_not_choose_a_section(self):
        conflicting = dict(
            self.row,
            id=5439,
            section_name="قسم مختلف",
            section_number=144,
        )
        self.assertIsNone(
            resolve_exact_verbal_section(self.query, [self.row, conflicting])
        )




class VerbalRemainderInferenceTests(unittest.TestCase):
    def test_infers_remainder_synonym_and_group_stems_as_odd_one_out(self):
        from source_rag import _infer_verbal_subcategory

        examples = [
            ("الباقي ترادف", ["حماقة", "فظاظة", "قسوة", "غلظة"]),
            ("الباقي دول عربية", ["تركيا", "فلسطين", "العراق", "الأردن"]),
            ("الباقي أعمال أدبية قصة", ["مقال", "صحيفة", "رواية"]),
        ]
        for stem, options in examples:
            with self.subTest(stem=stem):
                self.assertEqual(
                    _infer_verbal_subcategory(stem, options),
                    "odd_one_out",
                )

    def test_source_remainder_inference_keeps_reading_comprehension_priority(self):
        from source_rag import _infer_verbal_subcategory

        self.assertEqual(
            _infer_verbal_subcategory(
                "ما معنى نسبة ٣٠٪ الباقية في النص؟",
                ["نسبة ذائبة", "نسبة سلبية", "نسبة مهمة"],
            ),
            "reading_comprehension",
        )

    def test_bare_remaining_percentage_is_not_odd_one_out(self):
        from source_rag import _infer_verbal_subcategory

        self.assertIsNone(
            _infer_verbal_subcategory(
                "نسبة ٣٠٪ الباقية",
                ["ذائبة", "إيجابية", "سلبية"],
            )
        )


class IhabUnlinkedAdjacentPassageTests(unittest.TestCase):
    def test_single_page_passage_is_not_mistaken_for_an_explicit_link(self):
        # Actual source layout for question 5732: unrelated satellite text on
        # page 502, with the relevant Botox passage on page 501 in section 169.
        section_name = "القمـر الصناعـي والبوتوكـس"
        botox_text = (
            "البوتوكس هي مادة مستخلصة من بكتيريا مطثية وشيقية، وتستخدم في "
            "الاستخدامات الطبية وتنقسم الى قسمين، البوتوكس العلاجي والبوتوكس "
            "التجميلي. وكانت بداية استخدام البوتوكس في عام ١٩٧٣. "
            "البوتوكس التجميلي يساعد في شد تجاعيد الوجه ورفعها وقلة ظهور "
            "التجاعيد فيها ويساعد البوتوكس في علاج التجاعيد والتشنجات الحادثة في البشرة."
        )
        satellite_text = (
            "القمر الصناعي :: المحطة الفضائية عبارة عن قمر اصطناعي ضخم "
            "يدور حول الأرض مدة طويلة. ويمكن للعلماء أن يعملوا فيه على مدى شهور متتالية."
        )
        query = (
            "يفهم من النص أن :\\n"
            "أ) البوتوكس التجميلي أقدم من البوتوكس العلاجي\\n"
            "ب) البوتوكس العلاجي أقدم من البوتوكس التجميلي\\n"
            "ج) البوتوكس العادي لا يستخدم إلا في علاج العين\\n"
            "د) بوتوكس التجميل يقلل من التجاعيد (البوتكس التجميلي يستخدم في علاج التجاعيد "
            "(البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)"
        )
        row = {
            "id": 5732,
            "source_code": "ihab_verbal",
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "question_text": "١١. أي الآتي صحيح وفقا للنص ؟ / /يفهم من النص أن :",
            "options": [
                "البوتوكس التجميلي أقدم من البوتوكس العلاجي",
                "البوتوكس العلاجي أقدم من البوتوكس التجميلي",
                "البوتوكس العادي لا يستخدم إلا في علاج العين",
                "بوتوكس التجميل يقلل من التجاعيد (البوتكس التجميلي يستخدم في علاج التجاعيد "
                "(البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)",
            ],
            "stored_answer": "بوتوكس التجميل يقلل من التجاعيد (البوتكس التجميلي يستخدم في علاج التجاعيد "
            "(البوتوكس التجميلي يخفف من ظهور التجاعيد حول العين)",
            "source_file": "ihab_verbal.pdf",
            "source_page_id": 824,
            "scan_page": 502,
            "passage_id": None,
            "section_id": 432,
            "section_name": section_name,
            "section_number": 169,
            "passage_text": None,
            "passage_highlights": [],
            "exact_stem_match": True,
            "exact_option_set_match": True,
            "incomplete": False,
            "needs_image": False,
        }
        pages = [
            {
                "id": 822, "source_code": "ihab_verbal", "scan_page": 500,
                "page_type": "section_header",
                "raw_extraction": {"section": {"name": section_name, "number": 169}},
                "content_blocks": {},
            },
            {
                "id": 823, "source_code": "ihab_verbal", "scan_page": 501,
                "page_type": "questions",
                "raw_extraction": {"passages": [{
                    "id": "P1", "title": "قطعة البوتكس ( نص مشابه )",
                    "text": botox_text, "source_order": 1,
                    "highlighted_sentences": [],
                }]},
                "content_blocks": {"passages": [{
                    "id": "P1", "title": "قطعة البوتكس ( نص مشابه )",
                    "text": botox_text, "highlighted_sentences": [],
                }]},
            },
            {
                "id": 824, "source_code": "ihab_verbal", "scan_page": 502,
                "page_type": "questions", "raw_extraction": {},
                "content_blocks": {"passages": [{
                    "text": satellite_text, "highlighted_sentences": [],
                }]},
            },
            {
                "id": 825, "source_code": "ihab_verbal", "scan_page": 503,
                "page_type": "section_header",
                "raw_extraction": {
                    "section": {"name": "غاز الهيليوم وصناعة الورق", "number": 170}
                },
                "content_blocks": {},
            },
        ]
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [],
                "source_pages": pages,
                "sections": [{"id": 432, "name": section_name, "number": 169}],
                "passages": [
                    {"id": 297, "title": "قطعة البوتكس ( نص مشابه )",
                     "passage_text": botox_text, "source_page_id": 823,
                     "display_order": 1},
                    {"id": 298, "title": None, "passage_text": satellite_text,
                     "source_page_id": 824, "display_order": 1},
                ],
            },
        )

        _attach_verbal_page_passages(client, [row])
        self.assertIn("القمر الصناعي", row["passage_text"])
        self.assertEqual(row.get("passage_id"), 298)
        self.assertTrue(row.get("passage_link_inferred"))
        self.assertEqual(row.get("match_origin"), "same_source_page_passage")

        _attach_unlinked_reading_passage_overrides(client, query, [row])
        override = row.get("source_passage_context_override")
        self.assertIsNotNone(override)
        self.assertEqual(override["scan_page"], 501)
        self.assertEqual(override["passage_id"], 297)
        context = build_source_context([row])
        self.assertIn("قطعة البوتكس", context)
        self.assertIn("البوتوكس التجميلي", context)
        self.assertNotIn("القمر الصناعي :: المحطة الفضائية", context)


class IhabNumberedParagraphScopeTests(unittest.TestCase):
    def test_paragraph_markers_support_arabic_line_numbers_and_parentheses(self):
        from source_rag import (
            _extract_numbered_paragraph_excerpt,
            _numbered_paragraph_markers,
        )

        text = (
            "١. فقرة أولى لا ينبغي إرسالها.\n"
            "٢. فقرة ثانية مطلوبة تتحدث عن محاكي الطيران وتدريب الطيارين.\n"
            "٣. فقرة ثالثة لا ينبغي إرسالها.\n"
            "(٤) فقرة رابعة.\n"
            "هـ. فقرة خامسة عن الزلازل."
        )
        self.assertEqual(
            [number for number, _, _ in _numbered_paragraph_markers(text)],
            [1, 2, 3, 4, 5],
        )
        excerpt = _extract_numbered_paragraph_excerpt(text, 2)
        self.assertIsNotNone(excerpt)
        self.assertIn("فقرة ثانية مطلوبة", excerpt)
        self.assertNotIn("فقرة أولى", excerpt)
        self.assertNotIn("فقرة ثالثة", excerpt)
        fifth_excerpt = _extract_numbered_paragraph_excerpt(text, 5)
        self.assertIsNotNone(fifth_excerpt)
        self.assertIn("فقرة خامسة عن الزلازل", fifth_excerpt)
        self.assertNotIn("فقرة رابعة", fifth_excerpt)

    def test_ihab_question_4224_saved_number_prefix_matches_incoming_stem(self):
        from source_rag import (
            _source_question_stems_match,
            search_exact_source_questions,
        )

        saved_stem = "١٣. يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:"
        incoming = (
            "يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:\n"
            "أ) الاستغناء عن الطيران\n"
            "ب) الاستغناء عن الطيارين\n"
            "ج) تكريس الطيران\n"
            "د) تدريب الطيارين"
        )
        self.assertTrue(_source_question_stems_match(saved_stem, "يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:"))

        source_row = {
            "id": 4224,
            "question_text": saved_stem,
            "options": [
                "الاستغناء عن الطيران",
                "الاستغناء عن الطيارين",
                "تكريس الطيران",
                "تدريب الطيارين",
            ],
            "stored_answer": "تدريب الطيارين",
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "explanation": None,
            "verified": False,
            "needs_image": False,
            "source_file": "ihab_verbal.pdf",
            "source_page_id": 470,
            "passage_id": None,
            "section_id": 311,
            "question_order": 2,
            "item_kind": "practice_question",
            "incomplete": False,
            "incomplete_reason": None,
            "answer_selection_method": None,
        }
        source_page = {
            "id": 470,
            "source_code": "ihab_verbal",
            "scan_page": 148,
            "printed_page_label": "148",
            "image_storage_path": None,
            "audit_status": "pending",
            "raw_extraction": {},
            "content_blocks": {},
        }
        section = {
            "id": 311,
            "name": "الأكسجين والواقع الافتراضي",
            "number": 48,
        }
        client = FakeTableSupabase(
            rpc_rows=[],
            tables={
                "questions": [source_row],
                "source_pages": [source_page],
                "sections": [section],
                "passages": [],
            },
        )

        rows = search_exact_source_questions(client, incoming)
        self.assertEqual([row["id"] for row in rows], [4224])
        self.assertTrue(rows[0]["exact_stem_match"])
        self.assertTrue(rows[0]["exact_option_set_match"])

        # Even with the correct passage text/highlight attached and no separate
        # explanation field, the exact saved key remains a supported answer.
        rows[0]["passage_text"] = (
            "١. تعريف الواقع الافتراضي.\n"
            "٢. محاكي الطيران نظام أرضي يستخدمه الطيارون الجدد ويحاكي ظروف الطيران."
        )
        rows[0]["passage_highlights"] = [
            "٢. محاكي الطيران نظام أرضي يستخدمه الطيارون الجدد ويحاكي ظروف الطيران."
        ]
        resolved = resolve_exact_source_answer(incoming, rows)
        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["record_ids"], [4224])
        self.assertEqual(resolved["label"], "د")
        self.assertEqual(resolved["option_text"], "تدريب الطيارين")

    def test_ihab_question_4224_sends_only_requested_paragraph_two(self):
        from source_rag import (
            _attach_missing_verbal_section_passages,
            build_source_context,
        )

        paragraph_one = "١. مقدمة_لا_ترسل: تعريف الواقع الافتراضي ومفهومه العام."
        paragraph_two = (
            "٢. فقرة_اثنان_المطلوبة: محاكي الطيران نظام أرضي شبيه بغرفة قيادة "
            "الطائرة يستخدمه الطيارون الجدد ويحاكي ما يحدث أثناء الطيران."
        )
        paragraph_three = "٣. فقرة_ثلاثة_لا_ترسل: تفاصيل إضافية عن النوافذ الافتراضية."
        full_passage = "\n".join([paragraph_one, paragraph_two, paragraph_three])
        query = (
            "١٣. يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:\n"
            "أ) الاستغناء عن الطيران\n"
            "ب) الاستغناء عن الطيارين\n"
            "ج) تكريس الطيران\n"
            "د) تدريب الطيارين"
        )
        row = {
            "id": 4224,
            "source_code": "ihab_verbal",
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "question_text": "١٣. يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:",
            "options": [
                "الاستغناء عن الطيران",
                "الاستغناء عن الطيارين",
                "تكريس الطيران",
                "تدريب الطيارين",
            ],
            "stored_answer": "تدريب الطيارين",
            "source_page_id": 470,
            "scan_page": 148,
            "passage_id": None,
            "passage_title": "العالم الافتراضي",
            "passage_text": full_passage,
            "section_id": 311,
            "section_name": "الأكسجين والواقع الافتراضي",
            "section_number": 48,
            "passage_highlights": [paragraph_two, paragraph_one],
            "incomplete": False,
            "needs_image": False,
        }
        with patch("source_rag.search_verbal_passage_sections", return_value=[]):
            _attach_missing_verbal_section_passages(
                object(), query, [row], 5
            )

        self.assertIsNone(row["passage_text"])
        self.assertEqual(len(row["related_passage_segments"]), 1)
        self.assertEqual(row["related_passage_segments"][0]["paragraph_number"], 2)
        self.assertIn(
            "فقرة_اثنان_المطلوبة",
            row["related_passage_segments"][0]["passage_text"],
        )
        self.assertEqual(row["passage_highlights"], [paragraph_two])
        self.assertNotIn("source_passage_context_warning", row)

        context = build_source_context([row])
        self.assertIn("الفقرة رقم 2", context)
        self.assertIn("فقرة_اثنان_المطلوبة", context)
        self.assertNotIn("مقدمة_لا_ترسل", context)
        self.assertNotIn("فقرة_ثلاثة_لا_ترسل", context)

    def test_missing_requested_paragraph_never_falls_back_to_other_paragraphs(self):
        from source_rag import (
            _attach_missing_verbal_section_passages,
            build_source_context,
        )

        paragraph_one = "١. فقرة_واحد_غير_مطلوبة: معلومات عن مقدمة النص."
        row = {
            "id": 4224,
            "source_code": "ihab_verbal",
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "question_text": "يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:",
            "options": ["أ", "ب", "ج", "د"],
            "stored_answer": "د",
            "source_page_id": 470,
            "scan_page": 148,
            "passage_id": None,
            "passage_title": "العالم الافتراضي",
            "passage_text": paragraph_one,
            "section_id": 311,
            "section_name": "الأكسجين والواقع الافتراضي",
            "section_number": 48,
            "incomplete": False,
            "needs_image": False,
        }
        with patch("source_rag.search_verbal_passage_sections", return_value=[]):
            _attach_missing_verbal_section_passages(
                object(), "يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:", [row], 5
            )

        self.assertIsNone(row["passage_text"])
        self.assertNotIn("related_passage_segments", row)
        self.assertIn("الفقرة/الفقرات المطلوبة", row["source_passage_context_warning"])
        context = build_source_context([row])
        self.assertIn("تحذير سياق الفقرة المطلوبة", context)
        self.assertNotIn("فقرة_واحد_غير_مطلوبة", context)


class IhabDuplicateContentBlockReviewEvidenceTests(unittest.TestCase):
    def test_page_597_duplicate_block_preserves_review_flag_and_highlights(self):
        from source_rag import (
            _attach_verbal_source_metadata,
            build_source_context,
            resolve_exact_source_answer,
        )

        stem = "عندما تكون الشمس ساطعة فإنها تكون :"
        options = [
            {"label": "أ", "text": "عامودية"},
            {"label": "ب", "text": "أفقية"},
            {"label": "ج", "text": "غير مباشرة"},
        ]
        passage_text = (
            "ضربة الشمس تحدث بسبب التعرض المباشر ولوقت طويل لأشعة الشمس، "
            "أما ضربة الحرارة فتحدث بسبب التعرض المباشر لحرارة عالية لوقت طويل."
        )
        review_note = "القطعة تحتوي على أجزاء مفقودة كما هو موضح بين القوسين."
        row = question(
            "ihab_verbal",
            id=6224,
            source_page_id=919,
            passage_id=366,
            question_text=stem,
            options=options,
            stored_answer="أ",
            category="verbal",
            subcategory="reading_comprehension",
            question_order=7,
            incomplete=False,
            needs_image=False,
        )
        client = FakeTableSupabase(
            [],
            {
                "passages": [{
                    "id": 366,
                    "title": None,
                    "passage_text": passage_text,
                    "source_page_id": 919,
                    "display_order": 1,
                }],
                "source_pages": [{
                    "id": 919,
                    "raw_extraction": {
                        "questions": [{
                            "question_text": stem,
                            "options": options,
                            "passage_id": "P1",
                            "stored_answer": "أ",
                        }],
                    },
                    "content_blocks": {
                        "passages": [
                            {
                                "id": "P1",
                                "source_order": 1,
                                "text": passage_text,
                                "review_note": review_note,
                                "needs_review": True,
                                "highlighted_sentences": [],
                            },
                            {
                                "text": passage_text,
                                "highlighted_sentences": [
                                    "دليل نصي محفوظ في نسخة المحتوى المكررة."
                                ],
                            },
                        ],
                    },
                }],
            },
        )

        attached = _attach_verbal_source_metadata(client, [row])[0]

        self.assertTrue(attached["source_review_needs_review"])
        self.assertIn(review_note, attached["source_review_warning"])
        self.assertIn(
            "دليل نصي محفوظ في نسخة المحتوى المكررة.",
            attached["passage_highlights"],
        )

        query = (
            stem + "\n"
            "أ) عامودية\n"
            "ب) أفقية\n"
            "ج) غير مباشرة"
        )
        result = resolve_exact_source_answer(query, [attached])
        self.assertEqual(result["status"], "review_required")
        context = build_source_context([attached])
        self.assertIn("أجزاء مفقودة", context)
        self.assertIn("لا يوجد مفتاح معتمد للاستخدام", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: أ", context)
        context = build_source_context([attached])
        self.assertIn("أجزاء مفقودة", context)
        self.assertIn("لا يوجد مفتاح معتمد للاستخدام", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: أ", context)

class IhabCompleteFlagSingleOptionTests(unittest.TestCase):
    def _source_row(self, **extra):
        row = question(
            "ihab_verbal",
            id=5558,
            category="verbal",
            subcategory="analogy",
            question_text="مشهور : مغمور العلاقة : تضاد",
            options=[{"label": "أ", "text": "ظاهر : باطن"}],
            stored_answer="أ",
            explanation=None,
            incomplete=False,
            needs_image=False,
        )
        row.update(extra)
        return row

    def test_complete_flag_single_saved_choice_maps_to_unique_current_option(self):
        row = self._source_row()
        query = (
            "مشهور : مغمور العلاقة : تضاد\n"
            "أ) معروف : مشهور\n"
            "ب) ظاهر : باطن\n"
            "ج) واضح : جلي\n"
            "د) قوي : متين"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "ظاهر : باطن")
        self.assertTrue(result["partial_options_used"])
        self.assertEqual(result["partial_option_record_ids"], [5558])

    def test_complete_flag_single_saved_choice_is_rejected_when_absent(self):
        row = self._source_row()
        query = (
            "مشهور : مغمور العلاقة : تضاد\n"
            "أ) معروف : مشهور\n"
            "ب) واضح : جلي\n"
            "ج) قوي : متين\n"
            "د) جميل : حسن"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("supported", result["status"])

    def test_complete_flag_single_saved_choice_is_rejected_when_duplicated(self):
        row = self._source_row()
        query = (
            "مشهور : مغمور العلاقة : تضاد\n"
            "أ) ظاهر : باطن\n"
            "ب) معروف : مشهور\n"
            "ج) ظاهر : باطن\n"
            "د) قوي : متين"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "incomplete")

    def test_complete_flag_single_choice_reading_question_keeps_passage_and_key_context(self):
        from source_rag import build_source_context

        row = self._source_row(
            id=5146,
            subcategory="reading_comprehension",
            question_text="جملة (على المرء ...) تدل على:",
            options=["الوجوب"],
            stored_answer="الوجوب",
            passage_text="نص القطعة الذي يجب أن يفسر السؤال.",
            passage_highlights=[],
        )
        query = (
            "جملة (على المرء ...) تدل على:\\n"
            "أ) الوجوب\\n"
            "ب) الندب\\n"
            "ج) الإباحة\\n"
            "د) الكراهة"
        )

        result = resolve_exact_source_answer(query, [row])
        context = build_source_context([row])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["label"], "أ")
        self.assertEqual(result["option_text"], "الوجوب")
        self.assertIn("نص القطعة الذي يجب أن يفسر السؤال", context)



class IhabParagraphProvenanceGuardTests(unittest.TestCase):
    def test_unresolved_q4584_context_omits_saved_key_explanation_and_wrong_passages(self):
        from source_rag import build_source_context

        row = question(
            "ihab_verbal",
            id=4584,
            category="verbal",
            subcategory="reading_comprehension",
            question_text="يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان:",
            options=[
                "يدرك طريقة عملها",
                "يدرك عدم واقعيتها",
                "غير واع بعدم واقعيتها",
                "غير مدرك لأبعاد جاذبيتها",
            ],
            stored_answer="ج",
            explanation="شرح خاص بالقطعة القديمة لا يجوز استعماله.",
            passage_text="(٤) تتحدث هذه الفقرة عن إحراق الكتب في بيت التوحيدي.",
            passage_title="قطعة التوحيدي",
            passage_highlights=["جملة مظللة من القطعة الخاطئة"],
            source_passage_notes=["ملاحظة خاصة بالقطعة القديمة"],
            related_passage_segments=[
                {
                    "paragraph_number": 4,
                    "passage_text": "(٤) فقرة بديلة غير مؤكدة عن إحراق الكتب.",
                    "scan_page": 230,
                }
            ],
            source_passage_context_warning=(
                "ارتباط الفقرة المطلوبة بموضوع السؤال غير متحقق؛ لا تستخدم المقطع المرتبط."
            ),
            needs_image=False,
            incomplete=False,
        )

        context = build_source_context([row])

        self.assertIn("ارتباط الفقرة المطلوبة بموضوع السؤال غير متحقق", context)
        self.assertIn("لا تستخدم المفتاح أو الشرح", context)
        self.assertNotIn("الإجابة المسجلة في المصدر: ج", context)
        self.assertNotIn("شرح خاص بالقطعة القديمة", context)
        self.assertNotIn("إحراق الكتب", context)
        self.assertNotIn("جملة مظللة من القطعة الخاطئة", context)
        self.assertNotIn("ملاحظة خاصة بالقطعة القديمة", context)
        self.assertNotIn("فقرة بديلة غير مؤكدة", context)

    def test_unresolved_q4584_paragraph_blocks_exact_key_from_context_and_guard(self):
        from source_rag import can_apply_exact_verbal_source_answer

        stem = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
            "// وفقاً لما جاء في الفقرة (٥) العالم الافتراضي والمحاكاة يعملان بطريقة تجعل الشخص :"
        )
        options = [
            "يدرك طريقة عملها",
            "يدرك عدم واقعيتها",
            "غير واع بعدم واقعيتها",
            "غير مدرك لأبعاد جاذبيتها",
        ]
        row = question(
            "ihab_verbal",
            id=4584,
            category="verbal",
            subcategory="reading_comprehension",
            question_text=stem,
            options=options,
            source_passage_context_warning=(
                "ارتباط الفقرة المطلوبة بموضوع السؤال غير متحقق؛ لا تعتمد المقطع المرتبط."
            ),
        )
        query = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان :\n"
            "أ) يدرك طريقة عملها\n"
            "ب) يدرك عدم واقعيتها\n"
            "ج) غير واع بعدم واقعيتها\n"
            "د) غير مدرك لأبعاد جاذبيتها"
        )
        resolved = {
            "status": "supported",
            "label": "ج",
            "option_text": "غير واع بعدم واقعيتها",
        }

        self.assertFalse(
            can_apply_exact_verbal_source_answer(query, resolved, [row])
        )

    def test_resolved_q4224_paragraph_allows_exact_saved_key_guard(self):
        from source_rag import can_apply_exact_verbal_source_answer

        row = question(
            "ihab_verbal",
            id=4224,
            category="verbal",
            subcategory="reading_comprehension",
            question_text="١٣. يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:",
            options=[
                "الاستغناء عن الطيران",
                "الاستغناء عن الطيارين",
                "تكريس الطيران",
                "تدريب الطيارين",
            ],
            passage_text=None,
            related_passage_segments=[
                {
                    "paragraph_number": 2,
                    "passage_text": "(٢) محاكي الطيران يستخدمه الطيارون الجدد.",
                    "scan_page": 148,
                }
            ],
        )
        query = (
            "يستنتج من الفقرة (٢) محاكي الطيران يهدف إلى:\n"
            "أ) الاستغناء عن الطيران\n"
            "ب) الاستغناء عن الطيارين\n"
            "ج) تكريس الطيران\n"
            "د) تدريب الطيارين"
        )
        resolved = {
            "status": "supported",
            "label": "د",
            "option_text": "تدريب الطيارين",
        }

        self.assertTrue(
            can_apply_exact_verbal_source_answer(query, resolved, [row])
        )

    def test_matching_similar_search_row_with_unresolved_paragraph_still_triggers_guard(self):
        from source_rag import has_unresolved_verbal_paragraph_context

        stem = "تتكلم الفقرة ( ٣ ) عن // ماذا نستفيد من الفقرة ( ٣ ) :"
        options = [
            "الناحية الاقتصادية أكثر أهمية من الناحية النظامية",
            "الناحية الاقتصادية أقل أهمية من الناحية النظامية",
            "الاقتصاد أهم عامل للانتقال",
            "الثقافة في اليابان هي سبب عدم انتقال الناس لها",
        ]
        row = question(
            "ihab_verbal",
            id=3672,
            source_page_id=343,
            category="verbal",
            subcategory="reading_comprehension",
            question_text=stem,
            options=options,
            source_passage_context_warning="تعذر استرجاع الفقرة المطلوبة رقم ٣ من مصدر إيهاب.",
            exact_stem_match=False,
            exact_option_set_match=False,
        )
        query = (
            "تتكلم الفقرة (٣) عن :\n"
            "أ) الناحية الاقتصادية أكثر أهمية من الناحية النظامية\n"
            "ب) الناحية الاقتصادية أقل أهمية من الناحية النظامية\n"
            "ج) الاقتصاد أهم عامل للانتقال\n"
            "د) الثقافة في اليابان هي سبب عدم انتقال الناس لها"
        )

        self.assertTrue(has_unresolved_verbal_paragraph_context(query, [row]))

    def test_unrelated_question_using_same_paragraph_number_does_not_trigger_guard(self):
        from source_rag import has_unresolved_verbal_paragraph_context

        row = question(
            "ihab_verbal",
            id=3672,
            category="verbal",
            subcategory="reading_comprehension",
            question_text="تتكلم الفقرة ( ٣ ) عن // ماذا نستفيد من الفقرة ( ٣ ) :",
            options=[
                "الناحية الاقتصادية أكثر أهمية من الناحية النظامية",
                "الناحية الاقتصادية أقل أهمية من الناحية النظامية",
                "الاقتصاد أهم عامل للانتقال",
                "الثقافة في اليابان هي سبب عدم انتقال الناس لها",
            ],
            source_passage_context_warning="تعذر استرجاع الفقرة المطلوبة رقم ٣ من مصدر إيهاب.",
        )
        unrelated_query = (
            "يفهم من الفقرة (٣) عن إدارة المدن :\n"
            "أ) توفير الخدمات\nب) زيادة الضرائب\nج) خفض السكان\nد) توسيع الطرق"
        )

        self.assertFalse(
            has_unresolved_verbal_paragraph_context(unrelated_query, [row])
        )

    def test_matching_stem_with_different_complete_options_does_not_trigger_guard(self):
        from source_rag import has_unresolved_verbal_paragraph_context

        row = question(
            "ihab_verbal",
            id=3672,
            category="verbal",
            subcategory="reading_comprehension",
            question_text="تتكلم الفقرة ( ٣ ) عن // ماذا نستفيد من الفقرة ( ٣ ) :",
            options=[
                "الناحية الاقتصادية أكثر أهمية من الناحية النظامية",
                "الناحية الاقتصادية أقل أهمية من الناحية النظامية",
                "الاقتصاد أهم عامل للانتقال",
                "الثقافة في اليابان هي سبب عدم انتقال الناس لها",
            ],
            source_passage_context_warning="تعذر استرجاع الفقرة المطلوبة رقم ٣ من مصدر إيهاب.",
        )
        changed_options = (
            "تتكلم الفقرة (٣) عن :\n"
            "أ) الاقتصاد الزراعي\nب) السياحة\nج) الصناعة\nد) التجارة"
        )

        self.assertFalse(
            has_unresolved_verbal_paragraph_context(changed_options, [row])
        )

    def test_q3740_alternative_stem_maps_the_saved_half_percent_key(self):
        row = question(
            "ihab_verbal",
            id=3740,
            source_page_id=361,
            scan_page=39,
            section_id=274,
            section_name="الحج والمواليد",
            section_number=11,
            category="verbal",
            subcategory="reading_comprehension",
            question_text=(
                "كم نسبة الأراضي المروية من مياه السدود ؟ "
                "// وفقا لما ورد في الفقرة (٣) كم نسبة المياه التي توفرها السدود ؟"
            ),
            options=["٠,٥ ٪", "١ ٪", "٢ ٪", "٢,٥ ٪"],
            stored_answer="٠,٥ ٪",
            passage_text=(
                "قطعة السدود\n"
                "يجب على البلدان أن يكون لها موارد مائية وفيرة وأن توفر موارد غذائية ومائية، "
                "ويمكن أن توفر موارد مائية من خلال البحار بنسبة ٨٦٪، والمياه الجوفية بنسبة "
                "١٣.٥٪، والنسبة الباقية للسدود الطبيعية."
            ),
            passage_highlights=[],
            explanation=None,
            incomplete=False,
            needs_image=False,
        )
        query = (
            "وفقا لما ورد في الفقرة (٣) كم نسبة المياه التي توفرها السدود ؟\n"
            "أ) ٠,٥ ٪\nب) ١ ٪\nج) ٢ ٪\nد) ٢,٥ ٪"
        )

        resolved = resolve_exact_source_answer(query, [row])

        self.assertEqual(resolved["status"], "supported")
        self.assertEqual(resolved["label"], "أ")
        self.assertEqual(resolved["option_text"], "٠,٥ ٪")




    def test_same_number_wrong_topic_current_paragraph_triggers_section_recovery(self):
        from source_rag import _attach_missing_verbal_section_passages

        row = question(
            "ihab_verbal",
            id=4584,
            source_page_id=552,
            scan_page=230,
            section_id=339,
            section_name="التوحيدي والعالم الافتراضي",
            section_number=76,
            category="verbal",
            subcategory="reading_comprehension",
            question_text=(
                "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان : "
                "// وفقاً لما جاء في الفقرة (٥) العالم الافتراضي والمحاكاة يعملان بطريقة تجعل الشخص :"
            ),
            options=[
                "يدرك طريقة عملها",
                "يدرك عدم واقعيتها",
                "غير واع بعدم واقعيتها",
                "غير مدرك لأبعاد جاذبيتها",
            ],
            passage_text=(
                "قطعة التوحيدي\n"
                "(٤) تتحدث هذه الفقرة عن إحراق الكتب في بيت التوحيدي."
            ),
            passage_title="قطعة التوحيدي",
            needs_image=False,
        )
        query = (
            "يفهم من الفقرة (٤) أن التقنية الافتراضية تعمل بشكل يجعل الانسان :\n"
            "أ) يدرك طريقة عملها"
        )
        correct_adjacent = {
            "id": 138,
            "passage_id": 138,
            "source_code": "ihab_verbal",
            "source_page_id": 551,
            "scan_page": 229,
            "section_id": 339,
            "section_name": "التوحيدي والعالم الافتراضي",
            "section_number": 76,
            "passage_title": "قطعة العالم الافتراضي",
            "passage_text": (
                "قطعة العالم الافتراضي\n"
                "(٤) يعمل العالم الافتراضي والمحاكاة بطريقة تجعل الإنسان غير واع بعدم واقعيتها."
            ),
            "passage_match_score": 1.0,
            "match_origin": "nearby_same_section_passage_row",
        }

        from source_rag import (
            _extract_numbered_paragraph_excerpt,
            _verbal_group_key,
            _verbal_paragraph_matches_question,
        )
        candidate_excerpt = _extract_numbered_paragraph_excerpt(
            correct_adjacent["passage_text"],
            4,
        )
        self.assertIsNotNone(candidate_excerpt)
        self.assertTrue(_verbal_paragraph_matches_question(query, row, candidate_excerpt))
        self.assertEqual(_verbal_group_key(row), _verbal_group_key(correct_adjacent))

        with patch(
            "source_rag.search_verbal_passage_sections",
            return_value=[correct_adjacent],
        ) as section_search, patch(
            "source_rag._nearby_verbal_passage_candidates",
            return_value=[],
        ):
            _attach_missing_verbal_section_passages(object(), query, [row], 8)

        section_search.assert_called_once()
        self.assertIsNone(row.get("passage_text"))
        self.assertEqual(len(row.get("related_passage_segments") or []), 1)
        self.assertEqual(row["related_passage_segments"][0]["scan_page"], 229)
        self.assertIn("العالم الافتراضي", row["related_passage_segments"][0]["passage_text"])
        self.assertNotIn("إحراق الكتب", str(row.get("related_passage_segments")))
        self.assertNotIn("source_passage_context_warning", row)


class IhabKnownRecordExactResolutionTests(unittest.TestCase):
    def test_q6483_full_stem_and_four_options_resolve_saved_b_answer(self):
        row = question(
            "ihab_verbal",
            id=6483,
            source_page_id=976,
            scan_page=651,
            question_text=(
                "من خَلَصَتْ ........... أمن (أمنت) ........."
                "// من خَلَصَتْ ...... أمن ......"
            ),
            options=[
                {"label": "أ", "text": "صحبته - إحسانه (صداقته - إحسانه)"},
                {"label": "ب", "text": "مودته - جانبه ١٠٠٪"},
                {"label": "ج", "text": "حاجته - شره"},
                {"label": "د", "text": "عداونه - ظلمه ١٠٠٪"},
            ],
            stored_answer="ب",
            category="verbal",
            subcategory="analogy",
            needs_image=False,
            incomplete=False,
        )
        query = (
            "من خَلَصَتْ ........... أمن (أمنت) .........\n"
            "أ) صحبته - إحسانه (صداقته - إحسانه)\n"
            "ب) مودته - جانبه ١٠٠٪\n"
            "ج) حاجته - شره\n"
            "د) عداونه - ظلمه ١٠٠٪"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["record_ids"], [6483])
        self.assertEqual(result["label"], "ب")
        self.assertEqual(result["option_text"], "مودته - جانبه ١٠٠٪")

    def test_q6885_two_saved_choices_and_passage_resolve_saved_a_answer(self):
        row = question(
            "ihab_verbal",
            id=6885,
            source_page_id=1066,
            scan_page=741,
            passage_id=445,
            question_text=(
                "حسب النص فإن الكتابة في المواضيع المطروقة:"
                "//للذين يكتبون في المواضيع المعروفة تكون كتابتهم:"
            ),
            options=[
                {"label": "أ", "text": "يسيرة"},
                {"label": "ب", "text": "متعبة (شاقة وعسيرة) (مشقة وعسيرة)"},
            ],
            stored_answer="أ",
            category="verbal",
            subcategory="reading_comprehension",
            passage_title="قطعة الإنصاف",
            passage_text=(
                "يُعد كتاب «الإنصاف» للمرداوي من الكتب التي سلك مؤلفها فيها "
                "مسلكًا لم يسبق إليه؛ إذ إن سلوك طريق لم يسبق للمرء أن سلكه قبله "
                "يكون شاقًا ومتعبًا، وإن كان ممتعًا وشيقًا؛ لأنه يفتقر إلى من يهديه "
                "إلى معالم الطريق ويعينه على تجاوز صعوباته. أما من يسلك الطرق "
                "المطروقة، ويؤلف كتابًا قد سبقه غيره إلى مثله، فإنه يجد الأمر أيسر "
                "وأقل مشقة، ويستفيد من تجارب من سبقوه وما مهدوه له من سبيل."
            ),
            needs_image=False,
            incomplete=False,
        )
        query = (
            "حسب النص فإن الكتابة في المواضيع المطروقة:\n"
            "أ) يسيرة\n"
            "ب) متعبة (شاقة وعسيرة) (مشقة وعسيرة)"
        )

        result = resolve_exact_source_answer(query, [row])

        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["record_ids"], [6885])
        self.assertEqual(result["label"], "أ")
        self.assertEqual(result["option_text"], "يسيرة")
        self.assertIn("الأمر أيسر وأقل مشقة", build_source_context([row]))
