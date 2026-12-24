import unittest

from scripts.backfill_semantic_embeddings import (
    MAX_BATCH_CHARS,
    _iter_embedding_batches,
    _record_document,
)


class SemanticEmbeddingBackfillBatchTests(unittest.TestCase):
    def test_batches_respect_count_and_character_budgets(self):
        documents = [
            {"id": index, "title": "عنوان", "body": "س" * 900}
            for index in range(1, 12)
        ]
        batches = list(_iter_embedding_batches(documents, max_items=4))

        self.assertEqual(
            [item["id"] for batch in batches for item in batch],
            list(range(1, 12)),
        )
        for batch in batches:
            self.assertLessEqual(len(batch), 4)
            total_chars = sum(
                len(item["title"]) + len(item["body"]) + 32
                for item in batch
            )
            self.assertLessEqual(total_chars, MAX_BATCH_CHARS)

    def test_preserves_order_and_accepts_large_single_document_within_budget(self):
        documents = [
            {"id": 1, "title": "سؤال", "body": "أ" * 3000},
            {"id": 2, "title": "قطعة", "body": "ب" * 3000},
            {"id": 3, "title": "قاعدة", "body": "ج" * 200},
        ]
        batches = list(_iter_embedding_batches(documents, max_items=16))
        self.assertEqual([[item["id"] for item in batch] for batch in batches], [[1], [2, 3]])

    def test_question_embedding_document_includes_its_section_and_options(self):
        row = {
            "id": 77,
            "question_text": "ما قيمة س؟",
            "options": [
                {"label": "أ", "text": "٥"},
                {"label": "ب", "text": "٧"},
            ],
            "source_page_id": 12,
            "section_id": 3,
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "passage_id": None,
            "embedding_model": None,
            "embedding_content_hash": None,
        }
        pages = {12: {"id": 12, "source_code": "ihab_verbal"}}
        sections = {3: {"id": 3, "name": "الأعراف المجتمعية", "number": 18}}
        doc = _record_document("questions", row, pages, {}, {}, sections)

        self.assertIsNotNone(doc)
        self.assertIn("الأعراف المجتمعية", doc["body"])
        self.assertIn("القسم 18", doc["body"])
        self.assertIn("الخيارات: أ ٥؛ ب ٧", doc["body"])
        self.assertEqual(doc["id"], 77)

    def test_reading_question_uses_only_a_single_unambiguous_same_page_passage(self):
        row = {
            "id": 88,
            "question_text": "ماذا ينتج عن ذلك؟",
            "options": [],
            "source_page_id": 20,
            "section_id": 4,
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "passage_id": None,
            "embedding_model": None,
            "embedding_content_hash": None,
        }
        pages = {20: {"id": 20, "source_code": "ihab_verbal"}}
        passages_by_id = {}
        sections = {4: {"id": 4, "name": "عنوان القسم", "number": 2}}
        single_passage = {
            20: [{
                "id": 100,
                "source_page_id": 20,
                "passage_text": "نص القطعة الوحيدة في الصفحة.",
            }]
        }
        doc = _record_document(
            "questions", row, pages, passages_by_id, single_passage, sections
        )
        self.assertIn("نص القطعة الوحيدة في الصفحة", doc["body"])

        ambiguous_passages = {
            20: [
                {"id": 100, "passage_text": "قطعة أولى"},
                {"id": 101, "passage_text": "قطعة ثانية"},
            ]
        }
        ambiguous = _record_document(
            "questions", row, pages, passages_by_id, ambiguous_passages, sections
        )
        self.assertNotIn("قطعة أولى", ambiguous["body"])
        self.assertNotIn("قطعة ثانية", ambiguous["body"])

    def test_refuses_one_document_larger_than_safe_request_budget(self):
        oversized = [{"id": 1, "title": "نص", "body": "ن" * MAX_BATCH_CHARS}]
        with self.assertRaises(ValueError):
            list(_iter_embedding_batches(oversized, max_items=16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
