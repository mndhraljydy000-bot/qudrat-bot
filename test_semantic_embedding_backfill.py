import unittest

from scripts.backfill_semantic_embeddings import (
    MAX_BATCH_CHARS,
    _iter_embedding_batches,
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

    def test_refuses_one_document_larger_than_safe_request_budget(self):
        oversized = [{"id": 1, "title": "نص", "body": "ن" * MAX_BATCH_CHARS}]
        with self.assertRaises(ValueError):
            list(_iter_embedding_batches(oversized, max_items=16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
