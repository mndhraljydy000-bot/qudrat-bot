import unittest
from types import SimpleNamespace

from semantic_embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    embed_documents,
    embed_query,
    embed_texts,
    format_retrieval_document,
    format_retrieval_query,
)


class FakeKeyPool:
    def __init__(self, keys):
        self.keys = list(keys)
        self.cooled = []
        self.service_cooldowns = []

    def candidates(self):
        return list(self.keys)

    def cool_down(self, key, seconds):
        self.cooled.append((key, seconds))

    def cool_down_service(self, seconds):
        self.service_cooldowns.append(seconds)


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, models):
        self.models = models


class SemanticEmbeddingTests(unittest.TestCase):
    def test_query_format_uses_retrieval_prefix(self):
        self.assertEqual(
            format_retrieval_query("ما ناتج ٢ + ٢؟"),
            "task: search result | query: ما ناتج ٢ + ٢؟",
        )

    def test_document_format_includes_title_and_body(self):
        self.assertEqual(
            format_retrieval_document("إينشتاين - كمي", "نص السؤال والخيارات"),
            "title: إينشتاين - كمي | text: نص السؤال والخيارات",
        )
        self.assertEqual(
            format_retrieval_document(None, "قاعدة رياضية"),
            "title: none | text: قاعدة رياضية",
        )

    def test_blank_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            format_retrieval_query("  ")
        with self.assertRaises(ValueError):
            format_retrieval_document("قانون", " ")

    def test_batch_returns_one_separate_vector_per_content(self):
        vectors = [
            SimpleNamespace(values=[0.25] * DEFAULT_EMBEDDING_DIMENSIONS),
            SimpleNamespace(values=[0.5] * DEFAULT_EMBEDDING_DIMENSIONS),
        ]
        models = FakeModels(response=SimpleNamespace(embeddings=vectors))
        pool = FakeKeyPool(["key-a"])
        client_calls = []

        def factory(**kwargs):
            client_calls.append(kwargs)
            return FakeClient(models)

        output = embed_documents(
            [("عنوان ١", "نص ١"), ("عنوان ٢", "نص ٢")],
            pool,
            client_factory=factory,
        )

        self.assertEqual(len(output), 2)
        self.assertEqual(len(output[0]), 768)
        self.assertEqual(output[0][0], 0.25)
        self.assertEqual(output[1][0], 0.5)
        self.assertEqual(len(models.calls), 1)
        self.assertEqual(len(models.calls[0]["contents"]), 2)
        self.assertEqual(
            models.calls[0]["config"].output_dimensionality,
            DEFAULT_EMBEDDING_DIMENSIONS,
        )
        self.assertEqual(len(client_calls), 1)

    def test_query_uses_search_result_prefix(self):
        models = FakeModels(
            response=SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.125] * DEFAULT_EMBEDDING_DIMENSIONS)
                ]
            )
        )
        captured = []

        def factory(**kwargs):
            return FakeClient(models)

        vector = embed_query("السؤال الأصلي", FakeKeyPool(["key-a"]), client_factory=factory)
        self.assertEqual(len(vector), 768)
        first_part = models.calls[0]["contents"][0].parts[0]
        self.assertIn("task: search result | query: السؤال الأصلي", first_part.text)

    def test_rotates_after_quota_error_without_exposing_key(self):
        class QuotaError(Exception):
            code = 429

        first = FakeModels(error=QuotaError("quota"))
        second = FakeModels(
            response=SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.2] * DEFAULT_EMBEDDING_DIMENSIONS)
                ]
            )
        )
        models_by_key = {"key-a": first, "key-b": second}
        pool = FakeKeyPool(["key-a", "key-b"])
        used = []

        def factory(api_key, **kwargs):
            used.append(api_key)
            return FakeClient(models_by_key[api_key])

        result = embed_texts(["محتوى"], pool, client_factory=factory)
        self.assertEqual(len(result), 1)
        self.assertEqual(used, ["key-a", "key-b"])
        self.assertEqual(pool.cooled, [("key-a", 60)])

    def test_rejects_wrong_dimension_and_non_finite_values(self):
        short = FakeModels(
            response=SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1, 0.2])]
            )
        )
        with self.assertRaises(ValueError):
            embed_texts(
                ["محتوى"],
                FakeKeyPool(["key-a"]),
                client_factory=lambda **kwargs: FakeClient(short),
            )

        non_finite = [0.1] * DEFAULT_EMBEDDING_DIMENSIONS
        non_finite[10] = float("nan")
        bad = FakeModels(
            response=SimpleNamespace(
                embeddings=[SimpleNamespace(values=non_finite)]
            )
        )
        with self.assertRaises(ValueError):
            embed_texts(
                ["محتوى"],
                FakeKeyPool(["key-a"]),
                client_factory=lambda **kwargs: FakeClient(bad),
            )

    def test_missing_key_pool_capacity_fails_clearly(self):
        with self.assertRaises(RuntimeError):
            embed_texts(["محتوى"], FakeKeyPool([]))


if __name__ == "__main__":
    unittest.main()
