"""One-request live smoke test for Gemini Embedding 2.

Requires GEMINI_API_KEY and/or GEMINI_API_KEYS in the environment.
Uses synthetic text only. It does not connect to Supabase or write any data.
"""
from __future__ import annotations

import math
from typing import List

from gemini_key_pool import GeminiKeyPool
from semantic_embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    embed_texts,
    format_retrieval_document,
    format_retrieval_query,
)


def cosine_similarity(left: List[float], right: List[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Vectors must have the same nonzero length")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Cannot compare zero vectors")
    return dot / (left_norm * right_norm)


def main() -> int:
    pool = GeminiKeyPool.from_environment()
    inputs = [
        format_retrieval_query("ما ناتج جمع العددين ٨ و١٢؟"),
        format_retrieval_document(
            "تدريب حسابي",
            "احسب مجموع العددين: ١٢ + ٨ = ٢٠.",
        ),
        format_retrieval_document(
            "معاني الكلمات",
            "مرادف كلمة شجاع هو جريء، ومضاد كلمة كريم بخيل.",
        ),
    ]

    vectors = embed_texts(inputs, pool)
    if len(vectors) != len(inputs):
        raise RuntimeError(
            f"Expected {len(inputs)} independent embeddings, received {len(vectors)}"
        )
    if any(len(vector) != DEFAULT_EMBEDDING_DIMENSIONS for vector in vectors):
        raise RuntimeError("Gemini returned an unexpected embedding dimension")

    relevant = cosine_similarity(vectors[0], vectors[1])
    distractor = cosine_similarity(vectors[0], vectors[2])
    print("Gemini Embedding 2 live smoke test")
    print(f"Independent vectors: {len(vectors)}")
    print(f"Dimensions: {len(vectors[0])}")
    print(f"Query-to-relevant-document similarity: {relevant:.4f}")
    print(f"Query-to-unrelated-document similarity: {distractor:.4f}")

    if relevant <= distractor:
        raise RuntimeError(
            "Semantic ordering sanity check failed: relevant document did not rank higher"
        )
    print("PASS: API shape, vector dimensions, and basic retrieval ordering verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
