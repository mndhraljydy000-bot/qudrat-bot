"""Gemini semantic embeddings for retrieval-grounded Qudrat source search.

This module is deliberately separate from answer generation. It does not train or
fine-tune Gemini; it converts source records and search queries into compatible
768-dimensional vectors for Supabase pgvector.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, List, Optional, Sequence

from google import genai
from google.genai import types

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_EMBEDDING_DIMENSIONS = 768
_TRANSIENT_SERVER_CODES = frozenset({500, 502, 503, 504, 529})


def format_retrieval_query(text: str) -> str:
    """Format an asymmetric retrieval query using Google's documented prefix."""
    value = str(text or "").strip()
    if not value:
        raise ValueError("Embedding query must not be blank")
    return f"task: search result | query: {value}"


def format_retrieval_document(title: Optional[str], text: str) -> str:
    """Format a source document consistently for indexing."""
    value = str(text or "").strip()
    if not value:
        raise ValueError("Embedding document must not be blank")
    safe_title = str(title or "none").strip() or "none"
    return f"title: {safe_title} | text: {value}"


def _validate_embedding(values: Any, dimensions: int) -> List[float]:
    if not isinstance(values, (list, tuple)) or len(values) != dimensions:
        actual = len(values) if isinstance(values, (list, tuple)) else "missing"
        raise ValueError(
            f"Embedding dimension mismatch: expected {dimensions}, got {actual}"
        )
    vector = [float(value) for value in values]
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding contains a non-finite value")
    if not any(value != 0.0 for value in vector):
        raise ValueError("Embedding vector is all zeros")
    return vector


def _error_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def embed_texts(
    texts: Sequence[str],
    key_pool: Any,
    *,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    client_factory: Optional[Callable[..., Any]] = None,
    timeout_ms: int = 45_000,
) -> List[List[float]]:
    """Embed distinct text inputs in one Gemini request, rotating keys on 429.

    Each input is wrapped in its own Content object, so Gemini returns one
    independent embedding per input instead of aggregating the entire batch.
    """
    if not texts:
        return []
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every embedding input must be a non-blank string")
    if dimensions != DEFAULT_EMBEDDING_DIMENSIONS:
        raise ValueError("This project stores exactly 768-dimensional vectors")

    factory = client_factory or genai.Client
    candidates = key_pool.candidates()
    if not candidates:
        raise RuntimeError("No Gemini embedding API key is currently available")

    contents = [
        types.Content(parts=[types.Part.from_text(text=text)])
        for text in texts
    ]
    config = types.EmbedContentConfig(output_dimensionality=dimensions)
    last_quota_error: Optional[Exception] = None

    for slot, api_key in enumerate(candidates, start=1):
        client = factory(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(
                    attempts=3,
                    initial_delay=0.8,
                    max_delay=3.0,
                    http_status_codes=[408, 500, 502, 503, 504, 529],
                ),
            ),
        )
        try:
            response = client.models.embed_content(
                model=model,
                contents=contents,
                config=config,
            )
            returned = getattr(response, "embeddings", None)
            if not isinstance(returned, (list, tuple)) or len(returned) != len(texts):
                actual = len(returned) if isinstance(returned, (list, tuple)) else "missing"
                raise ValueError(
                    f"Gemini returned {actual} embeddings for {len(texts)} inputs"
                )
            return [
                _validate_embedding(
                    getattr(item, "values", None),
                    dimensions,
                )
                for item in returned
            ]
        except Exception as exc:
            code = _error_code(exc)
            if code == 429:
                last_quota_error = exc
                key_pool.cool_down(api_key, 60)
                continue
            if code in _TRANSIENT_SERVER_CODES:
                key_pool.cool_down_service(8)
            raise

    if last_quota_error is not None:
        raise last_quota_error
    raise RuntimeError("No Gemini embedding key could complete the request")


def embed_query(
    query_text: str,
    key_pool: Any,
    **kwargs: Any,
) -> List[float]:
    """Generate one query embedding in the same space as indexed documents."""
    formatted = format_retrieval_query(query_text)
    return embed_texts([formatted], key_pool, **kwargs)[0]


def embed_documents(
    documents: Iterable[tuple[str, str]],
    key_pool: Any,
    **kwargs: Any,
) -> List[List[float]]:
    """Embed (title, body) source documents, preserving input order."""
    formatted = [
        format_retrieval_document(title, body)
        for title, body in documents
    ]
    return embed_texts(formatted, key_pool, **kwargs)
