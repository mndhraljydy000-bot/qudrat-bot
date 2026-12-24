"""Read-only by default; backfill Gemini semantic embeddings in bounded batches.

This script only writes when BOTH --apply and ALLOW_SUPABASE_WRITES=true are set.
It requires the prepared SQL migration to have been applied first.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from typing import Any, Dict, Iterator, List, Optional

from supabase import create_client

from gemini_key_pool import GeminiKeyPool
from semantic_embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_DIMENSIONS,
    embed_documents,
    format_retrieval_document,
)

MODEL = DEFAULT_EMBEDDING_MODEL
BATCH_SIZE = 16
PAGE_SIZE = 200
MAX_BATCH_CHARS = 6_000
TABLE_FIELDS = {
    "questions": (
        "id,question_text,options,source_file,category,subcategory,section_id,"
        "passage_id,source_page_id,embedding_model,embedding_content_hash"
    ),
    "passages": (
        "id,title,passage_text,source_file,source_page_id,"
        "embedding_model,embedding_content_hash"
    ),
    "rules": (
        "id,title,content,source_file,source_page_id,"
        "embedding_model,embedding_content_hash"
    ),
}


def _pages(client: Any, table: str, columns: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        response = (
            client.table(table)
            .select(columns)
            .order("id")
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        page = getattr(response, "data", None)
        if not isinstance(page, list):
            raise RuntimeError(f"Supabase returned invalid rows for {table}")
        rows.extend(item for item in page if isinstance(item, dict))
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows


def _source_label(source_code: Optional[str]) -> str:
    return {
        "einstein": "إينشتاين",
        "muaser": "المعاصر",
        "ihab_verbal": "اللفظي",
    }.get(str(source_code or ""), "مصدر القدرات")


def _option_text(options: Any) -> str:
    if not isinstance(options, list):
        return ""
    values = []
    for option in options:
        if isinstance(option, dict):
            label = str(option.get("label") or "").strip()
            text = str(
                option.get("text")
                or option.get("value")
                or option.get("label")
                or ""
            ).strip()
            if text:
                values.append(f"{label} {text}".strip())
        elif option is not None:
            values.append(str(option).strip())
    return "؛ ".join(value for value in values if value)


def _record_document(
    table: str,
    row: Dict[str, Any],
    pages_by_id: Dict[Any, Dict[str, Any]],
    passages_by_id: Dict[Any, Dict[str, Any]],
    passages_by_page: Dict[Any, List[Dict[str, Any]]],
    sections_by_id: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    page = pages_by_id.get(row.get("source_page_id"), {})
    source_code = page.get("source_code")
    source_label = _source_label(source_code)
    record_id = row.get("id")

    if table == "questions":
        question_text = str(row.get("question_text") or "").strip()
        if not question_text:
            return None
        body_parts = [question_text]
        section = (sections_by_id or {}).get(row.get("section_id"), {})
        section_name = str(section.get("name") or "").strip()
        if section_name:
            section_number = section.get("number")
            section_label = (
                f"القسم {section_number}: {section_name}"
                if section_number is not None
                else section_name
            )
            body_parts.append("القسم: " + section_label)
        options = _option_text(row.get("options"))
        if options:
            body_parts.append("الخيارات: " + options)

        passage = passages_by_id.get(row.get("passage_id"))
        if passage is None and row.get("subcategory") == "reading_comprehension":
            same_page = passages_by_page.get(row.get("source_page_id"), [])
            if len(same_page) == 1:
                passage = same_page[0]
        passage_text = str((passage or {}).get("passage_text") or "").strip()
        if passage_text:
            body_parts.append("نص القطعة: " + passage_text)

        title = "سؤال قدرات - " + source_label
        detail = " / ".join(
            str(row.get(field)).strip()
            for field in ("category", "subcategory")
            if row.get(field)
        )
        if detail:
            title += " - " + detail
        body = "\n".join(body_parts)
    elif table == "passages":
        body = str(row.get("passage_text") or "").strip()
        if not body:
            return None
        title = str(row.get("title") or "قطعة لفظية").strip()
        title = source_label + " - " + title
    elif table == "rules":
        body = str(row.get("content") or "").strip()
        title = str(row.get("title") or "قاعدة رياضية").strip()
        title = source_label + " - " + title
        if not body:
            return None
    else:
        raise ValueError(f"Unsupported source table: {table}")

    formatted = format_retrieval_document(title, body)
    digest = hashlib.sha256(formatted.encode("utf-8")).hexdigest()
    if (
        row.get("embedding_model") == MODEL
        and row.get("embedding_content_hash") == digest
    ):
        return None
    return {
        "id": record_id,
        "title": title,
        "body": body,
        "content_hash": digest,
    }


def _prepare_all(client: Any) -> Dict[str, List[Dict[str, Any]]]:
    pages = _pages(client, "source_pages", "id,source_code,scan_page")
    pages_by_id = {row["id"]: row for row in pages if row.get("id") is not None}

    sections = _pages(client, "sections", "id,name,number")
    sections_by_id = {
        row["id"]: row for row in sections if row.get("id") is not None
    }

    passages = _pages(
        client,
        "passages",
        "id,title,passage_text,source_file,source_page_id,embedding_model,embedding_content_hash",
    )
    passages_by_id = {
        row["id"]: row for row in passages if row.get("id") is not None
    }
    passages_by_page: Dict[Any, List[Dict[str, Any]]] = {}
    for passage in passages:
        if passage.get("source_page_id") is not None:
            passages_by_page.setdefault(passage["source_page_id"], []).append(passage)

    output: Dict[str, List[Dict[str, Any]]] = {}
    for table, columns in TABLE_FIELDS.items():
        rows = _pages(client, table, columns)
        docs = []
        for row in rows:
            doc = _record_document(
                table,
                row,
                pages_by_id,
                passages_by_id,
                passages_by_page,
                sections_by_id,
            )
            if doc is not None:
                docs.append(doc)
        output[table] = docs
    return output


def _iter_embedding_batches(
    documents: List[Dict[str, Any]],
    max_items: int,
    max_chars: int = MAX_BATCH_CHARS,
) -> Iterator[List[Dict[str, Any]]]:
    """Keep total text under Gemini Embedding 2's 8,192-token request limit."""
    batch: List[Dict[str, Any]] = []
    batch_chars = 0
    for document in documents:
        text_chars = (
            len(str(document.get("title") or ""))
            + len(str(document.get("body") or ""))
            + 32
        )
        if text_chars > max_chars:
            raise ValueError(
                "One source document exceeds the safe embedding request budget; "
                "split or review it before embedding."
            )
        if batch and (
            len(batch) >= max_items or batch_chars + text_chars > max_chars
        ):
            yield batch
            batch = []
            batch_chars = 0
        batch.append(document)
        batch_chars += text_chars
    if batch:
        yield batch


def _backfill_table(
    client: Any,
    key_pool: GeminiKeyPool,
    table: str,
    documents: List[Dict[str, Any]],
    batch_size: int,
) -> int:
    written = 0
    for batch in _iter_embedding_batches(documents, batch_size):
        vectors = embed_documents(
            [(item["title"], item["body"]) for item in batch],
            key_pool,
            model=MODEL,
            dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
        )
        updates = [
            {
                "id": item["id"],
                "embedding": vector,
                "embedding_model": MODEL,
                "embedding_content_hash": item["content_hash"],
            }
            for item, vector in zip(batch, vectors)
        ]
        response = client.rpc(
            "apply_qudrat_embedding_batch_v1",
            {"target_table": table, "updates": updates},
        ).execute()
        updated = getattr(response, "data", None)
        if not isinstance(updated, int) or updated != len(batch):
            raise RuntimeError(
                f"Embedding write count mismatch for {table}: "
                f"expected {len(batch)}, got {updated!r}"
            )
        written += updated
        print(f"{table}: {written}/{len(documents)} embedded", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Generate embeddings and write them to Supabase.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of distinct documents per Gemini embedding request (1-32).",
    )
    parser.add_argument(
        "--limit-per-table",
        type=int,
        default=0,
        help="Optional small limit for a controlled first run; 0 means all.",
    )
    args = parser.parse_args()

    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be between 1 and 32")

    url = os.environ.get("SUPABASE_URL", "").strip()
    secret = os.environ.get("SUPABASE_SECRET", "").strip()
    if not url or not secret:
        raise SystemExit("SUPABASE_URL and SUPABASE_SECRET are required.")

    client = create_client(url, secret)
    documents = _prepare_all(client)
    for table in documents:
        if args.limit_per_table > 0:
            documents[table] = documents[table][: args.limit_per_table]

    print("Semantic embedding plan (no answer/source fields will be changed):")
    for table, rows in documents.items():
        print(f"  {table}: {len(rows)} records need embeddings")
    print(f"  model: {MODEL}; dimensions: {DEFAULT_EMBEDDING_DIMENSIONS}")
    print(f"  batch size: {args.batch_size}")

    if not args.apply:
        print("Dry run only. No Gemini calls and no database writes were made.")
        print("To apply, use --apply and ALLOW_SUPABASE_WRITES=true.")
        return 0

    if os.environ.get("ALLOW_SUPABASE_WRITES", "").strip().lower() != "true":
        raise SystemExit(
            "Refusing to write: set ALLOW_SUPABASE_WRITES=true explicitly."
        )

    key_pool = GeminiKeyPool.from_environment()
    total_written = 0
    for table, rows in documents.items():
        total_written += _backfill_table(
            client,
            key_pool,
            table,
            rows,
            args.batch_size,
        )

    print(f"Completed semantic embedding backfill: {total_written} records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
