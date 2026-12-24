#!/usr/bin/env python3
"""Isolated live Gemini evaluation using the bot's real RAG path.

Only SELECT/RPC/storage downloads are performed. This script never imports
bot.py as a module, so Telegram/webhook initialization cannot occur.
"""
from __future__ import annotations

import sys
import ast
import html
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, OSError):
    pass

from google import genai
from google.genai import errors, types
from supabase import create_client

from gemini_key_pool import GeminiKeyPool
from bot_runtime import generate_with_model_fallback, sanitize_telegram_html
from source_rag import (
    build_source_context, load_source_images, search_source_knowledge,
    search_source_questions, should_retrieve_quantitative_knowledge,
)
from verbal_knowledge import build_verbal_analogy_context, search_verbal_analogy_evidence

SOURCES = ("einstein", "muaser", "ihab_verbal")
LETTERS = ("أ", "ب", "ج", "د")
ARABIC_LETTERS = {"أ": 0, "ا": 0, "إ": 0, "آ": 0, "ب": 1, "ج": 2, "د": 3}
ENGLISH_LETTERS = {"A": 0, "B": 1, "C": 2, "D": 3}
SEED = 20261224
PAUSE_SECONDS = 5.0
PAGE_SIZE = 1000


def normalize(value: Any) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    output = []
    for char in value:
        if unicodedata.category(char) in {"Mn", "Me"} or char == "ـ":
            continue
        if char in "أإآٱ":
            char = "ا"
        elif char == "ى":
            char = "ي"
        output.append(char if char.isalnum() or "\u0600" <= char <= "\u06ff" else " ")
    return re.sub(r"\s+", " ", "".join(output)).strip()


def options_of(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    result = []
    for item in raw:
        value = (item.get("text") or item.get("value") or item.get("label")) if isinstance(item, dict) else item
        if value is not None and str(value).strip():
            result.append(str(value).strip())
    return result


def expected_index(row: dict[str, Any]) -> int | None:
    answer = str(row.get("stored_answer") or "").strip()
    if not answer:
        return None
    options = options_of(row.get("options"))
    normalized = normalize(answer)
    for index, option in enumerate(options):
        if normalized == normalize(option):
            return index
    match = re.fullmatch(r"\s*([أإآابجدد]|[A-Da-d])\s*[).،:：-]?\s*", answer)
    if match:
        label = match.group(1)
        return ARABIC_LETTERS.get(label, ENGLISH_LETTERS.get(label.upper()))
    return None


def fetch_all(client: Any, table: str, columns: str, configure=None) -> list[dict[str, Any]]:
    output = []
    offset = 0
    while True:
        query = client.table(table).select(columns)
        if configure:
            query = configure(query)
        batch = getattr(
            query.order("id").range(offset, offset + PAGE_SIZE - 1).execute(),
            "data", None
        ) or []
        if not isinstance(batch, list) or not batch:
            break
        output.extend(x for x in batch if isinstance(x, dict))
        if len(batch) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return output


def choose(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda item: int(item["id"]))
    if len(ordered) < count:
        raise RuntimeError(f"Insufficient eligible records: need {count}, found {len(ordered)}")
    picked = random.Random(seed).sample(ordered, count)
    return sorted(picked, key=lambda item: int(item["id"]))


def choose_plan(groups: dict[str, list[dict[str, Any]]], plan: dict[str, int], seed: int) -> list[dict[str, Any]]:
    result = []
    for offset, (name, count) in enumerate(plan.items()):
        result.extend(choose(groups.get(name, []), count, seed + offset))
    return result


def usable(row: dict[str, Any]) -> bool:
    return bool(
        str(row.get("question_text") or "").strip()
        and len(str(row.get("question_text") or "").strip()) >= 4
        and len(options_of(row.get("options"))) >= 4
        and expected_index(row) is not None
        and not bool(row.get("incomplete"))
    )


def build_sample(questions: list[dict[str, Any]], pages: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in SOURCES}
    for row in questions:
        page = pages.get(row.get("source_page_id"))
        source = page.get("source_code") if page else None
        if source in grouped and usable(row):
            item = dict(row)
            item["_source"] = source
            grouped[source].append(item)

    for rows in grouped.values():
        rows.sort(key=lambda item: int(item["id"]))

    eg: dict[str, list[dict[str, Any]]] = {}
    for row in grouped["einstein"]:
        eg.setdefault(str(row.get("subcategory") or ""), []).append(row)
    einstein = choose_plan(
        eg, {"algebra": 6, "arithmetic": 9, "data_analysis": 3, "geometry": 12}, SEED + 10
    )

    mg_image: dict[str, list[dict[str, Any]]] = {}
    mg_text: dict[str, list[dict[str, Any]]] = {}
    for row in grouped["muaser"]:
        target = mg_image if bool(row.get("needs_image")) else mg_text
        target.setdefault(str(row.get("subcategory") or ""), []).append(row)
    muaser_images = choose_plan(
        mg_image, {"geometry": 8, "arithmetic": 1, "data_analysis": 1}, SEED + 20
    )
    muaser_text = choose_plan(
        mg_text, {"algebra": 5, "arithmetic": 7, "data_analysis": 3, "geometry": 5}, SEED + 30
    )
    muaser = sorted(
        muaser_images + muaser_text, key=lambda item: int(item["id"])
    )

    vg: dict[str, list[dict[str, Any]]] = {}
    for row in grouped["ihab_verbal"]:
        vg.setdefault(str(row.get("subcategory") or ""), []).append(row)
    verbal = choose_plan(
        vg,
        {"analogy": 6, "contextual_error": 6, "odd_one_out": 6,
         "reading_comprehension": 6, "sentence_completion": 6},
        SEED + 40,
    )
    sample = einstein + muaser + verbal
    if len(sample) != 90:
        raise RuntimeError(f"Expected 90 records, selected {len(sample)}")
    return sample


def make_prompt(row: dict[str, Any], passages: dict[int, dict[str, Any]]) -> str:
    parts = []
    passage = passages.get(row.get("passage_id")) if row.get("passage_id") is not None else None
    if passage and passage.get("passage_text"):
        parts.append("القطعة:\n" + str(passage["passage_text"]).strip())
    parts.append("السؤال:\n" + str(row["question_text"]).strip())
    parts.append("الخيارات:")
    for index, option in enumerate(options_of(row.get("options"))):
        parts.append(f"{LETTERS[index] if index < 4 else index + 1}) {option}")
    parts.append("أجب عن السؤال واختر الإجابة الصحيحة مع شرح مختصر.")
    return "\n".join(parts)


def detect_answer(answer: str, options: list[str]) -> int | None:
    plain = html.unescape(re.sub(r"<[^>]+>", " ", str(answer or "")))
    first = re.split(r"\n|[.!؟؛]", plain, maxsplit=1)[0].strip()
    match = re.search(
        r"(?:الإجابة(?:\s+الصحيحة)?|الاختيار(?:\s+الصحيح)?|الخيار(?:\s+الصحيح)?)"
        r"\s*(?:هي|هو|:|=)?\s*[«\"(\[]?\s*([أإآابجدد]|[A-Da-d])",
        first, re.IGNORECASE
    )
    if match:
        label = match.group(1)
        return ARABIC_LETTERS.get(label, ENGLISH_LETTERS.get(label.upper()))
    normalized_first = normalize(first[:180])
    matches = []
    for index, option in enumerate(options):
        value = normalize(option)
        if not value:
            continue
        if len(value) <= 2 and value.isdigit():
            found = bool(re.search(rf"(?<!\d){re.escape(value)}(?!\d)", normalized_first))
        else:
            found = f" {value} " in f" {normalized_first} "
        if found:
            matches.append(index)
    if len(matches) == 1:
        return matches[0]
    marker = re.match(r"^\s*([أإآابجدد]|[A-Da-d])\s*[).:-]", first)
    if marker:
        label = marker.group(1)
        return ARABIC_LETTERS.get(label, ENGLISH_LETTERS.get(label.upper()))
    return None


def load_exact_bot_functions():
    tree = ast.parse(Path("bot.py").read_text(encoding="utf-8"), filename="bot.py")
    wanted = {"GeminiTemporarilyUnavailable", "fix_bidi", "generate_gemini_content", "ask_gemini"}
    selected = [node for node in tree.body if getattr(node, "name", None) in wanted]
    if {getattr(node, "name", None) for node in selected} != wanted:
        raise RuntimeError("Could not isolate the Gemini implementation from bot.py")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    fallback = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    pool = GeminiKeyPool.from_environment()
    namespace = {
        "__builtins__": __builtins__, "os": os, "re": re, "time": time,
        "base64": __import__("base64"), "genai": genai, "types": types, "errors": errors,
        "GEMINI_KEY_POOL": pool, "GEMINI_MODEL": model, "GEMINI_FALLBACK_MODEL": fallback,
        "generate_with_model_fallback": generate_with_model_fallback,
        "build_source_context": build_source_context,
        "sanitize_telegram_html": sanitize_telegram_html,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), "bot.py", "exec"), namespace)
    return namespace["ask_gemini"], model, pool.size


def label(index: int | None) -> str:
    return LETTERS[index] if index is not None and 0 <= index < 4 else "?"


def main() -> int:
    if os.environ.get("GEMINI_FREE_TIER_CONFIRMED", "").strip().lower() != "true":
        print(
            "STOP: Gemini free-tier use has not been explicitly confirmed; "
            "no Supabase or Gemini request was made.",
            flush=True,
        )
        return 3

    url = os.environ.get("SUPABASE_URL", "").strip()
    secret = os.environ.get("SUPABASE_SECRET", "").strip()
    if not url or not secret:
        print("STOP: Supabase credentials are unavailable.")
        return 2
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEYS")):
        print("STOP: Gemini credentials are unavailable.")
        return 2

    client = create_client(url, secret)
    ask_gemini, model, key_count = load_exact_bot_functions()
    print(f"Live test: model={model}; distinct Gemini keys={key_count}")
    print("Read-only mode: SELECT/RPC/Storage download only; no Telegram; no database writes.")

    page_rows = fetch_all(
        client, "source_pages", "id,source_code,scan_page,image_storage_path,audit_status",
        lambda query: query.in_("source_code", list(SOURCES))
    )
    pages = {int(row["id"]): row for row in page_rows if row.get("id") is not None}
    questions = fetch_all(
        client, "questions",
        "id,question_text,options,stored_answer,explanation,category,subcategory,needs_image,"
        "incomplete,incomplete_reason,passage_id,source_page_id,section_id,question_order,item_kind"
    )
    passages_rows = fetch_all(
        client, "passages", "id,title,passage_text,source_page_id",
        lambda query: query.eq("source_file", "ihab_verbal.pdf")
    )
    passages = {int(row["id"]): row for row in passages_rows if row.get("id") is not None}
    sample = build_sample(questions, pages)

    stats = {
        source: {"n": 0, "correct": 0, "wrong": 0, "unclear": 0, "errors": 0,
                 "rag_hits": 0, "images": 0}
        for source in SOURCES
    }
    results = []

    for index, row in enumerate(sample, start=1):
        source = row["_source"]
        stat = stats[source]
        stat["n"] += 1
        expected = expected_index(row)
        user_text = make_prompt(row, passages)
        started = time.perf_counter()
        try:
            analogy = search_verbal_analogy_evidence(client, user_text)
            if analogy and analogy.get("rows"):
                similar = []
            else:
                similar = search_source_questions(client, user_text, match_count=5)
            knowledge = (
                search_source_knowledge(client, user_text)
                if not (analogy and analogy.get("rows"))
                and should_retrieve_quantitative_knowledge(user_text, similar)
                else []
            )
            context_rows = list(similar) + knowledge
            image_rows = analogy.get("exact_rows", []) if analogy else similar
            source_images = load_source_images(client, image_rows)
            rag_hit = any(
                int(item.get("id") or -1) == int(row["id"])
                for item in ((analogy or {}).get("exact_rows", []) + (similar or []))
                if isinstance(item, dict)
            )
            stat["rag_hits"] += int(rag_hit)
            stat["images"] += int(bool(source_images))

            response = ask_gemini(
                user_text,
                similar_questions=context_rows,
                source_images=source_images,
                verbal_evidence_context=build_verbal_analogy_context(analogy),
            )
            predicted = detect_answer(response, options_of(row.get("options")))
            if normalize(response).startswith(normalize("عذراً")):
                status = "model_error"
                stat["errors"] += 1
            elif predicted is None:
                status = "unclear"
                stat["unclear"] += 1
            elif predicted == expected:
                status = "correct"
                stat["correct"] += 1
            else:
                status = "wrong"
                stat["wrong"] += 1
            elapsed = time.perf_counter() - started
            result = {
                "source": source, "id": int(row["id"]), "subcategory": row.get("subcategory"),
                "expected": label(expected), "predicted": label(predicted), "status": status,
                "rag_hit": bool(rag_hit), "context_rows": len(context_rows),
                "source_images": len(source_images), "latency_seconds": round(elapsed, 2),
            }
        except Exception as exc:
            elapsed = time.perf_counter() - started
            stat["errors"] += 1
            result = {
                "source": source, "id": int(row["id"]), "subcategory": row.get("subcategory"),
                "expected": label(expected), "predicted": "?", "status": "exception_" + type(exc).__name__,
                "rag_hit": False, "context_rows": 0, "source_images": 0,
                "latency_seconds": round(elapsed, 2),
            }
        results.append(result)
        print(
            f"{index:02d}/90 {source}#{result['id']} expected={result['expected']} "
            f"predicted={result['predicted']} rag_hit={int(result['rag_hit'])} "
            f"context={result['context_rows']} images={result['source_images']} "
            f"status={result['status']} latency={result['latency_seconds']}s"
        )
        if index < len(sample):
            time.sleep(PAUSE_SECONDS)

    correct = sum(item["correct"] for item in stats.values())
    wrong = sum(item["wrong"] for item in stats.values())
    unclear = sum(item["unclear"] for item in stats.values())
    errors_total = sum(item["errors"] for item in stats.values())
    print("\n=== LIVE GEMINI EVALUATION ===")
    print(f"tested={len(results)} correct={correct} wrong={wrong} unclear={unclear} errors={errors_total}")
    for source in SOURCES:
        item = stats[source]
        print(
            f"{source}: n={item['n']} correct={item['correct']} wrong={item['wrong']} "
            f"unclear={item['unclear']} rag_hits={item['rag_hits']} images={item['images']}"
        )

    non_correct = [item for item in results if item["status"] != "correct"]
    print("Non-correct record IDs only (no question or answer text):")
    for item in non_correct:
        print(
            f"- {item['source']}#{item['id']}: {item['status']} "
            f"expected={item['expected']} predicted={item['predicted']}"
        )

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as out:
            out.write("# Live Gemini evaluation\n\n")
            out.write(f"- Model: {model}\n- Tested: **{len(results)}/90**\n")
            out.write(f"- Correct: **{correct}**; wrong: **{wrong}**; unclear: **{unclear}**; errors: **{errors_total}**\n\n")
            out.write("| Source | Tested | Correct | Wrong | Unclear | RAG exact hits | Source images |\n")
            out.write("|---|---:|---:|---:|---:|---:|---:|\n")
            for source in SOURCES:
                item = stats[source]
                out.write(
                    f"| {source} | {item['n']} | {item['correct']} | {item['wrong']} | "
                    f"{item['unclear']} | {item['rag_hits']} | {item['images']} |\n"
                )
            out.write("\n## Non-correct record IDs\n\n")
            for item in non_correct:
                out.write(
                    f"- {item['source']}#{item['id']}: {item['status']} "
                    f"(expected {item['expected']}, detected {item['predicted']})\n"
                )
            out.write(
                "\nQuestion text, source explanations, raw model responses and secrets are not logged.\n"
            )

    return 1 if errors_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
