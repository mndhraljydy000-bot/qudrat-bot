"""Read-only live evaluation for Einstein open-answer quantitative exercises.

This benchmark is separate from the 90-item multiple-choice evaluation. It uses
the bot's actual Gemini/RAG path but never imports the Telegram application.
"""
from __future__ import annotations

import html
import os
import re
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from supabase import create_client

from scripts.gemini_live_eval import (
    PAUSE_SECONDS,
    fetch_all,
    load_exact_bot_functions,
    normalize,
    requires_source_page_image,
)
from source_rag import (
    load_source_images,
    search_source_knowledge,
    search_source_questions,
    should_retrieve_quantitative_knowledge,
)


ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
VARIABLES = "سصعمنل"
VALUE_RE = re.compile(
    r"[-+]?\d+(?:[.,]\d+)?(?:\s*/\s*[-+]?\d+(?:[.,]\d+)?)?"
)


def parse_fraction(value: str) -> Fraction | None:
    """Parse a simple decimal or fraction exactly, preserving decimal precision."""
    text = str(value or "").strip().translate(ARABIC_DIGITS)
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("٫", ".").replace(",", ".")
    text = re.sub(r"\s+", "", text)
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            if not numerator or not denominator:
                return None
            denominator_value = Fraction(Decimal(denominator))
            if denominator_value == 0:
                return None
            return Fraction(Decimal(numerator)) / denominator_value
        return Fraction(Decimal(text))
    except (InvalidOperation, ValueError, ZeroDivisionError, ArithmeticError):
        return None


def parse_expected_open_answer(answer: Any) -> dict[str, Any] | None:
    """Accept only single numeric answers or one variable relation to a number."""
    text = html.unescape(str(answer or "")).strip().translate(ARABIC_DIGITS)
    text = text.replace("\u200e", "").replace("\u200f", "").strip()
    text = re.sub(r"[°٪%،,]\s*$", "", text).strip()

    relation = re.fullmatch(
        rf"\s*([{VARIABLES}])\s*(>=|<=|≥|≤|=|>|<)\s*"
        r"([-+]?\d+(?:[.,]\d+)?(?:\s*/\s*[-+]?\d+(?:[.,]\d+)?)?)\s*",
        text,
    )
    if relation:
        value = parse_fraction(relation.group(3))
        if value is None:
            return None
        operator = relation.group(2)
        operator = {">=": "≥", "<=": "≤"}.get(operator, operator)
        return {
            "kind": "relation",
            "variable": relation.group(1),
            "operator": operator,
            "value": value,
        }

    numeric = re.fullmatch(
        r"\s*([-+]?\d+(?:[.,]\d+)?(?:\s*/\s*[-+]?\d+(?:[.,]\d+)?)?)\s*",
        text,
    )
    if numeric:
        value = parse_fraction(numeric.group(1))
        if value is not None:
            return {"kind": "number", "value": value}
    return None


def is_open_answer_row(row: dict[str, Any]) -> bool:
    options = row.get("options")
    return (
        isinstance(options, list)
        and len(options) == 0
        and bool(str(row.get("question_text") or "").strip())
        and bool(str(row.get("stored_answer") or "").strip())
        and not bool(row.get("incomplete"))
        and row.get("subcategory") in {"algebra", "arithmetic"}
        and parse_expected_open_answer(row.get("stored_answer")) is not None
    )


def build_open_answer_sample(
    questions: list[dict[str, Any]],
    pages: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {
        "algebra": [],
        "arithmetic_with_explanation": [],
        "arithmetic_without_explanation": [],
    }
    for row in questions:
        page = pages.get(row.get("source_page_id"))
        if not page or page.get("source_code") != "einstein" or not is_open_answer_row(row):
            continue
        item = dict(row)
        item["_source"] = "einstein"
        item["_expected_open"] = parse_expected_open_answer(row.get("stored_answer"))
        if item.get("subcategory") == "algebra":
            groups["algebra"].append(item)
        elif str(item.get("explanation") or "").strip():
            groups["arithmetic_with_explanation"].append(item)
        else:
            groups["arithmetic_without_explanation"].append(item)

    # Evaluate every eligible record, not a fixed-size sample. Eligibility
    # requires a parseable stored answer and a complete empty-options record.
    sample = (
        groups["algebra"]
        + groups["arithmetic_with_explanation"]
        + groups["arithmetic_without_explanation"]
    )
    sample.sort(key=lambda row: int(row["id"]))
    if not sample:
        raise RuntimeError("No eligible open-answer records were found")
    return sample


def make_open_answer_prompt(row: dict[str, Any]) -> str:
    question = str(row.get("question_text") or "").strip()
    return (
        "أنت مساعد متخصص في أسئلة اختبار القدرات السعودي. "
        "هذا سؤال كمي بإجابة مفتوحة ولا توجد له خيارات متعددة.\n"
        "حل السؤال من المعطيات، ولا تخترع خيارات. اكتب الناتج النهائي أولاً "
        "في سطر مستقل بالصيغة: الإجابة النهائية: [الناتج]. "
        "بعدها اشرح باختصار كيف وصلت إليه. إذا كانت المعطيات ناقصة أو ملتبسة "
        "فاذكر ذلك ولا تخمّن.\n\n"
        f"السؤال:\n{question}"
    )


def extract_response_value(
    response: str,
    expected: dict[str, Any],
) -> Fraction | tuple[str, str, Fraction] | None:
    """Extract the explicit final answer before scanning any explanation."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(response or "")))
    text = text.replace("\u200e", " ").replace("\u200f", " ")
    text = text.translate(ARABIC_DIGITS)
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return None

    # Accept common answer labels, including a recurring malformed variant
    # seen in live output ("الجمعة النهائية") before its numeric answer.
    answer_markers = list(re.finditer(
        r"(?:الإجابة|الاجابة|الجمعة|الجواب)\s*"
        r"(?:(?:النهائية|النهائي)\s*)?[:：=]\s*",
        text,
    ))
    result_markers = list(re.finditer(
        r"(?:الناتج|النتيجة)\s*"
        r"(?:(?:النهائية|النهائي)\s*)?[:：=]\s*",
        text,
    ))
    # The prompt asks for the final answer first. Prefer that explicit answer
    # marker; a later "الناتج =" can be an intermediate calculation.
    preferred_marker = (
        answer_markers[0] if answer_markers
        else result_markers[0] if result_markers
        else None
    )
    if preferred_marker:
        search_region = text[preferred_marker.end():].splitlines()[0]
        explanation_marker = re.search(
            r"\s+(?:الشرح|شرح|التفسير|التوضيح|السبب|"
            r"طريقة\s+الحل|الحل|خطوات\s+الحل)\s*[:：]",
            search_region,
        )
        if explanation_marker:
            search_region = search_region[:explanation_marker.start()]
        search_region = search_region.strip()
    else:
        # No explicit answer label: retain the conservative last-line fallback.
        search_region = "\n".join(
            line for line in text.splitlines() if line.strip()
        )[-300:]

    if expected["kind"] == "relation":
        variable = re.escape(expected["variable"])
        relation_pattern = re.compile(
            rf"{variable}\s*(>=|<=|≥|≤|=|>|<)\s*"
            r"([-+]?\d+(?:[.,]\d+)?(?:\s*/\s*[-+]?\d+(?:[.,]\d+)?)?)"
        )
        relation_source = search_region if answer_markers else text
        matches = list(relation_pattern.finditer(relation_source))
        if matches:
            match = matches[-1]
            value = parse_fraction(match.group(2))
            operator = {">=": "≥", "<=": "≤"}.get(match.group(1), match.group(1))
            if value is not None:
                return (expected["variable"], operator, value)
        if expected["operator"] == "=":
            numeric_candidates = list(VALUE_RE.finditer(search_region))
            if numeric_candidates:
                value = parse_fraction(numeric_candidates[0].group(0))
                if value is not None:
                    return (expected["variable"], "=", value)

    candidates = list(VALUE_RE.finditer(search_region))
    if not candidates and not answer_markers:
        candidates = list(VALUE_RE.finditer(text))
    if not candidates:
        return None

    # The first value after an explicit answer marker is the answer. Later
    # numbers belong to method steps and must not override it.
    selected = candidates[0] if answer_markers else candidates[-1]
    return parse_fraction(selected.group(0))

def classify_open_answer(response: str, expected: dict[str, Any]) -> str:
    actual = extract_response_value(response, expected)
    if actual is None:
        return "unclear"
    if expected["kind"] == "number":
        return "correct" if isinstance(actual, Fraction) and actual == expected["value"] else "wrong"
    if not isinstance(actual, tuple):
        return "unclear"
    expected_relation = (
        expected["variable"],
        expected["operator"],
        expected["value"],
    )
    return "correct" if actual == expected_relation else "wrong"


def main() -> int:
    if os.environ.get("GEMINI_FREE_TIER_CONFIRMED", "").strip().lower() != "true":
        print("STOP: free-tier authorization is not confirmed; no API request was made.")
        return 3
    url = os.environ.get("SUPABASE_URL", "").strip()
    secret = os.environ.get("SUPABASE_SECRET", "").strip()
    if not url or not secret or not (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEYS")
    ):
        print("STOP: required API credentials are unavailable.")
        return 2

    client = create_client(url, secret)
    ask_gemini, model, key_count = load_exact_bot_functions()
    print(f"Open-answer evaluation: model={model}; distinct Gemini keys={key_count}")
    print("Read-only mode: SELECT/RPC/Storage download only; no Telegram; no writes.")

    page_rows = fetch_all(
        client,
        "source_pages",
        "id,source_code,scan_page,image_storage_path,audit_status",
        lambda query: query.eq("source_code", "einstein"),
    )
    pages = {int(row["id"]): row for row in page_rows if row.get("id") is not None}
    questions = fetch_all(
        client,
        "questions",
        "id,question_text,options,stored_answer,explanation,subcategory,needs_image,"
        "incomplete,incomplete_reason,source_page_id,section_id,question_order,item_kind",
    )
    sample = build_open_answer_sample(questions, pages)

    stats = {
        name: {"n": 0, "correct": 0, "wrong": 0, "unclear": 0, "errors": 0}
        for name in ("algebra", "arithmetic_with_explanation", "arithmetic_without_explanation")
    }
    all_rows: list[dict[str, Any]] = []
    for index, row in enumerate(sample, start=1):
        group = (
            "algebra"
            if row.get("subcategory") == "algebra"
            else "arithmetic_with_explanation"
            if str(row.get("explanation") or "").strip()
            else "arithmetic_without_explanation"
        )
        stat = stats[group]
        stat["n"] += 1
        question_text = str(row.get("question_text") or "").strip()
        prompt = make_open_answer_prompt(row)
        started = time.perf_counter()
        try:
            similar = search_source_questions(client, question_text, match_count=5)
            knowledge = (
                search_source_knowledge(client, question_text)
                if should_retrieve_quantitative_knowledge(question_text, similar)
                else []
            )
            context_rows = list(similar) + knowledge
            page = pages.get(row.get("source_page_id")) or {}
            image_row = (
                dict(page)
                if page.get("image_storage_path")
                and (row.get("needs_image") or requires_source_page_image(row, "einstein"))
                else None
            )
            if image_row:
                image_row["source_code"] = "einstein"
                image_row["needs_image"] = True
            image_rows = ([image_row] if image_row else []) + list(similar)
            source_images = load_source_images(client, image_rows)
            answer = ask_gemini(
                prompt,
                similar_questions=context_rows,
                source_images=source_images,
                allow_deterministic=False,
            )
            actual = extract_response_value(answer, row["_expected_open"])
            status = (
                "model_error"
                if normalize(answer).startswith(normalize("عذراً"))
                else classify_open_answer(answer, row["_expected_open"])
            )
            if status in stat:
                stat[status] += 1
            else:
                stat["errors"] += 1
            result = {
                "id": int(row["id"]),
                "subcategory": row.get("subcategory"),
                "group": group,
                "expected": str(row.get("stored_answer") or ""),
                "status": status,
                "parsed": repr(actual),
                "rag_hit": any(int(item.get("id") or -1) == int(row["id"]) for item in similar),
                "context_rows": len(context_rows),
                "images": len(source_images),
                "latency": round(time.perf_counter() - started, 2),
                "preview": (
                    re.sub(r"\s+", " ", str(answer))[:100]
                    + " ... [END] "
                    + re.sub(r"\s+", " ", str(answer))[-140:]
                    if status != "correct" else ""
                ),
            }
        except Exception as exc:
            stat["errors"] += 1
            result = {
                "id": int(row["id"]),
                "subcategory": row.get("subcategory"),
                "group": group,
                "expected": str(row.get("stored_answer") or ""),
                "status": "exception_" + type(exc).__name__,
                "parsed": "exception",
                "rag_hit": False,
                "context_rows": 0,
                "images": 0,
                "latency": round(time.perf_counter() - started, 2),
                "preview": "",
            }
        all_rows.append(result)
        print(
            f"{index:02d}/{len(sample):02d} einstein#{result['id']} group={group} "
            f"status={result['status']} rag_hit={int(result['rag_hit'])} "
            f"context={result['context_rows']} images={result['images']} "
            f"latency={result['latency']}s"
            + (f" parsed={result.get('parsed', '?')} preview={result['preview']}" if result["status"] != "correct" else "")
        )
        if index < len(sample):
            time.sleep(PAUSE_SECONDS)

    print("\n=== OPEN-ANSWER EVALUATION ===")
    for group, stat in stats.items():
        print(
            f"{group}: n={stat['n']} correct={stat['correct']} "
            f"wrong={stat['wrong']} unclear={stat['unclear']} errors={stat['errors']}"
        )
    totals = {
        key: sum(item[key] for item in stats.values())
        for key in ("n", "correct", "wrong", "unclear", "errors")
    }
    print("TOTAL", totals)
    print("Non-correct IDs only:")
    for result in all_rows:
        if result["status"] != "correct":
            print(
                f"- einstein#{result['id']}: {result['status']} "
                f"expected={result['expected']}"
            )
    return 1 if totals["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

# Trigger full eligible open-answer evaluation after queue cleanup.
