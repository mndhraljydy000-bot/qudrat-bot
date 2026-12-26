#!/usr/bin/env python3
"""Isolated live Gemini evaluation using the bot's real RAG path.
Latest parser regression checks are included in this branch.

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

# Direct execution sets sys.path[0] to scripts/, not the repository root.
# Add the repository root before importing the bot's top-level modules.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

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
from quantitative_verifier import solve_simple_numeric_comparison

SOURCES = ("einstein", "muaser", "ihab_verbal")

# The previously flagged source-key conflicts (641, 872, 2187) were
# checked and corrected in the database; no known conflicts remain in this
# fixed live-evaluation sample.
KNOWN_SOURCE_KEY_CONFLICTS = {}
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


def normalize_option_text(value: Any) -> str:
    """Normalize an option body after removing a leading embedded option label."""
    text = str(value or "").strip()
    text = re.sub(
        r"^\s*(?:[أإآاابجدد]|[A-Da-d])\s*[).:：\-]?\s+",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    return normalize(text)


def normalize_choice_match(value: Any) -> str:
    """Normalize option text consistently while preserving math operators."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("\u200e", " ").replace("\u200f", " ")
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = text.replace("×", "*").replace("✕", "*").replace("÷", "/")
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    normalized = []
    for char in text:
        if unicodedata.category(char) in {"Mn", "Me"} or char == "ـ":
            continue
        if char in "أإآٱ":
            char = "ا"
        elif char == "ى":
            char = "ي"
        normalized.append(char)
    text = "".join(normalized).strip()

    # Remove a leading option label only when followed by whitespace.
    labels = set("أإآاابجددABCDabcd")
    if text and text[0] in labels:
        remainder = text[1:]
        while remainder.startswith((")", ".", ":", "：", "-")):
            remainder = remainder[1:]
        if remainder and remainder[0].isspace():
            text = remainder.lstrip()

    tokens = []
    current = []

    def flush():
        if current:
            tokens.append("".join(current))
            current.clear()

    for char in text:
        if char.isalnum() or ("\u0600" <= char <= "\u06ff" and unicodedata.category(char).startswith("L")):
            current.append(char)
        elif char in "+-*/^=":
            flush()
            tokens.append(char)
        else:
            flush()
    flush()
    return " ".join(tokens)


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


def make_prompt(
    row: dict[str, Any],
    passages: dict[int, dict[str, Any]],
    passages_by_page: dict[int, list[dict[str, Any]]] | None = None,
) -> str:
    """Build the question as a student would see it, including its page passage.

    Older verbal imports often leave questions.passage_id NULL even when the
    passage is present in passages.source_page_id. Use the page link for
    reading-comprehension questions without changing any database relationship.
    """
    parts = []
    passage_rows: list[dict[str, Any]] = []
    if row.get("subcategory") == "reading_comprehension":
        passage_rows = list((passages_by_page or {}).get(row.get("source_page_id"), []))
    if not passage_rows and row.get("passage_id") is not None:
        passage = passages.get(row.get("passage_id"))
        if passage:
            passage_rows = [passage]

    seen_passage_text = set()
    for passage in passage_rows:
        text = str(passage.get("passage_text") or "").strip()
        if not text or text in seen_passage_text:
            continue
        seen_passage_text.add(text)
        title = str(passage.get("title") or "").strip()
        parts.append((f"القطعة ({title}):\n" if title else "القطعة:\n") + text)

    parts.append("السؤال:\n" + str(row["question_text"]).strip())
    parts.append("الخيارات:")
    for index, option in enumerate(options_of(row.get("options"))):
        parts.append(f"{LETTERS[index] if index < 4 else index + 1}) {option}")
    parts.append("أجب عن السؤال واختر الإجابة الصحيحة مع شرح مختصر.")
    return "\n\n".join(parts)



def make_retrieval_query(row: dict[str, Any]) -> str:
    """Return only the student's actual stem and choices for source retrieval.

    The model-facing prompt adds headings and instructions. Sending those
    wrappers to full-text search can suppress exact verbal matches, especially
    when a generic heading such as "اختر المفردة الشاذة" dominates the query.
    """
    question = html.unescape(str(row.get("question_text") or "")).strip()
    choices = []
    seen = set()
    for option in options_of(row.get("options")):
        value = re.sub(
            r"^\s*(?:[أإآاابجدد]|[A-Da-d])(?:\s*[).:：\-]\s*|\s+)",
            "",
            html.unescape(str(option or "")).strip(),
            count=1,
            flags=re.IGNORECASE,
        )
        value = re.sub(r"\s+", " ", value).strip()
        key = normalize(value)
        if value and key and key not in seen:
            seen.add(key)
            choices.append(value)
    return " ".join([question, *choices]).strip()


_ANSWER_LABEL_RE = re.compile(
    r"(?:"
    r"(?:الإجابة|الاجابة|الجواب)\s*(?:(?:الصحيحة?|النهائية?)\s*)?"
    r"(?:(?:هي|هو|تكون)\s*)?(?:[:=]\s*)?"
    r"(?:(?:الخيار|الاختيار)\s*)?"
    r"[«\"'(\\[]?\s*(?P<arabic>[أإآاابجدد])"
    r"(?=$|[\s)\]،,.:؛»\"'\-–—])"
    r"|(?:correct\s+answer|answer)\s*(?:is\s*)?(?:option\s*)?"
    r"(?P<english>[A-Da-d])(?=$|[\s).,:;!?])"
    r"|(?:الخيار|الاختيار)\s*(?:الصحيح|الصحيحة|النهائي|النهائية)\s*"
    r"(?:(?:هو|هي)\s*)?[:=]?\s*[«\"'(\\[]?\s*(?P<option_label>[أإآاابجدد]|[A-Da-d])"
    r"(?=$|[\s)\]،,.:؛»\"'\-–—])"
    r")",
    re.IGNORECASE,
)


def _label_to_index(value: str) -> int | None:
    label = str(value or "").strip()
    if label in ARABIC_LETTERS:
        return ARABIC_LETTERS[label]
    return ENGLISH_LETTERS.get(label.upper())


def requires_source_page_image(
    row: dict[str, Any],
    source_code: str | None = None,
) -> bool:
    """Identify questions that need their own source-page image in evaluation.

    Einstein geometry rows historically do not set needs_image, while the real
    bot still loads their source page. Mirror that production behavior here.
    """
    if bool(row.get("needs_image")):
        return True
    if source_code == "einstein" and row.get("subcategory") == "geometry":
        return True
    question = str(row.get("question_text") or "")
    markers = (
        "من الرسم", "حسب الرسم", "على الرسم", "من الشكل", "في الشكل",
        "الشكل المقابل", "الرسم المقابل", "الجزء المظلل", "مساحة المظلل",
        "مساحة الجزء المظلل", "أوجد طول س ص", "اوجد طول س ص",
    )
    return any(marker in question for marker in markers)


def detect_answer(answer: str, options: list[str]) -> int | None:
    """Return an answer only when the response states one unambiguously.

    Answer declarations and the contextual-error marker are accepted. Option
    names merely mentioned in the explanation are deliberately not treated as
    the selected answer.
    """
    original = str(answer or "")
    plain = html.unescape(re.sub(r"<[^>]+>", " ", original))
    plain = plain.replace("\u200e", " ").replace("\u200f", " ")
    # Remove common Markdown emphasis/code fences without removing spaced
    # mathematical multiplication operators.
    plain = plain.replace(chr(96) * 3, " ")
    plain = re.sub(
        r"(?<!\w)(?:\*{1,2}|_{1,2}|~{1,2})(?=\S)|"
        r"(?<=\S)(?:\*{1,2}|_{1,2}|~{1,2})(?!\w)",
        "",
        plain,
    )
    plain = plain.replace(chr(96), "")
    plain = re.sub(r"(?m)^\s{0,3}>\s?", "", plain)
    plain = re.sub(r"[ \t\r]+", " ", plain)
    plain = re.sub(r"\n{3,}", "\n\n", plain).strip()
    if not plain:
        return None

    def match_option_prefix(candidate: str) -> int | None:
        """Match an option only at the start of a declared answer phrase."""
        normalized_candidate = normalize_choice_match(candidate)
        if not normalized_candidate:
            return None
        matches = []
        for index, option in enumerate(options):
            value = normalize_choice_match(option)
            glued_explanation = (
                normalized_candidate.startswith(value)
                and len(normalized_candidate) > len(value)
                and re.match(
                    r"^(?:مساحة|لان|حيث|اذن|لذلك|وبالتالي|وذلك|السبب|الشرح|الحل|نحسب)(?:\s|$)",
                    normalized_candidate[len(value):],
                )
            )
            if value and (
                normalized_candidate == value
                or normalized_candidate.startswith(value + " ")
                or glued_explanation
            ):
                matches.append((len(value), index))
        if not matches:
            return None
        longest = max(length for length, _ in matches)
        indexes = {index for length, index in matches if length == longest}
        return next(iter(indexes)) if len(indexes) == 1 else None

    def before_explanation(value: str) -> str:
        marker = re.search(
            r"\s+(?:[-–—]\s*)?(?:الشرح|شرح(?:\s+الخيارات)?|شرح\s+الاختيارات|التفسير|التوضيح|السبب|العلاقة|خطوات الحل)\s*[:：]",
            value,
            re.IGNORECASE,
        )
        return value[:marker.start()].strip() if marker else value.strip()

    # Some replies explicitly name the erroneous word in contextual-error
    # questions, then explain its replacement: "الخطأ السياقي: النور
    # التصحيح: الظلام". Match only the word before the correction marker.
    contextual = re.search(
        r"(?:الخطأ\s+السياقي(?:\s+في\s+كلمة)?|الكلمة\s+(?:التي\s+تكسر\s+المعنى|الخاطئة|الخطأ|غير\s+المناسبة)|"
        r"المفردة\s+(?:الخاطئة|الشاذة))\s*(?:(?:هو|هي)\s*)?[:：\-]?\s*"
        r"(?P<choice>.+?)"
        r"(?=\s+و?(?:التصحيح|الصواب|الشرح|التفسير|السبب)(?:\s*[:：]|\s+(?:هو|هي)\b)|[.\n!?؟؛]|$)",
        plain,
        re.IGNORECASE,
    )
    if contextual:
        # Contextual-error wording can be followed by a full sentence that
        # starts with an option word (e.g. "الإنسان الذي..."). Accept only
        # an exact named option here, not a sentence-prefix coincidence.
        contextual_choice = normalize(contextual.group("choice"))
        contextual_matches = [
            index for index, option in enumerate(options)
            if contextual_choice and contextual_choice == normalize(option)
        ]
        if len(contextual_matches) == 1:
            return contextual_matches[0]

    # In odd-one-out explanations, the model may print a conflicting leading
    # letter but explicitly name the odd word later, e.g. "أ) نشاط ... والشاذة
    # هي اقتدار". The named word is more informative than that first label.
    odd_one_out = re.search(
        r"(?:المفردة\s+(?:الشاذة|المختلفة)|الكلمة\s+(?:الشاذة|المختلفة)|"
        r"الشاذة|المختلفة|غير\s+المنتمية)\s*"
        r"(?:(?:هي|هو)\s*)?[:：\-]?\s*"
        r"(?P<choice>.+?)"
        r"(?=[،,؛;.!؟?\n)\]]|$)",
        plain,
        re.IGNORECASE,
    )
    if odd_one_out:
        detected = match_option_prefix(odd_one_out.group("choice"))
        if detected is not None:
            return detected

    # Otherwise prefer a direct answer label. If the response also names an
    # option immediately after the letter, reject a letter/text contradiction.
    explicit = list(_ANSWER_LABEL_RE.finditer(plain))
    if explicit:
        match = explicit[-1]
        label = (
            match.group("arabic")
            or match.group("english")
            or match.group("option_label")
        )
        detected = _label_to_index(label)
        if detected is not None:
            stated_option = plain[match.end():]
            stated_option = re.sub(r"^[\s)）\]»:'""\-–—]+", "", stated_option)
            stated_option = before_explanation(stated_option)
            text_index = match_option_prefix(stated_option)
            if text_index is not None and text_index != detected:
                return None
            return detected

    # In option-by-option explanations, trust a uniquely marked "(يطابق)"
    # only when its label and the named option text agree. "(لا يطابق)" is
    # deliberately excluded by this exact marker.
    matching_options = []
    for match in re.finditer(
        r"(?<![\w])(?P<label>[أإآاابجدد]|[A-Da-d])\s*[).:：\-]\s*"
        r"(?P<choice>(?:(?!\s+[أإآاابجدد]\s*[).:：\-]).)+?)\s*[\(（]\s*يطابق\s*[\)）]",
        plain,
        re.IGNORECASE,
    ):
        label_index = _label_to_index(match.group("label"))
        text_index = match_option_prefix(match.group("choice"))
        if label_index is not None and text_index == label_index:
            matching_options.append(label_index)
    if len(set(matching_options)) == 1:
        return matching_options[0]

    answer_region = before_explanation(plain)

    # Accept a standalone labelled option even when a short heading comes
    # before it, but require the letter and option text to identify the same
    # choice. A conflict such as "ج) المياه" must remain unclear.
    labelled_pairs = []
    for match in re.finditer(
        r"(?<![\w])(?P<label>[أإآاابجدد]|[A-Da-d])\s*[).:：\-]\s*(?P<choice>.+)",
        answer_region,
        re.IGNORECASE,
    ):
        label_index = _label_to_index(match.group("label"))
        text_index = match_option_prefix(match.group("choice"))
        if label_index is not None and text_index is not None:
            labelled_pairs.append((label_index, text_index))
    if labelled_pairs:
        if len(labelled_pairs) == 1:
            label_index, text_index = labelled_pairs[0]
            return label_index if label_index == text_index else None
        # Several labelled options without an explicit final-answer marker
        # do not identify which one was selected.
        return None

    # Parenthesized labels are accepted only when attached to an explicit
    # answer/result marker, not when they occur in arbitrary explanation text.
    marked_parentheses = list(re.finditer(
        r"(?:الإجابة|الجواب|النتيجة|الناتج|∴)\s*"
        r"[^.!؟؛\n]{0,60}?[（(\[]\s*"
        r"(?P<label>[أإآاابجدد]|[A-Da-d])\s*[）)\]]",
        plain,
        re.IGNORECASE,
    ))
    if marked_parentheses:
        detected = _label_to_index(marked_parentheses[-1].group("label"))
        if detected is not None:
            return detected

    # Accept a numeric/text option followed by its label only when both map
    # to the same option, e.g. "120 (د)".
    normalized_plain = normalize(plain)
    numbered_label_matches = set()
    for index, option in enumerate(options):
        value = normalize_option_text(option)
        if not value:
            continue
        match = re.match(
            rf"^{re.escape(value)}\s+([أإآاابجدد]|[A-Da-d])(?:\s|$)",
            normalized_plain,
            re.IGNORECASE,
        )
        if match and _label_to_index(match.group(1)) == index:
            numbered_label_matches.add(index)
    if len(numbered_label_matches) == 1:
        return next(iter(numbered_label_matches))

    # A response beginning with a labelled answer is unambiguous; a letter
    # appearing later in the explanation is not.
    leading = re.match(r"^\s*([أإآاابجدد]|[A-Da-d])\s*[).:-]", plain)
    if leading:
        return _label_to_index(leading.group(1))

    # Preserve ordinal answer wording such as "الناتج النهائي هو الخيار الثالث".
    ordinal = re.search(
        r"(?:الناتج\s+النهائي|النتيجة\s+النهائية|الإجابة|الجواب)\s*"
        r"(?:(?:الصحيحة?|النهائية?|هو|هي)\s*)?"
        r"(?:الخيار|الاختيار)\s*"
        r"(?P<ordinal>الأول|الاول|الأولى|الثاني|الثانية|الثالث|الثالثة|الرابع|الرابعة|[1-4])",
        plain,
        re.IGNORECASE,
    )
    if ordinal:
        ordinal_index = {
            "الأول": 0, "الاول": 0, "الأولى": 0,
            "الثاني": 1, "الثانية": 1,
            "الثالث": 2, "الثالثة": 2,
            "الرابع": 3, "الرابعة": 3,
            "1": 0, "2": 1, "3": 2, "4": 3,
        }.get(ordinal.group("ordinal"))
        if ordinal_index is not None and ordinal_index < len(options):
            return ordinal_index

    # Match option text only when it follows an explicit answer marker or
    # begins the response. Never search the explanation tail for option words.
    text_markers = list(re.finditer(
        r"(?:الإجابة|الجواب)\s*(?:(?:الصحيحة?|النهائية?)\s*)?"
        r"(?:(?:هي|هو|تكون)\s*)?(?:[:=]\s*)?",
        plain,
        re.IGNORECASE,
    ))
    for marker in reversed(text_markers):
        candidate = before_explanation(plain[marker.end():])
        detected = match_option_prefix(candidate)
        if detected is not None:
            return detected

    return match_option_prefix(before_explanation(plain))



def load_exact_bot_functions():
    tree = ast.parse(Path("bot.py").read_text(encoding="utf-8"), filename="bot.py")
    wanted = {"GeminiTemporarilyUnavailable", "fix_bidi", "generate_gemini_content", "ask_gemini"}
    selected = [node for node in tree.body if getattr(node, "name", None) in wanted]
    if {getattr(node, "name", None) for node in selected} != wanted:
        raise RuntimeError("Could not isolate the Gemini implementation from bot.py")
    model = "gemini-3.5-flash-lite"
    fallback = model
    pool = GeminiKeyPool.from_environment()
    namespace = {
        "__builtins__": __builtins__, "os": os, "re": re, "time": time,
        "base64": __import__("base64"), "genai": genai, "types": types, "errors": errors,
        "GEMINI_KEY_POOL": pool, "GEMINI_MODEL": model, "GEMINI_FALLBACK_MODEL": fallback,
        "generate_with_model_fallback": generate_with_model_fallback,
        "build_source_context": build_source_context,
        "sanitize_telegram_html": sanitize_telegram_html,
        "solve_simple_numeric_comparison": solve_simple_numeric_comparison,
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
    passages_by_page: dict[int, list[dict[str, Any]]] = {}
    for passage in passages_rows:
        page_id = passage.get("source_page_id")
        if page_id is not None and passage.get("passage_text"):
            passages_by_page.setdefault(int(page_id), []).append(passage)
    sample = build_sample(questions, pages)

    stats = {
        source: {"n": 0, "correct": 0, "wrong": 0, "unclear": 0,
                 "gold_key_review": 0, "errors": 0, "rag_hits": 0, "images": 0,
                 "deterministic": 0, "gemini": 0}
        for source in SOURCES
    }
    results = []

    for index, row in enumerate(sample, start=1):
        source = row["_source"]
        stat = stats[source]
        stat["n"] += 1
        expected = expected_index(row)
        user_text = make_prompt(row, passages, passages_by_page)
        retrieval_text = make_retrieval_query(row)
        started = time.perf_counter()
        try:
            analogy = search_verbal_analogy_evidence(client, user_text)
            if analogy and analogy.get("rows"):
                similar = []
            else:
                similar = search_source_questions(client, retrieval_text, match_count=5)
            knowledge = (
                search_source_knowledge(client, retrieval_text)
                if not (analogy and analogy.get("rows"))
                and should_retrieve_quantitative_knowledge(retrieval_text, similar)
                else []
            )
            context_rows = list(similar) + knowledge
            image_rows = analogy.get("exact_rows", []) if analogy else similar
            exact_page = pages.get(row.get("source_page_id"))
            exact_image_row = None
            if (
                source in {"einstein", "muaser"}
                and exact_page
                and exact_page.get("image_storage_path")
                and requires_source_page_image(row, source)
            ):
                exact_image_row = dict(exact_page)
                exact_image_row["source_code"] = source
                # Local evaluation hint only; this does not modify Supabase.
                exact_image_row["needs_image"] = True
            prioritized_image_rows = (
                [exact_image_row] + list(image_rows or [])
                if exact_image_row else image_rows
            )
            source_images = load_source_images(client, prioritized_image_rows)
            exact_source_image = bool(
                exact_page
                and exact_page.get("image_storage_path")
                and any(
                    item.get("path") == exact_page.get("image_storage_path")
                    for item in source_images
                )
            )
            same_page_passages = len(passages_by_page.get(row.get("source_page_id"), []))
            rag_hit = any(
                int(item.get("id") or -1) == int(row["id"])
                for item in ((analogy or {}).get("exact_rows", []) + (similar or []))
                if isinstance(item, dict)
            )
            stat["rag_hits"] += int(rag_hit)
            stat["images"] += int(bool(source_images))

            allow_deterministic = (
                not bool(row.get("needs_image"))
                and not requires_source_page_image(row)
            )
            deterministic_response = (
                solve_simple_numeric_comparison(user_text)
                if allow_deterministic else None
            )
            method = "deterministic" if deterministic_response else "gemini"
            stat[method] += 1
            response = ask_gemini(
                user_text,
                similar_questions=context_rows,
                source_images=source_images,
                verbal_evidence_context=build_verbal_analogy_context(analogy),
                allow_deterministic=allow_deterministic,
            )
            predicted = detect_answer(response, options_of(row.get("options")))
            if normalize(response).startswith(normalize("عذراً")):
                status = "model_error"
                stat["errors"] += 1
            elif (source, int(row["id"])) in KNOWN_SOURCE_KEY_CONFLICTS:
                status = "gold_key_review"
                stat["gold_key_review"] += 1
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
                "source_images": len(source_images), "exact_source_image": exact_source_image,
                "same_page_passages": same_page_passages, "method": method,
                "latency_seconds": round(elapsed, 2),
                "response_preview": (
                    (
                        lambda preview: preview[:90] + " ... [END] " + preview[-130:]
                    )(
                        re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(response or "")))).strip()
                    )
                    if status != "correct" else ""
                ),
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
            f"exact_image={int(result.get('exact_source_image', False))} "
            f"page_passages={result.get('same_page_passages', 0)} "
            f"method={result.get('method', 'gemini')} "
            f"status={result['status']} latency={result['latency_seconds']}s"
            + (f" preview={result.get('response_preview','')}" if result["status"] != "correct" else "")
        )
        if index < len(sample):
            time.sleep(PAUSE_SECONDS)

    correct = sum(item["correct"] for item in stats.values())
    wrong = sum(item["wrong"] for item in stats.values())
    unclear = sum(item["unclear"] for item in stats.values())
    gold_key_review_total = sum(item["gold_key_review"] for item in stats.values())
    errors_total = sum(item["errors"] for item in stats.values())
    print("\n=== LIVE GEMINI EVALUATION ===")
    print(
        f"tested={len(results)} correct={correct} wrong={wrong} unclear={unclear} "
        f"gold_key_review={gold_key_review_total} errors={errors_total}"
    )
    for source in SOURCES:
        item = stats[source]
        print(
            f"{source}: n={item['n']} correct={item['correct']} wrong={item['wrong']} "
            f"unclear={item['unclear']} gold_key_review={item['gold_key_review']} "
            f"rag_hits={item['rag_hits']} images={item['images']} "
            f"deterministic={item['deterministic']} gemini={item['gemini']}"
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
            out.write(
                f"- Correct: **{correct}**; wrong: **{wrong}**; unclear: **{unclear}**; "
                f"gold-key review: **{gold_key_review_total}**; errors: **{errors_total}**\n\n"
            )
            out.write("| Source | Tested | Correct | Wrong | Unclear | Gold-key review | RAG exact hits | Source images |\n")
            out.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for source in SOURCES:
                item = stats[source]
                out.write(
                    f"| {source} | {item['n']} | {item['correct']} | {item['wrong']} | "
                    f"{item['unclear']} | {item['gold_key_review']} | {item['rag_hits']} | {item['images']} |\n"
                )
            out.write("\n## Non-correct record IDs\n\n")
            for item in non_correct:
                out.write(
                    f"- {item['source']}#{item['id']}: {item['status']} "
                    f"(expected {item['expected']}, detected {item['predicted']})\n"
                )
            out.write(
                "\nOnly a short preview of non-correct responses is included for debugging; credentials are never logged.\n"
            )

    return 1 if errors_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
