"""Question-type routing and same-type example selection for Qudrat retrieval.

This module deliberately uses conservative, explainable rules. It does not try to
claim semantic similarity when the source index only provides lexical matches.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional

from quantitative_verifier import is_quantitative_question
from verbal_knowledge import is_verbal_analogy_question


_OPTION_LINE_RE = re.compile(
    r"^\s*(?:أ|إ|آ|ا|ب|ج|د|هـ|ه|و)\s*[).:：\-]\s*(.*?)\s*$"
)
_READING_MARKERS = (
    "من النص", "في النص", "يفهم من", "نفهم من", "يستدل من", "نستدل من",
    "يدل النص", "النص يتحدث", "القطعة", "فهم المقروء", "استيعاب المقروء",
    "استيعاب مقروء", "قراءة القطعة", "بحسب النص",
    "وفقا للنص", "وفق النص", "حسب النص", "حسب القطعة", "ماذا نستنتج",
    "علاقة جملة", "علاقة العبارة", "بما قبلها", "بما بعدها",
    "الضمير في", "تعود على", "في الفقرة", "من الفقرة", "من الفقرات", "الفقرة الأخيرة",
    "المقصود في جملة", "ما الدليل على", "تدل القطعة", "أسلوب النص",
    "ما النتائج المترتبة",
)
_COMPLETION_MARKERS = (
    "اكمل", "أكمل", "اكمال الجملة", "إكمال الجملة", "املأ الفراغ",
    "أكمل العبارة", "اكمل العبارة", "استكمل الجملة",
)
_CONTEXT_ERROR_MARKERS = (
    "الخطأ السياقي", "الخطأ في السياق", "الكلمة الخاطئة",
    "الكلمة غير المناسبة", "الكلمة التي لا تناسب", "تخل بالمعنى",
)
_VOCABULARY_MARKERS = (
    "مرادف", "مرادفات", "مضاد", "مضادات", "عكس كلمة", "ضد كلمة",
    "معنى كلمة", "معنى المفردة", "نستبدل بها كلمة", "يمكن أن نستبدل",
    "بديل كلمة", "الكلمة الأقرب معنى", "أقرب معنى", "المقصود بكلمة",
    "معنى (", "معنى(", "كلمة (", "كلمة(",
)
_ODD_ONE_OUT_MARKERS = (
    "المفردة الشاذة", "الكلمة الشاذة", "المختلفة عن", "اختر المختلف",
    "الكلمة المختلفة", "اي الاتي مختلف", "اي مما يلي مختلف",
    "الباقي خاص", "الباقي مختلف",
    "لا تنتمي", "لا تشاركهم المعنى", "لا تشاركها المعنى",
    "لا يشاركهم المعنى", "لا يشاركها المعنى", "ليس من المجموعة", "العنصر الشاذ",
)
_GEOMETRY_MARKERS = (
    "مثلث", "مثلثان", "تشابه", "متشابه", "زاوية", "زوايا", "ضلع",
    "دائرة", "مساحة", "محيط الدائرة", "محيط دائرة", "محيط المستطيل",
    "محيط مستطيل", "محيط المربع", "محيط مربع", "محيط المثلث", "محيط مثلث",
    "مستطيل", "مربع", "متوازي", "وتر", "فيثاغورس", "هندسي",
)
_DATA_MARKERS = (
    "جدول", "رسم بياني", "مخطط", "بيانات", "احتمال", "متوسط",
    "وسيط", "منوال", "تكرار", "إحصاء",
)
_ALGEBRA_MARKERS = (
    "معادلة", "معادلتين", "متغير", "مجهول", "س =", "ص =", "س+",
    "س -", "س×", "س/", "جبر", "حلل", "تحليل",
)


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = "".join(
        char for char in text
        if unicodedata.category(char) not in {"Mn", "Me"} and char != "\u0640"
    )
    for source, target in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"), ("ى", "ي")):
        text = text.replace(source, target)
    return re.sub(r"\s+", " ", text).strip()



def temporal_decade_guidance(question_text: Any) -> str:
    """Add a precise century/decade calculation reminder only when relevant."""
    normalized = _normalize(question_text)
    if "العقد" not in normalized or "القرن" not in normalized:
        return ""
    return (
        "\n\nتنبيه زمني إلزامي عند تفسير العقود داخل القرون: "
        "لا تخلط بين رقم العقد وبين سنوات الأربعينات أو الخمسينات على نحو تقريبي. "
        "احسبه على أساس أن القرن السابع يمتد من 601 إلى 700م، "
        "وأن العقد الأول 601–610، والثاني 611–620، والثالث 621–630، "
        "والرابع 631–640، والخامس 641–650، والسادس 651–660م. "
        "لذلك سنة 655م تقع في العقد السادس من القرن السابع. "
        "عند وجود سؤال مماثل، احسب بداية العقد ونهايته قبل صياغة التعليل، "
        "واكتب النطاق الصحيح فقط ولا تذكر نطاقًا يخالف السنة المستشهد بها."
    )

def _contains_any(normalized_text: str, markers: Iterable[str]) -> bool:
    """Compare markers after the same Arabic normalization as the question text."""
    return any(_normalize(marker) in normalized_text for marker in markers)


def _labelled_options(text: str) -> List[str]:
    options = []
    for line in str(text or "").replace("\r", "\n").splitlines():
        match = _OPTION_LINE_RE.match(line.strip())
        if match:
            options.append(match.group(1).strip())
    return options



def _is_explicit_remainder_question(text: Any) -> bool:
    """Recognize 'الباقي ...' only as a leading odd-one-out instruction."""
    lines = str(text or "").replace("\r", "\n").splitlines()
    stem_lines = []
    for line in lines:
        if _OPTION_LINE_RE.match(line.strip()):
            break
        if line.strip():
            stem_lines.append(line.strip())
    if len(_labelled_options(text)) < 3:
        return False
    stem = _normalize(" ".join(stem_lines))
    return bool(re.match(r"^الباقي\s+\S+", stem))



def _is_contextual_error_from_options(text: str) -> bool:
    options = _labelled_options(text)
    if len(options) < 3:
        return False
    question_lines = []
    for line in str(text or "").replace("\r", "\n").splitlines():
        if _OPTION_LINE_RE.match(line.strip()):
            break
        if line.strip():
            question_lines.append(line.strip())
    question = _normalize(" ".join(question_lines))
    question_tokens = set(re.findall(r"[\u0621-\u064Aa-z0-9]+", question))
    normalized_options = [_normalize(option) for option in options]
    if not all(option and len(option.split()) <= 2 for option in normalized_options):
        return False
    def token_appears_in_question(token: str) -> bool:
        # A choice can appear in the sentence with a leading Arabic
        # conjunction (for example, "تطرب" appears as "وتطرب").
        return token in question_tokens or any(
            prefix + token in question_tokens for prefix in ("و", "ف")
        )

    return all(
        all(token_appears_in_question(token) for token in option.split())
        for option in normalized_options
    )



def refine_question_kind_from_source_rows(
    question_kind: Optional[Dict[str, Any]],
    exact_source_rows: Iterable[Dict[str, Any]],
) -> Dict[str, Optional[str]]:
    """Refine routing from exact Ihab records, preferring their explicit subtype."""
    current = dict(question_kind or {})
    rows = [
        row for row in exact_source_rows or []
        if (
            isinstance(row, dict)
            and row.get("source_code") == "ihab_verbal"
            and row.get("exact_stem_match") is True
        )
    ]
    if not rows:
        return current

    # The exact source row may already carry a subtype recovered from its raw
    # page extraction. This is stronger than a lexical classifier and must win
    # even when the same question is also linked to a passage.
    option_matched_rows = [
        row for row in rows
        if row.get("exact_option_set_match") is True
    ]
    preferred_rows = option_matched_rows or rows
    known_subtypes = {
        str(row.get("subcategory")).strip()
        for row in preferred_rows
        if row.get("subcategory")
        and str(row.get("subcategory")).strip() not in {"unknown", "None"}
    }
    if len(known_subtypes) == 1:
        return {
            "category": "verbal",
            "subcategory": next(iter(known_subtypes)),
            "confidence": "high",
            "reason": "exact_source_recorded_subcategory",
        }
    if len(known_subtypes) > 1:
        # Exact duplicates with conflicting source labels are not safe to
        # collapse into a passage-based or lexical guess.
        return current
    if current.get("subcategory") not in {None, "", "unknown"}:
        # The source did not provide a subtype, so keep a clear question-shape
        # classification instead of replacing it with a passage-link guess.
        return current

    # A passage link alone is not a universal reading-comprehension label:
    # Ihab also stores some vocabulary and other verbal items beside passages.
    # Use it only when the exact stem AND the complete option set matched, and
    # no more specific source subtype was available.
    if option_matched_rows and all(
        row.get("passage_id") is not None
        for row in option_matched_rows
    ):
        return {
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "confidence": "high",
            "reason": "exact_source_question_linked_to_passage_without_subtype",
        }

    if current.get("category") is None:
        current["category"] = "verbal"
    return current




def should_use_exact_source_key_without_invented_reason(
    question_kind: Optional[Dict[str, Any]],
    question_text: Any,
    exact_source_answer: Optional[Dict[str, Any]],
) -> bool:
    """Avoid invented reasoning when an exact source stem is too short to state the task."""
    kind = question_kind or {}
    result = exact_source_answer or {}
    if kind.get("category") != "verbal":
        return False
    if kind.get("subcategory") not in {None, "", "unknown"}:
        return False
    if result.get("status") != "supported":
        return False
    if result.get("answer_kind") != "multiple_choice":
        return False
    if not result.get("label") or not result.get("option_text"):
        return False

    stem_lines = []
    for line in str(question_text or "").replace("\r", "\n").splitlines():
        if _OPTION_LINE_RE.match(line.strip()):
            break
        if line.strip():
            stem_lines.append(line.strip())
    stem = _normalize(" ".join(stem_lines))
    tokens = re.findall(r"[\u0621-\u064A0-9a-z]+", stem)
    option_count = sum(
        1 for line in str(question_text or "").replace("\r", "\n").splitlines()
        if _OPTION_LINE_RE.match(line.strip())
    )
    return bool(stem and len(tokens) <= 2 and option_count >= 3)



def classify_question_kind(text: Any) -> Dict[str, Optional[str]]:
    """Classify a question into the database's category/subcategory vocabulary."""
    raw = str(text or "").strip()
    normalized = _normalize(raw)
    result: Dict[str, Optional[str]] = {
        "category": None,
        "subcategory": None,
        "confidence": "low",
        "reason": "insufficient_question_structure",
    }
    if not normalized:
        return result

    if is_quantitative_question(raw):
        if _contains_any(normalized, _GEOMETRY_MARKERS):
            subcategory = "geometry"
        elif _contains_any(normalized, _DATA_MARKERS):
            subcategory = "data_analysis"
        elif (
            _contains_any(normalized, _ALGEBRA_MARKERS)
            or re.search(r"(?<![\w])[سصعكلمنهق]\s*=", raw)
            or re.search(r"[A-Za-z]\s*=", raw)
        ):
            subcategory = "algebra"
        else:
            subcategory = "arithmetic"
        return {
            "category": "quantitative",
            "subcategory": subcategory,
            "confidence": "high",
            "reason": "quantitative_structure_or_cue",
        }

    if _contains_any(normalized, _READING_MARKERS):
        return {
            "category": "verbal",
            "subcategory": "reading_comprehension",
            "confidence": "high",
            "reason": "reading_comprehension_cue",
        }

    if _contains_any(normalized, _ODD_ONE_OUT_MARKERS) or _is_explicit_remainder_question(raw):
        return {
            "category": "verbal",
            "subcategory": "odd_one_out",
            "confidence": "high",
            "reason": "odd_one_out_cue",
        }

    if _contains_any(normalized, _CONTEXT_ERROR_MARKERS) or _is_contextual_error_from_options(raw):
        return {
            "category": "verbal",
            "subcategory": "contextual_error",
            "confidence": "medium",
            "reason": "contextual_error_cue_or_word_options",
        }

    if _contains_any(normalized, _VOCABULARY_MARKERS):
        return {
            "category": "verbal",
            "subcategory": "vocabulary_candidate",
            "confidence": "high",
            "reason": "vocabulary_meaning_or_substitution_cue",
        }

    has_blank = bool(
        re.search(r"(?:\.{3,}|…{2,}|_{2,}|\(\s*\)|\[\s*\])", raw)
    )
    if has_blank or _contains_any(normalized, _COMPLETION_MARKERS):
        return {
            "category": "verbal",
            "subcategory": "sentence_completion",
            "confidence": "high",
            "reason": "sentence_blank_or_completion_cue",
        }

    if is_verbal_analogy_question(raw):
        return {
            "category": "verbal",
            "subcategory": "analogy",
            "confidence": "high",
            "reason": "paired_stem_and_options",
        }

    if _labelled_options(raw):
        return {
            "category": "verbal",
            "subcategory": None,
            "confidence": "low",
            "reason": "verbal_options_without_specific_subtype",
        }
    return result


def should_attach_verbal_section_metadata(question_kind: Optional[Dict[str, Any]]) -> bool:
    """Show a source section label only when the current item is reading comprehension."""
    return str((question_kind or {}).get("subcategory") or "").strip().lower() == "reading_comprehension"


def filter_similar_question_examples(
    rows: Optional[Iterable[Dict[str, Any]]],
    question_kind: Optional[Dict[str, Any]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Keep the highest-ranked eligible examples of the same question type."""
    safe_limit = max(1, min(int(limit or 3), 8))
    category = str((question_kind or {}).get("category") or "").strip().lower()
    subcategory = str((question_kind or {}).get("subcategory") or "").strip().lower()
    confidence = str((question_kind or {}).get("confidence") or "low").strip().lower()
    if category not in {"verbal", "quantitative"}:
        return []
    if confidence == "low" and not subcategory:
        return []

    eligible: List[Dict[str, Any]] = []
    seen = set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if (
            bool(row.get("incomplete"))
            or bool(row.get("needs_image"))
            or bool(row.get("source_review_needs_review"))
            or bool(str(row.get("source_review_warning") or "").strip())
            or row.get("record_type") == "passage"
            or row.get("item_kind") == "passage"
        ):
            continue
        source_code = str(row.get("source_code") or "").strip().lower()
        row_category = str(row.get("category") or "").strip().lower()
        if not row_category:
            row_category = "verbal" if source_code == "ihab_verbal" else (
                "quantitative" if source_code in {"einstein", "muaser"} else ""
            )
        if category and row_category != category:
            continue
        row_subcategory = str(row.get("subcategory") or "").strip().lower()
        if subcategory and row_subcategory and row_subcategory != subcategory:
            continue
        # If a subtype is known, unlabelled legacy rows are fallback candidates,
        # but they never displace an available explicitly-labelled same-subtype hit.
        key = row.get("id")
        if key is None:
            key = (
                row.get("source_page_id"),
                row.get("question_text"),
                str(row.get("options")),
            )
        if key in seen:
            continue
        seen.add(key)
        eligible.append(row)

    if subcategory:
        exact_subtype = [
            row for row in eligible
            if str(row.get("subcategory") or "").strip().lower() == subcategory
        ]
        if exact_subtype:
            eligible = exact_subtype
        else:
            eligible = [
                row for row in eligible
                if not str(row.get("subcategory") or "").strip()
            ]
    return eligible[:safe_limit]
