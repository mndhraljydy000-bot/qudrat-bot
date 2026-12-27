"""Database-grounded retrieval for verbal analogy questions."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

_SEARCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="verbal-evidence")
_SOURCE_CODE = "ihab_verbal"
_RPC_NAME = "search_qudrat_questions_for_sources_v2"
_LETTERS = ("أ", "ب", "ج", "د", "هـ", "و")
_RELATION_RE = re.compile(r"(?:العلاقة|علاقة)\s*[:：]?\s*([^\n،؛;]{1,100})", re.IGNORECASE)
_PAIR_SPLIT_RE = re.compile(r"\s*(?::|：|→|->)\s*", re.UNICODE)
_PREFIX_RE = re.compile(r"^\s*(?:(?:سؤال(?:\s+التناظر)?|السؤال(?:\s+الأصلي)?|التناظر)\s*[:：]\s*)", re.IGNORECASE)
_OPTION_LABEL_RE = re.compile(r"^\s*(?:(?:[أإآابجدهـو]|[A-Da-d]|[1-6])\s*[\).:\-]\s*|[*•▪◦\-–—]+\s*)")
_INLINE_OPTION_SPLIT_RE = re.compile(
    r"\s+(?=(?:[أإآابجدد]|هـ|و|[A-Da-d]|[1-6])\s*[\).:\-])"
)


_POLL_PERCENT_LINE_RE = re.compile(r"^\s*\d+(?:[.,٫]\d+)?\s*[%٪]\s*$")
_POLL_TIME_RE = re.compile(
    r"\d{1,2}:\d{2}\s*(?:AM|PM|صباحًا|مساءً|ص|م)\b",
    re.IGNORECASE,
)
_POLL_COUNT_PREFIX_RE = re.compile(
    r"^\s*(?:(?:\d+(?:[.,٫]\d+)?\s*[KkMm])|(?:\d{1,3}(?:,\d{3})+)|(?:\d{2,5}))"
    r"\s+(?=[^\n]*[\u0600-\u06ffA-Za-z][^\n]*[:：])",
    re.IGNORECASE,
)


def _clean_poll_noise_lines(text: Any) -> List[str]:
    """Remove Telegram poll counters, percentages, and footer timestamps from OCR."""
    cleaned_lines: List[str] = []
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in raw.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.casefold()
        if "anonymous quiz" in lowered or re.search(r"\banswered\b", lowered):
            continue
        if _POLL_PERCENT_LINE_RE.fullmatch(line) or _POLL_TIME_RE.search(line):
            continue
        # Telegram poll results prepend vote counts to otherwise valid option text.
        # Strip the count only when the remainder contains a word pair delimiter.
        line = _POLL_COUNT_PREFIX_RE.sub("", line, count=1).strip()
        line = re.sub(r"[\uFE0F\u200D]", "", line)
        line = line.strip(" \t*•▪◦-–—⭐🌟")
        if line:
            cleaned_lines.append(line)
    return cleaned_lines


def normalize_phrase(value: Any) -> str:
    """Normalize Arabic spelling and punctuation while preserving word order."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    kept = []
    for char in text:
        if unicodedata.category(char) in {"Mn", "Me"} or char == "\u0640":
            continue
        if char in "أإآٱ":
            char = "ا"
        elif char == "ى":
            char = "ي"
        if char.isalnum() or "\u0600" <= char <= "\u06ff":
            kept.append(char)
        else:
            kept.append(" ")
    normalized = re.sub(r"\s+", " ", "".join(kept)).strip()
    # Common OCR/spelling variant: "طيارة" and "طائرة" denote the same word.
    normalized = re.sub(r"(?<!\S)طيارة(?!\S)", "طائرة", normalized)
    return normalized


def _parse_pair_line(line: str) -> Optional[Dict[str, str]]:
    cleaned = _OPTION_LABEL_RE.sub("", str(line or "").strip())
    cleaned = _PREFIX_RE.sub("", cleaned)
    cleaned = cleaned.strip(" \t\r\n*•،؛;,.()[]{}<>«»\"'")
    if not cleaned or cleaned.casefold().startswith(("العلاقة", "علاقة")):
        return None
    parts = _PAIR_SPLIT_RE.split(cleaned, maxsplit=1)
    if len(parts) != 2:
        return None
    left = parts[0].strip(" \t\r\n*•،؛;,.()[]{}<>«»\"'")
    right = parts[1].strip(" \t\r\n*•،؛;,.()[]{}<>«»\"'")
    right = re.split(r"\s+(?:العلاقة|علاقة|والعلاقة|ملاحظة)(?:\s*[:：]|\s+)", right, maxsplit=1)[0].strip()
    left_norm, right_norm = normalize_phrase(left), normalize_phrase(right)
    if not left_norm or not right_norm or len(left_norm) > 70 or len(right_norm) > 70:
        return None
    return {
        "left": left, "right": right, "display": f"{left} : {right}",
        "signature": f"{left_norm}\u241f{right_norm}",
        "reverse_signature": f"{right_norm}\u241f{left_norm}",
    }


def parse_analogy_pairs(text: str) -> List[Dict[str, str]]:
    """Read the stem pair and subsequent choice pairs from student text/OCR."""
    lines = _clean_poll_noise_lines(text)
    if len(lines) == 1 and re.search(r"\s+[*•]\s*", lines[0]):
        lines = re.split(r"\s+(?=[*•])", lines[0])
    expanded_lines: List[str] = []
    for line in lines:
        # OCR sometimes collapses a full multiple-choice question into one line.
        # Split at option labels before trying to parse the directed word pairs.
        expanded_lines.extend(
            part for part in _INLINE_OPTION_SPLIT_RE.split(line.strip()) if part.strip()
        )
    lines = expanded_lines
    pairs: List[Dict[str, str]] = []
    for line in lines:
        pair = _parse_pair_line(line)
        if not pair:
            continue
        # Keep duplicate choices in their original positions. Removing one here
        # shifts every later answer label and can silently change the selected option.
        if pairs and pair["signature"] == pairs[0]["signature"]:
            continue
        pairs.append(pair)
    return pairs


_NON_VERBAL_ANALOGY_RE = re.compile(
    r"(?:مثلث|مثلثان|الرؤوس|رؤوس|زاوية|زوايا|ضلع|أضلاع|تشابه|متشابه|محيط|مساحة|دائرة|مستطيل|مربع|متوازي|قياس|شكل هندسي|معادلة)",
    re.IGNORECASE,
)


def is_verbal_analogy_question(text: Any) -> bool:
    """Only route real word-pair analogy questions to verbal retrieval."""
    cleaned_text = "\n".join(_clean_poll_noise_lines(text))
    if not cleaned_text or _NON_VERBAL_ANALOGY_RE.search(cleaned_text):
        return False
    if re.search(
        r"(?:=|≤|≥|≠|√|÷|×|\\(?:d?frac)|\d+(?:\.\d+)?\s*(?:سم|متر|درجة|٪|%))",
        cleaned_text,
    ) or re.search(r"\d+\s*[:：]\s*\d+", cleaned_text):
        return False
    # A stem plus at least two choices is needed; incidental colon phrases
    # in OCR descriptions must not trigger verbal-answer retrieval.
    return len(parse_analogy_pairs(cleaned_text)) >= 2


def _as_option_texts(options: Any) -> List[str]:
    if isinstance(options, str):
        stripped = options.strip()
        if stripped.startswith("["):
            try:
                import json
                decoded = json.loads(stripped)
                if isinstance(decoded, list):
                    options = decoded
            except (ValueError, TypeError):
                pass
    if not isinstance(options, list):
        return [str(options)] if options else []
    values = []
    for option in options:
        if isinstance(option, dict):
            value = option.get("text") or option.get("value") or option.get("label")
            if value:
                values.append(str(value))
        elif option is not None:
            values.append(str(option))
    return values


def _row_pairs(row: Dict[str, Any]) -> List[Dict[str, str]]:
    values = [str(row.get("question_text") or "")]
    values.extend(_as_option_texts(row.get("options")))
    found, seen = [], set()
    for value in values:
        pair = _parse_pair_line(value)
        if pair and pair["signature"] not in seen:
            found.append(pair)
            seen.add(pair["signature"])
    return found


def _relation_hint(row: Dict[str, Any]) -> Optional[str]:
    for value in (row.get("question_text"), row.get("explanation")):
        raw_value = str(value or "").strip()
        match = _RELATION_RE.search(raw_value)
        if match:
            hint = re.sub(r"\s+", " ", match.group(1)).strip(" :-—؛")
            hint = re.split(r"\s*[（(\[【]|\s+لأن\b", hint, maxsplit=1)[0]
            hint = hint.strip(" :-—؛،.؛")
            if hint:
                return hint[:100]

    # Some imported rows store only a compact, known relation label in explanation.
    # Do not interpret arbitrary short explanations as relationship metadata.
    explanation = re.sub(r"\s+", " ", str(row.get("explanation") or "")).strip(" .،؛:")
    if explanation and len(explanation) <= 35 and len(explanation.split()) <= 3:
        normalized = normalize_phrase(explanation)
        known_short_relations = {
            "فئة", "تصنيف", "نوع", "جزء منه", "جزء من", "فيه",
            "يحتوي على", "يتضمن", "يحتاج الى", "سبب", "نتيجة",
            "قبل", "بعد", "مكان", "موطن",
        }
        if normalized in known_short_relations:
            return explanation
    return None


def _resolved_stored_answer(row: Dict[str, Any]) -> Optional[str]:
    """Resolve a stored answer label/text to the actual source option text."""
    answer = str(row.get("stored_answer") or "").strip()
    if not answer:
        return None
    options = row.get("options")
    if isinstance(options, str):
        try:
            import json
            decoded = json.loads(options)
            if isinstance(decoded, list):
                options = decoded
        except (ValueError, TypeError):
            options = None
    if not isinstance(options, list):
        return None

    normalized_answer = normalize_phrase(answer)
    plain_options = []
    for option in options:
        if isinstance(option, dict):
            option_text = str(option.get("text") or option.get("value") or "").strip()
            option_label = str(option.get("label") or "").strip()
            if option_text and option_label and normalize_phrase(option_label) == normalized_answer:
                return option_text
            if option_text and normalize_phrase(option_text) == normalized_answer:
                return option_text
            if option_text:
                plain_options.append(option_text)
        elif option is not None:
            option_text = str(option).strip()
            if normalize_phrase(option_text) == normalized_answer:
                return option_text
            plain_options.append(option_text)

    # Some old imports store just the letter while options are plain strings.
    try:
        label_index = _LETTERS.index(answer)
    except ValueError:
        return None
    return plain_options[label_index] if label_index < len(plain_options) else None


def _is_category_relation(value: Any) -> bool:
    normalized = normalize_phrase(value)
    return (
        normalized in {
            "فئة", "فئه", "فئة واحدة", "فئه واحده",
            "تصنيف", "نوع", "مجموعة", "المجموعة نفسها",
        }
        or normalized.startswith(("فئة ", "فئه ", "تصنيف "))
    )


def _undirected_pair_signature(pair: Dict[str, str]) -> Tuple[str, str]:
    return tuple(sorted((normalize_phrase(pair["left"]), normalize_phrase(pair["right"]))))


def _relation_semantic_key(value: Any) -> str:
    """Map a conservative set of known relation variants without losing direction."""
    normalized = normalize_phrase(value)
    if _is_category_relation(value):
        return "category"

    aliases = {
        "contains": {
            "فيه", "يحتوي على", "يتضمن", "محتو على",
            "يتكون من", "مكون من", "يتالف من",
        },
        "part-of": {
            "جزء من",
        },
    }
    for relation_key, phrases in aliases.items():
        if normalized in phrases:
            return relation_key

    movement_phrases = (
        "يتحرك في", "يسير في", "يمشي في", "يجري في", "يتنقل في",
        "يتحرك على", "يسير على",
    )
    if any(
        normalized == phrase or normalized.startswith(phrase + " ")
        for phrase in movement_phrases
    ):
        return "movement-in"
    return normalized


def _inverse_relation(value: Any) -> Optional[str]:
    """Return an inverse label only for explicitly supported directed relations."""
    key = _relation_semantic_key(value)
    return {
        "contains": "جزء من",
        "part-of": "يحتوي على",
    }.get(key)


def _relations_match(first: Any, second: Any) -> bool:
    first_key = _relation_semantic_key(first)
    second_key = _relation_semantic_key(second)
    return bool(first_key and second_key and first_key == second_key)


def _summarize_relations(values: List[Any]) -> Dict[str, Any]:
    """Keep all distinct source labels, combining only explicitly synonymous meanings."""
    variants: List[str] = []
    seen_displays = set()
    groups: Dict[str, List[str]] = {}
    for value in values or []:
        display = re.sub(r"\s+", " ", str(value or "")).strip(" :-—؛،.")
        if not display:
            continue
        display_key = normalize_phrase(display)
        if display_key in seen_displays:
            continue
        seen_displays.add(display_key)
        variants.append(display)
        semantic_key = _relation_semantic_key(display)
        groups.setdefault(semantic_key, []).append(display)

    semantic_keys = list(groups)
    conflict = len(semantic_keys) > 1
    relation = None
    if len(semantic_keys) == 1:
        relation = " / ".join(groups[semantic_keys[0]])
    return {
        "relation": relation,
        "relations": variants,
        "semantic_keys": semantic_keys,
        "conflict": conflict,
    }


def _option_pair_set(
    options: Any, *, undirected: bool = False
) -> Optional[Tuple[Any, ...]]:
    parsed = []
    for value in _as_option_texts(options):
        pair = _parse_pair_line(value)
        if pair:
            parsed.append(
                _undirected_pair_signature(pair) if undirected else pair["signature"]
            )
    if not parsed or len(parsed) != len(_as_option_texts(options)):
        return None
    return tuple(sorted(parsed))


def build_direct_analogy_decision(
    result: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Resolve an answer only when a prior record has the same stem and same
    option-pair set, and the stored answer maps unambiguously to a current option.
    Reversed answer orientation is accepted only for an explicitly categorical,
    symmetric relationship. Conflicting direct records disable auto-resolution.
    """
    if not result:
        return None
    exact_rows = result.get("exact_rows") or []
    current_options = result.get("options") or []
    if not exact_rows or not current_options:
        return None

    stem_relation_summary = (
        result.get("stem_relation_evidence")
        or _source_relation_for_stem(exact_rows)
    )
    relation_hint = stem_relation_summary.get("relation")

    category_relation = _is_category_relation(relation_hint)
    current_option_set = tuple(sorted(
        _undirected_pair_signature(pair) if category_relation else pair["signature"]
        for pair in current_options
    ))
    matching_set_rows = []
    votes: Dict[int, List[Dict[str, Any]]] = {}

    for row in exact_rows:
        # Incomplete imports may teach a relation, but are never complete answer keys.
        if bool(row.get("incomplete")):
            continue
        row_option_set = _option_pair_set(
            row.get("options"), undirected=category_relation
        )
        if row_option_set != current_option_set:
            continue
        matching_set_rows.append(row)

        answer_text = _resolved_stored_answer(row)
        answer_pair = _parse_pair_line(answer_text or "")
        if not answer_pair:
            continue

        matches = [
            index for index, option in enumerate(current_options)
            if option["signature"] == answer_pair["signature"]
        ]
        if not matches and category_relation:
            answer_undirected = _undirected_pair_signature(answer_pair)
            matches = [
                index for index, option in enumerate(current_options)
                if _undirected_pair_signature(option) == answer_undirected
            ]
        if len(matches) == 1:
            votes.setdefault(matches[0], []).append(row)

    if not matching_set_rows or not votes:
        return None
    if stem_relation_summary.get("conflict"):
        return {
            "status": "conflict",
            "reason": "source_relation_conflict",
            "relation_hint": relation_hint,
            "matching_option_set_record_ids": [row.get("id") for row in matching_set_rows],
            "candidate_option_indexes": sorted(votes),
        }
    vote_counts = {index: len(rows) for index, rows in votes.items()}
    highest_count = max(vote_counts.values())
    leading_options = [index for index, count in vote_counts.items() if count == highest_count]
    if len(leading_options) != 1:
        return {
            "status": "conflict",
            "relation_hint": relation_hint,
            "matching_option_set_record_ids": [row.get("id") for row in matching_set_rows],
            "candidate_option_indexes": sorted(votes),
            "vote_counts": vote_counts,
        }

    option_index = leading_options[0]
    supporting_rows = votes[option_index]
    option_evidence = next(
        (
            item for item in (result.get("option_relation_evidence") or [])
            if int(item.get("option_index", -1)) == option_index
        ),
        None,
    )
    stem_keys = set(stem_relation_summary.get("semantic_keys") or [])
    if stem_keys and option_evidence and option_evidence.get("records"):
        option_keys = set(option_evidence.get("semantic_keys") or [])
        if option_evidence.get("conflict") or (
            option_keys and not (stem_keys & option_keys)
        ):
            return {
                "status": "conflict",
                "reason": "stored_answer_relation_mismatch",
                "relation_hint": relation_hint,
                "option_relation": option_evidence.get("relation"),
                "matching_option_set_record_ids": [
                    row.get("id") for row in matching_set_rows
                ],
                "candidate_option_indexes": sorted(votes),
                "option_index": option_index,
            }
    return {
        "status": "supported",
        "relation_hint": relation_hint,
        "option_index": option_index,
        "option": current_options[option_index],
        "support_count": len(supporting_rows),
        "supporting_record_ids": [row.get("id") for row in supporting_rows],
        "supporting_explanations": [
            str(row.get("explanation")).strip()
            for row in supporting_rows
            if row.get("explanation")
        ],
        "matching_option_set_record_ids": [row.get("id") for row in matching_set_rows],
        "all_supporting_records_unverified": all(
            not bool(row.get("verified")) for row in supporting_rows
        ),
        "all_supporting_pages_pending": all(
            str(row.get("page_audit_status") or "pending") == "pending"
            for row in supporting_rows
        ),
    }


def should_use_direct_analogy_answer(instruction: Any) -> bool:
    """Never let a detailed-answer request disable a decisive source-backed analogy result."""
    return True


def _source_relation_for_stem(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate direct and explicitly invertible source relations for the student's direction."""
    relations = []
    for row in rows or []:
        hint = row.get("analogy_evidence", {}).get("relation_hint") or _relation_hint(row)
        evidence = row.get("analogy_evidence") or {}
        if evidence.get("reversed_stem_match") and not _is_category_relation(hint):
            hint = _inverse_relation(hint)
        if hint:
            relations.append(hint)
    return _summarize_relations(relations)


def _selected_option_from_answer(answer_text: Any, options: List[Dict[str, str]]) -> Optional[int]:
    """Read a model-selected option label only when it maps to the current option list."""
    text = str(answer_text or "")
    patterns = [
        re.compile(
            r"(?:الإجابة(?:\s+(?:الصحيحة|النهائية|المعتمدة))?|"
            r"الاختيار\s+(?:الصحيح|المعتمد)|الجواب)"
            r"[^\n]{0,100}?([أإآاابجدهـو])\s*[).:：]"
        ),
        re.compile(r"^\s*([أإآاابجدهـو])\s*[).:：]\s*(.+)$", re.MULTILINE),
    ]
    for pattern_index, pattern in enumerate(patterns):
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        # A named final-answer line is authoritative; otherwise the first
        # labelled pair is the leading answer, not a later options breakdown.
        label = matches[-1 if pattern_index == 0 else 0].group(1)
        normalized = "أ" if label in {"أ", "إ", "آ", "ا"} else label
        try:
            index = _LETTERS.index(normalized)
        except ValueError:
            continue
        if index < len(options):
            return index
    return None


def format_verbal_answer_with_database_relations(
    answer_text: Any, result: Optional[Dict[str, Any]]
) -> str:
    """Render stem, relation, every option, stored option relations, then answer."""
    if not result or not result.get("stem") or not result.get("options"):
        return str(answer_text or "")

    stem = result["stem"]
    options = result["options"]
    exact_rows = result.get("exact_rows") or []
    stem_evidence = (
        result.get("stem_relation_evidence")
        or _source_relation_for_stem(exact_rows)
    )
    decision = build_direct_analogy_decision(result)

    selected_index = None
    selection_state = None
    if decision and decision.get("status") == "supported":
        selected_index = int(decision["option_index"])
        selection_state = "source"
    elif decision and decision.get("status") == "conflict":
        selection_state = "conflict"
    else:
        relation = stem_evidence.get("relation")
        stem_semantic_keys = set(stem_evidence.get("semantic_keys") or [])
        candidates = []
        if relation and stem_semantic_keys:
            for evidence in result.get("option_relation_evidence") or []:
                if evidence.get("conflict") or not evidence.get("relation"):
                    continue
                option_semantic_keys = set(evidence.get("semantic_keys") or [])
                same_semantic_relation = bool(stem_semantic_keys & option_semantic_keys)
                category_match = (
                    _is_category_relation(relation)
                    and _is_category_relation(evidence.get("relation"))
                )
                if same_semantic_relation or category_match:
                    candidates.append(int(evidence["option_index"]))
        if len(candidates) == 1:
            selected_index = candidates[0]
            selection_state = "relation"

    if selected_index is None and not selection_state:
        selected_index = _selected_option_from_answer(answer_text, options)
        selection_state = "model" if selected_index is not None else None

    lines = [stem["display"]]
    if stem_evidence.get("conflict"):
        variants = " / ".join(stem_evidence.get("relations") or [])
        lines.append(f"العلاقة: توجد علاقات مختلفة مسجلة: {variants}.")
    elif stem_evidence.get("relation"):
        lines.append(f"العلاقة: {stem_evidence['relation']}")
    else:
        lines.append("العلاقة: غير مسجلة.")

    option_evidence = {
        int(item.get("option_index")): item
        for item in (result.get("option_relation_evidence") or [])
        if item.get("option_index") is not None
    }
    lines.append("")
    for index, option in enumerate(options):
        label = _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
        lines.append(f"{label}) {option['display']}")
        evidence = option_evidence.get(index)
        if not evidence:
            continue
        if evidence.get("conflict"):
            variants = " / ".join(evidence.get("relations") or [])
            lines.append(f"العلاقة: توجد علاقات مختلفة مسجلة: {variants}.")
        elif evidence.get("relation"):
            lines.append(f"العلاقة: {evidence['relation']}")

    lines.append("")
    if selection_state == "conflict":
        lines.append("الإجابة: غير محسومة؛ توجد إجابات متعارضة في سجلات السؤال المطابقة.")
    elif selected_index is not None:
        option = options[selected_index]
        label = _LETTERS[selected_index] if selected_index < len(_LETTERS) else str(selected_index + 1)
        lines.append(f"الإجابة: {label}) {option['display']}")
    else:
        lines.append("الإجابة: لم أتمكن من حسم خيار من المعطيات المتاحة.")
    return "\n".join(lines)


def format_structured_analogy_answer(
    raw_response: Any, result: Optional[Dict[str, Any]]
) -> str:
    """Accept only a complete per-option JSON analysis and choose from its match flags."""
    if not result or not result.get("stem") or not result.get("options"):
        return "تعذر حسم سؤال التناظر من البيانات المتاحة."

    raw = str(raw_response or "").strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    try:
        payload = json.loads(match.group(0) if match else raw)
    except (TypeError, ValueError):
        payload = None

    stem = result["stem"]
    options = result["options"]
    labels = [
        _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
        for index in range(len(options))
    ]
    source_relation = (
        result.get("stem_relation_evidence")
        or _source_relation_for_stem(result.get("exact_rows") or [])
    )
    decision = build_direct_analogy_decision(result)

    if not isinstance(payload, dict):
        return (
            f"{stem['display']}\n"
            + (
                f"العلاقة من المصدر: {source_relation['relation']}\n"
                if source_relation.get("relation") else "العلاقة: لم تثبت من المصدر.\n"
            )
            + "الإجابة: غير محسومة؛ تعذر التحقق من تحليل الخيارات المنظم."
        )

    analysis = payload.get("options")
    model_stem_relation = str(payload.get("stem_relation") or "").strip()
    if (
        (not model_stem_relation and not source_relation.get("relation"))
        or not isinstance(analysis, list)
        or len(analysis) != len(options)
    ):
        return (
            f"{stem['display']}\n"
            + (
                f"العلاقة من المصدر: {source_relation['relation']}\n"
                if source_relation.get("relation") else "العلاقة: غير مسجلة.\n"
            )
            + "الإجابة: غير محسومة؛ تحليل الخيارات ناقص أو لا يطابق ترتيبها."
        )

    normalized_entries = []
    for index, (option, entry) in enumerate(zip(options, analysis)):
        if not isinstance(entry, dict):
            return (
                f"{stem['display']}\n"
                "الإجابة: غير محسومة؛ أحد أحكام الخيارات غير صالح."
            )
        expected_label = labels[index] if index < len(labels) else str(index + 1)
        supplied_label = str(entry.get("label") or "").strip()
        if supplied_label != expected_label or not isinstance(entry.get("matches"), bool):
            return (
                f"{stem['display']}\n"
                "الإجابة: غير محسومة؛ ترتيب أو تسميات الخيارات في التحليل غير مطابقة."
            )
        supplied_pair = str(entry.get("pair") or "").strip()
        parsed_pair = _parse_pair_line(supplied_pair)
        if not parsed_pair or parsed_pair["signature"] != option["signature"]:
            return (
                f"{stem['display']}\n"
                "الإجابة: غير محسومة؛ نص أحد الخيارات في التحليل ناقص أو لا يطابق السؤال."
            )
        relation = str(entry.get("relation") or "").strip()
        if not relation:
            return (
                f"{stem['display']}\n"
                "الإجابة: غير محسومة؛ علاقة أحد الخيارات لم تُحدد."
            )
        normalized_entries.append({
            "label": expected_label,
            "relation": relation,
            "reason": str(entry.get("reason") or "").strip(),
            "model_matches": entry["matches"],
        })

    if source_relation.get("conflict") or (decision and decision.get("status") == "conflict"):
        source_label = " / ".join(source_relation.get("relations") or []) or "تعارض في مفتاح الإجابة"
        return (
            f"{stem['display']}\n"
            f"العلاقة في المصدر: {source_label}\n"
            "الإجابة: غير محسومة؛ توجد أدلة مصدرية متعارضة ولا يصح ترجيح خيار آليًا."
        )

    effective_stem_relation = source_relation.get("relation") or model_stem_relation
    stem_is_source = bool(source_relation.get("relation"))
    option_evidence = {
        int(item.get("option_index")): item
        for item in (result.get("option_relation_evidence") or [])
        if item.get("option_index") is not None
    }
    matches = []
    lines = [
        stem["display"],
        f"العلاقة: {effective_stem_relation}"
        + (" (مستخرجة من المصدر)." if stem_is_source else " (استنتاج من تحليل السؤال)."),
        "",
    ]

    for index, (option, entry) in enumerate(zip(options, normalized_entries)):
        evidence = option_evidence.get(index)
        match_state = entry["model_matches"]
        relation_display = entry["relation"]
        if evidence and evidence.get("records"):
            if evidence.get("conflict"):
                match_state = None
                relation_display = "توجد علاقات مصدرية مختلفة"
            elif evidence.get("relation"):
                relation_display = evidence["relation"]
                if stem_is_source:
                    match_state = _relations_match(
                        effective_stem_relation, evidence["relation"]
                    )
        if match_state is True:
            matches.append(index)
            status = "يطابق"
        elif match_state is False:
            status = "لا يطابق"
        else:
            status = "غير محسوم"
        reason = f" — {entry['reason']}" if entry["reason"] else ""
        lines.append(
            f"{entry['label']}) {option['display']} — العلاقة: {relation_display} ({status}){reason}"
        )

    lines.append("")
    if len(matches) == 1:
        index = matches[0]
        lines.append(f"الإجابة الصحيحة: {labels[index]}) {options[index]['display']}")
    elif len(matches) > 1:
        lines.append("الإجابة: غير محسومة؛ أكثر من خيار واحد طابق العلاقة.")
    else:
        lines.append("الإجابة: غير محسومة؛ لم يظهر خيار واحد مؤكد يطابق العلاقة.")
    return "\n".join(lines)


def format_direct_analogy_answer(
    result: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Format a decisive database answer with original relation and per-option evidence."""
    decision = build_direct_analogy_decision(result)
    if not decision:
        return None
    if decision.get("status") == "conflict":
        return format_verbal_answer_with_database_relations("", result)
    if decision.get("status") != "supported":
        return None
    index = int(decision["option_index"])
    pair = decision["option"]
    label = _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
    return format_verbal_answer_with_database_relations(
        f"الإجابة الصحيحة: {label}) {pair['display']}",
        result,
    )


def guard_verbal_answer_consistency(answer_text: Any) -> str:
    """Reject a final choice that the same generated explanation labels as non-matching."""
    text = str(answer_text or "")
    nonmatching_labels = set()
    for line in text.splitlines():
        option_match = re.match(
            r"^\s*([أإآاابجدهـو])\s*[).:：\-]\s*(.+)$",
            line,
        )
        if not option_match:
            continue
        label, description = option_match.groups()
        if re.search(
            r"(?:لا\s+يطابق|لا\s+تطابق|لا\s+يتطابق|غير\s+مطابق)",
            description,
        ):
            normalized_label = "أ" if label in {"أ", "إ", "آ", "ا"} else label
            nonmatching_labels.add(normalized_label)

    answer_pattern = re.compile(
        r"(?:الإجابة(?:\s+(?:الصحيحة|النهائية|المعتمدة))?"
        r"|الخيار\s+الأقرب(?:\s+أو\s+المعتمد)?"
        r"|الخيار\s+المعتمد|الاختيار\s+(?:الصحيح|المعتمد))"
        r"[^\n]{0,100}?([أإآاابجدهـو])\s*[).:：]"
    )
    selected = list(answer_pattern.finditer(text))
    if not selected:
        return text

    label = selected[-1].group(1)
    normalized_label = "أ" if label in {"أ", "إ", "آ", "ا"} else label
    if normalized_label not in nonmatching_labels:
        return text

    return (
        f"لا أستطيع اعتماد الخيار {normalized_label})؛ لأن الشرح نفسه صنّفه بأنه لا يطابق العلاقة. "
        "لذلك لا توجد إجابة صحيحة مثبتة في هذا التحليل، ولن أختار الخيار الأقرب بالتخمين. "
        "يجب إعادة فحص علاقة الزوج الأصلي ومقارنتها بالخيارات أو الرجوع إلى نسخة السؤال في المصدر."
    )


def _attach_source_metadata(
    client: Any, rows: List[Dict[str, Any]]
) -> None:
    """Attach section and source-page metadata in two bounded batch lookups."""
    table_method = getattr(client, "table", None)
    if not callable(table_method) or not rows:
        return

    section_ids = sorted({
        int(row["section_id"])
        for row in rows
        if row.get("section_id") is not None
    })
    page_ids = sorted({
        int(row["source_page_id"])
        for row in rows
        if row.get("source_page_id") is not None
    })

    if section_ids:
        try:
            response = (
                table_method("sections")
                .select("id,name,number")
                .in_("id", section_ids)
                .execute()
            )
            section_map = {
                int(item["id"]): item
                for item in (getattr(response, "data", None) or [])
                if isinstance(item, dict) and item.get("id") is not None
            }
            for row in rows:
                item = section_map.get(int(row["section_id"])) if row.get("section_id") is not None else None
                if not item:
                    continue
                if not row.get("section_name"):
                    row["section_name"] = item.get("name")
                if row.get("section_number") is None:
                    row["section_number"] = item.get("number")
        except Exception as exc:
            print("Verbal section metadata lookup failed:", type(exc).__name__)

    if page_ids:
        try:
            response = (
                table_method("source_pages")
                .select("id,audit_status,scan_page,printed_page_label")
                .in_("id", page_ids)
                .execute()
            )
            page_map = {
                int(item["id"]): item
                for item in (getattr(response, "data", None) or [])
                if isinstance(item, dict) and item.get("id") is not None
            }
            for row in rows:
                item = page_map.get(int(row["source_page_id"])) if row.get("source_page_id") is not None else None
                if not item:
                    continue
                if not row.get("page_audit_status"):
                    row["page_audit_status"] = item.get("audit_status")
                if row.get("source_scan_page") is None:
                    row["source_scan_page"] = item.get("scan_page")
                if not row.get("printed_page_label"):
                    row["printed_page_label"] = item.get("printed_page_label")
        except Exception as exc:
            print("Verbal source-page metadata lookup failed:", type(exc).__name__)


def _query_exact_stem_rows(
    client: Any, stem_text: str, match_count: int
) -> List[Dict[str, Any]]:
    """Fetch exact verbal-stem rows directly, so vector ranking cannot hide source keys."""
    table_method = getattr(client, "table", None)
    if not callable(table_method):
        return []
    safe_limit = max(1, min(int(match_count or 8), 16))
    select_fields = (
        "id,question_text,options,stored_answer,explanation,verified,"
        "source_file,source_page_id,section_id,question_order,incomplete"
    )
    data = []
    try:
        exact_response = (
            table_method("questions")
            .select(select_fields)
            .eq("question_text", stem_text)
            .limit(safe_limit)
            .execute()
        )
        data = list(getattr(exact_response, "data", None) or [])
    except Exception:
        # Continue to the tolerant lookup below; OCR may alter punctuation/spacing.
        data = []

    if not data:
        parsed_stem = _parse_pair_line(stem_text)
        if parsed_stem:
            # A normalized substring lookup avoids losing source matches when OCR
            # changes spaces around the colon or drops the colon entirely.
            left = re.sub(r"[%_]", "", parsed_stem["left"]).strip()
            right = re.sub(r"[%_]", "", parsed_stem["right"]).strip()
            patterns = (
                f"%{left}%{right}%",
                f"%{right}%{left}%",
            )
            seen_patterns = set()
            for pattern in patterns:
                if pattern in seen_patterns:
                    continue
                seen_patterns.add(pattern)
                try:
                    response = (
                        table_method("questions")
                        .select(select_fields)
                        .ilike("question_text", pattern)
                        .limit(safe_limit)
                        .execute()
                    )
                    for item in getattr(response, "data", None) or []:
                        if isinstance(item, dict) and item.get("id") not in {
                            row.get("id") for row in data if isinstance(row, dict)
                        }:
                            data.append(item)
                except Exception:
                    continue

    rows = []
    for raw_row in data or []:
        if not isinstance(raw_row, dict):
            continue
        source_file = str(raw_row.get("source_file") or "").casefold()
        if _SOURCE_CODE not in source_file:
            continue
        row = dict(raw_row)
        row["source_code"] = _SOURCE_CODE
        rows.append(row)
    return rows


def _query_rpc(client: Any, query: str, match_count: int) -> List[Dict[str, Any]]:
    response = client.rpc(
        _RPC_NAME,
        {"query_text": query, "match_count": match_count, "source_code_filters": [_SOURCE_CODE]},
    ).execute()
    data = getattr(response, "data", None)
    return [
        row for row in (data or [])
        if isinstance(row, dict) and row.get("source_code") == _SOURCE_CODE
    ] if isinstance(data, list) else []


def _candidate_queries(raw_text: str, pairs: List[Dict[str, str]]) -> List[Tuple[str, str, Optional[int]]]:
    candidates: List[Tuple[str, str, Optional[int]]] = []
    full = re.sub(r"\s+", " ", " ".join(_clean_poll_noise_lines(raw_text))).strip()
    if full:
        candidates.append((full[:3500], "full_question", None))
    candidates.append((f"{pairs[0]['left']} {pairs[0]['right']}", "stem", None))
    for index, pair in enumerate(pairs[1:]):
        candidates.append((f"{pair['left']} {pair['right']}", "option_pair", index))
    unique, seen = [], set()
    for query, role, option_index in candidates:
        key = normalize_phrase(query)
        if len(key.split()) < 2 or key in seen:
            continue
        seen.add(key)
        unique.append((query, role, option_index))
    return unique[:6]


def search_verbal_analogy_evidence(
    supabase_client: Any, query_text: str, match_count: int = 18
) -> Optional[Dict[str, Any]]:
    """Retrieve exact-stem records and cross-question evidence for every choice pair."""
    if not is_verbal_analogy_question(query_text):
        return None
    pairs = parse_analogy_pairs(query_text)
    if len(pairs) < 2:
        return None
    safe_count = max(4, min(int(match_count or 18), 24))
    candidates = _candidate_queries(query_text, pairs)
    futures = [
        (query, role, option_index, _SEARCH_POOL.submit(_query_rpc, supabase_client, query, min(8, safe_count)))
        for query, role, option_index in candidates
    ]
    records: Dict[Any, Dict[str, Any]] = {}
    query_errors = 0
    for query, role, option_index, future in futures:
        try:
            rows = future.result()
        except Exception:
            query_errors += 1
            continue
        for row in rows:
            row_id = row.get("id")
            key = row_id if row_id is not None else (
                row.get("source_page_id"), row.get("question_text"), str(row.get("options"))
            )
            current = records.setdefault(key, dict(row))
            evidence = current.setdefault("_evidence_queries", [])
            marker = {"query": query[:120], "role": role, "option_index": option_index}
            if marker not in evidence:
                evidence.append(marker)

    stem, option_pairs = pairs[0], pairs[1:]
    # The approved source key is authoritative: retrieve the original pair and
    # each choice pair as a standalone question stem. This lets us retrieve the
    # relationship that the source recorded for every choice, not just the key.
    direct_pairs = [stem] + option_pairs
    unique_direct_pairs = []
    seen_direct_pairs = set()
    for pair in direct_pairs:
        if pair["signature"] not in seen_direct_pairs:
            seen_direct_pairs.add(pair["signature"])
            unique_direct_pairs.append(pair)
    direct_futures = [
        (pair, _SEARCH_POOL.submit(
            _query_exact_stem_rows, supabase_client, pair["display"], safe_count
        ))
        for pair in unique_direct_pairs
    ]
    for pair, future in direct_futures:
        try:
            direct_rows = future.result()
        except Exception:
            query_errors += 1
            continue
        for row in direct_rows:
            row_id = row.get("id")
            key = row_id if row_id is not None else (
                row.get("source_page_id"), row.get("question_text"), str(row.get("options"))
            )
            records.setdefault(key, dict(row))

    _attach_source_metadata(supabase_client, list(records.values()))

    scored, exact_rows, stem_relation_rows = [], [], []
    for row in records.values():
        row_pairs = _row_pairs(row)
        signatures = {item["signature"] for item in row_pairs}
        reverse_signatures = {item["reverse_signature"] for item in row_pairs}
        # Directed matches are the default. Reverse order is accepted only
        # for symmetric categories or explicitly whitelisted inverse relations.
        # Inverse rows supply relation evidence only, not answer-key evidence;
        # pairs found only inside another question's options remain comparative.
        question_pair = _parse_pair_line(row.get("question_text") or "")
        direct_stem_match = bool(
            question_pair and question_pair["signature"] == stem["signature"]
        )
        source_relation = _relation_hint(row)
        reversed_stem_match = bool(
            question_pair
            and question_pair["reverse_signature"] == stem["signature"]
            and (
                _is_category_relation(source_relation)
                or _inverse_relation(source_relation) is not None
            )
        )
        # Symmetric category relations are safe in either direction. Other
        # whitelisted inverses provide relation evidence only, never answer keys.
        exact_stem = direct_stem_match or (
            reversed_stem_match and _is_category_relation(source_relation)
        )
        matched_options, reversed_options, option_stem_matches = [], [], []
        for index, option in enumerate(option_pairs):
            if option["signature"] in signatures:
                matched_options.append(index)
            elif option["signature"] in reverse_signatures:
                reversed_options.append(index)
            if question_pair and question_pair["signature"] == option["signature"]:
                option_stem_matches.append(index)
            elif (
                question_pair
                and question_pair["reverse_signature"] == option["signature"]
                and _inverse_relation(_relation_hint(row)) is not None
            ):
                option_stem_matches.append(index)
        evidence_queries = row.get("_evidence_queries", [])
        score = (
            100 * int(exact_stem)
            + 45 * len(option_stem_matches)
            + 18 * len(matched_options)
            + 7 * len(reversed_options)
            + 2 * len(evidence_queries)
        )
        if not exact_stem and not reversed_stem_match and not matched_options and not reversed_options:
            continue
        row["analogy_evidence"] = {
            "exact_stem_match": exact_stem,
            "reversed_stem_match": reversed_stem_match,
            "matched_option_indexes": matched_options,
            "reversed_option_indexes": reversed_options,
            "option_stem_match_indexes": option_stem_matches,
            "query_roles": [item["role"] for item in evidence_queries],
            "relation_hint": _relation_hint(row),
            "score": score,
        }
        row.pop("_evidence_queries", None)
        if exact_stem:
            exact_rows.append(row)
        if exact_stem or reversed_stem_match:
            stem_relation_rows.append(row)
        scored.append(row)

    scored.sort(key=lambda row: (
        -int(row["analogy_evidence"]["exact_stem_match"]),
        -len(row["analogy_evidence"].get("option_stem_match_indexes", [])),
        -len(row["analogy_evidence"]["matched_option_indexes"]),
        -len(row["analogy_evidence"]["reversed_option_indexes"]),
        -int(row["analogy_evidence"]["score"]),
        int(row.get("id") or 0),
    ))
    exact_ids = {row.get("id") for row in exact_rows}
    option_stem_rows = []
    option_priority_ids = set(exact_ids)
    # Keep a small, balanced sample for each option so one frequently repeated
    # pair cannot crowd the other choices out of the evidence context.
    for option_index in range(len(option_pairs)):
        matches = [
            row for row in scored
            if row.get("id") not in option_priority_ids
            and not row["analogy_evidence"]["exact_stem_match"]
            and option_index in row["analogy_evidence"].get("option_stem_match_indexes", [])
        ]
        for row in matches[:3]:
            option_stem_rows.append(row)
            option_priority_ids.add(row.get("id"))
    priority_ids = exact_ids | option_priority_ids
    reversed_stem_rows = [
        row for row in stem_relation_rows
        if row["analogy_evidence"].get("reversed_stem_match")
        and not row["analogy_evidence"].get("exact_stem_match")
    ]
    selected_candidates = exact_rows + reversed_stem_rows + option_stem_rows + [
        row for row in scored
        if row.get("id") not in priority_ids
        and not row["analogy_evidence"]["exact_stem_match"]
        and not row["analogy_evidence"].get("reversed_stem_match")
    ][:max(0, 14 - len(exact_rows) - len(reversed_stem_rows) - len(option_stem_rows))]
    selected, seen_selected = [], set()
    for row in selected_candidates:
        row_id = row.get("id")
        key = (
            ("id", row_id) if row_id is not None
            else (
                "fallback", row.get("source_page_id"),
                row.get("question_text"), str(row.get("options")),
            )
        )
        if key in seen_selected:
            continue
        seen_selected.add(key)
        selected.append(row)
    selected = selected[:24]
    # Aggregate relationship labels before trimming explanatory context rows,
    # so every direct relation found by the source queries can be displayed.
    option_relation_evidence = _build_option_relation_evidence(option_pairs, scored)
    return {
        "stem": stem, "options": option_pairs, "rows": selected,
        "exact_rows": [row for row in selected if row["analogy_evidence"]["exact_stem_match"]],
        "stem_relation_evidence": _source_relation_for_stem(stem_relation_rows),
        "option_relation_evidence": option_relation_evidence,
        "query_count": len(candidates), "query_errors": query_errors,
    }


def _build_option_relation_evidence(
    options: List[Dict[str, str]], rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Find the source relationship for each choice only when that pair is itself a source stem."""
    output = []
    for option_index, option in enumerate(options):
        matching_rows = []
        for row in rows:
            question_pair = _parse_pair_line(row.get("question_text") or "")
            if not question_pair:
                continue
            direct_match = question_pair["signature"] == option["signature"]
            reversed_match = (
                question_pair["reverse_signature"] == option["signature"]
                and (
                    _is_category_relation(_relation_hint(row))
                    or _inverse_relation(_relation_hint(row)) is not None
                )
            )
            if not (direct_match or reversed_match):
                continue
            matching_rows.append({
                "id": row.get("id"),
                "question_text": row.get("question_text"),
                "relation": (
                    _inverse_relation(_relation_hint(row))
                    if reversed_match and not _is_category_relation(_relation_hint(row))
                    else _relation_hint(row)
                ),
                "explanation": str(row.get("explanation") or "").strip() or None,
                "incomplete": bool(row.get("incomplete")),
                "reversed": reversed_match,
                "section_name": row.get("section_name"),
                "section_number": row.get("section_number"),
                "page_audit_status": row.get("page_audit_status"),
                "source_scan_page": row.get("source_scan_page"),
                "printed_page_label": row.get("printed_page_label"),
            })

        relation_summary = _summarize_relations(
            [item.get("relation") for item in matching_rows]
        )

        output.append({
            "option_index": option_index,
            "option": option,
            "relation": relation_summary["relation"],
            "relations": relation_summary["relations"],
            "semantic_keys": relation_summary["semantic_keys"],
            "conflict": relation_summary["conflict"],
            "records": matching_rows,
        })
    return output


def build_verbal_analogy_context(result: Optional[Dict[str, Any]]) -> Optional[str]:
    """Build provenance-labelled question and choice evidence for the model."""
    if not result:
        return None
    stem, options, rows = result["stem"], result["options"], result["rows"]
    lines = [
        "قاعدة المعرفة: تحليل تناظر لفظي بالاستناد إلى سجلات قاعدة البيانات.",
        f"الزوج الأصلي للطالب: {stem['display']}.", "خيارات السؤال الحالية:",
    ]
    for index, pair in enumerate(options):
        label = _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
        lines.append(f"{label}) {pair['display']}")
    lines.extend([
        "",
        "السجل المطابق مباشرة للزوج الأصلي هو الدليل الأساسي. السجل المعكوس لا يمدنا إلا بالعلاقة إذا كانت لها قاعدة عكس صريحة؛ لا تستخدم إجابته كإجابة للسؤال الحالي.",
        "سجلات الأزواج الموجودة داخل خيارات أسئلة أخرى أدلة مقارنة فقط؛ لا تنقل إجابة السؤال الآخر إلى السؤال الحالي.",
        "علاقات الخيارات التالية جُمعت فقط من سجلات يكون فيها الزوج نفسه نص السؤال الأصلي. لا تستنتج علاقة خيار من مجرد ظهوره ضمن خيارات سؤال آخر.",
        "العلاقة المستخرجة للزوج الأصلي:",
    ])
    stem_evidence = (
        result.get("stem_relation_evidence")
        or _source_relation_for_stem(result.get("exact_rows") or [])
    )
    if stem_evidence.get("conflict"):
        lines.append(
            "الزوج الأصلي له علاقات مصدرية مختلفة: "
            + " / ".join(stem_evidence.get("relations") or [])
            + ". لا تحسم بينها."
        )
    elif stem_evidence.get("relation"):
        lines.append(
            f"العلاقة المصدرية للزوج الأصلي: {stem_evidence['relation']}."
        )
    else:
        lines.append("لا توجد علاقة صريحة مؤكدة للزوج الأصلي في سجلات المصدر.")

    lines.append("العلاقات المحفوظة لكل خيار:")
    option_evidence = result.get("option_relation_evidence") or []
    for index, pair in enumerate(options):
        label = _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
        evidence = next(
            (item for item in option_evidence if item.get("option_index") == index),
            None,
        )
        if not evidence or not evidence.get("records"):
            lines.append(
                f"{label}) {pair['display']}: لا يوجد سجل مباشر في قاعدة البيانات يجعل هذا الزوج نص السؤال الأصلي؛ لا تخترع له علاقة."
            )
            continue
        if evidence.get("conflict"):
            variants = " / ".join(evidence.get("relations") or [])
            lines.append(
                f"{label}) {pair['display']}: توجد علاقات مختلفة في السجلات: {variants}؛ لا تحسمها بالتخمين."
            )
        elif evidence.get("relation"):
            lines.append(
                f"{label}) {pair['display']}: العلاقات المسجلة لهذا الزوج: {evidence['relation']}."
            )
        else:
            lines.append(
                f"{label}) {pair['display']}: يوجد سجل مباشر لكن لا توجد تسمية صريحة للعلاقة."
            )
        for record in evidence["records"][:2]:
            source_location = []
            if record.get("section_name"):
                section = str(record["section_name"])
                if record.get("section_number") is not None:
                    section += f" (القسم {record['section_number']})"
                source_location.append(section)
            if record.get("source_scan_page") is not None:
                source_location.append(f"صفحة المسح {record['source_scan_page']}")
            if record.get("printed_page_label"):
                source_location.append(f"الصفحة المطبوعة {record['printed_page_label']}")
            if record.get("page_audit_status"):
                source_location.append(f"حالة الصفحة {record['page_audit_status']}")
            if source_location:
                lines.append("موضع المصدر: " + " — ".join(source_location))
            if record.get("incomplete"):
                lines.append(
                    "تنبيه: السجل الذي يشرح هذا الخيار معلّم بأنه غير مكتمل؛ "
                    "نستخدم العلاقة المسجلة فقط ولا نستنتج منه مفتاح إجابة."
                )
            if record.get("explanation"):
                lines.append(f"شرح سجل هذا الزوج: {record['explanation']}")
    direct_decision = build_direct_analogy_decision(result)
    if direct_decision and direct_decision.get("status") == "supported":
        option_index = direct_decision["option_index"]
        option = direct_decision["option"]
        label = _LETTERS[option_index] if option_index < len(_LETTERS) else str(option_index + 1)
        lines.append(
            f"قرار استرجاع مباشر: سجلّان/سجلات بنفس الزوج الأصلي ومجموعة الخيارات يدعمون "
            f"الخيار {label}) {option['display']} (عدد الأدلة: {direct_decision['support_count']})."
        )
        if direct_decision.get("relation_hint"):
            lines.append(f"العلاقة المتكررة في السجلات المطابقة: {direct_decision['relation_hint']}.")
        lines.append(
            "إذا ذكرت أن خيارًا لا يطابق، فلا يجوز اختيار ذلك الخيار في الإجابة النهائية. "
            "لا تستبدل العلاقة المسجلة بتخمين مثل التطور أو المرحلة الزمنية."
        )
    elif direct_decision and direct_decision.get("status") == "conflict":
        lines.append(
            "توجد إجابات مباشرة متعارضة بين نسخ السؤال ذات مجموعة الخيارات نفسها؛ "
            "لا تختر إجابة نهائية بالتخمين، واشرح التعارض."
        )
    if not rows:
        lines.append("لم تُعثر قاعدة البيانات على سجلات مطابقة للزوج الأصلي أو لأزواج الخيارات.")
        return "\n".join(lines)

    for number, row in enumerate(rows, start=1):
        evidence = row.get("analogy_evidence", {})
        section = row.get("section_name") or "غير مسجل"
        if row.get("section_number") is not None:
            section += f" (رقم {row['section_number']})"
        source_page = []
        if row.get("source_scan_page") is not None:
            source_page.append(f"صفحة المسح {row['source_scan_page']}")
        if row.get("printed_page_label"):
            source_page.append(f"الصفحة المطبوعة {row['printed_page_label']}")
        if row.get("page_audit_status"):
            source_page.append(f"حالة المراجعة {row['page_audit_status']}")
        relation = (
            "سجل مباشر للزوج الأصلي"
            if evidence.get("exact_stem_match")
            else "سجل معكوس للزوج الأصلي؛ يستخدم للعلاقة فقط"
            if evidence.get("reversed_stem_match")
            else "سجل سؤال آخر يحتوي زوجًا من خيارات الطالب"
        )
        matched = []
        for index in evidence.get("matched_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة بنفس الاتجاه: {options[index]['display']}")
        for index in evidence.get("reversed_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة معكوسة الاتجاه لفئة متناظرة فقط: {options[index]['display']}")
        lines.extend([
            f"سجل دليل {number} — {relation}.",
            f"القسم: {section}.",
            ("بيانات الصفحة: " + " — ".join(source_page) + ".") if source_page else "",
            f"سؤال ذلك السجل: {row.get('question_text') or 'غير متاح'}.",
            (
                "تنبيه: هذا سجل ناقص؛ استخدم عبارة العلاقة الصريحة فقط ولا تستخدم stored_answer كمفتاح إجابة."
                if bool(row.get("incomplete")) else ""
            ),
            (
                "تنبيه: عُكس ترتيب طرفَي الزوج. العلاقة المعروضة للطالب هي المعكوس المسموح به، ولا تُنقل إجابة السجل."
                if evidence.get("reversed_stem_match") and not _is_category_relation(evidence.get("relation_hint"))
                else (
                    "تنبيه: عُكس ترتيب الزوج، وقُبل فقط لأن العلاقة فئة متناظرة."
                    if evidence.get("reversed_stem_match") else ""
                )
            ),
            f"خيارات ذلك السجل: {' | '.join(_as_option_texts(row.get('options'))) or 'غير متاحة'}.",
            f"الإجابة المسجلة في ذلك السجل فقط: {row.get('stored_answer') or 'غير محفوظة'}.",
            f"نص الخيار الذي تشير إليه الإجابة المسجلة: {_resolved_stored_answer(row) or 'لم يمكن ربط الإجابة بخيار نصي'}.",
            f"ملاحظة العلاقة في ذلك السجل: {evidence.get('relation_hint') or 'لا توجد ملاحظة محفوظة'}.",
            f"شرح المصدر: {row.get('explanation') or 'لا يوجد شرح محفوظ'}.",
        ])
        if matched:
            lines.append("الأزواج التي ربطت هذا السجل بالسؤال الحالي: " + "؛ ".join(matched) + ".")
        if not evidence.get("exact_stem_match"):
            lines.append("هذه إجابة لسؤال تاريخي مختلف وليست إجابة السؤال الحالي. استفد فقط من الزوج والعلاقة والشرح إن وُجد.")
        lines.append("")
    return "\n".join(lines)


def format_analogy_section_lookup(result: Optional[Dict[str, Any]]) -> Optional[str]:
    """Return section metadata only from exact stem matches, never option-only hits."""
    if not result:
        return None
    exact_rows = result.get("exact_rows") or []
    if not exact_rows:
        return None
    sections, seen = [], set()
    for row in exact_rows:
        name, number = row.get("section_name"), row.get("section_number")
        if not name or number is None:
            continue
        key = (int(number), str(name))
        if key not in seen:
            seen.add(key)
            sections.append(key)
    if not sections:
        return None
    if len(sections) == 1:
        number, name = sections[0]
        return f"القسم: {name}\nرقم القسم: {number}"
    lines = ["وجدت الزوج الأصلي نفسه في أكثر من موضع في سجلات المصدر، لذلك لا أختار قسمًا واحدًا بالتخمين:"]
    lines.extend(f"• {name} — القسم {number}" for number, name in sections)
    lines.append("هذه مواضع السجلات المطابقة، وقد تختلف نسخة السؤال أو ترتيب خياراتها.")
    return "\n".join(lines)
