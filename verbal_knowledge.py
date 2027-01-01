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
_OPTION_LABEL_RE = re.compile(r"^\s*(?:(?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]|[1-6])\s*[\).:\-]\s*|[*•▪◦\-–—]+\s*)")
_INLINE_OPTION_SPLIT_RE = re.compile(
    r"\s+(?=(?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]|[1-6])\s*[\).:\-])"
)


def _strip_ocr_formatting_controls(value: Any) -> str:
    """Remove Unicode formatting controls before parsing OCR option labels."""
    text = str(value or "")
    return "".join(
        " " if char == "\u00a0" else char
        for char in text
        if unicodedata.category(char) != "Cf" and char != "\u00ad"
    )


_POLL_PERCENT_LINE_RE = re.compile(r"^\s*\d+(?:[.,٫]\d+)?\s*[%٪]\s*$")
_DIGIT_CHARS = "0-9٠-٩۰-۹"
_POLL_TIME_RE = re.compile(
    rf"[{_DIGIT_CHARS}]{{1,2}}\s*:\s*[{_DIGIT_CHARS}]{{2}}"
    rf"(?:\s*(?:AM|PM|صباحًا|مساءً|ص|م)\b)?",
    re.IGNORECASE,
)
_POLL_COUNT_PREFIX_RE = re.compile(
    rf"^\s*(?:(?:[{_DIGIT_CHARS}]+(?:[.,٫][{_DIGIT_CHARS}]+)?\s*[KkMm])|"
    rf"(?:[{_DIGIT_CHARS}]{{1,3}}(?:,[{_DIGIT_CHARS}]{{3}})+)|"
    rf"(?:[{_DIGIT_CHARS}]{{2,5}}))"
    rf"\s+(?=[^\n]*[\u0600-\u06ffA-Za-z][^\n]*[:：])",
    re.IGNORECASE,
)
_QUESTION_NUMBER_SEPARATOR = (
    rf"(?:\s*[).:\-]\s*|\s+(?=[\u0600-\u06ffA-Za-z]))"
)
_QUESTION_NUMBER_PREFIX_RE = re.compile(
    rf"^\s*(?:سؤال(?:\s+رقم)?|السؤال(?:\s+رقم)?)?\s*"
    rf"[{_DIGIT_CHARS}]{{1,3}}{_QUESTION_NUMBER_SEPARATOR}"
)
_NEXT_QUESTION_AFTER_OPTION_RE = re.compile(
    rf"^\s*(?:أ|إ|آ|ا|ب|ج|د|هـ|و)\s*[).:\-]\s*"
    rf"(?:سؤال(?:\s+رقم)?|السؤال(?:\s+رقم)?)?\s*"
    rf"[{_DIGIT_CHARS}]{{1,3}}{_QUESTION_NUMBER_SEPARATOR}"
)


def _strip_question_number_prefix(value: Any) -> str:
    """Remove a question number from the beginning of an OCR stem, not from its words."""
    line = _PREFIX_RE.sub("", str(value or "").strip())
    return _QUESTION_NUMBER_PREFIX_RE.sub("", line, count=1).strip()


def _clean_poll_noise_lines(text: Any) -> List[str]:
    """Remove Telegram poll counters, percentages, and footer timestamps from OCR."""
    cleaned_lines: List[str] = []
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in raw.split("\n"):
        line = _strip_ocr_formatting_controls(raw_line).strip()
        if not line:
            continue
        lowered = line.casefold()
        if "anonymous quiz" in lowered or re.search(r"\banswered\b", lowered):
            continue
        if _POLL_PERCENT_LINE_RE.fullmatch(line) or _POLL_TIME_RE.search(line):
            continue
        # Telegram poll correctness glyphs and decorative status dots are UI,
        # not part of the word pair. OCR may attach them to either end of a line.
        line = re.sub(r"[✓✔☑☒✕✖✗❌✅⭕🟢🔴]", " ", line)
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
    original = _strip_ocr_formatting_controls(line).strip()
    leading_label = re.match(
        r"^\s*(أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f])\s*[).:\-]\s*",
        original,
    )
    option_label = None
    if leading_label:
        raw_label = leading_label.group(1)
        english_labels = {"a": "أ", "b": "ب", "c": "ج", "d": "د", "e": "هـ", "f": "و"}
        option_label = (
            english_labels.get(raw_label.casefold())
            if raw_label.isascii() and raw_label.isalpha()
            else ("أ" if raw_label in {"إ", "آ", "ا"} else raw_label)
        )
    cleaned = _OPTION_LABEL_RE.sub("", original)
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
    if option_label:
        # Some OCR output repeats the option marker inside the option text:
        # "أ) أ قبيلة : رجل". Remove only the same standalone leading label.
        english_labels = {"a": "أ", "b": "ب", "c": "ج", "d": "د", "e": "هـ", "f": "و"}
        # OCR occasionally repeats the choice marker inside the option text,
        # sometimes with its own punctuation: "A) أ) قبيلة : رجل".
        # Strip only a repeated marker that maps to the outer label; never drop
        # a genuine first word merely because it starts with an option letter.
        for _ in range(4):
            duplicate_prefix = re.match(
                r"^\s*[\(\[]?\s*(أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f])"
                r"(?:\s*[)\]：:\-–—])?(?:\s+|$)",
                left,
            )
            if not duplicate_prefix:
                break
            raw_duplicate = duplicate_prefix.group(1)
            duplicate_label = (
                english_labels.get(raw_duplicate.casefold())
                if raw_duplicate.isascii() and raw_duplicate.isalpha()
                else ("أ" if raw_duplicate in {"إ", "آ", "ا"} else raw_duplicate)
            )
            if duplicate_label != option_label:
                break
            left = left[duplicate_prefix.end():].strip()
        trailing_label = re.search(
            r"\s+[\(\[]?\s*(أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f])\s*[\)\]]?\s*$",
            right,
        )
        if trailing_label:
            raw_suffix = trailing_label.group(1)
            normalized_suffix = (
                english_labels.get(raw_suffix.casefold())
                if raw_suffix.isascii() and raw_suffix.isalpha()
                else ("أ" if raw_suffix in {"إ", "آ", "ا"} else raw_suffix)
            )
            if normalized_suffix == option_label:
                right = right[:trailing_label.start()].strip()
    left_norm, right_norm = normalize_phrase(left), normalize_phrase(right)
    if not left_norm or not right_norm or len(left_norm) > 70 or len(right_norm) > 70:
        return None
    return {
        "left": left, "right": right, "display": f"{left} : {right}",
        "signature": f"{left_norm}\u241f{right_norm}",
        "reverse_signature": f"{right_norm}\u241f{left_norm}",
        "option_label": option_label,
    }


def _option_label_for_pair(pair: Dict[str, Any], index: int) -> str:
    """Use the photographed option label when present; never renumber visible choices."""
    label = str(pair.get("option_label") or "").strip()
    if label:
        return "أ" if label in {"إ", "آ", "ا"} else label
    return _LETTERS[index] if index < len(_LETTERS) else str(index + 1)


def parse_analogy_pairs(text: str) -> List[Dict[str, str]]:
    """Read the stem pair and subsequent choice pairs from student text/OCR."""
    lines = _clean_poll_noise_lines(text)
    if lines:
        # Numbered stems such as "٢. سرب : طير" must match the unnumbered
        # source record. A number after an option marker indicates OCR crossed
        # into the next question; never count that as another option.
        lines[0] = _strip_question_number_prefix(lines[0])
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
    for index, line in enumerate(lines):
        if index > 0 and (
            _NEXT_QUESTION_AFTER_OPTION_RE.match(line)
            or (len(pairs) >= 2 and _QUESTION_NUMBER_PREFIX_RE.match(line))
        ):
            break
        pair = _parse_pair_line(line)
        if pair:
            # Explicit labels survive missing/unreadable choices. Internal list
            # indexes are only for evidence arrays, never for displayed letters.
            pairs.append(pair)
        elif index > 0 and _OPTION_LABEL_RE.match(line.strip()):
            # Skip an unreadable labelled choice but keep the next option's
            # original label. A missing option must not shift B/C/D into A/B/C.
            continue

    used_labels = set()
    for pair_index, pair in enumerate(pairs[1:]):
        label = pair.get("option_label")
        if not label:
            label = next(
                (candidate for candidate in _LETTERS if candidate not in used_labels),
                str(pair_index + 1),
            )
            pair["option_label"] = label
        used_labels.add(label)

    # Multi-column scans may be OCR-read spatially (for example B, A, D, C).
    # Once labels are known, canonicalize the choices by their actual labels,
    # not their left/right position in the photographed layout.
    label_order = {label: index for index, label in enumerate(_LETTERS)}
    pairs = pairs[:1] + sorted(
        pairs[1:],
        key=lambda pair: label_order.get(pair.get("option_label"), len(_LETTERS)),
    )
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
    ):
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

    # A few source imports store a one-word relation note (e.g. "فئة")
    # directly in explanation instead of prefixing it with "العلاقة:".
    explanation = re.sub(r"\s+", " ", str(row.get("explanation") or "")).strip(" .،؛:")
    # A short free-form explanation is not automatically a relation label.
    # Keep only the explicitly supported shorthand category label.
    if explanation and _is_category_relation(explanation):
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
    answer_pair = _parse_pair_line(answer)
    plain_options = []
    for option in options:
        if isinstance(option, dict):
            option_text = str(option.get("text") or option.get("value") or "").strip()
            option_label = str(option.get("label") or "").strip()
        elif option is not None:
            option_text = str(option).strip()
            option_label = ""
        else:
            continue

        if option_text and option_label and normalize_phrase(option_label) == normalized_answer:
            return option_text
        if option_text and normalize_phrase(option_text) == normalized_answer:
            return option_text
        if option_text:
            unlabelled_option_text = _OPTION_LABEL_RE.sub("", option_text, count=1).strip()
            if normalize_phrase(unlabelled_option_text) == normalized_answer:
                return option_text

        # Ihab stores analogy answers as an unlabelled pair, while its saved
        # choices often include their visible labels ("أ) ..."). Compare the
        # parsed pair content so the label does not prevent an exact source match.
        option_pair = _parse_pair_line(option_text) if option_text else None
        if (
            answer_pair
            and option_pair
            and _pair_matches_with_ocr_tolerance(option_pair, answer_pair)
        ):
            return option_text

        if option_text:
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
    """Group only known wording variants that carry the same directed relation."""
    normalized = normalize_phrase(value)
    if _is_category_relation(value):
        return "category"
    if normalized in {
        # normalize_phrase maps the final alif maqsura in "على" to "ي".
        "يحتوي علي", "تحتوي علي", "يتضمن", "تتضمن",
        "محتو علي", "محتوية علي",
    }:
        return "contains"
    if normalized == "جزء من" or normalized.startswith("جزء من "):
        return "part-of"
    movement_phrases = (
        "يتحرك في",
        "يسير في",
        "يمشي في",
        "يمشي",
        "يجري في",
        "يتنقل في",
    )
    if any(
        normalized == phrase or normalized.startswith(phrase + " ")
        for phrase in movement_phrases
    ):
        return "movement-in"
    if normalized in {
        "مجموعة من", "يتكون من", "تتكون من", "يتألف من", "تتالف من",
        "يضم", "تضم", "يشمل", "تشمل",
    }:
        return "group-of"
    if normalized in {
        "من انواعه", "من انواع", "نوع من", "احد انواع", "احد انواعه",
        "من اقسامه", "من اقسام",
    }:
        return "type-of"
    if normalized in {"ترادف", "مترادف", "مرادف", "مترادفان"}:
        return "synonym"
    return normalized


def _is_ambiguous_contains_hint(value: Any) -> bool:
    """Recognize vague 'has/there is in it' labels without assigning a part-whole relation."""
    return normalize_phrase(value) in {
        "فيه", "فيها", "يوجد فيه", "توجد فيه",
    }


def _inverse_relation(value: Any) -> Optional[str]:
    """Return an inverse label only for an explicit, whitelisted relation."""
    return {
        "contains": "جزء من",
        "part-of": "يحتوي على",
    }.get(_relation_semantic_key(value))


def _with_arabic_definite_article(value: Any) -> str:
    """Add a definite article without breaking an already definite construct phrase."""
    phrase = re.sub(r"\s+", " ", str(value or "").strip())
    if not phrase:
        return phrase
    words = phrase.split()
    if words[0].startswith("ال") or any(word.startswith("ال") for word in words[1:]):
        return phrase
    return "ال" + phrase


def _group_member_plural(value: Any) -> Optional[str]:
    """Use explicit common Arabic plurals; abstain rather than inventing a malformed reason."""
    return {
        "رجل": "رجالًا",
        "طير": "طيورًا",
        "شخص": "أشخاصًا",
        "طالب": "طلابًا",
        "عضو": "أعضاءً",
        "امرأة": "نساءً",
        "طفل": "أطفالًا",
        "إنسان": "بشرًا",
    }.get(normalize_phrase(value))


def _build_analogy_answer_explanation(
    stem: Dict[str, Any],
    option: Dict[str, Any],
    relation_hint: Any,
) -> Optional[str]:
    """Explain the chosen current option by applying the source relation to both pairs."""
    relation_key = _relation_semantic_key(relation_hint)
    if relation_key == "movement-in":
        feminine_subjects = {
            "سيارة", "دراجة", "حافلة", "شاحنة", "مركبة", "عربة",
            "طائرة", "سفينة", "دراجه", "حافله", "شاحنه",
        }

        def movement_sentence(pair: Dict[str, Any]) -> str:
            subject_key = normalize_phrase(pair.get("left"))
            subject = _with_arabic_definite_article(pair.get("left"))
            place = _with_arabic_definite_article(pair.get("right"))
            verb = "تسير" if subject_key in feminine_subjects else "يسير"
            return f"{subject} {verb} في {place}"

        return f"{movement_sentence(option)}، كما أن {movement_sentence(stem)}."

    if relation_key == "group-of":
        def group_sentence(pair: Dict[str, Any]) -> Optional[str]:
            plural = _group_member_plural(pair.get("right"))
            if not plural:
                return None
            subject_key = normalize_phrase(pair.get("left"))
            subject = _with_arabic_definite_article(pair.get("left"))
            feminine = subject_key.endswith("ة") or subject_key.endswith("ه")
            verb = "تضم" if feminine else "يضم"
            return f"{subject} {verb} {plural}"

        option_sentence = group_sentence(option)
        stem_sentence = group_sentence(stem)
        if option_sentence and stem_sentence:
            return f"{option_sentence}، كما أن {stem_sentence}."

    if relation_key == "type-of":
        return (
            f"{_with_arabic_definite_article(option.get('right'))} نوع من "
            f"{_with_arabic_definite_article(option.get('left'))}، مثلما أن "
            f"{_with_arabic_definite_article(stem.get('right'))} نوع من "
            f"{_with_arabic_definite_article(stem.get('left'))}."
        )

    if relation_key == "synonym":
        return (
            f"{_with_arabic_definite_article(option.get('left'))} و"
            f"{_with_arabic_definite_article(option.get('right'))} مترادفان في المعنى، "
            f"مثلما أن {_with_arabic_definite_article(stem.get('left'))} و"
            f"{_with_arabic_definite_article(stem.get('right'))} متقاربان في المعنى."
        )
    return None

def _source_explains_designated_route(rows: List[Dict[str, Any]]) -> bool:
    """Recognize the source's explicit distinction between marked routes and open spaces."""
    markers = (
        "مسارات محددة",
        "مسار محدد",
        "مسارات مخصصة",
        "مسار مخصص",
        "خط سير محدد",
        "طرق مخصصة",
    )
    return any(
        marker in normalize_phrase(row.get("explanation"))
        for row in (rows or [])
        if isinstance(row, dict) and row.get("explanation")
        for marker in markers
    )


def _is_designated_route_movement_pair(pair: Dict[str, Any]) -> bool:
    """Conservative lexical rule for a vehicle/animal moving along a marked route."""
    subject = normalize_phrase(pair.get("left"))
    place = normalize_phrase(pair.get("right"))
    moving_subjects = {
        "حصان", "الحصان", "خيول", "سيارة", "السياره", "قطار", "القطار",
        "دراجة", "الدراجه", "حافلة", "الحافله", "شاحنة", "الشاحنه",
        "مركبة", "المركبه", "عربة", "العربه",
    }
    designated_routes = {
        "مضمار", "المضمار", "سكة", "السكة", "شارع", "الشارع",
        "طريق", "الطريق", "مسار", "المسار", "حلبة", "الحلبة",
    }
    return subject in moving_subjects and place in designated_routes


def _ocr_pair_side_signature(value: Any) -> str:
    """Normalize a bounded set of common Arabic OCR character confusions."""
    normalized = normalize_phrase(value)
    return (
        normalized
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ء", "")
        .replace("ة", "ه")
        .replace("ی", "ي")
        .replace("ک", "ك")
    )


def _ocr_pair_signature(
    pair: Dict[str, Any], *, undirected: bool = False
) -> Any:
    left = _ocr_pair_side_signature(pair.get("left"))
    right = _ocr_pair_side_signature(pair.get("right"))
    return tuple(sorted((left, right))) if undirected else f"{left}\u241f{right}"


def _pair_matches_with_ocr_tolerance(
    left: Dict[str, Any], right: Dict[str, Any]
) -> bool:
    """Match a saved answer to a photographed choice despite bounded OCR variants."""
    return _ocr_pair_signature(left) == _ocr_pair_signature(right)


def _build_designated_route_decision(
    result: Dict[str, Any],
    exact_rows: List[Dict[str, Any]],
    current_options: List[Dict[str, Any]],
    stem_relation_summary: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Apply an explicit source distinction between designated routes and open spaces."""
    stem_keys = set(stem_relation_summary.get("semantic_keys") or [])
    if (
        stem_keys != {"movement-in"}
        or not _source_explains_designated_route(exact_rows)
    ):
        return None

    independent_ids = {
        row.get("source_page_id") or row.get("id")
        for row in exact_rows
        if row.get("source_page_id") is not None or row.get("id") is not None
    }
    if len(independent_ids) < 2:
        return None

    option_evidence_by_index = {
        int(item["option_index"]): item
        for item in (result.get("option_relation_evidence") or [])
        if isinstance(item, dict) and item.get("option_index") is not None
    }
    candidates = []
    for index, option in enumerate(current_options):
        if not _is_designated_route_movement_pair(option):
            continue
        evidence = option_evidence_by_index.get(index)
        if evidence:
            if evidence.get("conflict"):
                continue
            option_keys = set(evidence.get("semantic_keys") or [])
            if option_keys and not (stem_keys & option_keys):
                continue
            if evidence.get("records") and not option_keys:
                continue
        candidates.append(index)

    if len(candidates) != 1:
        return None

    option_index = candidates[0]
    supporting_rows = [
        row for row in exact_rows
        if _relation_semantic_key(
            row.get("analogy_evidence", {}).get("relation_hint")
            or _relation_hint(row)
        ) == "movement-in"
    ]
    return {
        "status": "supported",
        "reason": "source_explanation_designated_route",
        "relation_hint": stem_relation_summary.get("relation"),
        "option_index": option_index,
        "option": current_options[option_index],
        "support_count": len(independent_ids),
        "supporting_record_ids": [row.get("id") for row in supporting_rows],
        "supporting_explanations": [
            str(row.get("explanation")).strip()
            for row in exact_rows
            if row.get("explanation")
            and _source_explains_designated_route([row])
        ],
        "answer_explanation": _build_analogy_answer_explanation(
            result["stem"], current_options[option_index],
            stem_relation_summary.get("relation"),
        ),
        "matching_option_set_record_ids": [],
        "matched_by_source_explanation": True,
        "all_supporting_records_unverified": all(
            not bool(row.get("verified")) for row in exact_rows
        ),
        "all_supporting_pages_pending": all(
            str(row.get("page_audit_status") or "pending") == "pending"
            for row in exact_rows
        ),
    }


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
    options: Any, *, undirected: bool = False, ocr_tolerant: bool = False
) -> Optional[Tuple[Any, ...]]:
    parsed = []
    for value in _as_option_texts(options):
        pair = _parse_pair_line(value)
        if not pair:
            continue
        if ocr_tolerant:
            parsed.append(_ocr_pair_signature(pair, undirected=undirected))
        else:
            parsed.append(
                _undirected_pair_signature(pair) if undirected else pair["signature"]
            )
    if not parsed or len(parsed) != len(_as_option_texts(options)):
        return None
    return tuple(sorted(parsed))


def direct_analogy_unresolved_reason(
    result: Optional[Dict[str, Any]],
) -> str:
    """Return a compact, non-content diagnostic for an unresolved direct decision."""
    if not result:
        return "no_analogy_evidence"

    exact_rows = [
        row for row in (result.get("exact_rows") or [])
        if (
            isinstance(row, dict)
            and not bool(row.get("incomplete"))
            and not bool(row.get("source_review_needs_review"))
            and not bool(str(row.get("source_review_warning") or "").strip())
        )
    ]
    if not exact_rows:
        return "no_eligible_exact_stem_rows"

    current_options = result.get("options") or []
    if not current_options:
        return "no_readable_option_pairs"

    summary = _source_relation_for_stem(exact_rows)
    if summary.get("conflict"):
        return "conflicting_stem_relations"

    category_relation = _is_category_relation(summary.get("relation"))
    current_set = tuple(sorted(
        _ocr_pair_signature(pair, undirected=category_relation)
        for pair in current_options
    ))
    matching_rows = [
        row for row in exact_rows
        if _option_pair_set(
            row.get("options"),
            undirected=category_relation,
            ocr_tolerant=True,
        ) == current_set
    ]
    if not matching_rows:
        variant_votes: Dict[int, List[Dict[str, Any]]] = {}
        any_saved_answer = False
        for row in exact_rows:
            answer_pair = _parse_pair_line(_resolved_stored_answer(row) or "")
            if not answer_pair:
                continue
            any_saved_answer = True
            matches = [
                index for index, option in enumerate(current_options)
                if _pair_matches_with_ocr_tolerance(option, answer_pair)
            ]
            if len(matches) == 1:
                variant_votes.setdefault(matches[0], []).append(row)
        if len(variant_votes) > 1:
            return "conflicting_source_variant_answers"
        if variant_votes:
            if len(current_options) < 2:
                return "too_few_visible_options_for_source_variant"
            supporting_rows = next(iter(variant_votes.values()))
            supporting_answers = [
                _parse_pair_line(_resolved_stored_answer(row) or "")
                for row in supporting_rows
            ]
            supporting_answers = [pair for pair in supporting_answers if pair]
            has_other_saved_answer = any(
                answer_pair
                and not any(
                    _pair_matches_with_ocr_tolerance(answer_pair, supported_pair)
                    for supported_pair in supporting_answers
                )
                for row in exact_rows
                for answer_pair in [_parse_pair_line(_resolved_stored_answer(row) or "")]
            )
            if has_other_saved_answer:
                return "conflicting_source_variant_answers"
            # One exact, complete source record is enough when its saved answer
            # maps to one visible option; a different saved answer in another
            # source version remains a hard conflict.
            return "source_answer_matches_one_visible_option"
        if any_saved_answer:
            return "stored_answers_do_not_match_visible_options"
        route_decision = _build_designated_route_decision(
            result, exact_rows, current_options, summary
        )
        if route_decision:
            return "designated_route_source_decision_available"
        return "option_set_mismatch"

    if not any(_parse_pair_line(_resolved_stored_answer(row) or "") for row in matching_rows):
        return "stored_answer_not_mapped_to_a_choice"
    return "direct_decision_unresolved"


def direct_analogy_source_diagnostics(
    result: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return privacy-safe counts showing how exact source answers map to visible OCR choices."""
    if not result:
        return {
            "eligible_exact_rows": 0,
            "source_option_set_matches": 0,
            "resolved_answers": 0,
            "parsed_answers": 0,
            "mapped_answers": 0,
            "row_match_indexes": [],
        }

    exact_rows = [
        row for row in (result.get("exact_rows") or [])
        if (
            isinstance(row, dict)
            and not bool(row.get("incomplete"))
            and not bool(row.get("source_review_needs_review"))
            and not bool(str(row.get("source_review_warning") or "").strip())
        )
    ]
    options = result.get("options") or []
    relation_summary = _source_relation_for_stem(exact_rows)
    category_relation = _is_category_relation(relation_summary.get("relation"))
    current_set = tuple(sorted(
        _ocr_pair_signature(pair, undirected=category_relation)
        for pair in options
    ))
    source_set_matches = sum(
        _option_pair_set(
            row.get("options"),
            undirected=category_relation,
            ocr_tolerant=True,
        ) == current_set
        for row in exact_rows
    )

    resolved_count = 0
    parsed_count = 0
    mapped_count = 0
    row_match_indexes = []
    for row in exact_rows:
        answer_text = _resolved_stored_answer(row)
        if not answer_text:
            continue
        resolved_count += 1
        answer_pair = _parse_pair_line(answer_text)
        if not answer_pair:
            continue
        parsed_count += 1
        matches = [
            index for index, option in enumerate(options)
            if _pair_matches_with_ocr_tolerance(option, answer_pair)
        ]
        if not matches and category_relation:
            answer_signature = _ocr_pair_signature(answer_pair, undirected=True)
            matches = [
                index for index, option in enumerate(options)
                if _ocr_pair_signature(option, undirected=True) == answer_signature
            ]
        if len(matches) == 1:
            mapped_count += 1
        row_match_indexes.append({"id": row.get("id"), "indexes": matches})

    return {
        "eligible_exact_rows": len(exact_rows),
        "source_option_set_matches": source_set_matches,
        "resolved_answers": resolved_count,
        "parsed_answers": parsed_count,
        "mapped_answers": mapped_count,
        "row_match_indexes": row_match_indexes,
    }


def build_direct_analogy_decision(
    result: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Resolve an answer from an exact source stem when its saved answer maps
    unambiguously to a visible option. Reversed answer orientation is accepted
    only for an explicitly categorical, symmetric relationship. Conflicting
    direct source answers disable auto-resolution.
    """
    if not result:
        return None
    exact_rows = [
        row for row in (result.get("exact_rows") or [])
        if (
            isinstance(row, dict)
            and not bool(row.get("incomplete"))
            and not bool(row.get("source_review_needs_review"))
            and not bool(str(row.get("source_review_warning") or "").strip())
        )
    ]
    current_options = result.get("options") or []
    if not exact_rows or not current_options:
        return None

    stem_relation_summary = _source_relation_for_stem(exact_rows)
    relation_hint = stem_relation_summary.get("relation")
    if stem_relation_summary.get("conflict"):
        return {
            "status": "conflict",
            "reason": "conflicting_stem_relations",
            "relation_hint": None,
            "relations": stem_relation_summary.get("relations") or [],
            "matching_option_set_record_ids": [row.get("id") for row in exact_rows],
        }

    category_relation = _is_category_relation(relation_hint)
    current_option_set = tuple(sorted(
        _ocr_pair_signature(pair, undirected=category_relation)
        for pair in current_options
    ))
    matching_set_rows = []
    votes: Dict[int, List[Dict[str, Any]]] = {}

    for row in exact_rows:
        row_option_set = _option_pair_set(
            row.get("options"),
            undirected=category_relation,
            ocr_tolerant=True,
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
            if _pair_matches_with_ocr_tolerance(option, answer_pair)
        ]
        if not matches and category_relation:
            answer_undirected = _ocr_pair_signature(answer_pair, undirected=True)
            matches = [
                index for index, option in enumerate(current_options)
                if _ocr_pair_signature(option, undirected=True) == answer_undirected
            ]
        if len(matches) == 1:
            votes.setdefault(matches[0], []).append(row)

    if not matching_set_rows:
        # An exact stem can appear in multiple source versions with different
        # answer choices. Resolve only when the stored answer itself appears as
        # one visible choice in at least two independent source records.
        variant_votes: Dict[int, List[Dict[str, Any]]] = {}
        for row in exact_rows:
            answer_pair = _parse_pair_line(_resolved_stored_answer(row) or "")
            if not answer_pair:
                continue
            matches = [
                index for index, option in enumerate(current_options)
                if _pair_matches_with_ocr_tolerance(option, answer_pair)
            ]
            if len(matches) == 1:
                variant_votes.setdefault(matches[0], []).append(row)

        if not variant_votes:
            route_decision = _build_designated_route_decision(
                result,
                exact_rows,
                current_options,
                stem_relation_summary,
            )
            return route_decision
        if len(variant_votes) > 1:
            return {
                "status": "conflict",
                "reason": "source_variant_answers_match_different_visible_options",
                "relation_hint": relation_hint,
                "matching_option_set_record_ids": [],
                "candidate_option_indexes": sorted(variant_votes),
                "vote_counts": {index: len(rows) for index, rows in variant_votes.items()},
            }

        if len(current_options) < 2:
            return None
        option_index, supporting_rows = next(iter(variant_votes.items()))
        supporting_answers = [
            _parse_pair_line(_resolved_stored_answer(row) or "")
            for row in supporting_rows
        ]
        supporting_answers = [pair for pair in supporting_answers if pair]
        conflicting_saved_answers = [
            row for row in exact_rows
            if (
                (answer_pair := _parse_pair_line(_resolved_stored_answer(row) or ""))
                and not any(
                    _pair_matches_with_ocr_tolerance(answer_pair, supported_pair)
                    for supported_pair in supporting_answers
                )
            )
        ]
        if conflicting_saved_answers:
            return None

        option_evidence = next(
            (
                item for item in (result.get("option_relation_evidence") or [])
                if item.get("option_index") == option_index
            ),
            None,
        )
        if option_evidence:
            option_relation = option_evidence.get("relation")
            option_keys = set(option_evidence.get("semantic_keys") or [])
            stem_keys = set(stem_relation_summary.get("semantic_keys") or [])
            relation_conflict = bool(option_evidence.get("conflict"))
            relation_mismatch = bool(
                relation_hint
                and stem_keys
                and option_relation
                and option_keys
                and not (stem_keys & option_keys)
                and not (
                    _is_category_relation(relation_hint)
                    and _is_category_relation(option_relation)
                )
            )
            if relation_conflict or relation_mismatch:
                return {
                    "status": "conflict",
                    "reason": "stored_answer_conflicts_with_relation_evidence",
                    "relation_hint": relation_hint,
                    "option_relation": option_relation,
                    "option_index": option_index,
                    "matching_option_set_record_ids": [],
                    "supporting_record_ids": [row.get("id") for row in supporting_rows],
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
            "matching_option_set_record_ids": [],
            "matched_by_source_answer_variant": True,
            "all_supporting_records_unverified": all(
                not bool(row.get("verified")) for row in supporting_rows
            ),
            "all_supporting_pages_pending": all(
                str(row.get("page_audit_status") or "pending") == "pending"
                for row in supporting_rows
            ),
        }

    if not votes:
        return None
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
            if item.get("option_index") == option_index
        ),
        None,
    )
    if option_evidence:
        option_relation = option_evidence.get("relation")
        option_keys = set(option_evidence.get("semantic_keys") or [])
        stem_keys = set(stem_relation_summary.get("semantic_keys") or [])
        relation_conflict = bool(option_evidence.get("conflict"))
        relation_mismatch = bool(
            relation_hint
            and stem_keys
            and option_relation
            and option_keys
            and not (stem_keys & option_keys)
            and not (
                _is_category_relation(relation_hint)
                and _is_category_relation(option_relation)
            )
        )
        if relation_conflict or relation_mismatch:
            return {
                "status": "conflict",
                "reason": "stored_answer_conflicts_with_relation_evidence",
                "relation_hint": relation_hint,
                "option_relation": option_relation,
                "option_index": option_index,
                "matching_option_set_record_ids": [row.get("id") for row in matching_set_rows],
                "supporting_record_ids": [row.get("id") for row in supporting_rows],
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
    """Aggregate exact ordered-pair relation labels without collapsing real conflicts."""
    relations = [
        row.get("analogy_evidence", {}).get("relation_hint") or _relation_hint(row)
        for row in rows or []
    ]
    return _summarize_relations(relations)


def _clean_model_answer_text(answer_text: Any) -> str:
    """Normalize presentation artifacts before parsing model option-analysis lines."""
    text = re.sub(r"<[^>]+>", "", str(answer_text or ""))
    text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•▪◦‣]+\s*)+", "", line)
        line = re.sub(r"^\s*\d+\s*[.)\-]\s*", "", line)
        cleaned_lines.append(line.strip())
    return "\n".join(cleaned_lines)


def _normalize_model_option_label(value: Any) -> str:
    """Map Arabic and Latin A-F option labels to canonical Arabic labels."""
    label = str(value or "").strip()
    english = {"A": "أ", "B": "ب", "C": "ج", "D": "د", "E": "هـ", "F": "و"}
    if label.upper() in english:
        return english[label.upper()]
    if label in {"إ", "آ", "ا"}:
        return "أ"
    return label


def _selected_option_from_answer(answer_text: Any, options: List[Dict[str, str]]) -> Optional[int]:
    """Read a model-selected option label only when it maps to the current option list."""
    text = _clean_model_answer_text(answer_text)
    # Never infer a selected answer from the first option-description line.
    # Only an explicit final-answer label is safe when the model has listed all
    # choices, because the first listed choice is not necessarily its selection.
    answer_pattern = re.compile(
        r"(?:الإجابة(?:\s+(?:الصحيحة|النهائية|المعتمدة))?|"
        r"الاختيار\s+(?:الصحيح|المعتمد)|الجواب)"
        r"[^\n]{0,100}?((?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]))\s*[).:：]"
    )
    matches = list(answer_pattern.finditer(text))
    if matches:
        label = matches[-1].group(1)
    else:
        # Permit a bare answer only when it is the sole labelled option line.
        # If the model listed several choices but omitted a final answer, do
        # not mistake the first or last item in that breakdown for its choice.
        bare_pattern = re.compile(
            r"^\s*((?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]))\s*[).:：]\s*(.+)$",
            re.MULTILINE,
        )
        bare_matches = list(bare_pattern.finditer(text))
        if len(bare_matches) != 1:
            return None
        label = bare_matches[0].group(1)
    normalized = _normalize_model_option_label(label)
    matches = [
        index for index, option in enumerate(options)
        if _option_label_for_pair(option, index) == normalized
    ]
    return matches[0] if len(matches) == 1 else None


def _model_inferred_relation(answer_text: Any) -> Optional[str]:
    """Extract a model-inferred relation without presenting it as a database fact."""
    text = re.sub(r"<[^>]+>", "", str(answer_text or ""))
    text = re.sub(r"[\u200e\u200f\u2066-\u2069]", "", text)
    for line in text.splitlines():
        match = re.match(r"^\s*(?:العلاقة|العلاقه)\s*[:：]\s*(.*?)\s*$", line)
        if not match:
            continue
        relation = match.group(1).strip(" :-—؛،.")
        relation = re.sub(
            r"\s*[\(\[]?استنتاج\s+لغوي[^\)\]]*[\)\]]?\s*$",
            "",
            relation,
        ).strip(" :-—؛،.")
        if not relation or normalize_phrase(relation) in {
            "غير مسجلة", "غير مسجل", "غير محددة", "غير محدد",
            "لا توجد علاقة", "غير معروفة", "غير معروف",
        }:
            return None
        return relation[:120]
    return None


def _model_answer_explanation(answer_text: Any) -> Optional[str]:
    """Extract the concise reason following the model's final analogy choice."""
    text = re.sub(r"<[^>]+>", "", str(answer_text or ""))
    text = re.sub(r"[\u200e\u200f\u2066-\u2069]", "", text)
    for line in text.splitlines():
        match = re.match(
            r"^\s*(?:سبب الاختيار|سبب الإجابة|وجه المطابقة|التفسير المختصر)\s*[:：]\s*(.*?)\s*$",
            line,
        )
        if match:
            reason = match.group(1).strip()
            return reason[:320] or None
    return None


def _source_answer_explanation(decision: Optional[Dict[str, Any]]) -> Optional[str]:
    """Use an explanation tied to the same direct source row, not a different example."""
    if not decision or decision.get("status") != "supported":
        return None
    for explanation in decision.get("supporting_explanations") or []:
        value = re.sub(r"\s+", " ", str(explanation or "")).strip()
        if not value:
            continue
        parenthetical = re.search(r"\(([^()]{8,320})\)", value)
        if parenthetical:
            reason = parenthetical.group(1).strip()
            if len(reason.split()) >= 4:
                return reason[:320]
        value = re.sub(r"^(?:العلاقة|علاقة)\s*[:：]?\s*[^.؛،]{1,80}[.؛،]?\s*", "", value)
        if len(value.split()) >= 4:
            return value[:320]
    return None


def _model_option_analysis(
    answer_text: Any,
    options: List[Dict[str, str]],
) -> Dict[int, Dict[str, Optional[str]]]:
    """Read explicit option judgments, including concise judgments under the analysis heading."""
    text = _clean_model_answer_text(answer_text)
    lines = text.splitlines()
    analysis_headings = (
        "تحليل الخيارات",
        "مقارنة الخيارات",
        "فحص الخيارات",
        "تقييم الخيارات",
        "مراجعة الخيارات",
    )
    analysis_start = next(
        (
            index for index, line in enumerate(lines)
            if any(heading in normalize_phrase(line) for heading in analysis_headings)
        ),
        None,
    )
    analysis_section = analysis_start is not None
    if analysis_section:
        lines = lines[analysis_start + 1:]

    output: Dict[int, Dict[str, Optional[str]]] = {}
    duplicate_indexes = set()
    for line in lines:
        match = re.match(
            r"^\s*(أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f])\s*[).:：\-]\s*(.+?)\s*$",
            line,
        )
        if not match:
            continue
        raw_label, description = match.groups()
        label = _normalize_model_option_label(raw_label)
        matching_indexes = [
            index for index, option in enumerate(options)
            if _option_label_for_pair(option, index) == label
        ]
        if len(matching_indexes) != 1:
            continue
        option_index = matching_indexes[0]
        expected = options[option_index]["display"]

        # Outside the dedicated analysis section, retain the strict exact-text
        # check. Inside it, the option letter identifies the already-listed
        # visible choice; models may omit repeating its full text or normalize
        # malformed OCR punctuation in the analysis line.
        explicit_judgment = bool(re.search(
            r"[\[\(]?\s*الحكم\s*[:：]\s*"
            r"(?:لا\s+)?(?:يطابق|يتطابق|تطابق|ينطبق|يتوافق|مطابق|متوافق|مماثل)",
            description,
        ))
        if normalize_phrase(description).startswith(normalize_phrase(expected)):
            remainder = description[len(expected):].strip()
        elif analysis_section or explicit_judgment:
            remainder = description.strip()
        else:
            continue

        negative_pattern = (
            r"(?:لا\s+(?:يطابق|تطابق|يتطابق|ينطبق|يتوافق|يشبه|يماثل)|"
            r"غير\s+(?:مطابق|متوافق|مماثل)|ليس\s+(?:مطابق|متوافق|مماثل)|"
            r"مختلف(?:ة)?|لا\s+يناسب)"
        )
        positive_pattern = (
            r"(?:يطابق|تطابق|يتطابق|ينطبق|يناسب|يتوافق|تتوافق|يشبه|يماثل|"
            r"مطابق(?:ة)?|متوافق(?:ة)?|مماثل(?:ة)?|نفس\s+العلاقة)"
        )
        negative = bool(re.search(negative_pattern, remainder))
        positive = not negative and bool(re.search(positive_pattern, remainder))
        status = "لا يطابق" if negative else "يطابق" if positive else None
        relation = re.sub(
            r"[\(\[]?\s*" + negative_pattern + r"\s*[\)\]]?",
            "",
            remainder,
        )
        relation = re.sub(
            r"[\(\[]?\s*" + positive_pattern + r"\s*[\)\]]?",
            "",
            relation,
        )
        relation = re.sub(r"\s+", " ", relation).strip(" :-—؛،.()[]")

        if option_index in output:
            duplicate_indexes.add(option_index)
            continue
        output[option_index] = {
            "relation": relation or None,
            "status": status,
        }

    for option_index in duplicate_indexes:
        output[option_index] = {"relation": None, "status": None}
    return output


def _unique_model_matching_option(
    analysis: Dict[int, Dict[str, Optional[str]]],
    option_count: int,
) -> Optional[int]:
    """Select only when all options are explicitly classified and exactly one matches."""
    if option_count < 2 or len(analysis) != option_count:
        return None
    statuses = [analysis.get(index, {}).get("status") for index in range(option_count)]
    if any(status not in {"يطابق", "لا يطابق"} for status in statuses):
        return None
    matching = [index for index, status in enumerate(statuses) if status == "يطابق"]
    return matching[0] if len(matching) == 1 else None


def _analogy_source_family(relation: Any) -> Optional[str]:
    """Map only well-known source relation labels to a strict comparison family."""
    key = _relation_semantic_key(relation)
    return {
        "category": "category",
        "part-of": "part_whole",
        "contains": "container_contents",
        "group-of": "group_of",
        "type-of": "type_of",
        "movement-in": "movement_location",
        "synonym": "synonym",
    }.get(key)


def _analogy_source_profile(relation: Any) -> Optional[Dict[str, str]]:
    """Return directional profiles only for explicit, unambiguous source labels."""
    key = _relation_semantic_key(relation)
    return {
        "part-of": {
            "family": "part_whole",
            "direction": "part_to_whole",
            "mechanism": "part_of",
        },
        "contains": {
            "family": "container_contents",
            "direction": "whole_to_contents",
            "mechanism": "containment",
        },
    }.get(key)


def _profile_token(value: Any) -> str:
    """Normalize one structured relation-profile field to a compact stable token."""
    token = str(value or "").strip().casefold()
    token = re.sub(r"[^a-z0-9_]+", "_", token)
    return token.strip("_")


def format_structured_analogy_answer(
    raw_response: Any,
    result: Optional[Dict[str, Any]],
) -> str:
    """Validate every analogy option against a multi-dimensional relation profile."""
    if not result or not result.get("stem") or not result.get("options"):
        return "تعذر حسم سؤال التناظر من البيانات المتاحة."

    direct_decision = build_direct_analogy_decision(result)
    if direct_decision and direct_decision.get("status") == "supported":
        return format_direct_analogy_answer(result)
    if direct_decision and direct_decision.get("status") == "conflict":
        return format_verbal_answer_with_database_relations("", result)

    raw = str(raw_response or "").strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    try:
        payload = json.loads(match.group(0) if match else raw)
    except (TypeError, ValueError):
        payload = None

    stem = result["stem"]
    options = result["options"]
    source_relation = result.get("stem_relation_evidence") or {}
    source_family = (
        _analogy_source_family(source_relation.get("relation"))
        if source_relation.get("relation") and not source_relation.get("conflict")
        else None
    )
    source_profile = (
        _analogy_source_profile(source_relation.get("relation"))
        if source_relation.get("relation") and not source_relation.get("conflict")
        else None
    )

    def unresolved(reason: str, relation_text: Optional[str] = None) -> str:
        displayed_relation = relation_text or source_relation.get("relation")
        lines = [stem["display"]]
        if displayed_relation:
            provenance = (
                "من المصدر"
                if displayed_relation == source_relation.get("relation")
                else "استنتاج لغوي"
            )
            lines.append(f"العلاقة: {displayed_relation} ({provenance}).")
        else:
            lines.append("العلاقة: غير محسومة.")
        lines.extend(["", "الإجابة: غير محسومة؛ " + reason])
        return "\n".join(lines)

    if source_relation.get("conflict"):
        return unresolved("توجد علاقات مصدرية مختلفة للزوج الأصلي.")
    if not isinstance(payload, dict):
        return unresolved("تعذر التحقق من تحليل الخيارات المنظم؛ لن أخمّن.")

    stem_profile = payload.get("stem_relation")
    option_entries = payload.get("options")
    if not isinstance(stem_profile, dict) or not isinstance(option_entries, list):
        return unresolved("تحليل العلاقة أو قائمة الخيارات ناقصة.")
    stem_description = str(stem_profile.get("description") or "").strip()
    profile_fields = ("family", "direction", "mechanism", "intervention")
    normalized_stem_profile = {
        field: _profile_token(stem_profile.get(field))
        for field in profile_fields
    }
    if not stem_description or any(not value for value in normalized_stem_profile.values()):
        return unresolved("لم تُحدَّد آلية العلاقة واتجاهها بدقة.")
    if (
        normalized_stem_profile["family"] in {"other", "unknown"}
        or normalized_stem_profile["mechanism"] in {
            "other", "unknown", "transformation", "change", "general", "association"
        }
        or normalized_stem_profile["direction"] in {"unknown", "general"}
        or normalized_stem_profile["intervention"] not in {
            "natural", "human_mediated", "tool_mediated", "not_applicable"
        }
    ):
        return unresolved("وصف العلاقة عام أو غير محدد بما يكفي للمقارنة.")
    if source_profile and any(
        normalized_stem_profile[field] != expected
        for field, expected in source_profile.items()
    ):
        return unresolved(
            "تحليل النموذج لا يحافظ على اتجاه وآلية العلاقة المحددة صراحة في المصدر.",
            stem_description,
        )
    if (
        source_family
        and not source_profile
        and normalized_stem_profile["family"] != source_family
    ):
        return unresolved(
            "التصنيف الذي استنتجه النموذج لا يتفق مع العلاقة المحددة في المصدر.",
            stem_description,
        )
    if len(option_entries) != len(options):
        return unresolved("عدد أحكام الخيارات لا يطابق الخيارات الظاهرة.", stem_description)

    labels = [
        _option_label_for_pair(option, index)
        for index, option in enumerate(options)
    ]
    expected_labels = [
        _LETTERS[index] if index < len(_LETTERS) else str(index + 1)
        for index in range(len(options))
    ]
    if labels != expected_labels:
        return unresolved(
            "لم تُقرأ جميع أحرف الخيارات بالتتابع؛ لا يمكن التأكد من أن الخيار المطابق وحيد."
        )
    option_evidence = {
        int(item.get("option_index")): item
        for item in (result.get("option_relation_evidence") or [])
        if isinstance(item, dict) and item.get("option_index") is not None
    }
    matched_indexes = []
    uncertain_indexes = []
    rendered_options = []

    for index, (option, entry) in enumerate(zip(options, option_entries)):
        if not isinstance(entry, dict):
            return unresolved("أحد أحكام الخيارات غير صالح.", stem_description)
        if str(entry.get("label") or "").strip() != labels[index]:
            return unresolved("ترتيب أو أحرف الخيارات في التحليل لا تطابق الصورة.", stem_description)
        supplied_pair = _parse_pair_line(str(entry.get("pair") or ""))
        if not supplied_pair or supplied_pair["signature"] != option["signature"]:
            return unresolved("نص أحد الخيارات في التحليل لا يطابق نص السؤال.", stem_description)

        profile = {
            field: _profile_token(entry.get(field))
            for field in profile_fields
        }
        if any(not value for value in profile.values()):
            return unresolved("آلية علاقة أحد الخيارات أو اتجاهها غير محدد.", stem_description)
        if (
            profile["family"] in {"other", "unknown"}
            or profile["mechanism"] in {"other", "unknown", "transformation", "change", "general", "association"}
            or profile["direction"] in {"unknown", "general"}
            or profile["intervention"] not in {
                "natural", "human_mediated", "tool_mediated", "not_applicable"
            }
        ):
            return unresolved("تحليل أحد الخيارات استخدم علاقة عامة أو غير محددة.", stem_description)

        # The analogy is defined by its semantic family, direction, and
        # relation mechanism. Natural vs human-mediated production can differ
        # while preserving the same source-to-result analogy (water -> ice,
        # fruit -> juice); keep intervention as explanatory metadata only.
        core_profile_fields = ("family", "direction", "mechanism")
        profile_matches = all(
            profile[field] == normalized_stem_profile[field]
            for field in core_profile_fields
        )
        intervention_differs = (
            profile["intervention"] != normalized_stem_profile["intervention"]
        )
        model_matches = entry.get("matches")
        if not isinstance(model_matches, bool):
            return unresolved("حكم المطابقة لأحد الخيارات غير صالح.", stem_description)

        evidence = option_evidence.get(index)
        source_conflict = bool(evidence and evidence.get("conflict"))
        source_family_for_option = None
        if evidence and evidence.get("records"):
            source_family_for_option = _analogy_source_family(evidence.get("relation"))
        if source_conflict:
            uncertain_indexes.append(index)
            status = "غير محسوم"
        elif profile_matches and model_matches:
            if source_family and source_family_for_option and source_family_for_option != source_family:
                status = "لا يطابق"
            else:
                matched_indexes.append(index)
                status = "يطابق"
        elif profile_matches and not model_matches:
            uncertain_indexes.append(index)
            status = "غير محسوم"
        else:
            # A broad model claim is rejected when the direction, mechanism,
            # or semantic family differs.
            status = "لا يطابق"

        description = str(entry.get("description") or "").strip()
        reason = str(entry.get("reason") or "").strip()
        relation_display = description or (
            f"{profile['family']} / {profile['direction']} / {profile['mechanism']}"
        )
        line = f"{labels[index]}) {option['display']} — العلاقة: {relation_display} ({status})"
        if intervention_differs and profile_matches:
            line += " — تختلف وسيلة حدوثها عن الزوج الأصلي"
        if reason:
            line += f" — {reason[:240]}"
        rendered_options.append(line)

    lines = [
        stem["display"],
        f"العلاقة: {stem_description}"
        + (" (متوافقة مع ملاحظة المصدر)." if source_family else " (استنتاج لغوي)."),
        "",
        *rendered_options,
        "",
    ]
    if uncertain_indexes:
        lines.append("الإجابة: غير محسومة؛ يوجد تعارض أو نقص في تحليل علاقة خيار واحد على الأقل.")
    elif len(matched_indexes) == 1:
        index = matched_indexes[0]
        lines.append(f"الإجابة: {labels[index]}) {options[index]['display']}")
        reason = str(option_entries[index].get("reason") or "").strip()
        if reason:
            lines.extend(["", f"سبب الاختيار: {reason[:320]}"])
    elif len(matched_indexes) > 1:
        lines.append("الإجابة: غير محسومة؛ أكثر من خيار يطابق العلاقة بالمواصفات نفسها.")
    else:
        lines.append("الإجابة: غير محسومة؛ لا يوجد خيار ثبت أنه يطابق العلاقة الدقيقة.")
    return "\n".join(lines)



def should_retry_structured_analogy_answer(answer_text: Any) -> bool:
    """Retry only recoverable model-output/schema failures, never real ambiguity."""
    text = str(answer_text or "")
    retryable_reasons = (
        "تعذر التحقق من تحليل الخيارات المنظم",
        "تحليل العلاقة أو قائمة الخيارات ناقصة",
        "عدد أحكام الخيارات لا يطابق الخيارات الظاهرة",
        "أحد أحكام الخيارات غير صالح",
        "آلية علاقة أحد الخيارات أو اتجاهها غير محدد",
        "تحليل أحد الخيارات استخدم علاقة عامة أو غير محددة",
        "لم تُحدَّد آلية العلاقة واتجاهها بدقة",
        "وصف العلاقة عام أو غير محدد بما يكفي للمقارنة",
        "ترتيب أو أحرف الخيارات في التحليل لا تطابق الصورة",
        "نص أحد الخيارات في التحليل لا يطابق نص السؤال",
        "حكم المطابقة لأحد الخيارات غير صالح",
        "التصنيف الذي استنتجه النموذج لا يتفق مع العلاقة المحددة في المصدر",
        "تحليل النموذج لا يحافظ على اتجاه وآلية العلاقة المحددة صراحة في المصدر",
    )
    return any(reason in text for reason in retryable_reasons)



def format_verbal_answer_with_database_relations(
    answer_text: Any, result: Optional[Dict[str, Any]]
) -> str:
    """Render stem, relation, every option, stored option relations, then answer."""
    if not result or not result.get("stem") or not result.get("options"):
        return str(answer_text or "")

    stem = result["stem"]
    options = result["options"]
    exact_rows = result.get("exact_rows") or []
    model_relation = _model_inferred_relation(answer_text)
    model_option_analysis = _model_option_analysis(answer_text, options)
    stem_evidence = (
        result.get("stem_relation_evidence")
        or _source_relation_for_stem(exact_rows)
    )
    decision = build_direct_analogy_decision(result)

    selected_index = None
    selection_state = None
    guard_blocked = str(answer_text or "").lstrip().startswith("لا أستطيع اعتماد الخيار")
    if decision and decision.get("status") == "supported":
        selected_index = int(decision["option_index"])
        selection_state = "source"
    elif decision and decision.get("status") == "conflict":
        selection_state = "conflict"
    else:
        relation = stem_evidence.get("relation")
        stem_semantic_keys = set(stem_evidence.get("semantic_keys") or [])
        candidates = []
        option_evidence_items = result.get("option_relation_evidence") or []
        option_evidence_by_index = {
            int(item["option_index"]): item
            for item in option_evidence_items
            if isinstance(item, dict) and item.get("option_index") is not None
        }

        # Prefer a direct relationship recorded for the option itself.
        if relation and stem_semantic_keys:
            for evidence in option_evidence_items:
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

        candidates = sorted(set(candidates))
        if len(candidates) == 1:
            selected_index = candidates[0]
            selection_state = "relation"
        elif guard_blocked:
            selection_state = "guard"

    # A rejected final answer does not invalidate a complete, independent
    # option-by-option analysis. Accept its unique positive option only when
    # every visible option was explicitly classified and exactly one matches.
    if selected_index is None and selection_state == "guard":
        analysed_index = _unique_model_matching_option(
            model_option_analysis, len(options)
        )
        if analysed_index is not None:
            selected_index = analysed_index
            selection_state = "model_analysis"

    if selected_index is None and not selection_state and not guard_blocked:
        selected_index = _selected_option_from_answer(answer_text, options)
        selection_state = "model" if selected_index is not None else None
    if selected_index is None and not selection_state and not guard_blocked:
        selected_index = _unique_model_matching_option(
            model_option_analysis, len(options)
        )
        selection_state = "model_analysis" if selected_index is not None else None

    lines = [stem["display"]]
    if stem_evidence.get("conflict"):
        variants = " / ".join(stem_evidence.get("relations") or [])
        lines.append(f"العلاقة: توجد علاقات مختلفة مسجلة: {variants}.")
    elif stem_evidence.get("relation"):
        lines.append(f"العلاقة: {stem_evidence['relation']}")
    elif model_relation:
        lines.append(f"العلاقة: {model_relation} (استنتاج لغوي)")
    else:
        lines.append("العلاقة: غير محسومة من الأدلة المتاحة.")

    lines.append("")
    for index, option in enumerate(options):
        label = _option_label_for_pair(option, index)
        lines.append(f"{label}) {option['display']}")

    lines.append("")
    if selection_state == "conflict":
        lines.append("الإجابة: غير محسومة؛ توجد إجابات متعارضة في سجلات السؤال المطابقة أو تعارض بين مفتاح الإجابة والعلاقة.")
    elif selection_state == "guard":
        lines.append("الإجابة: غير محسومة؛ لم يثبت أن الخيار المختار يطابق العلاقة وحده.")
    elif selected_index is not None:
        option = options[selected_index]
        label = _option_label_for_pair(option, selected_index)
        lines.append(f"الإجابة: {label}) {option['display']}")
        explanation = _model_answer_explanation(answer_text)
        if not explanation and decision and decision.get("status") == "supported":
            explanation = (
                decision.get("answer_explanation")
                or _build_analogy_answer_explanation(
                    stem, option,
                    decision.get("relation_hint") or stem_evidence.get("relation"),
                )
            )
            if not explanation and not decision.get("matched_by_source_explanation"):
                explanation = _source_answer_explanation(decision)
        if explanation:
            lines.extend(["", f"سبب الاختيار: {explanation}"])
    else:
        lines.append("الإجابة: لم أتمكن من حسم خيار من المعطيات المتاحة.")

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
    label = _option_label_for_pair(pair, index)
    return format_verbal_answer_with_database_relations(
        f"الإجابة الصحيحة: {label}) {pair['display']}",
        result,
    )


def verbal_answer_consistency_diagnostics(
    answer_text: Any,
    options: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Return non-content diagnostics explaining why the model-answer guard accepted or withheld."""
    text = _clean_model_answer_text(answer_text)
    answer_pattern = re.compile(
        r"(?:الإجابة(?:\s+(?:الصحيحة|النهائية|المعتمدة))?|"
        r"الخيار\s+الأقرب(?:\s+أو\s+المعتمد)?|"
        r"الخيار\s+المعتمد|الاختيار\s+(?:الصحيح|المعتمد))"
        r"[^\n]{0,100}?((?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]))\s*[).:：]"
    )
    selected = list(answer_pattern.finditer(text))
    label = _normalize_model_option_label(selected[-1].group(1)) if selected else None
    analysis: Dict[int, Dict[str, Optional[str]]] = {}
    unique_index = None
    selected_index = None
    accepted = False
    if options:
        analysis = _model_option_analysis(text, options)
        unique_index = _unique_model_matching_option(analysis, len(options))
        selected_index = _selected_option_from_answer(text, options)
        accepted = (
            unique_index is not None
            and selected_index is not None
            and selected_index == unique_index
            and _option_label_for_pair(options[selected_index], selected_index) == label
        )
    else:
        nonmatching_labels = set()
        matching_labels = set()
        option_line_re = re.compile(
            r"^\s*(?:الخيار\s+)?((?:أ|إ|آ|ا|ب|ج|د|هـ|و|[A-Fa-f]))\s*[).:：\-]\s*(.+)$"
        )
        negative_pattern = (
            r"(?:لا\s+(?:يطابق|تطابق|يتطابق|ينطبق|يتوافق|يشبه|يماثل)|"
            r"غير\s+(?:مطابق|متوافق|مماثل)|ليس\s+(?:مطابق|متوافق|مماثل)|"
            r"مختلف(?:ة)?|لا\s+يناسب)"
        )
        positive_pattern = (
            r"(?:يطابق|تطابق|يتطابق|ينطبق|يناسب|يتوافق|تتوافق|يشبه|يماثل|"
            r"مطابق(?:ة)?|متوافق(?:ة)?|مماثل(?:ة)?|نفس\s+العلاقة)"
        )
        for line in text.splitlines():
            option_match = option_line_re.match(line)
            if not option_match:
                continue
            raw_label, description = option_match.groups()
            option_label = _normalize_model_option_label(raw_label)
            negative = bool(re.search(negative_pattern, description))
            positive = not negative and bool(re.search(positive_pattern, description))
            if negative:
                nonmatching_labels.add(option_label)
                matching_labels.discard(option_label)
            elif positive:
                matching_labels.add(option_label)
        accepted = (
            label not in nonmatching_labels
            and len(matching_labels) == 1
            and label in matching_labels
        )
        analysis = {
            index: {"status": "يطابق" if option_label in matching_labels else "لا يطابق"}
            for index, option_label in enumerate(sorted(matching_labels | nonmatching_labels))
        }
    return {
        "has_final_answer_label": bool(selected),
        "answer_label": label,
        "selected_option_index": selected_index,
        "unique_analysis_index": unique_index,
        "analysis_count": len(analysis),
        "analysis_statuses": {
            str(index): item.get("status")
            for index, item in sorted(analysis.items())
        },
        "accepted": accepted,
    }


def build_verbal_option_recheck_prompt(
    question_text: Any,
    evidence_context: Any,
    previous_answer: Any,
) -> str:
    """Ask for one compact, fully labelled re-analysis when the first option audit is incomplete."""
    return (
        "هذه مراجعة تحقق ثانية لسؤال تناظر لفظي؛ الرد السابق لم يصنّف كل الخيارات بصورة قابلة للتحقق. "
        "أعد الحل من الزوج الأصلي، ولا تتمسك بإجابتك السابقة لمجرد أنك ذكرتها.\n"
        "ابدأ بعلاقة واحدة دقيقة ومحددة للزوج الأصلي، مع الحفاظ على اتجاه الطرفين. "
        "بعدها افحص كل خيار ظاهر على حدة بالعلاقة نفسها، لا بعلاقة عامة فضفاضة.\n"
        "يجب أن يكون التنسيق حرفيًا بهذا الترتيب:\n"
        "العلاقة: [العلاقة الدقيقة]\n"
        "تحليل الخيارات للتحقق:\n"
        "أ) [الحكم: لا يطابق] [وصف علاقة الخيار]\n"
        "ب) [الحكم: لا يطابق] [وصف علاقة الخيار]\n"
        "ج) [الحكم: يطابق] [وصف علاقة الخيار]\n"
        "د) [الحكم: لا يطابق] [وصف علاقة الخيار]\n"
        "الإجابة الصحيحة: ج) [نص الخيار كما ورد]\n"
        "سبب الاختيار: [مقارنة موجزة توضح سبب انطباق العلاقة]\n"
        "استبدل الأحرف وترتيبها وفق الخيارات الفعلية في السؤال؛ المثال أعلاه قالب فقط وليس إجابة. "
        "اكتب سطرًا واحدًا لكل خيار ظاهر، وبالحرف والنص الصحيحين. "
        "لا تكرر الخيار أو تسقطه. استخدم داخل الحكم إحدى العبارتين حرفيًا فقط: "
        "[الحكم: يطابق] أو [الحكم: لا يطابق]. "
        "إذا بقيت العلاقة ملتبسة، أو لم تستطع الحكم على جميع الخيارات، أو ظهر أكثر من خيار مطابق، "
        "فلا تكتب حرف إجابة نهائيًا؛ اكتب (الإجابة: غير محسومة) واذكر موضع الالتباس بدل التخمين.\n\n"
        "نص السؤال الأصلي وخياراته:\n"
        + str(question_text or "").strip()
        + "\n\nأدلة قاعدة البيانات؛ استخدمها بقدر ما تطابق السؤال ولا تنسب الاستنتاج اللغوي إليها:\n"
        + str(evidence_context or "لا توجد أدلة محفوظة متاحة.")
        + "\n\nالمحاولة السابقة للمراجعة فقط وليست مرجعًا ملزمًا:\n"
        + str(previous_answer or "")[:3000]
    )


def guard_verbal_answer_consistency(
    answer_text: Any,
    options: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Require a uniquely supported model choice, using the actual current option labels."""
    original_text = str(answer_text or "")
    diagnostics = verbal_answer_consistency_diagnostics(original_text, options)
    if not diagnostics["has_final_answer_label"]:
        return original_text
    if not diagnostics["accepted"]:
        label = diagnostics["answer_label"] or "غير محدد"
        return (
            f"لا أستطيع اعتماد الخيار {label})؛ لأن التحليل لم يثبت أن هذا الخيار "
            "هو المطابق الوحيد لعلاقة الزوج الأصلي. لذلك لن أختار الخيار الأقرب بالتخمين، "
            "ويجب إعادة فحص العلاقة ومقارنة الخيارات أو الرجوع إلى نسخة السؤال في المصدر."
            "\n\nتحليل النموذج الذي لم يُعتمد كإجابة نهائية:\n"
            + original_text
        )
    return original_text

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
        "source_file,source_page_id,question_order,incomplete"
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


def _recover_analogy_query_from_source_rows(
    query_text: str,
    source_rows: Optional[List[Dict[str, Any]]],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Seed direct source evidence only when every visible choice matches one saved version.

    OCR omissions are preserved as omissions: this function never fills, reorders,
    or renumbers choices from a stored version. The source row can support a direct
    answer only when the photographed options are complete and match in order.
    Partial visible choices continue through evidence-based model reasoning.
    """
    parsed = parse_analogy_pairs(query_text)
    if not parsed:
        return None
    stem, observed_options = parsed[0], parsed[1:]
    candidates: Dict[
        Tuple[Any, ...], List[Tuple[Dict[str, Any], List[Dict[str, str]]]]
    ] = {}
    for row in source_rows or []:
        if (
            not isinstance(row, dict)
            or bool(row.get("incomplete"))
            or bool(row.get("needs_image"))
            or bool(row.get("source_review_needs_review"))
            or bool(str(row.get("source_review_warning") or "").strip())
        ):
            continue
        source_stem = _parse_pair_line(row.get("question_text") or "")
        if not source_stem or source_stem["signature"] != stem["signature"]:
            continue
        option_texts = _as_option_texts(row.get("options"))
        option_pairs = [_parse_pair_line(value) for value in option_texts]
        if len(option_pairs) < 2 or any(pair is None for pair in option_pairs):
            continue
        normalized_pairs = [pair for pair in option_pairs if pair is not None]
        option_set = tuple(sorted(_ocr_pair_signature(pair) for pair in normalized_pairs))
        candidates.setdefault(option_set, []).append((row, normalized_pairs))

    if not candidates:
        return None

    def contains_observed_choices(
        canonical_options: List[Dict[str, str]],
    ) -> bool:
        if len(observed_options) > len(canonical_options):
            return False
        remaining = [_ocr_pair_signature(pair) for pair in canonical_options]
        for observed in observed_options:
            try:
                remaining.remove(_ocr_pair_signature(observed))
            except ValueError:
                return False
        return True

    # Source recovery may confirm a complete, already-readable option set, but
    # must never fill missing choices or reorder the options visible to the user.
    matching_sets = [
        option_set
        for option_set, records in candidates.items()
        if contains_observed_choices(records[0][1])
    ]
    if not observed_options or len(matching_sets) != 1:
        return None

    selected_records = candidates[matching_sets[0]]
    canonical_options = selected_records[0][1]
    observed_signatures = [_ocr_pair_signature(pair) for pair in observed_options]
    canonical_signatures = [_ocr_pair_signature(pair) for pair in canonical_options]
    if observed_signatures != canonical_signatures:
        return None
    # Keep the student's actual OCR text and original labels. The source rows
    # are evidence only; they are not permission to invent omitted distractors.
    return query_text, [item[0] for item in selected_records]


def search_verbal_analogy_evidence(
    supabase_client: Any,
    query_text: str,
    match_count: int = 18,
    source_rows: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieve exact-stem records and cross-question evidence for every choice pair."""
    working_query = query_text
    pairs = parse_analogy_pairs(working_query)
    source_option_fallback = False
    source_seed_rows: List[Dict[str, Any]] = []
    recovered = _recover_analogy_query_from_source_rows(query_text, source_rows)
    if recovered:
        working_query, source_seed_rows = recovered
        pairs = parse_analogy_pairs(working_query)
        source_option_fallback = True
    elif len(pairs) < 2:
        return None
    elif not is_verbal_analogy_question(working_query):
        return None
    if len(pairs) < 2 or not is_verbal_analogy_question(working_query):
        return None

    # Keep relevant Ihab source rows already retrieved by the caller as local
    # evidence candidates. This is especially important for relation-only
    # inverse pairs whose saved row may not be returned by the exact RPC query.
    relevant_pair_signatures = {pair["signature"] for pair in pairs}
    seeded_ids = {
        row.get("id") for row in source_seed_rows
        if isinstance(row, dict) and row.get("id") is not None
    }
    for candidate in source_rows or []:
        if (
            not isinstance(candidate, dict)
            or candidate.get("source_code") != "ihab_verbal"
        ):
            continue
        candidate_pair = _parse_pair_line(candidate.get("question_text") or "")
        if not candidate_pair:
            continue
        # Exact-stem answer rows must pass the dedicated option-set recovery
        # check above or the exact RPC path; never seed every retrieved version.
        if candidate_pair["signature"] == pairs[0]["signature"]:
            continue
        relation = _relation_hint(candidate)
        direct_relevance = candidate_pair["signature"] in relevant_pair_signatures
        reverse_relevance = (
            candidate_pair["reverse_signature"] in relevant_pair_signatures
            and (
                _is_category_relation(relation)
                or _inverse_relation(relation)
                or _is_ambiguous_contains_hint(relation)
            )
        )
        if not (direct_relevance or reverse_relevance):
            continue
        candidate_id = candidate.get("id")
        if candidate_id is not None and candidate_id in seeded_ids:
            continue
        source_seed_rows.append(dict(candidate))
        if candidate_id is not None:
            seeded_ids.add(candidate_id)

    safe_count = max(4, min(int(match_count or 18), 24))
    candidates = _candidate_queries(working_query, pairs)
    futures = [
        (query, role, option_index, _SEARCH_POOL.submit(_query_rpc, supabase_client, query, min(8, safe_count)))
        for query, role, option_index in candidates
    ]
    records: Dict[Any, Dict[str, Any]] = {}
    for row in source_seed_rows:
        row_id = row.get("id")
        key = row_id if row_id is not None else (
            row.get("source_page_id"), row.get("question_text"), str(row.get("options"))
        )
        records[key] = dict(row)
        records[key]["_evidence_queries"] = [{
            "query": str(row.get("question_text") or "")[:120],
            "role": "exact_source_option_fallback",
            "option_index": None,
        }]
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

    # Direct stem lookup may find the exact saved row even when the initial
    # lexical retrieval did not. Re-run the same strict subset check so partial
    # OCR option lists can be expanded from that source row.
    if not source_option_fallback:
        recovered = _recover_analogy_query_from_source_rows(
            query_text, list(records.values())
        )
        if recovered:
            working_query, source_seed_rows = recovered
            pairs = parse_analogy_pairs(working_query)
            stem, option_pairs = pairs[0], pairs[1:]
            source_option_fallback = True

    scored, exact_rows, stem_relation_rows = [], [], []
    review_flagged_stem_count = 0
    review_flagged_other_count = 0
    for row in records.values():
        question_pair = _parse_pair_line(row.get("question_text") or "")
        source_relation = _relation_hint(row)
        direct_stem_match = bool(
            question_pair and question_pair["signature"] == stem["signature"]
        )
        reverse_stem_relation = (
            _inverse_relation(source_relation)
            if question_pair
            and question_pair["reverse_signature"] == stem["signature"]
            else None
        )
        reversed_category_match = bool(
            question_pair
            and question_pair["reverse_signature"] == stem["signature"]
            and _is_category_relation(source_relation)
        )
        ambiguous_reverse_relation = bool(
            question_pair
            and question_pair["reverse_signature"] == stem["signature"]
            and _is_ambiguous_contains_hint(source_relation)
        )
        reversed_stem_match = bool(
            reversed_category_match or reverse_stem_relation or ambiguous_reverse_relation
        )
        exact_stem = bool(direct_stem_match or reversed_category_match)
        is_stem_relation = bool(direct_stem_match or reversed_stem_match)

        # A review warning excludes that row only. It must not disable clean,
        # independently matching source records or unrelated evidence.
        has_review_warning = (
            bool(row.get("source_review_needs_review"))
            or bool(str(row.get("source_review_warning") or "").strip())
        )
        if has_review_warning:
            if is_stem_relation:
                review_flagged_stem_count += 1
            else:
                review_flagged_other_count += 1
            continue

        row_pairs = _row_pairs(row)
        signatures = {item["signature"] for item in row_pairs}
        reverse_signatures = {item["reverse_signature"] for item in row_pairs}
        matched_options, reversed_options, option_stem_matches = [], [], []
        for index, option in enumerate(option_pairs):
            if option["signature"] in signatures:
                matched_options.append(index)
            elif option["signature"] in reverse_signatures:
                reversed_options.append(index)
            if question_pair and question_pair["signature"] == option["signature"]:
                option_stem_matches.append(index)
            elif question_pair and question_pair["reverse_signature"] == option["signature"]:
                option_relation = _relation_hint(row)
                if _is_category_relation(option_relation) or _inverse_relation(option_relation):
                    option_stem_matches.append(index)
        evidence_queries = row.get("_evidence_queries", [])
        score = (
            100 * int(exact_stem)
            + 45 * len(option_stem_matches)
            + 18 * len(matched_options)
            + 7 * len(reversed_options)
            + 2 * len(evidence_queries)
        )
        if not is_stem_relation and not matched_options and not reversed_options:
            continue

        relation_for_current_stem = (
            reverse_stem_relation if reverse_stem_relation else source_relation
        )
        row["analogy_evidence"] = {
            "exact_stem_match": exact_stem,
            "reversed_stem_match": reversed_stem_match,
            "is_stem_relation": is_stem_relation,
            "relation_only": (
                bool(row.get("incomplete"))
                or bool(reverse_stem_relation)
                or ambiguous_reverse_relation
            ),
            "matched_option_indexes": matched_options,
            "reversed_option_indexes": reversed_options,
            "option_stem_match_indexes": option_stem_matches,
            "query_roles": [item["role"] for item in evidence_queries],
            "relation_hint": relation_for_current_stem if is_stem_relation else source_relation,
            "score": score,
        }
        row.pop("_evidence_queries", None)
        if is_stem_relation:
            stem_relation_rows.append(row)
        if exact_stem and not bool(row.get("incomplete")):
            exact_rows.append(row)
        scored.append(row)

    scored.sort(key=lambda row: (
        -int(row["analogy_evidence"]["exact_stem_match"]),
        -len(row["analogy_evidence"].get("option_stem_match_indexes", [])),
        -len(row["analogy_evidence"]["matched_option_indexes"]),
        -len(row["analogy_evidence"]["reversed_option_indexes"]),
        -int(row["analogy_evidence"]["score"]),
        int(row.get("id") or 0),
    ))
    stem_relation_ids = {
        row.get("id") if row.get("id") is not None else id(row)
        for row in stem_relation_rows
    }
    stem_priority_rows = list(stem_relation_rows)
    option_stem_rows = []
    option_priority_ids = set(stem_relation_ids)
    # Keep a small, balanced sample for each option so one frequently repeated
    # pair cannot crowd the other choices out of the evidence context.
    for option_index in range(len(option_pairs)):
        matches = [
            row for row in scored
            if (row.get("id") if row.get("id") is not None else id(row)) not in option_priority_ids
            and not row["analogy_evidence"].get("is_stem_relation")
            and option_index in row["analogy_evidence"].get("option_stem_match_indexes", [])
        ]
        for row in matches[:3]:
            option_stem_rows.append(row)
            option_priority_ids.add(
                row.get("id") if row.get("id") is not None else id(row)
            )
    priority_ids = stem_relation_ids | option_priority_ids
    selected = stem_priority_rows + option_stem_rows + [
        row for row in scored
        if (row.get("id") if row.get("id") is not None else id(row)) not in priority_ids
        and not row["analogy_evidence"].get("is_stem_relation")
    ][:max(0, 14 - len(stem_priority_rows) - len(option_stem_rows))]
    selected = selected[:24]
    # Aggregate relationship labels before trimming explanatory context rows,
    # so every direct relation found by the source queries can be displayed.
    option_relation_evidence = _build_option_relation_evidence(option_pairs, selected)
    return {
        "stem": stem, "options": option_pairs, "rows": selected,
        "exact_rows": [
            row for row in selected
            if row["analogy_evidence"]["exact_stem_match"]
            and not bool(row.get("incomplete"))
            and not bool(row.get("source_review_needs_review"))
            and not bool(str(row.get("source_review_warning") or "").strip())
        ],
        "stem_relation_evidence": _source_relation_for_stem(stem_relation_rows),
        "stem_relation_only": any(
            bool(row.get("incomplete"))
            or bool(row.get("analogy_evidence", {}).get("relation_only"))
            for row in stem_relation_rows
        ),
        "review_flagged_stem_count": review_flagged_stem_count,
        "review_flagged_other_count": review_flagged_other_count,
        "option_relation_evidence": option_relation_evidence,
        "query_count": len(candidates), "query_errors": query_errors,
        "source_option_fallback": source_option_fallback,
    }


def _build_option_relation_evidence(
    options: List[Dict[str, str]], rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Find the source relationship for each choice only when that pair is itself a source stem."""
    output = []
    for option_index, option in enumerate(options):
        matching_rows = []
        for row in rows:
            if (
                bool(row.get("source_review_needs_review"))
                or bool(str(row.get("source_review_warning") or "").strip())
            ):
                continue
            question_pair = _parse_pair_line(row.get("question_text") or "")
            if not question_pair:
                continue
            source_relation = _relation_hint(row)
            direct_match = question_pair["signature"] == option["signature"]
            reversed_relation = (
                question_pair["reverse_signature"] == option["signature"]
            )
            reversed_match = bool(
                reversed_relation
                and (_is_category_relation(source_relation) or _inverse_relation(source_relation))
            )
            if not (direct_match or reversed_match):
                continue
            relation = (
                _inverse_relation(source_relation)
                if reversed_match and not _is_category_relation(source_relation)
                else source_relation
            )
            if bool(row.get("incomplete")) and not relation:
                continue
            matching_rows.append({
                "id": row.get("id"),
                "question_text": row.get("question_text"),
                "relation": relation,
                "explanation": str(row.get("explanation") or "").strip() or None,
                "incomplete": bool(row.get("incomplete")),
                "reversed": reversed_match,
                "section_name": row.get("section_name"),
                "section_number": row.get("section_number"),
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
        label = _option_label_for_pair(pair, index)
        lines.append(f"{label}) {pair['display']}")
    lines.extend([
        "",
        "السجل الذي يطابق الزوج الأصلي دليل مباشر. سجلات الأزواج الموجودة داخل خيارات أسئلة أخرى أدلة مقارنة فقط؛ لا تنقل إجابة السؤال الآخر إلى السؤال الحالي.",
        "علاقات الخيارات التالية جُمعت فقط من سجلات يكون فيها الزوج نفسه نص السؤال الأصلي. لا تستنتج علاقة خيار من مجرد ظهوره ضمن خيارات سؤال آخر.",
    ])
    stem_summary = result.get("stem_relation_evidence") or {}
    if result.get("review_flagged_stem_count"):
        lines.append(
            "تنبيه مراجعة: استُبعدت سجلات مطابقة للزوج الأصلي بسبب تحذير مراجعة صريح؛ "
            "لا تستخدم مفاتيحها، واعتمد فقط على الأدلة المستقلة النظيفة."
        )
    if stem_summary.get("conflict"):
        lines.append("تنبيه: توجد علاقات مختلفة للزوج الأصلي في الأدلة المصدرية؛ اعرض التعارض.")
    elif stem_summary.get("relation") and result.get("stem_relation_only"):
        lines.append(
            "العلاقة المتاحة للزوج الأصلي من سجل علاقة فقط (قد يكون غير مكتمل أو معكوس الاتجاه): "
            + str(stem_summary["relation"])
            + ". استخدم هذه الملاحظة لفهم العلاقة فقط، ولا تستخدم الإجابة المخزنة لذلك السجل."
        )
    elif stem_summary.get("relation"):
        lines.append(f"العلاقة المباشرة المكتملة للزوج الأصلي: {stem_summary['relation']}.")
    else:
        lines.append(
            "لم تُستخرج تسمية علاقة مباشرة للزوج الأصلي. استنتج العلاقة من المعنى اللغوي نفسه، "
            "ولا تكتفِ بقول (غير مسجلة). ميّز صراحة بين الاستنتاج اللغوي والمعلومة المسجلة."
        )
    lines.append("العلاقات المحفوظة لكل خيار:")
    option_evidence = result.get("option_relation_evidence") or []
    for index, pair in enumerate(options):
        label = _option_label_for_pair(pair, index)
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
            if record.get("incomplete"):
                lines.append(
                    "ملاحظة: العلاقة أعلاه مأخوذة من سجل غير مكتمل وتُستخدم لفهم العلاقة فقط، "
                    "ولا يجوز استخدام إجابته المخزنة."
                )
            if record.get("explanation"):
                lines.append(f"شرح سجل هذا الزوج: {record['explanation']}")
    direct_decision = build_direct_analogy_decision(result)
    if direct_decision and direct_decision.get("status") == "supported":
        option_index = direct_decision["option_index"]
        option = direct_decision["option"]
        label = _option_label_for_pair(option, option_index)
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
        if (
            bool(row.get("source_review_needs_review"))
            or bool(str(row.get("source_review_warning") or "").strip())
        ):
            lines.append(
                f"سجل دليل {number}: استُبعد بسبب تحذير مراجعة صريح؛ لا تستخدمه في الحسم."
            )
            continue
        if bool(row.get("incomplete")):
            if evidence.get("is_stem_relation") and evidence.get("relation_hint"):
                lines.append(
                    f"سجل دليل {number}: سجل علاقة للزوج الأصلي فقط؛ "
                    f"العلاقة المستفادة: {evidence['relation_hint']}. "
                    "السجل غير مكتمل، لذلك لا تستخدم إجابته أو خياراته كمفتاح."
                )
            else:
                lines.append(
                    f"سجل دليل {number}: هذا السجل غير مكتمل؛ لا تستخدم إجابته المخزنة أو مفاتيحه."
                )
            continue
        relation = "تطابق مباشر مع الزوج الأصلي" if evidence.get("exact_stem_match") else "سجل سؤال آخر يحتوي زوجًا من خيارات الطالب"
        matched = []
        for index in evidence.get("matched_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة بنفس الاتجاه: {options[index]['display']}")
        for index in evidence.get("reversed_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة معكوسة الاتجاه لفئة متناظرة فقط: {options[index]['display']}")
        lines.extend([
            f"سجل دليل {number} — {relation}.",
            f"سؤال ذلك السجل: {row.get('question_text') or 'غير متاح'}.",
            (
                "تنبيه: عُكس ترتيب طرفَي الزوج في هذا السجل، وقُبلت المطابقة فقط لأن العلاقة المسجلة فئة متناظرة."
                if evidence.get("reversed_stem_match") else ""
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
