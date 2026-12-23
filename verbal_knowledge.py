"""Database-grounded retrieval for verbal analogy questions."""
from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

_SEARCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="verbal-evidence")
_SOURCE_CODE = "ihab_verbal"
_RPC_NAME = "search_qudrat_questions_for_sources_v2"
_LETTERS = ("أ", "ب", "ج", "د", "هـ", "و")
_RELATION_RE = re.compile(r"(?:العلاقة|علاقة)\s*[:：]?\s*([^\n،؛;]{1,100})", re.IGNORECASE)
_PAIR_SPLIT_RE = re.compile(r"\s*(?::|：|→|->)\s*", re.UNICODE)
_PREFIX_RE = re.compile(r"^\s*(?:(?:سؤال(?:\s+التناظر)?|السؤال(?:\s+الأصلي)?|التناظر)\s*[:：]\s*)", re.IGNORECASE)
_OPTION_LABEL_RE = re.compile(r"^\s*(?:(?:[أإآابجدد]|[A-Da-d]|[1-6])\s*[\).:\-]\s*|[*•▪◦\-–—]+\s*)")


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
    return re.sub(r"\s+", " ", "".join(kept)).strip()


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
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line for line in raw.split("\n") if line.strip()]
    if len(lines) == 1 and re.search(r"\s+[*•]\s*", lines[0]):
        lines = re.split(r"\s+(?=[*•])", lines[0])
    pairs: List[Dict[str, str]] = []
    seen = set()
    for line in lines:
        pair = _parse_pair_line(line)
        if pair and pair["signature"] not in seen:
            pairs.append(pair)
            seen.add(pair["signature"])
    return pairs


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
        match = _RELATION_RE.search(str(value or ""))
        if match:
            hint = re.sub(r"\s+", " ", match.group(1)).strip(" :-—؛")
            if hint:
                return hint[:100]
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
    full = re.sub(r"\s+", " ", str(raw_text or "")).strip()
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
    scored, exact_rows = [], []
    for row in records.values():
        row_pairs = _row_pairs(row)
        signatures = {item["signature"] for item in row_pairs}
        reverse_signatures = {item["reverse_signature"] for item in row_pairs}
        # A stem is an exact question match only when it is the question_text
        # itself. Seeing the student's stem among another record's options is
        # cross-question evidence, never proof that the record is the same item.
        question_pair = _parse_pair_line(row.get("question_text") or "")
        exact_stem = bool(
            question_pair and question_pair["signature"] == stem["signature"]
        )
        matched_options, reversed_options = [], []
        for index, option in enumerate(option_pairs):
            if option["signature"] in signatures:
                matched_options.append(index)
            elif option["signature"] in reverse_signatures:
                reversed_options.append(index)
        evidence_queries = row.get("_evidence_queries", [])
        score = 100 * int(exact_stem) + 18 * len(matched_options) + 7 * len(reversed_options) + 2 * len(evidence_queries)
        if not exact_stem and not matched_options and not reversed_options:
            continue
        row["analogy_evidence"] = {
            "exact_stem_match": exact_stem,
            "matched_option_indexes": matched_options,
            "reversed_option_indexes": reversed_options,
            "query_roles": [item["role"] for item in evidence_queries],
            "relation_hint": _relation_hint(row),
            "score": score,
        }
        row.pop("_evidence_queries", None)
        if exact_stem:
            exact_rows.append(row)
        scored.append(row)

    scored.sort(key=lambda row: (
        -int(row["analogy_evidence"]["exact_stem_match"]),
        -len(row["analogy_evidence"]["matched_option_indexes"]),
        -len(row["analogy_evidence"]["reversed_option_indexes"]),
        -int(row["analogy_evidence"]["score"]),
        int(row.get("id") or 0),
    ))
    exact_ids = {row.get("id") for row in exact_rows}
    selected = exact_rows + [
        row for row in scored
        if row.get("id") not in exact_ids and not row["analogy_evidence"]["exact_stem_match"]
    ][:max(0, 14 - len(exact_rows))]
    selected = selected[:24]
    return {
        "stem": stem, "options": option_pairs, "rows": selected,
        "exact_rows": [row for row in selected if row["analogy_evidence"]["exact_stem_match"]],
        "query_count": len(candidates), "query_errors": query_errors,
    }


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
        "السجل الذي يطابق الزوج الأصلي دليل مباشر. سجلات الأزواج الموجودة داخل خيارات أسئلة أخرى أدلة مقارنة فقط؛ لا تنقل إجابة السؤال الآخر إلى السؤال الحالي.",
    ])
    if not rows:
        lines.append("لم تُعثر قاعدة البيانات على سجلات مطابقة للزوج الأصلي أو لأزواج الخيارات.")
        return "\n".join(lines)

    for number, row in enumerate(rows, start=1):
        evidence = row.get("analogy_evidence", {})
        section = row.get("section_name") or "غير مسجل"
        if row.get("section_number") is not None:
            section += f" (رقم {row['section_number']})"
        relation = "تطابق مباشر مع الزوج الأصلي" if evidence.get("exact_stem_match") else "سجل سؤال آخر يحتوي زوجًا من خيارات الطالب"
        matched = []
        for index in evidence.get("matched_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة بنفس الاتجاه: {options[index]['display']}")
        for index in evidence.get("reversed_option_indexes", []):
            if index < len(options):
                matched.append(f"مطابقة معكوسة الاتجاه: {options[index]['display']}")
        lines.extend([
            f"سجل دليل {number} — {relation}.",
            f"معرّف السجل: {row.get('id', 'غير متاح')}; القسم: {section}.",
            f"سؤال ذلك السجل: {row.get('question_text') or 'غير متاح'}.",
            f"خيارات ذلك السجل: {' | '.join(_as_option_texts(row.get('options'))) or 'غير متاحة'}.",
            f"الإجابة المسجلة في ذلك السجل فقط: {row.get('stored_answer') or 'غير محفوظة'}.",
            f"نص الخيار الذي تشير إليه الإجابة المسجلة: {_resolved_stored_answer(row) or 'لم يمكن ربط الإجابة بخيار نصي'}.",
            f"ملاحظة العلاقة في ذلك السجل: {evidence.get('relation_hint') or 'لا توجد ملاحظة محفوظة'}.",
            f"شرح المصدر: {row.get('explanation') or 'لا يوجد شرح محفوظ'}.",
            f"حالة التوثيق: {'موثقة' if row.get('verified') else 'غير موثقة'}؛ تدقيق الصفحة: {row.get('page_audit_status') or 'غير محدد'}.",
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
