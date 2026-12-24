"""Conservative exact arithmetic helpers for fully textual quantitative comparisons."""
from __future__ import annotations

import ast
import re
import unicodedata
from decimal import Decimal, localcontext
from fractions import Fraction
from decimal import InvalidOperation
from typing import Any


_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩٫٬",
    "0123456789.,",
)
_OPTION_LINE = re.compile(
    r"^\s*([أإآاابجدد]|[A-Da-d])\s*[).:：\-]\s*(.+?)\s*$"
)
_DUPLICATE_OPTION_PREFIX = re.compile(
    r"^\s*[أإآاابجدد]\s*[).:：\-]\s*"
)


def _fold_arabic(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    cleaned = []
    for char in text:
        if unicodedata.category(char) in {"Mn", "Me"} or char in {"ـ", "\u200e", "\u200f"}:
            continue
        if char in "أإآٱ":
            char = "ا"
        elif char == "ى":
            char = "ي"
        cleaned.append(char)
    return re.sub(r"\s+", " ", "".join(cleaned)).strip()


def _normalize_option_text(value: Any) -> str:
    folded = _fold_arabic(value)
    return re.sub(r"[^\u0600-\u06ff0-9a-z]+", " ", folded).strip()


def _extract_value_line(lines: list[str], which: str) -> tuple[int, str] | None:
    word = r"(?:الأولى|الاولى)" if which == "first" else r"(?:الثانية|الثانيه)"
    label = re.compile(
        rf"^\s*القيمة\s+{word}\s*[:：=]\s*(.*?)\s*$",
        re.IGNORECASE,
    )
    found = [(i, match.group(1).strip()) for i, line in enumerate(lines) if (match := label.match(line))]
    if len(found) != 1 or not found[0][1]:
        return None
    return found[0]


def _eval_numeric_expression(expression: str) -> Fraction | None:
    """Evaluate numeric constants and basic arithmetic, including bounded integer powers."""
    value = str(expression or "").strip()
    if not value or len(value) > 120:
        return None
    value = value.translate(_DIGIT_TRANSLATION)
    value = value.replace("×", "*").replace("✕", "*").replace("÷", "/")
    value = value.replace("−", "-").replace("–", "-").replace("—", "-")
    # In these school-math expressions, ^ denotes exponentiation.
    value = value.replace("^", "**")
    # The source books use comma as a decimal separator (for example 0,000008).
    value = re.sub(r"(?<=\d),(?=\d)", ".", value)
    value = value.replace(",", "")
    if not re.fullmatch(r"[0-9.eE+\-*/()\s]+", value):
        return None

    try:
        tree = ast.parse(value, mode="eval")
    except (SyntaxError, ValueError):
        return None

    nodes = list(ast.walk(tree))
    if len(nodes) > 40:
        return None

    def evaluate(node: ast.AST, depth: int = 0) -> Fraction:
        if depth > 12:
            raise ValueError("expression too deep")
        if isinstance(node, ast.Expression):
            return evaluate(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return Fraction(Decimal(str(node.value)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand, depth + 1)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right.numerator) > 12:
                    raise ValueError("only small integer exponents are supported")
                if left == 0 and right.numerator < 0:
                    raise ZeroDivisionError("zero cannot have a negative exponent")
                return left ** right.numerator
        raise ValueError("unsupported expression")

    try:
        return evaluate(tree)
    except (ValueError, ZeroDivisionError, ArithmeticError, InvalidOperation):
        return None


def _format_fraction(value: Fraction) -> str:
    denominator = value.denominator
    reduced = denominator
    for prime in (2, 5):
        while reduced % prime == 0:
            reduced //= prime
    if reduced == 1:
        with localcontext() as context:
            context.prec = 60
            rendered = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return rendered or "0"
    return f"{value.numerator}/{value.denominator}"


def _relation_for_option(option_text: str) -> str | None:
    normalized = _normalize_option_text(option_text)
    if "القيمتان متساويتان" in normalized or "القيمتين متساويتين" in normalized:
        return "equal"
    if "القيمة الأولى أكبر" in option_text or "القيمة الاولى اكبر" in normalized:
        return "first"
    if "القيمة الثانية أكبر" in option_text or "القيمة الثانية اكبر" in normalized:
        return "second"
    if "المعلومات غير كافية" in normalized or "المعطيات غير كافية" in normalized:
        return "insufficient"
    return None


def _find_option_label(lines: list[str], start: int, relation: str) -> str | None:
    matching: list[str] = []
    labels: set[str] = set()
    option_count = 0
    for line in lines[start + 1:]:
        match = _OPTION_LINE.match(line)
        if not match:
            continue
        option_count += 1
        label, body = match.groups()
        labels.add(label)
        # Some imports store the option label inside the option string too.
        body = _DUPLICATE_OPTION_PREFIX.sub("", body)
        if _relation_for_option(body) == relation:
            matching.append(label)
    if option_count != 4 or len(labels) != 4 or len(matching) != 1:
        return None
    return matching[0]


def solve_simple_numeric_comparison(text: str) -> str | None:
    """Return an exact comparison answer only for strict, textual two-value cases.

    The helper deliberately declines variables, geometry, image-dependent items,
    missing values, ambiguous option lists, and expressions outside the basic
    arithmetic whitelist. It never guesses an answer letter.
    """
    lines = [line.strip() for line in str(text or "").splitlines()]
    first_line = _extract_value_line(lines, "first")
    second_line = _extract_value_line(lines, "second")
    if not first_line or not second_line or first_line[0] >= second_line[0]:
        return None

    first_value = _eval_numeric_expression(first_line[1])
    second_value = _eval_numeric_expression(second_line[1])
    if first_value is None or second_value is None:
        return None

    if first_value > second_value:
        relation, phrase = "first", "القيمة الأولى أكبر"
    elif first_value < second_value:
        relation, phrase = "second", "القيمة الثانية أكبر"
    else:
        relation, phrase = "equal", "القيمتان متساويتان"

    label = _find_option_label(lines, second_line[0], relation)
    if any(_OPTION_LINE.match(line) for line in lines[second_line[0] + 1:]) and label is None:
        return None

    answer = f"الإجابة الصحيحة: {label}) {phrase}" if label else phrase
    return (
        f"{answer}\n"
        f"القيمة الأولى = {first_line[1]} = {_format_fraction(first_value)}\n"
        f"القيمة الثانية = {second_line[1]} = {_format_fraction(second_value)}"
    )
