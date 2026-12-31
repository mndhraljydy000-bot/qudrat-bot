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
    r"^\s*((?:أ|إ|آ|ا|ب|ج|د|هـ|و)|[A-Fa-f])\s*[).:：\-]\s*(.+?)\s*$"
)
_DUPLICATE_OPTION_PREFIX = re.compile(
    r"^\s*(?:أ|إ|آ|ا|ب|ج|د|هـ|و)\s*[).:：\-]\s*"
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


def _format_ratio_fraction(value: Fraction) -> str:
    """Keep terminating ratios as common fractions instead of decimal approximations."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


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


def _stacked_fraction_chain(
    fractions: list[tuple[str, str]],
    separators: list[str],
) -> str:
    """Render a sequence of stacked fractions with independently chosen operators."""
    if not fractions:
        return "<pre></pre>"
    if len(separators) != len(fractions) - 1:
        raise ValueError("A separator is required between each adjacent fraction.")
    widths = [
        max(3, len(str(numerator)), len(str(denominator)))
        for numerator, denominator in fractions
    ]

    def join_cells(cells: list[str], cell_separators: list[str]) -> str:
        output = cells[0]
        for separator, cell in zip(cell_separators, cells[1:]):
            output += separator + cell
        return output

    top_cells = [
        str(numerator).center(width)
        for (numerator, _), width in zip(fractions, widths)
    ]
    bar_cells = ["─" * width for width in widths]
    bottom_cells = [
        str(denominator).center(width)
        for (_, denominator), width in zip(fractions, widths)
    ]

    # Operators belong between the fraction bars, never beside numerators
    # or denominators. Blank separators above/below keep the columns aligned.
    blank_separators = [" " * len(separator) for separator in separators]
    top = join_cells(top_cells, blank_separators)
    bars = join_cells(bar_cells, separators)
    bottom = join_cells(bottom_cells, blank_separators)
    return f"<pre>{top}\n{bars}\n{bottom}</pre>"


def _stacked_fraction_block(
    fractions: list[tuple[str, str]],
    separator: str = " = ",
) -> str:
    """Render aligned numerator/bar/denominator rows inside Telegram monospace."""
    return _stacked_fraction_chain(
        fractions,
        [separator] * max(0, len(fractions) - 1),
    )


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


def _read_latex_group(value: str, start: int) -> tuple[str, int] | None:
    """Read one balanced {...} group without evaluating LaTeX."""
    index = start
    while index < len(value) and value[index].isspace():
        index += 1
    if index >= len(value) or value[index] != "{":
        return None
    depth = 0
    begin = index + 1
    for cursor in range(index, len(value)):
        if value[cursor] == "{":
            depth += 1
        elif value[cursor] == "}":
            depth -= 1
            if depth == 0:
                return value[begin:cursor], cursor + 1
    return None


def _strip_math_wrappers(value: str) -> str:
    """Extract variable expressions from common text-wrapped LaTeX fractions."""
    result = str(value or "")
    wrapper = re.compile(r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}")
    for _ in range(6):
        updated = wrapper.sub(r"\1", result)
        if updated == result:
            break
        result = updated
    result = result.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "")
    result = result.replace(r"\left", "").replace(r"\right", "")
    return result.strip()



def _quantitative_question_stem(text: Any) -> str:
    """Remove answer-choice lines before lexical domain detection."""
    lines = []
    option_line = re.compile(
        r"^\s*(?:أ|إ|آ|ا|ب|ج|د|هـ|ه|و)\s*[).:：\-]\s*"
    )
    for raw_line in str(text or "").replace("\r", "\n").splitlines():
        line = raw_line.strip()
        if option_line.match(line):
            break
        if re.fullmatch(
            r"(?:الخيارات|خيارات السؤال|الاختيارات|البدائل|options)\s*[:：]?",
            line,
            flags=re.IGNORECASE,
        ):
            break
        lines.append(raw_line)
    return "\n".join(lines).strip()


def is_quantitative_question(text: Any) -> bool:
    """Recognize quantitative prompts without letting distractor words define the domain."""
    raw = str(text or "").translate(_DIGIT_TRANSLATION)
    stem = _quantitative_question_stem(raw)
    value = _fold_arabic(stem)
    if not value:
        return False

    if is_triangle_similarity_question(stem) or is_algebraic_chain_ratio_question(stem):
        return True

    # Clear arithmetic and algebraic structures take priority, but only in the stem.
    has_numeric_operation = bool(re.search(
        r"[0-9٠-٩]\s*(?:[+−\-×÷*/=])\s*[0-9٠-٩ء-ي]",
        stem,
    ))
    has_variable_equality = bool(re.search(
        r"[ء-يA-Za-z]\s*=\s*[0-9٠-٩]+\s*[ء-يA-Za-z]",
        stem,
    ))
    if has_numeric_operation or has_variable_equality:
        return True

    verbal_context_markers = (
        "الكلمات", "الفقرة", "النص", "القطعة", "المقال",
        "الشخصيات", "الجمل", "فهم المقروء",
    )
    in_verbal_context = any(marker in value for marker in verbal_context_markers)

    quantitative_cues = (
        "مساحة", "معادلة", "جذر", "زاوية", "نسبة مئوية",
        "القيمة الاولى", "القيمة الثانية", "قارن بين القيمتين",
        "احتمال", "متوسط", "وسيط", "منوال", "التناسب", "يتناسب",
        "تتناسب", "تناسب طردي", "تناسب عكسي", "ضلع",
        "مثلث", "تشابه", "متشابه", "مضاعف", "قاسم", "باقي القسمة",
        "الاعداد الزوجية", "الاعداد الفردية", "مجموع الاعداد",
        "سرعة", "مسافة", "زمن", "قياس",
        "محيط الدائرة", "محيط دائرة", "محيط المربع", "محيط مربع",
        "محيط المستطيل", "محيط مستطيل", "محيط المثلث", "محيط مثلث",
    )
    if any(cue in value for cue in quantitative_cues):
        return not in_verbal_context

    if not in_verbal_context and any(cue in value for cue in ("احسب", "اوجد", "ناتج", "كم قيمة")):
        return True
    return False

def is_triangle_similarity_question(text: Any) -> bool:
    """Identify triangle-similarity prompts that must not be answered by a visual guess."""
    value = _fold_arabic(text)
    return (
        "مثلث" in value
        and any(token in value for token in ("تشابه", "متشابه", "متناظر"))
    )


def is_algebraic_chain_ratio_question(text: Any) -> bool:
    """Identify equality-chain or separate-equality product-ratio questions."""
    value = str(text or "").translate(_DIGIT_TRANSLATION)
    variable = r"[A-Za-z\u0621-\u064A]"
    term = rf"(?:\d+(?:\.\d+)?\s*)?{variable}"
    has_chain = bool(re.search(rf"(?<![\w]){term}(?:\s*=\s*{term}){{2,}}", value))
    equation = re.compile(
        rf"(?<![\w])(?:و\s*)?(?:\d+(?:\.\d+)?\s*)?{variable}\s*=\s*"
        rf"(?:\d+(?:\.\d+)?\s*)?{variable}(?![\w])"
    )
    has_multiple_equalities = len(list(equation.finditer(value))) >= 2
    has_ratio = bool(re.search(r"(?:/|÷|\\(?:d?frac))", value))
    return (has_chain or has_multiple_equalities) and has_ratio


def _solve_algebraic_separate_equalities_ratio(text: str) -> str | None:
    """Solve ratios defined by two or more independent variable equalities."""
    normalized = str(text or "").translate(_DIGIT_TRANSLATION).replace("٫", ".")
    variable = r"[A-Za-z\u0621-\u064A]"
    equation_pattern = re.compile(
        rf"(?<![\w])(?:و\s*)?(?:(?P<lc>\d+(?:\.\d+)?)\s*)?(?P<lv>{variable})\s*=\s*"
        rf"(?:(?P<rc>\d+(?:\.\d+)?)\s*)?(?P<rv>{variable})(?![\w])"
    )
    equations = []
    graph: dict[str, list[tuple[str, Fraction]]] = {}
    for match in equation_pattern.finditer(normalized):
        left_var, right_var = match.group("lv"), match.group("rv")
        if left_var == right_var:
            return None
        try:
            left_coefficient = Fraction(Decimal(match.group("lc") or "1"))
            right_coefficient = Fraction(Decimal(match.group("rc") or "1"))
        except (InvalidOperation, ValueError):
            return None
        if left_coefficient <= 0 or right_coefficient <= 0:
            return None
        equations.append((left_var, right_var, left_coefficient, right_coefficient))
        graph.setdefault(left_var, []).append((right_var, left_coefficient / right_coefficient))
        graph.setdefault(right_var, []).append((left_var, right_coefficient / left_coefficient))

    if len(equations) < 2:
        return None

    fraction_match = re.search(r"\\(?:d?frac)\s*", normalized)
    if fraction_match:
        first_group = _read_latex_group(normalized, fraction_match.end())
        if not first_group:
            return None
        numerator_text, after_numerator = first_group
        second_group = _read_latex_group(normalized, after_numerator)
        if not second_group:
            return None
        denominator_text, _ = second_group
        numerator_text = _strip_math_wrappers(numerator_text)
        denominator_text = _strip_math_wrappers(denominator_text)
    else:
        ratio_match = re.search(
            rf"(?P<num>{variable}(?:[\s×*]+{variable})*)\s*\)?\s*(?:/|÷)\s*\(?\s*"
            rf"(?P<den>{variable}(?:[\s×*]+{variable})*)",
            normalized,
        )
        if not ratio_match:
            return None
        numerator_text = ratio_match.group("num")
        denominator_text = ratio_match.group("den")

    def read_variables(expression: str) -> list[str] | None:
        compact = re.sub(r"[\s×*()]", "", expression)
        found = re.findall(variable, compact)
        if not found or "".join(found) != compact:
            return None
        return found

    numerator_variables = read_variables(numerator_text)
    denominator_variables = read_variables(denominator_text)
    if not numerator_variables or not denominator_variables:
        return None

    scales: dict[str, Fraction] = {}
    components: dict[str, str] = {}
    for root in graph:
        if root in scales:
            continue
        scales[root] = Fraction(1)
        components[root] = root
        pending = [root]
        while pending:
            current = pending.pop()
            for neighbor, multiplier in graph.get(current, []):
                proposed = scales[current] * multiplier
                if neighbor in scales:
                    if scales[neighbor] != proposed:
                        return None
                    continue
                scales[neighbor] = proposed
                components[neighbor] = root
                pending.append(neighbor)

    if any(name not in scales for name in numerator_variables + denominator_variables):
        return None

    numerator_counts: dict[str, int] = {}
    denominator_counts: dict[str, int] = {}
    for name in numerator_variables:
        component = components[name]
        numerator_counts[component] = numerator_counts.get(component, 0) + 1
    for name in denominator_variables:
        component = components[name]
        denominator_counts[component] = denominator_counts.get(component, 0) + 1
    if numerator_counts != denominator_counts:
        return None

    numerator_scale = Fraction(1)
    denominator_scale = Fraction(1)
    for name in numerator_variables:
        numerator_scale *= scales[name]
    for name in denominator_variables:
        denominator_scale *= scales[name]
    if denominator_scale == 0:
        return None
    result = numerator_scale / denominator_scale

    remaining_denominators = list(denominator_variables)
    factor_relationships: list[tuple[str, str, Fraction]] = []
    for numerator_name in numerator_variables:
        matches = [
            name for name in remaining_denominators
            if components[name] == components[numerator_name]
        ]
        if not matches:
            return None
        denominator_name = matches[0]
        remaining_denominators.remove(denominator_name)
        factor = scales[numerator_name] / scales[denominator_name]
        factor_relationships.append(
            (numerator_name, denominator_name, factor)
        )
    if remaining_denominators:
        return None

    option_matches = []
    option_pattern = re.compile(
        r"((?:أ|إ|آ|ا|ب|ج|د|هـ|و)|[A-Fa-f])\s*[).:：\-]\s*([0-9]+(?:\.[0-9]+)?)"
    )
    for label, option_value in option_pattern.findall(normalized):
        try:
            if Fraction(Decimal(option_value)) == result:
                option_matches.append(label)
        except (InvalidOperation, ValueError):
            continue
    if option_matches and len(set(option_matches)) != 1:
        return None

    answer = _format_fraction(result)
    answer_prefix = (
        f"الإجابة الصحيحة: {option_matches[0]}) {answer}"
        if option_matches else f"الإجابة: {answer}"
    )

    ratio_steps = []
    for step_number, (numerator_name, denominator_name, factor) in enumerate(
        factor_relationships, start=1
    ):
        source_numerator = Fraction(factor.numerator)
        source_denominator = Fraction(factor.denominator)
        source_equation = None
        for left_var, right_var, left_coefficient, right_coefficient in equations:
            if left_var == numerator_name and right_var == denominator_name:
                source_numerator = right_coefficient
                source_denominator = left_coefficient
                left_term = (
                    ("" if left_coefficient == 1 else _format_fraction(left_coefficient))
                    + left_var
                )
                right_term = (
                    ("" if right_coefficient == 1 else _format_fraction(right_coefficient))
                    + right_var
                )
                source_equation = f"{left_term} = {right_term}"
                break
            if left_var == denominator_name and right_var == numerator_name:
                source_numerator = left_coefficient
                source_denominator = right_coefficient
                left_term = (
                    ("" if left_coefficient == 1 else _format_fraction(left_coefficient))
                    + left_var
                )
                right_term = (
                    ("" if right_coefficient == 1 else _format_fraction(right_coefficient))
                    + right_var
                )
                source_equation = f"{left_term} = {right_term}"
                break

        if source_denominator == 0 or source_numerator / source_denominator != factor:
            return None

        source_ratio = (
            f"{_format_ratio_fraction(source_numerator)} ÷ "
            f"{_format_ratio_fraction(source_denominator)}"
        )
        equation_heading = (
            f"من المعادلة {source_equation}:"
            if source_equation else "من العلاقة بين المتغيرين:"
        )
        ratio_steps.append(
            f"{step_number}) {equation_heading}\n"
            + _stacked_fraction_chain(
                [
                    (numerator_name, denominator_name),
                    (
                        _format_ratio_fraction(source_numerator),
                        _format_ratio_fraction(source_denominator),
                    ),
                    (str(factor.numerator), str(factor.denominator)),
                ],
                [" = ", " = "],
            )
        )

    ratio_display = (
        f"({' × '.join(numerator_variables)}) ÷ "
        f"({' × '.join(denominator_variables)})"
    )
    ratio_factors = [
        f"({numerator_name} ÷ {denominator_name})"
        for numerator_name, denominator_name, _ in factor_relationships
    ]
    product_numerator = " × ".join(
        str(factor.numerator) for _, _, factor in factor_relationships
    )
    product_denominator = " × ".join(
        str(factor.denominator) for _, _, factor in factor_relationships
    )
    product_block = _stacked_fraction_chain(
        [(product_numerator, product_denominator)],
        [],
    )
    product_rows = product_block.removeprefix("<pre>").removesuffix("</pre>").split("\n")
    if len(product_rows) == 3:
        product_rows[1] += f" = {answer}"
        product_block = "<pre>" + "\n".join(product_rows) + "</pre>"
    return (
        f"{answer_prefix}\n"
        + "\n".join(ratio_steps)
        + f"\n3) تفكيك التعبير المطلوب: {ratio_display} = {' × '.join(ratio_factors)}."
        + f"\n4) نعوّض بالقيم:\n{product_block}"
    )


def solve_algebraic_chain_ratio(text: str) -> str | None:
    """Solve a narrow, exact ratio of variables defined by an equality chain.

    Supported shape: ك = ٢م = ٤ل = ٨ن, followed by a product ratio such as
    (ك ن)/(ل م) or LaTeX \\frac{ك ن}{ل م}. Unsupported or ambiguous input
    is deliberately passed to the language model instead of being guessed.
    """
    raw = str(text or "")
    normalized = raw.translate(_DIGIT_TRANSLATION).replace("٫", ".")
    variable = r"[A-Za-z\u0621-\u064A]"
    term = rf"(?:\d+(?:\.\d+)?\s*)?{variable}"
    chain_match = re.search(
        rf"(?<![\w])(?P<chain>{term}(?:\s*=\s*{term}){{2,}})",
        normalized,
    )
    if not chain_match:
        return _solve_algebraic_separate_equalities_ratio(raw)

    chain_terms = re.split(r"\s*=\s*", chain_match.group("chain"))
    coefficients: dict[str, Fraction] = {}
    display_terms: list[str] = []
    for index, item in enumerate(chain_terms):
        match = re.fullmatch(r"\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z\u0621-\u064A])\s*", item)
        if not match:
            return None
        coefficient_text, variable_name = match.groups()
        coefficient = Fraction(Decimal(coefficient_text or "1"))
        if coefficient <= 0 or variable_name in coefficients:
            return None
        coefficients[variable_name] = coefficient
        display_terms.append(variable_name if coefficient == 1 else f"{variable_name} = س ÷ {_format_fraction(coefficient)}")

    fraction_match = re.search(r"\\(?:d?frac)\s*", normalized)
    numerator_text = denominator_text = None
    if fraction_match:
        first_group = _read_latex_group(normalized, fraction_match.end())
        if not first_group:
            return None
        numerator_text, after_numerator = first_group
        second_group = _read_latex_group(normalized, after_numerator)
        if not second_group:
            return None
        denominator_text, _ = second_group
        numerator_text = _strip_math_wrappers(numerator_text)
        denominator_text = _strip_math_wrappers(denominator_text)
    else:
        tail = normalized[chain_match.end():]
        ratio_match = re.search(
            rf"(?P<num>{variable}(?:[\s×*]+{variable})*)\s*\)?\s*(?:/|÷)\s*\(?\s*"
            rf"(?P<den>{variable}(?:[\s×*]+{variable})*)",
            tail,
        )
        if not ratio_match:
            return None
        numerator_text = ratio_match.group("num")
        denominator_text = ratio_match.group("den")

    def read_variables(expression: str) -> list[str] | None:
        compact = re.sub(r"[\s×*()]", "", expression)
        found = re.findall(variable, compact)
        if not found or "".join(found) != compact:
            return None
        if any(name not in coefficients for name in found):
            return None
        return found

    numerator_variables = read_variables(numerator_text)
    denominator_variables = read_variables(denominator_text)
    if not numerator_variables or not denominator_variables:
        return None
    if len(numerator_variables) != len(denominator_variables):
        return None

    numerator_scale_denominator = Fraction(1)
    denominator_scale_denominator = Fraction(1)
    for name in numerator_variables:
        numerator_scale_denominator *= coefficients[name]
    for name in denominator_variables:
        denominator_scale_denominator *= coefficients[name]
    if numerator_scale_denominator == 0:
        return None
    result = denominator_scale_denominator / numerator_scale_denominator

    numerator_display = " × ".join(numerator_variables)
    denominator_display = " × ".join(denominator_variables)
    power = "²" if len(numerator_variables) == 2 else f"^{len(numerator_variables)}"
    numerator_constant = _format_fraction(numerator_scale_denominator)
    denominator_constant = _format_fraction(denominator_scale_denominator)
    numerator_work = f"س{power} ÷ {numerator_constant}"
    denominator_work = f"س{power} ÷ {denominator_constant}"
    ratio_display = f"({numerator_display}) ÷ ({denominator_display})"
    answer = _format_fraction(result)

    # Only attach an option letter when a unique explicit option matches.
    option_matches = []
    option_pattern = re.compile(
        r"((?:أ|إ|آ|ا|ب|ج|د|هـ|و)|[A-Fa-f])\s*[).:：\-]\s*"
        r"([0-9]+(?:\.[0-9]+)?)"
    )
    for label, option_value in option_pattern.findall(normalized):
        try:
            if Fraction(Decimal(option_value)) == result:
                option_matches.append(label)
        except (InvalidOperation, ValueError):
            continue
    if option_matches and len(set(option_matches)) != 1:
        return None
    answer_prefix = (
        f"الإجابة الصحيحة: {option_matches[0]}) {answer}"
        if option_matches else f"الإجابة: {answer}"
    )
    assignments = "، ".join(
        f"{name} = س" if coefficients[name] == 1
        else f"{name} = س ÷ {_format_fraction(coefficients[name])}"
        for name in coefficients
    )
    return (
        f"{answer_prefix}\n"
        "1) نفرض أن القيمة المشتركة في سلسلة المساواة هي س:\n"
        f"{assignments}.\n"
        f"2) نعوّض في التعبير {ratio_display}: "
        f"({numerator_work}) ÷ ({denominator_work}) = {answer}."
    )


def solve_triangle_similarity_from_text(text: str) -> str | None:
    """Solve a textual two-triangle similarity problem from explicit angle labels.

    Requires two named triangles, at least two explicitly equal angle labels
    for correspondence, known side lengths, and an unambiguous requested side.
    It checks all known corresponding side ratios for consistency.
    """
    raw = str(text or "").translate(_DIGIT_TRANSLATION).replace("٫", ".")
    vertex_char = r"[A-Za-zء-ي]"
    triangle_pattern = re.compile(
        rf"(?:في\s+)?المثلث\s+({vertex_char}(?:\s*{vertex_char}){{2}})\s*[:：]?",
        re.IGNORECASE,
    )
    triangle_matches = list(triangle_pattern.finditer(raw))
    if len(triangle_matches) != 2:
        return None
    triangles = [
        tuple(re.findall(vertex_char, match.group(1)))
        for match in triangle_matches
    ]
    if len(set(triangles[0])) != 3 or len(set(triangles[1])) != 3:
        return None

    segments = [
        raw[triangle_matches[0].end():triangle_matches[1].start()],
        raw[triangle_matches[1].end():],
    ]
    angle_pattern = re.compile(
        rf"(?:ال)?زاوية\s+({vertex_char}(?:\s*{vertex_char}){{0,2}})\s*=\s*({vertex_char})"
    )
    angle_maps: list[dict[str, str]] = []
    for triangle, segment in zip(triangles, segments):
        mapping: dict[str, str] = {}
        for angle_text, tag in angle_pattern.findall(segment):
            angle_vertices = re.findall(vertex_char, angle_text)
            vertex = angle_vertices[1] if len(angle_vertices) == 3 else angle_vertices[0]
            if vertex not in triangle:
                continue
            if vertex in mapping and mapping[vertex] != tag:
                return None
            mapping[vertex] = tag
        angle_maps.append(mapping)

    first_angles, second_angles = angle_maps
    vertex_map: dict[str, str] = {}
    used_second_vertices: set[str] = set()
    for first_vertex, tag in first_angles.items():
        matches = [
            vertex for vertex, other_tag in second_angles.items()
            if other_tag == tag
        ]
        if len(matches) == 1:
            second_vertex = matches[0]
            if second_vertex in used_second_vertices:
                return None
            vertex_map[first_vertex] = second_vertex
            used_second_vertices.add(second_vertex)
    if len(vertex_map) < 2:
        return None
    if len(vertex_map) == 2:
        first_remaining = [v for v in triangles[0] if v not in vertex_map]
        second_remaining = [v for v in triangles[1] if v not in used_second_vertices]
        if len(first_remaining) != 1 or len(second_remaining) != 1:
            return None
        vertex_map[first_remaining[0]] = second_remaining[0]
    if len(vertex_map) != 3:
        return None

    side_pattern = re.compile(
        rf"(?:طول\s*)?(?:الضلع\s*)?(?:المشترك\s*)?({vertex_char})\s*({vertex_char})\s*=\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:سم|سنتيمتر)?"
    )
    lengths: dict[tuple[str, str], Fraction] = {}
    for first, second, value in side_pattern.findall(raw):
        try:
            lengths[tuple(sorted((first, second)))] = Fraction(Decimal(value))
        except (InvalidOperation, ValueError):
            return None

    requested_match = re.search(
        r"(?:أوجد|احسب|أوجد\s+طول|احسب\s+طول)[^.\n]{0,35}?"
        rf"(?:طول\s*)?(?:الضلع\s*)?({vertex_char})\s*({vertex_char})",
        raw,
    )
    if not requested_match:
        return None
    requested_side = tuple(sorted(requested_match.groups()))
    if requested_side[0] not in triangles[0] or requested_side[1] not in triangles[0]:
        return None

    def mapped_side(side: tuple[str, str]) -> tuple[str, str]:
        return tuple(sorted((vertex_map[side[0]], vertex_map[side[1]])))

    known_ratios: list[Fraction] = []
    side_pairs = []
    for first_side, first_length in lengths.items():
        if first_side[0] not in triangles[0] or first_side[1] not in triangles[0]:
            continue
        other_side = mapped_side(first_side)
        second_length = lengths.get(other_side)
        if second_length is None or first_length == 0:
            continue
        known_ratios.append(second_length / first_length)
        side_pairs.append((first_side, other_side, first_length, second_length))
    if not known_ratios or any(value != known_ratios[0] for value in known_ratios[1:]):
        return None
    scale = known_ratios[0]
    corresponding_side = mapped_side(requested_side)
    corresponding_length = lengths.get(corresponding_side)
    if corresponding_length is None or scale == 0:
        return None
    answer = corresponding_length / scale

    option_matches = []
    option_pattern = re.compile(
        r"((?:أ|إ|آ|ا|ب|ج|د|هـ|و))\s*[:).：\-]\s*([0-9]+(?:\.[0-9]+)?)"
    )
    for label, value in option_pattern.findall(raw):
        if Fraction(Decimal(value)) == answer:
            option_matches.append(label)
    if option_matches and len(set(option_matches)) != 1:
        return None

    requested_label = " ".join(requested_side)
    corresponding_label = " ".join(corresponding_side)
    known_first_side, known_second_side, known_first_length, known_second_length = side_pairs[-1]
    known_first_label = " ".join(known_first_side)
    known_second_label = " ".join(known_second_side)

    def stacked_ratio(
        left_numerator: str, left_denominator: str,
        right_numerator: str, right_denominator: str,
    ) -> str:
        left_width = max(len(left_numerator), len(left_denominator), 3)
        right_width = max(len(right_numerator), len(right_denominator), 3)
        gap = "     "
        return "\n".join([
            left_numerator.rjust(left_width) + gap + right_numerator.rjust(right_width),
            "─" * left_width + " = " + "─" * right_width,
            left_denominator.rjust(left_width) + gap + right_denominator.rjust(right_width),
        ])

    step_one = stacked_ratio(
        requested_label,
        corresponding_label,
        known_first_label,
        known_second_label,
    )
    step_two = stacked_ratio(
        requested_label,
        _format_fraction(corresponding_length),
        _format_fraction(known_first_length),
        _format_fraction(known_second_length),
    )

    numerator_expression = (
        f"{_format_fraction(known_first_length)} × "
        f"{_format_fraction(corresponding_length)}"
    )
    denominator_expression = _format_fraction(known_second_length)
    answer_text = _format_fraction(answer)
    answer_line = (
        f"{option_matches[0]}) {answer_text}"
        if option_matches else f"{answer_text} سم"
    )
    equation_prefix = f"{requested_label} = "
    fraction_width = max(len(numerator_expression), len(denominator_expression), 5)
    step_three = "\n".join([
        " " * len(equation_prefix) + numerator_expression.center(fraction_width),
        equation_prefix + "─" * fraction_width + f" = {answer_text} سم",
        " " * len(equation_prefix) + denominator_expression.rjust(fraction_width),
    ])

    return (
        f"{answer_line}\n\n"
        "خطوات الحل:\n\n"
        "1. من تناسب أضلاع المثلثين:\n"
        f"<pre>{step_one}</pre>\n\n"
        "2. بالتعويض عن الأطوال المعلومة:\n"
        f"<pre>{step_two}</pre>\n\n"
        f"3. حساب طول ({requested_label}):\n"
        f"<pre>{step_three}</pre>"
    )
def _stack_simple_fraction_chain_in_line(
    line: str,
    pre_blocks: dict[str, str],
) -> str:
    """Stack a whole chain of simple fractions without rewriting other algebra."""
    raw_line = str(line or "")
    if "<pre" in raw_line.lower() or r"\frac" in raw_line:
        return raw_line

    prefix = ""
    expression = raw_line
    if ":" in raw_line or "：" in raw_line:
        separator = ":" if ":" in raw_line else "："
        prefix, expression = raw_line.split(separator, 1)
        expression = expression.strip()
    # Only transform a fraction chain when it has a textual step label.
    # Unlabelled blocks can otherwise be merged into the preceding step.
    if not prefix.strip() or "=" not in expression:
        return raw_line

    terms = [term.strip() for term in expression.split("=")]
    fractions = []
    for term in terms:
        candidate = term.strip().rstrip(" .،؛")
        if candidate.startswith("(") and candidate.endswith(")"):
            candidate = candidate[1:-1].strip()
        parts = re.split(r"\s*(?:/|÷)\s*", candidate)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            return raw_line
        numerator = parts[0].strip().strip("()")
        denominator = parts[1].strip().strip("()")
        if not numerator or not denominator:
            return raw_line
        fractions.append((numerator, denominator))

    token = f"\uFFF0PRE{len(pre_blocks)}\uFFF1"
    block = _stacked_fraction_chain(fractions, [" = "] * (len(fractions) - 1))
    pre_blocks[token] = block.removeprefix("<pre>").removesuffix("</pre>")
    return f"{prefix}{':' if prefix else ''}\n{token}"

def format_quantitative_explanation(value: Any) -> str:
    """Give quantitative answers a consistent heading, numbered steps, and preserved fraction blocks."""
    raw = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return ""

    pre_blocks: dict[str, str] = {}

    def hold_pre_block(match: re.Match[str]) -> str:
        token = f"\uFFF0PRE{len(pre_blocks)}\uFFF1"
        pre_blocks[token] = match.group(1).strip("\n")
        return f"\n{token}\n"

    raw = re.sub(
        r"<pre(?:\s[^>]*)?>(.*?)</pre>",
        hold_pre_block,
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    initial_lines = [line.strip() for line in raw.split("\n") if line.strip()]

    def is_fraction_bar_row(line: str) -> bool:
        visible = re.sub(r"[\u200e\u200f\u2066-\u2069]", "", line)
        return bool(
            re.search(r"[─━]", visible)
            and re.fullmatch(r"[\s─━—–\-_=×÷+]+", visible)
        )

    def is_math_stack_row(line: str) -> bool:
        visible = re.sub(r"[\u200e\u200f\u2066-\u2069]", "", line)
        return bool(
            visible.strip()
            and re.fullmatch(r"[\s0-9٠-٩A-Za-zء-ي×÷+\-−().,٬٫]+", visible)
            and re.search(r"[0-9٠-٩A-Za-zء-ي]", visible)
        )

    # Gemini sometimes emits numerator / bar / denominator on separate lines
    # without <pre>. Group them before numbering steps so Telegram preserves
    # their alignment and treats them as one mathematical expression.
    grouped_lines = []
    index = 0
    while index < len(initial_lines):
        if (
            index + 2 < len(initial_lines)
            and is_fraction_bar_row(initial_lines[index + 1])
            and is_math_stack_row(initial_lines[index])
            and is_math_stack_row(initial_lines[index + 2])
        ):
            token = f"\uFFF0PRE{len(pre_blocks)}\uFFF1"
            pre_blocks[token] = "\n".join(initial_lines[index:index + 3])
            grouped_lines.append(token)
            index += 3
            continue
        grouped_lines.append(initial_lines[index])
        index += 1

    lines = [
        _stack_simple_fraction_chain_in_line(line, pre_blocks)
        for line in grouped_lines
    ]

    def plain_text(line: str) -> str:
        return re.sub(r"<[^>]*>", "", line).strip()

    answer = None
    body_lines = []
    answer_pattern = re.compile(
        r"^(?:الإجابة|الجواب)(?:\s+(?:الصحيحة|النهائية|المعتمدة))?\s*[:：]\s*(.+)$"
    )
    option_answer_pattern = re.compile(
        r"^((?:أ|إ|آ|ا|ب|ج|د|هـ|و))\s*[:：).\-]\s*(.+)$"
    )
    headings = {
        "الحل", "الحل:", "الخطوات", "الخطوات:", "خطوات الحل",
        "خطوات الحل:", "طريقة الحل", "طريقة الحل:",
    }

    for line in lines:
        visible = plain_text(line)
        if visible in headings:
            continue
        answer_match = answer_pattern.match(visible)
        if answer_match:
            answer = "الإجابة الصحيحة: " + answer_match.group(1).strip()
            continue
        if answer is None and not body_lines:
            option_match = option_answer_pattern.match(visible)
            if option_match:
                answer = f"الإجابة الصحيحة: {option_match.group(1)}) {option_match.group(2).strip()}"
                continue
        body_lines.append(line)

    steps: list[list[str]] = []
    step_marker = re.compile(r"^\s*(?:[0-9٠-٩]+\s*[).:：\-]\s*|[-*•]\s+)")
    for line in body_lines:
        visible = plain_text(line)
        numbered = step_marker.match(visible)
        if numbered:
            raw_numbered = step_marker.match(line)
            content = line[raw_numbered.end():].strip() if raw_numbered else visible[numbered.end():].strip()
            if content:
                steps.append([content])
            continue

        is_pre_token = any(token in visible for token in pre_blocks)
        if is_pre_token:
            labelled_block = visible
            for token in pre_blocks:
                labelled_block = labelled_block.replace(token, "")
            if labelled_block.strip():
                if steps and plain_text(steps[-1][-1]).rstrip().endswith((":", "=")):
                    steps[-1].append(line)
                else:
                    steps.append([line])
            elif steps:
                steps[-1].append(line)
            else:
                steps.append([line])
            continue

        if steps and plain_text(steps[-1][-1]).rstrip().endswith((":", "=")):
            steps[-1].append(line)
        else:
            steps.append([line])

    output = []
    if answer:
        output.append(answer)
    if steps:
        if answer:
            output.extend(["", "خطوات الحل:", ""])
        else:
            output.extend(["خطوات الحل:", ""])
        for index, parts in enumerate(steps, start=1):
            first = parts[0].strip()
            output.append(f"{index}. {first}" if first else f"{index}.")
            output.extend(part for part in parts[1:] if part.strip())

    formatted = "\n".join(output) if output else raw.strip()
    for token, block in pre_blocks.items():
        formatted = formatted.replace(token, f"<pre>{block}</pre>")
    return formatted
