"""Small, dependency-free helpers for safe Telegram bot routing and rendering."""
from __future__ import annotations

import html
import hmac
import re
from html.parser import HTMLParser
from typing import Any, Optional


_ALLOWED_TAGS = frozenset({
    "b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre"
})


_TRANSIENT_GEMINI_SERVER_CODES = frozenset({500, 502, 503, 504, 529})


def build_question_ocr_prompt(caption: str = "") -> str:
    """Create a transcription prompt that preserves explicit geometry-diagram facts."""
    prompt = (
        "استخرج كل النص الظاهر في الصورة كما هو، بما في ذلك عناوين القطع والفقرات "
        "والأسئلة والخيارات والأرقام والرموز. لا تحل السؤال ولا تختَر إجابة.\n"
        "ضع [غير واضح] مكان أي جزء لا يمكن قراءته.\n\n"
        "إذا احتوت الصورة على رسم هندسي، فأضف بعد النص قسمًا اسمه (وصف معطيات الرسم) "
        "وانقل الحقائق المرئية فقط بصياغة منظمة: أسماء المثلثات ورؤوسها، "
        "كل زاوية وعند أي رأس تقع، الحروف أو الرموز المكتوبة داخل الزوايا، "
        "علامات الأقواس المتساوية للزوايا إذا كان تطابقها واضحًا، "
        "وأطوال الأضلاع مع اسمي طرفي كل ضلع. اكتب الزاوية ذات ثلاثة أحرف "
        "مع تحديد أن الحرف الأوسط هو رأس الزاوية. اذكر الضلع المشترك بين المثلثين "
        "إذا كان ظاهرًا. لا تستنتج تساوي زوايا أو تشابهًا من شكل الرسم أو حجمه، "
        "ولا تخمّن أي علامة غير واضحة.\n"
        "استخدم عند إمكان القراءة صيغًا مثل: (في المثلث أ ب ج: الزاوية ب = س)، "
        "(الزاوية أ ج ب = ص)، (طول أ ب = 16 سم)، (الضلع أ ج مشترك). "
        "إذا ظهر سؤال تناظر لفظي، فانسخ الزوج الأصلي في سطر مستقل، ثم انسخ كل خيار في سطر مستقل "
        "مع حرفه وترتيبه كما في الصورة. لا تجمع خيارين في سطر واحد، ولا تحذف خيارًا أو تعِد صياغته، "
        "ولا تضف علاقة أو إجابة من عندك. إذا تعذر قراءة خيار، احتفظ بحرفه واكتب بعده [غير واضح] "
        "بدل إسقاطه. استخدم التنسيق: الزوج الأصلي ثم (أ) ... ثم (ب) ... ثم (ج) ... ثم (د) ... "
        "متى كانت هذه الخيارات ظاهرة. أعد النص ووصف المعطيات فقط دون حل."
    )
    if caption:
        prompt += f"\nتعليق الطالب: {caption}"
    return prompt



def build_quantitative_focus_ocr_prompt(question_kind: str, caption: str = "") -> str:
    """Second-pass OCR focused on the structure needed by exact quantitative solvers."""
    kind = str(question_kind or "").strip().lower()
    if kind == "triangle_similarity":
        task = (
            "استخرج بيانات مسألة تشابه المثلثين فقط، ولا تحلها. "
            "اكتب كل مثلث ورؤوسه بالترتيب، وكل زاوية ورأسها (الحرف الأوسط لرأس الزاوية)، "
            "والرمز المكتوب داخلها، وكل ضلع مع طرفيه وطوله، والضلع المشترك، "
            "والضلع المطلوب. لا تستنتج المطابقة من شكل الرسم. "
            "أضف قائمة منفصلة للرؤوس المتناظرة اعتمادًا على رموز الزوايا المتساوية فقط، "
            "ثم استخرج الأضلاع المتناظرة واكتب كل ضلع من المثلث الأول والضلع الذي يقابله في الثاني بمطابقة طرفي الضلع. "
            "لا ترتب الأضلاع حسب أطوالها ولا تجمعها تصاعديًا؛ حافظ على ترتيب التناظر. "
            "إذا كانت علامة أو قيمة غير مقروءة فاكتب [غير واضح]."
        )
    elif kind == "algebraic_chain_ratio":
        task = (
            "استخرج مسألة سلسلة المساواة الجبرية والتعبير المطلوب فقط، ولا تحلها. "
            "انسخ سلسلة المساواة حرفيًا، مع كل معامل أمام المتغير، "
            "ثم اكتب البسط والمقام والأقواس وعلامات الضرب والقسمة كما تظهر، "
            "ثم خيارات هذا السؤال فقط كل خيار في سطر. لا تستنتج أو تصحح أي رمز."
        )
    else:
        task = "استخرج نص السؤال الكمي ومعطياته وخياراته فقط، دون حل أو تخمين."
    prompt = (
        "هذه محاولة قراءة ثانية مخصصة للتأكد من الرموز والمعطيات. "
        "لا تعطِ الإجابة ولا تشرح الحل.\n" + task
    )
    if caption:
        prompt += f"\nتعليق الطالب: {caption}"
    return prompt


def telegram_error_summary(error: Any, max_description_chars: int = 180) -> str:
    """Return a compact Telegram API diagnostic without logging message text or request URLs."""
    error_name = type(error).__name__
    code = getattr(error, "error_code", None)
    if code is None:
        response = getattr(error, "response", None)
        code = getattr(response, "status_code", None)

    description = getattr(error, "description", None)
    if description is not None:
        description = re.sub(r"\s+", " ", str(description)).strip()
        description = re.sub(
            r"(?i)\b\d{7,}:[A-Za-z0-9_-]{20,}\b",
            "[redacted]",
            description,
        )
        description = description[:max(0, int(max_description_chars))]

    parts = [error_name]
    if code is not None:
        parts.append(f"code={code}")
    if description:
        parts.append(f"description={description}")
    return " ".join(parts)


def generate_with_model_fallback(
    models: Any,
    contents: Any,
    primary_model: str,
    fallback_model: str,
    server_error_type: Any,
    client_error_type: Any = None,
    on_primary_quota: Any = None,
    generation_config: Any = None,
) -> tuple[Any, str]:
    """Retry transient server errors and primary-model 429s on one fallback."""
    can_fallback = bool(fallback_model and fallback_model != primary_model)

    def generate(model: str) -> Any:
        kwargs = {"model": model, "contents": contents}
        if generation_config is not None:
            kwargs["config"] = generation_config
        return models.generate_content(**kwargs)

    try:
        return (
            generate(primary_model),
            primary_model,
        )
    except server_error_type as exc:
        if (
            getattr(exc, "code", None) not in _TRANSIENT_GEMINI_SERVER_CODES
            or not can_fallback
        ):
            raise

        print(
            f"Gemini primary model {primary_model} returned server error "
            f"({getattr(exc, 'code', 'unknown')}); trying fallback {fallback_model}."
        )
    except Exception as exc:
        is_quota_error = (
            client_error_type is not None
            and isinstance(exc, client_error_type)
            and getattr(exc, "code", None) == 429
        )
        if not is_quota_error or not can_fallback:
            raise
        if callable(on_primary_quota):
            on_primary_quota()
        print(
            f"Gemini primary model {primary_model} reached quota (429); "
            f"trying fallback {fallback_model} on the same project."
        )

    try:
        response = generate(fallback_model)
    except server_error_type as fallback_exc:
        print(
            f"Gemini fallback model {fallback_model} returned server error "
            f"({getattr(fallback_exc, 'code', 'unknown')})."
        )
        raise
    return response, fallback_model


class _SafeTelegramHTML(HTMLParser):
    """Keep a tiny formatting allowlist, strip attributes, escape all text."""

    def __init__(self, max_utf16_units: int = 3900) -> None:
        super().__init__(convert_charrefs=True)
        self.max_utf16_units = max(1, int(max_utf16_units))
        self.output: list[str] = []
        self.stack: list[str] = []
        self.text_units = 0
        self.truncated = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if self.truncated or tag not in _ALLOWED_TAGS:
            return
        self.output.append(f"<{tag}>")
        self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if self.truncated or tag not in _ALLOWED_TAGS:
            return
        self.output.extend((f"<{tag}>", f"</{tag}>"))

    def handle_endtag(self, tag: str) -> None:
        if self.truncated or tag not in self.stack:
            return
        while self.stack:
            current = self.stack.pop()
            self.output.append(f"</{current}>")
            if current == tag:
                break

    def handle_data(self, data: str) -> None:
        if self.truncated or not data:
            return
        remaining = self.max_utf16_units - self.text_units
        kept: list[str] = []
        for char in data:
            units = len(char.encode("utf-16-le")) // 2
            if units > remaining:
                self.truncated = True
                break
            kept.append(char)
            self.text_units += units
            remaining -= units
        if kept:
            self.output.append(html.escape("".join(kept), quote=False))
        if self.truncated:
            self.output.append("…")

    def finish(self) -> str:
        while self.stack:
            self.output.append(f"</{self.stack.pop()}>")
        return "".join(self.output).strip()


def strip_target_bot_command(value: Any, bot_username: Optional[str]) -> str:
    """Remove the explicit QA command prefix while preserving the question text."""
    text = str(value or "").strip()
    username = str(bot_username or "").strip().lstrip("@")
    if not username:
        return text
    pattern = rf"^/ask@{re.escape(username)}(?=\s|$)"
    return re.sub(pattern, "", text, count=1, flags=re.IGNORECASE).strip()


def strip_bot_mention(value: Any, bot_username: Optional[str]) -> str:
    """Remove this bot's exact @username mention while preserving the student's request."""
    text = str(value or "")
    username = str(bot_username or "").strip().lstrip("@")
    if not username:
        return text.strip()

    pattern = rf"(?<![\w@])@{re.escape(username)}(?![\w])"
    text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip(" \t\r\n,،:：-–—")


def _read_math_braced_group(value: str, start: int) -> tuple[str, int] | None:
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


def _normalize_math_inner(value: str) -> str:
    result = str(value or "")
    wrapper = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}")
    for _ in range(6):
        updated = wrapper.sub(r"\1", result)
        if updated == result:
            break
        result = updated
    result = result.replace(r"\times", " × ").replace(r"\cdot", " × ")
    result = result.replace(r"\div", " ÷ ")
    result = result.replace(r"\left", "").replace(r"\right", "")
    result = result.replace("{", "(").replace("}", ")")
    return re.sub(r"\s+", " ", result).strip()


def normalize_math_output_for_telegram(value: Any) -> str:
    """Convert common LaTeX math into readable plain text for Telegram."""
    result = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    # Preserve spacing inside Telegram <pre> blocks; it carries the columns of
    # stacked fractions and aligned multi-step equations.
    pre_blocks = []

    def hold_pre_block(match):
        token = f"\uFFF0PRE{len(pre_blocks)}\uFFF1"
        pre_blocks.append((token, match.group(1)))
        return token

    result = re.sub(r"<pre>(.*?)</pre>", hold_pre_block, result, flags=re.DOTALL)
    result = result.replace(r"\\", "\n")

    wrapper = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{")
    for _ in range(8):
        match = wrapper.search(result)
        if not match:
            break
        group = _read_math_braced_group(result, match.end() - 1)
        if not group:
            break
        body, end = group
        result = result[:match.start()] + body + result[end:]

    for _ in range(12):
        match = re.search(r"\\(?:d?frac)\s*", result)
        if not match:
            break
        first = _read_math_braced_group(result, match.end())
        if not first:
            break
        numerator, next_index = first
        second = _read_math_braced_group(result, next_index)
        if not second:
            break
        denominator, end = second
        replacement = (
            f"({_normalize_math_inner(numerator)}) ÷ "
            f"({_normalize_math_inner(denominator)})"
        )
        result = result[:match.start()] + replacement + result[end:]

    for _ in range(8):
        match = re.search(r"\\sqrt\s*\{", result)
        if not match:
            break
        group = _read_math_braced_group(result, match.end() - 1)
        if not group:
            break
        body, end = group
        result = result[:match.start()] + f"√({body})" + result[end:]

    replacements = {
        r"\times": " × ", r"\cdot": " × ", r"\div": " ÷ ",
        r"\pm": " ± ", r"\neq": " ≠ ", r"\leq": " ≤ ",
        r"\geq": " ≥ ", r"\approx": " ≈ ", r"\pi": "π",
        r"\infty": "∞", r"\left": "", r"\right": "",
        r"\displaystyle": "", r"\,": " ", r"\;": " ",
        r"\!": "", r"\quad": " ", r"\qquad": " ",
    }
    for source, target in replacements.items():
        result = result.replace(source, target)

    result = result.replace("$", "").replace("$", "")
    result = re.sub(r"\^\s*\{([^{}]+)\}", r"^\1", result)
    result = re.sub(r"\\([A-Za-z]+)", r"\1", result)
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r" *\n *", "\n", result)
    for token, block in pre_blocks:
        result = result.replace(token, f"<pre>{block}</pre>")
    return result.strip()


_ANSWER_PARAGRAPH_HEADING_RE = re.compile(
    r"^(?:</?(?:b|strong|i|em|u|ins)>\s*)*"
    r"(?:الإجابة(?:\s+(?:الصحيحة|النهائية|المعتمدة))?|"
    r"سبب الاختيار|سبب الإجابة|وجه المطابقة|التفسير المختصر)\s*[:：]",
    re.IGNORECASE,
)
_INLINE_REASON_HEADING_RE = re.compile(
    r"[ \t]+(?=(?:</?(?:b|strong|i|em|u|ins)>\s*)*"
    r"(?:سبب الاختيار|سبب الإجابة|وجه المطابقة|التفسير المختصر)\s*[:：])",
    re.IGNORECASE,
)


def ensure_telegram_answer_paragraph_spacing(value: Any) -> str:
    """Keep answer and reason headings in distinct paragraphs on every send path."""
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    # A model may put the reason heading on the answer line instead of a new line.
    text = _INLINE_REASON_HEADING_RE.sub("\n\n", text)
    output: list[str] = []
    for line in text.split("\n"):
        visible = line.strip()
        if (
            visible
            and _ANSWER_PARAGRAPH_HEADING_RE.match(visible)
            and output
            and output[-1].strip()
        ):
            output.append("")
        output.append(line)
    return "\n".join(output).strip()


def sanitize_telegram_html(value: Any, max_utf16_units: int = 3900) -> str:
    """Sanitize model output for Telegram HTML and keep it below message limits."""
    parser = _SafeTelegramHTML(max_utf16_units=max_utf16_units)
    parser.feed(ensure_telegram_answer_paragraph_spacing(value))
    parser.close()
    return parser.finish() or "تعذر إنشاء إجابة نصية واضحة."


def strip_telegram_html(value: Any) -> str:
    """Return readable plain text for a fallback send without parse_mode."""
    parser = _PlainText()
    parser.feed(str(value or ""))
    parser.close()
    return parser.text.strip() or "تعذر عرض الإجابة بسبب مشكلة في تنسيقها."


class _PlainText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    @property
    def text(self) -> str:
        return "".join(self.parts)


def is_valid_webhook_secret(value: Any) -> bool:
    """Telegram webhook secrets should be random, URL-safe, and hard to guess."""
    token = str(value or "")
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token))


def verify_webhook_secret(supplied: Any, expected: Any) -> bool:
    """Compare Telegram webhook secrets safely, including malformed Unicode input."""
    expected_text = str(expected or "")
    if not expected_text:
        return False
    supplied_bytes = str(supplied or "").encode("utf-8")
    expected_bytes = expected_text.encode("utf-8")
    return hmac.compare_digest(supplied_bytes, expected_bytes)


def _is_bot_targeted_message(
    message: Any,
    bot_username: Optional[str],
    bot_id: Optional[int],
) -> bool:
    """Match an exact bot mention or a reply to this bot."""
    content = " ".join(
        str(part or "")
        for part in (
            getattr(message, "text", None),
            getattr(message, "caption", None),
        )
    )
    if bot_username:
        username = re.escape(bot_username.lstrip("@"))
        direct_mention = re.search(
            rf"(?<!\w)@{username}(?!\w)",
            content,
            flags=re.IGNORECASE,
        )
        command_mention = re.search(
            rf"(?<!\w)/[A-Za-z0-9_]+@{username}(?!\w)",
            content,
            flags=re.IGNORECASE,
        )
        if direct_mention or command_mention:
            return True

    reply = getattr(message, "reply_to_message", None)
    sender = getattr(reply, "from_user", None) if reply is not None else None
    if sender is None or not bool(getattr(sender, "is_bot", False)):
        return False
    sender_id = getattr(sender, "id", None)
    if bot_id is not None:
        return sender_id == bot_id
    expected_username = (bot_username or "").lstrip("@").casefold()
    actual_username = str(getattr(sender, "username", "") or "").lstrip("@").casefold()
    return bool(expected_username and actual_username == expected_username)


def should_respond_to_message(
    message: Any,
    bot_username: Optional[str],
    bot_id: Optional[int],
    allowed_group_usernames: tuple[str, ...] = (),
    qa_bot_username: Optional[str] = None,
    qa_group_username: Optional[str] = None,
) -> bool:
    """Answer humans as before; allow only one explicitly configured QA bot in its test group."""
    chat = getattr(message, "chat", None)
    if getattr(chat, "type", None) not in {"group", "supergroup"}:
        return False

    chat_username = str(getattr(chat, "username", "") or "").lstrip("@").casefold()
    allowed = {
        str(username or "").lstrip("@").casefold()
        for username in allowed_group_usernames
        if str(username or "").strip()
    }
    if not chat_username or chat_username not in allowed:
        return False

    sender = getattr(message, "from_user", None)
    if sender is not None and bool(getattr(sender, "is_bot", False)):
        expected_qa_bot = str(qa_bot_username or "").strip().lstrip("@").casefold()
        expected_qa_group = str(qa_group_username or "").strip().lstrip("@").casefold()
        actual_sender = str(getattr(sender, "username", "") or "").strip().lstrip("@").casefold()
        if (
            not expected_qa_bot
            or not expected_qa_group
            or actual_sender != expected_qa_bot
            or chat_username != expected_qa_group
        ):
            return False

    return _is_bot_targeted_message(message, bot_username, bot_id)


def should_redirect_group_message(
    message: Any,
    bot_username: Optional[str],
    bot_id: Optional[int],
    primary_group_username: str,
    allowed_group_usernames: tuple[str, ...] = (),
) -> bool:
    """Redirect targeted human messages only; never start bot-to-bot reply chains."""
    sender = getattr(message, "from_user", None)
    if sender is not None and bool(getattr(sender, "is_bot", False)):
        return False

    chat = getattr(message, "chat", None)
    if getattr(chat, "type", None) not in {"group", "supergroup"}:
        return False

    chat_username = str(getattr(chat, "username", "") or "").lstrip("@").casefold()
    primary = str(primary_group_username or "").lstrip("@").casefold()
    allowed = {
        str(username or "").lstrip("@").casefold()
        for username in allowed_group_usernames
        if str(username or "").strip()
    }
    if chat_username and (chat_username == primary or chat_username in allowed):
        return False
    return _is_bot_targeted_message(message, bot_username, bot_id)
