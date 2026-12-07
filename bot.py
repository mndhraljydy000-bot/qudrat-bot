import os
import sys
import re
import json
import math
import html
import base64
import mimetypes
import threading
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Optional

import telebot
from telebot import types as tg_types
from flask import Flask, request, abort
from waitress import serve
from supabase import create_client
from google import genai
from google.genai import types as genai_types, errors as genai_errors


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BOT_TOKEN = os.environ.get("TELEGRAM_TOKEN")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SECRET = os.environ.get("SUPABASE_SECRET")

# Keep the existing secret URL path for compatibility, and use the same
# high-entropy secret as Telegram's webhook header token unless overridden.
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET")
TELEGRAM_SECRET_TOKEN = os.environ.get("TELEGRAM_SECRET_TOKEN") or WEBHOOK_SECRET
RENDER_URL = os.environ.get("RENDER_EXTERNAL_URL")

if not BOT_TOKEN or not SUPABASE_URL or not SUPABASE_SECRET:
    raise RuntimeError(
        "Missing required environment variables: TELEGRAM_TOKEN, "
        "SUPABASE_URL, SUPABASE_SECRET"
    )

if not WEBHOOK_SECRET:
    raise RuntimeError("WEBHOOK_SECRET must be configured; refusing an insecure default.")

if not TELEGRAM_SECRET_TOKEN or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", TELEGRAM_SECRET_TOKEN):
    raise RuntimeError(
        "TELEGRAM_SECRET_TOKEN must contain 1-256 characters: A-Z, a-z, 0-9, _ or -."
    )

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

# Conservative software caps only. Set per-project values after checking
# each project's real limits in Google AI Studio.
DEFAULT_RPD = int(os.environ.get("GEMINI_DEFAULT_RPD", "20"))
DEFAULT_RPM = int(os.environ.get("GEMINI_DEFAULT_RPM", "2"))
MAX_MODEL_ATTEMPTS = int(os.environ.get("GEMINI_MAX_PROJECT_ATTEMPTS", "9"))
MAX_CONCURRENT_GEMINI_REQUESTS = max(
    1, int(os.environ.get("GEMINI_MAX_CONCURRENT_REQUESTS", "3"))
)

MAX_TELEGRAM_TEXT = 3800
MAX_CONTEXT_RECORDS = 12
MAX_CONTEXT_CHARS_PER_RECORD = 1800

supabase = create_client(SUPABASE_URL, SUPABASE_SECRET)

bot = telebot.TeleBot(
    BOT_TOKEN,
    threaded=True,
    num_threads=int(os.environ.get("BOT_WORKER_THREADS", "8")),
)
app = Flask(__name__)


# ---------------------------------------------------------------------------
# Gemini project pool: one independent Google Cloud project per slot.
# Slots 2-9 remain disabled until their secrets are added to Render.
# ---------------------------------------------------------------------------

@dataclass
class GeminiProject:
    slot: int
    api_key: str
    model: str
    daily_limit: int
    rpm_limit: int
    tpm_limit: int
    client: Any


class NoGeminiCapacity(RuntimeError):
    pass


class GeminiProjectPool:
    def __init__(self):
        self._projects = []
        self._cursor = 0
        self._lock = threading.Lock()
        self._request_semaphore = threading.BoundedSemaphore(
            MAX_CONCURRENT_GEMINI_REQUESTS
        )

        for slot in range(1, 10):
            key = os.environ.get(f"GEMINI_API_KEY_{slot}")
            if slot == 1 and not key:
                key = os.environ.get("GEMINI_API_KEY")  # legacy slot-1 name

            if not key:
                continue

            model = os.environ.get(f"GEMINI_MODEL_{slot}", DEFAULT_MODEL)
            daily_limit = int(os.environ.get(f"GEMINI_RPD_{slot}", str(DEFAULT_RPD)))
            rpm_limit = int(os.environ.get(f"GEMINI_RPM_{slot}", str(DEFAULT_RPM)))
            # 0 disables TPM reservation until the project's exact value is
            # checked in AI Studio. The estimated token count is still stored.
            tpm_limit = int(os.environ.get(f"GEMINI_TPM_{slot}", os.environ.get("GEMINI_DEFAULT_TPM", "0")))

            if daily_limit < 1 or rpm_limit < 1 or tpm_limit < 0:
                print(f"Gemini slot {slot} disabled: invalid software limits.")
                continue

            self._projects.append(
                GeminiProject(
                    slot=slot,
                    api_key=key,
                    model=model,
                    daily_limit=daily_limit,
                    rpm_limit=rpm_limit,
                    tpm_limit=tpm_limit,
                    client=genai.Client(api_key=key),
                )
            )

        # Never print API keys.
        print(
            "Gemini projects configured:",
            [p.slot for p in self._projects],
        )

    def _estimate_tokens(self, contents, config=None) -> int:
        text_chars = 0
        image_count = 0

        for item in contents if isinstance(contents, list) else [contents]:
            if isinstance(item, str):
                text_chars += len(item)
            elif getattr(item, "inline_data", None) is not None:
                image_count += 1

        image_tokens = int(os.environ.get("GEMINI_IMAGE_TOKEN_ESTIMATE", "4096"))
        chars_per_input_token = float(
            os.environ.get("GEMINI_CHARS_PER_INPUT_TOKEN", "2.5")
        )
        if chars_per_input_token <= 0:
            chars_per_input_token = 2.5

        # Gemini TPM is an input-token limit. This is a conservative local
        # estimate, not Google's tokenizer; actual per-project TPM is configurable.
        estimated = math.ceil(text_chars / chars_per_input_token) + image_count * image_tokens
        return max(1, int(estimated))

    def _reserve(self, project: GeminiProject, token_estimate: int) -> bool:
        result = supabase.rpc(
            "reserve_gemini_request",
            {
                "p_project_slot": project.slot,
                "p_model": project.model,
                "p_daily_limit": project.daily_limit,
                "p_rpm_limit": project.rpm_limit,
                "p_tpm_limit": project.tpm_limit,
                "p_token_estimate": token_estimate,
            },
        ).execute()

        data = result.data
        if isinstance(data, bool):
            return data
        if isinstance(data, list) and data:
            return bool(data[0])
        if isinstance(data, dict):
            # Defensive compatibility for RPC wrappers.
            return bool(data.get("reserve_gemini_request", False))
        return False

    def _candidate_order(self, excluded_slots):
        with self._lock:
            projects = list(self._projects)
            if not projects:
                return []

            start = self._cursor % len(projects)
            ordered = projects[start:] + projects[:start]
            self._cursor = (start + 1) % len(projects)

        return [p for p in ordered if p.slot not in excluded_slots]

    def generate(self, contents, config=None):
        # Bound simultaneous Gemini calls to keep image/text memory use
        # predictable on the small Render instance.
        with self._request_semaphore:
            return self._generate_unlimited(contents, config)

    def _generate_unlimited(self, contents, config=None):
        if not self._projects:
            raise NoGeminiCapacity(
                "No Gemini API project is configured. Add GEMINI_API_KEY_1."
            )

        token_estimate = self._estimate_tokens(contents, config)
        excluded = set()
        last_error = None
        attempts = min(MAX_MODEL_ATTEMPTS, len(self._projects))

        for _ in range(attempts):
            reserved_project = None

            for project in self._candidate_order(excluded):
                try:
                    if self._reserve(project, token_estimate):
                        reserved_project = project
                        break
                    excluded.add(project.slot)
                except Exception as exc:
                    # Fail closed: do not bypass the shared quota counter.
                    print(
                        f"Gemini reservation failed for slot {project.slot}: "
                        f"{type(exc).__name__}"
                    )
                    excluded.add(project.slot)

            if reserved_project is None:
                raise NoGeminiCapacity(
                    "No configured Gemini project currently has available capacity."
                )

            try:
                response = reserved_project.client.models.generate_content(
                    model=reserved_project.model,
                    contents=contents,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    raise RuntimeError("Gemini returned an empty text response.")

                return {
                    "text": text.strip(),
                    "model": reserved_project.model,
                    "project_slot": reserved_project.slot,
                    "response": response,
                }

            except (genai_errors.ClientError, genai_errors.ServerError) as exc:
                last_error = exc
                code = getattr(exc, "code", None)
                print(
                    f"Gemini API error on slot {reserved_project.slot}: "
                    f"HTTP {code}"
                )

                # Try another independent project only for capacity or transient
                # service errors. Invalid requests/configuration are not retried.
                if code in (401, 403, 429, 500, 502, 503, 504):
                    excluded.add(reserved_project.slot)
                    continue
                raise

        if last_error:
            raise last_error
        raise NoGeminiCapacity("No Gemini project could accept this request.")


gemini_pool = GeminiProjectPool()


# ---------------------------------------------------------------------------
# Formatting, Telegram helpers, and safe diagnostics
# --------------------------------------------------------------------------------------

def fix_bidi(text: str) -> str:
    """Add directional marks around Arabic spans inside preformatted blocks."""
    def process_pre(match):
        content = match.group(1)
        fixed = re.sub(
            r"([\u0600-\u06FF]+)",
            lambda m: "\u200e" + m.group(1) + "\u200e",
            content,
        )
        return f"<pre>{fixed}</pre>"

    return re.sub(r"<pre>(.*?)</pre>", process_pre, text, flags=re.DOTALL)


def strip_html(text: str) -> str:
    text = re.sub(r"</?(?:b|strong|i|em|u|s|code|pre)>", "", text, flags=re.I)
    text = re.sub(r"<a\s+href=['\"][^'\"]*['\"]\s*>", "", text, flags=re.I)
    text = re.sub(r"</a>", "", text, flags=re.I)
    return html.unescape(text)


def split_telegram_text(text: str, limit: int = MAX_TELEGRAM_TEXT):
    text = (text or "").strip()
    if len(text) <= limit:
        return [text]

    # Prefer paragraph boundaries. If HTML markup is present, switch to plain
    # text before chunking to avoid splitting a tag in half.
    plain = strip_html(text)
    chunks = []
    while len(plain) > limit:
        cut = plain.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = plain.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(plain[:cut].strip())
        plain = plain[cut:].strip()
    if plain:
        chunks.append(plain)
    return chunks


def send_chat_action(chat_id):
    try:
        bot.send_chat_action(chat_id, "typing")
    except Exception:
        pass


def extract_json_object(text):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Retrieval and context
# ---------------------------------------------------------------------------

def search_knowledge(query_text: str, match_count: int = 6):
    if not query_text or not query_text.strip():
        return []

    try:
        response = supabase.rpc(
            "search_qudrat_knowledge",
            {"query_text": query_text[:4000], "match_count": match_count},
        ).execute()
        return response.data or []
    except Exception as exc:
        print("Knowledge RPC unavailable:", type(exc).__name__)

    # Compatibility fallback until all data has been migrated to v2.
    try:
        response = supabase.rpc(
            "search_qudrat_questions",
            {"query_text": query_text[:4000], "match_count": min(match_count, 5)},
        ).execute()
        rows = response.data or []
        for row in rows:
            row["record_type"] = "question"
            row["content_text"] = None
            row["explanation"] = row.get("explanation")
            row["item_kind"] = None
            row["source_code"] = None
            row["section_name"] = None
            row["section_number"] = None
        return rows
    except Exception as exc:
        print("Legacy retrieval unavailable:", type(exc).__name__)
        return []


def retrieve_parent_answer(message):
    reply = getattr(message, "reply_to_message", None)
    if not reply or not getattr(reply, "from_user", None):
        return None

    if not reply.from_user.is_bot:
        return None

    try:
        response = (
            supabase.table("answer_messages")
            .select("*")
            .eq("telegram_chat_id", message.chat.id)
            .eq("bot_message_id", reply.message_id)
            .gt("expires_at", datetime.now(timezone.utc).isoformat())
            .limit(1)
            .execute()
        )
        rows = response.data or []
        if not rows:
            return None

        parent = rows[0]
        current_user_id = message.from_user.id
        owner_id = int(parent.get("telegram_user_id"))

        # A different group member may reply to the answer, but never inherits
        # the previous user's private conversation history.
        if owner_id != current_user_id:
            parent = {
                "question_text": parent.get("question_text", ""),
                "answer_text": parent.get("answer_text", ""),
                "conversation_context": [],
                "retrieval_context": parent.get("retrieval_context", []),
            }

        return parent
    except Exception as exc:
        print("Reply context lookup failed:", type(exc).__name__)
        return None


def build_context_text(records):
    if not records:
        return "لم يتم العثور على مادة مرجعية مطابقة في قاعدة المعرفة."

    sections = []
    for i, row in enumerate(records[:MAX_CONTEXT_RECORDS], 1):
        kind = row.get("record_type", "knowledge")
        item = [f"[مادة مرجعية {i} | النوع: {kind}]"]

        question = row.get("question_text")
        if question:
            item.append("النص: " + str(question)[:MAX_CONTEXT_CHARS_PER_RECORD])

        options = row.get("options")
        if options:
            item.append("الخيارات: " + json.dumps(options, ensure_ascii=False)[:1000])

        answer = row.get("stored_answer")
        if answer:
            item.append(
                "إجابة المصدر (مرجع للمقارنة فقط وليست إجابة نهائية): "
                + str(answer)[:500]
            )

        explanation = row.get("explanation")
        if explanation:
            item.append("شرح مستخرج: " + str(explanation)[:MAX_CONTEXT_CHARS_PER_RECORD])

        content = row.get("content_text")
        if content:
            item.append("قاعدة/شرح/قطعة/حل مثال: " + str(content)[:MAX_CONTEXT_CHARS_PER_RECORD])

        section_name = row.get("section_name")
        section_number = row.get("section_number")
        if row.get("source_code") == "ihab_verbal" and (section_name or section_number):
            item.append(
                "بيانات القسم اللفظي (للاستخدام فقط إذا طلب الطالب اسم القسم أو رقمه): "
                + f"{section_name or ''} | {section_number or ''}"
            )

        # Source/page metadata is intentionally not passed into student-facing
        # text. It can be kept in retrieval_context for internal review.
        sections.append("\n".join(item))

    return "\n\n".join(sections)


def wants_verbal_section(user_text: str) -> bool:
    if not user_text:
        return False
    patterns = [
        r"(?:اسم|رقم)\s*(?:القسم|قسم السؤال)",
        r"(?:ما|وش|ايش)\s*(?:اسم|رقم)\s*(?:القسم|قسم السؤال)",
        r"في\s*أي\s*قسم",
        r"أي\s*قسم\s*(?:هذا|هو)",
    ]
    return any(re.search(pattern, user_text) for pattern in patterns)


# ---------------------------------------------------------------------------
# Gemini prompts: learn from source material, solve independently.
# Student-facing answers do not expose books or page numbers.
# ---------------------------------------------------------------------------

BASE_SYSTEM_PROMPT = """
أنت معلّم متخصص في اختبار القدرات السعودي، الكمي واللفظي.

المنهج:
1) افهم المطلوب أولاً وحدد نوع السؤال والبيانات المهمة.
2) استخدم القواعد والأمثلة والشروحات المرجعية لاكتساب طريقة الحل.
3) لا تنسخ إجابة المصدر دون تفكير. حلّ السؤال الحالي مستقلاً، ثم استخدم إجابة المصدر - إن وجدت - للتحقق فقط.
4) في المسائل الكمية، أعد فحص العمليات والوحدات والكسور والخيارات. لا تقبل نتيجة لا تتفق مع المعطيات.
5) في اللفظي، افهم العلاقة اللغوية أو سياق القطعة، ولا تختر إجابة لمجرد أنها إجابة محفوظة.
6) إذا تعارض استنتاجك مع الإجابة المرجعية، أعد الحساب والاستدلال. إذا بقي التعارض غير محسوم، اذكر عدم اليقين ولا تخترع نتيجة.
7) إذا كان السؤال جديداً، عمّم القاعدة أو أسلوب الحل المستفاد من الأمثلة وطبّقه على المعطيات الجديدة.
8) إذا كانت المعطيات ناقصة أو الصورة لا تسمح بقراءة السؤال بثقة، اطلب توضيحاً محدداً.
9) لا تخترع خيارات أو نصوصاً أو قواعد غير موجودة.
10) اشرح خطوات الحل بصورة تعليمية مختصرة وواضحة.

قواعد الإخراج:
- أجب بالعربية المبسطة.
- لا تذكر اسم أي كتاب أو مصدر أو رقم صفحة، حتى لو وُجد في السياق المرجعي.
- في اللفظي فقط: لا تذكر اسم القسم أو رقمه إلا إذا طلب الطالب ذلك صراحة.
- لا تقل إنك بحثت في قاعدة بيانات أو استخدمت نموذج ذكاء اصطناعي.
- لا تستخدم Markdown. استخدم HTML بسيطاً فقط: <b>, <i>, <pre>, <code>.
- عند كتابة المعادلات استخدم ترتيباً واضحاً، ويفضل <pre> للعمليات متعددة الأسطر.
- ابدأ بالجواب أو الفكرة الأساسية، ثم اعرض خطوات الحل، ثم النتيجة النهائية.
"""


def build_answer_prompt(user_text, records, parent_context=None):
    context = build_context_text(records)
    parent_block = ""

    if parent_context:
        parent_block = (
            "\nسياق الإجابة التي يرد عليها الطالب:\n"
            f"السؤال السابق: {parent_context.get('question_text', '')[:1500]}\n"
            f"إجابة البوت السابقة: {parent_context.get('answer_text', '')[:2500]}\n"
        )

        history = parent_context.get("conversation_context")
        if isinstance(history, list) and history:
            history_lines = []
            for item in history[-8:]:
                if not isinstance(item, dict):
                    continue
                role = "الطالب" if item.get("role") == "user" else "البوت"
                content = str(item.get("content") or "").strip()
                if content:
                    history_lines.append(f"{role}: {content[:1800]}")
            if history_lines:
                parent_block += (
                    "\nسجل المحادثة السابقة بالترتيب:\n"
                    + "\n".join(history_lines)
                    + "\n"
                )

        parent_block += (
            "تعامل مع الرسالة الحالية كسؤال متابعة على الإجابة السابقة، "
            "إلا إذا أوضح الطالب أنه انتقل إلى سؤال جديد.\n"
        )

    section_instruction = ""
    if wants_verbal_section(user_text):
        section_instruction = (
            "\nالطالب طلب صراحة اسم/رقم القسم اللفظي. "
            "إن كانت بيانات القسم موجودة في المادة المسترجعة، اذكرها. "
            "إن لم تكن موجودة، قل إنك لا تستطيع تحديدها من البيانات المتاحة."
        )

    return (
        BASE_SYSTEM_PROMPT
        + "\nالمواد المعرفية المرجعية (قد تحتوي إجابة مصدر؛ تعامل معها كمرجع للتحقق لا كحل معصوم):\n"
        + context
        + parent_block
        + section_instruction
        + "\n\nرسالة الطالب الحالية:\n"
        + user_text
        + "\n\nاكتب الحل أو سؤال المتابعة الآن."
    )


def extract_problem_from_image(image_bytes: bytes, mime_type: str):
    prompt = """
اقرأ الصورة لاستخراج نص السؤال أو الأسئلة الظاهرة فقط.
لا تحل الأسئلة ولا تختر الإجابة.
حافظ على الأرقام والكسور والرموز والخيارات كما تظهر، ولا تخمّن الجزء غير الواضح.
أخرج JSON صالحاً فقط بهذا الشكل:
{
  "questions": [
    {
      "question_text": "نص السؤال",
      "options": ["الخيار الأول", "الخيار الثاني"],
      "notes": "ملاحظة قصيرة عن أي جزء غير واضح"
    }
  ],
  "page_note": "ملاحظة عامة إن وجدت"
}
إذا كان هناك سؤال واحد فقط، أخرج عنصراً واحداً في questions.
إذا كانت الصورة غير واضحة، ضع ذلك في notes ولا تخترع النص.
"""
    result = gemini_pool.generate(
        [
            prompt,
            genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=3000,
            temperature=0.0,
        ),
    )

    parsed = extract_json_object(result["text"])
    if not isinstance(parsed, dict):
        return result["text"], result

    questions = parsed.get("questions")
    if not isinstance(questions, list) or not questions:
        return result["text"], result

    rendered = []
    for i, q in enumerate(questions, 1):
        if not isinstance(q, dict):
            continue
        rendered.append(f"السؤال {i}: {q.get('question_text', '')}")
        opts = q.get("options") or []
        if opts:
            rendered.append("الخيارات: " + " | ".join(str(x) for x in opts))
        note = q.get("notes")
        if note:
            rendered.append("ملاحظة القراءة: " + str(note))

    page_note = parsed.get("page_note")
    if page_note:
        rendered.append("ملاحظة الصورة: " + str(page_note))

    return "\n".join(rendered).strip(), result


def solve_text_or_image(user_text, image_bytes=None, mime_type=None, parent_context=None):
    image_question_text = ""
    ocr_result = None

    if image_bytes and not user_text.strip():
        image_question_text, ocr_result = extract_problem_from_image(
            image_bytes, mime_type or "image/jpeg"
        )
        retrieval_query = image_question_text
    elif image_bytes:
        # A caption that only says "solve this" is not a useful retrieval query.
        generic_captions = {
            "حل", "حل السؤال", "حلها", "اشرح", "اشرح السؤال",
            "حل السؤال واشرح", "جاوب",
            "حل السؤال أو الأسئلة الظاهرة في الصورة واشرح طريقة الحل",
            "حل السؤال الموجود في الصورة واشرح طريقة الحل",
        }
        useful_caption = re.sub(
            r"[\s\.،,!?؟]+", " ", user_text.strip().lower()
        ).strip()
        caption_word_count = len(re.findall(r"\w+", useful_caption))
        if (
            useful_caption in generic_captions
            or len(useful_caption) < 20
            or caption_word_count <= 4
        ):
            image_question_text, ocr_result = extract_problem_from_image(
                image_bytes, mime_type or "image/jpeg"
            )
            retrieval_query = image_question_text
        else:
            retrieval_query = useful_caption
    else:
        retrieval_query = user_text

    if parent_context:
        retrieval_query = (
            str(parent_context.get("question_text", ""))[:1000]
            + "\n"
            + str(parent_context.get("answer_text", ""))[:1200]
            + "\n"
            + retrieval_query
        )

    records = search_knowledge(retrieval_query, match_count=8)

    prompt_user_text = user_text.strip()
    if image_question_text:
        prompt_user_text = (
            (prompt_user_text + "\n") if prompt_user_text else ""
        ) + "النص المقروء من الصورة:\n" + image_question_text

    contents = [
        build_answer_prompt(prompt_user_text, records, parent_context)
    ]

    if image_bytes:
        contents.append(
            genai_types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type or "image/jpeg",
            )
        )

    result = gemini_pool.generate(
        contents,
        config=genai_types.GenerateContentConfig(
            max_output_tokens=int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "1800")),
            temperature=float(os.environ.get("GEMINI_TEMPERATURE", "0.2")),
        ),
    )

    answer = fix_bidi(result["text"])
    meta = {
        "model": result["model"],
        "project_slot": result["project_slot"],
        "records": records,
        "ocr_model": ocr_result.get("model") if ocr_result else None,
        "ocr_project_slot": ocr_result.get("project_slot") if ocr_result else None,
        "user_question": prompt_user_text,
    }
    return answer, meta


# ---------------------------------------------------------------------------
# Persistent answer context and student feedback
# ---------------------------------------------------------------------------

def lookup_feedback_prompt(message):
    reply = getattr(message, "reply_to_message", None)
    if not reply or not getattr(reply, "from_user", None) or not reply.from_user.is_bot:
        return None

    try:
        response = (
            supabase.table("answer_feedback")
            .select("id,answer_id,telegram_user_id,telegram_chat_id")
            .eq("telegram_chat_id", message.chat.id)
            .eq("telegram_user_id", message.from_user.id)
            .eq("feedback_prompt_message_id", reply.message_id)
            .limit(1)
            .execute()
        )
        rows = response.data or []
        return rows[0] if rows else None
    except Exception as exc:
        print("Feedback prompt lookup failed:", type(exc).__name__)
        return None


def handle_feedback_comment(message, feedback_row):
    comment = (message.text or "").strip()
    if not comment:
        bot.reply_to(message, "اكتب الملاحظة نصياً حتى أتمكن من تسجيلها.")
        return True

    try:
        (
            supabase.table("answer_feedback")
            .update({"comment": comment[:3000], "review_status": "pending"})
            .eq("id", feedback_row["id"])
            .eq("telegram_user_id", message.from_user.id)
            .execute()
        )
        bot.reply_to(
            message,
            "شكرًا على ملاحظتك. تم تسجيلها للمراجعة، ولن يتغير محتوى المعرفة قبل التحقق منها."
        )
    except Exception as exc:
        print("Feedback comment save failed:", type(exc).__name__)
        bot.reply_to(message, "تعذر حفظ الملاحظة الآن. حاول مرة أخرى لاحقاً.")
    return True


def build_feedback_keyboard(answer_id):
    keyboard = tg_types.InlineKeyboardMarkup(row_width=2)
    keyboard.add(
        tg_types.InlineKeyboardButton(
            "👍 صحيحة",
            callback_data=f"qfb:correct:{answer_id}",
        ),
        tg_types.InlineKeyboardButton(
            "👎 فيها خطأ",
            callback_data=f"qfb:incorrect:{answer_id}",
        ),
    )
    keyboard.add(
        tg_types.InlineKeyboardButton(
            "📝 تحتاج توضيحاً",
            callback_data=f"qfb:needs_clarification:{answer_id}",
        )
    )
    return keyboard


def persist_answer(message, bot_message_id, answer_text, meta, parent_context=None):
    records = meta.get("records") or []
    retrieval_context = []
    for row in records[:MAX_CONTEXT_RECORDS]:
        retrieval_context.append({
            "record_type": row.get("record_type"),
            "record_id": row.get("record_id"),
            "source_code": row.get("source_code"),
            "source_file": row.get("source_file"),
            "scan_page": row.get("scan_page"),
            "section_name": row.get("section_name"),
            "section_number": row.get("section_number"),
            "score": row.get("score"),
        })

    history = []
    if parent_context and isinstance(parent_context.get("conversation_context"), list):
        history = list(parent_context["conversation_context"])

    history.append({"role": "user", "content": meta.get("user_question", "")[:2500]})
    history.append({"role": "assistant", "content": answer_text[:3500]})
    history = history[-8:]

    row = {
        "telegram_chat_id": message.chat.id,
        "telegram_user_id": message.from_user.id,
        "incoming_message_id": message.message_id,
        "bot_message_id": bot_message_id,
        "question_text": meta.get("user_question", message.text or message.caption or "")[:4000],
        "answer_text": answer_text[:12000],
        "model_used": f"{meta.get('model')} (project slot {meta.get('project_slot')})",
        "retrieval_context": retrieval_context,
        "conversation_context": history,
    }

    try:
        result = supabase.table("answer_messages").insert(row).execute()
        rows = result.data or []
        return rows[0] if rows else None
    except Exception as exc:
        print("Answer context persistence failed:", type(exc).__name__)
        return None


def send_answer(message, answer_text, meta, parent_context=None):
    chunks = split_telegram_text(answer_text)
    if not chunks:
        chunks = ["لم أتمكن من تكوين إجابة واضحة. أعد إرسال السؤال بصورة أوضح."]

    sent_messages = []
    reply_anchor_id = message.message_id

    for index, chunk in enumerate(chunks):
        try:
            if index == 0:
                sent = bot.reply_to(
                    message,
                    chunk,
                    parse_mode="HTML",
                    allow_sending_without_reply=True,
                )
            else:
                sent = bot.send_message(
                    message.chat.id,
                    chunk,
                    parse_mode=None,
                    reply_to_message_id=reply_anchor_id,
                    allow_sending_without_reply=True,
                )
        except Exception as exc:
            # Retry as plain text if Telegram rejects malformed HTML.
            print("Telegram HTML send failed:", type(exc).__name__)
            plain = strip_html(chunk)
            if index == 0:
                sent = bot.reply_to(message, plain, parse_mode=None)
            else:
                sent = bot.send_message(
                    message.chat.id,
                    plain,
                    parse_mode=None,
                    reply_to_message_id=reply_anchor_id,
                    allow_sending_without_reply=True,
                )

        if not sent:
            continue

        sent_messages.append(sent)
        reply_anchor_id = sent.message_id

    if not sent_messages:
        return None

    # Persist every chunk so a student can reply to any part of a long answer.
    # The full answer is stored in each row to reconstruct the same context.
    final_answer_row = None
    for index, sent in enumerate(sent_messages):
        answer_row = persist_answer(
            message,
            sent.message_id,
            answer_text,
            meta,
            parent_context=parent_context,
        )

        # Keep one feedback keyboard for the complete multi-part answer.
        # The last Telegram message is the canonical point for rating.
        if index == len(sent_messages) - 1:
            final_answer_row = answer_row
            try:
                if answer_row and answer_row.get("id"):
                    bot.edit_message_reply_markup(
                        message.chat.id,
                        sent.message_id,
                        reply_markup=build_feedback_keyboard(answer_row["id"]),
                    )
            except Exception as exc:
                print("Feedback keyboard update failed:", type(exc).__name__)

    return sent_messages[-1]


@bot.callback_query_handler(func=lambda call: bool(call.data and call.data.startswith("qfb:")))
def handle_feedback_callback(call):
    try:
        _, rating, answer_id = call.data.split(":", 2)
    except ValueError:
        bot.answer_callback_query(call.id, "تعذر فهم التقييم.")
        return

    if rating not in ("correct", "incorrect", "needs_clarification"):
        bot.answer_callback_query(call.id, "نوع التقييم غير معروف.")
        return

    try:
        # Verify that the answer belongs to this chat and user or was posted
        # in this chat. The callback UUID alone is never trusted.
        answer_result = (
            supabase.table("answer_messages")
            .select("id")
            .eq("id", answer_id)
            .eq("telegram_chat_id", call.message.chat.id)
            .limit(1)
            .execute()
        )
        if not answer_result.data:
            bot.answer_callback_query(call.id, "لم أتمكن من العثور على الإجابة.")
            return

        feedback = {
            "answer_id": answer_id,
            "telegram_chat_id": call.message.chat.id,
            "telegram_user_id": call.from_user.id,
            "rating": rating,
            "review_status": "pending",
            "feedback_prompt_message_id": None,
        }

        upsert_result = supabase.table("answer_feedback").upsert(
            feedback,
            on_conflict="answer_id,telegram_user_id",
        ).execute()

        bot.answer_callback_query(call.id, "تم تسجيل تقييمك. شكرًا لك.")

        if rating in ("incorrect", "needs_clarification"):
            prompt_text = (
                "ما الجزء الذي ترى أنه غير صحيح؟ اكتب ملاحظتك بالرد على هذه الرسالة."
                if rating == "incorrect"
                else "ما النقطة التي تحتاج إلى توضيح؟ اكتب ملاحظتك بالرد على هذه الرسالة."
            )
            prompt = bot.send_message(
                call.message.chat.id,
                prompt_text,
                reply_markup=tg_types.ForceReply(selective=True),
                reply_to_message_id=call.message.message_id,
            )
            rows = upsert_result.data or []
            if not rows:
                rows = (
                    supabase.table("answer_feedback")
                    .select("id")
                    .eq("answer_id", answer_id)
                    .eq("telegram_user_id", call.from_user.id)
                    .limit(1)
                    .execute()
                    .data or []
                )
            if rows and rows[0].get("id"):
                supabase.table("answer_feedback").update(
                    {"feedback_prompt_message_id": prompt.message_id}
                ).eq("id", rows[0]["id"]).execute()

    except Exception as exc:
        print("Feedback save failed:", type(exc).__name__)
        bot.answer_callback_query(call.id, "تعذر حفظ التقييم الآن. حاول لاحقًا.")


# ---------------------------------------------------------------------------
# Incoming Telegram messages
# ---------------------------------------------------------------------------

def get_message_image(message):
    if getattr(message, "photo", None):
        file_info = bot.get_file(message.photo[-1].file_id)
        image_bytes = bot.download_file(file_info.file_path)
        return image_bytes, "image/jpeg"

    document = getattr(message, "document", None)
    if document:
        mime_type = document.mime_type or ""
        if not mime_type.startswith("image/"):
            return None, None
        file_info = bot.get_file(document.file_id)
        image_bytes = bot.download_file(file_info.file_path)
        if mime_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
            mime_type = mimetypes.guess_type(document.file_name or "")[0] or "image/jpeg"
        return image_bytes, mime_type

    return None, None


def process_student_message(message):
    feedback_row = lookup_feedback_prompt(message)
    if feedback_row and getattr(message, "text", None):
        handle_feedback_comment(message, feedback_row)
        return

    send_chat_action(message.chat.id)
    parent_context = retrieve_parent_answer(message)

    user_text = (message.text or message.caption or "").strip()
    image_bytes = None
    mime_type = None

    try:
        image_bytes, mime_type = get_message_image(message)
        if image_bytes and not user_text:
            user_text = "حل السؤال أو الأسئلة الظاهرة في الصورة واشرح طريقة الحل."
        if not image_bytes and not user_text:
            return

        answer, meta = solve_text_or_image(
            user_text,
            image_bytes=image_bytes,
            mime_type=mime_type,
            parent_context=parent_context,
        )
        send_answer(message, answer, meta, parent_context=parent_context)

    except NoGeminiCapacity:
        bot.reply_to(
            message,
            "الخدمة مشغولة حاليًا بسبب حدود الاستخدام المتاحة. حاول بعد قليل."
        )
    except (genai_errors.ClientError, genai_errors.ServerError) as exc:
        code = getattr(exc, "code", None)
        print("Gemini final error:", code)
        bot.reply_to(message, "تعذر إكمال الحل الآن. حاول مرة أخرى بعد قليل.")
    except Exception as exc:
        print("Message processing error:", type(exc).__name__)
        bot.reply_to(
            message,
            "واجهت مشكلة أثناء قراءة السؤال أو حله. أعد إرساله بصورة أوضح أو كنص."
        )


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    bot.reply_to(
        message,
        "أهلاً بك! أرسل سؤال قدرات نصًا أو صورة، وسأشرح لك خطوات الحل. "
        "وتستطيع الرد على إجابتي لطرح سؤال متابعة.",
    )


@bot.message_handler(content_types=["text", "photo", "document"])
def handle_student_message(message):
    if message.text and message.text.startswith("/"):
        return
    process_student_message(message)


# ---------------------------------------------------------------------------
# Webhook security and Telegram update idempotency
# ---------------------------------------------------------------------------

def register_update_once(update_id: int) -> bool:
    try:
        supabase.table("processed_telegram_updates").insert(
            {"update_id": update_id}
        ).execute()
        return True
    except Exception as exc:
        error_text = str(exc)
        if "23505" in error_text or "duplicate key" in error_text.lower():
            return False
        raise


@app.route(f"/{WEBHOOK_SECRET}", methods=["POST"])
def webhook():
    supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token")
    if supplied_secret != TELEGRAM_SECRET_TOKEN:
        abort(403)

    if not request.is_json:
        abort(400)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        abort(400)

    update_id = payload.get("update_id")
    if not isinstance(update_id, int):
        abort(400)

    try:
        is_new = register_update_once(update_id)
    except Exception as exc:
        print("Update idempotency check failed:", type(exc).__name__)
        # Return 503 so Telegram can retry instead of processing without
        # duplicate protection.
        return "Temporary database error", 503

    if not is_new:
        return "", 200

    try:
        update = tg_types.Update.de_json(json.dumps(payload, ensure_ascii=False))
        bot.process_new_updates([update])
        return "", 200
    except Exception as exc:
        print("Telegram update dispatch failed:", type(exc).__name__)
        # Release the idempotency record only when the update could not be
        # handed to the bot dispatcher, allowing Telegram's retry to work.
        try:
            supabase.table("processed_telegram_updates").delete().eq(
                "update_id", update_id
            ).execute()
        except Exception:
            pass
        return "Update processing error", 500


@app.route("/health", methods=["GET"])
def health():
    return "OK", 200


if __name__ == "__main__":
    if RENDER_URL:
        bot.remove_webhook(drop_pending_updates=False)
        bot.set_webhook(
            url=f"{RENDER_URL.rstrip('/')}/{WEBHOOK_SECRET}",
            secret_token=TELEGRAM_SECRET_TOKEN,
            allowed_updates=["message", "callback_query"],
        )

    serve(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "10000")),
        threads=int(os.environ.get("WAITRESS_THREADS", "12")),
    )
