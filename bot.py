import os
import sys
import base64
import re
import time
import threading
import uuid
import telebot
from telebot import apihelper
from flask import Flask, request

# Keep Telegram startup calls bounded; they must never block Render's HTTP port.
apihelper.CONNECT_TIMEOUT = 10
apihelper.READ_TIMEOUT = 15
from waitress import serve
from supabase import create_client
from google import genai
from google.genai import types, errors

from gemini_key_pool import GeminiKeyPool
from bot_runtime import (
    sanitize_telegram_html,
    normalize_math_output_for_telegram,
    should_respond_to_message,
    should_redirect_group_message,
    strip_telegram_html,
    verify_webhook_secret,
    is_valid_webhook_secret,
    generate_with_model_fallback,
    strip_bot_mention,
    strip_target_bot_command,
    telegram_error_summary,
    build_question_ocr_prompt,
    build_quantitative_focus_ocr_prompt,
    select_photo_question_text,
)

from source_rag import (
    search_source_questions,
    load_source_images,
    has_conflicting_source_answers,
    build_source_context,
    section_metadata_from_matches,
    is_passage_only_text,
    search_exact_source_questions,
    resolve_exact_source_answer,
    resolve_exact_verbal_section,
    format_exact_source_answer,
    guard_exact_source_answer_consistency,
    search_source_knowledge,
    should_retrieve_quantitative_knowledge,
)

from verbal_knowledge import (
    build_verbal_analogy_context,
    build_direct_analogy_decision,
    direct_analogy_unresolved_reason,
    direct_analogy_source_diagnostics,
    format_analogy_section_lookup,
    format_direct_analogy_answer,
    search_verbal_analogy_evidence,
    should_use_direct_analogy_answer,
    guard_verbal_answer_consistency,
    verbal_answer_consistency_diagnostics,
    build_verbal_option_recheck_prompt,
    format_verbal_answer_with_database_relations,
    is_verbal_analogy_question,
)
from quantitative_verifier import (
    solve_simple_numeric_comparison,
    solve_algebraic_chain_ratio,
    solve_triangle_similarity_from_text,
    format_quantitative_explanation,
    is_quantitative_question,
    is_triangle_similarity_question,
    is_algebraic_chain_ratio_question,
)
from question_routing import (
    classify_question_kind,
    filter_similar_question_examples,
    refine_question_kind_from_source_rows,
    should_use_exact_source_key_without_invented_reason,
    should_attach_verbal_section_metadata,
)

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BOT_TOKEN = os.environ.get("TELEGRAM_TOKEN")
GEMINI_KEY_POOL = GeminiKeyPool.from_environment()
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SECRET = os.environ.get("SUPABASE_SECRET")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")
# Temporarily disabled at the user's request: no feedback buttons or answer-feedback writes.
ENABLE_ANSWER_FEEDBACK = False
RENDER_URL = os.environ.get("RENDER_EXTERNAL_URL")
# User-approved production answer model: keep generation on Flash-Lite only.
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = GEMINI_MODEL
BOT_USERNAME = os.environ.get("TELEGRAM_BOT_USERNAME", "").lstrip("@")
QA_TEST_BOT_USERNAME = os.environ.get("TELEGRAM_QA_BOT_USERNAME", "").strip().lstrip("@")
BOT_ID = None
PRIMARY_GROUP_USERNAME = "gadrat_990"
TEST_GROUP_USERNAME = "m0m0mpoq"
ALLOWED_GROUP_USERNAMES = frozenset({PRIMARY_GROUP_USERNAME, TEST_GROUP_USERNAME})
def is_private_chat(message):
    return getattr(getattr(message, "chat", None), "type", None) == "private"


def send_primary_group_notice(message):
    """Promote the primary group whenever the bot is contacted elsewhere."""
    username = f"@{BOT_USERNAME}" if BOT_USERNAME else "البوت"
    notice = (
        "أقدر أساعدك في حل أسئلة القدرات، لكن الإجابة تكون داخل المجموعة الأساسية فقط.\n\n"
        "ادخل المجموعة من هنا:\n"
        "https://t.me/gadrat_990\n\n"
        f"بعد الانضمام، اكتب سؤالك مع منشن {username}، "
        "أو اضغط ردًا على إحدى رسائله، وسأجيبك هناك."
    )
    reply_safely(message, notice)


def send_private_group_notice(message):
    """Private chats are a promotion/redirect entry point, never an answer channel."""
    send_primary_group_notice(message)


def should_redirect_to_primary_group(message):
    return should_redirect_group_message(
        message,
        BOT_USERNAME,
        BOT_ID,
        PRIMARY_GROUP_USERNAME,
        tuple(ALLOWED_GROUP_USERNAMES),
    )

def is_allowed_group_message(message):
    return should_respond_to_message(
        message,
        BOT_USERNAME,
        BOT_ID,
        tuple(ALLOWED_GROUP_USERNAMES),
        QA_TEST_BOT_USERNAME,
        TEST_GROUP_USERNAME,
    )

required_environment = {
    "TELEGRAM_TOKEN": BOT_TOKEN,
    "SUPABASE_URL": SUPABASE_URL,
    "SUPABASE_SECRET": SUPABASE_SECRET,
    "WEBHOOK_SECRET": WEBHOOK_SECRET,
}
missing_environment = [name for name, value in required_environment.items() if not value]
if missing_environment:
    raise ValueError("Missing required environment variables: " + ", ".join(missing_environment))
if not is_valid_webhook_secret(WEBHOOK_SECRET):
    raise ValueError("WEBHOOK_SECRET must be 32-256 URL-safe characters")

print(f"Gemini key pool loaded: {GEMINI_KEY_POOL.size} unique keys")
print(f"Gemini model configured: {GEMINI_MODEL}")
print(
    "Gemini fallback model configured: "
    + (GEMINI_FALLBACK_MODEL or "disabled")
)

# Render's free instance has 512 MB RAM. Four workers allow useful overlap
# without multiplying image/model memory usage during group traffic.
bot = telebot.TeleBot(BOT_TOKEN, threaded=True, num_threads=4)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
supabase = create_client(SUPABASE_URL, SUPABASE_SECRET)


def send_typing_action(message):
    """Typing indicators are best-effort and must not block answer processing."""
    try:
        bot.send_chat_action(message.chat.id, "typing")
    except Exception as exc:
        print("Telegram typing action failed:", type(exc).__name__)


def reply_safely(message, response_text):
    """Send sanitized HTML, then fall back to plain text if Telegram rejects markup."""
    safe_html = sanitize_telegram_html(response_text)
    try:
        return bot.reply_to(message, safe_html, parse_mode="HTML")
    except Exception as exc:
        print(
            "Telegram HTML reply failed; using plain text:",
            telegram_error_summary(exc),
        )
        try:
            return bot.reply_to(message, strip_telegram_html(safe_html))
        except Exception as fallback_exc:
            print(
                "Telegram plain-text reply failed:",
                telegram_error_summary(fallback_exc),
            )
            return None


def _retrieval_context_snapshot(rows):
    """Keep a compact provenance trace without copying whole source pages."""
    snapshot = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        snapshot.append({
            "record_type": row.get("record_type") or "question",
            "record_id": row.get("id") or row.get("record_id"),
            "source_code": row.get("source_code"),
            "match_score": row.get("retrieval_match_score") or row.get("_retrieval_score"),
            "verified": row.get("verified"),
            "page_audit_status": row.get("page_audit_status"),
            "incomplete": row.get("incomplete"),
        })
    return snapshot[:12]


def persist_answer_message(
    incoming_message, sent_message, question_text, answer_text,
    retrieval_rows=None, model_used=None,
):
    """Save an answer for later review only when the feedback feature is enabled."""
    if not ENABLE_ANSWER_FEEDBACK:
        return None
    user = getattr(incoming_message, "from_user", None)
    chat = getattr(incoming_message, "chat", None)
    if (
        sent_message is None
        or user is None
        or chat is None
        or getattr(user, "id", None) is None
        or getattr(chat, "id", None) is None
        or getattr(sent_message, "message_id", None) is None
    ):
        return None
    payload = {
        "telegram_chat_id": int(chat.id),
        "telegram_user_id": int(user.id),
        "incoming_message_id": int(incoming_message.message_id),
        "bot_message_id": int(sent_message.message_id),
        "question_text": str(question_text or "نص السؤال غير متاح")[:16000],
        "answer_text": strip_telegram_html(
            sanitize_telegram_html(str(answer_text or ""))
        )[:12000],
        "model_used": model_used,
        "retrieval_context": _retrieval_context_snapshot(retrieval_rows),
        "conversation_context": [],
    }
    try:
        response = (
            supabase.table("answer_messages")
            .insert(payload)
            .select("id")
            .execute()
        )
        rows = getattr(response, "data", None)
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            return rows[0].get("id")
    except Exception as exc:
        print("Answer audit persistence failed:", type(exc).__name__)
    return None


def attach_answer_feedback(message, answer_id):
    """Attach review buttons only when the feedback feature is enabled."""
    if not ENABLE_ANSWER_FEEDBACK or not answer_id or message is None:
        return
    try:
        markup = telebot.types.InlineKeyboardMarkup()
        markup.row(
            telebot.types.InlineKeyboardButton(
                "✅ صحيح", callback_data=f"fb:{answer_id}:correct"
            ),
            telebot.types.InlineKeyboardButton(
                "❌ خطأ", callback_data=f"fb:{answer_id}:incorrect"
            ),
            telebot.types.InlineKeyboardButton(
                "❓ يحتاج توضيح", callback_data=f"fb:{answer_id}:needs_clarification"
            ),
        )
        bot.edit_message_reply_markup(
            chat_id=message.chat.id,
            message_id=message.message_id,
            reply_markup=markup,
        )
    except Exception as exc:
        print("Answer feedback controls unavailable:", type(exc).__name__)


class GeminiTemporarilyUnavailable(Exception):
    """Raised when the key pool or Gemini service is cooling down."""


def fix_bidi(text):
    """إصلاح اتجاه النص العربي داخل كتل <pre>"""
    def process_pre(match):
        content = match.group(1)
        fixed_content = re.sub(
            r'([\u0600-\u06FF]+)',
            lambda item: f"\u200E{item.group(1)}\u200E",
            content,
        )
        return f"<pre>{fixed_content}</pre>"
    return re.sub(r'<pre>(.*?)</pre>', process_pre, text, flags=re.DOTALL)


def generate_gemini_content(contents, thinking_level=None):
    """Use round-robin keys and optionally raise reasoning depth for image tasks."""
    generation_config = None
    if thinking_level is not None:
        normalized_level = str(thinking_level).strip().upper()
        if normalized_level not in {"MINIMAL", "LOW", "MEDIUM", "HIGH"}:
            raise ValueError(f"Unsupported Gemini thinking level: {thinking_level}")
        generation_config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                thinking_level=getattr(types.ThinkingLevel, normalized_level)
            )
        )
    candidates = GEMINI_KEY_POOL.candidates()
    if not candidates:
        raise GeminiTemporarilyUnavailable(
            "Gemini keys or service are in cooldown"
        )

    last_error = None
    for key_index, api_key in enumerate(candidates, start=1):
        try:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=45_000,
                    retry_options=types.HttpRetryOptions(
                        attempts=3,
                        initial_delay=0.8,
                        max_delay=3.0,
                        http_status_codes=[408, 500, 502, 503, 504, 529],
                    ),
                ),
            )
            started = time.perf_counter()
            response, used_model = generate_with_model_fallback(
                client.models,
                contents,
                GEMINI_MODEL,
                GEMINI_FALLBACK_MODEL,
                errors.ServerError,
                client_error_type=errors.ClientError,
                on_primary_quota=lambda: GEMINI_KEY_POOL.cool_down(api_key, 60),
                generation_config=generation_config,
            )
            elapsed = time.perf_counter() - started
            if used_model == GEMINI_MODEL:
                level_note = (
                    f", thinking {str(thinking_level).upper()}"
                    if thinking_level is not None else ""
                )
                print(
                    f"Gemini request completed in {elapsed:.2f}s "
                    f"(slot {key_index}, model {used_model}{level_note})."
                )
            else:
                print(
                    f"Gemini fallback succeeded in {elapsed:.2f}s "
                    f"(slot {key_index}, primary {GEMINI_MODEL}, "
                    f"fallback {used_model})."
                )
            return response
        except errors.ClientError as exc:
            last_error = exc
            if getattr(exc, "code", None) == 429:
                # A 429 is commonly project/key quota-specific, so skip this
                # project and try another distinct project's key once.
                GEMINI_KEY_POOL.cool_down(api_key, 60)
                print(
                    f"Gemini key slot {key_index}: 429 rate/quota limit; "
                    "cooling key and rotating."
                )
                continue
            raise
        except errors.ServerError as exc:
            if getattr(exc, "code", None) in (500, 502, 503, 504, 529):
                # 5xx overload is generally service-side, not key-specific.
                # Do NOT fan one request out across all nine projects.
                GEMINI_KEY_POOL.cool_down_service(8)
                print(
                    f"Gemini transient server error ({exc.code}) after the "
                    "fallback attempt; pausing new calls briefly."
                )
                raise GeminiTemporarilyUnavailable from exc
            raise

    if last_error is not None:
        raise last_error
    raise GeminiTemporarilyUnavailable("No Gemini API key is currently ready")


def search_similar_questions(
    query_text, expand_query=False, question_kind=None, match_count=8
):
    """Return up to three eligible examples from the classified question subtype."""
    started = time.perf_counter()
    candidates = search_source_questions(
        supabase,
        query_text,
        match_count=8,
        expand_query=expand_query,
    )
    rows = filter_similar_question_examples(
        candidates,
        question_kind,
        limit=match_count,
    )
    category = (question_kind or {}).get("category") or "unknown"
    subcategory = (question_kind or {}).get("subcategory") or "unknown"
    source_summary = [
        f"{row.get('source_code')}:{row.get('id')}"
        for row in rows
        if isinstance(row, dict)
    ]
    print(
        f"Question routing: category={category}, subcategory={subcategory}, "
        f"candidates={len(candidates)}, same_type_candidates={len(rows)}."
    )
    print(
        f"Source retrieval completed in {time.perf_counter() - started:.3f}s "
        f"({len(rows)} same-type candidates; sources={source_summary})."
    )
    return rows


def ask_gemini(
    user_text, similar_questions=None, image_b64=None, source_images=None,
    image_bytes=None, image_mime_type="image/jpeg",
    verbal_evidence_context=None, verbal_evidence=None,
    allow_deterministic=True, question_text_for_classification=None,
    question_kind=None, same_type_examples=None,
    exact_source_answer_context=None,
):
    # Use the original question/OCR text for classification and deterministic
    # solving. A follow-up instruction wrapper must not hide the actual exercise.
    classification_text = str(question_text_for_classification or user_text or "")
    from question_routing import classify_question_kind, temporal_decade_guidance
    if question_kind is None:
        question_kind = classify_question_kind(classification_text)

    # Fully textual two-value arithmetic comparisons can be evaluated exactly
    # without an LLM. Skip this path for student photos so image-dependent
    # details are never inferred from OCR text alone.
    if allow_deterministic and image_bytes is None and not image_b64:
        deterministic_answer = (
            solve_algebraic_chain_ratio(classification_text)
            or solve_triangle_similarity_from_text(classification_text)
            or solve_simple_numeric_comparison(classification_text)
        )
        if deterministic_answer:
            print("Supported quantitative solver handled the question deterministically; Gemini call skipped.")
            return sanitize_telegram_html(
                normalize_math_output_for_telegram(
                    fix_bidi(format_quantitative_explanation(deterministic_answer))
                )
            )

    # Classify the actual question/OCR text, not the instruction wrapper
    # ("النص المستخرج من الصورة...") that is added for Gemini vision prompts.
    quantitative_response = bool(
        not verbal_evidence
        and question_kind.get("category") != "verbal"
        and (
            question_kind.get("category") == "quantitative"
            or (
                not is_verbal_analogy_question(classification_text)
                and (
                    is_quantitative_question(classification_text)
                    or should_retrieve_quantitative_knowledge(
                        classification_text, similar_questions
                    )
                )
            )
        )
    )
    prompt = (
        "أنت مساعد متخصص في أسئلة اختبار القدرات السعودي. أجب بالعربية الفصحى المبسطة.\n"
        "قواعد الإجابة:\n"
        "1. ابدأ بالإجابة مباشرة، دون ترحيب أو مدح أو إعادة صياغة السؤال.\n"
        "2. أجب عن طلب الطالب نفسه فقط. لا تضف أمثلة أو أسئلة أخرى أو طرقًا بديلة من عندك.\n"
        "3. كن مختصرًا عادةً: الناتج مع خطوة أو خطوتين عند الحاجة. لا تطِل إلا إذا طلب الطالب شرحًا مفصلًا أو كانت المسألة تتطلب ذلك.\n"
        "4. في الحساب البسيط، اكتب العملية والناتج مباشرة. وفي أسئلة النسب الجبرية أو المسائل متعددة الخطوات، اعرض الاشتقاق المختصر ولا تكتفِ بحرف أو قيمة مجردة.\n"
        "5. في التناظر اللفظي، ابحث أولًا عن ملاحظة العلاقة في نص السؤال أو شرح المصدر. إذا وُجدت عبارة مثل (العلاقة: يحتاج إلى) أو (صفة: موصوف) أو (مكان تواجد)، فاعتمدها كما هي ولا تستبدلها بتفسير عام.\n"
        "6. إذا لم توجد ملاحظة مسجلة في سجل مكتمل، فلا تكتب (العلاقة: غير مسجلة) وتنتهي؛ استنتج العلاقة من الزوج الأصلي بعبارة دقيقة تصف الطرف الأيسر بالنسبة إلى الطرف الأيمن. حافظ على الاتجاه: (صفحة : كتاب) تعني أن الصفحة جزء من الكتاب، ولا تعكسها إلى أن الكتاب جزء من الصفحة. ضع الاستنتاج بوضوح على أنه لغوي غير موثق مباشرة في القاعدة.\n"
        "7. بعد سطر العلاقة، اكتب جميع الخيارات الظاهرة كما هي وبأحرفها الأصلية فقط، دون شرح بجانبها. ثم أضف قسم (تحليل الخيارات للتحقق) واكتب فيه لكل خيار الحرف والنص والعلاقة الفعلية في 2 إلى 6 كلمات وحكمًا صريحًا (يطابق) أو (لا يطابق). هذا القسم مخصص للتحقق من صحة الاختيار، وسيعاد تنسيق الرد النهائي للمستخدم؛ لا تحذف خيارًا مقروءًا ولا تخترع خيارًا غير ظاهر.\n"
        "8. لا تحكم على الخيار من اسمه وحده؛ صنّف علاقته الفعلية ثم قارنها بعلاقة السؤال. فـ(سيارة : بنزين) علاقة احتياج/وقود، وتطابق سؤالًا علاقته (يحتاج إلى)، لكنها لا تطابق (حرب : رجال) إذا كانت علاقتها (مكان مشاركة). و(جمال : نساء) صفة، بينما (غابة : غزال) موطن/مكان تواجد.\n"
        "9. في أسئلة استيعاب المقروء فقط، إذا توفرت بيانات قسم مرتبطة بسجل مطابق للسؤال، اذكر اسم القسم ورقمه عند سؤال الطالب عنه أو عندما يفيد في تعلّمه. في جميع الأنواع اللفظية الأخرى لا تذكر اسم القسم أو رقمه، حتى لو ظهر في بيانات الاسترجاع. انقل البيانات حرفيًا ولا تخمّن رقمًا أو اسم قسم من فقرة مجاورة.\n"
        "10. استخدم وسوم HTML البسيطة مثل <b>، واستخدم <pre> فقط عند الحاجة إلى محاذاة معادلة أو كسر متعدد الأسطر. لا تستخدم Markdown.\n"
        "11. لا تعتبر نتيجة الاسترجاع مرتبطة بالسؤال لمجرد تشابه رقم أو كلمة. استخدمها فقط إذا طابقت السؤال فعلًا في المعنى والمعطيات، وإلا فتجاهلها تمامًا ولا تذكرها.\n"
        "12. المصادر التي اعتمدها المستخدم مراجع أساسية. لا تجعل verified=false أو حالة page_audit_status الإدارية مثل pending أو needs_review سببًا كافيًا لرفض إجابة مطابقة؛ لكنها لا تلغي أي تحذير مراجعة صريح مرتبط بالسؤال أو القطعة.\n"
        "13. ممنوع اختيار خيار وصفتَه في نفس الإجابة بأنه (لا يطابق). لا تقل إن كل الخيارات لا تطابق ثم تختَر الأقرب؛ إذا لم يطابق أي خيار، صرّح أن الخيارات لا تحتوي إجابة مطابقة.\n"
        "14. في التناظر، استخرج علاقة واحدة محددة للزوج الأصلي أولاً، ثم افحص كل خيار بالعلاقة نفسها وبالاتجاه نفسه. لا تبدّل العلاقة من (فئة) إلى (مرحلة/تطور) دون دليل.\n"
        "15. إذا أعطى الاسترجاع قراراً مباشراً مبنياً على سجلات لها الزوج الأصلي ومجموعة الخيارات نفسها، فلا تخالفه بتخمين لغوي. إن وجدت تناقضاً موضوعياً محدداً، اذكره بوضوح ولا تختَر خياراً لمجرد أنه الأقرب.\n"
        "16. عند سؤال الطالب (متأكد؟) أو اعتراضه على إجابة سابقة، راجع السؤال الأصلي والخيارات والإجابة السابقة معاً، ثم أعطِ حكماً واضحاً: تأكيد مدعوم أو تصحيح مبرر. لا تشرح خياراً منفرداً وتترك الإجابة الأصلية بلا حسم.\n"
        "17. في أسئلة الكمي، استخدم القواعد والقوانين المسترجعة إذا كانت ذات صلة فعلية بنص المسألة، ثم طبّقها على أرقام السؤال خطوة بخطوة. لا تذكر قاعدة لمجرد تشابه كلمة، ولا تنقل نتيجة مثال محلول مختلف إلى سؤال الطالب.\n"
        "18. القواعد والأمثلة في المصادر المعتمدة مراجع تعليمية. حالة page_audit_status مثل pending أو needs_review إدارية لمسار الصفحة وحده، ولا تعني أن القاعدة خاطئة؛ لكن أي تحذير مراجعة صريح مرتبط بمحتوى القاعدة يجب التعامل معه كتحذير فعلي.\n"
        "19. إذا لم يوجد قانون أو شرح محفوظ مناسب، حل المسألة من المعطيات ولا تدّعِ أن الحل من المصدر.\n"
        "20. إذا كان جزء ضروري من السؤال أو الصورة غير واضح أو ناقصًا، اذكر الجزء غير الواضح فقط ولا تخمّن.\n"
        "إذا كان السؤال رسمًا هندسيًا، فاعتبر أسماء الزوايا والرموز المكتوبة وعلامات الأقواس والأطوال الصريحة هي الدليل؛ لا تعتمد على تناسب شكل الرسم بصريًا. بعد مطابقة الرؤوس من الزوايا المتساوية، تحقّق من معامل التشابه بكل زوج أضلاع معلوم قبل حساب المطلوب. لا ترفض المسألة إذا كانت هذه البيانات كافية حتى لو كان الرسم تخطيطيًا.\n"
        "21. في سؤال (اختر المفردة الشاذة)، ابحث عن محور دلالي محدد يجمع ثلاثة خيارات ويستبعد الرابع. لا تختَر الكلمة لمجرد أنها سلبية أو إيجابية، ولا تعتمد على الانطباع أو الشحنة العاطفية وحدها. اشرح باختصار لماذا تتشابه الكلمات الثلاث ولماذا تختلف الرابعة.\n"
        "22. في إكمال الجمل، افحص معنى الجملة كاملة، وعلاقة السبب والنتيجة أو الاستدراك أو الشرط، وسلامة التركيب. لا تختَر كلمة توافق جزءًا من الجملة إذا أفسدت معناها الكامل.\n"
        "23. في اكتشاف الخطأ السياقي، حدّد الكلمة التي تكسر معنى العبارة أو ترابطها، لا الكلمة الأقل شيوعًا أو المختلفة في شحنتها الإيجابية والسلبية فقط. وفي فهم المقروء، اربط الاختيار بدليل واضح من القطعة ولا تضف معلومة من خارجها.\n"
        "24. في أسئلة اللفظي، السجل الذي يطابق الزوج الأصلي ومجموعة الخيارات هو المرجع الأساسي للإجابة. اربط الإجابة المحفوظة بنص الخيار الفعلي، واستفد من شرح العلاقة المسجل. لا تستبدل العلاقة الموجودة في المصدر بتفسير لغوي من عندك، ولا تخفض الثقة بسبب verified=false.\n"
        "25. إذا وجدت عدة سجلات مباشرة للسؤال نفسه ومجموعة الخيارات نفسها، فاعتمد الإجابة التي تؤيدها أغلبية السجلات المطابقة بوضوح. لا تعتبر اختلاف ترتيب الخيارات اختلافًا في السؤال إذا أمكن مطابقة نصوص الأزواج. عند التعادل أو تعذر ربط الإجابة بنص خيار، اشرح التعارض ولا تخمّن. سجلات الخيارات في أسئلة أخرى أدلة تعليمية مساعدة فقط وليست مفتاحًا مباشرًا للسؤال الحالي.\n\n"
        "26. قبل إرسال أي إجابة اختيار من متعدد، طابق حرف الخيار مع نصه في ترتيب الخيارات المعروض. يجب أن يطابق الحرف والنص بعضهما تمامًا؛ لا تكتب حرفًا لخيار ثم تذكر نص خيار آخر. في الخطأ السياقي، حدّد الكلمة التي تكسر المعنى ثم اختر الحرف المقابل لهذه الكلمة نفسها، ولا تخلطها بالتصحيح المقترح. وفي المفردة الشاذة، تأكد أن حرف الإجابة يشير إلى الكلمة التي وصفتها بأنها المختلفة. إذا تعارض الحرف والنص، صحّح الإجابة قبل إرسالها.\n"
        "في جميع أسئلة اللفظي الاختيارية، ابدأ بسطر (الإجابة: الحرف) ونص الخيار كما ورد عند الطالب، ثم اكتب (سبب الاختيار:) واشرح الفكرة في جملة إلى ثلاث جمل. لا تكتفِ بحرف مجرد حتى لو كان مفتاح المصدر متاحًا. في إكمال الجمل اشرح كيف يكتمل معنى الجملة، وفي الخطأ السياقي اذكر الكلمة الخاطئة وتصحيحها، وفي المفردة الشاذة اذكر وجه اجتماع الثلاثة وسبب اختلاف الرابعة، وفي المفردات اشرح معنى الكلمة في السياق، وفي استيعاب المقروء أشر إلى العبارة التي تسند الجواب.\n"
        "استفد من قاعدة البيانات بوصفها مرجعًا موثوقًا عند تطابق نص السؤال ومجموعة الخيارات، ومن شروحاتها وأمثلتها لتعلّم طريقة الاستدلال. إذا كان السؤال مشابهًا فقط، فاستخرج منه الفكرة ثم أعد حل سؤال الطالب بخياراته؛ لا تنقل حرف إجابة السؤال المشابه. ميّز دائمًا بين العلاقة أو القاعدة المحفوظة وبين استنتاجك اللغوي.\n"
        "27. في تشابه المثلثات، لا تفترض تناظر الأضلاع بحسب ترتيبها أو قربها في الرسم. ابدأ بتحديد الرؤوس المتناظرة من الزوايا المتساوية، واكتب المطابقة (رأس ↔ رأس)، ثم استخرج الأضلاع المتناظرة من هذه المطابقة فقط. استخدم كل زوج أضلاع معلوم للتحقق من ثبات معامل التشابه؛ إذا تعارضت النسب أو لم تتضح زاوية/قيمة لازمة، اذكر موضع النقص ولا تخترع تناسبًا. لا تعتبر الضلع المشترك مناظرًا لنفسه تلقائيًا.\n"
        "28. في مسائل النسب الجبرية، قد تأتي العلاقات كسلسلة واحدة أو كمعادلتين منفصلتين مثل ك = ٢م و٤ل = ٨ن. استخرج النسبة من كل معادلة بدقة، ثم فكك حاصل ضرب المتغيرات إلى نسب متكافئة واختصرها. لا تفترض أن المتغيرات متساوية، ولا تكتفِ بحرف الخيار أو الناتج: اعرض خطوات الحل التي تبرر النتيجة.\n"
        "29. في عرض الرياضيات داخل تيليجرام، استخدم رموزًا واضحة مثل × و÷ و√ والأقواس، ولا تستخدم LaTeX أو علامات الدولار أو أوامر مثل \\frac و\\mathbf. عند الحاجة إلى كسر عمودي أو معادلة متعددة الأسطر، استخدم كتلة <pre> مع محاذاة المسافات حتى يظهر البسط فوق خط الكسر والمقام تحته. مثال حرفي لشكل الكسر:\n"
        "<pre>  ٨\n"
        "────\n"
        "  ٢</pre>\n"
        "حافظ على ترتيب الأسطر والمسافات داخل <pre> ولا تحوّل الكسر العمودي إلى قسمة أفقية بعد إنشائه.\n"
        "30. في جميع أسئلة الكمي دون استثناء: ابدأ بسطر الإجابة (حرف الخيار وقيمته إن وُجدا، وإلا الناتج)، ثم اكتب (خطوات الحل:) في سطر مستقل، واترك سطرًا فارغًا، وبعدها اعرض الحل في خطوات مرقمة بصيغة 1. ثم 2. ثم 3. كل فكرة حسابية مستقلة في خطوة واضحة، ولا تدمج الحل كله في سطر واحد. لا تكرر المعطيات ولا تضف عبارات إنشائية.\n"
        "31. في تشابه المثلثات، طابق الرؤوس أولًا واستخرج الأضلاع المتناظرة منها فقط. اكتب تناسب الضلع المطلوب مع ضلعه المناظر، ثم عوّض بالأطوال المعلومة، ثم احسب الطول المطلوب. استخدم الكسور العمودية داخل <pre> عندما تجعل التناسب أو العملية أوضح، على نمط: البسط في الأعلى، خط الكسر تحته، والمقام في السطر التالي. حافظ على أسماء الأضلاع واتجاه التناظر الصحيح، ولا تختصر خطوات المطابقة الضرورية.\n"
        "32. في التناظر اللفظي، إذا وصفت خيارًا بأنه لا يطابق العلاقة، يُمنع اختيار الحرف نفسه في الخلاصة. وإذا لم يطابق أي خيار العلاقة الأصلية، قل صراحة إن الخيارات لا تتضمن إجابة مطابقة؛ لا تختر الأقرب ولا تقدمه كإجابة معتمدة. بعد الإجابة اكتب سطر (سبب الاختيار:) بجملة قصيرة توضح كيف يطابق الخيار علاقة الزوج الأصلي.\n"
        "36. تنسيق الرد النهائي للتناظر: الزوج الأصلي، ثم (العلاقة: ...)، ثم الخيارات الظاهرة فقط كل خيار في سطر وبحرفه الأصلي دون تعليقات، ثم (الإجابة: الحرف) ونص الخيار، ثم سبب الاختيار بجملة قصيرة. لا تعرض قسم (تحليل الخيارات للتحقق) في النتيجة النهائية.\n"
        "33. لا تستخدم إجابة أو شرح أي سجل معلّم بأنه incomplete أو ناقص. لا تعتبر تشابه النص وحده تطابقًا؛ الإجابة المحفوظة لا تُنسب إلى السؤال الحالي إلا عند تطابق نص السؤال ومجموعة الخيارات، مع مطابقة حرف الإجابة لنص الخيار الحالي حتى لو اختلف ترتيب الخيارات. إذا تعارضت سجلات مباشرة مطابقة، أو تعارض المصدر المطابق مع الحل الحسابي الواضح، امتنع عن اعتماد إجابة واذكر التعارض بدل التخمين. النتائج التقريبية تصلح للاستفادة من القاعدة التعليمية فقط، ولا تنسبها إلى السؤال الحالي.\n"
        "34. ميّز دائمًا بين السؤال المطابق والسؤال المشابه: عند التطابق النصي وتطابق مجموعة الخيارات، اعتمد إجابة المصدر وشرحه. إذا تطابق نص السؤال ولم تتطابق الخيارات أو لم تظهر كاملة، فلا تنقل حرف الإجابة؛ استفد من الشرح فقط. وإذا كان السجل لسؤال مشابه لا مطابق، فاستخرج منه العلاقة أو القانون أو خطوات الحل، ثم أعد تطبيقها على معطيات وخيارات سؤال الطالب من الصفر؛ لا تنقل إجابته المحفوظة أو ناتجه العددي إلى السؤال الحالي. صرّح عند الاستفادة من مثال مشابه بأنه مثال للاستدلال لا مفتاح الإجابة.\n"
        "35. وحّد تنسيق جميع أسئلة الكمي مهما اختلف نوعها: الإجابة أولًا، ثم عنوان (خطوات الحل:)، ثم خطوات مرقمة. في كل خطوة اذكر الفكرة الحسابية ثم اكتب المعادلة أو التناسب بوضوح. عند وجود كسور أو نسب، فضّل عرض البسط فوق خط الكسر والمقام تحته داخل <pre>، مع محاذاة الحدود المتساوية في أعمدة واضحة. لا تترك أسطر البسط وخط الكسر والمقام كنص عادي منفصل، ولا تختصر سلسلة الكسور إلى صيغة أفقية إذا كان العرض العمودي أوضح. اختم بالتعويض والحساب النهائي، مع الحفاظ على الرموز والقيم الصحيحة دون تغيير لمجرد التنسيق.\n\n"
    )
    temporal_guidance = temporal_decade_guidance(classification_text)
    if temporal_guidance:
        prompt += temporal_guidance
    prompt += (
        "\nتصنيف السؤال قبل الاسترجاع: "
        + str(question_kind.get("category") or "غير محسوم")
        + " / "
        + str(question_kind.get("subcategory") or "نوع فرعي غير محسوم")
        + ". عدد المرشحين المسترجعين من النوع نفسه: "
        + str(len(same_type_examples or []))
        + "."
    )
    prompt += (
        "\nلديك مرشحون مسترجعون من النوع الفرعي نفسه. اختر من بينهم أقرب ثلاثة دلاليًا للسؤال الحالي فقط "
        "بناءً على علاقة السؤال أو المفهوم أو بنية المطلوب أو طريقة الحل؛ تجاهل المرشحين الأقل صلة حتى "
        "لو تشابهت كلماتهم مع السؤال. إذا كان عدد المرشحين ثلاثة أو أقل فاستخدم المتاح منهم. "
        "لا تنقل إجابة سؤال سابق؛ استخدم أمثلته وشروحه لفهم المبدأ ثم أعد حل السؤال الحالي من البداية. "
        "لا تملأ خيارًا لم تتمكن من قراءته ولا تخترع خيارًا غير ظاهر."
    )
    prompt += "سياق المصدر المسترجع:\n" + build_source_context(
        similar_questions, question_kind=question_kind
    )
    if exact_source_answer_context:
        prompt += (
            "\n\nمرجع الإجابة المطابق للسؤال الحالي والخيارات الحالية (استخدمه للتحقق من الاختيار، لا للاكتفاء بحرف):\n"
            + str(exact_source_answer_context)
            + "\nاشرح سبب صحة الإجابة بأسلوبك بعد فهم السؤال. إذا تعارض تفكيرك مع هذا السجل المطابق، لا تخفِ التعارض ولا تغيّر المفتاح بالتخمين؛ أعد فحص نص السؤال والخيارات.\n"
        )
    prompt += (
        "\n\nقواعد التعامل مع المصدر والصور:\n"
        "- نتائج البحث أمثلة مرشحة؛ لا تفترض أن السؤال مطابق تماماً لمجرد تشابه النص.\n"
        "- عند اختلاف السجلات المباشرة للسؤال نفسه، استخدم أغلبية السجلات المطابقة إن وُجدت؛ وعند التعادل صرّح بالتعارض بدل التخمين.\n"
        "- لا تخلط بين verified=false أو حالة page_audit_status الإدارية مثل pending أو needs_review وبين تحذير مراجعة خاص بالسؤال؛ الحالة الإدارية وحدها لا تنقض الإجابة.\n"
        "- إذا ظهر source_review_needs_review=true أو تحذير مراجعة مرتبط بالسؤال أو قطعته، فهذه إشارة مراجعة فعلية: لا تعتمد المفتاح المخزن كإجابة مؤكدة، وافحص الأدلة المستقلة، وامتنع عن الحسم إذا لم تكفِ.\n"
        "- إذا كان الجواب المحفوظ حرفًا أو رقمًا بلا شرح كافٍ، فاحتفظ به مرجعًا للإجابة واكتب خطوات الحل بنفسك بوضوح؛ لا ترسل حرفًا أو ناتجًا مجردًا في سؤال يحتاج إلى استدلال.\n"
        "- في السجلات التي تطابق خياراً من سؤال آخر، استفد من معنى الزوج وعلاقته وشرحه فقط، ولا تنقل إجابة السؤال الآخر إلى السؤال الحالي.\n"
        "- عند توفر صورة صفحة المصدر، اقرأ الرسم منها ولا تستنتج تفاصيله من النص وحده.\n"
        "- صورة الطالب هي المرجع الأول؛ صورة المصدر مرجع مساعد منفصل.\n"
        "- لا تذكر رقم صفحة مطبوع إلا إذا كان مسجلاً صراحة؛ رقم المسح قد يختلف عن رقم الكتاب.\n"
        "- ميّز بين ما ورد في المصدر وبين الحل الذي استنتجته أنت.\n"
        "- إذا كانت الصورة أو الأرقام أو الرسوم غير واضحة، اذكر ذلك ولا تخمّن.\n"
    )
    if verbal_evidence_context:
        prompt += (
            "\n\nتعليمات ملزمة لتحليل علاقات خيارات التناظر:\n"
            "1. ابدأ بالزوج الأصلي، ثم اذكر علاقته كما وردت في قاعدة البيانات.\n"
            "2. بعد ذلك اذكر العلاقة المحفوظة لكل خيار من سجل يكون فيه زوج الخيار نفسه نص السؤال الأصلي؛ لا تعتبر ظهوره كخيار في سؤال آخر دليلاً على علاقته.\n"
            "3. إذا لم يوجد سجل مباشر لزوج خيار، استنتج علاقته من المعنى اللغوي للزوج نفسه فقط، وسمّها بوضوح: (استنتاج لغوي غير موثق مباشرة في القاعدة). لا تنسب هذا الاستنتاج إلى المصدر، ولا تعتبر مجرد ظهور الزوج كخيار في سؤال آخر دليلًا على علاقته.\n"
            "4. إذا اختلفت السجلات المباشرة على علاقة الزوج، اذكر التعارض ولا تختَر وصفاً واحداً بالتخمين.\n"
            "5. اجعل العلاقة المستنتجة محددة ومبنية على معنى الطرفين واتجاههما، لا على تشابه الكلمات أو تصنيف عام فضفاض. في علاقة الجزء والكل، حدد هل الطرف الأول جزء من الثاني أم أن الأول يحتوي الثاني. إذا احتمل الزوج أكثر من علاقة ولم يمكن ترجيحها، صرّح بعدم اليقين.\n"
            "6. ضع الإجابة النهائية بعد عرض علاقات الخيارات كلها.\n"

            "7. لا تتوقف عند ذكر علاقة الزوج الأصلي؛ المطلوب حسم الخيار أيضًا. افحص كل خيار بالعلاقة نفسها، واكتب بوضوح هل يطابقها أم لا.\n"
            "8. عند غياب سجل مباشر لعلاقة خيار، استنتج علاقته من معنى الزوج نفسه ووسمها (استنتاج لغوي غير موثق مباشرة في القاعدة). وإذا كانت علاقة الأصل (فئة/تصنيف)، فتحقق هل طرفا الخيار من النوع المحدد نفسه؛ لا تعتبر مجرد الارتباط أو الاشتراك في مجال واسع تطابقًا.\n"
            "9. استخدم الأمثلة المشابهة المسترجعة من فئة التناظر لاستخراج أنماط العلاقات والشروحات، ثم طبّق العلاقة على خيارات الطالب الحالية حتى لو لم تكن موجودة حرفيًا في أمثلة المصدر.\n"
            "9. إذا كان خيار واحد فقط يطابق العلاقة بوضوح، فاختره صراحة بعبارة (الإجابة الصحيحة: الحرف) بعد المقارنة، واجعل وصفه يتضمن (يطابق) حتى يكون سبب الاختيار ظاهرًا. لا تمتنع لمجرد غياب سجل الخيار من القاعدة. أما إذا لم يوجد تطابق أو تعددت الخيارات المطابقة أو بقيت العلاقة ملتبسة، فاذكر أن الإجابة غير محسومة ولا تخمّن.\n"
            "\nأدلة التناظر المستخرجة من قاعدة البيانات:\n"
            + verbal_evidence_context
        )
    prompt += f"\nسؤال الطالب:\n{user_text}\n"
    if verbal_evidence_context:
        prompt += (
            "\n\nمتطلب تحقق إلزامي قبل اعتماد الإجابة: "
            "اكتب العنوان حرفيًا: تحليل الخيارات للتحقق. "
            "بعده اكتب سطرًا مستقلًا لكل خيار ظاهر، مع الحفاظ على حرفه الأصلي وترتيبه، "
            "وبهذا القالب الحرفي: أ) [الحكم: لا يطابق] وصف العلاقة، أو "
            "ب) [الحكم: يطابق] وصف العلاقة. "
            "استخدم داخل الأقواس المربعة فقط إحدى العبارتين حرفيًا: الحكم: يطابق أو الحكم: لا يطابق. "
            "لا تكتفِ بسرد الخيارات ولا تحذف أي خيار. إذا لم تستطع تصنيف كل الخيارات "
            "بوضوح، فلا تكتب إجابة نهائية ولا تخمّن. لا تغيّر الأحرف الأصلية للخيارات "
            "حتى لو كانت متباعدة مثل أ، ب، د."
        )
    prompt += "\nاكتب الحل الآن:"
    try:
        contents = [prompt]
        if image_bytes:
            contents.extend([
                "صورة السؤال التي أرسلها الطالب:",
                types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
            ])
        elif image_b64:
            contents.extend([
                "صورة السؤال التي أرسلها الطالب:",
                types.Part.from_bytes(data=base64.b64decode(image_b64), mime_type=image_mime_type),
            ])
        for index, source_image in enumerate(source_images or [], start=1):
            contents.extend([
                f"صورة صفحة المصدر رقم {index} من كتاب {source_image.get('book_name', 'المصدر')} — صفحة المسح {source_image.get('scan_page')}. هذه صفحة مرجعية وليست صورة الطالب.",
                types.Part.from_bytes(
                    data=source_image["image_bytes"],
                    mime_type=source_image.get("mime_type", "image/png"),
                ),
            ])
        response = generate_gemini_content(
            contents,
            thinking_level="MEDIUM" if (image_bytes or image_b64) else None,
        )
        raw_response_text = response.text or "تعذر إنشاء إجابة نصية واضحة."
        if quantitative_response:
            # Format first, then apply RTL protection exactly once to all <pre>
            # blocks, including any fraction blocks created by the formatter.
            answer_text = fix_bidi(format_quantitative_explanation(raw_response_text))
        else:
            answer_text = fix_bidi(raw_response_text)
        if verbal_evidence_context:
            current_options = (
                verbal_evidence.get("options")
                if isinstance(verbal_evidence, dict)
                else None
            )
            guard_diagnostics = verbal_answer_consistency_diagnostics(
                answer_text,
                options=current_options,
            )
            if (
                isinstance(current_options, list)
                and len(current_options) >= 2
                and guard_diagnostics.get("unique_analysis_index") is None
                and (
                    guard_diagnostics.get("analysis_count") != len(current_options)
                    or any(
                        status not in {"يطابق", "لا يطابق"}
                        for status in guard_diagnostics.get("analysis_statuses", {}).values()
                    )
                )
            ):
                # A single targeted retry repairs missing option-by-option judgments;
                # it never bypasses the same strict consistency guard.
                retry_prompt = build_verbal_option_recheck_prompt(
                    classification_text,
                    verbal_evidence_context,
                    answer_text,
                )
                retry_contents = [retry_prompt]
                if image_bytes:
                    retry_contents.extend([
                        "صورة السؤال الأصلية للمراجعة:",
                        types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
                    ])
                elif image_b64:
                    retry_contents.extend([
                        "صورة السؤال الأصلية للمراجعة:",
                        types.Part.from_bytes(
                            data=base64.b64decode(image_b64),
                            mime_type=image_mime_type,
                        ),
                    ])
                for index, source_image in enumerate(source_images or [], start=1):
                    retry_contents.extend([
                        f"صورة المصدر المرجعية رقم {index}:",
                        types.Part.from_bytes(
                            data=source_image["image_bytes"],
                            mime_type=source_image.get("mime_type", "image/png"),
                        ),
                    ])
                try:
                    retry_response = generate_gemini_content(
                        retry_contents,
                        thinking_level="MEDIUM" if (image_bytes or image_b64) else None,
                    )
                    retry_text = fix_bidi(
                        retry_response.text or ""
                    )
                    retry_diagnostics = verbal_answer_consistency_diagnostics(
                        retry_text,
                        options=current_options,
                    )
                    retry_is_complete = (
                        retry_diagnostics.get("unique_analysis_index") is not None
                        and (
                            not retry_diagnostics.get("has_final_answer_label")
                            or retry_diagnostics.get("selected_option_index")
                            == retry_diagnostics.get("unique_analysis_index")
                        )
                    )
                    if retry_is_complete:
                        answer_text = retry_text
                        guard_diagnostics = retry_diagnostics
                        print(
                            "Verbal option recheck: accepted complete unique analysis "
                            f"(option_index={retry_diagnostics.get('unique_analysis_index')}, "
                            f"options={len(current_options)})."
                        )
                    else:
                        print(
                            "Verbal option recheck: did not establish one unique match "
                            f"(analysis_count={retry_diagnostics.get('analysis_count')}, "
                            f"statuses={retry_diagnostics.get('analysis_statuses')})."
                        )
                except Exception as retry_exc:
                    print(
                        "Verbal option recheck unavailable:",
                        type(retry_exc).__name__,
                    )

            guarded_text = guard_verbal_answer_consistency(
                answer_text,
                options=current_options,
            )
            if guarded_text != answer_text:
                print(
                    "Verbal answer consistency guard: "
                    "status=withheld, "
                    f"current_options={len(current_options or [])}, "
                    f"selected_index={guard_diagnostics.get('selected_option_index')}, "
                    f"unique_analysis_index={guard_diagnostics.get('unique_analysis_index')}, "
                    f"analysis_count={guard_diagnostics.get('analysis_count')}, "
                    f"analysis_statuses={guard_diagnostics.get('analysis_statuses')}."
                )
            answer_text = guarded_text
        if verbal_evidence:
            answer_text = format_verbal_answer_with_database_relations(
                answer_text, verbal_evidence
            )
        return sanitize_telegram_html(
            normalize_math_output_for_telegram(answer_text)
        )
    except GeminiTemporarilyUnavailable:
        return "عذراً، توجد ضغوط مؤقتة على خادم الذكاء الاصطناعي أو مفاتيح الخدمة. حاول مرة أخرى بعد قليل."
    except errors.ClientError as e:
        if e.code == 429:
            print("Gemini quota/rate limit reached across available keys:", e.code)
            return "عذراً، حصص الطلبات المتاحة مشغولة حالياً. يرجى المحاولة لاحقاً."
        print("Client Error:", e.code)
        return f"عذراً، حدث خطأ في الطلب ({e.code})."
    except errors.ServerError as e:
        print("Server Error:", e.code)
        return "عذراً، خادم الذكاء الاصطناعي مشغول حالياً. يرجى المحاولة بعد قليل."
    except Exception as e:
        print("Gemini Error:", type(e).__name__)
        return "عذراً، حدث خطأ غير متوقع أثناء الاتصال بالذكاء الاصطناعي."


def extract_question_text(
    image_bytes, mime_type="image/jpeg", caption="", prompt_override=None
):
    """OCR-only pass to build a searchable query from a student's image."""
    prompt = prompt_override or build_question_ocr_prompt(caption)
    try:
        response = generate_gemini_content(
            [
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
            thinking_level="MEDIUM",
        )
        return (response.text or "").strip() or caption or ""
    except Exception as exc:
        print("Question OCR Error:", type(exc).__name__)
        return caption or ""


@bot.message_handler(content_types=["new_chat_members"])
def handle_bot_added_to_group(message):
    """When added to a group, direct its members to the one official group."""
    added_members = getattr(message, "new_chat_members", []) or []
    chat_username = str(
        getattr(getattr(message, "chat", None), "username", "") or ""
    ).lstrip("@").casefold()
    approved_groups = {name.casefold() for name in ALLOWED_GROUP_USERNAMES}
    if (
        BOT_ID is not None
        and chat_username not in approved_groups
        and any(getattr(member, "id", None) == BOT_ID for member in added_members)
    ):
        send_primary_group_notice(message)


@bot.message_handler(content_types=[
    "audio", "document", "video", "video_note", "voice",
    "sticker", "animation", "contact", "location", "venue", "poll", "dice",
])
def handle_other_content(message):
    """Redirect unsupported private or non-primary-group content without answering."""
    if is_private_chat(message):
        send_private_group_notice(message)
    elif should_redirect_to_primary_group(message):
        send_primary_group_notice(message)


def is_section_lookup_request(text):
    """Recognize requests asking for the source section name or number."""
    normalized = str(text or "")
    for source, target in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي")):
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
    markers = (
        "اي قسم", "في اي قسم", "اسم القسم", "رقم القسم",
        "القسم ورقمه", "وش القسم", "ما القسم", "ايش القسم",
        "قسمها", "القسم؟",
    )
    return any(marker in normalized for marker in markers)


def send_bot_intro(message):
    """A bare mention gets a fixed explanation without spending a Gemini request."""
    username = f"@{BOT_USERNAME}" if BOT_USERNAME else "البوت"
    reply_safely(
        message,
        "أنا مساعدك في أسئلة القدرات الكمي واللفظي.\n"
        f"اكتب {username} مع سؤالك، أو أرفق صورة مع المنشن، "
        "أو ردّ على الرسالة التي فيها السؤال واكتب المنشن. "
        "سأبدأ بالإجابة مباشرة وباختصار.",
    )


def is_reply_to_this_bot(message):
    reply = getattr(message, "reply_to_message", None)
    sender = getattr(reply, "from_user", None) if reply is not None else None
    if sender is None or not bool(getattr(sender, "is_bot", False)):
        return False
    sender_id = getattr(sender, "id", None)
    if BOT_ID is not None and sender_id is not None:
        return sender_id == BOT_ID
    actual_username = str(getattr(sender, "username", "") or "").lstrip("@").casefold()
    return bool(BOT_USERNAME and actual_username == BOT_USERNAME.casefold())


def answer_multiple_photo_questions(
    reply_message, question_blocks, student_instruction, image_bytes, photo_trace_id
):
    """Solve every selected OCR question in an isolated retrieval/model pass."""
    rendered_answers = []
    all_retrieval_rows = []
    audit_questions = []
    answer_engines = []

    verbal_subcategory_labels = {
        "analogy": "التناظر اللفظي",
        "sentence_completion": "إكمال الجمل",
        "contextual_error": "الخطأ السياقي",
        "odd_one_out": "المفردة الشاذة",
        "reading_comprehension": "استيعاب المقروء",
        "vocabulary_candidate": "معاني الكلمات والمفردات",
    }

    for question_block in question_blocks or []:
        number = question_block.get("number")
        block_text = str(question_block.get("text") or "").strip()
        shared_context = str(question_block.get("context") or "").strip()
        if not block_text:
            rendered_answers.append(
                f"السؤال رقم {number}\nلم أتمكن من استخراج نص هذا السؤال بوضوح؛ أرسل صورة أقرب له."
            )
            continue

        try:
            question_kind = classify_question_kind(block_text)
            exact_source_rows = search_exact_source_questions(supabase, block_text) or []
            question_kind = refine_question_kind_from_source_rows(
                question_kind,
                exact_source_rows,
            )
            similar = search_similar_questions(
                block_text,
                question_kind=question_kind,
                match_count=6,
            ) or []
            is_verbal_question = (
                question_kind.get("category") == "verbal"
                or any(
                    isinstance(row, dict)
                    and row.get("source_code") == "ihab_verbal"
                    for row in exact_source_rows
                )
            )
            if is_verbal_question:
                exact_source_rows = [
                    row for row in exact_source_rows
                    if isinstance(row, dict) and row.get("source_code") == "ihab_verbal"
                ]
                similar = [
                    row for row in similar
                    if isinstance(row, dict) and row.get("source_code") == "ihab_verbal"
                ]

            analogy_evidence = None
            if (
                is_verbal_question
                and question_kind.get("subcategory") == "analogy"
            ):
                analogy_evidence = search_verbal_analogy_evidence(
                    supabase,
                    block_text,
                    source_rows=list(exact_source_rows) + list(similar),
                )

            analogy_exact_rows = (
                analogy_evidence.get("exact_rows", [])
                if isinstance(analogy_evidence, dict) else []
            )
            resolver_candidates = (
                list(exact_source_rows)
                + list(similar)
                + list(analogy_exact_rows or [])
            )
            resolver_rows = []
            resolver_seen = set()
            for row in resolver_candidates:
                if not isinstance(row, dict):
                    continue
                if is_verbal_question and row.get("source_code") != "ihab_verbal":
                    continue
                key = row.get("id")
                if key is None:
                    key = (
                        row.get("source_code"),
                        row.get("source_page_id"),
                        row.get("question_text"),
                        str(row.get("options")),
                    )
                if key not in resolver_seen:
                    resolver_seen.add(key)
                    resolver_rows.append(row)

            exact_source_answer = resolve_exact_source_answer(
                block_text,
                resolver_rows if is_verbal_question else exact_source_rows,
            )
            unresolved_verbal_paragraph_context = any(
                isinstance(row, dict)
                and row.get("source_code") == "ihab_verbal"
                and row.get("subcategory") == "reading_comprehension"
                and row.get("exact_stem_match") is True
                and row.get("exact_option_set_match") is True
                and bool(str(row.get("source_passage_context_warning") or "").strip())
                for row in exact_source_rows
            )
            print(
                f"Photo request [{photo_trace_id}] independent question {number}: "
                f"category={question_kind.get('category')}, "
                f"subcategory={question_kind.get('subcategory')}, "
                f"exact_rows={len(exact_source_rows)}, similar_rows={len(similar)}, "
                f"source_answer={exact_source_answer.get('status') if exact_source_answer else 'none'}."
            )

            if exact_source_answer and exact_source_answer.get("status") in {
                "conflict", "review_required"
            }:
                response_text = format_exact_source_answer(exact_source_answer)
                answer_engine = "source-review"
            elif (
                exact_source_answer
                and exact_source_answer.get("status") == "supported"
                and not is_verbal_question
            ):
                response_text = normalize_math_output_for_telegram(
                    fix_bidi(format_exact_source_answer(exact_source_answer))
                )
                answer_engine = "database-direct"
            else:
                exact_source_answer_context = (
                    format_exact_source_answer(exact_source_answer)
                    if exact_source_answer
                    and exact_source_answer.get("status") == "supported"
                    and is_verbal_question
                    and not unresolved_verbal_paragraph_context
                    else None
                )
                exact_ids = {
                    row.get("id")
                    for row in exact_source_rows
                    if isinstance(row, dict) and row.get("id") is not None
                }
                source_context_rows = (
                    list(exact_source_rows[:3])
                    + [
                        row for row in similar
                        if not isinstance(row, dict) or row.get("id") not in exact_ids
                    ]
                )
                source_image_rows = (
                    analogy_exact_rows
                    if analogy_exact_rows
                    else (exact_source_rows or similar)
                )
                source_images = load_source_images(
                    supabase,
                    source_image_rows,
                    max_images=2 if has_conflicting_source_answers(source_image_rows) else 1,
                )
                source_review_blocks_analogy = any(
                    isinstance(row, dict)
                    and (
                        bool(row.get("source_review_needs_review"))
                        or bool(str(row.get("source_review_warning") or "").strip())
                    )
                    for row in list(exact_source_rows) + list(similar) + list(analogy_exact_rows or [])
                )
                verbal_evidence_context = (
                    None
                    if source_review_blocks_analogy
                    else build_verbal_analogy_context(analogy_evidence)
                )
                verbal_evidence = (
                    None if source_review_blocks_analogy else analogy_evidence
                )

                student_prompt = (
                    "طلب الطالب الأصلي:\n"
                    + str(student_instruction or "حل الأسئلة المحددة في الصورة واشرحها.")
                    + f"\n\nالمهمة الحالية: حل السؤال رقم {number} وحده في هذه المعالجة المستقلة."
                    + (
                        "\n\nالسياق المشترك الظاهر قبل الأسئلة (قد يكون قطعة استيعاب أو تعليمات القسم):\n"
                        + shared_context
                        if shared_context else ""
                    )
                    + f"\n\nنص السؤال رقم {number} المستخرج من الصورة:\n"
                    + block_text
                    + "\n\nاقرأ من الصورة الأصلية الجزء الذي يخص هذا الرقم فقط، ولا تستخدم خيارات "
                    "السؤال السابق أو التالي. لا تجب عن أي رقم آخر. "
                    "في التناظر اللفظي اكتب الزوج الأصلي، والعلاقة الدقيقة، والخيارات، "
                    "ثم الإجابة وسبب اختيارها. في بقية أنواع اللفظي وضح كيف ينسجم الاختيار "
                    "مع معنى الجملة أو سياق القطعة، ولا تكتفِ بذكر الحرف. "
                    "استفد من بيانات المصدر المطابقة للتحقق، لكن استنتج العلاقة وفسّرها بدل نسخ "
                    "الإجابة دون شرح. لا تخمّن خيارًا غير مقروء."
                )
                if unresolved_verbal_paragraph_context:
                    student_prompt += (
                        "\n\nتحذير مصدر مهم: تعذر التحقق من أن الفقرة المرقمة المرتبطة "
                        "بسجل المصدر تخص موضوع هذا السؤال. لا تستخدم مفتاح الإجابة أو أي "
                        "قطعة مرتبطة بهذا السجل. اعتمد على الفقرة الظاهرة في الصورة الأصلية "
                        "فقط إذا كانت موجودة وواضحة فعلًا؛ وإذا لم تظهر الفقرة المطلوبة كاملة "
                        "أو تعذر قراءتها، فاذكر أن الدليل غير كافٍ ولا تخمّن."
                    )
                response_text = ask_gemini(
                    student_prompt,
                    similar_questions=source_context_rows,
                    source_images=source_images,
                    image_bytes=image_bytes,
                    image_mime_type="image/jpeg",
                    verbal_evidence_context=verbal_evidence_context,
                    verbal_evidence=verbal_evidence,
                    question_text_for_classification=block_text,
                    question_kind=question_kind,
                    same_type_examples=similar,
                    exact_source_answer_context=exact_source_answer_context,
                )
                answer_engine = GEMINI_MODEL

                if (
                    is_verbal_question
                    and exact_source_answer
                    and exact_source_answer.get("status") == "supported"
                    and not unresolved_verbal_paragraph_context
                ):
                    guarded_response = guard_exact_source_answer_consistency(
                        response_text,
                        exact_source_answer,
                    )
                    if guarded_response != response_text:
                        print(
                            f"Photo request [{photo_trace_id}] question {number}: "
                            "source answer consistency guard applied."
                        )
                        response_text = guarded_response

                if is_verbal_question and should_attach_verbal_section_metadata(question_kind):
                    section_metadata = resolve_exact_verbal_section(
                        block_text,
                        resolver_rows,
                    )
                    if section_metadata:
                        section_line = (
                            "القسم في المصدر: "
                            + section_metadata["section_name"]
                            + f" (رقم {section_metadata['section_number']})"
                        )
                        if section_line not in response_text:
                            response_text += "\n\n" + section_line
                    subcategory_label = verbal_subcategory_labels.get(
                        question_kind.get("subcategory")
                    )
                    if (
                        subcategory_label
                        and question_kind.get("confidence") in {"high", "medium"}
                    ):
                        type_line = "نوع السؤال: " + subcategory_label
                        if type_line not in response_text:
                            response_text += "\n\n" + type_line

                all_retrieval_rows.extend(source_context_rows)

            if not re.search(
                rf"السؤال\s+رقم\s+{int(number)}\b",
                str(response_text or ""),
            ):
                response_text = f"السؤال رقم {number}\n\n" + str(response_text or "")
            rendered_answers.append(str(response_text or "").strip())
            audit_questions.append(f"السؤال رقم {number}: {block_text}")
            answer_engines.append(answer_engine)
            print(
                f"Photo request [{photo_trace_id}] independent question {number} "
                f"completed, engine={answer_engine}."
            )
        except Exception as exc:
            print(
                f"Photo request [{photo_trace_id}] independent question {number} "
                f"failed: {type(exc).__name__}."
            )
            rendered_answers.append(
                f"السؤال رقم {number}\nتعذر إكمال معالجة هذا السؤال الآن؛ لم أضع إجابة تخمينية."
            )

    if not rendered_answers:
        reply_safely(
            reply_message,
            "لم أتمكن من تحديد كتل الأسئلة المطلوبة بوضوح. أرسل صورة أوضح.",
        )
        return

    # Keep Telegram messages below its text limit while preserving question boundaries.
    response_chunks = []
    current_chunk = ""
    separator = "\n\n────────────\n\n"
    for answer in rendered_answers:
        candidate = answer if not current_chunk else current_chunk + separator + answer
        if current_chunk and len(candidate) > 3500:
            response_chunks.append(current_chunk)
            current_chunk = answer
        else:
            current_chunk = candidate
    if current_chunk:
        response_chunks.append(current_chunk)

    question_audit_text = "\n\n".join(audit_questions)[:16000]
    for chunk in response_chunks:
        sent_message = reply_safely(reply_message, chunk)
        answer_id = persist_answer_message(
            reply_message,
            sent_message,
            question_audit_text or "أسئلة متعددة من صورة",
            chunk,
            all_retrieval_rows,
            model_used=(
                GEMINI_MODEL
                if GEMINI_MODEL in answer_engines
                else (answer_engines[0] if answer_engines else GEMINI_MODEL)
            ),
        )
        attach_answer_feedback(sent_message, answer_id)

    print(
        f"Photo request [{photo_trace_id}] independent multi-question result: "
        f"questions={len(rendered_answers)}, messages={len(response_chunks)}."
    )


def process_photo_for_answer(reply_message, photo_message, student_instruction):
    """Answer the user's actual request using the attached or replied-to photo."""
    photo_trace_id = uuid.uuid4().hex[:10]
    try:
        send_typing_action(reply_message)
        file_info = bot.get_file(photo_message.photo[-1].file_id)
        image_bytes = bot.download_file(file_info.file_path)
        caption = strip_bot_mention(
            strip_target_bot_command(photo_message.caption or "", BOT_USERNAME),
            BOT_USERNAME,
        )

        instruction = (student_instruction or "").strip()
        has_explicit_instruction = bool(instruction)
        extracted_text = extract_question_text(image_bytes, "image/jpeg", caption)
        question_selection = select_photo_question_text(extracted_text, instruction)
        photo_question_mode = question_selection.get("status", "single")
        visible_question_numbers = question_selection.get("visible_numbers", [])
        selected_question_numbers = question_selection.get("selected_numbers", [])
        if photo_question_mode == "ambiguous":
            visible = "، ".join(str(number) for number in visible_question_numbers)
            reply_safely(
                reply_message,
                "تظهر في الصورة عدة أسئلة مرقّمة (" + visible + "). "
                "حدّد رقم السؤال الذي تريد شرحه، أو اكتب: حل جميع الأسئلة الواضحة.",
            )
            print(
                f"Photo request [{photo_trace_id}] question selection: "
                f"status=ambiguous, visible_numbers={visible_question_numbers}."
            )
            return
        if photo_question_mode == "not_found":
            missing = "، ".join(str(number) for number in question_selection.get("missing_numbers", []))
            reply_safely(
                reply_message,
                "لم أتمكن من تمييز السؤال رقم " + missing + " في النص المستخرج من الصورة. "
                "أرسل صورة أوضح يظهر فيها رقم السؤال كاملًا.",
            )
            print(
                f"Photo request [{photo_trace_id}] question selection: "
                f"status=not_found, missing_numbers={question_selection.get('missing_numbers', [])}."
            )
            return
        retrieval_text = question_selection.get("text") or extracted_text
        photo_multi_question_request = (
            photo_question_mode == "all" or len(selected_question_numbers) > 1
        )
        print(
            f"Photo request [{photo_trace_id}] question selection: "
            f"status={photo_question_mode}, visible_numbers={visible_question_numbers}, "
            f"selected_numbers={selected_question_numbers}."
        )
        auto_section_lookup = (
            not has_explicit_instruction
            and not photo_multi_question_request
            and is_passage_only_text(retrieval_text)
        )
        deterministic_photo_answer = None
        protected_kind = None
        print(
            f"Photo request [{photo_trace_id}] OCR completed: "
            f"chars={len(extracted_text)}, caption_chars={len(caption)}, "
            f"image_bytes={len(image_bytes)}."
        )
        qa_sender = getattr(photo_message, "from_user", None)
        qa_chat = getattr(photo_message, "chat", None)
        qa_chat_username = str(
            getattr(qa_chat, "username", "") or ""
        ).lstrip("@").casefold()
        qa_sender_username = str(
            getattr(qa_sender, "username", "") or ""
        ).lstrip("@").casefold()
        if (
            QA_TEST_BOT_USERNAME
            and qa_chat_username == TEST_GROUP_USERNAME.casefold()
            and bool(getattr(qa_sender, "is_bot", False))
            and qa_sender_username == QA_TEST_BOT_USERNAME.casefold()
        ):
            print(
                f"QA photo OCR text [{photo_trace_id}]: "
                f"{extracted_text[:1200]!r}"
            )

        if photo_multi_question_request:
            answer_multiple_photo_questions(
                reply_message,
                question_selection.get("question_blocks", []),
                instruction,
                image_bytes,
                photo_trace_id,
            )
            return

        if not auto_section_lookup and extracted_text.strip():
            deterministic_photo_answer = (
                solve_algebraic_chain_ratio(extracted_text)
                or solve_triangle_similarity_from_text(extracted_text)
            )
            if deterministic_photo_answer:
                print(
                    "OCR provided a complete supported quantitative structure; "
                    "answer fixed, continuing to database retrieval."
                )
            else:
                if is_triangle_similarity_question(extracted_text):
                    protected_kind = "triangle_similarity"
                elif is_algebraic_chain_ratio_question(extracted_text):
                    protected_kind = "algebraic_chain_ratio"

                if protected_kind:
                    print(
                        f"OCR recognized protected quantitative structure ({protected_kind}) "
                        "but exact parsing was incomplete; running focused OCR retry."
                    )
                    focused_text = extract_question_text(
                        image_bytes,
                        "image/jpeg",
                        caption,
                        prompt_override=build_quantitative_focus_ocr_prompt(
                            protected_kind, caption
                        ),
                    )
                    combined_text = "\n".join(
                        part for part in (extracted_text, focused_text) if part.strip()
                    )
                    # Preserve both OCR reads for source retrieval and the visual model.
                    retrieval_text = combined_text or extracted_text
                    deterministic_photo_answer = (
                        solve_algebraic_chain_ratio(combined_text)
                        if protected_kind == "algebraic_chain_ratio"
                        else solve_triangle_similarity_from_text(combined_text)
                    )
                    if deterministic_photo_answer:
                        print(
                            f"Focused OCR recovered a complete {protected_kind} structure; "
                            "answer fixed, continuing to database retrieval."
                        )
                    else:
                        print(
                            f"Focused OCR could not fully parse {protected_kind}; "
                            "handing the original image to Gemini vision for independent analysis."
                        )
                else:
                    print(
                        "OCR quantitative solver found no complete supported structure; "
                        "Gemini visual reasoning fallback may be used for non-protected question types."
                    )
        if auto_section_lookup:
            instruction = "حدد اسم القسم ورقمه من بيانات المصدر المطابقة لنص القطعة."
        elif not instruction:
            instruction = (
                "أجب عن السؤال الظاهر في الصورة بإيجاز، "
                "وإذا كانت الصورة نص قطعة دون سؤال فاذكر موضوعها ونوعها باختصار."
            )
        section_lookup = auto_section_lookup or is_section_lookup_request(instruction)

        search_text = retrieval_text or caption
        # Classify the actual question before retrieving same-type examples.
        question_kind = (
            {"category": "verbal", "subcategory": "multiple_questions", "confidence": "high"}
            if photo_multi_question_request
            else classify_question_kind(search_text)
        )
        # For a multi-question photo, retrieve each numbered stem separately;
        # never run one classifier or analogy resolver over the whole page.
        if photo_multi_question_request:
            exact_source_rows = []
            seen_exact_ids = set()
            for question_block in question_selection.get("question_blocks", []):
                block_text = str(question_block.get("text") or "").strip()
                if not block_text:
                    continue
                for row in search_exact_source_questions(supabase, block_text) or []:
                    row_id = row.get("id") if isinstance(row, dict) else None
                    if row_id is None or row_id not in seen_exact_ids:
                        exact_source_rows.append(row)
                        if row_id is not None:
                            seen_exact_ids.add(row_id)
        else:
            exact_source_rows = search_exact_source_questions(supabase, search_text)
        print(
            f"Photo request [{photo_trace_id}] exact-source lookup: "
            f"rows={len(exact_source_rows)}, "
            f"ids={[row.get('id') for row in exact_source_rows[:12]]}."
        )
        if not photo_multi_question_request:
            question_kind = refine_question_kind_from_source_rows(
                question_kind,
                exact_source_rows,
            )
        similar = (
            search_similar_questions(
                search_text,
                expand_query=section_lookup,
                question_kind=question_kind,
                match_count=8,
            )
            if search_text.strip() and not photo_multi_question_request
            else []
        )
        # Keep the three same-type examples even for analogy questions. Exact
        # stem evidence and similar examples serve different purposes.
        analogy_evidence = (
            search_verbal_analogy_evidence(
                supabase,
                search_text,
                source_rows=list(exact_source_rows or []) + list(similar or []),
            )
            if search_text.strip() and not photo_multi_question_request
            else None
        )

        print(
            f"Photo request [{photo_trace_id}] similar-source lookup: "
            f"rows={len(similar)}, ids="
            f"{[row.get('id') for row in similar[:12] if isinstance(row, dict)]}."
        )
        if analogy_evidence:
            decision = build_direct_analogy_decision(analogy_evidence)
            exact_ids = [row.get("id") for row in analogy_evidence.get("exact_rows", [])]
            print(
                f"Photo request [{photo_trace_id}] verbal analogy evidence: "
                f"queries={analogy_evidence.get('query_count')}, "
                f"errors={analogy_evidence.get('query_errors')}, "
                f"exact_ids={exact_ids}, "
                f"source_option_fallback={analogy_evidence.get('source_option_fallback', False)}, "
                f"decision={decision.get('status') if decision else 'unresolved'}, "
                f"unresolved_reason={direct_analogy_unresolved_reason(analogy_evidence) if not decision else 'none'}, "
                f"source_answer_diagnostics={direct_analogy_source_diagnostics(analogy_evidence)}."
            )


        if section_lookup:
            analogy_section = format_analogy_section_lookup(analogy_evidence)
            if analogy_section:
                reply_safely(reply_message, analogy_section)
                return
            if analogy_evidence:
                reply_safely(
                    reply_message,
                    "لم أجد سجلًا يطابق زوج السؤال الأصلي؛ لم أستخدم سجلات الخيارات الأخرى لتخمين القسم.",
                )
                return
            section = section_metadata_from_matches(similar)
            if section:
                reply_safely(
                    reply_message,
                    f"القسم: {section['section_name']}\n"
                    f"رقم القسم: {section['section_number']}",
                )
            else:
                reply_safely(
                    reply_message,
                    "لم أتمكن من تحديد اسم القسم ورقمه من بيانات المصدر المطابقة للصورة.",
                )
            return

        direct_analogy_answer = format_direct_analogy_answer(analogy_evidence)
        analogy_exact_rows = (
            analogy_evidence.get("exact_rows", [])
            if isinstance(analogy_evidence, dict) else []
        )
        source_review_rows = (
            list(exact_source_rows or [])
            + list(similar or [])
            + list(analogy_exact_rows or [])
        )
        source_review_blocks_direct_analogy = any(
            isinstance(row, dict)
            and (
                bool(row.get("source_review_needs_review"))
                or bool(str(row.get("source_review_warning") or "").strip())
            )
            for row in source_review_rows
        )
        if (
            direct_analogy_answer
            and should_use_direct_analogy_answer(instruction)
            and not source_review_blocks_direct_analogy
        ):
            sent_message = reply_safely(reply_message, direct_analogy_answer)
            answer_id = persist_answer_message(
                reply_message,
                sent_message,
                search_text,
                direct_analogy_answer,
                analogy_evidence.get("exact_rows", []) if analogy_evidence else [],
                model_used="database-direct",
            )
            attach_answer_feedback(sent_message, answer_id)
            return

        exact_source_answer = (
            resolve_exact_source_answer(search_text, exact_source_rows)
            if not photo_multi_question_request
            else None
        )
        if exact_source_answer and exact_source_answer.get("status") in {"conflict", "review_required"}:
            reply_safely(
                reply_message,
                format_exact_source_answer(exact_source_answer),
            )
            return
        if exact_source_answer and exact_source_answer.get("status") == "supported":
            deterministic_label = None
            if deterministic_photo_answer:
                label_match = re.search(
                    r"الإجابة الصحيحة\s*[:：]?\s*(أ|إ|آ|ا|ب|ج|د|هـ|ه|و)\s*[).:：]",
                    deterministic_photo_answer,
                )
                if label_match:
                    deterministic_label = label_match.group(1)
                    if deterministic_label in {"إ", "آ", "ا"}:
                        deterministic_label = "أ"
                    elif deterministic_label == "ه":
                        deterministic_label = "هـ"
            if (
                deterministic_label
                and deterministic_label != exact_source_answer.get("label")
            ):
                reply_safely(
                    reply_message,
                    "يوجد تعارض بين ناتج الحل الحسابي والإجابة المحفوظة في سجل مطابق "
                    "للسؤال والخيارات؛ لن أعتمد أحدهما قبل مراجعة المسألة.",
                )
                return
            response_text = normalize_math_output_for_telegram(
                fix_bidi(format_exact_source_answer(exact_source_answer))
            )
            sent_message = reply_safely(reply_message, response_text)
            answer_id = persist_answer_message(
                reply_message,
                sent_message,
                search_text,
                response_text,
                exact_source_rows,
                model_used="database-direct",
            )
            attach_answer_feedback(sent_message, answer_id)
            return

        source_domain_rows = list(exact_source_rows) + list(similar)
        knowledge = (
            search_source_knowledge(supabase, search_text)
            if not analogy_evidence
            and should_retrieve_quantitative_knowledge(search_text, source_domain_rows)
            else []
        )
        if knowledge:
            print(
                "Quantitative knowledge retrieval: "
                f"{len(knowledge)} rules/examples; ids="
                f"{[row.get('record_id') for row in knowledge]}."
            )
        exact_ids_for_context = {
            row.get("id") for row in exact_source_rows if row.get("id") is not None
        }
        source_context_rows = (
            list(exact_source_rows[:3])
            + [
                row for row in similar
                if row.get("id") not in exact_ids_for_context
            ]
            + knowledge
        )
        source_image_rows = (
            analogy_evidence.get("exact_rows", [])
            if analogy_evidence
            else (exact_source_rows or similar)
        )
        source_images = load_source_images(
            supabase,
            source_image_rows,
            max_images=2 if has_conflicting_source_answers(source_image_rows) else 1,
        )
        student_prompt = (
            "طلب الطالب:\n" + instruction
            + "\n\nالنص المستخرج من الصورة للاستدلال والبحث فقط:\n"
            + (retrieval_text or "تعذر استخراج النص؛ اقرأ الصورة مباشرة.")
            + "\n\nاعتمد على صورة الطالب نفسها عند وجود اختلاف، "
            "ونفّذ طلبه تحديدًا بدل افتراض أنه يريد حل سؤال إذا كان طلبه مختلفًا."
        )
        if photo_multi_question_request:
            student_prompt += (
                "\n\nالصورة تحتوي على عدة أسئلة مستقلة. أجب عن كل كتلة مرقّمة على حدة، "
                "واكتب رقم كل سؤال قبل إجابته. لا تنقل أي خيار أو جزء من نص سؤال إلى السؤال الذي يليه، "
                "ولا تدمج خيارات سؤالين. إذا طلب الطالب أرقامًا محددة فأجب عن هذه الأرقام فقط. "
                "إذا تعذر قراءة سؤال بعينه، اذكر رقمه واطلب صورة أوضح بدل التخمين."
            )
        elif photo_question_mode == "selected":
            student_prompt += (
                "\n\nالمطلوب هو السؤال/الأسئلة المحددة بالأرقام " +
                "، ".join(str(number) for number in selected_question_numbers) +
                " فقط. تجاهل بقية الأسئلة الظاهرة في الصورة، ولا تجعل بداية السؤال التالي ضمن خيارات المطلوب."
            )
        if protected_kind and not deterministic_photo_answer:
            student_prompt += (
                f"\n\nهذه مسألة {protected_kind}. قد يكون استخراج النص الآلي "
                "غير مكتمل؛ لا تتوقف عنده ولا تعتبره دليلًا على أن الصورة غير مقروءة. "
                "افحص الصورة الأصلية بنفسك، واستخرج الرموز والمعطيات منها مباشرة، "
                "ثم حل المسألة. لا تخمّن قيمة أو علامة؛ اذكر موضع النقص فقط "
                "إذا تعذر عليك قراءته حتى من الصورة."
            )
        if deterministic_photo_answer:
            response_text = normalize_math_output_for_telegram(
                fix_bidi(
                    format_quantitative_explanation(deterministic_photo_answer)
                )
            )
            answer_engine = "deterministic"
        else:
            response_text = ask_gemini(
                student_prompt,
                similar_questions=source_context_rows,
                source_images=source_images,
                image_bytes=image_bytes,
                image_mime_type="image/jpeg",
                verbal_evidence_context=build_verbal_analogy_context(analogy_evidence),
                verbal_evidence=analogy_evidence,
                question_text_for_classification=retrieval_text,
                question_kind=question_kind,
                same_type_examples=similar,
            )
            answer_engine = GEMINI_MODEL
        sent_message = reply_safely(reply_message, response_text)
        print(
            f"Photo request [{photo_trace_id}] reply result: "
            f"sent={sent_message is not None}, engine={answer_engine}."
        )
        answer_id = persist_answer_message(
            reply_message,
            sent_message,
            retrieval_text or caption or student_prompt,
            response_text,
            source_context_rows,
            model_used=answer_engine,
        )
        attach_answer_feedback(sent_message, answer_id)
    except Exception as exc:
        print(
            f"Photo processing Error [{photo_trace_id}]:",
            type(exc).__name__,
        )
        reply_safely(reply_message, "عذراً، حدث خطأ في معالجة الصورة.")


@bot.message_handler(commands=['start', 'help'])
def send_welcome(message):
    if is_private_chat(message):
        send_private_group_notice(message)
        return
    if not is_allowed_group_message(message):
        if should_redirect_to_primary_group(message):
            send_primary_group_notice(message)
        return
    send_bot_intro(message)


@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    if is_private_chat(message):
        send_private_group_notice(message)
        return
    if not is_allowed_group_message(message):
        if should_redirect_to_primary_group(message):
            send_primary_group_notice(message)
        return

    instruction = strip_bot_mention(
        strip_target_bot_command(message.caption or "", BOT_USERNAME),
        BOT_USERNAME,
    )
    process_photo_for_answer(message, message, instruction)


@bot.message_handler(content_types=['text'])
def handle_text(message):
    if is_private_chat(message):
        send_private_group_notice(message)
        return
    if not is_allowed_group_message(message):
        if should_redirect_to_primary_group(message):
            send_primary_group_notice(message)
        return

    current_instruction = strip_bot_mention(
        strip_target_bot_command(message.text or "", BOT_USERNAME),
        BOT_USERNAME,
    )
    referenced_message = getattr(message, "reply_to_message", None)
    target_question_text = ""
    previous_bot_answer = ""
    user_prompt = current_instruction

    if referenced_message is not None and is_reply_to_this_bot(message):
        previous_bot_answer = (
            getattr(referenced_message, "text", None)
            or getattr(referenced_message, "caption", None)
            or ""
        )
        original_message = getattr(referenced_message, "reply_to_message", None)
        if original_message is not None and getattr(original_message, "photo", None):
            photo_instruction = (
                current_instruction
                + "\n\nإجابة البوت السابقة التي يطلب الطالب مراجعتها:\n"
                + previous_bot_answer
            )
            process_photo_for_answer(
                message,
                original_message,
                photo_instruction or "راجع إجابتك السابقة وأعد حل السؤال من الصورة.",
            )
            return
        if original_message is not None:
            target_question_text = (
                getattr(original_message, "caption", None)
                or getattr(original_message, "text", None)
                or ""
            )
            target_question_text = strip_bot_mention(
                target_question_text, BOT_USERNAME
            )
        if not current_instruction:
            current_instruction = "راجع إجابتك السابقة وأعد تقييم السؤال."
        user_prompt = (
            "طلب الطالب الحالي:\n" + current_instruction
            + "\n\nالإجابة السابقة التي يطلب الطالب مراجعتها:\n"
            + (previous_bot_answer or "نص الإجابة السابقة غير متاح.")
            + (
                "\n\nالسؤال الأصلي:\n" + target_question_text
                if target_question_text
                else ""
            )
            + "\n\nأعد فحص الإجابة من البداية، واستفد من سجلات قاعدة البيانات، "
            "ووضح موضع الخطأ وصحح الإجابة."
        )
    elif referenced_message is not None:
        if getattr(referenced_message, "photo", None):
            process_photo_for_answer(
                message,
                referenced_message,
                current_instruction or "حل السؤال الظاهر في الصورة بإيجاز.",
            )
            return
        referenced_text = (
            getattr(referenced_message, "caption", None)
            or getattr(referenced_message, "text", None)
            or ""
        )
        referenced_text = strip_bot_mention(referenced_text, BOT_USERNAME)
        if referenced_text:
            target_question_text = referenced_text
            if current_instruction:
                user_prompt = (
                    "طلب الطالب:\n" + current_instruction
                    + "\n\nالسؤال أو الرسالة المشار إليها:\n"
                    + referenced_text
                )
            else:
                user_prompt = (
                    "اشرح أو حل محتوى الرسالة التالية بإيجاز:\n"
                    + referenced_text
                )

    if not user_prompt.strip():
        send_bot_intro(message)
        return

    try:
        send_typing_action(message)
        search_text = target_question_text or user_prompt
        # Classify before retrieval so the examples come from the right subtype.
        question_kind = classify_question_kind(search_text)
        # Independent exact question lookup across the full saved corpus.
        exact_source_rows = search_exact_source_questions(supabase, search_text)
        question_kind = refine_question_kind_from_source_rows(
            question_kind,
            exact_source_rows,
        )
        section_lookup = is_section_lookup_request(current_instruction)
        similar = search_similar_questions(
            search_text,
            expand_query=section_lookup,
            question_kind=question_kind,
            match_count=8,
        )
        analogy_evidence = search_verbal_analogy_evidence(
            supabase,
            search_text,
            source_rows=list(exact_source_rows or []) + list(similar or []),
        )

        if analogy_evidence:
            decision = build_direct_analogy_decision(analogy_evidence)
            exact_ids = [row.get("id") for row in analogy_evidence.get("exact_rows", [])]
            print(
                "Verbal analogy evidence: "
                f"queries={analogy_evidence.get('query_count')}, "
                f"errors={analogy_evidence.get('query_errors')}, "
                f"exact_ids={exact_ids}, "
                f"source_option_fallback={analogy_evidence.get('source_option_fallback', False)}, "
                f"decision={decision.get('status') if decision else 'unresolved'}, "
                f"unresolved_reason={direct_analogy_unresolved_reason(analogy_evidence) if not decision else 'none'}, "
                f"source_answer_diagnostics={direct_analogy_source_diagnostics(analogy_evidence)}."
            )


        if section_lookup:
            analogy_section = format_analogy_section_lookup(analogy_evidence)
            if analogy_section:
                reply_safely(message, analogy_section)
                return
            if analogy_evidence:
                reply_safely(
                    message,
                    "لم أجد سجلًا يطابق زوج السؤال الأصلي؛ لم أستخدم سجلات الخيارات الأخرى لتخمين القسم.",
                )
                return
            section = section_metadata_from_matches(similar)
            if section:
                reply_safely(
                    message,
                    f"القسم: {section['section_name']}\n"
                    f"رقم القسم: {section['section_number']}",
                )
            else:
                reply_safely(
                    message,
                    "لم أتمكن من تحديد القسم من سجل مطابق في قاعدة البيانات؛ "
                    "لن أخمّن رقمًا أو اسمًا.",
                )
            return

        analogy_exact_rows = (
            analogy_evidence.get("exact_rows", [])
            if isinstance(analogy_evidence, dict) else []
        )
        source_review_blocks_analogy = any(
            isinstance(row, dict) and (
                bool(row.get("source_review_needs_review"))
                or bool(str(row.get("source_review_warning") or "").strip())
            )
            for row in (
                list(exact_source_rows or [])
                + list(similar or [])
                + list(analogy_exact_rows or [])
            )
        )
        verbal_evidence_for_response = (
            None if source_review_blocks_analogy else analogy_evidence
        )
        verbal_evidence_context_for_response = (
            None
            if source_review_blocks_analogy
            else build_verbal_analogy_context(analogy_evidence)
        )
        # For verbal questions, use all retrieved rows as candidates for the
        # strict exact resolver. It still requires the normalized full stem and
        # every current option to match, and maps the saved answer by option text.
        resolver_rows = []
        resolver_seen = set()
        resolver_candidates = (
            list(exact_source_rows or [])
            + list(similar or [])
            + list(analogy_exact_rows or [])
        )
        for row in resolver_candidates:
            if not isinstance(row, dict):
                continue
            key = row.get("id")
            if key is None:
                key = (
                    row.get("source_code"),
                    row.get("source_page_id"),
                    row.get("question_text"),
                    str(row.get("options")),
                )
            if key not in resolver_seen:
                resolver_seen.add(key)
                resolver_rows.append(row)

        is_verbal_question = (
            question_kind.get("category") == "verbal"
            or any(row.get("source_code") == "ihab_verbal" for row in resolver_rows)
        )
        if is_verbal_question:
            # This workstream is deliberately limited to Ihab's approved verbal
            # corpus; do not let an unrelated quantitative book become a verbal key.
            resolver_rows = [
                row for row in resolver_rows
                if row.get("source_code") == "ihab_verbal"
            ]
        exact_source_answer = resolve_exact_source_answer(
            search_text,
            resolver_rows if is_verbal_question else exact_source_rows,
        )
        unresolved_verbal_paragraph_context = any(
            isinstance(row, dict)
            and row.get("source_code") == "ihab_verbal"
            and row.get("subcategory") == "reading_comprehension"
            and row.get("exact_stem_match") is True
            and row.get("exact_option_set_match") is True
            and bool(str(row.get("source_passage_context_warning") or "").strip())
            for row in resolver_rows
        )
        if (
            unresolved_verbal_paragraph_context
            and not (
                exact_source_answer
                and exact_source_answer.get("status") in {"conflict", "review_required"}
            )
        ):
            print(
                "Text verbal paragraph context guard: "
                f"ids={[row.get('id') for row in resolver_rows if row.get('source_passage_context_warning')]}; "
                "status=unverified_paragraph_provenance, action=abstain."
            )
            reply_safely(
                message,
                "لم أتمكن من التحقق من أن الفقرة المطلوبة مرتبطة بهذا السؤال في المصدر؛ "
                "رقم الفقرة وحده لا يكفي للحسم. لن أخمّن الإجابة. أرسل صورة واضحة تشمل "
                "الفقرة المذكورة مع السؤال حتى أتحقق منها.",
            )
            return
        if should_use_exact_source_key_without_invented_reason(
            question_kind,
            search_text,
            exact_source_answer,
        ):
            response_text = format_exact_source_answer(exact_source_answer)
            response_text += (
                "\n\nتنبيه: نص السؤال المستخرج قصير ولا يوضح نوع العلاقة أو وجه المطلوب؛ "
                "لذلك أعرض المفتاح المحفوظ في سجل إيهاب المطابق دون اختراع تعليل غير مثبت."
            )
            print(
                "Exact verbal source key shown without invented reasoning: "
                f"ids={exact_source_answer.get('record_ids')}, "
                f"label={exact_source_answer.get('label')}."
            )
            sent_message = reply_safely(message, response_text)
            answer_id = persist_answer_message(
                message,
                sent_message,
                search_text,
                response_text,
                resolver_rows,
                model_used="database-direct-under-specified-stem",
            )
            attach_answer_feedback(sent_message, answer_id)
            return
        if is_verbal_question:
            print(
                "Text verbal source resolution: "
                f"exact_rows={len(exact_source_rows)}, "
                f"resolver_rows={len(resolver_rows)}, "
                f"ids={[row.get('id') for row in resolver_rows[:10]]}, "
                f"answer_status={exact_source_answer.get('status') if exact_source_answer else 'none'}, "
                f"answer_label={exact_source_answer.get('label') if exact_source_answer else None}."
            )
        if exact_source_answer and exact_source_answer.get("status") in {"conflict", "review_required"}:
            reply_safely(message, format_exact_source_answer(exact_source_answer))
            return
        exact_source_answer_context = (
            format_exact_source_answer(exact_source_answer)
            if exact_source_answer and exact_source_answer.get("status") == "supported"
            and is_verbal_question
            and not unresolved_verbal_paragraph_context
            else None
        )
        # Keep the old database-only shortcut for quantitative answers unchanged.
        if (
            exact_source_answer
            and exact_source_answer.get("status") == "supported"
            and not is_verbal_question
        ):
            response_text = normalize_math_output_for_telegram(
                fix_bidi(format_exact_source_answer(exact_source_answer))
            )
            sent_message = reply_safely(message, response_text)
            answer_id = persist_answer_message(
                message,
                sent_message,
                search_text,
                response_text,
                exact_source_rows,
                model_used="database-direct",
            )
            attach_answer_feedback(sent_message, answer_id)
            return

        knowledge = (
            search_source_knowledge(supabase, search_text)
            if question_kind.get("category") != "verbal"
            and not analogy_evidence
            and should_retrieve_quantitative_knowledge(search_text, similar)
            else []
        )
        if knowledge:
            print(
                "Text quantitative knowledge retrieval: "
                f"{len(knowledge)} rules/examples; ids="
                f"{[row.get('record_id') for row in knowledge]}."
            )
        exact_ids_for_context = {
            row.get("id") for row in exact_source_rows if row.get("id") is not None
        }
        source_context_rows = (
            list(exact_source_rows[:3])
            + [
                row for row in similar
                if row.get("id") not in exact_ids_for_context
            ]
            + knowledge
        )
        source_image_rows = (
            analogy_evidence.get("exact_rows", [])
            if analogy_evidence
            else (exact_source_rows or similar)
        )
        source_images = load_source_images(
            supabase,
            source_image_rows,
            max_images=2 if has_conflicting_source_answers(source_image_rows) else 1,
        )
        response_text = ask_gemini(
            user_prompt,
            similar_questions=source_context_rows,
            source_images=source_images,
            verbal_evidence_context=verbal_evidence_context_for_response,
            verbal_evidence=verbal_evidence_for_response,
            question_text_for_classification=search_text,
            question_kind=question_kind,
            same_type_examples=similar,
            exact_source_answer_context=exact_source_answer_context,
        )
        if is_verbal_question:
            if (
                exact_source_answer
                and exact_source_answer.get("status") == "supported"
            ):
                guarded_response = guard_exact_source_answer_consistency(
                    response_text,
                    exact_source_answer,
                )
                if guarded_response != response_text:
                    print(
                        "Verbal exact-source consistency guard: model choice disagreed "
                        "with the current-option label; used the mapped source answer."
                    )
                    response_text = guarded_response

            section_metadata = None
            if should_attach_verbal_section_metadata(question_kind):
                section_metadata = resolve_exact_verbal_section(
                    search_text,
                    resolver_rows,
                )
            if section_metadata:
                section_line = (
                    "القسم في المصدر: "
                    + section_metadata["section_name"]
                    + f" (رقم {section_metadata['section_number']})"
                )
                if section_line not in response_text:
                    response_text += "\n\n" + section_line

            verbal_subcategory_labels = {
                "analogy": "التناظر اللفظي",
                "sentence_completion": "إكمال الجمل",
                "contextual_error": "الخطأ السياقي",
                "odd_one_out": "المفردة الشاذة",
                "reading_comprehension": "استيعاب المقروء",
                "vocabulary_candidate": "معاني الكلمات والمفردات",
            }
            subcategory = question_kind.get("subcategory")
            subcategory_label = verbal_subcategory_labels.get(subcategory)
            if subcategory_label and question_kind.get("confidence") in {"high", "medium"}:
                type_line = "نوع السؤال: " + subcategory_label
                if type_line not in response_text:
                    response_text += "\n\n" + type_line
        sent_message = reply_safely(message, response_text)
        answer_id = persist_answer_message(
            message,
            sent_message,
            search_text,
            response_text,
            source_context_rows,
            model_used=GEMINI_MODEL,
        )
        attach_answer_feedback(sent_message, answer_id)
    except Exception as exc:
        print("Text Error:", type(exc).__name__)
        reply_safely(message, "عذراً، حدث خطأ في معالجة النص.")


@bot.callback_query_handler(func=lambda call: str(call.data or "").startswith("fb:"))
def handle_answer_feedback(call):
    """Record user feedback only while the feedback feature is enabled."""
    if not ENABLE_ANSWER_FEEDBACK:
        bot.answer_callback_query(call.id, "ميزة التقييم غير مفعلة حاليًا.")
        return
    try:
        parts = str(call.data or "").split(":")
        if len(parts) != 3:
            bot.answer_callback_query(call.id, "تعذر قراءة التقييم.")
            return
        _, answer_id, rating = parts
        if rating not in {"correct", "incorrect", "needs_clarification"}:
            bot.answer_callback_query(call.id, "نوع التقييم غير صالح.")
            return

        chat = getattr(call.message, "chat", None)
        user = getattr(call, "from_user", None)
        chat_username = str(
            getattr(chat, "username", "") or ""
        ).lstrip("@").casefold()
        if (
            chat is None
            or user is None
            or chat_username not in {name.casefold() for name in ALLOWED_GROUP_USERNAMES}
        ):
            bot.answer_callback_query(call.id, "التقييم متاح داخل مجموعة البوت فقط.")
            return

        answer_response = (
            supabase.table("answer_messages")
            .select("id,telegram_chat_id")
            .eq("id", answer_id)
            .eq("telegram_chat_id", int(chat.id))
            .limit(1)
            .execute()
        )
        answer_rows = getattr(answer_response, "data", None)
        if not isinstance(answer_rows, list) or not answer_rows:
            bot.answer_callback_query(call.id, "انتهت صلاحية سجل الإجابة.")
            return

        supabase.table("answer_feedback").insert({
            "answer_id": answer_id,
            "telegram_chat_id": int(chat.id),
            "telegram_user_id": int(user.id),
            "rating": rating,
            "feedback_prompt_message_id": int(call.message.message_id),
        }).execute()
        labels = {
            "correct": "شكرًا، سُجل أن الإجابة صحيحة.",
            "incorrect": "شكرًا، أُضيفت الإجابة إلى قائمة المراجعة.",
            "needs_clarification": "شكرًا، سُجل طلب التوضيح للمراجعة.",
        }
        bot.answer_callback_query(call.id, labels[rating])
    except Exception as exc:
        error_code = getattr(exc, "code", None)
        if str(error_code) == "23505":
            bot.answer_callback_query(call.id, "سبق تسجيل تقييمك لهذه الإجابة.")
        else:
            print("Answer feedback persistence failed:", type(exc).__name__)
            bot.answer_callback_query(call.id, "تعذر حفظ التقييم الآن.")


@app.route(f"/{WEBHOOK_SECRET}", methods=['POST'])
def webhook():
    supplied_secret = request.headers.get(
        "X-Telegram-Bot-Api-Secret-Token", ""
    )
    if not verify_webhook_secret(supplied_secret, WEBHOOK_SECRET):
        return "Unauthorized", 401
    if not request.is_json:
        return "Expected application/json", 415

    raw_update = request.get_data(as_text=True)
    try:
        update = telebot.types.Update.de_json(raw_update)
    except Exception as exc:
        print("Invalid Telegram webhook payload:", type(exc).__name__)
        return "Invalid update", 400

    if update is None:
        return "Invalid update", 400

    bot.process_new_updates([update])
    return "", 200


@app.route('/health')
def health():
    return 'OK', 200


def configure_telegram_webhook():
    """Register Telegram in the background so HTTP health checks can start immediately."""
    global BOT_ID, BOT_USERNAME
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            me = bot.get_me()
            BOT_ID = me.id
            BOT_USERNAME = (me.username or BOT_USERNAME).lstrip("@")
            if not BOT_USERNAME:
                raise RuntimeError("Telegram bot username could not be determined")

            # set_webhook replaces the existing URL; removing it first creates
            # an unnecessary delivery gap if Telegram is slow or unreachable.
            webhook_ready = bot.set_webhook(
                url=f"{RENDER_URL}/{WEBHOOK_SECRET}",
                secret_token=WEBHOOK_SECRET,
                max_connections=4,
                allowed_updates=["message", "callback_query"],
            )
            if not webhook_ready:
                raise RuntimeError("Telegram webhook registration failed")

            print(
                f"Telegram webhook configured securely for @{BOT_USERNAME} "
                "with four concurrent connections."
            )
            return
        except Exception as exc:
            print(
                f"Telegram webhook setup attempt {attempt}/{max_attempts} failed:",
                telegram_error_summary(exc),
            )
            if attempt < max_attempts:
                time.sleep(5)


if __name__ == "__main__":
    if RENDER_URL:
        threading.Thread(
            target=configure_telegram_webhook,
            name="telegram-webhook-setup",
            daemon=True,
        ).start()
    # Bind the HTTP port immediately; Telegram API availability is independent.
    serve(app, host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
