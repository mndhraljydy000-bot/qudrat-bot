"""Private Render-side Telegram end-to-end test runner.

This service uses a dedicated QA bot token and communicates with the production
bot only through the existing approved Telegram test group. Test payloads are
provided as private Render environment variables, never committed to GitHub.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from typing import Any

import requests
from flask import Flask
from waitress import serve


TOKEN = str(os.environ.get("TELEGRAM_QA_BOT_TOKEN", "")).strip()
TARGET_BOT = str(os.environ.get("TELEGRAM_QA_TARGET_BOT", "QudratHelpr_bot")).strip().lstrip("@")
GROUP = str(os.environ.get("TELEGRAM_QA_GROUP", "m0m0mpoq")).strip().lstrip("@")
BATCH_ID = str(os.environ.get("TELEGRAM_QA_BATCH_ID", "")).strip()
CASES_RAW = str(os.environ.get("TELEGRAM_QA_CASES_JSON", "")).strip()
API_BASE = f"https://api.telegram.org/bot{TOKEN}" if TOKEN else ""
MAX_CASES = 5
REPLY_TIMEOUT_SECONDS = 75

app = Flask(__name__)
_run_lock = threading.Lock()
_batch_started = False
_update_offset = 0
_TELEGRAM_STATUS: dict[str, Any] = {
    "identity": "not_checked",
    "bot_to_bot_mode": "not_checked",
    "error_type": None,
}


class TelegramAPIError(RuntimeError):
    pass


def telegram_api(
    method: str,
    data: dict[str, Any],
    timeout: int = 20,
    files: dict[str, tuple[str, bytes, str]] | None = None,
) -> Any:
    if not TOKEN:
        raise TelegramAPIError("TELEGRAM_QA_BOT_TOKEN is not configured")
    try:
        response = requests.post(
            f"{API_BASE}/{method}",
            data=data,
            files=files,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise TelegramAPIError(type(exc).__name__) from exc
    if not isinstance(payload, dict) or not payload.get("ok"):
        description = payload.get("description", "Telegram API returned an error") if isinstance(payload, dict) else "Invalid Telegram API response"
        raise TelegramAPIError(str(description)[:240])
    return payload.get("result")


def drain_old_updates() -> int:
    """Discard old QA-bot updates so an earlier reply cannot satisfy a new case."""
    offset = 0
    for _ in range(5):
        updates = telegram_api(
            "getUpdates",
            {"offset": offset, "limit": 100, "timeout": 0},
            timeout=12,
        ) or []
        if not updates:
            break
        offset = max(int(item.get("update_id", 0)) for item in updates) + 1
    return offset


def find_reply(expected_message_id: int, timeout_seconds: int = REPLY_TIMEOUT_SECONDS) -> dict[str, Any] | None:
    global _update_offset
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        remaining = max(1, int(deadline - time.monotonic()))
        updates = telegram_api(
            "getUpdates",
            {
                "offset": _update_offset,
                "limit": 100,
                "timeout": min(10, remaining),
            },
            timeout=min(20, remaining + 5),
        ) or []
        for update in updates:
            _update_offset = max(_update_offset, int(update.get("update_id", 0)) + 1)
            message = update.get("message") or update.get("channel_post")
            if not isinstance(message, dict):
                continue
            chat = message.get("chat") or {}
            sender = message.get("from") or {}
            replied_to = message.get("reply_to_message") or {}
            chat_username = str(chat.get("username") or "").lstrip("@").casefold()
            sender_username = str(sender.get("username") or "").lstrip("@").casefold()
            if (
                chat_username == GROUP.casefold()
                and sender_username == TARGET_BOT.casefold()
                and int(replied_to.get("message_id", -1)) == expected_message_id
            ):
                return message
    return None


def run_one_case(case: dict[str, Any]) -> dict[str, Any]:
    case_id = str(case.get("id") or "unnamed")[:80]
    question = str(case.get("text") or "").strip()
    photo_url = str(case.get("photo_url") or "").strip()
    inline_photo_base64 = str(case.get("photo_base64") or "").strip()
    photo_env_var = str(case.get("photo_env_var") or "").strip()
    caption = str(case.get("caption") or question).strip()
    input_count = sum(
        bool(value)
        for value in (question, photo_url, inline_photo_base64, photo_env_var)
    )
    if input_count != 1:
        raise ValueError(
            f"case {case_id}: provide exactly one of text, photo_url, photo_base64, or photo_env_var"
        )
    photo_base64 = inline_photo_base64
    if photo_env_var:
        if (
            not photo_env_var.startswith("TELEGRAM_QA_PHOTO_")
            or not photo_env_var.replace("_", "").isalnum()
        ):
            raise ValueError(
                f"case {case_id}: photo_env_var must use the TELEGRAM_QA_PHOTO_ prefix"
            )
        photo_base64 = str(os.environ.get(photo_env_var) or "").strip()
        if not photo_base64:
            raise ValueError(f"case {case_id}: the configured photo environment variable is empty")

    command = f"/ask@{TARGET_BOT}"
    started = time.monotonic()
    photo_metadata: dict[str, Any] = {}
    if photo_base64:
        mime_type = str(case.get("mime_type") or "image/png").strip().lower()
        signatures = {
            "image/png": b"\x89PNG\r\n\x1a\n",
            "image/jpeg": b"\xff\xd8\xff",
        }
        if mime_type not in signatures:
            raise ValueError(f"case {case_id}: mime_type must be image/png or image/jpeg")
        try:
            image_bytes = base64.b64decode(photo_base64, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"case {case_id}: photo_base64 is not valid base64") from exc
        if not image_bytes or len(image_bytes) > 10 * 1024 * 1024:
            raise ValueError(f"case {case_id}: image must be between 1 byte and 10 MiB")
        if not image_bytes.startswith(signatures[mime_type]):
            raise ValueError(f"case {case_id}: image bytes do not match mime_type")
        filename = str(case.get("filename") or f"{case_id}.png").strip()
        filename = filename.replace("/", "_").replace("\\", "_")[:100] or "qa-image.png"
        photo_sha256 = hashlib.sha256(image_bytes).hexdigest()
        expected_sha256 = str(case.get("expected_sha256") or "").strip().lower()
        if expected_sha256 and photo_sha256 != expected_sha256:
            raise ValueError(f"case {case_id}: uploaded photo SHA-256 does not match expected source")
        photo_metadata = {
            "photo_sha256": photo_sha256,
            "photo_size_bytes": len(image_bytes),
            "photo_mime_type": mime_type,
        }
        send_result = telegram_api(
            "sendPhoto",
            {
                "chat_id": f"@{GROUP}",
                "caption": f"{command} {caption}".strip(),
                "disable_notification": True,
            },
            timeout=60,
            files={
                "photo": (filename, image_bytes, mime_type),
            },
        )
    elif photo_url:
        if not photo_url.startswith("https://"):
            raise ValueError(f"case {case_id}: photo_url must use HTTPS")
        send_result = telegram_api(
            "sendPhoto",
            {
                "chat_id": f"@{GROUP}",
                "photo": photo_url,
                "caption": f"{command} {caption}".strip(),
            },
            timeout=30,
        )
    else:
        if len(question) > 3500:
            raise ValueError(f"case {case_id}: question is too long for a single Telegram message")
        send_result = telegram_api(
            "sendMessage",
            {
                "chat_id": f"@{GROUP}",
                "text": f"{command} {question}",
                "disable_notification": True,
            },
            timeout=30,
        )

    sent_message_id = int(send_result["message_id"])
    answer = find_reply(sent_message_id)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if answer is None:
        return {
            "case_id": case_id,
            "status": "timeout",
            "sent_message_id": sent_message_id,
            "elapsed_ms": elapsed_ms,
            **photo_metadata,
        }

    sender = answer.get("from") or {}
    reply_text = str(answer.get("text") or answer.get("caption") or "")
    return {
        "case_id": case_id,
        "status": "replied",
        "sent_message_id": sent_message_id,
        "answer_message_id": answer.get("message_id"),
        "answer_sender": sender.get("username"),
        "elapsed_ms": elapsed_ms,
        "answer": reply_text[:3500],
        **photo_metadata,
    }


def ensure_bot_to_bot_mode() -> None:
    """Verify the QA token and enable bot-to-bot communication for this sender."""
    global _TELEGRAM_STATUS
    try:
        identity = telegram_api("getMe", {})
        _TELEGRAM_STATUS["identity"] = str(identity.get("username") or "verified")
        result = telegram_api(
            "setMySettings",
            {"can_communicate_with_bots": "true"},
        )
        _TELEGRAM_STATUS["bot_to_bot_mode"] = (
            "enabled" if result is True else "unexpected_result"
        )
        print(
            "QA_BOT_TO_BOT_MODE "
            + json.dumps(
                {
                    "identity": _TELEGRAM_STATUS["identity"],
                    "status": _TELEGRAM_STATUS["bot_to_bot_mode"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except Exception as exc:
        _TELEGRAM_STATUS["bot_to_bot_mode"] = "error"
        _TELEGRAM_STATUS["error_type"] = type(exc).__name__
        print(
            "QA_BOT_TO_BOT_MODE_ERROR "
            + json.dumps(
                {"error_type": type(exc).__name__},
                ensure_ascii=False,
            ),
            flush=True,
        )


def run_configured_batch() -> None:
    global _batch_started, _update_offset
    with _run_lock:
        if _batch_started:
            return
        _batch_started = True

    if not BATCH_ID:
        print("QA_E2E_IDLE no batch configured")
        return
    if not TOKEN:
        print("QA_E2E_CONFIG_ERROR missing TELEGRAM_QA_BOT_TOKEN")
        return
    try:
        cases = json.loads(CASES_RAW)
        if not isinstance(cases, list) or not cases:
            raise ValueError("TELEGRAM_QA_CASES_JSON must be a non-empty JSON array")
        if len(cases) > MAX_CASES:
            raise ValueError(f"maximum {MAX_CASES} cases per batch")
        me = telegram_api("getMe", {})
        actual_username = str(me.get("username") or "").lstrip("@")
        print(
            "QA_E2E_START "
            + json.dumps(
                {
                    "batch_id": BATCH_ID,
                    "qa_bot": actual_username,
                    "target_bot": TARGET_BOT,
                    "group": GROUP,
                    "case_count": len(cases),
                },
                ensure_ascii=False,
            )
        )
        _update_offset = drain_old_updates()
        outcomes = []
        for index, case in enumerate(cases, start=1):
            if not isinstance(case, dict):
                outcome = {"case_id": f"case-{index}", "status": "invalid", "error": "case must be an object"}
            else:
                try:
                    outcome = run_one_case(case)
                except Exception as exc:
                    outcome = {
                        "case_id": str(case.get("id") or f"case-{index}")[:80],
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:240],
                    }
            outcomes.append(outcome)
            print("QA_E2E_RESULT " + json.dumps(outcome, ensure_ascii=False))
            if index < len(cases):
                time.sleep(2)

        summary = {
            "batch_id": BATCH_ID,
            "total": len(outcomes),
            "replied": sum(item.get("status") == "replied" for item in outcomes),
            "timeouts": sum(item.get("status") == "timeout" for item in outcomes),
            "errors": sum(item.get("status") in {"error", "invalid"} for item in outcomes),
        }
        print("QA_E2E_DONE " + json.dumps(summary, ensure_ascii=False))
    except Exception as exc:
        print(
            "QA_E2E_FATAL "
            + json.dumps(
                {"batch_id": BATCH_ID, "error_type": type(exc).__name__, "error": str(exc)[:240]},
                ensure_ascii=False,
            )
        )


@app.get("/health")
def health():
    return {
        "service": "ok",
        "telegram_bot": _TELEGRAM_STATUS["identity"],
        "bot_to_bot_mode": _TELEGRAM_STATUS["bot_to_bot_mode"],
        "error_type": _TELEGRAM_STATUS["error_type"],
    }, 200


if __name__ == "__main__":
    ensure_bot_to_bot_mode()
    if BATCH_ID:
        threading.Thread(
            target=run_configured_batch,
            name="telegram-e2e-batch",
            daemon=True,
        ).start()
    else:
        print("QA_E2E_IDLE no batch configured")
    serve(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "10000")),
        threads=2,
    )
