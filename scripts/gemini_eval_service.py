"""Temporary Render wrapper for a manually triggered, read-only evaluation.

The service never starts Gemini work during boot or on health checks. A single
run can be started only through POST /run with a private trigger token. Results
and errors remain in private Render logs; no evaluation output is exposed over HTTP.
"""
from __future__ import annotations

import hmac
import os
import sys
import threading
from pathlib import Path

import requests
from flask import Flask, jsonify, request
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

app = Flask(__name__)
finished = threading.Event()
finished.set()
state_lock = threading.Lock()
run_state = {
    "started": False,
    "status": "idle",
    "exit_code": None,
    "error_type": None,
}


def select_evaluation_runner(mode: str | None = None):
    selected = (mode or os.environ.get("EVALUATION_MODE", "multiple_choice")).strip().lower()
    if selected == "multiple_choice":
        from scripts.gemini_live_eval import main as runner
        return runner
    if selected == "open_answer":
        from scripts.gemini_open_answer_eval import main as runner
        return runner
    raise ValueError("Unsupported evaluation mode")


def run_evaluation():
    return int(select_evaluation_runner()())


@app.get("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.post("/run")
def start_evaluation():
    expected_token = os.environ.get("EVALUATION_TRIGGER_TOKEN", "").strip()
    supplied_token = request.headers.get("X-Evaluation-Trigger-Token", "")
    if not expected_token or not supplied_token or not hmac.compare_digest(
        supplied_token, expected_token
    ):
        # Do not reveal whether a trigger token is configured.
        return "", 404

    with state_lock:
        if run_state["started"]:
            return jsonify({"status": run_state["status"]}), 409

        run_state["started"] = True
        run_state["status"] = "running"
        run_state["exit_code"] = None
        run_state["error_type"] = None
        finished.clear()

        evaluation_thread = threading.Thread(
            target=run_once,
            name="gemini-live-evaluation",
            daemon=True,
        )
        evaluation_thread.start()

        keepalive_thread = threading.Thread(
            target=keep_service_awake,
            args=(os.environ.get("RENDER_EXTERNAL_URL", ""),),
            name="evaluation-keepalive",
            daemon=True,
        )
        keepalive_thread.start()

    return jsonify({"status": "started"}), 202


def run_once():
    exit_code = None
    error_type = None
    try:
        exit_code = int(run_evaluation())
        print(f"LIVE_EVALUATION_FINISHED exit_code={exit_code}", flush=True)
    except Exception as exc:
        error_type = type(exc).__name__
        print(f"LIVE_EVALUATION_CRASH type={error_type}", flush=True)
    finally:
        with state_lock:
            run_state["exit_code"] = exit_code
            run_state["error_type"] = error_type
            run_state["status"] = (
                "completed" if exit_code == 0 and error_type is None else "failed"
            )
        finished.set()


def keep_service_awake(server_url: str):
    """Keep the free web instance awake only while an authorized run is active."""
    while not finished.wait(7 * 60):
        if not server_url:
            continue
        try:
            response = requests.get(
                server_url.rstrip("/") + "/health",
                timeout=10,
                headers={"User-Agent": "qudrat-live-eval-keepalive/1.0"},
            )
            response.raise_for_status()
            print("Evaluation keepalive: healthy", flush=True)
        except Exception as exc:
            print(
                f"Evaluation keepalive failed ({type(exc).__name__})",
                flush=True,
            )


def main():
    port = int(os.environ.get("PORT", "10000"))
    server = make_server("0.0.0.0", port, app, threaded=True)
    print(
        "Temporary evaluation service is ready; no live run will start automatically.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
