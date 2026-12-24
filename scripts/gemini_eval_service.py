"""Temporary Render web wrapper for the read-only Gemini evaluation.

The only public route is /health. Test results and any errors are written to
private Render service logs, not exposed over HTTP.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import requests
from flask import Flask
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gemini_live_eval import main as run_evaluation  # noqa: E402

app = Flask(__name__)
finished = threading.Event()


@app.get("/health")
def health():
    return "OK", 200


def run_once():
    try:
        code = run_evaluation()
        print(f"LIVE_EVALUATION_FINISHED exit_code={code}", flush=True)
    except Exception as exc:
        print(
            f"LIVE_EVALUATION_CRASH type={type(exc).__name__}",
            flush=True,
        )
    finally:
        finished.set()


def keep_service_awake(server_url: str):
    """Keep the free web instance alive only while the evaluation is running."""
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
    server_thread = threading.Thread(
        target=server.serve_forever,
        name="health-server",
        daemon=True,
    )
    evaluation_thread = threading.Thread(
        target=run_once,
        name="gemini-live-evaluation",
        daemon=True,
    )
    keepalive_thread = threading.Thread(
        target=keep_service_awake,
        args=(os.environ.get("RENDER_EXTERNAL_URL", ""),),
        name="evaluation-keepalive",
        daemon=True,
    )

    server_thread.start()
    print("Temporary evaluation health endpoint is ready.", flush=True)
    evaluation_thread.start()
    keepalive_thread.start()

    try:
        while not finished.wait(2):
            pass
        # Keep /health available until we inspect private logs and suspend
        # this temporary service from the Render control plane.
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
