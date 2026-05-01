from __future__ import annotations

import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from kan_engine import ARTIFACT_ROOT, ROOT, train_artifact, validate_expression

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
TRAIN_LOCK = threading.Lock()


def update_job(job_id: str, **values: object) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(values)


def run_training(job_id: str, expression: str, label: str) -> None:
    try:
        update_job(job_id, status="queued", message="Waiting for the local pykan trainer.")
        with TRAIN_LOCK:
            update_job(job_id, status="running", message="Training coarse 5-neuron KAN.")

            def on_update(payload: dict) -> None:
                stages = payload.get("stages", [])
                message = f"Completed {len(stages)} / 4 training stages."
                update_job(job_id, payload=payload, message=message)

            payload = train_artifact(
                expression,
                label=label,
                out_dir=ARTIFACT_ROOT / "runs" / job_id,
                train_num=700,
                test_num=700,
                on_update=on_update,
            )
            update_job(job_id, status="done", message="Training complete.", payload=payload)
    except Exception as exc:
        update_job(job_id, status="error", message=str(exc), error=f"{exc.__class__.__name__}: {exc}")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, format: str, *args) -> None:
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {format % args}")

    def send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        if route != "/api/train":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            request = json.loads(body.decode("utf-8"))
            expression = validate_expression(str(request.get("expression", "")))
            label = str(request.get("label") or "Custom function")[:80]
        except Exception as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        job_id = uuid.uuid4().hex[:12]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "id": job_id,
                "status": "created",
                "message": "Training job created.",
                "expression": expression,
                "payload": None,
                "error": None,
            }
        thread = threading.Thread(target=run_training, args=(job_id, expression, label), daemon=True)
        thread.start()
        self.send_json(HTTPStatus.ACCEPTED, JOBS[job_id])

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route.startswith("/api/jobs/"):
            job_id = Path(route).name
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown training job."})
                return
            self.send_json(HTTPStatus.OK, job)
            return
        super().do_GET()


def main() -> None:
    port = int(os.environ.get("PORT", "8766"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("KAN Evidence demo server")
    print(f"Open http://127.0.0.1:{port}/index.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
