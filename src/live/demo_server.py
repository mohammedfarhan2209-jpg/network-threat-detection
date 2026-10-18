"""
demo_server.py
===============
A minimal local "victim" web server used only as the destination for the
live traffic demo. It exists purely so the traffic generator has something
real to talk to over loopback (127.0.0.1) — genuine TCP connections, genuine
HTTP requests/responses, genuine timings and byte counts — rather than
faking network activity outright.

Safety
------
This server binds to 127.0.0.1 ONLY (never 0.0.0.0) and is intended for
isolated, local demonstration purposes. It performs no real authentication,
stores no real data, and the "attack" traffic aimed at it by
`traffic_generator.py` is confined to this same loopback server.

Routes
------
GET  /                A trivial homepage (stand-in for normal browsing).
GET  /api/resource     A small JSON resource (stand-in for normal API calls).
POST /login             A fake login endpoint (never grants real access) used
                         as the target for the brute-force simulation.
GET  /search?q=...       Echoes a query parameter, used as the target for the
                         web-attack (XSS/SQLi-pattern payload) simulation.
GET  /health             Liveness check used by the live engine to confirm
                         the server is up before generating traffic.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from flask import Flask, jsonify, request
from werkzeug.serving import make_server

from src.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5001


def create_app() -> Flask:
    app = Flask(__name__)
    # Silence Flask/Werkzeug's per-request access log; the live engine logs
    # what matters (classified flows), and verbose HTTP logs just add noise
    # during a live demo.
    import logging as _logging

    _logging.getLogger("werkzeug").setLevel(_logging.ERROR)

    @app.get("/health")
    def health():
        return jsonify(status="ok"), 200

    @app.get("/")
    def home():
        return (
            "<html><body><h1>ThreatScope Demo Target</h1>"
            "<p>This is a local loopback-only server used to generate "
            "genuine traffic for the live threat-detection demo.</p>"
            "</body></html>",
            200,
        )

    @app.get("/api/resource")
    def api_resource():
        return jsonify(id=1, name="sample-resource", value=42), 200

    @app.post("/login")
    def login():
        # Intentionally never succeeds — this endpoint exists only to be
        # hammered by the brute-force traffic simulator.
        _ = request.form.get("username"), request.form.get("password")
        return jsonify(error="invalid credentials"), 401

    @app.get("/search")
    def search():
        query = request.args.get("q", "")
        # Echo back harmlessly; no templating/SQL is involved, so this is
        # not an actual vulnerable endpoint — it exists only to receive
        # web-attack-shaped payloads for the demo.
        return jsonify(query_length=len(query)), 200

    return app


class DemoServerThread(threading.Thread):
    """Runs the Flask demo server in a background daemon thread with a
    clean `shutdown()` path, so the Streamlit dashboard can start/stop it
    on demand without leaving orphaned processes."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        super().__init__(daemon=True, name="DemoServerThread")
        self.host = host
        self.port = port
        self._server = make_server(host, port, create_app(), threaded=True)
        self._ctx = self._server.app.app_context()
        self._ctx.push()

    def run(self) -> None:
        logger.info("Demo server listening on http://%s:%d (loopback only)", self.host, self.port)
        self._server.serve_forever()

    def shutdown(self) -> None:
        logger.info("Shutting down demo server...")
        self._server.shutdown()


_server_thread: Optional[DemoServerThread] = None
_lock = threading.Lock()


def start_demo_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> DemoServerThread:
    """Idempotently start the demo server in a background thread and wait
    until it responds to /health before returning."""
    global _server_thread
    with _lock:
        if _server_thread is not None and _server_thread.is_alive():
            return _server_thread

        _server_thread = DemoServerThread(host=host, port=port)
        _server_thread.start()

    import urllib.error
    import urllib.request

    deadline = time.time() + 5.0
    url = f"http://{host}:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    logger.info("Demo server is up.")
                    return _server_thread
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.1)
    raise RuntimeError(f"Demo server did not become ready at {url} within 5 seconds.")


def stop_demo_server() -> None:
    global _server_thread
    with _lock:
        if _server_thread is not None and _server_thread.is_alive():
            _server_thread.shutdown()
        _server_thread = None


def is_running() -> bool:
    return _server_thread is not None and _server_thread.is_alive()


if __name__ == "__main__":
    # Allows running the demo server standalone: `python -m src.live.demo_server`
    thread = start_demo_server()
    print(f"Demo server running at http://{thread.host}:{thread.port} — Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_demo_server()
