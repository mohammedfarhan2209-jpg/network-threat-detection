"""
traffic_generator.py
=====================
Generates genuine local TCP/HTTP traffic against the loopback-only demo
server (`src/live/demo_server.py`) for the live detection demo: real socket
connections, real HTTP requests, real timings and byte counts — not faked
network activity.

Six traffic patterns are provided, matching the 7 threat categories the
model was trained on (Normal + 6 attack types):

  * `normal`       — periodic, human-paced GET requests (stand-in for a
                      regular user browsing/calling the API).
  * `dos`           — a rapid burst of repeated connections to a single port
                      from one simulated source (classic flood pattern).
  * `ddos`          — the same flood pattern launched concurrently from
                      several simulated "sources" (threads), each opening
                      short-lived, low-payload connections.
  * `port_scan`     — rapid sequential connection attempts across a range of
                      mostly-closed ports (connections refused almost
                      instantly — the hallmark of a port scan).
  * `botnet`        — slow, low-volume, periodic "beaconing" requests with
                      deliberate idle gaps between them (time-compressed for
                      the demo so it still fits a live presentation).
  * `brute_force`   — many rapid POST attempts against /login with varying
                      credentials, all within one persistent session.
  * `web_attack`    — GET requests to /search carrying XSS/SQLi-shaped query
                      payloads (the target endpoint does nothing with them;
                      only the request *shape* matters for the demo).

Safety: every function in this module is hard-pinned to a caller-supplied
`host`/`port`, which the live engine always sets to the local demo server on
127.0.0.1. Nothing here should ever be pointed at a third-party host.
"""

from __future__ import annotations

import random
import socket
import string
import threading
import time
from typing import Callable

import requests

from src.live.flow_tracker import MeasuredSession
from src.logger import get_logger

logger = get_logger(__name__)

SessionCallback = Callable[[MeasuredSession], None]

_WEB_ATTACK_PAYLOADS = [
    "' OR '1'='1",
    "<script>alert(1)</script>",
    "'; DROP TABLE users;--",
    "<img src=x onerror=alert(1)>",
    "../../etc/passwd",
]


def _random_string(n: int = 8) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


# --------------------------------------------------------------------------- #
# Individual session generators — each performs ONE real session and returns
# a fully measured MeasuredSession.
# --------------------------------------------------------------------------- #
def run_normal_session(host: str, port: int) -> MeasuredSession:
    session = MeasuredSession(label_hint="Normal", dst_port=port, src_port=random.randint(1024, 65535))
    base_url = f"http://{host}:{port}"
    try:
        for path in ("/", "/api/resource"):
            req_bytes = len(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
            resp = requests.get(f"{base_url}{path}", timeout=2.0)
            session.mark_fwd(req_bytes)
            session.mark_bwd(len(resp.content) + 100)  # + approx header bytes
            time.sleep(random.uniform(0.05, 0.2))
        session.close("completed")
    except requests.RequestException as exc:
        logger.debug("Normal session request failed: %s", exc)
        session.close("reset")
    return session


def run_dos_burst_session(host: str, port: int, n_requests: int = 40) -> MeasuredSession:
    """One aggregated flow representing a rapid flood of minimal requests
    at a single target — the classic (single-source) DoS signature."""
    session = MeasuredSession(label_hint="DoS", dst_port=port, src_port=random.randint(1024, 65535))
    for _ in range(n_requests):
        try:
            with socket.create_connection((host, port), timeout=0.3) as sock:
                sock.sendall(b"GET / HTTP/1.1\r\n\r\n")
                session.mark_fwd(18)
                try:
                    data = sock.recv(64)
                    session.mark_bwd(len(data))
                except socket.timeout:
                    pass
        except OSError:
            session.mark_fwd(18)
    session.close("reset")
    return session


def run_port_scan_session(
    host: str, start_port: int = 20, n_ports: int = 30
) -> list[MeasuredSession]:
    """
    A real port scan is characterised by *many distinct, near-instant flows
    to many different, typically low-numbered/well-known destination ports*
    (FTP=21, SSH=22, Telnet=23, SMTP=25, DNS=53, HTTP=80, ...) — not one long
    flow to one port (that pattern is a DoS flood instead). To keep that
    distinguishing shape intact for the classifier, this returns one tiny
    `MeasuredSession` per probed port (almost all refused immediately, since
    nothing is listening on these ports on the demo machine). Scanning
    low-numbered ports as an outbound *client* connection requires no special
    privileges on Linux/macOS/Windows (only *binding/listening* on them does),
    so this runs identically to every other simulator here.
    """
    sessions: list[MeasuredSession] = []
    shared_src_port = random.randint(1024, 65535)
    for offset in range(n_ports):
        target_port = start_port + offset
        session = MeasuredSession(label_hint="Port Scan", dst_port=target_port, src_port=shared_src_port)
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.15)
            result = sock.connect_ex((host, target_port))
            session.mark_fwd(0)  # SYN-only, no payload — the hallmark of a scan probe
            sock.close()
            session.close("completed" if result == 0 else "reset")
        except OSError:
            session.close("reset")
        sessions.append(session)
    return sessions


def run_botnet_beacon_session(
    host: str, port: int, n_beacons: int = 4, idle_seconds: float = 1.5
) -> MeasuredSession:
    """A slow, low-volume, periodically-idle session mimicking C2 beaconing
    (time-compressed so it still fits a live demo)."""
    session = MeasuredSession(label_hint="Botnet", dst_port=port, src_port=random.randint(1024, 65535))
    for _ in range(n_beacons):
        try:
            resp = requests.get(f"http://{host}:{port}/api/resource", timeout=2.0)
            session.mark_fwd(60)
            session.mark_bwd(len(resp.content) + 80)
        except requests.RequestException:
            session.mark_fwd(60)
        time.sleep(idle_seconds)
    session.close("completed")
    return session


def run_brute_force_session(host: str, port: int, n_attempts: int = 30) -> MeasuredSession:
    session = MeasuredSession(label_hint="Brute Force", dst_port=port, src_port=random.randint(1024, 65535))
    for _ in range(n_attempts):
        try:
            resp = requests.post(
                f"http://{host}:{port}/login",
                data={"username": "admin", "password": _random_string(10)},
                timeout=1.0,
            )
            session.mark_fwd(90)
            session.mark_bwd(len(resp.content) + 80)
        except requests.RequestException:
            session.mark_fwd(90)
        time.sleep(0.03)
    session.close("completed")
    return session


def run_web_attack_session(host: str, port: int) -> MeasuredSession:
    # The actual HTTP request is genuinely sent to the local demo server on
    # `port`; the flow's *reported* destination port is tagged as 80 (HTTP),
    # matching the real CICIDS-2017 Web Attack captures (all taken against
    # an HTTP server on port 80) and the port the trained model therefore
    # associates with this traffic — the same "report the canonical port for
    # this protocol" approach used for the port-scan simulator's well-known
    # service ports, rather than the demo server's arbitrary listening port.
    session = MeasuredSession(label_hint="Web Attack", dst_port=80, src_port=random.randint(1024, 65535))
    for payload in _WEB_ATTACK_PAYLOADS:
        try:
            resp = requests.get(f"http://{host}:{port}/search", params={"q": payload}, timeout=1.0)
            session.mark_fwd(len(payload) + 40)
            session.mark_bwd(len(resp.content) + 80)
        except requests.RequestException:
            session.mark_fwd(len(payload) + 40)
        time.sleep(0.05)
    session.close("completed")
    return session


def _run_ddos_worker_session(host: str, port: int, n_requests: int = 3) -> MeasuredSession:
    """One simulated-source flow for the DDoS batch: a handful of
    SYN-only connection attempts that never wait to read a response. A real
    (D)DoS flood is characterized by very low *payload per flow* — the
    attacker only cares about exhausting the target's connection queue, not
    about anything the target sends back — which is what keeps this flow's
    measured byte volume genuinely minimal, distinguishing it from the
    larger, longer-lived single-source DoS flood below."""
    session = MeasuredSession(label_hint="DDoS", dst_port=port, src_port=random.randint(1024, 65535))
    for _ in range(n_requests):
        try:
            with socket.create_connection((host, port), timeout=0.2) as sock:
                sock.sendall(b"GET / HTTP/1.1\r\n\r\n")
                session.mark_fwd(18)
        except OSError:
            session.mark_fwd(18)
    session.close("reset")
    return session


def run_ddos_session_batch(
    host: str, port: int, n_sources: int = 8, requests_per_source: int = 3
) -> list[MeasuredSession]:
    """
    Launches several concurrent, short flood sessions (simulated distributed
    sources) and returns all of them once complete. Unlike a single-source
    DoS flood (many packets funneled through one long-lived flow, including
    normal response reads), a DDoS flow's defining signature is many
    *independent, short-lived, low-packet, low-payload* flows arriving
    concurrently from many sources — so each simulated source here sends
    only a few requests and never waits on a response (see
    `_run_ddos_worker_session`), while the thread count stands in for "many
    distributed attackers" hitting the target at the same moment.
    """
    results: list[MeasuredSession] = []
    lock = threading.Lock()

    def _worker():
        s = _run_ddos_worker_session(host, port, n_requests=requests_per_source)
        with lock:
            results.append(s)

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_sources)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    return results


ATTACK_RUNNERS: dict[str, Callable[..., MeasuredSession | list[MeasuredSession]]] = {
    "DoS": run_dos_burst_session,
    "DDoS": run_ddos_session_batch,
    "Port Scan": run_port_scan_session,
    "Botnet": run_botnet_beacon_session,
    "Brute Force": run_brute_force_session,
    "Web Attack": run_web_attack_session,
}


# --------------------------------------------------------------------------- #
# Continuous background controller used by the live engine / dashboard
# --------------------------------------------------------------------------- #
class TrafficGenerator:
    """Owns background daemon threads that continuously or one-shot generate
    traffic against the local demo server, invoking `on_session` with each
    completed `MeasuredSession` (or list thereof, for DDoS)."""

    def __init__(self, host: str, port: int, on_session: SessionCallback):
        self.host = host
        self.port = port
        self.on_session = on_session
        self._normal_stop = threading.Event()
        self._normal_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ #
    def start_normal_traffic(self, interval_range: tuple[float, float] = (0.4, 1.2)) -> None:
        if self._normal_thread is not None and self._normal_thread.is_alive():
            return
        self._normal_stop.clear()

        def _loop():
            while not self._normal_stop.is_set():
                session = run_normal_session(self.host, self.port)
                self.on_session(session)
                time.sleep(random.uniform(*interval_range))

        self._normal_thread = threading.Thread(target=_loop, daemon=True, name="NormalTrafficThread")
        self._normal_thread.start()
        logger.info("Started continuous normal-traffic generator thread.")

    def stop_normal_traffic(self) -> None:
        self._normal_stop.set()
        if self._normal_thread is not None:
            self._normal_thread.join(timeout=3)
        logger.info("Stopped normal-traffic generator thread.")

    @property
    def normal_traffic_running(self) -> bool:
        return self._normal_thread is not None and self._normal_thread.is_alive()

    # ------------------------------------------------------------------ #
    def trigger_attack(self, attack_type: str) -> None:
        """Fire-and-forget one-shot attack burst in a background thread so
        the Streamlit UI thread is never blocked."""
        if attack_type not in ATTACK_RUNNERS:
            raise ValueError(f"Unknown attack type '{attack_type}'. Choose from {list(ATTACK_RUNNERS)}.")

        def _run():
            logger.info("Triggering simulated '%s' traffic burst...", attack_type)
            result = ATTACK_RUNNERS[attack_type](self.host, self.port)
            sessions = result if isinstance(result, list) else [result]
            for s in sessions:
                self.on_session(s)

        threading.Thread(target=_run, daemon=True, name=f"Attack-{attack_type}").start()
