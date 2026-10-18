"""
live_engine.py
===============
Top-level orchestrator for the live traffic demo. Wires together:

    demo_server (real local target) -> traffic_generator (real local client
    traffic) -> flow_tracker (measured session -> CICIDS feature row) ->
    ThreatPredictor (the SAME trained Voting Ensemble used by the batch-CSV
    dashboard tab) -> a thread-safe live feed the Streamlit dashboard polls.

This is the single integration point the dashboard imports; it owns no
Streamlit-specific code, so it is independently testable from the command
line (see `if __name__ == "__main__"` at the bottom).
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import Optional

from src.exceptions import NetworkThreatDetectionError
from src.inference.predictor import ThreatPredictor
from src.live.demo_server import DEFAULT_HOST, DEFAULT_PORT, start_demo_server, stop_demo_server
from src.live.flow_tracker import MeasuredSession, session_to_dataframe_row
from src.live.traffic_generator import TrafficGenerator
from src.logger import get_logger

logger = get_logger(__name__, log_file="logs/live_demo.log")

THREAT_CATEGORIES_ORDER = [
    "Normal",
    "DoS",
    "DDoS",
    "Port Scan",
    "Botnet",
    "Brute Force",
    "Web Attack",
]


@dataclass
class FeedEntry:
    """One row of the live threat feed shown in the dashboard."""

    timestamp: float
    simulated_as: str  # the traffic pattern we *generated* (ground truth, for demo comparison)
    predicted: str  # what the trained model classified it as
    confidence: float
    is_threat: bool
    correct: bool  # predicted == simulated_as (only meaningful because we control the generator)
    duration_ms: float
    dst_port: int
    total_packets: int
    total_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


class LiveEngine:
    """Singleton-style orchestrator owning the demo server, the traffic
    generator, the loaded predictor, and the thread-safe live feed."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, max_feed: int = 500):
        self.host = host
        self.port = port
        self._predictor: Optional[ThreatPredictor] = None
        self._generator: Optional[TrafficGenerator] = None
        self._feed: deque[FeedEntry] = deque(maxlen=max_feed)
        self._lock = threading.Lock()
        self._category_counts: Counter = Counter()
        self._total_count = 0
        self._threat_count = 0
        self._server_started = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    @property
    def predictor_ready(self) -> bool:
        """Whether trained model artifacts exist, without raising."""
        try:
            if self._predictor is not None:
                return True
            self._predictor = ThreatPredictor()
            return True
        except NetworkThreatDetectionError:
            return False

    @property
    def server_running(self) -> bool:
        """Whether the local loopback-only demo target server is up."""
        return self._server_started

    def ensure_started(self) -> None:
        """Start the demo server, load the predictor, and construct the
        traffic generator. Idempotent — safe to call on every dashboard
        rerun."""
        if not self._server_started:
            start_demo_server(host=self.host, port=self.port)
            self._server_started = True

        if self._predictor is None:
            self._predictor = ThreatPredictor()  # raises ArtifactNotFoundError if untrained

        if self._generator is None:
            self._generator = TrafficGenerator(self.host, self.port, on_session=self._handle_session)

    def shutdown(self) -> None:
        if self._generator is not None:
            self._generator.stop_normal_traffic()
        stop_demo_server()
        self._server_started = False
        logger.info("Live engine shut down.")

    # ------------------------------------------------------------------ #
    # Core: classify every measured session the generator produces
    # ------------------------------------------------------------------ #
    def _handle_session(self, session: MeasuredSession) -> FeedEntry:
        assert self._predictor is not None, "predictor must be loaded before handling sessions"

        row_df = session_to_dataframe_row(session)
        batch = self._predictor.predict(row_df)
        predicted = batch.predictions[0]
        confidence = batch.confidence[0]

        entry = FeedEntry(
            timestamp=time.time(),
            simulated_as=session.label_hint,
            predicted=predicted,
            confidence=confidence,
            is_threat=(predicted != "Normal"),
            correct=(predicted == session.label_hint),
            duration_ms=session.duration_seconds * 1000.0,
            dst_port=session.dst_port,
            total_packets=session.fwd_packets + session.bwd_packets,
            total_bytes=session.fwd_bytes + session.bwd_bytes,
        )

        with self._lock:
            self._feed.appendleft(entry)
            self._total_count += 1
            self._category_counts[predicted] += 1
            if entry.is_threat:
                self._threat_count += 1

        if entry.is_threat:
            logger.warning(
                "ALERT: simulated=%s predicted=%s confidence=%.2f%% dst_port=%d",
                entry.simulated_as,
                entry.predicted,
                entry.confidence * 100,
                entry.dst_port,
            )
        return entry

    # ------------------------------------------------------------------ #
    # Controls used by the dashboard
    # ------------------------------------------------------------------ #
    def start_normal_traffic(self) -> None:
        self.ensure_started()
        self._generator.start_normal_traffic()

    def stop_normal_traffic(self) -> None:
        if self._generator is not None:
            self._generator.stop_normal_traffic()

    @property
    def normal_traffic_running(self) -> bool:
        return self._generator is not None and self._generator.normal_traffic_running

    def trigger_attack(self, attack_type: str) -> None:
        self.ensure_started()
        self._generator.trigger_attack(attack_type)

    # ------------------------------------------------------------------ #
    # Read-only snapshots for the dashboard
    # ------------------------------------------------------------------ #
    def get_feed(self, n: int = 100) -> list[dict]:
        with self._lock:
            return [entry.to_dict() for entry in list(self._feed)[:n]]

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "total": self._total_count,
                "threats": self._threat_count,
                "normal": self._total_count - self._threat_count,
                "by_category": dict(self._category_counts),
            }

    def reset(self) -> None:
        with self._lock:
            self._feed.clear()
            self._category_counts.clear()
            self._total_count = 0
            self._threat_count = 0
        logger.info("Live feed and stats reset.")


_engine: Optional[LiveEngine] = None
_engine_lock = threading.Lock()


def get_live_engine() -> LiveEngine:
    """Process-wide singleton accessor. Streamlit reruns the whole script on
    every interaction, so this module-level singleton (rather than a fresh
    object per rerun) is what keeps the demo server, generator threads, and
    accumulated feed alive across dashboard reruns."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = LiveEngine()
        return _engine


if __name__ == "__main__":
    # Standalone CLI smoke test: `python -m src.live.live_engine`
    engine = get_live_engine()
    if not engine.predictor_ready:
        print("No trained model found. Run `python -m src.pipeline --use-synthetic` first.")
        raise SystemExit(1)

    engine.ensure_started()
    print(f"Demo server + predictor ready on {engine.host}:{engine.port}")
    engine.start_normal_traffic()
    print("Generating normal traffic for 5 seconds...")
    time.sleep(5)
    print("Triggering a Port Scan burst...")
    engine.trigger_attack("Port Scan")
    time.sleep(3)
    print("Triggering a Brute Force burst...")
    engine.trigger_attack("Brute Force")
    time.sleep(3)
    engine.stop_normal_traffic()

    for entry in reversed(engine.get_feed()):
        print(entry)
    print("Stats:", engine.get_stats())
    engine.shutdown()
