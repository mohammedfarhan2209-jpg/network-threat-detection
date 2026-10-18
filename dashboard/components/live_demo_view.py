"""
live_demo_view.py
==================
Streamlit rendering helpers for the "Live Attack Demo" tab — added to let
the project be demonstrated the way the course instructor asked for: real
network traffic is generated on the machine, sent to a local target, and
classified in real time, with a clear visual distinction between Normal and
malicious traffic as it happens.

This module is pure presentation; all the actual traffic generation and
classification logic lives in `src.live` (demo_server, traffic_generator,
flow_tracker, live_engine) and is reused *unmodified* from the CSV-upload
tab's own `ThreatPredictor` — the live demo classifies traffic with the
exact same trained Voting Ensemble model, not a separate toy model.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

ATTACK_BUTTONS = [
    ("🌊 DoS Flood", "DoS", "Rapid repeated connections to one port from a single source."),
    ("☁️ DDoS Flood", "DDoS", "The same flood launched concurrently from several simulated sources."),
    ("🔍 Port Scan", "Port Scan", "Fast sequential probes across many well-known ports."),
    ("🤖 Botnet Beacon", "Botnet", "Slow, periodic beaconing with idle gaps (C2-style)."),
    ("🔑 Brute Force", "Brute Force", "Many rapid login attempts with varying credentials."),
    ("🕷️ Web Attack", "Web Attack", "HTTP requests carrying XSS/SQLi-shaped payloads."),
]


def render_live_status_banner(predictor_ready: bool, server_running: bool, normal_running: bool) -> None:
    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            f"**Trained Model:** {'🟢 Loaded' if predictor_ready else '🔴 Not found'}"
        )
    with cols[1]:
        st.markdown(f"**Demo Server:** {'🟢 Running' if server_running else '⚪ Not started'}")
    with cols[2]:
        st.markdown(
            f"**Background Traffic:** {'🟢 Streaming' if normal_running else '⚪ Stopped'}"
        )


def render_attack_buttons(on_trigger) -> None:
    """Render a grid of 'Simulate Attack' buttons; calls `on_trigger(attack_type)`
    when clicked."""
    st.markdown("#### 🚨 Simulate an Attack")
    st.caption(
        "Each button fires a real burst of traffic (genuine sockets / HTTP requests) "
        "at the local demo server and classifies it live, below."
    )
    cols = st.columns(3)
    for i, (label, attack_type, help_text) in enumerate(ATTACK_BUTTONS):
        with cols[i % 3]:
            if st.button(label, use_container_width=True, help=help_text, key=f"attack_btn_{attack_type}"):
                on_trigger(attack_type)
                st.toast(f"Firing a {attack_type} traffic burst at the demo server...", icon="🚀")


def render_live_kpis(stats: dict) -> None:
    cols = st.columns(4)
    total = stats.get("total", 0)
    threats = stats.get("threats", 0)
    normal = stats.get("normal", 0)
    rate = (threats / total * 100) if total else 0.0
    cols[0].metric("Total Flows Classified", f"{total:,}")
    cols[1].metric("Threats Detected", f"{threats:,}")
    cols[2].metric("Normal Traffic", f"{normal:,}")
    cols[3].metric("Threat Rate", f"{rate:.1f}%")


def render_live_feed_table(feed: list[dict], max_rows: int = 30) -> None:
    if not feed:
        st.info(
            "No traffic yet. Click **Start Background Normal Traffic** and/or a "
            "**Simulate Attack** button above to begin."
        )
        return

    rows = feed[:max_rows]
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["timestamp"], unit="s").dt.strftime("%H:%M:%S.%f").str[:-3]
    df["status"] = df["is_threat"].map({True: "🚨 THREAT", False: "✅ Normal"})
    df["confidence_pct"] = (df["confidence"] * 100).round(1).astype(str) + "%"

    display_df = df[
        ["time", "simulated_as", "predicted", "confidence_pct", "status", "dst_port", "total_packets", "total_bytes"]
    ].rename(
        columns={
            "time": "Time",
            "simulated_as": "Traffic Sent (ground truth)",
            "predicted": "Model Prediction",
            "confidence_pct": "Confidence",
            "status": "Status",
            "dst_port": "Dst Port",
            "total_packets": "Packets",
            "total_bytes": "Bytes",
        }
    )

    def _highlight(row: pd.Series) -> list[str]:
        color = "background-color: #FEE2E2" if "THREAT" in row["Status"] else "background-color: #ECFDF5"
        return [color] * len(row)

    st.dataframe(
        display_df.style.apply(_highlight, axis=1),
        use_container_width=True,
        height=420,
        hide_index=True,
    )


def render_latest_alert_banner(feed: list[dict]) -> None:
    if not feed:
        return
    latest = feed[0]
    if latest["is_threat"]:
        st.error(
            f"🚨 **ALERT — {latest['predicted']} detected!** "
            f"(confidence {latest['confidence'] * 100:.1f}%, destination port {latest['dst_port']}, "
            f"{latest['total_packets']} packets / {latest['total_bytes']} bytes in this flow)"
        )
    else:
        st.success(
            f"✅ Latest flow classified as **Normal** "
            f"(confidence {latest['confidence'] * 100:.1f}%)"
        )
