"""
metrics_view.py
================
Streamlit rendering helpers for KPI metric cards, classification reports,
and model comparison tables.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_kpi_row(metrics: dict) -> None:
    """Render a row of headline KPI cards: Accuracy, Precision, Recall, F1, ROC-AUC."""
    cols = st.columns(5)
    labels = [
        ("Accuracy", metrics.get("accuracy")),
        ("Precision (macro)", metrics.get("precision_macro")),
        ("Recall (macro)", metrics.get("recall_macro")),
        ("F1-Score (macro)", metrics.get("f1_macro")),
        ("ROC-AUC (macro)", metrics.get("roc_auc_macro")),
    ]
    for col, (label, value) in zip(cols, labels):
        with col:
            if value is None:
                st.metric(label, "N/A")
            else:
                st.metric(label, f"{value * 100:.2f}%")


def render_classification_report_table(report: dict, class_names: list[str]) -> None:
    """Render the per-class precision/recall/F1/support classification report
    as a formatted Streamlit dataframe."""
    rows = []
    for class_name in class_names:
        stats = report.get(class_name, {})
        rows.append(
            {
                "Threat Category": class_name,
                "Precision": stats.get("precision", 0.0),
                "Recall": stats.get("recall", 0.0),
                "F1-Score": stats.get("f1-score", 0.0),
                "Support": int(stats.get("support", 0)),
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.format(
            {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}
        ).background_gradient(subset=["F1-Score"], cmap="Greens", vmin=0, vmax=1),
        use_container_width=True,
        hide_index=True,
    )


def render_alert_banner(n_threats: int, n_total: int) -> None:
    """Render a color-coded alert banner summarizing the current batch."""
    if n_total == 0:
        st.info("No flows analyzed yet. Upload a CSV to begin threat monitoring.")
        return

    threat_rate = n_threats / n_total
    if n_threats == 0:
        st.success(f"✅ All clear — {n_total} flows analyzed, 0 threats detected.")
    elif threat_rate < 0.05:
        st.warning(
            f"⚠️ {n_threats} threat(s) detected out of {n_total} flows "
            f"({threat_rate * 100:.1f}%). Review the alert table below."
        )
    else:
        st.error(
            f"🚨 HIGH ALERT — {n_threats} threats detected out of {n_total} flows "
            f"({threat_rate * 100:.1f}%). Immediate review recommended."
        )
