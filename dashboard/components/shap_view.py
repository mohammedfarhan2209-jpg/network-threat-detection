"""
shap_view.py
============
Streamlit rendering helpers for SHAP-based explainability (Module 5 / XAI).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import feature_importance_bar, shap_waterfall_data


def render_global_shap_importance(importance_df: pd.DataFrame) -> None:
    """Render the global (dataset-level) SHAP feature-importance bar chart."""
    st.plotly_chart(
        feature_importance_bar(
            importance_df.rename(columns={"mean_abs_shap": "Mean |SHAP value|"}),
            top_n=15,
        ),
        use_container_width=True,
    )
    with st.expander("What does this chart mean?"):
        st.markdown(
            "Each bar shows a feature's **average impact** on the model's "
            "predictions across the analyzed flows. Longer bars mean that "
            "feature more strongly influences whether traffic is classified "
            "as a threat. This is computed with **SHAP (SHapley Additive "
            "exPlanations)**, a game-theoretic method that fairly attributes "
            "each prediction to its contributing input features."
        )


def render_instance_explanation(contributions: list[dict], predicted_class: str) -> None:
    """Render a per-flow explanation panel: 'Why was this flow flagged?'"""
    st.plotly_chart(shap_waterfall_data(contributions), use_container_width=True)

    st.markdown(f"**Top factors behind this `{predicted_class}` classification:**")
    for c in contributions[:5]:
        direction_icon = "🔺" if c["shap_value"] > 0 else "🔻"
        st.markdown(
            f"{direction_icon} **{c['feature']}** = `{c['feature_value']:.4f}` "
            f"→ {c['direction']} (SHAP impact: `{c['shap_value']:+.4f}`)"
        )
