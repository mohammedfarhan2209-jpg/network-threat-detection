"""
sidebar.py
==========
Sidebar navigation, branding, and global settings for the Streamlit dashboard.
"""

from __future__ import annotations

import streamlit as st

from src.config import METRICS_PATH, VOTING_MODEL_PATH


def render_sidebar() -> dict:
    """Render the sidebar and return a dict of user-selected global options."""
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 0.5rem 0 1rem 0;">
                <div style="font-size: 2.2rem;">🛡️</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: #E2E8F0;">
                    ThreatScope AI
                </div>
                <div style="font-size: 0.78rem; color: #94A3B8;">
                    Network Traffic Monitoring &amp; Threat Identification
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        model_ready = VOTING_MODEL_PATH.exists()
        metrics_ready = METRICS_PATH.exists()

        st.markdown("**System Status**")
        st.markdown(
            f"{'🟢' if model_ready else '🔴'} Trained model: "
            f"{'Loaded' if model_ready else 'Not found'}"
        )
        st.markdown(
            f"{'🟢' if metrics_ready else '🔴'} Evaluation report: "
            f"{'Available' if metrics_ready else 'Not found'}"
        )
        if not model_ready:
            st.caption(
                "Run `python -m src.pipeline --use-synthetic` to train a model, "
                "or use **Demo Mode** below."
            )

        st.divider()
        demo_mode = st.toggle(
            "Use built-in sample data",
            value=not model_ready,
            help="Skip uploading a file and instead run the dashboard against "
            "a bundled synthetic sample dataset — useful for a quick demo.",
        )

        st.divider()
        st.markdown("**About**")
        st.caption(
            "Built with Random Forest + XGBoost Voting Ensemble, SMOTE class "
            "balancing, and SHAP explainability on the CICIDS-2017 dataset."
        )
        st.caption("Department of Computer Science & Engineering")

        return {"demo_mode": demo_mode}
