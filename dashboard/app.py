"""
app.py
======
Module 6: Streamlit GUI and Dashboard (Slide 19).

The interactive web front-end for the Network Traffic Monitoring and Threat
Identification system. Implements every dashboard requirement from the
project proposal (Slide 7, Slide 13, Slide 16):

    * CSV upload for batch threat prediction
    * Live threat alert table with confidence scores
    * Attack-type distribution charts
    * SHAP-based explainability for individual predictions
    * Model performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
    * Confusion matrix visualization

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure the project root is importable when Streamlit launches this file
# directly (`streamlit run dashboard/app.py`) rather than as a package.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    attack_distribution_bar,
    attack_distribution_donut,
    confidence_histogram,
    confusion_matrix_heatmap,
    metric_comparison_bar,
    timeline_chart,
)
from dashboard.components.live_demo_view import (
    render_attack_buttons,
    render_latest_alert_banner,
    render_live_feed_table,
    render_live_kpis,
    render_live_status_banner,
)
from dashboard.components.metrics_view import (
    render_alert_banner,
    render_classification_report_table,
    render_kpi_row,
)
from dashboard.components.shap_view import (
    render_global_shap_importance,
    render_instance_explanation,
)
from dashboard.components.sidebar import render_sidebar
from src.config import (
    METRICS_PATH,
    SAMPLE_DATASET_PATH,
    VOTING_MODEL_PATH,
)
from src.data.loader import load_uploaded_csv
from src.data.synthetic import generate_synthetic_dataset
from src.exceptions import NetworkThreatDetectionError
from src.logger import get_logger
from src.models.evaluate import load_metrics

logger = get_logger(__name__, log_file="logs/dashboard.log")

st.set_page_config(
    page_title="ThreatScope AI — Network Traffic Threat Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def _load_css() -> None:
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


_load_css()


# --------------------------------------------------------------------------- #
# Cached resource / data loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_predictor():
    from src.inference.predictor import ThreatPredictor

    return ThreatPredictor()


@st.cache_resource(show_spinner=False)
def get_explainer(_predictor):
    from src.explainability.shap_explainer import ThreatExplainer

    return ThreatExplainer(
        _predictor.model.named_estimators_["xgboost"]
        if hasattr(_predictor.model, "named_estimators_")
        else _predictor.model,
        _predictor.feature_selector.selected_features_,
        _predictor.class_names,
    )


@st.cache_data(show_spinner=False)
def get_sample_dataframe() -> pd.DataFrame:
    if SAMPLE_DATASET_PATH.exists():
        return pd.read_csv(SAMPLE_DATASET_PATH)
    return generate_synthetic_dataset(n_rows=2000, random_state=7)


@st.cache_data(show_spinner=False)
def get_metrics_report() -> dict | None:
    if METRICS_PATH.exists():
        return load_metrics(METRICS_PATH)
    return None


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
        <h1>🛡️ Network Traffic Monitoring &amp; Threat Identification</h1>
        <p>Real-time, explainable, ML-powered intrusion detection built on the
        CICIDS-2017 dataset — Random Forest + XGBoost Voting Ensemble with SHAP
        explainability.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

sidebar_options = render_sidebar()

model_available = VOTING_MODEL_PATH.exists()

tab_live, tab_monitor, tab_performance, tab_explain, tab_about = st.tabs(
    [
        "🎥 Live Attack Demo",
        "🔍 CSV Threat Monitor",
        "📊 Model Performance",
        "🧠 Explainability",
        "ℹ️ About",
    ]
)


# --------------------------------------------------------------------------- #
# TAB 0 — Live Attack Demo (real local traffic, classified in real time)
# --------------------------------------------------------------------------- #
with tab_live:
    st.subheader("Live Network Traffic Capture & Threat Classification")
    st.caption(
        "This generates **real local network traffic** (genuine TCP sockets / HTTP "
        "requests, not pre-recorded data) against a local demo server, measures each "
        "session's real timing/byte-count statistics, and classifies it with the "
        "**same trained Voting Ensemble model** used by the CSV upload tab — live, "
        "in front of you."
    )

    if not model_available:
        st.error(
            "No trained model found. Train one first:\n\n"
            "```bash\npython -m src.pipeline --use-synthetic --n-rows 60000\n```\n\n"
            "Then relaunch the dashboard."
        )
    else:
        from src.live.live_engine import get_live_engine

        engine = get_live_engine()

        control_cols = st.columns([1, 1, 1])
        with control_cols[0]:
            if st.button("▶️ Start Background Normal Traffic", use_container_width=True):
                engine.start_normal_traffic()
                st.toast("Streaming normal traffic in the background...", icon="📡")
        with control_cols[1]:
            if st.button("⏹️ Stop Background Traffic", use_container_width=True):
                engine.stop_normal_traffic()
                st.toast("Stopped normal traffic.", icon="🛑")
        with control_cols[2]:
            if st.button("🔄 Reset Live Feed", use_container_width=True):
                engine.reset()
                st.toast("Live feed cleared.", icon="🧹")

        render_live_status_banner(
            predictor_ready=engine.predictor_ready,
            server_running=engine.server_running,
            normal_running=engine.normal_traffic_running,
        )

        st.divider()
        render_attack_buttons(on_trigger=engine.trigger_attack)

        st.divider()

        @st.fragment(run_every=1)
        def _live_feed_fragment():
            stats = engine.get_stats()
            feed = engine.get_feed(n=50)

            st.markdown("#### 📶 Live Status")
            render_latest_alert_banner(feed)
            render_live_kpis(stats)

            st.markdown("#### 📋 Live Flow Feed (most recent first)")
            render_live_feed_table(feed)

        _live_feed_fragment()

        with st.expander("How does this work? (for judges / instructor)"):
            st.markdown(
                """
1. A local **demo target server** runs on `127.0.0.1` (loopback only — never
   exposed to the real network) with a homepage, a small API endpoint, a
   fake login endpoint, and a search endpoint.
2. **Normal traffic**: a background thread sends real, human-paced HTTP
   requests to it, exactly like an ordinary user browsing a site.
3. **Attack buttons**: each one launches a real burst of traffic shaped like
   a specific attack — a port-scan sweep across well-known ports, a
   connection flood, repeated fake login attempts, HTTP requests carrying
   XSS/SQLi-style payloads, and so on — using genuine sockets and HTTP
   calls, not pre-recorded packets.
4. For every session, **real measurements** are taken: how long the
   connection took, how many packets/bytes were sent and received, which
   port was targeted, and how the connection ended (completed, refused,
   reset). These are converted into the same 78-column CICIDS-2017-style
   feature schema the model was trained on.
5. That feature row is passed through the **exact same trained Voting
   Ensemble (Random Forest + XGBoost) model and preprocessing pipeline**
   used everywhere else in this project — not a separate or simplified
   model — and classified as Normal or one of the 6 attack categories.
6. Every classification appears instantly in the live feed above, color-coded
   green (Normal) or red (Threat), with the model's confidence score.
                """
            )


# --------------------------------------------------------------------------- #
# TAB 1 — CSV Threat Monitor (batch upload)
# --------------------------------------------------------------------------- #
with tab_monitor:
    if not model_available:
        st.error(
            "No trained model found. Train one first:\n\n"
            "```bash\npython -m src.pipeline --use-synthetic --n-rows 60000\n```\n\n"
            "Then relaunch the dashboard."
        )
    else:
        st.subheader("Upload Network Traffic for Analysis")
        col_upload, col_or = st.columns([4, 1])
        with col_upload:
            uploaded_file = st.file_uploader(
                "Upload a CICIDS-2017-schema CSV file (network flow records)",
                type=["csv"],
                help="The CSV should contain CICFlowMeter-style flow statistics. "
                "Missing columns are auto-filled with zero.",
            )

        df_input: pd.DataFrame | None = None
        if sidebar_options["demo_mode"] and uploaded_file is None:
            st.info("📌 Demo Mode is ON — analyzing the bundled sample dataset.")
            df_input = get_sample_dataframe().drop(columns=["Label"], errors="ignore")
        elif uploaded_file is not None:
            try:
                df_input = load_uploaded_csv(uploaded_file).drop(columns=["Label"], errors="ignore")
            except NetworkThreatDetectionError as exc:
                st.error(f"Failed to read uploaded file: {exc}")

        if df_input is not None and len(df_input) > 0:
            max_rows = 20_000
            if len(df_input) > max_rows:
                st.warning(
                    f"File contains {len(df_input):,} rows; analyzing the first "
                    f"{max_rows:,} for interactive responsiveness."
                )
                df_input = df_input.head(max_rows)

            with st.spinner(f"Classifying {len(df_input):,} network flows..."):
                predictor = get_predictor()
                start = time.time()
                batch = predictor.predict(df_input)
                elapsed = time.time() - start

            results_df = df_input.copy().reset_index(drop=True)
            results_df["Predicted Threat"] = batch.predictions
            results_df["Confidence"] = [f"{c * 100:.1f}%" for c in batch.confidence]
            results_df["Confidence_raw"] = batch.confidence

            n_total = len(results_df)
            n_threats = int((results_df["Predicted Threat"] != "Normal").sum())

            st.markdown("### Threat Summary")
            render_alert_banner(n_threats, n_total)

            kpi_cols = st.columns(4)
            kpi_cols[0].metric("Total Flows Analyzed", f"{n_total:,}")
            kpi_cols[1].metric("Threats Detected", f"{n_threats:,}")
            kpi_cols[2].metric(
                "Avg. Confidence", f"{results_df['Confidence_raw'].mean() * 100:.1f}%"
            )
            kpi_cols[3].metric(
                "Throughput", f"{n_total / elapsed:,.0f} flows/sec" if elapsed > 0 else "N/A"
            )

            st.markdown("### Traffic Visualizations")
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.plotly_chart(
                    attack_distribution_bar(results_df["Predicted Threat"]),
                    use_container_width=True,
                )
            with chart_col2:
                st.plotly_chart(
                    attack_distribution_donut(results_df["Predicted Threat"]),
                    use_container_width=True,
                )

            st.plotly_chart(timeline_chart(results_df), use_container_width=True)
            st.plotly_chart(
                confidence_histogram(results_df["Confidence_raw"]), use_container_width=True
            )

            st.markdown("### Threat Alert Table")
            filter_col1, filter_col2 = st.columns([2, 1])
            with filter_col1:
                category_filter = st.multiselect(
                    "Filter by threat category",
                    options=sorted(results_df["Predicted Threat"].unique()),
                    default=[],
                )
            with filter_col2:
                show_only_threats = st.checkbox("Show only threats (hide Normal)", value=False)

            display_df = results_df.drop(columns=["Confidence_raw"])
            if category_filter:
                display_df = display_df[display_df["Predicted Threat"].isin(category_filter)]
            if show_only_threats:
                display_df = display_df[display_df["Predicted Threat"] != "Normal"]

            st.dataframe(display_df, use_container_width=True, height=350)
            st.download_button(
                "⬇️ Download Results as CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name="threat_predictions.csv",
                mime="text/csv",
            )

            st.markdown("### 🔬 Explain an Individual Flow")
            selected_row = st.number_input(
                "Select a row index from the table above to explain",
                min_value=0,
                max_value=max(0, len(results_df) - 1),
                value=int(results_df["Predicted Threat"].ne("Normal").idxmax())
                if n_threats > 0
                else 0,
                step=1,
            )
            if st.button("Explain this prediction with SHAP"):
                try:
                    with st.spinner("Computing SHAP explanation..."):
                        explainer = get_explainer(predictor)
                        row_selected = batch.selected_features.iloc[[selected_row]]
                        predicted_label = results_df.iloc[selected_row]["Predicted Threat"]
                        class_idx = predictor.class_names.index(predicted_label)
                        contributions = explainer.explain_instance(row_selected, class_idx)
                    render_instance_explanation(contributions, predicted_label)
                except NetworkThreatDetectionError as exc:
                    st.error(f"Could not generate SHAP explanation: {exc}")
        elif df_input is not None:
            st.warning("The uploaded file contains no rows.")
        else:
            st.info("Upload a CSV file above, or enable Demo Mode in the sidebar.")


# --------------------------------------------------------------------------- #
# TAB 2 — Model Performance
# --------------------------------------------------------------------------- #
with tab_performance:
    metrics_report = get_metrics_report()
    if metrics_report is None:
        st.error(
            "No evaluation report found. Train the models first: "
            "`python -m src.pipeline --use-synthetic`."
        )
    else:
        model_choice = st.selectbox(
            "Select model to inspect",
            options=list(metrics_report.keys()),
            index=list(metrics_report.keys()).index("voting_ensemble")
            if "voting_ensemble" in metrics_report
            else 0,
            format_func=lambda x: x.replace("_", " ").title(),
        )
        result = metrics_report[model_choice]

        st.markdown(f"### {model_choice.replace('_', ' ').title()} — Performance Summary")
        render_kpi_row(result)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Confusion Matrix")
            st.plotly_chart(
                confusion_matrix_heatmap(result["confusion_matrix"], result["class_names"]),
                use_container_width=True,
            )
        with col_b:
            st.markdown("#### Per-Class Report")
            render_classification_report_table(
                result["classification_report"], result["class_names"]
            )

        if len(metrics_report) > 1:
            st.markdown("### Model Comparison")
            st.plotly_chart(metric_comparison_bar(metrics_report), use_container_width=True)

        from src.config import CONFUSION_MATRIX_FIG, ROC_CURVE_FIG

        img_col1, img_col2 = st.columns(2)
        if Path(CONFUSION_MATRIX_FIG).exists():
            with img_col1:
                st.markdown("#### Confusion Matrix (Training-Time Snapshot)")
                st.image(str(CONFUSION_MATRIX_FIG), use_container_width=True)
        if Path(ROC_CURVE_FIG).exists():
            with img_col2:
                st.markdown("#### ROC Curves (One-vs-Rest)")
                st.image(str(ROC_CURVE_FIG), use_container_width=True)


# --------------------------------------------------------------------------- #
# TAB 3 — Explainability (SHAP)
# --------------------------------------------------------------------------- #
with tab_explain:
    if not model_available:
        st.error("No trained model found. Train a model to enable SHAP explainability.")
    else:
        st.subheader("Global Feature Importance (SHAP)")
        st.caption(
            "Computed once per session on a representative sample of the analyzed "
            "traffic and cached, per the project's performance requirements."
        )
        try:
            predictor = get_predictor()
            sample_df = get_sample_dataframe().drop(columns=["Label"], errors="ignore")
            sample_df = sample_df.sample(n=min(300, len(sample_df)), random_state=42)

            with st.spinner("Computing SHAP values..."):
                batch = predictor.predict(sample_df)
                explainer = get_explainer(predictor)
                importance_df = explainer.feature_importance_bar_data(batch.selected_features)

            render_global_shap_importance(importance_df)

            st.markdown("---")
            st.subheader("Feature Selection Scores (SelectKBest)")
            st.caption(
                "The statistical F-scores used during training to reduce 78 raw "
                "flow features down to the top 30 most informative ones."
            )
            from src.features.selector import FeatureSelector

            selector = FeatureSelector.load()
            scores_df = pd.DataFrame(
                selector.top_features_ranked(30), columns=["feature", "score"]
            )
            from dashboard.components.charts import feature_importance_bar

            st.plotly_chart(
                feature_importance_bar(scores_df.rename(columns={"score": "F-Score"}), top_n=30),
                use_container_width=True,
            )
        except NetworkThreatDetectionError as exc:
            st.error(f"Explainability computation failed: {exc}")


# --------------------------------------------------------------------------- #
# TAB 4 — About
# --------------------------------------------------------------------------- #
with tab_about:
    st.subheader("About This Project")
    st.markdown(
        """
**Network Traffic Monitoring and Threat Identification Using Analytical Techniques**

A supervised machine-learning system for real-time network traffic analysis,
anomaly detection, and cyber-threat identification, trained on the
**CICIDS-2017** dataset published by the Canadian Institute for Cybersecurity.

#### Pipeline Architecture
1. **Data Intake** — CICIDS-2017 flow records (84 statistical features per flow).
2. **Preprocessing** — NaN/Inf cleaning, MinMax scaling, label encoding, SMOTE balancing.
3. **Feature Selection** — SelectKBest reduces 78 features to the top 30.
4. **Model Training** — Random Forest + XGBoost combined via a soft-voting ensemble,
   validated with 5-fold stratified cross-validation.
5. **Explainability** — SHAP (SHapley Additive exPlanations) for transparent,
   auditable predictions.
6. **Dashboard** — This Streamlit application for live monitoring, visualization,
   and CSV-based batch threat classification.

#### Threat Categories Detected
Normal · DoS · DDoS · Port Scan · Botnet · Brute Force · Web Attack

#### Team
- Kushal H (1CD23CS078)
- Mithun S (1CD23CS093)
- Mohammed Farhan Uddin (1CD23CS095)

Under the guidance of **Prof. Rakesh V S**, Department of Computer Science & Engineering.

#### References
Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New
Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP.
        """
    )
