"""
charts.py
=========
Reusable Plotly chart-building functions for the Streamlit dashboard.
Kept separate from `app.py` so chart styling stays consistent and testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Consistent color mapping: threat categories -> semantic colors
THREAT_COLORS = {
    "Normal": "#22C55E",
    "DoS": "#F97316",
    "DDoS": "#EF4444",
    "Port Scan": "#EAB308",
    "Botnet": "#A855F7",
    "Brute Force": "#EC4899",
    "Web Attack": "#3B82F6",
}

PLOT_TEMPLATE = "plotly_white"


def attack_distribution_bar(predictions: pd.Series) -> go.Figure:
    """Bar chart of predicted attack-type counts."""
    counts = predictions.value_counts().reset_index()
    counts.columns = ["Threat Category", "Count"]
    colors = [THREAT_COLORS.get(cat, "#64748B") for cat in counts["Threat Category"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts["Threat Category"],
                y=counts["Count"],
                marker_color=colors,
                text=counts["Count"],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Attack-Type Distribution",
        xaxis_title="Threat Category",
        yaxis_title="Number of Flows",
        template=PLOT_TEMPLATE,
        height=400,
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def attack_distribution_donut(predictions: pd.Series) -> go.Figure:
    """Donut chart showing the proportion of Normal vs Attack traffic."""
    counts = predictions.value_counts().reset_index()
    counts.columns = ["Threat Category", "Count"]
    colors = [THREAT_COLORS.get(cat, "#64748B") for cat in counts["Threat Category"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["Threat Category"],
                values=counts["Count"],
                hole=0.55,
                marker=dict(colors=colors),
                textinfo="percent+label",
            )
        ]
    )
    fig.update_layout(
        title="Traffic Composition",
        template=PLOT_TEMPLATE,
        height=400,
        margin=dict(t=60, b=20, l=20, r=20),
        showlegend=False,
    )
    return fig


def confidence_histogram(confidence: pd.Series) -> go.Figure:
    """Histogram of model confidence scores across all predictions."""
    fig = px.histogram(
        confidence,
        nbins=25,
        template=PLOT_TEMPLATE,
        labels={"value": "Prediction Confidence"},
        color_discrete_sequence=["#3B82F6"],
    )
    fig.update_layout(
        title="Model Confidence Distribution",
        xaxis_title="Confidence Score",
        yaxis_title="Number of Flows",
        showlegend=False,
        height=350,
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def timeline_chart(df: pd.DataFrame, prediction_col: str = "Predicted Threat") -> go.Figure:
    """Simulated real-time timeline of threats detected, ordered by row index
    (stand-in for a true packet-arrival timestamp when one isn't provided)."""
    df = df.reset_index(drop=True).copy()
    df["Flow Index"] = df.index
    is_attack = df[prediction_col] != "Normal"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.loc[~is_attack, "Flow Index"],
            y=[0] * (~is_attack).sum(),
            mode="markers",
            marker=dict(color="#22C55E", size=6, opacity=0.5),
            name="Normal",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[is_attack, "Flow Index"],
            y=[0] * is_attack.sum(),
            mode="markers",
            marker=dict(
                color=[THREAT_COLORS.get(c, "#64748B") for c in df.loc[is_attack, prediction_col]],
                size=10,
                symbol="x",
            ),
            name="Threat",
            text=df.loc[is_attack, prediction_col],
            hovertemplate="Flow #%{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Traffic Flow Timeline (Threats Highlighted)",
        xaxis_title="Flow Sequence",
        yaxis=dict(visible=False),
        template=PLOT_TEMPLATE,
        height=250,
        margin=dict(t=60, b=40, l=40, r=20),
        showlegend=True,
    )
    return fig


def feature_importance_bar(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of top-N most important features (used for both
    SelectKBest scores and SHAP mean |value|)."""
    top = importance_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top.iloc[:, 1],
            y=top.iloc[:, 0],
            orientation="h",
            marker_color="#6366F1",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Feature Importance",
        xaxis_title=importance_df.columns[1],
        yaxis_title="",
        template=PLOT_TEMPLATE,
        height=max(350, top_n * 28),
        margin=dict(t=60, b=40, l=20, r=20),
    )
    return fig


def shap_waterfall_data(contributions: list[dict]) -> go.Figure:
    """Waterfall-style bar chart explaining a single prediction's top SHAP
    contributing features (red = pushes toward threat, blue = pushes toward
    benign)."""
    feats = [c["feature"] for c in contributions][::-1]
    values = [c["shap_value"] for c in contributions][::-1]
    colors = ["#EF4444" if v > 0 else "#3B82F6" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=feats,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Why was this flow flagged? (SHAP feature contribution)",
        xaxis_title="SHAP value (impact on predicted class)",
        template=PLOT_TEMPLATE,
        height=max(350, len(feats) * 32),
        margin=dict(t=60, b=40, l=20, r=20),
    )
    return fig


def confusion_matrix_heatmap(cm: np.ndarray, class_names: list[str]) -> go.Figure:
    """Interactive Plotly heatmap version of the confusion matrix (used in
    the dashboard in addition to the static matplotlib PNG saved at
    training time)."""
    cm = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix — Voting Ensemble",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        template=PLOT_TEMPLATE,
        height=500,
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def metric_comparison_bar(metrics_by_model: dict[str, dict]) -> go.Figure:
    """Grouped bar chart comparing Accuracy/Precision/Recall/F1 across the
    Random Forest, XGBoost, and Voting Ensemble models."""
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    fig = go.Figure()
    for model_name, result in metrics_by_model.items():
        fig.add_trace(
            go.Bar(
                name=model_name.replace("_", " ").title(),
                x=metric_labels,
                y=[result.get(k, 0) for k in metric_keys],
            )
        )
    fig.update_layout(
        title="Model Comparison",
        barmode="group",
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        template=PLOT_TEMPLATE,
        height=400,
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig
