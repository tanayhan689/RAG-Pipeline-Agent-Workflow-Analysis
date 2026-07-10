"""
visualizations.py
-----------------
Reusable, publication-quality plotting helpers for the RAG pipeline analysis.
All functions return (fig, ax) unless otherwise noted.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional

# ── Global style ──────────────────────────────────────────────────────────────
PALETTE = {
    "retrieve": "#4C72B0",
    "generate": "#DD8452",
    "validate": "#55A868",
    "revise":   "#C44E52",
    "finalize": "#8172B2",
}
ERROR_PALETTE = {
    "none":              "#2ECC71",
    "low evidence":      "#F39C12",
    "retrieval failure": "#E74C3C",
    "missing citation":  "#E67E22",
    "contradiction":     "#9B59B6",
}

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── Latency ───────────────────────────────────────────────────────────────────

def plot_latency_boxplot(df: pd.DataFrame, title: str = "Latency Distribution by Agent Step") -> tuple:
    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["retrieve", "generate", "validate", "revise", "finalize"]
    colors = [PALETTE[s] for s in order]
    bp = ax.boxplot(
        [df[df["agent_step"] == s]["latency_ms"].values for s in order],
        labels=order, patch_artist=True, notch=True,
        medianprops=dict(color="white", linewidth=2),
        flierprops=dict(marker="o", markersize=3, alpha=0.4),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_xlabel("Agent Step")
    ax.set_ylabel("Latency (ms)")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_latency_heatmap(df: pd.DataFrame) -> tuple:
    """Heatmap of mean latency: agent_step × error_type."""
    pivot = df.pivot_table(index="agent_step", columns="error_type",
                           values="latency_ms", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Latency (ms)"})
    ax.set_title("Mean Latency (ms) by Step and Error Type", fontweight="bold")
    ax.set_xlabel("Error Type")
    ax.set_ylabel("Agent Step")
    fig.tight_layout()
    return fig, ax


def plot_latency_cdf(df: pd.DataFrame, sla_ms: int = 2000) -> tuple:
    """Empirical CDF of latency per step with SLA line."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for step in ["retrieve", "generate", "validate", "revise", "finalize"]:
        vals = np.sort(df[df["agent_step"] == step]["latency_ms"].values)
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, cdf, label=step, color=PALETTE[step], linewidth=2)
    ax.axvline(sla_ms, color="red", linestyle="--", linewidth=1.5, label=f"SLA = {sla_ms}ms")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("Empirical CDF of Latency per Agent Step", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return fig, ax


# ── Error & Failure ───────────────────────────────────────────────────────────

def plot_error_rate_bar(error_df: pd.DataFrame) -> tuple:
    """Bar chart of error rate % per step. error_df from metrics.error_rate_by_step()."""
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = [PALETTE.get(str(s), "#888") for s in error_df["agent_step"]]
    bars = ax.bar(error_df["agent_step"].astype(str), error_df["error_rate_pct"],
                  color=colors, alpha=0.85, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11)
    ax.set_ylabel("Error Rate (%)")
    ax.set_xlabel("Agent Step")
    ax.set_title("Error Rate per Agent Step", fontweight="bold")
    ax.set_ylim(0, error_df["error_rate_pct"].max() * 1.35)
    fig.tight_layout()
    return fig, ax


def plot_error_type_pie(df: pd.DataFrame) -> tuple:
    """Pie chart of error type distribution (excluding 'none')."""
    counts = df[df["has_error"]]["error_type"].value_counts()
    colors = [ERROR_PALETTE.get(k, "#aaa") for k in counts.index]
    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=colors, startangle=140, pctdistance=0.82,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
    ax.set_title("Error Type Distribution\n(steps with errors only)", fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_error_heatmap(df: pd.DataFrame) -> tuple:
    """Heatmap: count of each error_type per agent_step."""
    pivot = (
        df[df["has_error"]]
        .groupby(["agent_step", "error_type"])
        .size()
        .unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="Reds",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Count"})
    ax.set_title("Error Type Frequency by Agent Step", fontweight="bold")
    ax.set_xlabel("Error Type")
    ax.set_ylabel("Agent Step")
    fig.tight_layout()
    return fig, ax


# ── Pipeline / Status ─────────────────────────────────────────────────────────

def plot_status_stacked(df: pd.DataFrame) -> tuple:
    """Stacked bar of step_status per agent_step."""
    counts = df.groupby(["agent_step", "step_status"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    counts.plot(kind="bar", stacked=True, ax=ax,
                color=["#55A868", "#C44E52"], edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Agent Step")
    ax.set_ylabel("Number of Steps")
    ax.set_title("Step Status Distribution per Agent Stage", fontweight="bold")
    ax.legend(title="Status")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig, ax


# ── ML Results ────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, labels=("No Error", "Error")) -> tuple:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontweight="bold")
    fig.tight_layout()
    return fig, ax


def plot_feature_importance(importances: pd.Series, top_n: int = 12) -> tuple:
    top = importances.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0" if "latency" in n else "#C44E52" if "error" in n else "#55A868"
              for n in top.index]
    top.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Feature Importances", fontweight="bold")
    patches = [
        mpatches.Patch(color="#4C72B0", label="Latency feature"),
        mpatches.Patch(color="#C44E52", label="Error flag feature"),
        mpatches.Patch(color="#55A868", label="Other"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig, ax


def plot_roc_curve(fpr, tpr, auc_score: float) -> tuple:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4C72B0", linewidth=2.5, label=f"ROC (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Failure Prediction", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig, ax
