"""
metrics.py
----------
KPI computation functions for the RAG pipeline analysis.
"""

import pandas as pd
import numpy as np


def error_rate_by_step(df: pd.DataFrame) -> pd.DataFrame:
    """Error rate (%) per agent step."""
    return (
        df.groupby("agent_step")["has_error"]
        .agg(n_errors="sum", n_total="count")
        .assign(error_rate_pct=lambda x: (x["n_errors"] / x["n_total"] * 100).round(2))
        .reset_index()
    )


def revision_rate(df: pd.DataFrame) -> float:
    """Fraction of pipeline runs that required a revision step."""
    per_sample = df.groupby("sample_id")["was_revised"].any()
    return round(per_sample.mean() * 100, 2)


def latency_percentiles(df: pd.DataFrame, percentiles=(50, 75, 90, 95, 99)) -> pd.DataFrame:
    """Latency percentiles (ms) per agent step."""
    records = []
    for step, grp in df.groupby("agent_step"):
        row = {"agent_step": step}
        for p in percentiles:
            row[f"p{p}"] = int(np.percentile(grp["latency_ms"], p))
        records.append(row)
    return pd.DataFrame(records)


def sla_compliance(df: pd.DataFrame, sla_ms: int = 2000) -> pd.DataFrame:
    """Fraction of steps completing within the given SLA (default 2000ms)."""
    return (
        df.groupby("agent_step")
        .apply(lambda g: (g["latency_ms"] <= sla_ms).mean() * 100, include_groups=False)
        .round(2)
        .rename("sla_compliance_pct")
        .reset_index()
    )


def pipeline_summary(df: pd.DataFrame) -> dict:
    """Top-level KPI dict for dashboard / README."""
    return {
        "total_runs":        df["sample_id"].nunique(),
        "total_log_entries": len(df),
        "revision_rate_pct": revision_rate(df),
        "overall_error_rate_pct": round(df["has_error"].mean() * 100, 2),
        "mean_latency_ms":   round(df["latency_ms"].mean(), 1),
        "median_latency_ms": int(df["latency_ms"].median()),
        "p95_latency_ms":    int(np.percentile(df["latency_ms"], 95)),
        "top_error_type":    df[df["has_error"]]["error_type"].value_counts().idxmax()
                             if df["has_error"].any() else "none",
    }
