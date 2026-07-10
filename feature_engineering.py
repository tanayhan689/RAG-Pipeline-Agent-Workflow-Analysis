"""
feature_engineering.py
-----------------------
Builds ML-ready features from agent_workflow_logs for failure prediction.
Target: any_error (True/False) at the pipeline-run level.
"""

import pandas as pd
import numpy as np
from data_loader import get_pipeline_view

STEP_ORDER = ["retrieve", "generate", "validate", "revise", "finalize"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Returns:
        X : feature DataFrame (one row per sample_id)
        y : binary target — 1 if the run had any error, 0 otherwise
    """
    pipeline = get_pipeline_view(df)

    # ---- latency features ----
    latency_cols = [c for c in pipeline.columns if c.startswith("latency_")]
    pipeline["latency_total"]  = pipeline[latency_cols].sum(axis=1)
    pipeline["latency_max"]    = pipeline[latency_cols].max(axis=1)
    pipeline["latency_std"]    = pipeline[latency_cols].std(axis=1)
    pipeline["latency_range"]  = pipeline["latency_max"] - pipeline[latency_cols].min(axis=1)

    # ---- error flag features (per step) ----
    error_cols = [c for c in pipeline.columns if c.startswith("error_")]

    # ---- revision flag ----
    pipeline["revision_needed"] = pipeline["revision_needed"].astype(int)

    # ---- assemble X, y ----
    feature_cols = latency_cols + error_cols + [
        "latency_total", "latency_max", "latency_std", "latency_range",
        "revision_needed", "n_errors"
    ]
    X = pipeline[feature_cols].copy()

    # Convert bool cols to int
    bool_cols = X.select_dtypes(include="bool").columns
    X[bool_cols] = X[bool_cols].astype(int)

    y = pipeline["any_error"].astype(int)
    return X, y


def get_feature_names() -> list[str]:
    return (
        [f"latency_{s}" for s in STEP_ORDER]
        + [f"error_{s}" for s in STEP_ORDER]
        + ["latency_total", "latency_max", "latency_std", "latency_range",
           "revision_needed", "n_errors"]
    )
