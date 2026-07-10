"""
data_loader.py
--------------
Loads and validates the agent_workflow_logs dataset.
"""

import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "agent_workflow_logs.csv"

EXPECTED_COLUMNS = [
    "log_id", "sample_id", "agent_step", "agent_name",
    "input_text", "output_text", "tool_used", "step_status",
    "latency_ms", "error_flag", "error_type"
]

AGENT_STEP_ORDER = ["retrieve", "generate", "validate", "revise", "finalize"]

AGENT_COLORS = {
    "retriever_agent":  "#4C72B0",
    "generator_agent":  "#DD8452",
    "validator_agent":  "#55A868",
    "refiner_agent":    "#C44E52",
    "finalizer_agent":  "#8172B2",
}

ERROR_COLORS = {
    "none":              "#55A868",
    "low evidence":      "#FFC107",
    "retrieval failure": "#C44E52",
    "missing citation":  "#DD8452",
    "contradiction":     "#8172B2",
}


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the agent workflow logs CSV and apply type coercions."""
    df = pd.read_csv(path)
    _validate(df)

    # Ordered categoricals for correct sort/groupby ordering
    df["agent_step"] = pd.Categorical(
        df["agent_step"], categories=AGENT_STEP_ORDER, ordered=True
    )

    # Boolean convenience columns
    df["has_error"]  = df["error_flag"] == "yes"
    df["was_revised"] = df["step_status"] == "revised"

    return df


def _validate(df: pd.DataFrame) -> None:
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty.")


def get_pipeline_view(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot to one row per sample_id, with per-step latency and error columns.
    Useful for sample-level ML features.
    """
    pivot_latency = (
        df.pivot_table(index="sample_id", columns="agent_step",
                       values="latency_ms", aggfunc="first")
        .add_prefix("latency_")
        .reset_index()
    )
    pivot_error = (
        df.pivot_table(index="sample_id", columns="agent_step",
                       values="has_error", aggfunc="first")
        .add_prefix("error_")
        .reset_index()
    )
    sample_meta = (
        df.groupby("sample_id")
        .agg(
            total_latency=("latency_ms", "sum"),
            any_error=("has_error", "any"),
            revision_needed=("was_revised", "any"),
            n_errors=("has_error", "sum"),
        )
        .reset_index()
    )
    pipeline_df = sample_meta.merge(pivot_latency, on="sample_id").merge(pivot_error, on="sample_id")
    return pipeline_df


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    print(df.dtypes)
