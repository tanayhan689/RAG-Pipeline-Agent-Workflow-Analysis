# RAG Pipeline Agent Workflow Analysis

A comprehensive data science project analyzing the performance, reliability, and failure patterns of a **5-step Retrieval-Augmented Generation (RAG) agent pipeline**.

## Project Overview

This project analyzes logs from an agentic QA system that processes user questions through a structured pipeline:

```
User Question
     │
     ▼
[1] retriever_agent  ──► vector_db_search
     │
     ▼
[2] generator_agent  ──► llm_generation
     │
     ▼
[3] validator_agent  ──► validator_scoring
     │
     ▼
[4] refiner_agent    ──► answer_refiner
     │
     ▼
[5] finalizer_agent  ──► final_response_builder
     │
     ▼
  Final Answer
```

## Dataset

`data/agent_workflow_logs.csv` — 2,500 log entries across 500 pipeline runs.

| Column | Description |
|---|---|
| `log_id` | Unique log identifier |
| `sample_id` | Pipeline run ID (groups 5 steps) |
| `agent_step` | Step name (retrieve, generate, validate, revise, finalize) |
| `agent_name` | Agent responsible for the step |
| `input_text` | Input passed to the agent |
| `output_text` | Output produced by the agent |
| `tool_used` | Tool called by the agent |
| `step_status` | Outcome (success / revised) |
| `latency_ms` | Time taken in milliseconds |
| `error_flag` | Whether an error occurred (yes / no) |
| `error_type` | Type of error (none / low evidence / retrieval failure / missing citation / contradiction) |

## Notebooks

| Notebook | Description |
|---|---|
| `01_eda.ipynb` | Exploratory Data Analysis — distributions, patterns, step-level summaries |
| `02_performance_analysis.ipynb` | Latency profiling, bottleneck detection, SLA analysis |
| `03_failure_analysis.ipynb` | Error type breakdown, failure co-occurrence, per-agent reliability |
| `04_ml_failure_prediction.ipynb` | ML model to predict pipeline failures from step-level features |
| `05_pipeline_dashboard.ipynb` | Visual summary dashboard — all key metrics in one place |

## Source Modules (`src/`)

| File | Description |
|---|---|
| `data_loader.py` | Loads and validates the dataset |
| `feature_engineering.py` | Builds per-sample and per-step features for ML |
| `visualizations.py` | Reusable plotting functions |
| `metrics.py` | KPI computation (error rate, revision rate, latency percentiles) |

## Key Findings (Preview)

- **Revision rate**: ~39% of pipeline runs require a revision step
- **Error rate**: ~2.7% of individual steps encounter errors
- **Bottleneck**: `refiner_agent` has the highest mean latency (~1302ms)
- **Top error types**: `low evidence`, `retrieval failure`, `missing citation`
- **ML prediction**: Gradient Boosting achieves ~XX% accuracy on failure prediction

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

## Requirements

See `requirements.txt`

---

*This project was developed as part of a PhD research portfolio. Data represents synthetic agent workflow logs for a RAG-based QA system.*
