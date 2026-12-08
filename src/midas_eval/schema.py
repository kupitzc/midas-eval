"""Canonical trial-level schemas and public dataset loaders for MIDAS-Eval.

Data -> Artifact Seam (Stage 1: Raw Logs -> Canonical Trial Table)
------------------------------------------------------------------
Why this file exists:
    Every downstream design audit and hierarchical model assumes one explicit,
    audited trial-level contract rather than ad-hoc column guessing. This module
    enforces required columns, coerces numeric/boolean fields safely, separates
    infrastructure crashes (`fatal_error_from`) from genuine task failures, and
    preserves explicit right-censoring flags (`is_censored_compute`) so timeout
    caps are never silently dropped or treated as uncensored observations.

Where to look first:
    - ``CANONICAL_AGENT_COLUMNS``: exact trial-table schema contract.
    - ``validate_agent_trials``: single entry gate called by all adapters/models.
    - ``load_metr_runs_jsonl``: reference loader for METR time-horizon logs.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

METR_TIME_HORIZON_1_1_URL = (
    "https://raw.githubusercontent.com/METR/eval-analysis-public/main/"
    "reports/time-horizon-1-1/data/raw/runs.jsonl"
)

CANONICAL_AGENT_COLUMNS = (
    "run_id",
    "model",
    "scaffold",
    "suite",
    "task_family",
    "task_id",
    "human_minutes",
    "score_binarized",
    "tokens_count",
    "elapsed_seconds",
    "time_limit_seconds",
    "compute_value",
    "compute_cap",
    "is_right_censored",
    "fatal_error_from",
)


def validate_agent_trials(
    df: pd.DataFrame,
    *,
    drop_fatal_errors: bool = False,
    require_accuracy: bool = True,
) -> pd.DataFrame:
    """Validate and standardize a trial-level AI agent evaluation table.

    Parameters
    ----------
    df:
        Input DataFrame containing at minimum model, scaffold, suite, task_family,
        task_id, human_minutes, and (when ``require_accuracy=True``) score_binarized.
    drop_fatal_errors:
        If True, filter out rows with a non-null ``fatal_error_from`` value.
        Default False preserves infrastructure failures so audit reports stay explicit.
    require_accuracy:
        If True (default), require strictly binary ``score_binarized in {0, 1}``.
        Set False for duration-only survival tables (e.g. DAIRA-20 U6) so no artificial
        binary outcome column is fabricated.
    """
    required = {
        "model",
        "scaffold",
        "suite",
        "task_family",
        "task_id",
        "human_minutes",
    }
    if require_accuracy:
        required.add("score_binarized")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Agent trial DataFrame is missing required columns: {sorted(missing)}")

    out = df.copy()

    if "run_id" not in out.columns:
        out["run_id"] = [f"trial_{i}" for i in range(len(out))]

    for col in ("run_id", "model", "scaffold", "suite", "task_family", "task_id"):
        out[col] = out[col].fillna("unknown").astype(str)

    out["human_minutes"] = pd.to_numeric(out["human_minutes"], errors="coerce")

    if (out["human_minutes"] <= 0).any() or out["human_minutes"].isna().any():
        raise ValueError("All rows must have strictly positive finite `human_minutes`.")

    if require_accuracy:
        out["score_binarized"] = pd.to_numeric(out["score_binarized"], errors="coerce")
        valid_scores = out["score_binarized"].isin([0, 1])
        if not valid_scores.all():
            raise ValueError("`score_binarized` must contain only 0 or 1 values.")
        out["score_binarized"] = out["score_binarized"].astype(int)
    elif "score_binarized" not in out.columns:
        out["score_binarized"] = -1
    else:
        sb = pd.to_numeric(out["score_binarized"], errors="coerce")
        out["score_binarized"] = sb.fillna(-1).astype(int)

    for opt_num in ("tokens_count", "elapsed_seconds", "time_limit_seconds", "compute_value", "compute_cap"):
        if opt_num not in out.columns:
            out[opt_num] = np.nan
        else:
            out[opt_num] = pd.to_numeric(out[opt_num], errors="coerce")

    if "fatal_error_from" not in out.columns:
        out["fatal_error_from"] = pd.Series([None] * len(out), dtype="object")

    # Default compute_value to tokens_count when positive, falling back to elapsed_seconds.
    if out["compute_value"].isna().all():
        has_tokens = out["tokens_count"].notna() & (out["tokens_count"] > 0)
        out["compute_value"] = np.where(has_tokens, out["tokens_count"], out["elapsed_seconds"])

    if "is_right_censored" not in out.columns:
        out["is_right_censored"] = False
    out["is_right_censored"] = out["is_right_censored"].fillna(False).astype(bool)

    # Sanity check: censored rows must have a positive cap when compute_value is present.
    censored_missing_cap = out["is_right_censored"] & out["compute_cap"].isna()
    if censored_missing_cap.any():
        out.loc[censored_missing_cap, "compute_cap"] = out.loc[
            censored_missing_cap, "compute_value"
        ]

    if drop_fatal_errors:
        out = out.loc[out["fatal_error_from"].isna()].reset_index(drop=True)

    return out


def fetch_metr_runs_jsonl(
    dest_path: str | Path,
    *,
    url: str = METR_TIME_HORIZON_1_1_URL,
    overwrite: bool = False,
) -> Path:
    """Download public METR eval-analysis-public ``runs.jsonl`` to ``dest_path``."""
    dest = Path(dest_path)
    if dest.exists() and not overwrite:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "midas-eval/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as fh:
        fh.write(resp.read())
    return dest


def _parse_metr_records(
    records: Iterable[dict],
    *,
    compute_metric: str = "tokens",
    censor_time_fraction: float = 0.98,
) -> pd.DataFrame:
    """Transform raw METR JSON records into the canonical MIDAS-Eval table."""
    rows = []
    for idx, rec in enumerate(records):
        started = rec.get("started_at")
        completed = rec.get("completed_at")
        elapsed_sec = np.nan
        if started is not None and completed is not None:
            diff_ms = float(completed) - float(started)
            if diff_ms > 0:
                elapsed_sec = diff_ms / 1000.0

        time_limit = rec.get("time_limit")
        time_limit_sec = float(time_limit) if time_limit is not None else np.nan
        tokens = rec.get("tokens_count")
        tokens_val = float(tokens) if (tokens is not None and float(tokens) > 0) else np.nan

        fatal_error = rec.get("fatal_error_from")
        # In METR public runs.jsonl, `usageLimits` denotes hitting a token/usage cap
        # (genuine right-censored compute termination), whereas `serverOrTask` denotes
        # an infrastructure failure that should be audited/excluded from capability fits.
        hit_usage_limit = fatal_error == "usageLimits"
        infra_error = None if (fatal_error is None or hit_usage_limit) else str(fatal_error)

        # Infer right-censoring from either wall-clock time_limit or usageLimits termination.
        hit_time_limit = bool(
            np.isfinite(elapsed_sec)
            and np.isfinite(time_limit_sec)
            and time_limit_sec > 0
            and elapsed_sec >= censor_time_fraction * time_limit_sec
        )
        is_censored = hit_time_limit or hit_usage_limit

        if compute_metric == "tokens":
            compute_val = tokens_val
            compute_cap = tokens_val if is_censored else np.nan
        elif compute_metric == "elapsed_seconds":
            compute_val = elapsed_sec
            if hit_time_limit:
                compute_cap = time_limit_sec
            elif hit_usage_limit:
                compute_cap = elapsed_sec
            else:
                compute_cap = np.nan
        else:
            raise ValueError(f"Unsupported compute_metric={compute_metric!r}; use 'tokens' or 'elapsed_seconds'.")

        human_minutes = rec.get("human_minutes")
        score_bin = rec.get("score_binarized")
        if human_minutes is None or float(human_minutes) <= 0 or score_bin is None:
            continue

        rows.append(
            {
                "run_id": rec.get("run_id") or f"metr_{idx}",
                "model": rec.get("alias") or rec.get("model") or "unknown",
                "scaffold": rec.get("scaffold") or "unspecified",
                "suite": rec.get("task_source") or "unspecified",
                "task_family": rec.get("task_family") or "unspecified",
                "task_id": rec.get("task_id") or f"task_{idx}",
                "human_minutes": float(human_minutes),
                "score_binarized": round(float(score_bin)),
                "tokens_count": tokens_val,
                "elapsed_seconds": elapsed_sec,
                "time_limit_seconds": time_limit_sec,
                "compute_value": compute_val,
                "compute_cap": compute_cap,
                "is_right_censored": is_censored,
                "fatal_error_from": infra_error,
            }
        )

    if not rows:
        raise ValueError("No valid trial rows parsed from METR records.")

    return validate_agent_trials(pd.DataFrame(rows), drop_fatal_errors=False)


def load_metr_runs_jsonl(
    path: str | Path,
    *,
    compute_metric: str = "tokens",
    drop_fatal_errors: bool = False,
) -> pd.DataFrame:
    """Load a local METR ``runs.jsonl`` file into the canonical MIDAS-Eval schema."""
    jsonl_path = Path(path)
    records = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    df = _parse_metr_records(records, compute_metric=compute_metric)
    if drop_fatal_errors:
        df = df.loc[df["fatal_error_from"].isna()].reset_index(drop=True)
    return df
