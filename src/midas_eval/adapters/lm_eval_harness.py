"""Adapter for EleutherAI `lm-evaluation-harness` (`--log_samples` JSONL) logs.

Boundary Contract (Contract A — Trial-Level Evidence):
  - Source: Outputs produced by `lm_eval --log_samples --output_path ...`
    (typically `samples_<task>_<timestamp>.jsonl`, or HuggingFace Open LLM Leaderboard
    item-level `details` JSONL/Parquet exports sharing the `doc_id` + metric convention).
  - Granularity: One row per `(model, task, doc_id)` item trial with exact binary metric
    (`exact_match`, `acc`, `acc_norm`, `pass@1`, or caller-specified `metric_key`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from midas_eval.schema import validate_agent_trials

DEFAULT_METRIC_KEYS = ("exact_match", "acc_norm", "acc", "pass@1", "correct", "score")


def _extract_metric_binary(
    rec: dict[str, Any],
    *,
    metric_key: str | None = None,
    pass_threshold: float = 0.5,
) -> int | None:
    """Extract a binary 0/1 outcome from an `lm-evaluation-harness` sample record."""
    keys = (metric_key,) if metric_key is not None else DEFAULT_METRIC_KEYS
    for k in keys:
        if k in rec and rec[k] is not None:
            val = rec[k]
            if isinstance(val, bool):
                return int(val)
            if isinstance(val, (int, float)):
                return int(float(val) >= pass_threshold)
    metrics = rec.get("metrics")
    if isinstance(metrics, dict):
        for k in keys:
            if k in metrics and metrics[k] is not None:
                val = metrics[k]
                if isinstance(val, (bool, int, float)):
                    return int(float(val) >= pass_threshold)
    return None


def _infer_task_from_filename(path: Path) -> str:
    stem = path.stem
    if stem.startswith("samples_"):
        body = stem[len("samples_") :]
        # Strip trailing ISO timestamp if present (e.g., _2026-01-15T12-00-00)
        parts = body.split("_202")
        return parts[0] if parts[0] else body
    return stem


def load_lm_eval_samples_jsonl(
    path: str | Path,
    *,
    model_name: str,
    task_name: str | None = None,
    suite_name: str = "lm_eval_harness",
    scaffold_name: str = "lm_eval_default",
    metric_key: str | None = None,
    pass_threshold: float = 0.5,
) -> pd.DataFrame:
    """Load one `lm-evaluation-harness` `--log_samples` JSONL file into canonical MIDAS trials."""
    p = Path(path)
    inferred_task = task_name or _infer_task_from_filename(p)
    rows: list[dict[str, Any]] = []

    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            y_bin = _extract_metric_binary(
                rec, metric_key=metric_key, pass_threshold=pass_threshold
            )
            if y_bin is None:
                continue
            doc_id = rec.get("doc_id", line_no)
            task_family = str(rec.get("task_name") or rec.get("subject") or inferred_task)
            task_id = f"{task_family}::{doc_id}"
            rows.append(
                {
                    "run_id": f"lmeval__{model_name}__{task_id}",
                    "model": str(model_name),
                    "scaffold": str(scaffold_name),
                    "suite": str(suite_name),
                    "task_family": task_family,
                    "task_id": task_id,
                    "human_minutes": 1.0,
                    "score_binarized": int(y_bin),
                    "tokens_count": float("nan"),
                    "elapsed_seconds": float("nan"),
                    "time_limit_seconds": float("nan"),
                    "compute_value": float("nan"),
                    "compute_cap": float("nan"),
                    "is_right_censored": False,
                    "fatal_error_from": None,
                }
            )

    if not rows:
        raise ValueError(f"No valid scored samples extracted from {p}")
    return validate_agent_trials(pd.DataFrame(rows), drop_fatal_errors=False)


def load_lm_eval_directory(
    entries: Iterable[tuple[str | Path, str, str | None]],
    *,
    suite_name: str = "lm_eval_harness",
    scaffold_name: str = "lm_eval_default",
    metric_key: str | None = None,
) -> pd.DataFrame:
    """Concatenate multiple `(jsonl_path, model_name, optional_task_name)` harness logs."""
    frames = [
        load_lm_eval_samples_jsonl(
            path,
            model_name=model_name,
            task_name=task_name,
            suite_name=suite_name,
            scaffold_name=scaffold_name,
            metric_key=metric_key,
        )
        for path, model_name, task_name in entries
    ]
    if not frames:
        raise ValueError("No `lm-evaluation-harness` files provided.")
    return validate_agent_trials(pd.concat(frames, ignore_index=True), drop_fatal_errors=False)
