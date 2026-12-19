"""Native UK AISI `Inspect AI` (`.eval` zip archive and JSON) log adapter for MIDAS-Eval.

Reads standard `UKGovernmentBEIS/inspect_ai` evaluation archives (`.eval` ZIP containers
holding `header.json` + `samples/*.json`, as well as exported `.json` EvalLog files) and
maps every sample into the canonical `midas-eval` trial table—preserving:
  - Model name (`eval.model`) and solver/scaffold chain (`plan.steps`)
  - Suite (`eval.task`), task family (sample metadata or task prefix), and unique `task_id`
  - Binarized accuracy (`scores` supporting `C`/`I`, `1`/`0`, float thresholds, or custom scorer)
  - Token consumption (`model_usage` total/input+output tokens) and `working_time` / `total_time`
  - Exact right-censoring detection from Inspect's sample `limit` (`token`, `time`, `working`,
    `message`, `cost`, `operator`) or limit-exceeded stop events
  - Explicit separation of infrastructure `error`s (`fatal_error_from`) from agent failures.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from midas_eval.schema import validate_agent_trials


def _extract_scaffold_label(plan: dict[str, Any] | None) -> str:
    """Summarize Inspect's `plan.steps` solver pipeline into a deterministic scaffold label."""
    if not plan:
        return "unspecified"
    steps = plan.get("steps") or []
    names = []
    for step in steps:
        if isinstance(step, dict):
            solver = step.get("solver") or step.get("name")
            if solver:
                names.append(str(solver))
        elif isinstance(step, str):
            names.append(step)
    if names:
        return ",".join(names)
    if plan.get("name"):
        return str(plan["name"])
    return "unspecified"


def _extract_binary_score(
    scores: dict[str, Any] | None,
    *,
    scorer_name: str | None = None,
    pass_threshold: float = 0.5,
) -> int | None:
    """Convert Inspect sample `scores` dict into a binary 0/1 outcome."""
    if not scores:
        return None
    if scorer_name is not None:
        if scorer_name not in scores:
            return None
        score_obj = scores[scorer_name]
    else:
        score_obj = next(iter(scores.values()))

    val = score_obj.get("value") if isinstance(score_obj, dict) else score_obj
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(float(val) >= pass_threshold)
    if isinstance(val, str):
        norm = val.strip().upper()
        if norm in {"C", "CORRECT", "PASS", "PASSED", "TRUE", "YES", "1"}:
            return 1
        if norm in {"I", "INCORRECT", "FAIL", "FAILED", "FALSE", "NO", "0", "P", "PARTIAL"}:
            return 0
        try:
            return int(float(norm) >= pass_threshold)
        except ValueError:
            return None
    if isinstance(val, dict):
        # Multi-metric scorer dict (e.g., {"accuracy": 1.0})
        for sub_v in val.values():
            if isinstance(sub_v, (int, float, bool)):
                return int(float(sub_v) >= pass_threshold)
    return None


def _extract_tokens(model_usage: dict[str, Any] | None) -> float:
    """Sum total token usage across all model calls recorded on an Inspect sample."""
    if not model_usage or not isinstance(model_usage, dict):
        return float("nan")
    total = 0.0
    found = False
    for usage in model_usage.values():
        if not isinstance(usage, dict):
            continue
        if usage.get("total_tokens") is not None:
            total += float(usage["total_tokens"])
            found = True
        else:
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            if in_tok is not None or out_tok is not None:
                total += float(in_tok or 0.0) + float(out_tok or 0.0)
                found = True
    return total if (found and total > 0.0) else float("nan")


def _limit_kind(ltype: str) -> str:
    """Inspect limit type -> unit kind. ``working`` and wall-clock ``time`` are different clocks."""
    if "token" in ltype:
        return "token"
    if "working" in ltype:
        return "working"
    if "time" in ltype:
        return "time"
    return "other"


def _clock_limit(eval_config: dict[str, Any], kind: str) -> float:
    """The configured limit for one clock (``working`` or wall-clock ``time``), or NaN."""
    raw = eval_config.get("working_limit" if kind == "working" else "time_limit")
    return float(raw) if raw is not None else float("nan")


def _extract_limit_censoring(
    sample: dict[str, Any],
    eval_config: dict[str, Any],
    elapsed_sec: float,
    tokens_val: float,
    censor_fraction: float | None = 0.98,
) -> tuple[bool, float, float, str]:
    """Detect whether an Inspect sample hit a resource limit (right-censored compute).

    An explicit ``sample.limit`` always counts. ``censor_fraction`` also
    censors runs that used at least that fraction of a configured limit
    without a recorded stop (for older logs); ``None`` turns this off, so
    only recorded limit stops are censored.

    Returns ``(is_right_censored, time_limit_sec, token_limit, limit_kind)``, where
    ``limit_kind`` is ``"token"``, ``"working"`` (working-time limit), ``"time"``
    (wall-clock limit), ``"other"`` (a recorded limit of another kind, e.g. messages)
    or ``""`` (not censored). A limit's value is only a valid
    censoring point for compute measured in the same units.
    """
    time_limit_raw = eval_config.get("working_limit") or eval_config.get("time_limit")
    token_limit_raw = eval_config.get("token_limit")
    time_limit_sec = float(time_limit_raw) if time_limit_raw is not None else float("nan")
    token_limit = float(token_limit_raw) if token_limit_raw is not None else float("nan")

    # Inspect records explicit limit exceedance in sample["limit"] = {"type": ..., "limit": ...}
    limit_obj = sample.get("limit")
    explicit_limit = False
    kind = ""
    if isinstance(limit_obj, dict) and limit_obj.get("type"):
        explicit_limit = True
        ltype = str(limit_obj["type"]).lower()
        kind = _limit_kind(ltype)
        lval = limit_obj.get("limit")
        if lval is not None:
            if kind == "token":
                token_limit = float(lval)
            elif kind in ("working", "time"):
                time_limit_sec = float(lval)
        elif kind in ("working", "time"):
            time_limit_sec = _clock_limit(eval_config, kind)
    elif isinstance(limit_obj, str) and limit_obj.strip():
        explicit_limit = True
        ltype = limit_obj.strip().lower()
        kind = _limit_kind(ltype)
        if kind in ("working", "time"):
            time_limit_sec = _clock_limit(eval_config, kind)

    if censor_fraction is None:
        return explicit_limit, time_limit_sec, token_limit, kind
    hit_time = bool(
        np.isfinite(elapsed_sec)
        and np.isfinite(time_limit_sec)
        and time_limit_sec > 0
        and elapsed_sec >= censor_fraction * time_limit_sec
    )
    hit_tok = bool(
        np.isfinite(tokens_val)
        and np.isfinite(token_limit)
        and token_limit > 0
        and tokens_val >= censor_fraction * token_limit
    )
    if not kind:
        clock = "working" if eval_config.get("working_limit") else "time"
        kind = "token" if hit_tok else (clock if hit_time else "")
    return bool(explicit_limit or hit_time or hit_tok), time_limit_sec, token_limit, kind


def _parse_inspect_log_objects(
    header: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    source_name: str,
    compute_metric: str = "tokens",
    scorer_name: str | None = None,
    pass_threshold: float = 0.5,
    default_human_minutes: float = 30.0,
    censor_fraction: float | None = 0.98,
) -> list[dict[str, Any]]:
    """Convert parsed Inspect `header` + `samples` dicts into canonical MIDAS rows."""
    eval_meta = header.get("eval") or {}
    eval_config = eval_meta.get("config") or {}
    plan = header.get("plan") or {}

    model_name = str(eval_meta.get("model") or "unknown")
    suite_name = str(eval_meta.get("task") or Path(source_name).stem)
    scaffold_name = _extract_scaffold_label(plan)
    run_prefix = str(eval_meta.get("run_id") or eval_meta.get("task_id") or Path(source_name).stem)

    rows: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        sid = sample.get("id", idx)
        epoch = sample.get("epoch", 1)
        metadata = sample.get("metadata") or {}

        score_bin = _extract_binary_score(
            sample.get("scores"),
            scorer_name=scorer_name,
            pass_threshold=pass_threshold,
        )
        # Preserve rows with runtime errors cleanly for audit visibility
        err_obj = sample.get("error")
        fatal_error: str | None = None
        if isinstance(err_obj, dict):
            fatal_error = str(err_obj.get("message") or err_obj.get("type") or "inspect_error")[:120]
        elif isinstance(err_obj, str) and err_obj.strip():
            fatal_error = err_obj.strip()[:120]

        if score_bin is None:
            if fatal_error is not None:
                score_bin = 0
            else:
                continue

        tokens_val = _extract_tokens(sample.get("model_usage"))
        elapsed_raw = sample.get("working_time")
        elapsed_clock = "working"
        if elapsed_raw is None:
            elapsed_raw = sample.get("total_time")
            elapsed_clock = "time"
        elapsed_sec = float(elapsed_raw) if (elapsed_raw is not None and float(elapsed_raw) > 0) else float("nan")

        is_cens, time_limit_sec, token_limit, limit_kind = _extract_limit_censoring(
            sample, eval_config, elapsed_sec, tokens_val, censor_fraction=censor_fraction
        )

        if compute_metric == "tokens":
            compute_val = tokens_val
            if is_cens:
                # A time (or other) limit says nothing about tokens: censor at the use recorded.
                use_limit = limit_kind == "token" and np.isfinite(token_limit)
                compute_cap = token_limit if use_limit else tokens_val
            else:
                compute_cap = float("nan")
        elif compute_metric == "working_time":
            compute_val = elapsed_sec
            if is_cens:
                # only a limit on the same clock as the recorded elapsed time
                use_limit = limit_kind == elapsed_clock and np.isfinite(time_limit_sec)
                compute_cap = time_limit_sec if use_limit else elapsed_sec
            else:
                compute_cap = float("nan")
        else:
            raise ValueError(f"Unsupported compute_metric={compute_metric!r}; use 'tokens' or 'working_time'.")

        task_family = str(
            metadata.get("task_family")
            or metadata.get("category")
            or metadata.get("repo")
            or (str(sid).split("/")[0] if "/" in str(sid) else suite_name)
        )
        task_id = f"{suite_name}/{sid}" if "/" not in str(sid) else str(sid)

        hm_raw = metadata.get("human_minutes") or metadata.get("estimated_minutes")
        human_minutes = float(hm_raw) if (hm_raw is not None and float(hm_raw) > 0) else float(default_human_minutes)

        rows.append(
            {
                "run_id": f"{run_prefix}__{sid}__e{epoch}",
                "model": model_name,
                "scaffold": scaffold_name,
                "suite": suite_name,
                "task_family": task_family,
                "task_id": task_id,
                "human_minutes": human_minutes,
                "score_binarized": int(score_bin),
                "tokens_count": tokens_val,
                "elapsed_seconds": elapsed_sec,
                "time_limit_seconds": time_limit_sec,
                "compute_value": compute_val,
                "compute_cap": compute_cap,
                "is_right_censored": is_cens,
                "fatal_error_from": fatal_error,
            }
        )
    return rows


def _read_eval_with_inspect(log_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a ``.eval`` archive through ``inspect_ai`` (handles zstd entries)."""
    try:
        from inspect_ai.log import read_eval_log
    except ImportError as exc:
        raise ValueError(
            f"{log_path.name} uses a ZIP compression method this Python cannot read "
            "(zstd, written by recent Inspect versions). Install `inspect-ai` "
            "or convert the log first: `inspect log convert --to json`."
        ) from exc
    raw = read_eval_log(str(log_path)).model_dump(mode="json", exclude_none=True)
    samples = list(raw.pop("samples", None) or [])
    return raw, samples


def load_inspect_log(
    path: str | Path,
    *,
    compute_metric: str = "tokens",
    scorer_name: str | None = None,
    pass_threshold: float = 0.5,
    default_human_minutes: float = 30.0,
    censor_fraction: float | None = 0.98,
    drop_fatal_errors: bool = False,
) -> pd.DataFrame:
    """Load a single UK AISI `Inspect AI` `.eval` ZIP archive or `.json` log file."""
    log_path = Path(path)
    if not log_path.exists():
        raise FileNotFoundError(f"Inspect log not found: {log_path}")

    if zipfile.is_zipfile(log_path):
        try:
            with zipfile.ZipFile(log_path, "r") as zf:
                names = zf.namelist()
                if "header.json" not in names:
                    raise ValueError(f"ZIP archive {log_path.name} is missing Inspect `header.json`.")
                header = json.loads(zf.read("header.json").decode("utf-8"))
                sample_members = sorted(
                    n for n in names if n.startswith("samples/") and n.endswith(".json")
                )
                samples = [json.loads(zf.read(m).decode("utf-8")) for m in sample_members]
        except NotImplementedError:
            # Recent Inspect versions write zstd-compressed entries, which the
            # standard-library zipfile only reads from Python 3.14.
            header, samples = _read_eval_with_inspect(log_path)
    else:
        raw = json.loads(log_path.read_text(encoding="utf-8"))
        header = {k: v for k, v in raw.items() if k != "samples"}
        samples = list(raw.get("samples") or [])

    rows = _parse_inspect_log_objects(
        header,
        samples,
        source_name=log_path.name,
        compute_metric=compute_metric,
        scorer_name=scorer_name,
        pass_threshold=pass_threshold,
        default_human_minutes=default_human_minutes,
        censor_fraction=censor_fraction,
    )
    if not rows:
        raise ValueError(f"No valid scored samples parsed from Inspect log {log_path.name}.")
    return validate_agent_trials(pd.DataFrame(rows), drop_fatal_errors=drop_fatal_errors)


def load_inspect_eval_logs(
    path_or_dir: str | Path,
    *,
    pattern: str = "*.eval",
    compute_metric: str = "tokens",
    scorer_name: str | None = None,
    pass_threshold: float = 0.5,
    default_human_minutes: float = 30.0,
    censor_fraction: float | None = 0.98,
    drop_fatal_errors: bool = False,
) -> pd.DataFrame:
    """Pool a directory (or single file) of `Inspect AI` `.eval` / `.json` logs into one MIDAS table."""
    target = Path(path_or_dir)
    if target.is_file():
        return load_inspect_log(
            target,
            compute_metric=compute_metric,
            scorer_name=scorer_name,
            pass_threshold=pass_threshold,
            default_human_minutes=default_human_minutes,
        censor_fraction=censor_fraction,
            drop_fatal_errors=drop_fatal_errors,
        )

    files = sorted(target.rglob(pattern))
    if not files and pattern == "*.eval":
        files = sorted(target.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"No Inspect log files matching {pattern!r} found under {target}")

    frames = [
        load_inspect_log(
            f,
            compute_metric=compute_metric,
            scorer_name=scorer_name,
            pass_threshold=pass_threshold,
            default_human_minutes=default_human_minutes,
        censor_fraction=censor_fraction,
            drop_fatal_errors=drop_fatal_errors,
        )
        for f in files
    ]
    combined = pd.concat(frames, ignore_index=True)
    return validate_agent_trials(combined, drop_fatal_errors=drop_fatal_errors)
