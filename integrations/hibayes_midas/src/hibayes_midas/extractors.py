"""Inspect log extractors: resource limits, runtime errors, and the solver chain.

HiBayES's ``base_extractor`` records the score of every sample. For agentic
evaluations two more facts decide how a sample should enter a model:

* Did the run stop because it hit a resource limit (tokens, time, messages,
  cost, ...)? Such a run did not finish, so its compute is *at least* the
  limit, and its failure is not evidence of inability at larger budgets.
* Did the run stop on an infrastructure error? Those failures say nothing
  about the model and are usually excluded.

Enable these next to ``base_extractor``::

    extractors:
      path: <path to hibayes_midas_plugin.py>
      enabled: [base_extractor, limit_extractor, error_extractor, scaffold_extractor]
"""

from __future__ import annotations

import math
from typing import Any

from hibayes.load import Extractor, extractor
from inspect_ai.log import EvalLog, EvalSample

NAN = float("nan")


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return NAN
    return out if math.isfinite(out) else NAN


def total_tokens(sample: EvalSample) -> float:
    """Total tokens across every model the sample called (input + output when no total)."""
    usage = getattr(sample, "model_usage", None) or {}
    total, found = 0.0, False
    for u in usage.values():
        t = getattr(u, "total_tokens", None)
        if t:
            total += float(t)
            found = True
            continue
        i, o = getattr(u, "input_tokens", None), getattr(u, "output_tokens", None)
        if i is not None or o is not None:
            total += float(i or 0) + float(o or 0)
            found = True
    return total if found and total > 0 else NAN


@extractor
def limit_extractor(near_limit_fraction: float | None = None) -> Extractor:
    """Record whether a sample hit a resource limit, and the compute it used.

    Inspect records an exceeded limit on ``sample.limit`` (``type`` and
    ``limit``). That record is the primary signal. Older logs may lack it;
    set ``near_limit_fraction`` (e.g. ``0.98``) to also treat runs whose token
    or working-time use came within that fraction of the configured limit as
    limit stops. It is off by default so nothing is inferred silently.

    Columns: ``hit_limit``, ``limit_type`` (``"none"`` if no limit was hit),
    ``limit_value``, ``limit_inferred``, ``total_tokens``, ``working_time``,
    ``total_time``, ``token_limit``, ``time_limit``, ``working_limit``,
    ``message_limit``.
    """
    if near_limit_fraction is not None and not 0 < near_limit_fraction <= 1:
        raise ValueError("near_limit_fraction must be in (0, 1]")

    def extract(sample: EvalSample, eval_log: EvalLog) -> dict[str, Any]:
        cfg = eval_log.eval.config
        tokens = total_tokens(sample)
        working = _num(sample.working_time)
        total = _num(sample.total_time)

        token_limit = _num(getattr(sample, "token_limit", None) or cfg.token_limit)
        time_limit = _num(getattr(sample, "time_limit", None) or cfg.time_limit)
        working_limit = _num(cfg.working_limit)
        message_limit = _num(getattr(sample, "message_limit", None) or cfg.message_limit)

        limit = sample.limit
        hit, inferred = limit is not None, False
        limit_type = str(limit.type) if limit is not None else "none"
        limit_value = _num(limit.limit) if limit is not None else NAN

        if not hit and near_limit_fraction is not None:
            f = near_limit_fraction
            if math.isfinite(tokens) and math.isfinite(token_limit) and tokens >= f * token_limit:
                hit, inferred, limit_type, limit_value = True, True, "token", token_limit
            elif (
                math.isfinite(working)
                and math.isfinite(working_limit)
                and working >= f * working_limit
            ):
                hit, inferred, limit_type, limit_value = True, True, "working", working_limit

        return {
            "hit_limit": bool(hit),
            "limit_type": limit_type,
            "limit_value": limit_value,
            "limit_inferred": bool(inferred),
            "total_tokens": tokens,
            "working_time": working,
            "total_time": total,
            "token_limit": token_limit,
            "time_limit": time_limit,
            "working_limit": working_limit,
            "message_limit": message_limit,
        }

    return extract


@extractor
def error_extractor(include_message: bool = False, max_message_chars: int = 200) -> Extractor:
    """Flag samples that ended on a runtime error rather than an agent outcome.

    Columns: ``has_error``, ``error_message``, ``error_retries`` (number of
    earlier attempts that errored and were retried).

    ``error_message`` is ``""`` unless ``include_message`` is set. Error text
    can carry prompts, paths or credentials from the run, so it is opt-in and
    truncated to ``max_message_chars``.
    """

    def extract(sample: EvalSample, eval_log: EvalLog) -> dict[str, Any]:
        err = sample.error
        message = ""
        if err is not None and include_message:
            message = str(getattr(err, "message", err))[:max_message_chars]
        return {
            "has_error": err is not None,
            "error_message": message,
            "error_retries": len(sample.error_retries or []),
        }

    return extract


@extractor
def scaffold_extractor(separator: str = ",") -> Extractor:
    """Name the solver chain (the agent scaffold) a run used, from ``eval_log.plan``.

    Column: ``scaffold`` (``"unspecified"`` when the plan is empty).
    """

    def extract(sample: EvalSample, eval_log: EvalLog) -> dict[str, Any]:
        plan = getattr(eval_log, "plan", None)
        steps = getattr(plan, "steps", None) or []
        names = [str(s.solver) for s in steps if getattr(s, "solver", None)]
        if names:
            label = separator.join(names)
        else:
            # Inspect's EvalPlan defaults its name to "plan", which names nothing
            name = str(getattr(plan, "name", "") or "")
            label = name if name and name != "plan" else "unspecified"
        return {"scaffold": label}

    return extract
