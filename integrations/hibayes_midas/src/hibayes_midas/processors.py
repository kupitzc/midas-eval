"""Processors: run outcomes, time-to-event columns, and a hard pre-fit design gate.

Typical order for a survival analysis of agent runs::

    processors:
      - classify_run_outcome          # success / limit / early_failure / error
      - drop_run_outcomes: {outcomes: [error]}
      - prepare_time_to_event: {time_column: total_tokens, early_failure: competing}
      - audit_design_connectedness: {pairs: [[model, task]], on_disconnected: raise}
      - extract_features: {categorical_features: [model, task]}
      - extract_time_to_event_features

Row-dropping processors must run before ``extract_features`` so every
feature array lines up with the same rows.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
from hibayes.process import DataProcessor, process

from .design import audit_pair, largest_component_mask

if TYPE_CHECKING:
    from hibayes.analysis_state import AnalysisState
    from hibayes.ui import ModellingDisplay

OUTCOMES = ("success", "limit", "early_failure", "error", "missing_score")

# Which Inspect ``limit.type`` values are measured in the units of each column.
# A limit's value replaces a measurement only when the units match: a
# 100,000-token limit says nothing about how many seconds a run took.
LIMIT_TYPES_FOR_COLUMN: dict[str, tuple[str, ...]] = {
    "total_tokens": ("token",),
    "working_time": ("working",),
    "total_time": ("time",),
}


def _matching_limit_mask(df: pd.DataFrame, column: str, limit_types: list[str] | None) -> np.ndarray:
    """Rows whose recorded limit is in the same units as ``column``."""
    types = tuple(limit_types) if limit_types is not None else LIMIT_TYPES_FOR_COLUMN.get(column, ())
    if "limit_type" not in df or not types:
        return np.zeros(len(df), dtype=bool)
    return df["limit_type"].astype(str).isin(types).to_numpy()


def _log(display, msg: str) -> None:
    if display is not None:
        display.logger.info(msg)


def _warn(display, msg: str) -> None:
    """Warn through the display's logger, or as a Python warning when there is no display."""
    if display is not None:
        display.logger.warning(msg)
    else:
        warnings.warn(msg, UserWarning, stacklevel=3)


def _log_frame(t: np.ndarray) -> tuple[float, float]:
    """Median and spread of log time, so model priors work on a standardised log scale."""
    lt = np.log(t)
    return float(np.median(lt)), float(max(np.std(lt), 0.1))


def _require(df: pd.DataFrame, cols: list[str], who: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{who}: processed data is missing {missing}. Enable the matching hibayes_midas "
            f"extractor (limit_extractor / error_extractor). Available: {list(df.columns)}"
        )


@process
def classify_run_outcome(
    score_column: str = "score",
    success_threshold: float = 0.5,
    output_column: str = "run_outcome",
    on_missing_score: Literal["raise", "label", "early_failure"] = "raise",
) -> DataProcessor:
    """Label each run ``success``, ``limit``, ``early_failure`` or ``error``.

    Precedence: an infrastructure error wins, then success (score at or above
    ``success_threshold``), then a limit stop, and anything left is a run that
    stopped on its own with a wrong answer. ``has_error`` and ``hit_limit``
    are optional; without them those outcomes cannot be assigned.

    A missing score is never silently a failure. ``on_missing_score``:
    ``raise`` (default) stops; ``label`` marks those runs ``missing_score``
    (drop them with ``drop_run_outcomes``); ``early_failure`` counts them as
    wrong answers, if that is what a missing score means in your eval.
    Errored and limit-stopped runs may have no score; they are not affected.
    """
    if on_missing_score not in ("raise", "label", "early_failure"):
        raise ValueError("on_missing_score must be 'raise', 'label' or 'early_failure'")

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [score_column], "classify_run_outcome")
        score = pd.to_numeric(df[score_column], errors="coerce").astype(float)
        success = (score >= success_threshold).to_numpy()
        limit = df["hit_limit"].astype(bool).to_numpy() if "hit_limit" in df else np.zeros(len(df), bool)
        error = df["has_error"].astype(bool).to_numpy() if "has_error" in df else np.zeros(len(df), bool)
        missing = score.isna().to_numpy() & ~error & ~limit
        if missing.any() and on_missing_score == "raise":
            raise ValueError(
                f"classify_run_outcome: {int(missing.sum())} runs have no '{score_column}' and no "
                "error or limit. Set on_missing_score to 'label' or 'early_failure'."
            )
        missing_label = "missing_score" if on_missing_score == "label" else "early_failure"
        out = np.select(
            [error, success, limit, missing],
            ["error", "success", "limit", missing_label],
            default="early_failure",
        )
        df[output_column] = pd.Categorical(out, categories=list(OUTCOMES))
        counts = df[output_column].value_counts().to_dict()
        _log(display, f"Run outcomes: {counts}")
        return state

    return run


@process
def drop_run_outcomes(
    outcomes: list[str] | None = None, outcome_column: str = "run_outcome"
) -> DataProcessor:
    """Drop runs with the given outcomes (default: infrastructure ``error``)."""
    outcomes = outcomes or ["error"]

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [outcome_column], "drop_run_outcomes")
        keep = ~df[outcome_column].astype(str).isin(outcomes)
        _log(display, f"Dropped {int((~keep).sum())} runs with outcome in {outcomes}")
        state.processed_data = df.loc[keep].reset_index(drop=True)
        return state

    return run


@process
def prepare_time_to_event(
    time_column: str = "total_tokens",
    outcome_column: str = "run_outcome",
    early_failure: Literal["censor", "drop", "competing"] = "competing",
    use_limit_value_for_censoring: bool = True,
    limit_types: list[str] | None = None,
) -> DataProcessor:
    """Build time-to-success columns from run outcomes.

    ``event_time`` is the compute (or time) the run used. ``success_censored``
    is 1 when the run did *not* end in success, so its success time is only
    known to exceed ``event_time``:

    * ``success``: event observed at ``event_time``.
    * ``limit``: right-censored. With ``use_limit_value_for_censoring`` and a
      limit in the same units as ``time_column`` (``limit_types``; by default
      ``token`` for ``total_tokens``, ``working`` for ``working_time``,
      ``time`` for ``total_time``), the censoring point is the larger of the
      use recorded and the limit. A limit in other units (a time limit when
      counting tokens) still censors the run, at the use recorded.
    * ``early_failure`` (stopped on its own, wrong answer), set by
      ``early_failure``:

      - ``censor``: censored at its stop. Assumes it could still have
        succeeded with more compute.
      - ``drop``: removed.
      - ``competing``: kept as a *give-up* event. ``give_up_event`` is 1 for
        these rows, so a competing-risks model can fit a separate give-up
        hazard. For the success hazard they are censored, so the success
        parameters match ``censor``; what changes is the estimand (cumulative
        incidence of success, not net success time).

    Rows with missing or non-positive time are dropped and counted.
    """
    if early_failure not in ("censor", "drop", "competing"):
        raise ValueError("early_failure must be 'censor', 'drop' or 'competing'")

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [time_column, outcome_column], "prepare_time_to_event")
        outcome = df[outcome_column].astype(str)
        if outcome.isin(["error", "missing_score"]).any():
            raise ValueError(
                "prepare_time_to_event: runs with outcome 'error' or 'missing_score' are still "
                "present. Add drop_run_outcomes before this processor."
            )
        t = df[time_column].astype(float).to_numpy()
        if use_limit_value_for_censoring and "limit_value" in df:
            lim = df["limit_value"].astype(float).to_numpy()
            same_units = (outcome == "limit").to_numpy() & _matching_limit_mask(df, time_column, limit_types)
            t = np.where(same_units & np.isfinite(lim), np.fmax(t, lim), t)

        keep = np.isfinite(t) & (t > 0)
        if early_failure == "drop":
            keep &= (outcome != "early_failure").to_numpy()
        n_bad_time = int((~(np.isfinite(t) & (t > 0))).sum())

        df = df.loc[keep].reset_index(drop=True)
        outcome = df[outcome_column].astype(str)
        df["event_time"] = t[keep]
        df["success_censored"] = (outcome != "success").astype(np.int32)
        df["give_up_event"] = (
            (outcome == "early_failure") & (early_failure == "competing")
        ).astype(np.int32)
        state.processed_data = df
        _log(
            display,
            f"Time to event on '{time_column}': {len(df)} runs, "
            f"{int((outcome == 'success').sum())} successes, "
            f"{int((outcome == 'limit').sum())} limit-censored, "
            f"{int((outcome == 'early_failure').sum())} early failures ({early_failure}); "
            f"dropped {n_bad_time} rows with missing/non-positive time",
        )
        return state

    return run


@process
def extract_time_to_event_features(
    time_column: str = "event_time",
    censored_column: str = "success_censored",
    give_up_column: str = "give_up_event",
) -> DataProcessor:
    """Expose time-to-event columns as features: ``obs`` (time), ``censored``, ``give_up``."""

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [time_column, censored_column], "extract_time_to_event_features")
        t = df[time_column].to_numpy(dtype=np.float64)
        if not (np.isfinite(t).all() and (t > 0).all()):
            raise ValueError(
                f"extract_time_to_event_features: '{time_column}' must be finite and positive; "
                "run prepare_time_to_event first."
            )
        center, spread = _log_frame(t)
        feats = {
            "obs": jnp.asarray(t.astype(np.float32)),
            "censored": jnp.asarray(df[censored_column].to_numpy(dtype=np.int32)),
            "log_time_center": center,
            "log_time_scale": spread,
        }
        if give_up_column in df:
            feats["give_up"] = jnp.asarray(df[give_up_column].to_numpy(dtype=np.int32))
        state.features = {**(state.features or {}), **feats}
        _log(display, f"Extracted time-to-event features {sorted(feats)}")
        return state

    return run


@process
def extract_censored_compute_features(
    compute_column: str = "total_tokens",
    hit_limit_column: str = "hit_limit",
    obs_name: str = "compute_obs",
    censored_name: str = "compute_censored",
    limit_types: list[str] | None = None,
) -> DataProcessor:
    """Expose per-attempt compute as a right-censored feature pair.

    For ``joint_accuracy_censored_compute``, accuracy stays in ``obs`` and
    compute goes to ``compute_obs`` / ``compute_censored``. Rows without a
    positive compute value are kept for accuracy and given a mask
    (``compute_mask`` = 0) so they drop out of the compute likelihood only.

    Any limit stop censors compute. The limit's value is used as the
    censoring point only when it is in the same units as ``compute_column``
    (see ``prepare_time_to_event``); otherwise the recorded use is kept, and
    a missing value stays missing.
    """

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [compute_column], "extract_censored_compute_features")
        c = df[compute_column].astype(float).to_numpy()
        if "limit_value" in df and hit_limit_column in df:
            lim = df["limit_value"].astype(float).to_numpy()
            hit = df[hit_limit_column].astype(bool).to_numpy()
            same_units = hit & _matching_limit_mask(df, compute_column, limit_types) & np.isfinite(lim)
            c = np.where(same_units, np.fmax(np.nan_to_num(c, nan=0.0), lim), c)
        ok = np.isfinite(c) & (c > 0)
        cens = df[hit_limit_column].astype(bool).to_numpy() if hit_limit_column in df else np.zeros(len(df), bool)
        center, spread = _log_frame(c[ok]) if ok.any() else (0.0, 1.0)
        feats = {
            "compute_log_center": center,
            "compute_log_scale": spread,
            obs_name: jnp.asarray(np.where(ok, c, 1.0).astype(np.float32)),
            censored_name: jnp.asarray((cens & ok).astype(np.int32)),
            "compute_mask": jnp.asarray(ok),
        }
        state.features = {**(state.features or {}), **feats}
        _log(
            display,
            f"Compute features: {int(ok.sum())}/{len(df)} rows with compute, "
            f"{int((cens & ok).sum())} right-censored at a limit",
        )
        return state

    return run


@process
def audit_design_connectedness(
    pairs: list[list[str]] | None = None,
    on_disconnected: Literal["warn", "raise", "keep_largest"] = "warn",
    test: str | None = None,
) -> DataProcessor:
    """Check, before any fitting, that each crossed factor pair forms one connected graph.

    For every ``[row_factor, col_factor]`` pair (default ``[[model, task]]``)
    this finds the connected components of the incidence graph and stores a
    table ``design_connectedness`` with the verdict per pair, plus a table of
    component membership per disconnected pair. Rows missing either value of
    a pair are left out of that pair's check.

    ``test``: optional name of a boolean column marking held-out rows. Only
    the training rows are checked, because held-out rows give the likelihood
    nothing to connect components with.

    ``on_disconnected``:
      * ``warn``: warn and continue (a logger warning, or a Python
        ``UserWarning`` when there is no display).
      * ``raise``: stop the analysis. Use this in CI. (HiBayES pre-fit
        checkers only record ``fail`` and carry on, so a hard stop belongs here.)
      * ``keep_largest``: keep only rows in the component with the most
        training observations, applied pair by pair, and log what was dropped.
        A held-out row is kept only if both its levels are in that component.
    """
    pairs = pairs or [["model", "task"]]
    if on_disconnected not in ("warn", "raise", "keep_largest"):
        raise ValueError("on_disconnected must be 'warn', 'raise' or 'keep_largest'")
    for p in pairs:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(isinstance(x, str) for x in p) or p[0] == p[1]:
            raise ValueError(f"audit_design_connectedness: each pair must be two different column names, got {p!r}")

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        if df is None or len(df) == 0:
            raise ValueError("audit_design_connectedness: no rows to audit")

        def train_mask(frame: pd.DataFrame) -> pd.Series:
            if test is None:
                return pd.Series(True, index=frame.index)
            if test not in frame.columns:
                raise ValueError(
                    f"audit_design_connectedness: test column '{test}' not found. "
                    f"Available columns: {frame.columns.tolist()}"
                )
            return ~frame[test].astype(bool)

        def audit(frame: pd.DataFrame, row_f: str, col_f: str):
            train = frame.loc[train_mask(frame)]
            if len(train) == 0:
                raise ValueError("audit_design_connectedness: no training rows to audit")
            return audit_pair(train, row_f, col_f)

        verdicts, problems = [], []
        for row_f, col_f in pairs:
            rep = audit(df, row_f, col_f)
            verdicts.append(
                {
                    "pair": f"{row_f} x {col_f}",
                    "levels": f"{rep.n_rows} x {rep.n_cols}",
                    "observed_cells": rep.n_cells_observed,
                    "grid_coverage": round(rep.coverage, 4),
                    "components": rep.n_components,
                    "connected": rep.is_connected,
                }
            )
            if rep.is_connected:
                _log(display, rep.message())
                continue
            problems.append(rep.message())
            state.add_table(rep.to_frame(), f"design_components_{row_f}_x_{col_f}")
            if on_disconnected == "warn":
                _warn(display, rep.message())
            elif on_disconnected == "keep_largest":
                _log(display, rep.message())
                mask = largest_component_mask(df, rep, train_mask(df))
                _log(display, f"keep_largest: dropping {int((~mask).sum())} rows outside the largest {row_f} x {col_f} component")
                df = df.loc[mask].reset_index(drop=True)
        if on_disconnected == "keep_largest" and problems:
            # Dropping rows for one pair can split another; repeat until every pair holds.
            for _ in range(10):
                broken = [p for p in pairs if not audit(df, *p).is_connected]
                if not broken:
                    break
                for row_f, col_f in broken:
                    rep = audit(df, row_f, col_f)
                    df = df.loc[largest_component_mask(df, rep, train_mask(df))].reset_index(drop=True)
            else:
                raise ValueError("keep_largest did not reach a design connected in every pair")
            if len(df) == 0:
                raise ValueError("keep_largest left no rows")
            for v, (row_f, col_f) in zip(verdicts, pairs):
                v["connected_after_filter"] = audit(df, row_f, col_f).is_connected
        state.add_table(pd.DataFrame(verdicts), "design_connectedness")
        if problems and on_disconnected == "raise":
            raise ValueError("Design is disconnected:\n  " + "\n  ".join(problems))
        state.processed_data = df
        return state

    return run
