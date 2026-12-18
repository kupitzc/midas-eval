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

from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
from hibayes.process import DataProcessor, process

from .design import audit_pair, largest_component_mask

if TYPE_CHECKING:
    from hibayes.analysis_state import AnalysisState
    from hibayes.ui import ModellingDisplay

OUTCOMES = ("success", "limit", "early_failure", "error")


def _log(display, msg: str) -> None:
    if display is not None:
        display.logger.info(msg)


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
) -> DataProcessor:
    """Label each run ``success``, ``limit``, ``early_failure`` or ``error``.

    Precedence: an infrastructure error wins, then success (score at or above
    ``success_threshold``), then a limit stop, and anything left is a run that
    stopped on its own with a wrong answer. ``has_error`` and ``hit_limit``
    are optional; without them those outcomes cannot be assigned.
    """

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [score_column], "classify_run_outcome")
        success = df[score_column].astype(float) >= success_threshold
        limit = df["hit_limit"].astype(bool) if "hit_limit" in df else False
        error = df["has_error"].astype(bool) if "has_error" in df else False
        out = np.select(
            [error, success, limit],
            ["error", "success", "limit"],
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
) -> DataProcessor:
    """Build time-to-success columns from run outcomes.

    ``event_time`` is the compute (or time) the run used. ``success_censored``
    is 1 when the run did *not* end in success, so its success time is only
    known to exceed ``event_time``:

    * ``success``: event observed at ``event_time``.
    * ``limit``: right-censored. With ``use_limit_value_for_censoring`` the
      censoring point is the larger of the use recorded and the limit hit.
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
        if (outcome == "error").any():
            raise ValueError(
                "prepare_time_to_event: runs with outcome 'error' are still present. "
                "Add drop_run_outcomes before this processor."
            )
        t = df[time_column].astype(float).to_numpy()
        if use_limit_value_for_censoring and "limit_value" in df:
            lim = df["limit_value"].astype(float).to_numpy()
            is_lim = (outcome == "limit").to_numpy()
            t = np.where(is_lim & np.isfinite(lim), np.fmax(t, lim), t)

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
) -> DataProcessor:
    """Expose per-attempt compute as a right-censored feature pair.

    For ``joint_accuracy_censored_compute``, accuracy stays in ``obs`` and
    compute goes to ``compute_obs`` / ``compute_censored``. Rows without a
    positive compute value are kept for accuracy and given a mask
    (``compute_mask`` = 0) so they drop out of the compute likelihood only.
    """

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        _require(df, [compute_column], "extract_censored_compute_features")
        c = df[compute_column].astype(float).to_numpy()
        if "limit_value" in df and hit_limit_column in df:
            lim = df["limit_value"].astype(float).to_numpy()
            hit = df[hit_limit_column].astype(bool).to_numpy()
            c = np.where(hit & np.isfinite(lim), np.fmax(np.nan_to_num(c, nan=0.0), lim), c)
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
) -> DataProcessor:
    """Check, before any fitting, that each crossed factor pair forms one connected graph.

    For every ``[row_factor, col_factor]`` pair (default ``[[model, task]]``)
    this finds the connected components of the incidence graph and stores a
    table ``design_connectedness`` with the verdict per pair, plus a table of
    component membership per disconnected pair.

    ``on_disconnected``:
      * ``warn``: log and continue.
      * ``raise``: stop the analysis. Use this in CI. (HiBayES pre-fit
        checkers only record ``fail`` and carry on, so a hard stop belongs here.)
      * ``keep_largest``: keep only rows in the component with the most
        observations, applied pair by pair, and log what was dropped.
    """
    pairs = pairs or [["model", "task"]]
    if on_disconnected not in ("warn", "raise", "keep_largest"):
        raise ValueError("on_disconnected must be 'warn', 'raise' or 'keep_largest'")

    def run(state: AnalysisState, display: ModellingDisplay | None = None) -> AnalysisState:
        df = state.processed_data
        verdicts, problems = [], []
        for row_f, col_f in pairs:
            rep = audit_pair(df, row_f, col_f)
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
            _log(display, rep.message())
            if rep.is_connected:
                continue
            problems.append(rep.message())
            state.add_table(rep.to_frame(), f"design_components_{row_f}_x_{col_f}")
            if on_disconnected == "keep_largest":
                mask = largest_component_mask(df, rep)
                _log(display, f"keep_largest: dropping {int((~mask).sum())} rows outside the largest {row_f} x {col_f} component")
                df = df.loc[mask].reset_index(drop=True)
        state.add_table(pd.DataFrame(verdicts), "design_connectedness")
        if problems and on_disconnected == "raise":
            raise ValueError("Design is disconnected:\n  " + "\n  ".join(problems))
        state.processed_data = df
        return state

    return run
