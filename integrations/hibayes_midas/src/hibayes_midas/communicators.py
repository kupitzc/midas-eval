"""Communicators: run-outcome tables, success-within-budget tables, judge agreement."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hibayes.analysis_state import AnalysisState
from hibayes.communicate import CommunicateResult, communicate
from hibayes.ui import Display

from .judge_agreement import judge_agreement


@communicate
def run_outcome_table(group_by: str = "model", outcome_column: str = "run_outcome"):
    """Per ``group_by`` level: runs, outcome shares, and median tokens of finished vs limit-stopped runs.

    Shows at a glance how much of each model's "failure rate" is limit stops,
    the share a plain binomial treats as ordinary failures.
    """

    def run(state: AnalysisState, display: Display | None = None) -> tuple[AnalysisState, CommunicateResult]:
        df = state.processed_data if state.processed_data is not None else state.data
        if df is None or outcome_column not in df or group_by not in df:
            if display:
                display.logger.info(f"run_outcome_table: needs '{group_by}' and '{outcome_column}' columns")
            return state, "NA"
        tab = pd.crosstab(df[group_by], df[outcome_column].astype(str))
        out = pd.DataFrame({"runs": tab.sum(axis=1)})
        for col in tab.columns:
            out[f"share_{col}"] = (tab[col] / out["runs"]).round(3)
        if "total_tokens" in df:
            outcome = df[outcome_column].astype(str)
            out["median_tokens_finished"] = df[outcome != "limit"].groupby(group_by)["total_tokens"].median()
            out["median_tokens_limit"] = df[outcome == "limit"].groupby(group_by)["total_tokens"].median()
        state.add_table(out.reset_index(), f"run_outcomes_by_{group_by}")
        return state, "pass"

    return run


_BUDGET_SUMMARIES = {
    "p_success_by_budget": "average over tasks",
    "p_success_by_budget_at_average_task": "at the average task",
}


@communicate
def success_within_budget_table(interval: float = 0.9, best_model: bool = False):
    """Posterior P(success within budget) per model and budget, from ``time_to_success_lognormal`` fits.

    One row per model, budget and summary. ``summary`` says which quantity the
    row is: ``average over tasks`` (average success across the tasks in the
    data) or ``at the average task`` (success for one task at the mean fitted
    task effect). Intervals are central posterior credible intervals.
    """

    def run(state: AnalysisState, display: Display | None = None) -> tuple[AnalysisState, CommunicateResult]:
        made = False
        tail = (1 - interval) / 2
        lo_name, hi_name = f"q{tail:.3f}", f"q{1 - tail:.3f}"
        for m in state.models:
            idata = m.inference_data
            if not m.is_fitted or idata is None or "p_success_by_budget" not in idata.posterior:
                continue
            parts = []
            for var, label in _BUDGET_SUMMARIES.items():
                if var not in idata.posterior:
                    continue
                da = idata.posterior[var]
                stacked = da.stack(draw_all=("chain", "draw"))
                dims = [d for d in da.dims if d not in ("chain", "draw")]
                mean = stacked.mean("draw_all").to_dataframe(name="mean")
                lo = stacked.quantile(tail, dim="draw_all").to_dataframe(name=lo_name)
                hi = stacked.quantile(1 - tail, dim="draw_all").to_dataframe(name=hi_name)
                table = pd.concat([mean["mean"], lo[lo_name], hi[hi_name]], axis=1).reset_index()
                table.insert(len(dims), "summary", label)
                parts.append(table[dims + ["summary", "mean", lo_name, hi_name]].round(4))
            state.add_table(pd.concat(parts, ignore_index=True), f"model_{m.model_name}_success_within_budget")
            made = True
        return state, "pass" if made else "NA"

    return run


@communicate
def judge_agreement_table(
    judge_a: str,
    judge_b: str,
    group_by: str | None = None,
    prior: list[float] | None = None,
    interval: float = 0.9,
):
    """Agreement of two binary judge columns: raw agreement, Cohen's kappa and PABAK with interval.

    PABAK (2 * agreement - 1) does not collapse when one judge passes nearly
    everything; the prevalence and bias indices show why kappa and raw
    agreement differ. Optionally split by ``group_by`` (e.g. model).
    """
    a_prior = tuple(prior) if prior else (1.0, 1.0)

    def run(state: AnalysisState, display: Display | None = None) -> tuple[AnalysisState, CommunicateResult]:
        df = state.processed_data if state.processed_data is not None else state.data
        missing = [c for c in (judge_a, judge_b, group_by) if c and c not in df]
        if missing:
            if display:
                display.logger.info(f"judge_agreement_table: missing columns {missing}")
            return state, "NA"
        groups = [("all", df)] if group_by is None else list(df.groupby(group_by))
        rows = []
        for key, sub in groups:
            res = judge_agreement(
                np.asarray(sub[judge_a], dtype=float),
                np.asarray(sub[judge_b], dtype=float),
                prior=a_prior,
                interval=interval,
            )
            rows.append({"group": key, **res.as_dict()})
        state.add_table(pd.DataFrame(rows).round(4), f"judge_agreement_{judge_a}_vs_{judge_b}")
        return state, "pass"

    return run
