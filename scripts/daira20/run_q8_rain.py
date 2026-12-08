#!/usr/bin/env python3
"""DAIRA-20 Q8 (Australian Rain Verification, 49 Weather Stations) v0.2 contract runner.

Immutable pin:
  git:tjkyner/australian-rain-prediction@4da78b87fb67d441ecd6e847b68bc768e00c852c:weatherAUS.csv

Contract rules:
- Seen-station chronological temporal verification (not unseen-station spatial extrapolation).
- Global calendar cutoff t* = 80th percentile of unique sorted Dates; forecast issued end of day t.
  Because RainTomorrow on date t is realized on t+1, Train = Date <= t* - 1 day (strict observability
  at t*), Test = Date >= t*. All stations for a date move together.
- Exact 12-column X_cov: z-scored Humidity3pm, Pressure3pm, Sunshine, WindGustSpeed, binary RainToday
  (missing imputed to 0.0), sin/cos(2*pi*Month/12), plus 5 explicit miss_* indicators.
- Entity (`model`) = Location (49 stations); Context (`scaffold`) = calendar quarter (Q1..Q4).
- Primary domain comparator: `HistGradientBoostingClassifier` (chronological inner 80/20 split).
  Secondary linear diagnostic: sparse L2 logistic on identical features + station/quarter.
- Uncertainty: paired contiguous 7-calendar-day all-station date-block bootstrap (L = 7 days).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

try:
    from scripts.daira20.common import (
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        binary_brier_score,
        binary_ece,
        binary_nll_per_obs,
        clip_probs,
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from scripts.daira20.covariates import (
        NumericFeatureSpec,
        fit_covariate_preprocessor,
        fit_hist_gbdt_binary_cv,
        transform_covariates,
    )
    from scripts.daira20.validate_registry import evaluate_domain_scorecard
except ImportError:
    from common import (  # type: ignore[no-redef]
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        binary_brier_score,
        binary_ece,
        binary_nll_per_obs,
        clip_probs,
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from covariates import (  # type: ignore[no-redef]
        NumericFeatureSpec,
        fit_covariate_preprocessor,
        fit_hist_gbdt_binary_cv,
        transform_covariates,
    )
    from validate_registry import evaluate_domain_scorecard  # type: ignore[no-redef]

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig

Q8_PINNED_URL = (
    "https://raw.githubusercontent.com/tjkyner/australian-rain-prediction/"
    "4da78b87fb67d441ecd6e847b68bc768e00c852c/weatherAUS.csv"
)
Q8_FEATURE_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec("Humidity3pm", emit_missing_indicator=True),
    NumericFeatureSpec("Pressure3pm", emit_missing_indicator=True),
    NumericFeatureSpec("Sunshine", emit_missing_indicator=True),
    NumericFeatureSpec("WindGustSpeed", emit_missing_indicator=True),
    NumericFeatureSpec("RainToday_num", emit_missing_indicator=True, is_binary_raw=True),
    NumericFeatureSpec("month_sin", is_binary_raw=True),
    NumericFeatureSpec("month_cos", is_binary_raw=True),
)
Q8_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q8_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "sigma_theta", "beta_acc_scaffold", "beta_cov")


def _parse_yes_no_nan(series: pd.Series) -> np.ndarray:
    out = np.full(len(series), np.nan, dtype=np.float64)
    for i, v in enumerate(series):
        if pd.isna(v):
            continue
        s = str(v).strip().lower()
        if s in {"yes", "1", "true"}:
            out[i] = 1.0
        elif s in {"no", "0", "false"}:
            out[i] = 0.0
    return out


def clean_rain_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate weatherAUS table, drop missing RainTomorrow, and derive calendar quarter/cyclical month."""
    required = {
        "Date",
        "Location",
        "Humidity3pm",
        "Pressure3pm",
        "Sunshine",
        "WindGustSpeed",
        "RainToday",
        "RainTomorrow",
    }
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Australian Rain DataFrame missing required columns: {sorted(missing)}")

    work = raw_df[list(required)].copy()
    n_raw = len(work)
    work["Date_dt"] = pd.to_datetime(work["Date"], errors="coerce")
    work["Location"] = work["Location"].astype(str).str.strip()
    rt_num = _parse_yes_no_nan(work["RainTomorrow"])
    work["RainTomorrow_num"] = rt_num
    work["RainToday_num"] = _parse_yes_no_nan(work["RainToday"])

    bad = work["Date_dt"].isna() | work["Location"].isin(["", "nan", "None"]) | (~np.isfinite(rt_num))
    n_dropped = int(bad.sum())
    clean = work.loc[~bad].copy()
    clean["score_binarized"] = clean["RainTomorrow_num"].astype(int)
    month = clean["Date_dt"].dt.month.to_numpy(dtype=np.float64)
    clean["month_sin"] = np.sin(2.0 * math.pi * month / 12.0)
    clean["month_cos"] = np.cos(2.0 * math.pi * month / 12.0)
    clean["quarter"] = "Q" + clean["Date_dt"].dt.quarter.astype(str)
    clean = clean.sort_values(["Date_dt", "Location"], kind="mergesort").reset_index(drop=True)
    n_dup_date_loc = int(clean.duplicated(subset=["Date_dt", "Location"], keep=False).sum())

    meta = {
        "n_raw": n_raw,
        "n_dropped_missing_target_or_date": n_dropped,
        "n_duplicate_date_location_rows": n_dup_date_loc,
        "n_clean": len(clean),
        "n_stations": int(clean["Location"].nunique()),
        "n_unique_dates": int(clean["Date_dt"].nunique()),
        "date_min": str(clean["Date_dt"].min().date()),
        "date_max": str(clean["Date_dt"].max().date()),
    }
    return clean, meta


def split_rain_chronological(
    clean_df: pd.DataFrame,
    *,
    train_fraction: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Global calendar cutoff t* with strict RainTomorrow observability: Train <= t*-1 day, Test >= t*."""
    uniq_dates = sorted(clean_df["Date_dt"].unique().tolist())
    cut_idx = round(train_fraction * len(uniq_dates))
    if cut_idx <= 1 or cut_idx >= len(uniq_dates):
        raise ValueError(f"Invalid date cutoff index {cut_idx} for {len(uniq_dates)} dates.")
    t_star = pd.Timestamp(uniq_dates[cut_idx])
    train_max_date = t_star - pd.Timedelta(days=1)

    train_df = clean_df.loc[clean_df["Date_dt"] <= train_max_date].reset_index(drop=True)
    test_df = clean_df.loc[clean_df["Date_dt"] >= t_star].reset_index(drop=True)
    n_buffer_excluded = len(clean_df) - len(train_df) - len(test_df)

    info = {
        "cutoff_t_star": str(t_star.date()),
        "train_max_date": str(train_max_date.date()),
        "n_buffer_excluded": int(n_buffer_excluded),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_train_dates": int(train_df["Date_dt"].nunique()),
        "n_test_dates": int(test_df["Date_dt"].nunique()),
    }
    return train_df, test_df, info


def _encode_q8_matrices(
    df: pd.DataFrame,
    locations: tuple[str, ...],
    quarters: tuple[str, ...],
    X_num: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    l_map = {k: i for i, k in enumerate(locations)}
    q_map = {k: i for i, k in enumerate(quarters)}
    n = len(df)
    n_l, n_q = len(locations), len(quarters)
    rows, cols, vals = [], [], []
    cat_cols = np.zeros((n, 2), dtype=np.float64)
    for r, (loc, qtr) in enumerate(zip(df["Location"].astype(str), df["quarter"].astype(str), strict=True)):
        if loc in l_map:
            rows.append(r)
            cols.append(l_map[loc])
            vals.append(1.0)
            cat_cols[r, 0] = float(l_map[loc])
        else:
            cat_cols[r, 0] = float(n_l)
        if qtr in q_map:
            rows.append(r)
            cols.append(n_l + q_map[qtr])
            vals.append(1.0)
            cat_cols[r, 1] = float(q_map[qtr])
        else:
            cat_cols[r, 1] = float(n_q)
    oh_sparse = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n_l + n_q), dtype=np.float64)
    X_l2 = sparse.hstack([sparse.csr_matrix(X_num), oh_sparse], format="csr")
    X_gbdt = np.hstack([X_num, cat_cols])
    return X_l2, X_gbdt


def fit_q8_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_tr_num: np.ndarray,
    X_te_num: np.ndarray,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = Q8_L2_GRID,
) -> dict[str, Any]:
    """Fit Q8 station climatology, primary HistGBDT (chronological inner split), and secondary L2 logistic."""
    y_tr = train_df["score_binarized"].to_numpy(dtype=np.float64)

    # 1. Summary baseline: training-window Laplace (+1, +2) station climatology
    g_p = (float(y_tr.sum()) + 1.0) / (float(len(y_tr)) + 2.0)
    loc_stats = train_df.groupby("Location")["score_binarized"].agg(["sum", "count"])
    loc_rate = {str(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0) for k, r in loc_stats.iterrows()}
    p_summary = clip_probs(np.array([loc_rate.get(str(loc), g_p) for loc in test_df["Location"]], dtype=np.float64))

    locations = tuple(sorted(train_df["Location"].astype(str).unique().tolist()))
    quarters = tuple(sorted(train_df["quarter"].astype(str).unique().tolist()))
    X_tr_l2, X_tr_gbdt = _encode_q8_matrices(train_df, locations, quarters, X_tr_num)
    X_te_l2, X_te_gbdt = _encode_q8_matrices(test_df, locations, quarters, X_te_num)

    # Chronological inner 80/20 date cutoff on training window
    tr_dates = sorted(train_df["Date_dt"].unique().tolist())
    inner_date_cut = tr_dates[min(len(tr_dates) - 1, max(1, round(0.80 * len(tr_dates))))]
    inner_cut = int((train_df["Date_dt"] < inner_date_cut).sum())

    # 2. Primary domain comparator: HistGBDT with native categorical Location + quarter
    gbdt_res = fit_hist_gbdt_binary_cv(
        X_tr_gbdt,
        y_tr.astype(int),
        X_te_gbdt,
        chronological_inner_cut=inner_cut,
        categorical_indices=[X_tr_num.shape[1], X_tr_num.shape[1] + 1],
        seed=seed,
    )

    # 3. Secondary linear diagnostic: sparse L2 logistic regression
    best_l2: float | None = None
    best_v = math.inf
    failed_l2s: list[float] = []
    for l2 in l2_grid:
        if 0 < inner_cut < len(y_tr):
            sf = fit_l2_logistic(X_tr_l2[:inner_cut], y_tr[:inner_cut], l2_penalty=l2, fit_intercept=True)
            sp, sok = safe_predict_l2_logistic(sf, X_tr_l2[inner_cut:])
            v_nll = float(binary_nll_per_obs(y_tr[inner_cut:], sp).mean()) if sok else math.nan
        else:
            sok, v_nll = True, 0.0
        if sok and math.isfinite(v_nll) and v_nll < best_v:
            best_v = v_nll
            best_l2 = l2
        elif not sok:
            failed_l2s.append(float(l2))
    if best_l2 is None:
        best_l2 = float(max(l2_grid))
    l2_fit = fit_l2_logistic(X_tr_l2, y_tr, l2_penalty=best_l2, fit_intercept=True)
    p_l2, l2_ok = safe_predict_l2_logistic(l2_fit, X_te_l2)

    return {
        "p_summary": p_summary,
        "p_domain": gbdt_res["p_test"],
        "p_secondary_l2": p_l2,
        "summary_converged": True,
        "domain_converged": bool(gbdt_res["converged"]),
        "secondary_l2_converged": l2_ok,
        "selected_gbdt_cfg": gbdt_res["selected_cfg"],
        "gbdt_inner_failed": gbdt_res["inner_failed_cfgs"],
        "selected_l2": float(best_l2),
        "l2_inner_failed": failed_l2s,
    }


def _to_agent_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": df["Location"].astype(str),
            "scaffold": df["quarter"].astype(str),
            "suite": "aus_rain",
            "task_family": "meteorology",
            "task_id": "rain_tomorrow",
            "human_minutes": 1.0,
            "score_binarized": df["score_binarized"].astype(int),
        }
    )


def evaluate_q8_dataset(
    raw_df: pd.DataFrame,
    *,
    train_fraction: float = 0.80,
    date_block_days: int = 7,
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run Q8 Australian Rain Verification v0.2 contract pipeline."""
    clean_df, clean_meta = clean_rain_df(raw_df)
    train_df, test_df, split_info = split_rain_chronological(clean_df, train_fraction=train_fraction)
    y_te = test_df["score_binarized"].to_numpy(dtype=np.float64)

    prep = fit_covariate_preprocessor(train_df, Q8_FEATURE_SPECS)
    X_tr = transform_covariates(train_df, prep)
    X_te = transform_covariates(test_df, prep)

    base = fit_q8_baselines(train_df, test_df, X_tr, X_te, seed=101)
    sum_l = binary_nll_per_obs(y_te, base["p_summary"])
    dom_l = binary_nll_per_obs(y_te, base["p_domain"])
    l2_l = binary_nll_per_obs(y_te, base["p_secondary_l2"])

    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        use_binomial_aggregation=None,
        include_covariates=True,
        cov_prior_sd=1.0,
    )
    tr_design = build_agent_design(
        _to_agent_df(train_df), drop_fatal_errors=False, X_cov=X_tr, cov_names=prep.feature_names
    )
    fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, 0)
    status, idata, retry_logs = run_with_convergence_retry(
        fit_worker, Q8_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
    )

    dom_valid = bool(base["domain_converged"])
    l2_valid = bool(base["secondary_l2_converged"])
    mean_sum = float(sum_l.mean())
    mean_dom: float | None = float(dom_l.mean()) if dom_valid else None
    mean_l2: float | None = float(l2_l.mean()) if l2_valid else None

    if idata is not None:
        p_draws = predict_agent_midas_draws(
            idata,
            tr_design,
            _to_agent_df(test_df),
            X_cov_test=X_te,
            include_scaffold_effects=True,
            include_suite_effects=False,
            include_task_family_effects=False,
            include_task_effects=False,
            include_horizon_term=False,
            seed=bootstrap_seed,
        )
        mid_mean: float | None
        mid_mean, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
        # All-station contiguous L-day synoptic blocks
        t0_dt = test_df["Date_dt"].min()
        block_ids = [f"week_{int((dt - t0_dt).days // date_block_days):04d}" for dt in test_df["Date_dt"]]
        boot_sum: dict[str, Any] | None = paired_cluster_bootstrap_diff(
            block_ids, sum_l, mid_l, seed=bootstrap_seed, n_boot=bootstrap_reps
        )
        boot_dom: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(block_ids, dom_l, mid_l, seed=bootstrap_seed, n_boot=bootstrap_reps)
            if dom_valid
            else None
        )
        boot_l2: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(block_ids, l2_l, mid_l, seed=bootstrap_seed, n_boot=bootstrap_reps)
            if l2_valid
            else None
        )
        brier: float | None = binary_brier_score(y_te, p_bar)
        ece: float | None = binary_ece(y_te, p_bar)
    else:
        mid_mean = brier = ece = None
        boot_sum = boot_dom = boot_l2 = None

    scorecard = evaluate_domain_scorecard(
        domain_id="Q8",
        execution_status=status,
        score_family="binary_nll",
        midas_score=mid_mean,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom if (dom_valid and mean_dom is not None) else math.nan,
        diagnostics={"clean_meta": clean_meta, "split_info": split_info, "domain_converged": dom_valid},
        ranking_sensitivity={"note": "Seen-station probabilistic weather verification."},
    )
    return {
        "domain_id": "Q8",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": True,
        "domain_converged": dom_valid,
        "secondary_l2_converged": l2_valid,
        "selected_gbdt_cfg": base["selected_gbdt_cfg"],
        "selected_l2": base["selected_l2"],
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "secondary_l2_nll_mean": mean_l2,
        "midas_nll_mean": mid_mean,
        "midas_brier": brier,
        "midas_ece": ece,
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "bootstrap_vs_secondary_l2": boot_l2,
        "clean_meta": clean_meta,
        "split_info": split_info,
        "retry_logs": retry_logs,
    }
