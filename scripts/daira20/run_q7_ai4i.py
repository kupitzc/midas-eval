#!/usr/bin/env python3
"""DAIRA-20 Q7 (UCI AI4I 2020 Synthetic Predictive Maintenance) v0.2 contract runner.

Explicitly labeled synthetic benchmark (Matzka 2020 random-walk milling simulator):
- Strictly excludes `UDI`, `Product ID`, and all 5 failure subtypes (`TWF, HDF, PWF, OSF, RNF`).
- Entity (`model`) = `Type` (L, M, H); `X_cov` = 5 z-scored train-only sensor covariates.
- Primary split: stratified 5-fold CV on `(Type, Machine failure)` across split_seeds (101, 202, 303).
- Prespecified sensitivity: contiguous 5-block sequence split by sorted `UDI`.
- Primary domain comparator: `HistGradientBoostingClassifier` (frozen inner-CV grid).
  Secondary linear diagnostic: L2-penalized logistic regression on identical features.
- Uncertainty: paired original-unit bootstrap over `UDI` averaging all 3 seed copies per cycle.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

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
        paired_original_unit_bootstrap_diff,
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
        paired_original_unit_bootstrap_diff,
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

Q7_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
Q7_FORBIDDEN_LEAKAGE_COLS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF", "Product ID")
Q7_SENSOR_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec("Air temperature [K]"),
    NumericFeatureSpec("Process temperature [K]"),
    NumericFeatureSpec("Rotational speed [rpm]"),
    NumericFeatureSpec("Torque [Nm]"),
    NumericFeatureSpec("Tool wear [min]"),
)
Q7_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q7_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "sigma_theta", "beta_cov")


def clean_ai4i_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate UCI AI4I 2020 table and strip forbidden failure-subtype and ID proxy columns."""
    sensor_cols = [s.col for s in Q7_SENSOR_SPECS]
    required = {"UDI", "Type", "Machine failure", *sensor_cols}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"AI4I DataFrame missing required columns: {sorted(missing)}")

    work = raw_df[list(required)].copy()
    n_raw = len(work)
    if work["UDI"].duplicated().any():
        raise ValueError("AI4I DataFrame contains duplicate UDI identifiers.")

    work["UDI"] = work["UDI"].astype(str).str.strip()
    work["Type"] = work["Type"].astype(str).str.strip().str.upper()
    work["Machine failure"] = pd.to_numeric(work["Machine failure"], errors="coerce")
    for col in sensor_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    bad_y = ~work["Machine failure"].isin([0, 1])
    bad_type = ~work["Type"].isin(["L", "M", "H"])
    bad_any = bad_y | bad_type | work[sensor_cols].isna().any(axis=1)
    n_dropped = int(bad_any.sum())
    clean = work.loc[~bad_any].copy()
    clean["score_binarized"] = clean["Machine failure"].astype(int)
    clean["udi_num"] = pd.to_numeric(clean["UDI"], errors="coerce").fillna(
        pd.Series(np.arange(len(clean)), index=clean.index)
    )
    clean = clean.sort_values(["udi_num", "UDI"], kind="mergesort").reset_index(drop=True)

    meta = {
        "is_synthetic_benchmark": True,
        "n_raw": n_raw,
        "n_dropped_invalid": n_dropped,
        "n_clean": len(clean),
        "failure_rate": float(clean["score_binarized"].mean()),
        "forbidden_cols_excluded": list(Q7_FORBIDDEN_LEAKAGE_COLS),
    }
    return clean, meta


def make_q7_stratified_folds(clean_df: pd.DataFrame, *, n_folds: int = 5, seed: int = 101) -> np.ndarray:
    """Deterministic stratified K-fold split on `(Type, score_binarized)`."""
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(len(clean_df), dtype=int)
    strata = clean_df["Type"].astype(str) + "::" + clean_df["score_binarized"].astype(str)
    for st in sorted(strata.unique().tolist()):
        idx = np.flatnonzero(strata.to_numpy() == st)
        perm = rng.permutation(idx)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % n_folds
    return fold_ids


def make_q7_sequence_block_folds(clean_df: pd.DataFrame, *, n_folds: int = 5) -> np.ndarray:
    """Prespecified contiguous 5-block sequence split by sorted UDI (random-walk sensitivity)."""
    n = len(clean_df)
    return np.array([min(n_folds - 1, int(i * n_folds // n)) for i in range(n)], dtype=int)


def _encode_type_and_x(df: pd.DataFrame, types: tuple[str, ...], X_num: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t_map = {t: i for i, t in enumerate(types)}
    # One-hot for L2 logistic; integer code + numeric for HistGBDT
    oh = np.zeros((len(df), len(types)), dtype=np.float64)
    cat_code = np.zeros((len(df), 1), dtype=np.float64)
    for r, t_lbl in enumerate(df["Type"].astype(str)):
        if t_lbl in t_map:
            oh[r, t_map[t_lbl]] = 1.0
            cat_code[r, 0] = float(t_map[t_lbl])
        else:
            cat_code[r, 0] = float(len(types))
    return np.hstack([X_num, oh]), np.hstack([X_num, cat_code])


def fit_q7_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_tr_num: np.ndarray,
    X_te_num: np.ndarray,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = Q7_L2_GRID,
) -> dict[str, Any]:
    """Fit Q7 summary (Type rate), primary HistGBDT, and secondary L2 logistic on identical features."""
    y_tr = train_df["score_binarized"].to_numpy(dtype=np.float64)

    # 1. Summary baseline: Laplace (+1, +2) unpooled Type failure rate
    g_p = (float(y_tr.sum()) + 1.0) / (float(len(y_tr)) + 2.0)
    t_stats = train_df.groupby("Type")["score_binarized"].agg(["sum", "count"])
    t_rate = {str(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0) for k, r in t_stats.iterrows()}
    p_summary = clip_probs(np.array([t_rate.get(str(t), g_p) for t in test_df["Type"]], dtype=np.float64))

    types = tuple(sorted(train_df["Type"].astype(str).unique().tolist()))
    X_tr_l2, X_tr_gbdt = _encode_type_and_x(train_df, types, X_tr_num)
    X_te_l2, X_te_gbdt = _encode_type_and_x(test_df, types, X_te_num)
    inner_f = make_q7_stratified_folds(train_df, n_folds=3, seed=seed + 10_000)

    # 2. Primary domain comparator: HistGradientBoostingClassifier (frozen grid)
    gbdt_res = fit_hist_gbdt_binary_cv(
        X_tr_gbdt,
        y_tr.astype(int),
        X_te_gbdt,
        inner_fold_ids=inner_f,
        categorical_indices=[X_tr_num.shape[1]],
        seed=seed,
    )

    # 3. Secondary linear diagnostic: L2 logistic regression on identical features
    best_l2: float | None = None
    best_cv = math.inf
    failed_l2s: list[float] = []
    for l2 in l2_grid:
        losses = []
        ok_all = True
        for f in range(3):
            vm = inner_f == f
            fm = ~vm
            if not np.any(vm) or not np.any(fm):
                continue
            sf = fit_l2_logistic(X_tr_l2[fm], y_tr[fm], l2_penalty=l2, fit_intercept=True)
            sp, sok = safe_predict_l2_logistic(sf, X_tr_l2[vm])
            if not sok:
                ok_all = False
                break
            losses.append(binary_nll_per_obs(y_tr[vm], sp))
        cv_nll = float(np.concatenate(losses).mean()) if (ok_all and losses) else math.nan
        if ok_all and math.isfinite(cv_nll) and cv_nll < best_cv:
            best_cv = cv_nll
            best_l2 = l2
        elif not ok_all:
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
            "model": df["Type"].astype(str),
            "scaffold": "ai4i",
            "suite": "ai4i_synthetic",
            "task_family": "milling",
            "task_id": "cycle",
            "human_minutes": 1.0,
            "score_binarized": df["score_binarized"].astype(int),
        }
    )


def evaluate_q7_dataset(
    raw_df: pd.DataFrame,
    *,
    split_mode: str = "stratified",  # "stratified" | "udi_sequence_blocks"
    n_folds: int = 5,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run Q7 UCI AI4I 2020 v0.2 contract pipeline (synthetic benchmark)."""
    if split_mode not in {"stratified", "udi_sequence_blocks"}:
        raise ValueError(f"Unsupported Q7 split_mode: {split_mode!r}; expected 'stratified' or 'udi_sequence_blocks'.")
    clean_df, clean_meta = clean_ai4i_df(raw_df)
    seeds_eff = split_seeds if split_mode == "stratified" else (split_seeds[0],)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=False,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        use_binomial_aggregation=None,  # auto row-level Bernoulli for X_cov!
        include_covariates=True,
        cov_prior_sd=1.0,
    )

    all_uids: list[str] = []
    all_sum: list[np.ndarray] = []
    all_dom: list[np.ndarray] = []
    all_l2: list[np.ndarray] = []
    all_mid: list[np.ndarray] = []
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(seeds_eff):
        folds = (
            make_q7_stratified_folds(clean_df, n_folds=n_folds, seed=seed)
            if split_mode == "stratified"
            else make_q7_sequence_block_folds(clean_df, n_folds=n_folds)
        )
        s_sum, s_dom, s_l2, s_mid = [], [], [], []
        s_y, s_pmid = [], []
        s_dom_ok, s_l2_ok = [], []
        fold_retries = []

        for f in range(n_folds):
            vm = folds == f
            tr_df = clean_df.loc[~vm].reset_index(drop=True)
            te_df = clean_df.loc[vm].reset_index(drop=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

            prep = fit_covariate_preprocessor(tr_df, Q7_SENSOR_SPECS)
            X_tr = transform_covariates(tr_df, prep)
            X_te = transform_covariates(te_df, prep)

            base = fit_q7_baselines(tr_df, te_df, X_tr, X_te, seed=seed + f)
            s_dom_ok.append(bool(base["domain_converged"]))
            s_l2_ok.append(bool(base["secondary_l2_converged"]))
            sum_l = binary_nll_per_obs(y_te, base["p_summary"])
            dom_l = binary_nll_per_obs(y_te, base["p_domain"])
            l2_l = binary_nll_per_obs(y_te, base["p_secondary_l2"])

            tr_design = build_agent_design(
                _to_agent_df(tr_df), drop_fatal_errors=False, X_cov=X_tr, cov_names=prep.feature_names
            )
            fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker, Q7_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
            )
            if status == "RUNTIME_CAPPED" or (status != "VALID_CONVERGED" and overall_status == "VALID_CONVERGED"):
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            s_sum.append(sum_l)
            s_dom.append(dom_l)
            s_l2.append(l2_l)
            if idata is None:
                continue

            p_draws = predict_agent_midas_draws(
                idata,
                tr_design,
                _to_agent_df(te_df),
                X_cov_test=X_te,
                include_scaffold_effects=False,
                include_suite_effects=False,
                include_task_family_effects=False,
                include_task_effects=False,
                include_horizon_term=False,
                seed=bootstrap_seed + s_idx * 10 + f,
            )
            _, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
            all_uids.extend(te_df["UDI"].astype(str).tolist())
            all_sum.append(sum_l)
            all_dom.append(dom_l)
            all_l2.append(l2_l)
            all_mid.append(mid_l)
            s_mid.append(mid_l)
            s_y.append(y_te)
            s_pmid.append(p_bar)

        c_sum = np.concatenate(s_sum)
        c_dom = np.concatenate(s_dom)
        c_l2 = np.concatenate(s_l2)
        dom_ok_s = all(s_dom_ok)
        l2_ok_s = all(s_l2_ok)
        if len(s_mid) == len(s_sum):
            c_mid = np.concatenate(s_mid)
            mid_m: float | None = float(c_mid.mean())
            brier_s: float | None = binary_brier_score(np.concatenate(s_y), np.concatenate(s_pmid))
            ece_s: float | None = binary_ece(np.concatenate(s_y), np.concatenate(s_pmid))
        else:
            mid_m, brier_s, ece_s = None, None, None

        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_converged": True,
                "domain_converged": dom_ok_s,
                "secondary_l2_converged": l2_ok_s,
                "summary_nll": float(c_sum.mean()),
                "domain_nll": float(c_dom.mean()) if dom_ok_s else None,
                "secondary_l2_nll": float(c_l2.mean()) if l2_ok_s else None,
                "midas_nll": mid_m,
                "midas_brier": brier_s,
                "midas_ece": ece_s,
                "fold_retries": fold_retries,
            }
        )

    dom_valid = all(r["domain_converged"] for r in seed_reports)
    l2_valid = all(r["secondary_l2_converged"] for r in seed_reports)
    mean_sum = float(np.mean([r["summary_nll"] for r in seed_reports]))
    mean_dom: float | None = float(np.mean([r["domain_nll"] for r in seed_reports])) if dom_valid else None
    mean_l2: float | None = float(np.mean([r["secondary_l2_nll"] for r in seed_reports])) if l2_valid else None

    if all_mid and all(r["midas_nll"] is not None for r in seed_reports):
        c_s, c_d, c_l, c_m = np.concatenate(all_sum), np.concatenate(all_dom), np.concatenate(all_l2), np.concatenate(all_mid)
        boot_sum: dict[str, Any] | None = paired_original_unit_bootstrap_diff(all_uids, c_s, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps)
        boot_dom: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_uids, c_d, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if dom_valid else None
        )
        boot_l2: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_uids, c_l, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if l2_valid else None
        )
        mean_mid: float | None = float(np.mean([r["midas_nll"] for r in seed_reports]))
        brier_mean: float | None = float(np.mean([r["midas_brier"] for r in seed_reports]))
        ece_mean: float | None = float(np.mean([r["midas_ece"] for r in seed_reports]))
    else:
        boot_sum = boot_dom = boot_l2 = None
        mean_mid = brier_mean = ece_mean = None

    scorecard = evaluate_domain_scorecard(
        domain_id="Q7",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom if (dom_valid and mean_dom is not None) else math.nan,
        diagnostics={"clean_meta": clean_meta, "split_mode": split_mode, "domain_converged": dom_valid},
        ranking_sensitivity={"note": "Synthetic benchmark; within-generator interpolation only."},
    )
    return {
        "domain_id": "Q7",
        "split_mode": split_mode,
        "is_synthetic_benchmark": True,
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": True,
        "domain_converged": dom_valid,
        "secondary_l2_converged": l2_valid,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "secondary_l2_nll_mean": mean_l2,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": brier_mean,
        "midas_ece_mean": ece_mean,
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "bootstrap_vs_secondary_l2": boot_l2,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }
