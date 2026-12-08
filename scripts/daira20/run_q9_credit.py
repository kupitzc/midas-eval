#!/usr/bin/env python3
"""DAIRA-20 Q9 (UCI Default of Credit Card Clients, UCI 350) v0.2 contract runner.

Source pin:
  https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
  -> `default of credit card clients.xls` (sheet 'Data', row-2 headers via pinned `xlrd`)

Contract rules:
- Within-cohort held-out account prediction (not future macroeconomic period transport).
- Exact repayment columns: PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6 (UCI 350 has NO PAY_1!).
- Fixed special-category normalization:
    EDUCATION: {1: grad, 2: univ, 3: hs, other -> other}
    MARRIAGE:  {1: married, 2: single, other -> other}
- Entity (`model`) = `EDUCATION x MARRIAGE x train_limit_quartile` (quartiles fitted strictly
  inside each training fold with `[-inf, q25, q50, q75, +inf]` outer edges).
- Exact 21-column X_cov: z-scored log1p(LIMIT_BAL), AGE, PAY_0, PAY_2..PAY_6, BILL_AMT1..6,
  log1p(max(PAY_AMT1..6, 0)), binary SEX_female.
- Stratified 5-fold account CV (split_seeds=(101, 202, 303)), original-unit bootstrap over ID.
- Primary domain comparator: `HistGradientBoostingClassifier` (frozen inner-CV grid);
  secondary linear diagnostic: L2 logistic regression on identical features.
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path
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

Q9_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
Q9_PAY_COLS: tuple[str, ...] = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
Q9_BILL_COLS: tuple[str, ...] = ("BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6")
Q9_PAYAMT_COLS: tuple[str, ...] = ("PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6")

Q9_FEATURE_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec("LIMIT_BAL", transform="log1p_nonneg"),
    NumericFeatureSpec("AGE"),
    *(NumericFeatureSpec(c) for c in Q9_PAY_COLS),
    *(NumericFeatureSpec(c) for c in Q9_BILL_COLS),
    *(NumericFeatureSpec(c, transform="log1p_nonneg") for c in Q9_PAYAMT_COLS),
    NumericFeatureSpec("SEX_female", is_binary_raw=True),
)
Q9_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q9_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "sigma_theta", "beta_cov")


def load_uci350_xls(xls_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read UCI 350 `.xls` workbook sheet 'Data' (header row index 1 -> row 2) via pinned `xlrd`."""
    import xlrd

    wb = xlrd.open_workbook(str(xls_path))
    if "Data" not in wb.sheet_names():
        raise ValueError(f"UCI 350 workbook missing sheet 'Data'; found {wb.sheet_names()}.")
    sh = wb.sheet_by_name("Data")
    header = [str(sh.cell_value(1, c)).strip() for c in range(sh.ncols)]
    rows = [
        {header[c]: sh.cell_value(r, c) for c in range(sh.ncols)}
        for r in range(2, sh.nrows)
    ]
    df = pd.DataFrame(rows)
    meta = {
        "xls_sheet": "Data",
        "xls_header_row": 2,
        "xlrd_version": getattr(xlrd, "__version__", "unknown"),
        "n_rows_loaded": len(df),
        "columns": header,
    }
    return df, meta


def clean_credit_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate UCI 350 credit table, normalize EDUCATION/MARRIAGE, and check PAY_0, PAY_2..PAY_6."""
    work = raw_df.copy()
    # Normalize target column alias cleanly
    target_col = None
    for cand in ("default payment next month", "default_payment_next_month", "Y"):
        if cand in work.columns:
            target_col = cand
            break
    if target_col is None:
        raise ValueError("UCI 350 table missing target column `default payment next month`.")

    num_cols = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *Q9_PAY_COLS, *Q9_BILL_COLS, *Q9_PAYAMT_COLS]
    required = {"ID", target_col, *num_cols}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"UCI 350 table missing required columns: {sorted(missing)}")

    n_raw = len(work)
    work["ID"] = work["ID"].map(
        lambda v: (
            ""
            if pd.isna(v)
            else (str(round(float(v))) if isinstance(v, (int, float)) else str(v).strip())
        )
    )
    if work["ID"].duplicated().any():
        raise ValueError("UCI 350 table contains duplicate account IDs.")

    for c in num_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work["y_num"] = pd.to_numeric(work[target_col], errors="coerce")

    bad = work[num_cols].isna().any(axis=1) | (~work["y_num"].isin([0, 1]))
    n_dropped = int(bad.sum())
    clean = work.loc[~bad].copy()
    clean["score_binarized"] = clean["y_num"].astype(int)
    clean["SEX_female"] = (clean["SEX"].round().astype(int) == 2).astype(np.float64)

    edu_map = {1: "grad", 2: "univ", 3: "hs"}
    mar_map = {1: "married", 2: "single"}
    clean["edu_norm"] = clean["EDUCATION"].round().astype(int).map(lambda k: edu_map.get(k, "other"))
    clean["mar_norm"] = clean["MARRIAGE"].round().astype(int).map(lambda k: mar_map.get(k, "other"))

    pay_out_of_range = 0
    for pc in Q9_PAY_COLS:
        vals = clean[pc].to_numpy(dtype=np.float64)
        pay_out_of_range += int(((vals < -2) | (vals > 9)).sum())

    clean = clean.sort_values("ID", kind="mergesort").reset_index(drop=True)
    meta = {
        "n_raw": n_raw,
        "n_dropped_invalid": n_dropped,
        "n_clean": len(clean),
        "default_rate": float(clean["score_binarized"].mean()),
        "pay_cols_used": list(Q9_PAY_COLS),
        "n_pay_values_outside_minus2_to_9": pay_out_of_range,
    }
    return clean, meta


def _assign_limit_cohort(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, tuple[float, ...]]:
    """Compute training-only LIMIT_BAL quartile edges with `[-inf, +inf]` outer edges."""
    lim_tr = train_df["LIMIT_BAL"].to_numpy(dtype=np.float64)
    q25, q50, q75 = (float(x) for x in np.quantile(lim_tr, [0.25, 0.50, 0.75]))
    edges = (-math.inf, q25, q50, q75, math.inf)

    def _bin(s: pd.Series) -> pd.Series:
        arr = s.to_numpy(dtype=np.float64)
        # digitize strictly monotonic internal cutpoints
        idx = np.searchsorted([q25, q50, q75], arr, side="right")
        return pd.Series([f"Q{int(k) + 1}" for k in idx], index=s.index)

    tr_c = train_df["edu_norm"].astype(str) + "::" + train_df["mar_norm"].astype(str) + "::" + _bin(train_df["LIMIT_BAL"])
    te_c = test_df["edu_norm"].astype(str) + "::" + test_df["mar_norm"].astype(str) + "::" + _bin(test_df["LIMIT_BAL"])
    return tr_c, te_c, edges


def make_q9_stratified_folds(clean_df: pd.DataFrame, *, n_folds: int = 5, seed: int = 101) -> np.ndarray:
    """Deterministic stratified K-fold split on `score_binarized`."""
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(len(clean_df), dtype=int)
    for y_val in (0, 1):
        idx = np.flatnonzero(clean_df["score_binarized"].to_numpy() == y_val)
        perm = rng.permutation(idx)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % n_folds
    return fold_ids


def _encode_cohort_and_x(
    cohorts_s: pd.Series,
    cohort_univ: tuple[str, ...],
    X_num: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    c_map = {k: i for i, k in enumerate(cohort_univ)}
    oh = np.zeros((len(cohorts_s), len(cohort_univ)), dtype=np.float64)
    cat = np.zeros((len(cohorts_s), 1), dtype=np.float64)
    for r, lbl in enumerate(cohorts_s.astype(str)):
        if lbl in c_map:
            oh[r, c_map[lbl]] = 1.0
            cat[r, 0] = float(c_map[lbl])
        else:
            cat[r, 0] = float(len(cohort_univ))
    return np.hstack([X_num, oh]), np.hstack([X_num, cat])


def fit_q9_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tr_cohort: pd.Series,
    te_cohort: pd.Series,
    X_tr_num: np.ndarray,
    X_te_num: np.ndarray,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = Q9_L2_GRID,
) -> dict[str, Any]:
    """Fit Q9 summary cohort rate, primary HistGBDT, and secondary L2 logistic on identical features."""
    y_tr = train_df["score_binarized"].to_numpy(dtype=np.float64)
    g_p = (float(y_tr.sum()) + 1.0) / (float(len(y_tr)) + 2.0)
    c_df = pd.DataFrame({"c": tr_cohort.astype(str), "y": y_tr})
    c_stats = c_df.groupby("c")["y"].agg(["sum", "count"])
    c_rate = {str(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0) for k, r in c_stats.iterrows()}
    p_summary = clip_probs(np.array([c_rate.get(str(c), g_p) for c in te_cohort.astype(str)], dtype=np.float64))

    univ = tuple(sorted(tr_cohort.astype(str).unique().tolist()))
    X_tr_l2, X_tr_gbdt = _encode_cohort_and_x(tr_cohort, univ, X_tr_num)
    X_te_l2, X_te_gbdt = _encode_cohort_and_x(te_cohort, univ, X_te_num)
    inner_f = make_q9_stratified_folds(train_df, n_folds=3, seed=seed + 10_000)

    gbdt_res = fit_hist_gbdt_binary_cv(
        X_tr_gbdt,
        y_tr.astype(int),
        X_te_gbdt,
        inner_fold_ids=inner_f,
        categorical_indices=[X_tr_num.shape[1]],
        seed=seed,
    )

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
        "selected_l2": float(best_l2),
        "l2_inner_failed": failed_l2s,
    }


def _to_agent_df(df: pd.DataFrame, cohort_s: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": cohort_s.astype(str).to_numpy(),
            "scaffold": "credit",
            "suite": "uci350",
            "task_family": "default_pd",
            "task_id": "account",
            "human_minutes": 1.0,
            "score_binarized": df["score_binarized"].astype(int).to_numpy(),
        }
    )


def evaluate_q9_dataset(
    raw_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run Q9 UCI Credit Default v0.2 contract pipeline."""
    clean_df, clean_meta = clean_credit_df(raw_df)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=False,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        use_binomial_aggregation=None,
        include_covariates=True,
        cov_prior_sd=1.0,
    )

    all_ids: list[str] = []
    all_sum: list[np.ndarray] = []
    all_dom: list[np.ndarray] = []
    all_l2: list[np.ndarray] = []
    all_mid: list[np.ndarray] = []
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(split_seeds):
        folds = make_q9_stratified_folds(clean_df, n_folds=n_folds, seed=seed)
        s_sum, s_dom, s_l2, s_mid = [], [], [], []
        s_y, s_pmid = [], []
        s_dom_ok, s_l2_ok = [], []
        fold_retries = []

        for f in range(n_folds):
            vm = folds == f
            tr_df = clean_df.loc[~vm].reset_index(drop=True)
            te_df = clean_df.loc[vm].reset_index(drop=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

            tr_coh, te_coh, _ = _assign_limit_cohort(tr_df, te_df)
            prep = fit_covariate_preprocessor(tr_df, Q9_FEATURE_SPECS)
            X_tr = transform_covariates(tr_df, prep)
            X_te = transform_covariates(te_df, prep)

            base = fit_q9_baselines(tr_df, te_df, tr_coh, te_coh, X_tr, X_te, seed=seed + f)
            s_dom_ok.append(bool(base["domain_converged"]))
            s_l2_ok.append(bool(base["secondary_l2_converged"]))
            sum_l = binary_nll_per_obs(y_te, base["p_summary"])
            dom_l = binary_nll_per_obs(y_te, base["p_domain"])
            l2_l = binary_nll_per_obs(y_te, base["p_secondary_l2"])

            tr_design = build_agent_design(
                _to_agent_df(tr_df, tr_coh), drop_fatal_errors=False, X_cov=X_tr, cov_names=prep.feature_names
            )
            fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker, Q9_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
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
                _to_agent_df(te_df, te_coh),
                X_cov_test=X_te,
                include_scaffold_effects=False,
                include_suite_effects=False,
                include_task_family_effects=False,
                include_task_effects=False,
                include_horizon_term=False,
                seed=bootstrap_seed + s_idx * 10 + f,
            )
            _, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
            all_ids.extend(te_df["ID"].astype(str).tolist())
            all_sum.append(sum_l)
            all_dom.append(dom_l)
            all_l2.append(l2_l)
            all_mid.append(mid_l)
            s_mid.append(mid_l)
            s_y.append(y_te)
            s_pmid.append(p_bar)

        c_sum, c_dom, c_l2 = np.concatenate(s_sum), np.concatenate(s_dom), np.concatenate(s_l2)
        dom_ok_s = all(s_dom_ok)
        l2_ok_s = all(s_l2_ok)
        if len(s_mid) == len(s_sum):
            c_mid = np.concatenate(s_mid)
            mid_m: float | None = float(c_mid.mean())
            brier_s: float | None = binary_brier_score(np.concatenate(s_y), np.concatenate(s_pmid))
            ece_s: float | None = binary_ece(np.concatenate(s_y), np.concatenate(s_pmid))
        else:
            mid_m = brier_s = ece_s = None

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
        boot_sum: dict[str, Any] | None = paired_original_unit_bootstrap_diff(all_ids, c_s, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps)
        boot_dom: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_ids, c_d, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if dom_valid else None
        )
        boot_l2: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_ids, c_l, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if l2_valid else None
        )
        mean_mid: float | None = float(np.mean([r["midas_nll"] for r in seed_reports]))
        brier_mean: float | None = float(np.mean([r["midas_brier"] for r in seed_reports]))
        ece_mean: float | None = float(np.mean([r["midas_ece"] for r in seed_reports]))
    else:
        boot_sum = boot_dom = boot_l2 = None
        mean_mid = brier_mean = ece_mean = None

    scorecard = evaluate_domain_scorecard(
        domain_id="Q9",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom if (dom_valid and mean_dom is not None) else math.nan,
        diagnostics={"clean_meta": clean_meta, "domain_converged": dom_valid},
        ranking_sensitivity={"note": "Within-cohort account PD calibration (not future-period transport)."},
    )
    return {
        "domain_id": "Q9",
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
