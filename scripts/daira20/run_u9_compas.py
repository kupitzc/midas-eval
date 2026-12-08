#!/usr/bin/env python3
"""DAIRA-20 U9 (ProPublica COMPAS Recidivism Calibration & Subgroup-Slope Audit) v0.2 runner.

Immutable pin:
  git:propublica/compas-analysis@c062fbb5fa84f6c99d82f432c46b405f3a0ca5ec:compas-scores-two-years.csv

Contract rules:
- Bounded scientific scope: statistical predictive calibration & subgroup-slope audit of recorded
  Broward County `two_year_recid` (explicitly NOT a causal or normative fairness/sentencing conclusion).
- Standard ProPublica filter logged verbatim (`days_b_screening_arrest in [-30, 30]`, `is_recid != -1`,
  `c_charge_degree != 'O'`, `score_text != 'N/A'`).
- Mandatory non-collinear reference-coded subgroup calibration slopes via `X_cov`:
  - `z_decile_score` (reference slope for largest training subgroup, prior SD 1.0),
  - `z_priors_count` (prior SD 1.0), `z_age` (prior SD 1.0),
  - PLUS G-1 prespecified contrast columns `1[race == g] * z_decile_score` (prior SD 0.5).
  Subgroup slope estimands: s_ref = beta_score, s_g = beta_score + beta_g.
- Explicit group-feature access declared for every comparator:
  1. Summary (NO race, NO covariates): Laplace (+1,+2) empirical COMPAS decile_score (1..10) rate.
  2. Primary Domain (Group-Aware Matched-Info L2 Logistic): identical features as MIDAS.
  3. Secondary (Group-Blind L2 Logistic): c_charge_degree + z_decile_score + z_priors_count + z_age
     WITHOUT race or race x z_decile_score.
- Stratified 5-fold CV pooling `< 5`-row `(race, y)` strata into `"Other"` strictly for fold keys
  while retaining original `race` labels in modeling; paired original-unit bootstrap over defendant `id`.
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
        flatten_posterior_var,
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
        flatten_posterior_var,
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
        transform_covariates,
    )
    from validate_registry import evaluate_domain_scorecard  # type: ignore[no-redef]

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig

U9_PINNED_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "c062fbb5fa84f6c99d82f432c46b405f3a0ca5ec/compas-scores-two-years.csv"
)
U9_BASE_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec("decile_score"),
    NumericFeatureSpec("priors_count"),
    NumericFeatureSpec("age"),
)
U9_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
U9_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "theta", "sigma_theta", "beta_acc_scaffold", "beta_cov")


def clean_compas_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply standard ProPublica two-year filter and log every exclusion count verbatim."""
    required = {
        "id",
        "two_year_recid",
        "decile_score",
        "priors_count",
        "age",
        "c_charge_degree",
        "race",
        "days_b_screening_arrest",
        "is_recid",
        "score_text",
    }
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"COMPAS DataFrame missing required columns: {sorted(missing)}")

    work = raw_df[list(required)].copy()
    n_raw = len(work)
    work["id"] = work["id"].astype(str).str.strip()
    if work["id"].duplicated().any():
        raise ValueError("COMPAS DataFrame contains duplicate defendant IDs.")

    days = pd.to_numeric(work["days_b_screening_arrest"], errors="coerce")
    is_rec = pd.to_numeric(work["is_recid"], errors="coerce")
    c_deg = work["c_charge_degree"].astype(str).str.strip().str.upper()
    s_txt = work["score_text"].fillna("").astype(str).str.strip().str.upper()

    m_days = days.between(-30.0, 30.0)
    m_recid = is_rec.notna() & (is_rec != -1.0)
    m_deg = c_deg != "O"
    m_score = ~s_txt.isin(["", "N/A", "NAN", "NONE"])
    propublica_keep = m_days & m_recid & m_deg & m_score

    filt = work.loc[propublica_keep].copy()
    for col in ("two_year_recid", "decile_score", "priors_count", "age"):
        filt[col] = pd.to_numeric(filt[col], errors="coerce")
    filt["race"] = filt["race"].astype(str).str.strip()
    filt["c_charge_degree"] = filt["c_charge_degree"].astype(str).str.strip().str.upper()

    bad = (
        ~filt["two_year_recid"].isin([0, 1])
        | filt[["decile_score", "priors_count", "age"]].isna().any(axis=1)
        | filt["race"].isin(["", "nan", "None"])
        | (~filt["c_charge_degree"].isin(["F", "M"]))
    )
    clean = filt.loc[~bad].copy()
    clean["score_binarized"] = clean["two_year_recid"].astype(int)
    clean = clean.sort_values("id", kind="mergesort").reset_index(drop=True)

    meta = {
        "n_raw": n_raw,
        "n_excl_days_outside_30": int((~m_days).sum()),
        "n_excl_is_recid_neg1": int((~m_recid).sum()),
        "n_excl_charge_degree_O": int((~m_deg).sum()),
        "n_excl_score_text_na": int((~m_score).sum()),
        "n_excl_missing_core_after_propublica": int(bad.sum()),
        "n_clean": len(clean),
        "recid_rate": float(clean["score_binarized"].mean()),
        "race_counts": clean["race"].value_counts().to_dict(),
    }
    return clean, meta


def make_u9_stratified_folds(clean_df: pd.DataFrame, *, n_folds: int = 5, seed: int = 101) -> np.ndarray:
    """Stratified K-fold on `(race_strat, score_binarized)`, pooling `< n_folds` strata into 'Other'."""
    rng = np.random.default_rng(seed)
    raw_st = clean_df["race"].astype(str) + "::" + clean_df["score_binarized"].astype(str)
    counts = raw_st.value_counts().to_dict()
    st_pooled = np.array(
        [
            s if counts[s] >= n_folds else f"Other::{y}"
            for s, y in zip(raw_st.tolist(), clean_df["score_binarized"].tolist(), strict=True)
        ]
    )
    fold_ids = np.empty(len(clean_df), dtype=int)
    for st in sorted(set(st_pooled.tolist())):
        idx = np.flatnonzero(st_pooled == st)
        perm = rng.permutation(idx)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % n_folds
    return fold_ids


def build_u9_covariates(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[float, ...], str, tuple[str, ...]]:
    """Build non-collinear reference-coded subgroup-slope X_cov (prior_sd=1.0 base, 0.5 contrasts)."""
    prep = fit_covariate_preprocessor(train_df, U9_BASE_SPECS)
    X_tr_base = transform_covariates(train_df, prep)  # [z_decile, z_priors, z_age]
    X_te_base = transform_covariates(test_df, prep)

    # Largest training race subgroup is the deterministic reference level (tie-broken alphabetically)
    rc = train_df["race"].astype(str).value_counts()
    ref_group = min(rc.index.tolist(), key=lambda g: (-int(rc[g]), g))
    other_groups = tuple(sorted(g for g in rc.index.tolist() if g != ref_group))

    def _add_contrasts(df: pd.DataFrame, X_base: np.ndarray) -> np.ndarray:
        z_dec = X_base[:, 0]
        r_arr = df["race"].astype(str).to_numpy()
        cols = [X_base]
        for g in other_groups:
            cols.append(((r_arr == g).astype(np.float64) * z_dec)[:, None])
        return np.hstack(cols)

    X_tr = _add_contrasts(train_df, X_tr_base)
    X_te = _add_contrasts(test_df, X_te_base)
    names = (*prep.feature_names, *(f"slope_diff::{g}" for g in other_groups))
    prior_sds = (1.0, 1.0, 1.0, *([0.5] * len(other_groups)))
    return X_tr, X_te, names, prior_sds, ref_group, other_groups


def fit_u9_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_tr_cov: np.ndarray,
    X_te_cov: np.ndarray,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = U9_L2_GRID,
) -> dict[str, Any]:
    """Fit U9 summary (decile-only, group-blind), Group-Aware L2 (primary), and Group-Blind L2 (secondary)."""
    y_tr = train_df["score_binarized"].to_numpy(dtype=np.float64)

    # 1. Summary baseline (NO race, NO covariates): Laplace (+1, +2) per COMPAS decile_score
    g_p = (float(y_tr.sum()) + 1.0) / (float(len(y_tr)) + 2.0)
    d_stats = train_df.groupby(train_df["decile_score"].round().astype(int))["score_binarized"].agg(["sum", "count"])
    d_rate = {int(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0) for k, r in d_stats.iterrows()}
    p_summary = clip_probs(
        np.array([d_rate.get(round(d), g_p) for d in test_df["decile_score"]], dtype=np.float64)
    )

    races = tuple(sorted(train_df["race"].astype(str).unique().tolist()))
    r_map = {k: i for i, k in enumerate(races)}

    def _design_pair(df: pd.DataFrame, X_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        deg_f = (df["c_charge_degree"].astype(str) == "F").astype(np.float64).to_numpy()[:, None]
        oh_r = np.zeros((len(df), len(races)), dtype=np.float64)
        for idx_r, lbl in enumerate(df["race"].astype(str)):
            if lbl in r_map:
                oh_r[idx_r, r_map[lbl]] = 1.0
        # Group-Aware Matched-Info: race indicators + charge_degree + full X_cov (with subgroup slopes)
        X_aware = np.hstack([X_cov, deg_f, oh_r])
        # Group-Blind: charge_degree + base 3 standardized features ONLY (NO race, NO race*score)
        X_blind = np.hstack([X_cov[:, :3], deg_f])
        return X_aware, X_blind

    X_tr_aw, X_tr_bl = _design_pair(train_df, X_tr_cov)
    X_te_aw, X_te_bl = _design_pair(test_df, X_te_cov)
    inner_f = make_u9_stratified_folds(train_df, n_folds=3, seed=seed + 10_000)

    def _tune_l2(X_tr_m: np.ndarray, X_te_m: np.ndarray) -> tuple[np.ndarray, bool, float]:
        best_l2: float | None = None
        best_v = math.inf
        for l2 in l2_grid:
            losses = []
            ok_all = True
            for f in range(3):
                vm = inner_f == f
                fm = ~vm
                if not np.any(vm) or not np.any(fm):
                    continue
                sf = fit_l2_logistic(X_tr_m[fm], y_tr[fm], l2_penalty=l2, fit_intercept=True)
                sp, sok = safe_predict_l2_logistic(sf, X_tr_m[vm])
                if not sok:
                    ok_all = False
                    break
                losses.append(binary_nll_per_obs(y_tr[vm], sp))
            cv_nll = float(np.concatenate(losses).mean()) if (ok_all and losses) else math.nan
            if ok_all and math.isfinite(cv_nll) and cv_nll < best_v:
                best_v = cv_nll
                best_l2 = l2
        if best_l2 is None:
            best_l2 = float(max(l2_grid))
        fit_f = fit_l2_logistic(X_tr_m, y_tr, l2_penalty=best_l2, fit_intercept=True)
        p_te, ok = safe_predict_l2_logistic(fit_f, X_te_m)
        return p_te, ok, float(best_l2)

    p_dom_aw, aw_ok, l2_aw = _tune_l2(X_tr_aw, X_te_aw)
    p_sec_bl, bl_ok, l2_bl = _tune_l2(X_tr_bl, X_te_bl)

    return {
        "p_summary": p_summary,
        "p_domain": p_dom_aw,
        "p_group_blind": p_sec_bl,
        "summary_converged": True,
        "domain_converged": aw_ok,
        "group_blind_converged": bl_ok,
        "selected_l2_aware": l2_aw,
        "selected_l2_blind": l2_bl,
        "comparator_group_access": {
            "summary": "group_blind_decile_only",
            "primary_domain_l2": "group_aware_matched_info_with_subgroup_slopes",
            "secondary_group_blind_l2": "group_blind_decile_priors_age_charge",
            "midas": "group_aware_hierarchical_intercept_and_subgroup_slopes",
        },
    }


def _to_agent_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": df["race"].astype(str),
            "scaffold": df["c_charge_degree"].astype(str),
            "suite": "compas",
            "task_family": "pretrial_risk",
            "task_id": "recid_2yr",
            "human_minutes": 1.0,
            "score_binarized": df["score_binarized"].astype(int),
        }
    )


def evaluate_u9_dataset(
    raw_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run U9 COMPAS subgroup calibration & slope audit v0.2 contract pipeline."""
    clean_df, clean_meta = clean_compas_df(raw_df)

    all_ids: list[str] = []
    all_races: list[str] = []
    all_y: list[np.ndarray] = []
    all_p_mid: list[np.ndarray] = []
    all_sum: list[np.ndarray] = []
    all_dom: list[np.ndarray] = []
    all_bl: list[np.ndarray] = []
    all_mid: list[np.ndarray] = []
    slope_samples: dict[str, list[np.ndarray]] = {}
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(split_seeds):
        folds = make_u9_stratified_folds(clean_df, n_folds=n_folds, seed=seed)
        s_sum, s_dom, s_bl, s_mid = [], [], [], []
        s_dom_ok, s_bl_ok = [], []
        fold_retries = []

        for f in range(n_folds):
            vm = folds == f
            tr_df = clean_df.loc[~vm].reset_index(drop=True)
            te_df = clean_df.loc[vm].reset_index(drop=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

            X_tr, X_te, cov_names, prior_sds, ref_g, other_gs = build_u9_covariates(tr_df, te_df)
            base = fit_u9_baselines(tr_df, te_df, X_tr, X_te, seed=seed + f)
            s_dom_ok.append(bool(base["domain_converged"]))
            s_bl_ok.append(bool(base["group_blind_converged"]))

            sum_l = binary_nll_per_obs(y_te, base["p_summary"])
            dom_l = binary_nll_per_obs(y_te, base["p_domain"])
            bl_l = binary_nll_per_obs(y_te, base["p_group_blind"])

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
                cov_prior_sd=prior_sds,
            )
            tr_design = build_agent_design(
                _to_agent_df(tr_df), drop_fatal_errors=False, X_cov=X_tr, cov_names=cov_names
            )
            fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker, U9_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
            )
            if status == "RUNTIME_CAPPED" or (status != "VALID_CONVERGED" and overall_status == "VALID_CONVERGED"):
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            s_sum.append(sum_l)
            s_dom.append(dom_l)
            s_bl.append(bl_l)
            if idata is None:
                continue

            # Extract subgroup slope estimands s_ref = beta_score, s_g = beta_score + beta_g
            if hasattr(idata, "posterior") and "beta_cov" in idata.posterior:
                b_draws = flatten_posterior_var(idata, "beta_cov")
                b_ref = b_draws[:, 0]
                slope_samples.setdefault(ref_g, []).append(b_ref)
                for idx_g, g in enumerate(other_gs):
                    slope_samples.setdefault(g, []).append(b_ref + b_draws[:, 3 + idx_g])

            p_draws = predict_agent_midas_draws(
                idata,
                tr_design,
                _to_agent_df(te_df),
                X_cov_test=X_te,
                include_scaffold_effects=True,
                include_suite_effects=False,
                include_task_family_effects=False,
                include_task_effects=False,
                include_horizon_term=False,
                seed=bootstrap_seed + s_idx * 10 + f,
            )
            _, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
            all_ids.extend(te_df["id"].astype(str).tolist())
            all_races.extend(te_df["race"].astype(str).tolist())
            all_y.append(y_te)
            all_p_mid.append(p_bar)
            all_sum.append(sum_l)
            all_dom.append(dom_l)
            all_bl.append(bl_l)
            all_mid.append(mid_l)
            s_mid.append(mid_l)

        c_sum, c_dom, c_bl = np.concatenate(s_sum), np.concatenate(s_dom), np.concatenate(s_bl)
        dom_ok_s = all(s_dom_ok)
        bl_ok_s = all(s_bl_ok)
        mid_m = float(np.concatenate(s_mid).mean()) if len(s_mid) == len(s_sum) else None
        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_converged": True,
                "domain_converged": dom_ok_s,
                "group_blind_converged": bl_ok_s,
                "summary_nll": float(c_sum.mean()),
                "domain_nll": float(c_dom.mean()) if dom_ok_s else None,
                "group_blind_nll": float(c_bl.mean()) if bl_ok_s else None,
                "midas_nll": mid_m,
                "fold_retries": fold_retries,
            }
        )

    dom_valid = all(r["domain_converged"] for r in seed_reports)
    bl_valid = all(r["group_blind_converged"] for r in seed_reports)
    mean_sum = float(np.mean([r["summary_nll"] for r in seed_reports]))
    mean_dom: float | None = float(np.mean([r["domain_nll"] for r in seed_reports])) if dom_valid else None
    mean_bl: float | None = float(np.mean([r["group_blind_nll"] for r in seed_reports])) if bl_valid else None

    subgroup_ece: dict[str, float] = {}
    subgroup_slopes: dict[str, dict[str, float]] = {}
    if all_mid and all(r["midas_nll"] is not None for r in seed_reports):
        c_s, c_d, c_b, c_m = np.concatenate(all_sum), np.concatenate(all_dom), np.concatenate(all_bl), np.concatenate(all_mid)
        boot_sum: dict[str, Any] | None = paired_original_unit_bootstrap_diff(all_ids, c_s, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps)
        boot_dom: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_ids, c_d, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if dom_valid else None
        )
        boot_bl: dict[str, Any] | None = (
            paired_original_unit_bootstrap_diff(all_ids, c_b, c_m, seed=bootstrap_seed, n_boot=bootstrap_reps) if bl_valid else None
        )
        mean_mid: float | None = float(np.mean([r["midas_nll"] for r in seed_reports]))
        cy, cpm = np.concatenate(all_y), np.concatenate(all_p_mid)
        brier_mean: float | None = binary_brier_score(cy, cpm)
        ece_mean: float | None = binary_ece(cy, cpm)
        r_vec = np.array(all_races)
        for grp_name in sorted(set(all_races)):
            gm = r_vec == grp_name
            subgroup_ece[grp_name] = binary_ece(cy[gm], cpm[gm])
        for grp_name, arrs in sorted(slope_samples.items()):
            pooled = np.concatenate(arrs)
            subgroup_slopes[grp_name] = {
                "mean": float(np.mean(pooled)),
                "sd": float(np.std(pooled)),
                "ci95_lo": float(np.quantile(pooled, 0.025)),
                "ci95_hi": float(np.quantile(pooled, 0.975)),
            }
    else:
        boot_sum = boot_dom = boot_bl = None
        mean_mid = brier_mean = ece_mean = None

    scorecard = evaluate_domain_scorecard(
        domain_id="U9",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom if (dom_valid and mean_dom is not None) else math.nan,
        diagnostics={"clean_meta": clean_meta, "domain_converged": dom_valid, "group_blind_converged": bl_valid},
        ranking_sensitivity={
            "note": (
                "Statistical calibration & subgroup-slope audit of recorded two_year_recid only; "
                "does NOT establish a causal or normative fairness or sentencing conclusion."
            )
        },
    )
    return {
        "domain_id": "U9",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": True,
        "domain_converged": dom_valid,
        "group_blind_converged": bl_valid,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "group_blind_nll_mean": mean_bl,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": brier_mean,
        "midas_ece_mean": ece_mean,
        "subgroup_ece": subgroup_ece,
        "subgroup_calibration_slopes": subgroup_slopes,
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "bootstrap_vs_group_blind": boot_bl,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }
