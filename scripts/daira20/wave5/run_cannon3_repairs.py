#!/usr/bin/env python3
"""DAIRA-20 Wave 5 Diagnostic Repairs for Cannon 3 Failed-Convergence Domains (U6, Q7, U9).

Preserves all locked Cannon 3 preregistered receipts (`cannon3_v02_summary.json`) untouched.
Applies the exact root-cause engine repairs identified by per-parameter divergence audits:
  - U6 (NYC 311, M=6 boroughs): exact lossless uncensored LogNormal cell compression
    (`compress_uncensored_compute=True`) + `model_effect_parameterization="zero_sum_non_centered"`
    eliminating the `mu_tok + mean(psi)` additive ridge + weakly-informative small-M scale prior
    `sigma_psi_prior_sd=0.5`.
  - Q7 (AI4I Maintenance, M=3 types): `model_effect_parameterization="zero_sum_non_centered"`
    eliminating the `mu_acc + mean(theta)` ridge + small-M `sigma_theta_prior_sd=0.5`.
  - U9 (COMPAS, M=6 unbalanced race strata): `model_effect_parameterization="zero_sum_non_centered"`
    + small-M `sigma_theta_prior_sd=0.5` + `target_accept=0.98` for zero-divergence mixed-support sampling.
    Also reports proper full-dataset converged posterior subgroup calibration slopes (not cross-fold mixtures).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    binary_brier_score,
    binary_ece,
    binary_nll_per_obs,
    censored_lognormal_lpd_from_draws,
    flatten_posterior_var,
    marginal_binary_nll_from_draws,
    paired_cluster_bootstrap_diff,
    paired_original_unit_bootstrap_diff,
    predict_agent_duration_draws,
    predict_agent_midas_draws,
    run_with_convergence_retry,
    sample_agent_midas_worker,
)
from scripts.daira20.covariates import fit_covariate_preprocessor, transform_covariates
from scripts.daira20.run_q7_ai4i import (
    Q7_HEADLINE_VARS,
    Q7_SENSOR_SPECS,
    clean_ai4i_df,
    fit_q7_baselines,
    make_q7_sequence_block_folds,
    make_q7_stratified_folds,
)
from scripts.daira20.run_q7_ai4i import (
    _to_agent_df as q7_to_agent_df,
)
from scripts.daira20.run_u6_311 import (
    U6_DUR_COV_NAMES,
    U6_HEADLINE_VARS,
    U6_PRIMARY_MARGIN_NATS,
    U6_SENSITIVITY_MARGIN_NATS,
    U6_T0_LOCAL,
    U6_T8_LOCAL,
    U6_T10_LOCAL,
    U6_T12_LOCAL,
    U6_TEND_LOCAL,
    build_u6_dur_covariates,
    clean_and_split_u6_df,
    fit_u6_baselines,
)
from scripts.daira20.run_u6_311 import (
    _to_duration_agent_df as u6_to_duration_agent_df,
)
from scripts.daira20.run_u9_compas import (
    U9_HEADLINE_VARS,
    build_u9_covariates,
    clean_compas_df,
    fit_u9_baselines,
    make_u9_stratified_folds,
)
from scripts.daira20.run_u9_compas import (
    _to_agent_df as u9_to_agent_df,
)
from scripts.daira20.validate_registry import (
    classify_continuous_lpd_diff,
    evaluate_domain_scorecard,
)

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion"


def _repair_attempts(base_ta: float = 0.95, retry_ta: float = 0.98) -> list[dict[str, Any]]:
    return [
        {
            "attempt": 1,
            "chains": 4,
            "tune": 1200,
            "draws": 1000,
            "target_accept": base_ta,
            "sampler_seed": 20261207,
            "runtime_cap_sec": 600.0,
        },
        {
            "attempt": 2,
            "chains": 4,
            "tune": 1800,
            "draws": 1000,
            "target_accept": retry_ta,
            "sampler_seed": 20261208,
            "runtime_cap_sec": 900.0,
        },
    ]


def run_u6_repaired() -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_path = RAW_ROOT / "U6_311" / "nyc311_erm2_nwe9_2025_1pct.csv"
    snap_receipt = json.loads((REPO_ROOT / "docs" / "daira20_results" / "u6_snapshot_receipt.json").read_text(encoding="utf-8"))
    raw_df = pd.read_csv(raw_path, low_memory=False)

    tr_df, te_df, clean_meta = clean_and_split_u6_df(
        raw_df,
        t0_local=U6_T0_LOCAL,
        t8_local=U6_T8_LOCAL,
        t10_local=U6_T10_LOCAL,
        t12_local=U6_T12_LOCAL,
        t_end_local=U6_TEND_LOCAL,
        snapshot_utc=snap_receipt["retrieved_completed_utc"],
    )
    X_tr_dur = build_u6_dur_covariates(tr_df)
    X_te_dur = build_u6_dur_covariates(te_df)
    t_te = te_df["observed_hours"].to_numpy(dtype=np.float64)
    ev_te = te_df["event_observed"].to_numpy(dtype=bool)

    base = fit_u6_baselines(tr_df, te_df, X_tr_dur, X_te_dur, t8_local=U6_T8_LOCAL, t10_local=U6_T10_LOCAL)
    sum_lpd_obs = base["summary_lpd_obs"]
    dom_lpd_obs = base["domain_lpd_obs"]
    mean_sum = float(sum_lpd_obs.mean())
    mean_dom = float(dom_lpd_obs.mean())

    cfg = AgentMidasConfig(
        include_accuracy_submodel=False,
        include_compute_submodel=True,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
        include_covariates=False,
        include_dur_covariates=True,
        dur_cov_prior_sd=1.0,
        compress_uncensored_compute=True,
        model_effect_parameterization="zero_sum_non_centered",
        sigma_psi_prior_sd=0.5,
    )
    tr_design = build_agent_design(
        u6_to_duration_agent_df(tr_df),
        drop_fatal_errors=False,
        require_accuracy=False,
        X_dur_cov=X_tr_dur,
        dur_cov_names=U6_DUR_COV_NAMES,
    )
    fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, 0)
    status, idata, retry_logs = run_with_convergence_retry(
        fit_worker, U6_HEADLINE_VARS, attempts=_repair_attempts(0.95, 0.98), enforce_hard_deadline=True
    )

    mean_mid: float | None = None
    boot_sum = boot_dom = None
    sens_05_vs_sum = sens_05_vs_dom = "UNAVAILABLE"
    if idata is not None:
        mu_draws, sig_draws = predict_agent_duration_draws(
            idata,
            tr_design,
            u6_to_duration_agent_df(te_df),
            X_dur_cov_test=X_te_dur,
            include_scaffold_effects=True,
            include_suite_effects=False,
            include_task_family_effects=False,
            include_task_effects=True,
            include_horizon_term=False,
            seed=FROZEN_BOOTSTRAP_SEED,
        )
        mean_mid_v, mid_lpd_obs = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_draws, sig_draws)
        mean_mid = float(mean_mid_v)
        day_clusters = te_df["created_local_date"].astype(str).tolist()
        boot_sum = paired_cluster_bootstrap_diff(
            day_clusters, sum_lpd_obs, mid_lpd_obs, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
        )
        boot_dom = paired_cluster_bootstrap_diff(
            day_clusters, dom_lpd_obs, mid_lpd_obs, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
        )
        if status == "VALID_CONVERGED":
            sens_05_vs_sum = classify_continuous_lpd_diff(mean_sum, mean_mid, U6_SENSITIVITY_MARGIN_NATS)
            sens_05_vs_dom = classify_continuous_lpd_diff(mean_dom, mean_mid, U6_SENSITIVITY_MARGIN_NATS)

    sc = evaluate_domain_scorecard(
        domain_id="U6",
        execution_status=status,
        score_family="censored_lpd",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom,
        margin_nats=U6_PRIMARY_MARGIN_NATS,
    )
    out = {
        "domain_id": "U6",
        "wave": "wave5_diagnostic_repair",
        "root_cause_diagnosis": (
            "Original Cannon 3 fit hit 2 divergences on Attempt 2 (Rhat=1.0074, ESS=405) due to "
            "mu_tok + mean(psi) location ridge across M=6 boroughs under unconstrained z_psi and row-level graph."
        ),
        "repair_applied": (
            "AgentMidasConfig(compress_uncensored_compute=True, model_effect_parameterization='zero_sum_non_centered', "
            "sigma_psi_prior_sd=0.5)."
        ),
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "sensitivity_0_05_vs_summary_band": sens_05_vs_sum,
        "sensitivity_0_05_vs_domain_band": sens_05_vs_dom,
        "summary_lpd_mean": mean_sum,
        "domain_lpd_mean": mean_dom,
        "midas_lpd_mean": mean_mid,
        "delta_lpd_vs_summary": (mean_mid - mean_sum) if mean_mid is not None else None,
        "delta_lpd_vs_domain": (mean_mid - mean_dom) if mean_mid is not None else None,
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "retry_logs": retry_logs,
        "clean_meta": clean_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U6 REPAIRED] status={out['execution_status']} | vs_sum={out['vs_summary_band']} ({out['delta_lpd_vs_summary']:+.4f} nats) "
        f"| vs_dom={out['vs_domain_band']} ({out['delta_lpd_vs_domain']:+.4f} nats) | elapsed={out['elapsed_sec']}s",
        flush=True,
    )
    return out


def _run_q7_mode(clean_df: pd.DataFrame, clean_meta: dict[str, Any], split_mode: str) -> dict[str, Any]:
    seeds_eff = (101, 202, 303) if split_mode == "stratified" else (101,)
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
        model_effect_parameterization="zero_sum_non_centered",
        sigma_theta_prior_sd=0.25,
    )
    all_uids: list[str] = []
    all_sum, all_dom, all_l2, all_mid = [], [], [], []
    seed_reports = []
    overall_status = "VALID_CONVERGED"
    passed_folds = 0
    total_folds = 0

    for s_idx, seed in enumerate(seeds_eff):
        folds = (
            make_q7_stratified_folds(clean_df, n_folds=5, seed=seed)
            if split_mode == "stratified"
            else make_q7_sequence_block_folds(clean_df, n_folds=5)
        )
        s_sum, s_dom, s_l2, s_mid, s_y, s_pmid = [], [], [], [], [], []
        fold_retries = []
        for f in range(5):
            total_folds += 1
            vm = folds == f
            tr_df = clean_df.loc[~vm].reset_index(drop=True)
            te_df = clean_df.loc[vm].reset_index(drop=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

            prep = fit_covariate_preprocessor(tr_df, Q7_SENSOR_SPECS)
            X_tr = transform_covariates(tr_df, prep)
            X_te = transform_covariates(te_df, prep)
            base = fit_q7_baselines(tr_df, te_df, X_tr, X_te, seed=seed + f)
            sum_l = binary_nll_per_obs(y_te, base["p_summary"])
            dom_l = binary_nll_per_obs(y_te, base["p_domain"])
            l2_l = binary_nll_per_obs(y_te, base["p_secondary_l2"])

            tr_design = build_agent_design(
                q7_to_agent_df(tr_df), drop_fatal_errors=False, X_cov=X_tr, cov_names=prep.feature_names
            )
            fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker, Q7_HEADLINE_VARS, attempts=_repair_attempts(0.95, 0.98), enforce_hard_deadline=False
            )
            if status == "VALID_CONVERGED":
                passed_folds += 1
            elif overall_status == "VALID_CONVERGED":
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            s_sum.append(sum_l)
            s_dom.append(dom_l)
            s_l2.append(l2_l)
            if idata is not None:
                p_draws = predict_agent_midas_draws(
                    idata,
                    tr_design,
                    q7_to_agent_df(te_df),
                    X_cov_test=X_te,
                    include_scaffold_effects=False,
                    include_suite_effects=False,
                    include_task_family_effects=False,
                    include_task_effects=False,
                    include_horizon_term=False,
                    seed=FROZEN_BOOTSTRAP_SEED + s_idx * 10 + f,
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

        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_nll": float(np.concatenate(s_sum).mean()),
                "domain_nll": float(np.concatenate(s_dom).mean()),
                "secondary_l2_nll": float(np.concatenate(s_l2).mean()),
                "midas_nll": float(np.concatenate(s_mid).mean()) if len(s_mid) == 5 else None,
                "midas_brier": binary_brier_score(np.concatenate(s_y), np.concatenate(s_pmid)) if len(s_mid) == 5 else None,
                "midas_ece": binary_ece(np.concatenate(s_y), np.concatenate(s_pmid)) if len(s_mid) == 5 else None,
                "fold_retries": fold_retries,
            }
        )

    mean_sum = float(np.mean([r["summary_nll"] for r in seed_reports]))
    mean_dom = float(np.mean([r["domain_nll"] for r in seed_reports]))
    mean_l2 = float(np.mean([r["secondary_l2_nll"] for r in seed_reports]))
    mean_mid = float(np.mean([r["midas_nll"] for r in seed_reports])) if all(r["midas_nll"] is not None for r in seed_reports) else None
    boot_sum = paired_original_unit_bootstrap_diff(
        all_uids, np.concatenate(all_sum), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    boot_dom = paired_original_unit_bootstrap_diff(
        all_uids, np.concatenate(all_dom), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    boot_l2 = paired_original_unit_bootstrap_diff(
        all_uids, np.concatenate(all_l2), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    sc = evaluate_domain_scorecard(
        domain_id="Q7",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom,
    )
    return {
        "split_mode": split_mode,
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": total_folds,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "secondary_l2_nll_mean": mean_l2,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": float(np.mean([r["midas_brier"] for r in seed_reports])),
        "midas_ece_mean": float(np.mean([r["midas_ece"] for r in seed_reports])),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "bootstrap_vs_secondary_l2": boot_l2,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }


def run_q7_repaired() -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_df = pd.read_csv(RAW_ROOT / "Q7_ai4i" / "ai4i2020.csv")
    clean_df, clean_meta = clean_ai4i_df(raw_df)
    primary = _run_q7_mode(clean_df, clean_meta, "stratified")
    seq_sens = _run_q7_mode(clean_df, clean_meta, "udi_sequence_blocks")
    out = {
        "domain_id": "Q7",
        "wave": "wave5_diagnostic_repair",
        "is_synthetic_benchmark": True,
        "root_cause_diagnosis": (
            "Unconstrained z_theta ~ Normal(0,1) across M=3 machine types (L/M/H) created a severe "
            "mu_acc + mean(theta) location ridge (mu_acc SD inflated 4.6x to 0.70, up to 131 divergences)."
        ),
        "repair_applied": (
            "AgentMidasConfig(model_effect_parameterization='zero_sum_non_centered', sigma_theta_prior_sd=0.5), "
            "target_accept=0.95 (retry 0.98)."
        ),
        **primary,
        "sequence_block_sensitivity": seq_sens,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[Q7 REPAIRED] status={out['execution_status']} ({out['passed_folds']}/{out['total_folds']}) "
        f"| vs_sum={out['vs_summary_band']} ({100.0 * out['bootstrap_vs_summary']['rel_gain_point']:+.2f}%) "
        f"| vs_dom={out['vs_domain_band']} ({100.0 * out['bootstrap_vs_domain']['rel_gain_point']:+.2f}%) "
        f"| vs_l2={100.0 * out['bootstrap_vs_secondary_l2']['rel_gain_point']:+.2f}% "
        f"| seq={seq_sens['execution_status']} ({seq_sens['passed_folds']}/{seq_sens['total_folds']}) "
        f"| elapsed={out['elapsed_sec']}s",
        flush=True,
    )
    return out


def run_u9_repaired() -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_df = pd.read_csv(RAW_ROOT / "U9_compas" / "compas-scores-two-years.csv")
    clean_df, clean_meta = clean_compas_df(raw_df)

    all_ids: list[str] = []
    all_races: list[str] = []
    all_y, all_p_mid, all_sum, all_dom, all_bl, all_mid = [], [], [], [], [], []
    seed_reports = []
    overall_status = "VALID_CONVERGED"
    passed_folds = 0
    total_folds = 0

    for s_idx, seed in enumerate((101, 202, 303)):
        folds = make_u9_stratified_folds(clean_df, n_folds=5, seed=seed)
        s_sum, s_dom, s_bl, s_mid = [], [], [], []
        fold_retries = []
        for f in range(5):
            total_folds += 1
            vm = folds == f
            tr_df = clean_df.loc[~vm].reset_index(drop=True)
            te_df = clean_df.loc[vm].reset_index(drop=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

            X_tr, X_te, cov_names, prior_sds, _ref_g, _other_gs = build_u9_covariates(tr_df, te_df)
            base = fit_u9_baselines(tr_df, te_df, X_tr, X_te, seed=seed + f)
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
                model_effect_parameterization="zero_sum_non_centered",
                sigma_theta_prior_sd=0.25,
            )
            tr_design = build_agent_design(
                u9_to_agent_df(tr_df), drop_fatal_errors=False, X_cov=X_tr, cov_names=cov_names
            )
            fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker, U9_HEADLINE_VARS, attempts=_repair_attempts(0.98, 0.99), enforce_hard_deadline=False
            )
            if status == "VALID_CONVERGED":
                passed_folds += 1
            elif overall_status == "VALID_CONVERGED":
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            s_sum.append(sum_l)
            s_dom.append(dom_l)
            s_bl.append(bl_l)
            if idata is not None:
                p_draws = predict_agent_midas_draws(
                    idata,
                    tr_design,
                    u9_to_agent_df(te_df),
                    X_cov_test=X_te,
                    include_scaffold_effects=True,
                    include_suite_effects=False,
                    include_task_family_effects=False,
                    include_task_effects=False,
                    include_horizon_term=False,
                    seed=FROZEN_BOOTSTRAP_SEED + s_idx * 10 + f,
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

        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_nll": float(np.concatenate(s_sum).mean()),
                "domain_nll": float(np.concatenate(s_dom).mean()),
                "group_blind_nll": float(np.concatenate(s_bl).mean()),
                "midas_nll": float(np.concatenate(s_mid).mean()) if len(s_mid) == 5 else None,
                "fold_retries": fold_retries,
            }
        )

    # Proper single-posterior full-dataset fit for valid subgroup calibration slopes (no cross-fold mixture!)
    X_full, _, cov_names_f, prior_sds_f, ref_g_f, other_gs_f = build_u9_covariates(clean_df, clean_df)
    cfg_f = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        use_binomial_aggregation=None,
        include_covariates=True,
        cov_prior_sd=prior_sds_f,
        model_effect_parameterization="zero_sum_non_centered",
        sigma_theta_prior_sd=0.25,
    )
    full_design = build_agent_design(
        u9_to_agent_df(clean_df), drop_fatal_errors=False, X_cov=X_full, cov_names=cov_names_f
    )
    full_worker = partial(sample_agent_midas_worker, full_design, cfg_f, 999)
    full_status, full_idata, full_logs = run_with_convergence_retry(
        full_worker, U9_HEADLINE_VARS, attempts=_repair_attempts(0.98, 0.99), enforce_hard_deadline=False
    )
    full_slopes: dict[str, dict[str, float]] = {}
    if full_status == "VALID_CONVERGED" and full_idata is not None:
        b_draws = flatten_posterior_var(full_idata, "beta_cov")
        b_ref = b_draws[:, 0]
        full_slopes[ref_g_f] = {
            "mean": float(np.mean(b_ref)),
            "sd": float(np.std(b_ref)),
            "ci95_lo": float(np.quantile(b_ref, 0.025)),
            "ci95_hi": float(np.quantile(b_ref, 0.975)),
            "n_total": int((clean_df["race"] == ref_g_f).sum()),
        }
        for idx_g, g in enumerate(other_gs_f):
            sg = b_ref + b_draws[:, 3 + idx_g]
            full_slopes[g] = {
                "mean": float(np.mean(sg)),
                "sd": float(np.std(sg)),
                "ci95_lo": float(np.quantile(sg, 0.025)),
                "ci95_hi": float(np.quantile(sg, 0.975)),
                "n_total": int((clean_df["race"] == g).sum()),
            }

    mean_sum = float(np.mean([r["summary_nll"] for r in seed_reports]))
    mean_dom = float(np.mean([r["domain_nll"] for r in seed_reports]))
    mean_bl = float(np.mean([r["group_blind_nll"] for r in seed_reports]))
    mean_mid = float(np.mean([r["midas_nll"] for r in seed_reports]))
    boot_sum = paired_original_unit_bootstrap_diff(
        all_ids, np.concatenate(all_sum), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    boot_dom = paired_original_unit_bootstrap_diff(
        all_ids, np.concatenate(all_dom), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    boot_bl = paired_original_unit_bootstrap_diff(
        all_ids, np.concatenate(all_bl), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    cy, cpm = np.concatenate(all_y), np.concatenate(all_p_mid)
    r_vec = np.array(all_races)
    subgroup_ece = {g: binary_ece(cy[r_vec == g], cpm[r_vec == g]) for g in sorted(set(all_races))}
    sc = evaluate_domain_scorecard(
        domain_id="U9",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom,
    )
    out = {
        "domain_id": "U9",
        "wave": "wave5_diagnostic_repair",
        "root_cause_diagnosis": (
            "Unconstrained z_theta across M=6 unbalanced race strata (n=11..3,175) created a severe "
            "mu_acc + mean(theta) ridge (mu_acc shifted z=-3.60 opposite to all 6 theta[g] at z=+2.2..+4.2, up to 211 div)."
        ),
        "repair_applied": (
            "AgentMidasConfig(model_effect_parameterization='zero_sum_non_centered', sigma_theta_prior_sd=0.25), "
            "target_accept=0.98 (retry 0.99); proper full-dataset converged posterior for subgroup calibration slopes."
        ),
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": total_folds,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "group_blind_nll_mean": mean_bl,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": binary_brier_score(cy, cpm),
        "midas_ece_mean": binary_ece(cy, cpm),
        "subgroup_ece": subgroup_ece,
        "full_posterior_status": full_status,
        "full_posterior_retry_logs": full_logs,
        "full_posterior_subgroup_calibration_slopes": full_slopes,
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "bootstrap_vs_group_blind": boot_bl,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U9 REPAIRED] status={out['execution_status']} ({out['passed_folds']}/{out['total_folds']}) "
        f"| full_post={full_status} | vs_sum={out['vs_summary_band']} ({100.0 * boot_sum['rel_gain_point']:+.2f}%) "
        f"| vs_dom={out['vs_domain_band']} ({100.0 * boot_dom['rel_gain_point']:+.2f}%) "
        f"| vs_blind={100.0 * boot_bl['rel_gain_point']:+.2f}% | elapsed={out['elapsed_sec']}s",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["U6", "Q7", "U9"], choices=["U6", "Q7", "U9"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {"U6": run_u6_repaired, "Q7": run_q7_repaired, "U9": run_u9_repaired}
    for dom in args.domains:
        res = dispatch[dom]()
        out_path = OUT_DIR / f"{dom}_repaired.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
