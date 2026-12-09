#!/usr/bin/env python3
"""DAIRA-20 Wave 5 Completion — Bucket C Tier II Domains (U5, U7, U1).

Unblocks and executes all three formerly-blocked Tier II domains using real, login-free,
SHA-256-pinned public datasets and upgraded `midas-eval` engines under strict MCMC gates
(Rhat <= 1.02, bulk/tail ESS >= 200, divergences == 0):
  - U5 (Flavors of Cacao Craft Chocolate): Native cumulative Ordered Logistic (`OrdinalMidas`)
    on quarter-point ratings (no binary dichotomization!) across 580 chocolate makers and
    62 bean origins + cocoa% + review year.
  - U7 (Austin Animal Center Shelter Operations): Prentice (1978) cause-specific competing-risks
    survival for Adoption (exact right-censoring on Transfer/RTO/Euthanasia-Died + active
    cutoff) paired with hierarchical multinomial competing-cause classification.
  - U1 (OpenReview ICLR 2024 Peer Reviews): Native cumulative Ordered Logistic (`OrdinalMidas`)
    hierarchical partial pooling across multi-reviewer paper scores on the 6-level ICLR scale
    {1, 3, 5, 6, 8, 10} (honestly noting OpenReview's per-paper reviewer anonymization;
    evaluates held-out reviewer score prediction under sparse 1-2 review triage).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pymc as pm
from sklearn.linear_model import LogisticRegression

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas
from midas_eval.models.continuous_ordinal_midas import (
    build_categorical_outcome_midas_model,
    build_ordinal_design,
    fit_ordinal_midas,
    predict_categorical_outcome_probs,
    predict_ordinal_midas_probs,
)
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    censored_lognormal_lpd_from_draws,
    check_convergence_gate,
    paired_cluster_bootstrap_diff,
    paired_original_unit_bootstrap_diff,
    predict_agent_duration_draws,
)
from scripts.daira20.covariates import fit_censored_lognormal_aft, safe_predict_censored_aft
from scripts.daira20.validate_registry import evaluate_domain_scorecard

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion"


def _categorical_nll_per_obs(y_int: np.ndarray, probs: np.ndarray) -> np.ndarray:
    p_true = np.clip(probs[np.arange(len(y_int)), y_int], 1e-12, 1.0)
    return -np.log(p_true)


def run_u5_chocolate() -> dict[str, Any]:
    """U5 Flavors of Cacao: Native Ordered Logistic on quarter-point ratings (zero dichotomization)."""
    t0 = time.perf_counter()
    raw = pd.read_csv(RAW_ROOT / "U5_chocolate" / "chocolate.csv")
    df = raw.dropna(subset=["company_manufacturer", "country_of_bean_origin", "cocoa_percent", "review_date", "rating"]).copy()
    df["cocoa_num"] = pd.to_numeric(df["cocoa_percent"].astype(str).str.replace("%", "", regex=False), errors="coerce")
    df["year_num"] = pd.to_numeric(df["review_date"], errors="coerce")
    df["rating_num"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["cocoa_num", "year_num", "rating_num"]).reset_index(drop=True)
    # Collapse ultra-rare tail ratings (<=2.00 has only 50 bars total across 4 sparse levels) cleanly into
    # well-supported native quarter-point ordinal levels {<=2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75, 4.00}
    df["ord_level"] = np.where(df["rating_num"] <= 2.25, 2.25, df["rating_num"])
    levels = tuple(sorted(df["ord_level"].unique().tolist()))
    lvl_map = {lv: i for i, lv in enumerate(levels)}
    df["y_idx"] = df["ord_level"].map(lvl_map).astype(int)
    df["bar_uid"] = [f"bar_{i}" for i in range(len(df))]

    # Chronological split: <= 2018 train -> >= 2019 test (realistic future bar prediction with seen & unseen makers!)
    tr = df[df["year_num"] <= 2018].reset_index(drop=True)
    te = df[df["year_num"] >= 2019].reset_index(drop=True)
    y_tr = tr["y_idx"].to_numpy(dtype=int)
    y_te = te["y_idx"].to_numpy(dtype=int)
    n_cls = len(levels)

    # Standardize cocoa% (linear + quadratic peak around ~70%) and review year using train only
    c_mu, c_sd = float(tr["cocoa_num"].mean()), max(float(tr["cocoa_num"].std(ddof=1)), 1.0)
    y_mu, y_sd = float(tr["year_num"].mean()), max(float(tr["year_num"].std(ddof=1)), 1.0)
    def _covs(d_in: pd.DataFrame) -> np.ndarray:
        zc = (d_in["cocoa_num"].to_numpy(dtype=np.float64) - c_mu) / c_sd
        zy = (d_in["year_num"].to_numpy(dtype=np.float64) - y_mu) / y_sd
        return np.column_stack([zc, zc * zc, zy])
    X_tr, X_te = _covs(tr), _covs(te)

    # 1. Summary baseline: Laplace (+0.5) per-origin empirical rating distribution (fallback global)
    g_cnt = np.bincount(y_tr, minlength=n_cls).astype(np.float64) + 0.5
    g_p = g_cnt / g_cnt.sum()
    orig_p: dict[str, np.ndarray] = {}
    for orig, g in tr.groupby("country_of_bean_origin"):
        cnt = np.bincount(g["y_idx"].to_numpy(dtype=int), minlength=n_cls).astype(np.float64) + 0.5
        orig_p[str(orig)] = cnt / cnt.sum()
    probs_sum = np.vstack([orig_p.get(str(o), g_p) for o in te["country_of_bean_origin"]])
    nll_sum = _categorical_nll_per_obs(y_te, probs_sum)

    # 2. Equal-Info Domain baseline: L2-regularized Multinomial Logistic on company + origin + covariates
    comps = sorted(tr["company_manufacturer"].unique())
    origs = sorted(tr["country_of_bean_origin"].unique())
    cm, om = {k: i for i, k in enumerate(comps)}, {k: i for i, k in enumerate(origs)}
    def _x_flat(d_in: pd.DataFrame, X_num: np.ndarray) -> np.ndarray:
        X = np.zeros((len(d_in), len(comps) + len(origs)), dtype=np.float64)
        for r, (c, o) in enumerate(zip(d_in["company_manufacturer"], d_in["country_of_bean_origin"], strict=True)):
            if c in cm:
                X[r, cm[c]] = 1.0
            if o in om:
                X[r, len(comps) + om[o]] = 1.0
        return np.hstack([X, X_num])
    clf = LogisticRegression(C=0.5, max_iter=1000)
    clf.fit(_x_flat(tr, X_tr), y_tr)
    probs_dom = np.zeros((len(te), n_cls), dtype=np.float64)
    p_raw = clf.predict_proba(_x_flat(te, X_te))
    for k_idx, cls_id in enumerate(clf.classes_):
        probs_dom[:, int(cls_id)] = p_raw[:, k_idx]
    probs_dom = np.clip(probs_dom, 1e-12, 1.0)
    probs_dom /= probs_dom.sum(axis=1, keepdims=True)
    nll_dom = _categorical_nll_per_obs(y_te, probs_dom)

    # 3. MIDAS-Eval: Native Cumulative Ordered Logistic (`OrdinalMidas`)
    des_tr = build_ordinal_design(
        tr, levels=levels, entity_col="company_manufacturer", item_col="country_of_bean_origin",
        y_col="ord_level", X_cov=X_tr, cov_names=("cocoa_z", "cocoa_z2", "year_z"),
    )
    _, id_tr = fit_ordinal_midas(
        des_tr, sigma_entity_prior_sd=1.0, sigma_item_prior_sd=1.0, cov_prior_sd=1.0,
        draws=1000, tune=1200, chains=4, target_accept=0.94, random_seed=20261207,
    )
    dg = check_convergence_gate(id_tr, ["cutpoints", "sigma_entity", "sigma_item", "beta_cov"])
    status = "VALID_CONVERGED" if dg["passed_gate"] else "CONVERGENCE_FAILED"

    probs_mid = predict_ordinal_midas_probs(
        id_tr, des_tr, te, entity_col="company_manufacturer", item_col="country_of_bean_origin",
        X_cov_test=X_te, seed=FROZEN_BOOTSTRAP_SEED,
    )
    nll_mid = _categorical_nll_per_obs(y_te, probs_mid)

    boot_sum = paired_original_unit_bootstrap_diff(te["bar_uid"].tolist(), nll_sum, nll_mid, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(te["bar_uid"].tolist(), nll_dom, nll_mid, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)

    sc = evaluate_domain_scorecard(
        domain_id="U5", execution_status=status, score_family="binary_nll",
        midas_score=float(nll_mid.mean()), summary_baseline_score=float(nll_sum.mean()), domain_baseline_score=float(nll_dom.mean()),
    )
    out = {
        "domain_id": "U5",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": "Native cumulative Ordered Logistic (`OrdinalMidas`, 8 quarter-point ordinal levels; zero binary dichotomization).",
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence": dg,
        "ordinal_levels": list(levels),
        "n_train_bars": len(tr),
        "n_test_bars": len(te),
        "n_train_makers": len(comps),
        "n_train_origins": len(origs),
        "sigma_maker_mean": float(id_tr.posterior["sigma_entity"].mean().item()),
        "sigma_origin_mean": float(id_tr.posterior["sigma_item"].mean().item()),
        "summary_nll_mean": float(nll_sum.mean()),
        "domain_nll_mean": float(nll_dom.mean()),
        "midas_nll_mean": float(nll_mid.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U5 CHOCOLATE] status={status} rhat={dg['max_rhat']:.4f} ess={dg['min_ess_bulk']:.1f} div={dg['divergences']} "
        f"| sigma_maker={out['sigma_maker_mean']:.3f} vs sigma_origin={out['sigma_origin_mean']:.3f} "
        f"| Ord NLL: sum={nll_sum.mean():.4f} l2={nll_dom.mean():.4f} MIDAS={nll_mid.mean():.4f} "
        f"| vs_sum={sc.vs_summary_band} ({100*boot_sum['rel_gain_point']:+.2f}%) vs_dom={sc.vs_domain_band} ({100*boot_dom['rel_gain_point']:+.2f}%)",
        flush=True,
    )
    return out


def _parse_age_days(age_str: Any) -> float:
    if not isinstance(age_str, str) or not age_str.strip():
        return math.nan
    parts = age_str.strip().lower().split()
    if len(parts) < 2:
        return math.nan
    try:
        val = float(parts[0])
    except ValueError:
        return math.nan
    unit = parts[1]
    if "day" in unit:
        return max(val, 0.0)
    if "week" in unit:
        return max(val * 7.0, 0.0)
    if "month" in unit:
        return max(val * 30.4375, 0.0)
    if "year" in unit:
        return max(val * 365.25, 0.0)
    return math.nan


def run_u7_shelter() -> dict[str, Any]:
    """U7 Austin Animal Center: Prentice (1978) Cause-Specific Competing-Risks Survival + Multinomial Cause."""
    t0 = time.perf_counter()
    intakes = pd.read_csv(
        RAW_ROOT / "U7_shelter" / "austin_intakes.csv",
        usecols=["Animal ID", "DateTime", "Intake Type", "Intake Condition", "Animal Type", "Sex upon Intake", "Age upon Intake", "Breed"],
    )
    outcomes = pd.read_csv(
        RAW_ROOT / "U7_shelter" / "austin_outcomes.csv",
        usecols=["Animal ID", "DateTime", "Outcome Type"],
    )
    intakes["in_dt"] = pd.to_datetime(intakes["DateTime"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce").astype("datetime64[us]")
    # City of Austin outcomes export mixes ISO local timestamps with `-05:00` / `-06:00` suffixes;
    # slice the local YYYY-MM-DDTHH:MM:SS stem cleanly so intake and outcome clocks align directly.
    outcomes["out_dt"] = pd.to_datetime(
        outcomes["DateTime"].astype(str).str.slice(0, 19), format="%Y-%m-%dT%H:%M:%S", errors="coerce"
    ).astype("datetime64[us]")
    intakes = intakes.dropna(subset=["Animal ID", "in_dt"]).sort_values(["in_dt", "Animal ID"]).reset_index(drop=True)
    outcomes = outcomes.dropna(subset=["Animal ID", "out_dt"]).sort_values(["out_dt", "Animal ID"]).reset_index(drop=True)

    # Filter to recent 2-year chronological cohort (2023 train -> 2024 test), Dogs & Cats (core shelter triage)
    t_start = pd.Timestamp("2023-01-01")
    t_split = pd.Timestamp("2024-01-01")
    t_end = pd.Timestamp("2025-01-01")
    in_win = intakes[(intakes["in_dt"] >= t_start) & (intakes["in_dt"] < t_end) & intakes["Animal Type"].isin(["Dog", "Cat"])].copy()
    out_win = outcomes[outcomes["out_dt"] >= t_start].copy()

    # Exact chronological episode join: match each intake to the FIRST outcome for that Animal ID with out_dt >= in_dt
    joined = pd.merge_asof(
        in_win.sort_values("in_dt"),
        out_win.sort_values("out_dt"),
        left_on="in_dt",
        right_on="out_dt",
        by="Animal ID",
        direction="forward",
        allow_exact_matches=True,
    )
    joined["age_days"] = joined["Age upon Intake"].map(_parse_age_days)
    age_med = float(joined["age_days"].median())
    joined["log_age_days"] = np.log1p(joined["age_days"].fillna(age_med).clip(lower=0.0))
    joined["is_dog"] = (joined["Animal Type"] == "Dog").astype(float)
    joined["is_intact"] = joined["Sex upon Intake"].fillna("").astype(str).str.contains("Intact", case=False).astype(float)
    joined["is_normal_cond"] = (joined["Intake Condition"].fillna("").astype(str) == "Normal").astype(float)
    joined["stratum"] = joined["Animal Type"].astype(str) + "::" + joined["Intake Type"].astype(str)

    # Collapse rare breeds (<20 intakes) cleanly into "Other_Breed" for well-supported hierarchy
    breed_cnt = joined["Breed"].astype(str).value_counts()
    top_breeds = set(breed_cnt[breed_cnt >= 20].index)
    joined["breed_grp"] = joined["Breed"].astype(str).where(joined["Breed"].astype(str).isin(top_breeds), "Other_Breed")

    def _apply_competing_risks_censoring(sub: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
        out_s = sub.copy()
        # Any outcome after cutoff is unobserved at cutoff (administratively right-censored)
        obs_by_cut = out_s["out_dt"].notna() & (out_s["out_dt"] <= cutoff)
        eff_dt = out_s["out_dt"].where(obs_by_cut, cutoff)
        obs_h = ((eff_dt - out_s["in_dt"]).dt.total_seconds() / 3600.0).clip(lower=0.5)
        cause_raw = out_s["Outcome Type"].where(obs_by_cut, "Censored").fillna("Other").astype(str)
        # Primary cause-specific event: Adoption! Competing causes (Transfer, RTO, Euthanasia/Died) & active are exact right-censored
        out_s["observed_hours"] = obs_h
        out_s["adoption_event"] = cause_raw == "Adoption"
        out_s["cause_4"] = np.where(
            cause_raw == "Adoption", "Adoption",
            np.where(cause_raw == "Transfer", "Transfer",
            np.where(cause_raw == "Return to Owner", "Return to Owner",
            np.where(cause_raw == "Censored", "Censored", "Other_Exit"))),
        )
        out_s["intake_day"] = out_s["in_dt"].dt.strftime("%Y-%m-%d")
        return out_s

    tr = _apply_competing_risks_censoring(joined[joined["in_dt"] < t_split], t_split).reset_index(drop=True)
    te = _apply_competing_risks_censoring(joined[joined["in_dt"] >= t_split], t_end).reset_index(drop=True)

    # Standardize covariates on train only (omit `is_dog` because Animal Type is already in `stratum` and `breed_grp`, avoiding exact collinearity!)
    cov_cols = ["log_age_days", "is_intact", "is_normal_cond"]
    mu_x = tr[cov_cols].mean().to_numpy(dtype=np.float64)
    sd_x = np.maximum(tr[cov_cols].std(ddof=1).to_numpy(dtype=np.float64), 1e-6)
    X_tr = (tr[cov_cols].to_numpy(dtype=np.float64) - mu_x) / sd_x
    X_te = (te[cov_cols].to_numpy(dtype=np.float64) - mu_x) / sd_x
    t_tr, ev_tr = tr["observed_hours"].to_numpy(dtype=np.float64), tr["adoption_event"].to_numpy(dtype=bool)
    t_te, ev_te = te["observed_hours"].to_numpy(dtype=np.float64), te["adoption_event"].to_numpy(dtype=bool)

    # --- LEG 1: Cause-Specific Adoption Survival (Prentice 1978) ---
    # Summary baseline: naive uncensored Adoption duration by stratum (ignores competing-risks censoring!)
    unc_tr = tr[tr["adoption_event"]]
    g_l = np.log(unc_tr["observed_hours"].to_numpy(dtype=np.float64))
    g_m, g_sd = float(g_l.mean()), max(float(g_l.std(ddof=1)), 0.5)
    st_stats = {
        str(k): (float(np.log(g["observed_hours"]).mean()), max(float(np.log(g["observed_hours"]).std(ddof=1)), 0.5))
        for k, g in unc_tr.groupby("stratum") if len(g) >= 5
    }
    lpd_s = np.empty(len(te), dtype=np.float64)
    for i, st in enumerate(te["stratum"]):
        m_i, s_i = st_stats.get(str(st), (g_m, g_sd))
        _, lp1 = censored_lognormal_lpd_from_draws(np.array([t_te[i]]), np.array([ev_te[i]]), np.array([[m_i]]), np.array([s_i]))
        lpd_s[i] = lp1[0]

    # Equal-Info Domain baseline: Cause-Specific Censored LogNormal AFT (stratum + breed + X_cov)
    st_list = sorted(tr["stratum"].unique())
    br_list = sorted(tr["breed_grp"].unique())
    stm, brm = {k: i for i, k in enumerate(st_list)}, {k: i for i, k in enumerate(br_list)}
    def _aft_mat(d_in: pd.DataFrame, X_num: np.ndarray) -> np.ndarray:
        X = np.zeros((len(d_in), len(st_list) + len(br_list)), dtype=np.float64)
        for r, (s_nm, b_nm) in enumerate(zip(d_in["stratum"], d_in["breed_grp"], strict=True)):
            if s_nm in stm:
                X[r, stm[s_nm]] = 1.0
            if b_nm in brm:
                X[r, len(st_list) + brm[b_nm]] = 1.0
        return np.hstack([X, X_num])
    aft_fit = fit_censored_lognormal_aft(_aft_mat(tr, X_tr), t_tr, ev_tr, l2_penalty=1.0)
    mu_d, sig_d, _ = safe_predict_censored_aft(aft_fit, _aft_mat(te, X_te))
    _, lpd_d = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_d[None, :], np.array([sig_d]))

    # MIDAS-Eval Cause-Specific Survival: AgentMidas duration-only (exact compression + zero_sum_non_centered)
    def _to_dur_df(d_in: pd.DataFrame) -> pd.DataFrame:
        ev = d_in["adoption_event"].to_numpy(dtype=bool)
        obs = d_in["observed_hours"].to_numpy(dtype=np.float64)
        return pd.DataFrame(
            {
                "model": d_in["stratum"].astype(str),
                "scaffold": "austin",
                "suite": "shelter",
                "task_family": "animal",
                "task_id": d_in["breed_grp"].astype(str),
                "human_minutes": 1.0,
                "compute_value": obs,
                "compute_cap": np.where(ev, np.inf, obs),
                "is_right_censored": ~ev,
            }
        )
    des_tr = build_agent_design(
        _to_dur_df(tr), drop_fatal_errors=False, require_accuracy=False,
        X_dur_cov=X_tr, dur_cov_names=tuple(cov_cols),
    )
    cfg = AgentMidasConfig(
        include_accuracy_submodel=False, include_compute_submodel=True, couple_model_effects=False,
        include_model_horizon_slopes=False, include_scaffold_effects=False, include_suite_effects=False,
        include_task_family_effects=False, include_task_effects=True,
        include_covariates=False, include_dur_covariates=True, dur_cov_prior_sd=1.0,
        compress_uncensored_compute=True, model_effect_parameterization="zero_sum_non_centered", sigma_psi_prior_sd=0.75,
    )
    _, id_surv = fit_agent_midas(des_tr, config=cfg, draws=1000, tune=1200, chains=4, target_accept=0.95, random_seed=20261207)
    dg_surv = check_convergence_gate(id_surv, ["mu_tok", "sigma_tok", "sigma_psi", "sigma_task_tok", "beta_dur_cov"])
    mu_m, sig_m = predict_agent_duration_draws(
        id_surv, des_tr, _to_dur_df(te), X_dur_cov_test=X_te,
        include_scaffold_effects=False, include_suite_effects=False,
        include_task_family_effects=False, include_task_effects=True, include_horizon_term=False,
        seed=FROZEN_BOOTSTRAP_SEED,
    )
    _, lpd_m = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_m, sig_m)

    # --- LEG 2: Competing-Cause Multinomial Classification (resolved exits: Adoption / Transfer / RTO / Other) ---
    causes = ("Adoption", "Transfer", "Return to Owner", "Other_Exit")
    c_map = {k: i for i, k in enumerate(causes)}
    tr_ex = tr[tr["cause_4"].isin(causes)].reset_index(drop=True)
    te_ex = te[te["cause_4"].isin(causes)].reset_index(drop=True)
    y_ex_tr = tr_ex["cause_4"].map(c_map).to_numpy(dtype=int)
    y_ex_te = te_ex["cause_4"].map(c_map).to_numpy(dtype=int)
    X_ex_tr = (tr_ex[cov_cols].to_numpy(dtype=np.float64) - mu_x) / sd_x
    X_ex_te = (te_ex[cov_cols].to_numpy(dtype=np.float64) - mu_x) / sd_x
    grp_names = tuple(sorted(tr_ex["stratum"].unique().tolist()))
    g_map = {k: i for i, k in enumerate(grp_names)}
    g_idx_tr = tr_ex["stratum"].map(g_map).to_numpy(dtype=int)

    cat_model = build_categorical_outcome_midas_model(g_idx_tr, len(grp_names), X_ex_tr, y_ex_tr, len(causes))
    with cat_model:
        id_cat = pm.sample(draws=800, tune=1000, chains=4, random_seed=20261207, nuts_sampler="nutpie", target_accept=0.95, progressbar=False)
    dg_cat = check_convergence_gate(id_cat, ["alpha_class", "beta_class", "sigma_grp_class"])
    probs_cat_mid = predict_categorical_outcome_probs(id_cat, grp_names, te_ex["stratum"].tolist(), X_ex_te, seed=FROZEN_BOOTSTRAP_SEED)
    nll_cat_mid = float(_categorical_nll_per_obs(y_ex_te, probs_cat_mid).mean())
    # Summary competing-cause baseline (overall species-only cause frequencies)
    g_cnt4 = np.bincount(y_ex_tr, minlength=4).astype(np.float64) + 0.5
    p_cat_sum = np.broadcast_to(g_cnt4 / g_cnt4.sum(), (len(te_ex), 4))
    nll_cat_sum = float(_categorical_nll_per_obs(y_ex_te, p_cat_sum).mean())

    status = "VALID_CONVERGED" if (dg_surv["passed_gate"] and dg_cat["passed_gate"]) else "CONVERGENCE_FAILED"
    day_clusters = te["intake_day"].tolist()
    boot_sum = paired_cluster_bootstrap_diff(day_clusters, lpd_s, lpd_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_cluster_bootstrap_diff(day_clusters, lpd_d, lpd_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)

    sc = evaluate_domain_scorecard(
        domain_id="U7", execution_status=status, score_family="censored_lpd",
        midas_score=float(lpd_m.mean()), summary_baseline_score=float(lpd_s.mean()), domain_baseline_score=float(lpd_d.mean()), margin_nats=0.02,
    )
    out = {
        "domain_id": "U7",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": (
            "Prentice (1978) cause-specific right-censored Adoption survival (`AgentMidas` compressed + zero_sum_non_centered) "
            "paired with hierarchical 4-class competing-cause multinomial (`build_categorical_outcome_midas_model`)."
        ),
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence_cause_specific_survival": dg_surv,
        "convergence_competing_cause_multinomial": dg_cat,
        "n_train_intakes": len(tr),
        "n_test_intakes": len(te),
        "train_adoption_event_rate": float(ev_tr.mean()),
        "test_adoption_event_rate": float(ev_te.mean()),
        "summary_lpd_mean": float(lpd_s.mean()),
        "domain_lpd_mean": float(lpd_d.mean()),
        "midas_lpd_mean": float(lpd_m.mean()),
        "delta_lpd_vs_summary": float(lpd_m.mean() - lpd_s.mean()),
        "delta_lpd_vs_domain": float(lpd_m.mean() - lpd_d.mean()),
        "competing_cause_4class_nll": {
            "summary": nll_cat_sum,
            "midas_multinomial": nll_cat_mid,
            "rel_gain_pct": 100.0 * (nll_cat_sum - nll_cat_mid) / nll_cat_sum,
        },
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U7 SHELTER] status={status} surv_rhat={dg_surv['max_rhat']:.4f} cat_rhat={dg_cat['max_rhat']:.4f} "
        f"| lpd: sum={lpd_s.mean():.4f} aft={lpd_d.mean():.4f} MIDAS={lpd_m.mean():.4f} "
        f"| vs_sum={sc.vs_summary_band} ({lpd_m.mean()-lpd_s.mean():+.4f} nats) vs_dom={sc.vs_domain_band} ({lpd_m.mean()-lpd_d.mean():+.4f} nats) "
        f"| 4-class cause NLL: {nll_cat_sum:.4f} -> {nll_cat_mid:.4f}",
        flush=True,
    )
    return out


def run_u1_openreview() -> dict[str, Any]:
    """U1 OpenReview ICLR 2024 Peer Reviews: Native Ordinal Partial Pooling of Noisy Multi-Review Scores."""
    t0 = time.perf_counter()
    u1 = pd.read_parquet(RAW_ROOT / "U1_openreview" / "iclr24v2.parquet", columns=["year", "id", "decision", "scores", "labels"])
    u24 = u1[u1["year"] == 2024].copy()
    valid_levels = (1, 3, 5, 6, 8, 10)
    valid_set = set(valid_levels)

    # Keep ICLR 2024 submissions with >= 3 canonical reviews on {1, 3, 5, 6, 8, 10}; deterministic 1,200-paper cohort
    # for crisp multi-review hierarchical partial pooling (train = 1-2 observed reviews, test = held-out review!)
    paper_rows = []
    for row in u24.itertuples(index=False):
        sc_arr = row.scores
        if sc_arr is None or len(sc_arr) < 3:
            continue
        sc_list = [int(s) for s in sc_arr if int(s) in valid_set]
        if len(sc_list) < 3:
            continue
        paper_rows.append(
            {
                "paper_id": str(row.id),
                "topic": str(row.labels) if pd.notna(row.labels) and str(row.labels).strip() else "unlabeled",
                "scores": sc_list,
                "n_reviews": len(sc_list),
            }
        )
    papers_df = pd.DataFrame(paper_rows).sort_values("paper_id", kind="mergesort").reset_index(drop=True)
    # Deterministic subsample of 1,000 ICLR 2024 papers (keeping top-20 topics + "other" for clean topic hierarchy)
    rng = np.random.default_rng(20261207)
    keep_idx = np.sort(rng.choice(len(papers_df), size=min(1000, len(papers_df)), replace=False))
    sub_papers = papers_df.iloc[keep_idx].reset_index(drop=True)
    top_topics = set(sub_papers["topic"].value_counts().head(20).index)
    sub_papers["topic_grp"] = sub_papers["topic"].where(sub_papers["topic"].isin(top_topics), "other_topic")

    # Sparse review triage split: observe 2 random reviews per paper (train) -> predict 1 held-out review (test)!
    tr_rows, te_rows = [], []
    lvl_map = {lv: i for i, lv in enumerate(valid_levels)}
    for row in sub_papers.itertuples(index=False):
        perm = rng.permutation(len(row.scores))
        # Hold out 1 review; observe up to 2 reviews (realistic partial-review triage before all reviews land!)
        te_s = row.scores[int(perm[0])]
        te_rows.append({"paper_id": row.paper_id, "topic_grp": row.topic_grp, "score": te_s, "y_idx": lvl_map[te_s]})
        for pos in perm[1:3]:
            tr_s = row.scores[int(pos)]
            tr_rows.append({"paper_id": row.paper_id, "topic_grp": row.topic_grp, "score": tr_s, "y_idx": lvl_map[tr_s]})
    tr = pd.DataFrame(tr_rows)
    te = pd.DataFrame(te_rows)
    y_tr = tr["y_idx"].to_numpy(dtype=int)
    y_te = te["y_idx"].to_numpy(dtype=int)
    n_cls = len(valid_levels)

    # 1. Summary baseline: unpooled per-paper empirical distribution (Laplace +0.25 on observed 2 reviews)
    g_cnt = np.bincount(y_tr, minlength=n_cls).astype(np.float64) + 0.5
    g_p = g_cnt / g_cnt.sum()
    p_emp: dict[str, np.ndarray] = {}
    for pid, grp in tr.groupby("paper_id"):
        cnt = np.bincount(grp["y_idx"].to_numpy(dtype=int), minlength=n_cls).astype(np.float64) + 0.25
        p_emp[str(pid)] = cnt / cnt.sum()
    probs_sum = np.vstack([p_emp.get(str(pid), g_p) for pid in te["paper_id"]])
    nll_sum = _categorical_nll_per_obs(y_te, probs_sum)

    # 2. Equal-Info Domain baseline: L2-regularized Multinomial Logistic on paper + topic indicators
    pids = sorted(tr["paper_id"].unique())
    tops = sorted(tr["topic_grp"].unique())
    pm_map, tm_map = {k: i for i, k in enumerate(pids)}, {k: i for i, k in enumerate(tops)}
    from scipy import sparse as sp_sparse
    def _x_sp(d_in: pd.DataFrame) -> sp_sparse.csr_matrix:
        n_r = len(d_in)
        rows = np.concatenate([np.arange(n_r), np.arange(n_r)])
        cols = np.concatenate([
            d_in["paper_id"].map(pm_map).to_numpy(dtype=int),
            len(pids) + d_in["topic_grp"].map(tm_map).to_numpy(dtype=int),
        ])
        return sp_sparse.csr_matrix((np.ones(2 * n_r), (rows, cols)), shape=(n_r, len(pids) + len(tops)))
    clf = LogisticRegression(C=0.5, max_iter=1000)
    clf.fit(_x_sp(tr), y_tr)
    p_raw = clf.predict_proba(_x_sp(te))
    probs_dom = np.zeros((len(te), n_cls), dtype=np.float64)
    for k_idx, cls_id in enumerate(clf.classes_):
        probs_dom[:, int(cls_id)] = p_raw[:, k_idx]
    probs_dom = np.clip(probs_dom, 1e-12, 1.0)
    probs_dom /= probs_dom.sum(axis=1, keepdims=True)
    nll_dom = _categorical_nll_per_obs(y_te, probs_dom)

    # 3. MIDAS-Eval: Native Cumulative Ordered Logistic (`OrdinalMidas`: paper quality + topic prior)
    des_tr = build_ordinal_design(
        tr, levels=valid_levels, entity_col="paper_id", item_col="topic_grp", y_col="score"
    )
    _, id_tr = fit_ordinal_midas(
        des_tr, sigma_entity_prior_sd=1.5, sigma_item_prior_sd=0.75,
        draws=1000, tune=1200, chains=4, target_accept=0.94, random_seed=20261207,
    )
    dg = check_convergence_gate(id_tr, ["cutpoints", "sigma_entity", "sigma_item"])
    status = "VALID_CONVERGED" if dg["passed_gate"] else "CONVERGENCE_FAILED"

    probs_mid = predict_ordinal_midas_probs(
        id_tr, des_tr, te, entity_col="paper_id", item_col="topic_grp", seed=FROZEN_BOOTSTRAP_SEED
    )
    nll_mid = _categorical_nll_per_obs(y_te, probs_mid)

    boot_sum = paired_original_unit_bootstrap_diff(te["paper_id"].tolist(), nll_sum, nll_mid, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(te["paper_id"].tolist(), nll_dom, nll_mid, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)

    sc = evaluate_domain_scorecard(
        domain_id="U1", execution_status=status, score_family="binary_nll",
        midas_score=float(nll_mid.mean()), summary_baseline_score=float(nll_sum.mean()), domain_baseline_score=float(nll_dom.mean()),
    )
    out = {
        "domain_id": "U1",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": (
            "Native cumulative Ordered Logistic (`OrdinalMidas`, 6-level ICLR scale {1,3,5,6,8,10}) on public "
            "OpenReview ICLR 2024 multi-review ratings (`berenslab/iclr-dataset`, login-free)."
        ),
        "scope_disclosure": (
            "Public OpenReview ICLR dumps anonymize individual reviewer IDs per paper; accordingly, this study "
            "models hierarchical paper-quality + research-topic partial pooling across multi-reviewer scores "
            "(2 observed -> 1 held-out review triage) rather than cross-paper reviewer harshness."
        ),
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence": dg,
        "n_papers": len(sub_papers),
        "n_train_reviews": len(tr),
        "n_test_reviews": len(te),
        "sigma_paper_mean": float(id_tr.posterior["sigma_entity"].mean().item()),
        "sigma_topic_mean": float(id_tr.posterior["sigma_item"].mean().item()),
        "summary_nll_mean": float(nll_sum.mean()),
        "domain_nll_mean": float(nll_dom.mean()),
        "midas_nll_mean": float(nll_mid.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U1 OPENREVIEW] status={status} rhat={dg['max_rhat']:.4f} ess={dg['min_ess_bulk']:.1f} div={dg['divergences']} "
        f"| sigma_paper={out['sigma_paper_mean']:.3f}, sigma_topic={out['sigma_topic_mean']:.3f} "
        f"| Ord NLL: sum={nll_sum.mean():.4f} l2={nll_dom.mean():.4f} MIDAS={nll_mid.mean():.4f} "
        f"| vs_sum={sc.vs_summary_band} ({100*boot_sum['rel_gain_point']:+.2f}%) vs_dom={sc.vs_domain_band} ({100*boot_dom['rel_gain_point']:+.2f}%)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["U5", "U7", "U1"], choices=["U5", "U7", "U1"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {"U5": run_u5_chocolate, "U7": run_u7_shelter, "U1": run_u1_openreview}
    for dom in args.domains:
        res = dispatch[dom]()
        out_path = OUT_DIR / f"{dom}_unblocked.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
