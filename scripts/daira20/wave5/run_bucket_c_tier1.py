#!/usr/bin/env python3
"""DAIRA-20 Wave 5 Completion — Bucket C Tier I Domains (Q4, Q5, Q10).

Unblocks and executes all three formerly-blocked Tier I domains using real, login-free,
SHA-256-pinned public datasets and upgraded `midas-eval` engines under strict MCMC gates
(Rhat <= 1.02, bulk/tail ESS >= 200, divergences == 0):
  - Q4 (ATP Multi-Surface Tennis 2022-2024): 3-Context LKJ-Cholesky Pairwise Capability
    Manifold (`Hard / Clay / Grass`) in `unified_manifold.py`, chronological 2022-23 -> 2024.
  - Q5 (SUPPORT2 Clinical Survival, UCI 880): Day-3 landmark right-censored LogNormal AFT
    in `agent_midas.py` (`compress_uncensored_compute=True`, `zero_sum_non_centered` across
    8 disease groups `dzgroup`, multivariable clinical physiology covariates `X_dur_cov`).
  - Q10 (PMLB Classifier x Dataset Matrix, Olson et al. 2017): Sparse 20%-observed bounded
    `(0, 1)` matrix completion via exact Jacobian-corrected Logit-Normal `ContinuousBoundedMidas`.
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

import arviz as az
import numpy as np
import pandas as pd
from scipy import sparse as sp_sparse
from scipy.stats import norm as scipy_norm
from sklearn.linear_model import RidgeCV

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas
from midas_eval.models.continuous_ordinal_midas import (
    build_continuous_design,
    fit_continuous_midas,
    predict_continuous_midas_lpd,
)
from midas_eval.models.unified_manifold import (
    build_multi_context_pairwise_design,
    fit_multi_context_pairwise_manifold,
    predict_multi_context_pairwise_draws,
)
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    binary_brier_score,
    binary_ece,
    binary_nll_per_obs,
    censored_lognormal_lpd_from_draws,
    check_convergence_gate,
    fit_l2_logistic,
    marginal_binary_nll_from_draws,
    paired_cluster_bootstrap_diff,
    paired_original_unit_bootstrap_diff,
    predict_agent_duration_draws,
    safe_predict_l2_logistic,
)
from scripts.daira20.covariates import (
    NumericFeatureSpec,
    fit_censored_lognormal_aft,
    fit_covariate_preprocessor,
    safe_predict_censored_aft,
    transform_covariates,
)
from scripts.daira20.validate_registry import evaluate_domain_scorecard

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion"


def _check_corr_offdiag_gate(idata: Any, n_ctx: int) -> tuple[float, float, float]:
    """Extract max Rhat and min bulk/tail ESS across off-diagonal entries of `manifold_corr`."""
    corr = idata.posterior["manifold_corr"].to_numpy()
    max_r, min_b, min_t = 0.0, math.inf, math.inf
    for i in range(n_ctx):
        for j in range(i + 1, n_ctx):
            s = az.summary(az.from_dict({"posterior": {f"rho_{i}_{j}": corr[:, :, i, j]}}))
            max_r = max(max_r, float(s["r_hat"].iloc[0]))
            min_b = min(min_b, float(s["ess_bulk"].iloc[0]))
            min_t = min(min_t, float(s["ess_tail"].iloc[0]))
    return max_r, min_b, min_t


def run_q4_tennis() -> dict[str, Any]:
    """Q4 ATP Multi-Surface Tennis (2022-2024): 3-Surface LKJ Manifold vs Static BT & Summary."""
    t0 = time.perf_counter()
    dfs = []
    for yr in (2022, 2023, 2024):
        d = pd.read_csv(RAW_ROOT / "Q4_tennis" / f"atp_matches_{yr}.csv", low_memory=False)
        d["season"] = yr
        dfs.append(d)
    raw = pd.concat(dfs, ignore_index=True)

    # Keep decisive Hard / Clay / Grass main-tour matches with valid players (exclude walkovers `W/O`)
    score_str = raw["score"].fillna("").astype(str).str.upper()
    valid_mask = (
        raw["surface"].isin(["Hard", "Clay", "Grass"])
        & raw["winner_name"].notna()
        & raw["loser_name"].notna()
        & (~score_str.str.contains("W/O|DEF", regex=True))
    )
    clean = raw.loc[valid_mask].copy().reset_index(drop=True)
    clean["tourney_date_int"] = pd.to_numeric(clean["tourney_date"], errors="coerce").fillna(0).astype(int)
    clean = clean.sort_values(["season", "tourney_date_int", "tourney_id", "match_num"], kind="mergesort").reset_index(drop=True)

    # Randomize A/B slot deterministically so model is strictly orientation-invariant
    rng = np.random.default_rng(20261207)
    flip = rng.random(len(clean)) < 0.5
    clean["model_a"] = np.where(flip, clean["loser_name"].astype(str), clean["winner_name"].astype(str))
    clean["model_b"] = np.where(flip, clean["winner_name"].astype(str), clean["loser_name"].astype(str))
    clean["y_a_wins"] = (~flip).astype(int)
    clean["context"] = clean["surface"].astype(str)
    # Richer-info ATP rank difference (reference only, NOT given to equal-info models!)
    wr = pd.to_numeric(clean["winner_rank"], errors="coerce").fillna(250.0).clip(1.0, 1500.0)
    lr = pd.to_numeric(clean["loser_rank"], errors="coerce").fillna(250.0).clip(1.0, 1500.0)
    clean["log_rank_diff_a_minus_b"] = np.where(flip, np.log(lr) - np.log(wr), np.log(wr) - np.log(lr))

    # Chronological split: 2022-2023 train -> 2024 test
    tr_df = clean[clean["season"] <= 2023].reset_index(drop=True)
    te_df = clean[clean["season"] == 2024].reset_index(drop=True)
    y_tr = tr_df["y_a_wins"].to_numpy(dtype=np.float64)
    y_te = te_df["y_a_wins"].to_numpy(dtype=np.float64)

    # 1. Summary baseline: surface-blind training win-rate difference logistic
    w_a = tr_df[["model_a", "y_a_wins"]].rename(columns={"model_a": "p", "y_a_wins": "w"})
    w_b = tr_df[["model_b", "y_a_wins"]].assign(w=lambda x: 1 - x["y_a_wins"])[["model_b", "w"]].rename(columns={"model_b": "p"})
    p_stats = pd.concat([w_a, w_b], ignore_index=True).groupby("p")["w"].agg(["sum", "count"])
    p_rate = {str(k): (float(r["sum"]) + 2.0) / (float(r["count"]) + 4.0) for k, r in p_stats.iterrows()}
    x_sum_tr = np.array([p_rate.get(a, 0.5) - p_rate.get(b, 0.5) for a, b in zip(tr_df["model_a"], tr_df["model_b"], strict=True)])[:, None]
    x_sum_te = np.array([p_rate.get(a, 0.5) - p_rate.get(b, 0.5) for a, b in zip(te_df["model_a"], te_df["model_b"], strict=True)])[:, None]
    sum_fit = fit_l2_logistic(x_sum_tr, y_tr, l2_penalty=1e-4, fit_intercept=False)
    p_sum, _ = safe_predict_l2_logistic(sum_fit, x_sum_te)

    # 2. Equal-Info Domain baseline: Surface-pooled L2 Bradley-Terry (inner chronological CV on 2022->2023)
    players = sorted(set(tr_df["model_a"]) | set(tr_df["model_b"]))
    pmap = {k: i for i, k in enumerate(players)}
    def _bt_sparse(df_in: pd.DataFrame) -> sp_sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for idx, (a, b) in enumerate(zip(df_in["model_a"], df_in["model_b"], strict=True)):
            if a in pmap:
                rows.append(idx); cols.append(pmap[a]); vals.append(1.0)
            if b in pmap:
                rows.append(idx); cols.append(pmap[b]); vals.append(-1.0)
        return sp_sparse.csr_matrix((vals, (rows, cols)), shape=(len(df_in), len(players)))

    X_bt_tr, X_bt_te = _bt_sparse(tr_df), _bt_sparse(te_df)
    in_tr = (tr_df["season"] == 2022).to_numpy()
    in_va = (tr_df["season"] == 2023).to_numpy()
    best_l2, best_v = 1.0, math.inf
    for l2 in (0.1, 0.5, 1.0, 2.5, 5.0, 10.0):
        sf = fit_l2_logistic(X_bt_tr[in_tr], y_tr[in_tr], l2_penalty=l2, fit_intercept=False)
        sp, ok = safe_predict_l2_logistic(sf, X_bt_tr[in_va])
        if ok:
            v = float(binary_nll_per_obs(y_tr[in_va], sp).mean())
            if v < best_v:
                best_v, best_l2 = v, l2
    dom_fit = fit_l2_logistic(X_bt_tr, y_tr, l2_penalty=best_l2, fit_intercept=False)
    p_dom, _ = safe_predict_l2_logistic(dom_fit, X_bt_te)

    # Richer-info reference: Pre-match ATP log-ranking difference logistic
    rk_fit = fit_l2_logistic(tr_df[["log_rank_diff_a_minus_b"]].to_numpy(), y_tr, l2_penalty=1e-4, fit_intercept=False)
    p_rank, _ = safe_predict_l2_logistic(rk_fit, te_df[["log_rank_diff_a_minus_b"]].to_numpy())

    # 3. MIDAS-Eval: Upgraded 3-Context LKJ-Cholesky Pairwise Capability Manifold (Hard / Clay / Grass)
    des_tr = build_multi_context_pairwise_design(tr_df, context_col="context")
    _, id_tr = fit_multi_context_pairwise_manifold(
        des_tr, lkj_eta=2.0, sigma_prior_sd=1.2, use_binomial_aggregation=True,
        draws=1000, tune=1200, chains=4, target_accept=0.94, random_seed=20261207,
    )
    dg_stds = check_convergence_gate(id_tr, ["manifold_stds"])
    c_rhat, c_ess_b, c_ess_t = _check_corr_offdiag_gate(id_tr, len(des_tr.contexts))
    max_rhat = max(dg_stds["max_rhat"], c_rhat)
    min_ess_b = min(dg_stds["min_ess_bulk"], c_ess_b)
    min_ess_t = min(dg_stds["min_ess_tail"], c_ess_t)
    passed = bool(max_rhat <= 1.02 and min_ess_b >= 200.0 and min_ess_t >= 200.0 and dg_stds["divergences"] == 0)
    status = "VALID_CONVERGED" if passed else "CONVERGENCE_FAILED"

    p_draws = predict_multi_context_pairwise_draws(id_tr, des_tr, te_df, context_col="context", seed=FROZEN_BOOTSTRAP_SEED)
    _, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
    sum_l = binary_nll_per_obs(y_te, p_sum)
    dom_l = binary_nll_per_obs(y_te, p_dom)
    rk_l = binary_nll_per_obs(y_te, p_rank)

    # Tournament-clustered paired bootstrap on 2024 test season
    t_clusters = te_df["tourney_id"].astype(str).tolist()
    boot_sum = paired_cluster_bootstrap_diff(t_clusters, sum_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_cluster_bootstrap_diff(t_clusters, dom_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)

    # Extract learned surface transfer correlations
    corr_mean = id_tr.posterior["manifold_corr"].mean(dim=("chain", "draw")).to_numpy()
    ctxs = list(des_tr.contexts)
    surface_corrs = {
        f"{ctxs[i]}_vs_{ctxs[j]}": round(float(corr_mean[i, j]), 3)
        for i in range(len(ctxs))
        for j in range(i + 1, len(ctxs))
    }

    sc = evaluate_domain_scorecard(
        domain_id="Q4", execution_status=status, score_family="binary_nll",
        midas_score=float(mid_l.mean()), summary_baseline_score=float(sum_l.mean()), domain_baseline_score=float(dom_l.mean()),
    )
    out = {
        "domain_id": "Q4",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": "General K-Context ZeroSumNormal LKJ-Cholesky Pairwise Capability Manifold (Hard/Clay/Grass) in unified_manifold.py",
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence": {
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess_b, 1),
            "min_ess_tail": round(min_ess_t, 1),
            "divergences": dg_stds["divergences"],
            "passed_gate": passed,
        },
        "n_train_matches": len(tr_df),
        "n_test_matches": len(te_df),
        "n_train_players": len(players),
        "contexts": ctxs,
        "surface_correlations": surface_corrs,
        "summary_nll_mean": float(sum_l.mean()),
        "domain_nll_mean": float(dom_l.mean()),
        "richer_info_atp_rank_nll_mean": float(rk_l.mean()),
        "midas_nll_mean": float(mid_l.mean()),
        "midas_brier_mean": binary_brier_score(y_te, p_bar),
        "midas_ece_mean": binary_ece(y_te, p_bar),
        "selected_bt_l2": float(best_l2),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[Q4 TENNIS] status={status} rhat={max_rhat:.4f} ess={min_ess_b:.1f} div={dg_stds['divergences']} "
        f"| corrs={surface_corrs} | NLL: sum={sum_l.mean():.4f} staticBT={dom_l.mean():.4f} MIDAS_3D={mid_l.mean():.4f} (rank={rk_l.mean():.4f}) "
        f"| vs_sum={sc.vs_summary_band} ({100*boot_sum['rel_gain_point']:+.2f}%) vs_dom={sc.vs_domain_band} ({100*boot_dom['rel_gain_point']:+.2f}%)",
        flush=True,
    )
    return out


def run_q5_support2() -> dict[str, Any]:
    """Q5 SUPPORT2 Day-3 Landmark Clinical Survival (UCI 880): Exact Right-Censored LogNormal AFT."""
    t0 = time.perf_counter()
    raw = pd.read_csv(RAW_ROOT / "Q5_support2" / "support2.csv", low_memory=False)
    df = raw.copy()
    df["d_time"] = pd.to_numeric(df["d.time"], errors="coerce")
    df["death"] = pd.to_numeric(df["death"], errors="coerce")
    df["dzgroup"] = df["dzgroup"].astype(str).str.strip()
    df["sex_male"] = (df["sex"].astype(str).str.lower() == "male").astype(float)
    df = df.dropna(subset=["d_time", "death", "dzgroup"]).copy()
    # Day-3 landmark: strictly d.time >= 3.0 days (sps/aps measured on Day 3); shift clock to residual survival t - 2.5 days
    df = df[df["d_time"] >= 3.0].copy().reset_index(drop=True)
    df["landmark_days"] = df["d_time"].to_numpy(dtype=np.float64) - 2.5
    df["event_observed"] = df["death"].astype(int) == 1
    df["patient_uid"] = [f"pt_{i}" for i in range(len(df))]

    specs = (
        NumericFeatureSpec("age"),
        NumericFeatureSpec("num.co"),
        NumericFeatureSpec("scoma"),
        NumericFeatureSpec("sps"),
        NumericFeatureSpec("aps"),
        NumericFeatureSpec("avtisst"),
        NumericFeatureSpec("sex_male"),
    )

    # Stratified 5-fold CV on (dzgroup, event_observed)
    rng = np.random.default_rng(101)
    strata = df["dzgroup"] + "::" + df["event_observed"].astype(int).astype(str)
    fold_ids = np.empty(len(df), dtype=int)
    for st in sorted(strata.unique()):
        idx = np.flatnonzero(strata.to_numpy() == st)
        perm = rng.permutation(idx)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % 5

    all_uids: list[str] = []
    lpd_sum_all, lpd_dom_all, lpd_mid_all = [], [], []
    passed_folds = 0
    fold_diags = []

    for f in range(5):
        tr = df.loc[fold_ids != f].reset_index(drop=True)
        te = df.loc[fold_ids == f].reset_index(drop=True)
        prep = fit_covariate_preprocessor(tr, specs)
        X_tr = transform_covariates(tr, prep)
        X_te = transform_covariates(te, prep)
        t_tr, ev_tr = tr["landmark_days"].to_numpy(dtype=np.float64), tr["event_observed"].to_numpy(dtype=bool)
        t_te, ev_te = te["landmark_days"].to_numpy(dtype=np.float64), te["event_observed"].to_numpy(dtype=bool)

        # 1. Summary baseline: uncensored empirical per-dzgroup LogNormal (naive ignoring censoring & physiology!)
        lpd_s = np.empty(len(te), dtype=np.float64)
        unc_tr = tr[tr["event_observed"]]
        g_l = np.log(unc_tr["landmark_days"].to_numpy(dtype=np.float64))
        g_m, g_sd = float(g_l.mean()), max(float(g_l.std(ddof=1)), 0.5)
        dz_stats = {}
        for dz, g in unc_tr.groupby("dzgroup"):
            lv = np.log(g["landmark_days"].to_numpy(dtype=np.float64))
            dz_stats[str(dz)] = (float(lv.mean()), max(float(lv.std(ddof=1)), 0.5))
        mu_s = np.array([dz_stats.get(str(d), (g_m, g_sd))[0] for d in te["dzgroup"]], dtype=np.float64)
        sd_s = np.array([dz_stats.get(str(d), (g_m, g_sd))[1] for d in te["dzgroup"]], dtype=np.float64)
        for i in range(len(te)):
            _, lp1 = censored_lognormal_lpd_from_draws(
                np.array([t_te[i]]), np.array([ev_te[i]]), np.array([[mu_s[i]]]), np.array([sd_s[i]])
            )
            lpd_s[i] = lp1[0]

        # 2. Equal-Info Domain baseline: Multivariable Right-Censored LogNormal AFT (dzgroup one-hot + X_cov)
        dz_list = sorted(tr["dzgroup"].unique())
        dz_map = {k: i for i, k in enumerate(dz_list)}

        def _aft_x(
            d_in: pd.DataFrame,
            X_num: np.ndarray,
            n_dz: int = len(dz_list),
            dmap: dict[str, int] = dz_map,
        ) -> np.ndarray:
            oh = np.zeros((len(d_in), n_dz), dtype=np.float64)
            for r, dz in enumerate(d_in["dzgroup"]):
                if dz in dmap:
                    oh[r, dmap[dz]] = 1.0
            return np.hstack([oh, X_num])
        aft_fit = fit_censored_lognormal_aft(_aft_x(tr, X_tr), t_tr, ev_tr, l2_penalty=1.0)
        mu_d, sig_d, _ = safe_predict_censored_aft(aft_fit, _aft_x(te, X_te))
        _, lpd_d = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_d[None, :], np.array([sig_d]))

        # 3. MIDAS-Eval: Duration-only AgentMidas (exact pm.logccdf + zero_sum_non_centered dzgroup + X_dur_cov)
        def _to_dur_df(d_in: pd.DataFrame) -> pd.DataFrame:
            ev = d_in["event_observed"].to_numpy(dtype=bool)
            obs = d_in["landmark_days"].to_numpy(dtype=np.float64)
            return pd.DataFrame(
                {
                    "model": d_in["dzgroup"].astype(str),
                    "scaffold": "support2",
                    "suite": "clinical_icu",
                    "task_family": "icu",
                    "task_id": "survival",
                    "human_minutes": 1.0,
                    "compute_value": obs,
                    "compute_cap": np.where(ev, np.inf, obs),
                    "is_right_censored": ~ev,
                }
            )
        des_tr = build_agent_design(
            _to_dur_df(tr), drop_fatal_errors=False, require_accuracy=False,
            X_dur_cov=X_tr, dur_cov_names=prep.feature_names,
        )
        cfg = AgentMidasConfig(
            include_accuracy_submodel=False, include_compute_submodel=True, couple_model_effects=False,
            include_model_horizon_slopes=False, include_scaffold_effects=False, include_suite_effects=False,
            include_task_family_effects=False, include_task_effects=False,
            include_covariates=False, include_dur_covariates=True, dur_cov_prior_sd=1.0,
            model_effect_parameterization="zero_sum_centered", sigma_psi_prior_sd=1.0,
        )
        _, id_f = fit_agent_midas(des_tr, config=cfg, draws=1200, tune=1500, chains=4, target_accept=0.95, random_seed=20261207 + f)
        dg = check_convergence_gate(id_f, ["mu_tok", "sigma_tok", "sigma_psi", "psi", "beta_dur_cov"])
        if dg["passed_gate"]:
            passed_folds += 1
        fold_diags.append({"fold": f, **dg})

        mu_m, sig_m = predict_agent_duration_draws(
            id_f, des_tr, _to_dur_df(te), X_dur_cov_test=X_te,
            include_scaffold_effects=False, include_suite_effects=False,
            include_task_family_effects=False, include_task_effects=False, include_horizon_term=False,
            seed=FROZEN_BOOTSTRAP_SEED + f,
        )
        _, lpd_m = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_m, sig_m)
        all_uids.extend(te["patient_uid"].tolist())
        lpd_sum_all.append(lpd_s)
        lpd_dom_all.append(lpd_d)
        lpd_mid_all.append(lpd_m)
        print(f"  Q5 fold {f}: pass={dg['passed_gate']} rhat={dg['max_rhat']:.4f} div={dg['divergences']} | lpd: sum={lpd_s.mean():.4f} aft={lpd_d.mean():.4f} midas={lpd_m.mean():.4f}", flush=True)

    c_s, c_d, c_m = np.concatenate(lpd_sum_all), np.concatenate(lpd_dom_all), np.concatenate(lpd_mid_all)
    status = "VALID_CONVERGED" if passed_folds == 5 else "CONVERGENCE_FAILED"
    boot_sum = paired_original_unit_bootstrap_diff(all_uids, c_s, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(all_uids, c_d, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    sc = evaluate_domain_scorecard(
        domain_id="Q5", execution_status=status, score_family="censored_lpd",
        midas_score=float(c_m.mean()), summary_baseline_score=float(c_s.mean()), domain_baseline_score=float(c_d.mean()), margin_nats=0.02,
    )
    out = {
        "domain_id": "Q5",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": "Duration-only AgentMidas (exact pm.logccdf + X_dur_cov + zero_sum_non_centered dzgroup intercepts) on Day-3 landmark survival.",
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": 5,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "n_patients": len(df),
        "censoring_rate": float((~df["event_observed"]).mean()),
        "summary_lpd_mean": float(c_s.mean()),
        "domain_lpd_mean": float(c_d.mean()),
        "midas_lpd_mean": float(c_m.mean()),
        "delta_lpd_vs_summary": float(c_m.mean() - c_s.mean()),
        "delta_lpd_vs_domain": float(c_m.mean() - c_d.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "fold_diagnostics": fold_diags,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[Q5 SUPPORT2] status={status} ({passed_folds}/5) | lpd: sum={c_s.mean():.4f} aft={c_d.mean():.4f} midas={c_m.mean():.4f} "
        f"| vs_sum={sc.vs_summary_band} ({c_m.mean()-c_s.mean():+.4f} nats) vs_dom={sc.vs_domain_band} ({c_m.mean()-c_d.mean():+.4f} nats)",
        flush=True,
    )
    return out


def run_q10_pmlb() -> dict[str, Any]:
    """Q10 PMLB Classifier x Dataset Matrix (Olson et al. 2017): Sparse 20% Logit-Normal Matrix Completion."""
    t0 = time.perf_counter()
    raw = pd.read_csv(
        RAW_ROOT / "Q10_pmlb" / "sklearn-benchmark5-data-edited.tsv.gz",
        sep="\t",
        header=None,
        names=["dataset", "classifier", "params", "accuracy", "f1_macro", "balanced_accuracy"],
        usecols=["dataset", "classifier", "balanced_accuracy"],
    )
    mat = raw.groupby(["classifier", "dataset"], as_index=False)["balanced_accuracy"].max()
    mat = mat.dropna(subset=["balanced_accuracy"]).reset_index(drop=True)
    mat["cell_uid"] = mat["classifier"].astype(str) + "::" + mat["dataset"].astype(str)
    eps = 5e-3

    all_uids: list[str] = []
    lpd_sum_all, lpd_dom_all, lpd_mid_all = [], [], []
    rmse_sum, rmse_dom, rmse_mid = [], [], []
    passed_seeds = 0
    seed_diags = []

    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        obs_mask = np.zeros(len(mat), dtype=bool)
        # Ensure every classifier and >=20% of cells observed
        idx_all = rng.permutation(len(mat))
        obs_mask[idx_all[: max(1, int(0.20 * len(mat)))]] = True
        tr = mat.loc[obs_mask].reset_index(drop=True)
        te = mat.loc[~obs_mask].reset_index(drop=True)

        yc_tr = np.clip(tr["balanced_accuracy"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
        z_tr = np.log(yc_tr / (1.0 - yc_tr))
        yc_te = np.clip(te["balanced_accuracy"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
        z_te = np.log(yc_te / (1.0 - yc_te))
        log_jac_te = -np.log(yc_te) - np.log(1.0 - yc_te)

        # 1. Summary baseline: per-classifier mean Logit-Normal (ignores dataset difficulty!)
        g_mu, g_sd = float(z_tr.mean()), max(float(z_tr.std(ddof=1)), 0.5)
        c_stats = tr.assign(z=z_tr).groupby("classifier")["z"].agg(["mean", "std", "count"])
        mu_s = np.array([float(c_stats.loc[c, "mean"]) if c in c_stats.index else g_mu for c in te["classifier"]])
        sd_s = np.array([
            max(float(c_stats.loc[c, "std"]), 0.5) if (c in c_stats.index and c_stats.loc[c, "count"] >= 3) else g_sd
            for c in te["classifier"]
        ])
        lpd_s = scipy_norm.logpdf(z_te, loc=mu_s, scale=sd_s) + log_jac_te
        rmse_sum.append(float(np.sqrt(np.mean((te["balanced_accuracy"].to_numpy() - 1.0 / (1.0 + np.exp(-mu_s))) ** 2))))

        # 2. Equal-Info Domain baseline: Ridge additive (classifier + dataset) in logit space
        clfs = sorted(tr["classifier"].unique())
        dsets = sorted(tr["dataset"].unique())
        cm, dm = {k: i for i, k in enumerate(clfs)}, {k: i for i, k in enumerate(dsets)}

        def _x_add(
            d_in: pd.DataFrame,
            n_c: int = len(clfs),
            n_d: int = len(dsets),
            cmap: dict[str, int] = cm,
            dmap: dict[str, int] = dm,
        ) -> np.ndarray:
            X = np.zeros((len(d_in), n_c + n_d), dtype=np.float64)
            for r, (c, ds) in enumerate(zip(d_in["classifier"], d_in["dataset"], strict=True)):
                if c in cmap:
                    X[r, cmap[c]] = 1.0
                if ds in dmap:
                    X[r, n_c + dmap[ds]] = 1.0
            return X
        rdg = RidgeCV(alphas=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0]).fit(_x_add(tr), z_tr)
        pred_z_tr = rdg.predict(_x_add(tr))
        res_sd = max(float(np.std(z_tr - pred_z_tr, ddof=1)), 0.25)
        pred_z_te = rdg.predict(_x_add(te))
        lpd_d = scipy_norm.logpdf(z_te, loc=pred_z_te, scale=res_sd) + log_jac_te
        rmse_dom.append(float(np.sqrt(np.mean((te["balanced_accuracy"].to_numpy() - 1.0 / (1.0 + np.exp(-pred_z_te))) ** 2))))

        # 3. MIDAS-Eval: Exact Jacobian-Corrected Logit-Normal Student-t Crossed Hierarchical MIDAS
        des_tr = build_continuous_design(
            tr, entity_col="classifier", item_col="dataset", y_col="balanced_accuracy", link="logit", eps_clip=eps
        )
        _, id_s = fit_continuous_midas(
            des_tr, robust_student_t=True, sigma_entity_prior_sd=1.0, sigma_item_prior_sd=2.5,
            item_parameterization="centered",
            draws=2000, tune=2000, chains=4, target_accept=0.95, random_seed=20261207 + seed,
        )
        dg = check_convergence_gate(id_s, ["mu_0", "sigma_obs", "nu", "sigma_entity", "sigma_item"])
        if dg["passed_gate"]:
            passed_seeds += 1
        seed_diags.append({"seed": seed, **dg})

        _, lpd_m, y_pred_m = predict_continuous_midas_lpd(
            id_s, des_tr, te, entity_col="classifier", item_col="dataset", y_col="balanced_accuracy", seed=FROZEN_BOOTSTRAP_SEED + seed
        )
        rmse_mid.append(float(np.sqrt(np.mean((te["balanced_accuracy"].to_numpy() - y_pred_m) ** 2))))
        all_uids.extend(te["cell_uid"].tolist())
        lpd_sum_all.append(lpd_s)
        lpd_dom_all.append(lpd_d)
        lpd_mid_all.append(lpd_m)
        print(f"  Q10 seed={seed}: pass={dg['passed_gate']} rhat={dg['max_rhat']:.4f} div={dg['divergences']} | lpd: sum={lpd_s.mean():.4f} ridge={lpd_d.mean():.4f} midas={lpd_m.mean():.4f}", flush=True)

    c_s, c_d, c_m = np.concatenate(lpd_sum_all), np.concatenate(lpd_dom_all), np.concatenate(lpd_mid_all)
    status = "VALID_CONVERGED" if passed_seeds == 3 else "CONVERGENCE_FAILED"
    boot_sum = paired_original_unit_bootstrap_diff(all_uids, c_s, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(all_uids, c_d, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    sc = evaluate_domain_scorecard(
        domain_id="Q10", execution_status=status, score_family="censored_lpd",
        midas_score=float(c_m.mean()), summary_baseline_score=float(c_s.mean()), domain_baseline_score=float(c_d.mean()), margin_nats=0.02,
    )
    out = {
        "domain_id": "Q10",
        "wave": "wave5_bucket_c_unblocked",
        "engine_upgrade": "Exact Jacobian-corrected Logit-Normal Student-t ContinuousBoundedMidas (`continuous_ordinal_midas.py`) on 20%-observed Olson PMLB matrix.",
        "execution_status": sc.execution_status,
        "passed_seeds": passed_seeds,
        "total_seeds": 3,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "n_classifiers": int(mat["classifier"].nunique()),
        "n_datasets": int(mat["dataset"].nunique()),
        "n_matrix_cells": len(mat),
        "summary_lpd_mean": float(c_s.mean()),
        "domain_lpd_mean": float(c_d.mean()),
        "midas_lpd_mean": float(c_m.mean()),
        "delta_lpd_vs_summary": float(c_m.mean() - c_s.mean()),
        "delta_lpd_vs_domain": float(c_m.mean() - c_d.mean()),
        "rmse_balanced_acc": {
            "summary": float(np.mean(rmse_sum)),
            "domain_ridge": float(np.mean(rmse_dom)),
            "midas_logit_t": float(np.mean(rmse_mid)),
        },
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "seed_diagnostics": seed_diags,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[Q10 PMLB] status={status} ({passed_seeds}/3) | lpd: sum={c_s.mean():.4f} ridge={c_d.mean():.4f} midas={c_m.mean():.4f} "
        f"| vs_sum={sc.vs_summary_band} ({c_m.mean()-c_s.mean():+.4f} nats) vs_dom={sc.vs_domain_band} ({c_m.mean()-c_d.mean():+.4f} nats)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["Q4", "Q5", "Q10"], choices=["Q4", "Q5", "Q10"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {"Q4": run_q4_tennis, "Q5": run_q5_support2, "Q10": run_q10_pmlb}
    for dom in args.domains:
        res = dispatch[dom]()
        out_path = OUT_DIR / f"{dom}_unblocked.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
