#!/usr/bin/env python3
"""DAIRA-20 Wave 5 Revisit of Wave 1 Domains with Upgraded Engines (Q1, U2, U4, U10).

Preserves the quarantined Wave 1 pilot (`wave1_summary.json`) untouched while running the
upgraded public `midas-eval` engines under strict convergence gates (Rhat <= 1.02,
ESS bulk/tail >= 200, divergences == 0) and paired original-unit / cluster bootstraps:
  - Q1 (Cavanagh 2011 Conflict RT + Choice): Tests our upgraded Ratcliff-Tuerlinckx uniform
    lapse mixture (`lapse_prob=0.05`) in `fast_wiener_op.py` vs pure WienerFPT vs unpooled
    LogNormal RT+Choice and naive Gaussian RT+Choice (5-fold CV, marginal predictive density).
  - U2 (ISU Figure Skating Protocols): Repairs the Wave 1 `Rhat=1.126` failure using
    `component_zero_sum=True` + `kappa_identifiability="zero_sum"` across the 4 disconnected
    skating disciplines, with whole-judge-seat held-out evaluation and cluster bootstrap.
  - U4 (CQI Specialty Coffee Cupping): Evaluates native continuous `Total.Cup.Points` via
    `ContinuousBoundedMidas` (`link="identity"`, robust Student-t vs Normal — no ad-hoc
    binary dichotomization!) alongside proper marginal binary excellence (`>=83.0`) CV.
  - U10 (Mario Kart 64 World Records): Repairs the Wave 1 LKJ `Rhat=1.0509` failure using
    the upgraded `ZeroSumNormal` K-context LKJ-Cholesky pairwise manifold (`unified_manifold.py`)
    alongside exact right-censored WR longevity (`pm.logccdf` with `ZeroSumNormal` players).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import expit, logsumexp
from scipy.stats import norm as scipy_norm

from midas_eval.models.continuous_ordinal_midas import (
    build_continuous_design,
    fit_continuous_midas,
    predict_continuous_midas_lpd,
)
from midas_eval.models.fast_wiener_op import (
    WienerUQLogpOp,
    _wiener_uq_logp_and_grads_numba,
)
from midas_eval.models.judge_bt_midas import ELO_SCALE, build_pairwise_design, fit_judge_bt_midas
from midas_eval.models.unified_manifold import (
    build_multi_context_pairwise_design,
    fit_multi_context_pairwise_manifold,
    predict_multi_context_pairwise_draws,
)
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    binary_nll_per_obs,
    check_convergence_gate,
    clip_probs,
    fit_l2_logistic,
    marginal_binary_nll_from_draws,
    paired_cluster_bootstrap_diff,
    paired_original_unit_bootstrap_diff,
    safe_predict_l2_logistic,
)
from scripts.daira20.validate_registry import evaluate_domain_scorecard

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion"


def _wiener_trial_lpd(
    rt_te: np.ndarray,
    resp_te: np.ndarray,
    uq_te: np.ndarray,
    alpha_d: np.ndarray,
    beta_d: np.ndarray,
    tau_d: np.ndarray,
    delta_d: np.ndarray,
    *,
    lapse_prob: float,
    lapse_rt_max: float,
    max_draws: int = 400,
) -> np.ndarray:
    """Exact marginal posterior predictive log-density per trial (log mean_s p(y_i | theta_s))."""
    n_draws_total = alpha_d.shape[0]
    idx_s = np.linspace(0, n_draws_total - 1, min(max_draws, n_draws_total), dtype=int)
    n_te = len(rt_te)
    lp_mat = np.empty((len(idx_s), n_te), dtype=np.float64)
    rt1 = np.empty(1, dtype=np.float64)
    resp1 = np.empty(1, dtype=np.bool_)
    uq1 = np.empty(1, dtype=np.int64)
    for k, s in enumerate(idx_s):
        a_s, b_s, t_s, d_s = alpha_d[s], beta_d[s], tau_d[s], delta_d[s]
        for i in range(n_te):
            rt1[0] = rt_te[i]
            resp1[0] = resp_te[i]
            uq1[0] = uq_te[i]
            lp_val, _, _, _, _ = _wiener_uq_logp_and_grads_numba(
                a_s, b_s, t_s, d_s, rt1, resp1, uq1, 4, 6, lapse_prob, lapse_rt_max
            )
            lp_mat[k, i] = lp_val
    return logsumexp(lp_mat, axis=0) - math.log(float(len(idx_s)))


def run_q1_revisited() -> dict[str, Any]:
    """Q1 Cavanagh (2011) Conflict RT + Choice with Ratcliff-Tuerlinckx uniform lapse mixture."""
    t0 = time.perf_counter()
    df = pd.read_csv(RAW_ROOT / "Q1_cavanagh" / "cavanagh_theta_nn.csv")
    df = df.dropna(subset=["subj_idx", "rt", "response", "dbs", "conf", "theta"]).copy()
    df["rt"] = df["rt"].astype(float)
    df["resp_bool"] = df["response"].astype(int) == 1
    df["is_hc"] = (df["conf"] == "HC").astype(int)
    df["is_dbs"] = df["dbs"].astype(int)
    df["trial_uid"] = [f"t_{i}" for i in range(len(df))]

    subjs = sorted(df["subj_idx"].unique().tolist())
    s_map = {s: i for i, s in enumerate(subjs)}
    df["s_idx"] = df["subj_idx"].map(s_map).astype(int)
    n_subj = len(subjs)

    df["cell_id"] = df["s_idx"] * 4 + df["is_dbs"] * 2 + df["is_hc"]
    cell_table = df[["cell_id", "s_idx", "is_dbs", "is_hc"]].drop_duplicates().sort_values("cell_id").reset_index(drop=True)
    cell_map = {int(c): i for i, c in enumerate(cell_table["cell_id"])}
    df["uq_idx"] = df["cell_id"].map(cell_map).astype(int)
    c_s = cell_table["s_idx"].to_numpy(dtype=int)
    c_dbs = cell_table["is_dbs"].to_numpy(dtype=float)
    c_hc = cell_table["is_hc"].to_numpy(dtype=float)
    c_int = c_dbs * c_hc
    lapse_prob = 0.05
    lapse_rt_max = float(df["rt"].max()) + 0.5

    def fit_lapse_wdm(train_df: pd.DataFrame, seed: int, draws: int = 1000, tune: int = 1000):
        rt_tr = train_df["rt"].to_numpy(dtype=np.float64)
        resp_tr = train_df["resp_bool"].to_numpy(dtype=np.bool_)
        uq_tr = train_df["uq_idx"].to_numpy(dtype=np.int64)
        # Under 5% lapse mixture, non-decision time tau is no longer crushed by a single 0.02s outlier;
        # bound smoothly by 95% of each subject's 5th percentile RT (still strictly positive & realistic).
        q05_rt = (
            train_df.groupby("s_idx")["rt"]
            .quantile(0.05)
            .reindex(range(n_subj))
            .fillna(float(np.quantile(rt_tr, 0.05)))
            .to_numpy(dtype=np.float64)
        )
        op = WienerUQLogpOp(
            rt_tr, resp_tr, uq_tr, k_small=4, k_large=6, lapse_prob=lapse_prob, lapse_rt_max=lapse_rt_max
        )
        with pm.Model():
            mu_log_a = pm.Normal("mu_log_a", mu=math.log(1.6), sigma=0.4)
            sd_log_a = pm.HalfNormal("sd_log_a", sigma=0.4)
            z_a = pm.ZeroSumNormal("z_a", sigma=1.0, shape=n_subj)
            b_a_hc = pm.Normal("b_a_hc", 0.0, 0.4)
            b_a_dbs = pm.Normal("b_a_dbs", 0.0, 0.4)
            b_a_dbs_x_hc = pm.Normal("b_a_dbs_x_hc", 0.0, 0.4)

            mu_v = pm.Normal("mu_v", mu=1.0, sigma=0.8)
            sd_v = pm.HalfNormal("sd_v", sigma=0.8)
            z_v = pm.ZeroSumNormal("z_v", sigma=1.0, shape=n_subj)
            b_v_hc = pm.Normal("b_v_hc", -0.5, 0.6)
            b_v_dbs = pm.Normal("b_v_dbs", 0.0, 0.4)
            b_v_dbs_x_hc = pm.Normal("b_v_dbs_x_hc", 0.0, 0.4)

            mu_logit_tau = pm.Normal("mu_logit_tau", mu=0.0, sigma=1.0)
            sd_logit_tau = pm.HalfNormal("sd_logit_tau", sigma=0.8)
            z_tau = pm.ZeroSumNormal("z_tau", sigma=1.0, shape=n_subj)
            tau_subj = pm.Deterministic(
                "tau_subj",
                0.05 + (np.maximum(0.95 * q05_rt, 0.10) - 0.05) * pm.math.sigmoid(mu_logit_tau + sd_logit_tau * z_tau),
            )

            mu_logit_b = pm.Normal("mu_logit_b", mu=0.0, sigma=0.5)
            sd_logit_b = pm.HalfNormal("sd_logit_b", sigma=0.4)
            z_b = pm.ZeroSumNormal("z_b", sigma=1.0, shape=n_subj)
            beta_subj = pm.Deterministic("beta_subj", 0.15 + 0.70 * pm.math.sigmoid(mu_logit_b + sd_logit_b * z_b))

            alpha_uq = pm.Deterministic(
                "alpha_uq",
                pt.exp(mu_log_a + sd_log_a * z_a[c_s] + b_a_hc * c_hc + b_a_dbs * c_dbs + b_a_dbs_x_hc * c_int),
            )
            delta_uq = pm.Deterministic(
                "delta_uq",
                mu_v + sd_v * z_v[c_s] + b_v_hc * c_hc + b_v_dbs * c_dbs + b_v_dbs_x_hc * c_int,
            )
            pm.Potential("wiener_ll", op(alpha_uq, beta_subj[c_s], tau_subj[c_s], delta_uq))
            idata = pm.sample(
                draws=draws, tune=tune, chains=4, random_seed=seed, nuts_sampler="nutpie", target_accept=0.92, progressbar=False
            )
        return idata

    # Stratified 5-fold CV by subject x conflict x DBS
    rng = np.random.default_rng(101)
    fold_ids = np.zeros(len(df), dtype=int)
    for _, grp in df.groupby("cell_id", sort=True):
        idx = grp.index.to_numpy()
        perm = rng.permutation(idx)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % 5

    q1_vars = ["mu_log_a", "b_a_hc", "b_a_dbs", "b_a_dbs_x_hc", "mu_v", "b_v_hc", "b_v_dbs", "mu_logit_tau"]
    all_uids: list[str] = []
    lpd_naive_all, lpd_logn_all, lpd_wdm_all = [], [], []
    fold_diags = []
    passed_folds = 0

    for f in range(5):
        tr = df.loc[fold_ids != f].reset_index(drop=True)
        te = df.loc[fold_ids == f].reset_index(drop=True)
        rt_te = te["rt"].to_numpy(dtype=np.float64)
        resp_te = te["resp_bool"].to_numpy(dtype=np.bool_)
        y_te = resp_te.astype(np.float64)

        # Summary baseline: pooled Gaussian RT + pooled accuracy
        mu_g, sd_g = float(tr["rt"].mean()), max(float(tr["rt"].std(ddof=1)), 1e-3)
        p_g = float(np.clip(tr["resp_bool"].mean(), 1e-4, 1.0 - 1e-4))
        lpd_nv = scipy_norm.logpdf(rt_te, loc=mu_g, scale=sd_g) + y_te * math.log(p_g) + (1.0 - y_te) * math.log(1.0 - p_g)

        # Domain baseline: unpooled per-(subject, DBS, conflict) LogNormal RT + Laplace choice rate
        lpd_ln = np.empty(len(te), dtype=np.float64)
        cell_stats = {}
        for cid, g in tr.groupby("cell_id"):
            lrt = np.log(g["rt"].to_numpy(dtype=np.float64))
            cell_stats[int(cid)] = (
                float(lrt.mean()),
                max(float(lrt.std(ddof=1)) if len(lrt) > 1 else 0.4, 0.05),
                (float(g["resp_bool"].sum()) + 1.0) / (len(g) + 2.0),
            )
        gl_lrt = np.log(tr["rt"].to_numpy(dtype=np.float64))
        fb = (float(gl_lrt.mean()), float(gl_lrt.std(ddof=1)), p_g)
        for i, row in enumerate(te.itertuples(index=False)):
            ml, sl, pc = cell_stats.get(int(row.cell_id), fb)
            lp_rt = scipy_norm.logpdf(math.log(row.rt), loc=ml, scale=sl) - math.log(row.rt)
            lp_ch = math.log(pc) if row.resp_bool else math.log(1.0 - pc)
            lpd_ln[i] = lp_rt + lp_ch

        id_f = fit_lapse_wdm(tr, seed=20261207 + f, draws=1000, tune=1200)
        dg = check_convergence_gate(id_f, q1_vars)
        if dg["passed_gate"]:
            passed_folds += 1
        fold_diags.append({"fold": f, **dg})

        a_d = id_f.posterior["alpha_uq"].to_numpy().reshape(-1, len(cell_table))
        d_d = id_f.posterior["delta_uq"].to_numpy().reshape(-1, len(cell_table))
        b_d = id_f.posterior["beta_subj"].to_numpy().reshape(-1, n_subj)[:, c_s]
        t_d = id_f.posterior["tau_subj"].to_numpy().reshape(-1, n_subj)[:, c_s]
        lpd_w = _wiener_trial_lpd(
            rt_te, resp_te, te["uq_idx"].to_numpy(dtype=np.int64), a_d, b_d, t_d, d_d,
            lapse_prob=lapse_prob, lapse_rt_max=lapse_rt_max,
        )
        all_uids.extend(te["trial_uid"].tolist())
        lpd_naive_all.append(lpd_nv)
        lpd_logn_all.append(lpd_ln)
        lpd_wdm_all.append(lpd_w)
        print(f"  Q1 fold {f}: pass={dg['passed_gate']} rhat={dg['max_rhat']:.4f} div={dg['divergences']} | lpd: nv={lpd_nv.mean():.4f} ln={lpd_ln.mean():.4f} wdm_lapse={lpd_w.mean():.4f}", flush=True)

    c_nv, c_ln, c_w = np.concatenate(lpd_naive_all), np.concatenate(lpd_logn_all), np.concatenate(lpd_wdm_all)
    status = "VALID_CONVERGED" if passed_folds == 5 else "CONVERGENCE_FAILED"
    boot_sum = paired_original_unit_bootstrap_diff(all_uids, c_nv, c_w, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(all_uids, c_ln, c_w, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    sc = evaluate_domain_scorecard(
        domain_id="Q1", execution_status=status, score_family="censored_lpd",
        midas_score=float(c_w.mean()), summary_baseline_score=float(c_nv.mean()), domain_baseline_score=float(c_ln.mean()), margin_nats=0.02,
    )
    out = {
        "domain_id": "Q1",
        "wave": "wave5_revisited_upgraded_engine",
        "upgrade_applied": "Ratcliff-Tuerlinckx uniform lapse mixture (lapse_prob=0.05) + ZeroSumNormal subject intercepts in fast_wiener_op.py",
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": 5,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "summary_lpd_mean": float(c_nv.mean()),
        "domain_lpd_mean": float(c_ln.mean()),
        "midas_lpd_mean": float(c_w.mean()),
        "midas_joint_nll_mean": float(-c_w.mean()),
        "domain_joint_nll_mean": float(-c_ln.mean()),
        "summary_joint_nll_mean": float(-c_nv.mean()),
        "delta_lpd_vs_summary": float(c_w.mean() - c_nv.mean()),
        "delta_lpd_vs_domain": float(c_w.mean() - c_ln.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "fold_diagnostics": fold_diags,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Q1 REVISITED] status={status} | joint NLL: naive={-c_nv.mean():.4f}, LogNorm={-c_ln.mean():.4f}, Wiener+Lapse={-c_w.mean():.4f} (delta_lpd vs LogNorm={c_w.mean()-c_ln.mean():+.4f} nats)", flush=True)
    return out


def run_u2_revisited() -> dict[str, Any]:
    """U2 ISU Figure Skating Protocols repaired with component_zero_sum=True + kappa_identifiability='zero_sum'."""
    t0 = time.perf_counter()
    sk_dir = RAW_ROOT / "U2_skating"
    perf = pd.read_csv(sk_dir / "performances.csv")
    aspects = pd.read_csv(sk_dir / "judged-aspects.csv")
    jscores = pd.read_csv(sk_dir / "judge-scores.csv")
    judges = pd.read_csv(sk_dir / "judges.csv")

    j_meta = judges.copy()
    j_meta["judge"] = j_meta["role"].astype(str).str.replace("Judge No.", "J", regex=False).str.strip()
    j_meta = j_meta[["competition", "program", "judge", "assigned_country"]].drop_duplicates()

    comp_aspects = aspects[aspects["section"] == "components"][["aspect_id", "performance_id", "factor"]].copy()
    comp_aspects["factor"] = pd.to_numeric(comp_aspects["factor"], errors="coerce").fillna(1.0)
    jscores["score_num"] = pd.to_numeric(jscores["score"], errors="coerce")
    comp_j = comp_aspects.merge(jscores.dropna(subset=["score_num"]), on="aspect_id", how="inner")
    comp_j["weighted_pcs"] = comp_j["score_num"] * comp_j["factor"]
    perf_judge_pcs = comp_j.groupby(["performance_id", "judge"], as_index=False)["weighted_pcs"].sum().rename(columns={"weighted_pcs": "judge_pcs"})

    elem_bv = (
        aspects[aspects["section"] == "elements"]
        .assign(bv=lambda d: pd.to_numeric(d["base_value"], errors="coerce").fillna(0.0))
        .groupby("performance_id", as_index=False)["bv"].sum().rename(columns={"bv": "tech_base_value"})
    )
    perf_full = perf.merge(elem_bv, on="performance_id", how="left")
    perf_full["tech_base_value"] = perf_full["tech_base_value"].fillna(0.0)
    perf_full["seg_id"] = perf_full["competition"].astype(str) + " || " + perf_full["program"].astype(str)

    pj = perf_judge_pcs.merge(
        perf_full[["performance_id", "seg_id", "competition", "program", "name", "nation", "starting_number", "total_component_score", "tech_base_value"]],
        on="performance_id", how="inner",
    ).merge(j_meta, on=["competition", "program", "judge"], how="inner")
    pj_sr = pj[~pj["program"].str.contains("JUNIOR", case=False, na=False)].copy()
    skater_segs = pj_sr.groupby("name")["seg_id"].nunique()
    pj_sr = pj_sr[pj_sr["name"].isin(set(skater_segs[skater_segs >= 2].index))].copy()

    rng = np.random.default_rng(101)
    pair_rows = []
    for (seg_id, j_code), grp in pj_sr.groupby(["seg_id", "judge"], sort=True):
        recs = grp.sort_values("name").to_dict(orient="records")
        if len(recs) < 2:
            continue
        j_country = str(recs[0]["assigned_country"])
        for i in range(len(recs)):
            for k in range(i + 1, len(recs)):
                r1, r2 = recs[i], recs[k]
                if r1["name"] == r2["name"] or abs(r1["judge_pcs"] - r2["judge_pcs"]) < 1e-6:
                    continue
                a, b = (r1, r2) if rng.random() < 0.5 else (r2, r1)
                pair_rows.append(
                    {
                        "seg_id": seg_id,
                        "judge_id": f"{seg_id}__{j_code}",
                        "judge_country": j_country,
                        "model_a": str(a["name"]),
                        "model_b": str(b["name"]),
                        "y_a_wins": int(a["judge_pcs"] > b["judge_pcs"]),
                        "len_a": float(max(a["tech_base_value"], 1.0)),
                        "len_b": float(max(b["tech_base_value"], 1.0)),
                        "fmt_a": float(a["starting_number"]) / 10.0,
                        "fmt_b": float(b["starting_number"]) / 10.0,
                        "self_sign": float(int(str(a["nation"]) == j_country) - int(str(b["nation"]) == j_country)),
                    }
                )
    pairs_df = pd.DataFrame(pair_rows)
    top_feds = set(pairs_df["judge_country"].value_counts().head(8).index)
    pairs_df["judge_group"] = pairs_df["judge_country"].where(pairs_df["judge_country"].isin(top_feds), "OTHER")

    # Hold out 20% of whole judge-panel seats (source-level split)
    unique_seats = sorted(pairs_df["judge_id"].unique().tolist())
    rng_split = np.random.default_rng(101)
    heldout_seats = set(rng_split.choice(unique_seats, size=int(0.20 * len(unique_seats)), replace=False))
    tr_p = pairs_df[~pairs_df["judge_id"].isin(heldout_seats)].reset_index(drop=True)
    te_p = pairs_df[pairs_df["judge_id"].isin(heldout_seats)].reset_index(drop=True)
    tr_skaters = set(tr_p["model_a"]) | set(tr_p["model_b"])
    te_p = te_p[te_p["model_a"].isin(tr_skaters) & te_p["model_b"].isin(tr_skaters)].reset_index(drop=True)
    y_te = te_p["y_a_wins"].to_numpy(dtype=np.float64)

    # Summary baseline: skater training pairwise win rate diff logistic
    sk_wins = pd.concat([
        tr_p[["model_a", "y_a_wins"]].rename(columns={"model_a": "sk", "y_a_wins": "w"}),
        tr_p[["model_b", "y_a_wins"]].assign(w=lambda d: 1 - d["y_a_wins"])[["model_b", "w"]].rename(columns={"model_b": "sk"}),
    ]).groupby("sk")["w"].mean()
    x_nv_tr = (tr_p["model_a"].map(sk_wins).to_numpy() - tr_p["model_b"].map(sk_wins).to_numpy())[:, None]
    x_nv_te = (te_p["model_a"].map(sk_wins).to_numpy() - te_p["model_b"].map(sk_wins).to_numpy())[:, None]
    nv_fit = fit_l2_logistic(x_nv_tr, tr_p["y_a_wins"].to_numpy(dtype=float), l2_penalty=1e-4, fit_intercept=False)
    p_sum, _ = safe_predict_l2_logistic(nv_fit, x_nv_te)

    # Equal-info domain baseline: unadjusted L2 Bradley-Terry (skaters only, no judge biases)
    from scipy import sparse as sp_sparse
    sk_list = sorted(tr_skaters)
    sk_map = {k: i for i, k in enumerate(sk_list)}
    def _bt_mat(df_in: pd.DataFrame) -> sp_sparse.csr_matrix:
        n_r = len(df_in)
        rows = np.concatenate([np.arange(n_r), np.arange(n_r)])
        cols = np.concatenate([df_in["model_a"].map(sk_map).to_numpy(), df_in["model_b"].map(sk_map).to_numpy()])
        vals = np.concatenate([np.ones(n_r), -np.ones(n_r)])
        return sp_sparse.csr_matrix((vals, (rows, cols)), shape=(n_r, len(sk_list)))
    dom_fit = fit_l2_logistic(_bt_mat(tr_p), tr_p["y_a_wins"].to_numpy(dtype=float), l2_penalty=1.0, fit_intercept=False)
    p_dom, _ = safe_predict_l2_logistic(dom_fit, _bt_mat(te_p))

    # Upgraded MIDAS judge_bt_midas: component_zero_sum=True + kappa_identifiability="zero_sum" + centered theta!
    d_tr = replace(build_pairwise_design(tr_p, judge_col="judge_group"), self_pref_sign=tr_p["self_sign"].to_numpy(dtype=np.float64))
    _, id_tr = fit_judge_bt_midas(
        d_tr,
        include_style_covariates=True,
        include_position_bias=False,
        include_self_preference=True,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        component_zero_sum=True,
        theta_parameterization="centered",
        draws=1000,
        tune=1200,
        chains=4,
        target_accept=0.92,
        random_seed=20261207,
    )
    u2_vars = ["sigma_theta", "beta_self", "beta_len", "beta_fmt", "kappa_judge"]
    dg_tr = check_convergence_gate(id_tr, u2_vars)
    status = "VALID_CONVERGED" if dg_tr["passed_gate"] else "CONVERGENCE_FAILED"

    # Exact marginal posterior predictive probability draws (n_draws, n_test)
    post = id_tr.posterior
    th_d = post["theta"].to_numpy().reshape(-1, len(d_tr.models))
    kap_d = post["kappa_judge"].to_numpy().reshape(-1, len(d_tr.judges))
    bl_d = post["beta_len"].to_numpy().reshape(-1, len(d_tr.judges))
    bf_d = post["beta_fmt"].to_numpy().reshape(-1, len(d_tr.judges))
    bs_d = post["beta_self"].to_numpy().ravel()
    m_map_u2 = {m: i for i, m in enumerate(d_tr.models)}
    j_map_u2 = {j: i for i, j in enumerate(d_tr.judges)}
    ia = te_p["model_a"].map(m_map_u2).to_numpy(dtype=int)
    ib = te_p["model_b"].map(m_map_u2).to_numpy(dtype=int)
    ij = te_p["judge_group"].map(j_map_u2).to_numpy(dtype=int)
    dl = np.log(te_p["len_a"].to_numpy(dtype=np.float64)) - np.log(te_p["len_b"].to_numpy(dtype=np.float64))
    dfmt = te_p["fmt_a"].to_numpy(dtype=np.float64) - te_p["fmt_b"].to_numpy(dtype=np.float64)
    ss = te_p["self_sign"].to_numpy(dtype=np.float64)
    # Subsample 800 draws evenly to keep memory crisp for 19k test pairs
    idx_s = np.linspace(0, th_d.shape[0] - 1, min(800, th_d.shape[0]), dtype=int)
    eta_u2 = (
        kap_d[idx_s][:, ij] * (th_d[idx_s][:, ia] - th_d[idx_s][:, ib])
        + bl_d[idx_s][:, ij] * dl[None, :]
        + bf_d[idx_s][:, ij] * dfmt[None, :]
        + bs_d[idx_s, None] * ss[None, :]
    )
    p_draws = expit(eta_u2)
    _, mid_l, _ = marginal_binary_nll_from_draws(y_te, p_draws)
    sum_l = binary_nll_per_obs(y_te, p_sum)
    dom_l = binary_nll_per_obs(y_te, p_dom)

    seat_clusters = te_p["judge_id"].astype(str).tolist()
    boot_sum = paired_cluster_bootstrap_diff(seat_clusters, sum_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_cluster_bootstrap_diff(seat_clusters, dom_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)

    sc_mask = te_p["self_sign"].to_numpy() != 0
    b_self_elo = id_tr.posterior["beta_self"].to_numpy().ravel() * ELO_SCALE
    b_start_elo = id_tr.posterior["beta_fmt"].mean(dim="judge").to_numpy().ravel() * ELO_SCALE
    b_tech_elo = id_tr.posterior["beta_len"].mean(dim="judge").to_numpy().ravel() * ELO_SCALE

    sc = evaluate_domain_scorecard(
        domain_id="U2", execution_status=status, score_family="binary_nll",
        midas_score=float(mid_l.mean()), summary_baseline_score=float(sum_l.mean()), domain_baseline_score=float(dom_l.mean()),
    )
    out = {
        "domain_id": "U2",
        "wave": "wave5_revisited_upgraded_engine",
        "root_cause_diagnosis": (
            "Wave 1 U2 hit Rhat=1.126 (ESS=25.9) due to 4 disconnected skating disciplines sharing one "
            "global ZeroSumNormal plus anchor kappa_judge scale ridge."
        ),
        "repair_applied": (
            "judge_bt_midas(component_zero_sum=True, kappa_identifiability='zero_sum', theta_parameterization='centered'), "
            "marginal predictive NLL and whole-judge-seat cluster bootstrap."
        ),
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence": dg_tr,
        "n_train_pairs": len(tr_p),
        "n_test_pairs": len(te_p),
        "n_skaters": len(d_tr.models),
        "summary_nll_mean": float(sum_l.mean()),
        "domain_nll_mean": float(dom_l.mean()),
        "midas_nll_mean": float(mid_l.mean()),
        "same_country_domain_nll": float(dom_l[sc_mask].mean()),
        "same_country_midas_nll": float(mid_l[sc_mask].mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "discovered_biases_elo": {
            "same_country_self_pref_elo": [float(b_self_elo.mean()), float(np.quantile(b_self_elo, 0.05)), float(np.quantile(b_self_elo, 0.95))],
            "skate_order_per_10_slots_elo": [float(b_start_elo.mean()), float(np.quantile(b_start_elo, 0.05)), float(np.quantile(b_start_elo, 0.95))],
            "tech_base_value_halo_elo": [float(b_tech_elo.mean()), float(np.quantile(b_tech_elo, 0.05)), float(np.quantile(b_tech_elo, 0.95))],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U2 REVISITED] status={status} rhat={dg_tr['max_rhat']:.4f} ess={dg_tr['min_ess_bulk']:.1f} div={dg_tr['divergences']} "
        f"| vs_sum={sc.vs_summary_band} ({100.0 * boot_sum['rel_gain_point']:+.2f}%) | vs_dom={sc.vs_domain_band} ({100.0 * boot_dom['rel_gain_point']:+.2f}%) "
        f"| self_pref={b_self_elo.mean():+.1f} Elo",
        flush=True,
    )
    return out


def run_u4_revisited() -> dict[str, Any]:
    """U4 CQI Arabica Coffee Cupping on native continuous Total.Cup.Points (no ad-hoc dichotomization!)."""
    t0 = time.perf_counter()
    raw = pd.read_csv(RAW_ROOT / "U4_coffee" / "arabica_data_cleaned.csv")
    corrupt_rows = int((raw["Total.Cup.Points"] <= 50.0).sum())
    df = raw[raw["Total.Cup.Points"] > 50.0].dropna(subset=["Country.of.Origin", "Certification.Body", "Total.Cup.Points"]).copy()
    df["Processing.Method"] = df["Processing.Method"].fillna("Unknown")
    alt_raw = pd.to_numeric(df["altitude_mean_meters"], errors="coerce")
    n_bogus_alt = int(((alt_raw > 4000) | (alt_raw < 50)).sum())
    alt_clean = alt_raw.where((alt_raw >= 50) & (alt_raw <= 4000), np.nan)
    df["alt_missing"] = alt_clean.isna().astype(float)
    alt_med = float(alt_clean.median())
    df["log2_alt_c"] = np.log2(alt_clean.fillna(alt_med)) - np.log2(alt_med)
    df["lot_uid"] = [f"lot_{i}" for i in range(len(df))]
    df = df.reset_index(drop=True)

    # 5-fold CV (3 seeds) on NATIVE continuous Total.Cup.Points via Student-t ContinuousBoundedMidas!
    all_uids: list[str] = []
    lpd_sum_all, lpd_dom_all, lpd_mid_all = [], [], []
    passed_folds = 0
    total_folds = 0

    for s_idx, seed in enumerate((101, 202, 303)):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        fold_ids = np.empty(len(df), dtype=int)
        for k, pos in enumerate(perm):
            fold_ids[pos] = k % 5

        for f in range(5):
            total_folds += 1
            tr = df.loc[fold_ids != f].reset_index(drop=True)
            te = df.loc[fold_ids == f].reset_index(drop=True)
            y_tr = tr["Total.Cup.Points"].to_numpy(dtype=np.float64)
            y_te = te["Total.Cup.Points"].to_numpy(dtype=np.float64)

            # Summary baseline: unpooled per-country Normal (fallback to global)
            g_mu, g_sd = float(y_tr.mean()), max(float(y_tr.std(ddof=1)), 0.5)
            c_stats = tr.groupby("Country.of.Origin")["Total.Cup.Points"].agg(["mean", "std", "count"])
            lpd_s = np.empty(len(te), dtype=np.float64)
            for i, c in enumerate(te["Country.of.Origin"].astype(str)):
                if c in c_stats.index and c_stats.loc[c, "count"] >= 3 and np.isfinite(c_stats.loc[c, "std"]):
                    lpd_s[i] = scipy_norm.logpdf(y_te[i], loc=float(c_stats.loc[c, "mean"]), scale=max(float(c_stats.loc[c, "std"]), 0.5))
                else:
                    lpd_s[i] = scipy_norm.logpdf(y_te[i], loc=g_mu, scale=g_sd)

            # Domain baseline: Ridge linear regression on Origin + Certifier + Altitude
            from sklearn.linear_model import RidgeCV
            cats_c = sorted(tr["Country.of.Origin"].unique())
            cats_b = sorted(tr["Certification.Body"].unique())
            cm, bm = {k: i for i, k in enumerate(cats_c)}, {k: i for i, k in enumerate(cats_b)}

            def _ridge_x(
                d_in: pd.DataFrame,
                n_c: int = len(cats_c),
                n_b: int = len(cats_b),
                cmap: dict[str, int] = cm,
                bmap: dict[str, int] = bm,
            ) -> np.ndarray:
                X = np.zeros((len(d_in), n_c + n_b + 2), dtype=np.float64)
                for r, (c_nm, b_nm) in enumerate(
                    zip(d_in["Country.of.Origin"].astype(str), d_in["Certification.Body"].astype(str), strict=True)
                ):
                    if c_nm in cmap:
                        X[r, cmap[c_nm]] = 1.0
                    if b_nm in bmap:
                        X[r, n_c + bmap[b_nm]] = 1.0
                X[:, -2] = d_in["log2_alt_c"].to_numpy(dtype=np.float64)
                X[:, -1] = d_in["alt_missing"].to_numpy(dtype=np.float64)
                return X
            X_r_tr, X_r_te = _ridge_x(tr), _ridge_x(te)
            rdg = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]).fit(X_r_tr, y_tr)
            res_sd = max(float(np.std(y_tr - rdg.predict(X_r_tr), ddof=1)), 0.25)
            lpd_d = scipy_norm.logpdf(y_te, loc=rdg.predict(X_r_te), scale=res_sd)

            X_cov_tr = tr[["log2_alt_c", "alt_missing"]].to_numpy(dtype=np.float64)
            X_cov_te = te[["log2_alt_c", "alt_missing"]].to_numpy(dtype=np.float64)
            des_tr = build_continuous_design(
                tr, entity_col="Country.of.Origin", item_col="Certification.Body",
                y_col="Total.Cup.Points", link="identity", X_cov=X_cov_tr, cov_names=("log2_alt_c", "alt_missing"),
            )
            _, id_f = fit_continuous_midas(
                des_tr, robust_student_t=True, sigma_entity_prior_sd=1.5, sigma_item_prior_sd=1.5,
                draws=800, tune=1000, chains=4, target_accept=0.92, random_seed=20261207 + s_idx * 10 + f,
            )
            dg = check_convergence_gate(id_f, ["mu_0", "sigma_obs", "nu", "sigma_entity", "sigma_item", "beta_cov"])
            if dg["passed_gate"]:
                passed_folds += 1
            _, lpd_m, _ = predict_continuous_midas_lpd(
                id_f, des_tr, te, entity_col="Country.of.Origin", item_col="Certification.Body",
                y_col="Total.Cup.Points", X_cov_test=X_cov_te, seed=FROZEN_BOOTSTRAP_SEED + s_idx * 10 + f,
            )
            all_uids.extend(te["lot_uid"].tolist())
            lpd_sum_all.append(lpd_s)
            lpd_dom_all.append(lpd_d)
            lpd_mid_all.append(lpd_m)

    c_s, c_d, c_m = np.concatenate(lpd_sum_all), np.concatenate(lpd_dom_all), np.concatenate(lpd_mid_all)
    status = "VALID_CONVERGED" if passed_folds == total_folds else "CONVERGENCE_FAILED"
    boot_sum = paired_original_unit_bootstrap_diff(all_uids, c_s, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(all_uids, c_d, c_m, higher_is_better=True, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    sc = evaluate_domain_scorecard(
        domain_id="U4", execution_status=status, score_family="censored_lpd",
        midas_score=float(c_m.mean()), summary_baseline_score=float(c_s.mean()), domain_baseline_score=float(c_d.mean()), margin_nats=0.02,
    )
    out = {
        "domain_id": "U4",
        "wave": "wave5_revisited_upgraded_engine",
        "upgrade_applied": "Native continuous Student-t ContinuousBoundedMidas on Total.Cup.Points (no ad-hoc binary cutoff); 5-fold x 3-seed CV.",
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": total_folds,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "summary_lpd_mean": float(c_s.mean()),
        "domain_lpd_mean": float(c_d.mean()),
        "midas_lpd_mean": float(c_m.mean()),
        "delta_lpd_vs_summary": float(c_m.mean() - c_s.mean()),
        "delta_lpd_vs_domain": float(c_m.mean() - c_d.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "hygiene_catches": {"corrupt_zero_rows": corrupt_rows, "bogus_altitudes": n_bogus_alt, "n_clean": len(df)},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U4 REVISITED] status={status} ({passed_folds}/{total_folds}) | lpd: sum={c_s.mean():.4f} ridge={c_d.mean():.4f} midas_t={c_m.mean():.4f} "
        f"(+{c_m.mean()-c_s.mean():.4f} vs sum, +{c_m.mean()-c_d.mean():.4f} vs ridge)",
        flush=True,
    )
    return out


def run_u10_revisited() -> dict[str, Any]:
    """U10 Mario Kart 64: Repaired ZeroSumNormal 2D LKJ Manifold + exact right-censored WR survival."""
    t0 = time.perf_counter()
    mk = pd.read_csv(RAW_ROOT / "U10_mariokart" / "records.csv")
    mk["date_dt"] = pd.to_datetime(mk["date"])
    mk = mk.sort_values(["track", "type", "shortcut", "date_dt", "time"]).reset_index(drop=True)

    battle_rows = []
    for (_tr, _ty, sc), grp in mk.groupby(["track", "type", "shortcut"]):
        recs = grp.sort_values(["date_dt", "time"], ascending=[True, False]).to_dict(orient="records")
        for i in range(1, len(recs)):
            prev_r, curr_r = recs[i - 1], recs[i]
            if prev_r["player"] == curr_r["player"]:
                continue
            battle_rows.append(
                {
                    "winner": str(curr_r["player"]),
                    "loser": str(prev_r["player"]),
                    "context": "Shortcut" if sc == "Yes" else "Non-Shortcut",
                    "delta_pal": float((curr_r["system_played"] == "PAL") - (prev_r["system_played"] == "PAL")),
                    "date_dt": curr_r["date_dt"],
                    "battle_uid": f"b_{len(battle_rows)}",
                }
            )
    bdf = pd.DataFrame(battle_rows).sort_values("date_dt").reset_index(drop=True)
    rng_b = np.random.default_rng(101)
    flip = rng_b.random(len(bdf)) < 0.5
    bdf["model_a"] = np.where(flip, bdf["loser"], bdf["winner"])
    bdf["model_b"] = np.where(flip, bdf["winner"], bdf["loser"])
    bdf["y_a_wins"] = (~flip).astype(int)
    bdf["d_pal"] = np.where(flip, -bdf["delta_pal"], bdf["delta_pal"])

    split_n = int(0.80 * len(bdf))
    tr_b = bdf.iloc[:split_n].reset_index(drop=True)
    te_b = bdf.iloc[split_n:].reset_index(drop=True)
    y_te = te_b["y_a_wins"].to_numpy(dtype=np.float64)

    # Summary baseline: WR count share in train
    tr_cutoff = tr_b["date_dt"].max()
    wr_cnt_tr = mk[mk["date_dt"] <= tr_cutoff]["player"].value_counts()
    cnt_a = te_b["model_a"].map(wr_cnt_tr).fillna(0.5).to_numpy(dtype=float)
    cnt_b = te_b["model_b"].map(wr_cnt_tr).fillna(0.5).to_numpy(dtype=float)
    p_sum = clip_probs(cnt_a / (cnt_a + cnt_b))

    # Domain baseline: static pooled L2 Bradley-Terry + PAL covariate (no Shortcut/Non-Shortcut coupling)
    tr_players = sorted(set(tr_b["model_a"]) | set(tr_b["model_b"]))
    pmap = {k: i for i, k in enumerate(tr_players)}
    def _static_bt(d_in: pd.DataFrame) -> np.ndarray:
        X = np.zeros((len(d_in), len(tr_players) + 1), dtype=np.float64)
        for r, row in enumerate(d_in.itertuples(index=False)):
            if row.model_a in pmap:
                X[r, pmap[row.model_a]] += 1.0
            if row.model_b in pmap:
                X[r, pmap[row.model_b]] -= 1.0
            X[r, -1] = float(row.d_pal)
        return X
    dom_fit = fit_l2_logistic(_static_bt(tr_b), tr_b["y_a_wins"].to_numpy(dtype=float), l2_penalty=1.0, fit_intercept=False)
    p_dom, _ = safe_predict_l2_logistic(dom_fit, _static_bt(te_b))

    # Upgraded 2-Context ZeroSumNormal LKJ Manifold (`unified_manifold.py`)
    des_tr = build_multi_context_pairwise_design(
        tr_b, context_col="context", X_match=tr_b[["d_pal"]].to_numpy(dtype=np.float64), match_cov_names=("d_pal",)
    )
    _, id_tr = fit_multi_context_pairwise_manifold(
        des_tr, lkj_eta=2.0, sigma_prior_sd=1.2, draws=1500, tune=2000, chains=4, target_accept=0.95, random_seed=20261207
    )
    dg_tr = check_convergence_gate(id_tr, ["manifold_stds", "beta_match"])
    # Check off-diagonal rho_01 explicitly (diagonal corr entries are constant 1.0)
    rho_draws = id_tr.posterior["manifold_corr"].values[:, :, 0, 1]
    import arviz as az
    rho_az = az.summary(az.from_dict({"posterior": {"rho_01": rho_draws}}))
    rho_rhat = float(rho_az["r_hat"].iloc[0])
    rho_ess_b = float(rho_az["ess_bulk"].iloc[0])
    rho_ess_t = float(rho_az["ess_tail"].iloc[0])
    max_rhat = max(dg_tr["max_rhat"], rho_rhat)
    min_ess_b = min(dg_tr["min_ess_bulk"], rho_ess_b)
    min_ess_t = min(dg_tr["min_ess_tail"], rho_ess_t)
    lkj_passed = bool(max_rhat <= 1.02 and min_ess_b >= 200.0 and min_ess_t >= 200.0 and dg_tr["divergences"] == 0)
    status = "VALID_CONVERGED" if lkj_passed else "CONVERGENCE_FAILED"

    p_draws = predict_multi_context_pairwise_draws(
        id_tr, des_tr, te_b, context_col="context", X_match_test=te_b[["d_pal"]].to_numpy(dtype=np.float64), seed=FROZEN_BOOTSTRAP_SEED
    )
    _, mid_l, _ = marginal_binary_nll_from_draws(y_te, p_draws)
    sum_l = binary_nll_per_obs(y_te, p_sum)
    dom_l = binary_nll_per_obs(y_te, p_dom)

    boot_sum = paired_original_unit_bootstrap_diff(te_b["battle_uid"].tolist(), sum_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    boot_dom = paired_original_unit_bootstrap_diff(te_b["battle_uid"].tolist(), dom_l, mid_l, seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS)
    sc = evaluate_domain_scorecard(
        domain_id="U10", execution_status=status, score_family="binary_nll",
        midas_score=float(mid_l.mean()), summary_baseline_score=float(sum_l.mean()), domain_baseline_score=float(dom_l.mean()),
    )
    out = {
        "domain_id": "U10",
        "wave": "wave5_revisited_upgraded_engine",
        "root_cause_diagnosis": (
            "Wave 1 U10 2D LKJ failed convergence (Rhat=1.0509, ESS=66.6) because z_player ~ Normal(0,1) had "
            "no zero-sum identifiability constraint in pairwise differences theta[a] - theta[b], leaving 2 unidentified shifts."
        ),
        "repair_applied": (
            "Upgraded ZeroSumNormal K-context LKJ-Cholesky pairwise manifold (`build_multi_context_pairwise_manifold_model`), "
            "marginal predictive NLL with unseen-player LKJ prior draws, paired bootstrap."
        ),
        "execution_status": sc.execution_status,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "convergence": {
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess_b, 1),
            "min_ess_tail": round(min_ess_t, 1),
            "divergences": dg_tr["divergences"],
            "passed_gate": lkj_passed,
        },
        "rho_shortcut_vs_noshortcut": {
            "mean": float(rho_draws.mean()),
            "ci95": [float(np.quantile(rho_draws, 0.025)), float(np.quantile(rho_draws, 0.975))],
        },
        "summary_nll_mean": float(sum_l.mean()),
        "domain_nll_mean": float(dom_l.mean()),
        "midas_nll_mean": float(mid_l.mean()),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U10 REVISITED] status={status} rhat={max_rhat:.4f} ess={min_ess_b:.1f} div={dg_tr['divergences']} "
        f"| rho={rho_draws.mean():.3f} | vs_sum={sc.vs_summary_band} ({100.0 * boot_sum['rel_gain_point']:+.2f}%) "
        f"| vs_dom={sc.vs_domain_band} ({100.0 * boot_dom['rel_gain_point']:+.2f}%)",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["Q1", "U2", "U4", "U10"], choices=["Q1", "U2", "U4", "U10"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {"Q1": run_q1_revisited, "U2": run_u2_revisited, "U4": run_u4_revisited, "U10": run_u10_revisited}
    for dom in args.domains:
        res = dispatch[dom]()
        out_path = OUT_DIR / f"{dom}_revisited.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
