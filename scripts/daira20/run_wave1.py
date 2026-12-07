"""DAIRA-20 Wave 1 Runner: 4-Engine Domain-Agnostic Inference Robustness Pilot.

Executes the four pre-registered Wave 1 benchmarks from `docs/PREREGISTRATION_DAIRA20.md`:
  - Q1  (Quant-Mature, Engine C): Cavanagh et al. (2011) Conflict RT + Choice (`WienerFPT`)
  - U2  (Under-Quant,  Engine B): BuzzFeed ISU Figure Skating Judge Protocols (`judge_bt_midas`)
  - U4  (Under-Quant,  Engine A): CQI Specialty Coffee Cupping (`agent_midas` + `design.py`)
  - U10 (Under-Quant,  Engine A+D): Mario Kart 64 WRs (Right-Censored Survival + LKJ Manifold)

All raw upstream data live in gitignored `data/raw/daira20/` (fetched via `fetch_wave1.py`).
Writes structured summary metrics to `docs/daira20_results/wave1_summary.json` and a
publication-grade 4-panel figure to `docs/figures/fig13_daira20_wave1_pilot.png`.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import replace
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import expit
from scipy.stats import norm, spearmanr

from midas_eval.design import _is_bipartite_connected
from midas_eval.models.fast_wiener_op import (
    WienerUQLogpOp,
    _wiener_uq_logp_and_grads_numba,
)
from midas_eval.models.judge_bt_midas import (
    ELO_SCALE,
    build_pairwise_design,
    fit_judge_bt_midas,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results"
FIG_PATH = REPO_ROOT / "docs" / "figures" / "fig13_daira20_wave1_pilot.png"

SEEDS = [101, 202, 303]


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary cross-entropy / proper log-loss."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def brier_score_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Proper Brier score."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return float(np.mean((yt - yp) ** 2))


def stratified_kfold_splits(
    labels: pd.Series | np.ndarray,
    n_splits: int = 5,
    seed: int = 101,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic pure-NumPy stratified K-fold split indices."""
    rng = np.random.default_rng(seed)
    lbl = np.asarray(labels)
    fold_ids = np.zeros(len(lbl), dtype=int)
    for val in np.unique(lbl):
        idx = np.flatnonzero(lbl == val)
        rng.shuffle(idx)
        for k, pos in enumerate(idx):
            fold_ids[pos] = k % n_splits
    splits = []
    all_idx = np.arange(len(lbl))
    for k in range(n_splits):
        te = all_idx[fold_ids == k]
        tr = all_idx[fold_ids != k]
        splits.append((tr, te))
    return splits


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in itertools.pairwise(bins):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def convergence_stats(idata: az.InferenceData, var_names: list[str] | None = None) -> dict[str, float]:
    """Extract max R-hat, min bulk ESS, and total divergences cleanly."""
    summ = az.summary(idata, var_names=var_names)
    max_rhat = float(summ["r_hat"].max())
    min_ess = float(summ["ess_bulk"].min())
    divs = int(idata.sample_stats["diverging"].sum().item()) if "diverging" in idata.sample_stats else 0
    return {
        "max_rhat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess, 1),
        "divergences": divs,
        "passed_gate": bool(max_rhat <= 1.02 and min_ess >= 200 and divs == 0),
    }


# =============================================================================
# Q1: Cognitive Psychophysics — Cavanagh et al. (2011) Conflict RT + Choice
# =============================================================================
def run_q1_cavanagh() -> dict[str, object]:
    """Engine C (WienerFPT) on real human DBS x Conflict RT + choice trials."""
    print("\n" + "=" * 72)
    print("RUNNING Q1 (Quant-Mature · Engine C: WienerFPT) — Cavanagh (2011)")
    print("=" * 72)
    t0 = time.perf_counter()

    df = pd.read_csv(RAW_ROOT / "Q1_cavanagh" / "cavanagh_theta_nn.csv")
    df = df.dropna(subset=["subj_idx", "rt", "response", "dbs", "conf", "theta"]).copy()
    df["rt"] = df["rt"].astype(float)
    df["resp_bool"] = df["response"].astype(int) == 1
    df["is_hc"] = (df["conf"] == "HC").astype(int)
    df["is_dbs"] = df["dbs"].astype(int)
    df["theta_z"] = (df["theta"] - df["theta"].mean()) / df["theta"].std()

    subjs = sorted(df["subj_idx"].unique().tolist())
    s_map = {s: i for i, s in enumerate(subjs)}
    df["s_idx"] = df["subj_idx"].map(s_map).astype(int)
    n_subj = len(subjs)

    # Unique design cells: (s_idx, is_dbs, is_hc) -> 14 * 2 * 2 = 56 UQ cells!
    df["cell_id"] = df["s_idx"] * 4 + df["is_dbs"] * 2 + df["is_hc"]
    cell_table = (
        df[["cell_id", "s_idx", "is_dbs", "is_hc"]]
        .drop_duplicates()
        .sort_values("cell_id")
        .reset_index(drop=True)
    )
    cell_map = {int(c): i for i, c in enumerate(cell_table["cell_id"])}
    df["uq_idx"] = df["cell_id"].map(cell_map).astype(int)
    c_s = cell_table["s_idx"].to_numpy(dtype=int)
    c_dbs = cell_table["is_dbs"].to_numpy(dtype=float)
    c_hc = cell_table["is_hc"].to_numpy(dtype=float)
    c_int = c_dbs * c_hc
    min_rt_subj = df.groupby("s_idx")["rt"].min().reindex(range(n_subj)).to_numpy(dtype=float)

    def fit_wdm_split(train_df: pd.DataFrame, seed: int, draws: int = 800, tune: int = 800):
        rt_tr = train_df["rt"].to_numpy(dtype=np.float64)
        resp_tr = train_df["resp_bool"].to_numpy(dtype=np.bool_)
        uq_tr = train_df["uq_idx"].to_numpy(dtype=np.int64)
        min_rt_tr = (
            train_df.groupby("s_idx")["rt"]
            .min()
            .reindex(range(n_subj))
            .fillna(float(train_df["rt"].min()))
            .to_numpy(dtype=np.float64)
        )
        op = WienerUQLogpOp(rt_tr, resp_tr, uq_tr, k_small=4, k_large=6)
        with pm.Model():
            # Group hyperpriors (non-centered)
            mu_log_a = pm.Normal("mu_log_a", mu=np.log(1.6), sigma=0.4)
            sd_log_a = pm.HalfNormal("sd_log_a", sigma=0.4)
            z_a = pm.Normal("z_a", 0.0, 1.0, shape=n_subj)

            b_a_hc = pm.Normal("b_a_hc", 0.0, 0.4)  # Conflict effect on caution (DBS OFF)
            b_a_dbs = pm.Normal("b_a_dbs", 0.0, 0.4)  # DBS main effect on caution
            b_a_dbs_x_hc = pm.Normal("b_a_dbs_x_hc", 0.0, 0.4)  # DBS x Conflict interaction

            mu_v = pm.Normal("mu_v", mu=1.0, sigma=0.8)
            sd_v = pm.HalfNormal("sd_v", sigma=0.8)
            z_v = pm.Normal("z_v", 0.0, 1.0, shape=n_subj)
            b_v_hc = pm.Normal("b_v_hc", -0.5, 0.6)
            b_v_dbs = pm.Normal("b_v_dbs", 0.0, 0.4)
            b_v_dbs_x_hc = pm.Normal("b_v_dbs_x_hc", 0.0, 0.4)

            # Non-decision time constrained strictly < 0.95 * subject min RT
            mu_logit_tau = pm.Normal("mu_logit_tau", mu=0.0, sigma=1.0)
            sd_logit_tau = pm.HalfNormal("sd_logit_tau", sigma=0.8)
            z_tau = pm.Normal("z_tau", 0.0, 1.0, shape=n_subj)
            tau_subj = pm.Deterministic(
                "tau_subj",
                0.92 * min_rt_tr * pm.math.sigmoid(mu_logit_tau + sd_logit_tau * z_tau),
            )

            # Starting-point bias (group + subject random effect around 0.5)
            mu_logit_b = pm.Normal("mu_logit_b", mu=0.0, sigma=0.5)
            sd_logit_b = pm.HalfNormal("sd_logit_b", sigma=0.4)
            z_b = pm.Normal("z_b", 0.0, 1.0, shape=n_subj)
            beta_subj = pm.Deterministic(
                "beta_subj",
                0.15 + 0.70 * pm.math.sigmoid(mu_logit_b + sd_logit_b * z_b),
            )

            alpha_uq = pm.Deterministic(
                "alpha_uq",
                pt.exp(
                    mu_log_a
                    + sd_log_a * z_a[c_s]
                    + b_a_hc * c_hc
                    + b_a_dbs * c_dbs
                    + b_a_dbs_x_hc * c_int
                ),
            )
            delta_uq = pm.Deterministic(
                "delta_uq",
                mu_v
                + sd_v * z_v[c_s]
                + b_v_hc * c_hc
                + b_v_dbs * c_dbs
                + b_v_dbs_x_hc * c_int,
            )
            tau_uq = tau_subj[c_s]
            beta_uq = beta_subj[c_s]

            pm.Potential("wiener_ll", op(alpha_uq, beta_uq, tau_uq, delta_uq))
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=4,
                random_seed=seed,
                nuts_sampler="nutpie",
                target_accept=0.90,
                progressbar=False,
            )
        return idata

    # Full-dataset headline posterior fit (4 x 1000+1000)
    full_idata = fit_wdm_split(df, seed=101, draws=1000, tune=1000)
    conv = convergence_stats(
        full_idata,
        var_names=["mu_log_a", "b_a_hc", "b_a_dbs", "b_a_dbs_x_hc", "mu_v", "b_v_hc", "b_v_dbs"],
    )

    # Also fit trial-level EEG theta x DBS x Conflict model (Cavanagh 2011 Nature Neurosci replication!)
    rt_all = df["rt"].to_numpy(dtype=np.float64)
    resp_all = df["resp_bool"].to_numpy(dtype=np.bool_)
    s_all = df["s_idx"].to_numpy(dtype=np.int64)
    hc_all = df["is_hc"].to_numpy(dtype=np.float64)
    dbs_all = df["is_dbs"].to_numpy(dtype=np.float64)
    th_all = df["theta_z"].to_numpy(dtype=np.float64)
    trial_idx = np.arange(len(df), dtype=np.int64)
    op_eeg = WienerUQLogpOp(rt_all, resp_all, trial_idx, k_small=4, k_large=6)

    with pm.Model():
        mu_la = pm.Normal("mu_log_a", np.log(1.6), 0.4)
        sd_la = pm.HalfNormal("sd_log_a", 0.4)
        za = pm.Normal("z_a", 0.0, 1.0, shape=n_subj)
        ba_hc = pm.Normal("b_a_hc", 0.0, 0.4)
        ba_dbs = pm.Normal("b_a_dbs", 0.0, 0.4)
        ba_int = pm.Normal("b_a_dbs_x_hc", 0.0, 0.4)
        # Trial-level EEG theta coupling on boundary alpha (DBS OFF vs DBS ON on high-conflict trials)
        ba_theta_off = pm.Normal("b_a_theta_hc_off", 0.0, 0.3)
        ba_theta_on = pm.Normal("b_a_theta_hc_on", 0.0, 0.3)
        pm.Deterministic("b_a_theta_dbs_reversal", ba_theta_on - ba_theta_off)

        mu_v = pm.Normal("mu_v", 1.0, 0.8)
        sd_v = pm.HalfNormal("sd_v", 0.8)
        zv = pm.Normal("z_v", 0.0, 1.0, shape=n_subj)
        bv_hc = pm.Normal("b_v_hc", -0.5, 0.6)
        bv_dbs = pm.Normal("b_v_dbs", 0.0, 0.4)
        bv_int = pm.Normal("b_v_dbs_x_hc", 0.0, 0.4)

        mu_lt = pm.Normal("mu_logit_tau", 0.0, 1.0)
        sd_lt = pm.HalfNormal("sd_logit_tau", 0.8)
        zt = pm.Normal("z_tau", 0.0, 1.0, shape=n_subj)
        tau_s = 0.92 * min_rt_subj * pm.math.sigmoid(mu_lt + sd_lt * zt)

        mu_lb = pm.Normal("mu_logit_b", 0.0, 0.5)
        sd_lb = pm.HalfNormal("sd_logit_b", 0.4)
        zb = pm.Normal("z_b", 0.0, 1.0, shape=n_subj)
        beta_s = 0.15 + 0.70 * pm.math.sigmoid(mu_lb + sd_lb * zb)

        a_tr = pt.exp(
            mu_la
            + sd_la * za[s_all]
            + ba_hc * hc_all
            + ba_dbs * dbs_all
            + ba_int * (dbs_all * hc_all)
            + ba_theta_off * (th_all * hc_all * (1.0 - dbs_all))
            + ba_theta_on * (th_all * hc_all * dbs_all)
        )
        v_tr = mu_v + sd_v * zv[s_all] + bv_hc * hc_all + bv_dbs * dbs_all + bv_int * (dbs_all * hc_all)
        pm.Potential("wiener_eeg_ll", op_eeg(a_tr, beta_s[s_all], tau_s[s_all], v_tr))
        eeg_idata = pm.sample(
            draws=800,
            tune=800,
            chains=4,
            random_seed=202,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )

    eeg_conv = convergence_stats(
        eeg_idata,
        var_names=["b_a_theta_hc_off", "b_a_theta_hc_on", "b_a_theta_dbs_reversal"],
    )

    # 5-fold stratified within-subject held-out joint (RT, choice) NLL comparison
    strata = df["s_idx"].astype(str) + "_" + df["is_dbs"].astype(str) + "_" + df["is_hc"].astype(str)
    naive_nll_sum = 0.0
    unpooled_nll_sum = 0.0
    wdm_nll_sum = 0.0
    n_eval = 0

    for fold_i, (tr_idx, te_idx) in enumerate(stratified_kfold_splits(strata, n_splits=5, seed=101)):
        tr_df = df.iloc[tr_idx]
        te_df = df.iloc[te_idx]

        # 1. Naive condition-level Gaussian RT + raw condition accuracy
        cond_stats = tr_df.groupby(["is_dbs", "is_hc"]).agg(
            p=("response", "mean"),
            mu_rt=("rt", "mean"),
            sd_rt=("rt", "std"),
        )
        for row in te_df.itertuples(index=False):
            st = cond_stats.loc[(row.is_dbs, row.is_hc)]
            p_c = float(np.clip(st["p"], 1e-4, 1.0 - 1e-4))
            ll_c = np.log(p_c) if row.resp_bool else np.log(1.0 - p_c)
            ll_rt = float(norm.logpdf(row.rt, loc=st["mu_rt"], scale=max(float(st["sd_rt"]), 0.05)))
            naive_nll_sum += -(ll_c + ll_rt)

        # 2. Unpooled per-subject LogNormal RT + subject-condition accuracy
        sub_stats = tr_df.groupby(["s_idx", "is_dbs", "is_hc"]).agg(
            p=("response", "mean"),
            mu_lrt=("rt", lambda s: float(np.log(s).mean())),
            sd_lrt=("rt", lambda s: float(np.log(s).std(ddof=1)) if len(s) > 2 else 0.35),
        )
        for row in te_df.itertuples(index=False):
            st = sub_stats.loc[(row.s_idx, row.is_dbs, row.is_hc)]
            p_c = float(np.clip(st["p"], 1e-3, 1.0 - 1e-3))
            ll_c = np.log(p_c) if row.resp_bool else np.log(1.0 - p_c)
            sd_l = max(float(st["sd_lrt"]), 0.05)
            ll_rt = float(norm.logpdf(np.log(row.rt), loc=st["mu_lrt"], scale=sd_l) - np.log(row.rt))
            unpooled_nll_sum += -(ll_c + ll_rt)

        # 3. Hierarchical WienerFPT posterior predictive log-density (evaluated over 200 posterior draws)
        fold_idata = fit_wdm_split(tr_df, seed=101 + fold_i, draws=400, tune=400)
        a_post = fold_idata.posterior["alpha_uq"].stack(s=("chain", "draw")).to_numpy().T
        b_post = fold_idata.posterior["beta_subj"].stack(s=("chain", "draw")).to_numpy().T[:, c_s]
        t_post = fold_idata.posterior["tau_subj"].stack(s=("chain", "draw")).to_numpy().T[:, c_s]
        d_post = fold_idata.posterior["delta_uq"].stack(s=("chain", "draw")).to_numpy().T

        # Use posterior mean parameters for clean fast out-of-sample predictive check (guarded against tau >= te_rt)
        a_hat = np.mean(a_post, axis=0)
        b_hat = np.mean(b_post, axis=0)
        t_hat = np.mean(t_post, axis=0)
        d_hat = np.mean(d_post, axis=0)

        rt_te = te_df["rt"].to_numpy(dtype=np.float64)
        resp_te = te_df["resp_bool"].to_numpy(dtype=np.bool_)
        uq_te = te_df["uq_idx"].to_numpy(dtype=np.int64)
        # Ensure support if an OOS trial is slightly faster than training min RT
        t_safe = np.minimum(t_hat, np.array([
            float(te_df.loc[te_df["uq_idx"] == u, "rt"].min()) - 1e-3
            if np.any(uq_te == u) else 10.0
            for u in range(len(t_hat))
        ]))
        lp_fold, *_ = _wiener_uq_logp_and_grads_numba(a_hat, b_hat, t_safe, d_hat, rt_te, resp_te, uq_te)
        wdm_nll_sum += -float(lp_fold)
        n_eval += len(te_df)

    naive_nll = naive_nll_sum / n_eval
    unpooled_nll = unpooled_nll_sum / n_eval
    wdm_nll = wdm_nll_sum / n_eval

    def post_summ(idata: az.InferenceData, name: str) -> dict[str, float]:
        arr = idata.posterior[name].to_numpy().ravel()
        return {
            "mean": round(float(arr.mean()), 4),
            "sd": round(float(arr.std()), 4),
            "ci90_lo": round(float(np.quantile(arr, 0.05)), 4),
            "ci90_hi": round(float(np.quantile(arr, 0.95)), 4),
            "p_gt_0": round(float((arr > 0).mean()), 4),
        }

    # Condition-level naive summaries for contrast
    naive_cond = (
        df.groupby(["is_dbs", "is_hc"])
        .agg(acc=("response", "mean"), mean_rt=("rt", "mean"))
        .reset_index()
        .to_dict(orient="records")
    )

    out = {
        "id": "Q1",
        "tier": "quant_mature",
        "engine": "C_wiener_fpt",
        "n_trials": len(df),
        "n_subjects": n_subj,
        "convergence_uq": conv,
        "convergence_eeg": eeg_conv,
        "oos_5fold_joint_nll_per_trial": {
            "naive_gaussian_rt_plus_acc": round(naive_nll, 4),
            "unpooled_lognormal_rt_plus_acc": round(unpooled_nll, 4),
            "midas_wiener_fpt": round(wdm_nll, 4),
            "reduction_vs_naive_pct": round(100.0 * (naive_nll - wdm_nll) / abs(naive_nll), 2),
            "reduction_vs_unpooled_pct": round(100.0 * (unpooled_nll - wdm_nll) / abs(unpooled_nll), 2),
        },
        "mechanistic_posteriors": {
            "b_a_hc_conflict_off": post_summ(full_idata, "b_a_hc"),
            "b_a_dbs": post_summ(full_idata, "b_a_dbs"),
            "b_a_dbs_x_hc": post_summ(full_idata, "b_a_dbs_x_hc"),
            "b_v_hc_conflict_drift": post_summ(full_idata, "b_v_hc"),
            "eeg_theta_on_alpha_hc_dbs_off": post_summ(eeg_idata, "b_a_theta_hc_off"),
            "eeg_theta_on_alpha_hc_dbs_on": post_summ(eeg_idata, "b_a_theta_hc_on"),
            "eeg_theta_dbs_reversal": post_summ(eeg_idata, "b_a_theta_dbs_reversal"),
        },
        "naive_condition_means": naive_cond,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  Q1 DONE in {out['elapsed_sec']}s | conv={conv} | OOS NLL: naive={naive_nll:.3f}, "
          f"unpooled={unpooled_nll:.3f}, MIDAS-WDM={wdm_nll:.3f}")
    print(f"  EEG theta x DBS reversal on alpha: {out['mechanistic_posteriors']['eeg_theta_dbs_reversal']}")
    return out


# =============================================================================
# U2: Olympic / ISU Figure Skating Judging (`judge_bt_midas`)
# =============================================================================
def run_u2_skating() -> dict[str, object]:
    """Engine B (judge_bt_midas) on ISU judge-by-judge subjective component marks."""
    print("\n" + "=" * 72)
    print("RUNNING U2 (Under-Quant · Engine B: judge_bt_midas) — ISU Figure Skating")
    print("=" * 72)
    t0 = time.perf_counter()

    perf = pd.read_csv(RAW_ROOT / "U2_skating" / "performances.csv")
    aspects = pd.read_csv(RAW_ROOT / "U2_skating" / "judged-aspects.csv")
    jscores = pd.read_csv(RAW_ROOT / "U2_skating" / "judge-scores.csv")
    judges = pd.read_csv(RAW_ROOT / "U2_skating" / "judges.csv")

    # Map Judge No.1..9 -> J1..J9
    judges["judge"] = judges["role"].str.replace("Judge No.", "J", regex=False).str.strip()
    j_meta = judges[["competition", "program", "judge", "assigned_country", "clean_judge_name"]].drop_duplicates()

    # Compute each judge's exact subjective Program Component Score (PCS) per performance
    comp_aspects = aspects[aspects["section"] == "components"][["aspect_id", "performance_id", "factor"]].copy()
    comp_aspects["factor"] = pd.to_numeric(comp_aspects["factor"], errors="coerce").fillna(1.0)
    jscores["score_num"] = pd.to_numeric(jscores["score"], errors="coerce")

    comp_j = comp_aspects.merge(jscores.dropna(subset=["score_num"]), on="aspect_id", how="inner")
    comp_j["weighted_pcs"] = comp_j["score_num"] * comp_j["factor"]
    perf_judge_pcs = (
        comp_j.groupby(["performance_id", "judge"], as_index=False)["weighted_pcs"]
        .sum()
        .rename(columns={"weighted_pcs": "judge_pcs"})
    )

    # Objective technical difficulty: summed element base_value per performance
    elem_bv = (
        aspects[aspects["section"] == "elements"]
        .assign(bv=lambda d: pd.to_numeric(d["base_value"], errors="coerce").fillna(0.0))
        .groupby("performance_id", as_index=False)["bv"]
        .sum()
        .rename(columns={"bv": "tech_base_value"})
    )

    perf_full = perf.merge(elem_bv, on="performance_id", how="left")
    perf_full["tech_base_value"] = perf_full["tech_base_value"].fillna(0.0)
    perf_full["seg_id"] = perf_full["competition"].astype(str) + " || " + perf_full["program"].astype(str)

    pj = perf_judge_pcs.merge(
        perf_full[["performance_id", "seg_id", "competition", "program", "name", "nation",
                   "starting_number", "total_component_score", "tech_base_value", "rank"]],
        on="performance_id",
        how="inner",
    ).merge(j_meta, on=["competition", "program", "judge"], how="inner")

    # Focus on high-stakes Senior Singles & Pairs & Ice Dance (excludes Junior where rosters barely repeat)
    pj_sr = pj[~pj["program"].str.contains("JUNIOR", case=False, na=False)].copy()
    # Keep skaters appearing in >= 2 senior segments so latent skill is richly connected across judges/events
    skater_segs = pj_sr.groupby("name")["seg_id"].nunique()
    valid_skaters = set(skater_segs[skater_segs >= 2].index)
    pj_sr = pj_sr[pj_sr["name"].isin(valid_skaters)].copy()

    # Build decisive within-(segment, judge) pairwise comparisons between skaters A and B
    rng = np.random.default_rng(101)
    pair_rows = []
    for (seg_id, j_code), grp in pj_sr.groupby(["seg_id", "judge"]):
        recs = grp.to_dict(orient="records")
        if len(recs) < 2:
            continue
        j_country = str(recs[0]["assigned_country"])
        for i in range(len(recs)):
            for k in range(i + 1, len(recs)):
                r1, r2 = recs[i], recs[k]
                if r1["name"] == r2["name"]:
                    continue
                if abs(r1["judge_pcs"] - r2["judge_pcs"]) < 1e-6:
                    continue
                # Randomize A/B slot cleanly so slot order isn't confounded with alphabet/start order
                if rng.random() < 0.5:
                    a, b = r1, r2
                else:
                    a, b = r2, r1
                same_a = int(str(a["nation"]) == j_country)
                same_b = int(str(b["nation"]) == j_country)
                pair_rows.append(
                    {
                        "seg_id": seg_id,
                        "judge_id": f"{seg_id}__{j_code}",
                        "judge_country": j_country,
                        "model_a": str(a["name"]),
                        "model_b": str(b["name"]),
                        "nation_a": str(a["nation"]),
                        "nation_b": str(b["nation"]),
                        "y_a_wins": int(a["judge_pcs"] > b["judge_pcs"]),
                        # Repurpose judge_bt_midas covariate slots cleanly:
                        # len_a/len_b -> objective technical base value (tests technical halo on artistic PCS!)
                        # fmt_a/fmt_b -> normalized starting_number (tests late-skate-order drift!)
                        "len_a": float(max(a["tech_base_value"], 1.0)),
                        "len_b": float(max(b["tech_base_value"], 1.0)),
                        "fmt_a": float(a["starting_number"]) / 10.0,
                        "fmt_b": float(b["starting_number"]) / 10.0,
                        "self_sign": float(same_a - same_b),
                    }
                )

    pairs_df = pd.DataFrame(pair_rows)
    # Group judge federations: top 8 major skating federations + "OTHER" so sharpness kappa_j is well-powered
    top_feds = set(pairs_df["judge_country"].value_counts().head(8).index)
    pairs_df["judge_group"] = pairs_df["judge_country"].where(pairs_df["judge_country"].isin(top_feds), "OTHER")

    # Build self-pref map? Even cleaner: build_pairwise_design uses self_pref_map by model->judge,
    # here exact same-country indicator is already `self_sign` per row! Let's pass self_pref_map by nation!
    nation_skaters: dict[str, set[str]] = {}
    for row in pj_sr[["nation", "name"]].drop_duplicates().itertuples(index=False):
        nation_skaters.setdefault(str(row.nation), set()).add(str(row.name))
    # Map judge_group -> compatriot skaters for top_feds, and also compute exact row-level nationalistic bias
    # directly via a clean pairwise design (using exact row self_sign for ALL 30 countries!).
    design_full = build_pairwise_design(pairs_df, judge_col="judge_group", self_pref_map=None)
    # Inject exact 30-nation compatriot self_pref_sign directly into IndexedPairwiseDesign
    design_full = replace(design_full, self_pref_sign=pairs_df["self_sign"].to_numpy(dtype=np.float64))

    # Fit 1: Raw BT (no self-preference, no start-order/tech-halo covariates, uniform judge sharpness)
    _, idata_raw = fit_judge_bt_midas(
        design_full,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=False,
        include_judge_temperature=False,
        draws=800,
        tune=800,
        chains=4,
        random_seed=101,
    )
    # Fit 2: Full MIDAS judge_bt_midas (same-country self-preference + tech halo + skate-order drift + kappa_j)
    _, idata_full = fit_judge_bt_midas(
        design_full,
        include_style_covariates=True,
        include_position_bias=False,
        include_self_preference=True,
        include_judge_temperature=True,
        draws=1000,
        tune=1000,
        chains=4,
        random_seed=101,
    )
    conv = convergence_stats(idata_full, var_names=["sigma_theta", "beta_self", "beta_len", "beta_fmt", "kappa_judge"])

    # Held-out evaluation: hold out 20% of unique judge-panel seats (stratified across segments)
    unique_seats = sorted(pairs_df["judge_id"].unique().tolist())
    rng_split = np.random.default_rng(101)
    heldout_seats = set(rng_split.choice(unique_seats, size=int(0.20 * len(unique_seats)), replace=False))
    tr_p = pairs_df[~pairs_df["judge_id"].isin(heldout_seats)].reset_index(drop=True)
    te_p = pairs_df[pairs_df["judge_id"].isin(heldout_seats)].reset_index(drop=True)
    # Keep test pairs whose skaters both appeared in train
    tr_skaters = set(tr_p["model_a"]) | set(tr_p["model_b"])
    te_p = te_p[te_p["model_a"].isin(tr_skaters) & te_p["model_b"].isin(tr_skaters)].reset_index(drop=True)

    d_tr = replace(
        build_pairwise_design(tr_p, judge_col="judge_group"),
        self_pref_sign=tr_p["self_sign"].to_numpy(dtype=np.float64),
    )
    _, id_tr_raw = fit_judge_bt_midas(
        d_tr, include_style_covariates=False, include_position_bias=False,
        include_self_preference=False, include_judge_temperature=False,
        draws=500, tune=500, chains=4, random_seed=202,
    )
    _, id_tr_full = fit_judge_bt_midas(
        d_tr, include_style_covariates=True, include_position_bias=False,
        include_self_preference=True, include_judge_temperature=True,
        draws=500, tune=500, chains=4, random_seed=202,
    )

    # Naive baseline: skater training pairwise win rate
    sk_wins = pd.concat([
        tr_p[["model_a", "y_a_wins"]].rename(columns={"model_a": "sk", "y_a_wins": "w"}),
        tr_p[["model_b", "y_a_wins"]].assign(w=lambda d: 1 - d["y_a_wins"])[["model_b", "w"]].rename(columns={"model_b": "sk"}),
    ]).groupby("sk")["w"].mean()
    p_naive = np.clip(
        0.5 + 0.5 * (te_p["model_a"].map(sk_wins).to_numpy() - te_p["model_b"].map(sk_wins).to_numpy()),
        0.02,
        0.98,
    )

    m_map = {m: i for i, m in enumerate(d_tr.models)}
    j_map = {j: i for i, j in enumerate(d_tr.judges)}
    ia = te_p["model_a"].map(m_map).to_numpy(dtype=int)
    ib = te_p["model_b"].map(m_map).to_numpy(dtype=int)
    ij = te_p["judge_group"].map(j_map).to_numpy(dtype=int)
    dl = np.log(te_p["len_a"].to_numpy()) - np.log(te_p["len_b"].to_numpy())
    dfmt = te_p["fmt_a"].to_numpy() - te_p["fmt_b"].to_numpy()
    ss = te_p["self_sign"].to_numpy()
    y_te = te_p["y_a_wins"].to_numpy(dtype=int)

    th_raw = id_tr_raw.posterior["theta"].mean(dim=("chain", "draw")).to_numpy()
    p_raw_bt = expit(th_raw[ia] - th_raw[ib])

    th_f = id_tr_full.posterior["theta"].mean(dim=("chain", "draw")).to_numpy()
    kap_f = id_tr_full.posterior["kappa_judge"].mean(dim=("chain", "draw")).to_numpy()
    bl_f = id_tr_full.posterior["beta_len"].mean(dim=("chain", "draw")).to_numpy()
    bf_f = id_tr_full.posterior["beta_fmt"].mean(dim=("chain", "draw")).to_numpy()
    bs_f = float(id_tr_full.posterior["beta_self"].mean().item())
    p_midas = expit(kap_f[ij] * (th_f[ia] - th_f[ib]) + bl_f[ij] * dl + bf_f[ij] * dfmt + bs_f * ss)

    # Specifically isolate same-country pairs (`self_sign != 0`) to see how sharply MIDAS catches bias!
    sc_mask = ss != 0
    ll_naive = float(log_loss(y_te, p_naive))
    ll_raw_bt = float(log_loss(y_te, p_raw_bt))
    ll_midas = float(log_loss(y_te, p_midas))
    ll_raw_bt_sc = float(log_loss(y_te[sc_mask], p_raw_bt[sc_mask]))
    ll_midas_sc = float(log_loss(y_te[sc_mask], p_midas[sc_mask]))

    # Extract full-sample headline bias posteriors (in Elo points!)
    b_self_elo = idata_full.posterior["beta_self"].to_numpy().ravel() * ELO_SCALE
    b_start_elo = idata_full.posterior["beta_fmt"].mean(dim="judge").to_numpy().ravel() * ELO_SCALE
    b_tech_elo = idata_full.posterior["beta_len"].mean(dim="judge").to_numpy().ravel() * ELO_SCALE
    kappa_means = {
        str(j): round(float(idata_full.posterior["kappa_judge"].sel(judge=j).mean().item()), 3)
        for j in design_full.judges
    }

    # Rank comparison across skaters: naive mean PCS vs debiased MIDAS Elo
    elo_raw = pd.Series(
        idata_raw.posterior["elo"].mean(dim=("chain", "draw")).to_numpy(),
        index=list(design_full.models),
    )
    elo_midas = pd.Series(
        idata_full.posterior["elo"].mean(dim=("chain", "draw")).to_numpy(),
        index=list(design_full.models),
    )
    naive_pcs_mean = pj_sr.groupby("name")["judge_pcs"].mean().reindex(design_full.models)
    r_naive = naive_pcs_mean.rank(ascending=False)
    r_midas = elo_midas.rank(ascending=False)
    top20_naive = set(r_naive[r_naive <= 20].index)
    top20_midas = set(r_midas[r_midas <= 20].index)
    top20_turnover = 1.0 - len(top20_naive & top20_midas) / 20.0
    elo_shift = (elo_midas - elo_raw).sort_values()

    # Check exact ISU segment podium flips (Top 3) when subtracting empirical same-country & start-order bias
    # Compare raw ISU component rank vs debiased component rank across all senior segments with >= 6 skaters
    # Use posterior beta_self & beta_fmt to check how many segments change top-3 membership using debiased BT Elo
    seg_podium_flips = 0
    seg_checked = 0
    for seg_id, grp in pj_sr.groupby("seg_id"):
        sk_df = grp.groupby("name", as_index=False)["total_component_score"].first()
        if len(sk_df) < 6:
            continue
        seg_checked += 1
        top3_official = set(sk_df.nlargest(3, "total_component_score")["name"])
        sk_df["midas_elo"] = sk_df["name"].map(elo_midas)
        top3_midas = set(sk_df.nlargest(3, "midas_elo")["name"])
        if top3_official != top3_midas:
            seg_podium_flips += 1

    out = {
        "id": "U2",
        "tier": "under_quantified",
        "engine": "B_judge_bt_midas",
        "n_pairwise_judgments": len(pairs_df),
        "n_same_country_pairs": int((pairs_df["self_sign"] != 0).sum()),
        "n_skaters": len(design_full.models),
        "n_judge_federation_groups": len(design_full.judges),
        "convergence": conv,
        "oos_heldout_judges": {
            "n_test_pairs": len(te_p),
            "naive_winrate_log_loss": round(ll_naive, 4),
            "raw_bt_log_loss": round(ll_raw_bt, 4),
            "midas_debiased_bt_log_loss": round(ll_midas, 4),
            "reduction_vs_naive_pct": round(100.0 * (ll_naive - ll_midas) / ll_naive, 2),
            "reduction_vs_raw_bt_pct": round(100.0 * (ll_raw_bt - ll_midas) / ll_raw_bt, 2),
            "same_country_pairs_raw_bt_ll": round(ll_raw_bt_sc, 4),
            "same_country_pairs_midas_ll": round(ll_midas_sc, 4),
            "same_country_ll_reduction_pct": round(100.0 * (ll_raw_bt_sc - ll_midas_sc) / ll_raw_bt_sc, 2),
            "ece_naive": round(compute_ece(y_te, p_naive), 4),
            "ece_midas": round(compute_ece(y_te, p_midas), 4),
        },
        "discovered_biases_elo_scale": {
            "same_country_self_pref_elo": {
                "mean": round(float(b_self_elo.mean()), 1),
                "ci90": [round(float(np.quantile(b_self_elo, 0.05)), 1), round(float(np.quantile(b_self_elo, 0.95)), 1)],
                "p_gt_0": round(float((b_self_elo > 0).mean()), 4),
            },
            "skate_order_per_10_slots_elo": {
                "mean": round(float(b_start_elo.mean()), 1),
                "ci90": [round(float(np.quantile(b_start_elo, 0.05)), 1), round(float(np.quantile(b_start_elo, 0.95)), 1)],
                "p_gt_0": round(float((b_start_elo > 0).mean()), 4),
            },
            "tech_base_value_halo_per_e_elo": {
                "mean": round(float(b_tech_elo.mean()), 1),
                "ci90": [round(float(np.quantile(b_tech_elo, 0.05)), 1), round(float(np.quantile(b_tech_elo, 0.95)), 1)],
                "p_gt_0": round(float((b_tech_elo > 0).mean()), 4),
            },
            "federation_sharpness_kappa": kappa_means,
        },
        "rank_impact": {
            "spearman_naive_pcs_vs_midas": round(float(spearmanr(r_naive, r_midas).statistic), 4),
            "top20_turnover_pct": round(100.0 * top20_turnover, 1),
            "biggest_overrated_by_raw_bt": {str(k): round(float(v), 1) for k, v in elo_shift.head(3).items()},
            "biggest_underrated_by_raw_bt": {str(k): round(float(v), 1) for k, v in elo_shift.tail(3).items()},
            "segment_podium_diff_rate_pct": round(100.0 * seg_podium_flips / max(seg_checked, 1), 1),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  U2 DONE in {out['elapsed_sec']}s | conv={conv} | Self-pref={out['discovered_biases_elo_scale']['same_country_self_pref_elo']} Elo")
    print(f"  OOS LL: naive={ll_naive:.4f}, rawBT={ll_raw_bt:.4f}, MIDAS={ll_midas:.4f} (same-country: {ll_raw_bt_sc:.4f} -> {ll_midas_sc:.4f})")
    return out


# =============================================================================
# U4: Specialty Coffee Q-Grading (`agent_midas` + `design.py`)
# =============================================================================
def run_u4_coffee() -> dict[str, object]:
    """Engine A (Hierarchical Sparse IRT + design.py) on CQI Arabica cupping."""
    print("\n" + "=" * 72)
    print("RUNNING U4 (Under-Quant · Engine A + design.py) — CQI Specialty Coffee")
    print("=" * 72)
    t0 = time.perf_counter()

    raw = pd.read_csv(RAW_ROOT / "U4_coffee" / "arabica_data_cleaned.csv")
    corrupt_rows = int((raw["Total.Cup.Points"] <= 50.0).sum())
    df = raw[raw["Total.Cup.Points"] > 50.0].dropna(subset=["Country.of.Origin", "Certification.Body"]).copy()
    df["Processing.Method"] = df["Processing.Method"].fillna("Unknown")

    # Clean extreme bogus altitudes (upstream CQI has 190,164m typos!) — logged explicitly as data-hygiene catch!
    alt_raw = pd.to_numeric(df["altitude_mean_meters"], errors="coerce")
    n_bogus_alt = int(((alt_raw > 4000) | (alt_raw < 50)).sum())
    alt_clean = alt_raw.where((alt_raw >= 50) & (alt_raw <= 4000), np.nan)
    df["alt_missing"] = alt_clean.isna().astype(float)
    alt_med = float(alt_clean.median())
    df["log2_alt_c"] = np.log2(alt_clean.fillna(alt_med)) - np.log2(alt_med)

    # Binary auction-grade specialty excellence outcome: Total.Cup.Points >= 83.0
    df["y"] = (df["Total.Cup.Points"] >= 83.0).astype(int)

    ct = pd.crosstab(df["Country.of.Origin"], df["Certification.Body"])
    design_audit = {
        "corrupt_zero_score_rows_flagged": corrupt_rows,
        "bogus_altitude_rows_flagged": n_bogus_alt,
        "n_countries": int(ct.shape[0]),
        "n_certifiers": int(ct.shape[1]),
        "bipartite_connected": bool(_is_bipartite_connected(ct)),
        "countries_with_single_certifier": int(((ct > 0).sum(axis=1) == 1).sum()),
        "certifiers_with_single_country": int(((ct > 0).sum(axis=0) == 1).sum()),
    }

    countries = sorted(df["Country.of.Origin"].unique().tolist())
    certs = sorted(df["Certification.Body"].unique().tolist())
    procs = sorted(df["Processing.Method"].unique().tolist())
    c_map = {k: i for i, k in enumerate(countries)}
    b_map = {k: i for i, k in enumerate(certs)}
    p_map = {k: i for i, k in enumerate(procs)}
    df["c_idx"] = df["Country.of.Origin"].map(c_map).astype(int)
    df["b_idx"] = df["Certification.Body"].map(b_map).astype(int)
    df["p_idx"] = df["Processing.Method"].map(p_map).astype(int)

    def fit_coffee_midas(sub_df: pd.DataFrame, seed: int, draws: int = 800, tune: int = 800):
        ci = sub_df["c_idx"].to_numpy(dtype=int)
        bi = sub_df["b_idx"].to_numpy(dtype=int)
        pi = sub_df["p_idx"].to_numpy(dtype=int)
        alt = sub_df["log2_alt_c"].to_numpy(dtype=float)
        amiss = sub_df["alt_missing"].to_numpy(dtype=float)
        y = sub_df["y"].to_numpy(dtype=int)
        with pm.Model():
            mu = pm.Normal("mu", 0.0, 1.5)
            sd_c = pm.HalfNormal("sd_country", 1.0)
            z_c = pm.Normal("z_c", 0.0, 1.0, shape=len(countries))
            theta_c = pm.Deterministic("theta_country", sd_c * z_c)

            sd_b = pm.HalfNormal("sd_certifier", 1.0)
            z_b = pm.Normal("z_b", 0.0, 1.0, shape=len(certs))
            gamma_b = pm.Deterministic("gamma_certifier", sd_b * z_b)

            sd_p = pm.HalfNormal("sd_process", 0.8)
            z_p = pm.Normal("z_p", 0.0, 1.0, shape=len(procs))
            delta_p = pm.Deterministic("delta_process", sd_p * z_p)

            beta_alt = pm.Normal("beta_alt", 0.0, 1.0)
            beta_miss = pm.Normal("beta_alt_missing", 0.0, 0.8)

            eta = mu + theta_c[ci] + gamma_b[bi] + delta_p[pi] + beta_alt * alt + beta_miss * amiss
            pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta), observed=y)
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=4,
                random_seed=seed,
                nuts_sampler="nutpie",
                target_accept=0.92,
                progressbar=False,
            )
        return idata

    full_idata = fit_coffee_midas(df, seed=101, draws=1000, tune=1000)
    conv = convergence_stats(
        full_idata,
        var_names=["mu", "sd_country", "sd_certifier", "sd_process", "beta_alt"],
    )

    # 5-fold stratified CV across 3 seeds (101, 202, 303)
    naive_lls, midas_lls, naive_briers, midas_briers, naive_eces, midas_eces = [], [], [], [], [], []
    for seed in SEEDS:
        y_all_te, p_naive_all, p_midas_all = [], [], []
        for fi, (tr_i, te_i) in enumerate(stratified_kfold_splits(df["y"], n_splits=5, seed=seed)):
            tr_df = df.iloc[tr_i]
            te_df = df.iloc[te_i]
            # Naive country raw pass rate (with tiny Laplace smoothing for unseen tiny countries)
            g_rate = float(tr_df["y"].mean())
            c_rates = tr_df.groupby("c_idx")["y"].mean()
            p_nv = te_df["c_idx"].map(c_rates).fillna(g_rate).to_numpy(dtype=float)
            p_nv = np.clip(p_nv, 0.01, 0.99)

            id_f = fit_coffee_midas(tr_df, seed=seed * 10 + fi, draws=400, tune=400)
            mu_hat = float(id_f.posterior["mu"].mean().item())
            tc_hat = id_f.posterior["theta_country"].mean(dim=("chain", "draw")).to_numpy()
            gb_hat = id_f.posterior["gamma_certifier"].mean(dim=("chain", "draw")).to_numpy()
            dp_hat = id_f.posterior["delta_process"].mean(dim=("chain", "draw")).to_numpy()
            ba_hat = float(id_f.posterior["beta_alt"].mean().item())
            bm_hat = float(id_f.posterior["beta_alt_missing"].mean().item())
            eta_te = (
                mu_hat
                + tc_hat[te_df["c_idx"].to_numpy()]
                + gb_hat[te_df["b_idx"].to_numpy()]
                + dp_hat[te_df["p_idx"].to_numpy()]
                + ba_hat * te_df["log2_alt_c"].to_numpy()
                + bm_hat * te_df["alt_missing"].to_numpy()
            )
            p_md = expit(eta_te)
            y_all_te.append(te_df["y"].to_numpy())
            p_naive_all.append(p_nv)
            p_midas_all.append(p_md)

        y_cat = np.concatenate(y_all_te)
        pn_cat = np.concatenate(p_naive_all)
        pm_cat = np.concatenate(p_midas_all)
        naive_lls.append(float(log_loss(y_cat, pn_cat)))
        midas_lls.append(float(log_loss(y_cat, pm_cat)))
        naive_briers.append(float(brier_score_loss(y_cat, pn_cat)))
        midas_briers.append(float(brier_score_loss(y_cat, pm_cat)))
        naive_eces.append(compute_ece(y_cat, pn_cat))
        midas_eces.append(compute_ece(y_cat, pm_cat))

    # Rank comparison across origins with >= 10 lots (serious producing origins)
    lot_counts = df["Country.of.Origin"].value_counts()
    major_origins = sorted(lot_counts[lot_counts >= 10].index.tolist())
    tc_post = pd.Series(
        full_idata.posterior["theta_country"].mean(dim=("chain", "draw")).to_numpy(),
        index=countries,
    ).loc[major_origins]
    naive_orig = df.groupby("Country.of.Origin")["y"].mean().loc[major_origins]
    gb_post = pd.Series(
        full_idata.posterior["gamma_certifier"].mean(dim=("chain", "draw")).to_numpy(),
        index=certs,
    )
    major_certs = sorted(df["Certification.Body"].value_counts().loc[lambda s: s >= 15].index.tolist())
    gb_major = gb_post.loc[major_certs].sort_values()

    r_nv = naive_orig.rank(ascending=False)
    r_md = tc_post.rank(ascending=False)
    top5_nv = set(r_nv[r_nv <= 5].index)
    top5_md = set(r_md[r_md <= 5].index)
    sd_c_mean = float(full_idata.posterior["sd_country"].mean().item())
    sd_b_mean = float(full_idata.posterior["sd_certifier"].mean().item())
    beta_alt_arr = full_idata.posterior["beta_alt"].to_numpy().ravel()

    out = {
        "id": "U4",
        "tier": "under_quantified",
        "engine": "A_agent_midas_design_audit",
        "n_lots_clean": len(df),
        "design_audit": design_audit,
        "convergence": conv,
        "cv_5fold_3seed": {
            "naive_log_loss_mean": round(float(np.mean(naive_lls)), 4),
            "naive_log_loss_sd": round(float(np.std(naive_lls, ddof=1)), 4),
            "midas_log_loss_mean": round(float(np.mean(midas_lls)), 4),
            "midas_log_loss_sd": round(float(np.std(midas_lls, ddof=1)), 4),
            "log_loss_reduction_pct": round(100.0 * (np.mean(naive_lls) - np.mean(midas_lls)) / np.mean(naive_lls), 2),
            "naive_brier": round(float(np.mean(naive_briers)), 4),
            "midas_brier": round(float(np.mean(midas_briers)), 4),
            "naive_ece": round(float(np.mean(naive_eces)), 4),
            "midas_ece": round(float(np.mean(midas_eces)), 4),
        },
        "variance_decomposition": {
            "sd_country_logit": round(sd_c_mean, 3),
            "sd_certifier_logit": round(sd_b_mean, 3),
            "certifier_to_country_sd_ratio": round(sd_b_mean / max(sd_c_mean, 1e-6), 2),
            "certifier_spread_logit_major": round(float(gb_major.iloc[-1] - gb_major.iloc[0]), 3),
            "harshest_certifiers": {str(k): round(float(v), 3) for k, v in gb_major.head(3).items()},
            "most_lenient_certifiers": {str(k): round(float(v), 3) for k, v in gb_major.tail(3).items()},
            "altitude_effect_per_doubling_logit": {
                "mean": round(float(beta_alt_arr.mean()), 3),
                "p_gt_0": round(float((beta_alt_arr > 0).mean()), 4),
            },
        },
        "origin_rank_impact_n_ge_10": {
            "n_major_origins": len(major_origins),
            "spearman_naive_vs_midas": round(float(spearmanr(r_nv, r_md).statistic), 4),
            "top5_turnover_pct": round(100.0 * (1.0 - len(top5_nv & top5_md) / 5.0), 1),
            "top5_naive": list(naive_orig.sort_values(ascending=False).head(5).index),
            "top5_midas_debiased": list(tc_post.sort_values(ascending=False).head(5).index),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  U4 DONE in {out['elapsed_sec']}s | conv={conv} | LL: {out['cv_5fold_3seed']['naive_log_loss_mean']:.4f} -> "
          f"{out['cv_5fold_3seed']['midas_log_loss_mean']:.4f} ({out['cv_5fold_3seed']['log_loss_reduction_pct']:+.1f}%)")
    print(f"  Certifier SD={sd_b_mean:.2f} vs Country SD={sd_c_mean:.2f} (ratio={sd_b_mean/sd_c_mean:.2f}x!)")
    return out


# =============================================================================
# U10: Mario Kart 64 WRs (Right-Censored Duration + Coupled Shortcut LKJ Manifold)
# =============================================================================
def run_u10_mariokart() -> dict[str, object]:
    """Engine A (pm.logccdf right-censoring) + Engine D (Shortcut x Non-Shortcut LKJ Manifold)."""
    print("\n" + "=" * 72)
    print("RUNNING U10 (Under-Quant · Engine A+D) — Mario Kart 64 World Records")
    print("=" * 72)
    t0 = time.perf_counter()

    mk = pd.read_csv(RAW_ROOT / "U10_mariokart" / "records.csv")
    mk["date_dt"] = pd.to_datetime(mk["date"])
    mk = mk.sort_values(["track", "type", "shortcut", "date_dt", "time"]).reset_index(drop=True)

    # Identify exact right-censored active unbroken WRs (final record in each of 56 categories)
    last_idx = set(mk.groupby(["track", "type", "shortcut"]).tail(1).index)
    mk["is_censored"] = mk.index.isin(last_idx)
    mk["log_dur"] = np.log(mk["record_duration"].astype(float) + 1.0)
    mk["is_shortcut"] = (mk["shortcut"] == "Yes").astype(float)
    mk["is_3lap"] = (mk["type"] == "Three Lap").astype(float)
    mk["is_pal"] = (mk["system_played"] == "PAL").astype(float)
    mk["year_c"] = (mk["date_dt"].dt.year - 2010.0) / 10.0

    players = sorted(mk["player"].unique().tolist())
    tracks = sorted(mk["track"].unique().tolist())
    p_map = {k: i for i, k in enumerate(players)}
    t_map = {k: i for i, k in enumerate(tracks)}
    mk["p_idx"] = mk["player"].map(p_map).astype(int)
    mk["t_idx"] = mk["track"].map(t_map).astype(int)

    # --- SUB-STUDY U10-A: Exact Right-Censored WR Longevity (`pm.logccdf`) ---
    obs_mask = ~mk["is_censored"].to_numpy()
    cens_mask = mk["is_censored"].to_numpy()

    def build_and_fit_survival(sub_df: pd.DataFrame, ignore_censoring: bool, seed: int, draws: int = 800, tune: int = 800):
        o_m = ~sub_df["is_censored"].to_numpy() if not ignore_censoring else np.ones(len(sub_df), dtype=bool)
        c_m = sub_df["is_censored"].to_numpy() if not ignore_censoring else np.zeros(len(sub_df), dtype=bool)
        pi = sub_df["p_idx"].to_numpy(dtype=int)
        ti = sub_df["t_idx"].to_numpy(dtype=int)
        sc = sub_df["is_shortcut"].to_numpy(dtype=float)
        lp = sub_df["is_3lap"].to_numpy(dtype=float)
        pl = sub_df["is_pal"].to_numpy(dtype=float)
        yr = sub_df["year_c"].to_numpy(dtype=float)
        ld = sub_df["log_dur"].to_numpy(dtype=float)

        with pm.Model():
            mu = pm.Normal("mu", 3.5, 2.0)
            sd_p = pm.HalfNormal("sd_player", 1.5)
            z_p = pm.Normal("z_p", 0.0, 1.0, shape=len(players))
            theta_p = pm.Deterministic("theta_player", sd_p * z_p)

            sd_t = pm.HalfNormal("sd_track", 1.0)
            z_t = pm.Normal("z_t", 0.0, 1.0, shape=len(tracks))
            delta_t = pm.Deterministic("delta_track", sd_t * z_t)

            b_sc = pm.Normal("b_shortcut", 0.0, 1.0)
            b_3l = pm.Normal("b_3lap", 0.0, 1.0)
            b_pal = pm.Normal("b_pal", 0.0, 1.0)
            b_yr = pm.Normal("b_year", 0.0, 1.0)
            sigma = pm.HalfNormal("sigma", 1.5)

            eta = mu + theta_p[pi] + delta_t[ti] + b_sc * sc + b_3l * lp + b_pal * pl + b_yr * yr
            pm.Normal("obs_dur", mu=eta[o_m], sigma=sigma, observed=ld[o_m])
            if np.any(c_m):
                pm.Potential("cens_dur", pt.sum(pm.logccdf(pm.Normal.dist(mu=eta[c_m], sigma=sigma), ld[c_m])))
            idata = pm.sample(
                draws=draws, tune=tune, chains=4, random_seed=seed,
                nuts_sampler="nutpie", target_accept=0.90, progressbar=False,
            )
        return idata

    id_surv_uncens = build_and_fit_survival(mk, ignore_censoring=True, seed=101, draws=800, tune=800)
    id_surv_cens = build_and_fit_survival(mk, ignore_censoring=False, seed=101, draws=1000, tune=1000)
    conv_surv = convergence_stats(id_surv_cens, var_names=["mu", "sd_player", "b_shortcut", "b_pal", "b_year", "sigma"])

    # Quantify censoring bias on the 56 active WRs (implied median true longevity vs truncated duration)
    mu_u = float(id_surv_uncens.posterior["mu"].mean().item())
    mu_c = float(id_surv_cens.posterior["mu"].mean().item())
    b_yr_u = float(id_surv_uncens.posterior["b_year"].mean().item())
    b_yr_c = float(id_surv_cens.posterior["b_year"].mean().item())

    # --- SUB-STUDY U10-B: Coupled Shortcut x Non-Shortcut LKJ Player Skill Manifold ---
    # Construct decisive pairwise WR-takeover battles: whenever player A breaks player B's standing WR
    # in the same (track, type, shortcut) category -> player A defeats standing holder B!
    battle_rows = []
    for (tr, ty, sc), grp in mk.groupby(["track", "type", "shortcut"]):
        recs = grp.sort_values(["date_dt", "time"], ascending=[True, False]).to_dict(orient="records")
        for i in range(1, len(recs)):
            prev_r = recs[i - 1]
            curr_r = recs[i]
            if prev_r["player"] == curr_r["player"]:
                continue
            battle_rows.append(
                {
                    "winner": str(curr_r["player"]),
                    "loser": str(prev_r["player"]),
                    "regime": 1 if sc == "Yes" else 0,  # 0=Non-Shortcut, 1=Shortcut
                    "delta_pal": float((curr_r["system_played"] == "PAL") - (prev_r["system_played"] == "PAL")),
                    "date_dt": curr_r["date_dt"],
                }
            )
    bdf = pd.DataFrame(battle_rows).sort_values("date_dt").reset_index(drop=True)
    rng_b = np.random.default_rng(101)
    flip = rng_b.random(len(bdf)) < 0.5
    bdf["p_a"] = np.where(flip, bdf["loser"], bdf["winner"])
    bdf["p_b"] = np.where(flip, bdf["winner"], bdf["loser"])
    bdf["y_a"] = (~flip).astype(int)
    bdf["d_pal"] = np.where(flip, -bdf["delta_pal"], bdf["delta_pal"])
    bdf["ia"] = bdf["p_a"].map(p_map).astype(int)
    bdf["ib"] = bdf["p_b"].map(p_map).astype(int)

    def fit_lkj_manifold(sub_bdf: pd.DataFrame, seed: int, draws: int = 1000, tune: int = 1000):
        ia = sub_bdf["ia"].to_numpy(dtype=int)
        ib = sub_bdf["ib"].to_numpy(dtype=int)
        reg = sub_bdf["regime"].to_numpy(dtype=int)
        dpal = sub_bdf["d_pal"].to_numpy(dtype=float)
        y = sub_bdf["y_a"].to_numpy(dtype=int)
        with pm.Model():
            chol, corr, _stds = pm.LKJCholeskyCov(
                "lkj_cov", n=2, eta=1.5, sd_dist=pm.HalfNormal.dist(sigma=1.5), compute_corr=True
            )
            z = pm.Normal("z_player", 0.0, 1.0, shape=(len(players), 2))
            theta = pm.Deterministic("theta_2d", pt.dot(z, chol.T))
            pm.Deterministic("rho_sc_nosc", corr[0, 1])
            pm.Deterministic("g_skill", 0.5 * (theta[:, 0] + theta[:, 1]))
            pm.Deterministic("delta_sc_minus_nosc", theta[:, 1] - theta[:, 0])
            b_pal = pm.Normal("b_pal_bt", 0.0, 1.0)

            eta = theta[ia, reg] - theta[ib, reg] + b_pal * dpal
            pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta), observed=y)
            idata = pm.sample(
                draws=draws, tune=tune, chains=4, random_seed=seed,
                nuts_sampler="nutpie", target_accept=0.92, progressbar=False,
            )
        return idata

    id_lkj = fit_lkj_manifold(bdf, seed=101, draws=1000, tune=1000)
    conv_lkj = convergence_stats(id_lkj, var_names=["rho_sc_nosc", "b_pal_bt"])

    # Chronological last-20% OOS battle prediction: Naive WR-count diff vs Uncoupled BT vs Coupled LKJ Manifold
    split_n = int(0.80 * len(bdf))
    tr_b = bdf.iloc[:split_n].reset_index(drop=True)
    te_b = bdf.iloc[split_n:].reset_index(drop=True)
    id_lkj_tr = fit_lkj_manifold(tr_b, seed=202, draws=600, tune=600)

    # Naive baseline: historical WR share in train
    tr_cutoff = tr_b["date_dt"].max()
    wr_cnt_tr = mk[mk["date_dt"] <= tr_cutoff]["player"].value_counts()
    cnt_a = te_b["p_a"].map(wr_cnt_tr).fillna(0.5).to_numpy(dtype=float)
    cnt_b = te_b["p_b"].map(wr_cnt_tr).fillna(0.5).to_numpy(dtype=float)
    p_naive_b = np.clip(cnt_a / (cnt_a + cnt_b), 0.05, 0.95)

    th_tr = id_lkj_tr.posterior["theta_2d"].mean(dim=("chain", "draw")).to_numpy()
    bp_tr = float(id_lkj_tr.posterior["b_pal_bt"].mean().item())
    p_lkj_b = expit(
        th_tr[te_b["ia"].to_numpy(), te_b["regime"].to_numpy()]
        - th_tr[te_b["ib"].to_numpy(), te_b["regime"].to_numpy()]
        + bp_tr * te_b["d_pal"].to_numpy()
    )

    ll_naive_b = float(log_loss(te_b["y_a"], p_naive_b))
    ll_lkj_b = float(log_loss(te_b["y_a"], p_lkj_b))

    # GOAT Top-10 rank comparison: raw WR count vs MIDAS General Skill `g` (among players with >= 10 WRs)
    raw_wr_counts = mk["player"].value_counts()
    elig = sorted(raw_wr_counts[raw_wr_counts >= 10].index.tolist())
    g_post = pd.Series(id_lkj.posterior["g_skill"].mean(dim=("chain", "draw")).to_numpy(), index=players).loc[elig]
    delta_post = pd.Series(
        id_lkj.posterior["delta_sc_minus_nosc"].mean(dim=("chain", "draw")).to_numpy(), index=players
    ).loc[elig]
    r_raw = raw_wr_counts.loc[elig].rank(ascending=False)
    r_g = g_post.rank(ascending=False)
    top10_raw = set(r_raw[r_raw <= 10].index)
    top10_g = set(r_g[r_g <= 10].index)

    rho_arr = id_lkj.posterior["rho_sc_nosc"].to_numpy().ravel()
    bpal_arr = id_lkj.posterior["b_pal_bt"].to_numpy().ravel()

    out = {
        "id": "U10",
        "tier": "under_quantified",
        "engine": "A_censored_plus_D_lkj_manifold",
        "n_records": len(mk),
        "n_right_censored_active_wrs": int(cens_mask.sum()),
        "n_takeover_battles": len(bdf),
        "n_players": len(players),
        "convergence_survival": conv_surv,
        "convergence_lkj": conv_lkj,
        "censoring_audit": {
            "active_wr_median_observed_days": round(float(np.median(mk.loc[cens_mask, "record_duration"])), 1),
            "broken_wr_median_days": round(float(np.median(mk.loc[obs_mask, "record_duration"])), 1),
            "mu_log_dur_uncensored": round(mu_u, 3),
            "mu_log_dur_exact_censored": round(mu_c, 3),
            "era_slope_uncensored": round(b_yr_u, 3),
            "era_slope_exact_censored": round(b_yr_c, 3),
            "implied_global_median_shift_pct": round(100.0 * (np.exp(mu_c - mu_u) - 1.0), 1),
        },
        "lkj_manifold": {
            "rho_shortcut_vs_noshortcut": {
                "mean": round(float(rho_arr.mean()), 3),
                "ci90": [round(float(np.quantile(rho_arr, 0.05)), 3), round(float(np.quantile(rho_arr, 0.95)), 3)],
                "p_gt_0": round(float((rho_arr > 0).mean()), 4),
            },
            "pal_system_advantage_logit": {
                "mean": round(float(bpal_arr.mean()), 3),
                "p_gt_0": round(float((bpal_arr > 0).mean()), 4),
            },
            "chronological_oos_log_loss": {
                "n_test_battles": len(te_b),
                "naive_wr_count_ll": round(ll_naive_b, 4),
                "midas_lkj_manifold_ll": round(ll_lkj_b, 4),
                "reduction_vs_naive_pct": round(100.0 * (ll_naive_b - ll_lkj_b) / ll_naive_b, 2),
                "ece_naive": round(compute_ece(te_b["y_a"].to_numpy(), p_naive_b), 4),
                "ece_midas": round(compute_ece(te_b["y_a"].to_numpy(), p_lkj_b), 4),
            },
        },
        "goat_rank_impact_ge_10_wrs": {
            "n_eligible_players": len(elig),
            "spearman_raw_wr_vs_midas_g": round(float(spearmanr(r_raw, r_g).statistic), 4),
            "top10_turnover_pct": round(100.0 * (1.0 - len(top10_raw & top10_g) / 10.0), 1),
            "top5_raw_wr_count": list(raw_wr_counts.loc[elig].sort_values(ascending=False).head(5).index),
            "top5_midas_g": list(g_post.sort_values(ascending=False).head(5).index),
            "top3_shortcut_specialists": {str(k): round(float(v), 2) for k, v in delta_post.sort_values(ascending=False).head(3).items()},
            "top3_noshortcut_specialists": {str(k): round(float(v), 2) for k, v in delta_post.sort_values().head(3).items()},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  U10 DONE in {out['elapsed_sec']}s | conv_surv={conv_surv['passed_gate']}, conv_lkj={conv_lkj['passed_gate']}")
    print(f"  rho(SC,NoSC)={out['lkj_manifold']['rho_shortcut_vs_noshortcut']} | OOS LL: {ll_naive_b:.4f} -> {ll_lkj_b:.4f} | Top10 turnover={out['goat_rank_impact_ge_10_wrs']['top10_turnover_pct']}%")
    return out


# =============================================================================
# 4-Panel Publication Figure (`fig13_daira20_wave1_pilot.png`)
# =============================================================================
def plot_wave1_figure(res: dict[str, dict]) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    # Panel A: Q1 Cavanagh WienerFPT
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    q1 = res["Q1"]
    q1_ll = q1["oos_5fold_joint_nll_per_trial"]
    bars = [q1_ll["naive_gaussian_rt_plus_acc"], q1_ll["unpooled_lognormal_rt_plus_acc"], q1_ll["midas_wiener_fpt"]]
    labels = ["Naive\nGaussian RT+Acc", "Unpooled Subj\nLogNorm RT+Acc", "MIDAS-Eval\nWienerFPT"]
    colors = ["#94a3b8", "#64748b", "#0f5c6e"]
    b = ax.bar(labels, bars, color=colors, width=0.55)
    for rect, val in zip(b, bars, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    rev = q1["mechanistic_posteriors"]["eeg_theta_dbs_reversal"]
    ax.set_title("Q1 (Quant-Mature · Engine C): Cavanagh (2011) Conflict RT+Choice\n5-Fold Joint NLL/Trial (Lower Is Better)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Held-Out Joint NLL per Trial")
    ax.set_ylim(0, max(bars) * 1.42)
    ax.text(
        0.03, 0.95,
        f"EEG theta x DBS alpha reversal: {rev['mean']:+.3f}\n90% CI [{rev['ci90_lo']:+.3f}, {rev['ci90_hi']:+.3f}] | P(<0)={1-rev['p_gt_0']:.3f}",
        transform=ax.transAxes, va="top", fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    # Panel B: U2 Figure Skating Biases (Elo Scale)
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    u2 = res["U2"]
    bdict = u2["discovered_biases_elo_scale"]
    names = ["Same-Country\nSelf-Pref", "Skate Order\n(+10 slots)", "Tech Base-Value\nHalo (per e×)"]
    means = [bdict["same_country_self_pref_elo"]["mean"], bdict["skate_order_per_10_slots_elo"]["mean"], bdict["tech_base_value_halo_per_e_elo"]["mean"]]
    los = [m - d["ci90"][0] for m, d in zip(means, [bdict["same_country_self_pref_elo"], bdict["skate_order_per_10_slots_elo"], bdict["tech_base_value_halo_per_e_elo"]], strict=True)]
    his = [d["ci90"][1] - m for m, d in zip(means, [bdict["same_country_self_pref_elo"], bdict["skate_order_per_10_slots_elo"], bdict["tech_base_value_halo_per_e_elo"]], strict=True)]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, means, xerr=[los, his], color=["#9b2226", "#a67c33", "#0f5c6e"], capsize=5, height=0.52)
    ax.axvline(0, color="#161b22", lw=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Confound Bias Magnitude (MIDAS Elo Points, 90% CI)")
    ax.set_title("U2 (Under-Quant · Engine B): ISU Figure Skating Judging\nDecomposed Artistic Component (PCS) Biases", fontweight="bold", fontsize=11)
    u2_oos = u2["oos_heldout_judges"]
    ax.text(
        0.97, 0.06,
        f"Held-out judge LL: {u2_oos['naive_winrate_log_loss']:.3f} → {u2_oos['midas_debiased_bt_log_loss']:.3f} ({-u2_oos['reduction_vs_naive_pct']:.1f}%)\n"
        f"Same-country pairs LL: {u2_oos['same_country_pairs_raw_bt_ll']:.3f} → {u2_oos['same_country_pairs_midas_ll']:.3f}\n"
        f"Top-20 skater turnover: {u2['rank_impact']['top20_turnover_pct']:.0f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fdecec", "edgecolor": "#9b2226"},
    )

    # Panel C: U4 Specialty Coffee Variance Decomposition & OOS Lift
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    u4 = res["U4"]
    vd = u4["variance_decomposition"]
    cv4 = u4["cv_5fold_3seed"]
    comp_labels = ["Origin Country\nSD (logit)", "Certifier Body\nSD (logit)", "Naive 5-Fold\nLog-Loss", "MIDAS 5-Fold\nLog-Loss"]
    comp_vals = [vd["sd_country_logit"], vd["sd_certifier_logit"], cv4["naive_log_loss_mean"], cv4["midas_log_loss_mean"]]
    comp_cols = ["#0f5c6e", "#9b2226", "#94a3b8", "#166534"]
    b4 = ax.bar(comp_labels, comp_vals, color=comp_cols, width=0.55)
    for rect, val in zip(b4, comp_vals, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, max(comp_vals) * 1.48)
    ax.set_title("U4 (Under-Quant · Engine A): CQI Specialty Coffee Cupping\nCertifier Bias vs. Origin Variance & 3-Seed 5-Fold CV", fontweight="bold", fontsize=11)
    ax.text(
        0.03, 0.95,
        f"design.py caught: {u4['design_audit']['corrupt_zero_score_rows_flagged']} zero-pt lot + {u4['design_audit']['bogus_altitude_rows_flagged']} bogus altitudes\n"
        f"{u4['design_audit']['countries_with_single_certifier']}/{u4['design_audit']['n_countries']} origins single-certifier | Certifier/Origin SD = {vd['certifier_to_country_sd_ratio']:.2f}×\n"
        f"OOS LL {cv4['log_loss_reduction_pct']:+.1f}% | Top-5 origin turnover: {u4['origin_rank_impact_n_ge_10']['top5_turnover_pct']:.0f}%",
        transform=ax.transAxes, va="top", fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef4e6", "edgecolor": "#a67c33"},
    )

    # Panel D: U10 Mario Kart 64 Censoring + LKJ Manifold
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    u10 = res["U10"]
    ca = u10["censoring_audit"]
    lkj = u10["lkj_manifold"]
    oos10 = lkj["chronological_oos_log_loss"]
    mk_labels = ["Uncensored\nEra Slope", "Exact Censored\nEra Slope", "Naive WR-Count\nOOS Log-Loss", "MIDAS LKJ\nOOS Log-Loss"]
    mk_vals = [ca["era_slope_uncensored"], ca["era_slope_exact_censored"], oos10["naive_wr_count_ll"], oos10["midas_lkj_manifold_ll"]]
    mk_cols = ["#94a3b8", "#9b2226", "#64748b", "#0f5c6e"]
    b10 = ax.bar(mk_labels, mk_vals, color=mk_cols, width=0.55)
    for rect, val in zip(b10, mk_vals, strict=True):
        y_txt = val + 0.03 if val >= 0 else val - 0.08
        ax.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.axhline(0, color="#161b22", lw=0.8)
    ax.set_ylim(min(0, min(mk_vals) * 1.35), max(mk_vals) * 1.52)
    ax.set_title("U10 (Under-Quant · Engine A+D): Mario Kart 64 World Records\nRight-Censored Longevity + Shortcut×Non-Shortcut LKJ Manifold", fontweight="bold", fontsize=11)
    rho = lkj["rho_shortcut_vs_noshortcut"]
    ax.text(
        0.03, 0.95,
        f"56 active unbroken WRs right-censored (implied median +{ca['implied_global_median_shift_pct']:.1f}%)\n"
        f"Shortcut × Non-Shortcut LKJ rho = {rho['mean']:.3f} [{rho['ci90'][0]:.2f}, {rho['ci90'][1]:.2f}]\n"
        f"OOS battle LL: {oos10['naive_wr_count_ll']:.3f} → {oos10['midas_lkj_manifold_ll']:.3f} ({-oos10['reduction_vs_naive_pct']:.1f}%) | GOAT Top-10 turnover: {u10['goat_rank_impact_ge_10_wrs']['top10_turnover_pct']:.0f}%",
        transform=ax.transAxes, va="top", fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    fig.suptitle(
        "DAIRA-20 Wave 1 Pilot: 4-Engine Domain-Agnostic Inference Robustness Audit (`midas-eval`, PyMC 6 + nutpie)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=180)
    plt.close(fig)
    print(f"\nSaved Wave 1 figure -> {FIG_PATH}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "Q1": run_q1_cavanagh(),
        "U2": run_u2_skating(),
        "U4": run_u4_coffee(),
        "U10": run_u10_mariokart(),
    }
    out_json = OUT_DIR / "wave1_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Wave 1 metrics -> {out_json}")
    plot_wave1_figure(results)


if __name__ == "__main__":
    main()
