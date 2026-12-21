"""Empirical Wiener Diffusion Modeling of LLM Reasoning Traces (Qwen3-14B GRPO on MATH-500).

Dataset (Apache-2.0, fetched locally into gitignored `data/raw/reasoning_ddm/`):
    `ReasoningRegisters/qwen14b-math500-eval-rollouts`
    - 500 MATH-500 problems x 8 rollouts x 2 arms (`vanilla`, `cue` = " Alright," prefill)
      x 4 GRPO checkpoints (`step 0, 50, 150, 300`) = 32,000 total rollouts.
    - Primary decision set: `finish_reason == "stop"` and `committed == True` (30,414 trials).
    - Right-censored set: `finish_reason == "length"` at 8,192 tokens (1,265 trials, 96.4%
      uncommitted) -- held out completely from model fitting and used as a ZERO-TUNING
      out-of-sample survival forecast check!
    - Excluded: `finish_reason == "stop"` and `committed == False` (321 trials, 1.0%).

Explicit Evidential / Decision Boundary Mapping:
    - Stopping time `t`: `output_tokens / 1000.0` (kilotokens).
    - Upper boundary (`1`): `correct == True` (valid committed `\\boxed{}` answer).
    - Lower boundary (`0`): `correct == False` (incorrect committed `\\boxed{}` answer).
    - Drift `delta`: net rate of evidence accumulation toward the valid derivation per ktok.
    - Boundary separation `alpha`: internal verification / commit threshold before stopping.
    - Starting bias `beta`: pre-evidence inclination toward correct vs. hasty-wrong exit.
    - Non-decision time `tau`: minimum boilerplate / restating / formatting token floor.

Competing 4-Rung Model Ladder (evaluated on identical held-out 2/8 rollout split = 7,590 trials):
    - M0a: Decoupled Null (hierarchical logistic accuracy + independent shifted log-normal tokens)
    - M0b: Outcome-Conditioned Shifted Log-Normal (adds explicit `gamma * y` token shift)
    - M1 : Flat Constant-Drift Wiener DDM (40 cells by arm x step x level; NO problem drift u_i)
    - M2 : Hierarchical Problem-Drift Wiener DDM ("Funny Hat": `u_i ~ Normal(0, sigma_u)` +
           optional Ratcliff-Tuerlinckx uniform lapse mixture `lapse_prob = 0.01`)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import logsumexp

from midas_eval.models.fast_wiener_op import _wiener_uq_logp_and_grads_numba
from midas_eval.models.wiener_fpt import add_wiener_fpt_likelihood, compress_wiener_design
from midas_eval.palette import (
    AQUA_DARK,
    INK_BLACK,
    LAV_MID,
    ORANGE_GOLD,
    ORANGE_WILL,
    SLATE,
    TEAL_DEEP,
    TEAL_MID,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_PQ = ROOT / "data" / "raw" / "reasoning_ddm" / "qwen14b_math500_grpo_trials.parquet"
OUT_DIR = ROOT / "outputs" / "reasoning_ddm"
FIG_DIR = OUT_DIR / "figures"

CONDS: list[tuple[str, int]] = [
    ("vanilla", 0),
    ("vanilla", 50),
    ("vanilla", 150),
    ("vanilla", 300),
    ("cue", 0),
    ("cue", 50),
    ("cue", 150),
    ("cue", 300),
]
COND_LABELS = [f"{a[:3]}@{s}" for a, s in CONDS]
T_CAP = 8.192
LAPSE_PROB = 0.01
LAPSE_T_MAX = T_CAP


def _wiener_trial_logpdf_vec(
    rt: np.ndarray,
    resp_upper: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    *,
    k_small: int = 4,
    k_large: int = 6,
    lapse_prob: float = 0.0,
    lapse_t_max: float = T_CAP,
) -> np.ndarray:
    """Vectorized trial-level Navarro-Fuss log-density (exact match to fast_wiener_op)."""
    n = len(rt)
    out = np.empty(n, dtype=np.float64)
    # Reuse the exact Numba kernel on 1-trial UQ cells for bit-identical likelihood scoring.
    idx0 = np.zeros(1, dtype=np.int64)
    for i in range(n):
        lp, *_ = _wiener_uq_logp_and_grads_numba(
            np.array([alpha[i]], dtype=np.float64),
            np.array([beta[i]], dtype=np.float64),
            np.array([tau[i]], dtype=np.float64),
            np.array([delta[i]], dtype=np.float64),
            np.array([rt[i]], dtype=np.float64),
            np.array([resp_upper[i]], dtype=bool),
            idx0,
            k_small=k_small,
            k_large=k_large,
            lapse_prob=lapse_prob,
            lapse_rt_max=lapse_t_max,
        )
        out[i] = lp
    return out


def _simulate_wiener_batch(
    rng: np.random.Generator,
    alpha: np.ndarray,
    beta: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    *,
    dt: float = 0.005,
    max_t: float = T_CAP,
    lapse_prob: float = 0.0,
    chunk_steps: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized Euler-Maruyama first-passage simulator for PPC & truncation checks.

    Returns (rt, upper_choice, censored_at_cap).
    """
    n = len(alpha)
    rt = np.full(n, max_t, dtype=np.float64)
    choice = np.zeros(n, dtype=np.int8)
    censored = np.ones(n, dtype=bool)

    if lapse_prob > 0.0:
        is_lapse = rng.random(n) < lapse_prob
        if np.any(is_lapse):
            nl = int(is_lapse.sum())
            rt[is_lapse] = rng.uniform(0.005, max_t, size=nl)
            choice[is_lapse] = rng.integers(0, 2, size=nl).astype(np.int8)
            censored[is_lapse] = False
        active = np.flatnonzero(~is_lapse)
    else:
        active = np.arange(n)

    if len(active) == 0:
        return rt, choice, censored

    # Handle trials whose tau already exceeds max_t (rare edge case)
    x = beta[active] * alpha[active]
    t_elapsed = np.zeros(len(active), dtype=np.float64)
    remaining = max_t - tau[active]
    bad = remaining <= 0.0
    if np.any(bad):
        active = active[~bad]
        x = x[~bad]
        t_elapsed = t_elapsed[~bad]
        remaining = remaining[~bad]

    sqrt_dt = math.sqrt(dt)
    max_steps = int(math.ceil(max_t / dt))
    steps_done = 0

    while len(active) > 0 and steps_done < max_steps:
        m = min(chunk_steps, max_steps - steps_done)
        d = delta[active][:, None]
        a = alpha[active]
        noise = rng.standard_normal((len(active), m)) * sqrt_dt
        paths = x[:, None] + np.cumsum(d * dt + noise, axis=1)

        hit_u = paths >= a[:, None]
        hit_l = paths <= 0.0
        any_u = hit_u.any(axis=1)
        any_l = hit_l.any(axis=1)
        idx_u = np.where(any_u, hit_u.argmax(axis=1), m + 1)
        idx_l = np.where(any_l, hit_l.argmax(axis=1), m + 1)

        done_now = (idx_u < m) | (idx_l < m)
        if np.any(done_now):
            hit_idx = np.minimum(idx_u[done_now], idx_l[done_now])
            hit_t = tau[active[done_now]] + t_elapsed[done_now] + (hit_idx + 1) * dt
            within_cap = hit_t <= max_t
            act_done = active[done_now]
            win_u = idx_u[done_now] <= idx_l[done_now]

            keep = act_done[within_cap]
            rt[keep] = hit_t[within_cap]
            choice[keep] = win_u[within_cap].astype(np.int8)
            censored[keep] = False

            # Past-cap hits stay censored=True, rt=max_t
            still = ~done_now
            active = active[still]
            x = paths[still, -1]
            t_elapsed = t_elapsed[still] + m * dt
            remaining = remaining[still] - m * dt
        else:
            x = paths[:, -1]
            t_elapsed = t_elapsed + m * dt
            remaining = remaining - m * dt

        still_time = remaining > 0.0
        if not np.all(still_time):
            active = active[still_time]
            x = x[still_time]
            t_elapsed = t_elapsed[still_time]
            remaining = remaining[still_time]
        steps_done += m

    return rt, choice, censored


def _load_and_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    df = pd.read_parquet(RAW_PQ)
    cond_map = {k: i for i, k in enumerate(CONDS)}
    df["cond_id"] = [cond_map[(a, int(s))] for a, s in zip(df["arm"], df["step"])]
    df["t_k"] = df["output_tokens"].astype(np.float64) / 1000.0
    df["y"] = df["correct"].astype(int)
    df["level_idx"] = df["level"].astype(int) - 1

    prob_keys = sorted(df["problem_key"].unique())
    prob_map = {k: i for i, k in enumerate(prob_keys)}
    df["prob_id"] = df["problem_key"].map(prob_map).astype(int)

    trunc_df = df[df["finish_reason"] == "length"].copy()
    uncomm_stop_df = df[(df["finish_reason"] == "stop") & (~df["committed"])].copy()
    dec = df[(df["finish_reason"] == "stop") & (df["committed"])].copy().reset_index(drop=True)

    # Deterministic rollout holdout: rollouts 0..5 = train, 6..7 = test (same across all problems/arms/steps!)
    train = dec[dec["rollout_index"] < 6].copy().reset_index(drop=True)
    test = dec[dec["rollout_index"] >= 6].copy().reset_index(drop=True)

    meta = {
        "n_total": int(len(df)),
        "n_decided_committed": int(len(dec)),
        "n_truncated": int(len(trunc_df)),
        "n_stopped_uncommitted": int(len(uncomm_stop_df)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_problems": len(prob_keys),
        "n_conds": len(CONDS),
        "trunc_rate_by_cond": (
            df.assign(is_trunc=(df["finish_reason"] == "length").astype(int))
            .groupby("cond_id")["is_trunc"]
            .mean()
            .to_dict()
        ),
    }
    return train, test, df, meta


def _heldout_metrics(test: pd.DataFrame, lp_draws_mean: np.ndarray, *, label: str) -> dict[str, Any]:
    return {
        "model": label,
        "test_n": int(len(test)),
        "test_total_loglik": float(np.sum(lp_draws_mean)),
        "test_mean_loglik": float(np.mean(lp_draws_mean)),
        "test_nll_per_trial": float(-np.mean(lp_draws_mean)),
    }


def fit_m0_lognormal(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    condition_on_outcome: bool,
    draws: int = 400,
    tune: int = 400,
    chains: int = 4,
    seed: int = 20261220,
) -> tuple[az.InferenceData, dict[str, Any], np.ndarray]:
    """Fit decoupled logistic accuracy + shifted log-normal tokens (M0a or outcome-conditioned M0b)."""
    n_cond = len(CONDS)
    n_prob = int(max(train["prob_id"].max(), test["prob_id"].max()) + 1)

    c_tr = train["cond_id"].to_numpy()
    p_tr = train["prob_id"].to_numpy()
    y_tr = train["y"].to_numpy(dtype=np.float64)
    t_tr = train["t_k"].to_numpy(dtype=np.float64)
    # Fixed safe shift slightly below cell minimum (matches classical shifted lognormal floor)
    min_t_cond = np.array([train[train["cond_id"] == c]["t_k"].min() for c in range(n_cond)])
    shift_cond = np.minimum(0.002, 0.5 * min_t_cond)
    logt_tr = np.log(np.maximum(t_tr - shift_cond[c_tr], 1e-4))

    label = "M0b_CondLogNorm" if condition_on_outcome else "M0a_DecoupledLogNorm"
    t0 = time.perf_counter()

    with pm.Model():
        # Accuracy submodel
        mu_acc = pm.Normal("mu_acc", 1.5, 1.5, shape=n_cond)
        sd_acc_p = pm.HalfNormal("sd_acc_p", 1.5)
        z_acc_p = pm.Normal("z_acc_p", 0.0, 1.0, shape=n_prob)
        u_acc_p = pm.Deterministic("u_acc_p", sd_acc_p * (z_acc_p - pt.mean(z_acc_p)))
        logit_p = mu_acc[c_tr] + u_acc_p[p_tr]
        pm.Bernoulli("y_obs", logit_p=logit_p, observed=y_tr)

        # Token submodel (shifted log-normal)
        mu_t = pm.Normal("mu_t", 0.0, 1.0, shape=n_cond)
        sd_t_p = pm.HalfNormal("sd_t_p", 0.8)
        z_t_p = pm.Normal("z_t_p", 0.0, 1.0, shape=n_prob)
        u_t_p = pm.Deterministic("u_t_p", sd_t_p * (z_t_p - pt.mean(z_t_p)))
        sigma_t = pm.HalfNormal("sigma_t", 0.8, shape=n_cond)
        eta_t = mu_t[c_tr] + u_t_p[p_tr]
        if condition_on_outcome:
            gamma_y = pm.Normal("gamma_y", 0.0, 0.8, shape=n_cond)
            eta_t = eta_t + gamma_y[c_tr] * (y_tr - 0.5)
        pm.Normal("logt_obs", mu=eta_t, sigma=sigma_t[c_tr], observed=logt_tr)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler="nutpie",
            random_seed=seed,
            progressbar=False,
            target_accept=0.90,
        )

    elapsed = time.perf_counter() - t0
    n_div = int(idata.sample_stats["diverging"].values.sum())
    az_s = az.summary(idata, var_names=["mu_acc", "mu_t", "sigma_t", "sd_acc_p", "sd_t_p"])
    rhat = float(az_s["r_hat"].max())
    min_ess = float(az_s["ess_bulk"].min())

    # Evaluate exact held-out joint log-likelihood (posterior mean across 200 draws)
    rng = np.random.default_rng(seed + 1)
    # Check exact posterior column names across ArviZ 1.x / xarray DataTree
    post = idata.posterior
    n_tot_draws = post.sizes["chain"] * post.sizes["draw"]
    sel = rng.choice(n_tot_draws, size=min(200, n_tot_draws), replace=False)

    mu_acc_d = post["mu_acc"].values.reshape(n_tot_draws, -1)[sel]
    u_acc_d = post["u_acc_p"].values.reshape(n_tot_draws, -1)[sel]
    mu_t_d = post["mu_t"].values.reshape(n_tot_draws, -1)[sel]
    u_t_d = post["u_t_p"].values.reshape(n_tot_draws, -1)[sel]
    sig_t_d = post["sigma_t"].values.reshape(n_tot_draws, -1)[sel]
    gam_d = post["gamma_y"].values.reshape(n_tot_draws, -1)[sel] if condition_on_outcome else None

    c_te = test["cond_id"].to_numpy()
    p_te = test["prob_id"].to_numpy()
    y_te = test["y"].to_numpy(dtype=np.float64)
    t_te = test["t_k"].to_numpy(dtype=np.float64)
    dt_te = np.maximum(t_te - shift_cond[c_te], 1e-4)
    logt_te = np.log(dt_te)

    # Vectorized log-lik matrix: (S, N_test)
    lp_y = y_te[None, :] * (mu_acc_d[:, c_te] + u_acc_d[:, p_te]) - np.logaddexp(
        0.0, mu_acc_d[:, c_te] + u_acc_d[:, p_te]
    )
    eta_te = mu_t_d[:, c_te] + u_t_d[:, p_te]
    if gam_d is not None:
        eta_te = eta_te + gam_d[:, c_te] * (y_te[None, :] - 0.5)
    sig_te = sig_t_d[:, c_te]
    lp_t = (
        -0.5 * np.log(2.0 * np.pi)
        - np.log(sig_te)
        - logt_te[None, :]
        - 0.5 * ((logt_te[None, :] - eta_te) / sig_te) ** 2
    )
    lp_joint = lp_y + lp_t
    # Posterior predictive pointwise log-density (exact log-mean-exp across posterior draws)
    lppd_i = logsumexp(lp_joint, axis=0) - np.log(len(sel))
    metrics = _heldout_metrics(test, lppd_i, label=label)
    metrics.update({"elapsed_sec": round(elapsed, 2), "divergences": n_div, "max_rhat": round(rhat, 4), "min_ess_bulk": round(min_ess, 1)})
    return idata, metrics, lppd_i


def fit_wiener_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    hierarchical_problem_drift: bool,
    lapse_prob: float,
    draws: int = 400,
    tune: int = 400,
    chains: int = 4,
    seed: int = 20261220,
) -> tuple[az.InferenceData, dict[str, Any], np.ndarray, dict[str, Any]]:
    """Fit M1 (flat level-drift) or M2 (hierarchical problem-drift + optional lapse) Wiener DDM."""
    n_cond = len(CONDS)
    n_prob = int(max(train["prob_id"].max(), test["prob_id"].max()) + 1)

    if hierarchical_problem_drift:
        label = "M2_HierWiener_Lapse" if lapse_prob > 0 else "M2_HierWiener_Pure"
        uq = compress_wiener_design(
            train, ["cond_id", "prob_id"], rt_col="t_k", response_col="y"
        )
    else:
        label = "M1_FlatWiener_Lapse" if lapse_prob > 0 else "M1_FlatWiener_Pure"
        uq = compress_wiener_design(
            train, ["cond_id", "level_idx"], rt_col="t_k", response_col="y"
        )

    c_uq = uq.uq_table["cond_id"].to_numpy(dtype=np.int64)
    if hierarchical_problem_drift:
        p_uq = uq.uq_table["prob_id"].to_numpy(dtype=np.int64)
        min_t_cond = np.array([train[train["cond_id"] == c]["t_k"].min() for c in range(n_cond)])
        q01_t_cond = np.array([train[train["cond_id"] == c]["t_k"].quantile(0.01) for c in range(n_cond)])
        tau_cap = (0.95 * q01_t_cond) if lapse_prob > 0 else (0.97 * min_t_cond)
        tau_floor = np.minimum(0.002, 0.25 * tau_cap)
    else:
        lv_uq = uq.uq_table["level_idx"].to_numpy(dtype=np.int64)
        min_t_cond = np.array([train[train["cond_id"] == c]["t_k"].min() for c in range(n_cond)])
        q01_t_cond = np.array([train[train["cond_id"] == c]["t_k"].quantile(0.01) for c in range(n_cond)])
        tau_cap = (0.95 * q01_t_cond) if lapse_prob > 0 else (0.97 * min_t_cond)
        tau_floor = np.minimum(0.002, 0.25 * tau_cap)

    t0 = time.perf_counter()
    with pm.Model():
        # Per (arm, step) mechanistic parameters
        log_alpha = pm.Normal("log_alpha", 0.5, 0.7, shape=n_cond)
        alpha_cond = pm.Deterministic("alpha", pt.exp(log_alpha))
        logit_beta = pm.Normal("logit_beta", 0.0, 0.8, shape=n_cond)
        beta_cond = pm.Deterministic("beta", pm.math.sigmoid(logit_beta))
        eta_tau = pm.Normal("eta_tau", 0.0, 1.2, shape=n_cond)
        tau_cond = pm.Deterministic("tau", tau_floor + (tau_cap - tau_floor) * pm.math.sigmoid(eta_tau))
        delta_cond = pm.Normal("delta", 1.0, 1.2, shape=n_cond)

        alpha_uq = alpha_cond[c_uq]
        beta_uq = beta_cond[c_uq]
        tau_uq = tau_cond[c_uq]

        if hierarchical_problem_drift:
            sd_prob_delta = pm.HalfNormal("sd_prob_delta", 1.0)
            z_prob = pm.Normal("z_prob", 0.0, 1.0, shape=n_prob)
            u_prob = pm.Deterministic("u_prob", sd_prob_delta * (z_prob - pt.mean(z_prob)))
            delta_uq = delta_cond[c_uq] + u_prob[p_uq]
        else:
            sd_lvl = pm.HalfNormal("sd_lvl", 1.0)
            z_lvl = pm.Normal("z_lvl", 0.0, 1.0, shape=5)
            u_lvl = pm.Deterministic("u_lvl", sd_lvl * (z_lvl - pt.mean(z_lvl)))
            delta_uq = delta_cond[c_uq] + u_lvl[lv_uq]

        add_wiener_fpt_likelihood(
            "wiener_lik",
            alpha_uq=alpha_uq,
            beta_uq=beta_uq,
            tau_uq=tau_uq,
            delta_uq=delta_uq,
            design=uq,
            k_small=4,
            k_large=6,
            lapse_prob=lapse_prob,
            lapse_rt_max=LAPSE_T_MAX,
        )

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler="nutpie",
            random_seed=seed,
            progressbar=False,
            target_accept=0.90,
        )

    elapsed = time.perf_counter() - t0
    n_div = int(idata.sample_stats["diverging"].values.sum())
    core_vars = ["alpha", "beta", "tau", "delta"] + (["sd_prob_delta"] if hierarchical_problem_drift else ["sd_lvl"])
    az_sum = az.summary(idata, var_names=core_vars)
    max_rhat = float(az_sum["r_hat"].max())
    min_ess = float(az_sum["ess_bulk"].min())

    # Exact held-out joint log-predictive density (lppd across 120 posterior draws)
    rng = np.random.default_rng(seed + 10)
    # Check exact posterior column names across ArviZ 1.x / xarray DataTree
    post = idata.posterior
    n_tot_draws = post.sizes["chain"] * post.sizes["draw"]
    sel = rng.choice(n_tot_draws, size=min(120, n_tot_draws), replace=False)

    a_d = post["alpha"].values.reshape(n_tot_draws, -1)[sel]
    b_d = post["beta"].values.reshape(n_tot_draws, -1)[sel]
    t_d = post["tau"].values.reshape(n_tot_draws, -1)[sel]
    d_d = post["delta"].values.reshape(n_tot_draws, -1)[sel]
    if hierarchical_problem_drift:
        u_d = post["u_prob"].values.reshape(n_tot_draws, -1)[sel]
        u_idx_te = test["prob_id"].to_numpy()
    else:
        u_d = post["u_lvl"].values.reshape(n_tot_draws, -1)[sel]
        u_idx_te = test["level_idx"].to_numpy()

    c_te = test["cond_id"].to_numpy()
    rt_te = test["t_k"].to_numpy(dtype=np.float64)
    y_te = test["y"].to_numpy(dtype=bool)

    lp_mat = np.empty((len(sel), len(test)), dtype=np.float64)
    for s_idx in range(len(sel)):
        lp_mat[s_idx] = _wiener_trial_logpdf_vec(
            rt_te,
            y_te,
            a_d[s_idx, c_te],
            b_d[s_idx, c_te],
            t_d[s_idx, c_te],
            d_d[s_idx, c_te] + u_d[s_idx, u_idx_te],
            k_small=4,
            k_large=6,
            lapse_prob=lapse_prob,
            lapse_t_max=LAPSE_T_MAX,
        )

    lppd_i = logsumexp(lp_mat, axis=0) - np.log(len(sel))
    metrics = _heldout_metrics(test, lppd_i, label=label)
    metrics.update(
        {
            "n_uq": int(uq.n_uq),
            "compression_ratio": round(uq.compression_ratio, 2),
            "elapsed_sec": round(elapsed, 2),
            "divergences": n_div,
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess, 1),
        }
    )

    # Posterior parameter table
    param_rows = []
    for ci, (arm, step) in enumerate(CONDS):
        row: dict[str, Any] = {"cond_id": ci, "label": COND_LABELS[ci], "arm": arm, "step": step}
        for pname in ("alpha", "beta", "tau", "delta"):
            arr = post[pname].values[:, :, ci].ravel()
            row[f"{pname}_mean"] = float(np.mean(arr))
            row[f"{pname}_q05"] = float(np.quantile(arr, 0.05))
            row[f"{pname}_q95"] = float(np.quantile(arr, 0.95))
        param_rows.append(row)

    extras: dict[str, Any] = {
        "param_table": param_rows,
        "sd_het_mean": float(post["sd_prob_delta"].values.mean()) if hierarchical_problem_drift else float(post["sd_lvl"].values.mean()),
    }
    return idata, metrics, lppd_i, extras


def run_ppc_and_truncation_check(
    idata: az.InferenceData,
    test: pd.DataFrame,
    full_df: pd.DataFrame,
    *,
    hierarchical_problem_drift: bool,
    lapse_prob: float,
    seed: int = 20261221,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate posterior predictive rollouts (decided PPC + ZERO-TUNING truncation forecast)."""
    rng = np.random.default_rng(seed)
    # Check exact posterior column names across ArviZ 1.x / xarray DataTree
    post = idata.posterior
    n_tot = post.sizes["chain"] * post.sizes["draw"]
    # Draw 5 posterior samples per test row -> 37,950 simulated rollouts (crisp low-MC-noise PPC)
    n_rep = 5
    draw_ids = rng.integers(0, n_tot, size=(n_rep, len(test)))

    a_all = post["alpha"].values.reshape(n_tot, -1)
    b_all = post["beta"].values.reshape(n_tot, -1)
    t_all = post["tau"].values.reshape(n_tot, -1)
    d_all = post["delta"].values.reshape(n_tot, -1)
    u_all = (post["u_prob"] if hierarchical_problem_drift else post["u_lvl"]).values.reshape(n_tot, -1)

    c_te = test["cond_id"].to_numpy()
    u_idx = test["prob_id"].to_numpy() if hierarchical_problem_drift else test["level_idx"].to_numpy()
    p_te = test["problem_key"].to_numpy()

    sim_dfs = []
    for r in range(n_rep):
        di = draw_ids[r]
        rt_s, ch_s, cens_s = _simulate_wiener_batch(
            rng,
            a_all[di, c_te],
            b_all[di, c_te],
            t_all[di, c_te],
            d_all[di, c_te] + u_all[di, u_idx],
            dt=0.005,
            max_t=T_CAP,
            lapse_prob=lapse_prob,
        )
        sim_dfs.append(
            pd.DataFrame(
                {
                    "rep": r,
                    "cond_id": c_te,
                    "problem_key": p_te,
                    "t_k": rt_s,
                    "y": ch_s,
                    "censored": cens_s,
                }
            )
        )
    sim = pd.concat(sim_dfs, ignore_index=True)

    # Compare per-(arm, step) observed vs predicted on decided trials + out-of-sample truncation rate!
    rows = []
    obs_trunc_map = (
        full_df.assign(is_trunc=(full_df["finish_reason"] == "length").astype(int))
        .groupby("cond_id")["is_trunc"]
        .mean()
        .to_dict()
    )
    for ci, (arm, step) in enumerate(CONDS):
        o = test[test["cond_id"] == ci]
        s_all = sim[sim["cond_id"] == ci]
        s_dec = s_all[~s_all["censored"]]
        o_ok = o[o["y"] == 1]["t_k"]
        o_er = o[o["y"] == 0]["t_k"]
        s_ok = s_dec[s_dec["y"] == 1]["t_k"]
        s_er = s_dec[s_dec["y"] == 0]["t_k"]
        rows.append(
            {
                "cond_id": ci,
                "label": COND_LABELS[ci],
                "arm": arm,
                "step": step,
                "obs_acc": float(o["y"].mean()),
                "sim_acc": float(s_dec["y"].mean()),
                "obs_q10": float(o["t_k"].quantile(0.10)),
                "sim_q10": float(s_dec["t_k"].quantile(0.10)),
                "obs_q50": float(o["t_k"].quantile(0.50)),
                "sim_q50": float(s_dec["t_k"].quantile(0.50)),
                "obs_q90": float(o["t_k"].quantile(0.90)),
                "sim_q90": float(s_dec["t_k"].quantile(0.90)),
                "obs_ok_med": float(o_ok.median()) if len(o_ok) else np.nan,
                "sim_ok_med": float(s_ok.median()) if len(s_ok) else np.nan,
                "obs_err_med": float(o_er.median()) if len(o_er) else np.nan,
                "sim_err_med": float(s_er.median()) if len(s_er) else np.nan,
                "obs_err_ok_ratio": float(o_er.median() / o_ok.median()) if len(o_ok) and len(o_er) else np.nan,
                "sim_err_ok_ratio": float(s_er.median() / s_ok.median()) if len(s_ok) and len(s_er) else np.nan,
                "obs_trunc_rate": float(obs_trunc_map[ci]),
                "sim_trunc_rate": float(s_all["censored"].mean()),
            }
        )
    ppc_df = pd.DataFrame(rows)

    # Also build CAF quantile comparison on Level 4-5 vanilla@300 & vanilla@0
    caf_rows = []
    for ci in (0, 3, 4, 7):
        o = test[(test["cond_id"] == ci)].copy()
        s = sim[(sim["cond_id"] == ci) & (~sim["censored"])].copy()
        qs = np.quantile(o["t_k"], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for qi in range(5):
            lo, hi = qs[qi], qs[qi + 1]
            ob = o[(o["t_k"] >= lo) & (o["t_k"] <= hi if qi == 4 else o["t_k"] < hi)]
            sb = s[(s["t_k"] >= lo) & (s["t_k"] <= hi if qi == 4 else s["t_k"] < hi)]
            caf_rows.append(
                {
                    "cond_id": ci,
                    "label": COND_LABELS[ci],
                    "bin": qi + 1,
                    "obs_med_t": float(ob["t_k"].median()) if len(ob) else np.nan,
                    "obs_acc": float(ob["y"].mean()) if len(ob) else np.nan,
                    "sim_acc": float(sb["y"].mean()) if len(sb) else np.nan,
                    "obs_n": int(len(ob)),
                }
            )
    caf_df = pd.DataFrame(caf_rows)
    return ppc_df, caf_df


def make_figures(
    param_df: pd.DataFrame,
    ppc_df: pd.DataFrame,
    caf_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    m1_ppc_df: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": SLATE,
            "axes.labelcolor": INK_BLACK,
            "text.color": INK_BLACK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    # FIGURE 1: 4-Panel Mechanistic Decomposition (GRPO steps 0->300, Vanilla vs " Alright," Cue)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=160)
    steps = [0, 50, 150, 300]
    x = np.arange(len(steps))
    panels = [
        ("alpha", "Boundary Separation α\n(Internal Verify / Commit Threshold)", "kilotokens-scale units"),
        ("delta", "Mean Drift Rate δ\n(Productive Evidence Rate per 1k tok)", "drift / √ktok"),
        ("tau", "Non-Decision Floor τ\n(Boilerplate / Formatting Overhead)", "kilotokens"),
        ("beta", "Starting-Point Bias β\n(Pre-Evidence Lean; 0.5 = Unbiased)", "proportion [0, 1]"),
    ]
    for ax, (pname, title, ylabel) in zip(axes.flat, panels):
        for arm, color, marker, lbl in [
            ("vanilla", TEAL_DEEP, "o", "Vanilla (no prefix)"),
            ("cue", ORANGE_WILL, "s", 'Cue (" Alright," prefill)'),
        ]:
            sub = param_df[param_df["arm"] == arm].sort_values("step")
            y = sub[f"{pname}_mean"].to_numpy()
            lo = sub[f"{pname}_q05"].to_numpy()
            hi = sub[f"{pname}_q95"].to_numpy()
            ax.fill_between(x, lo, hi, color=color, alpha=0.16)
            ax.plot(x, y, color=color, marker=marker, linewidth=2.2, markersize=6.5, label=lbl)
        if pname == "beta":
            ax.axhline(0.5, color=SLATE, linestyle="--", linewidth=1.1, label="Unbiased (0.5)")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Step {s}" for s in steps])
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(
        "What GRPO & a 2-Token Prefill Actually Move Inside Qwen3-14B (MATH-500, n = 30,414 Decided Trials)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Hierarchical Problem-Drift Wiener DDM (M2, fused Numba Navarro-Fuss + Ratcliff 1% lapse, nutpie NUTS). Shaded bands = 90% credible intervals.",
        ha="center",
        fontsize=8.5,
        color=SLATE,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(FIG_DIR / "fig1_grpo_cue_wdm_decomposition.png")
    plt.close(fig)

    # FIGURE 2: Model Comparison + Simpson's Paradox Slow-Error Recovery + Zero-Tuning Truncation Check
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), dpi=160)

    # Panel A: Held-out joint NLL per trial (lower = better)
    ax = axes[0]
    order = comp_df.sort_values("test_nll_per_trial", ascending=True)
    bar_colors = [TEAL_DEEP if "M2" in m else (AQUA_DARK if "M1" in m else (LAV_MID if "M0b" in m else SLATE)) for m in order["model"]]
    y_pos = np.arange(len(order))
    ax.barh(y_pos, order["test_nll_per_trial"], color=bar_colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order["model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Joint NLL / Trial (lower = better)", fontsize=9.5)
    ax.set_title("A. Held-Out Joint (Choice, Tokens)\n7,590 Unseen Rollouts", fontsize=10.5, fontweight="bold")
    for idx, val in enumerate(order["test_nll_per_trial"]):
        ax.text(val + 0.01, idx, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(left=min(0.0, order["test_nll_per_trial"].min() - 0.15), right=order["test_nll_per_trial"].max() + 0.28)
    ax.axvline(0.0, color=SLATE, linewidth=0.8)

    # Panel B: Slow-Error Ratio (err_med / ok_med) — Obs vs M1 (Flat) vs M2 (Hier Problem Drift)
    ax = axes[1]
    xc = np.arange(len(CONDS))
    ax.plot(xc, ppc_df["obs_err_ok_ratio"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed (held-out)")
    ax.plot(xc, m1_ppc_df["sim_err_ok_ratio"], "^--", color=LAV_MID, markersize=6, linewidth=1.6, label="M1 Flat DDM (no u_i)")
    ax.plot(xc, ppc_df["sim_err_ok_ratio"], "o-", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M2 Hier DDM (with u_i)")
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Error / Correct Median Tokens", fontsize=9.5)
    ax.set_title("B. Explaining the Slow-Error Reversal\n(Between-Problem Drift u_i)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    # Panel C: Zero-Tuning Out-of-Sample Truncation Forecast (P(T > 8.192 ktok))
    ax = axes[2]
    ax.plot(xc, 100 * ppc_df["obs_trunc_rate"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed cap hit (8,192 tok)")
    ax.plot(xc, 100 * ppc_df["sim_trunc_rate"], "o-", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M2 zero-tuning forecast")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Truncation Rate (%)", fontsize=9.5)
    ax.set_title("C. Zero-Tuning Ceiling Forecast\n(Model Never Saw Truncated Rows)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    fig.suptitle(
        "Empirical Validation: Competing Baselines, Slow-Error Mechanism & Out-of-Sample Truncation",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig2_model_ladder_slow_errors_truncation.png")
    plt.close(fig)

    # FIGURE 3: Conditional Accuracy Functions (CAFs) — Observed vs M2 PPC
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8), dpi=160, sharex=False, sharey=True)
    for ax, ci, title in zip(
        axes.flat,
        [0, 3, 4, 7],
        ["Vanilla Step 0 (Base)", "Vanilla Step 300 (GRPO)", 'Cue Step 0 (" Alright,")', 'Cue Step 300 (" Alright," + GRPO)'],
    ):
        sub = caf_df[caf_df["cond_id"] == ci].sort_values("bin")
        ax.plot(sub["obs_med_t"], 100 * sub["obs_acc"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed (held-out)")
        ax.plot(sub["obs_med_t"], 100 * sub["sim_acc"], "o--", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M2 Hier DDM PPC")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Median Output Length (kilotokens)", fontsize=9)
        ax.set_ylabel("Accuracy (%)", fontsize=9)
        ax.set_ylim(30, 103)
        ax.grid(True, color="#EAEFF1", linewidth=0.8)
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(
        "Conditional Accuracy Functions (CAFs): Observed vs. M2 Posterior Predictive (Held-Out Rollouts)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_conditional_accuracy_functions.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("1. Loading Qwen3-14B GRPO MATH-500 rollout metadata...")
    train, test, full_df, meta = _load_and_split()
    print(
        f"   total={meta['n_total']} | decided_committed={meta['n_decided_committed']} "
        f"(train={meta['n_train']}, test={meta['n_test']}) | trunc={meta['n_truncated']} | "
        f"uncomm_stop={meta['n_stopped_uncommitted']}"
    )

    print("\n2. Fitting M0a (Decoupled Logistic + Shifted Log-Normal)...")
    _, m0a_met, _ = fit_m0_lognormal(train, test, condition_on_outcome=False, draws=350, tune=350, chains=4)
    print("  ", m0a_met)

    print("\n3. Fitting M0b (Outcome-Conditioned Shifted Log-Normal)...")
    _, m0b_met, _ = fit_m0_lognormal(train, test, condition_on_outcome=True, draws=350, tune=350, chains=4)
    print("  ", m0b_met)

    print("\n4. Fitting M1 (Flat Level-Drift Wiener DDM, 40 UQ cells, lapse=0.01)...")
    id_m1, m1_met, _, _ = fit_wiener_model(
        train, test, hierarchical_problem_drift=False, lapse_prob=LAPSE_PROB, draws=400, tune=400, chains=4
    )
    print("  ", m1_met)

    print("\n5. Fitting M2 (Hierarchical Problem-Drift Wiener DDM, 4,000 UQ cells, lapse=0.01)...")
    id_m2, m2_met, _, m2_extra = fit_wiener_model(
        train, test, hierarchical_problem_drift=True, lapse_prob=LAPSE_PROB, draws=400, tune=400, chains=4
    )
    print("  ", m2_met)

    print("\n6. Fitting M2_pure (Hierarchical Problem-Drift Wiener DDM, NO lapse=0.0)...")
    _, m2p_met, _, _ = fit_wiener_model(
        train, test, hierarchical_problem_drift=True, lapse_prob=0.0, draws=400, tune=400, chains=4
    )
    print("  ", m2p_met)

    comp_df = pd.DataFrame([m0a_met, m0b_met, m1_met, m2p_met, m2_met])
    print("\n=== HELD-OUT MODEL COMPARISON (7,590 Unseen Rollouts, Joint (Choice, Tokens)) ===")
    print(comp_df[["model", "test_nll_per_trial", "test_total_loglik", "divergences", "max_rhat", "elapsed_sec"]].to_string(index=False))

    param_df = pd.DataFrame(m2_extra["param_table"])
    print(f"\n=== M2 POSTERIOR PARAMETER DECOMPOSITION (sd_prob_delta={m2_extra['sd_het_mean']:.3f}) ===")
    print(
        param_df[["label", "alpha_mean", "beta_mean", "tau_mean", "delta_mean"]].to_string(
            index=False, float_format=lambda v: f"{v:6.3f}"
        )
    )

    print("\n7. Running Posterior Predictive Checks & ZERO-TUNING 8,192-Token Truncation Forecast...")
    m2_ppc_df, m2_caf_df = run_ppc_and_truncation_check(
        id_m2, test, full_df, hierarchical_problem_drift=True, lapse_prob=LAPSE_PROB
    )
    m1_ppc_df, _ = run_ppc_and_truncation_check(
        id_m1, test, full_df, hierarchical_problem_drift=False, lapse_prob=LAPSE_PROB
    )

    print("\n=== M2 PPC + ZERO-TUNING TRUNCATION CHECK ===")
    print(
        m2_ppc_df[
            ["label", "obs_acc", "sim_acc", "obs_q50", "sim_q50", "obs_err_ok_ratio", "sim_err_ok_ratio", "obs_trunc_rate", "sim_trunc_rate"]
        ].to_string(index=False, float_format=lambda v: f"{v:6.3f}")
    )

    print("\n=== M2 CAF CHECK (Held-Out Quantiles) ===")
    print(m2_caf_df.to_string(index=False, float_format=lambda v: f"{v:6.3f}"))

    print("\n8. Saving figures & summary JSON...")
    make_figures(param_df, m2_ppc_df, m2_caf_df, comp_df, m1_ppc_df)

    # Key mechanistic contrasts (exact posterior diffs!)
    post = id_m2.posterior
    contrasts = {}
    for name, i_to, i_from in [
        ("cue0_vs_van0", 4, 0),
        ("van300_vs_van0", 3, 0),
        ("van300_vs_cue0", 3, 4),
        ("cue300_vs_cue0", 7, 4),
    ]:
        contrasts[name] = {}
        for pname in ("alpha", "beta", "tau", "delta"):
            diff = (post[pname].values[:, :, i_to] - post[pname].values[:, :, i_from]).ravel()
            contrasts[name][pname] = {
                "mean": round(float(diff.mean()), 4),
                "q05": round(float(np.quantile(diff, 0.05)), 4),
                "q95": round(float(np.quantile(diff, 0.95)), 4),
                "p_gt_0": round(float((diff > 0).mean()), 4),
            }

    summary = {
        "dataset": "ReasoningRegisters/qwen14b-math500-eval-rollouts",
        "license": "apache-2.0",
        "meta": meta,
        "lapse_prob": LAPSE_PROB,
        "model_comparison": comp_df.to_dict(orient="records"),
        "m2_parameters": param_df.to_dict(orient="records"),
        "m2_sd_prob_delta": round(m2_extra["sd_het_mean"], 4),
        "m2_contrasts": contrasts,
        "m2_ppc": m2_ppc_df.to_dict(orient="records"),
        "m1_ppc": m1_ppc_df.to_dict(orient="records"),
        "m2_caf": m2_caf_df.to_dict(orient="records"),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "reasoning_ddm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    param_df.to_csv(OUT_DIR / "m2_parameters.csv", index=False)
    m2_ppc_df.to_csv(OUT_DIR / "m2_ppc.csv", index=False)
    print(f"\nDONE in {summary['total_elapsed_sec']}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
