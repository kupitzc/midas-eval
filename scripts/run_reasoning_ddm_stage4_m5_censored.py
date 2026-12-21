"""Stage 4: Settled M4b_Long + Exact Joint Right-Censored M5 (Qwen3-14B GRPO on MATH-500).

1. `M4b_Long`: Re-runs Stage 3's `M4b_HierTau_Whoopsie` at `tune=1200, draws=900` (4 chains)
   to clear the remaining 6/43 params above R-hat 1.05 and lock down a converged baseline.
2. `M5_Censored`: Adds ALL 927 right-censored `finish_reason == "length"` (exact 8,192-tok)
   training rollouts directly into the joint likelihood via our exact absorbing-boundary
   Wiener survival function `S_W(T_cap | a, b, tau, d)` (`WienerUQLapseCensoredLogpOp`),
   including the 10 hardest `(cond, prob)` cells that timed out 6/6 times in training.

Both models are scored apples-to-apples on ALL 7,925 unseen held-out rollouts (rollout 6-7):
  - 7,587 committed stops (same benchmark as Stages 1-3)
  -   338 right-censored 8,192-token runs (true out-of-sample truncation log-lik)
  - 7,925 joint total log-lik
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import logsumexp

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_reasoning_ddm_midas import (
    COND_LABELS,
    CONDS,
    LAPSE_T_MAX,
    T_CAP,
    _load_and_split,
)
from run_reasoning_ddm_stage3_whoopsie import (
    _audit_rhat_gt_105,
    _cell_second_min_rt,
    _plot_worst_traces,
    _score_heldout_lapse_vec,
)

from midas_eval.models.fast_wiener_op import (
    WienerUQLapseCensoredLogpOp,
    WienerUQLapseLogpOp,
    _wiener_log_sf_and_grads_scalar,
)
from midas_eval.models.wiener_fpt import compress_wiener_design
from midas_eval.palette import (
    INK_BLACK,
    LAV_MID,
    ORANGE_WILL,
    SLATE,
    TEAL_DEEP,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE1_DIR = ROOT / "outputs" / "reasoning_ddm"
OUT_DIR = STAGE1_DIR / "stage4"
FIG_DIR = OUT_DIR / "figures"


def _save_posterior_npz(idata: az.InferenceData, path: Path) -> None:
    payload = {k: v.values for k, v in idata.posterior.data_vars.items()}
    np.savez_compressed(path, **payload)


def _score_heldout_cens_vec(
    a: np.ndarray,
    b: np.ndarray,
    tau: np.ndarray,
    d: np.ndarray,
    eps: np.ndarray,
    t_cap: float = T_CAP,
) -> np.ndarray:
    """Return log((1 - eps) * S_W(t_cap | a, b, tau, d)) per held-out censored trial."""
    n = len(a)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        ok, lsf, *_ = _wiener_log_sf_and_grads_scalar(t_cap, float(a[i]), float(b[i]), float(tau[i]), float(d[i]))
        if not ok or eps[i] <= 0.0 or eps[i] >= 1.0:
            out[i] = -np.inf
        else:
            out[i] = math.log(1.0 - float(eps[i])) + lsf
    return out


def _build_joint_design(
    train_stop: pd.DataFrame,
    train_cens: pd.DataFrame,
) -> dict:
    """Build union UQ cell table over BOTH committed stop cells and right-censored cells."""
    uq_stop = compress_wiener_design(train_stop, ["cond_id", "prob_id"], rt_col="t_k", response_col="y")
    s_ref = _cell_second_min_rt(train_stop, uq_stop.uq_table)

    # Condition-level median 2nd-min RT serves as clean fallback anchor for the 10 censored-only cells
    stop_df = uq_stop.uq_table[["cond_id", "prob_id"]].copy()
    stop_df["tau_ref"] = s_ref
    cond_med_ref = stop_df.groupby("cond_id")["tau_ref"].median().to_dict()

    key_to_idx: dict[tuple[int, int], int] = {
        (int(c), int(p)): i for i, (c, p) in enumerate(zip(stop_df["cond_id"], stop_df["prob_id"]))
    }
    c_list = [int(c) for c in stop_df["cond_id"]]
    p_list = [int(p) for p in stop_df["prob_id"]]
    ref_list = [float(x) for x in s_ref]

    cens_grp = train_cens.groupby(["cond_id", "prob_id"]).size().reset_index(name="cnt")
    cens_idx_list: list[int] = []
    cens_cnt_list: list[float] = []
    n_only_cens = 0
    for c_raw, p_raw, cnt_raw in zip(cens_grp["cond_id"], cens_grp["prob_id"], cens_grp["cnt"]):
        ck = (int(c_raw), int(p_raw))
        if ck not in key_to_idx:
            key_to_idx[ck] = len(c_list)
            c_list.append(ck[0])
            p_list.append(ck[1])
            ref_list.append(float(cond_med_ref[ck[0]]))
            n_only_cens += 1
        cens_idx_list.append(key_to_idx[ck])
        cens_cnt_list.append(float(cnt_raw))

    tau_ref_arr = np.asarray(ref_list, dtype=np.float64)
    tau_cap_arr = np.maximum(0.004, 0.95 * tau_ref_arr)
    tau_floor_arr = np.minimum(0.002, 0.25 * tau_cap_arr)

    return {
        "rt_obs": uq_stop.rt_obs,
        "resp_upper": uq_stop.resp_upper,
        "uq_index": uq_stop.uq_index,
        "c_uq": np.asarray(c_list, dtype=np.int64),
        "p_uq": np.asarray(p_list, dtype=np.int64),
        "tau_ref_uq": tau_ref_arr,
        "tau_cap_uq": tau_cap_arr,
        "tau_floor_uq": tau_floor_arr,
        "cens_uq_index": np.asarray(cens_idx_list, dtype=np.int64),
        "cens_count": np.asarray(cens_cnt_list, dtype=np.float64),
        "key_to_cap": {k: float(tau_cap_arr[idx]) for k, idx in key_to_idx.items()},
        "key_to_floor": {k: float(tau_floor_arr[idx]) for k, idx in key_to_idx.items()},
        "cond_med_ref": {int(k): float(v) for k, v in cond_med_ref.items()},
        "n_stop_uq": len(stop_df),
        "n_total_uq": len(c_list),
        "n_cens_uq": len(cens_idx_list),
        "n_only_cens_uq": n_only_cens,
    }


def _evaluate_model_joint(
    idata: az.InferenceData,
    design: dict,
    test_stop: pd.DataFrame,
    test_cens: pd.DataFrame,
    *,
    n_eval_draws: int = 160,
    seed: int = 20261225,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score posterior predictively on ALL 7,925 unseen rollouts (stop + right-censored)."""
    post = idata.posterior
    rng = np.random.default_rng(seed)

    log_a = post["log_alpha"].values.reshape(-1, len(CONDS))
    beta_c = post["beta"].values.reshape(-1, len(CONDS))
    delta_c = post["delta"].values.reshape(-1, len(CONDS))
    mu_eta = post["mu_eta_tau"].values.reshape(-1, len(CONDS))
    lapse_c = post["lapse_cond"].values.reshape(-1, len(CONDS))
    u_a = post["u_alpha_p"].values.reshape(-1, post["u_alpha_p"].shape[-1])
    u_d = post["u_delta_p"].values.reshape(-1, post["u_delta_p"].shape[-1])
    u_t = post["u_tau_p"].values.reshape(-1, post["u_tau_p"].shape[-1])

    n_tot_draws = log_a.shape[0]
    pick = rng.choice(n_tot_draws, size=min(n_eval_draws, n_tot_draws), replace=False)

    def _cell_bounds(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        caps = np.empty(len(df), dtype=np.float64)
        floors = np.empty(len(df), dtype=np.float64)
        for i, (ci, pi) in enumerate(zip(df["cond_id"], df["prob_id"])):
            ck = (int(ci), int(pi))
            if ck in design["key_to_cap"]:
                caps[i] = design["key_to_cap"][ck]
                floors[i] = design["key_to_floor"][ck]
            else:
                c_cap = max(0.004, 0.95 * design["cond_med_ref"][int(ci)])
                caps[i] = c_cap
                floors[i] = min(0.002, 0.25 * c_cap)
        return caps, floors

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    # 1. Stop test log-lik (7,587)
    s_cid = test_stop["cond_id"].to_numpy(dtype=np.int64)
    s_pid = test_stop["prob_id"].to_numpy(dtype=np.int64)
    s_rt = test_stop["t_k"].to_numpy(dtype=np.float64)
    s_resp = test_stop["y"].to_numpy(dtype=np.bool_)
    s_cap, s_flr = _cell_bounds(test_stop)

    ll_stop = np.empty((len(pick), len(test_stop)), dtype=np.float64)
    for k, di in enumerate(pick):
        a = np.exp(log_a[di, s_cid] + u_a[di, s_pid])
        b = beta_c[di, s_cid]
        d = delta_c[di, s_cid] + u_d[di, s_pid]
        tf = _sigmoid(mu_eta[di, s_cid] + u_t[di, s_pid])
        tau = s_flr + (s_cap - s_flr) * tf
        eps = lapse_c[di, s_cid]
        ll_stop[k] = _score_heldout_lapse_vec(s_rt, s_resp, a, b, tau, d, eps)
    lppd_stop = logsumexp(ll_stop, axis=0) - np.log(len(pick))

    # 2. Censored test log-lik (338)
    c_cid = test_cens["cond_id"].to_numpy(dtype=np.int64)
    c_pid = test_cens["prob_id"].to_numpy(dtype=np.int64)
    c_cap, c_flr = _cell_bounds(test_cens)

    ll_cens = np.empty((len(pick), len(test_cens)), dtype=np.float64)
    for k, di in enumerate(pick):
        a = np.exp(log_a[di, c_cid] + u_a[di, c_pid])
        b = beta_c[di, c_cid]
        d = delta_c[di, c_cid] + u_d[di, c_pid]
        tf = _sigmoid(mu_eta[di, c_cid] + u_t[di, c_pid])
        tau = c_flr + (c_cap - c_flr) * tf
        eps = lapse_c[di, c_cid]
        ll_cens[k] = _score_heldout_cens_vec(a, b, tau, d, eps, t_cap=T_CAP)
    lppd_cens = logsumexp(ll_cens, axis=0) - np.log(len(pick))

    # 3. Exact predicted truncation probability P(T > T_cap) on ALL 7,925 test rollouts
    all_test = pd.concat([test_stop.assign(_cens=0), test_cens.assign(_cens=1)], ignore_index=True)
    a_cid = all_test["cond_id"].to_numpy(dtype=np.int64)
    a_pid = all_test["prob_id"].to_numpy(dtype=np.int64)
    a_cap, a_flr = _cell_bounds(all_test)
    p_trunc_acc = np.zeros(len(all_test), dtype=np.float64)
    for di in pick[:80]:
        a = np.exp(log_a[di, a_cid] + u_a[di, a_pid])
        b = beta_c[di, a_cid]
        d = delta_c[di, a_cid] + u_d[di, a_pid]
        tf = _sigmoid(mu_eta[di, a_cid] + u_t[di, a_pid])
        tau = a_flr + (a_cap - a_flr) * tf
        eps = lapse_c[di, a_cid]
        lp_c = _score_heldout_cens_vec(a, b, tau, d, eps, t_cap=T_CAP)
        p_trunc_acc += np.exp(np.clip(lp_c, -700.0, 0.0))
    all_test["pred_trunc"] = p_trunc_acc / min(80, len(pick))

    ppc_cond = (
        all_test.groupby("cond_id")
        .agg(n=("_cens", "size"), obs_trunc=("_cens", "mean"), pred_trunc=("pred_trunc", "mean"))
        .reset_index()
    )
    ppc_cond["label"] = [COND_LABELS[int(c)] for c in ppc_cond["cond_id"]]

    ppc_level = (
        all_test.groupby("level")
        .agg(n=("_cens", "size"), obs_trunc=("_cens", "mean"), pred_trunc=("pred_trunc", "mean"))
        .reset_index()
    )

    metrics = {
        "test_stop_n": int(len(test_stop)),
        "test_stop_total_ll": float(np.sum(lppd_stop)),
        "test_stop_nll_per_trial": float(-np.mean(lppd_stop)),
        "test_stop_n_finite": int(np.isfinite(lppd_stop).sum()),
        "test_cens_n": int(len(test_cens)),
        "test_cens_total_ll": float(np.sum(lppd_cens)),
        "test_cens_nll_per_trial": float(-np.mean(lppd_cens)),
        "test_cens_n_finite": int(np.isfinite(lppd_cens).sum()),
        "test_joint_n": int(len(all_test)),
        "test_joint_total_ll": float(np.sum(lppd_stop) + np.sum(lppd_cens)),
        "test_joint_nll_per_trial": float(-(np.sum(lppd_stop) + np.sum(lppd_cens)) / len(all_test)),
        "obs_trunc_overall": float(all_test["_cens"].mean()),
        "pred_trunc_overall": float(all_test["pred_trunc"].mean()),
    }
    return metrics, ppc_cond, ppc_level


def _param_summary_table(idata: az.InferenceData, design: dict, full_df: pd.DataFrame) -> list[dict]:
    post = idata.posterior
    dec = full_df[(full_df["finish_reason"] == "stop") & (full_df["committed"])].copy()
    pmed = dec.groupby(["cond_id", "problem_key"])["t_k"].median().rename("pmed")
    dec = dec.merge(pmed, on=["cond_id", "problem_key"])
    emp_fast = (dec["t_k"] / dec["pmed"] < 0.35).groupby(dec["cond_id"]).mean().to_dict()

    alpha_s = post["alpha"].values.reshape(-1, len(CONDS))
    beta_s = post["beta"].values.reshape(-1, len(CONDS))
    delta_s = post["delta"].values.reshape(-1, len(CONDS))
    tf_s = post["tau_frac_cond"].values.reshape(-1, len(CONDS))
    lp_s = post["lapse_cond"].values.reshape(-1, len(CONDS))
    tau_uq_med = np.median(post["tau_uq"].values.reshape(-1, post["tau_uq"].shape[-1]), axis=0)
    c_uq = design["c_uq"][: tau_uq_med.shape[0]]

    rows = []
    for ci, (arm, step) in enumerate(CONDS):
        tu = tau_uq_med[c_uq == ci]
        rows.append(
            {
                "cond_id": ci,
                "label": COND_LABELS[ci],
                "arm": arm,
                "step": step,
                "alpha_mean": float(alpha_s[:, ci].mean()),
                "alpha_q05": float(np.quantile(alpha_s[:, ci], 0.05)),
                "alpha_q95": float(np.quantile(alpha_s[:, ci], 0.95)),
                "beta_mean": float(beta_s[:, ci].mean()),
                "delta_mean": float(delta_s[:, ci].mean()),
                "delta_q05": float(np.quantile(delta_s[:, ci], 0.05)),
                "delta_q95": float(np.quantile(delta_s[:, ci], 0.95)),
                "tau_frac_mean": float(tf_s[:, ci].mean()),
                "tau_eff_med_ktok": float(np.median(tu)),
                "lapse_mean": float(lp_s[:, ci].mean()),
                "lapse_q05": float(np.quantile(lp_s[:, ci], 0.05)),
                "lapse_q95": float(np.quantile(lp_s[:, ci], 0.95)),
                "emp_fast_035": float(emp_fast[ci]),
            }
        )
    return rows


def fit_model(
    label: str,
    design: dict,
    *,
    censored: bool,
    n_prob: int,
    draws: int = 900,
    tune: int = 1200,
    chains: int = 4,
    seed: int = 20261226,
) -> tuple[az.InferenceData, dict, pd.DataFrame]:
    n_cond = len(CONDS)
    n_uq_slice = design["n_total_uq"] if censored else design["n_stop_uq"]
    c_uq = design["c_uq"][:n_uq_slice]
    p_uq = design["p_uq"][:n_uq_slice]
    tau_cap_uq = design["tau_cap_uq"][:n_uq_slice]
    tau_floor_uq = design["tau_floor_uq"][:n_uq_slice]

    t0 = time.perf_counter()
    with pm.Model():
        log_alpha = pm.Normal("log_alpha", 1.2, 0.6, shape=n_cond)
        pm.Deterministic("alpha", pt.exp(log_alpha))
        logit_beta = pm.Normal("logit_beta", 0.0, 0.8, shape=n_cond)
        beta_cond = pm.Deterministic("beta", pm.math.sigmoid(logit_beta))
        delta_cond = pm.Normal("delta", 2.0, 1.2, shape=n_cond)

        mu_eta_tau = pm.Normal("mu_eta_tau", 0.0, 1.2, shape=n_cond)
        sd_tau_p = pm.HalfNormal("sd_tau_p", 0.6)
        z_tau_p = pm.Normal("z_tau_p", 0.0, 1.0, shape=n_prob)
        u_tau_p = pm.Deterministic("u_tau_p", sd_tau_p * (z_tau_p - pt.mean(z_tau_p)))
        tau_frac_uq = pm.math.sigmoid(mu_eta_tau[c_uq] + u_tau_p[p_uq])
        tau_uq = pm.Deterministic("tau_uq", tau_floor_uq + (tau_cap_uq - tau_floor_uq) * tau_frac_uq)
        pm.Deterministic("tau_frac_cond", pm.math.sigmoid(mu_eta_tau))

        sd_alpha_p = pm.HalfNormal("sd_alpha_p", 0.5)
        z_alpha_p = pm.Normal("z_alpha_p", 0.0, 1.0, shape=n_prob)
        u_alpha_p = pm.Deterministic("u_alpha_p", sd_alpha_p * (z_alpha_p - pt.mean(z_alpha_p)))

        sd_delta_p = pm.HalfNormal("sd_delta_p", 1.5)
        z_delta_p = pm.Normal("z_delta_p", 0.0, 1.0, shape=n_prob)
        u_delta_p = pm.Deterministic("u_delta_p", sd_delta_p * (z_delta_p - pt.mean(z_delta_p)))

        alpha_uq = pt.exp(log_alpha[c_uq] + u_alpha_p[p_uq])
        beta_uq = beta_cond[c_uq]
        delta_uq = delta_cond[c_uq] + u_delta_p[p_uq]

        logit_lapse = pm.Normal("logit_lapse", -6.5, 1.3, shape=n_cond)
        lapse_cond = pm.Deterministic("lapse_cond", pm.math.sigmoid(logit_lapse))
        lapse_uq = lapse_cond[c_uq]

        if censored:
            op = WienerUQLapseCensoredLogpOp(k_small=4, k_large=6, t_cap=T_CAP)
            pm.Potential(
                "wiener_lik",
                op(
                    alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq,
                    design["rt_obs"], design["resp_upper"], design["uq_index"],
                    design["cens_uq_index"], design["cens_count"],
                ),
            )
        else:
            op = WienerUQLapseLogpOp(k_small=4, k_large=6, lapse_rt_max=LAPSE_T_MAX)
            pm.Potential(
                "wiener_lik",
                op(
                    alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq,
                    design["rt_obs"], design["resp_upper"], design["uq_index"],
                ),
            )

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            nuts_sampler="nutpie",
            initvals={"logit_lapse": np.full(n_cond, -8.5, dtype=np.float64)},
            random_seed=seed,
            progressbar=False,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    core_vars = ["alpha", "beta", "delta", "tau_frac_cond", "lapse_cond", "sd_alpha_p", "sd_delta_p", "sd_tau_p"]
    bad = _audit_rhat_gt_105(idata, core_vars, label)
    summ = az.summary(idata, var_names=core_vars)
    _save_posterior_npz(idata, OUT_DIR / f"{label}_posterior.npz")
    _plot_worst_traces(
        idata,
        core_vars,
        FIG_DIR / f"{label}_worst_traces.png",
        f"{label}: 6 Worst-Mixing Parameters Across {chains} Chains (tune={tune}, draws={draws})",
    )

    diag = {
        "model": label,
        "elapsed_sec": elapsed,
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "divergences": int(idata.sample_stats["diverging"].values.sum()),
        "max_rhat": round(float(summ["r_hat"].max()), 4),
        "min_ess_bulk": round(float(summ["ess_bulk"].min()), 1),
        "n_rhat_gt_105": int(len(bad)),
        "sd_alpha_p": float(idata.posterior["sd_alpha_p"].values.mean()),
        "sd_delta_p": float(idata.posterior["sd_delta_p"].values.mean()),
        "sd_tau_p": float(idata.posterior["sd_tau_p"].values.mean()),
    }
    return idata, diag, bad


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    train_stop, test_stop, full_df, _ = _load_and_split()
    cens_all = full_df[full_df["finish_reason"] == "length"].copy()
    train_cens = cens_all[cens_all["rollout_index"] < 6].copy()
    test_cens = cens_all[cens_all["rollout_index"] >= 6].copy()

    design = _build_joint_design(train_stop, train_cens)
    print(
        f"Design built: train_stop={len(train_stop)} ({design['n_stop_uq']} uq) | "
        f"train_cens={len(train_cens)} ({design['n_cens_uq']} uq, {design['n_only_cens_uq']} cens-only) | "
        f"union_uq={design['n_total_uq']} | test_stop={len(test_stop)} | test_cens={len(test_cens)}"
    )

    n_prob = int(max(design["p_uq"].max(), test_stop["prob_id"].max(), test_cens["prob_id"].max()) + 1)
    print("\n1. Fitting M4b_Long (stop-only, tune=1200, draws=900, 4 chains)...")
    id_m4b, d_m4b, bad_m4b = fit_model("M4b_Long", design, censored=False, n_prob=n_prob, draws=900, tune=1200, chains=4, seed=20261226)
    print("  M4b_Long diag:", d_m4b)

    print("\n2. Fitting M5_Censored (EXACT right-censored joint likelihood, tune=1200, draws=900, 4 chains)...")
    id_m5, d_m5, bad_m5 = fit_model("M5_Censored", design, censored=True, n_prob=n_prob, draws=900, tune=1200, chains=4, seed=20261227)
    print("  M5_Censored diag:", d_m5)

    print("\n3. Evaluating BOTH models apples-to-apples on ALL 7,925 unseen test rollouts...")
    met_m4b, ppc_cond_m4b, ppc_lvl_m4b = _evaluate_model_joint(id_m4b, design, test_stop, test_cens, seed=20261228)
    met_m5, ppc_cond_m5, ppc_lvl_m5 = _evaluate_model_joint(id_m5, design, test_stop, test_cens, seed=20261229)

    comp_rows = [{**d_m4b, **met_m4b}, {**d_m5, **met_m5}]
    comp_df = pd.DataFrame(comp_rows)
    print("\n=== APPLES-TO-APPLES HELD-OUT COMPARISON (7,925 unseen rollouts) ===")
    print(
        comp_df[
            [
                "model", "test_stop_nll_per_trial", "test_stop_total_ll",
                "test_cens_total_ll", "test_joint_total_ll",
                "obs_trunc_overall", "pred_trunc_overall",
                "max_rhat", "min_ess_bulk", "n_rhat_gt_105", "elapsed_sec",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:9.4f}")
    )

    p_m4b = pd.DataFrame(_param_summary_table(id_m4b, design, full_df))
    p_m5 = pd.DataFrame(_param_summary_table(id_m5, design, full_df))
    print("\n=== M5 PARAMETERS (incl. Learned Whoopsie Rate eps) ===")
    print(
        p_m5[["label", "alpha_mean", "beta_mean", "tau_eff_med_ktok", "delta_mean", "lapse_mean", "emp_fast_035"]].to_string(
            index=False, float_format=lambda v: f"{v:7.4f}"
        )
    )

    print("\n=== TRUNCATION PPC BY CONDITION (8,192-tok cap) ===")
    ppc_c = ppc_cond_m5.merge(
        ppc_cond_m4b[["cond_id", "pred_trunc"]].rename(columns={"pred_trunc": "m4b_pred_trunc"}),
        on="cond_id",
    ).rename(columns={"pred_trunc": "m5_pred_trunc"})
    print(ppc_c[["label", "n", "obs_trunc", "m4b_pred_trunc", "m5_pred_trunc"]].to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    print("\n=== TRUNCATION PPC BY MATH-500 LEVEL (8,192-tok cap) ===")
    ppc_l = ppc_lvl_m5.merge(
        ppc_lvl_m4b[["level", "pred_trunc"]].rename(columns={"pred_trunc": "m4b_pred_trunc"}),
        on="level",
    ).rename(columns={"pred_trunc": "m5_pred_trunc"})
    print(ppc_l.to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    # 4-panel Stage 4 figure
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SLATE, "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=160)
    xc = np.arange(len(CONDS))

    ax = axes[0, 0]
    ax.plot(xc, 100 * ppc_c["obs_trunc"], "X-", color=INK_BLACK, markersize=8, linewidth=2.0, label="Observed (held-out)")
    ax.plot(xc, 100 * ppc_c["m4b_pred_trunc"], "s--", color=ORANGE_WILL, markersize=6, linewidth=1.8, label="M4b_Long (stop-only)")
    ax.plot(xc, 100 * ppc_c["m5_pred_trunc"], "o-", color=TEAL_DEEP, markersize=6.5, linewidth=2.2, label="M5_Censored (exact S_W)")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("8,192-tok Truncation Rate (%)")
    ax.set_title("A. Out-of-Sample Truncation by Condition", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    ax = axes[0, 1]
    xl = ppc_l["level"].to_numpy()
    ax.plot(xl, 100 * ppc_l["obs_trunc"], "X-", color=INK_BLACK, markersize=8, linewidth=2.0, label="Observed (held-out)")
    ax.plot(xl, 100 * ppc_l["m4b_pred_trunc"], "s--", color=ORANGE_WILL, markersize=6, linewidth=1.8, label="M4b_Long (stop-only)")
    ax.plot(xl, 100 * ppc_l["m5_pred_trunc"], "o-", color=TEAL_DEEP, markersize=6.5, linewidth=2.2, label="M5_Censored (exact S_W)")
    ax.set_xticks(xl)
    ax.set_xlabel("MATH-500 Difficulty Level")
    ax.set_ylabel("8,192-tok Truncation Rate (%)")
    ax.set_title("B. Out-of-Sample Truncation by Difficulty", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    ax = axes[1, 0]
    ax.plot(xc, 100 * p_m4b["lapse_mean"], "s--", color=ORANGE_WILL, markersize=6, linewidth=1.8, label="M4b_Long learned ε")
    ax.plot(xc, 100 * p_m5["lapse_mean"], "o-", color=TEAL_DEEP, markersize=6.5, linewidth=2.2, label="M5_Censored learned ε")
    ax.plot(xc, 100 * p_m5["emp_fast_035"], "X:", color=LAV_MID, markersize=7.5, linewidth=1.8, label="Empirical <0.35× prob median")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Rate (%)")
    ax.set_title("C. Did Exact Censoring Shrink the Lapse Component?", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    ax = axes[1, 1]
    ax.plot(xc, p_m4b["alpha_mean"], "s--", color=ORANGE_WILL, linewidth=1.8, label="M4b_Long α (threshold)")
    ax.plot(xc, p_m5["alpha_mean"], "o-", color=TEAL_DEEP, linewidth=2.2, label="M5_Censored α (threshold)")
    ax.plot(xc, p_m4b["delta_mean"], "^--", color="#C77DFF", linewidth=1.5, label="M4b_Long δ (drift)")
    ax.plot(xc, p_m5["delta_mean"], "d-", color=INK_BLACK, linewidth=1.8, label="M5_Censored δ (drift)")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Parameter Mean")
    ax.set_title("D. Parameter Shift After Removing Survivor Bias", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    fig.suptitle("Stage 4: Settled M4b_Long vs. Exact Right-Censored M5 (Qwen3-14B GRPO, MATH-500)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig6_stage4_m5_censored.png")
    plt.close(fig)

    out = {
        "design_counts": {k: int(v) for k, v in design.items() if k.startswith("n_")},
        "m4b_long": {**d_m4b, **met_m4b},
        "m5_censored": {**d_m5, **met_m5},
        "m4b_long_rhat_gt_105": bad_m4b.reset_index().rename(columns={"index": "param"}).to_dict(orient="records"),
        "m5_censored_rhat_gt_105": bad_m5.reset_index().rename(columns={"index": "param"}).to_dict(orient="records"),
        "m4b_long_params": p_m4b.to_dict(orient="records"),
        "m5_params": p_m5.to_dict(orient="records"),
        "ppc_by_cond": ppc_c.to_dict(orient="records"),
        "ppc_by_level": ppc_l.to_dict(orient="records"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "stage4_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    comp_df.to_csv(OUT_DIR / "m4b_long_vs_m5_comparison.csv", index=False)
    p_m5.to_csv(OUT_DIR / "m5_parameters.csv", index=False)
    ppc_c.to_csv(OUT_DIR / "m5_ppc_by_cond.csv", index=False)
    ppc_l.to_csv(OUT_DIR / "m5_ppc_by_level.csv", index=False)
    print(f"\nDONE in {out['elapsed_sec']}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
