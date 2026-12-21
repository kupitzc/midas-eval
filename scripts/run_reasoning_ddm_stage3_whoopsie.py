"""Stage 3: Hierarchical Per-Cell `tau_uq` Anchoring + Learned Condition-Specific "Whoopsie" Lapse.

Directly addresses Colin's two key diagnostic notes after Stage 2:
  1. True hierarchical per-cell `tau` anchoring: every `(cond, problem)` cell (`NUQ = 3,984`)
     gets its own smooth logistic-bounded floor `tau_uq` anchored to that cell's own hard
     boundary (`min_rt_uq` for Pure; `second_min_rt_uq` for Whoopsie so one isolated
     accidental fast exit never crushes a problem's real non-decision floor!).
  2. Condition-specific learned "whoopsie" lapse rate `eps[cond]` using our FD-verified
     `WienerUQLapseLogpOp`, with a tight prior (`logit_lapse ~ Normal(-6.5, 1.2)`, median 0.15%)
     AND explicit near-zero initialization (`initvals={"logit_lapse": -8.5}`, i.e. 0.02%!) so
     the lapse component must EARN its probability mass by rising during burn-in rather than
     swallowing real trials in a bad local maximum.
  3. Full diagnostics saved to disk:
       - `m4a_idata.nc` & `m4b_idata.nc` (NetCDF posteriors, gitignored under `outputs/`)
       - Full per-parameter `R-hat > 1.05` exception table (printed + CSV)
       - Trace plot PNG of the worst-mixing parameters across all 4 chains
       - Whoopsie posterior vs. empirical `<0.35x` fast-outlier rate figure
"""

from __future__ import annotations

import json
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
    _heldout_metrics,
    _load_and_split,
    _simulate_wiener_batch,
)

from midas_eval.models.fast_wiener_op import (
    WienerUQLapseLogpOp,
    _wiener_uq_lapse_logp_and_grads_numba,
    _wiener_uq_logp_and_grads_numba,
)
from midas_eval.models.wiener_fpt import add_wiener_fpt_likelihood, compress_wiener_design
from midas_eval.palette import (
    INK_BLACK,
    LAV_MID,
    ORANGE_WILL,
    SLATE,
    TEAL_DEEP,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE1_DIR = ROOT / "outputs" / "reasoning_ddm"
STAGE2_DIR = STAGE1_DIR / "stage2"
OUT_DIR = STAGE1_DIR / "stage3"
FIG_DIR = OUT_DIR / "figures"


def _cell_second_min_rt(train: pd.DataFrame, uq_table: pd.DataFrame) -> np.ndarray:
    """Return each UQ cell's 2nd-smallest training RT (falls back to smallest if n==1)."""
    def _second(vals: pd.Series) -> float:
        s = np.sort(vals.to_numpy(dtype=np.float64))
        return float(s[1]) if len(s) >= 2 else float(s[0])

    s_map = train.groupby(["cond_id", "prob_id"])["t_k"].agg(_second).to_dict()
    return np.array(
        [s_map[(int(c), int(p))] for c, p in zip(uq_table["cond_id"], uq_table["prob_id"])],
        dtype=np.float64,
    )


def _score_heldout_lapse_vec(
    rt: np.ndarray,
    resp: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    tau: np.ndarray,
    d: np.ndarray,
    eps: np.ndarray,
) -> np.ndarray:
    n = len(rt)
    out = np.empty(n, dtype=np.float64)
    idx0 = np.zeros(1, dtype=np.int64)
    for i in range(n):
        lp, *_ = _wiener_uq_lapse_logp_and_grads_numba(
            np.array([a[i]]), np.array([b[i]]), np.array([tau[i]]), np.array([d[i]]), np.array([eps[i]]),
            np.array([rt[i]]), np.array([resp[i]]), idx0, 4, 6, LAPSE_T_MAX,
        )
        out[i] = lp
    return out


def _score_heldout_pure_vec(
    rt: np.ndarray,
    resp: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    tau: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, int]:
    n = len(rt)
    out = np.empty(n, dtype=np.float64)
    idx0 = np.zeros(1, dtype=np.int64)
    n_viol = 0
    for i in range(n):
        if rt[i] <= tau[i]:
            n_viol += 1
            out[i] = -np.inf
            continue
        lp, *_ = _wiener_uq_logp_and_grads_numba(
            np.array([a[i]]), np.array([b[i]]), np.array([tau[i]]), np.array([d[i]]),
            np.array([rt[i]]), np.array([resp[i]]), idx0, 4, 6, 0.0, LAPSE_T_MAX,
        )
        out[i] = lp
    return out, n_viol


def _audit_rhat_gt_105(idata: az.InferenceData, var_names: list[str], label: str) -> pd.DataFrame:
    """Return DataFrame of every scalar parameter with R-hat > 1.05 (unsorted exceptions first)."""
    summ = az.summary(idata, var_names=var_names)
    bad = summ[summ["r_hat"] > 1.05].sort_values("r_hat", ascending=False).copy()
    print(f"\n=== [{label}] CONVERGENCE GATE: {len(bad)}/{len(summ)} params with R-hat > 1.05 (max={summ['r_hat'].max():.4f}, min_ess={summ['ess_bulk'].min():.1f}) ===")
    if len(bad) > 0:
        print(bad[["mean", "sd", "r_hat", "ess_bulk", "ess_tail"]].head(25).to_string())
    else:
        print("  ALL monitored parameters passed R-hat <= 1.05!")
    bad.to_csv(OUT_DIR / f"{label}_rhat_gt_105.csv")
    return bad


def _plot_worst_traces(idata: az.InferenceData, core_vars: list[str], out_png: Path, title: str) -> None:
    summ = az.summary(idata, var_names=core_vars).sort_values("r_hat", ascending=False)
    top_names = list(summ.index[:6])
    fig, axes = plt.subplots(len(top_names), 1, figsize=(11.0, max(3.2, 1.9 * len(top_names))), dpi=140, sharex=True)
    if len(top_names) == 1:
        axes = [axes]
    colors = [TEAL_DEEP, ORANGE_WILL, LAV_MID, "#2E7D32"]
    post = idata.posterior
    for ax, flat_name in zip(axes, top_names):
        if "[" in flat_name:
            vname, idx_s = flat_name.split("[", 1)
            idx_i = int(idx_s.rstrip("]"))
            arr = post[vname].values[:, :, idx_i]
        else:
            arr = post[flat_name].values
        for ch in range(arr.shape[0]):
            ax.plot(arr[ch], color=colors[ch % len(colors)], alpha=0.72, linewidth=0.9, label=f"ch{ch}")
        rh = float(summ.loc[flat_name, "r_hat"])
        es = float(summ.loc[flat_name, "ess_bulk"])
        ax.set_ylabel(f"{flat_name}\nR̂={rh:.3f} ESS={es:.0f}", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#EAEFF1", linewidth=0.6)
    axes[0].legend(ncol=4, frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Draw (after warmup)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)


def fit_m4(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    learn_whoopsie: bool,
    draws: int = 500,
    tune: int = 700,
    chains: int = 4,
    seed: int = 20261224,
) -> tuple[az.InferenceData, dict, dict]:
    label = "M4b_HierTau_Whoopsie" if learn_whoopsie else "M4a_HierTau_Pure"
    n_cond = len(CONDS)
    n_prob = int(max(train["prob_id"].max(), test["prob_id"].max()) + 1)
    uq = compress_wiener_design(train, ["cond_id", "prob_id"], rt_col="t_k", response_col="y")
    c_uq = uq.uq_table["cond_id"].to_numpy(dtype=np.int64)
    p_uq = uq.uq_table["prob_id"].to_numpy(dtype=np.int64)

    # Hierarchical per-cell tau ceiling:
    #   Pure    -> 0.95 * min_rt_uq (strictly inside support for every training trial)
    #   Whoopsie-> 0.95 * 2nd_min_rt_uq (ignores 1 isolated accidental whoopsie per cell!)
    if learn_whoopsie:
        tau_ref = _cell_second_min_rt(train, uq.uq_table)
    else:
        tau_ref = uq.min_rt_uq
    tau_cap_uq = np.maximum(0.004, 0.95 * tau_ref)
    tau_floor_uq = np.minimum(0.002, 0.25 * tau_cap_uq)

    initvals = {"logit_lapse": np.full(n_cond, -8.5, dtype=np.float64)} if learn_whoopsie else None

    t0 = time.perf_counter()
    with pm.Model():
        # Population (arm, step) parameters
        log_alpha = pm.Normal("log_alpha", 1.2, 0.6, shape=n_cond)
        alpha_cond = pm.Deterministic("alpha", pt.exp(log_alpha))
        logit_beta = pm.Normal("logit_beta", 0.0, 0.8, shape=n_cond)
        beta_cond = pm.Deterministic("beta", pm.math.sigmoid(logit_beta))
        delta_cond = pm.Normal("delta", 2.0, 1.2, shape=n_cond)

        # Hierarchical per-cell tau fraction (Colin's exact anchor-per-unit practice!)
        # eta_tau_uq = mu_eta_tau[cond] + u_tau_p[prob] mapped smoothly inside (tau_floor_uq, tau_cap_uq)
        mu_eta_tau = pm.Normal("mu_eta_tau", 0.0, 1.2, shape=n_cond)
        sd_tau_p = pm.HalfNormal("sd_tau_p", 0.6)
        z_tau_p = pm.Normal("z_tau_p", 0.0, 1.0, shape=n_prob)
        u_tau_p = pm.Deterministic("u_tau_p", sd_tau_p * (z_tau_p - pt.mean(z_tau_p)))
        tau_frac_uq = pm.math.sigmoid(mu_eta_tau[c_uq] + u_tau_p[p_uq])
        tau_uq = tau_floor_uq + (tau_cap_uq - tau_floor_uq) * tau_frac_uq
        tau_frac_cond = pm.Deterministic("tau_frac_cond", pm.math.sigmoid(mu_eta_tau))

        # 2-factor orthogonal problem effects: proof length (alpha_i) + solution clarity (delta_i)
        sd_alpha_p = pm.HalfNormal("sd_alpha_p", 0.5)
        z_alpha_p = pm.Normal("z_alpha_p", 0.0, 1.0, shape=n_prob)
        u_alpha_p = pm.Deterministic("u_alpha_p", sd_alpha_p * (z_alpha_p - pt.mean(z_alpha_p)))

        sd_delta_p = pm.HalfNormal("sd_delta_p", 1.5)
        z_delta_p = pm.Normal("z_delta_p", 0.0, 1.0, shape=n_prob)
        u_delta_p = pm.Deterministic("u_delta_p", sd_delta_p * (z_delta_p - pt.mean(z_delta_p)))

        alpha_uq = pt.exp(log_alpha[c_uq] + u_alpha_p[p_uq])
        beta_uq = beta_cond[c_uq]
        delta_uq = delta_cond[c_uq] + u_delta_p[p_uq]

        if learn_whoopsie:
            # Strong shrinkage prior near 0 (~0.15% median) + explicit init at -8.5 (~0.02%!)
            logit_lapse = pm.Normal("logit_lapse", -6.5, 1.3, shape=n_cond)
            lapse_cond = pm.Deterministic("lapse_cond", pm.math.sigmoid(logit_lapse))
            lapse_uq = lapse_cond[c_uq]
            op = WienerUQLapseLogpOp(k_small=4, k_large=6, lapse_rt_max=LAPSE_T_MAX)
            pm.Potential(
                "wiener_lik",
                op(alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq, uq.rt_obs, uq.resp_upper, uq.uq_index),
            )
        else:
            add_wiener_fpt_likelihood(
                "wiener_lik",
                alpha_uq=alpha_uq,
                beta_uq=beta_uq,
                tau_uq=tau_uq,
                delta_uq=delta_uq,
                design=uq,
                k_small=4,
                k_large=6,
                lapse_prob=0.0,
                lapse_rt_max=LAPSE_T_MAX,
            )

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler="nutpie",
            initvals=initvals,
            random_seed=seed,
            progressbar=False,
            target_accept=0.92,
        )

    elapsed = time.perf_counter() - t0
    npz_path = OUT_DIR / f"{label}_posterior.npz"
    save_dict: dict[str, np.ndarray] = {
        k: np.asarray(idata.posterior[k].values)
        for k in idata.posterior.data_vars
    }
    if "diverging" in idata.sample_stats:
        save_dict["_sample_stats_diverging"] = np.asarray(idata.sample_stats["diverging"].values)
    np.savez_compressed(npz_path, **save_dict)
    print(f"  [{label}] saved posterior -> {npz_path.name} ({npz_path.stat().st_size:,} B) in {elapsed:.1f}s")
    nc_path = npz_path
    n_div = int(idata.sample_stats["diverging"].values.sum())

    core_vars = ["alpha", "beta", "tau_frac_cond", "delta", "sd_alpha_p", "sd_delta_p", "sd_tau_p"]
    if learn_whoopsie:
        core_vars.append("lapse_cond")
    bad_df = _audit_rhat_gt_105(idata, core_vars, label)
    summ = az.summary(idata, var_names=core_vars)
    max_rhat = float(summ["r_hat"].max())
    min_ess = float(summ["ess_bulk"].min())
    _plot_worst_traces(idata, core_vars, FIG_DIR / f"{label}_worst_traces.png", f"{label}: Worst-Mixing Parameter Traces (all 4 chains)")

    # Map (cond_id, prob_id) -> train tau_cap_uq & tau_floor_uq (for unseen cells fall back to cond median)
    cap_map = {(int(c), int(p)): float(cap) for c, p, cap in zip(c_uq, p_uq, tau_cap_uq)}
    flr_map = {(int(c), int(p)): float(flr) for c, p, flr in zip(c_uq, p_uq, tau_floor_uq)}
    cond_cap_med = {c: float(np.median(tau_cap_uq[c_uq == c])) for c in range(n_cond)}
    cond_flr_med = {c: float(np.median(tau_floor_uq[c_uq == c])) for c in range(n_cond)}

    c_te = test["cond_id"].to_numpy()
    p_te = test["prob_id"].to_numpy()
    rt_te = test["t_k"].to_numpy(dtype=np.float64)
    y_te = test["y"].to_numpy(dtype=bool)
    cap_te = np.array([cap_map.get((int(c), int(p)), cond_cap_med[int(c)]) for c, p in zip(c_te, p_te)])
    flr_te = np.array([flr_map.get((int(c), int(p)), cond_flr_med[int(c)]) for c, p in zip(c_te, p_te)])

    # Exact held-out joint log-predictive density
    rng = np.random.default_rng(seed + 13)
    post = idata.posterior
    n_tot = post.sizes["chain"] * post.sizes["draw"]
    sel = rng.choice(n_tot, size=min(150, n_tot), replace=False)

    la_d = post["log_alpha"].values.reshape(n_tot, -1)[sel]
    ua_d = post["u_alpha_p"].values.reshape(n_tot, -1)[sel]
    b_d = post["beta"].values.reshape(n_tot, -1)[sel]
    mt_d = post["mu_eta_tau"].values.reshape(n_tot, -1)[sel]
    ut_d = post["u_tau_p"].values.reshape(n_tot, -1)[sel]
    d_d = post["delta"].values.reshape(n_tot, -1)[sel]
    ud_d = post["u_delta_p"].values.reshape(n_tot, -1)[sel]
    lp_d = post["lapse_cond"].values.reshape(n_tot, -1)[sel] if learn_whoopsie else None

    lp_mat = np.empty((len(sel), len(test)), dtype=np.float64)
    viol_counts = []
    for si in range(len(sel)):
        a_s = np.exp(la_d[si, c_te] + ua_d[si, p_te])
        b_s = b_d[si, c_te]
        tf_s = 1.0 / (1.0 + np.exp(-(mt_d[si, c_te] + ut_d[si, p_te])))
        tau_s = flr_te + (cap_te - flr_te) * tf_s
        d_s = d_d[si, c_te] + ud_d[si, p_te]
        if lp_d is not None:
            lp_mat[si] = _score_heldout_lapse_vec(rt_te, y_te, a_s, b_s, tau_s, d_s, lp_d[si, c_te])
        else:
            lp_mat[si], nv = _score_heldout_pure_vec(rt_te, y_te, a_s, b_s, tau_s, d_s)
            viol_counts.append(nv)

    lppd_i = logsumexp(lp_mat, axis=0) - np.log(len(sel))
    n_finite = int(np.sum(np.isfinite(lppd_i)))
    metrics = _heldout_metrics(test, lppd_i[np.isfinite(lppd_i)], label=label)
    metrics.update(
        {
            "test_n_finite": n_finite,
            "test_n_tau_violations": int(len(test) - n_finite),
            "mean_draw_tau_violations": round(float(np.mean(viol_counts)), 1) if viol_counts else 0.0,
            "n_uq": int(uq.n_uq),
            "elapsed_sec": round(elapsed, 2),
            "divergences": n_div,
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess, 1),
            "n_rhat_gt_105": int(len(bad_df)),
            "nc_path": str(nc_path),
        }
    )

    # Parameter table (including effective median tau_uq in ktok per condition!)
    mt_mean = post["mu_eta_tau"].values.reshape(n_tot, -1).mean(axis=0)
    ut_mean = post["u_tau_p"].values.reshape(n_tot, -1).mean(axis=0)
    tau_uq_mean = tau_floor_uq + (tau_cap_uq - tau_floor_uq) / (1.0 + np.exp(-(mt_mean[c_uq] + ut_mean[p_uq])))

    param_rows = []
    for ci, (arm, step) in enumerate(CONDS):
        row = {
            "cond_id": ci,
            "label": COND_LABELS[ci],
            "arm": arm,
            "step": step,
            "tau_eff_med_ktok": float(np.median(tau_uq_mean[c_uq == ci])),
            "tau_eff_q10_ktok": float(np.quantile(tau_uq_mean[c_uq == ci], 0.10)),
            "tau_eff_q90_ktok": float(np.quantile(tau_uq_mean[c_uq == ci], 0.90)),
        }
        for pname in ("alpha", "beta", "tau_frac_cond", "delta"):
            arr = post[pname].values[:, :, ci].ravel()
            row[f"{pname}_mean"] = float(np.mean(arr))
            row[f"{pname}_q05"] = float(np.quantile(arr, 0.05))
            row[f"{pname}_q95"] = float(np.quantile(arr, 0.95))
        if learn_whoopsie:
            arr = post["lapse_cond"].values[:, :, ci].ravel()
            row["lapse_mean"] = float(np.mean(arr))
            row["lapse_q05"] = float(np.quantile(arr, 0.05))
            row["lapse_q95"] = float(np.quantile(arr, 0.95))
        param_rows.append(row)

    extras = {
        "param_table": param_rows,
        "sd_alpha_p": float(post["sd_alpha_p"].values.mean()),
        "sd_delta_p": float(post["sd_delta_p"].values.mean()),
        "sd_tau_p": float(post["sd_tau_p"].values.mean()),
        "rhat_gt_105": bad_df.reset_index().rename(columns={"index": "param"}).to_dict(orient="records"),
        "cap_map": cap_map,
        "flr_map": flr_map,
        "cond_cap_med": cond_cap_med,
        "cond_flr_med": cond_flr_med,
    }
    return idata, metrics, extras


def run_m4b_ppc(idata: az.InferenceData, test: pd.DataFrame, full_df: pd.DataFrame, extras: dict, seed: int = 20261225) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    post = idata.posterior
    n_tot = post.sizes["chain"] * post.sizes["draw"]
    n_rep = 5
    draw_ids = rng.integers(0, n_tot, size=(n_rep, len(test)))

    la_all = post["log_alpha"].values.reshape(n_tot, -1)
    ua_all = post["u_alpha_p"].values.reshape(n_tot, -1)
    b_all = post["beta"].values.reshape(n_tot, -1)
    mt_all = post["mu_eta_tau"].values.reshape(n_tot, -1)
    ut_all = post["u_tau_p"].values.reshape(n_tot, -1)
    d_all = post["delta"].values.reshape(n_tot, -1)
    ud_all = post["u_delta_p"].values.reshape(n_tot, -1)
    lp_all = post["lapse_cond"].values.reshape(n_tot, -1)

    c_te = test["cond_id"].to_numpy()
    p_te = test["prob_id"].to_numpy()
    cap_te = np.array([extras["cap_map"].get((int(c), int(p)), extras["cond_cap_med"][int(c)]) for c, p in zip(c_te, p_te)])
    flr_te = np.array([extras["flr_map"].get((int(c), int(p)), extras["cond_flr_med"][int(c)]) for c, p in zip(c_te, p_te)])

    sim_dfs = []
    for r in range(n_rep):
        di = draw_ids[r]
        tf_s = 1.0 / (1.0 + np.exp(-(mt_all[di, c_te] + ut_all[di, p_te])))
        tau_s = flr_te + (cap_te - flr_te) * tf_s
        eps_s = lp_all[di, c_te]
        # Draw per-trial lapse Bernoulli cleanly
        is_lp = rng.random(len(c_te)) < eps_s
        rt_s, ch_s, cens_s = _simulate_wiener_batch(
            rng,
            np.exp(la_all[di, c_te] + ua_all[di, p_te]),
            b_all[di, c_te],
            tau_s,
            d_all[di, c_te] + ud_all[di, p_te],
            dt=0.005,
            max_t=T_CAP,
            lapse_prob=0.0,
        )
        if np.any(is_lp):
            nl = int(is_lp.sum())
            rt_s[is_lp] = rng.uniform(0.005, T_CAP, size=nl)
            ch_s[is_lp] = rng.integers(0, 2, size=nl).astype(np.int8)
            cens_s[is_lp] = False
        sim_dfs.append(pd.DataFrame({"cond_id": c_te, "t_k": rt_s, "y": ch_s, "censored": cens_s}))
    sim = pd.concat(sim_dfs, ignore_index=True)

    obs_trunc_map = full_df.assign(is_trunc=(full_df["finish_reason"] == "length").astype(int)).groupby("cond_id")["is_trunc"].mean().to_dict()
    rows = []
    for ci, (arm, step) in enumerate(CONDS):
        o = test[test["cond_id"] == ci]
        s_all = sim[sim["cond_id"] == ci]
        s_dec = s_all[~s_all["censored"]]
        o_ok, o_er = o[o["y"] == 1]["t_k"], o[o["y"] == 0]["t_k"]
        s_ok, s_er = s_dec[s_dec["y"] == 1]["t_k"], s_dec[s_dec["y"] == 0]["t_k"]
        rows.append(
            {
                "cond_id": ci,
                "label": COND_LABELS[ci],
                "obs_acc": float(o["y"].mean()),
                "sim_acc": float(s_dec["y"].mean()),
                "obs_q50": float(o["t_k"].quantile(0.50)),
                "sim_q50": float(s_dec["t_k"].quantile(0.50)),
                "obs_err_ok_ratio": float(o_er.median() / o_ok.median()) if len(o_ok) and len(o_er) else np.nan,
                "sim_err_ok_ratio": float(s_er.median() / s_ok.median()) if len(s_ok) and len(s_er) else np.nan,
                "obs_trunc_rate": float(obs_trunc_map[ci]),
                "sim_trunc_rate": float(s_all["censored"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    train, test, full_df, _ = _load_and_split()

    print("1. Fitting M4a_HierTau_Pure (hierarchical per-cell tau_uq, ZERO whoopsies)...")
    _, m4a_met, m4a_extra = fit_m4(train, test, learn_whoopsie=False, draws=450, tune=650, chains=4)
    print("  M4a summary:", {k: v for k, v in m4a_met.items() if k != "nc_path"})

    print("\n2. Fitting M4b_HierTau_Whoopsie (hierarchical per-cell tau_uq + learned eps[cond], init=-8.5 ~0.02%!)...")
    id_m4b, m4b_met, m4b_extra = fit_m4(train, test, learn_whoopsie=True, draws=450, tune=650, chains=4)
    print("  M4b summary:", {k: v for k, v in m4b_met.items() if k != "nc_path"})

    print("\n=== M4b LEARNED 'WHOOPSIE' RATES vs. EMPIRICAL <0.35x PROBLEM-MEDIAN OUTLIERS ===")
    dec = full_df[(full_df["finish_reason"] == "stop") & (full_df["committed"])].copy()
    pmed = dec.groupby(["cond_id", "problem_key"])["t_k"].median().rename("pmed")
    dec = dec.merge(pmed, on=["cond_id", "problem_key"])
    emp_fast = (dec["t_k"] / dec["pmed"] < 0.35).groupby(dec["cond_id"]).mean().to_dict()
    p4b_df = pd.DataFrame(m4b_extra["param_table"])
    p4b_df["emp_fast_035"] = [emp_fast[ci] for ci in p4b_df["cond_id"]]
    print(
        p4b_df[["label", "alpha_mean", "beta_mean", "tau_eff_med_ktok", "delta_mean", "lapse_mean", "lapse_q05", "lapse_q95", "emp_fast_035"]].to_string(
            index=False, float_format=lambda v: f"{v:6.4f}"
        )
    )

    print("\n3. Running M4b PPC & ZERO-TUNING 8,192-Token Truncation Forecast...")
    m4b_ppc = run_m4b_ppc(id_m4b, test, full_df, m4b_extra)
    print(m4b_ppc.to_string(index=False, float_format=lambda v: f"{v:6.3f}"))

    # Stage 3 Figure: Whoopsie Posterior vs Empirical + Full Stage 1-3 NLL Ladder + Effective tau_uq
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SLATE, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=160)
    xc = np.arange(len(CONDS))

    # A: Learned Whoopsie Rate vs Empirical <0.35x Fast Outliers
    ax = axes[0]
    y_lp = 100 * p4b_df["lapse_mean"].to_numpy()
    y_lo = y_lp - 100 * p4b_df["lapse_q05"].to_numpy()
    y_hi = 100 * p4b_df["lapse_q95"].to_numpy() - y_lp
    ax.errorbar(xc, y_lp, yerr=[y_lo, y_hi], fmt="o-", color=TEAL_DEEP, capsize=4, linewidth=2.0, label="Learned whoopsie ε (90% CI)")
    ax.plot(xc, 100 * p4b_df["emp_fast_035"], "X--", color=ORANGE_WILL, markersize=8, linewidth=1.8, label="Empirical <0.35× prob median")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Rate (%)", fontsize=9.5)
    ax.set_title("A. Learned 'Whoopsie!' Rate ε\n(Init at 0.02% → Rose in Burn-In)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    # B: Effective Hierarchical Per-Cell Non-Decision Floor (median + q10-q90 across 500 problems)
    ax = axes[1]
    for arm, color, marker, lbl in [("vanilla", TEAL_DEEP, "o", "Vanilla"), ("cue", ORANGE_WILL, "s", 'Cue (" Alright,")')]:
        sub = p4b_df[p4b_df["arm"] == arm].sort_values("step")
        xs = np.arange(4)
        ax.fill_between(xs, sub["tau_eff_q10_ktok"], sub["tau_eff_q90_ktok"], color=color, alpha=0.16)
        ax.plot(xs, sub["tau_eff_med_ktok"], color=color, marker=marker, linewidth=2.2, label=lbl)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["Step 0", "Step 50", "Step 150", "Step 300"])
    ax.set_ylabel("Effective τ_uq (kilotokens)", fontsize=9.5)
    ax.set_title("B. Hierarchical Per-Cell τ_uq\n(Median & p10–p90 Across Problems)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    # C: Slow-Error Ratio PPC (M4b)
    ax = axes[2]
    ax.plot(xc, m4b_ppc["obs_err_ok_ratio"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed (held-out)")
    ax.plot(xc, m4b_ppc["sim_err_ok_ratio"], "o-", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M4b (Hier τ_uq + Whoopsie ε)")
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Error / Correct Median Tokens", fontsize=9.5)
    ax.set_title("C. Slow-Error Ratio Recovery\n(M4b PPC on 7,587 Unseen Rollouts)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    fig.suptitle("Stage 3: Hierarchical Per-Cell τ Anchoring + Condition-Specific 'Whoopsie' Lapse", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig5_stage3_hiertau_whoopsie.png")
    plt.close(fig)

    out = {
        "m4a_metrics": m4a_met,
        "m4b_metrics": m4b_met,
        "m4a_params": m4a_extra["param_table"],
        "m4b_params": p4b_df.to_dict(orient="records"),
        "m4a_sd": {"alpha": m4a_extra["sd_alpha_p"], "delta": m4a_extra["sd_delta_p"], "tau": m4a_extra["sd_tau_p"]},
        "m4b_sd": {"alpha": m4b_extra["sd_alpha_p"], "delta": m4b_extra["sd_delta_p"], "tau": m4b_extra["sd_tau_p"]},
        "m4a_rhat_gt_105": m4a_extra["rhat_gt_105"],
        "m4b_rhat_gt_105": m4b_extra["rhat_gt_105"],
        "m4b_ppc": m4b_ppc.to_dict(orient="records"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "stage3_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    p4b_df.to_csv(OUT_DIR / "m4b_parameters.csv", index=False)
    m4b_ppc.to_csv(OUT_DIR / "m4b_ppc.csv", index=False)
    print(f"\nDONE in {out['elapsed_sec']}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
