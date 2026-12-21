"""Stage 2 ("Funny Hat" Test): 2-Factor Hierarchical Wiener DDM (alpha_i, delta_i).

Why this follow-up exists:
    In Stage 1 (`run_reasoning_ddm_midas.py`), the 1-factor DDM (`M2`, problem drift u_i only)
    crushed flat DDM (`M1`: 1.057 -> 0.459 NLL/trial, +4,536 nats on 7,587 held-out rollouts),
    yet still trailed `M0b_CondLogNorm` (0.348) and missed Bin-5 slow errors & truncation rates.

    CRITICAL FAIRNESS & PHYSICS CATCH:
      - `M0a` / `M0b` had TWO random effects per problem (`u_acc_i` + `u_t_i` = 1,000 problem params).
      - `M2` only had ONE random effect per problem (`u_delta_i` = 500 problem params), forcing
        "long but easy algebra" and "short but tricky insight" onto the same latent axis!
      - Here we give Wiener diffusion its exact 2-factor "funny hat" matching M0a's DOF:
          * `alpha_i` = per-problem required proof/verification length (decision boundary height)
          * `delta_i` = per-problem net productive reasoning rate (evidence drift)
        plus a tighter convergence budget (`tune=800, draws=600, chains=4`) so all R-hats settle.

    All outputs write to `outputs/reasoning_ddm/stage2/` (Stage 1 artifacts remain untouched).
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
    LAPSE_PROB,
    LAPSE_T_MAX,
    T_CAP,
    _heldout_metrics,
    _load_and_split,
    _simulate_wiener_batch,
    _wiener_trial_logpdf_vec,
    fit_m0_lognormal,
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
OUT_DIR = STAGE1_DIR / "stage2"
FIG_DIR = OUT_DIR / "figures"


def fit_m3_two_factor_wiener(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    lapse_prob: float = LAPSE_PROB,
    draws: int = 500,
    tune: int = 700,
    chains: int = 4,
    seed: int = 20261222,
) -> tuple[az.InferenceData, dict, np.ndarray, dict]:
    """Fit 2-factor (alpha_i, delta_i) hierarchical Wiener DDM (exact DOF parity with M0a)."""
    n_cond = len(CONDS)
    n_prob = int(max(train["prob_id"].max(), test["prob_id"].max()) + 1)
    uq = compress_wiener_design(train, ["cond_id", "prob_id"], rt_col="t_k", response_col="y")
    c_uq = uq.uq_table["cond_id"].to_numpy(dtype=np.int64)
    p_uq = uq.uq_table["prob_id"].to_numpy(dtype=np.int64)

    q01_t_cond = np.array([train[train["cond_id"] == c]["t_k"].quantile(0.01) for c in range(n_cond)])
    min_t_cond = np.array([train[train["cond_id"] == c]["t_k"].min() for c in range(n_cond)])
    tau_cap = (0.95 * q01_t_cond) if lapse_prob > 0 else (0.97 * min_t_cond)
    tau_floor = np.minimum(0.002, 0.25 * tau_cap)

    # Check if we also want slight starting-point flexibility per condition
    t0 = time.perf_counter()
    with pm.Model():
        # Per (arm, step) population parameters
        log_alpha = pm.Normal("log_alpha", 1.2, 0.6, shape=n_cond)
        alpha_cond = pm.Deterministic("alpha", pt.exp(log_alpha))
        logit_beta = pm.Normal("logit_beta", 0.0, 0.8, shape=n_cond)
        beta_cond = pm.Deterministic("beta", pm.math.sigmoid(logit_beta))
        eta_tau = pm.Normal("eta_tau", 0.0, 1.2, shape=n_cond)
        tau_cond = pm.Deterministic("tau", tau_floor + (tau_cap - tau_floor) * pm.math.sigmoid(eta_tau))
        delta_cond = pm.Normal("delta", 2.0, 1.2, shape=n_cond)

        # 2-factor non-centered problem random effects:
        #   u_alpha_p[i] = inherent proof length / verification steps required by problem i
        #   u_delta_p[i] = net reasoning clarity / ease of problem i
        sd_alpha_p = pm.HalfNormal("sd_alpha_p", 0.5)
        z_alpha_p = pm.Normal("z_alpha_p", 0.0, 1.0, shape=n_prob)
        u_alpha_p = pm.Deterministic("u_alpha_p", sd_alpha_p * (z_alpha_p - pt.mean(z_alpha_p)))

        sd_delta_p = pm.HalfNormal("sd_delta_p", 1.5)
        z_delta_p = pm.Normal("z_delta_p", 0.0, 1.0, shape=n_prob)
        u_delta_p = pm.Deterministic("u_delta_p", sd_delta_p * (z_delta_p - pt.mean(z_delta_p)))

        alpha_uq = pt.exp(log_alpha[c_uq] + u_alpha_p[p_uq])
        beta_uq = beta_cond[c_uq]
        tau_uq = tau_cond[c_uq]
        delta_uq = delta_cond[c_uq] + u_delta_p[p_uq]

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
            target_accept=0.92,
        )

    elapsed = time.perf_counter() - t0
    n_div = int(idata.sample_stats["diverging"].values.sum())
    core_vars = ["alpha", "beta", "tau", "delta", "sd_alpha_p", "sd_delta_p"]
    az_sum = az.summary(idata, var_names=core_vars)
    max_rhat = float(az_sum["r_hat"].max())
    min_ess = float(az_sum["ess_bulk"].min())

    # Exact held-out joint log-predictive density
    rng = np.random.default_rng(seed + 11)
    post = idata.posterior
    n_tot = post.sizes["chain"] * post.sizes["draw"]
    sel = rng.choice(n_tot, size=min(150, n_tot), replace=False)

    la_d = post["log_alpha"].values.reshape(n_tot, -1)[sel]
    ua_d = post["u_alpha_p"].values.reshape(n_tot, -1)[sel]
    b_d = post["beta"].values.reshape(n_tot, -1)[sel]
    t_d = post["tau"].values.reshape(n_tot, -1)[sel]
    d_d = post["delta"].values.reshape(n_tot, -1)[sel]
    ud_d = post["u_delta_p"].values.reshape(n_tot, -1)[sel]

    c_te = test["cond_id"].to_numpy()
    p_te = test["prob_id"].to_numpy()
    rt_te = test["t_k"].to_numpy(dtype=np.float64)
    y_te = test["y"].to_numpy(dtype=bool)

    lp_mat = np.empty((len(sel), len(test)), dtype=np.float64)
    for si in range(len(sel)):
        lp_mat[si] = _wiener_trial_logpdf_vec(
            rt_te,
            y_te,
            np.exp(la_d[si, c_te] + ua_d[si, p_te]),
            b_d[si, c_te],
            t_d[si, c_te],
            d_d[si, c_te] + ud_d[si, p_te],
            k_small=4,
            k_large=6,
            lapse_prob=lapse_prob,
            lapse_t_max=LAPSE_T_MAX,
        )

    lppd_i = logsumexp(lp_mat, axis=0) - np.log(len(sel))
    metrics = _heldout_metrics(test, lppd_i, label="M3_2FactorWiener_Lapse")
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

    param_rows = []
    for ci, (arm, step) in enumerate(CONDS):
        row = {"cond_id": ci, "label": COND_LABELS[ci], "arm": arm, "step": step}
        for pname in ("alpha", "beta", "tau", "delta"):
            arr = post[pname].values[:, :, ci].ravel()
            row[f"{pname}_mean"] = float(np.mean(arr))
            row[f"{pname}_q05"] = float(np.quantile(arr, 0.05))
            row[f"{pname}_q95"] = float(np.quantile(arr, 0.95))
        param_rows.append(row)

    # Check empirical correlation between problem proof-length (u_alpha_p) and clarity (u_delta_p)
    ua_mean = post["u_alpha_p"].values.reshape(n_tot, -1).mean(axis=0)
    ud_mean = post["u_delta_p"].values.reshape(n_tot, -1).mean(axis=0)
    corr_ad = float(np.corrcoef(ua_mean, ud_mean)[0, 1])

    extras = {
        "param_table": param_rows,
        "sd_alpha_p": float(post["sd_alpha_p"].values.mean()),
        "sd_delta_p": float(post["sd_delta_p"].values.mean()),
        "corr_u_alpha_u_delta": round(corr_ad, 4),
    }
    return idata, metrics, lppd_i, extras


def run_m3_ppc(idata: az.InferenceData, test: pd.DataFrame, full_df: pd.DataFrame, *, lapse_prob: float, seed: int = 20261223):
    rng = np.random.default_rng(seed)
    post = idata.posterior
    n_tot = post.sizes["chain"] * post.sizes["draw"]
    n_rep = 5
    draw_ids = rng.integers(0, n_tot, size=(n_rep, len(test)))

    la_all = post["log_alpha"].values.reshape(n_tot, -1)
    ua_all = post["u_alpha_p"].values.reshape(n_tot, -1)
    b_all = post["beta"].values.reshape(n_tot, -1)
    t_all = post["tau"].values.reshape(n_tot, -1)
    d_all = post["delta"].values.reshape(n_tot, -1)
    ud_all = post["u_delta_p"].values.reshape(n_tot, -1)

    c_te = test["cond_id"].to_numpy()
    p_te = test["prob_id"].to_numpy()
    sim_dfs = []
    for r in range(n_rep):
        di = draw_ids[r]
        rt_s, ch_s, cens_s = _simulate_wiener_batch(
            rng,
            np.exp(la_all[di, c_te] + ua_all[di, p_te]),
            b_all[di, c_te],
            t_all[di, c_te],
            d_all[di, c_te] + ud_all[di, p_te],
            dt=0.005,
            max_t=T_CAP,
            lapse_prob=lapse_prob,
        )
        sim_dfs.append(pd.DataFrame({"rep": r, "cond_id": c_te, "prob_id": p_te, "t_k": rt_s, "y": ch_s, "censored": cens_s}))
    sim = pd.concat(sim_dfs, ignore_index=True)

    obs_trunc_map = (
        full_df.assign(is_trunc=(full_df["finish_reason"] == "length").astype(int))
        .groupby("cond_id")["is_trunc"]
        .mean()
        .to_dict()
    )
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
                "obs_err_ok_ratio": float(o_er.median() / o_ok.median()) if len(o_ok) and len(o_er) else np.nan,
                "sim_err_ok_ratio": float(s_er.median() / s_ok.median()) if len(s_ok) and len(s_er) else np.nan,
                "obs_trunc_rate": float(obs_trunc_map[ci]),
                "sim_trunc_rate": float(s_all["censored"].mean()),
            }
        )
    ppc_df = pd.DataFrame(rows)

    caf_rows = []
    for ci in (0, 3, 4, 7):
        o = test[test["cond_id"] == ci]
        s = sim[(sim["cond_id"] == ci) & (~sim["censored"])]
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
                }
            )
    return ppc_df, pd.DataFrame(caf_rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    train, test, full_df, meta = _load_and_split()
    s1 = json.loads((STAGE1_DIR / "reasoning_ddm_summary.json").read_text(encoding="utf-8"))

    print("1. Re-fitting M0a & M0b with longer warmup (tune=700, draws=500, chains=4)...")
    _, m0a_met, _ = fit_m0_lognormal(train, test, condition_on_outcome=False, draws=500, tune=700, chains=4)
    print("  M0a:", m0a_met)
    _, m0b_met, _ = fit_m0_lognormal(train, test, condition_on_outcome=True, draws=500, tune=700, chains=4)
    print("  M0b:", m0b_met)

    print("\n2. Fitting M3_2FactorWiener_Lapse (alpha_i + delta_i, exact DOF parity with M0a)...")
    id_m3, m3_met, _, m3_extra = fit_m3_two_factor_wiener(train, test, lapse_prob=LAPSE_PROB, draws=500, tune=700, chains=4)
    print("  M3:", m3_met)
    print(f"  sd_alpha_p={m3_extra['sd_alpha_p']:.3f} | sd_delta_p={m3_extra['sd_delta_p']:.3f} | corr(u_alpha, u_delta)={m3_extra['corr_u_alpha_u_delta']:.3f}")

    # Combined honest ladder table
    m1_row = next(r for r in s1["model_comparison"] if r["model"] == "M1_FlatWiener_Lapse")
    m2p_row = next(r for r in s1["model_comparison"] if r["model"] == "M2_HierWiener_Pure")
    m2_row = next(r for r in s1["model_comparison"] if r["model"] == "M2_HierWiener_Lapse")
    comp_df = pd.DataFrame([m1_row, m2p_row, m2_row, m0a_met, m0b_met, m3_met]).sort_values("test_nll_per_trial")
    print("\n=== FULL 6-MODEL HELD-OUT COMPARISON (7,587 Unseen Rollouts) ===")
    print(comp_df[["model", "test_nll_per_trial", "test_total_loglik", "divergences", "max_rhat", "min_ess_bulk", "elapsed_sec"]].to_string(index=False))

    param_df = pd.DataFrame(m3_extra["param_table"])
    print("\n=== M3 POSTERIOR PARAMETER DECOMPOSITION ===")
    print(param_df[["label", "alpha_mean", "beta_mean", "tau_mean", "delta_mean"]].to_string(index=False, float_format=lambda v: f"{v:6.3f}"))

    print("\n3. Running M3 PPC & ZERO-TUNING 8,192-Token Truncation Forecast...")
    m3_ppc, m3_caf = run_m3_ppc(id_m3, test, full_df, lapse_prob=LAPSE_PROB)
    print(m3_ppc[["label", "obs_acc", "sim_acc", "obs_q50", "sim_q50", "obs_err_ok_ratio", "sim_err_ok_ratio", "obs_trunc_rate", "sim_trunc_rate"]].to_string(index=False, float_format=lambda v: f"{v:6.3f}"))

    print("\n=== M3 CAF CHECK ===")
    print(m3_caf.to_string(index=False, float_format=lambda v: f"{v:6.3f}"))

    # Stage 2 Master Figure: Does giving Wiener DDM its 2-factor funny hat BEAT M0a & M0b?!
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SLATE, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7), dpi=160)

    # A: Full 6-model held-out NLL bar chart
    ax = axes[0]
    order = comp_df.sort_values("test_nll_per_trial", ascending=True)
    cols = [ORANGE_WILL if "M3" in m else (LAV_MID if "M0" in m else (TEAL_DEEP if "M2" in m else SLATE)) for m in order["model"]]
    y = np.arange(len(order))
    ax.barh(y, order["test_nll_per_trial"], color=cols, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(order["model"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Joint NLL / Trial (lower = better)", fontsize=9)
    ax.set_title("A. Full 6-Model Ladder\n(DOF-Matched M3 vs. M0a/M0b)", fontsize=10.5, fontweight="bold")
    for i, v in enumerate(order["test_nll_per_trial"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(min(-0.15, order["test_nll_per_trial"].min() - 0.12), order["test_nll_per_trial"].max() + 0.25)
    ax.axvline(0.0, color=SLATE, linewidth=0.9)

    # B: Slow-Error Ratio: Obs vs M2 (1-factor) vs M3 (2-factor)
    ax = axes[1]
    xc = np.arange(len(CONDS))
    m2_ppc_df = pd.DataFrame(s1["m2_ppc"])
    ax.plot(xc, m3_ppc["obs_err_ok_ratio"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed (held-out)")
    ax.plot(xc, m2_ppc_df["sim_err_ok_ratio"], "^--", color=LAV_MID, markersize=6, linewidth=1.6, label="M2 (1-factor u_delta)")
    ax.plot(xc, m3_ppc["sim_err_ok_ratio"], "o-", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M3 (2-factor u_alpha, u_delta)")
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Error / Correct Median Tokens", fontsize=9)
    ax.set_title("B. Slow-Error Ratio\n(Adding Proof-Length α_i)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    # C: Zero-tuning truncation forecast: Obs vs M2 vs M3
    ax = axes[2]
    ax.plot(xc, 100 * m3_ppc["obs_trunc_rate"], "X-", color=ORANGE_WILL, markersize=8, linewidth=2.0, label="Observed cap hit (8,192 tok)")
    ax.plot(xc, 100 * m2_ppc_df["sim_trunc_rate"], "^--", color=LAV_MID, markersize=6, linewidth=1.6, label="M2 (1-factor forecast)")
    ax.plot(xc, 100 * m3_ppc["sim_trunc_rate"], "o-", color=TEAL_DEEP, markersize=6, linewidth=2.0, label="M3 (2-factor forecast)")
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Truncation Rate (%)", fontsize=9)
    ax.set_title("C. Zero-Tuning Ceiling Forecast\n(Model Never Saw Truncated Rows)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#EAEFF1", linewidth=0.8)

    fig.suptitle(
        "The Funny Hat Matters: 2-Factor (α_i, δ_i) Hierarchical Wiener Diffusion vs. Decoupled Baselines",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig4_stage2_funny_hat_2factor_ddm.png")
    plt.close(fig)

    summary = {
        "m3_metrics": m3_met,
        "m0a_metrics": m0a_met,
        "m0b_metrics": m0b_met,
        "full_comparison": comp_df.to_dict(orient="records"),
        "m3_parameters": param_df.to_dict(orient="records"),
        "sd_alpha_p": m3_extra["sd_alpha_p"],
        "sd_delta_p": m3_extra["sd_delta_p"],
        "corr_u_alpha_u_delta": m3_extra["corr_u_alpha_u_delta"],
        "m3_ppc": m3_ppc.to_dict(orient="records"),
        "m3_caf": m3_caf.to_dict(orient="records"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    comp_df.to_csv(OUT_DIR / "full_6model_comparison.csv", index=False)
    param_df.to_csv(OUT_DIR / "m3_parameters.csv", index=False)
    m3_ppc.to_csv(OUT_DIR / "m3_ppc.csv", index=False)
    print(f"\nDONE in {summary['elapsed_sec']}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
