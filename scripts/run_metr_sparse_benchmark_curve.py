"""Headline Reproducible Benchmark: Repeated Multi-Sparsity Frontier Evaluation on METR.

Directly addresses the core empirical question: under realistic incremental evaluation
(where newly released frontier models have been evaluated on only a fraction `p_obs` of
tasks from an existing benchmark pool), how much does Hierarchical MIDAS improve held-out
task prediction compared to:
  1. Unpooled Per-Model Logistic Regression (independent intercept + slope per model)
  2. Pooled-Model-Only Hierarchical Logistic (hierarchical model parameters, NO task/family
     random effects — isolating the exact contribution of shared item/family difficulty)
  3. Full Hierarchical MIDAS (model + suite + task-family + task random effects)

Sweeps `p_obs in {0.10, 0.20, 0.40, 0.70}` across 3 independent random seeds per fraction
(12 splits total on real METR HCAST + RE-Bench trials across 5 target frontier models),
and plots the full curve alongside the 5-fold unseen-family boundary (`0%` task overlap)
to show BOTH the sparse-regime gain AND exactly where the advantage fades.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl

TARGET_FRONTIER_MODELS = [
    "Claude Opus 4.6 (Inspect)",
    "GPT-5.3-Codex",
    "GPT-5.2",
    "Gemini 3 Pro",
    "o3 (Inspect)",
]


def _eval_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    logloss = float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))
    brier = float(np.mean((y - p_c) ** 2))
    edges = np.quantile(p_c, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9
    ece = 0.0
    for b in range(n_bins):
        m = (p_c > edges[b]) & (p_c <= edges[b + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y[m].mean()) - float(p_c[m].mean()))
    return {"log_loss": logloss, "brier": brier, "ece": ece}


def _fit_unpooled_predict(tr_df: pd.DataFrame, te_df: pd.DataFrame, log2_mean: float) -> np.ndarray:
    preds = np.full(len(te_df), 0.5, dtype=float)
    for m in TARGET_FRONTIER_MODELS:
        grp = tr_df[tr_df["model"] == m]
        y_m = grp["score_binarized"].to_numpy(dtype=float)
        h_m = np.log2(grp["human_minutes"].to_numpy(dtype=float)) - log2_mean

        def nll(params: np.ndarray, yv: np.ndarray = y_m, hv: np.ndarray = h_m) -> float:
            a, log_sl = params
            eta = a - np.exp(log_sl) * hv
            return float(-np.sum(yv * eta - np.logaddexp(0.0, eta)) + 0.05 * (a**2 + (log_sl + 0.35) ** 2))

        res = minimize(nll, x0=np.array([0.0, -0.35]), method="BFGS")
        a_hat, log_sl_hat = float(res.x[0]), float(res.x[1])
        mask = (te_df["model"] == m).to_numpy()
        if mask.any():
            h_te = np.log2(te_df.loc[mask, "human_minutes"].to_numpy(dtype=float)) - log2_mean
            preds[mask] = expit(a_hat - np.exp(log_sl_hat) * h_te)
    return preds


def _predict_from_idata(idata, tr_design, te_df: pd.DataFrame, *, use_task_effects: bool) -> np.ndarray:
    post = idata.posterior
    mu_a = post["mu_acc"].values.reshape(-1)
    n_d = min(len(mu_a), 300)
    idx_d = np.linspace(0, len(mu_a) - 1, n_d, dtype=int)

    theta = post["theta"].values.reshape(-1, len(tr_design.models))[idx_d]
    slope = post["slope_model"].values.reshape(-1, len(tr_design.models))[idx_d]
    alpha_suite = post["alpha_acc_suite"].values.reshape(-1, len(tr_design.suites))[idx_d]

    m_map = {k: i for i, k in enumerate(tr_design.models)}
    s_map = {k: i for i, k in enumerate(tr_design.suites)}
    m_te = te_df["model"].map(m_map).to_numpy(dtype=int)
    s_te = te_df["suite"].map(s_map).to_numpy(dtype=int)
    h_te = np.log2(te_df["human_minutes"].to_numpy(dtype=float)) - tr_design.log2_human_minutes_mean

    eta = mu_a[idx_d, None] + theta[:, m_te] - slope[:, m_te] * h_te[None, :] + alpha_suite[:, s_te]
    if use_task_effects:
        u_fam = post["u_fam_acc"].values.reshape(-1, len(tr_design.task_families))[idx_d]
        v_task = post["v_task_acc"].values.reshape(-1, len(tr_design.tasks))[idx_d]
        f_map = {k: i for i, k in enumerate(tr_design.task_families)}
        t_map = {k: i for i, k in enumerate(tr_design.tasks)}
        f_te = te_df["task_family"].map(f_map).to_numpy(dtype=int)
        t_te = te_df["task_id"].map(t_map).to_numpy(dtype=int)
        eta = eta + u_fam[:, f_te] + v_task[:, t_te]
    return expit(eta).mean(axis=0)


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    raw_path = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"
    out_dir = repo_root / "outputs"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fetch_metr_runs_jsonl(raw_path, overwrite=False)
    df_all = load_metr_runs_jsonl(raw_path, compute_metric="tokens", drop_fatal_errors=True)
    df_ai = df_all[(df_all["model"] != "human") & (df_all["suite"] != "SWAA")].reset_index(drop=True)
    unique_tasks = sorted(df_ai["task_id"].unique().tolist())

    cfg_model_only = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=True,
        include_scaffold_effects=False,
        include_suite_effects=True,
        include_task_family_effects=False,
        include_task_effects=False,
        use_binomial_aggregation=True,
    )
    cfg_full_midas = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=True,
        include_scaffold_effects=False,
        include_suite_effects=True,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )

    obs_fractions = [0.10, 0.20, 0.40, 0.70]
    seeds = [101, 202, 303]
    run_rows = []

    print("=== Repeated Multi-Sparsity Frontier Evaluation Benchmark (HCAST + RE-Bench) ===")
    for p_obs in obs_fractions:
        for seed in seeds:
            t_s = time.perf_counter()
            rng = np.random.default_rng(seed)
            is_test = np.zeros(len(df_ai), dtype=bool)
            for m in TARGET_FRONTIER_MODELS:
                t_perm = np.array(unique_tasks)
                rng.shuffle(t_perm)
                n_keep = max(2, round(p_obs * len(t_perm)))
                obs_set = set(t_perm[:n_keep])
                m_mask = (df_ai["model"] == m).to_numpy()
                is_test |= m_mask & (~df_ai["task_id"].isin(obs_set).to_numpy())

            tr_df = df_ai.loc[~is_test].reset_index(drop=True)
            te_df = df_ai.loc[is_test].reset_index(drop=True)
            tr_design = build_agent_design(tr_df, drop_fatal_errors=True)
            y_te = te_df["score_binarized"].to_numpy(dtype=float)

            # 1. Unpooled per-model logistic
            p_unp = _fit_unpooled_predict(tr_df, te_df, tr_design.log2_human_minutes_mean)
            m_unp = _eval_metrics(y_te, p_unp)

            # 2. Pooled model-only hierarchical logistic (no item/family random effects)
            _, idata_mo = fit_agent_midas(
                tr_design,
                config=cfg_model_only,
                draws=300,
                tune=300,
                chains=2,
                target_accept=0.90,
                random_seed=seed,
                prefer_nutpie=True,
                progressbar=False,
            )
            p_mo = _predict_from_idata(idata_mo, tr_design, te_df, use_task_effects=False)
            m_mo = _eval_metrics(y_te, p_mo)

            # 3. Full Hierarchical MIDAS (borrowing family + task random effects)
            _, idata_mi = fit_agent_midas(
                tr_design,
                config=cfg_full_midas,
                draws=300,
                tune=300,
                chains=2,
                target_accept=0.90,
                random_seed=seed,
                prefer_nutpie=True,
                progressbar=False,
            )
            p_mi = _predict_from_idata(idata_mi, tr_design, te_df, use_task_effects=True)
            m_mi = _eval_metrics(y_te, p_mi)

            run_rows.append(
                {
                    "p_obs": p_obs,
                    "seed": seed,
                    "n_heldout_trials": len(te_df),
                    "unpooled_logloss": m_unp["log_loss"],
                    "pooled_only_logloss": m_mo["log_loss"],
                    "midas_logloss": m_mi["log_loss"],
                    "unpooled_brier": m_unp["brier"],
                    "pooled_only_brier": m_mo["brier"],
                    "midas_brier": m_mi["brier"],
                    "unpooled_ece": m_unp["ece"],
                    "pooled_only_ece": m_mo["ece"],
                    "midas_ece": m_mi["ece"],
                    "logloss_reduction_pct": 100.0 * (m_unp["log_loss"] - m_mi["log_loss"]) / m_unp["log_loss"],
                    "elapsed_sec": time.perf_counter() - t_s,
                }
            )
            print(
                f"  p_obs={p_obs:4.2f} seed={seed} ({len(te_df):4d} test, {time.perf_counter()-t_s:4.1f}s) | "
                f"LL Unpooled={m_unp['log_loss']:.4f} | PooledNoIRT={m_mo['log_loss']:.4f} | "
                f"MIDAS={m_mi['log_loss']:.4f} ({run_rows[-1]['logloss_reduction_pct']:+5.1f}%)"
            )

    runs_df = pd.DataFrame(run_rows)
    summary_df = (
        runs_df.groupby("p_obs", as_index=False)
        .agg(
            unp_ll_mean=("unpooled_logloss", "mean"),
            unp_ll_sd=("unpooled_logloss", "std"),
            po_ll_mean=("pooled_only_logloss", "mean"),
            po_ll_sd=("pooled_only_logloss", "std"),
            mi_ll_mean=("midas_logloss", "mean"),
            mi_ll_sd=("midas_logloss", "std"),
            unp_brier_mean=("unpooled_brier", "mean"),
            mi_brier_mean=("midas_brier", "mean"),
            unp_ece_mean=("unpooled_ece", "mean"),
            mi_ece_mean=("midas_ece", "mean"),
            red_pct_mean=("logloss_reduction_pct", "mean"),
            red_pct_sd=("logloss_reduction_pct", "std"),
        )
    )
    print("\n=== Repeated Multi-Sparsity Summary (Mean +/- SD across 3 Seeds) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:6.4f}"))

    # Load unseen-family HCAST+RE-Bench CV boundary if available from prior run
    cv_path = out_dir / "metr_cv_benchmark_summary.json"
    unseen_hcast_unp, unseen_hcast_mi = None, None
    if cv_path.exists():
        cv_data = json.loads(cv_path.read_text(encoding="utf-8"))
        for row in cv_data.get("by_suite", []):
            if row["suite"] == "HCAST":
                unseen_hcast_unp = float(row["unpooled_logloss"])
                unseen_hcast_mi = float(row["midas_logloss"])

    # --- Render Headline Figure 0 (2-Panel Sparse Curve + Regime Boundary) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
    ax0, ax1 = axes

    x_pct = 100.0 * summary_df["p_obs"].to_numpy()
    ax0.errorbar(
        x_pct,
        summary_df["unp_ll_mean"],
        yerr=summary_df["unp_ll_sd"],
        fmt="x--",
        color="#c0392b",
        capsize=4,
        linewidth=1.8,
        markersize=7,
        label="Unpooled Per-Model Logistic (METR Baseline)",
    )
    ax0.errorbar(
        x_pct,
        summary_df["po_ll_mean"],
        yerr=summary_df["po_ll_sd"],
        fmt="s:",
        color="#d35400",
        capsize=4,
        linewidth=1.6,
        markersize=6,
        label="Hierarchical Model-Only (No Task/Family IRT)",
    )
    ax0.errorbar(
        x_pct,
        summary_df["mi_ll_mean"],
        yerr=summary_df["mi_ll_sd"],
        fmt="o-",
        color="#1f5a96",
        capsize=4,
        linewidth=2.2,
        markersize=7,
        label="Hierarchical MIDAS (Model + Family + Task IRT)",
    )
    ax0.set_xlabel("Observed Task Fraction for Target Frontier Models (%)")
    ax0.set_ylabel("Held-Out Binary Log-Loss (Lower = Better)")
    ax0.set_title("A. Repeated Sparse-Evaluation Validation (3 Seeds / Fraction)\n(5 Frontier Models on METR HCAST + RE-Bench)")
    ax0.set_xticks(x_pct)
    ax0.legend(fontsize=7.8, loc="upper right")
    ax0.grid(alpha=0.25)

    # Panel B: Explicit Boundary Map — Known-Task Sparse Pooling vs Unseen-Family Boundary
    labels = ["10% Obs\n(Known Pool)", "20% Obs\n(Known Pool)", "40% Obs\n(Known Pool)", "70% Obs\n(Known Pool)"]
    unp_vals = list(summary_df["unp_ll_mean"])
    mi_vals = list(summary_df["mi_ll_mean"])
    if unseen_hcast_unp is not None and unseen_hcast_mi is not None:
        labels.append("Unseen Families\n(5-Fold CV Limit)")
        unp_vals.append(unseen_hcast_unp)
        mi_vals.append(unseen_hcast_mi)

    xb = np.arange(len(labels))
    w = 0.35
    ax1.bar(xb - w / 2, unp_vals, width=w, color="#c0392b", alpha=0.82, label="Unpooled Logistic")
    ax1.bar(xb + w / 2, mi_vals, width=w, color="#1f5a96", alpha=0.90, label="Hierarchical MIDAS")
    for i, (u_v, m_v) in enumerate(zip(unp_vals, mi_vals, strict=True)):
        pct = 100.0 * (m_v - u_v) / u_v
        ax1.text(i, max(u_v, m_v) + 0.012, f"{pct:+.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Held-Out Log-Loss (Lower = Better)")
    ax1.set_ylim(0, max(max(unp_vals), max(mi_vals)) + 0.08)
    ax1.set_title("B. Where Partial Pooling Wins—and Where It Fades\n(Large Gain on Shared Task Pools; Tie on Unseen Families)")
    ax1.legend(fontsize=8.2, loc="lower right")
    ax1.grid(alpha=0.25, axis="y")

    fig.suptitle(
        "Headline Benchmark: Repeated Sparse-Evaluation Prediction on METR Frontier Logs (3 Seeds x 4 Sparsity Levels)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_out = out_dir / "fig0_sparse_eval_headline.png"
    fig_doc = fig_dir / "fig0_sparse_eval_headline.png"
    fig.savefig(fig_out)
    fig.savefig(fig_doc)
    plt.close(fig)

    payload = {
        "total_elapsed_seconds": time.perf_counter() - t0,
        "target_models": TARGET_FRONTIER_MODELS,
        "runs": run_rows,
        "summary_by_fraction": summary_df.to_dict(orient="records"),
        "unseen_family_hcast_boundary": {
            "unpooled_logloss": unseen_hcast_unp,
            "midas_logloss": unseen_hcast_mi,
        },
    }
    json_path = out_dir / "metr_sparse_benchmark_curve_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved repeated sparse curve JSON -> {json_path}")
    print(f"Saved Headline Figure 0          -> {fig_doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
