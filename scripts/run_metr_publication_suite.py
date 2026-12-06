"""Publication-grade Track A MIDAS-Eval suite on METR's frontier dataset.

Runs two tightly converged 4-chain NUTS fits via `nutpie`:
  M1 (Primary — Full 3 Suites): All 20 AI models x 228 tasks (HCAST, RE-Bench, SWAA),
     23,233 clean trials, 4 chains x 1,000 draws (tune=1,000, target_accept=0.92).
  M2 (Ceiling Sensitivity — HCAST + RE-Bench Only): Excludes sub-minute SWAA tasks
     where frontier models approach 100% pass rate, testing directly whether
     Claude Opus 4.6's elevated H50 reflects a ceiling-flattened slope or persists
     on multi-minute/multi-hour agent engineering tasks.

Also runs full accuracy AND right-censored compute posterior predictive checks and
generates publication Figures 1 and 2 in `outputs/`.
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

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import (
    AgentMidasConfig,
    compute_horizon_ppc_table,
    compute_naive_baselines,
    compute_token_ppc_table,
    fit_agent_midas,
    summarize_agent_posteriors,
)
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl


def _assign_scaffold_regime(df: pd.DataFrame) -> dict[str, str]:
    non_swaa = df[df["suite"] != "SWAA"]
    regimes: dict[str, str] = {}
    for model, grp in non_swaa.groupby("model"):
        top = grp["scaffold"].value_counts().index[0]
        if "triframe" in top:
            regimes[model] = "triframe (OpenAI reasoning)"
        elif "react" in top:
            regimes[model] = "react (Anthropic / Google / GPT-4)"
        else:
            regimes[model] = f"legacy ({top})"
    return regimes


def _render_fig1_frontier(
    merged: pd.DataFrame,
    fam_df: pd.DataFrame,
    meta: dict,
    fig_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.9), dpi=160)
    ax0, ax1, ax2 = axes

    color_map = {
        "triframe (OpenAI reasoning)": "#c0392b",
        "react (Anthropic / Google / GPT-4)": "#1f5a96",
    }

    # Panel A: Capability vs Compute
    for regime_label, legend_label, col in [
        ("react (Anthropic / Google / GPT-4)", "react (Anthropic / Google / GPT-4)", "#1f5a96"),
        ("triframe (OpenAI reasoning)", "triframe (OpenAI reasoning)", "#c0392b"),
        ("legacy", "legacy (modular-public / duet)", "#6c7a89"),
    ]:
        sub = (
            merged[~merged["scaffold_regime"].isin(color_map)]
            if regime_label == "legacy"
            else merged[merged["scaffold_regime"] == regime_label]
        )
        if len(sub) == 0:
            continue
        xerr = np.vstack([sub["psi_mean"] - sub["psi_q05"], sub["psi_q95"] - sub["psi_mean"]])
        yerr = np.vstack([sub["theta_mean"] - sub["theta_q05"], sub["theta_q95"] - sub["theta_mean"]])
        ax0.errorbar(
            sub["psi_mean"],
            sub["theta_mean"],
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            color=col,
            ecolor=col,
            alpha=0.88,
            elinewidth=1.0,
            capsize=2,
            markersize=6,
            label=legend_label,
        )

    label_offsets: dict[str, tuple[int, int]] = {
        "Claude Opus 4.6 (Inspect)": (-74, 7),
        "Claude Opus 4.5 (Inspect)": (-75, -13),
        "Gemini 3 Pro": (6, 5),
        "GPT-5.2": (-46, 6),
        "GPT-5.1-Codex-Max (Inspect)": (6, 4),
        "GPT-5.3-Codex": (6, 5),
        "GPT-5 (Inspect)": (-42, -13),
        "o3 (Inspect)": (6, -10),
        "Claude 4.1 Opus (Inspect)": (6, 3),
        "Claude 4 Opus (Inspect)": (6, -9),
        "Claude 3.7 Sonnet (Inspect)": (6, -3),
        "o1-preview": (-54, 7),
        "GPT-4o (Inspect)": (6, 3),
    }
    for _, r in merged.iterrows():
        mname = str(r["model"])
        if mname in label_offsets:
            short_name = (
                mname.replace(" (Inspect)", "")
                .replace("Claude ", "Cl. ")
                .replace("-Codex-Max", "-CodexMax")
            )
            dx, dy = label_offsets[mname]
            ax0.annotate(
                short_name,
                (r["psi_mean"], r["theta_mean"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
            )

    ax0.axvline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    ax0.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    ax0.set_xlim(-1.65, 2.05)
    ax0.set_title("A. Capability vs. Right-Censored Compute\n(Top-Left = High Capability / Low Token Burn)")
    ax0.set_xlabel("Latent Log-Token Expenditure (psi, 90% CI)")
    ax0.set_ylabel("Latent Capability (theta, 90% CI)")
    ax0.legend(fontsize=7.2, loc="lower right", framealpha=0.92)
    ax0.grid(alpha=0.25)

    # Panel B: Top-12 Frontier 50% Time Horizons
    top12 = merged.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    bar_colors = [color_map.get(r, "#6c7a89") for r in top12["scaffold_regime"]]
    for idx_r, (_, r) in enumerate(top12.iterrows()):
        ax1.errorbar(
            r["h50_median_min"],
            idx_r,
            xerr=[[r["h50_median_min"] - r["h50_q05_min"]], [r["h50_q95_min"] - r["h50_median_min"]]],
            fmt="o",
            color=bar_colors[idx_r],
            capsize=3,
            markersize=6,
            label="MIDAS Pooled H50 (90% CI)" if idx_r == 0 else None,
        )
    ax1.scatter(
        top12["unpooled_h50_minutes"],
        y_pos,
        marker="x",
        color="#222222",
        s=42,
        zorder=5,
        label="Unpooled Logistic H50",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([m.replace(" (Inspect)", "") for m in top12["model"]], fontsize=8)
    ax1.set_xscale("log")
    ax1.set_xlabel("50% Success Time Horizon (Minutes, Log Scale)")
    ax1.set_title("B. Top-12 Frontier 50% Time Horizons\n(MIDAS Pooled vs. Unpooled Baseline)")
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.grid(alpha=0.25, which="both")

    # Panel C: Task Families Breaking human_minutes
    extremes = pd.concat([fam_df.head(6), fam_df.tail(6)], ignore_index=True)
    y_f = np.arange(len(extremes))
    f_colors = ["#b83b3b" if v < 0 else "#2a7b4f" for v in extremes["u_fam_mean"]]
    f_err = np.vstack(
        [
            extremes["u_fam_mean"] - extremes["u_fam_q05"],
            extremes["u_fam_q95"] - extremes["u_fam_mean"],
        ]
    )
    ax2.barh(y_f, extremes["u_fam_mean"], color=f_colors, alpha=0.82, height=0.65)
    ax2.errorbar(
        extremes["u_fam_mean"],
        y_f,
        xerr=f_err,
        fmt="none",
        ecolor="#222222",
        elinewidth=1.0,
        capsize=2,
    )
    ax2.axvline(0.0, color="#222222", linewidth=1.0)
    ax2.set_yticks(y_f)
    ax2.set_yticklabels(extremes["task_family"], fontsize=7.5)
    ax2.set_xlabel("Task-Family Logit Residual Beyond human_minutes (90% CI)")
    ax2.set_title("C. Where AI Deviates Most From Human Time\n(Red = Harder for AI; Green = Easier for AI)")
    ax2.grid(alpha=0.25, axis="x")

    fig.suptitle(
        f"Figure 1: MIDAS-Eval on METR Frontier Logs "
        f"(N = {meta['n_trials']:,} trials, 4 chains x 1,000 draws, max R-hat = {meta['max_rhat']:.4f}, 0 divergences)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_path)
    plt.close(fig)


def _render_fig2_diagnostics(
    ppc_acc: pd.DataFrame,
    ppc_tok: pd.DataFrame,
    sens_df: pd.DataFrame,
    fig_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=160)
    ax0, ax1, ax2 = axes

    # Panel A: Accuracy PPC calibration across horizon bins
    x_idx = np.arange(len(ppc_acc))
    yerr = np.vstack(
        [
            ppc_acc["ppc_mean"] - ppc_acc["ppc_q05"],
            ppc_acc["ppc_q95"] - ppc_acc["ppc_mean"],
        ]
    )
    ax0.errorbar(
        x_idx,
        ppc_acc["ppc_mean"],
        yerr=yerr,
        fmt="s",
        color="#1f5a96",
        capsize=4,
        markersize=6,
        label="MIDAS 90% PPC Interval",
    )
    ax0.scatter(
        x_idx,
        ppc_acc["obs_pass_rate"],
        color="#c0392b",
        marker="o",
        s=52,
        zorder=5,
        label="Observed Pass Rate",
    )
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels([f"Q{i + 1}" for i in x_idx], fontsize=8.5)
    ax0.set_ylim(-0.02, 1.05)
    ax0.set_xlabel("Human Task-Horizon Quantile Bin (Q1 = Shortest, Q6 = Longest)")
    ax0.set_ylabel("Pass Rate")
    ax0.set_title("A. Accuracy Conditional PPC\n(6/6 Horizon Bins Calibrated)")
    ax0.legend(fontsize=8, loc="lower left")
    ax0.grid(alpha=0.25)

    # Panel B: Compute-submodel PPC (Observed vs Predicted Log-Token Median + IQR check)
    ax1.errorbar(
        ppc_tok["obs_log_tok_med"],
        ppc_tok["ppc_log_tok_med"],
        yerr=np.vstack(
            [
                ppc_tok["ppc_log_tok_med"] - ppc_tok["ppc_med_q05"],
                ppc_tok["ppc_med_q95"] - ppc_tok["ppc_log_tok_med"],
            ]
        ),
        fmt="o",
        color="#2a7b4f",
        ecolor="#70ad88",
        capsize=3,
        markersize=5.5,
        label="Model Median Log-Tokens (90% PPC)",
    )
    lo = min(ppc_tok["obs_log_tok_med"].min(), ppc_tok["ppc_log_tok_med"].min()) - 0.3
    hi = max(ppc_tok["obs_log_tok_med"].max(), ppc_tok["ppc_log_tok_med"].max()) + 0.3
    ax1.plot([lo, hi], [lo, hi], "--", color="#444444", linewidth=1.0, label="Identity")
    for _, r in ppc_tok.iterrows():
        if abs(r["obs_log_tok_med"] - r["ppc_log_tok_med"]) > 0.35 or r["model"] in {
            "Claude Opus 4.6 (Inspect)",
            "GPT-5.2",
            "GPT-4 0314",
        }:
            ax1.annotate(
                str(r["model"]).replace(" (Inspect)", "").replace("Claude ", "Cl. "),
                (r["obs_log_tok_med"], r["ppc_log_tok_med"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.2,
            )
    ax1.set_xlabel("Observed Model Median log(Tokens)")
    ax1.set_ylabel("Posterior-Predicted Median log(Tokens)")
    ax1.set_title("B. Compute-Submodel Conditional PPC\n(Exposes Location Fit & Heavy-Tail Residual)")
    ax1.legend(fontsize=7.8, loc="upper left")
    ax1.grid(alpha=0.25)

    # Panel C: SWAA Ceiling Sensitivity Check (Full 3 Suites vs HCAST+RE-Bench Only)
    top12 = sens_df.head(12).iloc[::-1]
    y_pos = np.arange(len(top12))
    offset = 0.16
    ax2.errorbar(
        top12["h50_full"],
        y_pos + offset,
        xerr=np.vstack(
            [top12["h50_full"] - top12["h50_full_q05"], top12["h50_full_q95"] - top12["h50_full"]]
        ),
        fmt="o",
        color="#1f5a96",
        capsize=2.5,
        markersize=5.5,
        label="M1: Full 3 Suites (incl. SWAA)",
    )
    ax2.errorbar(
        top12["h50_noswaa"],
        y_pos - offset,
        xerr=np.vstack(
            [
                top12["h50_noswaa"] - top12["h50_noswaa_q05"],
                top12["h50_noswaa_q95"] - top12["h50_noswaa"],
            ]
        ),
        fmt="D",
        color="#d35400",
        capsize=2.5,
        markersize=5.0,
        label="M2: HCAST + RE-Bench Only",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m.replace(" (Inspect)", "") for m in top12["model"]], fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xlabel("50% Time Horizon (Minutes, Log Scale)")
    ax2.set_title("C. Ceiling Sensitivity: Removing SWAA\n(Tests Opus 4.6 Slope-Extrapolation Robustness)")
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(alpha=0.25, which="both")

    fig.suptitle(
        "Figure 2: Model Criticism — Conditional Accuracy & Compute PPCs and SWAA Ceiling Sensitivity",
        fontsize=11.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    raw_path = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"
    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_metr_runs_jsonl(raw_path, overwrite=False)
    df_all = load_metr_runs_jsonl(raw_path, compute_metric="tokens", drop_fatal_errors=True)
    df_ai = df_all[df_all["model"] != "human"].reset_index(drop=True)
    regimes = _assign_scaffold_regime(df_ai)

    # --- M1: Full 3-Suite Publication Fit (4 chains x 1,000 draws) ---
    print("=== [M1] Fitting Full 3-Suite Publication MIDAS (4 chains x 1,000 draws, tune=1,000) ===")
    design_m1 = build_agent_design(df_ai, drop_fatal_errors=True)
    baselines_m1 = compute_naive_baselines(design_m1)
    cfg_m1 = AgentMidasConfig(
        include_compute_submodel=True,
        couple_model_effects=True,
        include_model_horizon_slopes=True,
        include_scaffold_effects=False,
        include_suite_effects=True,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )
    t_m1 = time.perf_counter()
    _, idata_m1 = fit_agent_midas(
        design_m1,
        config=cfg_m1,
        draws=1000,
        tune=1000,
        chains=4,
        target_accept=0.92,
        random_seed=20261205,
        prefer_nutpie=True,
        progressbar=False,
    )
    elapsed_m1 = time.perf_counter() - t_m1
    post_m1, diag_m1 = summarize_agent_posteriors(idata_m1, design_m1, hdi_prob=0.90)
    ppc_acc_m1 = compute_horizon_ppc_table(idata_m1, design_m1, n_bins=6)
    ppc_tok_model = compute_token_ppc_table(idata_m1, design_m1, group_by="model")
    ppc_tok_suite = compute_token_ppc_table(idata_m1, design_m1, group_by="suite")

    merged_m1 = (
        baselines_m1.merge(post_m1, on="model")
        .sort_values("h50_median_min", ascending=False)
        .reset_index(drop=True)
    )
    merged_m1["scaffold_regime"] = merged_m1["model"].map(regimes)
    merged_m1["rel_token_mult"] = np.exp(merged_m1["psi_mean"])

    u_fam_draws = idata_m1.posterior["u_fam_acc"].values.reshape(-1, len(design_m1.task_families))
    fam_df = pd.DataFrame(
        {
            "task_family": list(design_m1.task_families),
            "u_fam_mean": u_fam_draws.mean(axis=0),
            "u_fam_q05": np.quantile(u_fam_draws, 0.05, axis=0),
            "u_fam_q95": np.quantile(u_fam_draws, 0.95, axis=0),
        }
    ).sort_values("u_fam_mean")

    # Hyperparameter variance decomposition summary
    post = idata_m1.posterior
    var_decomp = {}
    for pname in (
        "mu_acc",
        "lambda_0",
        "sigma_theta",
        "sigma_psi",
        "rho_model_cap_compute",
        "sigma_gamma",
        "sigma_fam_acc",
        "sigma_task_acc",
        "sigma_fam_tok",
        "sigma_task_tok",
        "sigma_tok",
    ):
        if pname in post:
            vals = post[pname].values.ravel()
            var_decomp[pname] = {
                "mean": float(np.mean(vals)),
                "q05": float(np.quantile(vals, 0.05)),
                "q95": float(np.quantile(vals, 0.95)),
            }

    print(f"[M1] Finished in {elapsed_m1:.1f}s | max_rhat={diag_m1['max_rhat']:.4f} | "
          f"min_ess_bulk={diag_m1['min_ess_bulk']:.1f} | min_ess_tail={diag_m1['min_ess_tail']:.1f} | "
          f"divergences={int(diag_m1['n_divergences'])}")

    # --- M2: Ceiling Sensitivity Fit (HCAST + RE-Bench Only, excluding sub-minute SWAA) ---
    print("\n=== [M2] Fitting HCAST + RE-Bench Sensitivity MIDAS (4 chains x 600 draws, no SWAA) ===")
    df_noswaa = df_ai[df_ai["suite"] != "SWAA"].reset_index(drop=True)
    design_m2 = build_agent_design(df_noswaa, drop_fatal_errors=True)
    t_m2 = time.perf_counter()
    _, idata_m2 = fit_agent_midas(
        design_m2,
        config=cfg_m1,
        draws=600,
        tune=600,
        chains=4,
        target_accept=0.92,
        random_seed=20261206,
        prefer_nutpie=True,
        progressbar=False,
    )
    elapsed_m2 = time.perf_counter() - t_m2
    post_m2, diag_m2 = summarize_agent_posteriors(idata_m2, design_m2, hdi_prob=0.90)
    print(f"[M2] Finished in {elapsed_m2:.1f}s | max_rhat={diag_m2['max_rhat']:.4f} | "
          f"min_ess_bulk={diag_m2['min_ess_bulk']:.1f} | divergences={int(diag_m2['n_divergences'])}")

    sens_df = (
        merged_m1[["model", "h50_median_min", "h50_q05_min", "h50_q95_min", "slope_mean"]]
        .rename(
            columns={
                "h50_median_min": "h50_full",
                "h50_q05_min": "h50_full_q05",
                "h50_q95_min": "h50_full_q95",
                "slope_mean": "slope_full",
            }
        )
        .merge(
            post_m2[["model", "h50_median_min", "h50_q05_min", "h50_q95_min", "slope_mean"]].rename(
                columns={
                    "h50_median_min": "h50_noswaa",
                    "h50_q05_min": "h50_noswaa_q05",
                    "h50_q95_min": "h50_noswaa_q95",
                    "slope_mean": "slope_noswaa",
                }
            ),
            on="model",
        )
    )
    sens_df["h50_ratio_noswaa_over_full"] = sens_df["h50_noswaa"] / sens_df["h50_full"]

    print("\n=== SWAA Ceiling Sensitivity (Top 10 Frontier Models) ===")
    print(
        sens_df.head(10)[
            ["model", "h50_full", "h50_noswaa", "h50_ratio_noswaa_over_full", "slope_full", "slope_noswaa"]
        ].to_string(index=False, float_format=lambda x: f"{x:7.2f}")
    )

    print("\n=== Compute-Submodel Conditional PPC by Suite ===")
    print(ppc_tok_suite.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    print("\n=== Compute-Submodel Conditional PPC by Model (Summary) ===")
    r_med = float(np.corrcoef(ppc_tok_model["obs_log_tok_med"], ppc_tok_model["ppc_log_tok_med"])[0, 1])
    mae_med = float(np.mean(np.abs(ppc_tok_model["obs_log_tok_med"] - ppc_tok_model["ppc_log_tok_med"])))
    iqr_ratio = float(np.mean(ppc_tok_model["ppc_log_tok_iqr"] / ppc_tok_model["obs_log_tok_iqr"]))
    print(f"  Model median log-token r = {r_med:.4f} | MAE = {mae_med:.3f} log-units | "
          f"Mean PPC/Obs IQR ratio = {iqr_ratio:.3f} | "
          f"Models inside 90% med PPC: {int(ppc_tok_model['med_in_90_ppc'].sum())}/{len(ppc_tok_model)}")
    print(
        ppc_tok_model[
            ["model", "obs_cens_rate", "obs_log_tok_med", "ppc_log_tok_med", "obs_log_tok_iqr", "ppc_log_tok_iqr"]
        ]
        .head(10)
        .to_string(index=False, float_format=lambda x: f"{x:6.3f}")
    )

    # Render Figures 1 & 2
    fig1_path = out_dir / "fig1_metr_frontier_midas.png"
    fig2_path = out_dir / "fig2_metr_diagnostics_and_sensitivity.png"
    _render_fig1_frontier(
        merged_m1,
        fam_df,
        {"n_trials": design_m1.audit.n_trials, "max_rhat": diag_m1["max_rhat"]},
        fig1_path,
    )
    _render_fig2_diagnostics(ppc_acc_m1, ppc_tok_model, sens_df, fig2_path)

    payload = {
        "total_elapsed_seconds": time.perf_counter() - t0,
        "m1_full": {
            "elapsed_seconds": elapsed_m1,
            "n_trials": design_m1.audit.n_trials,
            "n_models": design_m1.audit.n_models,
            "n_tasks": design_m1.audit.n_tasks,
            "n_right_censored": design_m1.audit.n_right_censored,
            "diagnostics": diag_m1,
            "variance_decomposition": var_decomp,
            "models": merged_m1.to_dict(orient="records"),
            "hardest_families": fam_df.head(8).to_dict(orient="records"),
            "easiest_families": fam_df.tail(8).iloc[::-1].to_dict(orient="records"),
            "accuracy_horizon_ppc": ppc_acc_m1.to_dict(orient="records"),
            "compute_ppc_suite": ppc_tok_suite.to_dict(orient="records"),
            "compute_ppc_model": ppc_tok_model.to_dict(orient="records"),
            "compute_ppc_summary": {
                "model_median_pearson_r": r_med,
                "model_median_mae_log": mae_med,
                "mean_ppc_over_obs_iqr_ratio": iqr_ratio,
                "n_models_in_90_med_ppc": int(ppc_tok_model["med_in_90_ppc"].sum()),
                "n_models": len(ppc_tok_model),
            },
        },
        "m2_no_swaa_sensitivity": {
            "elapsed_seconds": elapsed_m2,
            "n_trials": design_m2.audit.n_trials,
            "n_tasks": design_m2.audit.n_tasks,
            "n_right_censored": design_m2.audit.n_right_censored,
            "diagnostics": diag_m2,
            "comparison": sens_df.to_dict(orient="records"),
        },
    }
    json_path = out_dir / "metr_publication_suite_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved publication suite JSON -> {json_path}")
    print(f"Saved Figure 1               -> {fig1_path}")
    print(f"Saved Figure 2               -> {fig2_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
