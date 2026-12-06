"""Track A end-to-end parameter-recovery smoke test.

Demonstrates:
  1. Synthetic multi-suite, multi-scaffold unbalanced agent evaluation with
     right-censored token budgets and known ground-truth parameters.
  2. Integrative design-overlap audit before inference.
  3. Full PyMC NUTS MCMC fit of Joint Capability + Right-Censored Compute MIDAS.
  4. Direct comparison of naive pass-rate averages vs. unpooled logistic fits vs.
     hierarchical MIDAS recovery of true latent capability and 50% time horizons.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import (
    AgentMidasConfig,
    compute_horizon_ppc_table,
    compute_naive_baselines,
    fit_agent_midas,
    summarize_agent_posteriors,
)
from midas_eval.simulate import simulate_agent_study


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Simulating unbalanced multi-suite agent evaluation study with known truth...")
    sim = simulate_agent_study(
        seed=20261205,
        n_models=6,
        n_suites=3,
        n_scaffolds=2,
        n_families_per_suite=4,
        n_tasks_per_family=4,
        n_replicates=3,
        unbalanced_coverage=True,
    )

    design = build_agent_design(sim.trials)
    print(design.audit.format_report())
    print("\nModel x Suite trial counts (deliberately unbalanced, still connected):")
    print(design.audit.model_suite_counts.to_string())

    print("\n2. Computing naive pass-rate & unpooled logistic baselines...")
    baselines = compute_naive_baselines(design)

    print("\n3. Fitting Track A Joint Hierarchical MIDAS via NUTS MCMC...")
    cfg = AgentMidasConfig(
        include_compute_submodel=True,
        couple_model_effects=True,
        include_model_horizon_slopes=True,
        include_task_family_effects=True,
        include_task_effects=True,
    )
    _, idata = fit_agent_midas(
        design,
        config=cfg,
        draws=400,
        tune=400,
        chains=2,
        target_accept=0.90,
        random_seed=20261205,
        prefer_nutpie=True,
        progressbar=False,
    )

    post_df, diag = summarize_agent_posteriors(idata, design, hdi_prob=0.90)
    ppc_df = compute_horizon_ppc_table(idata, design, n_bins=5)

    merged = (
        sim.model_truth.merge(baselines, on="model")
        .merge(post_df, on="model")
        .sort_values("theta_true", ascending=False)
        .reset_index(drop=True)
    )
    merged["true_rank"] = merged["theta_true"].rank(ascending=False, method="min").astype(int)
    merged["theta_covered_90"] = (merged["theta_q05"] <= merged["theta_true"]) & (
        merged["theta_true"] <= merged["theta_q95"]
    )
    merged["h50_covered_90"] = (merged["h50_q05_min"] <= merged["h50_minutes_true"]) & (
        merged["h50_minutes_true"] <= merged["h50_q95_min"]
    )

    r_naive_theta = float(spearmanr(merged["theta_true"], merged["naive_pass_rate"]).statistic)
    r_unpooled_h50 = float(spearmanr(merged["h50_minutes_true"], merged["unpooled_h50_minutes"]).statistic)
    r_midas_theta = float(spearmanr(merged["theta_true"], merged["theta_mean"]).statistic)
    r_midas_theta_pearson = float(pearsonr(merged["theta_true"], merged["theta_mean"]).statistic)
    r_midas_psi_pearson = float(pearsonr(merged["psi_true"], merged["psi_mean"]).statistic)
    r_midas_h50 = float(spearmanr(merged["h50_minutes_true"], merged["h50_median_min"]).statistic)

    display_cols = [
        "model",
        "true_rank",
        "naive_pass_rank",
        "unpooled_h50_rank",
        "midas_theta_rank",
        "theta_true",
        "theta_mean",
        "theta_covered_90",
        "h50_minutes_true",
        "h50_median_min",
        "h50_covered_90",
    ]
    print("\n=== Parameter Recovery Comparison (Ground Truth vs Naive vs MIDAS) ===")
    print(merged[display_cols].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    print("\n=== MCMC & Conditional PPC Diagnostics ===")
    print(f"Sampler: {idata.attrs.get('midas_sampler', 'unknown')}")
    for k, v in diag.items():
        print(f"  {k}: {v:.4f}")
    print("\nRank / Correlation Recovery:")
    print(f"  Spearman(theta_true, naive_pass_rate):   {r_naive_theta:.4f}")
    print(f"  Spearman(h50_true, unpooled_h50):        {r_unpooled_h50:.4f}")
    print(f"  Spearman(theta_true, MIDAS theta_mean):  {r_midas_theta:.4f}")
    print(f"  Pearson(theta_true, MIDAS theta_mean):   {r_midas_theta_pearson:.4f}")
    print(f"  Pearson(psi_true, MIDAS psi_mean):       {r_midas_psi_pearson:.4f}")
    print(f"  Spearman(h50_true, MIDAS h50_median):    {r_midas_h50:.4f}")
    print(f"  90% CI coverage (theta):                 {merged['theta_covered_90'].mean() * 100:.1f}%")
    print(f"  90% CI coverage (h50):                   {merged['h50_covered_90'].mean() * 100:.1f}%")

    print("\n=== Conditional Posterior Predictive Check (Horizon Bins) ===")
    print(ppc_df.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    # Save recovery figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)
    ax0, ax1 = axes

    # Panel A: Latent capability recovery
    yerr = np.vstack(
        [
            merged["theta_mean"] - merged["theta_q05"],
            merged["theta_q95"] - merged["theta_mean"],
        ]
    )
    ax0.errorbar(
        merged["theta_true"],
        merged["theta_mean"],
        yerr=yerr,
        fmt="o",
        color="#1f4e79",
        ecolor="#7aa6c2",
        capsize=3,
        label="MIDAS Posterior Mean (90% CI)",
    )
    lims = [
        min(merged["theta_true"].min(), merged["theta_q05"].min()) - 0.2,
        max(merged["theta_true"].max(), merged["theta_q95"].max()) + 0.2,
    ]
    ax0.plot(lims, lims, "--", color="#555555", linewidth=1.0, label="Identity")
    for _, row in merged.iterrows():
        ax0.annotate(row["model"], (row["theta_true"], row["theta_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax0.set_title(f"Latent Capability Recovery (r = {r_midas_theta_pearson:.3f})")
    ax0.set_xlabel("True Latent Capability (theta)")
    ax0.set_ylabel("Recovered MIDAS Capability (theta)")
    ax0.legend(fontsize=8, loc="upper left")
    ax0.grid(alpha=0.25)

    # Panel B: Naive pass rate vs true capability (showing confounding from unbalanced suites)
    ax1.scatter(merged["theta_true"], merged["naive_pass_rate"], color="#b83b3b", s=55)
    for _, row in merged.iterrows():
        ax1.annotate(
            f"{row['model']} (#{int(row['naive_pass_rank'])})",
            (row["theta_true"], row["naive_pass_rate"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax1.set_title(f"Naive Pass Rate Under Unbalanced Suites (rho = {r_naive_theta:.3f})")
    ax1.set_xlabel("True Latent Capability (theta)")
    ax1.set_ylabel("Raw Pass Rate (Confounded by Suite Mix)")
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig_path = out_dir / "recovery_smoke_plot.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary_payload = {
        "sampler": idata.attrs.get("midas_sampler", "unknown"),
        "n_trials": design.audit.n_trials,
        "n_right_censored": design.audit.n_right_censored,
        "diagnostics": diag,
        "recovery": {
            "spearman_naive_pass_vs_theta": r_naive_theta,
            "spearman_unpooled_h50_vs_true": r_unpooled_h50,
            "spearman_midas_theta_vs_true": r_midas_theta,
            "pearson_midas_theta_vs_true": r_midas_theta_pearson,
            "pearson_midas_psi_vs_true": r_midas_psi_pearson,
            "spearman_midas_h50_vs_true": r_midas_h50,
            "theta_90ci_coverage": float(merged["theta_covered_90"].mean()),
            "h50_90ci_coverage": float(merged["h50_covered_90"].mean()),
        },
        "table": merged[display_cols].to_dict(orient="records"),
    }
    json_path = out_dir / "recovery_smoke_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {json_path}")
    print(f"Saved figure  to {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
