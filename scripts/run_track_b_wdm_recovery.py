"""Track B Parameter Recovery: Human-AI Automation Bias Wiener Diffusion MIDAS.

Demonstrates how hierarchical Wiener Diffusion MIDAS (directly porting Kupitz 2020 Ch. 4
into auto-differentiable PyTensor + nutpie NUTS) jointly decomposes human-AI decision
behavior into four separable cognitive mechanisms that accuracy-only metrics conflate:
  1. True human-AI signal augmentation  (delta_augment_ai > 0)
  2. AI-induced complacency / caution drop (delta_log_alpha_ai < 0)
  3. Pre-evidence automation bias toward AI (beta_bias_ai_logit > 0)
  4. Advice-congruency drift shift (lambda_advice_drift > 0, even when AI is wrong!)
  5. AI advice reading/parsing non-decision overhead (delta_tau_ai > 0)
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

from midas_eval.models.human_ai_wdm import (
    HumanAiWdmSpec,
    fit_human_ai_wdm,
    simulate_human_ai_wdm_study,
)


def main() -> int:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Simulating hierarchical human-AI 2AFC choice + RT study (16 participants x 72 trials)...")
    sim = simulate_human_ai_wdm_study(
        seed=20261205,
        n_participants=16,
        n_trials_per_condition=36,
    )
    df = sim.trials
    truth = sim.true_params

    # Behavioral summary showing why accuracy alone misses the mechanism decomposition
    behav = []
    for label, sub in [
        ("Human Only", df[df["ai_present"] == 0]),
        ("AI Assisted (All)", df[df["ai_present"] == 1]),
        ("AI Congruent (AI Correct)", df[df["ai_congruent"] == 1]),
        ("AI Incongruent (AI Wrong)", df[df["ai_congruent"] == 0]),
    ]:
        behav.append(
            {
                "condition": label,
                "n_trials": len(sub),
                "accuracy": float(sub["correct"].mean()),
                "median_rt_sec": float(sub["rt"].median()),
                "q10_rt_sec": float(sub["rt"].quantile(0.10)),
                "q90_rt_sec": float(sub["rt"].quantile(0.90)),
            }
        )
    behav_df = pd.DataFrame(behav)
    print("\n=== Observed Behavioral Summary (Confounded Without WDM Decomposition) ===")
    print(behav_df.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    print("\n2. Fitting auto-differentiable PyTensor Track B WDM MIDAS via nutpie NUTS...")
    _, idata = fit_human_ai_wdm(
        df,
        spec=HumanAiWdmSpec(tau_upper_fraction=0.98),
        draws=500,
        tune=500,
        chains=4,
        target_accept=0.90,
        random_seed=20261205,
        prefer_nutpie=True,
        progressbar=False,
    )

    param_labels = {
        "mu_log_alpha": "Baseline Caution log(alpha)",
        "delta_log_alpha_ai": "AI Complacency Shift (Delta log alpha)",
        "mu_tau": "Baseline Non-Decision Time (tau, s)",
        "delta_tau_ai": "AI Reading Overhead (Delta tau, s)",
        "mu_delta_signal": "Human-Only Signal Drift (delta_0)",
        "delta_augment_ai": "True AI Augmentation (Delta delta)",
        "beta_bias_ai_logit": "Pre-Evidence Automation Bias (beta logit)",
        "lambda_advice_drift": "Advice-Congruency Drift Shift (lambda)",
    }

    az_sum = az.summary(idata, var_names=list(param_labels.keys()))
    n_div = int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else 0

    rec_rows = []
    for pname, label in param_labels.items():
        draws = idata.posterior[pname].values.ravel()
        t_val = float(truth[pname])
        mean_v = float(np.mean(draws))
        q05 = float(np.quantile(draws, 0.05))
        q95 = float(np.quantile(draws, 0.95))
        rec_rows.append(
            {
                "parameter": pname,
                "label": label,
                "true_value": t_val,
                "post_mean": mean_v,
                "q05": q05,
                "q95": q95,
                "covered_90": bool(q05 <= t_val <= q95),
                "rhat": float(az_sum.loc[pname, "r_hat"]),
                "ess_bulk": float(az_sum.loc[pname, "ess_bulk"]),
            }
        )
    rec_df = pd.DataFrame(rec_rows)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted Track B WDM fit in {elapsed:.1f}s (sampler: {idata.attrs.get('midas_sampler')}, "
          f"divergences: {n_div}, max R-hat: {rec_df['rhat'].max():.4f})")
    print("\n=== Track B Hierarchical WDM Parameter Recovery ===")
    print(
        rec_df[["parameter", "true_value", "post_mean", "q05", "q95", "covered_90", "rhat", "ess_bulk"]].to_string(
            index=False, float_format=lambda x: f"{x:7.3f}"
        )
    )
    print(f"90% CI Coverage: {int(rec_df['covered_90'].sum())}/{len(rec_df)} ({100.0 * rec_df['covered_90'].mean():.1f}%)")

    # Build crisp 2-panel Track B figure
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    ax0, ax1 = axes

    # Panel A: Observed behavioral RT distributions by condition (showing fast errors on AI-incongruent)
    for label, sub, col in [
        ("Human Only", df[df["ai_present"] == 0], "#5d6d7e"),
        ("AI Congruent (AI Correct)", df[df["ai_congruent"] == 1], "#2a7b4f"),
        ("AI Incongruent (AI Wrong)", df[df["ai_congruent"] == 0], "#c0392b"),
    ]:
        rts = np.clip(sub["rt"].to_numpy(), 0.0, 2.5)
        ax0.hist(
            rts,
            bins=28,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=col,
            label=f"{label} (Acc={sub['correct'].mean():.2f}, Med={sub['rt'].median():.2f}s)",
        )
    ax0.set_xlabel("Reaction Time (seconds)")
    ax0.set_ylabel("Density")
    ax0.set_title("A. Human-AI Choice & RT Signature\n(Congruent Speedup vs. Incongruent Error Collapse)")
    ax0.legend(fontsize=7.8, loc="upper right")
    ax0.grid(alpha=0.25)

    # Panel B: Ground-Truth vs Recovered Posterior Forest Plot for all 5 AI Mechanisms
    ai_params = rec_df[
        rec_df["parameter"].isin(
            [
                "delta_augment_ai",
                "lambda_advice_drift",
                "beta_bias_ai_logit",
                "delta_log_alpha_ai",
                "delta_tau_ai",
            ]
        )
    ].reset_index(drop=True)
    y_p = np.arange(len(ai_params))
    xerr = np.vstack(
        [
            ai_params["post_mean"] - ai_params["q05"],
            ai_params["q95"] - ai_params["post_mean"],
        ]
    )
    ax1.errorbar(
        ai_params["post_mean"],
        y_p,
        xerr=xerr,
        fmt="o",
        color="#1f5a96",
        ecolor="#1f5a96",
        capsize=4,
        markersize=7,
        label="WDM MIDAS Posterior Mean (90% CI)",
    )
    ax1.scatter(
        ai_params["true_value"],
        y_p,
        marker="D",
        color="#c0392b",
        s=55,
        zorder=5,
        label="True Generative Parameter",
    )
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax1.set_yticks(y_p)
    ax1.set_yticklabels(ai_params["label"], fontsize=8.3)
    ax1.set_xlabel("Parameter Estimate")
    ax1.set_title("B. Track B WDM Decomposition Recovery\n(Separates Augmentation, Caution, Bias, & Overhead)")
    ax1.legend(fontsize=7.8, loc="lower right")
    ax1.grid(alpha=0.25)

    fig.suptitle(
        f"Figure 4: Track B Human-AI Automation Bias WDM MIDAS "
        f"(4 chains x 500 draws via nutpie, max R-hat = {rec_df['rhat'].max():.4f}, {n_div} divergences)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / "fig4_track_b_wdm_recovery.png"
    fig.savefig(fig_path)
    plt.close(fig)

    payload = {
        "elapsed_seconds": elapsed,
        "sampler": idata.attrs.get("midas_sampler"),
        "n_trials": len(df),
        "n_participants": int(df["participant_id"].nunique()),
        "n_divergences": n_div,
        "max_rhat": float(rec_df["rhat"].max()),
        "min_ess_bulk": float(rec_df["ess_bulk"].min()),
        "coverage_90": float(rec_df["covered_90"].mean()),
        "behavioral_summary": behav,
        "recovery": rec_rows,
    }
    json_path = out_dir / "track_b_wdm_recovery_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Track B summary -> {json_path}")
    print(f"Saved Figure 4        -> {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
