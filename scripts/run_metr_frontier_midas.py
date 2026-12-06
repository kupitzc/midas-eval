"""Live Track A MIDAS-Eval fit on METR's public `time-horizon-1-1` frontier dataset.

Applies Joint Hierarchical IRT + Exact Right-Censored Log-Tokens MIDAS across all
20 AI agent systems (23,233 clean trials across HCAST, RE-Bench, and SWAA; 79 task
families; 228 unique tasks; 1,083 right-censored usageLimits/time_limit compute caps).

Design-audit note:
  Because `model x scaffold` is bipartite-disconnected in METR's raw logs (OpenAI
  reasoning models run on `triframe_agent`, whereas Anthropic/Google models run on
  `react`), `include_scaffold_effects=False` is set explicitly so model-level
  parameters represent the identifiable agent-system estimand (model + default harness)
  rather than prior-confounded main effects.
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
    fit_agent_midas,
    summarize_agent_posteriors,
)
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl


def _assign_scaffold_regime(df: pd.DataFrame) -> dict[str, str]:
    """Label each AI model by its primary non-SWAA HCAST/RE-Bench harness family."""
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


def _render_frontier_plot(
    merged: pd.DataFrame,
    fam_df: pd.DataFrame,
    n_trials: int,
    n_models: int,
    n_tasks: int,
    n_cens: int,
    fig_path: Path,
) -> None:
    """Render the 3-panel frontier MIDAS-Eval summary figure."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8), dpi=150)
    ax0, ax1, ax2 = axes

    color_map = {
        "triframe (OpenAI reasoning)": "#c0392b",
        "react (Anthropic / Google / GPT-4)": "#1f5a96",
    }

    # Panel 1: Frontier Capability (theta) vs Right-Censored Compute Expenditure (psi)
    for regime_label, legend_label, col in [
        ("react (Anthropic / Google / GPT-4)", "react (Anthropic / Google / GPT-4)", "#1f5a96"),
        ("triframe (OpenAI reasoning)", "triframe (OpenAI reasoning)", "#c0392b"),
        ("legacy", "legacy (modular-public / duet)", "#6c7a89"),
    ]:
        if regime_label == "legacy":
            sub = merged[~merged["scaffold_regime"].isin(color_map)]
        else:
            sub = merged[merged["scaffold_regime"] == regime_label]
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
            alpha=0.85,
            elinewidth=1.0,
            capsize=2,
            markersize=6,
            label=legend_label,
        )

    label_offsets: dict[str, tuple[int, int]] = {
        "Claude Opus 4.6 (Inspect)": (-72, 6),
        "Claude Opus 4.5 (Inspect)": (-74, -12),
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
        "GPT-4 0314": (-54, -10),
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

    # Panel 2: MIDAS Pooled 50% Time Horizon vs Unpooled Logistic H50 (Top 12 Models)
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

    # Panel 3: Task Families Breaking the human_minutes Scaling Law (Hardest 6 vs Easiest 6)
    extremes = pd.concat([fam_df.head(6), fam_df.tail(6)], ignore_index=True)
    y_f = np.arange(len(extremes))
    f_colors = ["#b83b3b" if v < 0 else "#2a7b4f" for v in extremes["u_fam_mean"]]
    f_err = np.vstack(
        [
            extremes["u_fam_mean"] - extremes["u_fam_q05"],
            extremes["u_fam_q95"] - extremes["u_fam_mean"],
        ]
    )
    ax2.barh(y_f, extremes["u_fam_mean"], color=f_colors, alpha=0.80, height=0.65)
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
        f"MIDAS-Eval on METR Frontier Agent Logs "
        f"(N = {n_trials:,} trials, {n_models} AI models, {n_tasks} tasks, {n_cens:,} right-censored runs)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metr_frontier_midas_summary.json"
    fig_path = out_dir / "metr_frontier_midas_analysis.png"

    if "--replot-only" in sys.argv and json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        merged = pd.DataFrame(saved["models"])
        fam_df = pd.concat(
            [pd.DataFrame(saved["hardest_families"]), pd.DataFrame(saved["easiest_families"])],
            ignore_index=True,
        ).sort_values("u_fam_mean")
        _render_frontier_plot(
            merged,
            fam_df,
            saved["n_trials"],
            saved["n_models"],
            saved["n_tasks"],
            saved["n_right_censored"],
            fig_path,
        )
        print(f"Replotted clean figure -> {fig_path}")
        return 0

    t0 = time.perf_counter()
    raw_path = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"

    fetch_metr_runs_jsonl(raw_path, overwrite=False)
    df_all = load_metr_runs_jsonl(raw_path, compute_metric="tokens", drop_fatal_errors=True)

    # Fit across all 20 AI agent systems (exclude human baselines which have no token counts)
    df_ai = df_all[df_all["model"] != "human"].reset_index(drop=True)
    regimes = _assign_scaffold_regime(df_ai)

    design = build_agent_design(df_ai, drop_fatal_errors=True)
    print(design.audit.format_report())

    print("\nComputing naive pass-rate & unpooled logistic H50 baselines...")
    baselines = compute_naive_baselines(design)

    print(
        "\nFitting Track A Joint MIDAS (Binomial-aggregated IRT + Right-Censored Log-Tokens, "
        "LKJ capability-compute covariance, task-family & task random effects) via nutpie..."
    )
    cfg = AgentMidasConfig(
        include_compute_submodel=True,
        couple_model_effects=True,
        include_model_horizon_slopes=True,
        include_scaffold_effects=False,  # Confounded with model family; audited explicitly above
        include_suite_effects=True,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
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

    elapsed = time.perf_counter() - t0
    post_df, diag = summarize_agent_posteriors(idata, design, hdi_prob=0.90)
    ppc_df = compute_horizon_ppc_table(idata, design, n_bins=6)

    merged = (
        baselines.merge(post_df, on="model")
        .sort_values("h50_median_min", ascending=False)
        .reset_index(drop=True)
    )
    merged["scaffold_regime"] = merged["model"].map(regimes)
    # Token-adjusted efficiency residual: capability above/below linear expectation from log-tokens
    coef = np.polyfit(merged["psi_mean"], merged["theta_mean"], 1)
    merged["cap_per_compute_resid"] = merged["theta_mean"] - np.polyval(coef, merged["psi_mean"])
    # Relative token multiplier vs geometric mean across the 20 models
    merged["rel_token_mult"] = np.exp(merged["psi_mean"])

    # Extract hardest & easiest task families BEYOND what human_minutes predicts
    u_fam_draws = idata.posterior["u_fam_acc"].values.reshape(-1, len(design.task_families))
    fam_df = pd.DataFrame(
        {
            "task_family": list(design.task_families),
            "u_fam_mean": u_fam_draws.mean(axis=0),
            "u_fam_q05": np.quantile(u_fam_draws, 0.05, axis=0),
            "u_fam_q95": np.quantile(u_fam_draws, 0.95, axis=0),
        }
    ).sort_values("u_fam_mean")

    # Suite-level offsets beyond human_minutes
    alpha_suite_draws = idata.posterior["alpha_acc_suite"].values.reshape(-1, len(design.suites))
    suite_df = pd.DataFrame(
        {
            "suite": list(design.suites),
            "alpha_acc_mean": alpha_suite_draws.mean(axis=0),
            "alpha_acc_q05": np.quantile(alpha_suite_draws, 0.05, axis=0),
            "alpha_acc_q95": np.quantile(alpha_suite_draws, 0.95, axis=0),
        }
    )

    print(f"\nCompleted live METR fit in {elapsed:.1f}s (sampler: {idata.attrs.get('midas_sampler')})")
    print("\n=== MCMC & Conditional PPC Diagnostics ===")
    for k, v in diag.items():
        print(f"  {k}: {v:.4f}")

    cols = [
        "model",
        "h50_median_min",
        "h50_q05_min",
        "h50_q95_min",
        "unpooled_h50_minutes",
        "theta_mean",
        "psi_mean",
        "rel_token_mult",
        "censored_rate",
    ]
    print("\n=== Live METR Frontier Posteriors (Sorted by MIDAS 50% Time Horizon) ===")
    print(merged[cols].to_string(index=False, float_format=lambda x: f"{x:7.2f}"))

    print("\n=== Suite-Level Difficulty Offsets Beyond human_minutes (Zero-Sum Logit) ===")
    print(suite_df.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    print("\n=== Hardest 6 Task Families for AI Relative to human_minutes (Negative = Harder than Humans) ===")
    print(fam_df.head(6).to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    print("\n=== Easiest 6 Task Families for AI Relative to human_minutes (Positive = Easier than Humans) ===")
    print(fam_df.tail(6).iloc[::-1].to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    print("\n=== Conditional Posterior Predictive Check (6 Horizon Quantile Bins) ===")
    print(ppc_df.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    _render_frontier_plot(
        merged,
        fam_df,
        design.audit.n_trials,
        design.audit.n_models,
        design.audit.n_tasks,
        design.audit.n_right_censored,
        fig_path,
    )

    payload = {
        "elapsed_seconds": elapsed,
        "sampler": idata.attrs.get("midas_sampler"),
        "n_trials": design.audit.n_trials,
        "n_models": design.audit.n_models,
        "n_tasks": design.audit.n_tasks,
        "n_right_censored": design.audit.n_right_censored,
        "diagnostics": diag,
        "suite_offsets": suite_df.to_dict(orient="records"),
        "models": merged.to_dict(orient="records"),
        "hardest_families": fam_df.head(8).to_dict(orient="records"),
        "easiest_families": fam_df.tail(8).iloc[::-1].to_dict(orient="records"),
        "horizon_ppc": ppc_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved live METR summary -> {json_path}")
    print(f"Saved live METR figure  -> {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
