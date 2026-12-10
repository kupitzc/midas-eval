"""Cross-Scaffold MIDAS Decomposition on Live Public `SWE-bench Verified` Logs.

Directly resolves the scaffold-confounding identifiability gap uncovered on METR:
pulls 21 real frontier submissions from `SWE-bench/experiments/evaluation/verified`
spanning 10 frontier models x 5 distinct scaffolds (`mini-v1`, `mini-v2`, `OpenHands`,
`Live-SWE-agent`, `Sonar`) across the exact same 500 verified GitHub issues
(10,500 trial outcomes), confirms `model x scaffold` bipartite connectedness via
`midas_eval.design`, and estimates base-model coding capability (`theta_m`) and
scaffold lift (`beta_s`) with hierarchical repo + issue random effects. The model is
additive: it assumes a scaffold shifts every model equally on the logit scale.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import expit

from midas_eval.design import audit_design_overlap

# Curated bipartite-connected cross-scaffold panel from SWE-bench/experiments/evaluation/verified
SWEBENCH_PANEL: list[tuple[str, str, str]] = [
    # (submission_dir, canonical_model, canonical_scaffold)
    # --- Claude Opus 4.5 (bridges ALL 5 scaffolds!) ---
    ("20251124_mini-v1.16.0_claude-opus-4-5-20251101", "Claude Opus 4.5", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_claude-4-5-opus-high", "Claude Opus 4.5", "mini-SWE-agent v2"),
    ("20251127_openhands_claude-opus-4-5", "Claude Opus 4.5", "OpenHands"),
    ("20251215_livesweagent_claude-opus-4-5", "Claude Opus 4.5", "Live-SWE-agent"),
    ("20251205_sonar-foundation-agent_claude-opus-4-5", "Claude Opus 4.5", "Sonar Foundation"),
    # --- Claude Sonnet 4.5 (bridges mini-v1, mini-v2, Sonar) ---
    ("20250929_mini-v1.13.3_sonnet-4-5-20250929", "Claude Sonnet 4.5", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_claude-4-5-sonnet-high", "Claude Sonnet 4.5", "mini-SWE-agent v2"),
    ("20251103_sonar-foundation-agent_claude-sonnet-4-5", "Claude Sonnet 4.5", "Sonar Foundation"),
    # --- Gemini 3 Pro (bridges mini-v1, Live-SWE-agent; note 20260226_mini-v2.0.0_gemini-3-pro-high
    #     has an upstream corrupted 0/500 resolved file in SWE-bench/experiments and is excluded!) ---
    ("20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", "Gemini 3 Pro", "mini-SWE-agent v1"),
    ("20251120_livesweagent_gemini-3-pro-preview", "Gemini 3 Pro", "Live-SWE-agent"),
    # --- GPT-5 (bridges mini-v1, OpenHands) ---
    ("20250807_mini-v1.7.0_gpt-5", "GPT-5", "mini-SWE-agent v1"),
    ("20250807_openhands_gpt5", "GPT-5", "OpenHands"),
    # --- GPT-5.2 (bridges mini-v1, mini-v2) ---
    ("20251211_mini-v1.17.2_gpt-5.2-2025-12-11-high", "GPT-5.2", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_gpt-5-2-high", "GPT-5.2", "mini-SWE-agent v2"),
    # --- Qwen3-Coder-480B (bridges mini-v1, OpenHands) ---
    ("20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct", "Qwen3-Coder-480B", "mini-SWE-agent v1"),
    ("20250805_openhands-Qwen3-Coder-480B-A35B-Instruct", "Qwen3-Coder-480B", "OpenHands"),
    # --- DeepSeek-V3.2 (bridges mini-v1, mini-v2) ---
    ("20251201_mini-v1.17.1_deepseek-v3.2-reasoner", "DeepSeek-V3.2", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_deepseek-3-2-high", "DeepSeek-V3.2", "mini-SWE-agent v2"),
    # --- Additional 2026 frontier anchors on mini-v2 ---
    ("20260217_mini-v2.0.0_claude-4-6-opus", "Claude Opus 4.6", "mini-SWE-agent v2"),
    ("20260217_mini-v2.0.0_kimi-k2-5-high", "Kimi K2.5", "mini-SWE-agent v2"),
    ("20260217_mini-v2.0.0_glm-5-high", "GLM-5", "mini-SWE-agent v2"),
]

RAW_BASE = "https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/verified"


def fetch_swebench_panel(cache_dir: Path) -> pd.DataFrame:
    """Download/cache `per_instance_details.json` or `results/results.json` across all 500 Verified issues."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sub_records: list[tuple[str, str, str, dict[str, dict]]] = []
    all_issues: set[str] = set()

    for sub_dir, model_name, scaffold_name in SWEBENCH_PANEL:
        local_f = cache_dir / f"{sub_dir}.json"
        if not local_f.exists():
            # Try `per_instance_details.json` first (gives resolved + cost + api_calls), else `results/results.json`
            fetched = None
            for rel_path, fmt in [
                ("per_instance_details.json", "per_instance"),
                ("results/results.json", "results"),
            ]:
                url = f"{RAW_BASE}/{sub_dir}/{rel_path}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "midas-eval/0.1"})
                    raw = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
                    fetched = {"format": fmt, "data": raw}
                    break
                except urllib.error.HTTPError:
                    continue
            if fetched is None:
                raise RuntimeError(f"Could not locate results JSON for SWE-bench submission {sub_dir}")
            local_f.write_text(json.dumps(fetched), encoding="utf-8")

        cached = json.loads(local_f.read_text(encoding="utf-8"))
        fmt = cached["format"]
        raw = cached["data"]
        per_inst: dict[str, dict] = {}
        if fmt == "per_instance":
            for iid, info in raw.items():
                all_issues.add(iid)
                per_inst[iid] = {
                    "resolved": int(bool(info.get("resolved", False))),
                    "cost": float(info["cost"]) if info.get("cost") is not None else np.nan,
                    "api_calls": float(info["api_calls"]) if info.get("api_calls") is not None else np.nan,
                }
        else:
            resolved_set = set(raw.get("resolved", []))
            all_issues |= resolved_set | set(raw.get("no_generation", [])) | set(raw.get("no_logs", []))
            for iid in resolved_set:
                per_inst[iid] = {"resolved": 1, "cost": np.nan, "api_calls": np.nan}

        if sum(v["resolved"] for v in per_inst.values()) == 0:
            raise ValueError(f"Upstream submission {sub_dir} has 0 resolved issues (corrupted artifact).")

        sub_records.append((sub_dir, model_name, scaffold_name, per_inst))

    issue_list = sorted(all_issues)
    if len(issue_list) != 500:
        print(f"Note: union across submissions yielded {len(issue_list)} verified issues.")

    rows = []
    for sub_dir, model_name, scaffold_name, per_inst in sub_records:
        for iid in issue_list:
            info = per_inst.get(iid, {"resolved": 0, "cost": np.nan, "api_calls": np.nan})
            repo = iid.rsplit("-", 1)[0]
            rows.append(
                {
                    "run_id": f"{sub_dir}__{iid}",
                    "model": model_name,
                    "scaffold": scaffold_name,
                    "suite": "SWE-bench-Verified",
                    "task_family": repo,
                    "task_id": iid,
                    "human_minutes": 60.0,
                    "score_binarized": int(info["resolved"]),
                    "cost_usd": info["cost"],
                    "api_calls": info["api_calls"],
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    cache_dir = repo_root / "data" / "raw" / "swebench_verified"
    out_dir = repo_root / "outputs"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Fetching {len(SWEBENCH_PANEL)} real SWE-bench Verified cross-scaffold submissions (500 issues each)...")
    df = fetch_swebench_panel(cache_dir)
    audit = audit_design_overlap(df)
    print("\n" + audit.format_report())
    print(
        f"\nModel x Scaffold submission matrix ({len(SWEBENCH_PANEL)} observed combinations of "
        f"{audit.model_scaffold_counts.size} possible; {df['task_id'].nunique()} issues per cell):"
    )
    print((audit.model_scaffold_counts // 500).to_string())

    if not audit.model_scaffold_connected:
        raise RuntimeError("Expected bipartite-connected model x scaffold matrix!")

    # Build integer indices
    models = tuple(sorted(df["model"].unique().tolist()))
    scaffolds = tuple(sorted(df["scaffold"].unique().tolist()))
    repos = tuple(sorted(df["task_family"].unique().tolist()))
    issues = tuple(sorted(df["task_id"].unique().tolist()))

    m_idx = df["model"].map({k: i for i, k in enumerate(models)}).to_numpy(dtype=int)
    s_idx = df["scaffold"].map({k: i for i, k in enumerate(scaffolds)}).to_numpy(dtype=int)
    r_idx = df["task_family"].map({k: i for i, k in enumerate(repos)}).to_numpy(dtype=int)
    j_idx = df["task_id"].map({k: i for i, k in enumerate(issues)}).to_numpy(dtype=int)
    y_obs = df["score_binarized"].to_numpy(dtype=int)

    coords = {
        "model": list(models),
        "scaffold": list(scaffolds),
        "repo": list(repos),
        "issue": list(issues),
    }

    print("\n2. Fitting Cross-Scaffold Hierarchical IRT MIDAS via Rust `nutpie` (4 chains x 4,000 draws)...")
    t_samp = time.perf_counter()
    with pm.Model(coords=coords):
        mu = pm.Normal("mu", mu=0.5, sigma=1.5)

        sigma_m = pm.HalfNormal("sigma_model", sigma=1.5)
        z_m = pm.Normal("z_model", mu=0.0, sigma=1.0, dims="model")
        theta_raw = z_m * sigma_m
        pm.Deterministic("theta_model", theta_raw - pt.mean(theta_raw), dims="model")

        beta_s = pm.ZeroSumNormal("beta_scaffold", sigma=1.0, dims="scaffold")

        sigma_r = pm.HalfNormal("sigma_repo", sigma=1.0)
        z_r = pm.Normal("z_repo", mu=0.0, sigma=1.0, dims="repo")
        u_repo = pm.Deterministic("u_repo", z_r * sigma_r, dims="repo")

        sigma_j = pm.HalfNormal("sigma_issue", sigma=2.5)
        z_j = pm.Normal("z_issue", mu=0.0, sigma=1.0, dims="issue")
        v_issue = pm.Deterministic("v_issue", z_j * sigma_j, dims="issue")

        eta = mu + theta_raw[m_idx] + beta_s[s_idx] + u_repo[r_idx] + v_issue[j_idx]
        pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta), observed=y_obs)

        idata = pm.sample(
            draws=4000,
            tune=2000,
            chains=4,
            random_seed=20261210,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )
    samp_sec = time.perf_counter() - t_samp

    az_sum = az.summary(idata, var_names=["mu", "theta_model", "beta_scaffold", "sigma_repo", "sigma_issue"])
    n_div = int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else 0
    max_rhat = float(az_sum["r_hat"].max())
    min_ess = float(az_sum["ess_bulk"].min())

    post = idata.posterior
    mu_d = post["mu"].values.reshape(-1)
    theta_d = post["theta_model"].values.reshape(-1, len(models))
    beta_d = post["beta_scaffold"].values.reshape(-1, len(scaffolds))
    u_r_d = post["u_repo"].values.reshape(-1, len(repos))
    v_j_d = post["v_issue"].values.reshape(-1, len(issues))

    # Counterfactual pass rate across all 500 issues standardized to the average scaffold (beta_s = 0)
    # Subsample 400 posterior draws for exact counterfactual issue-averaged resolve rate
    idx_sub = np.linspace(0, len(mu_d) - 1, 400, dtype=int)
    issue_repo = df.groupby("task_id", sort=True)["task_family"].first().map({k: i for i, k in enumerate(repos)}).to_numpy()
    issue_offset = u_r_d[idx_sub][:, issue_repo] + v_j_d[idx_sub]  # (400, 500)

    # Raw observed pass rate per submission
    sub_raw = (
        df.groupby(["model", "scaffold"], as_index=False)["score_binarized"]
        .mean()
        .rename(columns={"score_binarized": "raw_resolve_rate"})
    )

    model_rows = []
    for i_m, m_name in enumerate(models):
        th = theta_d[:, i_m]
        # Counterfactual resolve rate on neutral scaffold across all 500 issues
        eta_cf = mu_d[idx_sub, None] + theta_d[idx_sub, i_m : i_m + 1] + issue_offset
        cf_rate = expit(eta_cf).mean(axis=1)
        m_subs = sub_raw[sub_raw["model"] == m_name]
        model_rows.append(
            {
                "model": m_name,
                "n_scaffolds": len(m_subs),
                "raw_best_pct": 100.0 * float(m_subs["raw_resolve_rate"].max()),
                "raw_worst_pct": 100.0 * float(m_subs["raw_resolve_rate"].min()),
                "theta_mean": float(np.mean(th)),
                "theta_q05": float(np.quantile(th, 0.05)),
                "theta_q95": float(np.quantile(th, 0.95)),
                "std_resolve_pct": 100.0 * float(np.mean(cf_rate)),
                "std_q05_pct": 100.0 * float(np.quantile(cf_rate, 0.05)),
                "std_q95_pct": 100.0 * float(np.quantile(cf_rate, 0.95)),
            }
        )
    model_df = pd.DataFrame(model_rows).sort_values("theta_mean", ascending=False).reset_index(drop=True)

    # Scaffold engineering lift: relative to average scaffold (beta_s = 0), expressed in logits AND
    # counterfactual percentage points on a reference frontier model (Claude Opus 4.5 across all 500 issues!)
    ref_m_idx = models.index("Claude Opus 4.5")
    base_eta_ref = mu_d[idx_sub, None] + theta_d[idx_sub, ref_m_idx : ref_m_idx + 1] + issue_offset
    base_rate_ref = expit(base_eta_ref).mean(axis=1)

    scaf_rows = []
    for i_s, s_name in enumerate(scaffolds):
        bs = beta_d[:, i_s]
        cf_s_rate = expit(base_eta_ref + beta_d[idx_sub, i_s : i_s + 1]).mean(axis=1)
        pp_lift = 100.0 * (cf_s_rate - base_rate_ref)
        scaf_rows.append(
            {
                "scaffold": s_name,
                "n_models": int((audit.model_scaffold_counts[s_name] > 0).sum()),
                "beta_logit_mean": float(np.mean(bs)),
                "beta_q05": float(np.quantile(bs, 0.05)),
                "beta_q95": float(np.quantile(bs, 0.95)),
                "pp_lift_mean": float(np.mean(pp_lift)),
                "pp_lift_q05": float(np.quantile(pp_lift, 0.05)),
                "pp_lift_q95": float(np.quantile(pp_lift, 0.95)),
            }
        )
    scaf_df = pd.DataFrame(scaf_rows).sort_values("beta_logit_mean", ascending=False).reset_index(drop=True)

    print(
        f"\nCompleted SWE-bench Verified cross-scaffold MIDAS in {samp_sec:.1f}s "
        f"(max R-hat = {max_rhat:.4f}, min ESS = {min_ess:.1f}, divergences = {n_div})"
    )
    print("\n=== SCAFFOLD ENGINEERING LIFT (Holding Base Model & All 500 Issues Constant) ===")
    print(scaf_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("\n=== SCAFFOLD-ADJUSTED BASE-MODEL CAPABILITY (Standardized Across All 500 Issues) ===")
    print(model_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # Pairwise posterior ordering probabilities for key rank comparisons
    ordering_probs: dict[str, float] = {}
    for m_hi, m_lo in [
        ("GPT-5.2", "Claude Sonnet 4.5"),
        ("Claude Opus 4.5", "Gemini 3 Pro"),
        ("Claude Opus 4.5", "Claude Opus 4.6"),
        ("Claude Opus 4.6", "GPT-5.2"),
    ]:
        if m_hi in models and m_lo in models:
            p_gt = float(np.mean(theta_d[:, models.index(m_hi)] > theta_d[:, models.index(m_lo)]))
            ordering_probs[f"P({m_hi} > {m_lo})"] = p_gt
    if "OpenHands" in scaffolds and "mini-SWE-agent v1" in scaffolds:
        ordering_probs["P(OpenHands > mini-SWE-agent v1)"] = float(
            np.mean(beta_d[:, scaffolds.index("OpenHands")] > beta_d[:, scaffolds.index("mini-SWE-agent v1")])
        )
    print("\n=== PAIRWISE POSTERIOR ORDERING PROBABILITIES ===")
    for k, v in ordering_probs.items():
        print(f"  {k}: {v:.4f}")

    # --- Render crisp 2-panel Figure 6 ---
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)
    ax0, ax1 = axes

    # Panel A: Scaffold Engineering Lift (Percentage Points on Standardized 500 Issues)
    s_plot = scaf_df.iloc[::-1].reset_index(drop=True)
    ys = np.arange(len(s_plot))
    s_cols = ["#2a7b4f" if v >= 0 else "#c0392b" for v in s_plot["pp_lift_mean"]]
    s_err = np.vstack(
        [
            s_plot["pp_lift_mean"] - s_plot["pp_lift_q05"],
            s_plot["pp_lift_q95"] - s_plot["pp_lift_mean"],
        ]
    )
    ax0.barh(ys, s_plot["pp_lift_mean"], color=s_cols, alpha=0.82, height=0.55)
    ax0.errorbar(s_plot["pp_lift_mean"], ys, xerr=s_err, fmt="none", ecolor="#222222", capsize=4, elinewidth=1.3)
    ax0.axvline(0.0, color="#222222", linewidth=1.1)
    ax0.set_yticks(ys)
    ax0.set_yticklabels(
        [f"{r['scaffold']} (n={int(r['n_models'])} models)" for _, r in s_plot.iterrows()],
        fontsize=8.6,
    )
    ax0.set_xlabel("Counterfactual Scaffold Lift (Percentage Points vs. Mean Harness, 90% CI)")
    ax0.set_title("A. Average Scaffold Lift, Scaled to Claude Opus 4.5\n(Assumes Equal Logit Lift for Every Model)")
    ax0.grid(alpha=0.25, axis="x")

    # Panel B: Scaffold-Adjusted Base-Model Resolve Rate vs Raw Observed Range
    m_plot = model_df.iloc[::-1].reset_index(drop=True)
    ym = np.arange(len(m_plot))
    m_err = np.vstack(
        [
            m_plot["std_resolve_pct"] - m_plot["std_q05_pct"],
            m_plot["std_q95_pct"] - m_plot["std_resolve_pct"],
        ]
    )
    ax1.errorbar(
        m_plot["std_resolve_pct"],
        ym,
        xerr=m_err,
        fmt="o",
        color="#1f5a96",
        ecolor="#1f5a96",
        capsize=3,
        markersize=6.5,
        label="MIDAS Scaffold-Standardized Resolve % (90% CI)",
    )
    ax1.scatter(
        m_plot["raw_best_pct"],
        ym,
        marker=">",
        color="#2a7b4f",
        s=42,
        zorder=5,
        label="Raw Observed Best-Scaffold %",
    )
    ax1.scatter(
        m_plot["raw_worst_pct"],
        ym,
        marker="<",
        color="#c0392b",
        s=42,
        zorder=5,
        label="Raw Observed Worst-Scaffold %",
    )
    ax1.set_yticks(ym)
    ax1.set_yticklabels(
        [f"{r['model']} ({int(r['n_scaffolds'])} scaf)" for _, r in m_plot.iterrows()],
        fontsize=8.3,
    )
    ax1.set_xlabel("SWE-bench Verified Resolve Rate (%)")
    ax1.set_title("B. Base-Model Capability Adjusted for Scaffold\n(Triangles Show Raw Spread Across Scaffolds)")
    ax1.legend(fontsize=7.6, loc="upper left")
    ax1.grid(alpha=0.25)

    fig.suptitle(
        f"Figure 6: Cross-Scaffold SWE-bench Verified MIDAS Decomposition\n"
        f"(N = {len(df):,} trials; {len(SWEBENCH_PANEL)} observed model-scaffold pairs of "
        f"{len(models) * len(scaffolds)} across {len(models)} models & {len(scaffolds)} scaffolds x {len(issues)} issues | "
        f"max R-hat = {max_rhat:.4f} | {n_div} divergences)",
        fontsize=10.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig_out = out_dir / "fig6_swebench_cross_scaffold_midas.png"
    fig_doc = fig_dir / "fig6_swebench_cross_scaffold_midas.png"
    fig.savefig(fig_out)
    fig.savefig(fig_doc)
    plt.close(fig)

    payload = {
        "sampling_seconds": samp_sec,
        "total_seconds": time.perf_counter() - t0,
        "n_trials": len(df),
        "n_observed_cells": len(SWEBENCH_PANEL),
        "n_models": len(models),
        "n_scaffolds": len(scaffolds),
        "n_issues": len(issues),
        "model_scaffold_connected": audit.model_scaffold_connected,
        "n_divergences": n_div,
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess,
        "scaffolds": scaf_rows,
        "models": model_rows,
        "posterior_ordering_probabilities": ordering_probs,
    }
    json_path = out_dir / "swebench_cross_scaffold_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved SWE-bench summary -> {json_path}")
    print(f"Saved Figure 6          -> {fig_doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
