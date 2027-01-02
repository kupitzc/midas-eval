"""Bomb #3: Fit & Validate the Unified Frontier Capability Manifold (METR x SWE-bench Verified).

Pools 37,733 real frontier trials across 25 AI models, 4 benchmark suites (HCAST,
RE-Bench, SWAA, SWE-bench-Verified), 7 bipartite-connected SWE-bench scaffolds, and
728 unique tasks with 11 exact cross-benchmark bridge models spanning 2024–2026:
  GPT-4o, Claude 3.5 Sonnet (Old & New), Claude 3.7 Sonnet, Claude 4 Opus, o3,
  GPT-5, Gemini 3 Pro, Claude Opus 4.5, GPT-5.2, Claude Opus 4.6.

Runs:
  1. Full 4-chain Unified LKJ Manifold fit (`nutpie`) -> latent transfer correlation
     `rho_metr_swe`, general frontier factor `g`, benchmark-specialization divergence
     `Delta = z(SWE) - z(METR)`, and zero-shot cross-benchmark imputation for single-
     benchmark models (`GLM-5`, `Kimi K2.5`, `DeepSeek-V3.2`, `GPT-5.3-Codex`, etc.).
  2. Held-Out Bridge Cross-Benchmark Imputation Validation: masks ALL SWE-bench data
     for 4 real bridge models spanning the capability spectrum (`Claude Opus 4.5`,
     `GPT-5.2`, `Claude 4 Opus`, `Claude 3.5 Sonnet (New)`), refits the manifold, and
     evaluates zero-shot SWE-bench prediction accuracy & 90% CI coverage purely from METR!
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import expit

from midas_eval.design import audit_design_overlap
from midas_eval.models.unified_manifold import (
    build_unified_manifold_model,
    prepare_unified_manifold_data,
    recover_swe_issue_intercept_draws,
    summarize_unified_manifold,
)
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl

RAW_SWE_BASE = "https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/verified"

# Canonical name mapping harmonizing METR `alias` names -> unified cross-benchmark model names
METR_NAME_MAP: dict[str, str] = {
    "Claude 3 Opus (Inspect)": "Claude 3 Opus",
    "Claude 3.5 Sonnet (Old) (Inspect)": "Claude 3.5 Sonnet (Old)",
    "Claude 3.5 Sonnet (New) (Inspect)": "Claude 3.5 Sonnet (New)",
    "Claude 3.7 Sonnet (Inspect)": "Claude 3.7 Sonnet",
    "Claude 4 Opus (Inspect)": "Claude 4 Opus",
    "Claude 4.1 Opus (Inspect)": "Claude 4.1 Opus",
    "Claude Opus 4.5 (Inspect)": "Claude Opus 4.5",
    "Claude Opus 4.6 (Inspect)": "Claude Opus 4.6",
    "GPT-4 0314": "GPT-4 0314",
    "GPT-4 1106 (Inspect)": "GPT-4 1106",
    "GPT-4 Turbo (Inspect)": "GPT-4 Turbo",
    "GPT-4o (Inspect)": "GPT-4o",
    "GPT-5 (Inspect)": "GPT-5",
    "GPT-5.1-Codex-Max (Inspect)": "GPT-5.1-Codex-Max",
    "GPT-5.2": "GPT-5.2",
    "GPT-5.3-Codex": "GPT-5.3-Codex",
    "Gemini 3 Pro": "Gemini 3 Pro",
    "o1 (Inspect)": "o1",
    "o1-preview": "o1-preview",
    "o3 (Inspect)": "o3",
}

# 29 verified SWE-bench submissions spanning 16 models x 7 connected scaffolds (11 METR bridges!)
UNIFIED_SWE_PANEL: list[tuple[str, str, str]] = [
    # --- Historical & mid-era METR bridge models (connecting SWE-agent & Anthropic Tools!) ---
    ("20240728_sweagent_gpt4o", "GPT-4o", "SWE-agent"),
    ("20240620_sweagent_claude3.5sonnet", "Claude 3.5 Sonnet (Old)", "SWE-agent"),
    ("20241022_tools_claude-3-5-sonnet-updated", "Claude 3.5 Sonnet (New)", "Anthropic Tools"),
    ("20250225_sweagent_claude-3-7-sonnet", "Claude 3.7 Sonnet", "SWE-agent"),
    ("20250224_tools_claude-3-7-sonnet", "Claude 3.7 Sonnet", "Anthropic Tools"),
    ("20250522_tools_claude-4-opus", "Claude 4 Opus", "Anthropic Tools"),
    ("20250802_mini-v1.0.0_claude-4-opus-20250514", "Claude 4 Opus", "mini-SWE-agent v1"),
    ("20250726_mini-v1.0.0_o3-2025-04-16", "o3", "mini-SWE-agent v1"),
    # --- 2025–2026 Frontier METR bridges ---
    ("20250807_mini-v1.7.0_gpt-5", "GPT-5", "mini-SWE-agent v1"),
    ("20250807_openhands_gpt5", "GPT-5", "OpenHands"),
    ("20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", "Gemini 3 Pro", "mini-SWE-agent v1"),
    ("20251120_livesweagent_gemini-3-pro-preview", "Gemini 3 Pro", "Live-SWE-agent"),
    ("20251124_mini-v1.16.0_claude-opus-4-5-20251101", "Claude Opus 4.5", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_claude-4-5-opus-high", "Claude Opus 4.5", "mini-SWE-agent v2"),
    ("20251127_openhands_claude-opus-4-5", "Claude Opus 4.5", "OpenHands"),
    ("20251215_livesweagent_claude-opus-4-5", "Claude Opus 4.5", "Live-SWE-agent"),
    ("20251205_sonar-foundation-agent_claude-opus-4-5", "Claude Opus 4.5", "Sonar Foundation"),
    ("20251211_mini-v1.17.2_gpt-5.2-2025-12-11-high", "GPT-5.2", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_gpt-5-2-high", "GPT-5.2", "mini-SWE-agent v2"),
    ("20260217_mini-v2.0.0_claude-4-6-opus", "Claude Opus 4.6", "mini-SWE-agent v2"),
    # --- SWE-bench-only models (zero-shot METR H50 imputed via the unified manifold!) ---
    ("20250929_mini-v1.13.3_sonnet-4-5-20250929", "Claude Sonnet 4.5", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_claude-4-5-sonnet-high", "Claude Sonnet 4.5", "mini-SWE-agent v2"),
    ("20251103_sonar-foundation-agent_claude-sonnet-4-5", "Claude Sonnet 4.5", "Sonar Foundation"),
    ("20251201_mini-v1.17.1_deepseek-v3.2-reasoner", "DeepSeek-V3.2", "mini-SWE-agent v1"),
    ("20260217_mini-v2.0.0_deepseek-3-2-high", "DeepSeek-V3.2", "mini-SWE-agent v2"),
    ("20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct", "Qwen3-Coder-480B", "mini-SWE-agent v1"),
    ("20250805_openhands-Qwen3-Coder-480B-A35B-Instruct", "Qwen3-Coder-480B", "OpenHands"),
    ("20260217_mini-v2.0.0_glm-5-high", "GLM-5", "mini-SWE-agent v2"),
    ("20260217_mini-v2.0.0_kimi-k2-5-high", "Kimi K2.5", "mini-SWE-agent v2"),
]


def load_unified_swebench(cache_dir: Path) -> pd.DataFrame:
    """Download/cache all 29 verified SWE-bench submissions on the exact 500 verified issues."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sub_records: list[tuple[str, str, str, dict[str, int]]] = []
    all_issues: set[str] = set()

    for sub_dir, model_name, scaffold_name in UNIFIED_SWE_PANEL:
        local_f = cache_dir / f"{sub_dir}.json"
        if not local_f.exists():
            fetched = None
            for rel_path, fmt in [
                ("per_instance_details.json", "per_instance"),
                ("results/results.json", "results"),
            ]:
                url = f"{RAW_SWE_BASE}/{sub_dir}/{rel_path}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "midas-eval/0.1"})
                    raw = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
                    fetched = {"format": fmt, "data": raw}
                    break
                except urllib.error.HTTPError:
                    continue
            if fetched is None:
                raise RuntimeError(f"Missing SWE-bench results for {sub_dir}")
            local_f.write_text(json.dumps(fetched), encoding="utf-8")

        cached = json.loads(local_f.read_text(encoding="utf-8"))
        fmt, raw = cached["format"], cached["data"]
        per_inst: dict[str, int] = {}
        if fmt == "per_instance":
            for iid, info in raw.items():
                all_issues.add(iid)
                per_inst[iid] = int(bool(info.get("resolved", False)))
        else:
            res_set = set(raw.get("resolved", []))
            all_issues |= res_set | set(raw.get("no_generation", [])) | set(raw.get("no_logs", []))
            for iid in res_set:
                per_inst[iid] = 1
        if sum(per_inst.values()) == 0:
            raise ValueError(f"Zero resolved issues in {sub_dir} (corrupted artifact).")
        sub_records.append((sub_dir, model_name, scaffold_name, per_inst))

    issue_list = sorted(all_issues)
    rows = []
    for sub_dir, model_name, scaffold_name, per_inst in sub_records:
        for iid in issue_list:
            rows.append(
                {
                    "run_id": f"{sub_dir}__{iid}",
                    "model": model_name,
                    "scaffold": scaffold_name,
                    "suite": "SWE-bench-Verified",
                    "task_family": iid.rsplit("-", 1)[0],
                    "task_id": iid,
                    "human_minutes": 60.0,
                    "score_binarized": int(per_inst.get(iid, 0)),
                }
            )
    return pd.DataFrame(rows)


def fit_swe_only_reference(swe_df: pd.DataFrame, *, seed: int = 20261207) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit a standalone SWE-bench-only cross-scaffold IRT model (ZERO METR data).

    Used to construct an independent, METR-free scaffold-standardized reference target
    for the held-out cross-benchmark prediction check.
    """
    models = tuple(sorted(swe_df["model"].unique().tolist()))
    scaffolds = tuple(sorted(swe_df["scaffold"].unique().tolist()))
    repos = tuple(sorted(swe_df["task_family"].unique().tolist()))
    issues = tuple(sorted(swe_df["task_id"].unique().tolist()))

    m_map = {k: i for i, k in enumerate(models)}
    s_map = {k: i for i, k in enumerate(scaffolds)}
    r_map = {k: i for i, k in enumerate(repos)}
    j_map = {k: i for i, k in enumerate(issues)}

    m_idx = swe_df["model"].map(m_map).to_numpy(dtype=int)
    s_idx = swe_df["scaffold"].map(s_map).to_numpy(dtype=int)
    r_idx = swe_df["task_family"].map(r_map).to_numpy(dtype=int)
    j_idx = swe_df["task_id"].map(j_map).to_numpy(dtype=int)
    y_obs = swe_df["score_binarized"].to_numpy(dtype=int)

    coords = {
        "model": list(models),
        "swe_scaffold": list(scaffolds),
        "swe_repo": list(repos),
        "swe_issue": list(issues),
    }
    with pm.Model(coords=coords):
        mu_swe = pm.Normal("mu_swe", mu=0.5, sigma=1.5)
        sigma_m = pm.HalfNormal("sigma_model", sigma=2.0)
        z_m = pm.Normal("z_model", mu=0.0, sigma=1.0, dims="model")
        theta_raw = pm.Deterministic("theta_swe_raw", z_m * sigma_m, dims="model")
        beta_s = pm.ZeroSumNormal("beta_swe_scaffold", sigma=1.0, dims="swe_scaffold")
        sigma_r = pm.HalfNormal("sigma_swe_repo", sigma=1.0)
        z_r = pm.Normal("z_swe_repo", mu=0.0, sigma=1.0, dims="swe_repo")
        u_r = pm.Deterministic("u_swe_repo", z_r * sigma_r, dims="swe_repo")
        sigma_j = pm.HalfNormal("sigma_swe_issue", sigma=2.5)
        z_j = pm.Normal("z_swe_issue", mu=0.0, sigma=1.0, dims="swe_issue")
        v_j = pm.Deterministic("v_swe_issue", z_j * sigma_j, dims="swe_issue")

        eta = mu_swe + theta_raw[m_idx] + beta_s[s_idx] + u_r[r_idx] + v_j[j_idx]
        pm.Bernoulli("y_swe_obs", p=pm.math.sigmoid(eta), observed=y_obs)

        idata = pm.sample(
            draws=500,
            tune=500,
            chains=2,
            random_seed=seed,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )

    post = idata.posterior
    mu_d = post["mu_swe"].values.reshape(-1)
    idx_sub = np.linspace(0, len(mu_d) - 1, min(400, len(mu_d)), dtype=int)
    theta_d = post["theta_swe_raw"].values.reshape(-1, len(models))[idx_sub]
    u_d = post["u_swe_repo"].values.reshape(-1, len(repos))[idx_sub]
    v_d = post["v_swe_issue"].values.reshape(-1, len(issues))[idx_sub]
    issue_repo = swe_df.groupby("task_id", sort=True)["task_family"].first().map(r_map).to_numpy(dtype=int)
    issue_offset = u_d[:, issue_repo] + v_d

    rows = []
    for i, m_name in enumerate(models):
        cf = expit(mu_d[idx_sub, None] + theta_d[:, i : i + 1] + issue_offset).mean(axis=1)
        rows.append(
            {
                "model": m_name,
                "swe_only_std_pct": 100.0 * float(np.mean(cf)),
                "swe_only_q05_pct": 100.0 * float(np.quantile(cf, 0.05)),
                "swe_only_q95_pct": 100.0 * float(np.quantile(cf, 0.95)),
            }
        )
    az_sum = az.summary(idata, var_names=["mu_swe", "sigma_model", "beta_swe_scaffold"])
    n_div = int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else 0
    diag = {
        "max_rhat": float(az_sum["r_hat"].max()),
        "min_ess_bulk": float(az_sum["ess_bulk"].min()),
        "n_divergences": float(n_div),
    }
    return pd.DataFrame(rows), diag


def evaluate_heldout_raw_submissions(idata_val, uni_val, swe_heldout_df: pd.DataFrame) -> pd.DataFrame:
    """Predict strictly observable raw resolve rates (k/500) on held-out submissions using ONLY `idata_val`."""
    post = idata_val.posterior
    mu_d = post["mu_swe"].values.reshape(-1)
    idx_sub = np.linspace(0, len(mu_d) - 1, min(400, len(mu_d)), dtype=int)
    z_m_d = post["z_manifold"].values.reshape(-1, len(uni_val.models), 2)[idx_sub]
    chol_packed = post["manifold_chol"].values.reshape(-1, 3)[idx_sub]
    l10, l11 = chol_packed[:, 1], chol_packed[:, 2]
    theta_swe_raw_d = l10[:, None] * z_m_d[:, :, 0] + l11[:, None] * z_m_d[:, :, 1]
    beta_s_d = post["beta_swe_scaffold"].values.reshape(-1, len(uni_val.swe_scaffolds))[idx_sub]
    u_r_d = post["u_swe_repo"].values.reshape(-1, len(uni_val.swe_repos))[idx_sub]
    v_j_d = recover_swe_issue_intercept_draws(idata_val, uni_val, idx_sub=idx_sub)

    m_map = {k: i for i, k in enumerate(uni_val.models)}
    s_map = {k: i for i, k in enumerate(uni_val.swe_scaffolds)}
    r_map = {k: i for i, k in enumerate(uni_val.swe_repos)}
    j_map = {k: i for i, k in enumerate(uni_val.swe_issues)}

    rows = []
    for (m_name, s_name), grp in swe_heldout_df.groupby(["model", "scaffold"], sort=True):
        obs_rate_pct = 100.0 * float(grp["score_binarized"].mean())
        n_issues = len(grp)
        m_i = m_map[str(m_name)]
        s_i = s_map[str(s_name)]
        r_idx = grp["task_family"].map(r_map).to_numpy(dtype=int)
        j_idx = grp["task_id"].map(j_map).to_numpy(dtype=int)
        eta = (
            mu_d[idx_sub, None]
            + theta_swe_raw_d[:, m_i : m_i + 1]
            + beta_s_d[:, s_i : s_i + 1]
            + u_r_d[:, r_idx]
            + v_j_d[:, j_idx]
        )
        # Include finite-sample Binomial outcome draws across the 500 issues for true predictive intervals
        rng = np.random.default_rng(20261208 + m_i * 17 + s_i)
        p_mat = expit(eta)
        y_rep = rng.binomial(1, p_mat).mean(axis=1) * 100.0
        pred_mean = float(np.mean(y_rep))
        pred_q05 = float(np.quantile(y_rep, 0.05))
        pred_q95 = float(np.quantile(y_rep, 0.95))
        rows.append(
            {
                "model": str(m_name),
                "scaffold": str(s_name),
                "n_issues": int(n_issues),
                "observed_raw_pct": obs_rate_pct,
                "predicted_raw_pct": pred_mean,
                "pred_q05_pct": pred_q05,
                "pred_q95_pct": pred_q95,
                "abs_err_pp": abs(pred_mean - obs_rate_pct),
                "covered_90": bool(pred_q05 <= obs_rate_pct <= pred_q95),
            }
        )
    return pd.DataFrame(rows)


def _render_fig7_unified(
    model_df: pd.DataFrame,
    val_comp: pd.DataFrame,
    diag_full: dict,
    n_trials_total: int,
    n_models: int,
    n_bridge: int,
    fig_out: Path,
    fig_doc: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 6.0), dpi=160)
    ax0, ax1, ax2 = axes

    cov_styles = {
        "Bridge (Both)": ("#1f5a96", "o", 6.8, 0.92),
        "METR Only": ("#c0392b", "^", 5.8, 0.72),
        "SWE-bench Only": ("#2a7b4f", "s", 5.8, 0.78),
    }
    for cov_label, (col, mk, ms, alp) in cov_styles.items():
        sub = model_df[model_df["coverage"] == cov_label]
        if len(sub) == 0:
            continue
        xerr = np.vstack([sub["theta_metr_mean"] - sub["theta_metr_q05"], sub["theta_metr_q95"] - sub["theta_metr_mean"]])
        yerr = np.vstack([sub["theta_swe_mean"] - sub["theta_swe_q05"], sub["theta_swe_q95"] - sub["theta_swe_mean"]])
        ax0.errorbar(
            sub["theta_metr_mean"],
            sub["theta_swe_mean"],
            xerr=xerr,
            yerr=yerr,
            fmt=mk,
            color=col,
            ecolor=col,
            alpha=alp,
            elinewidth=0.9,
            capsize=2,
            markersize=ms,
            label=f"{cov_label} (n={len(sub)})",
        )

    # Clean non-overlapping callouts with subtle leader lines for the top-right frontier cluster
    callouts: dict[str, tuple[float, float]] = {
        "Claude Opus 4.5": (0.25, 2.85),
        "Gemini 3 Pro": (1.85, 3.05),
        "Claude Opus 4.6": (-0.65, 2.25),
        "GPT-5.2": (2.60, 2.20),
        "GPT-5.3-Codex": (2.55, 0.65),
        "GLM-5": (-0.75, 1.55),
        "Claude 4 Opus": (-1.55, 1.05),
        "o3": (2.40, -0.35),
        "Claude 3.7 Sonnet": (-1.65, 0.15),
        "Claude 3.5 Sonnet (New)": (-1.00, -1.75),
        "GPT-4o": (-2.15, -3.75),
    }
    for _, r in model_df.iterrows():
        m = str(r["model"])
        if m in callouts:
            tx, ty = callouts[m]
            short = m.replace("Claude ", "Cl. ").replace("Sonnet ", "Son. ")
            ax0.annotate(
                short,
                xy=(r["theta_metr_mean"], r["theta_swe_mean"]),
                xytext=(tx, ty),
                fontsize=7.2,
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65, "alpha": 0.75},
            )

    ax0.axvline(0.0, color="#888888", linestyle=":", linewidth=0.9)
    ax0.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9)
    ax0.set_xlim(-4.2, 3.65)
    ax0.set_ylim(-4.6, 3.55)
    ax0.set_xlabel("METR Agent-System Intercept at Ref. Horizon (theta_METR, 90% CI)")
    ax0.set_ylabel("SWE-bench Scaffold-Adjusted Capability (theta_SWE, 90% CI)")
    ax0.set_title(
        f"A. Coupled METR x SWE-bench Capability Model\n"
        f"(Bivariate Correlation rho = {diag_full['rho_metr_swe_mean']:.3f}, 90% CI [{diag_full['rho_metr_swe_q05']:.2f}, {diag_full['rho_metr_swe_q95']:.2f}])"
    )
    ax0.legend(fontsize=7.5, loc="lower right", framealpha=0.94)
    ax0.grid(alpha=0.25)

    bridges = model_df[model_df["coverage"] == "Bridge (Both)"].sort_values("div_swe_minus_metr").reset_index(drop=True)
    yb = np.arange(len(bridges))
    b_cols = ["#2a7b4f" if v >= 0 else "#1f5a96" for v in bridges["div_swe_minus_metr"]]
    b_err = np.vstack(
        [
            bridges["div_swe_minus_metr"] - bridges["div_q05"],
            bridges["div_q95"] - bridges["div_swe_minus_metr"],
        ]
    )
    ax1.barh(yb, bridges["div_swe_minus_metr"], color=b_cols, alpha=0.82, height=0.62)
    ax1.errorbar(bridges["div_swe_minus_metr"], yb, xerr=b_err, fmt="none", ecolor="#222222", capsize=3, elinewidth=1.1)
    ax1.axvline(0.0, color="#222222", linewidth=1.1)
    ax1.set_yticks(yb)
    ax1.set_yticklabels([str(m).replace("Claude ", "Cl. ") for m in bridges["model"]], fontsize=8.0)
    ax1.set_xlabel("Standardized Divergence z(SWE) - z(METR) (90% CI)")
    ax1.set_title("B. Benchmark Specialization Profile (11 Bridges)\n(Blue = Stronger on METR; Green = Stronger on SWE-bench)")
    ax1.grid(alpha=0.25, axis="x")

    ref_col = "swe_only_std_pct" if "swe_only_std_pct" in val_comp.columns else "true_swe_std_pct"
    err_col = "abs_err_swe_only_pp" if "abs_err_swe_only_pp" in val_comp.columns else "abs_err_pp"
    cov_col = "covered_90_swe_only" if "covered_90_swe_only" in val_comp.columns else "covered_90"
    vc = val_comp.sort_values(ref_col).reset_index(drop=True)
    yv = np.arange(len(vc))
    v_err = np.vstack(
        [
            vc["imputed_swe_pct"] - vc["imp_q05_pct"],
            vc["imp_q95_pct"] - vc["imputed_swe_pct"],
        ]
    )
    ax2.errorbar(
        vc["imputed_swe_pct"],
        yv,
        xerr=v_err,
        fmt="o",
        color="#1f5a96",
        ecolor="#1f5a96",
        capsize=4,
        markersize=7.0,
        label="Masked-Refit Predicted SWE % (90% CI)",
    )
    ax2.scatter(
        vc[ref_col],
        yv,
        marker="D",
        color="#c0392b",
        s=58,
        zorder=5,
        label="SWE-Only Reference Std % (No METR)",
    )
    ax2.set_yticks(yv)
    ax2.set_yticklabels([str(m).replace("Claude ", "Cl. ") for m in vc["model"]], fontsize=8.5)
    ax2.set_xlabel("SWE-bench Verified Standardized Resolve Rate (%)")
    ax2.set_title(
        f"C. Initial Held-Out Bridge Check (n=4, Masked Refit)\n"
        f"(vs. SWE-Only Ref: MAE = {val_comp[err_col].mean():.2f} pp | {int(val_comp[cov_col].sum())}/{len(val_comp)} in 90% CI)"
    )
    ax2.legend(fontsize=7.6, loc="lower right")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"Figure 7: Unified Frontier Capability Manifold — METR x SWE-bench Verified "
        f"(N = {n_trials_total:,} real trials, {n_models} models, {n_bridge} bridges, "
        f"max R-hat = {diag_full['max_rhat']:.4f}, {int(diag_full['n_divergences'])} divergences)",
        fontsize=10.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_out)
    fig.savefig(fig_doc)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    metr_raw = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"
    swe_cache = repo_root / "data" / "raw" / "swebench_verified"
    out_dir = repo_root / "outputs"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "unified_frontier_manifold_summary.json"
    fig_out = out_dir / "fig7_unified_frontier_manifold.png"
    fig_doc = fig_dir / "fig7_unified_frontier_manifold.png"

    if "--replot-only" in sys.argv and json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        _render_fig7_unified(
            pd.DataFrame(saved["models"]),
            pd.DataFrame(saved["heldout_imputation_validation"]),
            saved["diagnostics"],
            saved["n_trials_total"],
            saved["n_models"],
            saved["n_bridge_models"],
            fig_out,
            fig_doc,
        )
        print(f"Replotted clean Figure 7 -> {fig_doc}")
        return 0

    print("1. Loading METR (`time-horizon-1-1`) + 29 SWE-bench Verified cross-scaffold submissions...")
    fetch_metr_runs_jsonl(metr_raw, overwrite=False)
    metr_df = load_metr_runs_jsonl(metr_raw, compute_metric="tokens", drop_fatal_errors=True)
    metr_df = metr_df[metr_df["model"] != "human"].copy()
    metr_df["model"] = metr_df["model"].map(lambda x: METR_NAME_MAP.get(x, x))

    swe_df = load_unified_swebench(swe_cache)
    swe_audit = audit_design_overlap(swe_df)
    print(
        f"   METR trials: {len(metr_df):,} ({metr_df['model'].nunique()} models, {metr_df['task_id'].nunique()} tasks)\n"
        f"   SWE-bench trials: {len(swe_df):,} ({swe_df['model'].nunique()} models, {swe_df['scaffold'].nunique()} scaffolds, "
        f"connected={swe_audit.model_scaffold_connected})"
    )
    if not swe_audit.model_scaffold_connected:
        raise RuntimeError("Unified SWE-bench model x scaffold graph must be connected!")

    uni = prepare_unified_manifold_data(metr_df, swe_df)
    n_bridge = int((uni.observed_in_metr & uni.observed_in_swe).sum())
    print(
        f"   Unified Model Universe: {len(uni.models)} models "
        f"({n_bridge} bridge models, {int((uni.observed_in_metr & ~uni.observed_in_swe).sum())} METR-only, "
        f"{int((~uni.observed_in_metr & uni.observed_in_swe).sum())} SWE-only) | "
        f"Total trials pooled: {len(metr_df) + len(swe_df):,}"
    )

    if "--validate-only" in sys.argv and json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        model_df = pd.DataFrame(saved["models"])
        scaf_df = pd.DataFrame(saved["scaffolds"])
        diag_full = saved["diagnostics"]
        sec_full = float(saved["full_fit_seconds"])
        print("Reusing saved 4-chain full manifold fit; running fresh METR-free SWE-only reference + masked refit...")
    else:
        print("\n2. Fitting Unified METR x SWE-bench LKJ Capability Manifold (4 chains x 800 draws via nutpie)...")
        t_m1 = time.perf_counter()
        model_full = build_unified_manifold_model(uni, lkj_eta=1.5)
        with model_full:
            idata_full = pm.sample(
                draws=800,
                tune=800,
                chains=4,
                random_seed=20261205,
                nuts_sampler="nutpie",
                target_accept=0.90,
                progressbar=False,
            )
        sec_full = time.perf_counter() - t_m1
        model_df, scaf_df, diag_full = summarize_unified_manifold(idata_full, uni)

        print(
            f"\nCompleted Unified Manifold fit in {sec_full:.1f}s | "
            f"max R-hat = {diag_full['max_rhat']:.4f} | min ESS = {diag_full['min_ess_bulk']:.1f} | "
            f"divergences = {int(diag_full['n_divergences'])}"
        )
        print(
            f"Latent Cross-Benchmark Transfer Correlation rho(METR, SWE-bench) = "
            f"{diag_full['rho_metr_swe_mean']:.4f} (90% CI: [{diag_full['rho_metr_swe_q05']:.4f}, "
            f"{diag_full['rho_metr_swe_q95']:.4f}])"
        )

        print("\n=== UNIFIED FRONTIER CAPABILITY MANIFOLD (Sorted by General Capability Factor `g`) ===")
        show_cols = [
            "model",
            "coverage",
            "g_mean",
            "theta_metr_mean",
            "theta_swe_mean",
            "div_swe_minus_metr",
            "h50_median_min",
            "swe_std_pct",
        ]
        print(model_df[show_cols].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

        print("\n=== 7-SCAFFOLD SWE-BENCH LIFT (Pooled Across 2024–2026 Panel) ===")
        print(scaf_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # 3a. Standalone SWE-bench-only reference fit (ZERO METR data) so standardized targets have zero METR shrinkage!
    print("\n3a. Fitting standalone SWE-bench-only reference IRT (ZERO METR data)...")
    t_so = time.perf_counter()
    swe_only_df, diag_swe_only = fit_swe_only_reference(swe_df, seed=20261207)
    print(
        f"    Completed SWE-only reference fit in {time.perf_counter() - t_so:.1f}s | "
        f"max R-hat = {diag_swe_only['max_rhat']:.4f} | divergences = {int(diag_swe_only['n_divergences'])}"
    )

    # 3b. Held-Out Cross-Benchmark Imputation Validation: mask ALL SWE-bench data for 4 real bridge models
    #     and refit the ENTIRE unified manifold (rho, mu_swe, scaffolds, repos, issues, model effects) from scratch!
    holdout_bridges = ["Claude Opus 4.6", "GPT-5.2", "o3", "Claude 3.5 Sonnet (New)"]
    print(f"\n3b. Held-Out Cross-Benchmark Imputation Validation (masking ALL SWE-bench trials for {holdout_bridges})...")
    swe_masked = swe_df[~swe_df["model"].isin(holdout_bridges)].reset_index(drop=True)
    swe_heldout = swe_df[swe_df["model"].isin(holdout_bridges)].reset_index(drop=True)
    assert audit_design_overlap(swe_masked).model_scaffold_connected, "Masked graph lost scaffold connectedness!"
    uni_val = prepare_unified_manifold_data(metr_df, swe_masked)
    model_val = build_unified_manifold_model(uni_val, lkj_eta=1.5)
    t_val = time.perf_counter()
    with model_val:
        idata_val = pm.sample(
            draws=500,
            tune=500,
            chains=2,
            random_seed=20261206,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )
    val_df, _, diag_val = summarize_unified_manifold(idata_val, uni_val)

    val_comp = (
        model_df[model_df["model"].isin(holdout_bridges)][["model", "swe_std_pct", "swe_std_q05_pct", "swe_std_q95_pct"]]
        .rename(columns={"swe_std_pct": "true_swe_std_pct"})
        .merge(swe_only_df, on="model")
        .merge(
            val_df[val_df["model"].isin(holdout_bridges)][["model", "swe_std_pct", "swe_std_q05_pct", "swe_std_q95_pct"]].rename(
                columns={
                    "swe_std_pct": "imputed_swe_pct",
                    "swe_std_q05_pct": "imp_q05_pct",
                    "swe_std_q95_pct": "imp_q95_pct",
                }
            ),
            on="model",
        )
    )
    val_comp["abs_err_pp"] = np.abs(val_comp["imputed_swe_pct"] - val_comp["true_swe_std_pct"])
    val_comp["covered_90"] = (val_comp["imp_q05_pct"] <= val_comp["true_swe_std_pct"]) & (
        val_comp["true_swe_std_pct"] <= val_comp["imp_q95_pct"]
    )
    val_comp["abs_err_swe_only_pp"] = np.abs(val_comp["imputed_swe_pct"] - val_comp["swe_only_std_pct"])
    val_comp["covered_90_swe_only"] = (val_comp["imp_q05_pct"] <= val_comp["swe_only_std_pct"]) & (
        val_comp["swe_only_std_pct"] <= val_comp["imp_q95_pct"]
    )

    # 3c. Strictly observable raw submission check (zero model-constructed target: actual k/500 on observed scaffolds!)
    raw_sub_comp = evaluate_heldout_raw_submissions(idata_val, uni_val, swe_heldout)

    print(
        f"Completed Held-Out Imputation Refit in {time.perf_counter() - t_val:.1f}s "
        f"(max R-hat = {diag_val['max_rhat']:.4f}, divergences = {int(diag_val['n_divergences'])}):"
    )
    print("\n--- Evaluation A: vs. Standalone SWE-Only Standardized Reference (ZERO METR data in target) ---")
    print(
        val_comp[
            [
                "model",
                "swe_only_std_pct",
                "true_swe_std_pct",
                "imputed_swe_pct",
                "imp_q05_pct",
                "imp_q95_pct",
                "abs_err_swe_only_pp",
                "covered_90_swe_only",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:6.2f}")
    )
    print(
        f"vs. SWE-Only Reference -> MAE = {val_comp['abs_err_swe_only_pp'].mean():.2f} pp | "
        f"90% CI Coverage = {int(val_comp['covered_90_swe_only'].sum())}/{len(val_comp)}"
    )
    print(
        f"vs. Full Joint Fit     -> MAE = {val_comp['abs_err_pp'].mean():.2f} pp | "
        f"90% CI Coverage = {int(val_comp['covered_90'].sum())}/{len(val_comp)}"
    )

    print("\n--- Evaluation B: vs. Strictly Observable Raw Submission Resolve Rates (k/500, Zero Modeled Target) ---")
    print(raw_sub_comp.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print(
        f"vs. Observed Raw k/500 -> MAE = {raw_sub_comp['abs_err_pp'].mean():.2f} pp | "
        f"90% Predictive Interval Coverage = {int(raw_sub_comp['covered_90'].sum())}/{len(raw_sub_comp)}"
    )

    _render_fig7_unified(
        model_df,
        val_comp,
        diag_full,
        len(metr_df) + len(swe_df),
        len(uni.models),
        n_bridge,
        fig_out,
        fig_doc,
    )

    payload = {
        "total_elapsed_seconds": time.perf_counter() - t0,
        "full_fit_seconds": sec_full,
        "n_trials_total": len(metr_df) + len(swe_df),
        "n_metr_trials": len(metr_df),
        "n_swe_trials": len(swe_df),
        "n_models": len(uni.models),
        "n_bridge_models": n_bridge,
        "diagnostics": diag_full,
        "diagnostics_swe_only_ref": diag_swe_only,
        "diagnostics_masked_refit": diag_val,
        "models": model_df.to_dict(orient="records"),
        "scaffolds": scaf_df.to_dict(orient="records"),
        "heldout_imputation_validation": val_comp.to_dict(orient="records"),
        "heldout_raw_submission_validation": raw_sub_comp.to_dict(orient="records"),
        "heldout_mae_pp": float(val_comp["abs_err_pp"].mean()),
        "heldout_coverage_90": float(val_comp["covered_90"].mean()),
        "heldout_mae_swe_only_pp": float(val_comp["abs_err_swe_only_pp"].mean()),
        "heldout_coverage_90_swe_only": float(val_comp["covered_90_swe_only"].mean()),
        "heldout_mae_raw_submissions_pp": float(raw_sub_comp["abs_err_pp"].mean()),
        "heldout_coverage_90_raw_submissions": float(raw_sub_comp["covered_90"].mean()),
    }
    json_path = out_dir / "unified_frontier_manifold_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Unified Manifold JSON -> {json_path}")
    print(f"Saved Figure 7              -> {fig_doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
