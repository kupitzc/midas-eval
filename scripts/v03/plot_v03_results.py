"""Render publication-grade v0.3 R&D summary figures (strictly separate from DAIRA-20).

Generates:
1. ``docs/figures/fig16_v03_marginalization_scaling.png`` (Stage 1 & 2: GH 15/31/63 error surface,
   conjugate-centered censored GH 8-order-of-magnitude accuracy gain, Track A LogNormal closed-form
   Sherman-Morrison ESS/sec speedup & convergence rescue, Track B/B2 honest FLOP-vs-geometry map).
2. ``docs/figures/fig17_v03_sparsity_ladder_stacking.png`` (Stage 3: Cross-fitted GBDT + MIDAS
   residual stacking across heterogeneity x feature-nonlinearity factorial grid, support-bucket
   breakdown [unseen vs sparse vs moderate vs dense], and smooth density-ladder crossover curve).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE2_JSON = REPO_ROOT / "docs" / "v03_results" / "marginalization_scaling_benchmark.json"
STAGE3_JSON = REPO_ROOT / "docs" / "v03_results" / "sparsity_ladder_stacking.json"
STAGE4_JSON = REPO_ROOT / "docs" / "v03_results" / "stage4_retrospective_demos.json"
FIG16_OUT = REPO_ROOT / "docs" / "figures" / "fig16_v03_marginalization_scaling.png"
FIG17_OUT = REPO_ROOT / "docs" / "figures" / "fig17_v03_sparsity_ladder_stacking.png"
FIG18_OUT = REPO_ROOT / "docs" / "figures" / "fig18_v03_stage4_retrospective_demos.png"


def plot_fig16_marginalization_scaling() -> None:
    data = json.loads(STAGE2_JSON.read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    # ------------------------------------------------------------------
    # Panel A: GH 15 vs 31 vs 63 error vs n_group at sigma_b = 0.8 and 1.5
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    gh_df = pd.DataFrame(data["gh_error_surface"])
    styles = [
        (15, 0.8, "#e07a5f", "--", "o", "K=15 (σ=0.8)"),
        (31, 0.8, "#0f5c6e", "-", "s", "K=31 (σ=0.8)"),
        (63, 0.8, "#2a9d8f", ":", "^", "K=63 (σ=0.8)"),
        (15, 1.5, "#9b2226", "--", "o", "K=15 (σ=1.5)"),
        (31, 1.5, "#1d3557", "-", "s", "K=31 (σ=1.5)"),
        (63, 1.5, "#457b9d", ":", "^", "K=63 (σ=1.5)"),
    ]
    for k, sig, col, ls, mk, lbl in styles:
        sub = gh_df[(gh_df["n_nodes"] == k) & (np.isclose(gh_df["sigma_b"], sig))].sort_values("n_group")
        err = np.maximum(sub["abs_err_logp"].to_numpy(dtype=float), 1e-16)
        ax.loglog(sub["n_group"], err, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.5, label=lbl)
    ax.axhline(1e-6, color="#64748b", linestyle="-.", linewidth=1.0, alpha=0.7)
    ax.text(1.15, 2.2e-6, "1e-6 nat accuracy reference", fontsize=7.8, color="#475569")
    ax.set_xlabel("Observations per Group (n_g, log scale)")
    ax.set_ylabel("|Δ log marginal likelihood| vs scipy.quad (nats)")
    ax.set_title("A. Prior-Centered GH Accuracy Envelope (15 / 31 / 63 Nodes)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.7, ncol=2, loc="lower right", framealpha=0.92)
    ax.set_ylim(5e-17, 5e1)

    # ------------------------------------------------------------------
    # Panel B: Conjugate-Centered vs Prior-Centered GH on Dense Mixed-Censoring
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    conj = data["conjugate_vs_prior_censored_gh"]
    ks = [r["n_nodes"] for r in conj["results"]]
    err_prior = [r["prior_centered_abs_err"] for r in conj["results"]]
    err_conj = [r["conjugate_centered_abs_err"] for r in conj["results"]]
    x = np.arange(len(ks))
    w = 0.35
    b1 = ax.bar(x - w / 2, err_prior, width=w, color="#b53d3d", label="Naive Prior-Centered GH")
    b2 = ax.bar(x + w / 2, err_conj, width=w, color="#0f5c6e", label="Conjugate-Centered GH (v0.3)")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"K = {k}" for k in ks])
    ax.set_ylabel("|Δ log marginal likelihood| vs scipy.quad (log scale)")
    ax.set_title(
        f"B. Mixed-Censoring Group (n_uncens={conj['n_uncens']}, n_cens={conj['n_cens']})\n"
        "Exact Uncensored Conjugate Centering Cuts Error ~10^8x",
        fontweight="bold",
        fontsize=10.3,
    )
    for rect, v in zip(b1, err_prior, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v * 1.45, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#7f1d1d")
    for rect, v in zip(b2, err_conj, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v * 1.65, f"{v:.1e}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f5c6e")
    ax.set_ylim(1e-9, 5e3)
    ax.legend(fontsize=8.4, loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Track A LogNormal Closed-Form Sherman-Morrison Scaling (Unchanged Priors)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    ta = data["track_a_lognormal_scaling"]
    ts = [r["n_tasks"] for r in ta]
    ess_expl = [r["methods"]["explicit_row"]["ess_per_sec_total"] for r in ta]
    ess_cf = [r["methods"]["closed_form_marginal"]["ess_per_sec_total"] for r in ta]
    rhat_expl = [r["methods"]["explicit_row"]["max_rhat"] for r in ta]
    rhat_cf = [r["methods"]["closed_form_marginal"]["max_rhat"] for r in ta]
    x = np.arange(len(ts))
    b1 = ax.bar(x - w / 2, ess_expl, width=w, color="#94a3b8", label="Explicit Row NUTS (T+16 dims)")
    b2 = ax.bar(x + w / 2, ess_cf, width=w, color="#0f5c6e", label="Exact Closed-Form Sherman-Morrison (16 dims)")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"T={t:,}\n(N={t*10:,})" for t in ts])
    ax.set_ylabel("End-to-End Min Bulk ESS / sec (Compile + Sample)")
    ax.set_title(
        "C. Track A (LogNormal, Unchanged Priors): 3–21× ESS/s Ratio & Improved Mixing\n"
        "Analytical b_t recovery vs explicit NUTS: r = 0.99998 (T=4k R̂=1.04, wall 16.6s vs 13.2s)",
        fontweight="bold",
        fontsize=9.7,
    )
    for rect, v, rh in zip(b1, ess_expl, rhat_expl, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v * 1.18, f"{v:.1f}\nR̂={rh:.2f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for rect, v, rh in zip(b2, ess_cf, rhat_cf, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v * 1.18, f"{v:.1f}\nR̂={rh:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f5c6e")
    ax.set_ylim(0.15, 650.0)
    ax.legend(fontsize=8.1, loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Honest Binary Compute Map (Track B Sparse Bernoulli + Track B2 Binomial NMA)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    tb = data["track_b_sparse_binary_scaling"]
    b2_dat = data["track_b2_binomial_nma_scaling"]

    labels = [
        "Sparse Bern\nT=100",
        "Sparse Bern\nT=500",
        "Sparse Bern\nT=2,000",
        "NMA 46.7k\n(Row vs Binom)",
    ]
    v_expl = [r["methods"]["explicit_nuts"]["ess_per_sec_total"] for r in tb] + [
        b2_dat["methods"]["explicit_row_bernoulli"]["ess_per_sec_total"]
    ]
    v_alt1 = [r["methods"]["gh15_marginal"]["ess_per_sec_total"] for r in tb] + [
        b2_dat["methods"]["explicit_binomial"]["ess_per_sec_total"]
    ]
    v_alt2 = [r["methods"]["gh31_marginal"]["ess_per_sec_total"] for r in tb] + [
        b2_dat["methods"]["binomial_gh31_marginal"]["ess_per_sec_total"]
    ]
    x = np.arange(len(labels))
    w3 = 0.25
    ax.bar(x - w3, v_expl, width=w3, color="#94a3b8", label="Explicit Row NUTS")
    ax.bar(x, v_alt1, width=w3, color="#2a9d8f", label="GH-15 (B1) / Lossless Binomial (B2)")
    ax.bar(x + w3, v_alt2, width=w3, color="#1d3557", label="GH-31 Marginalized")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("End-to-End Min Bulk ESS / sec (Compile + Sample)")
    ax.set_title(
        "D. Binary Compute Trade-Off (Unchanged Priors): Lossless Compression vs GH\n"
        "Lossless Binomial = 13.6× ESS/s (46.7k NMA); GH pays K× softplus on large N",
        fontweight="bold",
        fontsize=9.8,
    )
    for i in range(len(labels)):
        ax.text(x[i] - w3, v_expl[i] * 1.15, f"{v_expl[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax.text(x[i], v_alt1[i] * 1.15, f"{v_alt1[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b6b61")
        ax.text(x[i] + w3, v_alt2[i] * 1.15, f"{v_alt2[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1d3557")
    ax.set_ylim(0.5, 320.0)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "MIDAS-Eval v0.3 Stage 1–2: Exact Compression, Closed-Form Marginalization & Honest GH Regimes",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.006,
        "Synthetic unchanged-prior benchmarks (nutpie 4 chains × 500 tune + 500 draws, compile+sample wall-clock). "
        "Strictly separate from locked DAIRA-20 benchmarks; exact logp/dlogp parity verified <= 1e-10 for algebraic identities.",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.962))
    FIG16_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG16_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG16_OUT}")


def plot_fig17_sparsity_ladder_stacking() -> None:
    data = json.loads(STAGE3_JSON.read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    fact = data["factorial_grid"]
    model_styles = [
        ("gbdt_x", "#94a3b8", "--", "o", "GBDT (X only)"),
        ("gbdt_x_te", "#d97706", "-.", "D", "GBDT (X + TargetEnc ID)"),
        ("midas_linear", "#457b9d", ":", "^", "MIDAS (Linear X + Entity)"),
        ("stacked", "#0f5c6e", "-", "s", "Stacked: Cross-Fitted GBDT + MIDAS"),
        ("bayes_oracle", "#111827", ":", "", "63-Node GH Numerical Bayes Ref"),
    ]

    # Panels A & B: Overall held-out NLL vs sigma_alpha at gamma_nl = 0.6 and 1.6
    for panel_idx, (gamma_val, title_tag) in enumerate([(0.6, "A. Weak Nonlinear Features (γ_NL = 0.6)"), (1.6, "B. Strong Nonlinear Features (γ_NL = 1.6)")]):
        ax = axes[0, panel_idx]
        ax.set_facecolor("#ffffff")
        sub = sorted([r for r in fact if np.isclose(r["gamma_nl"], gamma_val)], key=lambda r: r["sigma_alpha"])
        sigs = [r["sigma_alpha"] for r in sub]
        for key, col, ls, mk, lbl in model_styles:
            ys = [r["buckets"]["overall"][f"{key}_nll"] for r in sub]
            lw = 2.6 if key == "stacked" else (1.5 if key == "bayes_oracle" else 1.9)
            ax.plot(sigs, ys, color=col, linestyle=ls, marker=mk if mk else None, linewidth=lw, markersize=6.0, label=lbl)
        ax.set_xlabel("True Entity Heterogeneity (σ_α, logit SD)")
        ax.set_ylabel("Held-Out Binary NLL (Lower Is Better)")
        ax.set_title(f"{title_tag}\nOverall Test NLL Across Entity Heterogeneity", fontweight="bold", fontsize=10.3)
        ax.legend(fontsize=7.9, loc="lower left" if panel_idx == 0 else "center left", framealpha=0.92)

    # Panel C: Support-bucket breakdown (unseen vs sparse vs moderate vs dense) at gamma=1.6, sigma=1.0
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    cell = next(r for r in fact if np.isclose(r["gamma_nl"], 1.6) and np.isclose(r["sigma_alpha"], 1.0))
    bucket_order = ["unseen (0)", "sparse (1-5)", "moderate (6-20)", "dense (>20)"]
    x = np.arange(len(bucket_order))
    w = 0.19
    bar_models = [
        ("gbdt_x", "#94a3b8", "GBDT (X)"),
        ("gbdt_x_te", "#d97706", "GBDT (X+TE)"),
        ("midas_linear", "#457b9d", "MIDAS Linear"),
        ("stacked", "#0f5c6e", "Stacked (v0.3)"),
    ]
    for bi, (key, col, lbl) in enumerate(bar_models):
        vals = [cell["buckets"][b][f"{key}_nll"] for b in bucket_order]
        offset = (bi - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=lbl)
        if key == "stacked":
            for rect, v in zip(bars, vals, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f5c6e")
    oracle_vals = [cell["buckets"][b]["bayes_oracle_nll"] for b in bucket_order]
    ax.plot(x, oracle_vals, color="#111827", linestyle=":", marker="_", markersize=14, markeredgewidth=2.2, linewidth=1.3, label="63-GH Bayes Ref")
    ax.set_xticks(x, ["Unseen\n(n = 0)", "Sparse Known\n(n = 1–5)", "Moderate\n(n = 6–20)", "Dense\n(n > 20)"])
    ax.set_ylabel("Held-Out Binary NLL (Lower Is Better)")
    ax.set_title(
        "C. Support-Bucket Decomposition (γ_NL = 1.6, σ_α = 1.0)\n"
        "Matches GBDT on Unseen, Avoids Sparse TE Overfit (n=1–5), Ties Dense",
        fontweight="bold",
        fontsize=10.0,
    )
    ax.set_ylim(0.30, max(cell["buckets"][b]["midas_linear_nll"] for b in bucket_order) + 0.09)
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", framealpha=0.92)

    # Panel D: Smooth Sparsity-Ladder Density Crossover Curve (n_train_per_entity = 1..64 + unseen)
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    ladder = data["density_ladder"]
    ns = [r["n_train_per_entity"] for r in ladder]
    for key, col, ls, mk, lbl in model_styles:
        ys = [r["known_nll"][key] for r in ladder]
        lw = 2.6 if key == "stacked" else (1.5 if key == "bayes_oracle" else 1.9)
        ax.semilogx(ns, ys, base=2, color=col, linestyle=ls, marker=mk if mk else None, linewidth=lw, markersize=6.0, label=lbl)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("Training Observations per Known Entity (log2 scale)")
    ax.set_ylabel("Known-Entity Held-Out NLL (Lower Is Better)")
    ax.set_title(
        f"D. Pilot Sparsity-Ladder Curve (γ_NL = {ladder[0]['gamma_nl']}, σ_α = {ladder[0]['sigma_alpha']}; 1 seed/rung)\n"
        "Poor Pilot Fit at Pure n=1; Largest Gain at Sparse n=2–8; Near-Tie w/ TE at n=64",
        fontweight="bold",
        fontsize=9.7,
    )
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "MIDAS-Eval v0.3 Stage 3: Cross-Fitted GBDT + Hierarchical MIDAS Residual Stacking",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.006,
        "Model: logit(p_i) = logit(p_hat_{i, GBDT, GroupKFold-OOF}) + mu_res + alpha_{g[i]}. "
        "Zero-leakage synthetic sparsity ladder (420 known + 100 unseen entities; 2 seeds/cell in Panels A–C).",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.962))
    FIG17_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG17_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG17_OUT}")


def plot_fig18_stage4_retrospective_demos() -> None:
    data = json.loads(STAGE4_JSON.read_text(encoding="utf-8"))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    # ------------------------------------------------------------------
    # Panel A: Q8 Australian Rain — Dense Station Interaction Decomposition
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    q8 = data["Q8"]
    q8_labels = ["MIDAS v0.2\n(Linear X + Stn)", "HistGBDT\n(X Only)", "Stacked v0.3\n(GBDT(X) + α_stn)", "HistGBDT\n(X + Station)"]
    q8_vals = [
        q8["daira20_midas_v02_reference_nll"],
        q8["models"]["gbdt_x_only"]["nll"],
        q8["models"]["stacked_v03"]["nll"],
        q8["models"]["gbdt_x_station"]["nll"],
    ]
    q8_cols = ["#94a3b8", "#64748b", "#0f5c6e", "#d97706"]
    bars = ax.bar(q8_labels, q8_vals, color=q8_cols, width=0.52)
    for rect, v in zip(bars, q8_vals, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0018, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    ax.set_ylim(0.32, 0.392)
    ax.set_ylabel("Chronological Held-Out Binary NLL (Zoomed)")
    ax.set_title(
        "A. Q8 Australian Rain (Dense, Nested Date-Blocked Retrospective)\n"
        "Stacked Beats GBDT(X) (+1.85%), Trails GBDT(X + Station) (-3.84%)",
        fontweight="bold",
        fontsize=9.6,
    )
    ci_gx = q8["paired_7day_block_ci_stacked_vs_gbdt_x"]
    ci_gxs = q8["paired_7day_block_ci_stacked_vs_gbdt_x_station"]
    st_q8 = q8["models"]["stacked_v03"]
    ax.text(
        0.025,
        0.96,
        f"Stacked v0.3 (centered α, Attempt 1 PASS: R̂={st_q8['max_rhat']:.4f}, ESS={st_q8['min_ess_bulk']:.0f}, div=0):\n"
        f"  vs GBDT(X): {ci_gx['rel_gain_pct']:+.2f}% [{ci_gx['rel_gain_ci95_lo_pct']:+.2f}%, {ci_gx['rel_gain_ci95_hi_pct']:+.2f}%] (7d block CI)\n"
        f"  vs GBDT(X+Stn): {ci_gxs['rel_gain_pct']:+.2f}% [{ci_gxs['rel_gain_ci95_lo_pct']:+.2f}%, {ci_gxs['rel_gain_ci95_hi_pct']:+.2f}%]",
        transform=ax.transAxes,
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    # ------------------------------------------------------------------
    # Panel B: U8 NYC Restaurants — Overall NLL Across 16,086 Training CAMIS
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    u8 = data["U8"]
    ov = u8["support_buckets"]["overall"]
    u8_labels = ["Summary\n(Boro×Stage)", "HistGBDT\n(X Only)", "HistGBDT\n(X + TE CAMIS)", "Sparse L2\n(DAIRA-20)", "Stacked v0.3\n(GH-31 CAMIS)"]
    u8_vals = [ov["summary_nll"], ov["gbdt_x_only_nll"], ov["gbdt_x_te_nll"], ov["sparse_l2_nll"], ov["stacked_v03_nll"]]
    u8_cols = ["#94a3b8", "#64748b", "#d97706", "#457b9d", "#0f5c6e"]
    bars = ax.bar(u8_labels, u8_vals, color=u8_cols, width=0.54)
    for rect, v in zip(bars, u8_vals, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylim(0.238, 0.270)
    ax.set_ylabel("Chronological Held-Out Binary NLL (Zoomed)")
    ax.set_title(
        "B. U8 NYC Restaurants (Sparse, Nested Date-Blocked Retrospective)\n"
        "Exploratory GH-31 Stacked Beats GBDT(X+TE) (+1.22%); CI vs L2 Crosses 0",
        fontweight="bold",
        fontsize=9.6,
    )
    st_u8 = u8["stacked_v03_fit"]
    nr_u8 = u8["gh_node_refinement_check"]
    ax.text(
        0.025,
        0.96,
        f"Stacked v0.3 (Attempt 1 PASS: R̂={st_u8['max_rhat']:.4f}, ESS={st_u8['min_ess_bulk']:.0f}, div=0, Δlogp K31/63={nr_u8['abs_diff_k31_vs_k63_total_logp']:.1e}):\n"
        f"  vs GBDT(X): {ov['ci_stacked_vs_gbdt_x']['rel_gain_pct']:+.2f}% [{ov['ci_stacked_vs_gbdt_x']['rel_gain_ci95_lo_pct']:+.2f}%, {ov['ci_stacked_vs_gbdt_x']['rel_gain_ci95_hi_pct']:+.2f}%]\n"
        f"  vs GBDT(X+TE): {ov['ci_stacked_vs_gbdt_te']['rel_gain_pct']:+.2f}% [{ov['ci_stacked_vs_gbdt_te']['rel_gain_ci95_lo_pct']:+.2f}%, {ov['ci_stacked_vs_gbdt_te']['rel_gain_ci95_hi_pct']:+.2f}%] (CAMIS CI)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    # ------------------------------------------------------------------
    # Panel C: U8 Training-Only Support-Bucket Decomposition (0, 1, 2+)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    b_keys = ["unseen (0)", "sparse (1)", "sparse (2+)"]
    x = np.arange(len(b_keys))
    w = 0.19
    b_models = [
        ("gbdt_x_only_nll", "#64748b", "GBDT(X)"),
        ("gbdt_x_te_nll", "#d97706", "GBDT(X+TE)"),
        ("sparse_l2_nll", "#457b9d", "Sparse L2"),
        ("stacked_v03_nll", "#0f5c6e", "Stacked v0.3"),
    ]
    for bi, (mkey, col, lbl) in enumerate(b_models):
        vals = [u8["support_buckets"][bk][mkey] for bk in b_keys]
        bars = ax.bar(x + (bi - 1.5) * w, vals, width=w, color=col, label=lbl)
        if mkey == "stacked_v03_nll":
            for rect, v in zip(bars, vals, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f5c6e")
    ax.set_xticks(
        x,
        [f"{bk}\n(n={u8['support_buckets'][bk]['n_test']:,})" for bk in b_keys],
    )
    ax.set_ylabel("Held-Out Binary NLL (Lower Is Better)")
    ax.set_ylim(0.16, 0.39)
    ax.set_title(
        "C. U8 Support-Bucket Decomposition (Training-Only CAMIS Counts)\n"
        "Stacked Leads on Unseen (0.3410) and Sparse n=1 (0.1937, +2.28% vs TE)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.legend(fontsize=8.0, ncol=2, loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: U6 NYC 311 — Unchanged-Prior Compression vs Hybrid GH & Prior Ablation
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    u6 = data["U6"]
    m_row = u6["unchanged_prior_methods"]["explicit_row"]
    m_cmp = u6["unchanged_prior_methods"]["compressed_exact"]
    m_hyb = u6["unchanged_prior_methods"]["hybrid_marginal_gh31"]
    m_abl = u6["separate_small_m_prior_ablation"]

    u6_labels = ["Explicit Row\n(Unchanged)", "Exact Comp.\n(2.09× cells)", "Hybrid GH-31\n(13.1 nat err!)", "Prior Ablation*\n(HN 0.5, Comp)"]
    u6_secs = [m_row["total_sec"], m_cmp["total_sec"], m_hyb["total_sec"], m_abl["total_sec"]]
    u6_ess_s = [m_row["ess_per_sec_total"], m_cmp["ess_per_sec_total"], m_hyb["ess_per_sec_total"], m_abl["ess_per_sec_total"]]
    u6_pass = [m_row["validity_pass"], m_cmp["validity_pass"], m_hyb["validity_pass"], m_abl["validity_pass"]]
    u6_divs = [m_row["divergences"], m_cmp["divergences"], m_hyb["divergences"], m_abl["divergences"]]
    u6_cols = ["#94a3b8", "#0f5c6e", "#b53d3d", "#2a9d8f"]

    bars = ax.bar(u6_labels, u6_secs, color=u6_cols, width=0.52)
    for rect, sec, es, ok, dv in zip(bars, u6_secs, u6_ess_s, u6_pass, u6_divs, strict=True):
        tag = "PASS" if ok else f"FAIL (div={dv})"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            sec + 4.0,
            f"{sec:.1f}s\n{es:.1f} ESS/s\n{tag}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if ok else "normal",
            color="#0f5c6e" if ok else "#7f1d1d",
        )
    ax.set_ylim(0, 390.0)
    ax.set_ylabel("Attempt-2 Total Wall-Clock Time (Compile + Sample, sec)")
    ax.set_title(
        "D. U6 NYC 311 (29.8k Train, 1,348 Censored): Compression & Diagnostics\n"
        "Exact Comp. Passes (86.7s, 2.09× Cells); Failed Fits Excluded from Headline",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.text(
        0.025,
        0.96,
        "Lossless compression: 28,485 → 13,607 cells (2.09×); valid test_lpd = -3.7442.\n"
        "Explicit row (div=1) & GH-31 (div=2, Δlogp K31/63 = 13.06 nats) failed gate -> excluded.\n"
        "1.55× compares Attempt-2 wall clocks (no parity claim vs failed ref). *HN(0.5) ablation.",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef4e6", "edgecolor": "#a67c33"},
    )

    fig.suptitle(
        "MIDAS-Eval v0.3 Stage 4: Exploratory Retrospective Demos on Q8, U8, and U6 (Post-DAIRA-20)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.005,
        "Post-DAIRA-20 exploratory retrospective demonstrations only; locked DAIRA-20 outcomes remain unchanged. "
        "Strict gate: R̂ <= 1.02, bulk/tail ESS >= 200, div == 0.\n"
        "Q8 & U8 use nested 5-block date-blocked cross-fitting inside training (fold-local Q8 preprocessing; future outer test). "
        "Raw SHA-256 verified against pinned digests before parsing.",
        ha="center",
        fontsize=8.0,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.032, 1.0, 0.962))
    FIG18_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG18_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG18_OUT}")


if __name__ == "__main__":
    if STAGE2_JSON.exists():
        plot_fig16_marginalization_scaling()
    if STAGE3_JSON.exists():
        plot_fig17_sparsity_ladder_stacking()
    if STAGE4_JSON.exists():
        plot_fig18_stage4_retrospective_demos()
