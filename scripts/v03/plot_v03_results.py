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
FIG16_OUT = REPO_ROOT / "docs" / "figures" / "fig16_v03_marginalization_scaling.png"
FIG17_OUT = REPO_ROOT / "docs" / "figures" / "fig17_v03_sparsity_ladder_stacking.png"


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
        "C. Track A (LogNormal, Unchanged Priors): 3–21× ESS/s + Convergence Rescue\n"
        "Analytical b_t recovery vs explicit NUTS: r = 0.99998 (max MCSE |z| <= 2.4)",
        fontweight="bold",
        fontsize=10.0,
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
        ("bayes_oracle", "#111827", ":", "", "Finite-Sample Bayes Oracle"),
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
    ax.plot(x, oracle_vals, color="#111827", linestyle=":", marker="_", markersize=14, markeredgewidth=2.2, linewidth=1.3, label="Bayes Oracle")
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
        f"D. Controlled Sparsity-Ladder Crossover Curve (γ_NL = {ladder[0]['gamma_nl']}, σ_α = {ladder[0]['sigma_alpha']})\n"
        "Unidentifiable at Pure n=1; Peak Advantage at Sparse n=2–8; Ties TE at n=64",
        fontweight="bold",
        fontsize=9.9,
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


if __name__ == "__main__":
    if STAGE2_JSON.exists():
        plot_fig16_marginalization_scaling()
    if STAGE3_JSON.exists():
        plot_fig17_sparsity_ladder_stacking()
