"""Generate unified 20-domain DAIRA-20 master overview figure (fig19).

Reads directly from the locked DAIRA-20 JSON receipts (Wave 1, Cannon 2 Run-1,
bounded Q6 post-audit rerun, Cannon 3 v0.2) and separately demarcates the
exploratory v0.3 R&D summary without altering any locked DAIRA-20 outcome.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "docs" / "daira20_results"
V03_DIR = REPO_ROOT / "docs" / "v03_results"
OUT_FIG = REPO_ROOT / "docs" / "figures" / "fig19_daira20_20domain_master_overview.png"


def build_master_overview() -> None:
    c2 = json.loads((RESULTS_DIR / "cannon2_summary.json").read_text(encoding="utf-8"))
    c2p = json.loads((RESULTS_DIR / "cannon2_v1_1_2_postaudit.json").read_text(encoding="utf-8"))
    c3 = json.loads((RESULTS_DIR / "cannon3_v02_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((V03_DIR / "stage4_retrospective_demos.json").read_text(encoding="utf-8"))

    # Complete fixed 20-domain roster in canonical order (Q1..Q10, then U1..U10)
    roster = [
        # Tier I — Domain-Baseline Comparisons (Q1..Q10)
        ("Q1", "Cavanagh EEG/DBS RT", "W1 Pilot", "PILOT", "Quarantined (WienerFPT pilot)"),
        ("Q2", "VerbAgg IRT (20% obs)", "C2 v0.1.1", "VALID", "GAIN / NEAR-TIE (+14.05% / +0.85%)"),
        ("Q3", "Lichess Chess (70/30)†", "C2 v0.1.1", "VALID", "GAIN / NEAR-TIE (+19.22% / -1.23%)†"),
        ("Q4", "ATP Tennis (3-Surface)", "Bucket C", "BLOCKED", "Needs 3-context opponent LKJ"),
        ("Q5", "SUPPORT2 Survival", "Bucket C", "BLOCKED", "Needs Day-3 AFT + clinical margin"),
        ("Q6", "Cipriani Lancet NMA*", "C2 v1.1.2*", "VALID", "INTERM / NEAR-TIE (+2.51% / +0.09%)*"),
        ("Q7", "AI4I Maint. (Synthetic)", "C3 v0.2", "FAILED", "CONVERGENCE_FAILED (4/15 folds)"),
        ("Q8", "Australian Rain (49 stn)", "C3 v0.2", "VALID", "GAIN / LOSS (+28.60% / -6.92%)"),
        ("Q9", "UCI Credit Default", "C3 v0.2", "VALID", "GAIN / LOSS (+11.15% / -6.24%)"),
        ("Q10", "PMLB AutoML Matrix", "Bucket C", "BLOCKED", "URL metadata-only + bounded cont."),
        # Tier II — Summary-Baseline Comparisons (U1..U10)
        ("U1", "OpenReview Peer Rev.", "Bucket C", "BLOCKED", "Gated source; no persistent IDs"),
        ("U2", "ISU Figure Skating", "W1 Pilot", "PILOT", "Quarantined (R̂=1.13 panel ridge)"),
        ("U3", "Eurovision Jury/Tele", "C2 v0.1.1", "FAILED", "CONVERGENCE_FAILED (0/15 folds)"),
        ("U4", "CQI Coffee Cupping", "W1 Pilot", "PILOT", "Quarantined (≥83.0 binary pilot)"),
        ("U5", "Cacao Craft Chocolate", "Bucket C", "BLOCKED", "Native quarter-point ordinal scale"),
        ("U6", "NYC 311 Closure Dur.", "C3 v0.2", "FAILED", "CONVERGENCE_FAILED (2 div > 0)"),
        ("U7", "Austin Animal Shelter", "Bucket C", "BLOCKED", "Competing risks (4 exit types)"),
        ("U8", "NYC DOHMH Grading", "C3 v0.2", "VALID", "INTERM / NEAR-TIE (+3.71% / +0.10%)"),
        ("U9", "ProPublica COMPAS", "C3 v0.2", "FAILED", "CONVERGENCE_FAILED (1/15 folds)"),
        ("U10", "Mario Kart 64 WRs", "W1 Pilot", "PILOT", "Quarantined (LKJ non-stationary)"),
    ]

    status_colors = {
        "VALID": ("#0f5c6e", "#e6f2f4"),
        "FAILED": ("#b53d3d", "#fbeaea"),
        "PILOT": ("#a66315", "#fdf3e6"),
        "BLOCKED": ("#475569", "#f1f5f9"),
    }

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(17.2, 10.8), dpi=180)
    fig.patch.set_facecolor("#faf9f6")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.0], height_ratios=[3.45, 1.15], wspace=0.22, hspace=0.28)

    # =========================================================================
    # Panel A (left full height): Complete 20-Domain Fixed-Denominator Ledger
    # =========================================================================
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_facecolor("#ffffff")
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.9, 22.8)
    ax_a.axis("off")

    ax_a.text(
        0.01,
        22.35,
        "A. Fixed 20-Domain DAIRA-20 Accounting Ledger (100% Roster Preserved)",
        fontsize=11.4,
        fontweight="bold",
        color="#0f172a",
        va="center",
    )
    ax_a.text(
        0.01,
        21.65,
        "6 VALID_CONVERGED  ·  4 CONVERGENCE_FAILED (locked)  ·  4 Pilot (quarantined)  ·  6 Bucket C Blocked",
        fontsize=8.3,
        color="#475569",
        va="center",
    )

    # Header bar
    ax_a.add_patch(mpatches.Rectangle((0.0, 20.65), 1.0, 0.62, facecolor="#1e293b", edgecolor="none"))
    for xpos, hdr in [(0.016, "ID"), (0.080, "Domain"), (0.362, "Batch"), (0.488, "Status"), (0.625, "Outcome / Boundary")]:
        ax_a.text(xpos, 20.96, hdr, fontsize=8.0, fontweight="bold", color="#ffffff", va="center")

    # Draw Tier I (Q1..Q10) and Tier II (U1..U10) with clean section dividers
    y_cursor = 20.15
    for idx, (did, name, batch, st, note) in enumerate(roster):
        if idx == 0:
            ax_a.add_patch(mpatches.Rectangle((0.0, y_cursor - 0.12), 1.0, 0.56, facecolor="#e2e8f0", edgecolor="none"))
            ax_a.text(
                0.016,
                y_cursor + 0.16,
                "TIER I — Domain-Baseline Benchmarks (Q1–Q10): 5 Converged · 1 Failed · 1 Pilot · 3 Blocked",
                fontsize=7.8,
                fontweight="bold",
                color="#1e293b",
                va="center",
            )
            y_cursor -= 0.72
        elif idx == 10:
            y_cursor -= 0.18
            ax_a.add_patch(mpatches.Rectangle((0.0, y_cursor - 0.12), 1.0, 0.56, facecolor="#e2e8f0", edgecolor="none"))
            ax_a.text(
                0.016,
                y_cursor + 0.16,
                "TIER II — Summary-Baseline Benchmarks (U1–U10): 1 Converged · 3 Failed · 3 Pilot · 3 Blocked",
                fontsize=7.8,
                fontweight="bold",
                color="#1e293b",
                va="center",
            )
            y_cursor -= 0.72

        fg, bg = status_colors[st]
        row_bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        ax_a.add_patch(mpatches.Rectangle((0.0, y_cursor - 0.34), 1.0, 0.76, facecolor=row_bg, edgecolor="#e2e8f0", linewidth=0.5))
        ax_a.text(0.016, y_cursor + 0.04, did, fontsize=8.1, fontweight="bold", color="#0f172a", va="center")
        ax_a.text(0.080, y_cursor + 0.04, name, fontsize=7.8, color="#1e293b", va="center")
        ax_a.text(0.362, y_cursor + 0.04, batch, fontsize=7.5, color="#475569", va="center")
        # Crisp rectangular status badge (zero aspect-ratio distortion)
        ax_a.add_patch(
            mpatches.Rectangle(
                (0.484, y_cursor - 0.21),
                0.118,
                0.50,
                facecolor=bg,
                edgecolor=fg,
                linewidth=0.9,
            )
        )
        ax_a.text(0.543, y_cursor + 0.04, st, fontsize=7.1, fontweight="bold", color=fg, ha="center", va="center")
        ax_a.text(0.625, y_cursor + 0.04, note, fontsize=7.45, color="#1e293b" if st == "VALID" else "#475569", va="center")
        y_cursor -= 0.82

    # Mandatory Tier II Aggregate Ruling box at bottom of Panel A
    ax_a.add_patch(
        mpatches.Rectangle(
            (0.0, -0.78),
            1.0,
            1.66,
            facecolor="#fef2f2",
            edgecolor="#b53d3d",
            linewidth=1.1,
        )
    )
    ax_a.text(
        0.025,
        0.46,
        "Mandatory Tier II Ruling (Fixed 10-Domain Denominator, R05 Closed):",
        fontsize=8.2,
        fontweight="bold",
        color="#991b1b",
        va="center",
    )
    ax_a.text(
        0.025,
        -0.18,
        "The original Tier II 6/10 majority claim is NOT demonstrated (0/10 fixed; 0/4 eligible GAIN vs Summary;\n"
        "1/4 INTERMEDIATE on U8; 3/4 CONVERGENCE_FAILED on U3, U9, U6; 3 quarantined pilots + 3 blocked).",
        fontsize=7.6,
        color="#7f1d1d",
        va="center",
    )

    # =========================================================================
    # Panel B (top right): Paired Relative NLL Gain Forest Plot (6 Converged)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#ffffff")
    ax_b.grid(axis="x", alpha=0.25)
    ax_b.set_axisbelow(True)

    converged_specs = [
        ("Q8 · Rain\n(C3 v0.2)", c3["Q8"]["bootstrap_vs_summary"], c3["Q8"]["bootstrap_vs_domain"], "vs HistGBDT"),
        ("Q3 · Lichess†\n(C2 v0.1.1)", c2["Q3"]["bootstrap_vs_summary"], c2["Q3"]["bootstrap_vs_domain"], "vs Frozen BT"),
        ("Q2 · VerbAgg\n(C2 v0.1.1)", c2["Q2"]["bootstrap_vs_summary"], c2["Q2"]["bootstrap_vs_domain"], "vs 1PL Rasch"),
        ("Q9 · Credit\n(C3 v0.2)", c3["Q9"]["bootstrap_vs_summary"], c3["Q9"]["bootstrap_vs_domain"], "vs HistGBDT"),
        ("U8 · NYC Food\n(C3 v0.2)", c3["U8"]["bootstrap_vs_summary"], c3["U8"]["bootstrap_vs_domain"], "vs Sparse L2"),
        ("Q6 · Cipriani*\n(C2 v1.1.2*)", c2p["Q6"]["bootstrap_vs_summary"], c2p["Q6"]["bootstrap_vs_domain"], "vs Ridge NMA"),
    ]

    # Rubric band shading
    ax_b.axvspan(-2.0, 2.0, color="#dcfce7", alpha=0.55, label="NEAR-TIE (±2%)")
    ax_b.axvline(0.0, color="#334155", linewidth=0.9, linestyle="-")
    ax_b.axvline(5.0, color="#0f5c6e", linewidth=1.0, linestyle="--", alpha=0.75, label="GAIN threshold (+5%)")
    ax_b.axvline(-5.0, color="#b53d3d", linewidth=1.0, linestyle="--", alpha=0.75, label="LOSS threshold (-5%)")

    y_pos = np.arange(len(converged_specs))[::-1]
    for yi, (lbl, b_sum, b_dom, dom_tag) in zip(y_pos, converged_specs, strict=True):
        s_pt = 100.0 * float(b_sum["rel_gain_point"])
        s_lo = 100.0 * float(b_sum["rel_gain_ci95_lo"])
        s_hi = 100.0 * float(b_sum["rel_gain_ci95_hi"])
        d_pt = 100.0 * float(b_dom["rel_gain_point"])
        d_lo = 100.0 * float(b_dom["rel_gain_ci95_lo"])
        d_hi = 100.0 * float(b_dom["rel_gain_ci95_hi"])

        # Summary comparator (teal circle, slightly above tick)
        ax_b.errorbar(
            s_pt,
            yi + 0.16,
            xerr=[[s_pt - s_lo], [s_hi - s_pt]],
            fmt="o",
            color="#0f5c6e",
            markersize=6.2,
            capsize=3.2,
            elinewidth=1.8,
            zorder=4,
            label="MIDAS vs Summary Baseline (95% CI)" if yi == y_pos[0] else None,
        )
        ax_b.text(
            s_hi + 0.7,
            yi + 0.16,
            f"{s_pt:+.2f}%",
            fontsize=7.6,
            fontweight="bold",
            color="#0f5c6e",
            va="center",
        )

        # Domain comparator (amber/red diamond, slightly below tick)
        d_col = "#b53d3d" if d_pt < -5.0 else "#d97706"
        ax_b.errorbar(
            d_pt,
            yi - 0.16,
            xerr=[[d_pt - d_lo], [d_hi - d_pt]],
            fmt="D",
            color=d_col,
            markersize=5.6,
            capsize=3.2,
            elinewidth=1.8,
            zorder=4,
            label="MIDAS vs Equal-Info Domain Comparator (95% CI)" if yi == y_pos[0] else None,
        )
        txt_x = d_lo - 0.8 if d_pt < 0.0 else d_hi + 0.8
        ha_align = "right" if d_pt < 0.0 else "left"
        ax_b.text(
            txt_x,
            yi - 0.16,
            f"{d_pt:+.2f}% ({dom_tag})",
            fontsize=7.25,
            fontweight="bold" if d_pt < -5.0 else "normal",
            color=d_col,
            ha=ha_align,
            va="center",
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([x[0] for x in converged_specs], fontsize=8.3, fontweight="bold")
    ax_b.set_xlim(-24.5, 43.0)
    ax_b.set_ylim(-0.65, len(converged_specs) - 0.35)
    ax_b.set_xlabel("Paired Relative Held-Out NLL Reduction (%) — Positive Favors MIDAS", fontsize=8.8)
    ax_b.set_title(
        "B. Converged Confirmatory Results Only (6/10 Passed Strict Gate)\n"
        "4 NEAR-TIE vs Domain (Q2, Q3†, Q6*, U8) · 2 Honest LOSS vs Trees (Q8, Q9)",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
    )
    ax_b.legend(loc="lower right", fontsize=6.9, framealpha=0.95)

    # =========================================================================
    # Panel C (bottom right): Separate Exploratory v0.3 R&D Highlight Box
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_facecolor("#f0f7f8")
    for spine in ax_c.spines.values():
        spine.set_visible(True)
        spine.set_color("#0f5c6e")
        spine.set_linewidth(1.1)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)

    q8_v3 = s4["Q8"]["paired_7day_block_ci_stacked_vs_gbdt_x"]
    q8_v3s = s4["Q8"]["paired_7day_block_ci_stacked_vs_gbdt_x_station"]
    u8_te = s4["U8"]["support_buckets"]["overall"]["ci_stacked_vs_gbdt_te"]
    u8_l2 = s4["U8"]["support_buckets"]["overall"]["ci_stacked_vs_sparse_l2"]
    u6_cmp = s4["U6"]["unchanged_prior_methods"]["compressed_exact"]

    ax_c.text(
        0.022,
        0.90,
        "C. Separate Post-DAIRA-20 Exploratory v0.3 R&D Track (Does NOT Reopen DAIRA-20)",
        fontsize=8.6,
        fontweight="bold",
        color="#0f5c6e",
        va="top",
    )
    v03_lines = (
        "• Exact lossless compression (≤1e-10 logp/dlogp): 13.6× ESS/s on 46.7k synthetic NMA;\n"
        f"  on U6 NYC 311, 28,485 → 13,607 cells (2.09×), valid Attempt-2 fit in {u6_cmp['total_sec']:.1f}s\n"
        f"  (lpd={u6_cmp['test_lpd']:.4f}; explicit row failed div=1 -> no parity claim; GH-31 caught 13.1-nat err).\n"
        "• Closed-form Sherman–Morrison Gaussian marginalization: 3.1–20.9× ESS/s (T=50..4,000).\n"
        f"• Nested date-blocked residual stacking (HistGBDT(X) + α_g): Q8 {q8_v3['rel_gain_pct']:+.2f}% vs GBDT(X)\n"
        f"  ({q8_v3s['rel_gain_pct']:+.2f}% vs GBDT+Stn); U8 exploratory {u8_te['rel_gain_pct']:+.2f}% [{u8_te['rel_gain_ci95_lo_pct']:+.2f}%, {u8_te['rel_gain_ci95_hi_pct']:+.2f}%]\n"
        f"  vs GBDT+TE (0.2482 overall; vs Sparse L2 {u8_l2['rel_gain_pct']:+.2f}%, CI crosses 0)."
    )
    ax_c.text(0.022, 0.76, v03_lines, fontsize=7.25, color="#1e293b", va="top", linespacing=1.34)

    fig.suptitle(
        "DAIRA-20 Master Overview: 20-Domain Robustness Audit of midas-eval & Separate v0.3 R&D",
        fontsize=14.0,
        fontweight="bold",
        color="#0f172a",
        y=0.978,
    )
    fig.text(
        0.5,
        0.012,
        "Original preregistration: d3508d0 · DAIRA-20 closed under Mira R05 (commit 1c58b6d) · Failed fits (Q7, U3, U9, U6) locked UNAVAILABLE and omitted from Panel B.\n"
        "*Q6 plotted from bounded post-audit v1.1.2 rerun (22 canonical drugs, full θ gate; Run-1 24-node JSON preserved verbatim). †Q3 displays historical Run-1 20-block CIs.",
        ha="center",
        fontsize=7.9,
        color="#475569",
        style="italic",
    )
    fig.subplots_adjust(left=0.022, right=0.982, top=0.905, bottom=0.065)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    build_master_overview()
