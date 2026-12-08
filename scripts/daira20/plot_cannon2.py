#!/usr/bin/env python3
"""Render 4-panel DAIRA-20 Cannon 2 Run-1 summary figure (`fig14_daira20_cannon2_confirmatory.png`).

Reads `docs/daira20_results/cannon2_summary.json` (Run-1 numerical JSON preserved; executed based
on `c370ce1` plus documented in-session adapter/executor changes) and renders matched marginal
binary NLL comparisons with paired cluster bootstrap 95% CIs and provenance annotations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_JSON = REPO_ROOT / "docs" / "daira20_results" / "cannon2_summary.json"
FIG_OUT = REPO_ROOT / "docs" / "figures" / "fig14_daira20_cannon2_confirmatory.png"


def _fmt_rel(boot: dict[str, Any] | None) -> str:
    if not boot:
        return "n/a"
    pt = 100.0 * float(boot["rel_gain_point"])
    lo = 100.0 * float(boot["rel_gain_ci95_lo"])
    hi = 100.0 * float(boot["rel_gain_ci95_hi"])
    return f"{pt:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"


def plot_cannon2_figure(res: dict[str, Any], out_path: Path = FIG_OUT) -> None:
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
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    # ------------------------------------------------------------------
    # Panel A: Q2 VerbAgg IRT (20% primary + 50% secondary diagnostic)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    q2 = res["Q2"]
    q2_50 = q2["secondary_50pct_observed"]
    labels = [
        "Summary\n(20% obs)",
        "1PL Rasch\n(20% obs)",
        "MIDAS-Eval\n(20% primary)",
        "1PL Rasch\n(50% diag)",
        "MIDAS-Eval\n(50% diag*)",
    ]
    vals = [
        q2["summary_nll_mean"],
        q2["domain_nll_mean"],
        q2["midas_nll_mean"],
        q2_50["domain_nll_mean"],
        q2_50["midas_nll_mean"],
    ]
    cols = ["#94a3b8", "#64748b", "#0f5c6e", "#cbd5e1", "#5e97a4"]
    bars = ax.bar(labels, vals, color=cols, width=0.58)
    for rect, val in zip(bars, vals, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.2,
        )
    ax.set_ylim(0.0, max(vals) * 1.46)
    ax.set_ylabel("Marginal Held-Out Binary NLL (Lower Is Better)")
    ax.set_title(
        "Q2 (Tier I · Engine A): VerbAgg Psychometrics (316 × 24)\n"
        f"20% Primary: {q2['execution_status']} | vs Sum={q2['vs_summary_band']} | vs Rasch={q2['vs_domain_band']}",
        fontweight="bold",
        fontsize=10.6,
    )
    ax.text(
        0.025,
        0.96,
        f"Primary 20% (3 seeds, 316-person paired bootstrap 95% CI):\n"
        f"  vs Summary: {_fmt_rel(q2['bootstrap_vs_summary'])}\n"
        f"  vs 1PL Rasch: {_fmt_rel(q2['bootstrap_vs_domain'])}\n"
        f"*50% secondary diagnostic status: {q2_50['execution_status']} (bands UNAVAILABLE)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    # ------------------------------------------------------------------
    # Panel B: Q3 Lichess Chronological Info-Time Cutoff
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    q3 = res["Q3"]
    labels_q3 = [
        "Summary\nWin-Rate Diff",
        "Equal-Info\nFrozen BT",
        "MIDAS-Eval\nJudge-BT",
        "Richer-Info Ref\n(Pre-Game Glicko)",
    ]
    vals_q3 = [
        q3["summary_nll_mean"],
        q3["domain_equal_info_nll_mean"],
        q3["midas_nll_mean"],
        q3["richer_info_glicko_nll_mean"],
    ]
    cols_q3 = ["#94a3b8", "#64748b", "#0f5c6e", "#a67c33"]
    bars_q3 = ax.bar(labels_q3, vals_q3, color=cols_q3, width=0.56)
    for rect, val in zip(bars_q3, vals_q3, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.014,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.4,
        )
    ax.set_ylim(0.0, max(vals_q3) * 1.44)
    ax.set_ylabel("Chronological Held-Out Binary NLL (Lower Is Better)")
    ax.set_title(
        "Q3 (Tier I · Engine B): Lichess Rated Decisive Games (10.3k → 4.4k)\n"
        f"Status: {q3['execution_status']} | vs Sum={q3['vs_summary_band']} | vs Equal-Info BT={q3['vs_domain_band']}",
        fontweight="bold",
        fontsize=10.6,
    )
    ax.text(
        0.025,
        0.96,
        f"Historical Run-1 20-block bootstrap 95% CI (945 dup IDs; 10/4,435 shift blocks in v1.1.2):\n"
        f"  vs Summary: {_fmt_rel(q3['bootstrap_vs_summary'])}\n"
        f"  vs Equal-Info Frozen BT: {_fmt_rel(q3['bootstrap_vs_domain'])}\n"
        f"  vs Richer-Info Pre-Game Glicko Ref: {_fmt_rel(q3['bootstrap_vs_richer_info_glicko'])}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef4e6", "edgecolor": "#a67c33"},
    )

    # ------------------------------------------------------------------
    # Panel C: Q6 Cipriani 2018 Antidepressant NMA (Patient-Marginal)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    q6 = res["Q6"]
    labels_q6 = [
        "Summary\nPooled Drug Rate",
        "Arm-Based\nRidge NMA",
        "MIDAS-Eval\nHierarchical NMA",
    ]
    vals_q6 = [
        q6["summary_nll_mean"],
        q6["domain_nll_mean"],
        q6["midas_nll_mean"],
    ]
    cols_q6 = ["#94a3b8", "#64748b", "#0f5c6e"]
    bars_q6 = ax.bar(labels_q6, vals_q6, color=cols_q6, width=0.50)
    for rect, val in zip(bars_q6, vals_q6, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.004,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.6,
        )
    ax.set_ylim(0.60, max(vals_q6) + 0.065)
    ax.set_ylabel("Patient-Weighted Marginal Binary NLL (Zoomed 0.60–0.75)")
    ax.set_title(
        "Q6 (Tier I · Engine A): Cipriani (2018) Antidepressant NMA (111k Patients)\n"
        f"Status: {q6['execution_status']} | vs Sum={q6['vs_summary_band']} | vs Ridge NMA={q6['vs_domain_band']}",
        fontweight="bold",
        fontsize=10.6,
    )
    ax.text(
        0.025,
        0.96,
        f"5-fold × 3-seed within-trial arm completion (469-study paired bootstrap):\n"
        f"  vs Summary: {_fmt_rel(q6['bootstrap_vs_summary'])}\n"
        f"  vs Arm-Based Ridge NMA: {_fmt_rel(q6['bootstrap_vs_domain'])}\n"
        f"Note: Run-1 caught venlafaxine XR/IR split (24→22 drugs fixed in v1.1.2 + theta gate)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"},
    )

    # ------------------------------------------------------------------
    # Panel D: U3 Eurovision Jury vs Televote (2016-2019 Whole-Ballot)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    u3 = res.get("U3")
    if u3 is not None and u3.get("midas_nll_mean") is not None:
        labels_u3 = [
            "Summary\nRaw Points Diff",
            "Unadjusted\nL2 BT",
            "MIDAS-Eval\n(Pair-Weighted)",
            "MIDAS-Eval\n(Ballot-Eq Sens.)",
        ]
        vals_u3 = [
            u3["summary_nll_mean"],
            u3["domain_nll_mean"],
            u3["midas_nll_mean"],
            u3["ballot_eq_midas_nll_mean"],
        ]
        cols_u3 = ["#94a3b8", "#64748b", "#0f5c6e", "#5e97a4"]
        bars_u3 = ax.bar(labels_u3, vals_u3, color=cols_u3, width=0.55)
        for rect, val in zip(bars_u3, vals_u3, strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.012,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.4,
            )
        ax.set_ylim(0.0, max(vals_u3) * 1.46)
        ax.set_ylabel("Held-Out Whole-Ballot Pair Binary NLL (Lower Is Better)")
        ax.set_title(
            "U3 (Tier II · Engine B): Eurovision Jury vs Televote (2016–2019)\n"
            f"Status: {u3['execution_status']} | vs Sum={u3['vs_summary_band']} | vs Unadj BT={u3['vs_domain_band']}",
            fontweight="bold",
            fontsize=10.6,
        )
        n_bal = u3.get("clean_meta", {}).get("n_ballots", "?")
        ax.text(
            0.025,
            0.96,
            f"5-fold × 3-seed whole-ballot holdout ({n_bal} ballots; NON-CONFIRMATORY — {u3['execution_status']}):\n"
            f"  15/15 folds: 0 div, max R-hat 1.03–1.17 (global non-centered ZeroSumNormal; 4 disconnected years)\n"
            f"  Descriptive (unconverged) vs Sum: {_fmt_rel(u3['bootstrap_vs_summary'])} | vs BT: {_fmt_rel(u3['bootstrap_vs_domain'])}\n"
            f"  v1.1.2 adds Binomial agg + R02-F04 quarantine (caught 2 Belarus 2019 dup ballots)",
            transform=ax.transAxes,
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fdecec", "edgecolor": "#9b2226"},
        )
    else:
        ax.text(0.5, 0.5, "U3 Run-1 Pending", ha="center", va="center", fontsize=14, fontweight="bold")

    contract_short = str(res.get("meta", {}).get("contract_commit", "c370ce1"))[:7]
    fig.suptitle(
        f"DAIRA-20 Cannon 2 (Run-1 based on {contract_short} + adapter/executor changes): Core-Engine Audit (v0.1.1)",
        fontsize=13.4,
        fontweight="bold",
        y=0.982,
    )
    fig.text(
        0.5,
        0.008,
        f"Provenance: Run-1 based on {contract_short} plus documented in-session executor/adapter changes (2026-12-07 21:50 UTC) prior to R02 return. "
        "Run-1 numerical JSON preserved; figure annotations corrected. Q3 CIs are historical Run-1 intervals.",
        ha="center",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.028, 1.0, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Cannon 2 figure -> {out_path}")


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    plot_cannon2_figure(data, FIG_OUT)


if __name__ == "__main__":
    main()
