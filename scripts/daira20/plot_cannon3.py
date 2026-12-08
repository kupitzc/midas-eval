#!/usr/bin/env python3
"""Render 6-panel DAIRA-20 Phase 3 / Cannon 3 summary figure (`fig15_daira20_cannon3_v02.png`).

Reads `docs/daira20_results/cannon3_v02_summary.json` (executed against frozen pre-data v0.2
commit `c39ea1d`) and renders matched predictive scorecards for Bucket A (`Q7, Q8, Q9, U9`) and
Bucket B (`U8, U6`) with paired original-unit / cluster bootstrap 95% CIs and explicit
execution-status + boundary provenance annotations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_JSON = REPO_ROOT / "docs" / "daira20_results" / "cannon3_v02_summary.json"
FIG_OUT = REPO_ROOT / "docs" / "figures" / "fig15_daira20_cannon3_v02.png"


def _fmt_rel(boot: dict[str, Any] | None) -> str:
    if not boot or "rel_gain_point" not in boot:
        return "n/a"
    pt = 100.0 * float(boot["rel_gain_point"])
    lo = 100.0 * float(boot["rel_gain_ci95_lo"])
    hi = 100.0 * float(boot["rel_gain_ci95_hi"])
    return f"{pt:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"


def _fmt_nats(boot: dict[str, Any] | None) -> str:
    if not boot:
        return "n/a"
    pt = float(boot["diff_midas_minus_base"])
    lo = float(boot["diff_ci95_lo"])
    hi = float(boot["diff_ci95_hi"])
    return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}] nats"


def _status_box_style(status: str) -> dict[str, Any]:
    if status == "VALID_CONVERGED":
        return {"boxstyle": "round,pad=0.35", "facecolor": "#e9f3f5", "edgecolor": "#0f5c6e"}
    return {"boxstyle": "round,pad=0.35", "facecolor": "#fdecec", "edgecolor": "#9b2226"}


def _plot_nll_panel(
    ax: Any,
    *,
    title: str,
    labels: list[str],
    vals: list[float | None],
    cols: list[str],
    note_text: str,
    status: str,
    ylabel: str = "Held-Out Binary NLL (Lower Is Better)",
    zoom_floor: float | None = None,
) -> None:
    ax.set_facecolor("#ffffff")
    clean_labels, clean_vals, clean_cols = [], [], []
    for lbl, v, c in zip(labels, vals, cols, strict=True):
        if v is not None:
            clean_labels.append(lbl)
            clean_vals.append(float(v))
            clean_cols.append(c)

    if not clean_vals:
        ax.text(0.5, 0.5, f"No Scores ({status})", ha="center", va="center", fontsize=12, fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=10.2)
        return

    bars = ax.bar(clean_labels, clean_vals, color=clean_cols, width=0.54)
    y_min = 0.0 if zoom_floor is None else zoom_floor
    span = max(clean_vals) - y_min
    pad = max(span * 0.03, 0.004)
    for rect, val in zip(bars, clean_vals, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + pad,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.9,
        )
    ax.set_ylim(y_min, y_min + span * 1.56 + 0.01)
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.tick_params(axis="x", labelsize=8.6)
    ax.set_title(title, fontweight="bold", fontsize=10.1)
    ax.text(
        0.025,
        0.96,
        note_text,
        transform=ax.transAxes,
        va="top",
        fontsize=7.9,
        bbox=_status_box_style(status),
    )


def plot_cannon3_figure(res: dict[str, Any], out_path: Path = FIG_OUT) -> None:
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
    fig, axes = plt.subplots(3, 2, figsize=(15.6, 15.8), dpi=180)
    fig.patch.set_facecolor("#faf9f6")

    # ------------------------------------------------------------------
    # Panel A: Q7 UCI AI4I 2020 (Synthetic Benchmark)
    # ------------------------------------------------------------------
    q7 = res["Q7"]
    q7_seq = q7.get("sequence_block_sensitivity") or {}
    seq_line = (
        f"UDI 5-block seq sens: {q7_seq.get('execution_status')} "
        f"(MIDAS={q7_seq['midas_nll_mean']:.4f} vs HGBDT={q7_seq['domain_nll_mean']:.4f})"
        if q7_seq.get("midas_nll_mean") is not None and q7_seq.get("domain_nll_mean") is not None
        else f"UDI 5-block seq sens: {q7_seq.get('execution_status', 'n/a')}"
    )
    _plot_nll_panel(
        axes[0, 0],
        title=(
            "Q7 (Tier I · Synthetic Benchmark): UCI AI4I 2020 (10k Cycles)\n"
            f"Status: {q7['execution_status']} | vs Sum={q7['vs_summary_band']} | vs HistGBDT={q7['vs_domain_band']}"
        ),
        labels=["Summary\n(Type Rate)", "Secondary\nL2 Logistic", "Primary\nHistGBDT", "MIDAS v0.2\n(Type + 5 Cov)"],
        vals=[q7["summary_nll_mean"], q7["secondary_l2_nll_mean"], q7["domain_nll_mean"], q7["midas_nll_mean"]],
        cols=["#94a3b8", "#cbd5e1", "#64748b", "#0f5c6e"],
        note_text=(
            f"NON-CONFIRMATORY (CONVERGENCE_FAILED: 4/15 folds passed, M=3 funnel):\n"
            f"  Desc. vs Summary: {_fmt_rel(q7.get('bootstrap_vs_summary'))}\n"
            f"  Desc. vs HistGBDT: {_fmt_rel(q7.get('bootstrap_vs_domain'))} | vs L2: {_fmt_rel(q7.get('bootstrap_vs_secondary_l2'))}\n"
            f"  {seq_line}"
        ),
        status=q7["execution_status"],
    )

    # ------------------------------------------------------------------
    # Panel B: Q8 Australian Rain (Chronological Info-Time t*-1 day)
    # ------------------------------------------------------------------
    q8 = res["Q8"]
    _plot_nll_panel(
        axes[0, 1],
        title=(
            "Q8 (Tier I · Seen-Station Temporal): Australian Rain (49 Stations)\n"
            f"Status: {q8['execution_status']} | vs Sum={q8['vs_summary_band']} | vs HistGBDT={q8['vs_domain_band']}"
        ),
        labels=["Summary\n(Station Clim.)", "Secondary\nL2 Logistic", "Primary\nHistGBDT", "MIDAS v0.2\n(Stn+Qtr+12 Cov)"],
        vals=[q8["summary_nll_mean"], q8["secondary_l2_nll_mean"], q8["domain_nll_mean"], q8["midas_nll_mean"]],
        cols=["#94a3b8", "#cbd5e1", "#64748b", "#0f5c6e"],
        note_text=(
            f"Chronological Train <= t*-1d / Test >= t* (7-day all-station block bootstrap):\n"
            f"  vs Summary: {_fmt_rel(q8.get('bootstrap_vs_summary'))}\n"
            f"  vs HistGBDT: {_fmt_rel(q8.get('bootstrap_vs_domain'))} | vs L2: {_fmt_rel(q8.get('bootstrap_vs_secondary_l2'))}\n"
            f"  Train={q8.get('split_info', {}).get('n_train', '?'):,} | Test={q8.get('split_info', {}).get('n_test', '?'):,}"
        ),
        status=q8["execution_status"],
    )

    # ------------------------------------------------------------------
    # Panel C: Q9 UCI 350 Credit Default
    # ------------------------------------------------------------------
    q9 = res["Q9"]
    _plot_nll_panel(
        axes[1, 0],
        title=(
            "Q9 (Tier I · Within-Cohort CV): UCI 350 Credit Default (30k Accounts)\n"
            f"Status: {q9['execution_status']} | vs Sum={q9['vs_summary_band']} | vs HistGBDT={q9['vs_domain_band']}"
        ),
        labels=["Summary\n(Cohort Rate)", "Secondary\nL2 Logistic", "Primary\nHistGBDT", "MIDAS v0.2\n(Cohort+21 Cov)"],
        vals=[q9["summary_nll_mean"], q9["secondary_l2_nll_mean"], q9["domain_nll_mean"], q9["midas_nll_mean"]],
        cols=["#94a3b8", "#cbd5e1", "#64748b", "#0f5c6e"],
        note_text=(
            f"5-fold × 3-seed paired original-unit bootstrap (30k accounts, PAY_0 & PAY_2..6):\n"
            f"  vs Summary: {_fmt_rel(q9.get('bootstrap_vs_summary'))}\n"
            f"  vs HistGBDT: {_fmt_rel(q9.get('bootstrap_vs_domain'))} | vs L2: {_fmt_rel(q9.get('bootstrap_vs_secondary_l2'))}\n"
            f"  Within-cohort 2005 Taiwanese cohort (not macroeconomic period transport)"
        ),
        status=q9["execution_status"],
    )

    # ------------------------------------------------------------------
    # Panel D: U9 ProPublica COMPAS Recidivism Calibration Audit
    # ------------------------------------------------------------------
    u9 = res["U9"]
    slopes = u9.get("subgroup_calibration_slopes") or {}
    aa_sl = slopes.get("African-American")
    ca_sl = slopes.get("Caucasian")
    slope_str = (
        f"Subgroup z-score slopes: AA={aa_sl['mean']:.2f} [{aa_sl['ci95_lo']:.2f},{aa_sl['ci95_hi']:.2f}], "
        f"Cauc={ca_sl['mean']:.2f} [{ca_sl['ci95_lo']:.2f},{ca_sl['ci95_hi']:.2f}]"
        if aa_sl and ca_sl
        else "Subgroup slopes: unavailable"
    )
    _plot_nll_panel(
        axes[1, 1],
        title=(
            "U9 (Tier II · Calibration Audit): ProPublica COMPAS (6.2k Defendants)\n"
            f"Status: {u9['execution_status']} | vs Decile={u9['vs_summary_band']} | vs Aware L2={u9['vs_domain_band']}"
        ),
        labels=["Summary\n(Decile Only)", "Secondary\nGroup-Blind L2", "Primary\nGroup-Aware L2", "MIDAS v0.2\n(Subgroup Slopes)"],
        vals=[u9["summary_nll_mean"], u9["group_blind_nll_mean"], u9["domain_nll_mean"], u9["midas_nll_mean"]],
        cols=["#94a3b8", "#cbd5e1", "#64748b", "#0f5c6e"],
        note_text=(
            f"NON-CONFIRMATORY (CONVERGENCE_FAILED: 1/15 folds passed; audit only, NOT sentencing):\n"
            f"  Desc. vs Decile Summary: {_fmt_rel(u9.get('bootstrap_vs_summary'))}\n"
            f"  Desc. vs Group-Aware L2: {_fmt_rel(u9.get('bootstrap_vs_domain'))} | vs Blind L2: {_fmt_rel(u9.get('bootstrap_vs_group_blind'))}\n"
            f"  {slope_str}"
        ),
        status=u9["execution_status"],
        zoom_floor=0.50,
    )

    # ------------------------------------------------------------------
    # Panel E: U8 NYC DOHMH Restaurant Grading (43nn-pn8j)
    # ------------------------------------------------------------------
    u8 = res["U8"]
    u8_cm = u8.get("clean_meta") or {}
    u8_sm = u8.get("split_meta") or {}
    _plot_nll_panel(
        axes[2, 0],
        title=(
            "U8 (Tier II · Bucket B): NYC DOHMH Restaurant Grading (2024–2025)\n"
            f"Status: {u8['execution_status']} | vs Sum={u8['vs_summary_band']} | vs Sparse L2={u8['vs_domain_band']}"
        ),
        labels=["Summary\n(Boro × Stage)", "Primary\nSparse L2 Logistic", "MIDAS v0.2\n(CAMIS+Cuisine)"],
        vals=[u8["summary_nll_mean"], u8["domain_nll_mean"], u8["midas_nll_mean"]],
        cols=["#94a3b8", "#64748b", "#0f5c6e"],
        note_text=(
            f"Retrospective active-at-snapshot conditional A/B/C (CAMIS-clustered bootstrap):\n"
            f"  vs Summary: {_fmt_rel(u8.get('bootstrap_vs_summary'))}\n"
            f"  vs Sparse L2: {_fmt_rel(u8.get('bootstrap_vs_domain'))}\n"
            f"  Graded={u8_cm.get('n_graded_abc_inspections', '?'):,} | Conflicts quar={u8_cm.get('n_quarantined_grade_conflicts', 0)} | "
            f"Seen CAMIS={100.0 * float(u8_sm.get('test_seen_camis_fraction', 0.0)):.1f}%"
        ),
        status=u8["execution_status"],
    )

    # ------------------------------------------------------------------
    # Panel F: U6 NYC 311 Administrative-Closure Duration (erm2-nwe9)
    # ------------------------------------------------------------------
    ax = axes[2, 1]
    ax.set_facecolor("#ffffff")
    u6 = res["U6"]
    u6_cm = u6.get("clean_meta") or {}
    u6_labels, u6_vals, u6_cols = [], [], []
    for lbl, v, c in [
        ("Summary\n(Uncens. Boro)", u6.get("summary_lpd_mean"), "#94a3b8"),
        ("Primary\nCensored L2 AFT", u6.get("domain_lpd_mean"), "#64748b"),
        ("MIDAS v0.2\nDuration-Only", u6.get("midas_lpd_mean"), "#0f5c6e"),
    ]:
        if v is not None:
            u6_labels.append(lbl)
            u6_vals.append(float(v))
            u6_cols.append(c)

    if u6_vals:
        # Anchor bars upward from y_floor so taller bar = higher (better) censored lpd and top box has clean whitespace
        y_floor = math.floor(min(u6_vals) * 10.0) / 10.0 - 0.20
        heights = [v - y_floor for v in u6_vals]
        bars = ax.bar(u6_labels, heights, bottom=y_floor, color=u6_cols, width=0.50)
        span_v = max(heights)
        ax.set_ylim(y_floor, y_floor + span_v * 1.62 + 0.05)
        for rect, val in zip(bars, u6_vals, strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + span_v * 0.03,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.0,
            )
    ax.set_ylabel("Censored Log Pred. Density (nats/req · Higher Is Better)", fontsize=9.1)
    ax.tick_params(axis="x", labelsize=8.6)
    ax.set_title(
        "U6 (Tier II · Bucket B): NYC 311 Admin. Closure Duration (2025 1%)\n"
        f"Status: {u6['execution_status']} | 0.02 nats: vs Sum={u6['vs_summary_band']} | vs AFT={u6['vs_domain_band']}",
        fontweight="bold",
        fontsize=10.1,
    )
    ax.text(
        0.025,
        0.96,
        f"NON-CONFIRMATORY (CONVERGENCE_FAILED: Attempt 2 rhat=1.0074, ESS=405, div=2>0):\n"
        f"  Desc. vs Uncensored Summary: {_fmt_nats(u6.get('bootstrap_vs_summary'))}\n"
        f"  Desc. vs Censored L2 AFT: {_fmt_nats(u6.get('bootstrap_vs_domain'))}\n"
        f"  Study conv. 0.02/0.05 nats (UNAVAILABLE) | Train={u6_cm.get('n_train', '?'):,} Test={u6_cm.get('n_test', '?'):,}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.8,
        bbox=_status_box_style(u6["execution_status"]),
    )

    contract_short = str(res.get("meta", {}).get("contract_commit", "c39ea1d"))[:7]
    fig.suptitle(
        f"DAIRA-20 Phase 3 / Cannon 3 (midas-eval v0.2 @ {contract_short}): Bucket A & Bucket B Audit",
        fontsize=14.4,
        fontweight="bold",
        y=0.986,
    )
    fig.text(
        0.5,
        0.006,
        f"Provenance: Pre-data v0.2 contract frozen at {contract_short} prior to Bucket A/B fetch (SHA-256 receipts in docs/daira20_results/). "
        "Tier II denominator remains fixed at 10 (3 pilot + 3 blocked + 4 eligible: U3, U6, U8, U9); original 6/10 majority claim not demonstrated.",
        ha="center",
        fontsize=8.4,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=(0.0, 0.022, 1.0, 0.964))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Cannon 3 figure -> {out_path}")


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    plot_cannon3_figure(data, FIG_OUT)


if __name__ == "__main__":
    main()
