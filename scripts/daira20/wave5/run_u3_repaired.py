#!/usr/bin/env python3
"""DAIRA-20 Wave 5 Diagnostic Repair for Cannon 2 Failed-Convergence Domain U3 (Eurovision).

Root-cause diagnosis:
  Eurovision 2016-2019 comprises 4 completely disconnected contest-year graphs (a 2016 entry
  never competes head-to-head against a 2017/2018/2019 entry). Placing one global
  `ZeroSumNormal` across all 104 entries left a 3-dimensional unidentified year-mean nullspace
  (c_2016, c_2017, c_2018) floating purely on the prior, driving Rhat=1.06-1.14 and ESS=26-68
  with 0 divergences across all 15 folds.

Principled engine repair (`judge_bt_midas.py`):
  - `component_zero_sum=True`: detects connected components of the `(model_a, model_b)` graph
    and places an independent `ZeroSumNormal` constraint on each contest year.
  - `use_binomial_aggregation=True`: exact sufficient-statistic Binomial cell aggregation (~15x speedup).
  - `theta_parameterization="centered"` (optional, verified on fold 0 against non-centered).
  - Full `R02-F04` ballot quarantine (quarantines the 2 conflicting Belarus->Russia 2019 ballots).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from midas_eval.models.judge_bt_midas import build_pairwise_design, fit_judge_bt_midas
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    binary_brier_score,
    binary_ece,
    binary_nll_per_obs,
    flatten_posterior_var,
    marginal_binary_nll_from_draws,
    paired_cluster_bootstrap_diff,
    predict_judge_bt_draws,
    run_with_convergence_retry,
)
from scripts.daira20.run_u3_eurovision import (
    assign_whole_ballot_folds,
    ballot_equal_weighted_nll,
    expand_ballots_to_pairs,
    fit_u3_baselines,
    prepare_eurovision_ballots,
)
from scripts.daira20.validate_registry import evaluate_domain_scorecard

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_DIR = REPO_ROOT / "docs" / "daira20_results" / "wave5_completion"
U3_HEADLINE_VARS_FULL = ("sigma_theta", "kappa_judge", "theta")


def _fit_u3_worker(
    train_design: Any,
    theta_param: str,
    seed_offset: int,
    chains: int,
    tune: int,
    draws: int,
    target_accept: float,
    sampler_seed: int,
) -> Any:
    _, idata = fit_judge_bt_midas(
        train_design,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=True,
        component_zero_sum=True,
        theta_parameterization=theta_param,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_seed=int(sampler_seed + seed_offset),
    )
    return idata


def run_u3_repaired(*, theta_param: str = "centered") -> dict[str, Any]:
    t0 = time.perf_counter()
    entries_df = pd.read_csv(RAW_ROOT / "U3_eurovision" / "eurovision.csv")
    votes_df = pd.read_csv(RAW_ROOT / "U3_eurovision" / "eurovision-votes.csv")
    ballots_df, clean_meta = prepare_eurovision_ballots(entries_df, votes_df, min_year=2016, max_year=2019)

    attempts = [
        {
            "attempt": 1,
            "chains": 4,
            "tune": 1000,
            "draws": 1000,
            "target_accept": 0.92,
            "sampler_seed": 20261207,
            "runtime_cap_sec": 600.0,
        },
        {
            "attempt": 2,
            "chains": 4,
            "tune": 1500,
            "draws": 1000,
            "target_accept": 0.96,
            "sampler_seed": 20261208,
            "runtime_cap_sec": 900.0,
        },
    ]

    all_ballots: list[str] = []
    all_sum, all_dom, all_mid, all_y, all_pmid = [], [], [], [], []
    seed_reports = []
    overall_status = "VALID_CONVERGED"
    passed_folds = 0
    total_folds = 0

    for s_idx, seed in enumerate((101, 202, 303)):
        b_fold = assign_whole_ballot_folds(ballots_df, n_folds=5, seed=seed)
        s_ballots: list[str] = []
        s_sum, s_dom, s_mid = [], [], []
        fold_retries = []

        for f in range(5):
            total_folds += 1
            split_map = {bid: ("test" if fld == f else "train") for bid, fld in b_fold.items()}
            pairs_all, _ = expand_ballots_to_pairs(ballots_df, split_map)
            tr_ballots = ballots_df[ballots_df["ballot_id"].map(split_map) == "train"].copy()
            tr_pairs = pairs_all[pairs_all["split"] == "train"].reset_index(drop=True)
            te_pairs = pairs_all[pairs_all["split"] == "test"].reset_index(drop=True)
            y_te = te_pairs["y_a_wins"].to_numpy(dtype=np.float64)

            base = fit_u3_baselines(tr_ballots, tr_pairs, te_pairs, seed=seed + f)
            sum_l = binary_nll_per_obs(y_te, base["p_summary"])
            dom_l = binary_nll_per_obs(y_te, base["p_domain"])

            tr_design = build_pairwise_design(tr_pairs, judge_col="jury_or_televoting", require_style_cols=False)
            fit_worker = partial(_fit_u3_worker, tr_design, theta_param, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker,
                U3_HEADLINE_VARS_FULL,
                attempts=attempts,
                enforce_hard_deadline=False,
            )
            if status == "VALID_CONVERGED":
                passed_folds += 1
            elif overall_status == "VALID_CONVERGED":
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            if idata is not None:
                p_draws = predict_judge_bt_draws(
                    idata,
                    tr_design,
                    te_pairs,
                    judge_col="jury_or_televoting",
                    include_position_bias=False,
                    include_judge_temperature=True,
                    seed=FROZEN_BOOTSTRAP_SEED + s_idx * 10 + f,
                )
                _, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
                bids_te = te_pairs["ballot_id"].astype(str).tolist()
                s_ballots.extend(bids_te)
                s_sum.append(sum_l)
                s_dom.append(dom_l)
                s_mid.append(mid_l)
                all_ballots.extend(bids_te)
                all_sum.append(sum_l)
                all_dom.append(dom_l)
                all_mid.append(mid_l)
                all_y.append(y_te)
                all_pmid.append(p_bar)
            print(
                f"  U3 seed={seed} fold={f}: {status} | rhat={retry_logs[-1]['max_rhat']:.4f} "
                f"ess_b={retry_logs[-1]['min_ess_bulk']:.1f} div={retry_logs[-1]['divergences']} "
                f"({retry_logs[-1]['elapsed_sec']}s)",
                flush=True,
            )

        cs, cd, cm = np.concatenate(s_sum), np.concatenate(s_dom), np.concatenate(s_mid)
        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_pair_nll": float(cs.mean()),
                "domain_pair_nll": float(cd.mean()),
                "midas_pair_nll": float(cm.mean()),
                "summary_ballot_eq_nll": ballot_equal_weighted_nll(s_ballots, cs),
                "domain_ballot_eq_nll": ballot_equal_weighted_nll(s_ballots, cd),
                "midas_ballot_eq_nll": ballot_equal_weighted_nll(s_ballots, cm),
                "fold_retries": fold_retries,
            }
        )

    # Full-dataset posterior for Jury vs Televote sharpness ratio kappa_J / kappa_T
    full_map = {str(b): "train" for b in ballots_df["ballot_id"].unique()}
    full_pairs, _ = expand_ballots_to_pairs(ballots_df, full_map)
    full_design = build_pairwise_design(full_pairs, judge_col="jury_or_televoting", require_style_cols=False)
    full_worker = partial(_fit_u3_worker, full_design, theta_param, 999)
    full_status, full_idata, full_logs = run_with_convergence_retry(
        full_worker, U3_HEADLINE_VARS_FULL, attempts=attempts, enforce_hard_deadline=False
    )
    kappa_summary: dict[str, Any] = {}
    if full_status == "VALID_CONVERGED" and full_idata is not None:
        kap_d = flatten_posterior_var(full_idata, "kappa_judge")
        j_names = list(full_design.judges)
        j_idx = j_names.index("J")
        t_idx = j_names.index("T")
        ratio = kap_d[:, j_idx] / np.maximum(kap_d[:, t_idx], 1e-9)
        kappa_summary = {
            "kappa_J_mean": float(kap_d[:, j_idx].mean()),
            "kappa_T_mean": float(kap_d[:, t_idx].mean()),
            "kappa_J_over_T_mean": float(ratio.mean()),
            "kappa_J_over_T_ci95": [float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))],
            "p_televote_sharper_than_jury": float((kap_d[:, t_idx] > kap_d[:, j_idx]).mean()),
        }

    mean_sum = float(np.mean([r["summary_pair_nll"] for r in seed_reports]))
    mean_dom = float(np.mean([r["domain_pair_nll"] for r in seed_reports]))
    mean_mid = float(np.mean([r["midas_pair_nll"] for r in seed_reports]))
    boot_sum = paired_cluster_bootstrap_diff(
        all_ballots, np.concatenate(all_sum), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    boot_dom = paired_cluster_bootstrap_diff(
        all_ballots, np.concatenate(all_dom), np.concatenate(all_mid), seed=FROZEN_BOOTSTRAP_SEED, n_boot=FROZEN_BOOTSTRAP_REPS
    )
    sc = evaluate_domain_scorecard(
        domain_id="U3",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom,
    )
    out = {
        "domain_id": "U3",
        "wave": "wave5_diagnostic_repair",
        "root_cause_diagnosis": (
            "4 disconnected Eurovision contest years (2016-2019) shared one global ZeroSumNormal(104), "
            "leaving a 3D unidentified between-year mean nullspace (Rhat=1.06-1.14, ESS=26-68, div=0)."
        ),
        "repair_applied": (
            f"judge_bt_midas(component_zero_sum=True, kappa_identifiability='zero_sum', "
            f"use_binomial_aggregation=True, theta_parameterization={theta_param!r}) + R02-F04 ballot quarantine."
        ),
        "execution_status": sc.execution_status,
        "passed_folds": passed_folds,
        "total_folds": total_folds,
        "vs_summary_band": sc.vs_summary_band,
        "vs_domain_band": sc.vs_domain_band,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "midas_nll_mean": mean_mid,
        "ballot_eq_midas_nll_mean": float(np.mean([r["midas_ballot_eq_nll"] for r in seed_reports])),
        "midas_brier_mean": binary_brier_score(np.concatenate(all_y), np.concatenate(all_pmid)),
        "midas_ece_mean": binary_ece(np.concatenate(all_y), np.concatenate(all_pmid)),
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "full_posterior_status": full_status,
        "full_posterior_retry_logs": full_logs,
        "kappa_jury_vs_televote": kappa_summary,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[U3 REPAIRED] status={out['execution_status']} ({passed_folds}/{total_folds}) | full={full_status} "
        f"| vs_sum={out['vs_summary_band']} ({100.0 * boot_sum['rel_gain_point']:+.2f}%) "
        f"| vs_dom={out['vs_domain_band']} ({100.0 * boot_dom['rel_gain_point']:+.2f}%) | kappa={kappa_summary} "
        f"| elapsed={out['elapsed_sec']}s",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta-param", default="centered", choices=["centered", "non_centered"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = run_u3_repaired(theta_param=args.theta_param)
    out_path = OUT_DIR / "U3_repaired.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
