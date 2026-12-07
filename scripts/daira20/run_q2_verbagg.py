#!/usr/bin/env python3
"""DAIRA-20 Q2 (VerbAgg IRT) executable pre-data contract runner (D02).

Source pin:
  vincentarelbundock/Rdatasets@cc03c29690889dbe83089f5206e2422db8c3f71f:csv/lme4/VerbAgg.csv

Contract rules:
- Canonical binary target r2 in {'N', 'Y'} -> {0, 1} (reject unknown labels loudly).
- Unique (id, item) cell keys; log missing/duplicate rows before splitting.
- Deterministic outcome-blind cell mask guaranteeing >= 1 train cell per person & per item
  via sorted keys + seeded RNG + forced coverage + random fill to round(obs_frac * N)
  (1,517 for 20% and 3,792 for 50% on complete 7,584 cells).
- Summary baseline: Laplace (+1, +2) person endorsement rate on training cells.
- Domain baseline: L2-penalized 1PL Rasch logistic strictly on (intercept + person + item)
  with finite penalty grid [0.01, 0.1, 1.0, 10.0] selected via deterministic inner 5-fold CV.
- MIDAS Engine A: AgentMidasConfig(include_compute_submodel=False, include_model_horizon_slopes=False,
  include_scaffold_effects=True, include_suite_effects=False, include_task_family_effects=True,
  include_task_effects=True, use_binomial_aggregation=True). Note mode and btype x situ are
  nested within item identity (regularized predictive components, not independently identified).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.daira20.common import (
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        binary_brier_score,
        binary_ece,
        binary_nll_per_obs,
        clip_probs,
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from scripts.daira20.validate_registry import evaluate_domain_scorecard
except ImportError:
    from common import (  # type: ignore[no-redef]
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        binary_brier_score,
        binary_ece,
        binary_nll_per_obs,
        clip_probs,
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from validate_registry import evaluate_domain_scorecard  # type: ignore[no-redef]

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig

Q2_PINNED_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "cc03c29690889dbe83089f5206e2422db8c3f71f/csv/lme4/VerbAgg.csv"
)
Q2_RASCH_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q2_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "sigma_theta", "sigma_task_acc", "sigma_fam_acc")


def clean_verbagg_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and standardize VerbAgg table into canonical Engine A columns."""
    required = {"id", "item", "btype", "situ", "mode", "r2"}
    missing_cols = required - set(raw_df.columns)
    if missing_cols:
        raise ValueError(f"VerbAgg table missing required columns: {sorted(missing_cols)}")

    n_raw = len(raw_df)
    work = raw_df[list(required)].copy()
    n_missing = int(work.isna().any(axis=1).sum())
    work = work.dropna().reset_index(drop=True)

    # Canonical N/Y -> 0/1 check (fail loudly on unknown labels)
    r2_norm = work["r2"].astype(str).str.strip().str.upper()
    bad_labels = sorted(set(r2_norm.unique()) - {"N", "Y"})
    if bad_labels:
        raise ValueError(f"VerbAgg r2 contains invalid labels {bad_labels}; expected strictly 'N' or 'Y'.")
    work["score_binarized"] = (r2_norm == "Y").astype(int)

    work["model"] = work["id"].astype(str).str.strip()
    work["task_id"] = work["item"].astype(str).str.strip()
    work["scaffold"] = work["mode"].astype(str).str.strip()
    work["task_family"] = work["btype"].astype(str).str.strip() + "__" + work["situ"].astype(str).str.strip()
    work["suite"] = "verbagg"
    work["human_minutes"] = 1.0

    # Check duplicate (id, item) keys deterministically
    dup_mask = work.duplicated(subset=["model", "task_id"], keep="first")
    n_dups = int(dup_mask.sum())
    if n_dups > 0:
        raise ValueError(f"VerbAgg table contains {n_dups} duplicate (id, item) keys; resolve before splitting.")

    work = work.sort_values(["model", "task_id"], kind="mergesort").reset_index(drop=True)
    meta = {
        "n_raw": n_raw,
        "n_missing_dropped": n_missing,
        "n_duplicates_found": n_dups,
        "n_clean": len(work),
        "n_persons": int(work["model"].nunique()),
        "n_items": int(work["task_id"].nunique()),
    }
    return work, meta


def make_q2_cell_mask(
    df: pd.DataFrame,
    *,
    observed_fraction: float = 0.20,
    seed: int = 101,
) -> np.ndarray:
    """Deterministic outcome-blind cell mask guaranteeing >= 1 observed cell per person and item.

    Uses sorted `(model, task_id)` order, forces 1 randomly chosen cell per person and per
    item into training (strictly without inspecting `score_binarized`), then randomly fills
    remaining training slots to exact `round(observed_fraction * len(df))`.
    """
    if not (0.0 < observed_fraction < 1.0):
        raise ValueError(f"observed_fraction must lie in (0, 1); got {observed_fraction}.")

    ordered = df[["model", "task_id"]].reset_index(drop=True)
    n_total = len(ordered)
    target_train = round(observed_fraction * n_total)
    rng = np.random.default_rng(seed)

    train_indices: set[int] = set()
    # 1. Forced coverage: 1 cell per person (sorted person IDs)
    for person in sorted(ordered["model"].unique().tolist()):
        candidates = ordered.index[ordered["model"] == person].to_numpy(dtype=int)
        chosen = int(rng.choice(candidates))
        train_indices.add(chosen)

    # 2. Forced coverage: 1 cell per item (sorted item IDs, only if not already covered)
    for item in sorted(ordered["task_id"].unique().tolist()):
        candidates = ordered.index[ordered["task_id"] == item].to_numpy(dtype=int)
        if not any(int(c) in train_indices for c in candidates):
            chosen = int(rng.choice(candidates))
            train_indices.add(chosen)

    if len(train_indices) > target_train:
        raise ValueError(
            f"Forced person/item coverage requires {len(train_indices)} cells, exceeding "
            f"target_train={target_train} for observed_fraction={observed_fraction}."
        )

    # 3. Random fill to exact target_train from remaining cells
    remaining = np.array([i for i in range(n_total) if i not in train_indices], dtype=int)
    n_fill = target_train - len(train_indices)
    if n_fill > 0:
        picked = rng.choice(remaining, size=n_fill, replace=False)
        train_indices.update(int(i) for i in picked)

    mask = np.zeros(n_total, dtype=bool)
    mask[sorted(train_indices)] = True
    return mask


def _encode_rasch_design(
    df: pd.DataFrame,
    persons: tuple[str, ...],
    items: tuple[str, ...],
) -> np.ndarray:
    """Strictly person + item indicator design matrix mapped by training label universes."""
    p_map = {k: i for i, k in enumerate(persons)}
    i_map = {k: i for i, k in enumerate(items)}
    n_p = len(persons)
    X = np.zeros((len(df), n_p + len(items)), dtype=np.float64)
    for row_idx, (p_lbl, i_lbl) in enumerate(
        zip(df["model"].astype(str), df["task_id"].astype(str), strict=True)
    ):
        if p_lbl in p_map:
            X[row_idx, p_map[p_lbl]] = 1.0
        if i_lbl in i_map:
            X[row_idx, n_p + i_map[i_lbl]] = 1.0
    return X


def fit_q2_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = Q2_RASCH_L2_GRID,
) -> dict[str, Any]:
    """Fit Q2 summary (Laplace person rate) and domain (inner-CV L2 1PL Rasch) baselines."""
    # 1. Summary baseline: Laplace (+1, +2) person endorsement rate on train cells
    grp = train_df.groupby("model")["score_binarized"].agg(["sum", "count"])
    global_rate = (float(train_df["score_binarized"].sum()) + 1.0) / (len(train_df) + 2.0)
    person_rate = {
        str(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0)
        for k, r in grp.iterrows()
    }
    p_summary = clip_probs(
        np.array([person_rate.get(str(m), global_rate) for m in test_df["model"]], dtype=np.float64)
    )

    # 2. Domain baseline: L2-penalized 1PL Rasch (intercept + person + item) via inner 5-fold CV
    persons = tuple(sorted(train_df["model"].astype(str).unique().tolist()))
    items = tuple(sorted(train_df["task_id"].astype(str).unique().tolist()))
    X_tr_full = _encode_rasch_design(train_df, persons, items)
    y_tr_full = train_df["score_binarized"].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(seed + 10_000)
    n_tr = len(train_df)
    perm = rng.permutation(n_tr)
    n_inner = min(5, max(2, n_tr // 4))
    fold_ids = np.empty(n_tr, dtype=int)
    for k, idx_val in enumerate(perm):
        fold_ids[idx_val] = k % n_inner

    best_l2: float | None = None
    best_cv_nll = math.inf
    cv_scores: dict[float, float] = {}
    failed_l2s: list[float] = []
    for l2 in l2_grid:
        val_losses: list[np.ndarray] = []
        all_inner_ok = True
        for f in range(n_inner):
            val_m = fold_ids == f
            fit_m = ~val_m
            sub_fit = fit_l2_logistic(X_tr_full[fit_m], y_tr_full[fit_m], l2_penalty=l2, fit_intercept=True)
            sub_p, sub_ok = safe_predict_l2_logistic(sub_fit, X_tr_full[val_m])
            if not sub_ok:
                all_inner_ok = False
                break
            val_losses.append(binary_nll_per_obs(y_tr_full[val_m], sub_p))
        mean_cv = float(np.concatenate(val_losses).mean()) if (all_inner_ok and val_losses) else math.nan
        cv_scores[float(l2)] = mean_cv
        if all_inner_ok and math.isfinite(mean_cv) and mean_cv < best_cv_nll:
            best_cv_nll = mean_cv
            best_l2 = l2
        elif not all_inner_ok:
            failed_l2s.append(float(l2))

    inner_cv_all_failed = best_l2 is None
    if best_l2 is None:
        best_l2 = float(max(l2_grid))

    rasch_fit = fit_l2_logistic(X_tr_full, y_tr_full, l2_penalty=best_l2, fit_intercept=True)
    X_te = _encode_rasch_design(test_df, persons, items)
    p_domain, dom_ok = safe_predict_l2_logistic(rasch_fit, X_te)

    return {
        "p_summary": p_summary,
        "p_domain": p_domain,
        "summary_converged": True,
        "domain_converged": dom_ok,
        "rasch_converged": dom_ok,
        "selected_rasch_l2": float(best_l2),
        "inner_cv_nll_by_l2": cv_scores,
        "inner_cv_failed_l2s": failed_l2s,
        "inner_cv_all_failed": inner_cv_all_failed,
    }


def evaluate_q2_dataset(
    raw_df: pd.DataFrame,
    *,
    observed_fraction: float = 0.20,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run full Q2 VerbAgg contract pipeline on supplied DataFrame (synthetic or approved data)."""
    clean_df, clean_meta = clean_verbagg_df(raw_df)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )

    all_persons: list[str] = []
    all_summary_nll: list[np.ndarray] = []
    all_domain_nll: list[np.ndarray] = []
    all_midas_nll: list[np.ndarray] = []
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(split_seeds):
        train_mask = make_q2_cell_mask(clean_df, observed_fraction=observed_fraction, seed=seed)
        train_df = clean_df.loc[train_mask].reset_index(drop=True)
        test_df = clean_df.loc[~train_mask].reset_index(drop=True)
        y_test = test_df["score_binarized"].to_numpy(dtype=np.float64)

        base = fit_q2_baselines(train_df, test_df, seed=seed)
        summary_losses = binary_nll_per_obs(y_test, base["p_summary"])
        domain_losses = binary_nll_per_obs(y_test, base["p_domain"])

        train_design = build_agent_design(train_df, drop_fatal_errors=False)

        fit_worker = partial(sample_agent_midas_worker, train_design, cfg, s_idx)
        status, idata, retry_logs = run_with_convergence_retry(
            fit_worker,
            Q2_HEADLINE_VARS,
            attempts=attempts,
            enforce_hard_deadline=enforce_hard_deadline,
        )
        if status != "VALID_CONVERGED":
            overall_status = status

        if idata is None:
            seed_reports.append(
                {
                    "split_seed": int(seed),
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    "execution_status": status,
                    "summary_nll": float(summary_losses.mean()),
                    "domain_nll": float(domain_losses.mean()),
                    "summary_converged": bool(base.get("summary_converged", True)),
                    "domain_converged": bool(base.get("domain_converged", base.get("rasch_converged", True))),
                    "midas_nll": None,
                    "midas_brier": None,
                    "midas_ece": None,
                    "selected_rasch_l2": base["selected_rasch_l2"],
                    "inner_cv_failed_l2s": base.get("inner_cv_failed_l2s", []),
                    "inner_cv_all_failed": bool(base.get("inner_cv_all_failed", False)),
                    "retry_logs": retry_logs,
                }
            )
            continue

        p_draws = predict_agent_midas_draws(
            idata,
            train_design,
            test_df,
            include_scaffold_effects=True,
            include_suite_effects=False,
            include_task_family_effects=True,
            include_task_effects=True,
            include_horizon_term=False,
            seed=bootstrap_seed + s_idx,
        )
        midas_mean, midas_losses, p_midas_bar = marginal_binary_nll_from_draws(y_test, p_draws)

        all_persons.extend(test_df["model"].astype(str).tolist())
        all_summary_nll.append(summary_losses)
        all_domain_nll.append(domain_losses)
        all_midas_nll.append(midas_losses)

        seed_reports.append(
            {
                "split_seed": int(seed),
                "n_train": len(train_df),
                "n_test": len(test_df),
                "execution_status": status,
                "summary_nll": float(summary_losses.mean()),
                "domain_nll": float(domain_losses.mean()) if bool(base.get("domain_converged", True)) else None,
                "summary_converged": bool(base.get("summary_converged", True)),
                "domain_converged": bool(base.get("domain_converged", base.get("rasch_converged", True))),
                "midas_nll": midas_mean,
                "midas_brier": binary_brier_score(y_test, p_midas_bar),
                "midas_ece": binary_ece(y_test, p_midas_bar),
                "selected_rasch_l2": base["selected_rasch_l2"],
                "inner_cv_failed_l2s": base.get("inner_cv_failed_l2s", []),
                "inner_cv_all_failed": bool(base.get("inner_cv_all_failed", False)),
                "retry_logs": retry_logs,
            }
        )

    summary_valid = all(r["summary_converged"] for r in seed_reports)
    domain_valid = all(r["domain_converged"] for r in seed_reports)
    mean_summary: float | None = float(np.mean([r["summary_nll"] for r in seed_reports])) if summary_valid else None
    mean_domain: float | None = (
        float(np.mean([r["domain_nll"] for r in seed_reports]))
        if (domain_valid and all(r["domain_nll"] is not None for r in seed_reports))
        else None
    )

    if all_midas_nll and all(r["midas_nll"] is not None for r in seed_reports):
        cat_summary = np.concatenate(all_summary_nll)
        cat_domain = np.concatenate(all_domain_nll)
        cat_midas = np.concatenate(all_midas_nll)
        boot_vs_summary: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_persons, cat_summary, cat_midas, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if summary_valid
            else None
        )
        boot_vs_domain: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_persons, cat_domain, cat_midas, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if domain_valid
            else None
        )
        mean_midas: float | None = float(np.mean([r["midas_nll"] for r in seed_reports]))
    else:
        boot_vs_summary = None
        boot_vs_domain = None
        mean_midas = None

    scorecard = evaluate_domain_scorecard(
        domain_id="Q2",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_midas,
        summary_baseline_score=mean_summary if (summary_valid and mean_summary is not None) else math.nan,
        domain_baseline_score=mean_domain if (domain_valid and mean_domain is not None) else math.nan,
        diagnostics={
            "clean_meta": clean_meta,
            "summary_converged": summary_valid,
            "domain_converged": domain_valid,
            "seed_reports": seed_reports,
        },
        ranking_sensitivity={"note": "Person trait rank sensitivity computed separately from primary NLL."},
    )
    return {
        "domain_id": "Q2",
        "observed_fraction": observed_fraction,
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": summary_valid,
        "domain_converged": domain_valid,
        "summary_nll_mean": mean_summary,
        "domain_nll_mean": mean_domain,
        "midas_nll_mean": mean_midas,
        "bootstrap_vs_summary": boot_vs_summary,
        "bootstrap_vs_domain": boot_vs_domain,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }
