#!/usr/bin/env python3
"""DAIRA-20 U8 (NYC DOHMH Restaurant Grading `43nn-pn8j`) v0.2 runner.

Pinned Snapshot Rule:
  NYC Open Data Socrata `43nn-pn8j`, frozen 24-month historical window
  `2024-01-01` to `2025-12-31`, persisted as one immutable local snapshot with
  SHA-256 provenance receipt.

Explicit Population & Claim Boundary:
  Retrospective, active-at-snapshot, conditional A/B/C graded-inspection evaluation.
  Does NOT establish performance over historically closed establishments or
  pending/ungraded inspections (`Z`, `P`, `N`, missing).

Strict Leakage Guard:
  Excludes `score`, `violation_code`, `violation_description`, `critical_flag`,
  `action`, `grade_date`, and `record_date` from all model inputs. Allowed predictors
  ONLY: `camis` (`model`), `cuisine_description` (`task_id`), `boro x stage` (`scaffold`).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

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

U8_DATASET_ID = "43nn-pn8j"
U8_WINDOW_START = "2024-01-01"
U8_WINDOW_END = "2025-12-31"
U8_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
U8_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "sigma_theta", "beta_acc_scaffold", "sigma_task_acc")
U8_CYCLE_STAGE_MAP: dict[str, str] = {
    "cycle inspection / initial inspection": "initial",
    "cycle inspection / re-inspection": "reinspection",
}
U8_FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "score",
        "violation_code",
        "violation_description",
        "critical_flag",
        "action",
        "grade_date",
        "record_date",
    }
)


def _canonicalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Socrata snake_case or NYC CSV Title Case columns into canonical lowercase snake_case."""
    rename_map = {c: str(c).strip().lower().replace(" ", "_") for c in raw_df.columns}
    return raw_df.rename(columns=rename_map)


def clean_u8_restaurants_df(
    raw_df: pd.DataFrame,
    *,
    window_start: str = U8_WINDOW_START,
    window_end: str = U8_WINDOW_END,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deduplicate violation rows into inspections, quarantine conflicting grades, and strip leakage cols.

    Returns `(graded_df, all_dedup_cycle_df, clean_meta)` where `all_dedup_cycle_df` retains
    pending/ungraded cycle inspections solely for split-level pending-fraction logging.
    """
    df = _canonicalize_columns(raw_df)
    required = {"camis", "boro", "cuisine_description", "inspection_date", "inspection_type", "grade"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"U8 DOHMH DataFrame missing required columns: {sorted(missing)}")

    # Strictly project ONLY non-leakage columns + grade immediately
    work = df[list(required)].copy()
    n_raw_rows = len(work)

    work["camis"] = work["camis"].fillna("").astype(str).str.strip()
    work["boro"] = work["boro"].fillna("").astype(str).str.strip()
    work["cuisine_description"] = work["cuisine_description"].fillna("").astype(str).str.strip()
    work["inspection_type"] = work["inspection_type"].fillna("").astype(str).str.strip()
    work["grade_clean"] = work["grade"].fillna("").astype(str).str.strip().str.upper()

    parsed_dt = pd.to_datetime(work["inspection_date"], format="mixed", errors="coerce")
    m_placeholder = parsed_dt.dt.strftime("%Y-%m-%d").eq("1900-01-01")
    m_invalid_dt = parsed_dt.isna()
    w_start = pd.Timestamp(window_start)
    w_end_excl = pd.Timestamp(window_end) + pd.Timedelta(days=1)
    m_in_window = (~m_invalid_dt) & (~m_placeholder) & (parsed_dt >= w_start) & (parsed_dt < w_end_excl)

    in_win = work.loc[m_in_window].copy()
    in_win["inspection_dt"] = parsed_dt.loc[m_in_window].dt.normalize()
    in_win["inspection_date_str"] = in_win["inspection_dt"].dt.strftime("%Y-%m-%d")

    # Log exact counts of every inspection_type in the 24-month window
    insp_type_counts = {str(k): int(v) for k, v in in_win["inspection_type"].value_counts().items()}

    in_win["stage"] = in_win["inspection_type"].str.lower().map(U8_CYCLE_STAGE_MAP)
    m_cycle = in_win["stage"].notna()
    cycle_rows = in_win.loc[m_cycle].copy()
    n_non_cycle_rows = int((~m_cycle).sum())

    # Deduplicate violation rows -> 1 record per (camis, inspection_date_str, inspection_type)
    # Quarantine ANY inspection with conflicting non-missing grade, boro, or cuisine_description.
    dedup_records: list[dict[str, Any]] = []
    n_quarantined_grade_conflict = 0
    n_quarantined_meta_conflict = 0
    n_missing_entity_fields = 0

    for (camis, dt_str, itype), grp in cycle_rows.groupby(
        ["camis", "inspection_date_str", "inspection_type"], sort=True
    ):
        non_empty_grades = sorted({g for g in grp["grade_clean"].tolist() if g != ""})
        if len(non_empty_grades) > 1:
            n_quarantined_grade_conflict += 1
            continue
        boros = sorted({b for b in grp["boro"].tolist() if b not in {"", "0", "Missing", "MISSING"}})
        cuisines = sorted({c for c in grp["cuisine_description"].tolist() if c != ""})
        if len(boros) > 1 or len(cuisines) > 1:
            n_quarantined_meta_conflict += 1
            continue
        if not str(camis) or len(boros) != 1 or len(cuisines) != 1:
            n_missing_entity_fields += 1
            continue

        grade_val = non_empty_grades[0] if non_empty_grades else ""
        stage_val = U8_CYCLE_STAGE_MAP[str(itype).lower()]
        dedup_records.append(
            {
                "camis": str(camis),
                "inspection_date": pd.Timestamp(dt_str),
                "inspection_date_str": str(dt_str),
                "stage": stage_val,
                "boro": boros[0],
                "cuisine_description": cuisines[0],
                "boro_stage": f"{boros[0]}::{stage_val}",
                "grade": grade_val,
            }
        )

    all_dedup = pd.DataFrame(dedup_records)
    if len(all_dedup) == 0:
        raise ValueError("No valid deduplicated Cycle Inspection records remain in U8 window.")

    all_dedup = all_dedup.sort_values(
        ["inspection_date", "camis", "stage"], kind="mergesort"
    ).reset_index(drop=True)

    grade_counts_all = {
        (k if k != "" else "<MISSING>"): int(v)
        for k, v in all_dedup["grade"].value_counts().items()
    }
    m_abc = all_dedup["grade"].isin(["A", "B", "C"])
    pending_by_stage: dict[str, dict[str, Any]] = {}
    for st, sgrp in all_dedup.groupby("stage", sort=True):
        n_tot = len(sgrp)
        n_pend = int((~sgrp["grade"].isin(["A", "B", "C"])).sum())
        pending_by_stage[str(st)] = {
            "total_inspections": n_tot,
            "pending_or_ungraded": n_pend,
            "pending_fraction": float(n_pend / max(n_tot, 1)),
        }

    graded = all_dedup.loc[m_abc].copy().reset_index(drop=True)
    graded["score_binarized"] = (graded["grade"] == "A").astype(int)

    # Assert strict leakage boundary
    leaked = U8_FORBIDDEN_FEATURE_COLS & set(graded.columns)
    if leaked:
        raise RuntimeError(f"Leakage columns present in cleaned U8 table: {sorted(leaked)}")

    meta: dict[str, Any] = {
        "n_raw_violation_rows": n_raw_rows,
        "n_placeholder_1900_rows": int(m_placeholder.sum()),
        "n_invalid_date_rows": int(m_invalid_dt.sum()),
        "n_in_window_violation_rows": int(m_in_window.sum()),
        "n_non_cycle_rows_excluded": n_non_cycle_rows,
        "inspection_type_counts_in_window": insp_type_counts,
        "n_quarantined_grade_conflicts": n_quarantined_grade_conflict,
        "n_quarantined_boro_cuisine_conflicts": n_quarantined_meta_conflict,
        "n_excluded_missing_entity_fields": n_missing_entity_fields,
        "n_dedup_cycle_inspections": len(all_dedup),
        "grade_counts_dedup_cycle": grade_counts_all,
        "pending_or_ungraded_by_stage": pending_by_stage,
        "n_graded_abc_inspections": len(graded),
        "n_unique_camis_graded": int(graded["camis"].nunique()),
        "n_unique_cuisines_graded": int(graded["cuisine_description"].nunique()),
        "n_unique_boro_stages_graded": int(graded["boro_stage"].nunique()),
        "grade_a_rate": float(graded["score_binarized"].mean()),
    }
    return graded, all_dedup, meta


def make_u8_chronological_split(
    graded_df: pd.DataFrame,
    all_dedup_df: pd.DataFrame | None = None,
    *,
    train_date_quantile: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Global chronological cutoff `t*` = 80th pct of sorted unique inspection_dates (`train <= t*`, `test > t*`)."""
    unique_dates = np.sort(graded_df["inspection_date"].unique())
    if len(unique_dates) < 5:
        raise ValueError(f"Need >= 5 unique inspection dates for U8 split; got {len(unique_dates)}.")
    cut_idx = max(0, min(len(unique_dates) - 2, math.floor(train_date_quantile * len(unique_dates)) - 1))
    t_star = pd.Timestamp(unique_dates[cut_idx])

    tr_df = graded_df.loc[graded_df["inspection_date"] <= t_star].copy().reset_index(drop=True)
    te_df = graded_df.loc[graded_df["inspection_date"] > t_star].copy().reset_index(drop=True)
    if len(tr_df) == 0 or len(te_df) == 0:
        raise ValueError("Empty train or test split in U8.")

    tr_camis = set(tr_df["camis"].unique())
    seen_camis_frac = float(te_df["camis"].isin(tr_camis).mean())
    split_meta: dict[str, Any] = {
        "t_star": t_star.strftime("%Y-%m-%d"),
        "n_unique_dates": len(unique_dates),
        "train_date_min": tr_df["inspection_date"].min().strftime("%Y-%m-%d"),
        "train_date_max": tr_df["inspection_date"].max().strftime("%Y-%m-%d"),
        "test_date_min": te_df["inspection_date"].min().strftime("%Y-%m-%d"),
        "test_date_max": te_df["inspection_date"].max().strftime("%Y-%m-%d"),
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "test_seen_camis_fraction": seen_camis_frac,
    }
    if all_dedup_df is not None and len(all_dedup_df) > 0:
        tr_all = all_dedup_df.loc[all_dedup_df["inspection_date"] <= t_star]
        te_all = all_dedup_df.loc[all_dedup_df["inspection_date"] > t_star]
        split_meta["pending_fraction_train_window"] = float(
            (~tr_all["grade"].isin(["A", "B", "C"])).mean()
        ) if len(tr_all) else math.nan
        split_meta["pending_fraction_test_window"] = float(
            (~te_all["grade"].isin(["A", "B", "C"])).mean()
        ) if len(te_all) else math.nan
    return tr_df, te_df, split_meta


def fit_u8_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    l2_grid: tuple[float, ...] = U8_L2_GRID,
) -> dict[str, Any]:
    """Summary Laplace (+1,+2) `(boro, stage)` baseline + sparse L2 logistic domain comparator."""
    y_tr = train_df["score_binarized"].to_numpy(dtype=np.float64)

    # 1. Summary: Laplace (+1, +2) training-window (boro, stage) Grade-A rate
    g_p = (float(y_tr.sum()) + 1.0) / (float(len(y_tr)) + 2.0)
    bs_stats = train_df.groupby("boro_stage")["score_binarized"].agg(["sum", "count"])
    bs_rate = {
        str(k): (float(r["sum"]) + 1.0) / (float(r["count"]) + 2.0)
        for k, r in bs_stats.iterrows()
    }
    p_summary = clip_probs(np.array([bs_rate.get(str(k), g_p) for k in test_df["boro_stage"]], dtype=np.float64))

    # 2. Primary domain comparator: Sparse L2 logistic on camis + cuisine_description + boro_stage
    camis_vocab = {str(k): i for i, k in enumerate(sorted(train_df["camis"].unique().tolist()))}
    cuis_vocab = {str(k): i for i, k in enumerate(sorted(train_df["cuisine_description"].unique().tolist()))}
    bs_vocab = {str(k): i for i, k in enumerate(sorted(train_df["boro_stage"].unique().tolist()))}
    n_c = len(camis_vocab)
    n_u = len(cuis_vocab)
    n_b = len(bs_vocab)
    total_cols = n_c + n_u + n_b

    def _build_sparse(df: pd.DataFrame) -> sparse.csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        for idx, (cm, cu, bs) in enumerate(
            zip(df["camis"].tolist(), df["cuisine_description"].tolist(), df["boro_stage"].tolist(), strict=True)
        ):
            if cm in camis_vocab:
                rows.append(idx)
                cols.append(camis_vocab[cm])
            if cu in cuis_vocab:
                rows.append(idx)
                cols.append(n_c + cuis_vocab[cu])
            if bs in bs_vocab:
                rows.append(idx)
                cols.append(n_c + n_u + bs_vocab[bs])
        data = np.ones(len(rows), dtype=np.float64)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(df), total_cols))

    X_tr = _build_sparse(train_df)
    X_te = _build_sparse(test_df)

    # Chronological inner 80/20 split by sorted unique training inspection_date
    u_dates = np.sort(train_df["inspection_date"].unique())
    inner_cut = u_dates[max(0, min(len(u_dates) - 2, math.floor(0.80 * len(u_dates)) - 1))]
    in_tr_mask = (train_df["inspection_date"] <= inner_cut).to_numpy()
    in_va_mask = ~in_tr_mask

    best_l2: float | None = None
    best_val = math.inf
    if np.any(in_tr_mask) and np.any(in_va_mask) and len(np.unique(y_tr[in_tr_mask])) >= 2:
        for l2 in l2_grid:
            fit_in = fit_l2_logistic(X_tr[in_tr_mask], y_tr[in_tr_mask], l2_penalty=l2, fit_intercept=True)
            p_v, ok_v = safe_predict_l2_logistic(fit_in, X_tr[in_va_mask])
            if not ok_v:
                continue
            v_nll = float(binary_nll_per_obs(y_tr[in_va_mask], p_v).mean())
            if math.isfinite(v_nll) and v_nll < best_val:
                best_val = v_nll
                best_l2 = l2
    if best_l2 is None:
        best_l2 = float(max(l2_grid))

    fit_full = fit_l2_logistic(X_tr, y_tr, l2_penalty=best_l2, fit_intercept=True)
    p_dom, dom_ok = safe_predict_l2_logistic(fit_full, X_te)

    return {
        "p_summary": p_summary,
        "p_domain": p_dom,
        "summary_converged": True,
        "domain_converged": dom_ok,
        "selected_l2": float(best_l2),
        "n_sparse_features": int(total_cols),
    }


def _to_agent_df(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": df["camis"].astype(str),
            "scaffold": df["boro_stage"].astype(str),
            "suite": "nyc_dohmh",
            "task_family": "restaurant_grading",
            "task_id": df["cuisine_description"].astype(str),
            "human_minutes": 1.0,
            "score_binarized": df["score_binarized"].astype(int),
        }
    )


def evaluate_u8_dataset(
    raw_df: pd.DataFrame,
    *,
    window_start: str = U8_WINDOW_START,
    window_end: str = U8_WINDOW_END,
    train_date_quantile: float = 0.80,
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run U8 NYC DOHMH restaurant grading v0.2 contract pipeline."""
    graded_df, all_dedup_df, clean_meta = clean_u8_restaurants_df(
        raw_df, window_start=window_start, window_end=window_end
    )
    tr_df, te_df, split_meta = make_u8_chronological_split(
        graded_df, all_dedup_df, train_date_quantile=train_date_quantile
    )
    y_te = te_df["score_binarized"].to_numpy(dtype=np.float64)

    base = fit_u8_baselines(tr_df, te_df)
    dom_ok = bool(base["domain_converged"])
    sum_l = binary_nll_per_obs(y_te, base["p_summary"])
    dom_l = binary_nll_per_obs(y_te, base["p_domain"])
    mean_sum = float(sum_l.mean())
    mean_dom: float | None = float(dom_l.mean()) if dom_ok else None

    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
        use_binomial_aggregation=True,
        include_covariates=False,
    )
    tr_design = build_agent_design(_to_agent_df(tr_df), drop_fatal_errors=False)
    fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, 0)
    status, idata, retry_logs = run_with_convergence_retry(
        fit_worker, U8_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
    )

    if idata is not None:
        p_draws = predict_agent_midas_draws(
            idata,
            tr_design,
            _to_agent_df(te_df),
            include_scaffold_effects=True,
            include_suite_effects=False,
            include_task_family_effects=False,
            include_task_effects=True,
            include_horizon_term=False,
            seed=bootstrap_seed,
        )
        mean_mid_v, mid_l, p_bar = marginal_binary_nll_from_draws(y_te, p_draws)
        mean_mid: float | None = float(mean_mid_v)
        brier: float | None = binary_brier_score(y_te, p_bar)
        ece: float | None = binary_ece(y_te, p_bar)
        camis_clusters = te_df["camis"].astype(str).tolist()
        boot_sum: dict[str, Any] | None = paired_cluster_bootstrap_diff(
            camis_clusters, sum_l, mid_l, seed=bootstrap_seed, n_boot=bootstrap_reps
        )
        boot_dom: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                camis_clusters, dom_l, mid_l, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if dom_ok
            else None
        )
    else:
        mean_mid = brier = ece = None
        boot_sum = boot_dom = None

    scorecard = evaluate_domain_scorecard(
        domain_id="U8",
        execution_status=status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum,
        domain_baseline_score=mean_dom if (dom_ok and mean_dom is not None) else math.nan,
        diagnostics={
            "clean_meta": clean_meta,
            "split_meta": split_meta,
            "domain_converged": dom_ok,
            "selected_l2": base["selected_l2"],
        },
        ranking_sensitivity={
            "note": (
                "Retrospective, active-at-snapshot, conditional A/B/C graded-inspection evaluation; "
                "does NOT establish performance over historically closed establishments or pending/ungraded inspections."
            )
        },
    )
    return {
        "domain_id": "U8",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": True,
        "domain_converged": dom_ok,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": brier,
        "midas_ece_mean": ece,
        "selected_l2": base["selected_l2"],
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "retry_logs": retry_logs,
        "clean_meta": clean_meta,
        "split_meta": split_meta,
        "population_boundary": (
            "retrospective, active-at-snapshot, conditional A/B/C graded-inspection evaluation"
        ),
    }
