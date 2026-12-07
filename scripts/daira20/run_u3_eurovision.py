#!/usr/bin/env python3
"""DAIRA-20 U3 (Eurovision Jury vs Televote) executable contract runner (D05).

Source pin:
  rfordatascience/tidytuesday@da166df8840a64349af9ddec717bdc0214a502bc:
    data/2022/2022-05-17/{eurovision.csv, eurovision-votes.csv}

Contract rules (narrowed primary per author decision, v1.1.1):
- Join Grand Final entrants (`eurovision.csv`: `section=='grand-final'`, `artist_country`)
  with split-voting Grand Final ballots (`eurovision-votes.csv`: `semi_final=='f'`,
  `jury_or_televoting in {'J', 'T'}`, `from_country`, `to_country`, `points`, `duplicate`)
  across the verified shared split-voting era (default 2016-2019 per data.world 1975-2019 metadata).
- Drop & log rows marked duplicate (`duplicate` non-null/non-empty or repeated ballot-entry keys).
- Exclude self-votes (`from_country == to_country`).
- Fill structural 0 points ONLY for eligible competing finalists on observed ballots (never
  fabricate unobserved ballots).
- Assign whole ballots `(year, from_country, jury_or_televoting)` to 5 folds BEFORE pairwise
  expansion, guarded by `assert_pairs_respect_source_split()`.
- Narrowed orientation-invariant primary model: `judge_bt_midas` with `judge_col="jury_or_televoting"`,
  `require_style_cols=False`, `kappa_identifiability="zero_sum"`, `include_position_bias=False`,
  `include_style_covariates=False`, `include_self_preference=False` (strictly invariant to
  swapping `(model_a, model_b)` and flipping `y_a_wins -> 1 - y_a_wins`; omits non-identified
  running-order/geography regressors).
- Report BOTH pair-weighted composite NLL (primary) and ballot-equal-weighted NLL (preregistered
  sensitivity), with frozen whole-ballot paired cluster bootstrap across all 3 split seeds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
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
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_judge_bt_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_judge_bt_worker,
    )
    from scripts.daira20.validate_registry import (
        assert_pairs_respect_source_split,
        evaluate_domain_scorecard,
    )
except ImportError:
    from common import (  # type: ignore[no-redef]
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        binary_brier_score,
        binary_ece,
        binary_nll_per_obs,
        fit_l2_logistic,
        marginal_binary_nll_from_draws,
        paired_cluster_bootstrap_diff,
        predict_judge_bt_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_judge_bt_worker,
    )
    from validate_registry import (  # type: ignore[no-redef]
        assert_pairs_respect_source_split,
        evaluate_domain_scorecard,
    )

from midas_eval.models.judge_bt_midas import build_pairwise_design

U3_PINNED_ENTRIES_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "da166df8840a64349af9ddec717bdc0214a502bc/data/2022/2022-05-17/eurovision.csv"
)
U3_PINNED_VOTES_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "da166df8840a64349af9ddec717bdc0214a502bc/data/2022/2022-05-17/eurovision-votes.csv"
)
U3_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
U3_HEADLINE_VARS: tuple[str, ...] = ("sigma_theta", "kappa_judge")


def _norm_country(val: Any) -> str:
    s = str(val).strip()
    if s.lower() == "the netherlands":
        return "Netherlands"
    return s


U3_VALID_EUROVISION_POINTS: frozenset[float] = frozenset({0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0})
U3_CANONICAL_POSITIVE_POINTS: frozenset[float] = frozenset({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0})
U3_DUPLICATE_TRUE_TOKENS: frozenset[str] = frozenset({"x", "true", "t", "1", "yes", "y", "dup", "duplicate"})
U3_DUPLICATE_FALSE_TOKENS: frozenset[str] = frozenset({"", "0", "false", "f", "no", "n", "nan", "none"})


def _is_duplicate_flag(val: Any) -> bool:
    """Explicit documented encoding rule for `duplicate` column (R02-F04).

    Accepts documented true/false tokens plus integer-valued numeric 1/0 (including float 1.0/0.0
    produced by pandas when reading sparse numeric columns). Fails loudly on unknown non-empty tokens.
    """
    if val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if fval == 1.0:
            return True
        if fval == 0.0:
            return False
        raise ValueError(f"Unrecognized numeric duplicate flag value: {val!r}")
    s = str(val).strip().lower()
    if s in U3_DUPLICATE_FALSE_TOKENS:
        return False
    if s in U3_DUPLICATE_TRUE_TOKENS:
        return True
    raise ValueError(f"Unrecognized duplicate flag token: {val!r}")


def prepare_eurovision_ballots(
    entries_df: pd.DataFrame,
    votes_df: pd.DataFrame,
    *,
    min_year: int = 2016,
    max_year: int = 2019,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize and join Grand Final entries & split-voting ballots into complete eligible ballots.

    Enforces R02-F04 ballot-integrity rules BEFORE zero completion:
    - Any ballot containing a present row with missing, non-numeric, negative, fractional,
      or out-of-set Eurovision points (not in {0, 1..8, 10, 12}) is quarantined in full
      (never turned into a synthetic 0 loss!).
    - Repeated `(year, channel, from_country, to_country)` rows with identical points are
      deduplicated; rows with CONFLICTING points quarantine the entire ballot so input row
      order cannot alter outcomes.
    - Explicit `duplicate` column uses `U3_DUPLICATE_TRUE_TOKENS` (ignoring '0'/'false').
    - Structural 0 is filled ONLY for absent eligible competing finalists on verified intact
      ballots that award at least one positive point.
    """
    req_e = {"year", "section", "artist_country"}
    req_v = {"year", "semi_final", "jury_or_televoting", "from_country", "to_country", "points"}
    if req_e - set(entries_df.columns):
        raise ValueError(f"eurovision.csv missing columns: {sorted(req_e - set(entries_df.columns))}")
    if req_v - set(votes_df.columns):
        raise ValueError(f"eurovision-votes.csv missing columns: {sorted(req_v - set(votes_df.columns))}")

    ent = entries_df.copy()
    ent["year"] = pd.to_numeric(ent["year"], errors="coerce")
    ent = ent.dropna(subset=["year", "section", "artist_country"]).copy()
    ent["year"] = ent["year"].astype(int)
    ent["section_norm"] = ent["section"].astype(str).str.strip().str.lower()
    ent["artist_country"] = ent["artist_country"].map(_norm_country)
    ent_gf = ent.loc[
        (ent["year"] >= min_year)
        & (ent["year"] <= max_year)
        & (ent["section_norm"].isin({"grand-final", "final"}))
    ].copy()
    ent_gf = ent_gf.drop_duplicates(subset=["year", "artist_country"]).reset_index(drop=True)
    finalists_by_year: dict[int, tuple[str, ...]] = {
        int(y): tuple(sorted(g["artist_country"].unique().tolist()))
        for y, g in ent_gf.groupby("year")
    }

    vot = votes_df.copy()
    n_votes_raw = len(vot)
    vot["year"] = pd.to_numeric(vot["year"], errors="coerce")
    # Drop only rows missing key identity fields; KEEP rows with missing/malformed `points` for ballot quarantine!
    vot = vot.dropna(subset=["year", "semi_final", "jury_or_televoting", "from_country", "to_country"]).copy()
    vot["year"] = vot["year"].astype(int)
    vot["semi_norm"] = vot["semi_final"].astype(str).str.strip().str.lower()
    vot["channel"] = vot["jury_or_televoting"].astype(str).str.strip().str.upper()
    vot["from_country"] = vot["from_country"].map(_norm_country)
    vot["to_country"] = vot["to_country"].map(_norm_country)

    # Filter to Grand Final & split-voting channels J/T within shared era
    vot = vot.loc[
        (vot["year"] >= min_year)
        & (vot["year"] <= max_year)
        & (vot["semi_norm"].isin({"f", "final", "grand-final"}))
        & (vot["channel"].isin({"J", "T"}))
    ].copy()

    # Drop explicit `duplicate` flags using documented token set
    n_dup_flagged = 0
    if "duplicate" in vot.columns:
        dup_flag = vot["duplicate"].map(_is_duplicate_flag)
        n_dup_flagged = int(dup_flag.sum())
        vot = vot.loc[~dup_flag].copy()

    # Exclude self-votes
    self_mask = vot["from_country"] == vot["to_country"]
    n_self_votes = int(self_mask.sum())
    vot = vot.loc[~self_mask].copy()

    # Validate points BEFORE dropping/zero-filling: quarantine any ballot with missing/malformed points
    pts_num = pd.to_numeric(vot["points"], errors="coerce")
    bad_pts_mask = pts_num.isna() | (~np.isfinite(pts_num.to_numpy(dtype=np.float64))) | (~pts_num.isin(U3_VALID_EUROVISION_POINTS))
    damaged_ballots = {
        (int(y), str(fc), str(ch))
        for y, fc, ch in zip(
            vot.loc[bad_pts_mask, "year"],
            vot.loc[bad_pts_mask, "from_country"],
            vot.loc[bad_pts_mask, "channel"],
            strict=True,
        )
    }
    vot["points_num"] = pts_num
    if damaged_ballots:
        keep_intact = [
            (int(y), str(fc), str(ch)) not in damaged_ballots
            for y, fc, ch in zip(vot["year"], vot["from_country"], vot["channel"], strict=True)
        ]
        vot = vot.loc[keep_intact].copy()

    # Check repeated (year, channel, from_country, to_country) keys: exact dup -> dedup; conflicting -> quarantine ballot!
    conflicting_ballots: set[tuple[int, str, str]] = set()
    for (yr, ch, fc, _tc), grp in vot.groupby(["year", "channel", "from_country", "to_country"], sort=False):
        if len(grp) > 1 and grp["points_num"].nunique() > 1:
            conflicting_ballots.add((int(yr), str(fc), str(ch)))
    if conflicting_ballots:
        keep_nonconf = [
            (int(y), str(fc), str(ch)) not in conflicting_ballots
            for y, fc, ch in zip(vot["year"], vot["from_country"], vot["channel"], strict=True)
        ]
        vot = vot.loc[keep_nonconf].copy()

    dup_key_mask = vot.duplicated(subset=["year", "channel", "from_country", "to_country"], keep="first")
    n_dup_keys = int(dup_key_mask.sum())
    vot = vot.loc[~dup_key_mask].copy()

    # Keep only votes targeting competing finalists in that year
    eligible_target_mask = [
        to_c in finalists_by_year.get(int(yr), ())
        for yr, to_c in zip(vot["year"], vot["to_country"], strict=True)
    ]
    n_non_finalist_targets = int(sum(not m for m in eligible_target_mask))
    vot = vot.loc[eligible_target_mask].copy()

    # Complete verified intact observed ballots only (validate ballot completeness BEFORE zero-fill!)
    rows: list[dict[str, Any]] = []
    n_structural_zeros_added = 0
    n_empty_zero_ballots_dropped = 0
    n_incomplete_or_dup_award_ballots = 0
    ballot_keys = sorted(
        {(int(y), str(fc), str(ch)) for y, fc, ch in zip(vot["year"], vot["from_country"], vot["channel"], strict=True)}
    )
    pts_lookup = {
        (int(y), str(fc), str(ch), str(tc)): float(pt)
        for y, fc, ch, tc, pt in zip(
            vot["year"], vot["from_country"], vot["channel"], vot["to_country"], vot["points_num"], strict=True
        )
    }

    for yr, voter, ch in ballot_keys:
        finalists = finalists_by_year.get(yr, ())
        eligible = [c for c in finalists if c != voter]
        if len(eligible) < 2:
            continue
        obs_pts = [pts_lookup[(yr, voter, ch, t)] for t in eligible if (yr, voter, ch, t) in pts_lookup]
        pos_pts = [p for p in obs_pts if p > 0.0]
        if not pos_pts:
            n_empty_zero_ballots_dropped += 1
            continue
        # R02-F04 completeness check: forbid duplicate positive point awards (e.g. two 12s),
        # and for full Eurovision finals (>= 10 eligible finalists) require the exact canonical
        # 10-award multiset {1, 2, 3, 4, 5, 6, 7, 8, 10, 12} before zero-completing omitted finalists.
        if len(pos_pts) != len(set(pos_pts)):
            n_incomplete_or_dup_award_ballots += 1
            continue
        if len(eligible) >= 10 and set(pos_pts) != U3_CANONICAL_POSITIVE_POINTS:
            n_incomplete_or_dup_award_ballots += 1
            continue
        ballot_id = f"{yr}::{voter}::{ch}"
        for target in eligible:
            key = (yr, voter, ch, target)
            if key in pts_lookup:
                pts = pts_lookup[key]
            else:
                pts = 0.0
                n_structural_zeros_added += 1
            rows.append(
                {
                    "ballot_id": ballot_id,
                    "year": yr,
                    "from_country": voter,
                    "jury_or_televoting": ch,
                    "entry_id": f"{yr}::{target}",
                    "to_country": target,
                    "points": pts,
                }
            )

    ballots_df = pd.DataFrame(rows)
    if len(ballots_df) == 0:
        raise ValueError("No eligible Eurovision ballots remaining after normalization.")

    meta = {
        "min_year": min_year,
        "max_year": max_year,
        "observed_years": sorted(ballots_df["year"].unique().tolist()),
        "n_votes_raw": n_votes_raw,
        "n_duplicate_flagged_dropped": n_dup_flagged,
        "n_self_votes_excluded": n_self_votes,
        "n_damaged_ballots_quarantined": len(damaged_ballots),
        "n_conflicting_duplicate_ballots_quarantined": len(conflicting_ballots),
        "n_incomplete_or_dup_award_ballots_quarantined": n_incomplete_or_dup_award_ballots,
        "n_duplicate_keys_dropped": n_dup_keys,
        "n_non_finalist_targets_dropped": n_non_finalist_targets,
        "n_empty_zero_ballots_dropped": n_empty_zero_ballots_dropped,
        "n_structural_zeros_added": n_structural_zeros_added,
        "n_ballots": int(ballots_df["ballot_id"].nunique()),
        "n_entries": int(ballots_df["entry_id"].nunique()),
    }
    return ballots_df, meta


def assign_whole_ballot_folds(
    ballots_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    seed: int = 101,
) -> dict[str, int]:
    """Assign complete ballots `(year, from_country, channel)` to 5 folds BEFORE pair expansion."""
    unique_ballots = (
        ballots_df[["ballot_id", "year", "jury_or_televoting"]]
        .drop_duplicates()
        .sort_values(["year", "jury_or_televoting", "ballot_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(seed)
    ballot_fold: dict[str, int] = {}
    for (_, _), grp in unique_ballots.groupby(["year", "jury_or_televoting"], sort=True):
        bids = grp["ballot_id"].tolist()
        perm = rng.permutation(len(bids))
        for k, pos in enumerate(perm):
            ballot_fold[bids[int(pos)]] = k % n_folds
    return ballot_fold


def expand_ballots_to_pairs(
    ballots_df: pd.DataFrame,
    ballot_split_map: Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Expand complete ballots into canonical non-tied pairwise comparisons with split-leakage guard."""
    pair_rows: list[dict[str, Any]] = []
    n_ties_excluded = 0

    for ballot_id, grp in ballots_df.groupby("ballot_id", sort=True):
        split_lbl = ballot_split_map[str(ballot_id)]
        channel = str(grp["jury_or_televoting"].iloc[0])
        year = int(grp["year"].iloc[0])
        ordered = grp.sort_values("entry_id", kind="mergesort")
        entries = ordered["entry_id"].tolist()
        pts = ordered["points"].to_numpy(dtype=np.float64)
        m = len(entries)
        for i in range(m):
            for j in range(i + 1, m):
                if abs(pts[i] - pts[j]) < 1e-12:
                    n_ties_excluded += 1
                    continue
                pair_rows.append(
                    {
                        "source_id_a": str(ballot_id),
                        "source_id_b": str(ballot_id),
                        "ballot_id": str(ballot_id),
                        "year": year,
                        "split": split_lbl,
                        "jury_or_televoting": channel,
                        "model_a": entries[i],
                        "model_b": entries[j],
                        "y_a_wins": 1 if pts[i] > pts[j] else 0,
                    }
                )

    assert_pairs_respect_source_split(
        ballot_split_map,
        pair_rows,
        left_source_key="source_id_a",
        right_source_key="source_id_b",
        pair_split_key="split",
    )
    pairs_df = pd.DataFrame(pair_rows)
    info = {
        "n_pairs": len(pairs_df),
        "n_ties_excluded": n_ties_excluded,
    }
    return pairs_df, info


def _encode_entry_diff(pairs_df: pd.DataFrame, entries: tuple[str, ...]) -> np.ndarray:
    e_map = {k: i for i, k in enumerate(entries)}
    X = np.zeros((len(pairs_df), len(entries)), dtype=np.float64)
    for idx, (ea, eb) in enumerate(zip(pairs_df["model_a"].astype(str), pairs_df["model_b"].astype(str), strict=True)):
        if ea in e_map:
            X[idx, e_map[ea]] += 1.0
        if eb in e_map:
            X[idx, e_map[eb]] -= 1.0
    return X


def fit_u3_baselines(
    train_ballots: pd.DataFrame,
    train_pairs: pd.DataFrame,
    test_pairs: pd.DataFrame,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = U3_L2_GRID,
) -> dict[str, Any]:
    """Fit orientation-invariant summary (training raw points diff) and unadjusted L2 BT baselines."""
    y_tr = train_pairs["y_a_wins"].to_numpy(dtype=np.float64)

    # 1. Summary baseline: zero-intercept training raw total points difference logistic
    pts_map = train_ballots.groupby("entry_id")["points"].sum().to_dict()
    x_sum_tr = np.array(
        [
            float(pts_map.get(str(ea), 0.0)) - float(pts_map.get(str(eb), 0.0))
            for ea, eb in zip(train_pairs["model_a"], train_pairs["model_b"], strict=True)
        ],
        dtype=np.float64,
    )[:, None]
    x_sum_te = np.array(
        [
            float(pts_map.get(str(ea), 0.0)) - float(pts_map.get(str(eb), 0.0))
            for ea, eb in zip(test_pairs["model_a"], test_pairs["model_b"], strict=True)
        ],
        dtype=np.float64,
    )[:, None]
    scale = max(float(np.std(x_sum_tr)), 1.0)
    sum_fit = fit_l2_logistic(x_sum_tr / scale, y_tr, l2_penalty=1e-4, fit_intercept=False)
    p_summary, sum_ok = safe_predict_l2_logistic(sum_fit, x_sum_te / scale)

    # 2. Domain baseline: unadjusted orientation-invariant L2 Bradley-Terry (zero intercept, no channel kappa)
    entries = tuple(sorted(set(train_pairs["model_a"].astype(str)) | set(train_pairs["model_b"].astype(str))))
    X_bt_tr = _encode_entry_diff(train_pairs, entries)
    X_bt_te = _encode_entry_diff(test_pairs, entries)

    # Whole-ballot inner 3-fold CV on training ballots
    inner_ballot_folds = assign_whole_ballot_folds(train_ballots, n_folds=3, seed=seed + 30_000)
    pair_inner_f = np.array([inner_ballot_folds[str(b)] for b in train_pairs["ballot_id"]], dtype=int)

    best_l2: float | None = None
    best_cv = math.inf
    cv_scores: dict[float, float] = {}
    failed_l2s: list[float] = []
    for l2 in l2_grid:
        losses: list[np.ndarray] = []
        all_inner_ok = True
        for f in range(3):
            val_m = pair_inner_f == f
            fit_m = ~val_m
            if not np.any(val_m) or not np.any(fit_m):
                continue
            sub_fit = fit_l2_logistic(X_bt_tr[fit_m], y_tr[fit_m], l2_penalty=l2, fit_intercept=False)
            sub_p, sub_ok = safe_predict_l2_logistic(sub_fit, X_bt_tr[val_m])
            if not sub_ok:
                all_inner_ok = False
                break
            losses.append(binary_nll_per_obs(y_tr[val_m], sub_p))
        val_nll = float(np.concatenate(losses).mean()) if (all_inner_ok and losses) else math.nan
        cv_scores[float(l2)] = val_nll
        if all_inner_ok and math.isfinite(val_nll) and val_nll < best_cv:
            best_cv = val_nll
            best_l2 = l2
        elif not all_inner_ok:
            failed_l2s.append(float(l2))

    inner_cv_all_failed = best_l2 is None
    if best_l2 is None:
        best_l2 = float(max(l2_grid))

    dom_fit = fit_l2_logistic(X_bt_tr, y_tr, l2_penalty=best_l2, fit_intercept=False)
    p_domain, dom_ok = safe_predict_l2_logistic(dom_fit, X_bt_te)

    return {
        "p_summary": p_summary,
        "p_domain": p_domain,
        "summary_converged": sum_ok,
        "domain_converged": dom_ok,
        "selected_bt_l2": float(best_l2),
        "inner_cv_nll_by_l2": cv_scores,
        "inner_cv_failed_l2s": failed_l2s,
        "inner_cv_all_failed": inner_cv_all_failed,
    }


def ballot_equal_weighted_nll(ballot_ids: list[str], losses: np.ndarray) -> float:
    """Preregistered composite-likelihood sensitivity: mean of per-ballot average NLLs."""
    df_b = pd.DataFrame({"ballot_id": ballot_ids, "loss": np.asarray(losses, dtype=np.float64)})
    return float(df_b.groupby("ballot_id")["loss"].mean().mean())


def evaluate_u3_dataset(
    entries_df: pd.DataFrame,
    votes_df: pd.DataFrame,
    *,
    min_year: int = 2016,
    max_year: int = 2019,
    n_folds: int = 5,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run narrowed orientation-invariant U3 Eurovision contract pipeline."""
    ballots_df, clean_meta = prepare_eurovision_ballots(
        entries_df, votes_df, min_year=min_year, max_year=max_year
    )

    all_ballots: list[str] = []
    all_summary_nll: list[np.ndarray] = []
    all_domain_nll: list[np.ndarray] = []
    all_midas_nll: list[np.ndarray] = []
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(split_seeds):
        b_folds = assign_whole_ballot_folds(ballots_df, n_folds=n_folds, seed=seed)
        seed_sum_l: list[np.ndarray] = []
        seed_dom_l: list[np.ndarray] = []
        seed_mid_l: list[np.ndarray] = []
        seed_sum_conv: list[bool] = []
        seed_dom_conv: list[bool] = []
        seed_b_ids: list[str] = []
        seed_y_all: list[np.ndarray] = []
        seed_p_mid_all: list[np.ndarray] = []
        fold_retries: list[dict[str, Any]] = []

        for f in range(n_folds):
            split_map = {bid: ("test" if fold == f else "train") for bid, fold in b_folds.items()}
            pairs_all, pair_info = expand_ballots_to_pairs(ballots_df, split_map)
            train_pairs = pairs_all.loc[pairs_all["split"] == "train"].reset_index(drop=True)
            test_pairs = pairs_all.loc[pairs_all["split"] == "test"].reset_index(drop=True)
            if len(test_pairs) == 0 or len(train_pairs) == 0:
                continue

            train_b_set = {bid for bid, lbl in split_map.items() if lbl == "train"}
            train_ballots = ballots_df.loc[ballots_df["ballot_id"].isin(train_b_set)].reset_index(drop=True)
            y_test = test_pairs["y_a_wins"].to_numpy(dtype=np.float64)

            base = fit_u3_baselines(train_ballots, train_pairs, test_pairs, seed=seed + f)
            seed_sum_conv.append(bool(base.get("summary_converged", True)))
            seed_dom_conv.append(bool(base.get("domain_converged", True)))
            sum_l = binary_nll_per_obs(y_test, base["p_summary"])
            dom_l = binary_nll_per_obs(y_test, base["p_domain"])

            train_design = build_pairwise_design(
                train_pairs, judge_col="jury_or_televoting", require_style_cols=False
            )

            fit_worker = partial(
                sample_judge_bt_worker,
                train_design,
                {
                    "include_style_covariates": False,
                    "include_position_bias": False,
                    "include_self_preference": False,
                    "include_judge_temperature": True,
                    "kappa_identifiability": "zero_sum",
                    "use_binomial_aggregation": True,
                },
                s_idx * 10 + f,
            )

            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker,
                U3_HEADLINE_VARS,
                attempts=attempts,
                enforce_hard_deadline=enforce_hard_deadline,
            )
            if status != "VALID_CONVERGED":
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "pair_info": pair_info, "retry_logs": retry_logs})

            b_list = test_pairs["ballot_id"].astype(str).tolist()
            seed_b_ids.extend(b_list)
            seed_sum_l.append(sum_l)
            seed_dom_l.append(dom_l)

            if idata is None:
                continue

            p_draws = predict_judge_bt_draws(
                idata,
                train_design,
                test_pairs,
                judge_col="jury_or_televoting",
                include_position_bias=False,
                include_judge_temperature=True,
                seed=bootstrap_seed + s_idx * 10 + f,
            )
            _, mid_l, p_mid_bar = marginal_binary_nll_from_draws(y_test, p_draws)

            all_ballots.extend(b_list)
            all_summary_nll.append(sum_l)
            all_domain_nll.append(dom_l)
            all_midas_nll.append(mid_l)
            seed_mid_l.append(mid_l)
            seed_y_all.append(y_test)
            seed_p_mid_all.append(p_mid_bar)

        c_sum = np.concatenate(seed_sum_l)
        c_dom = np.concatenate(seed_dom_l)
        seed_sum_ok = all(seed_sum_conv)
        seed_dom_ok = all(seed_dom_conv)
        if len(seed_mid_l) == len(seed_sum_l):
            c_mid = np.concatenate(seed_mid_l)
            mid_pair_s: float | None = float(c_mid.mean())
            mid_beq_s: float | None = ballot_equal_weighted_nll(seed_b_ids, c_mid)
            c_y = np.concatenate(seed_y_all)
            c_pm = np.concatenate(seed_p_mid_all)
            seed_brier: float | None = binary_brier_score(c_y, c_pm)
            seed_ece: float | None = binary_ece(c_y, c_pm)
        else:
            mid_pair_s = None
            mid_beq_s = None
            seed_brier = None
            seed_ece = None

        seed_reports.append(
            {
                "split_seed": int(seed),
                "summary_converged": seed_sum_ok,
                "domain_converged": seed_dom_ok,
                "summary_pair_nll": float(c_sum.mean()) if seed_sum_ok else None,
                "domain_pair_nll": float(c_dom.mean()) if seed_dom_ok else None,
                "midas_pair_nll": mid_pair_s,
                "midas_brier": seed_brier,
                "midas_ece": seed_ece,
                "summary_ballot_eq_nll": ballot_equal_weighted_nll(seed_b_ids, c_sum) if seed_sum_ok else None,
                "domain_ballot_eq_nll": ballot_equal_weighted_nll(seed_b_ids, c_dom) if seed_dom_ok else None,
                "midas_ballot_eq_nll": mid_beq_s,
                "fold_retries": fold_retries,
            }
        )

    summary_valid = all(r["summary_converged"] for r in seed_reports)
    domain_valid = all(r["domain_converged"] for r in seed_reports)
    mean_sum: float | None = (
        float(np.mean([r["summary_pair_nll"] for r in seed_reports])) if summary_valid else None
    )
    mean_dom: float | None = (
        float(np.mean([r["domain_pair_nll"] for r in seed_reports])) if domain_valid else None
    )

    if all_midas_nll and all(r["midas_pair_nll"] is not None for r in seed_reports):
        cat_sum = np.concatenate(all_summary_nll)
        cat_dom = np.concatenate(all_domain_nll)
        cat_mid = np.concatenate(all_midas_nll)
        boot_vs_summary: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_ballots, cat_sum, cat_mid, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if summary_valid
            else None
        )
        boot_vs_domain: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_ballots, cat_dom, cat_mid, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if domain_valid
            else None
        )
        mean_mid: float | None = float(np.mean([r["midas_pair_nll"] for r in seed_reports]))
        ballot_eq_midas_mean: float | None = float(
            np.mean([r["midas_ballot_eq_nll"] for r in seed_reports])
        )
        midas_brier_mean: float | None = float(np.mean([r["midas_brier"] for r in seed_reports]))
        midas_ece_mean: float | None = float(np.mean([r["midas_ece"] for r in seed_reports]))
    else:
        boot_vs_summary = None
        boot_vs_domain = None
        mean_mid = None
        ballot_eq_midas_mean = None
        midas_brier_mean = None
        midas_ece_mean = None

    scorecard = evaluate_domain_scorecard(
        domain_id="U3",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum if (summary_valid and mean_sum is not None) else math.nan,
        domain_baseline_score=mean_dom if (domain_valid and mean_dom is not None) else math.nan,
        diagnostics={
            "clean_meta": clean_meta,
            "summary_converged": summary_valid,
            "domain_converged": domain_valid,
            "seed_reports": seed_reports,
        },
        ranking_sensitivity={"note": "Channel-sharpness-weighted entry ranking sensitivity only."},
    )
    return {
        "domain_id": "U3",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": summary_valid,
        "domain_converged": domain_valid,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "midas_nll_mean": mean_mid,
        "midas_brier_mean": midas_brier_mean,
        "midas_ece_mean": midas_ece_mean,
        "ballot_eq_midas_nll_mean": ballot_eq_midas_mean,
        "bootstrap_vs_summary": boot_vs_summary,
        "bootstrap_vs_domain": boot_vs_domain,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }
