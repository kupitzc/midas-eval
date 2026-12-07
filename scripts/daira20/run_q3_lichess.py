#!/usr/bin/env python3
"""DAIRA-20 Q3 (Lichess Open Games) executable pre-data contract runner (D03).

Source pin:
  rfordatascience/tidytuesday@d54ea404bbf7bfc786c2aada117650a7b86d327b:data/2024/2024-10-01/chess.csv

Contract rules:
- Exact upstream column `time_increment` (renamed from Kaggle `increment_code` per TidyTuesday
  2024-10-01 dictionary); fail-fast parser on `<base>+<inc>` with Lichess estimated duration
  `base*60 + 40*inc` -> bullet (<180s), blitz (<480s), rapid (<1500s), classical (>=1500s).
- Require `rated == True`, unique `game_id`, `start_time <= end_time`, and decisive games
  (`winner in {'white', 'black'}`); draws excluded and logged explicitly.
- Strict information-time cutoff: sort by `(start_time, game_id)`; test = final 30%;
  train = earliest 70% WITH `end_time <= cutoff` (games ending after cutoff excluded from train!).
- Comparators on identical decisive-game test mask:
  1. Summary baseline: Laplace (+1, +2) training win-rate difference logistic.
  2. Equal-information domain baseline: Frozen-history L2 Bradley-Terry (White intercept + player
     skills) trained strictly on training games with zero holdout updates.
  3. Richer-information operational reference: pre-game Lichess rating difference logistic
     (explicitly labeled non-equal-information).
- MIDAS Engine B: `judge_bt_midas` with `judge_col="judge_group"`, `require_style_cols=False`,
  `kappa_identifiability="zero_sum"`, `include_position_bias=True` (White-as-A intercept),
  `include_style_covariates=False`, `include_self_preference=False`.
"""

from __future__ import annotations

import math
import re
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
        predict_l2_logistic,
        run_with_convergence_retry,
    )
    from scripts.daira20.validate_registry import evaluate_domain_scorecard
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
        predict_l2_logistic,
        run_with_convergence_retry,
    )
    from validate_registry import evaluate_domain_scorecard  # type: ignore[no-redef]

from midas_eval.models.judge_bt_midas import build_pairwise_design, fit_judge_bt_midas

Q3_PINNED_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "d54ea404bbf7bfc786c2aada117650a7b86d327b/data/2024/2024-10-01/chess.csv"
)
Q3_TIME_INC_RE = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$")
Q3_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q3_HEADLINE_VARS: tuple[str, ...] = ("sigma_theta", "beta_pos", "kappa_judge")


def parse_time_control_bucket(time_increment: Any) -> str:
    """Strictly parse Lichess `time_increment` ('<base_min>+<inc_sec>') into standard bucket."""
    if not isinstance(time_increment, str):
        raise TypeError(f"Invalid non-string time_increment: {time_increment!r}")
    m = Q3_TIME_INC_RE.match(time_increment)
    if not m:
        raise ValueError(f"Malformed time_increment {time_increment!r}; expected '<base>+<inc>'.")
    base_min = int(m.group(1))
    inc_sec = int(m.group(2))
    est_sec = base_min * 60 + 40 * inc_sec
    if est_sec <= 0:
        raise ValueError(f"Non-positive estimated duration for time_increment {time_increment!r}.")
    if est_sec < 180:
        return "bullet"
    if est_sec < 480:
        return "blitz"
    if est_sec < 1500:
        return "rapid"
    return "classical"


def clean_lichess_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and filter Lichess chess table to unique rated decisive games."""
    required = {
        "game_id",
        "rated",
        "start_time",
        "end_time",
        "winner",
        "time_increment",
        "white_id",
        "black_id",
        "white_rating",
        "black_rating",
    }
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(
            f"Lichess DataFrame missing required columns {sorted(missing)} "
            "(note upstream TidyTuesday 2024-10-01 uses `time_increment`, not `increment_code`)."
        )

    n_raw = len(raw_df)
    work = raw_df[list(required)].copy()

    # Check duplicate game_id before filtering
    dup_ids = int(work["game_id"].duplicated().sum())
    if dup_ids > 0:
        raise ValueError(f"Lichess table contains {dup_ids} duplicate game_id rows; deduplicate explicitly.")

    # Filter rated == True (accept boolean True or string 'TRUE')
    rated_bool = work["rated"].map(
        lambda v: v if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() == "true"
    )
    n_unrated = int((~rated_bool).sum())
    work = work.loc[rated_bool].copy()

    # Check timestamps and self-play
    work["start_time"] = pd.to_numeric(work["start_time"], errors="coerce")
    work["end_time"] = pd.to_numeric(work["end_time"], errors="coerce")
    work["white_rating"] = pd.to_numeric(work["white_rating"], errors="coerce")
    work["black_rating"] = pd.to_numeric(work["black_rating"], errors="coerce")
    bad_ts = work[["start_time", "end_time", "white_rating", "black_rating", "white_id", "black_id"]].isna().any(axis=1)
    bad_order = work["end_time"] < work["start_time"]
    self_play = work["white_id"].astype(str) == work["black_id"].astype(str)
    n_invalid_rows = int((bad_ts | bad_order | self_play).sum())
    work = work.loc[~(bad_ts | bad_order | self_play)].copy()

    # Draws excluded and logged (conditional on decisive games)
    winner_norm = work["winner"].astype(str).str.strip().str.lower()
    valid_winners = {"white", "black", "draw"}
    unknown_w = sorted(set(winner_norm.unique()) - valid_winners)
    if unknown_w:
        raise ValueError(f"Unexpected winner labels in Lichess table: {unknown_w}")
    n_draws = int((winner_norm == "draw").sum())
    work = work.loc[winner_norm.isin({"white", "black"})].copy()
    work["y_a_wins"] = (winner_norm.loc[work.index] == "white").astype(int)

    # Strict fail-fast parsing of time_increment
    work["judge_group"] = [parse_time_control_bucket(v) for v in work["time_increment"].tolist()]
    work["model_a"] = work["white_id"].astype(str)
    work["model_b"] = work["black_id"].astype(str)
    work["rating_diff"] = work["white_rating"] - work["black_rating"]
    work = work.sort_values(["start_time", "game_id"], kind="mergesort").reset_index(drop=True)

    meta = {
        "n_raw": n_raw,
        "n_duplicate_ids": dup_ids,
        "n_unrated_excluded": n_unrated,
        "n_invalid_ts_or_selfplay_excluded": n_invalid_rows,
        "n_draws_excluded": n_draws,
        "draw_rate_among_valid_rated": n_draws / max(n_draws + len(work), 1),
        "n_decisive_clean": len(work),
    }
    return work, meta


def split_lichess_chronological(
    clean_df: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Chronological split enforcing information-time boundary (`end_time <= cutoff` for train)."""
    ordered = clean_df.sort_values(["start_time", "game_id"], kind="mergesort").reset_index(drop=True)
    n_total = len(ordered)
    split_idx = round(train_fraction * n_total)
    if split_idx <= 0 or split_idx >= n_total:
        raise ValueError(f"Invalid split_idx={split_idx} for n_total={n_total}.")

    # Information-time cutoff = start_time of the first test game:
    # training games must have started before the test set AND completed by first_test_start_time.
    cutoff_time = float(ordered.loc[split_idx, "start_time"])
    raw_train = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    # Information-time boundary: games starting before cutoff that END after cutoff cannot train!
    finished_by_cutoff = raw_train["end_time"] <= cutoff_time
    n_excluded_in_progress = int((~finished_by_cutoff).sum())
    train_df = raw_train.loc[finished_by_cutoff].reset_index(drop=True)
    if len(train_df) == 0:
        raise ValueError("Zero training games completed by chronological cutoff.")

    info = {
        "cutoff_start_time": cutoff_time,
        "n_pre_cutoff_candidates": len(raw_train),
        "n_excluded_ending_after_cutoff": n_excluded_in_progress,
        "n_train": len(train_df),
        "n_test": len(test_df),
    }
    return train_df, test_df, info


def _encode_bt_diff(df: pd.DataFrame, players: tuple[str, ...]) -> np.ndarray:
    """Design matrix `e_white - e_black` mapped strictly by training player universe."""
    p_map = {k: i for i, k in enumerate(players)}
    X = np.zeros((len(df), len(players)), dtype=np.float64)
    for row_idx, (wa, bb) in enumerate(zip(df["model_a"].astype(str), df["model_b"].astype(str), strict=True)):
        if wa in p_map:
            X[row_idx, p_map[wa]] += 1.0
        if bb in p_map:
            X[row_idx, p_map[bb]] -= 1.0
    return X


def fit_q3_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    l2_grid: tuple[float, ...] = Q3_L2_GRID,
) -> dict[str, Any]:
    """Fit Q3 summary, equal-info frozen BT domain baseline, and richer-info Glicko reference."""
    y_tr = train_df["y_a_wins"].to_numpy(dtype=np.float64)

    # 1. Summary baseline: Laplace (+1, +2) player win-rate difference logistic (fit on train)
    wins: dict[str, float] = {}
    games: dict[str, float] = {}
    for wa, bb, y in zip(train_df["model_a"].astype(str), train_df["model_b"].astype(str), y_tr, strict=True):
        games[wa] = games.get(wa, 0.0) + 1.0
        games[bb] = games.get(bb, 0.0) + 1.0
        wins[wa] = wins.get(wa, 0.0) + float(y)
        wins[bb] = wins.get(bb, 0.0) + (1.0 - float(y))

    def _win_logit(player: str) -> float:
        p = (wins.get(player, 0.0) + 1.0) / (games.get(player, 0.0) + 2.0)
        return math.log(p / (1.0 - p))

    x_sum_tr = np.array(
        [_win_logit(wa) - _win_logit(bb) for wa, bb in zip(train_df["model_a"].astype(str), train_df["model_b"].astype(str), strict=True)],
        dtype=np.float64,
    )[:, None]
    x_sum_te = np.array(
        [_win_logit(wa) - _win_logit(bb) for wa, bb in zip(test_df["model_a"].astype(str), test_df["model_b"].astype(str), strict=True)],
        dtype=np.float64,
    )[:, None]
    sum_fit = fit_l2_logistic(x_sum_tr, y_tr, l2_penalty=1e-4, fit_intercept=True)
    p_summary = predict_l2_logistic(sum_fit, x_sum_te)

    # 2. Equal-information frozen-history L2 Bradley-Terry (White intercept + player skills)
    players = tuple(sorted(set(train_df["model_a"].astype(str)) | set(train_df["model_b"].astype(str))))
    X_bt_tr = _encode_bt_diff(train_df, players)
    X_bt_te = _encode_bt_diff(test_df, players)

    # Chronological inner 80/20 split on training games to select L2 penalty
    inner_cut = max(1, round(0.80 * len(train_df)))
    best_l2 = l2_grid[0]
    best_val_nll = math.inf
    inner_scores: dict[float, float] = {}
    for l2 in l2_grid:
        if inner_cut < len(train_df):
            sub_fit = fit_l2_logistic(X_bt_tr[:inner_cut], y_tr[:inner_cut], l2_penalty=l2, fit_intercept=True)
            sub_p = predict_l2_logistic(sub_fit, X_bt_tr[inner_cut:])
            v_nll = float(binary_nll_per_obs(y_tr[inner_cut:], sub_p).mean())
        else:
            v_nll = 0.0
        inner_scores[float(l2)] = v_nll
        if v_nll < best_val_nll:
            best_val_nll = v_nll
            best_l2 = l2

    frozen_bt_fit = fit_l2_logistic(X_bt_tr, y_tr, l2_penalty=best_l2, fit_intercept=True)
    p_domain_equal_info = predict_l2_logistic(frozen_bt_fit, X_bt_te)

    # 3. Richer-information operational reference (pre-game Lichess ratings, NOT equal-info!)
    x_rat_tr = (train_df["rating_diff"].to_numpy(dtype=np.float64) / 400.0)[:, None]
    x_rat_te = (test_df["rating_diff"].to_numpy(dtype=np.float64) / 400.0)[:, None]
    rat_fit = fit_l2_logistic(x_rat_tr, y_tr, l2_penalty=1e-4, fit_intercept=True)
    p_richer_info_glicko = predict_l2_logistic(rat_fit, x_rat_te)

    return {
        "p_summary": p_summary,
        "p_domain_equal_info": p_domain_equal_info,
        "p_richer_info_glicko": p_richer_info_glicko,
        "selected_bt_l2": float(best_l2),
        "inner_val_nll_by_l2": inner_scores,
    }


def evaluate_q3_dataset(
    raw_df: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    n_temporal_blocks: int = 20,
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
) -> dict[str, Any]:
    """Run full Q3 Lichess contract pipeline on supplied DataFrame (synthetic or approved data)."""
    clean_df, clean_meta = clean_lichess_df(raw_df)
    train_df, test_df, split_info = split_lichess_chronological(clean_df, train_fraction=train_fraction)
    y_test = test_df["y_a_wins"].to_numpy(dtype=np.float64)

    base = fit_q3_baselines(train_df, test_df)
    summary_losses = binary_nll_per_obs(y_test, base["p_summary"])
    domain_losses = binary_nll_per_obs(y_test, base["p_domain_equal_info"])
    glicko_losses = binary_nll_per_obs(y_test, base["p_richer_info_glicko"])

    train_design = build_pairwise_design(train_df, judge_col="judge_group", require_style_cols=False)

    def _fit(chains: int, tune: int, draws: int, target_accept: float, sampler_seed: int):
        _, idata = fit_judge_bt_midas(
            train_design,
            include_style_covariates=False,
            include_position_bias=True,
            include_self_preference=False,
            include_judge_temperature=True,
            kappa_identifiability="zero_sum",
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=sampler_seed,
        )
        return idata

    status, idata, retry_logs = run_with_convergence_retry(_fit, Q3_HEADLINE_VARS, attempts=attempts)
    p_draws = predict_judge_bt_draws(
        idata,
        train_design,
        test_df,
        judge_col="judge_group",
        include_position_bias=True,
        include_judge_temperature=True,
        seed=bootstrap_seed,
    )
    midas_mean, midas_losses, p_midas_bar = marginal_binary_nll_from_draws(y_test, p_draws)

    # Single declared temporal-block cluster bootstrap over contiguous chronological test blocks
    n_blocks = min(n_temporal_blocks, len(test_df))
    block_ids = [f"block_{int(i * n_blocks // len(test_df)):02d}" for i in range(len(test_df))]

    boot_vs_summary = paired_cluster_bootstrap_diff(
        block_ids, summary_losses, midas_losses, seed=bootstrap_seed, n_boot=bootstrap_reps
    )
    boot_vs_domain = paired_cluster_bootstrap_diff(
        block_ids, domain_losses, midas_losses, seed=bootstrap_seed, n_boot=bootstrap_reps
    )
    boot_vs_glicko = paired_cluster_bootstrap_diff(
        block_ids, glicko_losses, midas_losses, seed=bootstrap_seed, n_boot=bootstrap_reps
    )

    scorecard = evaluate_domain_scorecard(
        domain_id="Q3",
        execution_status=status,
        score_family="binary_nll",
        midas_score=midas_mean,
        summary_baseline_score=float(summary_losses.mean()),
        domain_baseline_score=float(domain_losses.mean()),
        diagnostics={
            "clean_meta": clean_meta,
            "split_info": split_info,
            "retry_logs": retry_logs,
            "richer_info_glicko_nll": float(glicko_losses.mean()),
        },
        ranking_sensitivity={"note": "Static frozen-history player strength sensitivity."},
    )
    return {
        "domain_id": "Q3",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_nll_mean": float(summary_losses.mean()),
        "domain_equal_info_nll_mean": float(domain_losses.mean()),
        "richer_info_glicko_nll_mean": float(glicko_losses.mean()),
        "midas_nll_mean": midas_mean,
        "midas_brier": binary_brier_score(y_test, p_midas_bar),
        "midas_ece": binary_ece(y_test, p_midas_bar),
        "bootstrap_vs_summary": boot_vs_summary,
        "bootstrap_vs_domain": boot_vs_domain,
        "bootstrap_vs_richer_info_glicko": boot_vs_glicko,
        "clean_meta": clean_meta,
        "split_info": split_info,
        "retry_logs": retry_logs,
    }
