#!/usr/bin/env python3
"""DAIRA-20 U6 (NYC 311 Administrative-Closure Duration `erm2-nwe9`) v0.2 runner.

Observable Terminology:
  Explicitly measures **administrative closure duration** (`closed_date - created_date`),
  never claiming physical or substantive issue resolution.

Contract Rules:
- Fixed 12-month calendar window (`2025-01-01` to `2025-12-31` `America/New_York`)
  from one immutable local snapshot with SHA-256 receipt.
- `America/New_York` DST handling via `ambiguous="NaT", nonexistent="NaT"` (autumn
  fall-back overlap rows excluded cleanly and logged verbatim).
- Separate administrative censoring endpoints:
  - Training window: months 1..10 (`[T_0, T_10)`), right-censored strictly at `T_10`
    (`2025-11-01T00:00:00 America/New_York`) even if closed later in the snapshot.
  - Test window: months 11..12 (`[T_10, T_12)`), right-censored at
    `T_end = min(T_12 + 30 days, T_snap)` (`2026-01-31T00:00:00 America/New_York`).
  - Negative durations excluded; `0 <= duration < 1/60 hr` floored to `1/60 hr` (1 min).
- Duration-only `agent_midas` (`require_accuracy=False`, `include_accuracy_submodel=False`,
  `include_compute_submodel=True`, `include_model_horizon_slopes=False`,
  `include_dur_covariates=True`) over `Borough` (`model`), `Agency` (`scaffold`),
  `Complaint Type` (`task_id`), and 8 cyclical hour + DOW covariates (`X_dur_cov`).
- Summary baseline: naive uncensored per-borough LogNormal MLE fit on closed training rows
  (`event == 1`), evaluated on ALL test requests under the exact censored log-density.
- Primary domain comparator: right-censored L2-penalized LogNormal AFT MLE tuned on
  chronological inner split (months 1..8 censored at `T_8` vs months 9..10 censored at `T_10`).
- Study convention descriptive margin: `0.02` nats/request primary (`0.05` nats sensitivity);
  paired calendar-day cluster bootstrap (`L=1` calendar day, `seed=20261207`, `2000` reps).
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
        censored_lognormal_lpd_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_duration_draws,
        run_with_convergence_retry,
        sample_agent_midas_worker,
    )
    from scripts.daira20.covariates import (
        fit_censored_lognormal_aft,
        safe_predict_censored_aft,
    )
    from scripts.daira20.validate_registry import (
        classify_continuous_lpd_diff,
        evaluate_domain_scorecard,
    )
except ImportError:
    from common import (  # type: ignore[no-redef]
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        censored_lognormal_lpd_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_duration_draws,
        run_with_convergence_retry,
        sample_agent_midas_worker,
    )
    from covariates import (  # type: ignore[no-redef]
        fit_censored_lognormal_aft,
        safe_predict_censored_aft,
    )
    from validate_registry import (  # type: ignore[no-redef]
        classify_continuous_lpd_diff,
        evaluate_domain_scorecard,
    )

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig

U6_DATASET_ID = "erm2-nwe9"
U6_TZ = "America/New_York"
U6_T0_LOCAL = "2025-01-01T00:00:00"
U6_T8_LOCAL = "2025-09-01T00:00:00"
U6_T10_LOCAL = "2025-11-01T00:00:00"
U6_T12_LOCAL = "2026-01-01T00:00:00"
U6_TEND_LOCAL = "2026-01-31T00:00:00"
U6_MIN_DURATION_HOURS: float = 1.0 / 60.0
U6_PRIMARY_MARGIN_NATS: float = 0.02
U6_SENSITIVITY_MARGIN_NATS: float = 0.05
U6_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
U6_HEADLINE_VARS: tuple[str, ...] = (
    "mu_tok",
    "sigma_tok",
    "sigma_psi",
    "sigma_task_tok",
    "beta_tok_scaffold",
    "beta_dur_cov",
)
U6_DUR_COV_NAMES: tuple[str, ...] = (
    "sin_hour",
    "cos_hour",
    "dow_tue",
    "dow_wed",
    "dow_thu",
    "dow_fri",
    "dow_sat",
    "dow_sun",
)


def _canonicalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    return raw_df.rename(columns={c: str(c).strip().lower().replace(" ", "_") for c in raw_df.columns})


def _parse_ny_to_utc(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Parse local America/New_York strings to UTC using `ambiguous='NaT', nonexistent='NaT'`.

    Returns `(utc_series, n_dst_ambiguous_or_nonexistent, n_unparseable_nonempty)`:
    - `n_dst_ambiguous_or_nonexistent`: non-empty strings that parsed cleanly as naive datetimes
      but became `NaT` strictly due to DST fall-back ambiguity or spring-forward nonexistence.
    - `n_unparseable_nonempty`: non-empty strings that failed datetime parsing altogether.
    """
    raw_nonempty = series.notna() & series.astype(str).str.strip().ne("")
    parsed = pd.to_datetime(series, format="mixed", errors="coerce")
    n_unparseable = int((raw_nonempty & parsed.isna()).sum())
    n_naive_valid = int(parsed.notna().sum())
    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert("UTC"), 0, n_unparseable
    localized = parsed.dt.tz_localize(U6_TZ, ambiguous="NaT", nonexistent="NaT")
    n_loc_valid = int(localized.notna().sum())
    n_dst_dropped = max(0, n_naive_valid - n_loc_valid)
    return localized.dt.tz_convert("UTC"), n_dst_dropped, n_unparseable


def _local_ts_to_utc(ts_str: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts_str)
    if ts.tzinfo is None:
        return ts.tz_localize(U6_TZ).tz_convert("UTC")
    return ts.tz_convert("UTC")


def _apply_censoring(
    created_utc: pd.Series,
    closed_utc: pd.Series,
    censor_utc: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply strict right-censoring at `censor_utc` and floor `[0, 1/60)` hr at `1/60` hr."""
    ev = (closed_utc.notna() & (closed_utc <= censor_utc)).to_numpy(dtype=bool)
    eff_end = closed_utc.where(ev, censor_utc)
    raw_hours = (eff_end - created_utc).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    n_floored = int(np.sum((raw_hours >= 0.0) & (raw_hours < U6_MIN_DURATION_HOURS)))
    obs_hours = np.maximum(raw_hours, U6_MIN_DURATION_HOURS)
    return obs_hours, ev, n_floored


def build_u6_dur_covariates(df: pd.DataFrame) -> np.ndarray:
    """Deterministic 8-column cyclical hour + day-of-week duration covariate matrix."""
    hrs = df["created_hour"].to_numpy(dtype=np.float64)
    dow = df["created_dow"].to_numpy(dtype=int)
    ang = 2.0 * math.pi * hrs / 24.0
    cols = [np.sin(ang), np.cos(ang)]
    for d in range(1, 7):  # Reference level: Monday (0)
        cols.append((dow == d).astype(np.float64))
    return np.column_stack(cols)


def clean_and_split_u6_df(
    raw_df: pd.DataFrame,
    *,
    t0_local: str = U6_T0_LOCAL,
    t8_local: str = U6_T8_LOCAL,
    t10_local: str = U6_T10_LOCAL,
    t12_local: str = U6_T12_LOCAL,
    t_end_local: str = U6_TEND_LOCAL,
    snapshot_utc: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean NYC 311 requests, enforce DST and separate train/test administrative censoring."""
    df = _canonicalize_columns(raw_df)
    required = {"unique_key", "created_date", "closed_date", "agency", "complaint_type", "borough"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"U6 311 DataFrame missing required columns: {sorted(missing)}")

    work = df[list(required | ({"status"} & set(df.columns)))].copy()
    if "status" not in work.columns:
        work["status"] = "UNKNOWN"
    n_raw = len(work)

    work["unique_key"] = work["unique_key"].fillna("").astype(str).str.strip()
    m_dup = work["unique_key"].eq("") | work["unique_key"].duplicated(keep=False)
    n_dup_excluded = int(m_dup.sum())
    work = work.loc[~m_dup].copy()

    raw_created_nonempty = work["created_date"].notna() & work["created_date"].astype(str).str.strip().ne("")
    raw_closed_nonempty = work["closed_date"].notna() & work["closed_date"].astype(str).str.strip().ne("")

    created_utc, n_created_dst, n_created_unparseable = _parse_ny_to_utc(work["created_date"])
    closed_utc, n_closed_dst, n_closed_unparseable = _parse_ny_to_utc(work["closed_date"])
    work["created_utc"] = created_utc
    work["closed_utc"] = closed_utc

    # Strictly exclude BOTH invalid/DST-ambiguous created_date AND non-empty closed_date that became NaT
    # (prevents DST-ambiguous closed requests from silently becoming multi-month right-censored outliers!).
    m_missing_created_raw = ~raw_created_nonempty
    m_bad_created = work["created_utc"].isna()
    m_bad_closed = raw_closed_nonempty & work["closed_utc"].isna()
    n_missing_created = int(m_missing_created_raw.sum())
    n_bad_closed_excluded = int((~m_bad_created & m_bad_closed).sum())
    work = work.loc[(~m_bad_created) & (~m_bad_closed)].copy()

    t0_utc = _local_ts_to_utc(t0_local)
    t8_utc = _local_ts_to_utc(t8_local)
    t10_utc = _local_ts_to_utc(t10_local)
    t12_utc = _local_ts_to_utc(t12_local)
    t_end_utc = _local_ts_to_utc(t_end_local)
    if snapshot_utc is not None:
        snap_ts = pd.Timestamp(snapshot_utc)
        snap_ts = snap_ts.tz_localize("UTC") if snap_ts.tzinfo is None else snap_ts.tz_convert("UTC")
        t_end_utc = min(t_end_utc, snap_ts)

    m_win = (work["created_utc"] >= t0_utc) & (work["created_utc"] < t12_utc)
    n_out_of_window = int((~m_win).sum())
    work = work.loc[m_win].copy()

    # Exclude negative administrative durations (closed_utc < created_utc)
    m_neg = work["closed_utc"].notna() & (work["closed_utc"] < work["created_utc"])
    n_neg_duration = int(m_neg.sum())
    work = work.loc[~m_neg].copy()

    # Clean entity/context/task strings
    for col, fallback in (("borough", "UNSPECIFIED"), ("agency", "UNKNOWN"), ("complaint_type", "UNKNOWN")):
        work[col] = work[col].fillna("").astype(str).str.strip()
        work.loc[work[col].isin(["", "nan", "None", "Unspecified"]), col] = fallback
    work["status"] = work["status"].fillna("UNKNOWN").astype(str).str.strip()

    created_local = work["created_utc"].dt.tz_convert(U6_TZ)
    work["created_local_date"] = created_local.dt.strftime("%Y-%m-%d")
    work["created_hour"] = created_local.dt.hour.astype(int)
    work["created_dow"] = created_local.dt.day_of_week.astype(int)

    tr_df = work.loc[work["created_utc"] < t10_utc].copy().sort_values(
        ["created_utc", "unique_key"], kind="mergesort"
    ).reset_index(drop=True)
    te_df = work.loc[work["created_utc"] >= t10_utc].copy().sort_values(
        ["created_utc", "unique_key"], kind="mergesort"
    ).reset_index(drop=True)
    if len(tr_df) == 0 or len(te_df) == 0:
        raise ValueError("Empty train or test split in U6 311.")

    # Separate administrative censoring endpoints: T_10 for train, T_end for test
    tr_hours, tr_ev, n_tr_floored = _apply_censoring(tr_df["created_utc"], tr_df["closed_utc"], t10_utc)
    te_hours, te_ev, n_te_floored = _apply_censoring(te_df["created_utc"], te_df["closed_utc"], t_end_utc)
    tr_df["observed_hours"] = tr_hours
    tr_df["event_observed"] = tr_ev
    te_df["observed_hours"] = te_hours
    te_df["event_observed"] = te_ev

    # Count requests closed AFTER T_10 in snapshot that were properly re-censored at T_10 in train
    n_train_recensored_from_future_close = int(
        (tr_df["closed_utc"].notna() & (tr_df["closed_utc"] > t10_utc)).sum()
    )

    status_counts = {str(k): int(v) for k, v in work["status"].value_counts().items()}
    meta: dict[str, Any] = {
        "n_raw": n_raw,
        "n_duplicate_or_empty_key_excluded": n_dup_excluded,
        "n_dst_ambiguous_created_excluded": n_created_dst,
        "n_dst_ambiguous_closed_excluded": n_closed_dst,
        "n_unparseable_created_excluded": n_created_unparseable,
        "n_unparseable_closed_excluded": n_closed_unparseable,
        "n_bad_closed_rows_dropped": n_bad_closed_excluded,
        "n_missing_created_excluded": n_missing_created,
        "n_out_of_window_excluded": n_out_of_window,
        "n_negative_duration_excluded": n_neg_duration,
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "train_censor_utc": t10_utc.isoformat(),
        "inner_censor_utc": t8_utc.isoformat(),
        "test_followup_end_utc": t_end_utc.isoformat(),
        "train_observed_event_rate": float(tr_df["event_observed"].mean()),
        "test_observed_event_rate": float(te_df["event_observed"].mean()),
        "n_train_recensored_from_future_close": n_train_recensored_from_future_close,
        "n_train_floored_to_1min": n_tr_floored,
        "n_test_floored_to_1min": n_te_floored,
        "n_boroughs_train": int(tr_df["borough"].nunique()),
        "n_agencies_train": int(tr_df["agency"].nunique()),
        "n_complaint_types_train": int(tr_df["complaint_type"].nunique()),
        "status_counts": status_counts,
        "n_test_calendar_days": int(te_df["created_local_date"].nunique()),
    }
    return tr_df, te_df, meta


def fit_u6_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_tr_dur: np.ndarray,
    X_te_dur: np.ndarray,
    *,
    t8_local: str = U6_T8_LOCAL,
    t10_local: str = U6_T10_LOCAL,
    l2_grid: tuple[float, ...] = U6_L2_GRID,
) -> dict[str, Any]:
    """Summary naive uncensored per-borough LogNormal MLE + right-censored L2 LogNormal AFT MLE."""
    # 1. Summary baseline: naive uncensored per-borough LogNormal MLE on closed train rows ONLY
    closed_tr = train_df.loc[train_df["event_observed"].astype(bool)]
    if len(closed_tr) < 2:
        g_log = np.log(train_df["observed_hours"].to_numpy(dtype=np.float64))
    else:
        g_log = np.log(closed_tr["observed_hours"].to_numpy(dtype=np.float64))
    g_mu = float(np.mean(g_log))
    g_sd = max(float(np.std(g_log, ddof=0)), 1e-3)

    boro_params: dict[str, tuple[float, float]] = {}
    for boro, grp in closed_tr.groupby("borough", sort=True):
        if len(grp) >= 2:
            lt = np.log(grp["observed_hours"].to_numpy(dtype=np.float64))
            boro_params[str(boro)] = (float(np.mean(lt)), max(float(np.std(lt, ddof=0)), 1e-3))

    sum_mu = np.array([boro_params.get(str(b), (g_mu, g_sd))[0] for b in test_df["borough"]], dtype=np.float64)
    sum_sd = np.array([boro_params.get(str(b), (g_mu, g_sd))[1] for b in test_df["borough"]], dtype=np.float64)

    # Exact censored LogNormal log density per observation for summary (per-row sigma)
    t_te = test_df["observed_hours"].to_numpy(dtype=np.float64)
    ev_te = test_df["event_observed"].to_numpy(dtype=bool)
    log_t_te = np.log(t_te)
    z_sum = (log_t_te - sum_mu) / sum_sd
    from scipy.special import log_ndtr

    sum_lpd_obs = np.where(
        ev_te,
        -0.5 * math.log(2.0 * math.pi) - np.log(sum_sd) - 0.5 * (z_sum**2) - log_t_te,
        log_ndtr(-z_sum),
    )

    # 2. Primary domain comparator: Right-censored L2-penalized LogNormal AFT MLE
    b_vocab = {str(k): i for i, k in enumerate(sorted(train_df["borough"].unique().tolist()))}
    a_vocab = {str(k): i for i, k in enumerate(sorted(train_df["agency"].unique().tolist()))}
    c_vocab = {str(k): i for i, k in enumerate(sorted(train_df["complaint_type"].unique().tolist()))}
    nb, na, nc = len(b_vocab), len(a_vocab), len(c_vocab)
    n_cat = nb + na + nc

    def _build_aft_matrix(df: pd.DataFrame, X_dur: np.ndarray) -> sparse.csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        for idx, (b, a, c) in enumerate(
            zip(df["borough"].tolist(), df["agency"].tolist(), df["complaint_type"].tolist(), strict=True)
        ):
            if b in b_vocab:
                rows.append(idx)
                cols.append(b_vocab[b])
            if a in a_vocab:
                rows.append(idx)
                cols.append(nb + a_vocab[a])
            if c in c_vocab:
                rows.append(idx)
                cols.append(nb + na + c_vocab[c])
        X_cat = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(len(df), n_cat))
        return sparse.hstack([X_cat, sparse.csr_matrix(X_dur)], format="csr")

    X_tr_aft = _build_aft_matrix(train_df, X_tr_dur)
    X_te_aft = _build_aft_matrix(test_df, X_te_dur)

    # Chronological inner validation: months 1..8 censored strictly at T_8 vs months 9..10 censored at T_10
    t8_utc = _local_ts_to_utc(t8_local)
    t10_utc = _local_ts_to_utc(t10_local)
    in_tr_mask = (train_df["created_utc"] < t8_utc).to_numpy()
    in_va_mask = ~in_tr_mask

    best_l2: float | None = None
    best_val_lpd = -math.inf
    if np.any(in_tr_mask) and np.any(in_va_mask):
        in_tr_sub = train_df.loc[in_tr_mask]
        in_va_sub = train_df.loc[in_va_mask]
        in_tr_h, in_tr_ev, _ = _apply_censoring(in_tr_sub["created_utc"], in_tr_sub["closed_utc"], t8_utc)
        in_va_h, in_va_ev, _ = _apply_censoring(in_va_sub["created_utc"], in_va_sub["closed_utc"], t10_utc)
        if np.any(in_tr_ev):
            for l2 in l2_grid:
                fit_in = fit_censored_lognormal_aft(X_tr_aft[in_tr_mask], in_tr_h, in_tr_ev, l2_penalty=l2)
                mu_v, sig_v, ok_v = safe_predict_censored_aft(fit_in, X_tr_aft[in_va_mask])
                if not ok_v:
                    continue
                v_lpd, _ = censored_lognormal_lpd_from_draws(
                    in_va_h, in_va_ev, mu_v[None, :], np.array([sig_v], dtype=np.float64)
                )
                if math.isfinite(v_lpd) and v_lpd > best_val_lpd:
                    best_val_lpd = v_lpd
                    best_l2 = l2
    if best_l2 is None:
        best_l2 = float(max(l2_grid))

    fit_full = fit_censored_lognormal_aft(
        X_tr_aft,
        train_df["observed_hours"].to_numpy(dtype=np.float64),
        train_df["event_observed"].to_numpy(dtype=bool),
        l2_penalty=best_l2,
    )
    mu_dom, sig_dom, dom_ok = safe_predict_censored_aft(fit_full, X_te_aft)
    if dom_ok:
        _, dom_lpd_obs = censored_lognormal_lpd_from_draws(
            t_te, ev_te, mu_dom[None, :], np.array([sig_dom], dtype=np.float64)
        )
    else:
        dom_lpd_obs = np.full(len(t_te), math.nan, dtype=np.float64)

    return {
        "summary_lpd_obs": sum_lpd_obs,
        "domain_lpd_obs": dom_lpd_obs,
        "summary_converged": bool(np.all(np.isfinite(sum_lpd_obs))),
        "domain_converged": bool(dom_ok and np.all(np.isfinite(dom_lpd_obs))),
        "selected_l2": float(best_l2),
        "aft_sigma": float(sig_dom) if dom_ok else None,
        "n_aft_features": int(X_tr_aft.shape[1]),
    }


def _to_duration_agent_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build duration-only agent DataFrame (cleanly omits `score_binarized`)."""
    obs_h = df["observed_hours"].to_numpy(dtype=np.float64)
    ev = df["event_observed"].to_numpy(dtype=bool)
    return pd.DataFrame(
        {
            "model": df["borough"].astype(str),
            "scaffold": df["agency"].astype(str),
            "suite": "nyc_311",
            "task_family": "municipal_311",
            "task_id": df["complaint_type"].astype(str),
            "human_minutes": 1.0,
            "compute_value": obs_h,
            "compute_cap": np.where(ev, np.inf, obs_h),
            "is_right_censored": ~ev,
        }
    )


def evaluate_u6_dataset(
    raw_df: pd.DataFrame,
    *,
    t0_local: str = U6_T0_LOCAL,
    t8_local: str = U6_T8_LOCAL,
    t10_local: str = U6_T10_LOCAL,
    t12_local: str = U6_T12_LOCAL,
    t_end_local: str = U6_TEND_LOCAL,
    snapshot_utc: str | None = None,
    primary_margin_nats: float = U6_PRIMARY_MARGIN_NATS,
    sensitivity_margin_nats: float = U6_SENSITIVITY_MARGIN_NATS,
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run U6 NYC 311 administrative-closure duration v0.2 contract pipeline."""
    tr_df, te_df, clean_meta = clean_and_split_u6_df(
        raw_df,
        t0_local=t0_local,
        t8_local=t8_local,
        t10_local=t10_local,
        t12_local=t12_local,
        t_end_local=t_end_local,
        snapshot_utc=snapshot_utc,
    )
    X_tr_dur = build_u6_dur_covariates(tr_df)
    X_te_dur = build_u6_dur_covariates(te_df)
    t_te = te_df["observed_hours"].to_numpy(dtype=np.float64)
    ev_te = te_df["event_observed"].to_numpy(dtype=bool)

    base = fit_u6_baselines(tr_df, te_df, X_tr_dur, X_te_dur, t8_local=t8_local, t10_local=t10_local)
    sum_ok = bool(base["summary_converged"])
    dom_ok = bool(base["domain_converged"])
    sum_lpd_obs = base["summary_lpd_obs"]
    dom_lpd_obs = base["domain_lpd_obs"]
    mean_sum: float | None = float(sum_lpd_obs.mean()) if sum_ok else None
    mean_dom: float | None = float(dom_lpd_obs.mean()) if dom_ok else None

    cfg = AgentMidasConfig(
        include_accuracy_submodel=False,
        include_compute_submodel=True,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
        include_covariates=False,
        include_dur_covariates=True,
        dur_cov_prior_sd=1.0,
    )
    tr_design = build_agent_design(
        _to_duration_agent_df(tr_df),
        drop_fatal_errors=False,
        require_accuracy=False,
        X_dur_cov=X_tr_dur,
        dur_cov_names=U6_DUR_COV_NAMES,
    )
    fit_worker = partial(sample_agent_midas_worker, tr_design, cfg, 0)
    status, idata, retry_logs = run_with_convergence_retry(
        fit_worker, U6_HEADLINE_VARS, attempts=attempts, enforce_hard_deadline=enforce_hard_deadline
    )

    sens_05_vs_sum: str = "UNAVAILABLE"
    sens_05_vs_dom: str = "UNAVAILABLE"
    status_excl_sensitivity: dict[str, Any] | None = None
    if idata is not None:
        mu_draws, sig_draws = predict_agent_duration_draws(
            idata,
            tr_design,
            _to_duration_agent_df(te_df),
            X_dur_cov_test=X_te_dur,
            include_scaffold_effects=True,
            include_suite_effects=False,
            include_task_family_effects=False,
            include_task_effects=True,
            include_horizon_term=False,
            seed=bootstrap_seed,
        )
        mean_mid_v, mid_lpd_obs = censored_lognormal_lpd_from_draws(t_te, ev_te, mu_draws, sig_draws)
        mean_mid: float | None = float(mean_mid_v)
        day_clusters = te_df["created_local_date"].astype(str).tolist()
        boot_sum: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                day_clusters, sum_lpd_obs, mid_lpd_obs, higher_is_better=True, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if sum_ok
            else None
        )
        boot_dom: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                day_clusters, dom_lpd_obs, mid_lpd_obs, higher_is_better=True, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if dom_ok
            else None
        )
        if status == "VALID_CONVERGED":
            sens_05_vs_sum = (
                classify_continuous_lpd_diff(mean_sum, mean_mid, sensitivity_margin_nats)
                if mean_sum is not None
                else "INVALID_BASELINE"
            )
            sens_05_vs_dom = (
                classify_continuous_lpd_diff(mean_dom, mean_mid, sensitivity_margin_nats)
                if mean_dom is not None
                else "INVALID_BASELINE"
            )
        # Non-cancelled/pending/assigned status sensitivity slice (diagnostic only)
        m_std_status = ~te_df["status"].str.upper().isin(["CANCELLED", "PENDING", "ASSIGNED"])
        if np.any(m_std_status):
            status_excl_sensitivity = {
                "n_retained_test": int(m_std_status.sum()),
                "n_excluded_test": int((~m_std_status).sum()),
                "midas_lpd_mean": float(mid_lpd_obs[m_std_status].mean()),
                "summary_lpd_mean": float(sum_lpd_obs[m_std_status].mean()) if sum_ok else None,
                "domain_lpd_mean": float(dom_lpd_obs[m_std_status].mean()) if dom_ok else None,
            }
    else:
        mean_mid = None
        boot_sum = boot_dom = None

    scorecard = evaluate_domain_scorecard(
        domain_id="U6",
        execution_status=status,
        score_family="censored_lpd",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum if (sum_ok and mean_sum is not None) else math.nan,
        domain_baseline_score=mean_dom if (dom_ok and mean_dom is not None) else math.nan,
        margin_nats=primary_margin_nats,
        diagnostics={
            "clean_meta": clean_meta,
            "summary_converged": sum_ok,
            "domain_converged": dom_ok,
            "selected_l2": base["selected_l2"],
            "aft_sigma": base["aft_sigma"],
        },
        ranking_sensitivity={
            "observable": "administrative_closure_duration_hours",
            "margin_convention_note": (
                f"Descriptive study convention ({primary_margin_nats:.2f} nats primary, "
                f"{sensitivity_margin_nats:.2f} nats sensitivity), NOT an external operational minimum."
            ),
            "sensitivity_0_05_nats_vs_summary": sens_05_vs_sum,
            "sensitivity_0_05_nats_vs_domain": sens_05_vs_dom,
            "status_exclusion_sensitivity": status_excl_sensitivity,
        },
    )
    return {
        "domain_id": "U6",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "primary_margin_nats": float(primary_margin_nats),
        "sensitivity_margin_nats": float(sensitivity_margin_nats),
        "sensitivity_0_05_vs_summary_band": sens_05_vs_sum,
        "sensitivity_0_05_vs_domain_band": sens_05_vs_dom,
        "summary_converged": sum_ok,
        "domain_converged": dom_ok,
        "summary_lpd_mean": mean_sum,
        "domain_lpd_mean": mean_dom,
        "midas_lpd_mean": mean_mid,
        "delta_lpd_vs_summary": (mean_mid - mean_sum) if (mean_mid is not None and mean_sum is not None) else None,
        "delta_lpd_vs_domain": (mean_mid - mean_dom) if (mean_mid is not None and mean_dom is not None) else None,
        "selected_l2": base["selected_l2"],
        "aft_sigma": base["aft_sigma"],
        "bootstrap_vs_summary": boot_sum,
        "bootstrap_vs_domain": boot_dom,
        "status_exclusion_sensitivity": status_excl_sensitivity,
        "retry_logs": retry_logs,
        "clean_meta": clean_meta,
        "observable_boundary": (
            "administrative closure duration (closed_date - created_date); "
            "does not claim physical or substantive issue resolution"
        ),
    }
