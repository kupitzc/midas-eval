"""Stage 4 v0.3 Exploratory Retrospective Demonstrations on Pinned Q8, U8, and U6 Snapshots.

BOUNDARY DISCLOSURE:
    Strictly separate, post-DAIRA-20 exploratory v0.3 demonstrations. Does NOT reopen,
    overwrite, or alter any locked DAIRA-20 confirmatory outcome or result JSON.
    Reuses exact frozen DAIRA-20 splits, matched features, and paired cluster bootstraps,
    enforcing pinned raw-input SHA-256 verification BEFORE parsing any CSV and suppressing
    headline scores/intervals whenever a model's final MCMC attempt fails the declared
    convergence gate (max_rhat <= 1.02, min_ess_bulk >= 200, min_ess_tail >= 200, div == 0).

Demos:
    1. Q8 Australian Rain (49 stations, 109.4k -> 32.8k, dense seen-station regime):
       Nested 5-block date-blocked retrospective cross-fitting inside the pre-cutoff training
       window (with 1-day buffer, fold-local imputation/scaling, and fold-internal tuning;
       strictly separate future outer test) + hierarchical station residual alpha_station,
       compared against HistGBDT(X only) and HistGBDT(X + station) via paired 7-day block CIs.
    2. U8 NYC DOHMH Restaurant Grading (16,086 train CAMIS, 64.7% seen / 35.3% unseen):
       Nested 5-block date-blocked retrospective cross-fitting inside the pre-cutoff training
       window (strictly separate future outer test) + GH-marginalized hierarchical CAMIS
       residual alpha_camis (with K=15/31/63 real-data node refinement), compared against
       Summary, Sparse L2, HistGBDT(X only), and HistGBDT(X + TE CAMIS) via paired
       CAMIS-clustered bootstrap sliced by training-only support buckets (0, 1, 2+).
    3. U6 NYC 311 Administrative-Closure Duration (29.8k -> 6.3k, 1,348 train right-censored):
       (3A, UNCHANGED PRIORS) Exact lossless (n, mean_z, sse_z) uncensored compression vs
       row-level explicit vs hybrid closed-form + conjugate-centered GH marginalization (with
       matched unseen-agency prior draws, survival-weighted marginalized test lpd recovery,
       and K=15/31/63 real-data node refinement). Failed fits are preserved as diagnostics
       and excluded from headline scores and predictive-parity intervals.
       (3B, SEPARATE PRIOR ABLATION) Small-M (M=6 boroughs) sigma_psi ~ HalfNormal(0.5) check.

Saves structured receipts to ``docs/v03_results/stage4_retrospective_demos.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.preprocessing import TargetEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts" / "daira20") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "daira20"))

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model
from midas_eval.models.marginalization import (
    compress_uncensored_lognormal_cells,
    gh_binary_intercept_marginal_logp_numpy,
    gh_binary_intercept_marginal_logp_pytensor,
    gh_censored_normal_intercept_marginal_logp_pytensor,
    predict_censored_normal_group_marginal_lpd,
    predict_gh_binary_posterior_probs,
)
from midas_eval.models.residual_stacking import (
    binary_brier,
    binary_nll,
    clip_logit,
    fit_and_predict_residual_stacking,
)
from scripts.daira20.common import (
    FROZEN_BOOTSTRAP_REPS,
    FROZEN_BOOTSTRAP_SEED,
    binary_nll_per_obs,
    censored_lognormal_lpd_from_draws,
    paired_cluster_bootstrap_diff,
    predict_agent_duration_draws,
)
from scripts.daira20.covariates import fit_covariate_preprocessor, transform_covariates
from scripts.daira20.run_q8_rain import Q8_FEATURE_SPECS, clean_rain_df, split_rain_chronological
from scripts.daira20.run_u6_311 import (
    U6_DUR_COV_NAMES,
    U6_HEADLINE_VARS,
    build_u6_dur_covariates,
    clean_and_split_u6_df,
)
from scripts.daira20.run_u8_restaurants import (
    clean_u8_restaurants_df,
    fit_u8_baselines,
    make_u8_chronological_split,
)

RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
OUT_PATH = REPO_ROOT / "docs" / "v03_results" / "stage4_retrospective_demos.json"

HGBDT_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 4, "learning_rate": 0.05, "max_iter": 180, "min_samples_leaf": 30, "l2_regularization": 1.0},
    {"max_depth": 6, "learning_rate": 0.05, "max_iter": 250, "min_samples_leaf": 30, "l2_regularization": 2.0},
    {"max_depth": 8, "learning_rate": 0.05, "max_iter": 250, "min_samples_leaf": 50, "l2_regularization": 5.0},
)


PINNED_RAW_SHA256: dict[str, str] = {
    "Q8": "573fd715cd69fcacc4df32024d823b450ae3edaae7e8ff2eeb623adbed424014",
    "U8": "44b1086f709ca6875237a62ac05be2884fdbb7c2a87e7e820be116d51d8de1a2",
    "U6": "b7b9b52a13be1e48b6f260476cef67a12870e27c23a5ee792c7fec03992db829",
}
HEADLINE_VALID = "VALID_HEADLINE"
HEADLINE_EXCLUDED_FAILED = "EXCLUDED_FAILED_CONVERGENCE_GATE"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_sha256(path: Path, expected_sha256: str, *, label: str = "") -> str:
    """Verify file SHA-256 against pinned digest BEFORE parsing; raises ValueError on mismatch."""
    actual = _sha256_file(path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        tag = f" ({label})" if label else ""
        raise ValueError(
            f"Pinned raw input SHA-256 mismatch{tag} for {path.name}: "
            f"expected {expected}, got {actual}. Refusing to parse unverified input."
        )
    return actual


def gate_headline_score(validity_pass: bool, score: float | None) -> tuple[str, float | None]:
    """Suppress headline score when a model's final MCMC attempt fails the convergence gate."""
    if not validity_pass:
        return HEADLINE_EXCLUDED_FAILED, None
    return HEADLINE_VALID, (None if score is None else float(score))


def gate_headline_comparison(
    base_valid: bool,
    cand_valid: bool,
    compute_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any] | None:
    """Emit paired headline comparison ONLY when both compared fits passed the convergence gate."""
    if not (base_valid and cand_valid):
        return None
    return compute_fn()


def build_u6_hybrid_fixed_mu_draws(
    idata: az.InferenceData,
    design_tr: Any,
    te_agent_df: pd.DataFrame,
    X_te: np.ndarray,
    draw_idx: np.ndarray,
    *,
    seed: int = 20261207,
) -> np.ndarray:
    """Build non-task test mu draws using the exact explicit unseen-entity prior integration rule.

    Delegates to ``predict_agent_duration_draws(..., include_task_effects=False)`` so any unseen
    agency (``beta_tok_scaffold``) or borough (``psi``) draws from its hierarchical prior identically
    to the explicit predictor rather than substituting zero.
    """
    mu_fixed_all, _sig_all = predict_agent_duration_draws(
        idata,
        design_tr,
        te_agent_df,
        X_dur_cov_test=X_te,
        include_scaffold_effects=True,
        include_task_effects=False,
        seed=seed,
    )
    return np.asarray(mu_fixed_all[draw_idx], dtype=np.float64)


def _check_strict_gate(idata: az.InferenceData, var_names: list[str]) -> dict[str, Any]:
    """Full declared validity gate: max_rhat <= 1.02, min_ess_bulk >= 200, min_ess_tail >= 200, div == 0."""
    summ = az.summary(idata, var_names=var_names)
    rh = summ["r_hat"].to_numpy(dtype=float)
    eb = summ["ess_bulk"].to_numpy(dtype=float)
    et = summ["ess_tail"].to_numpy(dtype=float)
    finite_ok = bool(np.all(np.isfinite(rh)) and np.all(np.isfinite(eb)) and np.all(np.isfinite(et)))
    max_rhat = float(np.nanmax(rh))
    min_ess_bulk = float(np.nanmin(eb))
    min_ess_tail = float(np.nanmin(et))
    divergences = int(np.asarray(idata.sample_stats["diverging"].values).sum())
    validity_pass = bool(
        finite_ok and max_rhat <= 1.02 and min_ess_bulk >= 200.0 and min_ess_tail >= 200.0 and divergences == 0
    )
    return {
        "max_rhat": round(max_rhat, 5),
        "min_ess_bulk": round(min_ess_bulk, 1),
        "min_ess_tail": round(min_ess_tail, 1),
        "divergences": divergences,
        "validity_pass": validity_pass,
    }


def _sample_nutpie_with_retry(
    model: pm.Model,
    var_names: list[str],
    *,
    seed_a1: int = 20261207,
    seed_a2: int = 20261208,
) -> tuple[az.InferenceData, dict[str, Any]]:
    """Finite 2-attempt convergence-only retry schedule (Attempt 1: 1000/1000 ta=0.90; Attempt 2: 1500/1000 ta=0.95)."""
    import nutpie

    attempts: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    compiled = nutpie.compile_pymc_model(model)
    t_compile = time.perf_counter() - t0

    schedules = [
        (1, 1000, 1000, 0.90, seed_a1),
        (2, 1500, 1000, 0.95, seed_a2),
    ]
    final_idata: az.InferenceData | None = None
    final_diag: dict[str, Any] = {}
    for att_idx, tune, draws, ta, seed in schedules:
        t1 = time.perf_counter()
        idata = nutpie.sample(
            compiled, draws=draws, tune=tune, chains=4, target_accept=ta, seed=seed, progress_bar=False
        )
        t_samp = time.perf_counter() - t1
        diag = _check_strict_gate(idata, var_names)
        tot = t_compile + t_samp
        rec = {
            "attempt": att_idx,
            "tune": tune,
            "draws": draws,
            "target_accept": ta,
            "compile_sec": round(t_compile, 3),
            "sample_sec": round(t_samp, 3),
            "total_sec": round(tot, 3),
            "ess_per_sec_total": round(float(diag["min_ess_bulk"] / max(tot, 1e-9)), 2),
            **diag,
        }
        attempts.append(rec)
        final_idata = idata
        final_diag = rec
        if diag["validity_pass"]:
            break
    assert final_idata is not None
    return final_idata, {**final_diag, "n_attempts": len(attempts), "attempts": attempts}


def _tune_hgbdt_chronological(
    X: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    *,
    categorical_features: list[int] | None = None,
    buffer_days: int = 0,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Tune HistGBDT strictly inside a partition using its trailing 20% unique dates as inner val."""
    u_dates = np.sort(np.unique(dates))
    cut = u_dates[max(1, int(0.80 * len(u_dates)) - 1)]
    if buffer_days > 0:
        tr_cut = cut - np.timedelta64(buffer_days, "D")
        tr_m = dates <= tr_cut
    else:
        tr_m = dates <= cut
    va_m = dates > cut
    if int(tr_m.sum()) < 50 or int(va_m.sum()) < 20:
        return dict(HGBDT_GRID[0])

    best_ll = float("inf")
    best_cfg = dict(HGBDT_GRID[0])
    for cfg in HGBDT_GRID:
        clf = HistGradientBoostingClassifier(
            categorical_features=categorical_features, random_state=seed, **cfg
        )
        clf.fit(X[tr_m], y[tr_m])
        p_va = np.clip(clf.predict_proba(X[va_m])[:, 1], 1e-6, 1.0 - 1e-6)
        ll = float(log_loss(y[va_m], p_va, labels=[0, 1]))
        if ll < best_ll:
            best_ll = ll
            best_cfg = dict(cfg)
    return best_cfg


def _paired_rel_ci(loss_base: np.ndarray, loss_cand: np.ndarray, cluster_ids: np.ndarray) -> dict[str, float]:
    res = paired_cluster_bootstrap_diff(
        cluster_ids,
        loss_base,
        loss_cand,
        higher_is_better=False,
        n_boot=FROZEN_BOOTSTRAP_REPS,
        seed=FROZEN_BOOTSTRAP_SEED,
    )
    return {
        "rel_gain_pct": round(100.0 * float(res["rel_gain_point"]), 3),
        "rel_gain_ci95_lo_pct": round(100.0 * float(res["rel_gain_ci95_lo"]), 3),
        "rel_gain_ci95_hi_pct": round(100.0 * float(res["rel_gain_ci95_hi"]), 3),
        "diff_cand_minus_base": round(float(res["diff_midas_minus_base"]), 5),
        "diff_ci95_lo": round(float(res["diff_ci95_lo"]), 5),
        "diff_ci95_hi": round(float(res["diff_ci95_hi"]), 5),
    }


# =============================================================================
# DEMO 1: Q8 Australian Rain — Dense Seen-Station Chronological Residual Stacking
# =============================================================================
def run_demo_q8_rain() -> dict[str, Any]:
    print("\n=== [Stage 4 Demo 1] Q8 Australian Rain (Nested Date-Blocked Retrospective Residual Stacking) ===", flush=True)
    csv_path = RAW_ROOT / "Q8_rain" / "weatherAUS.csv"
    sha = verify_pinned_sha256(csv_path, PINNED_RAW_SHA256["Q8"], label="Q8")
    raw = pd.read_csv(csv_path)
    clean_df, _clean_meta = clean_rain_df(raw)
    tr_df, te_df, split_meta = split_rain_chronological(clean_df)

    # Exact DAIRA-20 12-column weather covariates + quarter (X only) and + Location (station ID)
    q_vocab = {q: i for i, q in enumerate(sorted(tr_df["quarter"].unique()))}
    s_vocab = {s: i for i, s in enumerate(sorted(tr_df["Location"].unique()))}
    q_tr = tr_df["quarter"].map(q_vocab).to_numpy(dtype=np.float64)
    q_te = te_df["quarter"].map(q_vocab).to_numpy(dtype=np.float64)
    s_tr = tr_df["Location"].map(s_vocab).to_numpy(dtype=np.int64)
    s_te = te_df["Location"].map(s_vocab).to_numpy(dtype=np.int64)
    y_tr = tr_df["score_binarized"].to_numpy(dtype=np.int64)
    y_te = te_df["score_binarized"].to_numpy(dtype=np.int64)
    d_tr = tr_df["Date_dt"].to_numpy()

    # Nested 5-block date-blocked cross-fitting inside pre-cutoff training window with:
    # - 1-day observability buffer on both sides of each held-out block
    # - strictly fold-local imputation/scaling (preprocessor fit ONLY on tr_m)
    # - fold-internal hyperparameter selection
    u_dates = np.sort(np.unique(d_tr))
    blocks = np.array_split(u_dates, 5)
    oof_p_x = np.empty(len(y_tr), dtype=np.float64)
    for bi, blk_dates in enumerate(blocks):
        d_lo, d_hi = blk_dates[0], blk_dates[-1]
        va_m = (d_tr >= d_lo) & (d_tr <= d_hi)
        tr_m = (d_tr <= (d_lo - np.timedelta64(1, "D"))) | (d_tr >= (d_hi + np.timedelta64(1, "D")))
        prep_b = fit_covariate_preprocessor(tr_df.iloc[tr_m], Q8_FEATURE_SPECS)
        X_b_tr = np.column_stack([transform_covariates(tr_df.iloc[tr_m], prep_b), q_tr[tr_m]])
        X_b_va = np.column_stack([transform_covariates(tr_df.iloc[va_m], prep_b), q_tr[va_m]])
        cfg_b = _tune_hgbdt_chronological(
            X_b_tr, y_tr[tr_m], d_tr[tr_m], categorical_features=[12], buffer_days=1, seed=20261207 + bi
        )
        clf_b = HistGradientBoostingClassifier(categorical_features=[12], random_state=20261207 + bi, **cfg_b)
        clf_b.fit(X_b_tr, y_tr[tr_m])
        oof_p_x[va_m] = clf_b.predict_proba(X_b_va)[:, 1]

    # Full-train preprocessor + HGBDT(X only) and HGBDT(X + station) for strictly separate future outer test
    prep = fit_covariate_preprocessor(tr_df, Q8_FEATURE_SPECS)
    X_tr_12 = transform_covariates(tr_df, prep)
    X_te_12 = transform_covariates(te_df, prep)
    X_tr_x = np.column_stack([X_tr_12, q_tr])
    X_te_x = np.column_stack([X_te_12, q_te])
    X_tr_xs = np.column_stack([X_tr_12, q_tr, s_tr.astype(np.float64)])
    X_te_xs = np.column_stack([X_te_12, q_te, s_te.astype(np.float64)])

    cfg_x = _tune_hgbdt_chronological(X_tr_x, y_tr, d_tr, categorical_features=[12], buffer_days=1, seed=20261207)
    clf_x = HistGradientBoostingClassifier(categorical_features=[12], random_state=20261207, **cfg_x)
    clf_x.fit(X_tr_x, y_tr)
    p_te_gbdt_x = clf_x.predict_proba(X_te_x)[:, 1]

    cfg_xs = _tune_hgbdt_chronological(X_tr_xs, y_tr, d_tr, categorical_features=[12, 13], buffer_days=1, seed=20261207)
    clf_xs = HistGradientBoostingClassifier(categorical_features=[12, 13], random_state=20261207, **cfg_xs)
    clf_xs.fit(X_tr_xs, y_tr)
    p_te_gbdt_xs = clf_xs.predict_proba(X_te_xs)[:, 1]

    # Stacked v0.3: cross-fitted HGBDT(X) logit offset + hierarchical station residual alpha_station
    oof_off = clip_logit(oof_p_x, eps=1e-5)
    te_off = clip_logit(p_te_gbdt_x, eps=1e-5)
    n_stations = len(s_vocab)
    # Dense seen stations (~2,200 obs/station) -> centered alpha avoids non-centered dense-group ridge
    fit_st = fit_and_predict_residual_stacking(
        y_tr,
        s_tr,
        n_stations,
        oof_off,
        s_te,
        te_off,
        marginalize_groups=False,
        centered_groups=True,
        draws=1000,
        tune=1000,
        chains=4,
        target_accept=0.90,
        seed=20261207,
    )
    if not fit_st.validity_pass:
        fit_st = fit_and_predict_residual_stacking(
            y_tr,
            s_tr,
            n_stations,
            oof_off,
            s_te,
            te_off,
            marginalize_groups=False,
            centered_groups=True,
            draws=1000,
            tune=1500,
            chains=4,
            target_accept=0.95,
            seed=20261208,
        )

    # Exact DAIRA-20 7-day all-station calendar block bootstrap (strictly gated on validity_pass)
    t_min = te_df["Date_dt"].min()
    block_ids = ((te_df["Date_dt"] - t_min).dt.days // 7).to_numpy(dtype=np.int64)
    loss_gx = binary_nll_per_obs(y_te, p_te_gbdt_x)
    loss_gxs = binary_nll_per_obs(y_te, p_te_gbdt_xs)
    nll_gx = binary_nll(y_te, p_te_gbdt_x)
    nll_gxs = binary_nll(y_te, p_te_gbdt_xs)

    st_status, gated_nll_st = gate_headline_score(
        fit_st.validity_pass, binary_nll(y_te, fit_st.test_probs) if fit_st.validity_pass else None
    )
    _, gated_brier_st = gate_headline_score(
        fit_st.validity_pass, binary_brier(y_te, fit_st.test_probs) if fit_st.validity_pass else None
    )
    loss_st = binary_nll_per_obs(y_te, fit_st.test_probs) if fit_st.validity_pass else None
    ci_vs_gx = gate_headline_comparison(
        True, fit_st.validity_pass, lambda: _paired_rel_ci(loss_gx, loss_st, block_ids)  # type: ignore[arg-type]
    )
    ci_vs_gxs = gate_headline_comparison(
        True, fit_st.validity_pass, lambda: _paired_rel_ci(loss_gxs, loss_st, block_ids)  # type: ignore[arg-type]
    )

    if fit_st.validity_pass and gated_nll_st is not None and ci_vs_gx is not None and ci_vs_gxs is not None:
        print(
            f"  [Q8] GBDT(X)={nll_gx:.4f} | GBDT(X+Stn)={nll_gxs:.4f} | STACK={gated_nll_st:.4f} "
            f"| vs GBDT(X): {ci_vs_gx['rel_gain_pct']:+.2f}% [{ci_vs_gx['rel_gain_ci95_lo_pct']:+.2f}%, {ci_vs_gx['rel_gain_ci95_hi_pct']:+.2f}%] "
            f"| vs GBDT(X+Stn): {ci_vs_gxs['rel_gain_pct']:+.2f}% [{ci_vs_gxs['rel_gain_ci95_lo_pct']:+.2f}%, {ci_vs_gxs['rel_gain_ci95_hi_pct']:+.2f}%] "
            f"| sigma_alpha={fit_st.sigma_alpha_mean:.3f} Rhat={fit_st.max_rhat:.4f} ESS={fit_st.min_ess_bulk:.0f}/{fit_st.min_ess_tail:.0f} div={fit_st.divergences} pass={fit_st.validity_pass}",
            flush=True,
        )
    else:
        print(
            f"  [Q8] STACK EXCLUDED FROM HEADLINE ({st_status}): "
            f"Rhat={fit_st.max_rhat:.4f} ESS={fit_st.min_ess_bulk:.0f}/{fit_st.min_ess_tail:.0f} div={fit_st.divergences}",
            flush=True,
        )
    return {
        "domain": "Q8_australian_rain",
        "regime": "dense_seen_stations",
        "cross_fitting_design": "nested_date_blocked_in_train_fold_local_preprocessing_future_outer_test",
        "source_sha256_verified_at_consumption": sha,
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "n_stations": n_stations,
        "median_train_days_per_station": int(np.median(np.bincount(s_tr, minlength=n_stations))),
        "daira20_midas_v02_reference_nll": 0.3672,
        "models": {
            "gbdt_x_only": {"nll": round(nll_gx, 5), "brier": round(binary_brier(y_te, p_te_gbdt_x), 5)},
            "gbdt_x_station": {"nll": round(nll_gxs, 5), "brier": round(binary_brier(y_te, p_te_gbdt_xs), 5)},
            "stacked_v03": {
                "headline_status": st_status,
                "nll": None if gated_nll_st is None else round(gated_nll_st, 5),
                "brier": None if gated_brier_st is None else round(gated_brier_st, 5),
                "sigma_alpha_mean": round(fit_st.sigma_alpha_mean, 4),
                "sigma_alpha_sd": round(fit_st.sigma_alpha_sd, 4),
                "mu_res_mean": round(fit_st.mu_res_mean, 4),
                "compile_and_sample_sec": round(fit_st.compile_and_sample_sec, 2),
                "max_rhat": round(fit_st.max_rhat, 5),
                "min_ess_bulk": round(fit_st.min_ess_bulk, 1),
                "min_ess_tail": round(fit_st.min_ess_tail, 1),
                "divergences": fit_st.divergences,
                "validity_pass": fit_st.validity_pass,
            },
        },
        "paired_7day_block_ci_stacked_vs_gbdt_x": ci_vs_gx,
        "paired_7day_block_ci_stacked_vs_gbdt_x_station": ci_vs_gxs,
        "split_meta": split_meta,
    }


# =============================================================================
# DEMO 2: U8 NYC DOHMH Restaurant Grading — Sparse 18k-CAMIS Unseen vs Known
# =============================================================================
def run_demo_u8_restaurants() -> dict[str, Any]:
    print("\n=== [Stage 4 Demo 2] U8 NYC DOHMH Restaurants (Nested Date-Blocked Sparse/Unseen Residual Stacking) ===", flush=True)
    snap_path = RAW_ROOT / "U8_restaurants" / "dohmh_43nn_pn8j_2024_2025.csv"
    sha = verify_pinned_sha256(snap_path, PINNED_RAW_SHA256["U8"], label="U8")
    raw = pd.read_csv(snap_path, low_memory=False)
    graded_df, all_dedup_df, _clean_meta = clean_u8_restaurants_df(raw)
    tr_df, te_df, split_meta = make_u8_chronological_split(graded_df, all_dedup_df)

    # Exact DAIRA-20 Summary & Sparse L2 baselines
    base = fit_u8_baselines(tr_df, te_df)
    p_te_sum = base["p_summary"]
    p_te_l2 = base["p_domain"]

    # Matched non-CAMIS features ONLY: boro, stage, cuisine_description (zero forbidden columns!)
    boro_vocab = {k: i for i, k in enumerate(sorted(tr_df["boro"].unique()))}
    stage_vocab = {k: i for i, k in enumerate(sorted(tr_df["stage"].unique()))}
    cuis_vocab = {k: i for i, k in enumerate(sorted(tr_df["cuisine_description"].unique()))}
    camis_vocab = {k: i for i, k in enumerate(sorted(tr_df["camis"].unique()))}

    def _encode_u8_x(df: pd.DataFrame) -> np.ndarray:
        b = df["boro"].map(boro_vocab).fillna(-1).to_numpy(dtype=np.float64)
        st = df["stage"].map(stage_vocab).fillna(-1).to_numpy(dtype=np.float64)
        cu = df["cuisine_description"].map(cuis_vocab).fillna(-1).to_numpy(dtype=np.float64)
        return np.column_stack([b, st, cu])

    X_tr_x = _encode_u8_x(tr_df)
    X_te_x = _encode_u8_x(te_df)
    y_tr = tr_df["score_binarized"].to_numpy(dtype=np.int64)
    y_te = te_df["score_binarized"].to_numpy(dtype=np.int64)
    c_tr = tr_df["camis"].map(camis_vocab).to_numpy(dtype=np.int64)
    c_te = te_df["camis"].map(camis_vocab).fillna(-1).to_numpy(dtype=np.int64)
    d_tr = tr_df["inspection_date"].to_numpy()
    n_camis_tr = len(camis_vocab)
    tr_counts = np.bincount(c_tr, minlength=n_camis_tr)
    max_n_camis = int(tr_counts.max())

    # Strictly nested 5-block chronological cross-fitting on training dates (zero peek at val block)
    u_dates = np.sort(np.unique(d_tr))
    blocks = np.array_split(u_dates, 5)
    oof_p_x = np.empty(len(y_tr), dtype=np.float64)
    for bi, blk_dates in enumerate(blocks):
        d_lo, d_hi = blk_dates[0], blk_dates[-1]
        va_m = (d_tr >= d_lo) & (d_tr <= d_hi)
        tr_m = ~va_m
        cfg_b = _tune_hgbdt_chronological(
            X_tr_x[tr_m], y_tr[tr_m], d_tr[tr_m], categorical_features=[0, 1, 2], seed=20261207 + bi
        )
        clf_b = HistGradientBoostingClassifier(categorical_features=[0, 1, 2], random_state=20261207 + bi, **cfg_b)
        clf_b.fit(X_tr_x[tr_m], y_tr[tr_m])
        oof_p_x[va_m] = clf_b.predict_proba(X_tr_x[va_m])[:, 1]

    # Full-train HistGBDT(X only)
    cfg_x = _tune_hgbdt_chronological(X_tr_x, y_tr, d_tr, categorical_features=[0, 1, 2], seed=20261207)
    clf_x = HistGradientBoostingClassifier(categorical_features=[0, 1, 2], random_state=20261207, **cfg_x)
    clf_x.fit(X_tr_x, y_tr)
    p_te_gbdt_x = clf_x.predict_proba(X_te_x)[:, 1]

    # Full-train HistGBDT(X + TargetEncoded CAMIS) tuned strictly chronologically inside training
    u_tr_d = np.sort(np.unique(d_tr))
    inner_cut = u_tr_d[int(0.80 * len(u_tr_d)) - 1]
    in_tr = d_tr <= inner_cut
    in_va = d_tr > inner_cut
    te_in = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=20261207)
    X_in_tr = np.column_stack([X_tr_x[in_tr], te_in.fit_transform(c_tr[in_tr].reshape(-1, 1), y_tr[in_tr])])
    X_in_va = np.column_stack([X_tr_x[in_va], te_in.transform(c_tr[in_va].reshape(-1, 1))])
    best_ll_te, best_cfg_te = float("inf"), dict(HGBDT_GRID[0])
    for cfg in HGBDT_GRID:
        clf = HistGradientBoostingClassifier(categorical_features=[0, 1, 2], random_state=20261207, **cfg)
        clf.fit(X_in_tr, y_tr[in_tr])
        ll = float(log_loss(y_tr[in_va], np.clip(clf.predict_proba(X_in_va)[:, 1], 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        if ll < best_ll_te:
            best_ll_te, best_cfg_te = ll, dict(cfg)
    te_full = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=20261207)
    X_tr_te = np.column_stack([X_tr_x, te_full.fit_transform(c_tr.reshape(-1, 1), y_tr)])
    X_te_te = np.column_stack([X_te_x, te_full.transform(c_te.reshape(-1, 1))])
    clf_te = HistGradientBoostingClassifier(categorical_features=[0, 1, 2], random_state=20261207, **best_cfg_te)
    clf_te.fit(X_tr_te, y_tr)
    p_te_gbdt_te = clf_te.predict_proba(X_te_te)[:, 1]

    # Stacked v0.3: 2-parameter GH-marginalized (mu_res, sigma_alpha) across ~14.5k CAMIS!
    # Check K=15 vs K=31 node refinement directly on U8 data!
    oof_off = clip_logit(oof_p_x, eps=1e-5)
    te_off = clip_logit(p_te_gbdt_x, eps=1e-5)

    with pm.Model() as m_u8_st:
        mu_res = pm.Normal("mu_res", mu=0.0, sigma=1.0)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1.5)
        pm.Potential(
            "y_obs_gh",
            gh_binary_intercept_marginal_logp_pytensor(
                y_obs=y_tr,
                eta_obs=pt.as_tensor_variable(oof_off) + mu_res,
                group_idx=c_tr,
                n_groups=n_camis_tr,
                sigma_b=sigma_alpha,
                n_nodes=31,
            ),
        )
    idata_st, diag_st = _sample_nutpie_with_retry(m_u8_st, ["mu_res", "sigma_alpha"])
    mu_s = np.asarray(idata_st.posterior["mu_res"].values, dtype=np.float64).reshape(-1)
    sig_s = np.asarray(idata_st.posterior["sigma_alpha"].values, dtype=np.float64).reshape(-1)
    sub = np.linspace(0, len(mu_s) - 1, min(500, len(mu_s)), dtype=int)
    p_te_st = predict_gh_binary_posterior_probs(
        y_train=y_tr,
        eta_train_draws=mu_s[sub, None] + oof_off[None, :],
        g_train=c_tr,
        eta_test_draws=mu_s[sub, None] + te_off[None, :],
        g_test=c_te,
        n_groups=n_camis_tr,
        sigma_b_draws=sig_s[sub],
        n_nodes=31,
    )

    # Node-refinement accuracy check directly on real U8 at posterior mean (Catch #3!)
    mu_hat = float(np.mean(mu_s))
    sig_hat = float(np.mean(sig_s))
    lp15, _ess15 = gh_binary_intercept_marginal_logp_numpy(y_tr, oof_off + mu_hat, c_tr, n_camis_tr, sig_hat, n_nodes=15)
    lp31, ess31 = gh_binary_intercept_marginal_logp_numpy(y_tr, oof_off + mu_hat, c_tr, n_camis_tr, sig_hat, n_nodes=31)
    lp63, _ess63 = gh_binary_intercept_marginal_logp_numpy(y_tr, oof_off + mu_hat, c_tr, n_camis_tr, sig_hat, n_nodes=63)
    node_refinement = {
        "max_train_obs_per_camis": max_n_camis,
        "abs_diff_k15_vs_k63_total_logp": round(abs(lp15 - lp63), 8),
        "abs_diff_k31_vs_k63_total_logp": round(abs(lp31 - lp63), 10),
        "min_gh_ess_k31": round(float(np.min(ess31)), 2),
    }

    # Evaluate overall AND by training-only CAMIS support buckets (strictly gated on validity_pass)
    st_valid = bool(diag_st["validity_pass"])
    st_status = HEADLINE_VALID if st_valid else HEADLINE_EXCLUDED_FAILED
    tr_cnt_te = np.where(c_te >= 0, tr_counts[np.maximum(c_te, 0)], 0)
    camis_clusters = te_df["camis"].astype(str).to_numpy()
    base_models_p = {
        "summary": p_te_sum,
        "sparse_l2": p_te_l2,
        "gbdt_x_only": p_te_gbdt_x,
        "gbdt_x_te": p_te_gbdt_te,
    }
    bucket_defs = [("unseen (0)", 0, 0), ("sparse (1)", 1, 1), ("sparse (2+)", 2, None), ("overall", 0, None)]
    buckets_out: dict[str, Any] = {}
    for blbl, lo, hi in bucket_defs:
        m = (tr_cnt_te >= lo) if hi is None else ((tr_cnt_te >= lo) & (tr_cnt_te <= hi))
        if int(m.sum()) == 0:
            continue
        b_entry: dict[str, Any] = {"n_test": int(m.sum())}
        for mname, probs in base_models_p.items():
            b_entry[f"{mname}_nll"] = round(binary_nll(y_te[m], probs[m]), 5)
        _, gated_st_nll = gate_headline_score(st_valid, binary_nll(y_te[m], p_te_st[m]) if st_valid else None)
        b_entry["stacked_v03_nll"] = None if gated_st_nll is None else round(gated_st_nll, 5)
        l_st = binary_nll_per_obs(y_te[m], p_te_st[m]) if st_valid else None
        b_entry["ci_stacked_vs_gbdt_x"] = gate_headline_comparison(
            True, st_valid, lambda m=m, l_st=l_st: _paired_rel_ci(binary_nll_per_obs(y_te[m], p_te_gbdt_x[m]), l_st, camis_clusters[m])  # type: ignore[arg-type]
        )
        b_entry["ci_stacked_vs_gbdt_te"] = gate_headline_comparison(
            True, st_valid, lambda m=m, l_st=l_st: _paired_rel_ci(binary_nll_per_obs(y_te[m], p_te_gbdt_te[m]), l_st, camis_clusters[m])  # type: ignore[arg-type]
        )
        b_entry["ci_stacked_vs_sparse_l2"] = gate_headline_comparison(
            True, st_valid, lambda m=m, l_st=l_st: _paired_rel_ci(binary_nll_per_obs(y_te[m], p_te_l2[m]), l_st, camis_clusters[m])  # type: ignore[arg-type]
        )
        b_entry["ci_stacked_vs_summary"] = gate_headline_comparison(
            True, st_valid, lambda m=m, l_st=l_st: _paired_rel_ci(binary_nll_per_obs(y_te[m], p_te_sum[m]), l_st, camis_clusters[m])  # type: ignore[arg-type]
        )
        buckets_out[blbl] = b_entry

    ov = buckets_out["overall"]
    if st_valid and ov["stacked_v03_nll"] is not None:
        print(
            f"  [U8] Sum={ov['summary_nll']:.4f} | SparseL2={ov['sparse_l2_nll']:.4f} | "
            f"GBDT(X)={ov['gbdt_x_only_nll']:.4f} | GBDT(X+TE)={ov['gbdt_x_te_nll']:.4f} | STACK={ov['stacked_v03_nll']:.4f} "
            f"| sigma={sig_hat:.3f} Rhat={diag_st['max_rhat']:.4f} ESS={diag_st['min_ess_bulk']:.0f}/{diag_st['min_ess_tail']:.0f} "
            f"div={diag_st['divergences']} pass={diag_st['validity_pass']} | Δlogp(K31 vs K63)={node_refinement['abs_diff_k31_vs_k63_total_logp']:.2e}",
            flush=True,
        )
        for blbl in ("unseen (0)", "sparse (1)", "sparse (2+)"):
            if blbl in buckets_out:
                b = buckets_out[blbl]
                print(
                    f"    Bucket {blbl:11s} (n={b['n_test']:4d}): GBDT(X)={b['gbdt_x_only_nll']:.4f} "
                    f"GBDT(TE)={b['gbdt_x_te_nll']:.4f} L2={b['sparse_l2_nll']:.4f} STACK={b['stacked_v03_nll']:.4f} "
                    f"(vs TE: {b['ci_stacked_vs_gbdt_te']['rel_gain_pct']:+.2f}% [{b['ci_stacked_vs_gbdt_te']['rel_gain_ci95_lo_pct']:+.2f}%, {b['ci_stacked_vs_gbdt_te']['rel_gain_ci95_hi_pct']:+.2f}%])",
                    flush=True,
                )
    else:
        print(f"  [U8] STACK EXCLUDED FROM HEADLINE ({st_status})", flush=True)

    return {
        "domain": "U8_nyc_restaurants",
        "regime": "sparse_high_cardinality_unseen_plus_known",
        "cross_fitting_design": "nested_date_blocked_in_train_future_outer_test",
        "source_sha256_verified_at_consumption": sha,
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "n_train_camis": n_camis_tr,
        "daira20_midas_v02_reference_nll": 0.2487,
        "stacked_v03_fit": {
            "headline_status": st_status,
            "sigma_alpha_mean": round(sig_hat, 4),
            "sigma_alpha_sd": round(float(np.std(sig_s)), 4),
            "mu_res_mean": round(mu_hat, 4),
            **diag_st,
        },
        "gh_node_refinement_check": node_refinement,
        "support_buckets": buckets_out,
        "split_meta": split_meta,
    }


# =============================================================================
# DEMO 3: U6 NYC 311 — Exact Compression (Unchanged Priors) + Hybrid Marginal + Separate Prior Ablation
# =============================================================================
def run_demo_u6_311() -> dict[str, Any]:
    print("\n=== [Stage 4 Demo 3] U6 NYC 311 (Exact Compression + Hybrid Marginal + Separate Prior Ablation) ===", flush=True)
    snap_path = RAW_ROOT / "U6_311" / "nyc311_erm2_nwe9_2025_1pct.csv"
    sha = verify_pinned_sha256(snap_path, PINNED_RAW_SHA256["U6"], label="U6")
    raw = pd.read_csv(snap_path, low_memory=False)
    tr_df, te_df, _clean_meta = clean_and_split_u6_df(raw)

    X_tr = build_u6_dur_covariates(tr_df)
    X_te = build_u6_dur_covariates(te_df)

    def _to_agent_df(df: pd.DataFrame) -> pd.DataFrame:
        ev = df["event_observed"].to_numpy(dtype=bool)
        hrs = df["observed_hours"].to_numpy(dtype=np.float64)
        return pd.DataFrame(
            {
                "trial_id": np.arange(len(df)).astype(str),
                "model": df["borough"].astype(str).to_numpy(),
                "scaffold": df["agency"].astype(str).to_numpy(),
                "suite": "nyc311",
                "task_family": "admin_closure",
                "task_id": df["complaint_type"].astype(str).to_numpy(),
                "human_minutes": 60.0,
                "compute_value": np.where(ev, hrs, np.nan),
                "compute_cap": np.where(~ev, hrs, np.nan),
                "is_right_censored": ~ev,
                "error_type": "none",
            }
        )

    design_tr = build_agent_design(
        _to_agent_df(tr_df), X_dur_cov=X_tr, dur_cov_names=U6_DUR_COV_NAMES, require_accuracy=False
    )
    uncens_idx = np.flatnonzero(design_tr.has_compute & (~design_tr.is_right_censored))
    cens_idx = np.flatnonzero(design_tr.has_compute & design_tr.is_right_censored)
    cells = compress_uncensored_lognormal_cells(
        design_tr.log_compute[uncens_idx],
        {
            "m": design_tr.model_idx[uncens_idx],
            "s": design_tr.scaffold_idx[uncens_idx],
            "e": design_tr.suite_idx[uncens_idx],
            "f": design_tr.family_idx[uncens_idx],
            "t": design_tr.task_idx[uncens_idx],
        },
        x_cov=design_tr.X_dur_cov[uncens_idx],
    )
    print(
        f"  [U6 Compression] uncensored rows={cells.n_rows:,} -> exact unique cells={cells.n_cells:,} "
        f"(ratio={cells.compression_ratio:.2f}x) | right-censored rows={len(cens_idx):,} kept exact",
        flush=True,
    )

    base_u6_cfg = {
        "include_accuracy_submodel": False,
        "include_compute_submodel": True,
        "couple_model_effects": False,
        "include_model_horizon_slopes": False,
        "include_scaffold_effects": True,
        "include_suite_effects": False,
        "include_task_family_effects": False,
        "include_task_effects": True,
        "include_dur_covariates": True,
    }
    te_ev = te_df["event_observed"].to_numpy(dtype=bool)
    te_hrs = te_df["observed_hours"].to_numpy(dtype=np.float64)
    te_log_y = np.log(te_hrs)
    te_agent_df = _to_agent_df(te_df)
    te_tasks = te_df["complaint_type"].astype(str).to_numpy()
    te_days = te_df["created_local_date"].astype(str).to_numpy()

    def _eval_explicit_idata(idata: az.InferenceData) -> tuple[float, np.ndarray]:
        mu_d, sig_d = predict_agent_duration_draws(
            idata,
            design_tr,
            te_agent_df,
            X_dur_cov_test=X_te,
            include_scaffold_effects=True,
            include_task_effects=True,
            seed=20261207,
        )
        return censored_lognormal_lpd_from_draws(te_hrs, te_ev, mu_d, sig_d)

    # 3A-1: Unchanged-prior Explicit Row (exact DAIRA-20 U6 graph)
    m_row = build_agent_midas_model(
        design_tr, AgentMidasConfig(compress_uncensored_compute=False, marginalize_task_effects=False, **base_u6_cfg)
    )
    id_row, diag_row = _sample_nutpie_with_retry(m_row, list(U6_HEADLINE_VARS))
    row_ok = bool(diag_row["validity_pass"])
    lpd_row_raw, per_row_lpd = _eval_explicit_idata(id_row) if row_ok else (None, None)
    row_status, lpd_row = gate_headline_score(row_ok, lpd_row_raw)
    print(
        f"  [U6 3A explicit_row]    total={diag_row['total_sec']:6.2f}s (samp={diag_row['sample_sec']:6.2f}s) | "
        f"Rhat={diag_row['max_rhat']:.4f} ESS={diag_row['min_ess_bulk']:.0f}/{diag_row['min_ess_tail']:.0f} "
        f"div={diag_row['divergences']} pass={row_ok} | status={row_status} test_lpd={lpd_row}",
        flush=True,
    )

    # 3A-2: Unchanged-prior Exact Lossless Compression (zero quadrature, algebraically identical!)
    m_cmp = build_agent_midas_model(
        design_tr, AgentMidasConfig(compress_uncensored_compute=True, marginalize_task_effects=False, **base_u6_cfg)
    )
    id_cmp, diag_cmp = _sample_nutpie_with_retry(m_cmp, list(U6_HEADLINE_VARS))
    cmp_ok = bool(diag_cmp["validity_pass"])
    lpd_cmp_raw, per_cmp_lpd = _eval_explicit_idata(id_cmp) if cmp_ok else (None, None)
    cmp_status, lpd_cmp = gate_headline_score(cmp_ok, lpd_cmp_raw)
    print(
        f"  [U6 3A compressed_exact] total={diag_cmp['total_sec']:6.2f}s (samp={diag_cmp['sample_sec']:6.2f}s) | "
        f"Rhat={diag_cmp['max_rhat']:.4f} ESS={diag_cmp['min_ess_bulk']:.0f}/{diag_cmp['min_ess_tail']:.0f} "
        f"div={diag_cmp['divergences']} pass={cmp_ok} | status={cmp_status} test_lpd={lpd_cmp}",
        flush=True,
    )

    # 3A-3: Unchanged-prior Hybrid Marginalized (closed-form SM + conjugate-centered GH31 + matched unseen-entity prior draws)
    m_hyb = build_agent_midas_model(
        design_tr,
        AgentMidasConfig(
            compress_uncensored_compute=False,
            marginalize_task_effects=True,
            marginalize_gh_nodes=31,
            **base_u6_cfg,
        ),
    )
    id_hyb, diag_hyb = _sample_nutpie_with_retry(m_hyb, list(U6_HEADLINE_VARS))
    hyb_ok = bool(diag_hyb["validity_pass"])

    mu_tok_s = np.asarray(id_hyb.posterior["mu_tok"].values, dtype=np.float64).reshape(-1)
    psi_s = np.asarray(id_hyb.posterior["psi"].values, dtype=np.float64).reshape(-1, len(design_tr.models))
    scaf_s = np.asarray(id_hyb.posterior["beta_tok_scaffold"].values, dtype=np.float64).reshape(-1, len(design_tr.scaffolds))
    beta_s = np.asarray(id_hyb.posterior["beta_dur_cov"].values, dtype=np.float64).reshape(-1, design_tr.X_dur_cov.shape[1])
    sb_s = np.asarray(id_hyb.posterior["sigma_task_tok"].values, dtype=np.float64).reshape(-1)
    se_s = np.asarray(id_hyb.posterior["sigma_tok"].values, dtype=np.float64).reshape(-1)

    sub = np.linspace(0, len(mu_tok_s) - 1, min(400, len(mu_tok_s)), dtype=int)
    mu_tr_all = (
        mu_tok_s[sub, None]
        + psi_s[sub][:, design_tr.model_idx]
        + scaf_s[sub][:, design_tr.scaffold_idx]
        + beta_s[sub] @ design_tr.X_dur_cov.T
    )
    t_map = {k: i for i, k in enumerate(design_tr.tasks)}
    te_t_idx = np.array([t_map.get(k, -1) for k in te_tasks], dtype=np.int64)

    # Only compute headline hybrid test lpd if convergence gate passed; uses exact matched unseen-agency prior draws
    per_hyb_lpd: np.ndarray | None = None
    lpd_hyb_raw: float | None = None
    if hyb_ok:
        mu_te_fixed = build_u6_hybrid_fixed_mu_draws(id_hyb, design_tr, te_agent_df, X_te, sub, seed=20261207)
        per_hyb_lpd = predict_censored_normal_group_marginal_lpd(
            z_train_uncens=design_tr.log_compute[uncens_idx],
            mu_train_uncens_draws=mu_tr_all[:, uncens_idx],
            g_train_uncens=design_tr.task_idx[uncens_idx],
            c_train_cens=design_tr.log_compute_cap[cens_idx],
            mu_train_cens_draws=mu_tr_all[:, cens_idx],
            g_train_cens=design_tr.task_idx[cens_idx],
            y_test_log=te_log_y,
            is_cens_test=~te_ev,
            mu_test_draws=mu_te_fixed,
            g_test=te_t_idx,
            n_groups=len(design_tr.tasks),
            sigma_b_draws=sb_s[sub],
            sigma_eps_draws=se_s[sub],
            n_nodes=31,
            include_log_jacobian=True,
        )
        lpd_hyb_raw = float(np.mean(per_hyb_lpd))
    hyb_status, lpd_hyb = gate_headline_score(hyb_ok, lpd_hyb_raw)

    # Node-refinement diagnostic check K=15 vs K=31 vs K=63 on actual U6 at posterior mean
    mu_tr_mean = mu_tr_all.mean(axis=0)
    sb_hat = float(np.mean(sb_s))
    se_hat = float(np.mean(se_s))
    u6_node_lps: dict[int, float] = {}
    for k_n in (15, 31, 63):
        with pm.Model() as m_chk:
            sb_v = pm.HalfNormal("sb", sigma=1.0)
            se_v = pm.HalfNormal("se", sigma=1.0)
            pm.Potential(
                "ll",
                gh_censored_normal_intercept_marginal_logp_pytensor(
                    z_uncens=design_tr.log_compute[uncens_idx],
                    mu_uncens=pt.as_tensor_variable(mu_tr_mean[uncens_idx]),
                    g_uncens=design_tr.task_idx[uncens_idx],
                    c_cens=design_tr.log_compute_cap[cens_idx],
                    mu_cens=pt.as_tensor_variable(mu_tr_mean[cens_idx]),
                    g_cens=design_tr.task_idx[cens_idx],
                    n_groups=len(design_tr.tasks),
                    sigma_b=sb_v,
                    sigma_eps=se_v,
                    n_nodes=k_n,
                ),
            )
        fn_chk = m_chk.compile_logp(vars=[m_chk.potentials[0]])
        u6_node_lps[k_n] = float(fn_chk({"sb_log__": np.log(sb_hat), "se_log__": np.log(se_hat)}))

    print(
        f"  [U6 3A hybrid_marginal]  total={diag_hyb['total_sec']:6.2f}s (samp={diag_hyb['sample_sec']:6.2f}s) | "
        f"Rhat={diag_hyb['max_rhat']:.4f} ESS={diag_hyb['min_ess_bulk']:.0f}/{diag_hyb['min_ess_tail']:.0f} "
        f"div={diag_hyb['divergences']} pass={hyb_ok} | status={hyb_status} test_lpd={lpd_hyb} "
        f"| Δlogp(K31 vs K63)={abs(u6_node_lps[31] - u6_node_lps[63]):.2e}",
        flush=True,
    )

    # 3B: SEPARATELY LABELED Small-M Prior Ablation (M=6 boroughs: sigma_psi ~ HalfNormal(0.5) instead of 1.5)
    # Uses exact compressed likelihood so ONLY the M=6 borough scale prior changes!
    obs_tok = design_tr.log_compute[design_tr.has_compute]
    tok_loc = float(np.median(obs_tok))
    rep_orig = uncens_idx[cells.representative_idx]
    with pm.Model() as m_ablation:
        mu_tok = pm.Normal("mu_tok", mu=tok_loc, sigma=2.0)
        sigma_tok = pm.HalfNormal("sigma_tok", sigma=1.0)
        sigma_psi = pm.HalfNormal("sigma_psi", sigma=0.5)  # Separate M=6 scale-prior ablation
        z_psi = pm.Normal("z_psi", mu=0.0, sigma=1.0, shape=len(design_tr.models))
        psi = pm.Deterministic("psi", z_psi * sigma_psi)
        beta_tok_scaffold = pm.ZeroSumNormal("beta_tok_scaffold", sigma=1.0, shape=len(design_tr.scaffolds))
        sigma_task_tok = pm.HalfNormal("sigma_task_tok", sigma=0.75)
        z_task_tok = pm.Normal("z_task_tok", mu=0.0, sigma=1.0, shape=len(design_tr.tasks))
        v_task_tok = pm.Deterministic("v_task_tok", z_task_tok * sigma_task_tok)
        beta_dur_cov = pm.Normal("beta_dur_cov", mu=0.0, sigma=1.0, shape=design_tr.X_dur_cov.shape[1])

        def _mu_sub(idx: np.ndarray):
            return (
                mu_tok
                + psi[design_tr.model_idx[idx]]
                + beta_tok_scaffold[design_tr.scaffold_idx[idx]]
                + v_task_tok[design_tr.task_idx[idx]]
                + pt.dot(design_tr.X_dur_cov[idx], beta_dur_cov)
            )

        from midas_eval.models.marginalization import compressed_normal_logp_pytensor

        pm.Potential(
            "log_compute_uncens",
            compressed_normal_logp_pytensor(_mu_sub(rep_orig), sigma_tok, cells, include_log_jacobian=False),
        )
        pm.Potential(
            "log_compute_right_cens",
            pm.logccdf(pm.Normal.dist(mu=_mu_sub(cens_idx), sigma=sigma_tok), design_tr.log_compute_cap[cens_idx]),
        )

    id_abl, diag_abl = _sample_nutpie_with_retry(m_ablation, list(U6_HEADLINE_VARS))
    abl_ok = bool(diag_abl["validity_pass"])
    lpd_abl_raw, _ = _eval_explicit_idata(id_abl) if abl_ok else (None, None)
    abl_status, lpd_abl = gate_headline_score(abl_ok, lpd_abl_raw)
    print(
        f"  [U6 3B prior_ablation]   sigma_psi~HN(0.5): total={diag_abl['total_sec']:6.2f}s | "
        f"Rhat={diag_abl['max_rhat']:.4f} ESS={diag_abl['min_ess_bulk']:.0f}/{diag_abl['min_ess_tail']:.0f} "
        f"div={diag_abl['divergences']} pass={abl_ok} | status={abl_status} test_lpd={lpd_abl}",
        flush=True,
    )

    def _boot_diff(base_lpd: np.ndarray, cand_lpd: np.ndarray) -> dict[str, float]:
        b = paired_cluster_bootstrap_diff(
            te_days, base_lpd, cand_lpd, higher_is_better=True, n_boot=FROZEN_BOOTSTRAP_REPS, seed=FROZEN_BOOTSTRAP_SEED
        )
        return {
            "point": round(float(b["diff_midas_minus_base"]), 6),
            "lo": round(float(b["diff_ci95_lo"]), 6),
            "hi": round(float(b["diff_ci95_hi"]), 6),
        }

    ci_cmp_vs_row = gate_headline_comparison(
        row_ok, cmp_ok, lambda: _boot_diff(per_row_lpd, per_cmp_lpd)  # type: ignore[arg-type]
    )
    ci_hyb_vs_row = gate_headline_comparison(
        row_ok, hyb_ok, lambda: _boot_diff(per_row_lpd, per_hyb_lpd)  # type: ignore[arg-type]
    )

    return {
        "domain": "U6_nyc_311_admin_closure",
        "source_sha256_verified_at_consumption": sha,
        "n_train": len(tr_df),
        "n_train_uncensored": len(uncens_idx),
        "n_train_right_censored": len(cens_idx),
        "n_test": len(te_df),
        "n_complaint_types_tasks": len(design_tr.tasks),
        "exact_compression_stats": {
            "n_uncensored_rows": cells.n_rows,
            "n_exact_cells": cells.n_cells,
            "compression_ratio": round(cells.compression_ratio, 3),
        },
        "unchanged_prior_methods": {
            "explicit_row": {
                "headline_status": row_status,
                "test_lpd": None if lpd_row is None else round(lpd_row, 5),
                **diag_row,
            },
            "compressed_exact": {
                "headline_status": cmp_status,
                "test_lpd": None if lpd_cmp is None else round(lpd_cmp, 5),
                "lpd_diff_vs_row": (
                    None if (lpd_row is None or lpd_cmp is None) else round(lpd_cmp - lpd_row, 6)
                ),
                "paired_day_ci_diff_vs_row": ci_cmp_vs_row,
                "final_attempt_sample_ratio_vs_explicit_row": round(
                    float(diag_row["sample_sec"] / max(diag_cmp["sample_sec"], 1e-9)), 2
                ),
                "final_attempt_wall_clock_ratio_vs_explicit_row": round(
                    float(diag_row["total_sec"] / max(diag_cmp["total_sec"], 1e-9)), 2
                ),
                **diag_cmp,
            },
            "hybrid_marginal_gh31": {
                "headline_status": hyb_status,
                "test_lpd": None if lpd_hyb is None else round(lpd_hyb, 5),
                "lpd_diff_vs_row": (
                    None if (lpd_row is None or lpd_hyb is None) else round(lpd_hyb - lpd_row, 6)
                ),
                "paired_day_ci_diff_vs_row": ci_hyb_vs_row,
                "gh_node_refinement_check": {
                    "abs_diff_k15_vs_k63_total_logp": round(abs(u6_node_lps[15] - u6_node_lps[63]), 8),
                    "abs_diff_k31_vs_k63_total_logp": round(abs(u6_node_lps[31] - u6_node_lps[63]), 10),
                },
                **diag_hyb,
            },
        },
        "separate_small_m_prior_ablation": {
            "label": "SEPARATE_PRIOR_ABLATION_NOT_DAIRA20",
            "headline_status": abl_status,
            "change": "sigma_psi ~ HalfNormal(0.5) instead of HalfNormal(1.5) for M=6 boroughs (compressed exact likelihood)",
            "test_lpd": None if lpd_abl is None else round(lpd_abl, 5),
            **diag_abl,
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Stage 4 v0.3 retrospective exploratory demos.")
    parser.add_argument("--domains", nargs="+", default=["Q8", "U8", "U6"], choices=["Q8", "U8", "U6"])
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    payload.update(
        {
            "experiment": "v0.3_stage4_retrospective_exploratory_demos",
            "daira20_boundary_notice": (
                "Post-DAIRA-20 exploratory retrospective demonstrations only; "
                "does not alter or reopen any locked DAIRA-20 outcome."
            ),
            "validity_gate": {
                "max_rhat_max": 1.02,
                "min_ess_bulk_min": 200.0,
                "min_ess_tail_min": 200.0,
                "divergences_max": 0,
            },
        }
    )
    if "Q8" in args.domains:
        payload["Q8"] = run_demo_q8_rain()
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "U8" in args.domains:
        payload["U8"] = run_demo_u8_restaurants()
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if "U6" in args.domains:
        payload["U6"] = run_demo_u6_311()
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 4 retrospective demo results -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
