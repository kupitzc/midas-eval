#!/usr/bin/env python3
"""Shared deterministic training-only covariate preprocessor and v0.2 benchmark comparators.

Guarantees identical feature engineering (fixed column ordering, explicit `miss_<col>` flags,
training-only median imputation, all-missing numeric fallback, zero-variance guard, and
unseen-category handling) across MIDAS v0.2 and every matched-information domain baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

try:
    from scripts.daira20.common import PROB_CLIP_EPS, binary_nll_per_obs, clip_probs
except ImportError:
    from common import PROB_CLIP_EPS, binary_nll_per_obs, clip_probs  # type: ignore[no-redef]


@dataclass(frozen=True)
class NumericFeatureSpec:
    """Declarative training-only preprocessing specification for one numeric column."""

    col: str
    transform: str = "identity"  # "identity" | "log1p_nonneg"
    emit_missing_indicator: bool = False
    is_binary_raw: bool = False  # if True, impute missing to 0.0 and do NOT z-score


@dataclass(frozen=True)
class FittedNumericFeature:
    spec: NumericFeatureSpec
    impute_val: float
    mean: float
    sd: float


@dataclass(frozen=True)
class FittedCovariatePreprocessor:
    """Frozen training-fold statistics for deterministic train & held-out transformation."""

    numeric_features: tuple[FittedNumericFeature, ...]
    feature_names: tuple[str, ...]


def _apply_raw_transform(vals: np.ndarray, transform: str) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if transform == "identity":
        return arr
    if transform == "log1p_nonneg":
        out = np.full_like(arr, np.nan)
        fin = np.isfinite(arr)
        out[fin] = np.log1p(np.maximum(arr[fin], 0.0))
        return out
    raise ValueError(f"Unsupported numeric transform: {transform!r}")


def fit_covariate_preprocessor(
    train_df: pd.DataFrame,
    specs: tuple[NumericFeatureSpec, ...],
) -> FittedCovariatePreprocessor:
    """Fit training-only imputation medians and z-score statistics (handles all-missing & zero-variance)."""
    fitted: list[FittedNumericFeature] = []
    names: list[str] = []
    for sp in specs:
        raw = pd.to_numeric(train_df[sp.col], errors="coerce").to_numpy(dtype=np.float64)
        vals = _apply_raw_transform(raw, sp.transform)
        fin = np.isfinite(vals)
        if sp.is_binary_raw:
            imp = 0.0
            filled = np.where(fin, vals, imp)
            mu = 0.0
            sd = 1.0
        else:
            if np.any(fin):
                imp = float(np.median(vals[fin]))
                filled = np.where(fin, vals, imp)
                mu = float(np.mean(filled))
                sd_raw = float(np.std(filled, ddof=0))
                sd = sd_raw if (math.isfinite(sd_raw) and sd_raw >= 1e-12) else 0.0
            else:
                # All-missing numeric column fallback: deterministic constant 0.0 (never NaN/Inf)
                imp = 0.0
                mu = 0.0
                sd = 0.0
        fitted.append(FittedNumericFeature(spec=sp, impute_val=imp, mean=mu, sd=sd))
        names.append(sp.col)
        if sp.emit_missing_indicator:
            names.append(f"miss_{sp.col}")
    return FittedCovariatePreprocessor(numeric_features=tuple(fitted), feature_names=tuple(names))


def transform_covariates(df: pd.DataFrame, prep: FittedCovariatePreprocessor) -> np.ndarray:
    """Apply frozen training-fold preprocessor deterministically to any DataFrame."""
    cols: list[np.ndarray] = []
    for ff in prep.numeric_features:
        sp = ff.spec
        raw = pd.to_numeric(df[sp.col], errors="coerce").to_numpy(dtype=np.float64)
        vals = _apply_raw_transform(raw, sp.transform)
        fin = np.isfinite(vals)
        miss_ind = (~fin).astype(np.float64)
        filled = np.where(fin, vals, ff.impute_val)
        if sp.is_binary_raw:
            scaled = filled
        elif ff.sd < 1e-12:
            scaled = np.zeros(len(df), dtype=np.float64)
        else:
            scaled = (filled - ff.mean) / ff.sd
        cols.append(scaled)
        if sp.emit_missing_indicator:
            cols.append(miss_ind)
    mat = np.column_stack(cols) if cols else np.empty((len(df), 0), dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise ValueError("Transformed covariate matrix contains non-finite values.")
    return mat


def fit_hist_gbdt_binary_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    inner_fold_ids: np.ndarray | None = None,
    chronological_inner_cut: int | None = None,
    categorical_indices: list[int] | None = None,
    seed: int = 101,
    max_depths: tuple[int, ...] = (3, 5),
    learning_rates: tuple[float, ...] = (0.05, 0.1),
    l2_regs: tuple[float, ...] = (0.0, 1.0),
    max_iter: int = 200,
) -> dict[str, Any]:
    """Frozen `HistGradientBoostingClassifier` comparator with inner CV and `INVALID_BASELINE` guards."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    y_tr = np.asarray(y_train, dtype=int)
    grid = [(d, lr, l2) for d in max_depths for lr in learning_rates for l2 in l2_regs]
    cat_feat = categorical_indices if categorical_indices else None

    best_cfg: tuple[int, float, float] | None = None
    best_nll = math.inf
    failed_cfgs: list[tuple[int, float, float]] = []

    for depth, lr, l2 in grid:
        try:
            if chronological_inner_cut is not None and 0 < chronological_inner_cut < len(y_tr):
                clf = HistGradientBoostingClassifier(
                    loss="log_loss",
                    max_iter=max_iter,
                    max_depth=depth,
                    learning_rate=lr,
                    l2_regularization=l2,
                    early_stopping=False,
                    categorical_features=cat_feat,
                    random_state=seed,
                )
                clf.fit(X_train[:chronological_inner_cut], y_tr[:chronological_inner_cut])
                p_v = clf.predict_proba(X_train[chronological_inner_cut:])[:, 1]
                if not np.all(np.isfinite(p_v)):
                    failed_cfgs.append((depth, lr, l2))
                    continue
                v_nll = float(binary_nll_per_obs(y_tr[chronological_inner_cut:], clip_probs(p_v)).mean())
            elif inner_fold_ids is not None:
                losses = []
                ok_all = True
                for f in sorted({int(x) for x in inner_fold_ids}):
                    vm = inner_fold_ids == f
                    fm = ~vm
                    if not np.any(vm) or not np.any(fm) or len(np.unique(y_tr[fm])) < 2:
                        continue
                    clf = HistGradientBoostingClassifier(
                        loss="log_loss",
                        max_iter=max_iter,
                        max_depth=depth,
                        learning_rate=lr,
                        l2_regularization=l2,
                        early_stopping=False,
                        categorical_features=cat_feat,
                        random_state=seed + f,
                    )
                    clf.fit(X_train[fm], y_tr[fm])
                    p_v = clf.predict_proba(X_train[vm])[:, 1]
                    if not np.all(np.isfinite(p_v)):
                        ok_all = False
                        break
                    losses.append(binary_nll_per_obs(y_tr[vm], clip_probs(p_v)))
                if not ok_all or not losses:
                    failed_cfgs.append((depth, lr, l2))
                    continue
                v_nll = float(np.concatenate(losses).mean())
            else:
                v_nll = 0.0

            if math.isfinite(v_nll) and v_nll < best_nll:
                best_nll = v_nll
                best_cfg = (depth, lr, l2)
        except Exception:  # noqa: BLE001
            failed_cfgs.append((depth, lr, l2))

    inner_all_failed = best_cfg is None
    if best_cfg is None:
        best_cfg = (min(max_depths), min(learning_rates), max(l2_regs))

    depth_f, lr_f, l2_f = best_cfg
    try:
        final_clf = HistGradientBoostingClassifier(
            loss="log_loss",
            max_iter=max_iter,
            max_depth=depth_f,
            learning_rate=lr_f,
            l2_regularization=l2_f,
            early_stopping=False,
            categorical_features=cat_feat,
            random_state=seed,
        )
        final_clf.fit(X_train, y_tr)
        p_te = final_clf.predict_proba(X_test)[:, 1]
        if not np.all(np.isfinite(p_te)):
            return {
                "p_test": np.full(len(X_test), 0.5, dtype=np.float64),
                "converged": False,
                "selected_cfg": best_cfg,
                "inner_failed_cfgs": failed_cfgs,
                "inner_all_failed": inner_all_failed,
            }
        return {
            "p_test": clip_probs(p_te, eps=PROB_CLIP_EPS),
            "converged": True,
            "selected_cfg": best_cfg,
            "inner_failed_cfgs": failed_cfgs,
            "inner_all_failed": inner_all_failed,
        }
    except Exception:  # noqa: BLE001
        return {
            "p_test": np.full(len(X_test), 0.5, dtype=np.float64),
            "converged": False,
            "selected_cfg": best_cfg,
            "inner_failed_cfgs": failed_cfgs,
            "inner_all_failed": inner_all_failed,
        }


@dataclass(frozen=True)
class CensoredLogNormalAFTFit:
    """Right-censored L2-penalized LogNormal AFT MLE parameters."""

    intercept: float
    log_sigma: float
    coef: np.ndarray
    l2_penalty: float
    converged: bool


def fit_censored_lognormal_aft(
    X: Any,
    observed_duration: np.ndarray,
    event_observed: np.ndarray,
    *,
    l2_penalty: float = 1.0,
) -> CensoredLogNormalAFTFit:
    """Fit exact right-censored L2-penalized LogNormal AFT via L-BFGS-B with analytical gradients."""
    X_arr = X.tocsr() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    t = np.asarray(observed_duration, dtype=np.float64)
    ev = np.asarray(event_observed, dtype=bool)
    if np.any(t <= 0.0) or not np.all(np.isfinite(t)):
        raise ValueError("observed_duration must be strictly positive and finite.")
    log_t = np.log(t)
    n_obs, n_feat = X_arr.shape
    if len(log_t) != n_obs or len(ev) != n_obs:
        raise ValueError("Shape mismatch in fit_censored_lognormal_aft.")

    mu0 = float(np.median(log_t))
    sd0 = max(float(np.std(log_t)), 0.25)
    x0 = np.zeros(n_feat + 2, dtype=np.float64)
    x0[0] = mu0
    x0[1] = math.log(sd0)

    ev_f = ev.astype(np.float64)
    cens_f = 1.0 - ev_f

    def _obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0 = params[0]
        log_s = float(np.clip(params[1], -5.0, 5.0))
        beta = params[2:]
        s = math.exp(log_s)
        mu = b0 + np.asarray(X_arr @ beta, dtype=np.float64)
        z = (log_t - mu) / s

        # Uncensored NLL: log(s) + 0.5*z^2 + 0.5*log(2*pi) (dropping constant log(t) wrt params)
        # Right-censored NLL: -log Phi(-z) = -log_ndtr(-z)
        log_sf = log_ndtr(-z)
        nll_ev = log_s + 0.5 * (z**2) + 0.5 * math.log(2.0 * math.pi)
        nll_c = -log_sf
        loss = float(np.sum(ev_f * nll_ev + cens_f * nll_c)) + 0.5 * l2_penalty * float(np.dot(beta, beta))

        # Exact derivative of -log Phi(-z) wrt z is hazard h(z) = phi(z) / Phi(-z) = exp(log_pdf(z) - log_ndtr(-z))
        # Numerically stable for large z via Mills ratio expansion: h(z) ~ z + 1/z when z > 25
        log_phi = norm.logpdf(z)
        hazard = np.where(z > 25.0, z + 1.0 / np.maximum(z, 1.0), np.exp(np.clip(log_phi - log_sf, -50.0, 50.0)))

        # d(loss)/d(mu): for uncens -> -z / s; for cens -> -hazard / s
        d_mu = -(ev_f * z + cens_f * hazard) / s
        # d(loss)/d(log_s): for uncens -> 1 - z^2; for cens -> -z * hazard
        d_log_s = float(np.sum(ev_f * (1.0 - z**2) + cens_f * (-z * hazard)))
        d_b0 = float(np.sum(d_mu))
        d_beta = np.asarray(X_arr.T @ d_mu, dtype=np.float64) + l2_penalty * beta
        return loss, np.concatenate(([d_b0, d_log_s], d_beta))

    bounds = [(None, None), (-5.0, 5.0)] + [(None, None)] * n_feat
    res = minimize(
        _obj_and_grad,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    b0 = float(res.x[0])
    ls = float(np.clip(res.x[1], -5.0, 5.0))
    beta = np.asarray(res.x[2:], dtype=np.float64)
    ok = bool(res.success and math.isfinite(b0) and math.isfinite(ls) and np.all(np.isfinite(beta)))
    return CensoredLogNormalAFTFit(
        intercept=b0,
        log_sigma=ls,
        coef=beta,
        l2_penalty=float(l2_penalty),
        converged=ok,
    )


def safe_predict_censored_aft(fit: CensoredLogNormalAFTFit, X: Any) -> tuple[np.ndarray, float, bool]:
    """Return `(mu_pred, sigma_pred, ok)` safely without crashing on non-finite AFT fits."""
    X_arr = X.tocsr() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    if not fit.converged or not math.isfinite(fit.intercept) or not math.isfinite(fit.log_sigma) or not np.all(np.isfinite(fit.coef)):
        return np.zeros(X_arr.shape[0], dtype=np.float64), 1.0, False
    mu = fit.intercept + np.asarray(X_arr @ fit.coef, dtype=np.float64)
    sig = math.exp(fit.log_sigma)
    if not np.all(np.isfinite(mu)) or not math.isfinite(sig) or sig <= 0.0:
        return np.zeros(X_arr.shape[0], dtype=np.float64), 1.0, False
    return mu, sig, True
