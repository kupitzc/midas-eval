"""Shared executable contract utilities for DAIRA-20 v1.1.1 (D01).

Implements:
- Marginal posterior predictive binary probability mixing (`mean_s p_i^(s)` before log-loss)
- Exact non-negative finite binary NLL and unit-invariant continuous/censored delta-lpd
- Deterministic L2-penalized logistic regression (pure NumPy/SciPy, zero sklearn dependency)
- Frozen paired cluster bootstrap resampling the same observational units across folds/seeds
- Training-identity label mapping & per-draw prior predictive marginalization for unseen entities
- Finite 2-attempt convergence-only retry schedule (Attempt 1 runtime cap -> RUNTIME_CAPPED)
"""

from __future__ import annotations

import math
import multiprocessing as mp
import pickle
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logsumexp

PROB_CLIP_EPS: float = 1e-6
FROZEN_BOOTSTRAP_SEED: int = 20261207
FROZEN_BOOTSTRAP_REPS: int = 2000


def clip_probs(p: np.ndarray, eps: float = PROB_CLIP_EPS) -> np.ndarray:
    """Clip predicted probabilities to [eps, 1 - eps] after verifying finiteness."""
    arr = np.asarray(p, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Predicted probabilities contain non-finite values.")
    return np.clip(arr, eps, 1.0 - eps)


def binary_nll_per_obs(y: np.ndarray, p: np.ndarray, *, eps: float = PROB_CLIP_EPS) -> np.ndarray:
    """Exact per-observation binary negative log-likelihood (strictly >= 0, finite)."""
    y_arr = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(y_arr)) or not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("Binary NLL requires y strictly in {0, 1}.")
    p_arr = clip_probs(p, eps=eps)
    nll = -(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr))
    if not np.all(np.isfinite(nll)) or np.any(nll < 0.0):
        raise ValueError("Computed binary NLL is invalid (negative or non-finite).")
    return nll


def marginal_probs_from_draws(p_draws: np.ndarray, *, eps: float = PROB_CLIP_EPS) -> np.ndarray:
    """Compute marginal posterior predictive probability `p_bar = mean_s p_i^(s)` before log-loss."""
    arr = np.asarray(p_draws, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_draws, n_obs); got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Posterior probability draws contain non-finite values.")
    return clip_probs(arr.mean(axis=0), eps=eps)


def marginal_binary_nll_from_draws(
    y: np.ndarray,
    p_draws: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (mean_nll, per_obs_nll, p_bar) using marginal posterior predictive probabilities."""
    p_bar = marginal_probs_from_draws(p_draws, eps=eps)
    per_obs = binary_nll_per_obs(y, p_bar, eps=eps)
    return float(per_obs.mean()), per_obs, p_bar


def binary_brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = clip_probs(p)
    return float(np.mean((p_arr - y_arr) ** 2))


def binary_ece(y: np.ndarray, p: np.ndarray, *, n_bins: int = 10) -> float:
    """Equal-width 10-bin Expected Calibration Error (secondary diagnostic only)."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = clip_probs(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    if n == 0:
        return math.nan
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p_arr >= lo) & (p_arr <= hi if b == n_bins - 1 else p_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_arr[mask].mean()) - float(y_arr[mask].mean()))
    return float(ece)


def paired_cluster_bootstrap_diff(
    cluster_ids: Sequence[Any],
    baseline_losses: np.ndarray,
    midas_losses: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    higher_is_better: bool = False,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    n_boot: int = FROZEN_BOOTSTRAP_REPS,
) -> dict[str, float]:
    """Paired cluster bootstrap on score difference (midas - baseline).

    When `higher_is_better=False` (default, e.g. binary NLL), negative diff means MIDAS is better
    and `rel_gain_*` reports `(baseline - midas) / baseline`. When `higher_is_better=True`
    (e.g. continuous/censored lpd), positive diff means MIDAS is better and `rel_gain_*` is omitted.

    Aggregates weighted score sums per unique observational cluster unit first so that
    repeated observations across folds/seeds of the same unit (person, trial, ballot, or
    time block) are resampled together rather than treated as independent.
    """
    c_arr = np.asarray([str(c) for c in cluster_ids], dtype=object)
    b_arr = np.asarray(baseline_losses, dtype=np.float64)
    m_arr = np.asarray(midas_losses, dtype=np.float64)
    w_arr = np.ones(len(c_arr), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (len(c_arr) == len(b_arr) == len(m_arr) == len(w_arr)):
        raise ValueError("cluster_ids, baseline_losses, midas_losses, and weights must share length.")
    if len(c_arr) == 0 or float(w_arr.sum()) <= 0.0:
        raise ValueError("Empty or zero-weight input to paired_cluster_bootstrap_diff.")

    df_c = pd.DataFrame(
        {
            "cluster": c_arr,
            "wb": w_arr * b_arr,
            "wm": w_arr * m_arr,
            "w": w_arr,
        }
    )
    grp = df_c.groupby("cluster", sort=True, as_index=False).sum()
    wb = grp["wb"].to_numpy(dtype=np.float64)
    wm = grp["wm"].to_numpy(dtype=np.float64)
    wg = grp["w"].to_numpy(dtype=np.float64)
    n_clusters = len(grp)

    point_base = float(wb.sum() / wg.sum())
    point_midas = float(wm.sum() / wg.sum())
    point_diff = point_midas - point_base

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    tot_w = wg[idx].sum(axis=1)
    boot_base = wb[idx].sum(axis=1) / tot_w
    boot_midas = wm[idx].sum(axis=1) / tot_w
    boot_diff = boot_midas - boot_base

    out: dict[str, float] = {
        "n_clusters": int(n_clusters),
        "bootstrap_seed": int(seed),
        "bootstrap_reps": int(n_boot),
        "baseline_mean": point_base,
        "midas_mean": point_midas,
        "diff_midas_minus_base": point_diff,
        "diff_se": float(np.std(boot_diff, ddof=1)) if n_boot > 1 else 0.0,
        "diff_ci95_lo": float(np.quantile(boot_diff, 0.025)),
        "diff_ci95_hi": float(np.quantile(boot_diff, 0.975)),
    }
    if not higher_is_better:
        point_rel_gain = (point_base - point_midas) / point_base if point_base > 0.0 else math.nan
        boot_rel = np.where(boot_base > 0.0, (boot_base - boot_midas) / boot_base, np.nan)
        out["rel_gain_point"] = point_rel_gain
        out["rel_gain_ci95_lo"] = float(np.nanquantile(boot_rel, 0.025))
        out["rel_gain_ci95_hi"] = float(np.nanquantile(boot_rel, 0.975))
    return out


@dataclass(frozen=True)
class L2LogisticFit:
    """Deterministic L2-penalized logistic regression parameters."""

    intercept: float
    coef: np.ndarray
    l2_penalty: float
    converged: bool


def fit_l2_logistic(
    X: Any,
    y: np.ndarray,
    *,
    l2_penalty: float = 1.0,
    sample_weight: np.ndarray | None = None,
    fit_intercept: bool = True,
) -> L2LogisticFit:
    """Fit L2-penalized logistic regression via L-BFGS-B with exact analytical gradients.

    Supports both dense numpy arrays and scipy sparse matrices identically.
    Intercept (if enabled) is unpenalized; L2 penalty applies as `0.5 * l2_penalty * ||w||^2`.
    """
    X_arr = X.tocsr() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.ones(len(y_arr), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    n_obs, n_feat = X_arr.shape
    if len(y_arr) != n_obs or len(w_arr) != n_obs:
        raise ValueError("Shape mismatch in fit_l2_logistic.")
    if l2_penalty < 0.0 or not math.isfinite(l2_penalty):
        raise ValueError(f"l2_penalty must be finite and >= 0; got {l2_penalty}.")

    if fit_intercept:
        x0 = np.zeros(n_feat + 1, dtype=np.float64)
        p_bar = float(np.clip(np.sum(w_arr * y_arr) / max(float(w_arr.sum()), 1e-12), 1e-5, 1.0 - 1e-5))
        x0[0] = math.log(p_bar / (1.0 - p_bar))
    else:
        x0 = np.zeros(n_feat, dtype=np.float64)

    def _obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        if fit_intercept:
            b0 = params[0]
            beta = params[1:]
            eta = b0 + np.asarray(X_arr @ beta, dtype=np.float64)
        else:
            b0 = 0.0
            beta = params
            eta = np.asarray(X_arr @ beta, dtype=np.float64)
        p = expit(eta)
        loss = float(np.sum(w_arr * (np.logaddexp(0.0, eta) - y_arr * eta))) + 0.5 * l2_penalty * float(np.dot(beta, beta))
        resid = w_arr * (p - y_arr)
        g_beta = np.asarray(X_arr.T @ resid, dtype=np.float64) + l2_penalty * beta
        if fit_intercept:
            grad = np.concatenate(([float(np.sum(resid))], g_beta))
        else:
            grad = g_beta
        return loss, grad

    res = minimize(_obj_and_grad, x0=x0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12})
    if fit_intercept:
        b0 = float(res.x[0])
        coef = np.asarray(res.x[1:], dtype=np.float64)
    else:
        b0 = 0.0
        coef = np.asarray(res.x, dtype=np.float64)
    ok = bool(res.success and math.isfinite(b0) and np.all(np.isfinite(coef)))
    return L2LogisticFit(
        intercept=b0,
        coef=coef,
        l2_penalty=float(l2_penalty),
        converged=ok,
    )


def predict_l2_logistic(fit: L2LogisticFit, X: Any) -> np.ndarray:
    X_arr = X.tocsr() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    return clip_probs(expit(fit.intercept + np.asarray(X_arr @ fit.coef, dtype=np.float64)))


def safe_predict_l2_logistic(fit: L2LogisticFit, X: Any) -> tuple[np.ndarray, bool]:
    """Predict from `L2LogisticFit` without crashing on non-converged or non-finite coefficients."""
    X_arr = X.tocsr() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    if not fit.converged or not math.isfinite(fit.intercept) or not np.all(np.isfinite(fit.coef)):
        return np.full(X_arr.shape[0], 0.5, dtype=np.float64), False
    eta = fit.intercept + np.asarray(X_arr @ fit.coef, dtype=np.float64)
    if not np.all(np.isfinite(eta)):
        return np.full(X_arr.shape[0], 0.5, dtype=np.float64), False
    return clip_probs(expit(eta)), True


def flatten_posterior_var(idata: Any, name: str) -> np.ndarray:
    """Flatten (chain, draw, ...) posterior array to (n_draws, ...)."""
    arr = np.asarray(idata.posterior[name].values, dtype=np.float64)
    return arr.reshape((-1, *arr.shape[2:]))


def predict_agent_midas_draws(
    idata: Any,
    train_design: Any,
    test_df: pd.DataFrame,
    *,
    X_cov_test: np.ndarray | None = None,
    include_scaffold_effects: bool = True,
    include_suite_effects: bool = False,
    include_task_family_effects: bool = True,
    include_task_effects: bool = True,
    include_horizon_term: bool = False,
    seed: int = FROZEN_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Compute held-out probability draws `(n_draws, n_test)` using train-derived label maps.

    Never reads cached training `p_acc` and never reindexes test arrays independently of the
    training coordinate universe. Any unseen entity receives shared per-draw prior samples
    drawn from `Normal(0, sigma_s^2)` so marginal predictive uncertainty stays calibrated.
    """
    rng = np.random.default_rng(seed)
    mu_acc = flatten_posterior_var(idata, "mu_acc")  # (S,)
    n_draws = len(mu_acc)
    n_test = len(test_df)
    eta = np.broadcast_to(mu_acc[:, None], (n_draws, n_test)).copy()

    def _add_effect(
        col: str,
        train_labels: tuple[str, ...],
        var_name: str,
        sigma_name: str,
        default_sigma: float = 1.0,
    ) -> None:
        if var_name not in idata.posterior:
            return
        draws = flatten_posterior_var(idata, var_name)  # (S, K)
        sigma_draws = (
            flatten_posterior_var(idata, sigma_name)
            if sigma_name in idata.posterior
            else np.full(n_draws, default_sigma, dtype=np.float64)
        )
        label_map = {str(k): idx for idx, k in enumerate(train_labels)}
        unseen_cache: dict[str, np.ndarray] = {}
        vals = test_df[col].astype(str).tolist()
        for j, lbl in enumerate(vals):
            if lbl in label_map:
                eta[:, j] += draws[:, label_map[lbl]]
            else:
                if lbl not in unseen_cache:
                    unseen_cache[lbl] = rng.normal(0.0, np.maximum(sigma_draws, 1e-6))
                eta[:, j] += unseen_cache[lbl]

    _add_effect("model", train_design.models, "theta", "sigma_theta")
    if include_suite_effects and "alpha_acc_suite" in idata.posterior:
        _add_effect("suite", train_design.suites, "alpha_acc_suite", "sigma_suite_acc", default_sigma=0.75)
    if include_scaffold_effects and "beta_acc_scaffold" in idata.posterior:
        _add_effect("scaffold", train_design.scaffolds, "beta_acc_scaffold", "sigma_scaffold_acc", default_sigma=0.75)
    if include_task_family_effects and "u_fam_acc" in idata.posterior:
        _add_effect("task_family", train_design.task_families, "u_fam_acc", "sigma_fam_acc", default_sigma=1.0)
    if include_task_effects and "v_task_acc" in idata.posterior:
        _add_effect("task_id", train_design.tasks, "v_task_acc", "sigma_task_acc", default_sigma=1.0)

    if include_horizon_term and "slope_model" in idata.posterior:
        h = np.log2(test_df["human_minutes"].to_numpy(dtype=np.float64)) - float(train_design.log2_human_minutes_mean)
        slopes = flatten_posterior_var(idata, "slope_model")
        m_map = {str(k): idx for idx, k in enumerate(train_design.models)}
        mean_slope = slopes.mean(axis=1)
        for j, lbl in enumerate(test_df["model"].astype(str).tolist()):
            s_vec = slopes[:, m_map[lbl]] if lbl in m_map else mean_slope
            eta[:, j] -= s_vec * h[j]

    if "beta_cov" in idata.posterior:
        if X_cov_test is None:
            raise ValueError("Posterior contains `beta_cov` but `X_cov_test` was not supplied.")
        x_te = np.asarray(X_cov_test, dtype=np.float64)
        b_cov = flatten_posterior_var(idata, "beta_cov")  # (S, P)
        if x_te.ndim != 2 or x_te.shape != (n_test, b_cov.shape[1]):
            raise ValueError(f"X_cov_test shape {x_te.shape} != expected ({n_test}, {b_cov.shape[1]}).")
        if not np.all(np.isfinite(x_te)):
            raise ValueError("X_cov_test contains non-finite values.")
        eta += b_cov @ x_te.T

    return expit(eta)


def predict_agent_duration_draws(
    idata: Any,
    train_design: Any,
    test_df: pd.DataFrame,
    *,
    X_dur_cov_test: np.ndarray | None = None,
    include_scaffold_effects: bool = True,
    include_suite_effects: bool = False,
    include_task_family_effects: bool = False,
    include_task_effects: bool = True,
    include_horizon_term: bool = False,
    seed: int = FROZEN_BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute held-out log-duration `(mu_draws, sigma_draws)` for duration-only/compute `agent_midas`.

    Guards `kappa_model` safely (omitted on v0.2 duration-only path when `include_model_horizon_slopes=False`)
    and marginalizes unseen entities per posterior draw from `Normal(0, sigma_s^2)`.
    """
    rng = np.random.default_rng(seed)
    mu_tok = flatten_posterior_var(idata, "mu_tok")  # (S,)
    sigma_tok = flatten_posterior_var(idata, "sigma_tok")  # (S,)
    n_draws = len(mu_tok)
    n_test = len(test_df)
    mu = np.broadcast_to(mu_tok[:, None], (n_draws, n_test)).copy()

    def _add_effect(
        col: str,
        train_labels: tuple[str, ...],
        var_name: str,
        sigma_name: str,
        default_sigma: float = 0.75,
    ) -> None:
        if var_name not in idata.posterior:
            return
        draws = flatten_posterior_var(idata, var_name)
        sigma_draws = (
            flatten_posterior_var(idata, sigma_name)
            if sigma_name in idata.posterior
            else np.full(n_draws, default_sigma, dtype=np.float64)
        )
        label_map = {str(k): idx for idx, k in enumerate(train_labels)}
        unseen_cache: dict[str, np.ndarray] = {}
        for j, lbl in enumerate(test_df[col].astype(str).tolist()):
            if lbl in label_map:
                mu[:, j] += draws[:, label_map[lbl]]
            else:
                if lbl not in unseen_cache:
                    unseen_cache[lbl] = rng.normal(0.0, np.maximum(sigma_draws, 1e-6))
                mu[:, j] += unseen_cache[lbl]

    _add_effect("model", train_design.models, "psi", "sigma_psi", default_sigma=1.5)
    if include_suite_effects and "alpha_tok_suite" in idata.posterior:
        _add_effect("suite", train_design.suites, "alpha_tok_suite", "sigma_suite_tok", default_sigma=1.0)
    if include_scaffold_effects and "beta_tok_scaffold" in idata.posterior:
        _add_effect("scaffold", train_design.scaffolds, "beta_tok_scaffold", "sigma_scaffold_tok", default_sigma=1.0)
    if include_task_family_effects and "u_fam_tok" in idata.posterior:
        _add_effect("task_family", train_design.task_families, "u_fam_tok", "sigma_fam_tok", default_sigma=0.75)
    if include_task_effects and "v_task_tok" in idata.posterior:
        _add_effect("task_id", train_design.tasks, "v_task_tok", "sigma_task_tok", default_sigma=0.75)

    if include_horizon_term and "kappa_model" in idata.posterior:
        h = np.log2(test_df["human_minutes"].to_numpy(dtype=np.float64)) - float(train_design.log2_human_minutes_mean)
        kappas = flatten_posterior_var(idata, "kappa_model")
        m_map = {str(k): idx for idx, k in enumerate(train_design.models)}
        mean_k = kappas.mean(axis=1)
        for j, lbl in enumerate(test_df["model"].astype(str).tolist()):
            k_vec = kappas[:, m_map[lbl]] if lbl in m_map else mean_k
            mu[:, j] += k_vec * h[j]

    if "beta_dur_cov" in idata.posterior:
        if X_dur_cov_test is None:
            raise ValueError("Posterior contains `beta_dur_cov` but `X_dur_cov_test` was not supplied.")
        x_te = np.asarray(X_dur_cov_test, dtype=np.float64)
        b_dur = flatten_posterior_var(idata, "beta_dur_cov")
        if x_te.ndim != 2 or x_te.shape != (n_test, b_dur.shape[1]):
            raise ValueError(f"X_dur_cov_test shape {x_te.shape} != expected ({n_test}, {b_dur.shape[1]}).")
        if not np.all(np.isfinite(x_te)):
            raise ValueError("X_dur_cov_test contains non-finite values.")
        mu += b_dur @ x_te.T

    return mu, np.maximum(sigma_tok, 1e-6)


def censored_lognormal_lpd_from_draws(
    observed_duration: np.ndarray,
    event_observed: np.ndarray,
    mu_draws: np.ndarray,
    sigma_draws: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact posterior predictive censored LogNormal log density `log mean_s p(t_i, e_i | mu_i^(s), sigma^(s))`.

    For uncensored (`event==1`): `log p_T(t) = -0.5*log(2*pi) - log(sigma) - 0.5*((log t - mu)/sigma)^2 - log(t)`.
    For right-censored (`event==0`): `log S_T(t) = log Phi(-(log t - mu) / sigma) = log_ndtr(-z)`.
    Units: exact nats per observation (LogNormal density on original positive duration scale).
    """
    t = np.asarray(observed_duration, dtype=np.float64)
    ev = np.asarray(event_observed, dtype=bool)
    mu = np.asarray(mu_draws, dtype=np.float64)
    sig = np.asarray(sigma_draws, dtype=np.float64)
    if np.any(~np.isfinite(t)) or np.any(t <= 0.0):
        raise ValueError("observed_duration must be strictly positive and finite.")
    if mu.ndim != 2 or mu.shape[1] != len(t):
        raise ValueError(f"mu_draws shape {mu.shape} incompatible with n_obs={len(t)}.")
    if sig.ndim != 1 or len(sig) != mu.shape[0] or np.any(sig <= 0.0):
        raise ValueError("sigma_draws must be 1D strictly positive with length == n_draws.")

    log_t = np.log(t)
    z = (log_t[None, :] - mu) / sig[:, None]
    log_pdf = -0.5 * math.log(2.0 * math.pi) - np.log(sig)[:, None] - 0.5 * (z**2) - log_t[None, :]
    log_surv = log_ndtr(-z)
    log_lik = np.where(ev[None, :], log_pdf, log_surv)
    lpd_obs = logsumexp(log_lik, axis=0) - math.log(mu.shape[0])
    return float(lpd_obs.mean()), lpd_obs


def paired_original_unit_bootstrap_diff(
    unit_ids: Sequence[Any],
    baseline_scores: np.ndarray,
    midas_scores: np.ndarray,
    *,
    higher_is_better: bool = False,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    n_boot: int = FROZEN_BOOTSTRAP_REPS,
) -> dict[str, Any]:
    """Paired bootstrap over original units in repeated-CV (averages all seed copies per unit first).

    Guarantees each original cycle/account/defendant has weight 1 regardless of split-seed count
    (never treating S repeated CV appearances as S independent observations).
    When `higher_is_better=True` (e.g. continuous/censored lpd), reports `delta_midas_minus_base`.
    """
    b_arr = np.asarray(baseline_scores, dtype=np.float64)
    m_arr = np.asarray(midas_scores, dtype=np.float64)
    df_u = pd.DataFrame({"uid": [str(u) for u in unit_ids], "b": b_arr, "m": m_arr})
    per_unit = df_u.groupby("uid", sort=True, as_index=False).agg(b=("b", "mean"), m=("m", "mean"), n_copies=("b", "size"))
    ub = per_unit["b"].to_numpy(dtype=np.float64)
    um = per_unit["m"].to_numpy(dtype=np.float64)
    n_u = len(per_unit)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    b_boot = ub[idx].mean(axis=1)
    m_boot = um[idx].mean(axis=1)
    diff_boot = m_boot - b_boot

    b_pt = float(ub.mean())
    m_pt = float(um.mean())
    diff_pt = m_pt - b_pt
    out: dict[str, Any] = {
        "n_original_units": n_u,
        "copies_per_unit_min": int(per_unit["n_copies"].min()),
        "copies_per_unit_max": int(per_unit["n_copies"].max()),
        "bootstrap_seed": int(seed),
        "bootstrap_reps": int(n_boot),
        "baseline_mean": b_pt,
        "midas_mean": m_pt,
        "diff_midas_minus_base": diff_pt,
        "diff_se": float(np.std(diff_boot, ddof=1)),
        "diff_ci95_lo": float(np.quantile(diff_boot, 0.025)),
        "diff_ci95_hi": float(np.quantile(diff_boot, 0.975)),
    }
    if not higher_is_better:
        rel_pt = (b_pt - m_pt) / b_pt if b_pt > 0.0 else math.nan
        rel_boot = np.where(b_boot > 0.0, (b_boot - m_boot) / b_boot, np.nan)
        out["rel_gain_point"] = float(rel_pt)
        out["rel_gain_ci95_lo"] = float(np.nanquantile(rel_boot, 0.025))
        out["rel_gain_ci95_hi"] = float(np.nanquantile(rel_boot, 0.975))
    return out


def predict_judge_bt_draws(
    idata: Any,
    train_design: Any,
    test_df: pd.DataFrame,
    *,
    judge_col: str = "judge_group",
    include_position_bias: bool = True,
    include_judge_temperature: bool = True,
    seed: int = FROZEN_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Compute held-out pairwise probability draws `(n_draws, n_test)` from `judge_bt_midas`.

    Maps strictly by training `models` and `judges` coordinates. Unseen entities receive
    shared per-draw prior samples (`theta ~ Normal(0, sigma_theta_s^2)`), and unseen judge
    groups receive shared per-draw prior samples (`log_kappa ~ Normal(0, 0.7^2)`,
    `beta_pos ~ Normal(0, 0.5^2)`).
    """
    rng = np.random.default_rng(seed)
    theta_draws = flatten_posterior_var(idata, "theta")  # (S, M)
    sigma_theta = flatten_posterior_var(idata, "sigma_theta")  # (S,)
    n_draws = len(sigma_theta)
    n_test = len(test_df)

    m_map = {str(k): idx for idx, k in enumerate(train_design.models)}
    j_map = {str(k): idx for idx, k in enumerate(train_design.judges)}

    has_kappa = include_judge_temperature and "kappa_judge" in idata.posterior
    kappa_draws = flatten_posterior_var(idata, "kappa_judge") if has_kappa else None
    has_pos = include_position_bias and "beta_pos" in idata.posterior
    pos_draws = flatten_posterior_var(idata, "beta_pos") if has_pos else None

    unseen_theta: dict[str, np.ndarray] = {}
    unseen_kappa: dict[str, np.ndarray] = {}
    unseen_pos: dict[str, np.ndarray] = {}

    def _get_theta(lbl: str) -> np.ndarray:
        if lbl in m_map:
            return theta_draws[:, m_map[lbl]]
        if lbl not in unseen_theta:
            unseen_theta[lbl] = rng.normal(0.0, np.maximum(sigma_theta, 1e-6))
        return unseen_theta[lbl]

    def _get_kappa(lbl: str) -> np.ndarray:
        if not has_kappa or kappa_draws is None:
            return np.ones(n_draws, dtype=np.float64)
        if lbl in j_map:
            return kappa_draws[:, j_map[lbl]]
        if lbl not in unseen_kappa:
            unseen_kappa[lbl] = np.exp(rng.normal(0.0, 0.7, size=n_draws))
        return unseen_kappa[lbl]

    def _get_pos(lbl: str) -> np.ndarray:
        if not has_pos or pos_draws is None:
            return np.zeros(n_draws, dtype=np.float64)
        if lbl in j_map:
            return pos_draws[:, j_map[lbl]]
        if lbl not in unseen_pos:
            unseen_pos[lbl] = rng.normal(0.0, 0.5, size=n_draws)
        return unseen_pos[lbl]

    a_vals = test_df["model_a"].astype(str).tolist()
    b_vals = test_df["model_b"].astype(str).tolist()
    j_vals = test_df[judge_col].astype(str).tolist() if judge_col in test_df.columns else ["human"] * n_test

    eta = np.zeros((n_draws, n_test), dtype=np.float64)
    for i in range(n_test):
        t_a = _get_theta(a_vals[i])
        t_b = _get_theta(b_vals[i])
        kap = _get_kappa(j_vals[i])
        pos = _get_pos(j_vals[i])
        eta[:, i] = kap * (t_a - t_b) + pos

    return expit(eta)


def check_convergence_gate(
    idata: Any,
    headline_vars: Sequence[str],
    *,
    max_rhat: float = 1.02,
    min_ess: float = 200.0,
    max_divergences: int = 0,
) -> dict[str, Any]:
    """Check pre-committed DAIRA-20 convergence gate strictly on ALL required headline vars (R02-F02).

    Fails loudly (with explicit `failure_reasons`) if:
    - `headline_vars` is empty or ANY requested variable is absent from `idata.posterior`;
    - ANY component of `r_hat`, `ess_bulk`, or `ess_tail` is missing or non-finite (NaN/inf);
    - `sample_stats` or `diverging` is missing or contains non-finite values;
    - Any threshold (`max_rhat`, `min_ess`, `max_divergences`) is violated.
    """
    import arviz as az

    req_vars = list(headline_vars)
    failure_reasons: list[str] = []

    if not req_vars:
        failure_reasons.append("empty_headline_vars")

    posterior = getattr(idata, "posterior", None)
    if posterior is None:
        return {
            "headline_vars": req_vars,
            "missing_vars": req_vars,
            "max_rhat": math.nan,
            "min_ess_bulk": math.nan,
            "min_ess_tail": math.nan,
            "divergences": None,
            "passed_gate": False,
            "failure_reasons": ["missing_posterior_group"],
        }

    missing_vars = [v for v in req_vars if v not in posterior]
    if missing_vars:
        failure_reasons.extend(f"missing_posterior_var:{v}" for v in missing_vars)

    sample_stats = getattr(idata, "sample_stats", None)
    if sample_stats is None or "diverging" not in sample_stats:
        divs: int | None = None
        failure_reasons.append("missing_diverging_stat")
    else:
        div_vals = np.asarray(sample_stats["diverging"].values)
        if not np.all(np.isfinite(div_vals)):
            divs = None
            failure_reasons.append("nonfinite_diverging_stat")
        else:
            divs = int(div_vals.sum())
            if divs > max_divergences:
                failure_reasons.append(f"divergences_exceeded:{divs}>{max_divergences}")

    present = [v for v in req_vars if v in posterior]
    rhat_max = math.nan
    ess_bulk_min = math.nan
    ess_tail_min = math.nan

    if present:
        summary = az.summary(idata, var_names=present)
        for col, label in (("r_hat", "r_hat"), ("ess_bulk", "ess_bulk"), ("ess_tail", "ess_tail")):
            if col not in summary.columns:
                failure_reasons.append(f"missing_diagnostic_col:{label}")
                continue
            vals = summary[col].to_numpy(dtype=np.float64)
            if len(vals) == 0 or not np.all(np.isfinite(vals)):
                failure_reasons.append(f"nonfinite_diagnostic:{label}")
                continue
            if col == "r_hat":
                rhat_max = float(np.max(vals))
                if rhat_max > max_rhat:
                    failure_reasons.append(f"rhat_exceeded:{rhat_max:.4f}>{max_rhat}")
            elif col == "ess_bulk":
                ess_bulk_min = float(np.min(vals))
                if ess_bulk_min < min_ess:
                    failure_reasons.append(f"ess_bulk_below_min:{ess_bulk_min:.1f}<{min_ess}")
            elif col == "ess_tail":
                ess_tail_min = float(np.min(vals))
                if ess_tail_min < min_ess:
                    failure_reasons.append(f"ess_tail_below_min:{ess_tail_min:.1f}<{min_ess}")

    passed = len(failure_reasons) == 0
    return {
        "headline_vars": req_vars,
        "missing_vars": missing_vars,
        "max_rhat": rhat_max,
        "min_ess_bulk": ess_bulk_min,
        "min_ess_tail": ess_tail_min,
        "divergences": divs,
        "passed_gate": bool(passed),
        "failure_reasons": failure_reasons,
    }


def sample_agent_midas_worker(
    design: Any,
    config: Any,
    seed_offset: int,
    chains: int,
    tune: int,
    draws: int,
    target_accept: float,
    sampler_seed: int,
) -> Any:
    """Top-level spawn-safe worker for sampling `agent_midas` under a hard wall-clock deadline."""
    import pymc as pm

    from midas_eval.models.agent_midas import build_agent_midas_model

    model = build_agent_midas_model(design, config=config)
    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=sampler_seed + seed_offset,
            nuts_sampler="nutpie",
            target_accept=target_accept,
            progressbar=False,
        )


def sample_judge_bt_worker(
    design: Any,
    model_kwargs: dict[str, Any],
    seed_offset: int,
    chains: int,
    tune: int,
    draws: int,
    target_accept: float,
    sampler_seed: int,
) -> Any:
    """Top-level spawn-safe worker for sampling `judge_bt_midas` under a hard wall-clock deadline."""
    from midas_eval.models.judge_bt_midas import fit_judge_bt_midas

    _, idata = fit_judge_bt_midas(
        design,
        **model_kwargs,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_seed=sampler_seed + seed_offset,
    )
    return idata


def _deadline_worker_entry(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], out_path: str) -> None:
    """Top-level spawn-safe worker wrapper for hard deadline enforcement (R02-F01)."""
    try:
        res = fn(*args, **kwargs)
        Path(out_path).write_bytes(pickle.dumps(("ok", res)))
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - surfaced to parent
        Path(out_path).write_bytes(pickle.dumps(("err", f"{type(exc).__name__}: {exc}")))


def run_with_hard_deadline(
    fn: Callable[..., Any],
    *,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    timeout_sec: float,
) -> tuple[bool, Any, float]:
    """Execute a picklable callable in a cancellable spawned process with a hard wall-clock cap.

    Wall-clock deadline includes both compilation and execution inside the worker process.
    Returns `(completed_within_cap, result_or_none, elapsed_sec)`. When the deadline expires,
    the worker is terminated (`proc.terminate(); proc.join()`) and cleaned up immediately.
    """
    if timeout_sec <= 0.0:
        return False, None, 0.0

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="daira20_cap_") as tmpdir:
        out_path = Path(tmpdir) / "result.pkl"
        proc = ctx.Process(
            target=_deadline_worker_entry,
            args=(fn, args, dict(kwargs or {}), str(out_path)),
        )
        t0 = time.perf_counter()
        proc.start()
        proc.join(timeout=timeout_sec)
        elapsed = time.perf_counter() - t0
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
            if proc.is_alive():  # pragma: no cover
                proc.kill()
                proc.join(timeout=2.0)
            return False, None, elapsed

        if not out_path.is_file():
            raise RuntimeError(f"Deadline worker exited with code {proc.exitcode} without writing output.")
        tag, payload = pickle.loads(out_path.read_bytes())
        if tag == "err":
            raise RuntimeError(f"Deadline worker failed: {payload}")
        return True, payload, elapsed


def run_with_convergence_retry(
    fit_fn: Callable[[int, int, int, float, int], Any],
    headline_vars: Sequence[str],
    *,
    attempts: Sequence[Mapping[str, Any]] | None = None,
    max_rhat: float = 1.02,
    min_ess: float = 200.0,
    max_divergences: int = 0,
    enforce_hard_deadline: bool = False,
) -> tuple[str, Any, list[dict[str, Any]]]:
    """Execute the finite 2-attempt convergence-only retry schedule (never score-triggered).

    When `enforce_hard_deadline=True`, `fit_fn` must be a top-level picklable callable and is
    executed inside a cancellable child process terminated immediately at `runtime_cap_sec`
    (wall-clock includes compilation + sampling). Regardless of mode, any attempt hitting its
    runtime cap terminates immediately with `RUNTIME_CAPPED` and NEVER escalates to Attempt 2.
    """
    schedule = list(
        attempts
        or [
            {"attempt": 1, "chains": 4, "tune": 1000, "draws": 1000, "target_accept": 0.90, "sampler_seed": 20261207, "runtime_cap_sec": 600.0},
            {"attempt": 2, "chains": 4, "tune": 1500, "draws": 1000, "target_accept": 0.95, "sampler_seed": 20261208, "runtime_cap_sec": 900.0},
        ]
    )
    logs: list[dict[str, Any]] = []
    last_idata: Any = None

    for cfg in schedule:
        cap = float(cfg["runtime_cap_sec"])
        call_args = (
            int(cfg["chains"]),
            int(cfg["tune"]),
            int(cfg["draws"]),
            float(cfg["target_accept"]),
            int(cfg["sampler_seed"]),
        )
        if enforce_hard_deadline:
            completed, idata, elapsed = run_with_hard_deadline(fit_fn, args=call_args, timeout_sec=cap)
            if not completed:
                logs.append(
                    {
                        "attempt": int(cfg["attempt"]),
                        "chains": int(cfg["chains"]),
                        "tune": int(cfg["tune"]),
                        "draws": int(cfg["draws"]),
                        "target_accept": float(cfg["target_accept"]),
                        "sampler_seed": int(cfg["sampler_seed"]),
                        "runtime_cap_sec": cap,
                        "elapsed_sec": round(elapsed, 3),
                        "hard_deadline_enforced": True,
                        "terminated_at_deadline": True,
                        "passed_gate": False,
                        "failure_reasons": ["runtime_cap_exceeded_hard_terminated"],
                    }
                )
                return "RUNTIME_CAPPED", None, logs
        else:
            t0 = time.perf_counter()
            idata = fit_fn(*call_args)
            elapsed = time.perf_counter() - t0

        last_idata = idata
        diag = check_convergence_gate(
            idata,
            headline_vars,
            max_rhat=max_rhat,
            min_ess=min_ess,
            max_divergences=max_divergences,
        )
        entry = {
            "attempt": int(cfg["attempt"]),
            "chains": int(cfg["chains"]),
            "tune": int(cfg["tune"]),
            "draws": int(cfg["draws"]),
            "target_accept": float(cfg["target_accept"]),
            "sampler_seed": int(cfg["sampler_seed"]),
            "runtime_cap_sec": cap,
            "elapsed_sec": round(elapsed, 3),
            "hard_deadline_enforced": bool(enforce_hard_deadline),
            "terminated_at_deadline": False,
            **diag,
        }
        logs.append(entry)

        if elapsed > cap:
            entry["passed_gate"] = False
            entry["failure_reasons"] = [*entry.get("failure_reasons", []), "runtime_cap_exceeded_post_fit"]
            return "RUNTIME_CAPPED", None, logs
        if diag["passed_gate"]:
            return "VALID_CONVERGED", last_idata, logs

    return "CONVERGENCE_FAILED", last_idata, logs
