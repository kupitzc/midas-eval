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
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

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
    seed: int = FROZEN_BOOTSTRAP_SEED,
    n_boot: int = FROZEN_BOOTSTRAP_REPS,
) -> dict[str, float]:
    """Paired cluster bootstrap on loss difference (midas - baseline; negative = MIDAS better).

    Aggregates weighted loss sums per unique observational cluster unit first so that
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
    point_rel_gain = (point_base - point_midas) / point_base if point_base > 0.0 else math.nan

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    tot_w = wg[idx].sum(axis=1)
    boot_base = wb[idx].sum(axis=1) / tot_w
    boot_midas = wm[idx].sum(axis=1) / tot_w
    boot_diff = boot_midas - boot_base
    boot_rel = np.where(boot_base > 0.0, (boot_base - boot_midas) / boot_base, np.nan)

    return {
        "n_clusters": int(n_clusters),
        "bootstrap_seed": int(seed),
        "bootstrap_reps": int(n_boot),
        "baseline_mean": point_base,
        "midas_mean": point_midas,
        "diff_midas_minus_base": point_diff,
        "diff_se": float(np.std(boot_diff, ddof=1)) if n_boot > 1 else 0.0,
        "diff_ci95_lo": float(np.quantile(boot_diff, 0.025)),
        "diff_ci95_hi": float(np.quantile(boot_diff, 0.975)),
        "rel_gain_point": point_rel_gain,
        "rel_gain_ci95_lo": float(np.nanquantile(boot_rel, 0.025)),
        "rel_gain_ci95_hi": float(np.nanquantile(boot_rel, 0.975)),
    }


@dataclass(frozen=True)
class L2LogisticFit:
    """Deterministic L2-penalized logistic regression parameters."""

    intercept: float
    coef: np.ndarray
    l2_penalty: float
    converged: bool


def fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_penalty: float = 1.0,
    sample_weight: np.ndarray | None = None,
    fit_intercept: bool = True,
) -> L2LogisticFit:
    """Fit L2-penalized logistic regression via L-BFGS-B with exact analytical gradients.

    Intercept (if enabled) is unpenalized; L2 penalty applies as `0.5 * l2_penalty * ||w||^2`.
    Supports fractional/weighted binary targets via `sample_weight` or binomial counts by
    passing repeated success/failure rows with count weights.
    """
    X_arr = np.asarray(X, dtype=np.float64)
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
            eta = b0 + X_arr @ beta
        else:
            b0 = 0.0
            beta = params
            eta = X_arr @ beta
        p = expit(eta)
        # Stable log-loss: sum w * (logaddexp(0, eta) - y * eta)
        loss = float(np.sum(w_arr * (np.logaddexp(0.0, eta) - y_arr * eta))) + 0.5 * l2_penalty * float(np.dot(beta, beta))
        resid = w_arr * (p - y_arr)
        g_beta = X_arr.T @ resid + l2_penalty * beta
        if fit_intercept:
            grad = np.concatenate(([float(np.sum(resid))], g_beta))
        else:
            grad = g_beta
        return loss, grad

    res = minimize(_obj_and_grad, x0=x0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12})
    if fit_intercept:
        return L2LogisticFit(
            intercept=float(res.x[0]),
            coef=np.asarray(res.x[1:], dtype=np.float64),
            l2_penalty=float(l2_penalty),
            converged=bool(res.success),
        )
    return L2LogisticFit(
        intercept=0.0,
        coef=np.asarray(res.x, dtype=np.float64),
        l2_penalty=float(l2_penalty),
        converged=bool(res.success),
    )


def predict_l2_logistic(fit: L2LogisticFit, X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    return clip_probs(expit(fit.intercept + X_arr @ fit.coef))


def flatten_posterior_var(idata: Any, name: str) -> np.ndarray:
    """Flatten (chain, draw, ...) posterior array to (n_draws, ...)."""
    arr = np.asarray(idata.posterior[name].values, dtype=np.float64)
    return arr.reshape((-1, *arr.shape[2:]))


def predict_agent_midas_draws(
    idata: Any,
    train_design: Any,
    test_df: pd.DataFrame,
    *,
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

    return expit(eta)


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
    """Check pre-committed DAIRA-20 convergence gate on named headline variables."""
    import arviz as az

    present = [v for v in headline_vars if v in idata.posterior]
    summary = az.summary(idata, var_names=present) if present else az.summary(idata)
    rhat_max = float(summary["r_hat"].max()) if "r_hat" in summary else math.nan
    ess_bulk_min = float(summary["ess_bulk"].min()) if "ess_bulk" in summary else math.nan
    ess_tail_min = float(summary["ess_tail"].min()) if "ess_tail" in summary else math.nan
    divs = int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else 0

    passed = (
        math.isfinite(rhat_max)
        and rhat_max <= max_rhat
        and math.isfinite(ess_bulk_min)
        and ess_bulk_min >= min_ess
        and math.isfinite(ess_tail_min)
        and ess_tail_min >= min_ess
        and divs <= max_divergences
    )
    return {
        "headline_vars": list(present),
        "max_rhat": rhat_max,
        "min_ess_bulk": ess_bulk_min,
        "min_ess_tail": ess_tail_min,
        "divergences": divs,
        "passed_gate": bool(passed),
    }


def run_with_convergence_retry(
    fit_fn: Callable[[int, int, int, float, int], Any],
    headline_vars: Sequence[str],
    *,
    attempts: Sequence[Mapping[str, Any]] | None = None,
    max_rhat: float = 1.02,
    min_ess: float = 200.0,
    max_divergences: int = 0,
) -> tuple[str, Any, list[dict[str, Any]]]:
    """Execute the finite 2-attempt convergence-only retry schedule (never score-triggered).

    Attempt 1 runtime cap rule: if Attempt 1 exceeds `runtime_cap_sec`, terminate immediately
    with `RUNTIME_CAPPED` rather than escalating to a heavier Attempt 2.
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
        t0 = time.perf_counter()
        idata = fit_fn(
            int(cfg["chains"]),
            int(cfg["tune"]),
            int(cfg["draws"]),
            float(cfg["target_accept"]),
            int(cfg["sampler_seed"]),
        )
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
            "runtime_cap_sec": float(cfg["runtime_cap_sec"]),
            "elapsed_sec": round(elapsed, 3),
            **diag,
        }
        logs.append(entry)

        if elapsed > float(cfg["runtime_cap_sec"]):
            return "RUNTIME_CAPPED", last_idata, logs
        if diag["passed_gate"]:
            return "VALID_CONVERGED", last_idata, logs

    return "CONVERGENCE_FAILED", last_idata, logs
