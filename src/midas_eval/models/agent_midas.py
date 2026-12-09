"""Joint Hierarchical IRT + Right-Censored Compute MIDAS Model (PyMC 6 + nutpie).

Data -> Artifact Seam (Stage 2: Indexed Design -> Joint Capability & Compute Fit)
---------------------------------------------------------------------------------
Why this file exists:
    Comparing AI agents by raw pass rate conflates model ability with task
    difficulty, task duration, and scaffold differences; comparing average token
    counts breaks whenever runs hit a hard timeout or budget ceiling. This module
    pools trial-level binary outcomes and compute expenditure inside one joint
    hierarchical Bayesian model:
      - Accuracy submodel: logistic IRT over model capability, task-horizon
        decay slope, scaffold/suite offsets, and task-family/task difficulty.
      - Compute submodel: log-normal expenditure with exact survival likelihood
        (``pm.logccdf``) on right-censored timeout/token-limit trials.
      - Optional LKJ-Cholesky coupling between model capability and compute burn,
        plus exact sufficient-statistic compression and 1D marginalization hooks.

Where to look first:
    - ``AgentMidasConfig``: toggles for ablations (accuracy-only vs. joint,
      coupling, task/family hierarchy, and exact compression/marginalization).
    - ``compute_naive_baselines``: unpooled comparison baselines for bracketing.
    - ``build_agent_midas_model`` / ``fit_agent_midas``: PyMC graph + sampling.
    - ``summarize_agent_posteriors`` & ``compute_*_ppc_table``: interpretable
      posterior summaries and unit-matched posterior predictive checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from midas_eval.design import IndexedAgentDesign
from midas_eval.models.marginalization import (
    compress_uncensored_lognormal_cells,
    compressed_normal_logp_pytensor,
    gaussian_intercept_marginal_logp_pytensor,
    gh_binary_intercept_marginal_logp_pytensor,
    gh_censored_normal_intercept_marginal_logp_pytensor,
)


@dataclass(frozen=True)
class AgentMidasConfig:
    """Configuration for Track A hierarchical Bayesian MIDAS (v0.2 + v0.3 opt-in extensions)."""

    include_compute_submodel: bool = True
    couple_model_effects: bool = True
    include_model_horizon_slopes: bool = True
    include_scaffold_effects: bool = True
    include_suite_effects: bool = True
    include_task_family_effects: bool = True
    include_task_effects: bool = True
    use_binomial_aggregation: bool | None = None
    store_trial_probs: bool | None = None
    lkj_eta: float = 2.0
    include_accuracy_submodel: bool = True
    include_covariates: bool = False
    cov_prior_sd: float | tuple[float, ...] = 1.0
    include_dur_covariates: bool = False
    dur_cov_prior_sd: float | tuple[float, ...] = 1.0
    compress_uncensored_compute: bool = False
    marginalize_task_effects: bool = False
    marginalize_gh_nodes: int = 31
    model_effect_parameterization: str = "non_centered"
    sigma_theta_prior_sd: float = 1.5
    sigma_psi_prior_sd: float = 1.5


def _resolve_cov_prior_sd(sd_spec: float | tuple[float, ...], n_cov: int, label: str) -> float | np.ndarray:
    if isinstance(sd_spec, (int, float)) and not isinstance(sd_spec, bool):
        val = float(sd_spec)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label} must be finite and > 0; got {sd_spec}.")
        return val
    arr = np.asarray(sd_spec, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n_cov or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{label} tuple must have length {n_cov} with strictly positive finite values.")
    return arr


def compute_naive_baselines(design: IndexedAgentDesign) -> pd.DataFrame:
    """Compute naive summary baselines (raw pass rate & unpooled per-model logistic H50).

    Used as the reference comparator against hierarchical MIDAS pooling.
    """
    rows = []
    for m_idx, model in enumerate(design.models):
        mask = design.model_idx == m_idx
        y_m = design.y[mask]
        h_m = design.log2_human_minutes_centered[mask]
        raw_pass = float(y_m.mean())

        # Unpooled L2-regularized logistic fit: logit(p) = a - exp(b) * h
        def neg_log_lik(
            params: np.ndarray,
            y_vec: np.ndarray = y_m,
            h_vec: np.ndarray = h_m,
        ) -> float:
            a, log_slope = params
            eta = a - np.exp(log_slope) * h_vec
            # Numerically stable binary cross-entropy + weak ridge penalty
            ll = np.sum(y_vec * eta - np.logaddexp(0.0, eta))
            penalty = 0.05 * (a**2 + (log_slope + 0.35) ** 2)
            return float(-ll + penalty)

        res = minimize(neg_log_lik, x0=np.array([0.0, -0.35]), method="BFGS")
        a_hat, log_slope_hat = float(res.x[0]), float(res.x[1])
        slope_hat = float(np.exp(log_slope_hat))
        h50_unpooled = float(2.0 ** (design.log2_human_minutes_mean + a_hat / slope_hat))

        tok_m = design.log_compute[mask & design.has_compute]
        median_tok = float(np.exp(np.median(tok_m))) if len(tok_m) > 0 else np.nan
        cens_rate = float(design.is_right_censored[mask].mean())

        rows.append(
            {
                "model": model,
                "n_trials": int(mask.sum()),
                "naive_pass_rate": raw_pass,
                "unpooled_theta_logit": a_hat,
                "unpooled_slope": slope_hat,
                "unpooled_h50_minutes": h50_unpooled,
                "naive_median_compute": median_tok,
                "censored_rate": cens_rate,
            }
        )

    out = pd.DataFrame(rows)
    out["naive_pass_rank"] = out["naive_pass_rate"].rank(ascending=False, method="min").astype(int)
    out["unpooled_h50_rank"] = out["unpooled_h50_minutes"].rank(ascending=False, method="min").astype(int)
    return out


def build_agent_midas_model(
    design: IndexedAgentDesign,
    config: AgentMidasConfig | None = None,
):
    """Build the PyMC Track A Joint Hierarchical IRT + Censored Compute MIDAS model."""
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ImportError as exc:
        raise ImportError(
            "PyMC is required for Bayesian MIDAS fitting. Install with: "
            "`uv sync --python 3.12 --extra bayes`"
        ) from exc

    cfg = config or AgentMidasConfig()
    n_obs = len(design.model_idx)
    use_acc = bool(cfg.include_accuracy_submodel)
    use_compute = cfg.include_compute_submodel and int(design.has_compute.sum()) > 0
    if not use_acc and not use_compute:
        raise ValueError("At least one of accuracy or compute/duration submodel must be active.")
    if use_acc and (design.y is None or not np.all((design.y == 0) | (design.y == 1))):
        raise ValueError("include_accuracy_submodel=True requires binary design.y in {0, 1}.")
    couple_effects = use_acc and use_compute and cfg.couple_model_effects

    use_cov = use_acc and cfg.include_covariates
    if use_cov:
        if design.X_cov is None or design.X_cov.ndim != 2 or design.X_cov.shape[0] != n_obs or design.X_cov.shape[1] == 0:
            raise ValueError("include_covariates=True requires finite 2D design.X_cov with shape (n_obs, n_cov > 0).")
        if not np.all(np.isfinite(design.X_cov)):
            raise ValueError("design.X_cov contains non-finite values.")
        cov_sd = _resolve_cov_prior_sd(cfg.cov_prior_sd, design.X_cov.shape[1], "cov_prior_sd")
    else:
        cov_sd = 1.0

    use_dur_cov = use_compute and cfg.include_dur_covariates
    if use_dur_cov:
        if (
            design.X_dur_cov is None
            or design.X_dur_cov.ndim != 2
            or design.X_dur_cov.shape[0] != n_obs
            or design.X_dur_cov.shape[1] == 0
        ):
            raise ValueError(
                "include_dur_covariates=True requires finite 2D design.X_dur_cov with shape (n_obs, n_dur_cov > 0)."
            )
        if not np.all(np.isfinite(design.X_dur_cov)):
            raise ValueError("design.X_dur_cov contains non-finite values.")
        dur_cov_sd = _resolve_cov_prior_sd(cfg.dur_cov_prior_sd, design.X_dur_cov.shape[1], "dur_cov_prior_sd")
    else:
        dur_cov_sd = 1.0

    # Default to row-level Bernoulli when X_cov is active; preserve Binomial default when X_cov is absent.
    use_binom = (not use_cov) if cfg.use_binomial_aggregation is None else bool(cfg.use_binomial_aggregation)
    # Avoid materializing multi-GB per-trial deterministic `p_acc` arrays for large X_cov models unless requested;
    # legacy X_cov=None row-level path preserves `p_acc` bit-for-bit identical to v0.1.1.
    store_p_acc = (not use_cov) if cfg.store_trial_probs is None else bool(cfg.store_trial_probs)

    coords: dict[str, object] = {
        "model": list(design.models),
        "scaffold": list(design.scaffolds),
        "suite": list(design.suites),
        "task_family": list(design.task_families),
        "task": list(design.tasks),
        "trial": np.arange(n_obs),
    }
    if use_cov and design.X_cov is not None:
        coords["cov"] = (
            list(design.cov_names)
            if len(design.cov_names) == design.X_cov.shape[1]
            else [f"cov_{k}" for k in range(design.X_cov.shape[1])]
        )
    if use_dur_cov and design.X_dur_cov is not None:
        coords["dur_cov"] = (
            list(design.dur_cov_names)
            if len(design.dur_cov_names) == design.X_dur_cov.shape[1]
            else [f"dur_cov_{k}" for k in range(design.X_dur_cov.shape[1])]
        )

    h = design.log2_human_minutes_centered

    with pm.Model(coords=coords) as model:
        # Global intercepts & horizon slope baseline
        if use_acc:
            mu_acc = pm.Normal("mu_acc", mu=0.0, sigma=1.5)
            lambda_0 = pm.Normal("lambda_0", mu=-0.35, sigma=0.75)

        if use_compute:
            obs_tok = design.log_compute[design.has_compute]
            tok_loc = float(np.median(obs_tok))
            mu_tok = pm.Normal("mu_tok", mu=tok_loc, sigma=2.0)
            sigma_tok = pm.HalfNormal("sigma_tok", sigma=1.0)

        # Model-level latent capability (theta) and compute (psi)
        valid_param_modes = ("non_centered", "zero_sum_non_centered", "centered", "zero_sum_centered")
        if cfg.model_effect_parameterization not in valid_param_modes:
            raise ValueError(
                f"model_effect_parameterization must be one of {valid_param_modes}; "
                f"got {cfg.model_effect_parameterization!r}."
            )
        if not np.isfinite(cfg.sigma_theta_prior_sd) or cfg.sigma_theta_prior_sd <= 0.0:
            raise ValueError(f"sigma_theta_prior_sd must be finite and > 0; got {cfg.sigma_theta_prior_sd}.")
        if not np.isfinite(cfg.sigma_psi_prior_sd) or cfg.sigma_psi_prior_sd <= 0.0:
            raise ValueError(f"sigma_psi_prior_sd must be finite and > 0; got {cfg.sigma_psi_prior_sd}.")

        if couple_effects:
            chol, corr, stds = pm.LKJCholeskyCov(
                "model_chol",
                n=2,
                eta=cfg.lkj_eta,
                sd_dist=pm.HalfNormal.dist(sigma=cfg.sigma_theta_prior_sd),
                compute_corr=True,
            )
            pm.Deterministic("rho_model_cap_compute", corr[0, 1])
            pm.Deterministic("sigma_theta", stds[0])
            pm.Deterministic("sigma_psi", stds[1])
            z_model = pm.Normal("z_model", mu=0.0, sigma=1.0, shape=(len(design.models), 2))
            model_eff = pt.matmul(z_model, chol.T)
            theta_raw = model_eff[:, 0]
            psi_raw = model_eff[:, 1]
        else:
            n_models = len(design.models)
            mode = cfg.model_effect_parameterization
            if use_acc:
                sigma_theta = pm.HalfNormal("sigma_theta", sigma=float(cfg.sigma_theta_prior_sd))
                if mode == "non_centered" or n_models <= 1:
                    z_theta = pm.Normal("z_theta", mu=0.0, sigma=1.0, dims="model")
                    theta_raw = z_theta * sigma_theta
                elif mode == "zero_sum_non_centered":
                    z_theta = pm.ZeroSumNormal("z_theta", sigma=1.0, dims="model")
                    theta_raw = z_theta * sigma_theta
                elif mode == "centered":
                    theta_raw = pm.Normal("theta_raw", mu=0.0, sigma=sigma_theta, dims="model")
                else:  # zero_sum_centered
                    theta_raw = pm.ZeroSumNormal("theta_raw", sigma=sigma_theta, dims="model")
            if use_compute:
                sigma_psi = pm.HalfNormal("sigma_psi", sigma=float(cfg.sigma_psi_prior_sd))
                if mode == "non_centered" or n_models <= 1:
                    z_psi = pm.Normal("z_psi", mu=0.0, sigma=1.0, dims="model")
                    psi_raw = z_psi * sigma_psi
                elif mode == "zero_sum_non_centered":
                    z_psi = pm.ZeroSumNormal("z_psi", sigma=1.0, dims="model")
                    psi_raw = z_psi * sigma_psi
                elif mode == "centered":
                    psi_raw = pm.Normal("psi_raw", mu=0.0, sigma=sigma_psi, dims="model")
                else:  # zero_sum_centered
                    psi_raw = pm.ZeroSumNormal("psi_raw", sigma=sigma_psi, dims="model")

        if use_acc:
            theta = pm.Deterministic("theta", theta_raw, dims="model")
            theta_centered = pm.Deterministic("theta_centered", theta_raw - pt.mean(theta_raw), dims="model")
        if use_compute:
            psi = pm.Deterministic("psi", psi_raw, dims="model")
            pm.Deterministic("psi_centered", psi_raw - pt.mean(psi_raw), dims="model")

        if use_acc:
            # Model-specific horizon decay slopes (strictly positive via exp)
            if cfg.include_model_horizon_slopes and len(design.models) > 1:
                sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=0.5)
                z_gamma = pm.Normal("z_gamma", mu=0.0, sigma=1.0, dims="model")
                gamma = pm.Deterministic("gamma", z_gamma * sigma_gamma, dims="model")
            else:
                gamma = pt.zeros(len(design.models))

            slope_model = pm.Deterministic("slope_model", pt.exp(lambda_0 + gamma), dims="model")

            # Suite & scaffold zero-sum contrasts (explicit identifiability constraints)
            if cfg.include_suite_effects and len(design.suites) > 1:
                alpha_acc_suite = pm.ZeroSumNormal("alpha_acc_suite", sigma=1.0, dims="suite")
            else:
                alpha_acc_suite = pt.zeros(len(design.suites))

            if cfg.include_scaffold_effects and len(design.scaffolds) > 1:
                beta_acc_scaffold = pm.ZeroSumNormal("beta_acc_scaffold", sigma=1.0, dims="scaffold")
            else:
                beta_acc_scaffold = pt.zeros(len(design.scaffolds))

            # Hierarchical task-family and task-level accuracy residuals (non-centered)
            if cfg.include_task_family_effects and len(design.task_families) > 1:
                sigma_fam_acc = pm.HalfNormal("sigma_fam_acc", sigma=1.0)
                z_fam_acc = pm.Normal("z_fam_acc", mu=0.0, sigma=1.0, dims="task_family")
                u_fam_acc = pm.Deterministic("u_fam_acc", z_fam_acc * sigma_fam_acc, dims="task_family")
            else:
                u_fam_acc = pt.zeros(len(design.task_families))

            marginalize_acc_task = bool(
                cfg.marginalize_task_effects and cfg.include_task_effects and len(design.tasks) > 1
            )
            if cfg.include_task_effects and len(design.tasks) > 1:
                sigma_task_acc = pm.HalfNormal("sigma_task_acc", sigma=1.0)
                if marginalize_acc_task:
                    v_task_acc = None
                else:
                    z_task_acc = pm.Normal("z_task_acc", mu=0.0, sigma=1.0, dims="task")
                    v_task_acc = pm.Deterministic("v_task_acc", z_task_acc * sigma_task_acc, dims="task")
            else:
                sigma_task_acc = None
                v_task_acc = pt.zeros(len(design.tasks))

            beta_cov = pm.Normal("beta_cov", mu=0.0, sigma=cov_sd, dims="cov") if use_cov else None

            # Accuracy linear predictor & exact Bernoulli / sufficient-Binomial / GH-marginal likelihood
            if use_binom:
                cell_df = pd.DataFrame(
                    {
                        "m": design.model_idx,
                        "s": design.scaffold_idx if cfg.include_scaffold_effects else np.zeros_like(design.scaffold_idx),
                        "e": design.suite_idx,
                        "f": design.family_idx,
                        "t": design.task_idx,
                        "h": h,
                        "y": design.y,
                    }
                )
                if use_cov and design.X_cov is not None:
                    # Verify X_cov is constant within every grouped cell before allowing Binomial compression
                    for k in range(design.X_cov.shape[1]):
                        cell_df[f"_cov_{k}"] = design.X_cov[:, k]
                    grouped = cell_df.groupby(["m", "s", "e", "f", "t"], sort=False)
                    for k in range(design.X_cov.shape[1]):
                        span = grouped[f"_cov_{k}"].max() - grouped[f"_cov_{k}"].min()
                        if float(span.max()) > 1e-12:
                            raise ValueError(
                                "use_binomial_aggregation=True is invalid when X_cov varies within grouped cells; "
                                "use default use_binomial_aggregation=None or False for row-level Bernoulli."
                            )
                    agg_spec: dict[str, tuple[str, str]] = {"h": ("h", "first"), "n": ("y", "size"), "k": ("y", "sum")}
                    for k in range(design.X_cov.shape[1]):
                        agg_spec[f"_cov_{k}"] = (f"_cov_{k}", "first")
                    agg = grouped.agg(**agg_spec).reset_index()
                    x_cell = agg[[f"_cov_{k}" for k in range(design.X_cov.shape[1])]].to_numpy(dtype=np.float64)
                else:
                    agg = (
                        cell_df.groupby(["m", "s", "e", "f", "t"], sort=False, as_index=False)
                        .agg(h=("h", "first"), n=("y", "size"), k=("y", "sum"))
                    )
                    x_cell = None

                eta_cell = (
                    mu_acc
                    + theta[agg["m"].to_numpy(dtype=int)]
                    - slope_model[agg["m"].to_numpy(dtype=int)] * agg["h"].to_numpy(dtype=float)
                    + alpha_acc_suite[agg["e"].to_numpy(dtype=int)]
                    + beta_acc_scaffold[agg["s"].to_numpy(dtype=int)]
                    + u_fam_acc[agg["f"].to_numpy(dtype=int)]
                )
                if beta_cov is not None and x_cell is not None:
                    eta_cell = eta_cell + pt.dot(x_cell, beta_cov)
                if marginalize_acc_task and sigma_task_acc is not None:
                    pm.Potential(
                        "y_obs",
                        gh_binary_intercept_marginal_logp_pytensor(
                            y_obs=agg["k"].to_numpy(dtype=float),
                            eta_obs=eta_cell,
                            group_idx=agg["t"].to_numpy(dtype=np.int64),
                            n_groups=len(design.tasks),
                            sigma_b=sigma_task_acc,
                            n_nodes=cfg.marginalize_gh_nodes,
                            n_trials=agg["n"].to_numpy(dtype=float),
                        ),
                    )
                else:
                    eta_cell = eta_cell + v_task_acc[agg["t"].to_numpy(dtype=int)]
                    p_cell = pm.math.sigmoid(eta_cell)
                    pm.Binomial(
                        "y_obs",
                        n=agg["n"].to_numpy(dtype=int),
                        p=p_cell,
                        observed=agg["k"].to_numpy(dtype=int),
                    )
            else:
                eta_acc = (
                    mu_acc
                    + theta[design.model_idx]
                    - slope_model[design.model_idx] * h
                    + alpha_acc_suite[design.suite_idx]
                    + beta_acc_scaffold[design.scaffold_idx]
                    + u_fam_acc[design.family_idx]
                )
                if beta_cov is not None and design.X_cov is not None:
                    eta_acc = eta_acc + pt.dot(design.X_cov, beta_cov)
                if marginalize_acc_task and sigma_task_acc is not None:
                    pm.Potential(
                        "y_obs",
                        gh_binary_intercept_marginal_logp_pytensor(
                            y_obs=design.y.astype(np.float64),
                            eta_obs=eta_acc,
                            group_idx=design.task_idx,
                            n_groups=len(design.tasks),
                            sigma_b=sigma_task_acc,
                            n_nodes=cfg.marginalize_gh_nodes,
                        ),
                    )
                else:
                    eta_acc = eta_acc + v_task_acc[design.task_idx]
                    if store_p_acc:
                        p_acc = pm.Deterministic("p_acc", pm.math.sigmoid(eta_acc), dims="trial")
                        pm.Bernoulli("y_obs", p=p_acc, observed=design.y, dims="trial")
                    else:
                        pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta_acc), observed=design.y, dims="trial")

            # Derived estimand: suite/scaffold-marginalized 50% time horizon in minutes
            log2_h50 = design.log2_human_minutes_mean + (mu_acc + theta) / slope_model
            pm.Deterministic("log2_h50", log2_h50, dims="model")
            pm.Deterministic("h50_minutes", pt.power(2.0, log2_h50), dims="model")
            _ = theta_centered

        # Compute / duration submodel with exact right-censoring via normal log-CCDF
        if use_compute:
            # Preserve exact legacy graph on joint accuracy+compute path; gate kappa_* on new duration-only path.
            include_kappa_tok = use_acc or cfg.include_model_horizon_slopes
            if include_kappa_tok:
                kappa_0 = pm.Normal("kappa_0", mu=0.35, sigma=0.5)
                sigma_kappa = pm.HalfNormal("sigma_kappa", sigma=0.3)
                z_kappa = pm.Normal("z_kappa", mu=0.0, sigma=1.0, dims="model")
                kappa_model = pm.Deterministic("kappa_model", kappa_0 + z_kappa * sigma_kappa, dims="model")
            else:
                kappa_model = None

            if cfg.include_suite_effects and len(design.suites) > 1:
                alpha_tok_suite = pm.ZeroSumNormal("alpha_tok_suite", sigma=1.0, dims="suite")
            else:
                alpha_tok_suite = pt.zeros(len(design.suites))

            if cfg.include_scaffold_effects and len(design.scaffolds) > 1:
                beta_tok_scaffold = pm.ZeroSumNormal("beta_tok_scaffold", sigma=1.0, dims="scaffold")
            else:
                beta_tok_scaffold = pt.zeros(len(design.scaffolds))

            if cfg.include_task_family_effects and len(design.task_families) > 1:
                sigma_fam_tok = pm.HalfNormal("sigma_fam_tok", sigma=0.75)
                z_fam_tok = pm.Normal("z_fam_tok", mu=0.0, sigma=1.0, dims="task_family")
                u_fam_tok = pm.Deterministic("u_fam_tok", z_fam_tok * sigma_fam_tok, dims="task_family")
            else:
                u_fam_tok = pt.zeros(len(design.task_families))

            marginalize_tok_task = bool(
                cfg.marginalize_task_effects and cfg.include_task_effects and len(design.tasks) > 1
            )
            if cfg.include_task_effects and len(design.tasks) > 1:
                sigma_task_tok = pm.HalfNormal("sigma_task_tok", sigma=0.75)
                if marginalize_tok_task:
                    v_task_tok = None
                else:
                    z_task_tok = pm.Normal("z_task_tok", mu=0.0, sigma=1.0, dims="task")
                    v_task_tok = pm.Deterministic("v_task_tok", z_task_tok * sigma_task_tok, dims="task")
            else:
                sigma_task_tok = None
                v_task_tok = pt.zeros(len(design.tasks))

            beta_dur_cov = pm.Normal("beta_dur_cov", mu=0.0, sigma=dur_cov_sd, dims="dur_cov") if use_dur_cov else None

            uncens_idx = np.flatnonzero(design.has_compute & (~design.is_right_censored))
            cens_idx = np.flatnonzero(design.has_compute & design.is_right_censored)

            def _mu_tok_for_indices(idx: np.ndarray, include_task: bool):
                mu_sub = (
                    mu_tok
                    + psi[design.model_idx[idx]]
                    + alpha_tok_suite[design.suite_idx[idx]]
                    + beta_tok_scaffold[design.scaffold_idx[idx]]
                    + u_fam_tok[design.family_idx[idx]]
                )
                if include_task and v_task_tok is not None:
                    mu_sub = mu_sub + v_task_tok[design.task_idx[idx]]
                if kappa_model is not None:
                    mu_sub = mu_sub + kappa_model[design.model_idx[idx]] * h[idx]
                if beta_dur_cov is not None and design.X_dur_cov is not None:
                    mu_sub = mu_sub + pt.dot(design.X_dur_cov[idx], beta_dur_cov)
                return mu_sub

            if marginalize_tok_task and sigma_task_tok is not None:
                if len(cens_idx) == 0 and len(uncens_idx) > 0:
                    if cfg.compress_uncensored_compute:
                        group_keys: dict[str, np.ndarray] = {
                            "m": design.model_idx[uncens_idx],
                            "s": (
                                design.scaffold_idx[uncens_idx]
                                if cfg.include_scaffold_effects
                                else np.zeros(len(uncens_idx), dtype=np.int64)
                            ),
                            "e": design.suite_idx[uncens_idx],
                            "f": design.family_idx[uncens_idx],
                            "t": design.task_idx[uncens_idx],
                        }
                        if kappa_model is not None:
                            group_keys["h"] = h[uncens_idx]
                        x_sub = design.X_dur_cov[uncens_idx] if (use_dur_cov and design.X_dur_cov is not None) else None
                        cells = compress_uncensored_lognormal_cells(
                            design.log_compute[uncens_idx], group_keys, x_cov=x_sub
                        )
                        rep_orig = uncens_idx[cells.representative_idx]
                        pm.Potential(
                            "log_compute_marginal",
                            gaussian_intercept_marginal_logp_pytensor(
                                z_obs=cells.cell_mean_z,
                                mu_obs=_mu_tok_for_indices(rep_orig, include_task=False),
                                group_idx=design.task_idx[rep_orig],
                                n_groups=len(design.tasks),
                                sigma_b=sigma_task_tok,
                                sigma_eps=sigma_tok,
                                cell_n=cells.cell_n,
                                cell_sse=cells.cell_sse_z,
                                include_log_jacobian=False,
                            ),
                        )
                    else:
                        pm.Potential(
                            "log_compute_marginal",
                            gaussian_intercept_marginal_logp_pytensor(
                                z_obs=design.log_compute[uncens_idx],
                                mu_obs=_mu_tok_for_indices(uncens_idx, include_task=False),
                                group_idx=design.task_idx[uncens_idx],
                                n_groups=len(design.tasks),
                                sigma_b=sigma_task_tok,
                                sigma_eps=sigma_tok,
                                include_log_jacobian=False,
                            ),
                        )
                elif len(cens_idx) > 0:
                    mu_u = _mu_tok_for_indices(uncens_idx, include_task=False) if len(uncens_idx) > 0 else pt.zeros(0)
                    mu_c = _mu_tok_for_indices(cens_idx, include_task=False)
                    pm.Potential(
                        "log_compute_marginal",
                        gh_censored_normal_intercept_marginal_logp_pytensor(
                            z_uncens=design.log_compute[uncens_idx],
                            mu_uncens=mu_u,
                            g_uncens=design.task_idx[uncens_idx],
                            c_cens=design.log_compute_cap[cens_idx],
                            mu_cens=mu_c,
                            g_cens=design.task_idx[cens_idx],
                            n_groups=len(design.tasks),
                            sigma_b=sigma_task_tok,
                            sigma_eps=sigma_tok,
                            n_nodes=cfg.marginalize_gh_nodes,
                            include_log_jacobian=False,
                        ),
                    )
            else:
                if len(uncens_idx) > 0:
                    if cfg.compress_uncensored_compute:
                        group_keys = {
                            "m": design.model_idx[uncens_idx],
                            "s": (
                                design.scaffold_idx[uncens_idx]
                                if cfg.include_scaffold_effects
                                else np.zeros(len(uncens_idx), dtype=np.int64)
                            ),
                            "e": design.suite_idx[uncens_idx],
                            "f": design.family_idx[uncens_idx],
                            "t": design.task_idx[uncens_idx],
                        }
                        if kappa_model is not None:
                            group_keys["h"] = h[uncens_idx]
                        x_sub = design.X_dur_cov[uncens_idx] if (use_dur_cov and design.X_dur_cov is not None) else None
                        cells = compress_uncensored_lognormal_cells(
                            design.log_compute[uncens_idx], group_keys, x_cov=x_sub
                        )
                        rep_orig = uncens_idx[cells.representative_idx]
                        pm.Potential(
                            "log_compute_uncens",
                            compressed_normal_logp_pytensor(
                                _mu_tok_for_indices(rep_orig, include_task=True),
                                sigma_tok,
                                cells,
                                include_log_jacobian=False,
                            ),
                        )
                    else:
                        pm.Normal(
                            "log_compute_uncens",
                            mu=_mu_tok_for_indices(uncens_idx, include_task=True),
                            sigma=sigma_tok,
                            observed=design.log_compute[uncens_idx],
                        )

                if len(cens_idx) > 0:
                    # Exact right-censoring log-likelihood: log P(log T* >= log C) = log(1 - Phi((log C - mu)/sigma))
                    right_cens_dist = pm.Normal.dist(mu=_mu_tok_for_indices(cens_idx, include_task=True), sigma=sigma_tok)
                    pm.Potential(
                        "log_compute_right_cens",
                        pm.logccdf(right_cens_dist, design.log_compute_cap[cens_idx]),
                    )

    return model


def fit_agent_midas(
    design: IndexedAgentDesign,
    *,
    config: AgentMidasConfig | None = None,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    cores: int | None = None,
    target_accept: float = 0.90,
    run_tier: str | None = None,
    leave_free_cores: int = 4,
    random_seed: int = 20261205,
    prefer_nutpie: bool = True,
    progressbar: bool = False,
):
    """Fit Track A MIDAS via NUTS MCMC (prefers `nutpie` Rust sampler when available).

    When ``run_tier`` (``"dry"`` | ``"quick"`` | ``"long"`` | ``"ultra"`` | ``"final"``)
    is specified, tier defaults govern ``draws``, ``tune``, ``chains``, and ``target_accept``.
    Always reserves ``leave_free_cores`` CPU cores unless ``cores`` is explicitly provided.
    """
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    if run_tier is not None:
        profile = resolve_mcmc_profile(
            run_tier,
            cores=cores,
            leave_free_cores=leave_free_cores,
        )
    else:
        profile = resolve_mcmc_profile(
            RunTier.QUICK,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            leave_free_cores=leave_free_cores,
        )

    model = build_agent_midas_model(design, config=config)

    sampler_used = "pymc"
    if prefer_nutpie:
        try:
            import nutpie  # noqa: F401

            sampler_used = "nutpie"
        except ImportError:
            sampler_used = "pymc"

    with model:
        if sampler_used == "nutpie":
            idata = pm.sample(
                draws=profile.draws,
                tune=profile.tune,
                chains=profile.chains,
                cores=profile.cores,
                random_seed=random_seed,
                nuts_sampler="nutpie",
                target_accept=profile.target_accept,
                progressbar=progressbar,
            )
        else:
            idata = pm.sample(
                draws=profile.draws,
                tune=profile.tune,
                chains=profile.chains,
                cores=profile.cores,
                target_accept=profile.target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
            )

    idata.attrs["midas_sampler"] = sampler_used
    idata.attrs["midas_run_tier"] = str(run_tier) if run_tier is not None else "custom"
    idata.attrs["midas_cores"] = profile.cores
    return model, idata


def summarize_agent_posteriors(
    idata,
    design: IndexedAgentDesign,
    *,
    hdi_prob: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Extract clean model-level capability, compute, H50 posteriors, and MCMC diagnostics."""
    import arviz as az

    post = idata.posterior
    q_lo = (1.0 - hdi_prob) / 2.0
    q_hi = 1.0 - q_lo

    theta_draws = post["theta_centered"].values.reshape(-1, len(design.models))
    h50_draws = post["h50_minutes"].values.reshape(-1, len(design.models))
    slope_draws = post["slope_model"].values.reshape(-1, len(design.models))
    has_psi = "psi_centered" in post
    psi_draws = post["psi_centered"].values.reshape(-1, len(design.models)) if has_psi else None

    rows = []
    for m_idx, model_name in enumerate(design.models):
        th = theta_draws[:, m_idx]
        h50 = h50_draws[:, m_idx]
        sl = slope_draws[:, m_idx]
        row = {
            "model": model_name,
            "theta_mean": float(np.mean(th)),
            "theta_q05": float(np.quantile(th, q_lo)),
            "theta_q95": float(np.quantile(th, q_hi)),
            "slope_mean": float(np.mean(sl)),
            "h50_median_min": float(np.median(h50)),
            "h50_q05_min": float(np.quantile(h50, q_lo)),
            "h50_q95_min": float(np.quantile(h50, q_hi)),
        }
        if psi_draws is not None:
            ps = psi_draws[:, m_idx]
            row["psi_mean"] = float(np.mean(ps))
            row["psi_q05"] = float(np.quantile(ps, q_lo))
            row["psi_q95"] = float(np.quantile(ps, q_hi))
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df["midas_theta_rank"] = summary_df["theta_mean"].rank(ascending=False, method="min").astype(int)
    summary_df["midas_h50_rank"] = summary_df["h50_median_min"].rank(ascending=False, method="min").astype(int)

    # Core MCMC convergence diagnostics on key parameters
    diag_vars = [v for v in ("mu_acc", "lambda_0", "theta_centered", "slope_model", "psi_centered", "sigma_tok") if v in post]
    az_sum = az.summary(idata, var_names=diag_vars)

    n_div = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        n_div = int(idata.sample_stats["diverging"].values.sum())

    # Conditional posterior predictive check: evaluate exact trial probabilities from posterior draws
    p_draws = _compute_trial_success_probs(idata, design)
    p_mean = p_draws.mean(axis=0)
    brier = float(np.mean((design.y - p_mean) ** 2))
    obs_acc = float(design.y.mean())
    pred_acc = float(p_mean.mean())

    diagnostics = {
        "max_rhat": float(az_sum["r_hat"].max()),
        "min_ess_bulk": float(az_sum["ess_bulk"].min()),
        "min_ess_tail": float(az_sum["ess_tail"].min()),
        "n_divergences": float(n_div),
        "ppc_obs_accuracy": obs_acc,
        "ppc_pred_accuracy": pred_acc,
        "ppc_brier_score": brier,
    }
    if "rho_model_cap_compute" in post:
        rho_vals = post["rho_model_cap_compute"].values.ravel()
        diagnostics["rho_cap_compute_mean"] = float(np.mean(rho_vals))
        diagnostics["rho_cap_compute_q05"] = float(np.quantile(rho_vals, q_lo))
        diagnostics["rho_cap_compute_q95"] = float(np.quantile(rho_vals, q_hi))

    return summary_df, diagnostics


def _compute_trial_success_probs(idata, design: IndexedAgentDesign, max_draws: int = 400) -> np.ndarray:
    """Reconstruct trial-level success probabilities p_acc from posterior draws cleanly."""
    from scipy.special import expit

    post = idata.posterior
    if "p_acc" in post:
        p = post["p_acc"].values.reshape(-1, len(design.y))
        return p[:max_draws]

    mu_acc = post["mu_acc"].values.reshape(-1)
    n_draws = min(len(mu_acc), max_draws)
    idx_draw = np.linspace(0, len(mu_acc) - 1, n_draws, dtype=int)

    mu_a = mu_acc[idx_draw, None]
    theta = post["theta"].values.reshape(-1, len(design.models))[idx_draw]
    slope = post["slope_model"].values.reshape(-1, len(design.models))[idx_draw]

    eta = (
        mu_a
        + theta[:, design.model_idx]
        - slope[:, design.model_idx] * design.log2_human_minutes_centered[None, :]
    )
    if "alpha_acc_suite" in post:
        alpha = post["alpha_acc_suite"].values.reshape(-1, len(design.suites))[idx_draw]
        eta = eta + alpha[:, design.suite_idx]
    if "beta_acc_scaffold" in post:
        beta = post["beta_acc_scaffold"].values.reshape(-1, len(design.scaffolds))[idx_draw]
        eta = eta + beta[:, design.scaffold_idx]
    if "u_fam_acc" in post:
        u_fam = post["u_fam_acc"].values.reshape(-1, len(design.task_families))[idx_draw]
        eta = eta + u_fam[:, design.family_idx]
    if "v_task_acc" in post:
        v_task = post["v_task_acc"].values.reshape(-1, len(design.tasks))[idx_draw]
        eta = eta + v_task[:, design.task_idx]
    if "beta_cov" in post and design.X_cov is not None:
        b_cov = post["beta_cov"].values.reshape(-1, design.X_cov.shape[1])[idx_draw]
        eta = eta + b_cov @ design.X_cov.T
    return expit(eta)


def _compute_trial_log_tokens_mu(
    idata,
    design: IndexedAgentDesign,
    max_draws: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct trial-level latent log-token means and sigma from posterior draws."""
    post = idata.posterior
    mu_tok = post["mu_tok"].values.reshape(-1)
    n_draws = min(len(mu_tok), max_draws)
    idx_draw = np.linspace(0, len(mu_tok) - 1, n_draws, dtype=int)

    mu_t = mu_tok[idx_draw, None]
    sigma_t = post["sigma_tok"].values.reshape(-1)[idx_draw]
    psi = post["psi"].values.reshape(-1, len(design.models))[idx_draw]

    mu_trial = mu_t + psi[:, design.model_idx]
    if "kappa_model" in post:
        kappa = post["kappa_model"].values.reshape(-1, len(design.models))[idx_draw]
        mu_trial = mu_trial + kappa[:, design.model_idx] * design.log2_human_minutes_centered[None, :]
    if "alpha_tok_suite" in post:
        alpha = post["alpha_tok_suite"].values.reshape(-1, len(design.suites))[idx_draw]
        mu_trial = mu_trial + alpha[:, design.suite_idx]
    if "beta_tok_scaffold" in post:
        beta = post["beta_tok_scaffold"].values.reshape(-1, len(design.scaffolds))[idx_draw]
        mu_trial = mu_trial + beta[:, design.scaffold_idx]
    if "u_fam_tok" in post:
        u_fam = post["u_fam_tok"].values.reshape(-1, len(design.task_families))[idx_draw]
        mu_trial = mu_trial + u_fam[:, design.family_idx]
    if "v_task_tok" in post:
        v_task = post["v_task_tok"].values.reshape(-1, len(design.tasks))[idx_draw]
        mu_trial = mu_trial + v_task[:, design.task_idx]
    if "beta_dur_cov" in post and design.X_dur_cov is not None:
        b_dur = post["beta_dur_cov"].values.reshape(-1, design.X_dur_cov.shape[1])[idx_draw]
        mu_trial = mu_trial + b_dur @ design.X_dur_cov.T
    return mu_trial, sigma_t


def compute_token_ppc_table(
    idata,
    design: IndexedAgentDesign,
    *,
    group_by: str = "model",
    max_draws: int = 300,
) -> pd.DataFrame:
    """Conditional posterior predictive checks for the right-censored compute submodel.

    Evaluates uncensored log-token medians and IQRs plus empirical censoring calibration
    against posterior-replicated log-compute draws.
    """
    if "mu_tok" not in idata.posterior:
        raise ValueError("Posterior does not contain a compute submodel.")

    mu_draws, sigma_draws = _compute_trial_log_tokens_mu(idata, design, max_draws=max_draws)
    rng = np.random.default_rng(20261205)
    # Replicate latent log-compute draws on compute-observed trials
    obs_mask = design.has_compute
    mu_obs = mu_draws[:, obs_mask]
    y_obs = design.log_compute[obs_mask]
    cens_obs = design.is_right_censored[obs_mask]
    cap_obs = design.log_compute_cap[obs_mask]

    rep_latent = mu_obs + sigma_draws[:, None] * rng.standard_normal(size=mu_obs.shape)
    # Apply observed trial cap where finite; uncensored trials have cap = +inf
    rep_obs = np.minimum(rep_latent, cap_obs[None, :])

    if group_by == "model":
        groups = design.df.loc[obs_mask, "model"].to_numpy()
    elif group_by == "suite":
        groups = design.df.loc[obs_mask, "suite"].to_numpy()
    else:
        raise ValueError("group_by must be 'model' or 'suite'.")

    rows = []
    for g in sorted(pd.unique(groups)):
        gmask = groups == g
        obs_med = float(np.median(y_obs[gmask]))
        obs_iqr = float(np.quantile(y_obs[gmask], 0.75) - np.quantile(y_obs[gmask], 0.25))
        obs_q90 = float(np.quantile(y_obs[gmask], 0.90))

        rep_meds = np.median(rep_obs[:, gmask], axis=1)
        rep_iqrs = np.quantile(rep_obs[:, gmask], 0.75, axis=1) - np.quantile(
            rep_obs[:, gmask], 0.25, axis=1
        )
        rep_q90s = np.quantile(rep_obs[:, gmask], 0.90, axis=1)

        # Conditional tail exceedance probability on trials that actually hit a finite cap
        g_cens = gmask & cens_obs
        obs_cens_rate = float(cens_obs[gmask].mean())
        if g_cens.any():
            # Average posterior probability of exceeding the observed cap on censored trials
            z_cap = (cap_obs[None, g_cens] - mu_obs[:, g_cens]) / sigma_draws[:, None]
            from scipy.special import ndtr

            pred_exceed_given_cens = float(np.mean(1.0 - ndtr(z_cap)))
        else:
            pred_exceed_given_cens = np.nan

        rows.append(
            {
                group_by: str(g),
                "n_compute": int(gmask.sum()),
                "obs_cens_rate": obs_cens_rate,
                "obs_log_tok_med": obs_med,
                "ppc_log_tok_med": float(np.mean(rep_meds)),
                "ppc_med_q05": float(np.quantile(rep_meds, 0.05)),
                "ppc_med_q95": float(np.quantile(rep_meds, 0.95)),
                "obs_log_tok_iqr": obs_iqr,
                "ppc_log_tok_iqr": float(np.mean(rep_iqrs)),
                "obs_log_tok_q90": obs_q90,
                "ppc_log_tok_q90": float(np.mean(rep_q90s)),
                "med_in_90_ppc": bool(
                    np.quantile(rep_meds, 0.05) <= obs_med <= np.quantile(rep_meds, 0.95)
                ),
                "pred_tail_prob_on_censored": pred_exceed_given_cens,
            }
        )
    return pd.DataFrame(rows)


def compute_horizon_ppc_table(idata, design: IndexedAgentDesign, n_bins: int = 5) -> pd.DataFrame:
    """Compute conditional posterior predictive calibration across task-horizon quantiles."""
    p_draws = _compute_trial_success_probs(idata, design)
    h_min = design.df["human_minutes"].to_numpy(dtype=float)
    bins = pd.qcut(h_min, q=n_bins, duplicates="drop")

    rows = []
    for interval in bins.categories:
        mask = bins == interval
        obs_rate = float(design.y[mask].mean())
        # Posterior predictive replicated success rate per draw (Bernoulli variance included)
        rng = np.random.default_rng(12345)
        y_rep = rng.binomial(1, p_draws[:, mask])
        rep_rates = y_rep.mean(axis=1)
        rows.append(
            {
                "horizon_bin_min": str(interval),
                "n_trials": int(mask.sum()),
                "obs_pass_rate": obs_rate,
                "ppc_mean": float(rep_rates.mean()),
                "ppc_q05": float(np.quantile(rep_rates, 0.05)),
                "ppc_q95": float(np.quantile(rep_rates, 0.95)),
                "obs_inside_90_ppc": bool(
                    np.quantile(rep_rates, 0.05) <= obs_rate <= np.quantile(rep_rates, 0.95)
                ),
            }
        )
    return pd.DataFrame(rows)
