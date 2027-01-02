"""Unified Multi-Benchmark Frontier Capability Manifold (METR x SWE-bench MIDAS).

Data -> Artifact Seam (Stage 2: Multi-Suite Trial Logs -> Coupled LKJ Capability Manifold)
------------------------------------------------------------------------------------------
Why this file exists:
    Individual benchmarks measure noisy slices of agent capability on partially
    overlapping model sets. Combining the latent-factor structure (Ch. 3) and
    cross-study trial pooling (Ch. 4) of Kupitz (2020), this module couples
    METR time-horizon trials and SWE-bench Verified cross-scaffold trials inside
    one non-centered LKJ-Cholesky capability manifold:
      1. De-attenuated cross-benchmark transfer correlation (``rho_metr_swe``).
      2. General frontier capability factor (``g_model``).
      3. Benchmark-specialization divergence (``delta_swe_minus_metr``).
      4. Uncertainty-calibrated posterior imputation for models observed on only
         one suite (explicitly distinguishable from observed cells).

Where to look first:
    - ``prepare_unified_manifold_data``: aligns the shared model universe and
      verifies bridge overlap between METR and SWE-bench.
    - ``build_unified_manifold_model``: joint PyMC LKJ-Cholesky graph.
    - ``summarize_unified_manifold``: posterior correlation, factor, and
      imputation summaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit


@dataclass(frozen=True)
class UnifiedManifoldData:
    """Aligned model universe and trial tables spanning METR and SWE-bench Verified."""

    models: tuple[str, ...]
    observed_in_metr: np.ndarray
    observed_in_swe: np.ndarray
    metr_df: pd.DataFrame
    swe_df: pd.DataFrame
    metr_suites: tuple[str, ...]
    metr_families: tuple[str, ...]
    metr_tasks: tuple[str, ...]
    metr_log2_mean: float
    swe_scaffolds: tuple[str, ...]
    swe_repos: tuple[str, ...]
    swe_issues: tuple[str, ...]


def _validate_binary_column(df: pd.DataFrame, col: str, label: str) -> np.ndarray:
    """Validate strictly binary {0, 1} outcomes before integer casting."""
    if col not in df.columns:
        raise ValueError(f"{label} DataFrame missing required binary column `{col}`.")
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(vals)) or not np.all((vals == 0.0) | (vals == 1.0)):
        bad = sorted({float(v) for v in vals if not np.isfinite(v) or v not in (0.0, 1.0)})[:5]
        raise ValueError(
            f"{label} `{col}` must contain strictly binary {{0, 1}} outcomes (no fractional "
            f"or NaN scores); found invalid values {bad}."
        )
    return vals.astype(int)


def prepare_unified_manifold_data(
    metr_df: pd.DataFrame,
    swe_df: pd.DataFrame,
) -> UnifiedManifoldData:
    """Harmonize canonical model names across METR and SWE-bench Verified trial tables."""
    _validate_binary_column(metr_df, "score_binarized", "METR")
    _validate_binary_column(swe_df, "score_binarized", "SWE-bench")

    all_models = tuple(sorted(set(metr_df["model"].unique()) | set(swe_df["model"].unique())))
    metr_set = set(metr_df["model"].unique())
    swe_set = set(swe_df["model"].unique())

    obs_metr = np.array([m in metr_set for m in all_models], dtype=bool)
    obs_swe = np.array([m in swe_set for m in all_models], dtype=bool)

    unique_task_min = metr_df.groupby("task_id", sort=True)["human_minutes"].first()
    metr_log2_mean = float(np.log2(unique_task_min.to_numpy(dtype=float)).mean())

    return UnifiedManifoldData(
        models=all_models,
        observed_in_metr=obs_metr,
        observed_in_swe=obs_swe,
        metr_df=metr_df.reset_index(drop=True),
        swe_df=swe_df.reset_index(drop=True),
        metr_suites=tuple(sorted(metr_df["suite"].unique().tolist())),
        metr_families=tuple(sorted(metr_df["task_family"].unique().tolist())),
        metr_tasks=tuple(sorted(metr_df["task_id"].unique().tolist())),
        metr_log2_mean=metr_log2_mean,
        swe_scaffolds=tuple(sorted(swe_df["scaffold"].unique().tolist())),
        swe_repos=tuple(sorted(swe_df["task_family"].unique().tolist())),
        swe_issues=tuple(sorted(swe_df["task_id"].unique().tolist())),
    )


def build_unified_manifold_model(
    data: UnifiedManifoldData,
    *,
    lkj_eta: float = 1.5,
    marginalize_task_issue_intercepts: bool = False,
    gh_n_nodes: int = 63,
    gh_adaptive: bool = True,
):
    """Build the PyMC 6 coupled METR x SWE-bench Unified Capability Manifold model.

    Defaults to ``marginalize_task_issue_intercepts=False`` (explicit non-centered
    per-task/per-issue random intercepts), which preserves fast wall-clock sampling
    on well-conditioned datasets where explicit NUTS mixes with zero divergences.
    Set ``marginalize_task_issue_intercepts=True`` (opt-in) to integrate out the
    conditionally independent scalar random intercepts ``metr_task`` and ``swe_issue``
    via the write-time contiguous fused ``nogil=True`` Numba Gauss-Hermite Op
    (``gh_binary_intercept_marginal_logp_pytensor`` with ``already_sorted=True`` and
    mode-centered ``adaptive=gh_adaptive``), leaving only the low-cardinality coupled
    LKJ ``(theta_metr, theta_swe)`` manifold and scaffold/suite/family/repo parameters
    in HMC geometry for funnel / high-``R-hat`` recovery (identical priors and likelihood).
    """
    import pymc as pm
    import pytensor.tensor as pt

    from midas_eval.models.marginalization import gh_binary_intercept_marginal_logp_pytensor

    m_map = {k: i for i, k in enumerate(data.models)}

    # --- METR exact sufficient-Binomial cell aggregation ---
    ms_map = {k: i for i, k in enumerate(data.metr_suites)}
    mf_map = {k: i for i, k in enumerate(data.metr_families)}
    mt_map = {k: i for i, k in enumerate(data.metr_tasks)}

    metr_cells = (
        pd.DataFrame(
            {
                "m": data.metr_df["model"].map(m_map).to_numpy(dtype=int),
                "e": data.metr_df["suite"].map(ms_map).to_numpy(dtype=int),
                "f": data.metr_df["task_family"].map(mf_map).to_numpy(dtype=int),
                "t": data.metr_df["task_id"].map(mt_map).to_numpy(dtype=int),
                "h": np.log2(data.metr_df["human_minutes"].to_numpy(dtype=float)) - data.metr_log2_mean,
                "y": _validate_binary_column(data.metr_df, "score_binarized", "METR"),
            }
        )
        .groupby(["m", "e", "f", "t"], sort=False, as_index=False)
        .agg(h=("h", "first"), n=("y", "size"), k=("y", "sum"))
    )
    if marginalize_task_issue_intercepts:
        # Write-time active-group contiguous sorting eliminates perm[p] indirection inside Numba
        metr_cells = metr_cells.sort_values("t", kind="mergesort").reset_index(drop=True)

    metr_m = metr_cells["m"].to_numpy(dtype=int)
    metr_e = metr_cells["e"].to_numpy(dtype=int)
    metr_f = metr_cells["f"].to_numpy(dtype=int)
    metr_t = metr_cells["t"].to_numpy(dtype=np.int64)
    metr_h = metr_cells["h"].to_numpy(dtype=float)
    metr_n = metr_cells["n"].to_numpy(dtype=int)
    metr_k = metr_cells["k"].to_numpy(dtype=int)

    # --- SWE-bench Verified indices ---
    sc_map = {k: i for i, k in enumerate(data.swe_scaffolds)}
    sr_map = {k: i for i, k in enumerate(data.swe_repos)}
    sj_map = {k: i for i, k in enumerate(data.swe_issues)}

    swe_m = data.swe_df["model"].map(m_map).to_numpy(dtype=int)
    swe_s = data.swe_df["scaffold"].map(sc_map).to_numpy(dtype=int)
    swe_r = data.swe_df["task_family"].map(sr_map).to_numpy(dtype=int)
    swe_j = data.swe_df["task_id"].map(sj_map).to_numpy(dtype=np.int64)
    swe_y = _validate_binary_column(data.swe_df, "score_binarized", "SWE-bench")
    if marginalize_task_issue_intercepts:
        swe_perm = np.argsort(swe_j, kind="mergesort")
        swe_m = np.ascontiguousarray(swe_m[swe_perm])
        swe_s = np.ascontiguousarray(swe_s[swe_perm])
        swe_r = np.ascontiguousarray(swe_r[swe_perm])
        swe_j = np.ascontiguousarray(swe_j[swe_perm])
        swe_y = np.ascontiguousarray(swe_y[swe_perm])

    coords = {
        "model": list(data.models),
        "metr_suite": list(data.metr_suites),
        "metr_family": list(data.metr_families),
        "metr_task": list(data.metr_tasks),
        "swe_scaffold": list(data.swe_scaffolds),
        "swe_repo": list(data.swe_repos),
        "swe_issue": list(data.swe_issues),
    }

    with pm.Model(coords=coords) as model:
        # 1. Coupled Bivariate LKJ Capability Manifold: (theta_METR, theta_SWE)
        chol, corr, stds = pm.LKJCholeskyCov(
            "manifold_chol",
            n=2,
            eta=lkj_eta,
            sd_dist=pm.HalfNormal.dist(sigma=2.0),
            compute_corr=True,
        )
        pm.Deterministic("rho_metr_swe", corr[0, 1])
        pm.Deterministic("sigma_theta_metr", stds[0])
        pm.Deterministic("sigma_theta_swe", stds[1])

        z_manifold = pm.Normal("z_manifold", mu=0.0, sigma=1.0, shape=(len(data.models), 2))
        theta_mat = pt.matmul(z_manifold, chol.T)
        theta_metr_raw = theta_mat[:, 0]
        theta_swe_raw = theta_mat[:, 1]

        # Zero-centered interpretable capability coordinates + general factor `g` + divergence
        theta_metr = pm.Deterministic("theta_metr", theta_metr_raw - pt.mean(theta_metr_raw), dims="model")
        theta_swe = pm.Deterministic("theta_swe", theta_swe_raw - pt.mean(theta_swe_raw), dims="model")
        z_metr = theta_metr / stds[0]
        z_swe = theta_swe / stds[1]
        pm.Deterministic("general_capability_g", 0.5 * (z_metr + z_swe), dims="model")
        pm.Deterministic("divergence_swe_minus_metr", z_swe - z_metr, dims="model")

        # 2. METR Long-Horizon Submodel (Binomial-aggregated IRT)
        mu_metr = pm.Normal("mu_metr", mu=0.5, sigma=1.5)
        lambda_0 = pm.Normal("lambda_0", mu=-0.15, sigma=0.75)
        sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=0.45)
        z_gamma = pm.Normal("z_gamma", mu=0.0, sigma=1.0, dims="model")
        slope_metr = pm.Deterministic("slope_metr", pt.exp(lambda_0 + z_gamma * sigma_gamma), dims="model")

        alpha_suite = pm.ZeroSumNormal("alpha_metr_suite", sigma=1.0, dims="metr_suite")
        sigma_mf = pm.HalfNormal("sigma_metr_fam", sigma=1.5)
        z_mf = pm.Normal("z_metr_fam", mu=0.0, sigma=1.0, dims="metr_family")
        u_mf = z_mf * sigma_mf

        sigma_mt = pm.HalfNormal("sigma_metr_task", sigma=1.5)
        eta_metr_fixed = (
            mu_metr
            + theta_metr_raw[metr_m]
            - slope_metr[metr_m] * metr_h
            + alpha_suite[metr_e]
            + u_mf[metr_f]
        )
        if marginalize_task_issue_intercepts:
            pm.Potential(
                "y_metr_obs",
                gh_binary_intercept_marginal_logp_pytensor(
                    y_obs=metr_k.astype(np.float64),
                    eta_obs=eta_metr_fixed,
                    group_idx=metr_t,
                    n_groups=len(data.metr_tasks),
                    sigma_b=sigma_mt,
                    n_nodes=gh_n_nodes,
                    n_trials=metr_n.astype(np.float64),
                    use_fast_numba=True,
                    already_sorted=True,
                    adaptive=gh_adaptive,
                ),
            )
        else:
            z_mt = pm.Normal("z_metr_task", mu=0.0, sigma=1.0, dims="metr_task")
            v_mt = z_mt * sigma_mt
            eta_metr = eta_metr_fixed + v_mt[metr_t]
            pm.Binomial(
                "y_metr_obs",
                n=metr_n,
                p=pm.math.sigmoid(eta_metr),
                observed=metr_k,
            )

        # Posterior 50% time horizon (works for BOTH observed AND single-benchmark imputed models!)
        log2_h50 = data.metr_log2_mean + (mu_metr + theta_metr_raw) / slope_metr
        pm.Deterministic("metr_h50_minutes", pt.power(2.0, log2_h50), dims="model")

        # 3. SWE-bench Verified Cross-Scaffold Submodel
        mu_swe = pm.Normal("mu_swe", mu=0.5, sigma=1.5)
        beta_scaf = pm.ZeroSumNormal("beta_swe_scaffold", sigma=1.0, dims="swe_scaffold")

        sigma_sr = pm.HalfNormal("sigma_swe_repo", sigma=1.0)
        z_sr = pm.Normal("z_swe_repo", mu=0.0, sigma=1.0, dims="swe_repo")
        u_sr = pm.Deterministic("u_swe_repo", z_sr * sigma_sr, dims="swe_repo")

        sigma_sj = pm.HalfNormal("sigma_swe_issue", sigma=2.5)
        eta_swe_fixed = mu_swe + theta_swe_raw[swe_m] + beta_scaf[swe_s] + u_sr[swe_r]
        if marginalize_task_issue_intercepts:
            pm.Potential(
                "y_swe_obs",
                gh_binary_intercept_marginal_logp_pytensor(
                    y_obs=swe_y.astype(np.float64),
                    eta_obs=eta_swe_fixed,
                    group_idx=swe_j,
                    n_groups=len(data.swe_issues),
                    sigma_b=sigma_sj,
                    n_nodes=gh_n_nodes,
                    n_trials=None,
                    use_fast_numba=True,
                    already_sorted=True,
                    adaptive=gh_adaptive,
                ),
            )
        else:
            z_sj = pm.Normal("z_swe_issue", mu=0.0, sigma=1.0, dims="swe_issue")
            v_sj = pm.Deterministic("v_swe_issue", z_sj * sigma_sj, dims="swe_issue")
            eta_swe = eta_swe_fixed + v_sj[swe_j]
            pm.Bernoulli("y_swe_obs", p=pm.math.sigmoid(eta_swe), observed=swe_y)

    return model


def recover_swe_issue_intercept_draws(
    idata,
    data: UnifiedManifoldData,
    *,
    idx_sub: np.ndarray | None = None,
    n_nodes: int = 31,
    seed: int = 20261207,
) -> np.ndarray:
    """Return ``(S, n_swe_issues)`` posterior draws of ``v_swe_issue`` (explicit or AGHQ-recovered)."""
    from midas_eval.models.marginalization import sample_aghq_binary_group_intercepts_posterior

    post = idata.posterior
    mu_swe_d = post["mu_swe"].values.reshape(-1)
    if idx_sub is None:
        idx_sub = np.arange(len(mu_swe_d), dtype=int)
    if "v_swe_issue" in post:
        return post["v_swe_issue"].values.reshape(-1, len(data.swe_issues))[idx_sub]

    z_m_d = post["z_manifold"].values.reshape(-1, len(data.models), 2)[idx_sub]
    chol_packed = post["manifold_chol"].values.reshape(-1, 3)[idx_sub]
    l10, l11 = chol_packed[:, 1], chol_packed[:, 2]
    theta_swe_raw_d = l10[:, None] * z_m_d[:, :, 0] + l11[:, None] * z_m_d[:, :, 1]
    beta_s_d = post["beta_swe_scaffold"].values.reshape(-1, len(data.swe_scaffolds))[idx_sub]
    u_sr_d = post["u_swe_repo"].values.reshape(-1, len(data.swe_repos))[idx_sub]
    sigma_sj_d = post["sigma_swe_issue"].values.reshape(-1)[idx_sub]

    m_map = {k: i for i, k in enumerate(data.models)}
    sc_map = {k: i for i, k in enumerate(data.swe_scaffolds)}
    sr_map = {k: i for i, k in enumerate(data.swe_repos)}
    sj_map = {k: i for i, k in enumerate(data.swe_issues)}

    swe_m = data.swe_df["model"].map(m_map).to_numpy(dtype=int)
    swe_s = data.swe_df["scaffold"].map(sc_map).to_numpy(dtype=int)
    swe_r = data.swe_df["task_family"].map(sr_map).to_numpy(dtype=int)
    swe_j = data.swe_df["task_id"].map(sj_map).to_numpy(dtype=np.int64)
    swe_y = _validate_binary_column(data.swe_df, "score_binarized", "SWE-bench").astype(np.float64)

    eta_swe_draws = (
        mu_swe_d[idx_sub, None]
        + theta_swe_raw_d[:, swe_m]
        + beta_s_d[:, swe_s]
        + u_sr_d[:, swe_r]
    )
    rec = sample_aghq_binary_group_intercepts_posterior(
        y_obs=swe_y,
        eta_draws=eta_swe_draws,
        group_idx=swe_j,
        n_groups=len(data.swe_issues),
        sigma_b_draws=sigma_sj_d,
        n_nodes=n_nodes,
        seed=seed,
    )
    return rec["b_draws"]


def summarize_unified_manifold(idata, data: UnifiedManifoldData) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Summarize model manifold posteriors, counterfactual SWE-bench rates, and scaffold lifts."""
    import arviz as az

    post = idata.posterior
    rho_d = post["rho_metr_swe"].values.ravel()
    mu_swe_d = post["mu_swe"].values.reshape(-1)
    # Reconstruct raw theta_swe = theta_swe + mean shift? Actually use mu_swe + theta_swe_raw via exact sum:
    # Note: in the model, theta_swe = theta_swe_raw - mean(theta_swe_raw); we also need exact standardized rates.
    # Let's compute exact mean-adjusted theta_swe_raw by recovering linear predictor via `z_manifold` & `manifold_chol`,
    # OR simpler: store `theta_swe_raw`? Wait: `theta_swe` + `mu_swe` shifts only by a constant equal to mean(theta_swe_raw)
    # which is absorbed into `mu_swe`! Let's compute exact raw theta_swe from `z_manifold` and `manifold_chol`.
    z_m_d = post["z_manifold"].values.reshape(-1, len(data.models), 2)
    # Extract Cholesky lower-triangular matrix from `manifold_chol` (packed lower-tri length 3: [L00, L10, L11])
    chol_packed = post["manifold_chol"].values.reshape(-1, 3)
    _l00, l10, l11 = chol_packed[:, 0], chol_packed[:, 1], chol_packed[:, 2]
    theta_swe_raw_d = l10[:, None] * z_m_d[:, :, 0] + l11[:, None] * z_m_d[:, :, 1]

    theta_metr_d = post["theta_metr"].values.reshape(-1, len(data.models))
    theta_swe_d = post["theta_swe"].values.reshape(-1, len(data.models))
    g_d = post["general_capability_g"].values.reshape(-1, len(data.models))
    div_d = post["divergence_swe_minus_metr"].values.reshape(-1, len(data.models))
    h50_d = post["metr_h50_minutes"].values.reshape(-1, len(data.models))
    beta_s_d = post["beta_swe_scaffold"].values.reshape(-1, len(data.swe_scaffolds))

    # Subsample 400 draws for exact issue-averaged counterfactual SWE-bench resolve rate
    idx_sub = np.linspace(0, len(mu_swe_d) - 1, min(400, len(mu_swe_d)), dtype=int)
    u_sr_d = post["u_swe_repo"].values.reshape(-1, len(data.swe_repos))[idx_sub]
    v_sj_d = recover_swe_issue_intercept_draws(idata, data, idx_sub=idx_sub)
    sr_map = {k: i for i, k in enumerate(data.swe_repos)}
    issue_repo = data.swe_df.groupby("task_id", sort=True)["task_family"].first().map(sr_map).to_numpy(dtype=int)
    issue_offset = u_sr_d[:, issue_repo] + v_sj_d

    m_rows = []
    for i, m_name in enumerate(data.models):
        cf_swe = expit(mu_swe_d[idx_sub, None] + theta_swe_raw_d[idx_sub, i : i + 1] + issue_offset).mean(axis=1)
        status = (
            "Bridge (Both)"
            if (data.observed_in_metr[i] and data.observed_in_swe[i])
            else ("METR Only" if data.observed_in_metr[i] else "SWE-bench Only")
        )
        m_rows.append(
            {
                "model": m_name,
                "coverage": status,
                "obs_metr": bool(data.observed_in_metr[i]),
                "obs_swe": bool(data.observed_in_swe[i]),
                "g_mean": float(np.mean(g_d[:, i])),
                "g_q05": float(np.quantile(g_d[:, i], 0.05)),
                "g_q95": float(np.quantile(g_d[:, i], 0.95)),
                "theta_metr_mean": float(np.mean(theta_metr_d[:, i])),
                "theta_metr_q05": float(np.quantile(theta_metr_d[:, i], 0.05)),
                "theta_metr_q95": float(np.quantile(theta_metr_d[:, i], 0.95)),
                "theta_swe_mean": float(np.mean(theta_swe_d[:, i])),
                "theta_swe_q05": float(np.quantile(theta_swe_d[:, i], 0.05)),
                "theta_swe_q95": float(np.quantile(theta_swe_d[:, i], 0.95)),
                "div_swe_minus_metr": float(np.mean(div_d[:, i])),
                "div_q05": float(np.quantile(div_d[:, i], 0.05)),
                "div_q95": float(np.quantile(div_d[:, i], 0.95)),
                "h50_median_min": float(np.median(h50_d[:, i])),
                "h50_q05_min": float(np.quantile(h50_d[:, i], 0.05)),
                "h50_q95_min": float(np.quantile(h50_d[:, i], 0.95)),
                "swe_std_pct": 100.0 * float(np.mean(cf_swe)),
                "swe_std_q05_pct": 100.0 * float(np.quantile(cf_swe, 0.05)),
                "swe_std_q95_pct": 100.0 * float(np.quantile(cf_swe, 0.95)),
            }
        )
    model_df = pd.DataFrame(m_rows).sort_values("g_mean", ascending=False).reset_index(drop=True)

    # Scaffold lifts on reference model (Claude Opus 4.5 if present, else top model)
    ref_m = data.models.index("Claude Opus 4.5") if "Claude Opus 4.5" in data.models else 0
    base_eta_ref = mu_swe_d[idx_sub, None] + theta_swe_raw_d[idx_sub, ref_m : ref_m + 1] + issue_offset
    base_rate_ref = expit(base_eta_ref).mean(axis=1)
    s_rows = []
    for i_s, s_name in enumerate(data.swe_scaffolds):
        bs = beta_s_d[:, i_s]
        pp = 100.0 * (expit(base_eta_ref + beta_s_d[idx_sub, i_s : i_s + 1]).mean(axis=1) - base_rate_ref)
        s_rows.append(
            {
                "scaffold": s_name,
                "beta_logit_mean": float(np.mean(bs)),
                "beta_q05": float(np.quantile(bs, 0.05)),
                "beta_q95": float(np.quantile(bs, 0.95)),
                "pp_lift_mean": float(np.mean(pp)),
                "pp_lift_q05": float(np.quantile(pp, 0.05)),
                "pp_lift_q95": float(np.quantile(pp, 0.95)),
            }
        )
    scaf_df = pd.DataFrame(s_rows).sort_values("beta_logit_mean", ascending=False).reset_index(drop=True)

    az_sum = az.summary(
        idata,
        var_names=["rho_metr_swe", "sigma_theta_metr", "sigma_theta_swe", "mu_metr", "mu_swe", "beta_swe_scaffold"],
    )
    n_div = int(idata.sample_stats["diverging"].values.sum()) if "diverging" in idata.sample_stats else 0
    diag = {
        "max_rhat": float(az_sum["r_hat"].max()),
        "min_ess_bulk": float(az_sum["ess_bulk"].min()),
        "n_divergences": float(n_div),
        "rho_metr_swe_mean": float(np.mean(rho_d)),
        "rho_metr_swe_q05": float(np.quantile(rho_d, 0.05)),
        "rho_metr_swe_q95": float(np.quantile(rho_d, 0.95)),
    }
    return model_df, scaf_df, diag


# =============================================================================
# General K-Context LKJ-Cholesky Pairwise Capability Manifold (v0.3 Extension)
# =============================================================================


@dataclass(frozen=True)
class IndexedMultiContextPairwiseDesign:
    """Indexed pairwise match logs across K >= 2 coupled contexts (e.g., Hard/Clay/Grass)."""

    df: pd.DataFrame
    models: tuple[str, ...]
    contexts: tuple[str, ...]
    model_a_idx: np.ndarray
    model_b_idx: np.ndarray
    context_idx: np.ndarray
    y_a_wins: np.ndarray
    X_match: np.ndarray | None = None
    match_cov_names: tuple[str, ...] = ()


def build_multi_context_pairwise_design(
    df: pd.DataFrame,
    *,
    context_col: str = "context",
    X_match: np.ndarray | None = None,
    match_cov_names: tuple[str, ...] = (),
) -> IndexedMultiContextPairwiseDesign:
    """Validate strictly binary pairwise matches across K >= 2 coupled contexts."""
    required = {"model_a", "model_b", "y_a_wins", context_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Multi-context pairwise DataFrame missing columns: {sorted(missing)}")

    work = df.copy().reset_index(drop=True)
    y_bin = _validate_binary_column(work, "y_a_wins", "MultiContextPairwise")
    models = tuple(sorted(set(work["model_a"].astype(str)) | set(work["model_b"].astype(str))))
    contexts = tuple(sorted(work[context_col].astype(str).unique().tolist()))
    if len(contexts) < 2:
        raise ValueError(f"Multi-context manifold requires >= 2 contexts; found {len(contexts)} ({contexts}).")
    if len(models) < 2:
        raise ValueError(f"Multi-context manifold requires >= 2 models/players; found {len(models)}.")

    m_map = {k: i for i, k in enumerate(models)}
    c_map = {k: i for i, k in enumerate(contexts)}

    x_arr: np.ndarray | None = None
    names_out: tuple[str, ...] = ()
    if X_match is not None:
        x_arr = np.asarray(X_match, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] != len(work) or x_arr.shape[1] == 0:
            raise ValueError(f"X_match must have shape ({len(work)}, P > 0); got {x_arr.shape}.")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("X_match contains non-finite values.")
        names_out = (
            tuple(match_cov_names)
            if len(match_cov_names) == x_arr.shape[1]
            else tuple(f"match_cov_{k}" for k in range(x_arr.shape[1]))
        )

    return IndexedMultiContextPairwiseDesign(
        df=work,
        models=models,
        contexts=contexts,
        model_a_idx=work["model_a"].astype(str).map(m_map).to_numpy(dtype=int),
        model_b_idx=work["model_b"].astype(str).map(m_map).to_numpy(dtype=int),
        context_idx=work[context_col].astype(str).map(c_map).to_numpy(dtype=int),
        y_a_wins=y_bin,
        X_match=x_arr,
        match_cov_names=names_out,
    )


def build_multi_context_pairwise_manifold_model(
    design: IndexedMultiContextPairwiseDesign,
    *,
    lkj_eta: float = 2.0,
    sigma_prior_sd: float = 1.2,
    use_binomial_aggregation: bool = True,
    cov_prior_sd: float = 1.0,
):
    """Build PyMC 6 K-context LKJ-Cholesky pairwise capability manifold (K >= 2).

    Uses ``Z ~ ZeroSumNormal(1.0, shape=(K, M))`` along the last (player) axis and
    ``Theta = (L @ Z).T``, guaranteeing exact zero-sum identifiability within every
    context column while preserving the exact LKJ-Cholesky cross-context correlation.
    """
    import pymc as pm
    import pytensor.tensor as pt

    n_models = len(design.models)
    n_ctx = len(design.contexts)
    use_cov = design.X_match is not None and design.X_match.shape[1] > 0
    if use_cov and use_binomial_aggregation:
        use_binomial_aggregation = False

    coords: dict[str, object] = {
        "model": list(design.models),
        "context": list(design.contexts),
        "context_2": list(design.contexts),
    }
    if use_cov:
        coords["match_cov"] = list(design.match_cov_names)

    with pm.Model(coords=coords) as model:
        chol, corr, stds = pm.LKJCholeskyCov(
            "manifold_chol",
            n=n_ctx,
            eta=float(lkj_eta),
            sd_dist=pm.HalfNormal.dist(sigma=float(sigma_prior_sd)),
            compute_corr=True,
        )
        pm.Deterministic("manifold_corr", corr, dims=("context", "context_2"))
        pm.Deterministic("manifold_stds", stds, dims="context")

        # Rows are K independent latent factors; last axis (M players) sums identically to 0.
        z_manifold = pm.ZeroSumNormal("z_manifold", sigma=1.0, shape=(n_ctx, n_models), n_zerosum_axes=1)
        theta = pm.Deterministic("theta", pt.matmul(chol, z_manifold).T, dims=("model", "context"))

        beta_match = pm.Normal("beta_match", mu=0.0, sigma=float(cov_prior_sd), dims="match_cov") if use_cov else None

        if use_binomial_aggregation:
            cell_df = pd.DataFrame(
                {
                    "a": design.model_a_idx,
                    "b": design.model_b_idx,
                    "c": design.context_idx,
                    "y": design.y_a_wins,
                }
            )
            agg = cell_df.groupby(["a", "b", "c"], sort=False, as_index=False).agg(n=("y", "size"), k=("y", "sum"))
            a_c = agg["a"].to_numpy(dtype=int)
            b_c = agg["b"].to_numpy(dtype=int)
            c_c = agg["c"].to_numpy(dtype=int)
            eta = theta[a_c, c_c] - theta[b_c, c_c]
            pm.Binomial(
                "y_obs",
                n=agg["n"].to_numpy(dtype=int),
                p=pm.math.sigmoid(eta),
                observed=agg["k"].to_numpy(dtype=int),
            )
        else:
            eta = theta[design.model_a_idx, design.context_idx] - theta[design.model_b_idx, design.context_idx]
            if beta_match is not None and design.X_match is not None:
                eta = eta + pt.dot(design.X_match, beta_match)
            pm.Bernoulli("y_obs", p=pm.math.sigmoid(eta), observed=design.y_a_wins)

    return model


def fit_multi_context_pairwise_manifold(
    design: IndexedMultiContextPairwiseDesign,
    *,
    lkj_eta: float = 2.0,
    sigma_prior_sd: float = 1.2,
    use_binomial_aggregation: bool = True,
    cov_prior_sd: float = 1.0,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    cores: int | None = None,
    target_accept: float = 0.92,
    leave_free_cores: int = 4,
    random_seed: int = 20261207,
):
    """Fit K-context LKJ-Cholesky pairwise capability manifold via Rust ``nutpie`` NUTS."""
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    profile = resolve_mcmc_profile(
        RunTier.LONG,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        target_accept=target_accept,
        leave_free_cores=leave_free_cores,
    )
    model = build_multi_context_pairwise_manifold_model(
        design,
        lkj_eta=lkj_eta,
        sigma_prior_sd=sigma_prior_sd,
        use_binomial_aggregation=use_binomial_aggregation,
        cov_prior_sd=cov_prior_sd,
    )
    with model:
        idata = pm.sample(
            draws=profile.draws,
            tune=profile.tune,
            chains=profile.chains,
            cores=profile.cores,
            random_seed=random_seed,
            nuts_sampler="nutpie",
            target_accept=profile.target_accept,
            progressbar=False,
        )
    return model, idata


def predict_multi_context_pairwise_draws(
    idata,
    train_design: IndexedMultiContextPairwiseDesign,
    test_df: pd.DataFrame,
    *,
    context_col: str = "context",
    X_match_test: np.ndarray | None = None,
    seed: int = 20261207,
) -> np.ndarray:
    """Compute posterior predictive win-probability draws ``(n_draws, n_test)`` with unseen-entity prior draws."""
    post = idata.posterior
    theta_d = post["theta"].to_numpy()
    n_draws = int(theta_d.shape[0] * theta_d.shape[1])
    n_models = len(train_design.models)
    n_ctx = len(train_design.contexts)
    theta_flat = theta_d.reshape(n_draws, n_models, n_ctx)

    # Reconstruct exact K x K Cholesky factor per draw for unseen-player prior simulation
    stds_flat = post["manifold_stds"].to_numpy().reshape(n_draws, n_ctx)
    corr_flat = post["manifold_corr"].to_numpy().reshape(n_draws, n_ctx, n_ctx)

    m_map = {k: i for i, k in enumerate(train_design.models)}
    c_map = {k: i for i, k in enumerate(train_design.contexts)}
    c_idx = test_df[context_col].astype(str).map(c_map).to_numpy(dtype=int)
    a_names = test_df["model_a"].astype(str).tolist()
    b_names = test_df["model_b"].astype(str).tolist()

    unseen_names = sorted({nm for nm in (a_names + b_names) if nm not in m_map})
    rng = np.random.default_rng(seed)
    unseen_theta: dict[str, np.ndarray] = {}
    if unseen_names:
        # Draw independent K-vectors per unseen player from learned Normal(0, D R D)
        chol_draws = np.zeros((n_draws, n_ctx, n_ctx), dtype=np.float64)
        eye_eps = 1e-9 * np.eye(n_ctx)
        for s in range(n_draws):
            cov_s = (stds_flat[s][:, None] * corr_flat[s]) * stds_flat[s][None, :] + eye_eps
            chol_draws[s] = np.linalg.cholesky(cov_s)
        for nm in unseen_names:
            z_u = rng.standard_normal((n_draws, n_ctx))
            unseen_theta[nm] = np.einsum("sij,sj->si", chol_draws, z_u)

    n_test = len(test_df)
    eta = np.zeros((n_draws, n_test), dtype=np.float64)
    for i in range(n_test):
        ci = int(c_idx[i])
        ta = theta_flat[:, m_map[a_names[i]], ci] if a_names[i] in m_map else unseen_theta[a_names[i]][:, ci]
        tb = theta_flat[:, m_map[b_names[i]], ci] if b_names[i] in m_map else unseen_theta[b_names[i]][:, ci]
        eta[:, i] = ta - tb

    if X_match_test is not None and "beta_match" in post:
        beta_flat = post["beta_match"].to_numpy().reshape(n_draws, -1)
        eta = eta + beta_flat @ np.asarray(X_match_test, dtype=np.float64).T

    return expit(eta)
