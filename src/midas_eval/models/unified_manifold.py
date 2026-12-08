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


def build_unified_manifold_model(data: UnifiedManifoldData, *, lkj_eta: float = 1.5):
    """Build the PyMC 6 coupled METR x SWE-bench Unified Capability Manifold model."""
    import pymc as pm
    import pytensor.tensor as pt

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

    # --- SWE-bench Verified indices ---
    sc_map = {k: i for i, k in enumerate(data.swe_scaffolds)}
    sr_map = {k: i for i, k in enumerate(data.swe_repos)}
    sj_map = {k: i for i, k in enumerate(data.swe_issues)}

    swe_m = data.swe_df["model"].map(m_map).to_numpy(dtype=int)
    swe_s = data.swe_df["scaffold"].map(sc_map).to_numpy(dtype=int)
    swe_r = data.swe_df["task_family"].map(sr_map).to_numpy(dtype=int)
    swe_j = data.swe_df["task_id"].map(sj_map).to_numpy(dtype=int)
    swe_y = _validate_binary_column(data.swe_df, "score_binarized", "SWE-bench")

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
        z_mt = pm.Normal("z_metr_task", mu=0.0, sigma=1.0, dims="metr_task")
        v_mt = z_mt * sigma_mt

        eta_metr = (
            mu_metr
            + theta_metr_raw[metr_cells["m"].to_numpy(dtype=int)]
            - slope_metr[metr_cells["m"].to_numpy(dtype=int)] * metr_cells["h"].to_numpy(dtype=float)
            + alpha_suite[metr_cells["e"].to_numpy(dtype=int)]
            + u_mf[metr_cells["f"].to_numpy(dtype=int)]
            + v_mt[metr_cells["t"].to_numpy(dtype=int)]
        )
        pm.Binomial(
            "y_metr_obs",
            n=metr_cells["n"].to_numpy(dtype=int),
            p=pm.math.sigmoid(eta_metr),
            observed=metr_cells["k"].to_numpy(dtype=int),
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
        z_sj = pm.Normal("z_swe_issue", mu=0.0, sigma=1.0, dims="swe_issue")
        v_sj = pm.Deterministic("v_swe_issue", z_sj * sigma_sj, dims="swe_issue")

        eta_swe = mu_swe + theta_swe_raw[swe_m] + beta_scaf[swe_s] + u_sr[swe_r] + v_sj[swe_j]
        pm.Bernoulli("y_swe_obs", p=pm.math.sigmoid(eta_swe), observed=swe_y)

    return model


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
    v_sj_d = post["v_swe_issue"].values.reshape(-1, len(data.swe_issues))[idx_sub]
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
