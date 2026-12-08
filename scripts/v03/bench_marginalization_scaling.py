"""Stage 2 v0.3 benchmark: GH error surface + unchanged-prior speed, scaling & MCSE parity.

Saves structured receipts to ``docs/v03_results/marginalization_scaling_benchmark.json``.
Does NOT touch any DAIRA-20 datasets or results.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy import integrate, special, stats

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model
from midas_eval.models.marginalization import (
    audit_gauss_hermite_accuracy,
    gh_binary_intercept_marginal_logp_numpy,
    gh_censored_normal_intercept_marginal_logp_pytensor,
    predict_gh_binary_posterior_probs,
    sample_gaussian_group_intercepts_posterior,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "docs" / "v03_results" / "marginalization_scaling_benchmark.json"


def _sample_with_timing(
    model: pm.Model,
    *,
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    target_accept: float = 0.90,
    seed: int = 20261207,
) -> tuple[az.InferenceData, float, float]:
    """Compile + sample via nutpie (separating compile time vs sampling time)."""
    import nutpie

    t0 = time.perf_counter()
    compiled = nutpie.compile_pymc_model(model)
    t_compile = time.perf_counter() - t0

    t1 = time.perf_counter()
    idata = nutpie.sample(
        compiled,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        seed=seed,
        progress_bar=False,
    )
    t_sample = time.perf_counter() - t1
    return idata, float(t_compile), float(t_sample)


def _extract_diag_and_moments(idata: az.InferenceData, var_names: list[str]) -> dict[str, object]:
    summ = az.summary(idata, var_names=var_names)
    rhat = summ["r_hat"].to_numpy(dtype=float)
    ess_b = summ["ess_bulk"].to_numpy(dtype=float)
    ess_t = summ["ess_tail"].to_numpy(dtype=float)
    divs = int(np.asarray(idata.sample_stats["diverging"].values).sum())
    moments: dict[str, dict[str, float]] = {}
    for row_name, row in summ.iterrows():
        moments[str(row_name)] = {
            "mean": float(row["mean"]),
            "sd": float(row["sd"]),
            "mcse_mean": float(row["mcse_mean"]),
            "r_hat": float(row["r_hat"]),
            "ess_bulk": float(row["ess_bulk"]),
        }
    return {
        "max_rhat": float(np.nanmax(rhat)),
        "min_ess_bulk": float(np.nanmin(ess_b)),
        "min_ess_tail": float(np.nanmin(ess_t)),
        "divergences": divs,
        "moments": moments,
    }


def _mcse_z_table(ref_moments: dict[str, dict[str, float]], cand_moments: dict[str, dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, ref in ref_moments.items():
        if k not in cand_moments:
            continue
        cand = cand_moments[k]
        denom = float(np.hypot(ref["mcse_mean"], cand["mcse_mean"]))
        out[k] = float(abs(ref["mean"] - cand["mean"]) / max(denom, 1e-12))
    return out


def benchmark_censored_conjugate_vs_prior_gh() -> dict[str, object]:
    """Quantify conjugate-centered vs prior-centered GH accuracy on a dense mixed-censoring group."""
    import pytensor.tensor as pt

    rng = np.random.default_rng(20261207)
    n_u = 100
    n_c = 4
    sigma_b = 0.85
    sigma_eps = 0.50
    b_true = 1.15
    mu_u = rng.normal(1.5, 0.3, size=n_u)
    z_u = rng.normal(mu_u + b_true, sigma_eps)
    mu_c = rng.normal(1.5, 0.3, size=n_c)
    c_c = mu_c + b_true + 0.65

    # Exact 1D numerical integral centered at posterior mode
    r_bar = float(np.mean(z_u - mu_u))
    var_b = sigma_b**2
    var_e = sigma_eps**2
    b_hat = (n_u * var_b / (var_e + n_u * var_b)) * r_bar
    sd_post = float(np.sqrt((var_e * var_b) / (var_e + n_u * var_b)))

    def log_int(b: float) -> float:
        return float(
            np.sum(stats.norm.logpdf(z_u, loc=mu_u + b, scale=sigma_eps))
            + np.sum(stats.norm.logsf(c_c, loc=mu_c + b, scale=sigma_eps))
            + stats.norm.logpdf(b, loc=0.0, scale=sigma_b)
        )

    lmax = log_int(b_hat)
    val, _ = integrate.quad(
        lambda b: float(np.exp(log_int(b) - lmax)),
        b_hat - 15.0 * sd_post,
        b_hat + 15.0 * sd_post,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    ref_ll = float(lmax + np.log(val))

    # Prior-centered GH vs conjugate-centered GH at K = 15, 31, 63
    from midas_eval.models.marginalization import gauss_hermite_standard_normal_rule

    rows = []
    for k in (15, 31, 63):
        u_nodes, log_w = gauss_hermite_standard_normal_rule(k)
        # Naive prior-centered GH
        b_prior = sigma_b * u_nodes
        ll_prior_k = np.array([
            np.sum(stats.norm.logpdf(z_u, loc=mu_u + b, scale=sigma_eps))
            + np.sum(stats.norm.logsf(c_c, loc=mu_c + b, scale=sigma_eps))
            for b in b_prior
        ])
        prior_gh_ll = float(special.logsumexp(ll_prior_k + log_w))

        # Our conjugate-centered GH
        with pm.Model() as m_c:
            sb = pm.HalfNormal("sb", sigma=1.0)
            se = pm.HalfNormal("se", sigma=1.0)
            pm.Potential(
                "ll",
                gh_censored_normal_intercept_marginal_logp_pytensor(
                    z_uncens=z_u,
                    mu_uncens=pt.as_tensor_variable(mu_u),
                    g_uncens=np.zeros(n_u, dtype=np.int64),
                    c_cens=c_c,
                    mu_cens=pt.as_tensor_variable(mu_c),
                    g_cens=np.zeros(n_c, dtype=np.int64),
                    n_groups=1,
                    sigma_b=sb,
                    sigma_eps=se,
                    n_nodes=k,
                    include_log_jacobian=False,
                ),
            )
        fn = m_c.compile_logp(vars=[m_c.potentials[0]])
        conj_gh_ll = float(fn({"sb_log__": np.log(sigma_b), "se_log__": np.log(sigma_eps)}))
        rows.append(
            {
                "n_nodes": k,
                "ref_logp": ref_ll,
                "prior_centered_abs_err": abs(prior_gh_ll - ref_ll),
                "conjugate_centered_abs_err": abs(conj_gh_ll - ref_ll),
            }
        )
    return {"n_uncens": n_u, "n_cens": n_c, "sigma_b": sigma_b, "sigma_eps": sigma_eps, "results": rows}


def _make_lognormal_scaling_design(n_tasks: int, n_models: int = 8, reps_per_task: int = 10, seed: int = 20261207):
    rng = np.random.default_rng(seed + n_tasks)
    n_obs = n_tasks * reps_per_task
    task_idx = np.repeat(np.arange(n_tasks, dtype=np.int64), reps_per_task)
    # 2 distinct discrete models & 2 discrete covariate profiles per task -> exact 2.5x cell compression!
    model_idx = (np.arange(n_obs) % 2 + (task_idx % n_models)) % n_models
    c0 = (np.arange(n_obs) % 2).astype(np.float64)
    c1 = ((np.arange(n_obs) // 2) % 2).astype(np.float64)
    c2 = (task_idx % 2).astype(np.float64)
    c3 = ((task_idx // 2) % 2).astype(np.float64)
    X_dur = np.column_stack([c0, c1, c2, c3])

    psi_true = np.linspace(-0.6, 0.6, n_models)
    b_true = rng.normal(0.0, 0.55, size=n_tasks)
    beta_true = np.array([0.45, -0.35, 0.25, -0.20])
    mu_z = 2.5 + psi_true[model_idx] + b_true[task_idx] + X_dur @ beta_true
    z_obs = rng.normal(mu_z, 0.50)

    df = pd.DataFrame(
        {
            "trial_id": np.arange(n_obs).astype(str),
            "model": [f"M{m:02d}" for m in model_idx],
            "scaffold": "S0",
            "suite": "E0",
            "task_family": "F0",
            "task_id": [f"T{t:05d}" for t in task_idx],
            "human_minutes": 10.0,
            "score_binarized": np.zeros(n_obs, dtype=np.int64),
            "compute_value": np.exp(z_obs),
            "compute_cap": np.nan,
            "is_right_censored": False,
            "error_type": "none",
        }
    )
    design = build_agent_design(
        df,
        X_dur_cov=X_dur,
        dur_cov_names=("c0", "c1", "c2", "c3"),
        require_accuracy=False,
    )
    return design, b_true


def benchmark_track_a_lognormal() -> list[dict[str, object]]:
    """Track A: Uncensored LogNormal exact compression + closed-form Gaussian marginalization."""
    shared_vars = ["mu_tok", "sigma_tok", "sigma_psi", "sigma_task_tok", "beta_dur_cov"]
    base_cfg = {
        "include_accuracy_submodel": False,
        "include_compute_submodel": True,
        "couple_model_effects": False,
        "include_model_horizon_slopes": False,
        "include_scaffold_effects": False,
        "include_suite_effects": False,
        "include_task_family_effects": False,
        "include_task_effects": True,
        "include_dur_covariates": True,
    }

    records: list[dict[str, object]] = []
    for n_tasks in (50, 250, 1000, 4000):
        print(f"[Track A] T={n_tasks} (N={n_tasks * 10:,}) ...", flush=True)
        design, b_true = _make_lognormal_scaling_design(n_tasks=n_tasks, reps_per_task=10)
        entry: dict[str, object] = {"n_tasks": n_tasks, "n_obs": len(design.task_idx), "methods": {}}

        modes = [
            ("explicit_row", AgentMidasConfig(compress_uncensored_compute=False, marginalize_task_effects=False, **base_cfg)),
            ("explicit_compressed", AgentMidasConfig(compress_uncensored_compute=True, marginalize_task_effects=False, **base_cfg)),
            ("closed_form_marginal", AgentMidasConfig(compress_uncensored_compute=True, marginalize_task_effects=True, **base_cfg)),
        ]
        # Skip redundant explicit_compressed at T=4000 to keep benchmark crisp (keep explicit_row vs closed_form_marginal!)
        if n_tasks == 4000:
            modes = [modes[0], modes[2]]

        idatas: dict[str, az.InferenceData] = {}
        for name, cfg in modes:
            model = build_agent_midas_model(design, cfg)
            n_free_dims = int(sum(int(np.prod(v.shape)) for v in model.initial_point().values()))
            idata, t_comp, t_samp = _sample_with_timing(model, draws=500, tune=500, chains=4, seed=20261207)
            t_tot = t_comp + t_samp
            diag = _extract_diag_and_moments(idata, shared_vars)
            ess_per_sec_total = float(diag["min_ess_bulk"] / max(t_tot, 1e-9))
            ess_per_sec_sample = float(diag["min_ess_bulk"] / max(t_samp, 1e-9))
            entry["methods"][name] = {
                "n_free_dims": n_free_dims,
                "compile_sec": round(t_comp, 3),
                "sample_sec": round(t_samp, 3),
                "total_sec": round(t_tot, 3),
                "ess_per_sec_total": round(ess_per_sec_total, 2),
                "ess_per_sec_sample": round(ess_per_sec_sample, 2),
                **diag,
            }
            idatas[name] = idata
            print(
                f"  {name:22s}: dims={n_free_dims:5d} | compile={t_comp:5.2f}s sample={t_samp:6.2f}s "
                f"total={t_tot:6.2f}s | minESS={diag['min_ess_bulk']:7.1f} | "
                f"ESS/s={ess_per_sec_total:7.1f} | rhat={diag['max_rhat']:.4f} div={diag['divergences']}",
                flush=True,
            )

        # MCSE parity & analytical group-intercept recovery check
        ref_m = entry["methods"]["explicit_row"]["moments"]
        for name in list(entry["methods"].keys()):
            if name != "explicit_row":
                z_map = _mcse_z_table(ref_m, entry["methods"][name]["moments"])
                entry["methods"][name]["max_mcse_z_vs_explicit"] = round(max(z_map.values()), 3)
                entry["methods"][name]["mcse_z_by_param"] = {k: round(v, 3) for k, v in z_map.items()}

        # Verify analytical recovery of b_t matches explicit NUTS posterior means on T=250
        if n_tasks == 250:
            id_m = idatas["closed_form_marginal"]
            id_e = idatas["explicit_row"]
            mu_s = np.asarray(id_m.posterior["mu_tok"].values).reshape(-1)
            psi_s = np.asarray(id_m.posterior["psi"].values).reshape(-1, len(design.models))
            beta_s = np.asarray(id_m.posterior["beta_dur_cov"].values).reshape(-1, design.X_dur_cov.shape[1])
            sb_s = np.asarray(id_m.posterior["sigma_task_tok"].values).reshape(-1)
            se_s = np.asarray(id_m.posterior["sigma_tok"].values).reshape(-1)
            # Subsample 400 draws for fast recovery check
            sub = np.linspace(0, len(mu_s) - 1, 400, dtype=int)
            mu_obs_draws = (
                mu_s[sub, None]
                + psi_s[sub][:, design.model_idx]
                + beta_s[sub] @ design.X_dur_cov.T
            )
            rec = sample_gaussian_group_intercepts_posterior(
                design.log_compute, mu_obs_draws, design.task_idx, n_tasks, sb_s[sub], se_s[sub], seed=42
            )
            b_mean_marg = rec["post_mean"].mean(axis=0)
            b_mean_expl = np.asarray(id_e.posterior["v_task_tok"].values).reshape(-1, n_tasks).mean(axis=0)
            entry["analytical_b_recovery_check"] = {
                "corr_marg_vs_explicit_mean": float(np.corrcoef(b_mean_marg, b_mean_expl)[0, 1]),
                "max_abs_diff_b_mean": float(np.max(np.abs(b_mean_marg - b_mean_expl))),
                "rmse_vs_true_marg": float(np.sqrt(np.mean((b_mean_marg - b_true) ** 2))),
                "rmse_vs_true_explicit": float(np.sqrt(np.mean((b_mean_expl - b_true) ** 2))),
            }

        speedup_total = entry["methods"]["explicit_row"]["total_sec"] / max(
            entry["methods"]["closed_form_marginal"]["total_sec"], 1e-9
        )
        speedup_ess_s = entry["methods"]["closed_form_marginal"]["ess_per_sec_total"] / max(
            entry["methods"]["explicit_row"]["ess_per_sec_total"], 1e-9
        )
        entry["speedup_total_wallclock"] = round(float(speedup_total), 2)
        entry["speedup_ess_per_sec"] = round(float(speedup_ess_s), 2)
        records.append(entry)
    return records


def _make_sparse_binary_crossed_dataset(n_tasks: int, n_models: int = 20, seed: int = 20261207):
    """Sparse crossed binary dataset modeled after U8/Q6 (mean ~2.5 obs/task, max <= 8)."""
    rng = np.random.default_rng(seed + n_tasks)
    # 1 + Poisson(1.5) clipped to [1, 8] -> mean ~2.5 train observations per task!
    n_per_task_tr = np.clip(1 + rng.poisson(1.5, size=n_tasks), 1, 8)
    n_tr = int(n_per_task_tr.sum())
    t_tr = np.repeat(np.arange(n_tasks, dtype=np.int64), n_per_task_tr)
    m_tr = rng.integers(0, n_models, size=n_tr)
    X_tr = rng.normal(0.0, 1.0, size=(n_tr, 4))

    # Held-out test set: 1 obs from half of known tasks + 20% unseen tasks
    n_te_seen = min(n_tasks, 600)
    n_te_unseen = max(50, n_te_seen // 4)
    t_te = np.concatenate([
        rng.choice(n_tasks, size=n_te_seen, replace=False),
        np.full(n_te_unseen, -1, dtype=np.int64),
    ])
    n_te = len(t_te)
    m_te = rng.integers(0, n_models, size=n_te)
    X_te = rng.normal(0.0, 1.0, size=(n_te, 4))

    theta_true = rng.normal(0.0, 0.75, size=n_models)
    b_true = rng.normal(0.0, 0.85, size=n_tasks)
    beta_true = np.array([0.6, -0.5, 0.35, -0.25])
    mu_true = -0.2

    eta_tr = mu_true + theta_true[m_tr] + b_true[t_tr] + X_tr @ beta_true
    y_tr = rng.binomial(1, special.expit(eta_tr)).astype(np.int64)

    b_te = np.where(t_te >= 0, b_true[np.maximum(t_te, 0)], rng.normal(0.0, 0.85, size=n_te))
    eta_te = mu_true + theta_true[m_te] + b_te + X_te @ beta_true
    y_te = rng.binomial(1, special.expit(eta_te)).astype(np.int64)

    df_tr = pd.DataFrame(
        {
            "trial_id": np.arange(n_tr).astype(str),
            "model": [f"M{m:02d}" for m in m_tr],
            "scaffold": "S0",
            "suite": "E0",
            "task_family": "F0",
            "task_id": [f"T{t:05d}" for t in t_tr],
            "human_minutes": 10.0,
            "score_binarized": y_tr,
            "compute_value": np.nan,
            "compute_cap": np.nan,
            "is_right_censored": False,
            "error_type": "none",
        }
    )
    design_tr = build_agent_design(df_tr, X_cov=X_tr, cov_names=("x0", "x1", "x2", "x3"))
    # Map original model/task IDs into design_tr's deterministic sorted ordering!
    m_map = {f"M{m:02d}": i for i, m in enumerate(range(n_models))}
    m_to_idx = {name: i for i, name in enumerate(design_tr.models)}
    t_to_idx = {name: i for i, name in enumerate(design_tr.tasks)}
    m_te_idx = np.array([m_to_idx[f"M{m:02d}"] for m in m_te], dtype=np.int64)
    t_te_idx = np.array([t_to_idx[f"T{t:05d}"] if t >= 0 else -1 for t in t_te], dtype=np.int64)
    _ = m_map
    return design_tr, (y_te, m_te_idx, t_te_idx, X_te)


def _predict_binary_nll_explicit(idata: az.InferenceData, m_te: np.ndarray, t_te: np.ndarray, X_te: np.ndarray, seed: int) -> float:
    mu_s = np.asarray(idata.posterior["mu_acc"].values).reshape(-1)
    th_s = np.asarray(idata.posterior["theta"].values).reshape(-1, len(idata.posterior.coords["model"]))
    vt_s = np.asarray(idata.posterior["v_task_acc"].values).reshape(-1, len(idata.posterior.coords["task"]))
    st_s = np.asarray(idata.posterior["sigma_task_acc"].values).reshape(-1)
    be_s = np.asarray(idata.posterior["beta_cov"].values).reshape(-1, X_te.shape[1])

    rng = np.random.default_rng(seed)
    n_s = len(mu_s)
    unseen = t_te < 0
    seen = ~unseen
    probs_sum = np.zeros(len(m_te), dtype=np.float64)
    for s in range(n_s):
        eta = mu_s[s] + th_s[s, m_te] + X_te @ be_s[s]
        if np.any(seen):
            eta[seen] += vt_s[s, t_te[seen]]
        if np.any(unseen):
            eta[unseen] += rng.normal(0.0, st_s[s], size=int(unseen.sum()))
        probs_sum += special.expit(eta)
    p = np.clip(probs_sum / n_s, 1e-12, 1.0 - 1e-12)
    return p


def _predict_binary_probs_gh(
    idata: az.InferenceData,
    design_tr,
    m_te: np.ndarray,
    t_te: np.ndarray,
    X_te: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    mu_s = np.asarray(idata.posterior["mu_acc"].values).reshape(-1)
    th_s = np.asarray(idata.posterior["theta"].values).reshape(-1, len(design_tr.models))
    st_s = np.asarray(idata.posterior["sigma_task_acc"].values).reshape(-1)
    be_s = np.asarray(idata.posterior["beta_cov"].values).reshape(-1, X_te.shape[1])

    # Use 500 evenly spaced posterior draws for fast exact Rao-Blackwellized prediction
    sub = np.linspace(0, len(mu_s) - 1, min(500, len(mu_s)), dtype=int)
    eta_tr = mu_s[sub, None] + th_s[sub][:, design_tr.model_idx] + be_s[sub] @ design_tr.X_cov.T
    eta_te = mu_s[sub, None] + th_s[sub][:, m_te] + be_s[sub] @ X_te.T
    return predict_gh_binary_posterior_probs(
        y_train=design_tr.y,
        eta_train_draws=eta_tr,
        g_train=design_tr.task_idx,
        eta_test_draws=eta_te,
        g_test=t_te,
        n_groups=len(design_tr.tasks),
        sigma_b_draws=st_s[sub],
        n_nodes=n_nodes,
    )


def benchmark_track_b_sparse_binary() -> list[dict[str, object]]:
    """Track B: Sparse binary crossed effects — explicit NUTS vs 15/31-node GH (same priors!)."""
    shared_vars = ["mu_acc", "sigma_theta", "sigma_task_acc", "beta_cov"]
    base_cfg = {
        "include_accuracy_submodel": True,
        "include_compute_submodel": False,
        "couple_model_effects": False,
        "include_model_horizon_slopes": False,
        "include_scaffold_effects": False,
        "include_suite_effects": False,
        "include_task_family_effects": False,
        "include_task_effects": True,
        "include_covariates": True,
        "store_trial_probs": False,
    }

    records: list[dict[str, object]] = []
    for n_tasks in (100, 500, 2000):
        design_tr, (y_te, m_te, t_te, X_te) = _make_sparse_binary_crossed_dataset(n_tasks=n_tasks)
        print(f"[Track B] T={n_tasks} (N_train={len(design_tr.y):,}, M={len(design_tr.models)}) ...", flush=True)
        entry: dict[str, object] = {
            "n_tasks": n_tasks,
            "n_models": len(design_tr.models),
            "n_obs_train": len(design_tr.y),
            "mean_obs_per_task": round(float(len(design_tr.y) / n_tasks), 2),
            "methods": {},
        }

        modes = [
            ("explicit_nuts", AgentMidasConfig(marginalize_task_effects=False, **base_cfg), None),
            ("gh15_marginal", AgentMidasConfig(marginalize_task_effects=True, marginalize_gh_nodes=15, **base_cfg), 15),
            ("gh31_marginal", AgentMidasConfig(marginalize_task_effects=True, marginalize_gh_nodes=31, **base_cfg), 31),
        ]
        preds: dict[str, np.ndarray] = {}
        for name, cfg, gh_k in modes:
            model = build_agent_midas_model(design_tr, cfg)
            n_free_dims = int(sum(int(np.prod(v.shape)) for v in model.initial_point().values()))
            idata, t_comp, t_samp = _sample_with_timing(model, draws=500, tune=500, chains=4, seed=20261207)
            t_tot = t_comp + t_samp
            diag = _extract_diag_and_moments(idata, shared_vars)
            ess_per_sec_total = float(diag["min_ess_bulk"] / max(t_tot, 1e-9))

            if gh_k is None:
                p_te = _predict_binary_nll_explicit(idata, m_te, t_te, X_te, seed=20261207)
                min_gh_ess = None
            else:
                p_te = _predict_binary_probs_gh(idata, design_tr, m_te, t_te, X_te, n_nodes=gh_k)
                # Diagnose GH quadrature ESS at posterior mean parameters
                mu_hat = float(np.mean(idata.posterior["mu_acc"].values))
                th_hat = np.mean(idata.posterior["theta"].values, axis=(0, 1))
                be_hat = np.mean(idata.posterior["beta_cov"].values, axis=(0, 1))
                st_hat = float(np.mean(idata.posterior["sigma_task_acc"].values))
                eta_hat = mu_hat + th_hat[design_tr.model_idx] + design_tr.X_cov @ be_hat
                _, gh_ess = gh_binary_intercept_marginal_logp_numpy(
                    design_tr.y, eta_hat, design_tr.task_idx, n_tasks, st_hat, n_nodes=gh_k
                )
                min_gh_ess = float(np.min(gh_ess))

            preds[name] = p_te
            nll = float(-np.mean(y_te * np.log(np.clip(p_te, 1e-12, 1.0 - 1e-12)) + (1.0 - y_te) * np.log(np.clip(1.0 - p_te, 1e-12, 1.0 - 1e-12))))
            entry["methods"][name] = {
                "n_free_dims": n_free_dims,
                "compile_sec": round(t_comp, 3),
                "sample_sec": round(t_samp, 3),
                "total_sec": round(t_tot, 3),
                "ess_per_sec_total": round(ess_per_sec_total, 2),
                "heldout_nll": round(nll, 5),
                "min_gh_ess": round(min_gh_ess, 2) if min_gh_ess is not None else None,
                **diag,
            }
            print(
                f"  {name:15s}: dims={n_free_dims:5d} | compile={t_comp:5.2f}s sample={t_samp:6.2f}s "
                f"total={t_tot:6.2f}s | minESS={diag['min_ess_bulk']:7.1f} | ESS/s={ess_per_sec_total:7.1f} | "
                f"NLL={nll:.5f} | rhat={diag['max_rhat']:.4f} div={diag['divergences']}",
                flush=True,
            )

        ref_m = entry["methods"]["explicit_nuts"]["moments"]
        for name in ("gh15_marginal", "gh31_marginal"):
            z_map = _mcse_z_table(ref_m, entry["methods"][name]["moments"])
            entry["methods"][name]["max_mcse_z_vs_explicit"] = round(max(z_map.values()), 3)
            entry["methods"][name]["max_prob_diff_vs_explicit"] = round(
                float(np.max(np.abs(preds[name] - preds["explicit_nuts"]))), 5
            )
            entry["methods"][name]["mean_abs_prob_diff_vs_explicit"] = round(
                float(np.mean(np.abs(preds[name] - preds["explicit_nuts"]))), 5
            )

        entry["speedup_total_wallclock_gh15"] = round(
            float(entry["methods"]["explicit_nuts"]["total_sec"] / max(entry["methods"]["gh15_marginal"]["total_sec"], 1e-9)), 2
        )
        entry["speedup_total_wallclock_gh31"] = round(
            float(entry["methods"]["explicit_nuts"]["total_sec"] / max(entry["methods"]["gh31_marginal"]["total_sec"], 1e-9)), 2
        )
        entry["speedup_ess_per_sec_gh31"] = round(
            float(entry["methods"]["gh31_marginal"]["ess_per_sec_total"] / max(entry["methods"]["explicit_nuts"]["ess_per_sec_total"], 1e-9)), 2
        )
        records.append(entry)
    return records


def benchmark_track_b2_binomial_compressed_gh() -> dict[str, object]:
    """Regime B2: Binomial-compressed crossed binary NMA (Q6-like: 20 models x 500 studies, 40 patients/arm).

    Demonstrates where Binomial sufficient-stat aggregation + GH marginalization eliminates
    20,000-trial / 500-intercept overhead simultaneously (same priors!).
    """
    rng = np.random.default_rng(20261211)
    n_models = 20
    n_tasks = 500
    patients_per_arm = 40
    # Each study tests 2 or 3 random drugs -> ~1,200 arms, ~48,000 binary patient trials!
    rows = []
    theta_true = rng.normal(0.0, 0.55, size=n_models)
    b_true = rng.normal(0.0, 0.70, size=n_tasks)
    for t in range(n_tasks):
        n_arms = 2 if (t % 3 != 0) else 3
        chosen = rng.choice(n_models, size=n_arms, replace=False)
        for m in chosen:
            p_arm = float(special.expit(-0.1 + theta_true[m] + b_true[t]))
            y_vec = rng.binomial(1, p_arm, size=patients_per_arm)
            for idx_p, y_val in enumerate(y_vec):
                rows.append(
                    {
                        "trial_id": f"t{t}_m{m}_p{idx_p}",
                        "model": f"D{m:02d}",
                        "scaffold": "S0",
                        "suite": "E0",
                        "task_family": "F0",
                        "task_id": f"S{t:04d}",
                        "human_minutes": 10.0,
                        "score_binarized": int(y_val),
                        "compute_value": np.nan,
                        "compute_cap": np.nan,
                        "is_right_censored": False,
                        "error_type": "none",
                    }
                )
    df = pd.DataFrame(rows)
    design = build_agent_design(df)
    shared_vars = ["mu_acc", "sigma_theta", "sigma_task_acc"]
    base_cfg = {
        "include_accuracy_submodel": True,
        "include_compute_submodel": False,
        "couple_model_effects": False,
        "include_model_horizon_slopes": False,
        "include_scaffold_effects": False,
        "include_suite_effects": False,
        "include_task_family_effects": False,
        "include_task_effects": True,
        "include_covariates": False,
        "store_trial_probs": False,
    }
    print(
        f"\n[Track B2 — Binomial-Compressed NMA] T={n_tasks} studies, M={n_models} drugs, N={len(df):,} trials ...",
        flush=True,
    )
    out: dict[str, object] = {
        "n_tasks": n_tasks,
        "n_models": n_models,
        "n_trials": len(df),
        "methods": {},
    }
    modes = [
        ("explicit_row_bernoulli", AgentMidasConfig(use_binomial_aggregation=False, marginalize_task_effects=False, **base_cfg)),
        ("explicit_binomial", AgentMidasConfig(use_binomial_aggregation=True, marginalize_task_effects=False, **base_cfg)),
        ("binomial_gh31_marginal", AgentMidasConfig(use_binomial_aggregation=True, marginalize_task_effects=True, marginalize_gh_nodes=31, **base_cfg)),
    ]
    for name, cfg in modes:
        model = build_agent_midas_model(design, cfg)
        n_free = int(sum(int(np.prod(v.shape)) for v in model.initial_point().values()))
        idata, tc, ts = _sample_with_timing(model, draws=500, tune=500, chains=4, seed=20261207)
        tot = tc + ts
        diag = _extract_diag_and_moments(idata, shared_vars)
        ess_s = float(diag["min_ess_bulk"] / max(tot, 1e-9))
        out["methods"][name] = {
            "n_free_dims": n_free,
            "compile_sec": round(tc, 3),
            "sample_sec": round(ts, 3),
            "total_sec": round(tot, 3),
            "ess_per_sec_total": round(ess_s, 2),
            **diag,
        }
        print(
            f"  {name:24s}: dims={n_free:4d} | compile={tc:5.2f}s sample={ts:6.2f}s "
            f"total={tot:6.2f}s | minESS={diag['min_ess_bulk']:7.1f} | ESS/s={ess_s:7.1f} | "
            f"rhat={diag['max_rhat']:.4f} div={diag['divergences']}",
            flush=True,
        )
    ref_m = out["methods"]["explicit_binomial"]["moments"]
    z_map = _mcse_z_table(ref_m, out["methods"]["binomial_gh31_marginal"]["moments"])
    out["methods"]["binomial_gh31_marginal"]["max_mcse_z_vs_explicit_binomial"] = round(max(z_map.values()), 3)
    out["speedup_ess_per_sec_vs_row"] = round(
        float(out["methods"]["binomial_gh31_marginal"]["ess_per_sec_total"] / max(out["methods"]["explicit_row_bernoulli"]["ess_per_sec_total"], 1e-9)), 2
    )
    out["speedup_total_wallclock_vs_row"] = round(
        float(out["methods"]["explicit_row_bernoulli"]["total_sec"] / max(out["methods"]["binomial_gh31_marginal"]["total_sec"], 1e-9)), 2
    )
    return out


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Part 1: Gauss-Hermite 15 vs 31 vs 63 Error Surface vs scipy.integrate.quad ===", flush=True)
    gh_df = audit_gauss_hermite_accuracy(
        group_sizes=(1, 3, 10, 50, 200, 1000),
        sigma_grid=(0.2, 0.8, 1.5, 2.5),
        node_counts=(15, 31, 63),
        seed=20261207,
    )
    print(
        gh_df.pivot_table(index=["n_group", "sigma_b"], columns="n_nodes", values=["abs_err_logp", "gh_ess"]).to_string(),
        flush=True,
    )

    print("\n=== Part 1B: Conjugate-Centered vs Prior-Centered GH on Dense Mixed-Censoring Group ===", flush=True)
    conj_bench = benchmark_censored_conjugate_vs_prior_gh()
    for r in conj_bench["results"]:
        print(
            f"  K={r['n_nodes']:2d}: prior_centered_err={r['prior_centered_abs_err']:.3e} | "
            f"conjugate_centered_err={r['conjugate_centered_abs_err']:.3e}",
            flush=True,
        )

    print("\n=== Part 2: Track A — Uncensored LogNormal Scaling (Unchanged Priors) ===", flush=True)
    track_a = benchmark_track_a_lognormal()

    print("\n=== Part 3: Track B — Sparse Binary Crossed GH Scaling (Unchanged Priors) ===", flush=True)
    track_b = benchmark_track_b_sparse_binary()

    print("\n=== Part 3B: Track B2 — Binomial-Compressed NMA (48k trials -> 1.2k arms) ===", flush=True)
    track_b2 = benchmark_track_b2_binomial_compressed_gh()

    payload = {
        "benchmark": "v0.3_marginalization_and_compression_scaling",
        "priors_unchanged": True,
        "gh_error_surface": gh_df.to_dict(orient="records"),
        "conjugate_vs_prior_censored_gh": conj_bench,
        "track_a_lognormal_scaling": track_a,
        "track_b_sparse_binary_scaling": track_b,
        "track_b2_binomial_nma_scaling": track_b2,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
