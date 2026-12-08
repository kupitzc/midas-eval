"""Stage 1 v0.3 tests: exact compression/marginalization parity, GH error surface, and stacking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model
from midas_eval.models.marginalization import (
    audit_gauss_hermite_accuracy,
    compress_uncensored_lognormal_cells,
    compressed_normal_logp_numpy,
    exact_1d_binary_marginal_logp_quad,
    gaussian_intercept_marginal_logp_numpy,
    gh_binary_intercept_marginal_logp_numpy,
    gh_binary_intercept_marginal_logp_pytensor,
    gh_censored_normal_intercept_marginal_logp_pytensor,
    predict_censored_normal_group_marginal_lpd,
    sample_gaussian_group_intercepts_posterior,
)
from midas_eval.models.residual_stacking import (
    evaluate_by_support_bucket,
    fit_and_predict_residual_stacking,
    fit_cross_fitted_gbdt_offset,
)


def _make_synthetic_agent_design(
    *,
    n_models: int = 4,
    n_tasks: int = 12,
    n_reps: int = 8,
    cens_frac: float = 0.0,
    with_dur_cov: bool = True,
    seed: int = 20261207,
):
    rng = np.random.default_rng(seed)
    rows = []
    dur_cov_rows = []
    cov_rows = []
    task_b = rng.normal(0.0, 0.7, size=n_tasks)
    model_eff = np.linspace(-0.6, 0.6, n_models)

    for m in range(n_models):
        for t in range(n_tasks):
            for r in range(n_reps):
                # Discrete repeated covariate profile so compression merges multiple rows cleanly
                c0 = float(r % 2)
                c1 = float((t + r) % 3 - 1)
                dur_cov_rows.append([c0, c1])
                cov_rows.append([c0, c1])
                mu_z = 2.0 + model_eff[m] + task_b[t] + 0.4 * c0 - 0.25 * c1
                z_true = float(rng.normal(mu_z, 0.55))
                cap_z = mu_z + 0.85
                is_cens = bool(cens_frac > 0.0 and rng.random() < cens_frac and z_true > cap_z)
                eta = 0.2 + model_eff[m] + task_b[t] + 0.3 * c0
                y = int(rng.binomial(1, special.expit(eta)))
                rows.append(
                    {
                        "trial_id": f"m{m}_t{t}_r{r}",
                        "model": f"M{m}",
                        "scaffold": "S0",
                        "suite": "E0",
                        "task_family": "F0",
                        "task_id": f"T{t:02d}",
                        "human_minutes": 10.0,
                        "score_binarized": y,
                        "compute_value": np.nan if is_cens else float(np.exp(z_true)),
                        "compute_cap": float(np.exp(cap_z)) if is_cens else np.nan,
                        "is_right_censored": is_cens,
                        "error_type": "none",
                    }
                )
    df = pd.DataFrame(rows)
    X_dur = np.asarray(dur_cov_rows, dtype=np.float64) if with_dur_cov else None
    X_cov = np.asarray(cov_rows, dtype=np.float64)
    return build_agent_design(
        df,
        X_cov=X_cov,
        cov_names=("c0", "c1"),
        X_dur_cov=X_dur,
        dur_cov_names=("d0", "d1") if with_dur_cov else (),
    )


def test_uncensored_lognormal_compression_exact_logp_and_dlogp_parity() -> None:
    """Lossless (n, mean_z, sse_z) compression matches row-level Normal/LogNormal to <= 1e-10."""
    pytest.importorskip("pymc")
    rng = np.random.default_rng(7)
    # 1. Direct NumPy parity with scipy.stats.lognorm (including -sum(z) Jacobian)
    g = rng.integers(0, 6, size=300)
    x = rng.integers(0, 3, size=(300, 2)).astype(np.float64)
    mu_true = 1.3 + 0.2 * g + 0.5 * x[:, 0] - 0.3 * x[:, 1]
    sigma = 0.65
    z = rng.normal(mu_true, sigma)
    y = np.exp(z)

    cells = compress_uncensored_lognormal_cells(z, {"g": g}, x_cov=x)
    assert cells.compression_ratio > 5.0
    mu_cell = mu_true[cells.representative_idx]

    ll_comp_lognorm = compressed_normal_logp_numpy(mu_cell, sigma, cells, include_log_jacobian=True)
    ll_scipy_lognorm = float(np.sum(stats.lognorm.logpdf(y, s=sigma, scale=np.exp(mu_true))))
    assert np.isclose(ll_comp_lognorm, ll_scipy_lognorm, atol=1e-11, rtol=1e-12)

    ll_comp_norm = compressed_normal_logp_numpy(mu_cell, sigma, cells, include_log_jacobian=False)
    ll_scipy_norm = float(np.sum(stats.norm.logpdf(z, loc=mu_true, scale=sigma)))
    assert np.isclose(ll_comp_norm, ll_scipy_norm, atol=1e-11, rtol=1e-12)

    # 2. Full PyMC AgentMidasModel parity (mixed uncensored + right-censored + X_dur_cov):
    #    exact logp AND exact gradient (dlogp) match to atol <= 1e-10
    design = _make_synthetic_agent_design(n_models=4, n_tasks=10, n_reps=10, cens_frac=0.25, with_dur_cov=True)
    base_kwargs = {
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
    m_row = build_agent_midas_model(design, AgentMidasConfig(compress_uncensored_compute=False, **base_kwargs))
    m_cmp = build_agent_midas_model(design, AgentMidasConfig(compress_uncensored_compute=True, **base_kwargs))

    pt = m_row.initial_point()
    # Perturb away from symmetric zero initial point so every gradient entry is nontrivial
    pt_test = {k: v + rng.normal(0.0, 0.25, size=np.shape(v)) for k, v in pt.items()}
    lp_row = float(m_row.compile_logp()(pt_test))
    lp_cmp = float(m_cmp.compile_logp()(pt_test))
    g_row = m_row.compile_dlogp()(pt_test)
    g_cmp = m_cmp.compile_dlogp()(pt_test)

    assert np.isclose(lp_row, lp_cmp, atol=1e-10, rtol=1e-11), f"logp diff={abs(lp_row - lp_cmp)}"
    assert np.allclose(g_row, g_cmp, atol=1e-10, rtol=1e-10), f"max grad diff={np.max(np.abs(g_row - g_cmp))}"


def test_closed_form_gaussian_marginalization_exact_logp_dlogp_and_recovery() -> None:
    """Sherman-Morrison marginal logp/dlogp matches explicit block-diagonal MvNormal to <= 1e-10."""
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt

    rng = np.random.default_rng(19)
    design = _make_synthetic_agent_design(n_models=4, n_tasks=12, n_reps=6, cens_frac=0.0, with_dur_cov=True)

    # 1. Verify NumPy & PyTensor Sherman-Morrison against explicit per-group MvNormal(mu_g, s_e^2 I + s_b^2 11^T)
    z = design.log_compute
    g_idx = design.task_idx
    n_groups = len(design.tasks)
    mu_vec = 1.5 + 0.3 * design.model_idx + 0.4 * design.X_dur_cov[:, 0] - 0.2 * design.X_dur_cov[:, 1]
    sigma_b = 0.72
    sigma_eps = 0.58

    ll_exact_mv = 0.0
    for g in range(n_groups):
        mask = g_idx == g
        n_g = int(mask.sum())
        cov = (sigma_eps**2) * np.eye(n_g) + (sigma_b**2) * np.ones((n_g, n_g))
        ll_exact_mv += float(stats.multivariate_normal.logpdf(z[mask], mean=mu_vec[mask], cov=cov))

    ll_sm = gaussian_intercept_marginal_logp_numpy(z, mu_vec, g_idx, n_groups, sigma_b, sigma_eps)
    assert np.isclose(ll_sm, ll_exact_mv, atol=1e-11, rtol=1e-12)

    # 2. Verify PyMC AgentMidasModel(marginalize_task_effects=True) both raw AND compressed
    #    against an explicit block-diagonal MvNormal PyMC reference (logp AND dlogp to <= 1e-10!)
    base_kwargs = {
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
    m_marg_raw = build_agent_midas_model(
        design, AgentMidasConfig(marginalize_task_effects=True, compress_uncensored_compute=False, **base_kwargs)
    )
    m_marg_cmp = build_agent_midas_model(
        design, AgentMidasConfig(marginalize_task_effects=True, compress_uncensored_compute=True, **base_kwargs)
    )
    assert "z_task_tok" not in {rv.name for rv in m_marg_raw.free_RVs}
    assert "z_task_tok" not in {rv.name for rv in m_marg_cmp.free_RVs}

    # Explicit compound-symmetry MvNormal reference with identical priors
    tok_loc = float(np.median(design.log_compute[design.has_compute]))
    with pm.Model() as m_mv_ref:
        mu_tok = pm.Normal("mu_tok", mu=tok_loc, sigma=2.0)
        sigma_tok = pm.HalfNormal("sigma_tok", sigma=1.0)
        sigma_psi = pm.HalfNormal("sigma_psi", sigma=1.5)
        z_psi = pm.Normal("z_psi", mu=0.0, sigma=1.0, shape=len(design.models))
        psi = z_psi * sigma_psi
        sigma_task_tok = pm.HalfNormal("sigma_task_tok", sigma=0.75)
        beta_dur_cov = pm.Normal("beta_dur_cov", mu=0.0, sigma=1.0, shape=design.X_dur_cov.shape[1])
        mu_all = mu_tok + psi[design.model_idx] + pt.dot(design.X_dur_cov, beta_dur_cov)
        for g in range(n_groups):
            idx = np.flatnonzero(g_idx == g)
            n_g = len(idx)
            cov_g = pt.square(sigma_tok) * pt.eye(n_g) + pt.square(sigma_task_tok) * pt.ones((n_g, n_g))
            pm.MvNormal(f"y_g{g}", mu=mu_all[idx], cov=cov_g, observed=z[idx])

    pt0 = m_marg_raw.initial_point()
    pt_test = {k: v + rng.normal(0.0, 0.2, size=np.shape(v)) for k, v in pt0.items()}
    lp_ref = float(m_mv_ref.compile_logp()(pt_test))
    lp_raw = float(m_marg_raw.compile_logp()(pt_test))
    lp_cmp = float(m_marg_cmp.compile_logp()(pt_test))
    assert np.isclose(lp_raw, lp_ref, atol=1e-10, rtol=1e-11)
    assert np.isclose(lp_cmp, lp_ref, atol=1e-10, rtol=1e-11)

    g_ref = m_mv_ref.compile_dlogp()(pt_test)
    g_raw = m_marg_raw.compile_dlogp()(pt_test)
    g_cmp = m_marg_cmp.compile_dlogp()(pt_test)
    assert np.allclose(g_raw, g_ref, atol=1e-10, rtol=1e-10)
    assert np.allclose(g_cmp, g_ref, atol=1e-10, rtol=1e-10)

    # 3. Verify exact analytical conditional posterior recovery (including unseen group n=0)
    mu_draws = np.broadcast_to(mu_vec[None, :], (4, len(z))).copy()
    sb_draws = np.full(4, sigma_b)
    se_draws = np.full(4, sigma_eps)
    rec = sample_gaussian_group_intercepts_posterior(
        z, mu_draws, g_idx, n_groups + 1, sb_draws, se_draws, seed=123
    )
    # Check group 0 against hand formula
    m0 = g_idx == 0
    n0 = int(m0.sum())
    rbar0 = float(np.mean(z[m0] - mu_vec[m0]))
    exp_mean0 = (n0 * sigma_b**2 / (sigma_eps**2 + n0 * sigma_b**2)) * rbar0
    exp_var0 = (sigma_eps**2 * sigma_b**2) / (sigma_eps**2 + n0 * sigma_b**2)
    assert np.isclose(rec["post_mean"][0, 0], exp_mean0, atol=1e-13)
    assert np.isclose(rec["post_var"][0, 0], exp_var0, atol=1e-13)
    # Unseen group recovers prior N(0, sigma_b^2)
    assert np.isclose(rec["post_mean"][0, n_groups], 0.0, atol=1e-14)
    assert np.isclose(rec["post_var"][0, n_groups], sigma_b**2, atol=1e-14)


def test_gauss_hermite_error_surface_and_pytensor_parity() -> None:
    """Verify 15 vs 31 vs 63 GH accuracy vs scipy.integrate.quad and PyTensor/NumPy parity."""
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt

    audit_df = audit_gauss_hermite_accuracy(
        group_sizes=(1, 5, 25, 200),
        sigma_grid=(0.3, 1.0, 2.0),
        node_counts=(15, 31, 63),
        seed=20261207,
    )
    # On sparse groups (n <= 5, sigma <= 1.0), 31-node GH is near machine precision
    sparse = audit_df[(audit_df["n_group"] <= 5) & (audit_df["sigma_b"] <= 1.0) & (audit_df["n_nodes"] == 31)]
    assert float(sparse["abs_err_logp"].max()) < 1e-8
    assert float(sparse["abs_err_dsigma"].max()) < 1e-6

    # Monotone refinement: 63 nodes improves on 15 nodes in the dense high-dispersion regime
    dense_hi = audit_df[(audit_df["n_group"] == 200) & (audit_df["sigma_b"] == 2.0)]
    err_15 = float(dense_hi.loc[dense_hi["n_nodes"] == 15, "abs_err_logp"].iloc[0])
    err_63 = float(dense_hi.loc[dense_hi["n_nodes"] == 63, "abs_err_logp"].iloc[0])
    ess_15 = float(dense_hi.loc[dense_hi["n_nodes"] == 15, "gh_ess"].iloc[0])
    assert err_63 < err_15
    assert ess_15 < 3.0  # Diagnostic correctly detects sharp posterior peak collapse at n=200, K=15

    # Exact PyTensor vs NumPy parity for GH Bernoulli and Binomial
    rng = np.random.default_rng(31)
    y = rng.integers(0, 2, size=80).astype(np.float64)
    eta_val = rng.normal(0.1, 0.8, size=80)
    g = rng.integers(0, 15, size=80)
    sigma_val = 0.85

    np_lp, _ = gh_binary_intercept_marginal_logp_numpy(y, eta_val, g, 15, sigma_val, n_nodes=31)
    with pm.Model() as m_gh:
        sig = pm.HalfNormal("sig", sigma=1.0)
        shift = pm.Normal("shift", mu=0.0, sigma=1.0)
        pm.Potential(
            "ll",
            gh_binary_intercept_marginal_logp_pytensor(
                y, pt.as_tensor_variable(eta_val) + shift, g, 15, sig, n_nodes=31
            ),
        )
    # Extract potential value directly via compile_logp on the potential node alone
    fn_ll = m_gh.compile_logp(vars=[m_gh.potentials[0]])
    pt_lp = float(fn_ll({"sig_log__": np.log(sigma_val), "shift": 0.0}))
    assert np.isclose(pt_lp, np_lp, atol=1e-12, rtol=1e-12)

    # Verify fused Numba Op matches pure-PyTensor autodiff to <= 1e-11 on BOTH logp AND dlogp!
    with pm.Model() as m_gh_numba:
        sig_p = pm.HalfNormal("sig", sigma=1.0)
        shift_p = pm.Normal("shift", mu=0.0, sigma=1.0)
        pm.Potential(
            "ll",
            gh_binary_intercept_marginal_logp_pytensor(
                y, pt.as_tensor_variable(eta_val) + shift_p, g, 15, sig_p, n_nodes=31, use_fast_numba=True
            ),
        )
    pt_eval = {"sig_log__": np.log(sigma_val), "shift": 0.17}
    assert np.isclose(float(m_gh.compile_logp()(pt_eval)), float(m_gh_numba.compile_logp()(pt_eval)), atol=1e-11)
    assert np.allclose(m_gh.compile_dlogp()(pt_eval), m_gh_numba.compile_dlogp()(pt_eval), atol=1e-11)

    # Check exact single-group quad reference agreement on sparse groups
    ref_sum = sum(
        exact_1d_binary_marginal_logp_quad(y[g == k], eta_val[g == k], sigma_val)
        for k in np.unique(g)
    )
    assert abs(np_lp - ref_sum) < 1e-6


def test_hybrid_censored_normal_marginalization_matches_quad_reference() -> None:
    """Verify hybrid closed-form + GH censored Normal marginal logp matches 1D scipy quad."""
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt

    rng = np.random.default_rng(42)
    # Group 0: purely uncensored (closed-form); Group 1: mixed uncensored + right-censored (GH)
    z_u = np.array([1.2, 1.5, 0.9, 2.0, 2.3])
    mu_u_val = np.array([1.0, 1.1, 1.0, 1.8, 1.9])
    g_u = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    c_c = np.array([2.4, 2.6])
    mu_c_val = np.array([1.85, 1.95])
    g_c = np.array([1, 1], dtype=np.int64)
    sigma_b = 0.75
    sigma_eps = 0.55

    # Exact reference for group 0 (closed form) + group 1 (scipy.integrate.quad)
    ll_g0 = gaussian_intercept_marginal_logp_numpy(z_u[:3], mu_u_val[:3], np.zeros(3, dtype=np.int64), 1, sigma_b, sigma_eps)

    def integrand_g1(b: float) -> float:
        ll_u = float(np.sum(stats.norm.logpdf(z_u[3:], loc=mu_u_val[3:] + b, scale=sigma_eps)))
        ll_c = float(np.sum(stats.norm.logsf(c_c, loc=mu_c_val + b, scale=sigma_eps)))
        ll_p = float(stats.norm.logpdf(b, loc=0.0, scale=sigma_b))
        return float(np.exp(ll_u + ll_c + ll_p))

    val_g1, _ = integrate.quad(integrand_g1, -10.0 * sigma_b, 10.0 * sigma_b, epsabs=1e-13, epsrel=1e-12)
    ll_ref = ll_g0 + float(np.log(val_g1))

    with pm.Model() as m_hyb:
        sb = pm.HalfNormal("sb", sigma=1.0)
        se = pm.HalfNormal("se", sigma=1.0)
        pm.Potential(
            "ll",
            gh_censored_normal_intercept_marginal_logp_pytensor(
                z_uncens=z_u,
                mu_uncens=pt.as_tensor_variable(mu_u_val),
                g_uncens=g_u,
                c_cens=c_c,
                mu_cens=pt.as_tensor_variable(mu_c_val),
                g_cens=g_c,
                n_groups=2,
                sigma_b=sb,
                sigma_eps=se,
                n_nodes=31,
                include_log_jacobian=False,
            ),
        )
    fn = m_hyb.compile_logp(vars=[m_hyb.potentials[0]])
    ll_hyb = float(fn({"sb_log__": np.log(sigma_b), "se_log__": np.log(sigma_eps)}))
    assert abs(ll_hyb - ll_ref) < 1e-8
    _ = rng


def test_nutpie_compiles_marginalized_models_and_residual_stacking_matches_mcse() -> None:
    """Verify nutpie Numba compilation + MCSE parity between explicit and GH-marginalized stacking."""
    pytest.importorskip("pymc")
    rng = np.random.default_rng(20261207)

    n_groups = 35
    alpha_true = rng.normal(0.0, 0.9, size=n_groups)
    n_train = 210
    n_test = 105
    g_tr = rng.integers(0, n_groups, size=n_train)
    g_te = rng.integers(0, n_groups + 5, size=n_test)  # includes 5 unseen groups!
    X_tr = rng.normal(0.0, 1.0, size=(n_train, 4))
    X_te = rng.normal(0.0, 1.0, size=(n_test, 4))

    f_tr = 0.8 * X_tr[:, 0] * X_tr[:, 1] - 0.5 * (X_tr[:, 2] > 0.2)
    f_te = 0.8 * X_te[:, 0] * X_te[:, 1] - 0.5 * (X_te[:, 2] > 0.2)
    y_tr = rng.binomial(1, special.expit(f_tr + alpha_true[g_tr]))
    alpha_te = np.where(g_te < n_groups, alpha_true[np.minimum(g_te, n_groups - 1)], rng.normal(0.0, 0.9, size=n_test))
    y_te = rng.binomial(1, special.expit(f_te + alpha_te))

    gbdt_res = fit_cross_fitted_gbdt_offset(
        X_tr,
        y_tr,
        g_tr,
        X_te,
        n_splits=5,
        use_group_cv=True,
        param_grid=({"max_depth": 3, "learning_rate": 0.08, "max_iter": 60, "min_samples_leaf": 10},),
        seed=20261207,
    )
    assert np.all(np.isfinite(gbdt_res.oof_logit_offset))
    assert np.all(np.isfinite(gbdt_res.test_logit_offset))

    fit_marg = fit_and_predict_residual_stacking(
        y_tr,
        g_tr,
        n_groups,
        gbdt_res.oof_logit_offset,
        g_te,
        gbdt_res.test_logit_offset,
        marginalize_groups=True,
        n_gh_nodes=31,
        draws=300,
        tune=300,
        chains=2,
        seed=101,
    )
    fit_expl = fit_and_predict_residual_stacking(
        y_tr,
        g_tr,
        n_groups,
        gbdt_res.oof_logit_offset,
        g_te,
        gbdt_res.test_logit_offset,
        marginalize_groups=False,
        draws=300,
        tune=300,
        chains=2,
        seed=101,
    )
    assert fit_marg.max_rhat < 1.03
    assert fit_expl.max_rhat < 1.03
    # Same prior + same likelihood -> posterior means & predictions agree closely within Monte Carlo SE
    assert abs(fit_marg.sigma_alpha_mean - fit_expl.sigma_alpha_mean) < 0.12
    assert abs(fit_marg.mu_res_mean - fit_expl.mu_res_mean) < 0.08
    assert float(np.max(np.abs(fit_marg.test_probs - fit_expl.test_probs))) < 0.04

    counts_tr = np.bincount(g_tr, minlength=n_groups)
    tr_counts_te = np.where(g_te < n_groups, counts_tr[np.minimum(g_te, n_groups - 1)], 0)
    bucket_df = evaluate_by_support_bucket(
        y_te,
        {"gbdt": gbdt_res.test_probs, "stacked": fit_marg.test_probs},
        tr_counts_te,
    )
    assert "unseen (0)" in set(bucket_df["bucket"])
    assert "overall" in set(bucket_df["bucket"])


def test_censored_normal_marginal_prediction_recovery_matches_explicit_nuts() -> None:
    """Verify marginalized survival-weighted prediction recovery matches explicit NUTS on mixed/unseen groups."""
    pm = pytest.importorskip("pymc")
    import nutpie

    rng = np.random.default_rng(20261215)
    n_groups = 12
    b_true = rng.normal(0.0, 0.75, size=n_groups + 3)  # last 3 are unseen test groups
    sigma_eps_true = 0.50

    # Training: groups 0..5 purely uncensored, groups 6..11 mixed uncensored + right-censored
    z_u_list, g_u_list, c_c_list, g_c_list = [], [], [], []
    for g in range(n_groups):
        n_g = 6
        z_draws = rng.normal(2.0 + b_true[g], sigma_eps_true, size=n_g)
        if g >= 6:
            cap = 2.0 + b_true[g] + 0.35
            for z in z_draws:
                if z > cap:
                    c_c_list.append(cap)
                    g_c_list.append(g)
                else:
                    z_u_list.append(z)
                    g_u_list.append(g)
        else:
            z_u_list.extend(z_draws.tolist())
            g_u_list.extend([g] * n_g)

    z_u = np.asarray(z_u_list, dtype=np.float64)
    g_u = np.asarray(g_u_list, dtype=np.int64)
    c_c = np.asarray(c_c_list, dtype=np.float64)
    g_c = np.asarray(g_c_list, dtype=np.int64)

    # Test set: uncensored + censored rows spanning purely-uncensored, mixed-censored, and unseen (-1) groups
    g_te = np.array([0, 2, 6, 8, 10, -1, -1, 7, 9, -1], dtype=np.int64)
    b_te = np.array([b_true[g if g >= 0 else n_groups + i % 3] for i, g in enumerate(g_te)])
    y_te = rng.normal(2.0 + b_te, sigma_eps_true)
    cens_te = np.array([False, True, False, True, False, False, True, True, False, True], dtype=bool)
    y_te = np.where(cens_te, 2.0 + b_te + 0.25, y_te)

    # 1. Explicit NUTS model (identical priors)
    with pm.Model() as m_expl:
        mu = pm.Normal("mu", mu=2.0, sigma=1.5)
        sb = pm.HalfNormal("sb", sigma=1.0)
        se = pm.HalfNormal("se", sigma=1.0)
        zb = pm.Normal("zb", mu=0.0, sigma=1.0, shape=n_groups)
        b = pm.Deterministic("b", zb * sb)
        pm.Normal("u_obs", mu=mu + b[g_u], sigma=se, observed=z_u)
        pm.Potential("c_obs", pm.logccdf(pm.Normal.dist(mu=mu + b[g_c], sigma=se), c_c))

    id_e = nutpie.sample(nutpie.compile_pymc_model(m_expl), draws=400, tune=400, chains=2, seed=101, progress_bar=False)
    mu_e = np.asarray(id_e.posterior["mu"].values).reshape(-1)
    sb_e = np.asarray(id_e.posterior["sb"].values).reshape(-1)
    se_e = np.asarray(id_e.posterior["se"].values).reshape(-1)
    b_e = np.asarray(id_e.posterior["b"].values).reshape(-1, n_groups)

    # Explicit MCMC test lpd
    ll_e = np.empty((len(mu_e), len(y_te)), dtype=np.float64)
    rng_p = np.random.default_rng(77)
    for s in range(len(mu_e)):
        b_s = np.where(g_te >= 0, b_e[s, np.maximum(g_te, 0)], rng_p.normal(0.0, sb_e[s], size=len(y_te)))
        loc_s = mu_e[s] + b_s
        ll_e[s] = np.where(
            cens_te,
            stats.norm.logsf(y_te, loc=loc_s, scale=se_e[s]),
            stats.norm.logpdf(y_te, loc=loc_s, scale=se_e[s]) - y_te,
        )
    lpd_expl = special.logsumexp(ll_e, axis=0) - np.log(float(len(mu_e)))

    # 2. Marginalized NUTS model (exact closed-form + conjugate-centered GH, identical priors)
    import pytensor.tensor as pt

    with pm.Model() as m_marg:
        mu = pm.Normal("mu", mu=2.0, sigma=1.5)
        sb = pm.HalfNormal("sb", sigma=1.0)
        se = pm.HalfNormal("se", sigma=1.0)
        pm.Potential(
            "marg_obs",
            gh_censored_normal_intercept_marginal_logp_pytensor(
                z_uncens=z_u,
                mu_uncens=pt.ones(len(z_u)) * mu,
                g_uncens=g_u,
                c_cens=c_c,
                mu_cens=pt.ones(len(c_c)) * mu,
                g_cens=g_c,
                n_groups=n_groups,
                sigma_b=sb,
                sigma_eps=se,
                n_nodes=31,
            ),
        )

    id_m = nutpie.sample(nutpie.compile_pymc_model(m_marg), draws=400, tune=400, chains=2, seed=101, progress_bar=False)
    mu_m = np.asarray(id_m.posterior["mu"].values).reshape(-1)
    sb_m = np.asarray(id_m.posterior["sb"].values).reshape(-1)
    se_m = np.asarray(id_m.posterior["se"].values).reshape(-1)

    lpd_marg = predict_censored_normal_group_marginal_lpd(
        z_train_uncens=z_u,
        mu_train_uncens_draws=np.broadcast_to(mu_m[:, None], (len(mu_m), len(z_u))),
        g_train_uncens=g_u,
        c_train_cens=c_c,
        mu_train_cens_draws=np.broadcast_to(mu_m[:, None], (len(mu_m), len(c_c))),
        g_train_cens=g_c,
        y_test_log=y_te,
        is_cens_test=cens_te,
        mu_test_draws=np.broadcast_to(mu_m[:, None], (len(mu_m), len(y_te))),
        g_test=g_te,
        n_groups=n_groups,
        sigma_b_draws=sb_m,
        sigma_eps_draws=se_m,
        n_nodes=31,
        include_log_jacobian=True,
    )
    assert np.all(np.isfinite(lpd_marg))
    assert float(np.max(np.abs(lpd_marg - lpd_expl))) < 0.08
    assert abs(float(np.mean(lpd_marg)) - float(np.mean(lpd_expl))) < 0.03


def _import_stage4_runner():
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.v03 import run_stage4_retrospective_demos as s4

    return s4


def test_stage4_changed_input_rejected_before_parsing(tmp_path, monkeypatch) -> None:
    """Pinned SHA-256 verification must reject tampered raw inputs BEFORE pd.read_csv runs."""
    import hashlib

    s4 = _import_stage4_runner()

    f_ok = tmp_path / "sample.csv"
    f_ok.write_text("col1,col2\n1,2\n", encoding="utf-8")
    good_sha = hashlib.sha256(f_ok.read_bytes()).hexdigest()
    assert s4.verify_pinned_sha256(f_ok, good_sha, label="unit") == good_sha

    # Mutate 1 byte -> must raise ValueError
    f_ok.write_text("col1,col2\n1,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        s4.verify_pinned_sha256(f_ok, good_sha, label="unit")

    # End-to-end check: tampered Q8 CSV under RAW_ROOT fails BEFORE pd.read_csv is invoked
    q8_dir = tmp_path / "Q8_rain"
    q8_dir.mkdir(parents=True)
    (q8_dir / "weatherAUS.csv").write_text("Date,Location\n2020-01-01,Sydney\n", encoding="utf-8")
    monkeypatch.setattr(s4, "RAW_ROOT", tmp_path)

    read_csv_called = False

    def _forbid_read_csv(*args, **kwargs):
        nonlocal read_csv_called
        read_csv_called = True
        raise AssertionError("pd.read_csv must not be called on unverified input")

    monkeypatch.setattr(s4.pd, "read_csv", _forbid_read_csv)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        s4.run_demo_q8_rain()
    assert not read_csv_called


def test_stage4_forced_final_failure_excluded_from_headline_and_unseen_agency_prior(tmp_path, monkeypatch) -> None:
    """Failed final MCMC fits are excluded from headline scores/CIs; hybrid unseen agency matches explicit prior."""
    import hashlib

    az = pytest.importorskip("arviz")
    s4 = _import_stage4_runner()
    from midas_eval.models.residual_stacking import ResidualStackingFit
    from scripts.daira20.common import predict_agent_duration_draws

    # 1. Direct gate check
    status_fail, gated_score_fail = s4.gate_headline_score(False, -3.74421)
    assert status_fail == s4.HEADLINE_EXCLUDED_FAILED
    assert gated_score_fail is None

    callback_called = False

    def _should_not_run():
        nonlocal callback_called
        callback_called = True
        return {"point": 0.0}

    assert s4.gate_headline_comparison(False, True, _should_not_run) is None
    assert s4.gate_headline_comparison(True, False, _should_not_run) is None
    assert not callback_called

    status_ok, gated_score_ok = s4.gate_headline_score(True, -3.74415)
    assert status_ok == s4.HEADLINE_VALID
    assert gated_score_ok == pytest.approx(-3.74415)
    assert s4.gate_headline_comparison(True, True, lambda: {"point": 1.23}) == {"point": 1.23}

    # 2. End-to-end forced-final-failure check through run_demo_q8_rain() retry + reporting path
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2015-01-01", periods=100, freq="D")
    rows = []
    for d in dates:
        for loc in ("Sydney", "Perth"):
            rows.append(
                {
                    "Date": d.strftime("%Y-%m-%d"),
                    "Location": loc,
                    "MinTemp": float(rng.normal(15, 3)),
                    "MaxTemp": float(rng.normal(25, 3)),
                    "Rainfall": float(abs(rng.normal(1, 2))),
                    "WindGustSpeed": float(abs(rng.normal(35, 8))),
                    "WindSpeed9am": float(abs(rng.normal(15, 5))),
                    "WindSpeed3pm": float(abs(rng.normal(18, 5))),
                    "Humidity9am": float(np.clip(rng.normal(65, 15), 5, 100)),
                    "Humidity3pm": float(np.clip(rng.normal(55, 15), 5, 100)),
                    "Pressure9am": float(rng.normal(1015, 6)),
                    "Pressure3pm": float(rng.normal(1013, 6)),
                    "Sunshine": float(abs(rng.normal(7.5, 3.0))),
                    "Temp9am": float(rng.normal(19, 3)),
                    "Temp3pm": float(rng.normal(23, 3)),
                    "RainToday": "Yes" if rng.random() < 0.25 else "No",
                    "RainTomorrow": "Yes" if rng.random() < 0.25 else "No",
                }
            )
    q8_dir = tmp_path / "Q8_rain"
    q8_dir.mkdir(parents=True)
    csv_path = q8_dir / "weatherAUS.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    syn_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    monkeypatch.setattr(s4, "RAW_ROOT", tmp_path)
    monkeypatch.setitem(s4.PINNED_RAW_SHA256, "Q8", syn_sha)
    monkeypatch.setattr(
        s4,
        "HGBDT_GRID",
        ({"max_depth": 2, "learning_rate": 0.1, "max_iter": 10, "min_samples_leaf": 5, "l2_regularization": 1.0},),
    )

    attempt_calls = 0

    def _forced_failed_stacking(y_tr, g_tr, n_g, oof_off, g_te, te_off, **kwargs):
        nonlocal attempt_calls
        attempt_calls += 1
        return ResidualStackingFit(
            mu_res_mean=0.0,
            sigma_alpha_mean=0.5,
            sigma_alpha_sd=0.1,
            test_probs=np.full(len(g_te), 0.25, dtype=np.float64),
            compile_and_sample_sec=0.1,
            max_rhat=1.08,
            min_ess_bulk=85.0,
            min_ess_tail=90.0,
            divergences=3,
            validity_pass=False,
            marginalize_groups=False,
        )

    monkeypatch.setattr(s4, "fit_and_predict_residual_stacking", _forced_failed_stacking)
    res_q8 = s4.run_demo_q8_rain()
    assert attempt_calls == 2  # Must attempt retry before recording final failure
    st_block = res_q8["models"]["stacked_v03"]
    assert st_block["validity_pass"] is False
    assert st_block["divergences"] == 3
    assert st_block["headline_status"] == s4.HEADLINE_EXCLUDED_FAILED
    assert st_block["nll"] is None
    assert st_block["brier"] is None
    assert res_q8["paired_7day_block_ci_stacked_vs_gbdt_x"] is None
    assert res_q8["paired_7day_block_ci_stacked_vs_gbdt_x_station"] is None

    # 3. U6 hybrid fixed-mu unseen agency prior draw matches explicit predictor exactly (not zero!)
    tr_df = pd.DataFrame(
        {
            "trial_id": ["0", "1", "2", "3"],
            "model": ["MANHATTAN", "BROOKLYN", "MANHATTAN", "BROOKLYN"],
            "scaffold": ["NYPD", "DOT", "NYPD", "DOT"],
            "suite": ["nyc311"] * 4,
            "task_family": ["admin_closure"] * 4,
            "task_id": ["T0", "T1", "T0", "T1"],
            "human_minutes": [60.0] * 4,
            "compute_value": [10.0, 20.0, 15.0, 25.0],
            "compute_cap": [np.nan] * 4,
            "is_right_censored": [False] * 4,
            "error_type": ["none"] * 4,
        }
    )
    X_tr = np.array([[0.1, -0.2], [0.3, 0.4], [-0.1, 0.2], [0.0, -0.5]], dtype=np.float64)
    design_tr = build_agent_design(tr_df, X_dur_cov=X_tr, dur_cov_names=("x0", "x1"), require_accuracy=False)

    te_df = pd.DataFrame(
        {
            "trial_id": ["t0", "t1"],
            "model": ["MANHATTAN", "MANHATTAN"],
            "scaffold": ["NYPD", "BRAND_NEW_AGENCY"],  # Row 0 seen, Row 1 unseen agency!
            "suite": ["nyc311", "nyc311"],
            "task_family": ["admin_closure", "admin_closure"],
            "task_id": ["T0", "T0"],
            "human_minutes": [60.0, 60.0],
            "compute_value": [12.0, 18.0],
            "compute_cap": [np.nan, np.nan],
            "is_right_censored": [False, False],
            "error_type": ["none", "none"],
        }
    )
    X_te = np.array([[0.2, 0.1], [0.2, 0.1]], dtype=np.float64)

    n_draws = 300
    rng_u6 = np.random.default_rng(42)
    idata = az.from_dict(
        {
            "posterior": {
                "mu_tok": rng_u6.normal(2.0, 0.05, size=(1, n_draws)),
                "sigma_tok": np.full((1, n_draws), 0.5),
                "psi": rng_u6.normal(0.0, 0.1, size=(1, n_draws, len(design_tr.models))),
                "sigma_psi": np.full((1, n_draws), 0.4),
                "beta_tok_scaffold": np.zeros((1, n_draws, len(design_tr.scaffolds))),
                "beta_dur_cov": np.zeros((1, n_draws, 2)),
            }
        }
    )
    draw_idx = np.arange(n_draws)
    mu_hyb = s4.build_u6_hybrid_fixed_mu_draws(idata, design_tr, te_df, X_te, draw_idx, seed=20261207)
    mu_expl, _ = predict_agent_duration_draws(
        idata,
        design_tr,
        te_df,
        X_dur_cov_test=X_te,
        include_scaffold_effects=True,
        include_task_effects=False,
        seed=20261207,
    )
    np.testing.assert_allclose(mu_hyb, mu_expl, atol=0.0, rtol=0.0)
    # Unseen agency row must carry Normal(0, 1.0) prior variance, NOT zero!
    diff_unseen_minus_seen = mu_hyb[:, 1] - mu_hyb[:, 0]
    assert float(np.std(diff_unseen_minus_seen)) > 0.75


