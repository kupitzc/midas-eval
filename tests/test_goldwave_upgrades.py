"""Unit tests for Goldwave Upgrade Pins 1 & 2 (contiguous eta & marginalized unified manifold)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import special

from midas_eval.models.fast_marginal_op import (
    AdaptiveGHBinaryMarginalContiguousOp,
    GaussHermiteBinaryMarginalContiguousOp,
    GaussHermiteBinaryMarginalOp,
    ShermanMorrisonGaussianMarginalContiguousOp,
    ShermanMorrisonGaussianMarginalOp,
    _aghq_binary_marginal_grads_contiguous_numba,
    _aghq_binary_marginal_logp_contiguous_numba,
    _aghq_binary_marginal_value_and_grads_contiguous_numba,
    _gh_binary_marginal_grads_contiguous_numba,
    _gh_binary_marginal_grads_numba,
    _gh_binary_marginal_logp_contiguous_numba,
    _gh_binary_marginal_logp_numba,
    _gh_binary_marginal_value_and_grads_contiguous_numba,
    _sherman_morrison_grads_contiguous_numba,
    _sherman_morrison_grads_numba,
    _sherman_morrison_logp_contiguous_numba,
    _sherman_morrison_logp_numba,
    _sherman_morrison_value_and_grads_contiguous_numba,
    fast_gh_binary_marginal_logp,
    fast_sherman_morrison_logp,
    is_group_sorted,
    prepare_contiguous_group_ptr,
    prepare_group_slices,
)
from midas_eval.models.marginalization import (
    aghq_binary_intercept_marginal_logp_numpy,
    exact_1d_binary_marginal_logp_quad,
    gauss_hermite_standard_normal_rule,
    gaussian_intercept_marginal_logp_pytensor,
    gh_binary_intercept_marginal_logp_pytensor,
    sample_aghq_binary_group_intercepts_posterior,
)
from midas_eval.models.unified_manifold import (
    UnifiedManifoldData,
    build_unified_manifold_model,
    prepare_unified_manifold_data,
    summarize_unified_manifold,
)


def _make_synthetic_unified_data(
    *,
    n_models: int = 8,
    n_metr_tasks: int = 16,
    n_swe_issues: int = 24,
    seed: int = 20261216,
) -> UnifiedManifoldData:
    """Create a connected synthetic METR x SWE-bench dataset with known ground truth."""
    rng = np.random.default_rng(seed)
    models = [f"M{i:02d}" for i in range(n_models)]
    # 6 bridge models, 1 METR-only, 1 SWE-only
    metr_models = models[:-1]
    swe_models = models[1:]

    cov = np.array([[1.2, 0.9], [0.9, 1.3]])
    theta_true = rng.multivariate_normal([0.0, 0.0], cov, size=n_models)
    slope_true = np.exp(-0.15 + rng.normal(0.0, 0.25, size=n_models))

    # METR trials
    suites = ["S0", "S1"]
    families = ["F0", "F1", "F2", "F3"]
    task_fam = [families[t % len(families)] for t in range(n_metr_tasks)]
    task_suite = [suites[t % len(suites)] for t in range(n_metr_tasks)]
    task_min = np.exp2(rng.uniform(0.0, 6.0, size=n_metr_tasks))
    u_fam = rng.normal(0.0, 0.5, size=len(families))
    v_task = rng.normal(0.0, 1.1, size=n_metr_tasks)
    h_mean = float(np.log2(task_min).mean())

    metr_rows = []
    for m_idx, m_name in enumerate(models):
        if m_name not in metr_models:
            continue
        for t in range(n_metr_tasks):
            h = float(np.log2(task_min[t]) - h_mean)
            s_idx = t % len(suites)
            f_idx = t % len(families)
            eta = (
                0.4
                + theta_true[m_idx, 0]
                - slope_true[m_idx] * h
                + (0.25 if s_idx == 0 else -0.25)
                + u_fam[f_idx]
                + v_task[t]
            )
            for _ in range(3):
                metr_rows.append(
                    {
                        "model": m_name,
                        "suite": task_suite[t],
                        "task_family": task_fam[t],
                        "task_id": f"MT{t:03d}",
                        "human_minutes": float(task_min[t]),
                        "score_binarized": int(rng.binomial(1, special.expit(eta))),
                    }
                )

    # SWE-bench trials (connected 3-scaffold design)
    scaffolds = ["ScafA", "ScafB", "ScafC"]
    beta_scaf = np.array([0.4, -0.1, -0.3])
    repos = ["R0", "R1", "R2"]
    u_repo = rng.normal(0.0, 0.4, size=len(repos))
    v_issue = rng.normal(0.0, 1.6, size=n_swe_issues)

    swe_rows = []
    for m_idx, m_name in enumerate(models):
        if m_name not in swe_models:
            continue
        # Every SWE model runs on 2 scaffolds in a connected ring
        scaf_indices = [m_idx % 3, (m_idx + 1) % 3]
        for s_i in scaf_indices:
            for j in range(n_swe_issues):
                r_i = j % len(repos)
                eta = 0.3 + theta_true[m_idx, 1] + beta_scaf[s_i] + u_repo[r_i] + v_issue[j]
                swe_rows.append(
                    {
                        "model": m_name,
                        "scaffold": scaffolds[s_i],
                        "suite": "SWE-bench-Verified",
                        "task_family": repos[r_i],
                        "task_id": f"ISS{j:03d}",
                        "human_minutes": 60.0,
                        "score_binarized": int(rng.binomial(1, special.expit(eta))),
                    }
                )

    return prepare_unified_manifold_data(pd.DataFrame(metr_rows), pd.DataFrame(swe_rows))


def test_pin2_contiguous_gh_bitwise_kernel_and_pymc_parity() -> None:
    """Contiguous GH kernel matches legacy permuted path bitwise (0.0) and PyMC dlogp <= 1e-12."""
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt

    rng = np.random.default_rng(20261216)
    n_obs = 400
    n_groups = 55  # deliberately includes inactive/empty groups!
    active_pool = rng.choice(n_groups, size=42, replace=False)
    g_unsorted = rng.choice(active_pool, size=n_obs).astype(np.int64)
    assert not is_group_sorted(g_unsorted)

    n_trials = rng.integers(1, 6, size=n_obs).astype(np.float64)
    eta_orig = rng.normal(0.15, 0.9, size=n_obs)
    y_orig = rng.binomial(n_trials.astype(int), special.expit(eta_orig)).astype(np.float64)
    sigma_val = 1.15
    u_nodes, log_w = gauss_hermite_standard_normal_rule(31)
    const_sum = 12.345

    perm, group_ptr = prepare_group_slices(g_unsorted, n_groups)
    g_sorted = g_unsorted[perm]
    y_sorted = np.ascontiguousarray(y_orig[perm])
    n_sorted = np.ascontiguousarray(n_trials[perm])
    eta_sorted = np.ascontiguousarray(eta_orig[perm])
    group_ptr_c = prepare_contiguous_group_ptr(g_sorted, n_groups)
    np.testing.assert_array_equal(group_ptr, group_ptr_c)

    # 1. Direct Numba kernel bitwise parity (0.0 diff in logp, g_eta[perm], g_sigma)
    lp_perm = _gh_binary_marginal_logp_numba(
        eta_orig, sigma_val, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, const_sum
    )
    lp_contig = _gh_binary_marginal_logp_contiguous_numba(
        eta_sorted, sigma_val, y_sorted, n_sorted, group_ptr_c, u_nodes, log_w, const_sum
    )
    assert lp_contig == lp_perm

    g_eta_perm, g_sig_perm = _gh_binary_marginal_grads_numba(
        eta_orig, sigma_val, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 1.7
    )
    g_eta_contig, g_sig_contig = _gh_binary_marginal_grads_contiguous_numba(
        eta_sorted, sigma_val, y_sorted, n_sorted, group_ptr_c, u_nodes, log_w, 1.7
    )
    assert g_sig_contig == g_sig_perm
    np.testing.assert_array_equal(g_eta_contig, g_eta_perm[perm])

    # Single-pass fused Value+Grad kernel is also bitwise identical to legacy permuted!
    lp_f, ge_f, gs_f = _gh_binary_marginal_value_and_grads_contiguous_numba(
        eta_sorted, sigma_val, y_sorted, n_sorted, group_ptr_c, u_nodes, log_w, const_sum
    )
    ge_p1, gs_p1 = _gh_binary_marginal_grads_numba(
        eta_orig, sigma_val, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 1.0
    )
    assert lp_f == lp_perm
    assert gs_f == gs_p1
    np.testing.assert_array_equal(ge_f, ge_p1[perm])

    # 2. Full PyMC graph parity (value AND gradient <= 1e-12) with design covariates
    X = rng.normal(0.0, 1.0, size=(n_obs, 3))
    X_sorted = np.ascontiguousarray(X[perm])

    with pm.Model() as m_perm:
        sig = pm.HalfNormal("sig", sigma=1.5)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=3)
        eta_p = pt.dot(X, beta)
        node_p = gh_binary_intercept_marginal_logp_pytensor(
            y_orig,
            eta_p,
            g_unsorted,
            n_groups,
            sig,
            n_nodes=31,
            n_trials=n_trials,
            use_fast_numba=True,
            force_permuted=True,
        )
        assert isinstance(node_p.owner.op, GaussHermiteBinaryMarginalOp)
        pm.Potential("ll", node_p)

    with pm.Model() as m_contig:
        sig = pm.HalfNormal("sig", sigma=1.5)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=3)
        eta_c = pt.dot(X_sorted, beta)
        node_c = gh_binary_intercept_marginal_logp_pytensor(
            y_sorted,
            eta_c,
            g_sorted,
            n_groups,
            sig,
            n_nodes=31,
            n_trials=n_sorted,
            use_fast_numba=True,
            already_sorted=True,
        )
        assert isinstance(node_c.owner.op, GaussHermiteBinaryMarginalContiguousOp)
        pm.Potential("ll", node_c)

    pt_eval = {"sig_log__": np.log(sigma_val), "beta": np.array([0.4, -0.3, 0.25])}
    lp_m_perm = float(m_perm.compile_logp()(pt_eval))
    lp_m_contig = float(m_contig.compile_logp()(pt_eval))
    g_m_perm = m_perm.compile_dlogp()(pt_eval)
    g_m_contig = m_contig.compile_dlogp()(pt_eval)

    assert abs(lp_m_contig - lp_m_perm) <= 1e-12
    assert float(np.max(np.abs(g_m_contig - g_m_perm))) <= 1e-12


def test_pin2_contiguous_sherman_morrison_bitwise_kernel_and_pymc_parity() -> None:
    """Contiguous Sherman-Morrison kernel matches legacy permuted path bitwise and PyMC dlogp <= 1e-12."""
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt

    rng = np.random.default_rng(20261217)
    n_obs = 320
    n_groups = 48
    g_unsorted = rng.integers(0, n_groups, size=n_obs, dtype=np.int64)
    mu_orig = rng.normal(1.2, 0.7, size=n_obs)
    z_orig = rng.normal(mu_orig, 0.6)
    w_orig = rng.integers(1, 5, size=n_obs).astype(np.float64)
    sse_orig = rng.uniform(0.0, 1.5, size=n_obs)
    sb_val, se_val = 0.85, 0.55

    perm, group_ptr = prepare_group_slices(g_unsorted, n_groups)
    g_sorted = g_unsorted[perm]
    z_sorted = np.ascontiguousarray(z_orig[perm])
    w_sorted = np.ascontiguousarray(w_orig[perm])
    sse_sorted = np.ascontiguousarray(sse_orig[perm])
    mu_sorted = np.ascontiguousarray(mu_orig[perm])
    group_ptr_c = prepare_contiguous_group_ptr(g_sorted, n_groups)

    lp_perm = _sherman_morrison_logp_numba(
        mu_orig, sb_val, se_val, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 3.21
    )
    lp_contig = _sherman_morrison_logp_contiguous_numba(
        mu_sorted, sb_val, se_val, z_sorted, w_sorted, sse_sorted, group_ptr_c, 3.21
    )
    assert lp_contig == lp_perm

    g_mu_p, g_sb_p, g_se_p = _sherman_morrison_grads_numba(
        mu_orig, sb_val, se_val, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 1.3
    )
    g_mu_c, g_sb_c, g_se_c = _sherman_morrison_grads_contiguous_numba(
        mu_sorted, sb_val, se_val, z_sorted, w_sorted, sse_sorted, group_ptr_c, 1.3
    )
    assert g_sb_c == g_sb_p
    assert g_se_c == g_se_p
    np.testing.assert_array_equal(g_mu_c, g_mu_p[perm])

    lp_sf, gm_sf, gsb_sf, gse_sf = _sherman_morrison_value_and_grads_contiguous_numba(
        mu_sorted, sb_val, se_val, z_sorted, w_sorted, sse_sorted, group_ptr_c, 3.21
    )
    gm_p1, gsb_p1, gse_p1 = _sherman_morrison_grads_numba(
        mu_orig, sb_val, se_val, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 1.0
    )
    assert lp_sf == lp_perm
    assert gsb_sf == gsb_p1
    assert gse_sf == gse_p1
    np.testing.assert_array_equal(gm_sf, gm_p1[perm])

    X = rng.normal(0.0, 1.0, size=(n_obs, 2))
    X_sorted = np.ascontiguousarray(X[perm])

    with pm.Model() as m_perm:
        sb = pm.HalfNormal("sb", sigma=1.0)
        se = pm.HalfNormal("se", sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=2)
        node_p = gaussian_intercept_marginal_logp_pytensor(
            z_orig,
            pt.dot(X, beta),
            g_unsorted,
            n_groups,
            sb,
            se,
            cell_n=w_orig,
            cell_sse=sse_orig,
            use_fast_numba=True,
            force_permuted=True,
        )
        assert isinstance(node_p.owner.op, ShermanMorrisonGaussianMarginalOp)
        pm.Potential("ll", node_p)

    with pm.Model() as m_contig:
        sb = pm.HalfNormal("sb", sigma=1.0)
        se = pm.HalfNormal("se", sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=2)
        node_c = gaussian_intercept_marginal_logp_pytensor(
            z_sorted,
            pt.dot(X_sorted, beta),
            g_sorted,
            n_groups,
            sb,
            se,
            cell_n=w_sorted,
            cell_sse=sse_sorted,
            use_fast_numba=True,
            already_sorted=True,
        )
        assert isinstance(node_c.owner.op, ShermanMorrisonGaussianMarginalContiguousOp)
        pm.Potential("ll", node_c)

    pt_eval = {"sb_log__": np.log(sb_val), "se_log__": np.log(se_val), "beta": np.array([0.5, -0.4])}
    assert abs(float(m_contig.compile_logp()(pt_eval)) - float(m_perm.compile_logp()(pt_eval))) <= 1e-12
    assert float(np.max(np.abs(m_contig.compile_dlogp()(pt_eval) - m_perm.compile_dlogp()(pt_eval)))) <= 1e-12


def test_pin2_api_guards_auto_dispatch_and_backward_compat() -> None:
    """Verify fail-closed sorting check, auto-dispatch on sorted inputs, and legacy compatibility."""
    pytest.importorskip("pymc")
    import pytensor.tensor as pt

    u_nodes, log_w = gauss_hermite_standard_normal_rule(15)
    y = np.array([1.0, 0.0, 1.0, 0.0])
    eta = pt.as_tensor_variable(np.array([0.1, -0.2, 0.3, -0.1]))
    sig = pt.as_tensor_variable(0.8)
    g_unsorted = np.array([1, 0, 1, 0], dtype=np.int64)
    g_sorted = np.array([0, 0, 1, 1], dtype=np.int64)

    with pytest.raises(ValueError, match="non-decreasing"):
        fast_gh_binary_marginal_logp(y, eta, g_unsorted, 2, sig, u_nodes, log_w, already_sorted=True)

    with pytest.raises(ValueError, match="mutually exclusive"):
        fast_gh_binary_marginal_logp(
            y, eta, g_sorted, 2, sig, u_nodes, log_w, already_sorted=True, force_permuted=True
        )

    # Auto-dispatch uses Contiguous Op when group_idx is already sorted
    node_auto = fast_gh_binary_marginal_logp(y, eta, g_sorted, 2, sig, u_nodes, log_w)
    assert isinstance(node_auto.owner.op, GaussHermiteBinaryMarginalContiguousOp)

    # Legacy unsorted callers remain 100% backward compatible
    node_legacy = fast_gh_binary_marginal_logp(y, eta, g_unsorted, 2, sig, u_nodes, log_w)
    assert isinstance(node_legacy.owner.op, GaussHermiteBinaryMarginalOp)

    # Same for Sherman-Morrison
    se = pt.as_tensor_variable(0.5)
    with pytest.raises(ValueError, match="non-decreasing"):
        fast_sherman_morrison_logp(y, eta, g_unsorted, 2, sig, se, already_sorted=True)
    node_sm_auto = fast_sherman_morrison_logp(y, eta, g_sorted, 2, sig, se)
    assert isinstance(node_sm_auto.owner.op, ShermanMorrisonGaussianMarginalContiguousOp)
    node_sm_legacy = fast_sherman_morrison_logp(y, eta, g_unsorted, 2, sig, se)
    assert isinstance(node_sm_legacy.owner.op, ShermanMorrisonGaussianMarginalOp)


def test_aghq_exact_ift_gradients_and_extreme_sigma_stability() -> None:
    """AGHQ analytical IFT gradients match central FD to <= 1e-8 and stay exact on dense/extreme sigma."""
    rng = np.random.default_rng(20261218)
    g_sorted = np.repeat(np.arange(6, dtype=np.int64), 12)
    n_obs = len(g_sorted)
    n_sorted = rng.integers(1, 5, size=n_obs).astype(np.float64)
    eta_sorted = rng.normal(0.1, 0.9, size=n_obs)
    y_sorted = rng.binomial(n_sorted.astype(int), special.expit(eta_sorted)).astype(np.float64)
    # Force group 0 to 0/N (completely separated) and group 1 to N/N
    y_sorted[:12] = 0.0
    y_sorted[12:24] = n_sorted[12:24]
    group_ptr = prepare_contiguous_group_ptr(g_sorted, 6)

    # Test K=7 (large IFT implicit terms!) and K=31 across moderate and high sigma
    for k_nodes in (7, 31):
        v_nodes, log_w = gauss_hermite_standard_normal_rule(k_nodes)
        c_tilde = np.ascontiguousarray(log_w + 0.5 * v_nodes * v_nodes, dtype=np.float64)
        for sig_val in (0.75, 2.5, 5.0):
            lp = _aghq_binary_marginal_logp_contiguous_numba(
                eta_sorted, sig_val, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
            )
            g_eta, g_sig = _aghq_binary_marginal_grads_contiguous_numba(
                eta_sorted, sig_val, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 1.0
            )
            assert np.isfinite(lp) and np.isfinite(g_sig) and np.all(np.isfinite(g_eta))

            lp_f, ge_f, gs_f = _aghq_binary_marginal_value_and_grads_contiguous_numba(
                eta_sorted, sig_val, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
            )
            assert abs(lp_f - lp) <= 1e-13
            assert abs(gs_f - g_sig) <= 1e-13
            np.testing.assert_allclose(ge_f, g_eta, atol=1e-13)

            eps = 1e-5
            fd_sig = (
                _aghq_binary_marginal_logp_contiguous_numba(
                    eta_sorted, sig_val + eps, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
                )
                - _aghq_binary_marginal_logp_contiguous_numba(
                    eta_sorted, sig_val - eps, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
                )
            ) / (2.0 * eps)
            assert abs(g_sig - fd_sig) <= 1e-8, f"K={k_nodes} sig={sig_val}: |g_sig-fd|={abs(g_sig - fd_sig)}"

            # Check several eta coordinates including separated groups 0 and 1
            for idx in (0, 5, 13, 25, 48, 71):
                ep = eta_sorted.copy()
                em = eta_sorted.copy()
                ep[idx] += eps
                em[idx] -= eps
                fd_e = (
                    _aghq_binary_marginal_logp_contiguous_numba(
                        ep, sig_val, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
                    )
                    - _aghq_binary_marginal_logp_contiguous_numba(
                        em, sig_val, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, 0.0
                    )
                ) / (2.0 * eps)
                assert abs(g_eta[idx] - fd_e) <= 1e-8

    # Smooth boundary sigma=0 and extreme warmup sigma=50.0 remain finite without NaNs
    v31, lw31 = gauss_hermite_standard_normal_rule(31)
    ct31 = np.ascontiguousarray(lw31 + 0.5 * v31 * v31, dtype=np.float64)
    lp_zero = _aghq_binary_marginal_logp_contiguous_numba(
        eta_sorted, 0.0, y_sorted, n_sorted, group_ptr, v31, ct31, 0.0
    )
    ref_zero = float(np.sum(y_sorted * eta_sorted - n_sorted * np.logaddexp(0.0, eta_sorted)))
    assert abs(lp_zero - ref_zero) <= 1e-12
    g_eta_0, g_sig_0 = _aghq_binary_marginal_grads_contiguous_numba(
        eta_sorted, 0.0, y_sorted, n_sorted, group_ptr, v31, ct31, 1.0
    )
    assert abs(g_sig_0) <= 1e-13
    np.testing.assert_allclose(g_eta_0, y_sorted - n_sorted * special.expit(eta_sorted), atol=1e-12)

    lp_50 = _aghq_binary_marginal_logp_contiguous_numba(
        eta_sorted, 50.0, y_sorted, n_sorted, group_ptr, v31, ct31, 0.0
    )
    g_eta_50, g_sig_50 = _aghq_binary_marginal_grads_contiguous_numba(
        eta_sorted, 50.0, y_sorted, n_sorted, group_ptr, v31, ct31, 1.0
    )
    assert np.isfinite(lp_50) and np.isfinite(g_sig_50) and np.all(np.isfinite(g_eta_50))

    # Dense high-dispersion accuracy vs scipy.integrate.quad (where prior-centered GH missed by > 50 nats!)
    y_dense = np.r_[np.ones(500), np.zeros(500)]
    eta_dense = np.zeros(1000)
    g_dense = np.zeros(1000, dtype=np.int64)
    ref_dense = exact_1d_binary_marginal_logp_quad(y_dense, eta_dense, 5.0)
    lp_aghq_dense, ess_dense = aghq_binary_intercept_marginal_logp_numpy(
        y_dense, eta_dense, g_dense, 1, 5.0, n_nodes=31
    )
    assert abs(lp_aghq_dense - ref_dense) < 1e-10
    # Theoretical Gaussian-limit ESS of 31-node standard-normal GH weights is 6.323
    assert float(ess_dense[0]) > 6.0


def test_pin1_unified_manifold_marginalized_exact_logp_and_grad_parity() -> None:
    """Marginalized unified_manifold matches exact quad integration of unmarginalized model <= 1e-6."""
    pytest.importorskip("pymc")
    uni = _make_synthetic_unified_data(n_models=6, n_metr_tasks=10, n_swe_issues=14, seed=42)

    m_default = build_unified_manifold_model(uni)
    m_expl = build_unified_manifold_model(uni, marginalize_task_issue_intercepts=False)
    m_marg = build_unified_manifold_model(uni, marginalize_task_issue_intercepts=True)

    # 1. Verify default stays explicit (fast wall-clock) while opt-in True removes z_metr_task & z_swe_issue
    default_rvs = {rv.name for rv in m_default.free_RVs}
    expl_rvs = {rv.name for rv in m_expl.free_RVs}
    marg_rvs = {rv.name for rv in m_marg.free_RVs}
    assert default_rvs == expl_rvs
    assert {"z_metr_task", "z_swe_issue"}.issubset(expl_rvs)
    assert "z_metr_task" not in marg_rvs
    assert "z_swe_issue" not in marg_rvs
    assert expl_rvs - {"z_metr_task", "z_swe_issue"} == marg_rvs
    assert any(
        isinstance(pot.owner.op, AdaptiveGHBinaryMarginalContiguousOp) for pot in m_marg.potentials
    )

    # 2. Exact log-posterior parity <= 1e-6 against quad-integrated unmarginalized joint logp
    #    at multiple perturbed non-zero parameter points!
    rng = np.random.default_rng(77)
    pt0 = m_marg.initial_point()

    # Precompute index maps to reconstruct exact fixed predictors for reference quad check
    m_map = {k: i for i, k in enumerate(uni.models)}
    ms_map = {k: i for i, k in enumerate(uni.metr_suites)}
    mf_map = {k: i for i, k in enumerate(uni.metr_families)}
    mt_map = {k: i for i, k in enumerate(uni.metr_tasks)}
    sc_map = {k: i for i, k in enumerate(uni.swe_scaffolds)}
    sr_map = {k: i for i, k in enumerate(uni.swe_repos)}
    sj_map = {k: i for i, k in enumerate(uni.swe_issues)}

    metr_cells = (
        pd.DataFrame(
            {
                "m": uni.metr_df["model"].map(m_map).to_numpy(dtype=int),
                "e": uni.metr_df["suite"].map(ms_map).to_numpy(dtype=int),
                "f": uni.metr_df["task_family"].map(mf_map).to_numpy(dtype=int),
                "t": uni.metr_df["task_id"].map(mt_map).to_numpy(dtype=int),
                "h": np.log2(uni.metr_df["human_minutes"].to_numpy(dtype=float)) - uni.metr_log2_mean,
                "y": uni.metr_df["score_binarized"].to_numpy(dtype=int),
            }
        )
        .groupby(["m", "e", "f", "t"], sort=False, as_index=False)
        .agg(h=("h", "first"), n=("y", "size"), k=("y", "sum"))
    )
    swe_m = uni.swe_df["model"].map(m_map).to_numpy(dtype=int)
    swe_s = uni.swe_df["scaffold"].map(sc_map).to_numpy(dtype=int)
    swe_r = uni.swe_df["task_family"].map(sr_map).to_numpy(dtype=int)
    swe_j = uni.swe_df["task_id"].map(sj_map).to_numpy(dtype=int)
    swe_y = uni.swe_df["score_binarized"].to_numpy(dtype=float)

    # Compile prior-only logp of marginalized model (exact same shared priors as explicit model)
    fn_prior = m_marg.compile_logp(vars=m_marg.free_RVs)
    fn_marg_logp = m_marg.compile_logp()
    fn_marg_dlogp = m_marg.compile_dlogp()

    # Also compile explicit model's observed logp with zero random intercepts to verify identical fixed eta
    fn_expl_prior = m_expl.compile_logp(vars=[rv for rv in m_expl.free_RVs if rv.name not in {"z_metr_task", "z_swe_issue"}])

    # Extract deterministic fixed linear predictors via PyMC value-var substitution
    det_outs = m_marg.replace_rvs_by_values(
        [
            m_marg["manifold_chol"],
            m_marg["z_manifold"],
            m_marg["mu_metr"],
            m_marg["slope_metr"],
            m_marg["alpha_metr_suite"],
            m_marg["sigma_metr_fam"],
            m_marg["z_metr_fam"],
            m_marg["sigma_metr_task"],
            m_marg["mu_swe"],
            m_marg["beta_swe_scaffold"],
            m_marg["u_swe_repo"],
            m_marg["sigma_swe_issue"],
        ]
    )
    f_det = m_marg.compile_fn(det_outs, inputs=m_marg.value_vars, on_unused_input="ignore")

    from scipy.special import gammaln

    metr_binom_const = float(
        np.sum(
            gammaln(metr_cells["n"].to_numpy(dtype=float) + 1.0)
            - gammaln(metr_cells["k"].to_numpy(dtype=float) + 1.0)
            - gammaln(metr_cells["n"].to_numpy(dtype=float) - metr_cells["k"].to_numpy(dtype=float) + 1.0)
        )
    )
    metr_m = metr_cells["m"].to_numpy(dtype=int)
    metr_e = metr_cells["e"].to_numpy(dtype=int)
    metr_f = metr_cells["f"].to_numpy(dtype=int)
    metr_t = metr_cells["t"].to_numpy(dtype=int)
    metr_h = metr_cells["h"].to_numpy(dtype=float)
    metr_n = metr_cells["n"].to_numpy(dtype=int)
    metr_k = metr_cells["k"].to_numpy(dtype=int)

    for trial_idx in range(3):
        pt_test = {k: v + rng.normal(0.0, 0.35, size=np.shape(v)) for k, v in pt0.items()}
        lp_prior_m = float(fn_prior(pt_test))
        lp_prior_e = float(fn_expl_prior({**pt_test, "z_metr_task": np.zeros(len(uni.metr_tasks)), "z_swe_issue": np.zeros(len(uni.swe_issues))}))
        assert abs(lp_prior_m - lp_prior_e) <= 1e-12

        vals = f_det(pt_test)
        chol_p, z_man, mu_m, sl_m, a_s, sig_mf, z_mf, sig_mt, mu_s, b_s, u_sr, sig_sj = vals
        l00, l10, l11 = float(chol_p[0]), float(chol_p[1]), float(chol_p[2])
        theta_m_raw = l00 * z_man[:, 0]
        theta_s_raw = l10 * z_man[:, 0] + l11 * z_man[:, 1]
        u_mf = z_mf * float(sig_mf)

        eta_m = float(mu_m) + theta_m_raw[metr_m] - sl_m[metr_m] * metr_h + a_s[metr_e] + u_mf[metr_f]
        eta_s = float(mu_s) + theta_s_raw[swe_m] + b_s[swe_s] + u_sr[swe_r]

        # Expand Binomial cells to equivalent Bernoulli trials for exact 1D quad integration
        ll_metr_ref = metr_binom_const
        for t in range(len(uni.metr_tasks)):
            mask = metr_t == t
            y_exp = np.concatenate(
                [np.r_[np.ones(int(k)), np.zeros(int(n - k))] for n, k in zip(metr_n[mask], metr_k[mask], strict=True)]
            )
            e_exp = np.repeat(eta_m[mask], metr_n[mask])
            ll_metr_ref += exact_1d_binary_marginal_logp_quad(y_exp, e_exp, float(sig_mt))

        ll_swe_ref = 0.0
        for j in range(len(uni.swe_issues)):
            mask = swe_j == j
            ll_swe_ref += exact_1d_binary_marginal_logp_quad(swe_y[mask], eta_s[mask], float(sig_sj))

        lp_ref = lp_prior_m + ll_metr_ref + ll_swe_ref
        lp_marg = float(fn_marg_logp(pt_test))
        assert abs(lp_marg - lp_ref) <= 1e-6, f"trial={trial_idx}: |lp_marg - lp_ref|={abs(lp_marg - lp_ref)}"

    # 3. Verify compiled dlogp matches central finite differences across free parameters
    pt_fd = {k: v + rng.normal(0.0, 0.25, size=np.shape(v)) for k, v in pt0.items()}
    g_vec = fn_marg_dlogp(pt_fd)
    assert np.all(np.isfinite(g_vec))
    eps = 1e-5
    offset = 0
    for v in m_marg.value_vars:
        arr = np.asarray(pt_fd[v.name], dtype=np.float64)
        size = arr.size
        # Check first element of every parameter block
        p_plus = {k: np.array(val, copy=True) for k, val in pt_fd.items()}
        p_minus = {k: np.array(val, copy=True) for k, val in pt_fd.items()}
        p_plus[v.name].ravel()[0] += eps
        p_minus[v.name].ravel()[0] -= eps
        fd_val = (float(fn_marg_logp(p_plus)) - float(fn_marg_logp(p_minus))) / (2.0 * eps)
        assert abs(float(g_vec[offset]) - fd_val) <= 1e-6, f"grad mismatch on {v.name}"
        offset += size


def test_pin1_unified_manifold_nutpie_recovery_and_summary_parity() -> None:
    """Marginalized unified_manifold samples cleanly via nutpie and matches explicit posteriors."""
    pm = pytest.importorskip("pymc")
    pytest.importorskip("nutpie")

    uni = _make_synthetic_unified_data(n_models=6, n_metr_tasks=10, n_swe_issues=14, seed=20261216)

    m_expl = build_unified_manifold_model(uni, marginalize_task_issue_intercepts=False)
    m_marg = build_unified_manifold_model(uni, marginalize_task_issue_intercepts=True)

    with m_expl:
        id_expl = pm.sample(
            draws=300,
            tune=300,
            chains=2,
            random_seed=101,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )
    with m_marg:
        id_marg = pm.sample(
            draws=300,
            tune=300,
            chains=2,
            random_seed=101,
            nuts_sampler="nutpie",
            target_accept=0.90,
            progressbar=False,
        )

    assert "v_swe_issue" not in id_marg.posterior
    mod_e, scaf_e, diag_e = summarize_unified_manifold(id_expl, uni)
    mod_m, scaf_m, diag_m = summarize_unified_manifold(id_marg, uni)

    assert diag_m["max_rhat"] < 1.04
    assert diag_m["n_divergences"] == 0.0
    assert abs(diag_m["rho_metr_swe_mean"] - diag_e["rho_metr_swe_mean"]) < 0.12

    merged_m = mod_e.merge(mod_m, on="model", suffixes=("_e", "_m"))
    assert float(np.corrcoef(merged_m["theta_metr_mean_e"], merged_m["theta_metr_mean_m"])[0, 1]) > 0.99
    assert float(np.corrcoef(merged_m["theta_swe_mean_e"], merged_m["theta_swe_mean_m"])[0, 1]) > 0.99
    assert float(np.max(np.abs(merged_m["swe_std_pct_e"] - merged_m["swe_std_pct_m"]))) < 3.5

    merged_s = scaf_e.merge(scaf_m, on="scaffold", suffixes=("_e", "_m"))
    assert float(np.max(np.abs(merged_s["beta_logit_mean_e"] - merged_s["beta_logit_mean_m"]))) < 0.12


def test_sample_aghq_binary_group_intercepts_unseen_group_recovers_prior() -> None:
    """Unseen groups in AGHQ conditional posterior recovery match exact N(0, sigma_b^2) prior."""
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    g = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)  # group 2 is unseen!
    n_draws = 500
    eta_d = np.zeros((n_draws, len(y)), dtype=np.float64)
    sb_d = np.full(n_draws, 1.5, dtype=np.float64)

    rec = sample_aghq_binary_group_intercepts_posterior(
        y_obs=y, eta_draws=eta_d, group_idx=g, n_groups=3, sigma_b_draws=sb_d, n_nodes=31, seed=42
    )
    assert np.all(rec["post_mean"][:, 0] > 0.5)
    assert np.all(rec["post_mean"][:, 1] < -0.5)
    np.testing.assert_allclose(rec["post_mean"][:, 2], 0.0, atol=1e-14)
    np.testing.assert_allclose(rec["post_var"][:, 2], 1.5**2, atol=1e-14)
    assert abs(float(np.std(rec["b_draws"][:, 2])) - 1.5) < 0.15
