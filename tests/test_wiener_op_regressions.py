"""Regression tests for `fast_wiener_op` PyTensor identity, support, tails, and nutpie lowering."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytensor = pytest.importorskip("pytensor")
pt = pytest.importorskip("pytensor.tensor")
pytest.importorskip("numba")

from pytensor.compile.mode import Mode

from midas_eval.models.fast_wiener_op import (
    WienerUQLapseCensoredLogpOp,
    WienerUQLapseLogpOp,
    WienerUQLogpOp,
    _wiener_log_sf_and_grads_scalar,
    _wiener_uq_lapse_censored_logp_and_grads_numba,
    _wiener_uq_lapse_logp_and_grads_numba,
    _wiener_uq_logp_and_grads_numba,
)
from midas_eval.models.human_ai_wdm import wiener_fpt_logpdf


def test_two_datasets_sharing_parameters_are_not_merged_by_cse_bound_and_stateless() -> None:
    """Issue A regression: distinct datasets sharing symbolic params keep distinct logp & grads."""
    params = [
        np.array([1.2], dtype=np.float64),
        np.array([0.55], dtype=np.float64),
        np.array([0.2], dtype=np.float64),
        np.array([0.3], dtype=np.float64),
    ]
    rt_a = np.array([0.5], dtype=np.float64)
    rt_b = np.array([0.8], dtype=np.float64)
    resp = np.array([True], dtype=np.bool_)
    idx = np.array([0], dtype=np.int64)

    # 1. Backwards-compatible bound-data constructor mode
    op_a = WienerUQLogpOp(rt_a, resp, idx)
    op_b = WienerUQLogpOp(rt_b, resp, idx)
    assert op_a != op_b

    symbols = [pt.dvector(name) for name in ("a", "b", "tau", "delta")]
    out_a = op_a(*symbols)
    out_b = op_b(*symbols)

    grads_a = pt.grad(out_a, symbols)
    grads_b = pt.grad(out_b, symbols)

    fn_unopt = pytensor.function(
        symbols,
        [out_a, out_b, *grads_a, *grads_b],
        mode=Mode(linker="py", optimizer=None),
    )
    fn_opt = pytensor.function(
        symbols,
        [out_a, out_b, *grads_a, *grads_b],
        mode=Mode(linker="py", optimizer="fast_run"),
    )

    # Optimized graph must keep both WienerUQLogpOp nodes distinct
    opt_wiener_nodes = [
        n for n in fn_opt.maker.fgraph.toposort() if isinstance(n.op, WienerUQLogpOp)
    ]
    assert len(opt_wiener_nodes) == 2

    res_unopt = fn_unopt(*params)
    res_opt = fn_opt(*params)
    direct_a = _wiener_uq_logp_and_grads_numba(*params, rt_a, resp, idx)
    direct_b = _wiener_uq_logp_and_grads_numba(*params, rt_b, resp, idx)

    assert np.isclose(res_opt[0], direct_a[0], atol=1e-12)
    assert np.isclose(res_opt[1], direct_b[0], atol=1e-12)
    assert not np.isclose(res_opt[0], res_opt[1])
    for u, o in zip(res_unopt, res_opt, strict=True):
        assert np.allclose(u, o, atol=1e-12)
    for g_opt, g_ref in zip(res_opt[2:6], direct_a[1:], strict=True):
        assert np.allclose(g_opt, g_ref, atol=1e-12)
    for g_opt, g_ref in zip(res_opt[6:10], direct_b[1:], strict=True):
        assert np.allclose(g_opt, g_ref, atol=1e-12)

    # 2. Stateless explicit-input Op mode (single Op instance reused across two datasets)
    stateless_op = WienerUQLogpOp()
    s_out_a = stateless_op(*symbols, rt_a, resp, idx)
    s_out_b = stateless_op(*symbols, rt_b, resp, idx)
    fn_stateless = pytensor.function(
        symbols,
        [s_out_a, s_out_b, *pt.grad(s_out_a, symbols), *pt.grad(s_out_b, symbols)],
        mode=Mode(linker="py", optimizer="fast_run"),
    )
    res_s = fn_stateless(*params)
    assert np.isclose(res_s[0], direct_a[0], atol=1e-12)
    assert np.isclose(res_s[1], direct_b[0], atol=1e-12)
    for g_opt, g_ref in zip(res_s[2:6], direct_a[1:], strict=True):
        assert np.allclose(g_opt, g_ref, atol=1e-12)
    for g_opt, g_ref in zip(res_s[6:10], direct_b[1:], strict=True):
        assert np.allclose(g_opt, g_ref, atol=1e-12)


def test_invalid_support_and_valid_inputs_are_permutation_invariant() -> None:
    """Issue B regression: rejected inputs return (-inf, zeros) independent of trial order."""
    params = [
        np.array([1.2], dtype=np.float64),
        np.array([0.55], dtype=np.float64),
        np.array([0.2], dtype=np.float64),
        np.array([0.3], dtype=np.float64),
    ]
    resp = np.array([True, True], dtype=np.bool_)
    idx = np.array([0, 0], dtype=np.int64)

    lp1, *g1 = _wiener_uq_logp_and_grads_numba(*params, np.array([0.5, 0.1]), resp, idx)
    lp2, *g2 = _wiener_uq_logp_and_grads_numba(*params, np.array([0.1, 0.5]), resp, idx)
    assert lp1 == -math.inf and lp2 == -math.inf
    for arr1, arr2 in zip(g1, g2, strict=True):
        assert np.array_equal(arr1, np.zeros(1))
        assert np.array_equal(arr2, np.zeros(1))

    # Also verify non-finite and boundary-violating parameter inputs
    for bad_params in [
        [np.array([0.0]), np.array([0.5]), np.array([0.2]), np.array([0.0])],
        [np.array([1.0]), np.array([1.0]), np.array([0.2]), np.array([0.0])],
        [np.array([1.0]), np.array([0.5]), np.array([np.nan]), np.array([0.0])],
    ]:
        lp_bad, *g_bad = _wiener_uq_logp_and_grads_numba(
            *bad_params, np.array([0.5, 0.8]), resp, idx
        )
        assert lp_bad == -math.inf
        assert all(np.array_equal(g, np.zeros(1)) for g in g_bad)

    # Valid multi-trial permutation invariance (logp and all 4 gradients)
    rts_fwd = np.array([0.31, 0.48, 0.85, 1.45, 0.29, 0.72])
    resp_fwd = np.array([True, False, True, False, False, True])
    idx_fwd = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    p2 = [np.array([1.25, 1.55]), np.array([0.58, 0.42]), np.array([0.22, 0.19]), np.array([0.95, -0.65])]
    lp_f, *gf = _wiener_uq_logp_and_grads_numba(*p2, rts_fwd, resp_fwd, idx_fwd)
    lp_r, *gr = _wiener_uq_logp_and_grads_numba(*p2, rts_fwd[::-1], resp_fwd[::-1], idx_fwd[::-1])
    assert np.isclose(lp_f, lp_r, atol=1e-13)
    for a1, a2 in zip(gf, gr, strict=True):
        assert np.allclose(a1, a2, atol=1e-13)


def test_supported_small_and_large_time_tails_are_finite_and_accurate() -> None:
    """Issue C regression: extreme valid small-time and large-time tails do not underflow."""
    # Exact Mira probe case: alpha=1, beta=0.5, tau=0.2, delta=0, RT=0.20001
    a = np.array([1.0])
    b = np.array([0.5])
    tau = np.array([0.2])
    d = np.array([0.0])
    rt = np.array([0.20001])
    resp = np.array([True])
    idx = np.array([0], dtype=np.int64)

    lp, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(a, b, tau, d, rt, resp, idx)
    t = float(rt[0] - tau[0])
    w = 0.5
    stable_ref = math.log(w) - (w * w) / (2.0 * t) - 0.5 * math.log(2.0 * math.pi) - 1.5 * math.log(t)
    assert math.isfinite(lp)
    assert np.isclose(lp, stable_ref, rtol=1e-12, atol=1e-9)
    # Analytical leading-term checks at delta=0, w=0.5, alpha=1:
    # d(log f)/dtau = -d(log f)/dt = 1.5/t - w^2/(2*t^2)
    expected_dtau = 1.5 / t - (w * w) / (2.0 * t * t)
    assert np.isclose(float(gt[0]), expected_dtau, rtol=1e-10)
    assert all(np.isfinite(float(x[0])) for x in (ga, gb, gt, gd))

    # Even smaller valid decision time (t = 1e-6)
    rt_tiny = np.array([0.200001])
    lp_tiny, *g_tiny = _wiener_uq_logp_and_grads_numba(a, b, tau, d, rt_tiny, resp, idx)
    t_tiny = float(rt_tiny[0] - tau[0])
    ref_tiny = math.log(w) - (w * w) / (2.0 * t_tiny) - 0.5 * math.log(2.0 * math.pi) - 1.5 * math.log(t_tiny)
    assert math.isfinite(lp_tiny)
    assert np.isclose(lp_tiny, ref_tiny, rtol=1e-12, atol=1e-8)
    assert all(np.isfinite(float(x[0])) for x in g_tiny)

    # Extreme large-time tail (RT = 250.0, tt = 249.8 -> unshifted exp(-1232) would underflow!)
    rt_large = np.array([250.0])
    lp_large, *g_large = _wiener_uq_logp_and_grads_numba(a, b, tau, d, rt_large, resp, idx)
    t_large = float(rt_large[0] - tau[0])
    ref_large = math.log(math.pi) - 0.5 * (math.pi**2) * t_large + math.log(math.sin(math.pi * w))
    assert math.isfinite(lp_large)
    assert np.isclose(lp_large, ref_large, rtol=1e-12, atol=1e-10)
    assert all(np.isfinite(float(x[0])) for x in g_large)

    # Continuity across small-time / large-time switchover tt = 0.25
    lp_below = _wiener_uq_logp_and_grads_numba(
        a, np.array([0.37]), tau, np.array([0.4]), np.array([0.449999]), resp, idx
    )[0]
    lp_above = _wiener_uq_logp_and_grads_numba(
        a, np.array([0.37]), tau, np.array([0.4]), np.array([0.450001]), resp, idx
    )[0]
    ref_below = wiener_fpt_logpdf(0.449999, True, 1.0, 0.37, 0.2, 0.4)
    ref_above = wiener_fpt_logpdf(0.450001, True, 1.0, 0.37, 0.2, 0.4)
    assert np.isclose(lp_below, ref_below, atol=1e-12)
    assert np.isclose(lp_above, ref_above, atol=1e-12)
    assert abs(lp_above - lp_below) < 1e-4


def test_nutpie_numba_compilation_and_sampling_smoke() -> None:
    """Verify repaired stateless 7-input WienerUQLogpOp compiles & samples cleanly in nutpie."""
    pm = pytest.importorskip("pymc")
    nutpie = pytest.importorskip("nutpie")
    import pandas as pd

    from midas_eval.models.wiener_fpt import add_wiener_fpt_likelihood, compress_wiener_design

    rng = np.random.default_rng(2026)
    df = pd.DataFrame(
        {
            "cell": np.repeat([0, 1], 12),
            "rt": rng.uniform(0.35, 1.25, size=24),
            "response_upper": rng.choice([True, False], size=24, p=[0.65, 0.35]),
        }
    )
    uq = compress_wiener_design(df, ["cell"])

    with pm.Model() as model:
        mu_a = pm.Normal("mu_a", 0.2, 0.4)
        mu_b = pm.Normal("mu_b", 0.0, 0.4)
        mu_t = pm.Normal("mu_t", 0.0, 0.5)
        mu_d = pm.Normal("mu_d", 0.4, 0.5)

        alpha_uq = pt.exp(pt.full(uq.n_uq, mu_a))
        beta_uq = pm.math.sigmoid(pt.full(uq.n_uq, mu_b))
        tau_uq = 0.04 + (0.95 * uq.min_rt_uq - 0.04) * pm.math.sigmoid(pt.full(uq.n_uq, mu_t))
        delta_uq = pt.full(uq.n_uq, mu_d)

        add_wiener_fpt_likelihood(
            "wiener_lik",
            alpha_uq=alpha_uq,
            beta_uq=beta_uq,
            tau_uq=tau_uq,
            delta_uq=delta_uq,
            design=uq,
        )

    compiled = nutpie.compile_pymc_model(model)
    trace = nutpie.sample(compiled, draws=20, tune=20, chains=1, seed=2026, progress_bar=False)
    assert int(trace.sample_stats["diverging"].values.sum()) == 0
    assert np.all(np.isfinite(trace.posterior["mu_a"].values))
    assert np.all(np.isfinite(trace.posterior["mu_d"].values))


def test_wiener_lapse_mixture_exact_gradients_and_contaminant_robustness() -> None:
    """Verify Ratcliff-Tuerlinckx uniform lapse mixture matches central FD gradients (<1e-7)."""
    a = np.array([1.4, 1.8], dtype=np.float64)
    b = np.array([0.52, 0.45], dtype=np.float64)
    tau = np.array([0.22, 0.25], dtype=np.float64)
    d = np.array([0.85, -0.40], dtype=np.float64)
    rts = np.array([0.42, 0.78, 4.95, 0.15, 0.91, 2.30], dtype=np.float64)  # includes fast 0.15 < tau!
    resp = np.array([True, False, True, False, True, False], dtype=np.bool_)
    idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    # Pure Wiener rejects rt=0.15 < tau=0.25 with -inf
    lp_pure, *_ = _wiener_uq_logp_and_grads_numba(a, b, tau, d, rts, resp, idx, lapse_prob=0.0)
    assert lp_pure == -math.inf

    # 2% lapse mixture keeps likelihood finite and matches central finite differences on all 4 params
    eps = 0.02
    rt_max = 6.0
    lp_mix, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(
        a, b, tau, d, rts, resp, idx, lapse_prob=eps, lapse_rt_max=rt_max
    )
    assert math.isfinite(lp_mix)

    h = 1e-6
    for p_arr, g_ana in [(a, ga), (b, gb), (tau, gt), (d, gd)]:
        for j in range(len(p_arr)):
            p_plus = p_arr.copy()
            p_minus = p_arr.copy()
            p_plus[j] += h
            p_minus[j] -= h
            args_p = [a, b, tau, d]
            args_m = [a, b, tau, d]
            k_pos = 0 if p_arr is a else 1 if p_arr is b else 2 if p_arr is tau else 3
            args_p[k_pos] = p_plus
            args_m[k_pos] = p_minus
            lp_p = _wiener_uq_logp_and_grads_numba(
                *args_p, rts, resp, idx, lapse_prob=eps, lapse_rt_max=rt_max
            )[0]
            lp_m = _wiener_uq_logp_and_grads_numba(
                *args_m, rts, resp, idx, lapse_prob=eps, lapse_rt_max=rt_max
            )[0]
            fd = (lp_p - lp_m) / (2.0 * h)
            assert np.isclose(float(g_ana[j]), fd, rtol=1e-6, atol=1e-7)


def test_wiener_uq_learnable_lapse_wide_sweep_fd_and_op_grad() -> None:
    """Wide-lapse FD sweep (0.02%..20%) + pure-lapse rt < tau + PyTensor grad parity."""
    a = np.array([1.4, 1.8], dtype=np.float64)
    b = np.array([0.52, 0.45], dtype=np.float64)
    tau = np.array([0.22, 0.25], dtype=np.float64)
    d = np.array([0.85, -0.40], dtype=np.float64)
    rts = np.array([0.42, 0.78, 4.95, 0.15, 0.91, 2.30], dtype=np.float64)  # 0.15 < tau=0.25
    resp = np.array([True, False, True, False, True, False], dtype=np.bool_)
    idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    rt_max = 6.0

    for eps_val in (0.0002, 0.002, 0.01, 0.05, 0.20):
        eps = np.array([eps_val, min(0.25, eps_val * 1.25)], dtype=np.float64)
        lp, ga, gb, gt, gd, ge = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
        )
        assert math.isfinite(lp)

        # Equal lapse across both cells must match fixed-lapse kernel bit-close
        eps_same = np.array([eps_val, eps_val], dtype=np.float64)
        lp_var, *g_var = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps_same, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
        )
        lp_fix, *g_fix = _wiener_uq_logp_and_grads_numba(
            a, b, tau, d, rts, resp, idx, k_small=4, k_large=6, lapse_prob=eps_val, lapse_rt_max=rt_max
        )
        assert np.isclose(lp_var, lp_fix, rtol=1e-12, atol=1e-12)
        for gv, gf in zip(g_var[:4], g_fix, strict=True):
            assert np.allclose(gv, gf, rtol=1e-11, atol=1e-11)

        # Central finite differences on all 5 parameter vectors including learnable lapse
        params = [a, b, tau, d, eps]
        grads = [ga, gb, gt, gd, ge]
        for k_pos, (p_arr, g_ana) in enumerate(zip(params, grads, strict=True)):
            h = 1e-6 if k_pos < 4 else min(1e-6, 0.1 * eps_val)
            for j in range(len(p_arr)):
                args_p = [p.copy() for p in params]
                args_m = [p.copy() for p in params]
                args_p[k_pos][j] += h
                args_m[k_pos][j] -= h
                lp_p = _wiener_uq_lapse_logp_and_grads_numba(
                    *args_p, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
                )[0]
                lp_m = _wiener_uq_lapse_logp_and_grads_numba(
                    *args_m, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
                )[0]
                fd = (lp_p - lp_m) / (2.0 * h)
                assert np.isclose(float(g_ana[j]), fd, rtol=1e-5, atol=1e-6), (
                    f"eps={eps_val} k={k_pos} j={j}: ana={g_ana[j]} fd={fd}"
                )

    # PyTensor Op graph + pullback matches direct kernel
    syms = [pt.dvector(name) for name in ("a", "b", "tau", "d", "eps")]
    op = WienerUQLapseLogpOp(k_small=4, k_large=6, lapse_rt_max=rt_max)
    out = op(*syms, rts, resp, idx)
    fn = pytensor.function(syms, [out, *pt.grad(out, syms)], mode=Mode(linker="py", optimizer="fast_run"))
    eps_t = np.array([0.01, 0.03], dtype=np.float64)
    got = fn(a, b, tau, d, eps_t)
    ref = _wiener_uq_lapse_logp_and_grads_numba(
        a, b, tau, d, eps_t, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
    )
    assert np.isclose(got[0], ref[0], rtol=1e-12, atol=1e-12)
    for g_op, g_ref in zip(got[1:], ref[1:], strict=True):
        assert np.allclose(g_op, g_ref, rtol=1e-12, atol=1e-12)

    # Invalid lapse bounds return (-inf, zeros)
    for bad_eps in (np.array([0.0, 0.02]), np.array([1.0, 0.02]), np.array([-0.01, 0.02])):
        lp_b, *g_b = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, bad_eps, rts, resp, idx, k_small=4, k_large=6, lapse_rt_max=rt_max
        )
        assert lp_b == -math.inf
        assert all(np.array_equal(arr, np.zeros(2)) for arr in g_b)


def test_wiener_right_censored_survival_quad_and_fd_grads() -> None:
    """Verify exact log survival matches numerical quadrature and central FD grads on all 5 params."""
    from scipy.integrate import quad

    t_cap = 8.192
    for a_v, b_v, tau_v, d_v in [
        (2.4, 0.48, 0.60, 0.0),
        (2.4, 0.48, 0.60, -1.5),
        (4.5, 0.55, 0.40, 0.8),
        (6.0, 0.30, 0.50, -0.5),
        (2.4, 0.48, 0.60, 2.5),
    ]:
        ok, lsf, ga, gb, gt, gd = _wiener_log_sf_and_grads_scalar(t_cap, a_v, b_v, tau_v, d_v)
        assert ok and math.isfinite(lsf) and lsf <= 0.0
        p_obs, _ = quad(
            lambda t: math.exp(
                _wiener_uq_logp_and_grads_numba(
                    np.array([a_v]), np.array([b_v]), np.array([0.0]), np.array([d_v]),
                    np.array([t]), np.array([True]), np.array([0], dtype=np.int64), 8, 12, 0.0, 10.0,
                )[0]
            )
            + math.exp(
                _wiener_uq_logp_and_grads_numba(
                    np.array([a_v]), np.array([b_v]), np.array([0.0]), np.array([d_v]),
                    np.array([t]), np.array([False]), np.array([0], dtype=np.int64), 8, 12, 0.0, 10.0,
                )[0]
            ),
            0.0,
            t_cap - tau_v,
            limit=200,
            epsabs=1e-12,
            epsrel=1e-10,
        )
        s_quad = max(0.0, 1.0 - p_obs)
        assert np.isclose(math.exp(lsf), s_quad, rtol=1e-4, atol=1e-12)

        h = 1e-6
        for k_pos, g_ana in enumerate((ga, gb, gt, gd)):
            vals_p = [a_v, b_v, tau_v, d_v]
            vals_m = [a_v, b_v, tau_v, d_v]
            vals_p[k_pos] += h
            vals_m[k_pos] -= h
            okp, lp_p, *_ = _wiener_log_sf_and_grads_scalar(t_cap, *vals_p)
            okm, lp_m, *_ = _wiener_log_sf_and_grads_scalar(t_cap, *vals_m)
            assert okp and okm
            fd = (lp_p - lp_m) / (2.0 * h)
            assert np.isclose(g_ana, fd, rtol=1e-5, atol=1e-6), (
                f"k={k_pos} ({a_v},{b_v},{tau_v},{d_v}): ana={g_ana} fd={fd}"
            )

    # Joint Op including a censored-only cell (index 2 has zero stop rows!)
    a = np.array([2.2, 3.8, 4.2], dtype=np.float64)
    b = np.array([0.48, 0.52, 0.45], dtype=np.float64)
    tau = np.array([0.55, 0.45, 0.50], dtype=np.float64)
    d = np.array([1.2, 0.4, -0.3], dtype=np.float64)
    eps = np.array([0.02, 0.01, 0.015], dtype=np.float64)
    rts = np.array([0.9, 2.1, 0.30, 3.5], dtype=np.float64)  # 0.30 < tau[1]=0.45
    resp = np.array([True, False, True, True], dtype=np.bool_)
    idx = np.array([0, 0, 1, 1], dtype=np.int64)
    cens_idx = np.array([1, 2], dtype=np.int64)
    cens_cnt = np.array([2.0, 3.0], dtype=np.float64)

    lp_j, *g_j = _wiener_uq_lapse_censored_logp_and_grads_numba(
        a, b, tau, d, eps, rts, resp, idx, cens_idx, cens_cnt, 4, 6, t_cap
    )
    assert math.isfinite(lp_j)
    # Central FD on all 5 vectors (including censored-only cell 2!)
    params = [a, b, tau, d, eps]
    for k_pos, (p_arr, g_ana) in enumerate(zip(params, g_j, strict=True)):
        h = 1e-6 if k_pos < 4 else 1e-5
        for j in range(len(p_arr)):
            args_p = [p.copy() for p in params]
            args_m = [p.copy() for p in params]
            args_p[k_pos][j] += h
            args_m[k_pos][j] -= h
            lp_p = _wiener_uq_lapse_censored_logp_and_grads_numba(
                *args_p, rts, resp, idx, cens_idx, cens_cnt, 4, 6, t_cap
            )[0]
            lp_m = _wiener_uq_lapse_censored_logp_and_grads_numba(
                *args_m, rts, resp, idx, cens_idx, cens_cnt, 4, 6, t_cap
            )[0]
            fd = (lp_p - lp_m) / (2.0 * h)
            assert np.isclose(float(g_ana[j]), fd, rtol=1e-5, atol=1e-6), (
                f"joint k={k_pos} j={j}: ana={g_ana[j]} fd={fd}"
            )

    # PyTensor Op graph + pullback matches direct kernel
    syms = [pt.dvector(name) for name in ("a", "b", "tau", "d", "eps")]
    op = WienerUQLapseCensoredLogpOp(k_small=4, k_large=6, t_cap=t_cap)
    out = op(*syms, rts, resp, idx, cens_idx, cens_cnt)
    fn = pytensor.function(syms, [out, *pt.grad(out, syms)], mode=Mode(linker="py", optimizer="fast_run"))
    got = fn(a, b, tau, d, eps)
    assert np.isclose(got[0], lp_j, rtol=1e-12, atol=1e-12)
    for g_op, g_ref in zip(got[1:], g_j, strict=True):
        assert np.allclose(g_op, g_ref, rtol=1e-12, atol=1e-12)
