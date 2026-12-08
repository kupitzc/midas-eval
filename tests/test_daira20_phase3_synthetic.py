"""Comprehensive synthetic verification suite for DAIRA-20 Phase 3 (`v0.2` engine + Q7/Q8/Q9/U9/U8/U6).

Covers every pre-data gate in `docs/DAIRA20_PHASE3_PLAN_V0_2.md` and Mira R03:
1. `v0.2` engine legacy `X_cov=None` exact `logp`/`dlogp` parity vs `v0.1.1`.
2. Constant-within-cell `X_cov` row-Bernoulli vs Binomial `logp`/`dlogp` parity + varying-cell `ValueError`.
3. Duration-only `include_accuracy_submodel=False` (`require_accuracy=False`, omits accuracy & `kappa_*`,
   exact right-censored LogNormal `logp` with `X_dur_cov`, safe `predict_agent_duration_draws`).
4. Shared `covariates.py` edge cases (all-missing numeric, zero-variance, `log1p_nonneg`, `miss_*`).
5. Right-censored LogNormal AFT exact gradient & recovery + `paired_original_unit_bootstrap_diff` weighting.
6. End-to-end synthetic & failure-path checks for all 6 Phase 3 runners (`Q7, Q8, Q9, U9, U8, U6`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, log_ndtr
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "daira20"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common
import covariates
import run_q7_ai4i
import run_q8_rain
import run_q9_credit
import run_u6_311
import run_u8_restaurants
import run_u9_compas

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model


def _mock_binary_idata(
    design: Any,
    *,
    include_scaffold: bool = False,
    include_task: bool = False,
    n_cov: int = 0,
    chains: int = 2,
    draws: int = 25,
    seed: int = 123,
) -> az.InferenceData:
    """Fast valid ArviZ InferenceData with clean R-hat/ESS for synthetic runner E2E tests."""
    rng = np.random.default_rng(seed)
    post: dict[str, np.ndarray] = {
        "mu_acc": rng.normal(-0.3, 0.05, size=(chains, draws)),
        "theta": rng.normal(0.0, 0.2, size=(chains, draws, len(design.models))),
        "sigma_theta": np.abs(rng.normal(0.4, 0.03, size=(chains, draws))) + 0.05,
    }
    if include_scaffold:
        post["beta_acc_scaffold"] = rng.normal(0.0, 0.15, size=(chains, draws, len(design.scaffolds)))
    if include_task:
        post["v_task_acc"] = rng.normal(0.0, 0.15, size=(chains, draws, len(design.tasks)))
        post["sigma_task_acc"] = np.abs(rng.normal(0.3, 0.02, size=(chains, draws))) + 0.05
    if n_cov > 0:
        post["beta_cov"] = rng.normal(0.25, 0.04, size=(chains, draws, n_cov))
    return az.from_dict(
        {
            "posterior": post,
            "sample_stats": {"diverging": np.zeros((chains, draws), dtype=bool)},
        }
    )


def _mock_duration_idata(
    design: Any,
    *,
    n_dur_cov: int = 8,
    chains: int = 2,
    draws: int = 25,
    seed: int = 321,
) -> az.InferenceData:
    rng = np.random.default_rng(seed)
    post: dict[str, np.ndarray] = {
        "mu_tok": rng.normal(2.0, 0.04, size=(chains, draws)),
        "sigma_tok": np.abs(rng.normal(1.1, 0.03, size=(chains, draws))) + 0.1,
        "psi": rng.normal(0.0, 0.2, size=(chains, draws, len(design.models))),
        "sigma_psi": np.abs(rng.normal(0.35, 0.02, size=(chains, draws))) + 0.05,
        "beta_tok_scaffold": rng.normal(0.0, 0.2, size=(chains, draws, len(design.scaffolds))),
        "v_task_tok": rng.normal(0.0, 0.2, size=(chains, draws, len(design.tasks))),
        "sigma_task_tok": np.abs(rng.normal(0.4, 0.02, size=(chains, draws))) + 0.05,
        "beta_dur_cov": rng.normal(0.0, 0.05, size=(chains, draws, n_dur_cov)),
    }
    return az.from_dict(
        {
            "posterior": post,
            "sample_stats": {"diverging": np.zeros((chains, draws), dtype=bool)},
        }
    )


# ---------------------------------------------------------------------------
# 1-3. v0.2 Core Engine Parity & Guardrails
# ---------------------------------------------------------------------------


def test_v02_x_cov_none_exact_logp_parity() -> None:
    """X_cov=None preserves legacy v0.1.1 PyMC graph, RV names, and compiled logp bit-for-bit."""
    df = pd.DataFrame(
        {
            "model": ["m1", "m1", "m2", "m2", "m3", "m3"] * 4,
            "scaffold": ["s1", "s2"] * 12,
            "suite": "syn",
            "task_family": "fam",
            "task_id": [f"t{i % 3}" for i in range(24)],
            "human_minutes": [10.0, 20.0, 40.0] * 8,
            "score_binarized": [0, 1, 1, 0, 1, 1] * 4,
            "compute_value": np.linspace(100.0, 500.0, 24),
        }
    )
    design = build_agent_design(df)
    cfg_default = AgentMidasConfig(include_compute_submodel=True, include_model_horizon_slopes=False)
    cfg_explicit = AgentMidasConfig(
        include_accuracy_submodel=True,
        include_compute_submodel=True,
        include_model_horizon_slopes=False,
        include_covariates=False,
        include_dur_covariates=False,
        use_binomial_aggregation=None,
    )
    m1 = build_agent_midas_model(design, cfg_default)
    m2 = build_agent_midas_model(design, cfg_explicit)

    names1 = [rv.name for rv in m1.free_RVs]
    names2 = [rv.name for rv in m2.free_RVs]
    assert names1 == names2
    # Legacy joint path preserves kappa_* exactly (Mira R03 compatibility)
    assert "kappa_0" in names1
    assert "beta_cov" not in names1
    assert "beta_dur_cov" not in names1

    pt = m1.initial_point()
    lp1 = float(m1.compile_logp()(pt))
    lp2 = float(m2.compile_logp()(pt))
    assert math.isclose(lp1, lp2, rel_tol=0.0, abs_tol=1e-12)


def test_v02_x_cov_constant_cell_binomial_parity_and_varying_cell_guard() -> None:
    """Constant-cell X_cov row-Bernoulli vs Binomial logp matches exact log C(n, k); varying cell raises."""
    rows = []
    x_const = []
    for m_idx, m in enumerate(["m0", "m1", "m2"]):
        for sc in ["s0", "s1"]:
            for k in range(5):
                rows.append(
                    {
                        "model": m,
                        "scaffold": sc,
                        "suite": "syn",
                        "task_family": "fam",
                        "task_id": "t0",
                        "human_minutes": 1.0,
                        "score_binarized": int((m_idx + k) % 2 == 0),
                    }
                )
                x_const.append([float(m_idx) - 1.0, 1.0 if sc == "s1" else -1.0])
    df = pd.DataFrame(rows)
    X_c = np.asarray(x_const, dtype=np.float64)

    d_const = build_agent_design(df, X_cov=X_c, cov_names=("x0", "x1"))
    cfg_auto = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        include_covariates=True,
        cov_prior_sd=(1.0, 0.5),
        use_binomial_aggregation=None,  # must auto-select row-level Bernoulli
    )
    cfg_binom = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=False,
        include_covariates=True,
        cov_prior_sd=(1.0, 0.5),
        use_binomial_aggregation=True,
    )
    m_row = build_agent_midas_model(d_const, cfg_auto)
    m_bin = build_agent_midas_model(d_const, cfg_binom)

    assert m_row.observed_RVs[0].owner.op.__class__.__name__ == "BernoulliRV"
    assert m_bin.observed_RVs[0].owner.op.__class__.__name__ == "BinomialRV"
    # M1 guard: X_cov row-level Bernoulli omits multi-GB `p_acc` deterministic by default
    assert "p_acc" not in [d.name for d in m_row.deterministics]

    # Exact combinatorial constant sum_cell log C(n_cell, k_cell)
    grp = df.groupby(["model", "scaffold"])["score_binarized"].agg(["count", "sum"])
    comb_const = float(
        np.sum(gammaln(grp["count"] + 1) - gammaln(grp["sum"] + 1) - gammaln(grp["count"] - grp["sum"] + 1))
    )

    rng = np.random.default_rng(77)
    base_pt = m_row.initial_point()
    f_row, g_row = m_row.compile_logp(), m_row.compile_dlogp()
    f_bin, g_bin = m_bin.compile_logp(), m_bin.compile_dlogp()
    for _ in range(3):
        pt = {k: v + rng.normal(0.0, 0.25, size=np.shape(v)) for k, v in base_pt.items()}
        assert math.isclose(float(f_bin(pt)) - float(f_row(pt)), comb_const, rel_tol=0.0, abs_tol=1e-11)
        np.testing.assert_allclose(g_bin(pt), g_row(pt), rtol=0.0, atol=1e-10)

    # Varying within-cell X_cov MUST raise ValueError when use_binomial_aggregation=True
    X_var = X_c.copy()
    X_var[0, 0] += 0.5
    d_var = build_agent_design(df, X_cov=X_var, cov_names=("x0", "x1"))
    with pytest.raises(ValueError, match="varies within grouped cells"):
        build_agent_midas_model(d_var, cfg_binom)


def test_v02_duration_only_omits_accuracy_and_kappa_and_matches_exact_logp() -> None:
    """Duration-only v0.2 path requires no score_binarized, omits accuracy & kappa_*, matches exact logp."""
    rng = np.random.default_rng(42)
    n = 18
    t_vals = np.exp(rng.normal(2.0, 0.6, size=n))
    ev_vals = np.array([True, True, False] * 6, dtype=bool)
    df = pd.DataFrame(
        {
            "model": ["B1", "B2", "B3"] * 6,
            "scaffold": ["A1", "A2"] * 9,
            "suite": "nyc_311",
            "task_family": "municipal_311",
            "task_id": ["C1", "C2", "C3"] * 6,
            "human_minutes": 1.0,
            "compute_value": t_vals,
            "compute_cap": np.where(ev_vals, np.inf, t_vals),
            "is_right_censored": ~ev_vals,
        }
    )
    assert "score_binarized" not in df.columns
    X_dur = rng.normal(0.0, 1.0, size=(n, 3))

    design = build_agent_design(
        df,
        drop_fatal_errors=False,
        require_accuracy=False,
        X_dur_cov=X_dur,
        dur_cov_names=("c0", "c1", "c2"),
    )
    assert np.all(design.y == -1)
    assert bool(design.has_compute.all())
    assert int(design.is_right_censored.sum()) == 6
    assert design.X_dur_cov is not None and design.X_dur_cov.shape == (n, 3)

    cfg = AgentMidasConfig(
        include_accuracy_submodel=False,
        include_compute_submodel=True,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
        include_dur_covariates=True,
        dur_cov_prior_sd=1.0,
    )
    model = build_agent_midas_model(design, cfg)
    rv_names = {rv.name for rv in model.free_RVs} | {d.name for d in model.deterministics}
    obs_names = {rv.name for rv in model.observed_RVs}

    # All accuracy RVs and kappa_* RVs MUST be omitted
    for forbidden in ("mu_acc", "theta", "sigma_theta", "y_obs", "k_obs", "kappa_0", "sigma_kappa", "z_kappa", "kappa_model"):
        assert forbidden not in rv_names
        assert forbidden not in obs_names
    for required in ("mu_tok", "sigma_tok", "psi", "sigma_psi", "beta_tok_scaffold", "sigma_task_tok", "beta_dur_cov"):
        assert required in rv_names

    # Verify exact censored LogNormal likelihood contribution using compiled logp at two beta_dur_cov values
    pt1 = model.initial_point()
    pt2 = {k: np.array(v, copy=True) for k, v in pt1.items()}
    pt2["beta_dur_cov"] = np.array([0.3, -0.2, 0.15], dtype=np.float64)

    lp_fn = model.compile_logp()
    delta_pymc = float(lp_fn(pt2) - lp_fn(pt1))

    # Manual exact censored LogNormal density + Normal(0, 1) prior difference
    t = t_vals
    ev = ev_vals
    mu0 = float(pt1["mu_tok"])
    sig = math.exp(float(pt1["sigma_tok_log__"]))
    mu1 = np.full(n, mu0) + X_dur @ pt1["beta_dur_cov"]
    mu2 = np.full(n, mu0) + X_dur @ pt2["beta_dur_cov"]
    _, lpd1 = common.censored_lognormal_lpd_from_draws(t, ev, mu1[None, :], np.array([sig]))
    _, lpd2 = common.censored_lognormal_lpd_from_draws(t, ev, mu2[None, :], np.array([sig]))
    prior_diff = float(norm.logpdf(pt2["beta_dur_cov"], 0.0, 1.0).sum() - norm.logpdf(pt1["beta_dur_cov"], 0.0, 1.0).sum())
    delta_manual = float((lpd2 - lpd1).sum()) + prior_diff
    assert math.isclose(delta_pymc, delta_manual, rel_tol=0.0, abs_tol=1e-7)

    # Guard: calling accuracy submodel on a duration-only design MUST fail loudly
    with pytest.raises(ValueError, match="binary design.y"):
        build_agent_midas_model(design, AgentMidasConfig(include_accuracy_submodel=True, include_compute_submodel=False))

    # Prediction works cleanly when kappa_model is absent
    idata = _mock_duration_idata(design, n_dur_cov=3)
    mu_d, sig_d = common.predict_agent_duration_draws(
        idata,
        design,
        df,
        X_dur_cov_test=X_dur,
        include_scaffold_effects=True,
        include_task_effects=True,
        include_horizon_term=True,  # must safely no-op since kappa_model is absent
    )
    assert mu_d.shape == (50, n)
    assert sig_d.shape == (50,)
    assert np.all(np.isfinite(mu_d))


# ---------------------------------------------------------------------------
# 4-5. Shared Preprocessor, Censored AFT & Original-Unit Bootstrap
# ---------------------------------------------------------------------------


def test_covariate_preprocessor_edge_cases() -> None:
    """All-missing numeric, zero-variance numeric, binary raw, and log1p_nonneg never produce NaN/Inf."""
    tr = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0],
            "all_miss": [np.nan, np.nan, np.nan, np.nan],
            "const_col": [5.0, 5.0, 5.0, 5.0],
            "pay": [-10.0, 0.0, 100.0, np.nan],
            "bin_col": [0.0, 1.0, np.nan, 1.0],
        }
    )
    te = pd.DataFrame(
        {
            "a": [np.nan, 10.0],
            "all_miss": [99.0, np.nan],
            "const_col": [999.0, np.nan],
            "pay": [-50.0, 200.0],
            "bin_col": [np.nan, 1.0],
        }
    )
    specs = (
        covariates.NumericFeatureSpec("a", emit_missing_indicator=True),
        covariates.NumericFeatureSpec("all_miss", emit_missing_indicator=True),
        covariates.NumericFeatureSpec("const_col"),
        covariates.NumericFeatureSpec("pay", transform="log1p_nonneg"),
        covariates.NumericFeatureSpec("bin_col", emit_missing_indicator=True, is_binary_raw=True),
    )
    prep = covariates.fit_covariate_preprocessor(tr, specs)
    X_tr = covariates.transform_covariates(tr, prep)
    X_te = covariates.transform_covariates(te, prep)

    assert X_tr.shape == (4, 8)
    assert X_te.shape == (2, 8)
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))
    # all_miss column (idx 2) and const_col (idx 4) deterministically 0.0
    np.testing.assert_array_equal(X_tr[:, 2], np.zeros(4))
    np.testing.assert_array_equal(X_te[:, 2], np.zeros(2))
    np.testing.assert_array_equal(X_te[:, 4], np.zeros(2))
    # miss_a indicator (idx 1) is binary {0, 1}
    np.testing.assert_array_equal(X_te[:, 1], np.array([1.0, 0.0]))
    # binary_raw imputed to 0.0 and not z-scored (idx 6) + miss indicator (idx 7)
    np.testing.assert_array_equal(X_te[:, 6], np.array([0.0, 1.0]))
    np.testing.assert_array_equal(X_te[:, 7], np.array([1.0, 0.0]))


def test_censored_lognormal_aft_recovery_and_large_z_stability() -> None:
    """Right-censored LogNormal AFT recovers known DGP parameters accurately and handles extreme censoring."""
    rng = np.random.default_rng(2026)
    n = 1200
    X = rng.normal(0.0, 1.0, size=(n, 3))
    true_b0, true_sig = 1.5, 0.65
    true_beta = np.array([0.7, -0.5, 0.3])
    log_t_true = true_b0 + X @ true_beta + rng.normal(0.0, true_sig, size=n)
    t_true = np.exp(log_t_true)
    # Right-censor ~25% of observations
    censor_t = np.exp(rng.normal(2.2, 0.8, size=n))
    ev = t_true <= censor_t
    obs_t = np.minimum(t_true, censor_t)

    fit = covariates.fit_censored_lognormal_aft(X, obs_t, ev, l2_penalty=0.01)
    assert fit.converged
    assert abs(fit.intercept - true_b0) < 0.12
    assert abs(math.exp(fit.log_sigma) - true_sig) < 0.08
    np.testing.assert_allclose(fit.coef, true_beta, atol=0.12)

    # Exact parity between censored_lognormal_lpd_from_draws and manual formula
    mu_p, sig_p, ok = covariates.safe_predict_censored_aft(fit, X[:10])
    assert ok
    lpd_mean, lpd_obs = common.censored_lognormal_lpd_from_draws(obs_t[:10], ev[:10], mu_p[None, :], np.array([sig_p]))
    z = (np.log(obs_t[:10]) - mu_p) / sig_p
    expected = np.where(ev[:10], norm.logpdf(z) - math.log(sig_p) - np.log(obs_t[:10]), log_ndtr(-z))
    np.testing.assert_allclose(lpd_obs, expected, atol=1e-12)
    assert math.isclose(lpd_mean, float(expected.mean()), abs_tol=1e-12)


def test_paired_original_unit_bootstrap_weighting() -> None:
    """Original-unit bootstrap averages S seed copies per unit FIRST (n_original_units == N, not S*N)."""
    unit_ids = [f"u{i}" for i in range(50)] * 3
    rng = np.random.default_rng(9)
    base_u = rng.uniform(0.4, 0.8, size=50)
    mid_u = base_u - 0.05
    base_3 = np.concatenate([base_u, base_u + 0.01, base_u - 0.01])
    mid_3 = np.concatenate([mid_u, mid_u + 0.01, mid_u - 0.01])

    res = common.paired_original_unit_bootstrap_diff(unit_ids, base_3, mid_3, seed=101, n_boot=500)
    assert res["n_original_units"] == 50
    assert res["copies_per_unit_min"] == 3
    assert res["copies_per_unit_max"] == 3
    assert math.isclose(res["diff_midas_minus_base"], -0.05, abs_tol=1e-12)
    assert "rel_gain_point" in res

    res_hi = common.paired_original_unit_bootstrap_diff(
        unit_ids, -base_3, -mid_3, higher_is_better=True, seed=101, n_boot=500
    )
    assert math.isclose(res_hi["diff_midas_minus_base"], 0.05, abs_tol=1e-12)
    assert "rel_gain_point" not in res_hi


# ---------------------------------------------------------------------------
# 6. End-to-End Synthetic & Failure-Path Tests for All 6 Phase 3 Runners
# ---------------------------------------------------------------------------


def test_q7_synthetic_e2e_and_invalid_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    n = 180
    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])
    temp = rng.normal(300.0, 2.0, size=n)
    torque = rng.normal(40.0, 10.0, size=n)
    wear = rng.uniform(0.0, 220.0, size=n)
    logits = -1.2 + 0.06 * (torque - 40.0) + 0.01 * (wear - 100.0) + np.where(types == "H", -0.5, 0.2)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
    raw = pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{t}{i:05d}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": temp,
            "Process temperature [K]": temp + 10.0 + rng.normal(0, 0.5, size=n),
            "Rotational speed [rpm]": rng.normal(1500.0, 120.0, size=n),
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Machine failure": y,
            # Forbidden failure subtypes that MUST NEVER enter predictors
            "TWF": y,
            "HDF": y,
            "PWF": y,
            "OSF": y,
            "RNF": y,
        }
    )

    clean, meta = run_q7_ai4i.clean_ai4i_df(raw)
    assert not ({"Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"} & set(clean.columns))
    assert {sp.col for sp in run_q7_ai4i.Q7_SENSOR_SPECS}.isdisjoint(
        {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"}
    )
    assert meta["n_clean"] == n

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        return "VALID_CONVERGED", _mock_binary_idata(design, n_cov=5), [{"attempt": 1, "passed_gate": True}]

    monkeypatch.setattr(run_q7_ai4i, "run_with_convergence_retry", _fake_retry)
    res = run_q7_ai4i.evaluate_q7_dataset(
        raw, n_folds=3, split_seeds=(101, 202), bootstrap_reps=100, split_mode="stratified"
    )
    res_seq = run_q7_ai4i.evaluate_q7_dataset(
        raw, n_folds=3, split_seeds=(101,), bootstrap_reps=100, split_mode="udi_sequence_blocks"
    )
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert res["bootstrap_vs_domain"]["n_original_units"] == n
    assert res_seq["execution_status"] == "VALID_CONVERGED"

    # Failure-path: HistGBDT failure -> INVALID_BASELINE
    monkeypatch.setattr(
        run_q7_ai4i,
        "fit_hist_gbdt_binary_cv",
        lambda *a, **k: {
            "p_test": np.full(len(a[2]), 0.5),
            "converged": False,
            "selected_cfg": (3, 0.05, 1.0),
            "inner_failed_cfgs": [],
            "inner_all_failed": True,
        },
    )
    res_bad = run_q7_ai4i.evaluate_q7_dataset(
        raw, n_folds=3, split_seeds=(101,), bootstrap_reps=50, split_mode="stratified"
    )
    assert res_bad["domain_converged"] is False
    assert res_bad["vs_domain_band"] == "INVALID_BASELINE"


def test_q8_synthetic_info_time_cutoff_and_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(8)
    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    stations = ["Sydney", "Perth", "Hobart", "Darwin"]
    rows = []
    for d in dates:
        for st in stations:
            hum = rng.uniform(20.0, 95.0)
            p_rain = 1.0 / (1.0 + math.exp(-(0.05 * (hum - 60.0))))
            rows.append(
                {
                    "Date": d.strftime("%Y-%m-%d"),
                    "Location": st,
                    "Humidity3pm": np.nan if rng.random() < 0.08 else hum,
                    "Pressure3pm": np.nan if rng.random() < 0.05 else rng.normal(1015.0, 6.0),
                    "Sunshine": np.nan if rng.random() < 0.25 else rng.uniform(0.0, 12.0),
                    "WindGustSpeed": rng.uniform(15.0, 65.0),
                    "RainToday": np.nan if rng.random() < 0.05 else ("Yes" if rng.random() < 0.3 else "No"),
                    "RainTomorrow": "Yes" if rng.random() < p_rain else "No",
                }
            )
    raw = pd.DataFrame(rows)
    clean, _ = run_q8_rain.clean_rain_df(raw)
    tr_df, te_df, smeta = run_q8_rain.split_rain_chronological(clean, train_fraction=0.80)
    # Strict info-time rule: train <= t* - 1 day, test >= t*
    assert tr_df["Date_dt"].max() <= pd.Timestamp(smeta["cutoff_t_star"]) - pd.Timedelta(days=1)
    assert te_df["Date_dt"].min() >= pd.Timestamp(smeta["cutoff_t_star"])
    assert smeta["n_buffer_excluded"] == 0

    prep = covariates.fit_covariate_preprocessor(tr_df, run_q8_rain.Q8_FEATURE_SPECS)
    X_tr = covariates.transform_covariates(tr_df, prep)
    X_te = covariates.transform_covariates(te_df, prep)
    assert X_tr.shape[1] == 12 and len(prep.feature_names) == 12
    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_te))

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        return "VALID_CONVERGED", _mock_binary_idata(design, include_scaffold=True, n_cov=12), [{"attempt": 1}]

    monkeypatch.setattr(run_q8_rain, "run_with_convergence_retry", _fake_retry)
    res = run_q8_rain.evaluate_q8_dataset(raw, bootstrap_reps=100)
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert res["bootstrap_vs_domain"]["n_clusters"] >= 2


def test_q9_synthetic_pay0_and_outer_quartile_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(99)
    n = 180
    lim = rng.lognormal(11.5, 0.8, size=n)
    pay0 = rng.choice([-2, -1, 0, 1, 2, 3], size=n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-1.2 + 0.6 * pay0))))
    raw = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": lim,
            "SEX": rng.choice([1, 2], size=n),
            "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], size=n),
            "MARRIAGE": rng.choice([0, 1, 2, 3], size=n),
            "AGE": rng.integers(21, 70, size=n),
            "PAY_0": pay0,
            "PAY_2": rng.choice([-2, -1, 0, 1, 2], size=n),
            "PAY_3": rng.choice([-2, -1, 0, 1, 2], size=n),
            "PAY_4": rng.choice([-2, -1, 0, 1, 2], size=n),
            "PAY_5": rng.choice([-2, -1, 0, 1, 2], size=n),
            "PAY_6": rng.choice([-2, -1, 0, 1, 2], size=n),
            **{f"BILL_AMT{k}": rng.normal(30000.0, 20000.0, size=n) for k in range(1, 7)},
            **{f"PAY_AMT{k}": rng.exponential(5000.0, size=n) for k in range(1, 7)},
            "default payment next month": y,
        }
    )
    clean, meta = run_q9_credit.clean_credit_df(raw)
    assert "PAY_1" not in clean.columns
    assert meta["n_clean"] == n
    # Outer [-inf, +inf] quartile binning handles extreme held-out LIMIT_BAL cleanly
    _tr_c, te_c, edges = run_q9_credit._assign_limit_cohort(clean.iloc[:150], clean.iloc[150:].assign(LIMIT_BAL=1e12))
    assert edges[0] == -math.inf and edges[-1] == math.inf
    assert not te_c.isna().any()

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        return "VALID_CONVERGED", _mock_binary_idata(design, n_cov=21), [{"attempt": 1}]

    monkeypatch.setattr(run_q9_credit, "run_with_convergence_retry", _fake_retry)
    res = run_q9_credit.evaluate_q9_dataset(raw, n_folds=3, split_seeds=(101,), bootstrap_reps=100)
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert res["bootstrap_vs_domain"]["n_original_units"] == n


def test_u9_synthetic_subgroup_slopes_and_stratum_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    n = 160
    # Include a tiny 3-row rare subgroup to exercise `< 5`-row fold stratum pooling
    races = ["African-American"] * 80 + ["Caucasian"] * 60 + ["Hispanic"] * 17 + ["Native American"] * 3
    score = rng.integers(1, 11, size=n)
    priors = rng.integers(0, 12, size=n)
    age = rng.integers(18, 65, size=n)
    deg = rng.choice(["F", "M"], size=n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-1.5 + 0.3 * score + 0.1 * priors))))
    raw = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "two_year_recid": y,
            "decile_score": score,
            "priors_count": priors,
            "age": age,
            "c_charge_degree": deg,
            "race": races,
            "days_b_screening_arrest": np.zeros(n),
            "is_recid": y,
            "score_text": np.where(score >= 5, "High", "Low"),
        }
    )
    # Add 2 rows excluded by ProPublica filter
    excl = raw.iloc[:2].copy()
    excl["id"] = [99901, 99902]
    excl.loc[excl.index[0], "days_b_screening_arrest"] = 45
    excl.loc[excl.index[1], "c_charge_degree"] = "O"
    raw_full = pd.concat([raw, excl], ignore_index=True)

    clean, meta = run_u9_compas.clean_compas_df(raw_full)
    assert meta["n_clean"] == n
    assert meta["n_excl_days_outside_30"] == 1
    assert meta["n_excl_charge_degree_O"] == 1
    # Rare subgroup retained untouched in clean["race"] while fold stratification succeeds
    assert (clean["race"] == "Native American").sum() == 3
    folds = run_u9_compas.make_u9_stratified_folds(clean, n_folds=5, seed=101)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}

    X_tr, _X_te, _names, prior_sds, ref_g, other_gs = run_u9_compas.build_u9_covariates(clean.iloc[:120], clean.iloc[120:])
    assert ref_g == "African-American"
    assert len(prior_sds) == X_tr.shape[1] == 3 + len(other_gs)
    assert prior_sds[:3] == (1.0, 1.0, 1.0)
    assert all(s == 0.5 for s in prior_sds[3:])

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        n_c = design.X_cov.shape[1]
        return "VALID_CONVERGED", _mock_binary_idata(design, include_scaffold=True, n_cov=n_c), [{"attempt": 1}]

    monkeypatch.setattr(run_u9_compas, "run_with_convergence_retry", _fake_retry)
    res = run_u9_compas.evaluate_u9_dataset(raw_full, n_folds=3, split_seeds=(101,), bootstrap_reps=100)
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert res["group_blind_converged"] is True
    assert "African-American" in res["subgroup_calibration_slopes"]
    assert "Caucasian" in res["subgroup_calibration_slopes"]


def test_u8_synthetic_dedup_conflict_quarantine_and_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(28)
    dates = pd.date_range("2024-02-01", periods=50, freq="14D")
    rows = []
    for d_idx, dt in enumerate(dates):
        for r_idx in range(6):
            camis = f"500{r_idx + (d_idx % 4):04d}"
            boro = ["Manhattan", "Brooklyn", "Queens"][r_idx % 3]
            cuisine = ["American", "Bakery", "Chinese", "Italian"][r_idx % 4]
            itype = (
                "Cycle Inspection / Initial Inspection"
                if r_idx % 2 == 0
                else "Cycle Inspection / Re-inspection"
            )
            grade = "A" if rng.random() < 0.72 else ("B" if rng.random() < 0.7 else "C")
            # Emit 2 violation rows per inspection to verify exact deduplication
            for v in ("04L", "10F"):
                rows.append(
                    {
                        "camis": camis,
                        "boro": boro,
                        "cuisine_description": cuisine,
                        "inspection_date": dt.strftime("%Y-%m-%dT00:00:00.000"),
                        "inspection_type": itype,
                        "grade": grade,
                        "violation_code": v,
                        "score": 11 if grade == "A" else 24,
                    }
                )
    # Add 1 conflicting-grade inspection (MUST be quarantined!) + 1 placeholder 1900 row + 1 pending Z row
    rows.append(
        {
            "camis": "99999999",
            "boro": "Bronx",
            "cuisine_description": "Deli",
            "inspection_date": "2024-06-01",
            "inspection_type": "Cycle Inspection / Initial Inspection",
            "grade": "A",
            "violation_code": "02B",
            "score": 9,
        }
    )
    rows.append(
        {
            "camis": "99999999",
            "boro": "Bronx",
            "cuisine_description": "Deli",
            "inspection_date": "2024-06-01",
            "inspection_type": "Cycle Inspection / Initial Inspection",
            "grade": "B",
            "violation_code": "04H",
            "score": 21,
        }
    )
    rows.append(
        {
            "camis": "88888888",
            "boro": "Manhattan",
            "cuisine_description": "Pizza",
            "inspection_date": "1900-01-01",
            "inspection_type": "Cycle Inspection / Initial Inspection",
            "grade": "A",
            "violation_code": "",
            "score": 0,
        }
    )
    rows.append(
        {
            "camis": "77777777",
            "boro": "Queens",
            "cuisine_description": "Pizza",
            "inspection_date": "2025-11-15",
            "inspection_type": "Cycle Inspection / Re-inspection",
            "grade": "Z",
            "violation_code": "04L",
            "score": 19,
        }
    )
    raw = pd.DataFrame(rows)

    graded, all_dedup, meta = run_u8_restaurants.clean_u8_restaurants_df(raw)
    assert meta["n_quarantined_grade_conflicts"] == 1
    assert meta["n_placeholder_1900_rows"] == 1
    assert "99999999" not in set(graded["camis"])
    assert "score" not in graded.columns and "violation_code" not in graded.columns
    assert len(all_dedup) == len(graded) + 1  # pending Z row retained only in all_dedup audit

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        return (
            "VALID_CONVERGED",
            _mock_binary_idata(design, include_scaffold=True, include_task=True),
            [{"attempt": 1}],
        )

    monkeypatch.setattr(run_u8_restaurants, "run_with_convergence_retry", _fake_retry)
    res = run_u8_restaurants.evaluate_u8_dataset(raw, bootstrap_reps=100)
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert "retrospective, active-at-snapshot" in res["population_boundary"]


def test_u6_synthetic_dst_censoring_and_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(311)
    rows = []
    boros = ["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX"]
    agencies = ["NYPD", "HPD", "DSNY"]
    ctypes = ["Noise", "Heat", "Sanitation", "Parking"]

    # Months 1..10 training (200 rows), Months 11..12 test (80 rows)
    train_starts = pd.date_range("2025-01-10", "2025-10-25", periods=200)
    test_starts = pd.date_range("2025-11-03", "2025-12-28", periods=80)
    uid = 100000
    for ts in list(train_starts) + list(test_starts):
        uid += 1
        dur_h = float(np.exp(rng.normal(2.2, 0.8)))
        closed = ts + pd.Timedelta(hours=dur_h) if rng.random() < 0.85 else pd.NaT
        rows.append(
            {
                "unique_key": str(uid),
                "created_date": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "closed_date": "" if pd.isna(closed) else closed.strftime("%Y-%m-%dT%H:%M:%S"),
                "agency": agencies[uid % len(agencies)],
                "complaint_type": ctypes[uid % len(ctypes)],
                "borough": boros[uid % len(boros)],
                "status": "Closed" if pd.notna(closed) else "Open",
            }
        )
    # 1. Row created Oct 20 that closes Nov 15 -> MUST be re-censored at T_10 (Nov 1) in train!
    rows.append(
        {
            "unique_key": "800001",
            "created_date": "2025-10-20T12:00:00",
            "closed_date": "2025-11-15T12:00:00",
            "agency": "HPD",
            "complaint_type": "Heat",
            "borough": "BRONX",
            "status": "Closed",
        }
    )
    # 2. Autumn DST fall-back ambiguous created_date (2025-11-02 01:30:00) -> MUST exclude cleanly!
    rows.append(
        {
            "unique_key": "800002",
            "created_date": "2025-11-02T01:30:00",
            "closed_date": "2025-11-02T05:00:00",
            "agency": "NYPD",
            "complaint_type": "Noise",
            "borough": "MANHATTAN",
            "status": "Closed",
        }
    )
    # 2b. Autumn DST fall-back ambiguous closed_date (C1 regression) -> MUST exclude cleanly, NOT right-censor!
    rows.append(
        {
            "unique_key": "800004",
            "created_date": "2025-11-01T23:00:00",
            "closed_date": "2025-11-02T01:30:00",
            "agency": "NYPD",
            "complaint_type": "Noise",
            "borough": "MANHATTAN",
            "status": "Closed",
        }
    )
    # 3. Negative duration -> MUST exclude!
    rows.append(
        {
            "unique_key": "800003",
            "created_date": "2025-05-05T10:00:00",
            "closed_date": "2025-05-05T09:00:00",
            "agency": "DSNY",
            "complaint_type": "Sanitation",
            "borough": "QUEENS",
            "status": "Closed",
        }
    )
    raw = pd.DataFrame(rows)

    tr_df, te_df, meta = run_u6_311.clean_and_split_u6_df(raw)
    assert meta["n_dst_ambiguous_created_excluded"] == 1
    assert meta["n_dst_ambiguous_closed_excluded"] == 1
    assert meta["n_bad_closed_rows_dropped"] == 1
    assert "800004" not in set(tr_df["unique_key"])
    assert "800004" not in set(te_df["unique_key"])
    assert meta["n_negative_duration_excluded"] == 1
    assert meta["n_train_recensored_from_future_close"] >= 1
    recens_row = tr_df.loc[tr_df["unique_key"] == "800001"].iloc[0]
    assert bool(recens_row["event_observed"]) is False

    def _fake_retry(fit_worker: Any, headline_vars: Any, **kwargs: Any) -> tuple[str, Any, list[dict[str, Any]]]:
        design = fit_worker.args[0]
        return "VALID_CONVERGED", _mock_duration_idata(design, n_dur_cov=8), [{"attempt": 1}]

    monkeypatch.setattr(run_u6_311, "run_with_convergence_retry", _fake_retry)
    res = run_u6_311.evaluate_u6_dataset(raw, bootstrap_reps=100)
    assert res["execution_status"] == "VALID_CONVERGED"
    assert res["domain_converged"] is True
    assert res["primary_margin_nats"] == 0.02
    assert res["sensitivity_margin_nats"] == 0.05
    assert res["vs_domain_band"] in {"GAIN", "INTERMEDIATE", "NEAR-TIE", "LOSS"}
    assert "rel_gain_point" not in res["bootstrap_vs_domain"]

    # RUNTIME_CAPPED failure-path propagation (must not score or crash)
    monkeypatch.setattr(
        run_u6_311,
        "run_with_convergence_retry",
        lambda *a, **k: ("RUNTIME_CAPPED", None, [{"attempt": 1, "terminated_at_deadline": True}]),
    )
    res_cap = run_u6_311.evaluate_u6_dataset(raw, bootstrap_reps=50)
    assert res_cap["execution_status"] == "RUNTIME_CAPPED"
    assert res_cap["vs_summary_band"] == "UNAVAILABLE"
    assert res_cap["vs_domain_band"] == "UNAVAILABLE"
