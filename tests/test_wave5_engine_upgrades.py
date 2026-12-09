"""Unit tests for DAIRA-20 Wave 5 / v0.3 engine robustness upgrades."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model
from midas_eval.models.continuous_ordinal_midas import (
    build_categorical_outcome_midas_model,
    build_continuous_design,
    build_continuous_midas_model,
    build_ordinal_design,
    build_ordinal_midas_model,
    fit_continuous_midas,
    fit_ordinal_midas,
    predict_continuous_midas_lpd,
    predict_ordinal_midas_probs,
)
from midas_eval.models.judge_bt_midas import build_judge_bt_midas_model, build_pairwise_design
from midas_eval.models.unified_manifold import (
    build_multi_context_pairwise_design,
    build_multi_context_pairwise_manifold_model,
    fit_multi_context_pairwise_manifold,
    predict_multi_context_pairwise_draws,
)


def test_agent_midas_zero_sum_parameterization_and_backwards_compat() -> None:
    """Default config matches legacy non-centered graph; zero_sum modes compile cleanly."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "model": np.repeat(["L", "M", "H"], 20),
            "scaffold": "s",
            "suite": "st",
            "task_family": "f",
            "task_id": "t",
            "human_minutes": 1.0,
            "score_binarized": rng.integers(0, 2, size=60),
        }
    )
    X = rng.normal(size=(60, 2))
    des = build_agent_design(df, X_cov=X, cov_names=("x1", "x2"))

    for mode in ("non_centered", "zero_sum_non_centered", "centered", "zero_sum_centered"):
        cfg = AgentMidasConfig(
            include_compute_submodel=False,
            couple_model_effects=False,
            include_model_horizon_slopes=False,
            include_scaffold_effects=False,
            include_suite_effects=False,
            include_task_family_effects=False,
            include_task_effects=False,
            include_covariates=True,
            model_effect_parameterization=mode,
            sigma_theta_prior_sd=0.5,
        )
        m = build_agent_midas_model(des, config=cfg)
        pt_val = m.initial_point()
        lp = float(m.compile_logp()(pt_val))
        assert np.isfinite(lp), f"Non-finite logp for mode={mode}"
        assert "theta" in m.named_vars

    with pytest.raises(ValueError, match="model_effect_parameterization"):
        build_agent_midas_model(des, config=AgentMidasConfig(model_effect_parameterization="bogus"))


def test_judge_bt_component_zero_sum_disconnected_components() -> None:
    """component_zero_sum creates independent ZeroSumNormal blocks per disconnected component."""
    df = pd.DataFrame(
        {
            "model_a": ["2016::A", "2016::B", "2016::A", "2017::X", "2017::Y", "2017::X"],
            "model_b": ["2016::B", "2016::C", "2016::C", "2017::Y", "2017::Z", "2017::Z"],
            "judge_group": ["J", "T", "J", "T", "J", "T"],
            "y_a_wins": [1, 0, 1, 0, 1, 0],
        }
    )
    des = build_pairwise_design(df, judge_col="judge_group", require_style_cols=False)
    m_comp = build_judge_bt_midas_model(
        des,
        include_style_covariates=False,
        include_position_bias=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=True,
        component_zero_sum=True,
        theta_parameterization="centered",
    )
    assert "theta_comp_0" in m_comp.named_vars
    assert "theta_comp_1" in m_comp.named_vars
    lp = float(m_comp.compile_logp()(m_comp.initial_point()))
    assert np.isfinite(lp)


def test_multi_context_3d_lkj_pairwise_manifold_fit_and_predict() -> None:
    """3-context LKJ-Cholesky pairwise manifold samples cleanly and predicts seen + unseen players."""
    rng = np.random.default_rng(7)
    players = [f"P{i}" for i in range(6)]
    ctxs = ["Clay", "Grass", "Hard"]
    rows = []
    for _ in range(90):
        a, b = rng.choice(players, size=2, replace=False)
        c = str(rng.choice(ctxs))
        rows.append({"model_a": a, "model_b": b, "context": c, "y_a_wins": int(a < b)})
    tr = pd.DataFrame(rows)
    des = build_multi_context_pairwise_design(tr, context_col="context")
    model = build_multi_context_pairwise_manifold_model(des, use_binomial_aggregation=True)
    assert np.isfinite(float(model.compile_logp()(model.initial_point())))

    _, idata = fit_multi_context_pairwise_manifold(des, draws=100, tune=100, chains=2, random_seed=7)
    # Exact zero-sum within every context column
    theta_draws = idata.posterior["theta"].to_numpy()
    assert np.max(np.abs(theta_draws.sum(axis=2))) < 1e-10

    te = pd.DataFrame(
        {
            "model_a": ["P0", "UNSEEN_PLAYER"],
            "model_b": ["P5", "P2"],
            "context": ["Hard", "Clay"],
        }
    )
    p_draws = predict_multi_context_pairwise_draws(idata, des, te, context_col="context", seed=7)
    assert p_draws.shape == (200, 2)
    assert np.all(np.isfinite(p_draws)) and np.all((p_draws > 0.0) & (p_draws < 1.0))


def test_continuous_logit_normal_and_ordinal_midas_fit_and_predict() -> None:
    """Verify ContinuousBoundedMidas (logit link) and OrdinalMidas end-to-end sampling & prediction."""
    rng = np.random.default_rng(11)
    # 1. Bounded (0, 1) Logit-Normal continuous matrix
    c_df = pd.DataFrame(
        {
            "entity": np.repeat(["M1", "M2", "M3", "M4"], 10),
            "item": np.tile([f"D{i}" for i in range(10)], 4),
            "y": np.clip(rng.beta(4.0, 2.0, size=40), 0.05, 0.95),
        }
    )
    des_c = build_continuous_design(c_df, link="logit", eps_clip=1e-3)
    m_c = build_continuous_midas_model(des_c, robust_student_t=True)
    assert np.isfinite(float(m_c.compile_logp()(m_c.initial_point())))
    _, id_c = fit_continuous_midas(des_c, robust_student_t=True, draws=100, tune=100, chains=2, random_seed=11)
    te_c = pd.DataFrame({"entity": ["M1", "M_NEW"], "item": ["D0", "D_NEW"], "y": [0.75, 0.60]})
    mean_lpd, lpd_obs, y_hat = predict_continuous_midas_lpd(id_c, des_c, te_c, seed=11)
    assert np.isfinite(mean_lpd) and len(lpd_obs) == 2 and np.all((y_hat > 0.0) & (y_hat < 1.0))

    # 2. Native Ordered Logistic
    levels = (1, 3, 5, 6, 8)
    o_df = pd.DataFrame(
        {
            "entity": np.repeat(["E1", "E2", "E3", "E4", "E5"], 8),
            "item": np.tile(["I1", "I2", "I3", "I4"], 10),
            "y_level": rng.choice(levels, size=40),
        }
    )
    des_o = build_ordinal_design(o_df, levels=levels)
    m_o = build_ordinal_midas_model(des_o)
    assert np.isfinite(float(m_o.compile_logp()(m_o.initial_point())))
    _, id_o = fit_ordinal_midas(des_o, draws=100, tune=100, chains=2, random_seed=11)
    te_o = pd.DataFrame({"entity": ["E1", "E_NEW"], "item": ["I1", "I_NEW"]})
    probs = predict_ordinal_midas_probs(id_o, des_o, te_o, seed=11)
    assert probs.shape == (2, len(levels))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-8)

    # 3. Competing-cause multinomial model compiles cleanly
    m_cat = build_categorical_outcome_midas_model(
        group_idx=np.repeat([0, 1, 2], 10),
        n_groups=3,
        X_cov=rng.normal(size=(30, 2)),
        y_cat=rng.integers(0, 4, size=30),
        n_classes=4,
    )
    assert np.isfinite(float(m_cat.compile_logp()(m_cat.initial_point())))
