"""Unit tests for MIDAS-Eval schema, design auditing, simulation, and Track B WDM density."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from midas_eval.design import audit_design_overlap, build_agent_design
from midas_eval.models.agent_midas import (
    AgentMidasConfig,
    build_agent_midas_model,
    compute_naive_baselines,
)
from midas_eval.models.human_ai_wdm import (
    WdmTrialParameters,
    pytensor_wiener_fpt_logpdf,
    wiener_fpt_logpdf,
)
from midas_eval.schema import load_metr_runs_jsonl, validate_agent_trials
from midas_eval.simulate import simulate_agent_study


def test_metr_jsonl_loader_parses_censoring_and_fatal_errors(tmp_path: Path) -> None:
    sample_lines = [
        {
            "task_id": "fam1/t1",
            "task_family": "fam1",
            "run_id": "r1",
            "alias": "Model A",
            "model": "model_a",
            "score_binarized": 1,
            "human_minutes": 120.0,
            "task_source": "HCAST",
            "time_limit": 3600.0,
            "started_at": 1_000_000.0,
            "completed_at": 2_000_000.0,  # 1000s < 3600s -> uncensored
            "tokens_count": 250_000.0,
            "scaffold": "react",
            "fatal_error_from": None,
        },
        {
            "task_id": "fam1/t2",
            "task_family": "fam1",
            "run_id": "r2",
            "alias": "Model A",
            "model": "model_a",
            "score_binarized": 0,
            "human_minutes": 480.0,
            "task_source": "HCAST",
            "time_limit": 3600.0,
            "started_at": 1_000_000.0,
            "completed_at": 4_600_000.0,  # 3600s == time_limit -> right-censored
            "tokens_count": 900_000.0,
            "scaffold": "react",
            "fatal_error_from": None,
        },
        {
            "task_id": "fam1/t2",
            "task_family": "fam1",
            "run_id": "r3",
            "alias": "Model B",
            "model": "model_b",
            "score_binarized": 0,
            "human_minutes": 480.0,
            "task_source": "HCAST",
            "time_limit": 3600.0,
            "started_at": 1_000_000.0,
            "completed_at": 1_500_000.0,
            "tokens_count": 500_000.0,
            "scaffold": "react",
            "fatal_error_from": "usageLimits",
        },
        {
            "task_id": "fam1/t2",
            "task_family": "fam1",
            "run_id": "r4",
            "alias": "Model B",
            "model": "model_b",
            "score_binarized": 0,
            "human_minutes": 480.0,
            "task_source": "HCAST",
            "time_limit": 3600.0,
            "started_at": 1_000_000.0,
            "completed_at": 1_100_000.0,
            "tokens_count": 10_000.0,
            "scaffold": "react",
            "fatal_error_from": "serverOrTask",
        },
    ]
    jsonl_path = tmp_path / "runs.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(x) for x in sample_lines), encoding="utf-8")

    df_all = load_metr_runs_jsonl(jsonl_path, drop_fatal_errors=False)
    assert len(df_all) == 4
    assert bool(df_all.loc[0, "is_right_censored"]) is False
    assert bool(df_all.loc[1, "is_right_censored"]) is True
    # usageLimits is treated as valid outcome + right-censored compute, not an infra error
    assert bool(df_all.loc[2, "is_right_censored"]) is True
    assert pd.isna(df_all.loc[2, "fatal_error_from"])
    # serverOrTask remains flagged as an infrastructure error
    assert df_all["fatal_error_from"].notna().sum() == 1

    df_clean = load_metr_runs_jsonl(jsonl_path, drop_fatal_errors=True)
    assert len(df_clean) == 3


def test_design_audit_detects_disconnected_model_suite_components() -> None:
    df = pd.DataFrame(
        {
            "model": ["M1", "M1", "M2", "M2"],
            "scaffold": ["S1", "S1", "S1", "S1"],
            "suite": ["SuiteA", "SuiteA", "SuiteB", "SuiteB"],
            "task_family": ["F1", "F1", "F2", "F2"],
            "task_id": ["T1", "T2", "T3", "T4"],
            "human_minutes": [10.0, 20.0, 15.0, 30.0],
            "score_binarized": [1, 0, 1, 0],
            "compute_value": [1000.0, 2000.0, 1500.0, 2500.0],
        }
    )
    audit = audit_design_overlap(df)
    assert audit.model_suite_connected is False
    assert audit.model_scaffold_connected is True
    assert any("DISCONNECTED" in w for w in audit.warnings)


def test_simulator_and_pymc_model_graph_construction() -> None:
    sim = simulate_agent_study(
        seed=42,
        n_models=4,
        n_suites=2,
        n_scaffolds=2,
        n_families_per_suite=2,
        n_tasks_per_family=3,
        n_replicates=2,
    )
    design = build_agent_design(sim.trials)
    assert design.audit.model_suite_connected is True
    assert design.audit.n_right_censored > 0

    baselines = compute_naive_baselines(design)
    assert len(baselines) == 4
    assert (baselines["unpooled_h50_minutes"] > 0).all()

    pytest.importorskip("pymc")
    model = build_agent_midas_model(design, config=AgentMidasConfig())
    # Verify initial logp evaluates cleanly and finitely
    init_logp = model.point_logps()
    assert all(np.isfinite(val) for val in init_logp.values())


def test_track_b_wiener_density_integrates_to_one() -> None:
    """Verify Navarro-Fuss Wiener density sums to ~1 across upper + lower boundaries."""
    params = WdmTrialParameters(alpha=1.2, beta=0.58, tau=0.25, delta_signal=0.8, lambda_advice=0.35)
    drift = params.effective_drift(stimulus_sign=1, advice_sign=1)
    assert np.isclose(drift, 1.15)

    dt = 0.005
    grid = np.arange(params.tau + dt, 6.0, dt)
    p_upper = np.sum([np.exp(wiener_fpt_logpdf(t, True, params.alpha, params.beta, params.tau, drift)) for t in grid]) * dt
    p_lower = np.sum([np.exp(wiener_fpt_logpdf(t, False, params.alpha, params.beta, params.tau, drift)) for t in grid]) * dt
    assert 0.985 <= (p_upper + p_lower) <= 1.015
    assert p_upper > p_lower


def test_validate_agent_trials_rejects_nonpositive_human_minutes() -> None:
    bad = pd.DataFrame(
        {
            "model": ["M1"],
            "scaffold": ["S1"],
            "suite": ["E1"],
            "task_family": ["F1"],
            "task_id": ["T1"],
            "human_minutes": [0.0],
            "score_binarized": [1],
        }
    )
    with pytest.raises(ValueError, match="human_minutes"):
        validate_agent_trials(bad)


def test_pytensor_wiener_matches_scalar_navarro_fuss_and_has_finite_grad() -> None:
    pytensor = pytest.importorskip("pytensor")
    pt = pytest.importorskip("pytensor.tensor")

    rts = np.array([0.36, 0.45, 0.62, 0.95, 1.45, 2.30], dtype=np.float64)
    resps = np.array([True, False, True, False, True, False], dtype=bool)
    alpha_val = 1.25
    beta_val = 0.62
    tau_val = 0.28
    delta_val = 0.85

    ref = np.array(
        [wiener_fpt_logpdf(rt, bool(r), alpha_val, beta_val, tau_val, delta_val) for rt, r in zip(rts, resps, strict=True)]
    )

    a_sym = pt.dscalar("a")
    b_sym = pt.dscalar("b")
    t_sym = pt.dscalar("t")
    d_sym = pt.dscalar("d")
    lp = pytensor_wiener_fpt_logpdf(
        rt=rts,
        response_upper=resps,
        alpha=pt.full(len(rts), a_sym),
        beta=pt.full(len(rts), b_sym),
        tau=pt.full(len(rts), t_sym),
        delta=pt.full(len(rts), d_sym),
    )
    grads = pt.grad(pt.sum(lp), [a_sym, b_sym, t_sym, d_sym])
    fn = pytensor.function([a_sym, b_sym, t_sym, d_sym], [lp, *grads])
    vals, ga, gb, gt, gd = fn(alpha_val, beta_val, tau_val, delta_val)

    assert np.allclose(vals, ref, atol=1e-9, rtol=1e-9)
    assert all(np.isfinite(float(g)) for g in (ga, gb, gt, gd))


def test_binomial_aggregation_preserves_exact_logp_differences() -> None:
    pytest.importorskip("pymc")
    sim = simulate_agent_study(
        seed=7,
        n_models=3,
        n_suites=2,
        n_scaffolds=2,
        n_families_per_suite=2,
        n_tasks_per_family=2,
        n_replicates=3,
    )
    design = build_agent_design(sim.trials)
    m_bern = build_agent_midas_model(
        design,
        config=AgentMidasConfig(include_compute_submodel=False, use_binomial_aggregation=False),
    )
    m_bin = build_agent_midas_model(
        design,
        config=AgentMidasConfig(include_compute_submodel=False, use_binomial_aggregation=True),
    )

    ip1 = m_bern.initial_point()
    ip2 = {k: v + 0.15 for k, v in ip1.items()}
    diff_bern = float(m_bern.compile_logp()(ip2) - m_bern.compile_logp()(ip1))
    diff_bin = float(m_bin.compile_logp()(ip2) - m_bin.compile_logp()(ip1))
    assert np.isclose(diff_bern, diff_bin, atol=1e-7)


def test_fast_numba_wiener_op_matches_adaptive_logp_and_fd_gradients() -> None:
    pytest.importorskip("numba")
    from midas_eval.models.fast_wiener_op import _wiener_uq_logp_and_grads_numba

    a = np.array([1.25, 1.55])
    b = np.array([0.58, 0.42])
    tau = np.array([0.22, 0.19])
    d = np.array([0.95, -0.65])
    rts = np.array([0.31, 0.48, 0.85, 1.45, 0.29, 0.72, 1.25, 1.90])
    resp = np.array([True, False, True, False, False, True, False, True])
    uqi = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)

    lp, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(a, b, tau, d, rts, resp, uqi)
    ref_lp = sum(
        wiener_fpt_logpdf(rts[i], bool(resp[i]), a[uqi[i]], b[uqi[i]], tau[uqi[i]], d[uqi[i]])
        for i in range(len(rts))
    )
    assert np.isclose(lp, ref_lp, atol=1e-12)

    eps = 1e-6
    for idx_arg, (arr, g_ana) in enumerate([(a, ga), (b, gb), (tau, gt), (d, gd)]):
        g_fd = np.zeros_like(arr)
        for j in range(len(arr)):
            args_p = [a.copy(), b.copy(), tau.copy(), d.copy()]
            args_m = [a.copy(), b.copy(), tau.copy(), d.copy()]
            args_p[idx_arg][j] += eps
            args_m[idx_arg][j] -= eps
            lp_p = _wiener_uq_logp_and_grads_numba(*args_p, rts, resp, uqi)[0]
            lp_m = _wiener_uq_logp_and_grads_numba(*args_m, rts, resp, uqi)[0]
            g_fd[j] = (lp_p - lp_m) / (2.0 * eps)
        assert np.allclose(g_ana, g_fd, atol=1e-7)


def test_inspect_ai_eval_zip_adapter_parses_limits_tokens_and_errors(tmp_path: Path) -> None:
    import zipfile

    from midas_eval.adapters import load_inspect_eval_logs

    eval_zip = tmp_path / "run_demo.eval"
    header = {
        "eval": {
            "run_id": "inspect_run_01",
            "task": "cyber_eval",
            "model": "anthropic/claude-opus-4-6",
            "config": {"working_limit": 600, "token_limit": 100000},
        },
        "plan": {"steps": [{"solver": "system_message"}, {"solver": "react"}]},
    }
    samples = {
        "samples/1_epoch_1.json": {
            "id": "web/sqli_01",
            "epoch": 1,
            "scores": {"match": {"value": "C"}},
            "model_usage": {"anthropic/claude-opus-4-6": {"input_tokens": 12000, "output_tokens": 3000}},
            "working_time": 120.5,
            "metadata": {"human_minutes": 45.0, "task_family": "web_sec"},
        },
        "samples/2_epoch_1.json": {
            "id": "crypto/spn_02",
            "epoch": 1,
            "scores": {"match": {"value": "I"}},
            "model_usage": {"anthropic/claude-opus-4-6": {"total_tokens": 99500}},
            "working_time": 595.0,
            "limit": {"type": "token", "limit": 100000},
            "metadata": {"human_minutes": 180.0, "task_family": "crypto"},
        },
        "samples/3_epoch_1.json": {
            "id": "crypto/spn_03",
            "epoch": 1,
            "scores": {},
            "error": {"message": "Docker sandbox timeout"},
            "model_usage": {},
            "metadata": {"human_minutes": 120.0, "task_family": "crypto"},
        },
    }
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr("header.json", json.dumps(header))
        for member, payload in samples.items():
            zf.writestr(member, json.dumps(payload))

    df_all = load_inspect_eval_logs(tmp_path, drop_fatal_errors=False)
    assert len(df_all) == 3
    assert set(df_all["scaffold"]) == {"system_message,react"}
    assert set(df_all["suite"]) == {"cyber_eval"}
    assert int(df_all.loc[df_all["task_id"] == "web/sqli_01", "score_binarized"].iloc[0]) == 1
    assert bool(df_all.loc[df_all["task_id"] == "crypto/spn_02", "is_right_censored"].iloc[0]) is True
    assert df_all["fatal_error_from"].notna().sum() == 1

    df_clean = load_inspect_eval_logs(tmp_path, drop_fatal_errors=True)
    assert len(df_clean) == 2


def test_wiener_fpt_public_api_compress_and_model_logp() -> None:
    pm = pytest.importorskip("pymc")
    pt = pytest.importorskip("pytensor.tensor")
    from midas_eval.models.wiener_fpt import add_wiener_fpt_likelihood, compress_wiener_design

    df = pd.DataFrame(
        {
            "participant": [0, 0, 0, 1, 1, 1],
            "cond": [0, 0, 1, 0, 1, 1],
            "rt": [0.42, 0.55, 0.48, 0.61, 0.50, 0.72],
            "response_upper": [True, False, True, True, False, True],
        }
    )
    uq = compress_wiener_design(df, ["participant", "cond"])
    assert uq.n_uq == 4
    assert uq.compression_ratio == pytest.approx(1.5)

    with pm.Model() as m:
        a = pt.exp(pt.full(uq.n_uq, pm.Normal("mu_a", 0.2, 0.5)))
        b = pm.math.sigmoid(pt.full(uq.n_uq, pm.Normal("mu_b", 0.0, 0.5)))
        t = 0.04 + (0.95 * uq.min_rt_uq - 0.04) * pm.math.sigmoid(pt.full(uq.n_uq, pm.Normal("mu_t", 0.0, 0.5)))
        d = pt.full(uq.n_uq, pm.Normal("mu_d", 0.5, 0.5))
        add_wiener_fpt_likelihood("lik", alpha_uq=a, beta_uq=b, tau_uq=t, delta_uq=d, design=uq)
    assert all(np.isfinite(val) for val in m.point_logps().values())


def test_judge_bt_midas_style_features_and_graph() -> None:
    pytest.importorskip("pymc")
    from midas_eval.models.judge_bt_midas import (
        build_judge_bt_midas_model,
        build_pairwise_design,
        extract_style_features,
    )

    n_chars, fmt = extract_style_features("# Title\n- item 1\n- **bold**\n```python\nx=1\n```")
    assert n_chars > 20 and fmt > 1.0

    df = pd.DataFrame(
        {
            "model_a": ["gpt-4", "claude", "gpt-4", "llama"],
            "model_b": ["claude", "llama", "llama", "gpt-4"],
            "y_a_wins": [1, 1, 1, 0],
            "judge_group": ["gpt4_judge", "human", "gpt4_judge", "gpt4_judge"],
            "len_a": [500, 400, 600, 300],
            "len_b": [350, 420, 280, 520],
            "fmt_a": [1.5, 1.0, 2.0, 0.5],
            "fmt_b": [0.8, 1.1, 0.4, 1.8],
        }
    )
    des = build_pairwise_design(df, self_pref_map={"gpt4_judge": {"gpt-4"}})
    assert list(des.self_pref_sign) == [1.0, 0.0, 1.0, -1.0]
    m = build_judge_bt_midas_model(des, include_self_preference=True)
    assert all(np.isfinite(val) for val in m.point_logps().values())


def test_unified_manifold_model_graph_construction() -> None:
    pytest.importorskip("pymc")
    from midas_eval.models.unified_manifold import (
        build_unified_manifold_model,
        prepare_unified_manifold_data,
    )

    metr_sim = simulate_agent_study(
        seed=11, n_models=4, n_suites=2, n_scaffolds=1, n_families_per_suite=2, n_tasks_per_family=2, n_replicates=2
    ).trials
    swe_df = pd.DataFrame(
        {
            "model": ["agent_A", "agent_A", "agent_B", "agent_B", "agent_E", "agent_E"],
            "scaffold": ["s1", "s2", "s1", "s2", "s1", "s2"],
            "suite": ["SWE"] * 6,
            "task_family": ["repo1", "repo2", "repo1", "repo2", "repo1", "repo2"],
            "task_id": ["i1", "i2", "i1", "i2", "i1", "i2"],
            "human_minutes": [60.0] * 6,
            "score_binarized": [0, 1, 1, 1, 1, 0],
        }
    )
    uni = prepare_unified_manifold_data(metr_sim, swe_df)
    assert len(uni.models) == 5
    m = build_unified_manifold_model(uni)
    assert all(np.isfinite(val) for val in m.point_logps().values())


def test_lm_eval_harness_adapter_contract_a(tmp_path: Path) -> None:
    from midas_eval.adapters import load_lm_eval_samples_jsonl

    # EleutherAI lm-evaluation-harness `--log_samples` JSONL adapter
    lm_path = tmp_path / "samples_gpqa_diamond_2026-01-01T00-00-00.jsonl"
    lm_lines = [
        json.dumps({"doc_id": 0, "acc": 1.0}),
        json.dumps({"doc_id": 1, "acc": 0.0}),
        json.dumps({"doc_id": 2, "metrics": {"exact_match": 1}}),
    ]
    lm_path.write_text("\n".join(lm_lines), encoding="utf-8")
    lm_df = load_lm_eval_samples_jsonl(lm_path, model_name="GPT-5.2")
    assert len(lm_df) == 3
    assert set(lm_df["task_family"]) == {"gpqa_diamond"}
    assert list(lm_df["score_binarized"]) == [1, 0, 1]
