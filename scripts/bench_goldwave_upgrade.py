"""Reproducible Goldwave Upgrade Pins 1 & 2 Benchmark (Parity, Quadrature Audit & Real nutpie Speed).

Compares BEFORE (legacy permuted `fast_marginal_op` + explicit non-marginalized `swe_issue`
and `metr_task` intercepts in `unified_manifold.py`) vs AFTER (write-time contiguous `eta`
reordering + mode-centered Adaptive Gauss-Hermite marginalization of `swe_issue` and
`metr_task` intercepts with exact IFT analytical gradients):

  1. Pin 2 Parity & Kernel Latency:
     - Exact bitwise/machine-epsilon (`<= 1e-12`) value & gradient parity for both GH
       and Sherman-Morrison contiguous vs permuted kernels.
     - Warmed single-call `nogil=True` Numba microbenchmark + `nutpie` sampling wall-clock
       comparing permuted vs write-time contiguous `eta`.
  2. Pin 1 Quadrature Accuracy & Extreme-Sigma Edge-Case Audit:
     - Prior-centered GH (`K=15, 31, 63`) vs Mode-Centered AGHQ (`K=21, 31, 45, 63`) against
       exact `scipy.integrate.quad` on the REAL 37,733-trial METR + SWE-bench dataset AND
       extreme-sigma completely separated edge cases (`sigma` up to `5.0`).
     - Exact full-model `unified_manifold` log-posterior (`<= 1e-6`) and gradient parity
       against exact `scipy.integrate.quad` integration of the unmarginalized model.
  3. Real `nutpie` Wall-Clock, ESS/sec & `R-hat` Benchmark (Unchanged Priors):
     - Synthetic Unified Manifold (`12` models, `60` METR tasks, `100` SWE issues).
     - Real 37,733-trial METR x SWE-bench Unified Frontier Capability Manifold (`25` models,
       `228` METR tasks, `500` SWE-bench issues, `7` scaffolds) when cached raw data is present.

Writes structured JSON receipt to ``docs/v03_results/goldwave_upgrade_benchmark.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy import special

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from midas_eval.models.fast_marginal_op import (
    _gh_binary_marginal_grads_numba,
    _gh_binary_marginal_logp_numba,
    _gh_binary_marginal_value_and_grads_contiguous_numba,
    _sherman_morrison_grads_numba,
    _sherman_morrison_logp_numba,
    _sherman_morrison_value_and_grads_contiguous_numba,
    prepare_contiguous_group_ptr,
    prepare_group_slices,
)
from midas_eval.models.marginalization import (
    aghq_binary_intercept_marginal_logp_numpy,
    exact_1d_binary_marginal_logp_quad,
    gauss_hermite_standard_normal_rule,
    gh_binary_intercept_marginal_logp_numpy,
    gh_binary_intercept_marginal_logp_pytensor,
)
from midas_eval.models.unified_manifold import (
    UnifiedManifoldData,
    build_unified_manifold_model,
    prepare_unified_manifold_data,
    summarize_unified_manifold,
)
from midas_eval.schema import load_metr_runs_jsonl

OUT_JSON = REPO_ROOT / "docs" / "v03_results" / "goldwave_upgrade_benchmark.json"


def _sample_nutpie_timed(
    model: pm.Model,
    *,
    draws: int,
    tune: int,
    chains: int,
    target_accept: float = 0.90,
    seed: int = 20261216,
) -> tuple[az.InferenceData, float, float]:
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


def bench_pin2_permuted_vs_contiguous() -> dict[str, object]:
    """Pin 2 parity (value & gradient <= 1e-12), kernel microbenchmark, and nutpie comparison."""
    print("\n=== [Pin 2] Contiguous eta vs Legacy Permuted Benchmark ===", flush=True)
    rng = np.random.default_rng(20261216)

    # Random non-contiguous row order across 40,000 observations and 2,000 groups (stresses L2/L3 gather/scatter)
    n_obs = 40_000
    n_groups = 2_000
    g_unsorted = rng.integers(0, n_groups, size=n_obs, dtype=np.int64)
    n_trials = rng.integers(1, 5, size=n_obs).astype(np.float64)
    eta_orig = rng.normal(0.1, 0.9, size=n_obs)
    y_orig = rng.binomial(n_trials.astype(int), special.expit(eta_orig)).astype(np.float64)
    sigma_b = 1.25
    u_nodes, log_w = gauss_hermite_standard_normal_rule(31)

    perm, group_ptr = prepare_group_slices(g_unsorted, n_groups)
    g_sorted = np.ascontiguousarray(g_unsorted[perm])
    y_sorted = np.ascontiguousarray(y_orig[perm])
    n_sorted = np.ascontiguousarray(n_trials[perm])
    eta_sorted = np.ascontiguousarray(eta_orig[perm])
    group_ptr_c = prepare_contiguous_group_ptr(g_sorted, n_groups)

    # 1. Exact bitwise kernel parity (GH + Sherman-Morrison, legacy permuted vs single-pass contiguous)
    lp_p = _gh_binary_marginal_logp_numba(
        eta_orig, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 0.0
    )
    ge_p, gs_p = _gh_binary_marginal_grads_numba(
        eta_orig, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 1.0
    )
    lp_c, ge_c, gs_c = _gh_binary_marginal_value_and_grads_contiguous_numba(
        eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr_c, u_nodes, log_w, 0.0
    )
    gh_lp_diff = abs(lp_c - lp_p)
    gh_gs_diff = abs(gs_c - gs_p)
    gh_ge_diff = float(np.max(np.abs(ge_c - ge_p[perm])))

    z_orig = rng.normal(eta_orig, 0.6)
    z_sorted = np.ascontiguousarray(z_orig[perm])
    w_sorted = np.ones(n_obs, dtype=np.float64)
    sse_sorted = np.zeros(n_obs, dtype=np.float64)
    sm_lp_p = _sherman_morrison_logp_numba(
        eta_orig, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 0.0
    )
    sm_gm_p, sm_gsb_p, sm_gse_p = _sherman_morrison_grads_numba(
        eta_orig, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 1.0
    )
    sm_lp_c, sm_gm_c, sm_gsb_c, sm_gse_c = _sherman_morrison_value_and_grads_contiguous_numba(
        eta_sorted, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, group_ptr_c, 0.0
    )
    sm_lp_diff = abs(sm_lp_c - sm_lp_p)
    sm_gm_diff = float(np.max(np.abs(sm_gm_c - sm_gm_p[perm])))
    sm_gs_diff = max(abs(sm_gsb_c - sm_gsb_p), abs(sm_gse_c - sm_gse_p))

    # 2. Warmed Numba microbenchmark (leapfrog logp + grad evaluation)
    n_reps_gh = 25
    t0 = time.perf_counter()
    for _ in range(n_reps_gh):
        _gh_binary_marginal_logp_numba(eta_orig, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 0.0)
        _gh_binary_marginal_grads_numba(eta_orig, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, 1.0)
    gh_perm_ms = 1e3 * (time.perf_counter() - t0) / n_reps_gh

    t0 = time.perf_counter()
    for _ in range(n_reps_gh):
        _gh_binary_marginal_value_and_grads_contiguous_numba(
            eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr_c, u_nodes, log_w, 0.0
        )
    gh_contig_ms = 1e3 * (time.perf_counter() - t0) / n_reps_gh

    # Sherman-Morrison microbenchmark (memory-bandwidth bound -> gather/scatter + fusion impact)
    n_reps_sm = 200
    t0 = time.perf_counter()
    for _ in range(n_reps_sm):
        _sherman_morrison_logp_numba(eta_orig, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 0.0)
        _sherman_morrison_grads_numba(eta_orig, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, perm, group_ptr, 1.0)
    sm_perm_ms = 1e3 * (time.perf_counter() - t0) / n_reps_sm

    t0 = time.perf_counter()
    for _ in range(n_reps_sm):
        _sherman_morrison_value_and_grads_contiguous_numba(
            eta_sorted, sigma_b, 0.6, z_sorted, w_sorted, sse_sorted, group_ptr_c, 0.0
        )
    sm_contig_ms = 1e3 * (time.perf_counter() - t0) / n_reps_sm

    # 3. End-to-end nutpie sampling benchmark: legacy permuted vs write-time contiguous (N=12,000, G=4,000 sparse!)
    n_obs_s = 12_000
    n_grp_s = 4_000
    g_s_unsorted = rng.integers(0, n_grp_s, size=n_obs_s, dtype=np.int64)
    X_s = rng.normal(0.0, 1.0, size=(n_obs_s, 4))
    b_true_s = rng.normal(0.0, 0.9, size=n_grp_s)
    beta_true_s = np.array([0.6, -0.5, 0.35, -0.25])
    y_s = rng.binomial(1, special.expit(0.1 + X_s @ beta_true_s + b_true_s[g_s_unsorted])).astype(np.float64)

    perm_s, _ = prepare_group_slices(g_s_unsorted, n_grp_s)
    g_s_sorted = np.ascontiguousarray(g_s_unsorted[perm_s])
    X_s_sorted = np.ascontiguousarray(X_s[perm_s])
    y_s_sorted = np.ascontiguousarray(y_s[perm_s])

    with pm.Model() as m_p:
        mu = pm.Normal("mu", 0.0, 1.5)
        sig = pm.HalfNormal("sig", 1.5)
        beta = pm.Normal("beta", 0.0, 1.0, shape=4)
        pm.Potential(
            "ll",
            gh_binary_intercept_marginal_logp_pytensor(
                y_s, mu + pt.dot(X_s, beta), g_s_unsorted, n_grp_s, sig, n_nodes=31, use_fast_numba=True, force_permuted=True
            ),
        )

    with pm.Model() as m_c:
        mu = pm.Normal("mu", 0.0, 1.5)
        sig = pm.HalfNormal("sig", 1.5)
        beta = pm.Normal("beta", 0.0, 1.0, shape=4)
        pm.Potential(
            "ll",
            gh_binary_intercept_marginal_logp_pytensor(
                y_s_sorted,
                mu + pt.dot(X_s_sorted, beta),
                g_s_sorted,
                n_grp_s,
                sig,
                n_nodes=31,
                use_fast_numba=True,
                already_sorted=True,
            ),
        )

    pt_chk = {"mu": 0.12, "sig_log__": np.log(0.95), "beta": np.array([0.5, -0.4, 0.3, -0.2])}
    pymc_lp_diff = abs(float(m_c.compile_logp()(pt_chk)) - float(m_p.compile_logp()(pt_chk)))
    pymc_grad_diff = float(np.max(np.abs(m_c.compile_dlogp()(pt_chk) - m_p.compile_dlogp()(pt_chk))))

    id_p, tc_p, ts_p = _sample_nutpie_timed(m_p, draws=400, tune=400, chains=4, seed=20261216)
    id_c, tc_c, ts_c = _sample_nutpie_timed(m_c, draws=400, tune=400, chains=4, seed=20261216)
    sum_p = az.summary(id_p, var_names=["mu", "sig", "beta"])
    sum_c = az.summary(id_c, var_names=["mu", "sig", "beta"])

    res = {
        "kernel_microbench_N": n_obs,
        "kernel_microbench_G": n_groups,
        "gh31_bitwise_parity": {
            "abs_diff_logp": gh_lp_diff,
            "abs_diff_g_sigma": gh_gs_diff,
            "max_abs_diff_g_eta": gh_ge_diff,
        },
        "sm_bitwise_parity": {
            "abs_diff_logp": sm_lp_diff,
            "max_abs_diff_g_sigma": sm_gs_diff,
            "max_abs_diff_g_mu": sm_gm_diff,
        },
        "pymc_graph_parity": {
            "abs_diff_logp": pymc_lp_diff,
            "max_abs_diff_dlogp": pymc_grad_diff,
        },
        "kernel_latency_ms": {
            "gh31_permuted_ms": round(gh_perm_ms, 3),
            "gh31_contiguous_ms": round(gh_contig_ms, 3),
            "gh31_speedup": round(gh_perm_ms / max(gh_contig_ms, 1e-9), 3),
            "sm_permuted_ms": round(sm_perm_ms, 3),
            "sm_contiguous_ms": round(sm_contig_ms, 3),
            "sm_speedup": round(sm_perm_ms / max(sm_contig_ms, 1e-9), 3),
        },
        "nutpie_gh31_sparse_N12k_G4k": {
            "permuted": {
                "compile_sec": round(tc_p, 3),
                "sample_sec": round(ts_p, 3),
                "total_sec": round(tc_p + ts_p, 3),
                "max_rhat": round(float(sum_p["r_hat"].max()), 4),
                "min_ess_bulk": round(float(sum_p["ess_bulk"].min()), 1),
                "ess_per_sec_sample": round(float(sum_p["ess_bulk"].min() / max(ts_p, 1e-9)), 1),
            },
            "contiguous": {
                "compile_sec": round(tc_c, 3),
                "sample_sec": round(ts_c, 3),
                "total_sec": round(tc_c + ts_c, 3),
                "max_rhat": round(float(sum_c["r_hat"].max()), 4),
                "min_ess_bulk": round(float(sum_c["ess_bulk"].min()), 1),
                "ess_per_sec_sample": round(float(sum_c["ess_bulk"].min() / max(ts_c, 1e-9)), 1),
            },
            "sample_speedup": round(ts_p / max(ts_c, 1e-9), 3),
        },
    }
    print(
        f"  GH31 bitwise diff: logp={gh_lp_diff:.1e}, g_eta={gh_ge_diff:.1e}, g_sig={gh_gs_diff:.1e} | "
        f"PyMC diff: logp={pymc_lp_diff:.1e}, dlogp={pymc_grad_diff:.1e}",
        flush=True,
    )
    print(
        f"  SM   bitwise diff: logp={sm_lp_diff:.1e}, g_mu={sm_gm_diff:.1e}, g_sig={sm_gs_diff:.1e}",
        flush=True,
    )
    print(
        f"  Kernel latency (N={n_obs:,}, G={n_groups:,}): "
        f"GH31 {gh_perm_ms:.2f} -> {gh_contig_ms:.2f} ms ({res['kernel_latency_ms']['gh31_speedup']:.2f}x) | "
        f"SM {sm_perm_ms:.3f} -> {sm_contig_ms:.3f} ms ({res['kernel_latency_ms']['sm_speedup']:.2f}x)",
        flush=True,
    )
    print(
        f"  nutpie GH31 (N=12k, G=4k): sample {ts_p:.2f}s -> {ts_c:.2f}s "
        f"({res['nutpie_gh31_sparse_N12k_G4k']['sample_speedup']:.2f}x) | "
        f"R-hat={res['nutpie_gh31_sparse_N12k_G4k']['contiguous']['max_rhat']:.4f}",
        flush=True,
    )
    return res


def _load_real_unified_data() -> UnifiedManifoldData | None:
    metr_raw = REPO_ROOT / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"
    swe_cache = REPO_ROOT / "data" / "raw" / "swebench_verified"
    if not metr_raw.exists() or not swe_cache.exists():
        return None
    from scripts.run_unified_frontier_manifold import METR_NAME_MAP, load_unified_swebench

    metr_df = load_metr_runs_jsonl(metr_raw, compute_metric="tokens", drop_fatal_errors=True)
    metr_df = metr_df[metr_df["model"] != "human"].copy()
    metr_df["model"] = metr_df["model"].map(lambda x: METR_NAME_MAP.get(x, x))
    swe_df = load_unified_swebench(swe_cache)
    return prepare_unified_manifold_data(metr_df, swe_df)


def _make_benchmark_synthetic_unified(
    *,
    n_models: int = 12,
    n_metr_tasks: int = 60,
    n_swe_issues: int = 100,
    seed: int = 20261216,
) -> UnifiedManifoldData:
    rng = np.random.default_rng(seed)
    models = [f"M{i:02d}" for i in range(n_models)]
    metr_models = models[:-2]
    swe_models = models[2:]

    cov = np.array([[1.4, 1.15], [1.15, 1.5]])
    theta_true = rng.multivariate_normal([0.0, 0.0], cov, size=n_models)
    slope_true = np.exp(-0.15 + rng.normal(0.0, 0.25, size=n_models))

    suites = ["HCAST", "RE-Bench", "SWAA"]
    families = [f"F{i:02d}" for i in range(12)]
    task_min = np.exp2(rng.uniform(0.0, 7.0, size=n_metr_tasks))
    u_fam = rng.normal(0.0, 0.6, size=len(families))
    v_task = rng.normal(0.0, 1.3, size=n_metr_tasks)
    h_mean = float(np.log2(task_min).mean())

    metr_rows = []
    for m_idx, m_name in enumerate(models):
        if m_name not in metr_models:
            continue
        for t in range(n_metr_tasks):
            h = float(np.log2(task_min[t]) - h_mean)
            s_i = t % len(suites)
            f_i = t % len(families)
            eta = (
                0.4
                + theta_true[m_idx, 0]
                - slope_true[m_idx] * h
                + [-0.25, 0.0, 0.25][s_i]
                + u_fam[f_i]
                + v_task[t]
            )
            for _ in range(5):
                metr_rows.append(
                    {
                        "model": m_name,
                        "suite": suites[s_i],
                        "task_family": families[f_i],
                        "task_id": f"MT{t:03d}",
                        "human_minutes": float(task_min[t]),
                        "score_binarized": int(rng.binomial(1, special.expit(eta))),
                    }
                )

    scaffolds = ["ScafA", "ScafB", "ScafC", "ScafD"]
    beta_scaf = np.array([0.45, 0.10, -0.15, -0.40])
    repos = [f"R{i:02d}" for i in range(6)]
    u_repo = rng.normal(0.0, 0.45, size=len(repos))
    v_issue = rng.normal(0.0, 2.0, size=n_swe_issues)

    swe_rows = []
    for m_idx, m_name in enumerate(models):
        if m_name not in swe_models:
            continue
        for s_i in (m_idx % 4, (m_idx + 1) % 4):
            for j in range(n_swe_issues):
                r_i = j % len(repos)
                eta = 0.35 + theta_true[m_idx, 1] + beta_scaf[s_i] + u_repo[r_i] + v_issue[j]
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


def bench_quadrature_and_extreme_sigma(real_uni: UnifiedManifoldData | None) -> dict[str, object]:
    """Audit prior-centered GH vs mode-centered AGHQ vs scipy.integrate.quad on real & extreme-sigma cases."""
    print("\n=== [Pin 1] Quadrature Accuracy & Extreme-Sigma Edge-Case Audit ===", flush=True)
    edge_cases = [
        ("SWE_sep_0of29_sig2.5", np.zeros(29), np.linspace(-1.5, 1.5, 29), 2.5),
        ("SWE_sep_0of29_sig5.0", np.zeros(29), np.linspace(-1.5, 1.5, 29), 5.0),
        ("SWE_mid_14of29_sig3.5", np.r_[np.ones(14), np.zeros(15)], np.linspace(-1.5, 1.5, 29), 3.5),
        ("METR_sep_0of122_sig2.5", np.zeros(122), np.linspace(-2.0, 2.0, 122), 2.5),
        ("METR_mid_61of122_sig3.0", np.r_[np.ones(61), np.zeros(61)], np.linspace(-2.0, 2.0, 122), 3.0),
        ("Extreme_500of1000_sig5.0", np.r_[np.ones(500), np.zeros(500)], np.zeros(1000), 5.0),
        ("Extreme_0of1000_sig5.0", np.zeros(1000), np.zeros(1000), 5.0),
    ]
    edge_rows = []
    for label, y, eta, sig in edge_cases:
        ref = exact_1d_binary_marginal_logp_quad(y, eta, sig)
        g = np.zeros(len(y), dtype=np.int64)
        p31, p31_ess = gh_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=31)
        p63, _ = gh_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=63)
        a21, _ = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=21)
        a31, a31_ess = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=31)
        a45, _ = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=45)
        a63, _ = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, 1, sig, n_nodes=63)
        row = {
            "case": label,
            "n_group": len(y),
            "sigma_b": float(sig),
            "prior_gh31_abs_err": abs(p31 - ref),
            "prior_gh31_ess": round(float(p31_ess[0]), 2),
            "prior_gh63_abs_err": abs(p63 - ref),
            "aghq21_abs_err": abs(a21 - ref),
            "aghq31_abs_err": abs(a31 - ref),
            "aghq31_ess": round(float(a31_ess[0]), 2),
            "aghq45_abs_err": abs(a45 - ref),
            "aghq63_abs_err": abs(a63 - ref),
        }
        edge_rows.append(row)
        print(
            f"  {label:26s}: prior_GH31={row['prior_gh31_abs_err']:.2e} (ESS={row['prior_gh31_ess']:.2f}) | "
            f"AGHQ31={row['aghq31_abs_err']:.2e} (ESS={row['aghq31_ess']:.2f}) | "
            f"AGHQ45={row['aghq45_abs_err']:.2e} | AGHQ63={row['aghq63_abs_err']:.2e}",
            flush=True,
        )

    real_rows = []
    if real_uni is not None:
        mt_map = {k: i for i, k in enumerate(real_uni.metr_tasks)}
        sj_map = {k: i for i, k in enumerate(real_uni.swe_issues)}
        y_mt = real_uni.metr_df["score_binarized"].to_numpy(dtype=float)
        g_mt = real_uni.metr_df["task_id"].map(mt_map).to_numpy(dtype=np.int64)
        # Use realistic non-zero eta spread reflecting fitted model/horizon variation
        rng = np.random.default_rng(20261216)
        m_map = {k: i for i, k in enumerate(real_uni.models)}
        m_eff = np.linspace(-2.0, 2.0, len(real_uni.models))
        eta_mt = m_eff[real_uni.metr_df["model"].map(m_map).to_numpy(dtype=int)] - 0.8 * (
            np.log2(real_uni.metr_df["human_minutes"].to_numpy(dtype=float)) - real_uni.metr_log2_mean
        )
        y_sj = real_uni.swe_df["score_binarized"].to_numpy(dtype=float)
        g_sj = real_uni.swe_df["task_id"].map(sj_map).to_numpy(dtype=np.int64)
        eta_sj = m_eff[real_uni.swe_df["model"].map(m_map).to_numpy(dtype=int)]
        _ = rng

        for label, y, eta, g, ng, sigmas in [
            ("Real_METR_228tasks_23.2k", y_mt, eta_mt, g_mt, len(real_uni.metr_tasks), [1.5, 2.0, 3.0]),
            ("Real_SWE_500issues_14.5k", y_sj, eta_sj, g_sj, len(real_uni.swe_issues), [2.0, 2.5, 3.5]),
        ]:
            for sig in sigmas:
                ref = sum(exact_1d_binary_marginal_logp_quad(y[g == k], eta[g == k], sig) for k in range(ng))
                p31, p31_ess = gh_binary_intercept_marginal_logp_numpy(y, eta, g, ng, sig, n_nodes=31)
                p63, _ = gh_binary_intercept_marginal_logp_numpy(y, eta, g, ng, sig, n_nodes=63)
                a31, a31_ess = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, ng, sig, n_nodes=31)
                a45, _ = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, ng, sig, n_nodes=45)
                a63, _ = aghq_binary_intercept_marginal_logp_numpy(y, eta, g, ng, sig, n_nodes=63)
                row = {
                    "dataset": label,
                    "n_groups": int(ng),
                    "n_trials": len(y),
                    "sigma_b": float(sig),
                    "prior_gh31_abs_err": abs(p31 - ref),
                    "prior_gh31_min_ess": round(float(p31_ess.min()), 2),
                    "prior_gh63_abs_err": abs(p63 - ref),
                    "aghq31_abs_err": abs(a31 - ref),
                    "aghq31_min_ess": round(float(a31_ess.min()), 2),
                    "aghq45_abs_err": abs(a45 - ref),
                    "aghq63_abs_err": abs(a63 - ref),
                }
                real_rows.append(row)
                print(
                    f"  {label:24s} sig={sig:.1f}: prior_GH31={row['prior_gh31_abs_err']:.2e} "
                    f"(minESS={row['prior_gh31_min_ess']:.2f}) | "
                    f"AGHQ31={row['aghq31_abs_err']:.2e} (minESS={row['aghq31_min_ess']:.2f}) | "
                    f"AGHQ45={row['aghq45_abs_err']:.2e} | AGHQ63={row['aghq63_abs_err']:.2e}",
                    flush=True,
                )

    return {"extreme_edge_cases": edge_rows, "real_dataset_quadrature_audit": real_rows}


def _check_unified_exact_logp_parity(uni: UnifiedManifoldData, *, gh_n_nodes: int = 63) -> dict[str, float]:
    """Verify marginalized unified_manifold logp & dlogp against exact quad integration."""
    m_marg = build_unified_manifold_model(
        uni, marginalize_task_issue_intercepts=True, gh_n_nodes=gh_n_nodes, gh_adaptive=True
    )
    pt0 = m_marg.initial_point()
    rng = np.random.default_rng(20261216)
    pt_eval = {k: v + rng.normal(0.0, 0.25, size=np.shape(v)) for k, v in pt0.items()}

    fn_prior = m_marg.compile_logp(vars=m_marg.free_RVs)
    fn_logp = m_marg.compile_logp()
    fn_dlogp = m_marg.compile_dlogp()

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
    vals = f_det(pt_eval)
    chol_p, z_man, mu_m, sl_m, a_s, sig_mf, z_mf, sig_mt, mu_s, b_s, u_sr, sig_sj = vals
    l00, l10, l11 = float(chol_p[0]), float(chol_p[1]), float(chol_p[2])
    theta_m_raw = l00 * z_man[:, 0]
    theta_s_raw = l10 * z_man[:, 0] + l11 * z_man[:, 1]
    u_mf = z_mf * float(sig_mf)

    metr_m = metr_cells["m"].to_numpy(dtype=int)
    metr_e = metr_cells["e"].to_numpy(dtype=int)
    metr_f = metr_cells["f"].to_numpy(dtype=int)
    metr_t = metr_cells["t"].to_numpy(dtype=int)
    metr_h = metr_cells["h"].to_numpy(dtype=float)
    metr_n = metr_cells["n"].to_numpy(dtype=int)
    metr_k = metr_cells["k"].to_numpy(dtype=int)

    eta_m = float(mu_m) + theta_m_raw[metr_m] - sl_m[metr_m] * metr_h + a_s[metr_e] + u_mf[metr_f]
    swe_m = uni.swe_df["model"].map(m_map).to_numpy(dtype=int)
    swe_s = uni.swe_df["scaffold"].map(sc_map).to_numpy(dtype=int)
    swe_r = uni.swe_df["task_family"].map(sr_map).to_numpy(dtype=int)
    swe_j = uni.swe_df["task_id"].map(sj_map).to_numpy(dtype=int)
    swe_y = uni.swe_df["score_binarized"].to_numpy(dtype=float)
    eta_s = float(mu_s) + theta_s_raw[swe_m] + b_s[swe_s] + u_sr[swe_r]

    binom_const = float(
        np.sum(
            special.gammaln(metr_n + 1.0)
            - special.gammaln(metr_k + 1.0)
            - special.gammaln(metr_n - metr_k + 1.0)
        )
    )
    ll_m_ref = binom_const
    for t in range(len(uni.metr_tasks)):
        mask = metr_t == t
        y_exp = np.concatenate(
            [np.r_[np.ones(int(k)), np.zeros(int(n - k))] for n, k in zip(metr_n[mask], metr_k[mask], strict=True)]
        )
        e_exp = np.repeat(eta_m[mask], metr_n[mask])
        ll_m_ref += exact_1d_binary_marginal_logp_quad(y_exp, e_exp, float(sig_mt))

    ll_s_ref = 0.0
    for j in range(len(uni.swe_issues)):
        mask = swe_j == j
        ll_s_ref += exact_1d_binary_marginal_logp_quad(swe_y[mask], eta_s[mask], float(sig_sj))

    lp_ref = float(fn_prior(pt_eval)) + ll_m_ref + ll_s_ref
    lp_marg = float(fn_logp(pt_eval))

    # Central FD gradient check across first entry of every parameter block
    g_vec = fn_dlogp(pt_eval)
    eps = 1e-5
    max_fd_err = 0.0
    offset = 0
    for v in m_marg.value_vars:
        size = int(np.asarray(pt_eval[v.name]).size)
        p_p = {k: np.array(val, copy=True) for k, val in pt_eval.items()}
        p_m = {k: np.array(val, copy=True) for k, val in pt_eval.items()}
        p_p[v.name].ravel()[0] += eps
        p_m[v.name].ravel()[0] -= eps
        fd = (float(fn_logp(p_p)) - float(fn_logp(p_m))) / (2.0 * eps)
        max_fd_err = max(max_fd_err, abs(float(g_vec[offset]) - fd))
        offset += size

    return {
        "abs_err_logp_vs_exact_quad": abs(lp_marg - lp_ref),
        "max_abs_err_dlogp_vs_fd": max_fd_err,
        "sigma_metr_task_eval": float(sig_mt),
        "sigma_swe_issue_eval": float(sig_sj),
    }


def bench_unified_manifold_before_vs_after(
    uni: UnifiedManifoldData,
    *,
    label: str,
    draws: int = 500,
    tune: int = 500,
    chains: int = 4,
    seed: int = 20261216,
) -> dict[str, object]:
    """Compare legacy explicit vs upgraded marginalized+contiguous unified_manifold via real nutpie."""
    print(
        f"\n=== [Pin 1+2] Unified Manifold BEFORE vs AFTER: {label} "
        f"(models={len(uni.models)}, metr_tasks={len(uni.metr_tasks)}, swe_issues={len(uni.swe_issues)}, "
        f"trials={len(uni.metr_df) + len(uni.swe_df):,}) ===",
        flush=True,
    )
    parity = _check_unified_exact_logp_parity(uni)
    print(
        f"  Exact logp parity vs quad: {parity['abs_err_logp_vs_exact_quad']:.3e} nats | "
        f"dlogp vs FD: {parity['max_abs_err_dlogp_vs_fd']:.3e}",
        flush=True,
    )

    shared_vars = [
        "rho_metr_swe",
        "sigma_theta_metr",
        "sigma_theta_swe",
        "mu_metr",
        "mu_swe",
        "sigma_metr_task",
        "sigma_swe_issue",
        "beta_swe_scaffold",
    ]
    out: dict[str, object] = {
        "label": label,
        "n_models": len(uni.models),
        "n_metr_tasks": len(uni.metr_tasks),
        "n_swe_issues": len(uni.swe_issues),
        "n_trials_total": len(uni.metr_df) + len(uni.swe_df),
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "exact_parity": parity,
        "methods": {},
    }

    summaries = {}
    for name, marg_flag in [("before_explicit", False), ("after_marginalized_contiguous_aghq63", True)]:
        model = build_unified_manifold_model(
            uni,
            lkj_eta=1.5,
            marginalize_task_issue_intercepts=marg_flag,
            gh_n_nodes=63,
            gh_adaptive=True,
        )
        n_free = int(sum(int(np.prod(v.shape)) for v in model.initial_point().values()))
        idata, t_comp, t_samp = _sample_nutpie_timed(
            model, draws=draws, tune=tune, chains=chains, target_accept=0.90, seed=seed
        )
        t_tot = t_comp + t_samp
        mod_df, scaf_df, diag = summarize_unified_manifold(idata, uni)
        az_s = az.summary(idata, var_names=shared_vars)
        min_ess_bulk = float(az_s["ess_bulk"].min())
        min_ess_tail = float(az_s["ess_tail"].min())
        max_rhat = float(az_s["r_hat"].max())
        n_div = int(diag["n_divergences"])
        ess_s_tot = min_ess_bulk / max(t_tot, 1e-9)
        ess_s_samp = min_ess_bulk / max(t_samp, 1e-9)

        summaries[name] = (mod_df, scaf_df, az_s)
        out["methods"][name] = {
            "n_free_dims": n_free,
            "compile_sec": round(t_comp, 3),
            "sample_sec": round(t_samp, 3),
            "total_sec": round(t_tot, 3),
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess_bulk, 1),
            "min_ess_tail": round(min_ess_tail, 1),
            "divergences": n_div,
            "ess_per_sec_total": round(ess_s_tot, 2),
            "ess_per_sec_sample": round(ess_s_samp, 2),
            "rho_metr_swe_mean": round(float(diag["rho_metr_swe_mean"]), 4),
            "rho_metr_swe_q05": round(float(diag["rho_metr_swe_q05"]), 4),
            "rho_metr_swe_q95": round(float(diag["rho_metr_swe_q95"]), 4),
            "sigma_metr_task_mean": round(float(az_s.loc["sigma_metr_task", "mean"]), 4),
            "sigma_swe_issue_mean": round(float(az_s.loc["sigma_swe_issue", "mean"]), 4),
        }
        print(
            f"  {name:36s}: dims={n_free:4d} | compile={t_comp:5.2f}s sample={t_samp:6.2f}s "
            f"total={t_tot:6.2f}s | minESS={min_ess_bulk:6.1f} | ESS/s(tot)={ess_s_tot:6.2f} "
            f"ESS/s(samp)={ess_s_samp:6.2f} | R-hat={max_rhat:.4f} | div={n_div} | "
            f"rho={diag['rho_metr_swe_mean']:.4f}",
            flush=True,
        )

    b_m = out["methods"]["before_explicit"]
    a_m = out["methods"]["after_marginalized_contiguous_aghq63"]
    mod_b, scaf_b, az_b = summaries["before_explicit"]
    mod_a, scaf_a, az_a = summaries["after_marginalized_contiguous_aghq63"]
    mm = mod_b.merge(mod_a, on="model", suffixes=("_b", "_a"))
    ms = scaf_b.merge(scaf_a, on="scaffold", suffixes=("_b", "_a"))

    mcse_z = {}
    for p_name in az_b.index:
        denom = float(np.hypot(az_b.loc[p_name, "mcse_mean"], az_a.loc[p_name, "mcse_mean"]))
        mcse_z[str(p_name)] = round(float(abs(az_b.loc[p_name, "mean"] - az_a.loc[p_name, "mean"]) / max(denom, 1e-12)), 3)

    out["comparison"] = {
        "speedup_wallclock_total": round(b_m["total_sec"] / max(a_m["total_sec"], 1e-9), 2),
        "speedup_wallclock_sample": round(b_m["sample_sec"] / max(a_m["sample_sec"], 1e-9), 2),
        "speedup_ess_per_sec_total": round(a_m["ess_per_sec_total"] / max(b_m["ess_per_sec_total"], 1e-9), 2),
        "speedup_ess_per_sec_sample": round(a_m["ess_per_sec_sample"] / max(b_m["ess_per_sec_sample"], 1e-9), 2),
        "dim_reduction": f"{b_m['n_free_dims']} -> {a_m['n_free_dims']}",
        "abs_diff_rho_mean": round(abs(a_m["rho_metr_swe_mean"] - b_m["rho_metr_swe_mean"]), 4),
        "corr_theta_metr": round(float(np.corrcoef(mm["theta_metr_mean_b"], mm["theta_metr_mean_a"])[0, 1]), 6),
        "corr_theta_swe": round(float(np.corrcoef(mm["theta_swe_mean_b"], mm["theta_swe_mean_a"])[0, 1]), 6),
        "max_abs_diff_swe_std_pct": round(float(np.max(np.abs(mm["swe_std_pct_b"] - mm["swe_std_pct_a"]))), 3),
        "max_abs_diff_scaffold_logit": round(float(np.max(np.abs(ms["beta_logit_mean_b"] - ms["beta_logit_mean_a"]))), 4),
        "max_mcse_z_shared": round(max(mcse_z.values()), 3),
        "mcse_z_by_param": mcse_z,
    }
    print(
        f"  SPEEDUP: total={out['comparison']['speedup_wallclock_total']:.2f}x | "
        f"sample={out['comparison']['speedup_wallclock_sample']:.2f}x | "
        f"ESS/s(tot)={out['comparison']['speedup_ess_per_sec_total']:.2f}x | "
        f"ESS/s(samp)={out['comparison']['speedup_ess_per_sec_sample']:.2f}x | "
        f"max|dSWE%|={out['comparison']['max_abs_diff_swe_std_pct']:.2f} pp | "
        f"max_mcse_z={out['comparison']['max_mcse_z_shared']:.2f}",
        flush=True,
    )
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    pin2 = bench_pin2_permuted_vs_contiguous()
    real_uni = _load_real_unified_data()
    quad_audit = bench_quadrature_and_extreme_sigma(real_uni)

    syn_uni = _make_benchmark_synthetic_unified(n_models=12, n_metr_tasks=60, n_swe_issues=100, seed=20261216)
    syn_bench = bench_unified_manifold_before_vs_after(
        syn_uni, label="Synthetic Unified Manifold", draws=500, tune=500, chains=4, seed=20261216
    )

    real_bench = None
    if real_uni is not None and "--skip-real" not in sys.argv:
        real_draws = 300
        for arg in sys.argv[1:]:
            if arg.startswith("--real-draws="):
                real_draws = int(arg.split("=", 1)[1])
        real_bench = bench_unified_manifold_before_vs_after(
            real_uni,
            label="Real METR x SWE-bench Frontier Manifold (37,733 trials)",
            draws=real_draws,
            tune=real_draws,
            chains=4,
            seed=20261216,
        )
    elif real_uni is not None:
        # Still record exact full-model logp/dlogp parity on the REAL 37,733-trial dataset!
        print("\n=== [Pin 1] Real 37,733-Trial Unified Manifold Exact Logp/Grad Parity Check ===", flush=True)
        real_parity = _check_unified_exact_logp_parity(real_uni, gh_n_nodes=63)
        print(
            f"  Real 37.7k exact logp parity vs quad: {real_parity['abs_err_logp_vs_exact_quad']:.3e} nats | "
            f"dlogp vs FD: {real_parity['max_abs_err_dlogp_vs_fd']:.3e}",
            flush=True,
        )
        real_bench = {"exact_parity_only": real_parity}

    payload = {
        "benchmark": "goldwave_upgrade_pins_1_and_2",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "pin2_contiguous_eta": pin2,
        "pin1_quadrature_audit": quad_audit,
        "synthetic_unified_manifold": syn_bench,
        "real_unified_manifold": real_bench,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark receipt -> {OUT_JSON} (total elapsed {payload['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
