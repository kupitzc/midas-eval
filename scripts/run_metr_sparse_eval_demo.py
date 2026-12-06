"""Sparse-Coverage Frontier Evaluation Benchmark on METR Real Logs.

Tests the core real-world use case of hierarchical MIDAS: when newly released frontier
models (`Claude Opus 4.6`, `GPT-5.3-Codex`, `GPT-5.2`, `Gemini 3 Pro`, `o3`) have only
been evaluated on a sparse 20% subset of HCAST/RE-Bench tasks (skewed toward either
shorter or longer subsets), how accurately does MIDAS predict their remaining 80% of
held-out tasks compared to unpooled per-model logistic regression?
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from midas_eval.design import build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, fit_agent_midas
from midas_eval.schema import fetch_metr_runs_jsonl, load_metr_runs_jsonl


def _eval_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "log_loss": float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))),
        "brier": float(np.mean((y - p_c) ** 2)),
        "accuracy_pred_mae": float(abs(float(y.mean()) - float(p_c.mean()))),
    }


def main() -> int:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    raw_path = repo_root / "data" / "raw" / "metr_time_horizon_1_1_runs.jsonl"
    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_metr_runs_jsonl(raw_path, overwrite=False)
    df_all = load_metr_runs_jsonl(raw_path, compute_metric="tokens", drop_fatal_errors=True)
    # Focus on substantive multi-minute/multi-hour engineering suites (HCAST + RE-Bench)
    df_ai = df_all[(df_all["model"] != "human") & (df_all["suite"] != "SWAA")].reset_index(drop=True)

    target_models = [
        "Claude Opus 4.6 (Inspect)",
        "GPT-5.3-Codex",
        "GPT-5.2",
        "Gemini 3 Pro",
        "o3 (Inspect)",
    ]

    # Hold out 80% of unique tasks for the 5 frontier target models while keeping all 15
    # historical models fully observed (exact adaptive/incremental evaluation scenario!)
    rng = np.random.default_rng(20261205)
    unique_tasks = sorted(df_ai["task_id"].unique().tolist())

    is_test = np.zeros(len(df_ai), dtype=bool)
    for m_idx, m in enumerate(target_models):
        # Each frontier model observes only 20% of tasks (selected randomly)
        t_perm = np.array(unique_tasks)
        rng.shuffle(t_perm)
        obs_tasks = set(t_perm[: max(1, int(0.20 * len(t_perm)))])
        m_mask = (df_ai["model"] == m).to_numpy()
        in_obs = df_ai["task_id"].isin(obs_tasks).to_numpy()
        is_test |= m_mask & (~in_obs)

    tr_df = df_ai.loc[~is_test].reset_index(drop=True)
    te_df = df_ai.loc[is_test].reset_index(drop=True)
    print(
        f"Sparse-coverage split: train={len(tr_df):,} trials | "
        f"held-out frontier test={len(te_df):,} trials across {len(target_models)} models (80% of tasks masked)"
    )

    tr_design = build_agent_design(tr_df, drop_fatal_errors=True)

    # 1. Unpooled per-model logistic baseline (trained only on each target model's 20% tasks)
    p_unpooled = np.full(len(te_df), 0.5, dtype=float)
    for m in target_models:
        grp = tr_df[tr_df["model"] == m]
        y_m = grp["score_binarized"].to_numpy(dtype=float)
        h_m = np.log2(grp["human_minutes"].to_numpy(dtype=float)) - tr_design.log2_human_minutes_mean

        def nll(params: np.ndarray, yv: np.ndarray = y_m, hv: np.ndarray = h_m) -> float:
            a, log_sl = params
            eta = a - np.exp(log_sl) * hv
            return float(-np.sum(yv * eta - np.logaddexp(0.0, eta)) + 0.05 * (a**2 + (log_sl + 0.35) ** 2))

        res = minimize(nll, x0=np.array([0.0, -0.35]), method="BFGS")
        a_hat, log_sl_hat = float(res.x[0]), float(res.x[1])
        mask = (te_df["model"] == m).to_numpy()
        h_te = np.log2(te_df.loc[mask, "human_minutes"].to_numpy(dtype=float)) - tr_design.log2_human_minutes_mean
        p_unpooled[mask] = expit(a_hat - np.exp(log_sl_hat) * h_te)

    # 2. Hierarchical MIDAS (borrows task-family & task difficulties from the other 15+ models!)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=True,
        include_scaffold_effects=False,
        include_suite_effects=True,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )
    _, idata = fit_agent_midas(
        tr_design,
        config=cfg,
        draws=500,
        tune=500,
        chains=2,
        target_accept=0.90,
        random_seed=20261205,
        prefer_nutpie=True,
        progressbar=False,
    )

    post = idata.posterior
    mu_a = post["mu_acc"].values.reshape(-1)
    n_d = min(len(mu_a), 400)
    idx_d = np.linspace(0, len(mu_a) - 1, n_d, dtype=int)

    theta = post["theta"].values.reshape(-1, len(tr_design.models))[idx_d]
    slope = post["slope_model"].values.reshape(-1, len(tr_design.models))[idx_d]
    alpha_suite = post["alpha_acc_suite"].values.reshape(-1, len(tr_design.suites))[idx_d]
    u_fam = post["u_fam_acc"].values.reshape(-1, len(tr_design.task_families))[idx_d]
    v_task = post["v_task_acc"].values.reshape(-1, len(tr_design.tasks))[idx_d]

    m_map = {k: i for i, k in enumerate(tr_design.models)}
    s_map = {k: i for i, k in enumerate(tr_design.suites)}
    f_map = {k: i for i, k in enumerate(tr_design.task_families)}
    t_map = {k: i for i, k in enumerate(tr_design.tasks)}

    m_te = te_df["model"].map(m_map).to_numpy(dtype=int)
    s_te = te_df["suite"].map(s_map).to_numpy(dtype=int)
    f_te = te_df["task_family"].map(f_map).to_numpy(dtype=int)
    t_te = te_df["task_id"].map(t_map).to_numpy(dtype=int)
    h_te = np.log2(te_df["human_minutes"].to_numpy(dtype=float)) - tr_design.log2_human_minutes_mean

    eta_midas = (
        mu_a[idx_d, None]
        + theta[:, m_te]
        - slope[:, m_te] * h_te[None, :]
        + alpha_suite[:, s_te]
        + u_fam[:, f_te]
        + v_task[:, t_te]
    )
    p_midas = expit(eta_midas).mean(axis=0)

    y_te = te_df["score_binarized"].to_numpy(dtype=float)
    overall_u = _eval_metrics(y_te, p_unpooled)
    overall_m = _eval_metrics(y_te, p_midas)

    per_model = []
    for m in target_models:
        mm = (te_df["model"] == m).to_numpy()
        mu_m = _eval_metrics(y_te[mm], p_unpooled[mm])
        mm_m = _eval_metrics(y_te[mm], p_midas[mm])
        per_model.append(
            {
                "model": m,
                "n_heldout_trials": int(mm.sum()),
                "unpooled_logloss": mu_m["log_loss"],
                "midas_logloss": mm_m["log_loss"],
                "logloss_reduction_pct": 100.0 * (mu_m["log_loss"] - mm_m["log_loss"]) / mu_m["log_loss"],
                "unpooled_brier": mu_m["brier"],
                "midas_brier": mm_m["brier"],
            }
        )
    pm_df = pd.DataFrame(per_model)

    print(f"\nCompleted sparse-coverage benchmark in {time.perf_counter() - t0:.1f}s")
    print(f"  Unpooled Logistic: LogLoss={overall_u['log_loss']:.4f} | Brier={overall_u['brier']:.4f}")
    print(f"  MIDAS Pooled:      LogLoss={overall_m['log_loss']:.4f} | Brier={overall_m['brier']:.4f}")
    print(
        f"  Relative Reduction: LogLoss -{100.0 * (overall_u['log_loss'] - overall_m['log_loss']) / overall_u['log_loss']:.1f}% | "
        f"Brier -{100.0 * (overall_u['brier'] - overall_m['brier']) / overall_u['brier']:.1f}%"
    )
    print("\n=== Per-Model Held-Out Task Prediction (80% Tasks Masked on HCAST + RE-Bench) ===")
    print(pm_df.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    payload = {
        "elapsed_seconds": time.perf_counter() - t0,
        "n_train_trials": len(tr_df),
        "n_heldout_trials": len(te_df),
        "overall_unpooled": overall_u,
        "overall_midas": overall_m,
        "logloss_reduction_pct": float(
            100.0 * (overall_u["log_loss"] - overall_m["log_loss"]) / overall_u["log_loss"]
        ),
        "brier_reduction_pct": float(
            100.0 * (overall_u["brier"] - overall_m["brier"]) / overall_u["brier"]
        ),
        "per_model": per_model,
    }
    json_path = out_dir / "metr_sparse_eval_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved sparse benchmark summary -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
