"""Generative synthetic benchmark simulator for Track A parameter recovery.

Simulates an unbalanced multi-suite, multi-scaffold AI agent evaluation with:
  - Correlated model-level (capability, log-compute) latent effects
  - Positive model-specific time-horizon decay slopes
  - Hierarchical task-family and task-level difficulty & compute residuals
  - Right-censored compute budgets
  - Deliberately uneven suite/scaffold coverage where naive pass-rate averages
    misrank agents relative to true latent capability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from midas_eval.schema import validate_agent_trials


@dataclass(frozen=True)
class SimulatedAgentStudy:
    """Container holding simulated trial logs and exact ground-truth parameters."""

    trials: pd.DataFrame
    true_params: dict[str, object]
    model_truth: pd.DataFrame


def simulate_agent_study(
    *,
    seed: int = 20261205,
    n_models: int = 6,
    n_suites: int = 3,
    n_scaffolds: int = 2,
    n_families_per_suite: int = 4,
    n_tasks_per_family: int = 4,
    n_replicates: int = 3,
    unbalanced_coverage: bool = True,
) -> SimulatedAgentStudy:
    """Simulate a realistic multi-suite agent evaluation study with known truth."""
    rng = np.random.default_rng(seed)

    models = [f"agent_{chr(65 + i)}" for i in range(n_models)]
    suites = [f"suite_{i + 1}" for i in range(n_suites)]
    scaffolds = [f"scaffold_{i + 1}" for i in range(n_scaffolds)]

    # Ground-truth global parameters
    mu_acc = 0.25
    lambda_0 = -0.35  # baseline slope = exp(-0.35) ~= 0.705 per doubling of human_minutes
    mu_tok = 11.2     # exp(11.2) ~= 73k tokens baseline
    sigma_tok = 0.45

    # Ground-truth correlated model-level (theta, psi) with explicit separation
    # Capability increases roughly A < B < C < D < E < F, with varying compute efficiency.
    theta_true = np.linspace(-1.35, 1.45, n_models)
    theta_true = theta_true - theta_true.mean()
    # Positive correlation with noise (stronger agents use somewhat more tokens, except one efficient agent)
    psi_true = 0.45 * theta_true + rng.normal(0.0, 0.25, size=n_models)
    psi_true = psi_true - psi_true.mean()
    gamma_true = rng.normal(0.0, 0.14, size=n_models)
    gamma_true = gamma_true - gamma_true.mean()
    kappa_true = np.full(n_models, 0.35) + rng.normal(0.0, 0.05, size=n_models)

    # Zero-sum suite and scaffold effects (large enough that unbalanced coverage fools naive averages)
    alpha_acc_suite = np.linspace(-0.95, 0.95, n_suites)  # suite_1 hard, suite_3 easy
    alpha_acc_suite = alpha_acc_suite - alpha_acc_suite.mean()
    alpha_tok_suite = np.linspace(0.55, -0.45, n_suites)
    alpha_tok_suite = alpha_tok_suite - alpha_tok_suite.mean()

    beta_acc_scaffold = np.linspace(-0.40, 0.40, n_scaffolds)
    beta_acc_scaffold = beta_acc_scaffold - beta_acc_scaffold.mean()
    beta_tok_scaffold = np.linspace(-0.20, 0.20, n_scaffolds)
    beta_tok_scaffold = beta_tok_scaffold - beta_tok_scaffold.mean()

    # Build hierarchical task catalog (suites -> task families -> individual tasks)
    task_rows = []
    family_acc_effects: dict[str, float] = {}
    family_tok_effects: dict[str, float] = {}
    task_acc_effects: dict[str, float] = {}
    task_tok_effects: dict[str, float] = {}

    for e_idx, suite in enumerate(suites):
        # Suite 1 skews toward longer tasks; Suite 3 skews toward shorter tasks
        suite_log2_shift = 1.1 * (1 - e_idx)
        for f_local in range(n_families_per_suite):
            fam_name = f"{suite}_fam{f_local + 1}"
            family_acc_effects[fam_name] = float(rng.normal(0.0, 0.35))
            family_tok_effects[fam_name] = float(rng.normal(0.0, 0.22))
            for t_local in range(n_tasks_per_family):
                task_name = f"{fam_name}/task_{t_local + 1}"
                log2_min = float(rng.normal(4.5 + suite_log2_shift, 1.8))
                human_min = float(np.clip(2.0 ** log2_min, 1.0, 1200.0))
                task_acc_effects[task_name] = float(rng.normal(0.0, 0.30))
                task_tok_effects[task_name] = float(rng.normal(0.0, 0.20))
                task_rows.append(
                    {
                        "suite_idx": e_idx,
                        "suite": suite,
                        "task_family": fam_name,
                        "task_id": task_name,
                        "human_minutes": human_min,
                    }
                )

    task_df = pd.DataFrame(task_rows)
    log2_mean = float(np.log2(task_df["human_minutes"].to_numpy()).mean())

    # Suite-specific token budget caps (triggering ~12-20% right censoring on harder/longer tasks)
    suite_log_caps = np.array([12.2, 12.6, 13.0])[:n_suites]

    # Connected but deliberately UNBALANCED evaluation coverage:
    # Stronger models (e.g., agent_E, agent_F) are heavily evaluated on the hard suite_1,
    # whereas weaker models (agent_B, agent_C) get proportionally more easy suite_3 runs.
    trial_rows = []
    run_counter = 0
    for m_idx, model in enumerate(models):
        for _, trow in task_df.iterrows():
            e_idx = int(trow["suite_idx"])
            if unbalanced_coverage:
                # Keep full bipartite connectedness (every model runs at least some tasks in every suite)
                if (m_idx >= n_models - 2 and e_idx == n_suites - 1) or (
                    m_idx <= 2 and e_idx == 0
                ):
                    keep_prob = 0.25
                else:
                    keep_prob = 0.90
                if rng.random() > keep_prob:
                    continue

            # Skew scaffold assignment across models while maintaining overlap
            if n_scaffolds == 2 and unbalanced_coverage:
                p_scaf_1 = 0.75 if (m_idx % 2 == 0) else 0.25
                s_idx = 0 if rng.random() < p_scaf_1 else 1
            else:
                s_idx = int(rng.integers(0, n_scaffolds))

            h_val = float(np.log2(trow["human_minutes"]) - log2_mean)
            fam = trow["task_family"]
            tid = trow["task_id"]

            slope_m = float(np.exp(lambda_0 + gamma_true[m_idx]))
            eta_acc = (
                mu_acc
                + theta_true[m_idx]
                - slope_m * h_val
                + beta_acc_scaffold[s_idx]
                + alpha_acc_suite[e_idx]
                + family_acc_effects[fam]
                + task_acc_effects[tid]
            )
            p_success = float(expit(eta_acc))

            mu_tok_i = (
                mu_tok
                + psi_true[m_idx]
                + kappa_true[m_idx] * h_val
                + beta_tok_scaffold[s_idx]
                + alpha_tok_suite[e_idx]
                + family_tok_effects[fam]
                + task_tok_effects[tid]
            )
            log_cap = float(suite_log_caps[e_idx])

            for _ in range(n_replicates):
                run_counter += 1
                y_i = int(rng.binomial(1, p_success))
                latent_log_tok = float(rng.normal(mu_tok_i, sigma_tok))
                cens = latent_log_tok >= log_cap
                obs_log_tok = log_cap if cens else latent_log_tok

                trial_rows.append(
                    {
                        "run_id": f"sim_{run_counter:05d}",
                        "model": model,
                        "scaffold": scaffolds[s_idx],
                        "suite": trow["suite"],
                        "task_family": fam,
                        "task_id": tid,
                        "human_minutes": float(trow["human_minutes"]),
                        "score_binarized": y_i,
                        "tokens_count": float(np.exp(obs_log_tok)),
                        "elapsed_seconds": np.nan,
                        "time_limit_seconds": np.nan,
                        "compute_value": float(np.exp(obs_log_tok)),
                        "compute_cap": float(np.exp(log_cap)) if cens else np.nan,
                        "is_right_censored": bool(cens),
                        "fatal_error_from": None,
                    }
                )

    trials = validate_agent_trials(pd.DataFrame(trial_rows))

    # True reference 50% time horizon (marginalized over zero-sum suites & scaffolds)
    slope_all = np.exp(lambda_0 + gamma_true)
    true_h50_minutes = 2.0 ** (log2_mean + (mu_acc + theta_true) / slope_all)

    model_truth = pd.DataFrame(
        {
            "model": models,
            "theta_true": theta_true,
            "psi_true": psi_true,
            "gamma_true": gamma_true,
            "slope_true": slope_all,
            "h50_minutes_true": true_h50_minutes,
        }
    )

    true_params: dict[str, object] = {
        "mu_acc": mu_acc,
        "lambda_0": lambda_0,
        "mu_tok": mu_tok,
        "sigma_tok": sigma_tok,
        "log2_human_minutes_mean": log2_mean,
        "theta_true": theta_true,
        "psi_true": psi_true,
        "gamma_true": gamma_true,
        "alpha_acc_suite": alpha_acc_suite,
        "beta_acc_scaffold": beta_acc_scaffold,
        "alpha_tok_suite": alpha_tok_suite,
        "beta_tok_scaffold": beta_tok_scaffold,
    }

    return SimulatedAgentStudy(trials=trials, true_params=true_params, model_truth=model_truth)
