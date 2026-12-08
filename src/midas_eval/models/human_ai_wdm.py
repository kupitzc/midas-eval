"""Hierarchical Wiener Diffusion MIDAS for Human-AI Decision-Making.

Data -> Artifact Seam (Stage 2: Choice + RT Trials -> Cognitive Process Decomposition)
--------------------------------------------------------------------------------------
Why this file exists:
    In human-AI teaming studies, raw accuracy and mean RT cannot distinguish
    whether AI advice genuinely sharpens human evidence accumulation, triggers
    pre-trial automation bias, lowers response caution (complacency), or adds
    reading/parsing overhead. Adapting the hierarchical Wiener diffusion
    architecture of Kupitz (2020, Ch. 4), this module decomposes trial-level
    choice and reaction-time distributions into five mechanistic parameters:
      - ``alpha``: boundary separation (response caution; drops under complacency)
      - ``beta``: starting-point bias toward AI advice (pre-evidence bias)
      - ``tau``: non-decision time (perceptual + reading/motor overhead)
      - ``delta_signal``: stimulus-driven drift rate (genuine augmentation)
      - ``lambda_advice``: additive drift-criterion shift toward AI advice

Where to look first:
    - ``wiener_fpt_logpdf`` / ``pytensor_wiener_fpt_logpdf``: adaptive Navarro &
      Fuss (2009) first-passage densities (NumPy and auto-diff PyTensor).
    - ``simulate_human_ai_wdm_study``: synthetic parameter-recovery generator.
    - ``build_human_ai_wdm_model`` / ``fit_human_ai_wdm``: hierarchical PyMC fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WdmTrialParameters:
    """Trial-level Wiener Diffusion parameters with explicit human-AI decomposition."""

    alpha: float
    beta: float
    tau: float
    delta_signal: float
    lambda_advice: float = 0.0

    def effective_drift(self, stimulus_sign: int, advice_sign: int = 0) -> float:
        """Compute signed drift rate toward upper (+1) vs lower (-1) boundary."""
        return stimulus_sign * self.delta_signal + advice_sign * self.lambda_advice


@dataclass(frozen=True)
class HumanAiWdmSpec:
    """Declarative specification for Track B hierarchical WDM MIDAS experiments."""

    allow_ai_caution_shift: bool = True
    allow_ai_starting_bias: bool = True
    allow_ai_drift_shift: bool = True
    allow_ai_nondecision_shift: bool = True
    tau_upper_fraction: float = 0.95


@dataclass(frozen=True)
class SimulatedHumanAiStudy:
    """Container holding simulated human-AI choice/RT trials and ground-truth parameters."""

    trials: pd.DataFrame
    true_params: dict[str, float]


def wiener_fpt_logpdf(
    rt: float,
    response_upper: bool,
    alpha: float,
    beta: float,
    tau: float,
    delta: float,
    eps: float = 1e-12,
) -> float:
    """Adaptive scalar Navarro & Fuss (2009) Wiener first-passage-time log-density."""
    if alpha <= 0.0 or not (0.0 < beta < 1.0) or tau <= 0.0:
        return -np.inf
    t = rt - tau
    if t <= 0.0:
        return -np.inf

    if response_upper:
        w = 1.0 - beta
        v = -delta
    else:
        w = beta
        v = delta

    tt = t / (alpha * alpha)

    kl_threshold = np.pi * tt * eps
    if kl_threshold < 1.0:
        kl = max(
            np.sqrt(-2.0 * np.log(kl_threshold) / (np.pi * np.pi * tt)),
            1.0 / (np.pi * np.sqrt(tt)),
        )
    else:
        kl = 1.0 / (np.pi * np.sqrt(tt))

    ks_threshold = 2.0 * np.sqrt(2.0 * np.pi * tt) * eps
    if ks_threshold < 1.0:
        ks = max(
            2.0 + np.sqrt(-2.0 * tt * np.log(ks_threshold)),
            np.sqrt(tt) + 1.0,
        )
    else:
        ks = 2.0

    if ks < kl:
        k_max = int(np.ceil(ks))
        k_vals = np.arange(-int(np.floor((k_max - 1) / 2)), int(np.ceil((k_max - 1) / 2)) + 1)
        terms = (w + 2.0 * k_vals) * np.exp(-((w + 2.0 * k_vals) ** 2) / (2.0 * tt))
        p_norm = np.sum(terms) / np.sqrt(2.0 * np.pi * (tt**3))
    else:
        k_max = int(np.ceil(kl))
        k_vals = np.arange(1, k_max + 1)
        terms = k_vals * np.exp(-0.5 * (k_vals * np.pi) ** 2 * tt) * np.sin(k_vals * np.pi * w)
        p_norm = np.pi * np.sum(terms)

    if p_norm <= 0.0 or not np.isfinite(p_norm):
        return -np.inf

    log_prefactor = -v * alpha * w - 0.5 * (v * v) * t - 2.0 * np.log(alpha)
    return float(log_prefactor + np.log(p_norm))


def pytensor_wiener_fpt_logpdf(
    rt,
    response_upper,
    alpha,
    beta,
    tau,
    delta,
    k_small: int = 6,
    k_large: int = 10,
):
    """Auto-differentiable vectorized Navarro & Fuss (2009) Wiener log-density in PyTensor.

    Switches smoothly at normalized time tt = (rt - tau) / alpha^2 = 0.25, where both
    the k_small=6 small-time series and k_large=10 large-time series agree to machine
    precision (~1e-15). Uses safe branch clamping so neither branch ever emits NaN
    gradients during HMC/NUTS compilation in PyMC/nutpie.
    """
    import pytensor.tensor as pt

    t = rt - tau
    valid = t > 1e-6
    t_safe = pt.maximum(t, 1e-6)

    w = pt.switch(response_upper, 1.0 - beta, beta)
    v = pt.switch(response_upper, -delta, delta)
    tt = t_safe / (alpha * alpha)

    # Small-time series (exact to < 1e-30 for tt <= 0.25)
    tt_s = pt.clip(tt, 1e-5, 0.5)
    k_s = np.arange(-k_small, k_small + 1, dtype=np.float64)[None, :]
    w_plus_2k = w[:, None] + 2.0 * k_s
    terms_s = w_plus_2k * pt.exp(-(w_plus_2k**2) / (2.0 * tt_s[:, None]))
    p_s = pt.sum(terms_s, axis=1) / pt.sqrt(2.0 * np.pi * (tt_s**3))
    log_p_s = pt.log(pt.maximum(p_s, 1e-300))

    # Large-time series (exact to < 1e-30 for tt >= 0.25)
    tt_l = pt.clip(tt, 0.1, 1e4)
    k_l = np.arange(1, k_large + 1, dtype=np.float64)[None, :]
    k_pi = k_l * np.pi
    terms_l = k_l * pt.exp(-0.5 * (k_pi**2) * tt_l[:, None]) * pt.sin(k_pi * w[:, None])
    p_l = np.pi * pt.sum(terms_l, axis=1)
    log_p_l = pt.log(pt.maximum(p_l, 1e-300))

    log_p_norm = pt.switch(tt < 0.25, log_p_s, log_p_l)
    log_prefactor = -v * alpha * w - 0.5 * (v * v) * t_safe - 2.0 * pt.log(alpha)
    return pt.switch(valid, log_prefactor + log_p_norm, -1e6)


def _simulate_single_wiener_euler(
    rng: np.random.Generator,
    alpha: float,
    beta: float,
    tau: float,
    delta: float,
    dt: float = 0.001,
    max_t: float = 12.0,
) -> tuple[float, int]:
    """Simulate a single Wiener diffusion trial via fine-step Euler-Maruyama."""
    x = beta * alpha
    sqrt_dt = np.sqrt(dt)
    n_steps = int(max_t / dt)
    noise = rng.standard_normal(n_steps) * sqrt_dt
    drift_step = delta * dt
    # Vectorized cumulative trajectory for fast exact first-crossing detection
    path = x + np.cumsum(drift_step + noise)
    hit_upper = np.flatnonzero(path >= alpha)
    hit_lower = np.flatnonzero(path <= 0.0)

    u_idx = int(hit_upper[0]) if len(hit_upper) > 0 else n_steps + 1
    l_idx = int(hit_lower[0]) if len(hit_lower) > 0 else n_steps + 1

    if u_idx <= l_idx and u_idx < n_steps:
        return float(tau + (u_idx + 1) * dt), 1
    if l_idx < u_idx and l_idx < n_steps:
        return float(tau + (l_idx + 1) * dt), 0
    return float(tau + max_t), int(path[-1] >= 0.5 * alpha)


def simulate_human_ai_wdm_study(
    *,
    seed: int = 20261205,
    n_participants: int = 16,
    n_trials_per_condition: int = 36,
    # Ground-truth population parameters
    mu_log_alpha: float = 0.22,        # exp(0.22) ~= 1.25 baseline caution
    delta_log_alpha_ai: float = -0.18, # AI complacency lowers caution by ~16%
    mu_tau: float = 0.28,              # 280 ms baseline non-decision time
    delta_tau_ai: float = 0.06,        # +60 ms overhead to read AI recommendation
    mu_delta_signal: float = 1.10,     # human-only stimulus discriminability
    delta_augment_ai: float = 0.35,    # true human-AI signal augmentation (+0.35 drift)
    beta_bias_ai_logit: float = 0.55,  # pre-evidence automation bias toward AI (~0.634 start point)
    lambda_advice_drift: float = 0.45, # advice-congruency drift shift (even when AI is wrong!)
    ai_accuracy: float = 0.78,
) -> SimulatedHumanAiStudy:
    """Simulate a hierarchical human-AI 2AFC choice + RT study with known truth.

    Every participant completes both:
      - Human-only baseline trials (ai_present = 0, advice_sign = 0)
      - AI-assisted trials (ai_present = 1, advice_sign in {-1, +1}, 78% accurate AI)
    """
    rng = np.random.default_rng(seed)

    # Participant-level random effects
    u_log_alpha = rng.normal(0.0, 0.14, size=n_participants)
    u_tau = rng.normal(0.0, 0.03, size=n_participants)
    u_delta = rng.normal(0.0, 0.25, size=n_participants)
    u_beta_ai = rng.normal(0.0, 0.18, size=n_participants)
    u_lambda = rng.normal(0.0, 0.15, size=n_participants)

    rows = []
    trial_id = 0
    for p in range(n_participants):
        for ai_present in (0, 1):
            for k in range(n_trials_per_condition):
                trial_id += 1
                stim_sign = 1 if (k % 2 == 0) else -1
                if ai_present == 0:
                    advice_sign = 0
                else:
                    ai_correct = rng.random() < ai_accuracy
                    advice_sign = stim_sign if ai_correct else -stim_sign

                alpha_i = float(np.exp(mu_log_alpha + u_log_alpha[p] + ai_present * delta_log_alpha_ai))
                tau_i = float(np.clip(mu_tau + u_tau[p] + ai_present * delta_tau_ai, 0.12, 0.65))

                # Starting point shifts toward AI advice (+1 -> >0.5, -1 -> <0.5, 0 -> 0.5)
                beta_logit_i = advice_sign * (beta_bias_ai_logit + u_beta_ai[p])
                beta_i = float(1.0 / (1.0 + np.exp(-beta_logit_i)))

                # Drift decomposes into true signal (baseline + augmentation) + advice-congruency shift
                sig_strength = mu_delta_signal + u_delta[p] + ai_present * delta_augment_ai
                drift_i = float(stim_sign * sig_strength + advice_sign * (lambda_advice_drift + u_lambda[p]))

                rt_i, resp_upper = _simulate_single_wiener_euler(
                    rng, alpha=alpha_i, beta=beta_i, tau=tau_i, delta=drift_i
                )
                correct = int((resp_upper == 1 and stim_sign == 1) or (resp_upper == 0 and stim_sign == -1))
                followed_ai = (
                    int((resp_upper == 1 and advice_sign == 1) or (resp_upper == 0 and advice_sign == -1))
                    if ai_present == 1
                    else -1
                )

                rows.append(
                    {
                        "trial_id": trial_id,
                        "participant_id": f"P{p + 1:02d}",
                        "ai_present": ai_present,
                        "stimulus_sign": stim_sign,
                        "advice_sign": advice_sign,
                        "ai_congruent": int(advice_sign == stim_sign) if ai_present == 1 else -1,
                        "response_upper": resp_upper,
                        "correct": correct,
                        "followed_ai": followed_ai,
                        "rt": rt_i,
                    }
                )

    truth = {
        "mu_log_alpha": mu_log_alpha,
        "delta_log_alpha_ai": delta_log_alpha_ai,
        "mu_tau": mu_tau,
        "delta_tau_ai": delta_tau_ai,
        "mu_delta_signal": mu_delta_signal,
        "delta_augment_ai": delta_augment_ai,
        "beta_bias_ai_logit": beta_bias_ai_logit,
        "lambda_advice_drift": lambda_advice_drift,
    }
    return SimulatedHumanAiStudy(trials=pd.DataFrame(rows), true_params=truth)


def build_human_ai_wdm_model(df: pd.DataFrame, spec: HumanAiWdmSpec | None = None):
    """Build the PyMC Track B Hierarchical Human-AI Wiener Diffusion MIDAS model."""
    import pymc as pm
    import pytensor.tensor as pt

    cfg = spec or HumanAiWdmSpec()

    participants = tuple(sorted(df["participant_id"].unique().tolist()))
    p_map = {pid: i for i, pid in enumerate(participants)}
    p_idx = df["participant_id"].map(p_map).to_numpy(dtype=int)

    ai_present = df["ai_present"].to_numpy(dtype=np.float64)
    stim_sign = df["stimulus_sign"].to_numpy(dtype=np.float64)
    advice_sign = df["advice_sign"].to_numpy(dtype=np.float64)
    resp_upper = df["response_upper"].to_numpy(dtype=bool)
    rt_obs = df["rt"].to_numpy(dtype=np.float64)

    # Participant-specific minimum RT bounds guarantee tau < min(RT_p) everywhere during HMC
    min_rt_by_p = np.array(
        [float(df.loc[df["participant_id"] == pid, "rt"].min()) for pid in participants],
        dtype=np.float64,
    )
    min_rt_ai_by_p = np.array(
        [
            float(
                df.loc[(df["participant_id"] == pid) & (df["ai_present"] == 1), "rt"].min()
                if ((df["participant_id"] == pid) & (df["ai_present"] == 1)).any()
                else df.loc[df["participant_id"] == pid, "rt"].min()
            )
            for pid in participants
        ],
        dtype=np.float64,
    )
    tau_cap_trial = np.where(
        ai_present > 0.5,
        cfg.tau_upper_fraction * min_rt_ai_by_p[p_idx],
        cfg.tau_upper_fraction * min_rt_by_p[p_idx],
    )

    coords = {"participant": list(participants)}

    with pm.Model(coords=coords) as model:
        # 1. Caution (alpha): baseline + AI complacency shift
        mu_log_alpha = pm.Normal("mu_log_alpha", mu=0.2, sigma=0.5)
        sigma_log_alpha = pm.HalfNormal("sigma_log_alpha", sigma=0.4)
        z_log_alpha = pm.Normal("z_log_alpha", mu=0.0, sigma=1.0, dims="participant")
        delta_log_alpha_ai = (
            pm.Normal("delta_log_alpha_ai", mu=0.0, sigma=0.5) if cfg.allow_ai_caution_shift else 0.0
        )
        alpha_trial = pt.exp(
            mu_log_alpha + z_log_alpha[p_idx] * sigma_log_alpha + ai_present * delta_log_alpha_ai
        )

        # 2. Non-decision time (tau): population mean is unrestricted by a single fast participant;
        # per-participant soft ceiling enforces tau_p < min_rt_p smoothly.
        min_rt_global = float(min_rt_by_p.min())
        mu_tau = pm.TruncatedNormal(
            "mu_tau",
            mu=min(0.24, 0.80 * min_rt_global),
            sigma=0.10,
            lower=0.05,
            upper=0.80,
        )
        sigma_tau = pm.HalfNormal("sigma_tau", sigma=0.06)
        z_tau = pm.Normal("z_tau", mu=0.0, sigma=1.0, dims="participant")
        delta_tau_ai = (
            pm.Normal("delta_tau_ai", mu=0.0, sigma=0.08) if cfg.allow_ai_nondecision_shift else 0.0
        )
        raw_tau = mu_tau + z_tau[p_idx] * sigma_tau + ai_present * delta_tau_ai
        # Smooth upper soft-bound keeps tau strictly below each participant's min RT during warmup
        slack = tau_cap_trial - raw_tau
        soft_excess = pt.softplus(-slack / 0.01) * 0.01
        tau_trial = pt.maximum(raw_tau - soft_excess, 0.03)

        # 3. Pre-evidence starting-point automation bias toward AI advice (beta)
        if cfg.allow_ai_starting_bias:
            beta_bias_ai_logit = pm.Normal("beta_bias_ai_logit", mu=0.0, sigma=1.0)
            sigma_beta_ai = pm.HalfNormal("sigma_beta_ai", sigma=0.5)
            z_beta_ai = pm.Normal("z_beta_ai", mu=0.0, sigma=1.0, dims="participant")
            beta_trial = pm.math.sigmoid(
                advice_sign * (beta_bias_ai_logit + z_beta_ai[p_idx] * sigma_beta_ai)
            )
        else:
            beta_trial = pt.full_like(ai_present, 0.5)

        # 4. Drift rate: true signal extraction + AI augmentation + advice-congruency drift shift
        mu_delta_signal = pm.Normal("mu_delta_signal", mu=1.0, sigma=1.0)
        sigma_delta_signal = pm.HalfNormal("sigma_delta_signal", sigma=0.6)
        z_delta_signal = pm.Normal("z_delta_signal", mu=0.0, sigma=1.0, dims="participant")
        delta_augment_ai = pm.Normal("delta_augment_ai", mu=0.0, sigma=0.8)

        if cfg.allow_ai_drift_shift:
            lambda_advice_drift = pm.Normal("lambda_advice_drift", mu=0.0, sigma=0.8)
            sigma_lambda = pm.HalfNormal("sigma_lambda", sigma=0.5)
            z_lambda = pm.Normal("z_lambda", mu=0.0, sigma=1.0, dims="participant")
            advice_drift = advice_sign * (lambda_advice_drift + z_lambda[p_idx] * sigma_lambda)
        else:
            advice_drift = 0.0

        drift_trial = (
            stim_sign * (mu_delta_signal + z_delta_signal[p_idx] * sigma_delta_signal + ai_present * delta_augment_ai)
            + advice_drift
        )

        # Exact auto-differentiable Navarro-Fuss Wiener First-Passage-Time log-likelihood
        logp_trials = pytensor_wiener_fpt_logpdf(
            rt=rt_obs,
            response_upper=resp_upper,
            alpha=alpha_trial,
            beta=beta_trial,
            tau=tau_trial,
            delta=drift_trial,
        )
        pm.Potential("wiener_fpt_loglik", pt.sum(logp_trials))

    return model


def fit_human_ai_wdm(
    df: pd.DataFrame,
    *,
    spec: HumanAiWdmSpec | None = None,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    cores: int | None = None,
    target_accept: float = 0.90,
    run_tier: str | None = None,
    leave_free_cores: int = 4,
    random_seed: int = 20261205,
    prefer_nutpie: bool = True,
    progressbar: bool = False,
):
    """Fit Track B Human-AI WDM MIDAS via NUTS MCMC with optional ``run_tier`` budgeting."""
    import pymc as pm

    from midas_eval.workflow import RunTier, resolve_mcmc_profile

    if run_tier is not None:
        profile = resolve_mcmc_profile(
            run_tier,
            cores=cores,
            leave_free_cores=leave_free_cores,
        )
    else:
        profile = resolve_mcmc_profile(
            RunTier.QUICK,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            leave_free_cores=leave_free_cores,
        )

    model = build_human_ai_wdm_model(df, spec=spec)
    sampler_used = "pymc"
    if prefer_nutpie:
        try:
            import nutpie  # noqa: F401

            sampler_used = "nutpie"
        except ImportError:
            sampler_used = "pymc"

    with model:
        if sampler_used == "nutpie":
            idata = pm.sample(
                draws=profile.draws,
                tune=profile.tune,
                chains=profile.chains,
                cores=profile.cores,
                random_seed=random_seed,
                nuts_sampler="nutpie",
                target_accept=profile.target_accept,
                progressbar=progressbar,
            )
        else:
            idata = pm.sample(
                draws=profile.draws,
                tune=profile.tune,
                chains=profile.chains,
                cores=profile.cores,
                target_accept=profile.target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
            )
    idata.attrs["midas_sampler"] = sampler_used
    idata.attrs["midas_run_tier"] = str(run_tier) if run_tier is not None else "custom"
    idata.attrs["midas_cores"] = profile.cores
    return model, idata
