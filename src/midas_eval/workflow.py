"""Standardized MCMC run-tier ladder, core budgeting, artifact naming, and convergence triage.

General-purpose Bayesian measurement workflow utilities shared across ``midas-eval``
models (Track A Agent MIDAS, Track B Human-AI WDM, Bradley-Terry Judge MIDAS):

- 5-tier compute escalation ladder (``dry`` -> ``quick`` -> ``long`` -> ``ultra`` -> ``final``)
- Automatic CPU core headroom reservation (leaving free cores for interactive work)
- Deterministic versioned artifact stems (``{model}_v{version}_{tier}_{kind}``)
- Deterministic stratified trial subsampling for compile/smoke runs
- Exception-first convergence auditing (flagging only parameters exceeding Rhat/ESS bounds)
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd


class RunTier(StrEnum):
    """5-tier MCMC compute escalation ladder."""

    DRY = "dry"
    QUICK = "quick"
    LONG = "long"
    ULTRA = "ultra"
    FINAL = "final"


@dataclass(frozen=True)
class MCMCProfile:
    """Resolved MCMC sampling configuration and artifact-saving policy."""

    tier: RunTier
    subsample: float
    draws: int
    tune: int
    chains: int
    cores: int
    target_accept: float
    do_save: bool


_TIER_TABLE: dict[RunTier, tuple[float, int, int, int, float, bool]] = {
    # tier: (subsample, draws, tune, chains, target_accept, do_save)
    RunTier.DRY: (0.10, 25, 25, 2, 0.85, False),
    RunTier.QUICK: (1.0, 250, 500, 4, 0.90, True),
    RunTier.LONG: (1.0, 600, 1000, 4, 0.92, True),
    RunTier.ULTRA: (1.0, 1000, 2000, 8, 0.94, True),
    RunTier.FINAL: (1.0, 2000, 3000, 8, 0.95, True),
}


def resolve_mcmc_profile(
    tier: RunTier | str = RunTier.QUICK,
    *,
    draws: int | None = None,
    tune: int | None = None,
    chains: int | None = None,
    cores: int | None = None,
    target_accept: float | None = None,
    leave_free_cores: int = 4,
    total_cores: int | None = None,
    do_save: bool | None = None,
) -> MCMCProfile:
    """Resolve an ``MCMCProfile`` from a ``RunTier`` with optional explicit overrides.

    When ``cores`` is omitted, caps parallel chains to ``max(1, total_cores - leave_free_cores)``
    so long MCMC fits leave interactive headroom on developer workstations.
    """
    t = RunTier(tier) if isinstance(tier, str) else tier
    subsamp, d_draws, d_tune, d_chains, d_accept, d_save = _TIER_TABLE[t]

    r_draws = d_draws if draws is None else int(draws)
    r_tune = d_tune if tune is None else int(tune)
    r_chains = d_chains if chains is None else int(chains)
    r_accept = d_accept if target_accept is None else float(target_accept)

    if r_draws < 1 or r_tune < 1 or r_chains < 1:
        raise ValueError("draws, tune, and chains must all be >= 1")
    if not (0.5 <= r_accept < 1.0):
        raise ValueError(f"target_accept must be in [0.5, 1.0), got {r_accept}")

    avail = total_cores if total_cores is not None else (os.cpu_count() or 4)
    if cores is not None:
        if cores < 1:
            raise ValueError("cores must be >= 1")
        r_cores = min(r_chains, int(cores))
    else:
        budget = max(1, int(avail) - max(0, int(leave_free_cores)))
        r_cores = min(r_chains, budget)

    return MCMCProfile(
        tier=t,
        subsample=subsamp,
        draws=r_draws,
        tune=r_tune,
        chains=r_chains,
        cores=r_cores,
        target_accept=r_accept,
        do_save=d_save if do_save is None else bool(do_save),
    )


def artifact_stem(
    model_class: str,
    version: int,
    tier: RunTier | str,
    kind: str = "chains",
) -> str:
    """Build deterministic versioned artifact stem ``{model_class}_v{version}_{tier}_{kind}``."""
    t = RunTier(tier) if isinstance(tier, str) else tier
    clean_model = model_class.strip().replace(" ", "_")
    clean_kind = kind.strip().replace(" ", "_")
    if not clean_model or version < 1 or not clean_kind:
        raise ValueError("model_class/kind must be non-empty and version >= 1")
    return f"{clean_model}_v{version}_{t.value}_{clean_kind}"


def subsample_trials(
    df: pd.DataFrame,
    fraction: float,
    *,
    stratify_col: str | None = None,
    min_per_stratum: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically subsample trial rows for fast ``RunTier.DRY`` compile-smoke checks."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction >= 1.0 or len(df) == 0:
        return df.copy()
    if stratify_col is None or stratify_col not in df.columns:
        n_keep = max(1, round(len(df) * fraction))
        return df.sample(n=min(len(df), n_keep), random_state=seed).sort_index().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby(stratify_col, sort=True):
        n_keep = max(min_per_stratum, round(len(grp) * fraction))
        n_keep = min(len(grp), n_keep)
        chosen = rng.choice(grp.index.to_numpy(), size=n_keep, replace=False)
        parts.append(grp.loc[np.sort(chosen)])
    return pd.concat(parts, axis=0).sort_index().reset_index(drop=True)


@dataclass(frozen=True)
class ParameterConvergence:
    """Convergence metrics for a single scalar parameter coordinate."""

    name: str
    mean: float
    sd: float
    rhat: float
    ess_bulk: float


@dataclass(frozen=True)
class ConvergenceAudit:
    """Exception-first MCMC convergence audit report."""

    rhat_cutoff: float
    ess_cutoff: float
    max_divergences: int
    total_parameters: int
    nan_rhat_count: int
    n_divergences: int
    max_rhat: float
    min_ess_bulk: float
    flagged: tuple[ParameterConvergence, ...]

    @property
    def passed(self) -> bool:
        return (
            len(self.flagged) == 0
            and self.n_divergences <= self.max_divergences
            and self.nan_rhat_count == 0
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.flagged:
            return pd.DataFrame(columns=["name", "mean", "sd", "rhat", "ess_bulk"])
        return (
            pd.DataFrame([vars(r) for r in self.flagged])
            .sort_values(["rhat", "ess_bulk"], ascending=[False, True])
            .reset_index(drop=True)
        )

    def format_summary(self) -> str:
        """Render concise exception-only triage summary (never dumps converged parameters)."""
        status = "PASS" if self.passed else "FAIL"
        header = (
            f"{status}: {len(self.flagged)}/{self.total_parameters} parameters flagged "
            f"(rhat_cutoff={self.rhat_cutoff:g}, ess_cutoff={self.ess_cutoff:g}) | "
            f"max_rhat={self.max_rhat:.4f} | min_ess={self.min_ess_bulk:.1f} | "
            f"divergences={self.n_divergences} (max={self.max_divergences})"
        )
        if self.nan_rhat_count:
            header += f" | nan_rhat={self.nan_rhat_count}"
        if not self.flagged:
            return header
        return header + "\n" + self.to_dataframe().to_string(index=False, float_format=lambda x: f"{x:.4f}")


def _split_rhat_1d(arr_cd: np.ndarray) -> float:
    """Compute split-Rhat for a 2D array shaped ``(n_chains, n_draws)``."""
    n_chains, n_draws = arr_cd.shape
    if n_chains < 2 or n_draws < 4:
        return float("nan")
    half = n_draws // 2
    split = np.concatenate([arr_cd[:, :half], arr_cd[:, n_draws - half :]], axis=0)
    n = split.shape[1]
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))
    if w == 0.0:
        return 1.0 if b == 0.0 else float("inf")
    var_hat = ((n - 1.0) / n) * w + (1.0 / n) * b
    return float(np.sqrt(var_hat / w))


def _bulk_ess_1d(arr_cd: np.ndarray) -> float:
    """Compute bulk ESS via FFT autocorrelation with Geyer initial-positive truncation."""
    n_chains, n_draws = arr_cd.shape
    if n_draws < 4:
        return float("nan")
    centered = arr_cd - np.mean(arr_cd, axis=1, keepdims=True)
    chain_vars = np.var(arr_cd, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    if w <= 0.0:
        return float(n_chains * n_draws)
    n_fft = 1 << int(np.ceil(np.log2(2 * n_draws)))
    fft_v = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_v * np.conjugate(fft_v), n=n_fft, axis=1)[:, :n_draws] / n_draws
    mean_acov = np.mean(acov, axis=0)
    var_hat = (
        ((n_draws - 1.0) / n_draws) * w + float(np.var(np.mean(arr_cd, axis=1), ddof=1))
        if n_chains > 1
        else w
    )
    if var_hat <= 0.0:
        return float(n_chains * n_draws)
    rho = 1.0 - (w - mean_acov) / var_hat
    rho[0] = 1.0
    tau = -1.0
    for t in range((n_draws - 1) // 2):
        pair = float(rho[2 * t] + rho[2 * t + 1])
        if pair < 0.0:
            break
        tau += 2.0 * pair
    tau = max(tau, 1.0)
    return float(min(n_chains * n_draws, (n_chains * n_draws) / tau))


def audit_idata_convergence(
    idata: Any,
    *,
    rhat_cutoff: float = 1.05,
    ess_cutoff: float = 100.0,
    max_divergences: int = 0,
    var_names: Sequence[str] | None = None,
    ignore_constant: bool = True,
) -> ConvergenceAudit:
    """Run exception-first convergence triage directly on an ArviZ InferenceData/DataTree.

    Expects ``idata.posterior`` (mapping variable names to arrays whose leading axes
    are ``(chain, draw, ...)``) and optional ``idata.sample_stats["diverging"]``.
    """
    posterior = getattr(idata, "posterior", None)
    if posterior is None:
        raise ValueError("idata must expose a `.posterior` dataset or mapping")

    names = list(var_names) if var_names is not None else list(posterior.data_vars)
    flagged: list[ParameterConvergence] = []
    total = 0
    nan_count = 0
    max_rhat = 0.0
    min_ess = float("inf")

    for var in names:
        da = posterior[var]
        arr = np.asarray(da.values if hasattr(da, "values") else da, dtype=float)
        if arr.ndim < 2:
            continue
        trailing = arr.shape[2:]
        flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
        for flat_idx in range(flat.shape[2]):
            sl = flat[:, :, flat_idx]
            if ignore_constant and float(np.ptp(sl)) == 0.0:
                continue
            total += 1
            if trailing:
                coord_idx = np.unravel_index(flat_idx, trailing)
                label = f"{var}[{','.join(str(i) for i in coord_idx)}]"
            else:
                label = str(var)
            rhat = _split_rhat_1d(sl)
            ess = _bulk_ess_1d(sl)
            if np.isnan(rhat):
                nan_count += 1
            else:
                max_rhat = max(max_rhat, rhat)
            if not np.isnan(ess):
                min_ess = min(min_ess, ess)
            if (not np.isnan(rhat) and rhat >= rhat_cutoff) or (not np.isnan(ess) and ess < ess_cutoff):
                flagged.append(
                    ParameterConvergence(
                        name=label,
                        mean=float(np.mean(sl)),
                        sd=float(np.std(sl, ddof=1)),
                        rhat=rhat,
                        ess_bulk=ess,
                    )
                )

    n_div = 0
    sample_stats = getattr(idata, "sample_stats", None)
    if sample_stats is not None and "diverging" in sample_stats:
        div_da = sample_stats["diverging"]
        n_div = int(np.sum(np.asarray(div_da.values if hasattr(div_da, "values") else div_da)))

    return ConvergenceAudit(
        rhat_cutoff=float(rhat_cutoff),
        ess_cutoff=float(ess_cutoff),
        max_divergences=int(max_divergences),
        total_parameters=total,
        nan_rhat_count=nan_count,
        n_divergences=n_div,
        max_rhat=max_rhat if total > 0 and nan_count < total else float("nan"),
        min_ess_bulk=min_ess if np.isfinite(min_ess) else float("nan"),
        flagged=tuple(flagged),
    )
