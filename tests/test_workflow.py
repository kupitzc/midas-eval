"""Tests for midas_eval.workflow run-tier ladder, core budgeting, subsampling, and convergence audit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from midas_eval import (
    RunTier,
    artifact_stem,
    audit_idata_convergence,
    resolve_mcmc_profile,
    subsample_trials,
)


class _FakePosterior:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._arrays = arrays
        self.data_vars = list(arrays.keys())

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]


def test_resolve_mcmc_profile_tiers_and_core_headroom() -> None:
    dry = resolve_mcmc_profile(RunTier.DRY, total_cores=16)
    assert dry.tier == RunTier.DRY
    assert dry.subsample == 0.10
    assert dry.do_save is False
    assert dry.chains == 2
    assert dry.cores == 2

    ultra = resolve_mcmc_profile("ultra", total_cores=12, leave_free_cores=4)
    assert ultra.chains == 8
    assert ultra.cores == 8
    assert ultra.do_save is True

    # Core headroom caps cores when machine has fewer available cores than chains
    capped = resolve_mcmc_profile("ultra", total_cores=6, leave_free_cores=4)
    assert capped.cores == 2

    explicit = resolve_mcmc_profile("quick", draws=123, chains=3, cores=2, do_save=False)
    assert explicit.draws == 123
    assert explicit.chains == 3
    assert explicit.cores == 2
    assert explicit.do_save is False

    with pytest.raises(ValueError, match="target_accept"):
        resolve_mcmc_profile("quick", target_accept=1.0)


def test_artifact_stem_and_stratified_subsampling() -> None:
    assert artifact_stem("agent_midas", 2, RunTier.ULTRA, "chains") == "agent_midas_v2_ultra_chains"
    assert artifact_stem("wdm", 1, "dry", "pp") == "wdm_v1_dry_pp"

    df = pd.DataFrame(
        {
            "task_family": ["coding"] * 40 + ["math"] * 40 + ["research"] * 20,
            "score": np.arange(100),
        }
    )
    sub1 = subsample_trials(df, 0.2, stratify_col="task_family", seed=7)
    sub2 = subsample_trials(df, 0.2, stratify_col="task_family", seed=7)
    assert len(sub1) == 20
    assert set(sub1["task_family"]) == {"coding", "math", "research"}
    assert sub1.equals(sub2)


def test_audit_idata_convergence_exception_only_behavior() -> None:
    rng = np.random.default_rng(11)
    # Shape: (chains=4, draws=500, ...)
    good_scalar = rng.normal(0.0, 1.0, size=(4, 500))
    good_vec = rng.normal(0.5, 0.2, size=(4, 500, 3))
    const_node = np.ones((4, 500))
    bad_scalar = np.stack(
        [
            rng.normal(-3.0, 0.1, 500),
            rng.normal(-3.0, 0.1, 500),
            rng.normal(3.0, 0.1, 500),
            rng.normal(3.0, 0.1, 500),
        ],
        axis=0,
    )

    clean_idata = SimpleNamespace(
        posterior=_FakePosterior({"alpha": good_scalar, "theta": good_vec, "pinned": const_node}),
        sample_stats={"diverging": np.zeros((4, 500), dtype=int)},
    )
    clean_audit = audit_idata_convergence(clean_idata, rhat_cutoff=1.05, ess_cutoff=100.0)
    assert clean_audit.passed
    assert clean_audit.total_parameters == 4  # pinned constant excluded
    assert clean_audit.n_divergences == 0
    assert clean_audit.format_summary().startswith("PASS:")

    bad_idata = SimpleNamespace(
        posterior=_FakePosterior({"alpha": good_scalar, "stuck": bad_scalar}),
        sample_stats={"diverging": np.array([[0, 1], [0, 0]])},
    )
    bad_audit = audit_idata_convergence(bad_idata, rhat_cutoff=1.05, ess_cutoff=100.0)
    assert not bad_audit.passed
    assert [p.name for p in bad_audit.flagged] == ["stuck"]
    assert bad_audit.n_divergences == 1
    assert "FAIL:" in bad_audit.format_summary()
    assert "stuck" in bad_audit.format_summary()
    assert "alpha" not in bad_audit.format_summary()
