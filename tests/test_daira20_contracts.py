"""Synthetic contract, rubric, split-integrity, and engine-guard tests for DAIRA-20 v1.1."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from midas_eval.design import audit_design_overlap, build_agent_design
from midas_eval.models.judge_bt_midas import build_pairwise_design
from midas_eval.models.unified_manifold import prepare_unified_manifold_data

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "docs" / "daira20_registry.json"
VALIDATOR_PATH = REPO_ROOT / "scripts" / "daira20" / "validate_registry.py"


def _load_validator_module():
    spec = importlib.util.spec_from_file_location("daira20_validate_registry", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_registry_retains_all_20_domains_and_passes_structural_validation() -> None:
    """All Q1..Q10 and U1..U10 IDs are retained and structurally valid under v1.1."""
    val = _load_validator_module()
    errors, data = val.validate_registry_file(REGISTRY_PATH)
    assert errors == [], f"Unexpected registry errors: {errors}"

    domains = {d["id"]: d for d in data["domains"]}
    assert len(domains) == 20
    assert data["readiness_summary"] == {
        "ready": 0,
        "contract_drafted_pending_signoff": 4,
        "exploratory_pilot_accessed": 4,
        "blocked": 12,
    }
    # Spot-check protocol/registry consistency for key amended domains
    assert domains["Q2"]["split"]["observed_fraction"] == pytest.approx(0.2)
    assert domains["Q2"]["split"]["masked_fraction"] == pytest.approx(0.8)
    assert domains["Q3"]["split"]["observed_fraction"] == pytest.approx(0.7)
    assert domains["Q7"]["is_synthetic"] is True
    assert "eurovision-votes.csv" in domains["U3"]["source"]["objects"]
    assert domains["Q10"]["readiness_status"] == "blocked"
    assert domains["U1"]["readiness_status"] == "blocked"
    for pilot_id in ("Q1", "U2", "U4", "U10"):
        assert domains[pilot_id]["readiness_status"] == "exploratory_pilot_accessed"
        assert domains[pilot_id]["data_access_status"] == "accessed_in_wave1_pilot"


def test_rubric_binary_bands_orthogonal_and_complete() -> None:
    """Synthetic rubric examples produce one unambiguous label per comparator, zero contradictions."""
    val = _load_validator_module()

    # Exact audit contradiction scenario: naive=0.70, midas=0.63 (+10% vs naive), domain=0.50 (-26% vs domain)
    card = val.evaluate_domain_scorecard(
        domain_id="SYNTH_1",
        execution_status="VALID_CONVERGED",
        score_family="binary_nll",
        midas_score=0.63,
        summary_baseline_score=0.70,
        domain_baseline_score=0.50,
    )
    assert card.vs_summary_band == "GAIN"
    assert card.vs_domain_band == "LOSS"

    # Complete boundary and gap coverage (including exact -5.0% -> INTERMEDIATE)
    assert val.classify_binary_nll_gain(1.0, 0.95) == "GAIN"         # +5.0%
    assert val.classify_binary_nll_gain(1.0, 0.965) == "INTERMEDIATE"  # +3.5%
    assert val.classify_binary_nll_gain(1.0, 0.98) == "NEAR-TIE"     # +2.0%
    assert val.classify_binary_nll_gain(1.0, 1.02) == "NEAR-TIE"     # -2.0%
    assert val.classify_binary_nll_gain(1.0, 1.035) == "INTERMEDIATE"  # -3.5%
    assert val.classify_binary_nll_gain(1.0, 1.05) == "INTERMEDIATE"   # -5.0% exact boundary
    assert val.classify_binary_nll_gain(1.0, 1.051) == "LOSS"        # -5.1%

    # Invalid / non-finite baseline and prediction handling
    assert val.classify_binary_nll_gain(0.0, 0.5) == "INVALID_BASELINE"
    assert val.classify_binary_nll_gain(-0.2, 0.5) == "INVALID_BASELINE"
    assert val.classify_binary_nll_gain(float("nan"), 0.5) == "INVALID_BASELINE"
    assert val.classify_binary_nll_gain(0.7, float("nan")) == "INVALID_PREDICTION"
    assert val.classify_binary_nll_gain(0.7, -0.01) == "INVALID_PREDICTION"

    # Failed execution cannot produce predictive wins
    failed = val.evaluate_domain_scorecard(
        domain_id="SYNTH_FAIL",
        execution_status="CONVERGENCE_FAILED",
        score_family="binary_nll",
        midas_score=0.40,
        summary_baseline_score=0.70,
        domain_baseline_score=0.50,
    )
    assert failed.vs_summary_band == "UNAVAILABLE"
    assert failed.vs_domain_band == "UNAVAILABLE"


def test_continuous_lpd_difference_invariant_to_unit_rescaling() -> None:
    """Continuous log-score difference and band are strictly unchanged under s -> ms scaling."""
    val = _load_validator_module()
    rng = np.random.default_rng(42)
    y_sec = rng.lognormal(mean=0.2, sigma=0.35, size=200)
    y_ms = y_sec * 1000.0

    def _lognormal_lpd(y: np.ndarray, mu: float, sigma: float) -> float:
        return float(
            np.mean(
                -np.log(y * sigma * math.sqrt(2.0 * math.pi))
                - 0.5 * ((np.log(y) - mu) / sigma) ** 2
            )
        )

    # Rescaling y -> 1000*y shifts mu -> mu + log(1000) and shifts every density by -log(1000)
    shift = math.log(1000.0)
    base_sec = _lognormal_lpd(y_sec, mu=0.0, sigma=0.55)
    midas_sec = _lognormal_lpd(y_sec, mu=0.2, sigma=0.35)
    base_ms = _lognormal_lpd(y_ms, mu=0.0 + shift, sigma=0.55)
    midas_ms = _lognormal_lpd(y_ms, mu=0.2 + shift, sigma=0.35)

    delta_sec = midas_sec - base_sec
    delta_ms = midas_ms - base_ms
    assert np.isclose(delta_sec, delta_ms, rtol=0.0, atol=1e-12)
    assert delta_sec > 0.1

    band_sec = val.classify_continuous_lpd_diff(base_sec, midas_sec, margin_nats=0.05)
    band_ms = val.classify_continuous_lpd_diff(base_ms, midas_ms, margin_nats=0.05)
    assert band_sec == band_ms == "GAIN"

    # Unresolved margin must fail loudly via UNRESOLVED_MARGIN
    assert val.classify_continuous_lpd_diff(base_sec, midas_sec, margin_nats=None) == "UNRESOLVED_MARGIN"


def test_fractional_outcomes_and_ties_fail_loudly_before_casting() -> None:
    """Both judge_bt_midas and unified_manifold reject fractional/tie outcomes with ValueError."""
    # 1. judge_bt_midas rejects ties (0.5), fractional floats, and NaN
    base_pairs = pd.DataFrame(
        {
            "model_a": ["M1", "M2"],
            "model_b": ["M2", "M3"],
            "judge_group": ["J1", "J2"],
            "y_a_wins": [1, 0],
            "len_a": [100, 120],
            "len_b": [95, 110],
            "fmt_a": [1, 0],
            "fmt_b": [0, 1],
        }
    )
    ok_design = build_pairwise_design(base_pairs)
    assert list(ok_design.y_a_wins) == [1, 0]

    for bad_val in (0.5, 0.75, float("nan"), 2):
        bad_df = base_pairs.copy()
        bad_df["y_a_wins"] = [1, bad_val]
        with pytest.raises(ValueError, match="strictly binary"):
            build_pairwise_design(bad_df)

    # 2. unified_manifold rejects fractional accuracy rates before int casting
    metr_df = pd.DataFrame(
        {
            "model": ["M1", "M1", "M2", "M2"],
            "suite": ["S1", "S1", "S1", "S1"],
            "task_family": ["F1", "F1", "F1", "F1"],
            "task_id": ["T1", "T2", "T1", "T2"],
            "human_minutes": [10.0, 20.0, 10.0, 20.0],
            "score_binarized": [1, 0, 0, 1],
        }
    )
    swe_df = pd.DataFrame(
        {
            "model": ["M1", "M1", "M2", "M2"],
            "scaffold": ["SC1", "SC1", "SC1", "SC1"],
            "task_family": ["R1", "R1", "R1", "R1"],
            "task_id": ["I1", "I2", "I1", "I2"],
            "score_binarized": [1, 1, 0, 1],
        }
    )
    ok_prep = prepare_unified_manifold_data(metr_df, swe_df)
    assert ok_prep.models == ("M1", "M2")

    for bad_scores in ([0.75, 0.85, 0.50, 0.25], [1.0, float("nan"), 0.0, 1.0]):
        bad_metr = metr_df.copy()
        bad_metr["score_binarized"] = bad_scores
        with pytest.raises(ValueError, match="strictly binary"):
            prepare_unified_manifold_data(bad_metr, swe_df)

        bad_swe = swe_df.copy()
        bad_swe["score_binarized"] = bad_scores
        with pytest.raises(ValueError, match="strictly binary"):
            prepare_unified_manifold_data(metr_df, bad_swe)


def test_judge_bt_zero_sum_kappa_identifiability_builds() -> None:
    """Opt-in kappa_identifiability='zero_sum' builds cleanly and rejects invalid modes."""
    pytest.importorskip("pymc")
    from midas_eval.models.judge_bt_midas import build_judge_bt_midas_model

    pairs = pd.DataFrame(
        {
            "model_a": ["A", "B", "C", "A"],
            "model_b": ["B", "C", "A", "C"],
            "judge_group": ["J1", "J2", "J3", "J1"],
            "y_a_wins": [1, 0, 1, 1],
            "len_a": [100, 110, 120, 90],
            "len_b": [95, 105, 115, 100],
            "fmt_a": [1, 0, 1, 0],
            "fmt_b": [0, 1, 0, 1],
        }
    )
    design = build_pairwise_design(pairs)
    model_zs = build_judge_bt_midas_model(design, kappa_identifiability="zero_sum")
    assert "log_kappa_raw" in model_zs.named_vars
    assert "kappa_judge" in model_zs.named_vars

    with pytest.raises(ValueError, match="kappa_identifiability"):
        build_judge_bt_midas_model(design, kappa_identifiability="unknown_mode")


def test_right_censored_row_preserves_positive_compute_cap_followup() -> None:
    """Right-censored observations with missing compute_value retain compute_cap follow-up."""
    df = pd.DataFrame(
        {
            "model": ["M1", "M1", "M2", "M2"],
            "scaffold": ["SC1", "SC1", "SC1", "SC1"],
            "suite": ["S1", "S1", "S1", "S1"],
            "task_family": ["F1", "F1", "F1", "F1"],
            "task_id": ["T1", "T2", "T1", "T2"],
            "score_binarized": [1, 0, 1, 0],
            "human_minutes": [10.0, 60.0, 10.0, 60.0],
            "compute_value": [120.0, np.nan, 95.0, np.nan],
            "compute_cap": [500.0, 500.0, 500.0, np.nan],
            "is_right_censored": [False, True, False, True],
        }
    )
    audit = audit_design_overlap(df)
    assert any("used positive `compute_cap` as observed follow-up time" in w for w in audit.warnings)
    assert any("lack both positive `compute_value` and positive `compute_cap`" in w for w in audit.warnings)

    design = build_agent_design(df)
    # Row 1 (censored with compute_cap=500) is preserved as observed right-censored follow-up!
    assert bool(design.has_compute[1]) is True
    assert bool(design.is_right_censored[1]) is True
    assert np.isclose(design.log_compute[1], math.log(500.0))
    # Row 3 (censored with neither compute_value nor compute_cap) cannot enter compute submodel
    assert bool(design.has_compute[3]) is False


def test_derived_pairs_cannot_cross_source_level_split() -> None:
    """Source-level split guard allows clean splits and rejects cross-split pair leakage."""
    val = _load_validator_module()
    source_splits = {"S1": "train", "S2": "train", "S3": "test", "S4": "test"}

    clean_pairs = [
        {"source_id_a": "S1", "source_id_b": "S2", "split": "train"},
        {"source_id_a": "S3", "source_id_b": "S4", "split": "test"},
    ]
    val.assert_pairs_respect_source_split(source_splits, clean_pairs)

    leaked_pairs = [
        {"source_id_a": "S1", "source_id_b": "S3", "split": "test"},
    ]
    with pytest.raises(ValueError, match="Split leakage"):
        val.assert_pairs_respect_source_split(source_splits, leaked_pairs)

    mismatched_label = [
        {"source_id_a": "S1", "source_id_b": "S2", "split": "test"},
    ]
    with pytest.raises(ValueError, match="Split mismatch"):
        val.assert_pairs_respect_source_split(source_splits, mismatched_label)


def test_validator_rejects_incomplete_or_accessed_entries_marked_ready() -> None:
    """Entries with missing sources, unsupported likelihoods, unresolved margins, or pilot access cannot be 'ready'."""
    val = _load_validator_module()
    base_data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    # 1. Missing/metadata-only source (Q10) marked ready -> rejected
    mut_q10 = copy.deepcopy(base_data)
    q10 = next(d for d in mut_q10["domains"] if d["id"] == "Q10")
    q10["readiness_status"] = "ready"
    q10["blockers"] = []
    errs_q10 = val.validate_registry(mut_q10)
    assert any("Q10" in e and ("source" in e or "access_type" in e or "likelihood" in e) for e in errs_q10)

    # 2. Unsupported continuous/ordinal likelihood (U5) marked ready -> rejected
    mut_u5 = copy.deepcopy(base_data)
    u5 = next(d for d in mut_u5["domains"] if d["id"] == "U5")
    u5["readiness_status"] = "ready"
    u5["blockers"] = []
    errs_u5 = val.validate_registry(mut_u5)
    assert any("U5" in e and ("likelihood" in e or "builder_supported_today" in e or "margin" in e) for e in errs_u5)

    # 3. Unresolved continuous margin (Q5) marked ready even if builder mocked supported -> rejected
    mut_q5 = copy.deepcopy(base_data)
    q5 = next(d for d in mut_q5["domains"] if d["id"] == "Q5")
    q5["readiness_status"] = "ready"
    q5["blockers"] = []
    q5["model"]["builder_supported_today"] = True
    q5["model"]["builder_api"] = "mock_supported_builder"
    errs_q5 = val.validate_registry(mut_q5)
    assert any("Q5" in e and "margin" in e for e in errs_q5)

    # 4. Already-accessed Wave 1 pilot domain (Q1) marked ready -> rejected
    mut_q1 = copy.deepcopy(base_data)
    q1 = next(d for d in mut_q1["domains"] if d["id"] == "Q1")
    q1["readiness_status"] = "ready"
    q1["blockers"] = []
    q1["scoring"]["practical_margin"] = {"type": "absolute_delta_lpd_nats_per_obs", "margin_nats": 0.05, "resolved": True}
    errs_q1 = val.validate_registry(mut_q1)
    assert any("Q1" in e and "Wave 1 pilot" in e for e in errs_q1)
