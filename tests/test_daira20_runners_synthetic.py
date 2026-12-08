"""Synthetic end-to-end contract and builder tests for DAIRA-20 D01-D05 (zero real data)."""

from __future__ import annotations

import copy
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "daira20"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common
import run_q2_verbagg as q2
import run_q3_lichess as q3
import run_q6_cipriani as q6
import run_u3_eurovision as u3
import validate_registry as val

from midas_eval.design import audit_design_overlap, audit_entity_item_graph, build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig, build_agent_midas_model
from midas_eval.models.judge_bt_midas import (
    build_judge_bt_midas_model,
    build_pairwise_design,
    fit_judge_bt_midas,
)

REGISTRY_PATH = REPO_ROOT / "docs" / "daira20_registry.json"


# ---------------------------------------------------------------------------
# D01: Hardened validator counterexamples, posterior mixing, retry & bootstrap
# ---------------------------------------------------------------------------
def test_d01_validator_rejects_mira_counterexamples() -> None:
    """Exact R01 D01 counterexamples MUST fail validation loudly."""
    r = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert val.validate_registry(r, repo_root=REPO_ROOT) == []

    # 1. Flipping pending -> ready WITHOUT author_signoff MUST fail
    p_no_signoff = copy.deepcopy(r)
    n_pending = 0
    for d in p_no_signoff["domains"]:
        if d["readiness_status"] == "contract_drafted_pending_signoff":
            d["readiness_status"] = "ready"
            n_pending += 1
    p_no_signoff["readiness_summary"].update(ready=n_pending, contract_drafted_pending_signoff=0)
    errs_signoff = val.validate_registry(p_no_signoff, repo_root=REPO_ROOT)
    assert len(errs_signoff) >= n_pending
    assert all("author_signoff" in e for e in errs_signoff)

    # 2. Out-of-bounds fractions (1.2 / -0.2), empty strings, empty builder_config, mutable pin
    p_bad = copy.deepcopy(p_no_signoff)
    for d in p_bad["domains"]:
        if d["readiness_status"] == "ready":
            d["author_signoff"] = {
                "signed_off": True,
                "author": "Synthetic Test",
                "date": "2026-12-07",
                "prior_access_confirmed": True,
            }
    assert val.validate_registry(p_bad, repo_root=REPO_ROOT) == []

    q2_entry = next(d for d in p_bad["domains"] if d["id"] == "Q2")
    q2_entry["split"].update(observed_fraction=1.2, masked_fraction=-0.2, strategy="", cutoff_or_mask_rule="")
    q2_entry["scoring"]["primary_endpoint"] = ""
    q2_entry["model"]["builder_config"] = {}
    q2_entry["source"]["immutable_pin"] = "vincentarelbundock/Rdatasets@master"

    errs_bad = val.validate_registry(p_bad, repo_root=REPO_ROOT)
    assert any("observed_fraction" in e for e in errs_bad)
    assert any("masked_fraction" in e for e in errs_bad)
    assert any("split.strategy" in e for e in errs_bad)
    assert any("cutoff_or_mask_rule" in e for e in errs_bad)
    assert any("primary_endpoint" in e for e in errs_bad)
    assert any("builder_config" in e for e in errs_bad)
    assert any("immutable_pin" in e for e in errs_bad)


def test_d01_marginal_posterior_mixing_and_cluster_bootstrap_and_retry() -> None:
    """Verify marginal p_bar before log-loss, cluster-level resampling, and target_accept retry."""
    # 1. Marginal probability mixing: draws p=[0.2, 0.8] -> p_bar=0.5 -> NLL=log(2)
    #    (strictly distinct from mean conditional NLL = -0.5*(log(0.2)+log(0.8)) = 0.9163!)
    p_draws = np.array([[0.2], [0.8]])
    y = np.array([1.0])
    mean_nll, _, p_bar = common.marginal_binary_nll_from_draws(y, p_draws)
    assert np.isclose(p_bar[0], 0.5)
    assert np.isclose(mean_nll, math.log(2.0), atol=1e-12)
    mean_cond_nll = float(np.mean(-np.log(p_draws)))
    assert abs(mean_nll - mean_cond_nll) > 0.2

    # 2. Cluster bootstrap resamples identical units across repeated folds/seeds
    clusters = ["P1", "P1", "P2", "P2", "P3", "P3"]
    base_l = np.array([0.7, 0.7, 0.6, 0.6, 0.8, 0.8])
    mid_l = np.array([0.5, 0.5, 0.5, 0.5, 0.6, 0.6])
    b1 = common.paired_cluster_bootstrap_diff(clusters, base_l, mid_l, seed=20261207, n_boot=500)
    b2 = common.paired_cluster_bootstrap_diff(clusters, base_l, mid_l, seed=20261207, n_boot=500)
    assert b1["n_clusters"] == 3  # NOT 6!
    assert b1 == b2  # deterministic under frozen seed

    # 3. fit_judge_bt_midas honors target_accept parameter (fixes D01 line 240 hardcoding)
    sig = inspect.signature(fit_judge_bt_midas)
    assert "target_accept" in sig.parameters
    assert sig.parameters["target_accept"].default == 0.90

    # 4. Retry schedule escalates 0.90 -> 0.95 on convergence failure, and stops on Attempt 1 runtime cap
    seen_targets: list[float] = []

    def _mock_fit_fail_then_pass(chains, tune, draws, target_accept, seed):
        seen_targets.append(target_accept)
        rng = np.random.default_rng(seed)
        if len(seen_targets) == 1:
            # Force strongly separated chains -> finite R-hat >> 1.02 without zero-variance warning
            vals = np.stack([rng.normal(-5.0, 0.05, size=50), rng.normal(5.0, 0.05, size=50)])
        else:
            vals = rng.normal(0.0, 1.0, size=(4, 400))
        import arviz as az

        return az.from_dict(
            {"posterior": {"mu_acc": vals}, "sample_stats": {"diverging": np.zeros_like(vals, dtype=bool)}}
        )

    st, _, logs = common.run_with_convergence_retry(
        _mock_fit_fail_then_pass,
        headline_vars=["mu_acc"],
        attempts=[
            {"attempt": 1, "chains": 2, "tune": 10, "draws": 50, "target_accept": 0.90, "sampler_seed": 1, "runtime_cap_sec": 60.0},
            {"attempt": 2, "chains": 4, "tune": 10, "draws": 400, "target_accept": 0.95, "sampler_seed": 2, "runtime_cap_sec": 60.0},
        ],
    )
    assert seen_targets == [0.90, 0.95]
    assert st == "VALID_CONVERGED"
    assert len(logs) == 2

    # Attempt 1 hitting runtime cap terminates immediately with RUNTIME_CAPPED (zero Attempt 2)
    cap_calls = 0

    def _mock_fit_slow(chains, tune, draws, target_accept, seed):
        nonlocal cap_calls
        cap_calls += 1
        import arviz as az

        return az.from_dict(
            {
                "posterior": {"mu_acc": np.random.default_rng(seed).normal(size=(2, 50))},
                "sample_stats": {"diverging": np.zeros((2, 50), dtype=bool)},
            }
        )

    st_cap, _, logs_cap = common.run_with_convergence_retry(
        _mock_fit_slow,
        headline_vars=["mu_acc"],
        attempts=[
            {"attempt": 1, "chains": 2, "tune": 10, "draws": 50, "target_accept": 0.90, "sampler_seed": 1, "runtime_cap_sec": -1.0},
            {"attempt": 2, "chains": 2, "tune": 10, "draws": 50, "target_accept": 0.95, "sampler_seed": 2, "runtime_cap_sec": 60.0},
        ],
    )
    assert st_cap == "RUNTIME_CAPPED"
    assert cap_calls == 1
    assert len(logs_cap) == 1


# ---------------------------------------------------------------------------
# D02: Q2 VerbAgg synthetic contract, exact mask sizes & posterior parity
# ---------------------------------------------------------------------------
def test_d02_q2_verbagg_synthetic_mask_baselines_and_builder_parity() -> None:
    """Verify Q2 cleaning, exact forced-coverage masks, Rasch baseline, and PyMC build + prediction."""
    # Exact nearest-integer target verification on full 316 x 24 = 7,584 synthetic grid
    full_grid = pd.DataFrame(
        [
            {"model": f"P{p:03d}", "task_id": f"I{i:02d}"}
            for p in range(316)
            for i in range(24)
        ]
    )
    m20 = q2.make_q2_cell_mask(full_grid, observed_fraction=0.20, seed=101)
    m50 = q2.make_q2_cell_mask(full_grid, observed_fraction=0.50, seed=101)
    assert int(m20.sum()) == 1517
    assert int(m50.sum()) == 3792
    assert full_grid.loc[m20, "model"].nunique() == 316
    assert full_grid.loc[m20, "task_id"].nunique() == 24

    # Smaller unequal-ID synthetic VerbAgg dataset
    rng = np.random.default_rng(7)
    rows = []
    for p in range(12):
        for i in range(6):
            if p == 11 and i == 5:
                continue  # unequal item coverage per person
            logit = 0.5 * (p - 5.5) / 3.0 - 0.6 * (i - 2.5)
            y_bin = int(rng.uniform() < expit(logit))
            rows.append(
                {
                    "id": f"P{p:02d}",
                    "item": f"I{i:02d}",
                    "btype": "curse" if i < 3 else "scold",
                    "situ": "self" if i % 2 == 0 else "other",
                    "mode": "want" if i < 3 else "do",
                    "r2": "Y" if y_bin == 1 else "N",
                }
            )
    raw = pd.DataFrame(rows)
    clean_df, meta = q2.clean_verbagg_df(raw)
    assert meta["n_clean"] == len(raw)

    # Reject unknown r2 labels and duplicate (id, item) loudly
    bad_label = raw.copy()
    bad_label.loc[0, "r2"] = "MAYBE"
    with pytest.raises(ValueError, match="invalid labels"):
        q2.clean_verbagg_df(bad_label)

    dup_df = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        q2.clean_verbagg_df(dup_df)

    mask = q2.make_q2_cell_mask(clean_df, observed_fraction=0.40, seed=101)
    train_df = clean_df.loc[mask].reset_index(drop=True)
    test_df = clean_df.loc[~mask].reset_index(drop=True)
    base = q2.fit_q2_baselines(train_df, test_df, seed=101)
    assert base["rasch_converged"] is True
    assert base["selected_rasch_l2"] in q2.Q2_RASCH_L2_GRID

    # Real Engine A builder build check + direct independent formula parity on train-derived labels
    design = build_agent_design(train_df, drop_fatal_errors=False)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=True,
        include_suite_effects=False,
        include_task_family_effects=True,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )
    pytest.importorskip("pymc")
    model = build_agent_midas_model(design, config=cfg)
    assert "y_obs" in [v.name for v in model.observed_RVs]

    # Independent posterior predictive parity check using known mock posterior draws
    S = 4
    mu = np.array([0.1, -0.2, 0.3, 0.0])
    theta = np.linspace(-0.5, 0.5, len(design.models))[None, :] + np.zeros((S, 1))
    v_task = np.linspace(0.4, -0.4, len(design.tasks))[None, :] + np.zeros((S, 1))
    fake_idata = SimpleNamespace(
        posterior={
            "mu_acc": SimpleNamespace(values=mu[None, :]),
            "theta": SimpleNamespace(values=theta[None, :, :]),
            "sigma_theta": SimpleNamespace(values=np.full((1, S), 0.5)),
            "v_task_acc": SimpleNamespace(values=v_task[None, :, :]),
            "sigma_task_acc": SimpleNamespace(values=np.full((1, S), 0.5)),
        }
    )
    p_draws = common.predict_agent_midas_draws(
        fake_idata,
        design,
        test_df.iloc[:3],
        include_scaffold_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
    )
    m_map = {k: i for i, k in enumerate(design.models)}
    t_map = {k: i for i, k in enumerate(design.tasks)}
    for j in range(3):
        expected = expit(mu + theta[:, m_map[test_df.loc[j, "model"]]] + v_task[:, t_map[test_df.loc[j, "task_id"]]])
        assert np.allclose(p_draws[:, j], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# D03: Q3 Lichess synthetic information-time cutoff, time_increment & unseen
# ---------------------------------------------------------------------------
def test_d03_q3_lichess_temporal_cutoff_schema_and_builder() -> None:
    """Verify Q3 time_increment parsing, end_time > cutoff exclusion, and equal-info vs Glicko baselines."""
    assert q3.parse_time_control_bucket("1+0") == "bullet"
    assert q3.parse_time_control_bucket("5+0") == "blitz"
    assert q3.parse_time_control_bucket("10+0") == "rapid"
    assert q3.parse_time_control_bucket("30+0") == "classical"
    with pytest.raises(ValueError, match="Malformed"):
        q3.parse_time_control_bucket("invalid_tc")

    # Build synthetic chronological fixture including:
    # - 1 unrated game, 1 draw, 1 training game ending AFTER chronological cutoff, 1 unseen test player & unseen tc
    games = []
    players = ["A", "B", "C", "D", "E"]
    for g in range(30):
        wa = players[g % 5]
        bb = players[(g + 1 + ((g // 5) % 4)) % 5]
        start_t = float(1000 + g * 10)
        # Game 15 starts before cutoff (1000 + 20*10 = 1200) but ENDS after cutoff -> MUST be excluded from train!
        end_t = 1500.0 if g == 15 else start_t + 5.0
        games.append(
            {
                "game_id": f"G{g:03d}",
                "rated": True,
                "start_time": start_t,
                "end_time": end_t,
                "winner": "white" if g % 3 != 0 else "black",
                "time_increment": "5+0" if g < 28 else "30+0",  # classical appears only in test!
                "white_id": wa if g < 29 else "UNSEEN_NEW_PLAYER",
                "black_id": bb,
                "white_rating": 1600.0 + 30.0 * (g % 5),
                "black_rating": 1550.0 + 20.0 * ((g + 1) % 5),
            }
        )
    games.append({**games[0], "game_id": "G_UNRATED", "rated": False})
    games.append({**games[0], "game_id": "G_DRAW", "winner": "draw"})
    raw = pd.DataFrame(games)

    # Duplicate game_id rejected loudly
    with pytest.raises(ValueError, match="duplicate game_id"):
        q3.clean_lichess_df(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))

    clean_df, meta = q3.clean_lichess_df(raw)
    assert meta["n_unrated_excluded"] == 1
    assert meta["n_draws_excluded"] == 1
    assert meta["n_decisive_clean"] == 30

    train_df, test_df, sinfo = q3.split_lichess_chronological(clean_df, train_fraction=0.70)
    assert sinfo["n_excluded_ending_after_cutoff"] == 1
    assert "G015" not in set(train_df["game_id"])
    assert (train_df["end_time"] <= sinfo["cutoff_start_time"]).all()

    base = q3.fit_q3_baselines(train_df, test_df)
    assert len(base["p_domain_equal_info"]) == len(test_df)
    assert len(base["p_richer_info_glicko"]) == len(test_df)
    assert np.all((base["p_domain_equal_info"] > 0) & (base["p_domain_equal_info"] < 1))

    # Real Engine B builder with unused style/self disabled + unseen player/context marginalization
    train_design = build_pairwise_design(train_df, judge_col="judge_group", require_style_cols=False)
    pytest.importorskip("pymc")
    model = build_judge_bt_midas_model(
        train_design,
        include_style_covariates=False,
        include_position_bias=True,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
    )
    assert "beta_len" not in model.named_vars
    assert "beta_self" not in model.named_vars
    assert "beta_pos" in model.named_vars

    S = 10
    fake_idata = SimpleNamespace(
        posterior={
            "theta": SimpleNamespace(values=np.zeros((1, S, len(train_design.models)))),
            "sigma_theta": SimpleNamespace(values=np.full((1, S), 0.8)),
            "beta_pos": SimpleNamespace(values=np.full((1, S, len(train_design.judges)), 0.15)),
        }
    )
    p_draws = common.predict_judge_bt_draws(
        fake_idata, train_design, test_df, judge_col="judge_group", include_position_bias=True, include_judge_temperature=False
    )
    assert p_draws.shape == (S, len(test_df))
    assert np.all(np.isfinite(p_draws))


# ---------------------------------------------------------------------------
# D04: Q6 Cipriani NMA score counterexample, graph connectedness & exact counts
# ---------------------------------------------------------------------------
def test_d04_q6_cipriani_score_counterexample_graph_and_folds() -> None:
    """Verify exact n=2,r=1,p=0.5 score separation, disconnected graph catch, and arm folds."""
    # 1. Exact Mira D04 counterexample: marginal patient NLL vs count NLL/n at n=2, r=1, p=0.5
    r_ex = np.array([1.0])
    n_ex = np.array([2.0])
    p_ex = np.array([0.5])
    marg_nll, _ = q6.marginal_patient_binary_nll(r_ex, n_ex, p_ex)
    count_lpd, _ = q6.joint_binomial_count_lpd_per_arm(r_ex, n_ex, np.array([[0.5]]))
    assert np.isclose(marg_nll, math.log(2.0), atol=1e-6)  # 0.693147
    assert np.isclose(-count_lpd / 2.0, 0.5 * math.log(2.0), atol=1e-6)  # 0.346574

    # 2. Invalid counts fail loudly; repeated same-(StudyID, Drug) multi-dose arms pool cleanly
    for bad_arm in [
        {"StudyID": "S1", "Drug": "D1", "responders": -1, "randomized_n": 10},
        {"StudyID": "S1", "Drug": "D1", "responders": 1.5, "randomized_n": 10},
        {"StudyID": "S1", "Drug": "D1", "responders": 11, "randomized_n": 10},
        {"StudyID": "S1", "Drug": "D1", "responders": 0, "randomized_n": 0},
    ]:
        with pytest.raises(ValueError):
            q6.clean_cipriani_arms_df(pd.DataFrame([bad_arm]))

    # 3. Disconnected Drug x StudyID graph caught by audit_entity_item_graph even if single suite passes
    disc_arms = pd.DataFrame(
        [
            {"StudyID": "S1", "Drug": "D1", "responders": 4, "randomized_n": 10},
            {"StudyID": "S1", "Drug": "D2", "responders": 6, "randomized_n": 10},
            {"StudyID": "S2", "Drug": "D3", "responders": 3, "randomized_n": 10},
            {"StudyID": "S2", "Drug": "D4", "responders": 7, "randomized_n": 10},
        ]
    )
    disc_trials = q6.expand_arms_to_binary_trials(disc_arms)
    ov = audit_design_overlap(disc_trials)
    assert ov.model_suite_connected is True  # single suite passes old overlap check!
    g_disc = audit_entity_item_graph(disc_arms, entity_col="Drug", item_col="StudyID")
    assert g_disc.is_connected is False
    assert g_disc.n_components == 2

    # 4. Connected network with repeated multi-dose arm, singleton study, rare drug, and 6-arm study
    arms_raw = pd.DataFrame(
        [
            # Repeated multi-dose arm (S1, D1): 3/10 + 5/10 -> pooled 8/20
            {"StudyID": "S1", "Drug": "D1", "responders": 3, "randomized_n": 10},
            {"StudyID": "S1", "Drug": "D1", "responders": 5, "randomized_n": 10},
            {"StudyID": "S1", "Drug": "D2", "responders": 6, "randomized_n": 20},
            {"StudyID": "S2", "Drug": "D2", "responders": 8, "randomized_n": 20},
            {"StudyID": "S2", "Drug": "D3", "responders": 10, "randomized_n": 20},
            {"StudyID": "S3", "Drug": "D1", "responders": 9, "randomized_n": 20},
            {"StudyID": "S3", "Drug": "D3", "responders": 12, "randomized_n": 20},
            # 6-arm study (> 5 folds)
            {"StudyID": "S4", "Drug": "D1", "responders": 5, "randomized_n": 15},
            {"StudyID": "S4", "Drug": "D2", "responders": 6, "randomized_n": 15},
            {"StudyID": "S4", "Drug": "D3", "responders": 7, "randomized_n": 15},
            {"StudyID": "S4", "Drug": "D4", "responders": 8, "randomized_n": 15},
            {"StudyID": "S4", "Drug": "D5", "responders": 9, "randomized_n": 15},
            {"StudyID": "S4", "Drug": "D_RARE", "responders": 4, "randomized_n": 15},  # appears only once!
            {"StudyID": "S5", "Drug": "D4", "responders": 10, "randomized_n": 20},
            {"StudyID": "S5", "Drug": "D5", "responders": 11, "randomized_n": 20},
            # Singleton study (only 1 arm)
            {"StudyID": "S_SINGLE", "Drug": "D1", "responders": 5, "randomized_n": 10},
        ]
    )
    clean_arms, cmeta = q6.clean_cipriani_arms_df(arms_raw)
    assert cmeta["n_repeated_dose_arms_pooled"] == 1
    s1_d1 = clean_arms.loc[(clean_arms["StudyID"] == "S1") & (clean_arms["Drug"] == "D1")].iloc[0]
    assert (int(s1_d1["responders"]), int(s1_d1["randomized_n"])) == (8, 20)

    folds, finfo = q6.make_q6_arm_completion_folds(clean_arms, n_folds=5, seed=101)
    assert finfo["n_singleton_study_arms"] == 1
    assert finfo["n_rare_drug_arms"] == 1
    # Verify every test fold retains >= 1 train arm for every test arm's StudyID AND Drug
    for f in range(5):
        val_m = folds == f
        tr = clean_arms.loc[~val_m]
        te = clean_arms.loc[val_m]
        assert set(te["StudyID"]).issubset(set(tr["StudyID"]))
        assert set(te["Drug"]).issubset(set(tr["Drug"]))

    # Verify exact expansion parity with agent_midas Binomial aggregation & arm-based baseline
    tr0 = clean_arms.loc[folds != 0].reset_index(drop=True)
    te0 = clean_arms.loc[folds == 0].reset_index(drop=True)
    tr_trials = q6.expand_arms_to_binary_trials(tr0)
    assert len(tr_trials) == int(tr0["randomized_n"].sum())
    assert int(tr_trials["score_binarized"].sum()) == int(tr0["responders"].sum())

    base = q6.fit_q6_baselines(tr0, te0, seed=101)
    assert base["domain_converged"] is True
    assert len(base["p_domain"]) == len(te0)


# ---------------------------------------------------------------------------
# D05: U3 Eurovision synthetic ballot join, whole-ballot split & swap parity
# ---------------------------------------------------------------------------
def test_d05_u3_eurovision_ballots_split_and_orientation_invariance() -> None:
    """Verify U3 complete ballots, duplicate/self-vote/tie filtering, and exact (A,B) swap invariance."""
    entries = pd.DataFrame(
        [
            {"year": 2018, "section": "grand-final", "artist_country": c}
            for c in ("Sweden", "Italy", "Israel", "Cyprus")
        ]
    )
    votes_rows = []
    voters = ["France", "Germany", "Spain", "UK", "Poland", "Norway", "Greece", "Malta", "Austria", "Belgium"]
    for v_idx, voter in enumerate(voters):
        for ch in ("J", "T"):
            # Award 12 to Israel, 10 to Cyprus, 8 to Sweden (Italy gets structural 0!)
            votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": ch, "from_country": voter, "to_country": "Israel", "points": 12 if v_idx % 2 == 0 else 10, "duplicate": ""})
            votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": ch, "from_country": voter, "to_country": "Cyprus", "points": 10 if v_idx % 2 == 0 else 12, "duplicate": ""})
            votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": ch, "from_country": voter, "to_country": "Sweden", "points": 8, "duplicate": ""})
    # Add 1 duplicate-flagged row, 1 repeated key, and 1 self-vote
    votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "France", "to_country": "Israel", "points": 12, "duplicate": "x"})
    votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "France", "to_country": "Israel", "points": 12, "duplicate": ""})
    votes_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Israel", "to_country": "Israel", "points": 12, "duplicate": ""})
    votes = pd.DataFrame(votes_rows)

    ballots_df, meta = u3.prepare_eurovision_ballots(entries, votes, min_year=2016, max_year=2019)
    assert meta["n_duplicate_flagged_dropped"] == 1
    assert meta["n_duplicate_keys_dropped"] == 1
    assert meta["n_self_votes_excluded"] == 1
    assert meta["n_structural_zeros_added"] == 20  # Italy gets 0 on all 20 observed ballots!
    assert meta["n_ballots"] == 20

    # Whole-ballot 5-fold assignment BEFORE pair expansion
    b_folds = u3.assign_whole_ballot_folds(ballots_df, n_folds=5, seed=101)
    split_map = {bid: ("test" if fold == 0 else "train") for bid, fold in b_folds.items()}
    pairs_all, _ = u3.expand_ballots_to_pairs(ballots_df, split_map)
    train_pairs = pairs_all.loc[pairs_all["split"] == "train"].reset_index(drop=True)
    test_pairs = pairs_all.loc[pairs_all["split"] == "test"].reset_index(drop=True)
    assert set(train_pairs["ballot_id"]).isdisjoint(set(test_pairs["ballot_id"]))

    train_ballots = ballots_df.loc[ballots_df["ballot_id"].isin(set(train_pairs["ballot_id"]))].reset_index(drop=True)
    base = u3.fit_u3_baselines(train_ballots, train_pairs, test_pairs, seed=101)
    assert len(base["p_domain"]) == len(test_pairs)

    # Narrowed orientation-invariant model build & exact (A, B) swap parity check!
    design_fwd = build_pairwise_design(train_pairs, judge_col="jury_or_televoting", require_style_cols=False)
    swapped_train = train_pairs.copy()
    swapped_train["model_a"], swapped_train["model_b"] = train_pairs["model_b"], train_pairs["model_a"]
    swapped_train["y_a_wins"] = 1 - train_pairs["y_a_wins"]
    design_rev = build_pairwise_design(swapped_train, judge_col="jury_or_televoting", require_style_cols=False)

    pytest.importorskip("pymc")
    m_fwd = build_judge_bt_midas_model(
        design_fwd,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
    )
    m_rev = build_judge_bt_midas_model(
        design_rev,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
    )
    assert "beta_pos" not in m_fwd.named_vars
    pt_test = m_fwd.initial_point()
    assert np.isclose(m_fwd.compile_logp()(pt_test), m_rev.compile_logp()(pt_test), atol=1e-10)

    # Direct formula & swap parity in predict_judge_bt_draws
    S = 5
    theta = np.linspace(-0.8, 0.8, len(design_fwd.models))[None, :] + np.zeros((S, 1))
    kappa = np.array([[0.8, 1.25]] * S)
    fake_idata = SimpleNamespace(
        posterior={
            "theta": SimpleNamespace(values=theta[None, :, :]),
            "sigma_theta": SimpleNamespace(values=np.full((1, S), 0.7)),
            "kappa_judge": SimpleNamespace(values=kappa[None, :, :]),
        }
    )
    p_fwd = common.predict_judge_bt_draws(
        fake_idata, design_fwd, test_pairs, judge_col="jury_or_televoting", include_position_bias=False
    )
    swapped_test = test_pairs.copy()
    swapped_test["model_a"], swapped_test["model_b"] = test_pairs["model_b"], test_pairs["model_a"]
    p_rev = common.predict_judge_bt_draws(
        fake_idata, design_fwd, swapped_test, judge_col="jury_or_televoting", include_position_bias=False
    )
    assert np.allclose(p_fwd, 1.0 - p_rev, atol=1e-12)

    # Direct formula match for first test pair
    m_map = {k: i for i, k in enumerate(design_fwd.models)}
    j_map = {k: i for i, k in enumerate(design_fwd.judges)}
    row0 = test_pairs.iloc[0]
    expected0 = expit(
        kappa[:, j_map[row0["jury_or_televoting"]]]
        * (theta[:, m_map[row0["model_a"]]] - theta[:, m_map[row0["model_b"]]])
    )
    assert np.allclose(p_fwd[:, 0], expected0, atol=1e-12)


# ---------------------------------------------------------------------------
# Upgrade #4 + R02-F01..F05 Regression Tests
# ---------------------------------------------------------------------------
def _slow_sleep_worker(chains: int, tune: int, draws: int, target_accept: float, seed: int):
    import time

    time.sleep(4.0)


def test_upgrade4_judge_bt_binomial_aggregation_exact_logp_and_guard() -> None:
    """Sufficient Binomial aggregation in judge_bt_midas preserves exact logp differences."""
    pytest.importorskip("pymc")
    pairs = pd.DataFrame(
        {
            "model_a": ["A", "A", "A", "B", "B", "C", "A", "A"],
            "model_b": ["B", "B", "B", "C", "C", "A", "B", "B"],
            "judge_group": ["J", "J", "J", "T", "T", "J", "T", "T"],
            "y_a_wins": [1, 1, 0, 1, 0, 1, 0, 1],
            "len_a": [100, 100, 100, 100, 100, 100, 100, 100],
            "len_b": [100, 100, 100, 100, 100, 100, 100, 100],
            "fmt_a": [0, 0, 0, 0, 0, 0, 0, 0],
            "fmt_b": [0, 0, 0, 0, 0, 0, 0, 0],
        }
    )
    design = build_pairwise_design(pairs, judge_col="judge_group", require_style_cols=True)
    m_row = build_judge_bt_midas_model(
        design,
        include_style_covariates=False,
        include_position_bias=True,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=False,
    )
    m_bin = build_judge_bt_midas_model(
        design,
        include_style_covariates=False,
        include_position_bias=True,
        include_self_preference=False,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=True,
    )
    pt1 = m_row.initial_point()
    pt2 = {k: (v + 0.15 if k != "theta_raw" else v * 0.0 + np.array([0.2, -0.1])) for k, v in pt1.items()}
    diff_row = m_row.compile_logp()(pt2) - m_row.compile_logp()(pt1)
    diff_bin = m_bin.compile_logp()(pt2) - m_bin.compile_logp()(pt1)
    assert np.isclose(diff_row, diff_bin, atol=1e-11)

    # Guard: varying style covariates MUST fail loudly when use_binomial_aggregation=True
    varying = pairs.copy()
    varying["len_a"] = [100, 200, 150, 120, 180, 90, 110, 130]
    d_var = build_pairwise_design(varying, judge_col="judge_group", require_style_cols=True)
    with pytest.raises(ValueError, match="use_binomial_aggregation"):
        build_judge_bt_midas_model(d_var, include_style_covariates=True, use_binomial_aggregation=True)


def test_r02_f01_hard_deadline_terminates_overlong_worker_without_retry() -> None:
    """R02-F01: positive hard deadline kills overlong worker cleanly and never escalates."""
    import time

    t0 = time.perf_counter()
    status, idata, logs = common.run_with_convergence_retry(
        _slow_sleep_worker,
        headline_vars=["mu_acc"],
        attempts=[
            {"attempt": 1, "chains": 2, "tune": 10, "draws": 10, "target_accept": 0.90, "sampler_seed": 1, "runtime_cap_sec": 0.5},
            {"attempt": 2, "chains": 2, "tune": 10, "draws": 10, "target_accept": 0.95, "sampler_seed": 2, "runtime_cap_sec": 5.0},
        ],
        enforce_hard_deadline=True,
    )
    wall = time.perf_counter() - t0
    assert status == "RUNTIME_CAPPED"
    assert idata is None
    assert len(logs) == 1
    assert logs[0]["terminated_at_deadline"] is True
    assert wall < 3.2  # killed well before 4.0s sleep finishes!


def test_r02_f02_strict_diagnostics_and_q6_separated_theta_fail() -> None:
    """R02-F02: missing vars, NaN r_hat, missing diverging, and Q6 separated theta all fail."""
    import arviz as az

    rng = np.random.default_rng(123)
    good = rng.normal(0.0, 1.0, size=(4, 400))
    good_div = np.zeros((4, 400), dtype=bool)

    # 1. Missing requested variable fails
    id_missing = az.from_dict({"posterior": {"mu_acc": good}, "sample_stats": {"diverging": good_div}})
    d_miss = common.check_convergence_gate(id_missing, ["mu_acc", "sigma_theta"])
    assert d_miss["passed_gate"] is False
    assert "missing_posterior_var:sigma_theta" in d_miss["failure_reasons"]

    # 2. Constant chain -> NaN r_hat fails loudly (not silently skipped by pandas!)
    id_nan = az.from_dict(
        {"posterior": {"mu_acc": np.ones((4, 100))}, "sample_stats": {"diverging": np.zeros((4, 100), dtype=bool)}}
    )
    d_nan = common.check_convergence_gate(id_nan, ["mu_acc"])
    assert d_nan["passed_gate"] is False
    assert any("nonfinite_diagnostic" in r for r in d_nan["failure_reasons"])

    # 3. Missing sample_stats.diverging fails loudly
    id_nodiv = az.from_dict({"posterior": {"mu_acc": good}})
    d_nodiv = common.check_convergence_gate(id_nodiv, ["mu_acc"])
    assert d_nodiv["passed_gate"] is False
    assert "missing_diverging_stat" in d_nodiv["failure_reasons"]

    # 4. Exact Mira R02 Q6 separated-theta counterexample fails under Q6_HEADLINE_VARS
    assert "theta" in q6.Q6_HEADLINE_VARS
    sep_theta = np.stack(
        [
            rng.normal(-4.0, 0.05, size=(400, 3)),
            rng.normal(-4.0, 0.05, size=(400, 3)),
            rng.normal(4.0, 0.05, size=(400, 3)),
            rng.normal(4.0, 0.05, size=(400, 3)),
        ]
    )
    id_q6_sep = az.from_dict(
        {
            "posterior": {
                "mu_acc": good,
                "sigma_theta": np.abs(good) + 0.1,
                "sigma_task_acc": np.abs(good) + 0.1,
                "theta": sep_theta,
            },
            "sample_stats": {"diverging": good_div},
        }
    )
    d_q6 = common.check_convergence_gate(id_q6_sep, q6.Q6_HEADLINE_VARS)
    assert d_q6["passed_gate"] is False
    assert d_q6["max_rhat"] > 1.5


def test_r02_f03_failed_baseline_propagates_to_invalid_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """R02-F03: non-converged domain baseline yields INVALID_BASELINE while keeping MIDAS/summary valid."""
    orig_fit = common.fit_l2_logistic

    def _fail_domain_fit(X, y, **kwargs):
        res = orig_fit(X, y, **kwargs)
        return common.L2LogisticFit(
            intercept=res.intercept, coef=res.coef, l2_penalty=res.l2_penalty, converged=False
        )

    monkeypatch.setattr(q2, "fit_l2_logistic", _fail_domain_fit)

    rng = np.random.default_rng(11)
    rows = [
        {
            "id": f"P{p:02d}",
            "item": f"I{i:02d}",
            "btype": "curse",
            "situ": "self",
            "mode": "want",
            "r2": "Y" if rng.uniform() < 0.5 else "N",
        }
        for p in range(6)
        for i in range(4)
    ]
    clean_df, _ = q2.clean_verbagg_df(pd.DataFrame(rows))
    mask = q2.make_q2_cell_mask(clean_df, observed_fraction=0.50, seed=101)
    base = q2.fit_q2_baselines(clean_df.loc[mask], clean_df.loc[~mask], seed=101)
    assert base["domain_converged"] is False
    assert base["inner_cv_all_failed"] is True
    assert base["summary_converged"] is True

    # Confirm scorecard marks domain comparison INVALID_BASELINE without breaking summary or execution_status
    card = val.evaluate_domain_scorecard(
        domain_id="Q2",
        execution_status="VALID_CONVERGED",
        score_family="binary_nll",
        midas_score=0.55,
        summary_baseline_score=0.65,
        domain_baseline_score=math.nan,
    )
    assert card.execution_status == "VALID_CONVERGED"
    assert card.vs_summary_band == "GAIN"
    assert card.vs_domain_band == "INVALID_BASELINE"


def test_r02_f04_u3_quarantines_missing_malformed_and_conflicting_ballots() -> None:
    """R02-F04: missing/malformed points never become 0; conflicting duplicates quarantine ballot."""
    entries = pd.DataFrame(
        [{"year": 2018, "section": "grand-final", "artist_country": c} for c in ("Sweden", "Italy", "Israel", "Netherlands")]
    )
    votes = pd.DataFrame(
        [
            # Intact ballot: France J (Israel=12, Sweden=10 -> Italy & Netherlands are legitimate structural 0s)
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "France", "to_country": "Israel", "points": 12, "duplicate": "0"},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "France", "to_country": "Sweden", "points": 10, "duplicate": "false"},
            # Damaged ballot: Germany J has missing points for Italy -> MUST quarantine entire Germany J ballot!
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Germany", "to_country": "Israel", "points": 12, "duplicate": ""},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Germany", "to_country": "Italy", "points": np.nan, "duplicate": ""},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Germany", "to_country": "Sweden", "points": 10, "duplicate": ""},
            # Malformed ballot: Spain J has out-of-set point value 9 -> MUST quarantine entire Spain J ballot!
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Spain", "to_country": "Israel", "points": 9, "duplicate": ""},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Spain", "to_country": "Sweden", "points": 10, "duplicate": ""},
            # Conflicting duplicate ballot: UK J has Israel=12 AND Israel=1 -> MUST quarantine entire UK J ballot!
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "UK", "to_country": "Israel", "points": 12, "duplicate": ""},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "UK", "to_country": "Israel", "points": 1, "duplicate": ""},
            {"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "UK", "to_country": "Sweden", "points": 10, "duplicate": ""},
        ]
    )
    ballots, meta = u3.prepare_eurovision_ballots(entries, votes, min_year=2016, max_year=2019)
    assert meta["n_damaged_ballots_quarantined"] == 2  # Germany J + Spain J
    assert meta["n_conflicting_duplicate_ballots_quarantined"] == 1  # UK J
    assert meta["n_ballots"] == 1
    assert set(ballots["ballot_id"]) == {"2018::France::J"}
    # Reversing input row order yields identical quarantine & ballots!
    ballots_rev, meta_rev = u3.prepare_eurovision_ballots(entries, votes.iloc[::-1], min_year=2016, max_year=2019)
    assert meta_rev["n_ballots"] == 1
    assert ballots.equals(ballots_rev)


def test_r02_f05_q6_pooled_per_arm_count_lpd_and_end_to_end_failure_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """R02-F05 + Acceptance #6: verify unequal-fold per-arm pooling, same-arm delta-lpd, and E2E failure paths."""
    # 1. Exact Mira R02 unequal-fold counterexample: 1 arm at log(0.1) + 3 arms at log(0.9)
    #    Equal-fold mean = -1.20397..., true per-arm pooled mean = -0.65467...
    r_f0, n_f0 = np.array([1.0]), np.array([1.0])
    r_f1, n_f1 = np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0])
    _, lpd_f0 = q6.joint_binomial_count_lpd_per_arm(r_f0, n_f0, np.array([[0.1]]))
    _, lpd_f1 = q6.joint_binomial_count_lpd_per_arm(r_f1, n_f1, np.array([[0.9, 0.9, 0.9]]))
    pooled_arm_mean = float(np.concatenate([lpd_f0, lpd_f1]).mean())
    equal_fold_mean = 0.5 * (float(lpd_f0.mean()) + float(lpd_f1.mean()))
    assert np.isclose(pooled_arm_mean, (math.log(0.1) + 3.0 * math.log(0.9)) / 4.0, atol=1e-12)
    assert abs(pooled_arm_mean - equal_fold_mean) > 0.5

    # 2. End-to-end evaluate_q6_dataset with mocked sampler: verify pooled count delta-lpd AND INVALID_BASELINE path
    arms = pd.DataFrame(
        [
            {"StudyID": f"S{s:02d}", "Drug": d, "responders": 10 + (s % 5), "randomized_n": 20}
            for s in range(6)
            for d in ("placebo", "drug_a", "drug_b")
        ]
    )

    def _mock_retry_ok(fit_fn, headline_vars, **kwargs):
        return "VALID_CONVERGED", SimpleNamespace(mock=True), [{"attempt": 1, "passed_gate": True}]

    def _mock_predict_q6(idata, train_design, test_df, **kwargs):
        return np.full((8, len(test_df)), 0.55, dtype=np.float64)

    orig_q6_fit = q6.fit_l2_logistic

    def _fail_q6_dom(X, y, **kwargs):
        res = orig_q6_fit(X, y, **kwargs)
        return common.L2LogisticFit(intercept=res.intercept, coef=res.coef, l2_penalty=res.l2_penalty, converged=False)

    monkeypatch.setattr(q6, "run_with_convergence_retry", _mock_retry_ok)
    monkeypatch.setattr(q6, "predict_agent_midas_draws", _mock_predict_q6)
    monkeypatch.setattr(q6, "fit_l2_logistic", _fail_q6_dom)

    res_q6 = q6.evaluate_q6_dataset(
        arms, n_folds=2, split_seeds=(101,), bootstrap_reps=50, enforce_hard_deadline=False
    )
    assert res_q6["execution_status"] == "VALID_CONVERGED"
    assert res_q6["vs_domain_band"] == "INVALID_BASELINE"
    assert res_q6["vs_summary_band"] in {"GAIN", "NEAR-TIE", "INTERMEDIATE", "LOSS"}
    assert math.isfinite(res_q6["secondary_count_delta_lpd_vs_summary"])
    assert res_q6["secondary_count_delta_lpd_vs_domain"] is None  # masked because domain_converged=False!
    assert res_q6["bootstrap_vs_domain"] is None

    # 3. End-to-end RUNTIME_CAPPED (idata=None) path in evaluate_q6_dataset & evaluate_q3_dataset (no crash!)
    def _mock_retry_capped(fit_fn, headline_vars, **kwargs):
        return "RUNTIME_CAPPED", None, [{"attempt": 1, "terminated_at_deadline": True, "passed_gate": False}]

    monkeypatch.setattr(q6, "run_with_convergence_retry", _mock_retry_capped)
    res_q6_cap = q6.evaluate_q6_dataset(
        arms, n_folds=2, split_seeds=(101,), bootstrap_reps=50, enforce_hard_deadline=False
    )
    assert res_q6_cap["execution_status"] == "RUNTIME_CAPPED"
    assert res_q6_cap["vs_summary_band"] == "UNAVAILABLE"
    assert res_q6_cap["vs_domain_band"] == "UNAVAILABLE"
    assert res_q6_cap["midas_nll_mean"] is None

    # 4. End-to-end RUNTIME_CAPPED & INVALID_BASELINE in evaluate_q3_dataset
    q3_rows = pd.DataFrame(
        [
            {
                "game_id": f"G{i:03d}",
                "rated": True,
                "start_time": 1_000_000 + i * 1000,
                "end_time": 1_000_000 + i * 1000 + 500,
                "winner": "white" if i % 2 == 0 else "black",
                "white_id": f"P{i % 4}",
                "black_id": f"P{(i + 1) % 4}",
                "white_rating": 1500 + (i % 4) * 50,
                "black_rating": 1500 + ((i + 1) % 4) * 50,
                "time_increment": "5+0",
            }
            for i in range(40)
        ]
    )
    monkeypatch.setattr(q3, "run_with_convergence_retry", _mock_retry_capped)
    res_q3_cap = q3.evaluate_q3_dataset(q3_rows, bootstrap_reps=50, enforce_hard_deadline=False)
    assert res_q3_cap["execution_status"] == "RUNTIME_CAPPED"
    assert res_q3_cap["vs_summary_band"] == "UNAVAILABLE"
    assert res_q3_cap["vs_domain_band"] == "UNAVAILABLE"
    assert res_q3_cap["midas_nll_mean"] is None


def _fast_ok_worker(chains: int, tune: int, draws: int, target_accept: float, seed: int) -> dict[str, int]:
    return {"chains": chains, "draws": draws, "seed": seed}


def _exploding_worker(chains: int, tune: int, draws: int, target_accept: float, seed: int) -> None:
    raise RuntimeError("synthetic_worker_boom")


def _attempt1_bad_attempt2_slow_worker(chains: int, tune: int, draws: int, target_accept: float, seed: int):
    import time

    import arviz as az

    if seed == 1:
        # Attempt 1 finishes quickly with unconverged constant chains (NaN r_hat)
        return az.from_dict(
            {"posterior": {"mu_acc": np.ones((2, 20))}, "sample_stats": {"diverging": np.zeros((2, 20), dtype=bool)}}
        )
    # Attempt 2 exceeds hard deadline
    time.sleep(4.0)
    return None


def test_preaudit_upgrade4_gradients_self_pref_swap_and_guards() -> None:
    """Verify Upgrade #4 gradient parity, self_pref + swap invariance, fmt guard, and NaN self_pref guard."""
    from dataclasses import replace

    pytest.importorskip("pymc")
    pairs = pd.DataFrame(
        {
            "model_a": ["A", "A", "A", "B", "B", "C", "A", "A"],
            "model_b": ["B", "B", "B", "C", "C", "A", "B", "B"],
            "judge_group": ["J", "J", "J", "T", "T", "J", "T", "T"],
            "y_a_wins": [1, 1, 0, 1, 0, 1, 0, 1],
            "len_a": [100, 100, 100, 100, 100, 100, 100, 100],
            "len_b": [100, 100, 100, 100, 100, 100, 100, 100],
            "fmt_a": [0, 0, 0, 0, 0, 0, 0, 0],
            "fmt_b": [0, 0, 0, 0, 0, 0, 0, 0],
        }
    )
    design = build_pairwise_design(pairs, judge_col="judge_group", self_pref_map={"J": {"A"}, "T": {"B"}}, require_style_cols=True)
    assert np.any(design.self_pref_sign != 0.0)
    m_row = build_judge_bt_midas_model(
        design,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=True,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=False,
    )
    m_bin = build_judge_bt_midas_model(
        design,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=True,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=True,
    )
    pt = m_row.initial_point()
    g_row = m_row.compile_dlogp()(pt)
    g_bin = m_bin.compile_dlogp()(pt)
    assert np.allclose(g_row, g_bin, atol=1e-11)

    # Exact (A, B) swap invariance under use_binomial_aggregation=True
    swapped = pairs.copy()
    swapped["model_a"], swapped["model_b"] = pairs["model_b"], pairs["model_a"]
    swapped["y_a_wins"] = 1 - pairs["y_a_wins"]
    d_sw = build_pairwise_design(swapped, judge_col="judge_group", self_pref_map={"J": {"A"}, "T": {"B"}}, require_style_cols=True)
    m_sw = build_judge_bt_midas_model(
        d_sw,
        include_style_covariates=False,
        include_position_bias=False,
        include_self_preference=True,
        include_judge_temperature=True,
        kappa_identifiability="zero_sum",
        use_binomial_aggregation=True,
    )
    assert np.isclose(m_bin.compile_logp()(pt), m_sw.compile_logp()(pt), atol=1e-10)

    # Guard on non-zero delta_fmt and non-finite self_pref_sign
    fmt_var = pairs.copy()
    fmt_var["fmt_a"] = [1, 0, 1, 0, 1, 0, 1, 0]
    d_fmt = build_pairwise_design(fmt_var, judge_col="judge_group", require_style_cols=True)
    with pytest.raises(ValueError, match="use_binomial_aggregation"):
        build_judge_bt_midas_model(d_fmt, include_style_covariates=True, use_binomial_aggregation=True)

    d_nan_s = replace(design, self_pref_sign=np.array([np.nan] + [0.0] * (len(pairs) - 1)))
    with pytest.raises(ValueError, match="self_pref_sign"):
        build_judge_bt_midas_model(
            d_nan_s, include_style_covariates=False, include_self_preference=True, use_binomial_aggregation=True
        )


def test_preaudit_r02_f01_roundtrip_error_attempt2_cap_and_worker_pickle() -> None:
    """Verify R02-F01 success round-trip, error propagation, Attempt-2 cap idata=None, and worker pickling."""
    import pickle
    from functools import partial

    import arviz as az

    ok, payload, _ = common.run_with_hard_deadline(_fast_ok_worker, args=(2, 5, 5, 0.9, 7), timeout_sec=10.0)
    assert ok is True
    assert payload == {"chains": 2, "draws": 5, "seed": 7}

    with pytest.raises(RuntimeError, match="synthetic_worker_boom"):
        common.run_with_hard_deadline(_exploding_worker, args=(2, 5, 5, 0.9, 7), timeout_sec=10.0)

    # Attempt 1 fails convergence, Attempt 2 hits hard deadline -> MUST return idata=None (not Attempt 1's idata!)
    status, idata, logs = common.run_with_convergence_retry(
        _attempt1_bad_attempt2_slow_worker,
        headline_vars=["mu_acc"],
        attempts=[
            {"attempt": 1, "chains": 2, "tune": 5, "draws": 5, "target_accept": 0.90, "sampler_seed": 1, "runtime_cap_sec": 10.0},
            {"attempt": 2, "chains": 2, "tune": 5, "draws": 5, "target_accept": 0.95, "sampler_seed": 2, "runtime_cap_sec": 0.5},
        ],
        enforce_hard_deadline=True,
    )
    assert status == "RUNTIME_CAPPED"
    assert idata is None
    assert len(logs) == 2
    assert logs[1]["terminated_at_deadline"] is True

    # Post-fit runtime cap (enforce_hard_deadline=False) MUST set passed_gate=False and idata=None
    rng = np.random.default_rng(7)
    good_id = az.from_dict(
        {"posterior": {"mu_acc": rng.normal(size=(4, 300))}, "sample_stats": {"diverging": np.zeros((4, 300), dtype=bool)}}
    )
    st_pf, id_pf, logs_pf = common.run_with_convergence_retry(
        lambda *_: good_id,
        headline_vars=["mu_acc"],
        attempts=[{"attempt": 1, "chains": 4, "tune": 10, "draws": 10, "target_accept": 0.9, "sampler_seed": 1, "runtime_cap_sec": -1.0}],
        enforce_hard_deadline=False,
    )
    assert st_pf == "RUNTIME_CAPPED"
    assert id_pf is None
    assert logs_pf[0]["passed_gate"] is False

    # Confirm both top-level runner worker partials pickle cleanly for Windows spawn
    w1 = partial(common.sample_agent_midas_worker, None, None, 0)
    w2 = partial(common.sample_judge_bt_worker, None, {"include_position_bias": False}, 0)
    assert pickle.loads(pickle.dumps(w1)).func is common.sample_agent_midas_worker
    assert pickle.loads(pickle.dumps(w2)).func is common.sample_judge_bt_worker


def test_preaudit_r02_f04_u3_tokens_and_completeness_and_q3_order_invariance() -> None:
    """Verify U3 float 1.0/t/y/unknown tokens + 10-finalist completeness quarantine, and Q3 dup order invariance."""
    assert u3._is_duplicate_flag(1.0) is True
    assert u3._is_duplicate_flag(0.0) is False
    assert u3._is_duplicate_flag("t") is True
    assert u3._is_duplicate_flag("y") is True
    with pytest.raises(ValueError, match="Unrecognized duplicate flag"):
        u3._is_duplicate_flag("maybe")

    # 10-finalist Eurovision contest: test intact complete ballot vs truncated ballot vs duplicate-12 ballot
    finalists = [f"C{i:02d}" for i in range(12)]
    entries = pd.DataFrame([{"year": 2018, "section": "grand-final", "artist_country": c} for c in finalists])
    canonical = [12, 10, 8, 7, 6, 5, 4, 3, 2, 1]
    rows = []
    # Voter1: exact canonical 10 awards -> VALID (2 remaining finalists become structural 0s)
    for c, pts in zip(finalists[:10], canonical, strict=True):
        rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Voter1", "to_country": c, "points": pts, "duplicate": 0.0})
    # Voter2: truncated ballot (only 12 and 10) -> QUARANTINED!
    rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Voter2", "to_country": "C00", "points": 12, "duplicate": ""})
    rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Voter2", "to_country": "C01", "points": 10, "duplicate": ""})
    # Voter3: duplicate positive award (two 12s) -> QUARANTINED!
    for c, pts in zip(finalists[:10], [12, 12, 8, 7, 6, 5, 4, 3, 2, 1], strict=True):
        rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Voter3", "to_country": c, "points": pts, "duplicate": ""})
    # Duplicate-flagged float 1.0 row for Voter1 -> dropped cleanly
    rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": "J", "from_country": "Voter1", "to_country": "C00", "points": 1, "duplicate": 1.0})

    bal, meta = u3.prepare_eurovision_ballots(entries, pd.DataFrame(rows))
    assert meta["n_duplicate_flagged_dropped"] == 1
    assert meta["n_incomplete_or_dup_award_ballots_quarantined"] == 2
    assert set(bal["ballot_id"]) == {"2018::Voter1::J"}

    # Q3 row-order-invariant timestamp-rounding deduplication + large conflict ValueError
    g_rows = pd.DataFrame(
        [
            {"game_id": "G1", "rated": True, "start_time": 1502550000000, "end_time": 1502550600000, "winner": "white", "time_increment": "5+0", "white_id": "A", "black_id": "B", "white_rating": 1500, "black_rating": 1500},
            {"game_id": "G1", "rated": True, "start_time": 1502549123456, "end_time": 1502549723456, "winner": "white", "time_increment": "5+0", "white_id": "A", "black_id": "B", "white_rating": 1500, "black_rating": 1500},
        ]
    )
    c_fwd, m_fwd = q3.clean_lichess_df(g_rows, deduplicate_identical_or_ts_only=True)
    c_rev, _ = q3.clean_lichess_df(g_rows.iloc[::-1], deduplicate_identical_or_ts_only=True)
    assert c_fwd.equals(c_rev)
    assert float(c_fwd.loc[0, "start_time"]) == 1502549123456.0  # picked higher-precision unrounded timestamp!
    assert m_fwd["dup_max_start_delta_ms"] < 1e7

    bad_ts = g_rows.copy()
    bad_ts.loc[1, "start_time"] = 1502550000000 + 5e7
    with pytest.raises(ValueError, match="max_ts_rounding_delta_ms"):
        q3.clean_lichess_df(bad_ts, deduplicate_identical_or_ts_only=True)


def test_preaudit_r02_f05_xlsx_loader_and_e2e_invalid_baseline_all_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Q6 dynamic 'DATA' xlsx loader + 22-drug regex, and E2E INVALID_BASELINE + non-finite safety across Q2/Q3/Q6/U3."""
    import zipfile

    # 1. Build a minimal synthetic .xlsx with a decoy sheet1 and real 'DATA' sheet2 via workbook.xml + rels
    xlsx = tmp_path / "mini_griselda.xlsx"
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets>'
            '<sheet name="NOTES" sheetId="1" r:id="rId1"/>'
            '<sheet name="DATA" sheetId="2" r:id="rId2"/>'
            '</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
            '</Relationships>',
        )
        zf.writestr("xl/worksheets/sheet1.xml", '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData/></worksheet>')
        zf.writestr(
            "xl/worksheets/sheet2.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>Note</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>Sub</t></is></c></row>'
            '<row r="3">'
            '<c r="A3" t="inlineStr"><is><t>StudyID</t></is></c>'
            '<c r="C3" t="inlineStr"><is><t>Drug</t></is></c>'
            '<c r="D3" t="inlineStr"><is><t>No_randomised</t></is></c>'
            '<c r="E3" t="inlineStr"><is><t>Responders</t></is></c>'
            '<c r="F3" t="inlineStr"><is><t>IMPUTED?</t></is></c>'
            '</row>'
            '<row r="4"><c r="A4" t="inlineStr"><is><t>S1</t></is></c><c r="C4" t="inlineStr"><is><t>venlafaxine XR 75-150mg</t></is></c><c r="D4"><v>100</v></c><c r="E4"><v>59.999999999</v></c><c r="F4"><v>0</v></c></row>'
            '<row r="5"><c r="A5" t="inlineStr"><is><t>S1</t></is></c><c r="C5" t="inlineStr"><is><t>venlafaxine IR 75-150mg</t></is></c><c r="D5"><v>96</v></c><c r="E5"><v>44</v></c><c r="F5"><v>1</v></c></row>'
            '<row r="6"><c r="A6" t="inlineStr"><is><t>S2</t></is></c><c r="C6" t="inlineStr"><is><t>paroxetine CR 25mg</t></is></c><c r="D6"><v>80</v></c><c r="E6"><v>40</v></c><c r="F6"><v>0</v></c></row>'
            '<row r="7"><c r="A7" t="inlineStr"><is><t>S2</t></is></c><c r="C7" t="inlineStr"><is><t>bupropion XL 300mg</t></is></c><c r="D7"><v>80</v></c><c r="E7"><v>33.12</v></c><c r="F7"><v>1</v></c></row>'
            '<row r="8"><c r="A8" t="inlineStr"><is><t>S2</t></is></c><c r="C8" t="inlineStr"><is><t>placebo</t></is></c><c r="D8" t="inlineStr"><is><t>*</t></is></c><c r="E8" t="inlineStr"><is><t>*</t></is></c><c r="F8"><v>0</v></c></row>'
            '<row r="9"><c r="A9" t="inlineStr"><is><t>S3_COLLIDE</t></is></c><c r="C9" t="inlineStr"><is><t>fluoxetine 20mg</t></is></c><c r="D9"><v>50</v></c><c r="E9"><v>25</v></c><c r="F9"><v>0</v></c></row>'
            '<row r="10"><c r="A10" t="inlineStr"><is><t>S3_COLLIDE</t></is></c><c r="C10" t="inlineStr"><is><t>fluoxetine 20mg</t></is></c><c r="D10"><v>50</v></c><c r="E10"><v>24</v></c><c r="F10"><v>0</v></c></row>'
            '</sheetData></worksheet>',
        )
    df_x, meta_x = q6.load_cipriani_griselda_xlsx(xlsx)
    assert meta_x["xlsx_sheet_path"] == "xl/worksheets/sheet2.xml"
    assert meta_x["n_exact_integer_arms"] == 3
    assert meta_x["arm_identity_receipt"]["verified_distinct_dose_or_formulation_groups"] == 1
    assert len(meta_x["arm_identity_receipt"]["quarantined_collision_groups"]) == 1
    assert meta_x["arm_identity_receipt"]["quarantined_collision_groups"][0]["StudyID"] == "S3_COLLIDE"
    assert meta_x["n_direct_responder_arms_included"] == 4
    assert meta_x["n_imputed_responder_arms_included"] == 1
    assert meta_x["n_fractional_backcalc_arms_excluded"] == 1
    assert meta_x["n_missing_or_star_arms_excluded"] == 1
    assert set(df_x["Drug"]) == {"venlafaxine", "paroxetine"}
    assert int(df_x.loc[0, "responders"]) == 60  # IEEE-754 snap

    # 2. E2E INVALID_BASELINE + non-finite failed L2 safety across Q2, Q3, and U3 (with mocked sampler)
    def _mock_ok(fit_fn, headline_vars, **kwargs):
        return "VALID_CONVERGED", SimpleNamespace(mock=True), [{"attempt": 1, "passed_gate": True}]

    def _nan_failed_fit(X, y, **kwargs):
        return common.L2LogisticFit(intercept=math.nan, coef=np.full(X.shape[1], math.nan), l2_penalty=1.0, converged=False)

    # Q2 E2E failed non-finite domain baseline -> VALID_CONVERGED, vs_summary valid, vs_domain INVALID_BASELINE, no crash!
    q2_rows = pd.DataFrame(
        [{"id": f"P{p}", "item": f"I{i}", "btype": "curse", "situ": "self", "mode": "want", "r2": "Y" if (p + i) % 2 == 0 else "N"} for p in range(6) for i in range(4)]
    )
    monkeypatch.setattr(q2, "run_with_convergence_retry", _mock_ok)
    monkeypatch.setattr(q2, "predict_agent_midas_draws", lambda idata, tr, te, **kw: np.full((6, len(te)), 0.55))
    monkeypatch.setattr(q2, "fit_l2_logistic", _nan_failed_fit)
    res_q2 = q2.evaluate_q2_dataset(q2_rows, observed_fraction=0.5, split_seeds=(101,), bootstrap_reps=50, enforce_hard_deadline=False)
    assert res_q2["execution_status"] == "VALID_CONVERGED"
    assert res_q2["domain_converged"] is False
    assert res_q2["vs_domain_band"] == "INVALID_BASELINE"
    assert res_q2["bootstrap_vs_domain"] is None
    assert res_q2["vs_summary_band"] != "INVALID_BASELINE"

    # Q3 E2E failed non-finite baseline -> exposes summary/domain/glicko_converged flags cleanly without crashing!
    q3_rows = pd.DataFrame(
        [
            {"game_id": f"G{i:03d}", "rated": True, "start_time": 1_000_000 + i * 1000, "end_time": 1_000_000 + i * 1000 + 500, "winner": "white" if i % 2 == 0 else "black", "white_id": f"P{i % 4}", "black_id": f"P{(i + 1) % 4}", "white_rating": 1500, "black_rating": 1500, "time_increment": "5+0"}
            for i in range(40)
        ]
    )
    monkeypatch.setattr(q3, "run_with_convergence_retry", _mock_ok)
    monkeypatch.setattr(q3, "predict_judge_bt_draws", lambda idata, tr, te, **kw: np.full((6, len(te)), 0.55))
    monkeypatch.setattr(q3, "fit_l2_logistic", _nan_failed_fit)
    res_q3 = q3.evaluate_q3_dataset(q3_rows, bootstrap_reps=50, enforce_hard_deadline=False)
    assert res_q3["execution_status"] == "VALID_CONVERGED"
    assert res_q3["domain_converged"] is False
    assert res_q3["glicko_converged"] is False
    assert res_q3["vs_domain_band"] == "INVALID_BASELINE"
    assert res_q3["bootstrap_vs_domain"] is None
    assert res_q3["bootstrap_vs_richer_info_glicko"] is None

    # U3 E2E failed non-finite baseline + RUNTIME_CAPPED path
    entries_u3 = pd.DataFrame([{"year": 2018, "section": "grand-final", "artist_country": c} for c in ("A", "B", "C", "D")])
    v_rows = []
    for v in [f"V{i}" for i in range(10)]:
        for ch in ("J", "T"):
            v_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": ch, "from_country": v, "to_country": "A", "points": 12, "duplicate": ""})
            v_rows.append({"year": 2018, "semi_final": "f", "jury_or_televoting": ch, "from_country": v, "to_country": "B", "points": 10, "duplicate": ""})
    votes_u3 = pd.DataFrame(v_rows)
    monkeypatch.setattr(u3, "run_with_convergence_retry", _mock_ok)
    monkeypatch.setattr(u3, "predict_judge_bt_draws", lambda idata, tr, te, **kw: np.full((6, len(te)), 0.55))
    monkeypatch.setattr(u3, "fit_l2_logistic", _nan_failed_fit)
    res_u3 = u3.evaluate_u3_dataset(entries_u3, votes_u3, n_folds=2, split_seeds=(101,), bootstrap_reps=50, enforce_hard_deadline=False)
    assert res_u3["execution_status"] == "VALID_CONVERGED"
    assert res_u3["domain_converged"] is False
    assert res_u3["vs_domain_band"] == "INVALID_BASELINE"
    assert res_u3["bootstrap_vs_domain"] is None
    assert math.isfinite(res_u3["midas_brier_mean"])

    monkeypatch.setattr(u3, "run_with_convergence_retry", lambda *a, **k: ("RUNTIME_CAPPED", None, [{"attempt": 1, "terminated_at_deadline": True}]))
    res_u3_cap = u3.evaluate_u3_dataset(entries_u3, votes_u3, n_folds=2, split_seeds=(101,), bootstrap_reps=50, enforce_hard_deadline=False)
    assert res_u3_cap["execution_status"] == "RUNTIME_CAPPED"
    assert res_u3_cap["vs_summary_band"] == "UNAVAILABLE"
    assert res_u3_cap["midas_nll_mean"] is None



