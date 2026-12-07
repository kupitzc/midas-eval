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
    for d in p_no_signoff["domains"]:
        if d["readiness_status"] == "contract_drafted_pending_signoff":
            d["readiness_status"] = "ready"
    p_no_signoff["readiness_summary"].update(ready=4, contract_drafted_pending_signoff=0)
    errs_signoff = val.validate_registry(p_no_signoff, repo_root=REPO_ROOT)
    assert len(errs_signoff) >= 4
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
