"""Deterministic unit tests for `midas_eval.models.sports_midas`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from midas_eval.models.sports_midas import (
    V2ComplexityConfig,
    american_to_decimal,
    build_bt_matchup_model,
    build_f5_bullpen_score_model,
    build_mlb_design,
    build_v2_score_model,
    compute_bankroll_requirements,
    evaluate_posterior_ev_gate,
    nb_win_prob_exact,
    power_devig,
    simulate_synthetic_mlb,
)


def test_american_to_decimal_and_power_devig_symmetry() -> None:
    assert np.isclose(american_to_decimal(-110.0), 1.9090909, atol=1e-5)
    assert np.isclose(american_to_decimal(150.0), 2.50, atol=1e-9)
    assert np.isnan(american_to_decimal(50.0))

    # Equal -110/-110 market devigs cleanly to 0.5 / 0.5 with ~4.76% overround
    d = american_to_decimal(-110.0)
    ph, pa, ov = power_devig(d, d)
    assert np.isclose(ph, 0.5, atol=1e-6)
    assert np.isclose(pa, 0.5, atol=1e-6)
    assert np.isclose(ov, 2.0 / d, atol=1e-6)

    # Asymmetric favorite/underdog sums to 1.0 and preserves ordering
    ph2, pa2, _ = power_devig(american_to_decimal(-180.0), american_to_decimal(155.0))
    assert np.isclose(ph2 + pa2, 1.0, atol=1e-9)
    assert ph2 > 0.60 > pa2


def test_nb_win_prob_exact_symmetry_and_monotonicity() -> None:
    mu_eq = np.array([[4.5, 4.5]])
    alpha = np.array([3.5])
    p_eq = nb_win_prob_exact(mu_eq, mu_eq, alpha, p_extra_home=0.50)
    assert np.allclose(p_eq, 0.50, atol=1e-6)

    mu_hi = np.array([[5.5, 4.5, 3.5]])
    mu_lo = np.array([[3.5, 4.5, 5.5]])
    p = nb_win_prob_exact(mu_hi, mu_lo, alpha, p_extra_home=0.50)[0]
    assert p[0] > 0.50 and np.isclose(p[1], 0.50, atol=1e-6) and p[2] < 0.50
    assert np.isclose(p[0] + p[2], 1.0, atol=1e-6)


def test_mlb_design_eliminates_single_season_pitcher_ridge_and_builds_pymc() -> None:
    pytest.importorskip("pymc")
    sim_df, _ = simulate_synthetic_mlb(n_teams=6, n_seasons=2, n_games_per_season=90, n_pitchers_per_team=3, seed=11)
    # Inject a single-season rookie starter who only appears in one game in season 2
    sim_df.loc[sim_df.index[-1], "home_sp_id"] = 999999
    design = build_mlb_design(sim_df)

    rookie_p_idx = design.pitcher_map[999999]
    assert all(p != rookie_p_idx for p, _ in design.multi_season_ps_pairs)
    assert design.home_sp_dev_idx[-1] == 0
    assert design.home_sp_career_idx[-1] == rookie_p_idx + 1

    m0 = build_bt_matchup_model(design)
    m1 = build_f5_bullpen_score_model(design)
    assert np.isfinite(float(m0.compile_logp()(m0.initial_point())))
    assert np.isfinite(float(m1.compile_logp()(m1.initial_point())))

    # Verify V2 phased complexity model builds cleanly with causal covariates
    for col in (
        "temp_z", "wind_out_z", "is_dome", "home_lu_woba_10", "away_lu_woba_10",
        "home_platoon_c", "away_platoon_c", "home_sp_fip_z", "away_sp_fip_z",
        "home_bp_fat_z", "away_bp_fat_z",
    ):
        sim_df[col] = 0.0
    v2_design = build_mlb_design(sim_df)
    m2_v2 = build_v2_score_model(v2_design, V2ComplexityConfig(True, True, True))
    assert np.isfinite(float(m2_v2.compile_logp()(m2_v2.initial_point())))


def test_posterior_ev_gate_and_bankroll_monotonicity() -> None:
    rng = np.random.default_rng(7)
    n_games = 40
    df = pd.DataFrame(
        {
            "game_date": [f"2024-05-{(i % 28) + 1:02d}" for i in range(n_games)],
            "season": [2024] * n_games,
            "home_win": [1, 0] * (n_games // 2),
            "close_p_home_cons": [0.55] * n_games,
            "dec_h": [2.20] * n_games,  # implied 45.5% -> huge positive EV when model says 60%
            "dec_a": [1.80] * n_games,
        }
    )
    # Tight posterior centered at 0.60 -> >95% of draws have EV > 0 on Home
    p_draws = np.clip(rng.normal(0.60, 0.02, size=(500, n_games)), 0.01, 0.99)
    s75, led = evaluate_posterior_ev_gate(
        df, p_draws, model_name="Test", market_tier="Mock", dec_home_col="dec_h", dec_away_col="dec_a", gate_prob=0.75
    )
    assert s75.n_bets == n_games
    assert len(led) == n_games
    assert np.isclose(s75.mean_clv_pct, (0.55 * 2.20 - 1.0) * 100.0, atol=1e-2)
    assert np.isclose(s75.roi_flat_pct, (0.5 * 1.20 - 0.5 * 1.0) * 100.0, atol=1e-2)

    # Higher sustainable ROI requires strictly less bankroll for the same $10k/yr target
    cap_low = compute_bankroll_requirements(roi_pct=2.5, bets_per_season=500, n_sims=3000, seed=42)
    cap_high = compute_bankroll_requirements(roi_pct=6.0, bets_per_season=500, n_sims=3000, seed=42)
    assert cap_high["required_bankroll_usd_for_10k_yr"] < cap_low["required_bankroll_usd_for_10k_yr"]
    assert cap_high["prob_losing_season_pct"] < cap_low["prob_losing_season_pct"]
