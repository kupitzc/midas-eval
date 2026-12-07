"""Domain-Transfer Case Study: Hierarchical Bayesian Matchup & Latent Score MIDAS.

Demonstrates how the core `midas-eval` measurement principles—trial-level generative
likelihoods matched to the physical data-generating process, explicit structural censoring
handling, coupled LKJ-Cholesky latent manifolds, ridge-free hierarchical parameterization,
multi-rater ("judge") sharpness calibration, and posterior predictive decision gating—adapt
cleanly outside AI benchmarks to real-world sports markets (2021–2025 MLB).

Models implemented:
  - M0 (`build_bt_matchup_model`): Hierarchical Bradley-Terry Team x Starting Pitcher
    Bernoulli win/loss model with half-season team deviations and ridge-free multi-season
    pitcher skill.
  - M1 (`build_f5_bullpen_score_model`): 4-outcome Joint Negative Binomial Latent Score
    Generator separating First-5-Innings (Starter regime) from Late-Innings (Home 6-8 vs.
    Away 6-9, structurally avoiding bottom-of-the-9th walk-off censoring and collider bias),
    with a coupled LKJ-Cholesky Team (Offense, Bullpen) manifold and ballpark run factors.
  - Market Residual & Multi-Book Judge Calibration (`run_market_residual_check`,
    `run_multibook_judge_calibration`): Strictly chronological Bayesian evaluation of
    incremental alpha beyond sportsbook odds and cross-book sharpness calibration.
  - Posterior Decision Gating & Capital Math (`evaluate_posterior_ev_gate`,
    `compute_bankroll_requirements`): Evaluates posterior expected-value gates
    `P(EV > m | data) >= 1 - alpha`, Closing Line Value (CLV), Credible-Lower-Bound
    Fractional Kelly bankroll trajectories, and Monte Carlo drawdown capital requirements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import norm

TRACKED_SPORTSBOOKS: tuple[str, ...] = (
    "fanduel",
    "draftkings",
    "bet365",
    "betmgm",
    "caesars",
    "bet_rivers_ny",
)


@dataclass(frozen=True)
class IndexedMatchupDesign:
    """Deterministic ridge-free indexed arrays for hierarchical MLB matchup modeling."""

    df: pd.DataFrame
    teams: tuple[str, ...]
    pitchers: tuple[int, ...]
    venues: tuple[int, ...]
    periods: tuple[str, ...]
    seasons: tuple[int, ...]
    team_map: dict[str, int]
    pitcher_map: dict[int, int]
    venue_map: dict[int, int]
    period_map: dict[str, int]
    season_map: dict[int, int]
    home_team_idx: np.ndarray
    away_team_idx: np.ndarray
    home_sp_idx: np.ndarray
    away_sp_idx: np.ndarray
    venue_idx: np.ndarray
    period_idx: np.ndarray
    season_idx: np.ndarray
    home_runs: np.ndarray
    away_runs: np.ndarray
    home_runs_f5: np.ndarray
    away_runs_f5: np.ndarray
    home_runs_6to8: np.ndarray
    away_runs_6to9: np.ndarray
    home_log_exp_f5: np.ndarray
    away_log_exp_f5: np.ndarray
    home_log_exp_6to8: np.ndarray
    away_log_exp_6to9: np.ndarray
    valid_h_6to8: np.ndarray
    valid_a_6to9: np.ndarray
    home_win: np.ndarray
    multi_season_ps_pairs: tuple[tuple[int, int], ...]
    multi_season_ps_map: dict[tuple[int, int], int]
    multi_season_group_idx: np.ndarray
    n_multi_season_groups: int
    home_sp_career_idx: np.ndarray
    away_sp_career_idx: np.ndarray
    home_sp_dev_idx: np.ndarray
    away_sp_dev_idx: np.ndarray


@dataclass(frozen=True)
class EvGateSummary:
    """Out-of-sample betting, CLV, significance, and Kelly equity summary."""

    model_name: str
    market_tier: str
    gate_prob: float
    ev_margin: float
    n_games: int
    n_bets: int
    bet_rate_pct: float
    win_rate_pct: float
    avg_dec_odds: float
    mean_pred_ev_pct: float
    mean_clv_pct: float
    clv_z_stat: float
    roi_flat_pct: float
    units_profit: float
    roi_se_pct: float
    roi_z_stat: float
    roi_p_value: float
    bayes_prob_pos_roi: float
    max_dd_units: float
    kelly_clb_final_mult: float
    kelly_clb_cagr_pct: float
    kelly_clb_max_dd_pct: float
    kelly_q25_final_mult: float
    kelly_q25_max_dd_pct: float
    season_rois: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def american_to_decimal(odds: float) -> float:
    """Convert valid American moneyline odds to decimal payout multiplier."""
    if odds >= 100.0:
        return 1.0 + odds / 100.0
    if odds <= -100.0:
        return 1.0 + 100.0 / abs(odds)
    return float("nan")


def power_devig(dec_home: float, dec_away: float) -> tuple[float, float, float]:
    """Compute power-method vig-free probabilities solving (1/d_H)^k + (1/d_A)^k = 1.

    Returns `(p_home, p_away, overround)`.
    """
    q_h = 1.0 / dec_home
    q_a = 1.0 / dec_away
    overround = q_h + q_a
    if overround <= 0.0 or not (np.isfinite(q_h) and np.isfinite(q_a)):
        return float("nan"), float("nan"), float("nan")
    if abs(overround - 1.0) < 1e-9:
        return q_h, q_a, overround

    lo, hi = 0.2, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (q_h**mid) + (q_a**mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p_h = q_h**k
    p_a = q_a**k
    tot = p_h + p_a
    return p_h / tot, p_a / tot, overround


def assign_half_season_period(game_dates: pd.Series, seasons: pd.Series) -> pd.Series:
    """Assign each game to an ordered half-season block ('YYYYH1' before Jul 15, 'YYYYH2' after)."""
    dt = pd.to_datetime(game_dates)
    is_h2 = (dt.dt.month > 7) | ((dt.dt.month == 7) & (dt.dt.day >= 15))
    return seasons.astype(str) + np.where(is_h2, "H2", "H1")


def build_mlb_design(df: pd.DataFrame) -> IndexedMatchupDesign:
    """Build strictly ridge-free indexed arrays with zero ghost parameters."""
    work = df.sort_values(["game_ts", "game_pk"]).reset_index(drop=True)
    work["period"] = assign_half_season_period(work["game_date"], work["season"])

    teams = tuple(sorted(set(work["home_team"].astype(str)) | set(work["away_team"].astype(str))))
    seasons = tuple(sorted(int(s) for s in work["season"].unique()))
    periods = tuple(sorted(work["period"].unique().tolist()))
    sp_ids = sorted(
        set(work.loc[work["home_sp_id"] > 0, "home_sp_id"].astype(int))
        | set(work.loc[work["away_sp_id"] > 0, "away_sp_id"].astype(int))
    )
    pitchers = tuple(sp_ids)
    venues = tuple(sorted(int(v) for v in work["venue_id"].unique()))

    team_map = {t: i for i, t in enumerate(teams)}
    pitcher_map = {p: i for i, p in enumerate(pitchers)}
    venue_map = {v: i for i, v in enumerate(venues)}
    period_map = {p: i for i, p in enumerate(periods)}
    season_map = {s: i for i, s in enumerate(seasons)}

    home_t = work["home_team"].astype(str).map(team_map).to_numpy(dtype=np.int32)
    away_t = work["away_team"].astype(str).map(team_map).to_numpy(dtype=np.int32)
    home_sp = np.array([pitcher_map.get(int(p), -1) for p in work["home_sp_id"]], dtype=np.int32)
    away_sp = np.array([pitcher_map.get(int(p), -1) for p in work["away_sp_id"]], dtype=np.int32)
    venue_idx = work["venue_id"].astype(int).map(venue_map).to_numpy(dtype=np.int32)
    period_idx = work["period"].map(period_map).to_numpy(dtype=np.int32)
    season_idx = work["season"].astype(int).map(season_map).to_numpy(dtype=np.int32)

    # Allocate season deviations ONLY for pitchers active in >= 2 seasons (eliminates 1-season ridge)
    seasons_by_pitcher: dict[int, set[int]] = {}
    for p_i, s_i in zip(home_sp, season_idx, strict=True):
        if p_i >= 0:
            seasons_by_pitcher.setdefault(int(p_i), set()).add(int(s_i))
    for p_i, s_i in zip(away_sp, season_idx, strict=True):
        if p_i >= 0:
            seasons_by_pitcher.setdefault(int(p_i), set()).add(int(s_i))

    multi_pairs: list[tuple[int, int]] = []
    multi_groups: list[int] = []
    g_counter = 0
    for p_i in sorted(seasons_by_pitcher):
        s_set = sorted(seasons_by_pitcher[p_i])
        if len(s_set) >= 2:
            for s_i in s_set:
                multi_pairs.append((p_i, s_i))
                multi_groups.append(g_counter)
            g_counter += 1

    multi_ps_pairs = tuple(multi_pairs)
    multi_ps_map = {pair: idx + 1 for idx, pair in enumerate(multi_ps_pairs)}

    home_sp_career = np.where(home_sp >= 0, home_sp + 1, 0).astype(np.int32)
    away_sp_career = np.where(away_sp >= 0, away_sp + 1, 0).astype(np.int32)
    home_sp_dev = np.array(
        [multi_ps_map.get((int(p), int(s)), 0) if p >= 0 else 0 for p, s in zip(home_sp, season_idx, strict=True)],
        dtype=np.int32,
    )
    away_sp_dev = np.array(
        [multi_ps_map.get((int(p), int(s)), 0) if p >= 0 else 0 for p, s in zip(away_sp, season_idx, strict=True)],
        dtype=np.int32,
    )

    h_inns_f5 = work["home_inns_f5"].to_numpy(dtype=np.float64) if "home_inns_f5" in work.columns else np.full(len(work), 5.0)
    a_inns_f5 = work["away_inns_f5"].to_numpy(dtype=np.float64) if "away_inns_f5" in work.columns else np.full(len(work), 5.0)
    h_inns_68 = work["home_inns_6to8"].to_numpy(dtype=np.float64) if "home_inns_6to8" in work.columns else np.full(len(work), 3.0)
    a_inns_69 = work["away_inns_6to9"].to_numpy(dtype=np.float64) if "away_inns_6to9" in work.columns else np.full(len(work), 4.0)

    return IndexedMatchupDesign(
        df=work,
        teams=teams,
        pitchers=pitchers,
        venues=venues,
        periods=periods,
        seasons=seasons,
        team_map=team_map,
        pitcher_map=pitcher_map,
        venue_map=venue_map,
        period_map=period_map,
        season_map=season_map,
        home_team_idx=home_t,
        away_team_idx=away_t,
        home_sp_idx=home_sp,
        away_sp_idx=away_sp,
        venue_idx=venue_idx,
        period_idx=period_idx,
        season_idx=season_idx,
        home_runs=work["home_runs"].to_numpy(dtype=np.int32),
        away_runs=work["away_runs"].to_numpy(dtype=np.int32),
        home_runs_f5=work["home_runs_f5"].to_numpy(dtype=np.int32) if "home_runs_f5" in work.columns else work["home_runs"].to_numpy(dtype=np.int32),
        away_runs_f5=work["away_runs_f5"].to_numpy(dtype=np.int32) if "away_runs_f5" in work.columns else work["away_runs"].to_numpy(dtype=np.int32),
        home_runs_6to8=work["home_runs_6to8"].to_numpy(dtype=np.int32) if "home_runs_6to8" in work.columns else np.zeros(len(work), dtype=np.int32),
        away_runs_6to9=work["away_runs_6to9"].to_numpy(dtype=np.int32) if "away_runs_6to9" in work.columns else np.zeros(len(work), dtype=np.int32),
        home_log_exp_f5=np.log(np.maximum(h_inns_f5, 1.0) / 5.0),
        away_log_exp_f5=np.log(np.maximum(a_inns_f5, 1.0) / 5.0),
        home_log_exp_6to8=np.log(np.maximum(h_inns_68, 1.0) / 3.0),
        away_log_exp_6to9=np.log(np.maximum(a_inns_69, 1.0) / 3.0),
        valid_h_6to8=h_inns_68 >= 1.0,
        valid_a_6to9=a_inns_69 >= 1.0,
        home_win=work["home_win"].to_numpy(dtype=np.int32),
        multi_season_ps_pairs=multi_ps_pairs,
        multi_season_ps_map=multi_ps_map,
        multi_season_group_idx=np.array(multi_groups, dtype=np.int32),
        n_multi_season_groups=g_counter,
        home_sp_career_idx=home_sp_career,
        away_sp_career_idx=away_sp_career,
        home_sp_dev_idx=home_sp_dev,
        away_sp_dev_idx=away_sp_dev,
    )


def _zero_center_groups_pt(raw_vals, group_idx: np.ndarray, n_groups: int):
    """Exact within-group zero-centering via projection matrix (eliminates career/season ridge)."""
    import pytensor.tensor as pt

    if n_groups == 0:
        return raw_vals
    counts = np.bincount(group_idx, minlength=n_groups).astype(np.float64)
    mean_mat = np.zeros((n_groups, len(group_idx)), dtype=np.float64)
    for k, g in enumerate(group_idx):
        mean_mat[g, k] = 1.0 / counts[g]
    group_means = pt.dot(pt.as_tensor_variable(mean_mat), raw_vals)
    return raw_vals - group_means[group_idx]


def build_bt_matchup_model(design: IndexedMatchupDesign):
    """M0: Hierarchical Bradley-Terry Team x Starting Pitcher Bernoulli win/loss model."""
    import pymc as pm
    import pytensor.tensor as pt

    n_teams = len(design.teams)
    n_periods = len(design.periods)
    n_pitchers = len(design.pitchers)
    n_multi = len(design.multi_season_ps_pairs)

    with pm.Model() as model:
        beta_home = pm.Normal("beta_home", mu=0.12, sigma=0.20)

        sigma_team_base = pm.HalfNormal("sigma_team_base", sigma=0.40)
        z_team_base = pm.ZeroSumNormal("z_team_base", sigma=1.0, shape=n_teams)
        team_base = pm.Deterministic("team_base", z_team_base * sigma_team_base)

        if n_periods > 1:
            sigma_team_dev = pm.HalfNormal("sigma_team_dev", sigma=0.25)
            z_team_dev = pm.ZeroSumNormal("z_team_dev", sigma=1.0, shape=(n_periods, n_teams))
            z_team_dev_orth = z_team_dev - pt.mean(z_team_dev, axis=0, keepdims=True)
            theta = pm.Deterministic("theta", team_base[None, :] + z_team_dev_orth * sigma_team_dev)
        else:
            pm.Deterministic("sigma_team_dev", pt.as_tensor_variable(0.10))
            theta = pm.Deterministic("theta", team_base[None, :])

        sigma_sp_career = pm.HalfNormal("sigma_sp_career", sigma=0.30)
        z_sp_career = pm.Normal("z_sp_career", mu=0.0, sigma=1.0, shape=n_pitchers)
        phi_career = pm.Deterministic("phi_career", z_sp_career * sigma_sp_career)
        phi_career_pad = pt.concatenate([pt.zeros(1), phi_career])

        if n_multi > 0:
            sigma_sp_season = pm.HalfNormal("sigma_sp_season", sigma=0.15)
            z_sp_dev = pm.Normal("z_sp_dev", mu=0.0, sigma=1.0, shape=n_multi)
            phi_dev_centered = _zero_center_groups_pt(
                z_sp_dev, design.multi_season_group_idx, design.n_multi_season_groups
            )
            phi_dev = pm.Deterministic("phi_dev", phi_dev_centered * sigma_sp_season)
            phi_dev_pad = pt.concatenate([pt.zeros(1), phi_dev])
        else:
            pm.Deterministic("sigma_sp_season", pt.as_tensor_variable(0.05))
            phi_dev_pad = pt.zeros(1)

        sp_h = phi_career_pad[design.home_sp_career_idx] + phi_dev_pad[design.home_sp_dev_idx]
        sp_a = phi_career_pad[design.away_sp_career_idx] + phi_dev_pad[design.away_sp_dev_idx]
        eta = (
            beta_home
            + theta[design.period_idx, design.home_team_idx]
            - theta[design.period_idx, design.away_team_idx]
            + sp_h
            - sp_a
        )
        pm.Bernoulli("y_win", logit_p=eta, observed=design.home_win)

    return model


def build_f5_bullpen_score_model(design: IndexedMatchupDesign, *, lkj_eta: float = 2.0):
    """M1: 4-Outcome Joint F5 (Starter) + Late-Inning (Bullpen) Negative Binomial Score Generator.

    Separates Innings 1-5 (Starter regime) from Late Innings (Home 6-8, Away 6-9) to avoid
    bottom-of-the-9th walk-off censoring and bullpen dilution of starting pitcher skill, while
    coupling Team Offense and Team Bullpen/Defense via an LKJ-Cholesky manifold.
    """
    import pymc as pm
    import pytensor.tensor as pt

    n_teams = len(design.teams)
    n_periods = len(design.periods)
    n_pitchers = len(design.pitchers)
    n_venues = len(design.venues)
    n_multi = len(design.multi_season_ps_pairs)

    with pm.Model() as model:
        mu_f5 = pm.Normal("mu_f5", mu=0.94, sigma=0.25)
        mu_lt = pm.Normal("mu_lt", mu=0.34, sigma=0.25)
        beta_home_f5 = pm.Normal("beta_home_f5", mu=0.04, sigma=0.10)
        beta_home_lt = pm.Normal("beta_home_lt", mu=0.04, sigma=0.10)

        log_alpha_f5 = pm.Normal("log_alpha_f5", mu=1.1, sigma=0.6)
        log_alpha_lt = pm.Normal("log_alpha_lt", mu=0.7, sigma=0.6)
        alpha_f5 = pm.Deterministic("alpha_f5", pt.exp(log_alpha_f5))
        alpha_lt = pm.Deterministic("alpha_lt", pt.exp(log_alpha_lt))
        w_def_f5 = pm.Beta("w_def_f5", alpha=2.0, beta=4.0)

        chol_base, corr_base, stds_base = pm.LKJCholeskyCov(
            "team_chol_base",
            n=2,
            eta=lkj_eta,
            sd_dist=pm.HalfNormal.dist(sigma=0.20),
            compute_corr=True,
        )
        pm.Deterministic("rho_team_off_bp", corr_base[0, 1])
        pm.Deterministic("sigma_team_off", stds_base[0])
        pm.Deterministic("sigma_team_bp", stds_base[1])

        z_off_b = pm.ZeroSumNormal("z_off_b", sigma=1.0, shape=n_teams)
        z_bp_b = pm.ZeroSumNormal("z_bp_b", sigma=1.0, shape=n_teams)
        eff_base = pt.matmul(pt.stack([z_off_b, z_bp_b], axis=1), chol_base.T)
        off_base = eff_base[:, 0]
        bp_base = eff_base[:, 1]

        if n_periods > 1:
            sigma_off_dev = pm.HalfNormal("sigma_off_dev", sigma=0.12)
            sigma_bp_dev = pm.HalfNormal("sigma_bp_dev", sigma=0.12)
            z_off_d = pm.ZeroSumNormal("z_off_d", sigma=1.0, shape=(n_periods, n_teams))
            z_bp_d = pm.ZeroSumNormal("z_bp_d", sigma=1.0, shape=(n_periods, n_teams))
            z_off_d_orth = z_off_d - pt.mean(z_off_d, axis=0, keepdims=True)
            z_bp_d_orth = z_bp_d - pt.mean(z_bp_d, axis=0, keepdims=True)
            team_off = pm.Deterministic("team_off", off_base[None, :] + z_off_d_orth * sigma_off_dev)
            team_bp = pm.Deterministic("team_bp", bp_base[None, :] + z_bp_d_orth * sigma_bp_dev)
        else:
            pm.Deterministic("sigma_off_dev", pt.as_tensor_variable(0.05))
            pm.Deterministic("sigma_bp_dev", pt.as_tensor_variable(0.05))
            team_off = pm.Deterministic("team_off", off_base[None, :])
            team_bp = pm.Deterministic("team_bp", bp_base[None, :])

        sigma_sp_career = pm.HalfNormal("sigma_sp_career", sigma=0.22)
        z_sp_career = pm.Normal("z_sp_career", mu=0.0, sigma=1.0, shape=n_pitchers)
        sp_career = pm.Deterministic("sp_career", z_sp_career * sigma_sp_career)
        sp_career_pad = pt.concatenate([pt.zeros(1), sp_career])

        if n_multi > 0:
            sigma_sp_season = pm.HalfNormal("sigma_sp_season", sigma=0.12)
            z_sp_dev = pm.Normal("z_sp_dev", mu=0.0, sigma=1.0, shape=n_multi)
            sp_dev_c = _zero_center_groups_pt(
                z_sp_dev, design.multi_season_group_idx, design.n_multi_season_groups
            )
            sp_dev = pm.Deterministic("sp_dev", sp_dev_c * sigma_sp_season)
            sp_dev_pad = pt.concatenate([pt.zeros(1), sp_dev])
        else:
            pm.Deterministic("sigma_sp_season", pt.as_tensor_variable(0.05))
            sp_dev_pad = pt.zeros(1)

        sp_h = sp_career_pad[design.home_sp_career_idx] + sp_dev_pad[design.home_sp_dev_idx]
        sp_a = sp_career_pad[design.away_sp_career_idx] + sp_dev_pad[design.away_sp_dev_idx]

        sigma_park = pm.HalfNormal("sigma_park", sigma=0.12)
        z_park = pm.ZeroSumNormal("z_park", sigma=1.0, shape=n_venues)
        park_eff = pm.Deterministic("park_eff", z_park * sigma_park)

        p_idx = design.period_idx
        h_idx = design.home_team_idx
        a_idx = design.away_team_idx
        off_h = team_off[p_idx, h_idx]
        off_a = team_off[p_idx, a_idx]
        bp_h = team_bp[p_idx, h_idx]
        bp_a = team_bp[p_idx, a_idx]
        pk = park_eff[design.venue_idx]

        log_mu_f5_h = mu_f5 + beta_home_f5 + off_h - sp_a - w_def_f5 * bp_a + pk + design.home_log_exp_f5
        log_mu_f5_a = mu_f5 + off_a - sp_h - w_def_f5 * bp_h + pk + design.away_log_exp_f5
        pm.NegativeBinomial("obs_f5_home", mu=pt.exp(log_mu_f5_h), alpha=alpha_f5, observed=design.home_runs_f5)
        pm.NegativeBinomial("obs_f5_away", mu=pt.exp(log_mu_f5_a), alpha=alpha_f5, observed=design.away_runs_f5)

        vh = design.valid_h_6to8
        va = design.valid_a_6to9
        log_mu_lt_h = (mu_lt + beta_home_lt + off_h - bp_a + pk + design.home_log_exp_6to8)[vh]
        log_mu_lt_a = (mu_lt + off_a - bp_h + pk + design.away_log_exp_6to9)[va]
        pm.NegativeBinomial("obs_lt_home", mu=pt.exp(log_mu_lt_h), alpha=alpha_lt, observed=design.home_runs_6to8[vh])
        pm.NegativeBinomial("obs_lt_away", mu=pt.exp(log_mu_lt_a), alpha=alpha_lt, observed=design.away_runs_6to9[va])

    return model


@dataclass(frozen=True)
class V2ComplexityConfig:
    """Phased complexity toggles for V2 MLB score-generator expansion (`V2a`/`V2b`/`V2c`)."""

    use_weather: bool = True
    use_lineup_platoon: bool = True
    use_fip_and_fatigue: bool = True


def build_v2_score_model(
    design: IndexedMatchupDesign,
    cfg: V2ComplexityConfig | None = None,
    *,
    lkj_eta: float = 2.0,
):
    """V2 Phased Complexity Expansion of `build_f5_bullpen_score_model`.

    Incrementally augments the 4-outcome F5+Bullpen Negative Binomial score generator with
    strictly pre-game causal covariates stored on `design.df`:
      - V2a (`use_weather`): shared game-level `temp_z`, signed `wind_out_z`, `is_dome`
      - V2b (`use_lineup_platoon`): PA-weighted Starting-9 batter `wOBA` + F5 L/R platoon
      - V2c (`use_fip_and_fatigue`): causal starter `K-BB-HR` FIP skill + 3-day bullpen pitch load
    """
    import pymc as pm
    import pytensor.tensor as pt

    c = cfg or V2ComplexityConfig()
    df = design.df
    n_teams = len(design.teams)
    n_periods = len(design.periods)
    n_pitchers = len(design.pitchers)
    n_venues = len(design.venues)
    n_multi = len(design.multi_season_ps_pairs)

    with pm.Model() as model:
        mu_f5 = pm.Normal("mu_f5", mu=0.94, sigma=0.25)
        mu_lt = pm.Normal("mu_lt", mu=0.34, sigma=0.25)
        beta_home_f5 = pm.Normal("beta_home_f5", mu=0.04, sigma=0.10)
        beta_home_lt = pm.Normal("beta_home_lt", mu=0.04, sigma=0.10)
        alpha_f5 = pm.Deterministic("alpha_f5", pt.exp(pm.Normal("log_alpha_f5", mu=1.1, sigma=0.6)))
        alpha_lt = pm.Deterministic("alpha_lt", pt.exp(pm.Normal("log_alpha_lt", mu=0.7, sigma=0.6)))
        w_def_f5 = pm.Beta("w_def_f5", alpha=2.0, beta=4.0)

        chol_base, corr_base, stds_base = pm.LKJCholeskyCov(
            "team_chol_base", n=2, eta=lkj_eta, sd_dist=pm.HalfNormal.dist(sigma=0.20), compute_corr=True
        )
        pm.Deterministic("rho_team_off_bp", corr_base[0, 1])
        pm.Deterministic("sigma_team_off", stds_base[0])
        pm.Deterministic("sigma_team_bp", stds_base[1])

        eff_base = pt.matmul(
            pt.stack([pm.ZeroSumNormal("z_off_b", sigma=1.0, shape=n_teams), pm.ZeroSumNormal("z_bp_b", sigma=1.0, shape=n_teams)], axis=1),
            chol_base.T,
        )
        if n_periods > 1:
            sig_od = pm.HalfNormal("sigma_off_dev", sigma=0.12)
            sig_bd = pm.HalfNormal("sigma_bp_dev", sigma=0.12)
            zod = pm.ZeroSumNormal("z_off_d", sigma=1.0, shape=(n_periods, n_teams))
            zbd = pm.ZeroSumNormal("z_bp_d", sigma=1.0, shape=(n_periods, n_teams))
            team_off = pm.Deterministic("team_off", eff_base[None, :, 0] + (zod - pt.mean(zod, axis=0, keepdims=True)) * sig_od)
            team_bp = pm.Deterministic("team_bp", eff_base[None, :, 1] + (zbd - pt.mean(zbd, axis=0, keepdims=True)) * sig_bd)
        else:
            team_off = pm.Deterministic("team_off", eff_base[None, :, 0])
            team_bp = pm.Deterministic("team_bp", eff_base[None, :, 1])

        sp_career = pm.Deterministic("sp_career", pm.Normal("z_sp_career", 0.0, 1.0, shape=n_pitchers) * pm.HalfNormal("sigma_sp_career", 0.22))
        sp_c_pad = pt.concatenate([pt.zeros(1), sp_career])
        if n_multi > 0:
            z_sd = pm.Normal("z_sp_dev", 0.0, 1.0, shape=n_multi)
            sp_dev = pm.Deterministic("sp_dev", _zero_center_groups_pt(z_sd, design.multi_season_group_idx, design.n_multi_season_groups) * pm.HalfNormal("sigma_sp_season", 0.12))
            sp_d_pad = pt.concatenate([pt.zeros(1), sp_dev])
        else:
            sp_d_pad = pt.zeros(1)

        sp_h = sp_c_pad[design.home_sp_career_idx] + sp_d_pad[design.home_sp_dev_idx]
        sp_a = sp_c_pad[design.away_sp_career_idx] + sp_d_pad[design.away_sp_dev_idx]
        park_eff = pm.Deterministic("park_eff", pm.ZeroSumNormal("z_park", 1.0, shape=n_venues) * pm.HalfNormal("sigma_park", 0.12))

        p_i, h_i, a_i = design.period_idx, design.home_team_idx, design.away_team_idx
        off_h, off_a, bp_h, bp_a, pk = team_off[p_i, h_i], team_off[p_i, a_i], team_bp[p_i, h_i], team_bp[p_i, a_i], park_eff[design.venue_idx]

        wx = (
            pm.Normal("gamma_temp", 0.025, 0.05) * df["temp_z"].to_numpy(dtype=np.float64)
            + pm.Normal("gamma_wind", 0.08, 0.08) * df["wind_out_z"].to_numpy(dtype=np.float64)
            + pm.Normal("gamma_dome", 0.0, 0.10) * df["is_dome"].to_numpy(dtype=np.float64)
        ) if c.use_weather else 0.0

        if c.use_lineup_platoon:
            b_lu = pm.Normal("beta_lu", 0.04, 0.06)
            b_pl = pm.Normal("beta_plat", 0.06, 0.10)
            lu_h, lu_a = b_lu * df["home_lu_woba_10"].to_numpy(dtype=np.float64), b_lu * df["away_lu_woba_10"].to_numpy(dtype=np.float64)
            pl_h, pl_a = b_pl * df["home_platoon_c"].to_numpy(dtype=np.float64), b_pl * df["away_platoon_c"].to_numpy(dtype=np.float64)
        else:
            lu_h = lu_a = pl_h = pl_a = 0.0

        if c.use_fip_and_fatigue:
            b_fp = pm.Normal("beta_fip", 0.15, 0.15)
            b_ft = pm.Normal("beta_fat", 0.02, 0.06)
            fp_h, fp_a = b_fp * df["home_sp_fip_z"].to_numpy(dtype=np.float64), b_fp * df["away_sp_fip_z"].to_numpy(dtype=np.float64)
            ft_h, ft_a = b_ft * df["home_bp_fat_z"].to_numpy(dtype=np.float64), b_ft * df["away_bp_fat_z"].to_numpy(dtype=np.float64)
        else:
            fp_h = fp_a = ft_h = ft_a = 0.0

        pm.NegativeBinomial("obs_f5_home", mu=pt.exp(mu_f5 + beta_home_f5 + wx + pk + design.home_log_exp_f5 + off_h + lu_h + pl_h - (sp_a + fp_a) - w_def_f5 * bp_a), alpha=alpha_f5, observed=design.home_runs_f5)
        pm.NegativeBinomial("obs_f5_away", mu=pt.exp(mu_f5 + wx + pk + design.away_log_exp_f5 + off_a + lu_a + pl_a - (sp_h + fp_h) - w_def_f5 * bp_h), alpha=alpha_f5, observed=design.away_runs_f5)

        vh, va = design.valid_h_6to8, design.valid_a_6to9
        pm.NegativeBinomial("obs_lt_home", mu=pt.exp((mu_lt + beta_home_lt + wx + pk + design.home_log_exp_6to8 + off_h + lu_h - (bp_a - ft_a))[vh]), alpha=alpha_lt, observed=design.home_runs_6to8[vh])
        pm.NegativeBinomial("obs_lt_away", mu=pt.exp((mu_lt + wx + pk + design.away_log_exp_6to9 + off_a + lu_a - (bp_h - ft_h))[va]), alpha=alpha_lt, observed=design.away_runs_6to9[va])

    return model


def nb_win_prob_exact(
    mu_h: np.ndarray,
    mu_a: np.ndarray,
    alpha_nb: np.ndarray,
    *,
    p_extra_home: float = 0.52,
    max_runs: int = 26,
) -> np.ndarray:
    """Exact discrete NegBin convolution P(R_H > R_A) + p_extra_home * P(R_H == R_A)."""
    k = np.arange(max_runs + 1, dtype=np.float64)[None, None, :]
    a = np.asarray(alpha_nb, dtype=np.float64)
    a = a[:, None, None] if a.ndim == 1 else a[..., None]
    mh = np.asarray(mu_h, dtype=np.float64)[..., None]
    ma = np.asarray(mu_a, dtype=np.float64)[..., None]

    comb = gammaln(k + a) - gammaln(a) - gammaln(k + 1.0)
    ph = np.exp(comb + a * np.log(a / (a + mh)) + k * np.log(mh / (a + mh)))
    pa = np.exp(comb + a * np.log(a / (a + ma)) + k * np.log(ma / (a + ma)))
    ph /= np.maximum(ph.sum(axis=-1, keepdims=True), 1e-12)
    pa /= np.maximum(pa.sum(axis=-1, keepdims=True), 1e-12)

    cdf_a_strict = np.cumsum(pa, axis=-1) - pa
    p_win = np.sum(ph * cdf_a_strict, axis=-1)
    p_tie = np.sum(ph * pa, axis=-1)
    return np.clip(p_win + p_extra_home * p_tie, 1e-6, 1.0 - 1e-6)


def _draw_pitcher_skill(
    sp_id: int,
    season: int,
    train_design: IndexedMatchupDesign,
    career_draws: np.ndarray,
    dev_draws: np.ndarray | None,
    sigma_career: np.ndarray,
    sigma_season: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Posterior predictive pitcher skill draw for active, returning, or debuting starters."""
    n_draws = len(sigma_career)
    p_idx = train_design.pitcher_map.get(sp_id, -1)
    if p_idx < 0:
        return np.sqrt(sigma_career**2 + sigma_season**2) * rng.standard_normal(n_draws)

    base = career_draws[:, p_idx]
    s_idx = train_design.season_map.get(season, -1)
    if dev_draws is not None and s_idx >= 0:
        d_idx = train_design.multi_season_ps_map.get((p_idx, s_idx), 0)
        if d_idx > 0:
            return base + dev_draws[:, d_idx - 1]
    if s_idx < 0 or (p_idx, s_idx) not in train_design.multi_season_ps_map:
        seen_in_season = s_idx >= 0 and np.any(
            ((train_design.home_sp_idx == p_idx) | (train_design.away_sp_idx == p_idx))
            & (train_design.season_idx == s_idx)
        )
        if not seen_in_season:
            return base + sigma_season * rng.standard_normal(n_draws)
    return base


def predict_bt_posterior_probs(
    idata,
    train_design: IndexedMatchupDesign,
    test_df: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate posterior predictive Home Win probability draws `(n_draws, n_test)` from M0."""
    post = idata.posterior
    beta_home = post["beta_home"].values.reshape(-1)
    team_base = post["team_base"].values.reshape(-1, len(train_design.teams))
    theta = post["theta"].values.reshape(-1, len(train_design.periods), len(train_design.teams))
    sig_dev = post["sigma_team_dev"].values.reshape(-1)
    phi_career = post["phi_career"].values.reshape(-1, len(train_design.pitchers))
    phi_dev = post["phi_dev"].values.reshape(-1, len(train_design.multi_season_ps_pairs)) if "phi_dev" in post else None
    sig_sp_c = post["sigma_sp_career"].values.reshape(-1)
    sig_sp_s = post["sigma_sp_season"].values.reshape(-1)

    n_draws = len(beta_home)
    last_period_str = train_design.periods[-1]
    theta_curr = theta[:, -1, :]
    theta_new = 0.5 * team_base + 0.5 * theta_curr + sig_dev[:, None] * rng.standard_normal(theta_curr.shape)
    theta_new -= theta_new.mean(axis=1, keepdims=True)
    test_periods = assign_half_season_period(test_df["game_date"], test_df["season"]).to_numpy()

    eta = np.empty((n_draws, len(test_df)), dtype=np.float64)
    for i, row in enumerate(test_df.itertuples(index=False)):
        h_idx = train_design.team_map.get(str(row.home_team), -1)
        a_idx = train_design.team_map.get(str(row.away_team), -1)
        t_mat = theta_new if test_periods[i] != last_period_str else theta_curr
        th_h = t_mat[:, h_idx] if h_idx >= 0 else np.zeros(n_draws)
        th_a = t_mat[:, a_idx] if a_idx >= 0 else np.zeros(n_draws)
        sp_h = _draw_pitcher_skill(int(row.home_sp_id), int(row.season), train_design, phi_career, phi_dev, sig_sp_c, sig_sp_s, rng)
        sp_a = _draw_pitcher_skill(int(row.away_sp_id), int(row.season), train_design, phi_career, phi_dev, sig_sp_c, sig_sp_s, rng)
        eta[:, i] = beta_home + (th_h - th_a) + (sp_h - sp_a)
    return expit(eta)


def predict_f5_bullpen_posterior_probs(
    idata,
    train_design: IndexedMatchupDesign,
    test_df: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate posterior predictive 9-inning expected runs & exact NegBin win probabilities from M1."""
    post = idata.posterior
    mu_f5 = post["mu_f5"].values.reshape(-1)
    mu_lt = post["mu_lt"].values.reshape(-1)
    bh_f5 = post["beta_home_f5"].values.reshape(-1)
    bh_lt = post["beta_home_lt"].values.reshape(-1)
    alpha_f5 = post["alpha_f5"].values.reshape(-1)
    alpha_lt = post["alpha_lt"].values.reshape(-1)
    w_def_f5 = post["w_def_f5"].values.reshape(-1)

    team_off = post["team_off"].values.reshape(-1, len(train_design.periods), len(train_design.teams))
    team_bp = post["team_bp"].values.reshape(-1, len(train_design.periods), len(train_design.teams))
    sig_off_d = post["sigma_off_dev"].values.reshape(-1)
    sig_bp_d = post["sigma_bp_dev"].values.reshape(-1)
    sp_career = post["sp_career"].values.reshape(-1, len(train_design.pitchers))
    sp_dev = post["sp_dev"].values.reshape(-1, len(train_design.multi_season_ps_pairs)) if "sp_dev" in post else None
    sig_sp_c = post["sigma_sp_career"].values.reshape(-1)
    sig_sp_s = post["sigma_sp_season"].values.reshape(-1)
    park_eff = post["park_eff"].values.reshape(-1, len(train_design.venues))
    sig_park = post["sigma_park"].values.reshape(-1)

    n_draws = len(mu_f5)
    extra_mask = train_design.df["innings"].to_numpy() > 9
    p_extra_home = float(train_design.home_win[extra_mask].mean()) if extra_mask.sum() >= 20 else 0.52

    off_curr = team_off[:, -1, :]
    bp_curr = team_bp[:, -1, :]
    off_new = 0.5 * team_off.mean(axis=1) + 0.5 * off_curr + sig_off_d[:, None] * rng.standard_normal(off_curr.shape)
    bp_new = 0.5 * team_bp.mean(axis=1) + 0.5 * bp_curr + sig_bp_d[:, None] * rng.standard_normal(bp_curr.shape)
    off_new -= off_new.mean(axis=1, keepdims=True)
    bp_new -= bp_new.mean(axis=1, keepdims=True)

    last_period_str = train_design.periods[-1]
    test_periods = assign_half_season_period(test_df["game_date"], test_df["season"]).to_numpy()

    mu9_h = np.empty((n_draws, len(test_df)), dtype=np.float64)
    mu9_a = np.empty((n_draws, len(test_df)), dtype=np.float64)

    for i, row in enumerate(test_df.itertuples(index=False)):
        h_idx = train_design.team_map.get(str(row.home_team), -1)
        a_idx = train_design.team_map.get(str(row.away_team), -1)
        v_idx = train_design.venue_map.get(int(row.venue_id), -1)
        is_new = test_periods[i] != last_period_str
        o_mat = off_new if is_new else off_curr
        b_mat = bp_new if is_new else bp_curr

        oh = o_mat[:, h_idx] if h_idx >= 0 else np.zeros(n_draws)
        oa = o_mat[:, a_idx] if a_idx >= 0 else np.zeros(n_draws)
        bh = b_mat[:, h_idx] if h_idx >= 0 else np.zeros(n_draws)
        ba = b_mat[:, a_idx] if a_idx >= 0 else np.zeros(n_draws)
        pk = park_eff[:, v_idx] if v_idx >= 0 else sig_park * rng.standard_normal(n_draws)
        sph = _draw_pitcher_skill(int(row.home_sp_id), int(row.season), train_design, sp_career, sp_dev, sig_sp_c, sig_sp_s, rng)
        spa = _draw_pitcher_skill(int(row.away_sp_id), int(row.season), train_design, sp_career, sp_dev, sig_sp_c, sig_sp_s, rng)

        m_f5_h = np.exp(np.clip(mu_f5 + bh_f5 + oh - spa - w_def_f5 * ba + pk, -2.0, 3.0))
        m_f5_a = np.exp(np.clip(mu_f5 + oa - sph - w_def_f5 * bh + pk, -2.0, 3.0))
        m_lt_h = (4.0 / 3.0) * np.exp(np.clip(mu_lt + bh_lt + oh - ba + pk, -2.0, 3.0))
        m_lt_a = (4.0 / 3.0) * np.exp(np.clip(mu_lt + oa - bh + pk, -2.0, 3.0))
        mu9_h[:, i] = m_f5_h + m_lt_h
        mu9_a[:, i] = m_f5_a + m_lt_a

    alpha_eff = 1.0 / (0.58**2 / alpha_f5 + 0.42**2 / alpha_lt)
    p_win_nb = nb_win_prob_exact(mu9_h, mu9_a, alpha_eff, p_extra_home=p_extra_home)
    return {"p_win_nb": p_win_nb, "mu_home": mu9_h, "mu_away": mu9_a}


def simulate_synthetic_mlb(
    *,
    n_teams: int = 12,
    n_seasons: int = 2,
    n_games_per_season: int = 600,
    n_pitchers_per_team: int = 5,
    seed: int = 20261206,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Simulate synthetic 4-outcome MLB games from the exact M1 DGP for parameter recovery."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    venues = list(range(100, 100 + n_teams))

    rho_true, sig_off_true, sig_bp_true = 0.55, 0.10, 0.11
    cov = np.array(
        [[sig_off_true**2, rho_true * sig_off_true * sig_bp_true],
         [rho_true * sig_off_true * sig_bp_true, sig_bp_true**2]]
    )
    eff_base = rng.multivariate_normal([0.0, 0.0], cov, size=n_teams)
    eff_base -= eff_base.mean(axis=0, keepdims=True)

    n_periods = n_seasons * 2
    off_dev = rng.normal(0.0, 0.04, size=(n_periods, n_teams))
    off_dev -= off_dev.mean(axis=1, keepdims=True)
    off_dev -= off_dev.mean(axis=0, keepdims=True)
    bp_dev = rng.normal(0.0, 0.04, size=(n_periods, n_teams))
    bp_dev -= bp_dev.mean(axis=1, keepdims=True)
    bp_dev -= bp_dev.mean(axis=0, keepdims=True)
    off_true = eff_base[None, :, 0] + off_dev
    bp_true = eff_base[None, :, 1] + bp_dev

    n_pitchers = n_teams * n_pitchers_per_team
    sp_ids = np.arange(500000, 500000 + n_pitchers)
    sp_career_true = rng.normal(0.0, 0.14, size=n_pitchers)
    sp_career_true -= sp_career_true.mean()
    sp_dev_true = rng.normal(0.0, 0.05, size=(n_pitchers, n_seasons))
    sp_dev_true -= sp_dev_true.mean(axis=1, keepdims=True)
    sp_season_true = sp_career_true[:, None] + sp_dev_true

    park_true = rng.normal(0.0, 0.08, size=n_teams)
    park_true -= park_true.mean()

    mu_f5_t, mu_lt_t, bh_f5_t, bh_lt_t, w_def_t, a_f5_t, a_lt_t = 0.94, 0.34, 0.04, 0.04, 0.25, 3.2, 2.0
    rows = []
    pk = 1
    for s_idx in range(n_seasons):
        yr = 2023 + s_idx
        for g in range(n_games_per_season):
            p_idx = s_idx * 2 + (0 if g < n_games_per_season // 2 else 1)
            g_date = pd.Timestamp(f"{yr}-04-01") + pd.Timedelta(days=int(180 * g / n_games_per_season))
            h_t = int(rng.integers(0, n_teams))
            a_t = int(rng.integers(0, n_teams - 1))
            if a_t >= h_t:
                a_t += 1
            h_sp_l = h_t * n_pitchers_per_team + int(rng.integers(0, n_pitchers_per_team))
            a_sp_l = a_t * n_pitchers_per_team + int(rng.integers(0, n_pitchers_per_team))

            mf5_h = float(np.exp(mu_f5_t + bh_f5_t + off_true[p_idx, h_t] - sp_season_true[a_sp_l, s_idx] - w_def_t * bp_true[p_idx, a_t] + park_true[h_t]))
            mf5_a = float(np.exp(mu_f5_t + off_true[p_idx, a_t] - sp_season_true[h_sp_l, s_idx] - w_def_t * bp_true[p_idx, h_t] + park_true[h_t]))
            mlt_h3 = float(np.exp(mu_lt_t + bh_lt_t + off_true[p_idx, h_t] - bp_true[p_idx, a_t] + park_true[h_t]))
            mlt_a4 = float(np.exp(mu_lt_t + np.log(4.0 / 3.0) + off_true[p_idx, a_t] - bp_true[p_idx, h_t] + park_true[h_t]))

            rf5_h = int(rng.poisson(rng.gamma(a_f5_t, mf5_h / a_f5_t)))
            rf5_a = int(rng.poisson(rng.gamma(a_f5_t, mf5_a / a_f5_t)))
            r68_h = int(rng.poisson(rng.gamma(a_lt_t, mlt_h3 / a_lt_t)))
            r69_a = int(rng.poisson(rng.gamma(a_lt_t, mlt_a4 / a_lt_t)))
            r9_h = int(rng.poisson(rng.gamma(a_lt_t / 3.0, (mlt_h3 / 3.0) / (a_lt_t / 3.0)))) if (rf5_h + r68_h <= rf5_a + r69_a) else 0
            rh, ra, innings = rf5_h + r68_h + r9_h, rf5_a + r69_a, 9
            if rh == ra:
                innings = 10
                if rng.random() < 0.52:
                    rh += 1
                else:
                    ra += 1

            rows.append(
                {
                    "game_pk": pk,
                    "season": yr,
                    "game_date": g_date.strftime("%Y-%m-%d"),
                    "game_ts": float(g_date.timestamp()) + pk,
                    "home_team": teams[h_t],
                    "away_team": teams[a_t],
                    "venue_id": venues[h_t],
                    "home_sp_id": int(sp_ids[h_sp_l]),
                    "away_sp_id": int(sp_ids[a_sp_l]),
                    "home_runs": rh,
                    "away_runs": ra,
                    "home_runs_f5": rf5_h,
                    "away_runs_f5": rf5_a,
                    "home_runs_6to8": r68_h,
                    "away_runs_6to9": r69_a,
                    "home_inns_f5": 5,
                    "away_inns_f5": 5,
                    "home_inns_6to8": 3,
                    "away_inns_6to9": 4,
                    "home_win": int(rh > ra),
                    "innings": innings,
                }
            )
            pk += 1

    truth = {
        "rho_team_off_bp": rho_true,
        "alpha_f5": a_f5_t,
        "alpha_lt": a_lt_t,
        "sigma_sp_career": 0.14,
        "team_off_last": off_true[-1],
        "team_bp_last": bp_true[-1],
        "sp_career": sp_career_true,
        "park_eff": park_true,
        "sp_ids": sp_ids,
    }
    return pd.DataFrame(rows), truth


def _simulate_bankroll(fracs: np.ndarray, pnl_unit: np.ndarray) -> tuple[np.ndarray, float]:
    """Compound bankroll trajectory starting at 1.0 and return `(equity_curve, max_drawdown_frac)`."""
    eq = np.empty(len(fracs), dtype=np.float64)
    cur, peak, max_dd = 1.0, 1.0, 0.0
    for i in range(len(fracs)):
        cur = max(cur * (1.0 + fracs[i] * pnl_unit[i]), 1e-6)
        eq[i] = cur
        peak = max(peak, cur)
        max_dd = max(max_dd, (peak - cur) / peak)
    return eq, float(max_dd)


def evaluate_posterior_ev_gate(
    df: pd.DataFrame,
    p_draws: np.ndarray,
    *,
    model_name: str,
    market_tier: str,
    dec_home_col: str,
    dec_away_col: str,
    gate_prob: float = 0.75,
    ev_margin: float = 0.0,
    kelly_frac_clb: float = 0.50,
    kelly_frac_point: float = 0.25,
    max_bet_frac: float = 0.03,
    seed: int = 20261206,
) -> tuple[EvGateSummary, pd.DataFrame]:
    """Evaluate posterior EV decision gating `P(EV > m | data) >= gate_prob`, CLV, and Kelly equity."""
    dec_h = df[dec_home_col].to_numpy(dtype=np.float64)
    dec_a = df[dec_away_col].to_numpy(dtype=np.float64)
    y_h = df["home_win"].to_numpy(dtype=np.int32)
    p_close_h = df["close_p_home_cons"].to_numpy(dtype=np.float64)
    seasons = df["season"].to_numpy(dtype=np.int32)
    dates = df["game_date"].to_numpy()

    valid = np.isfinite(dec_h) & np.isfinite(dec_a) & (dec_h > 1.01) & (dec_a > 1.01)
    ev_h_draws = p_draws * dec_h[None, :] - 1.0
    ev_a_draws = (1.0 - p_draws) * dec_a[None, :] - 1.0
    prob_pos_h = np.mean(ev_h_draws > ev_margin, axis=0)
    prob_pos_a = np.mean(ev_a_draws > ev_margin, axis=0)

    p_mean_h = np.mean(p_draws, axis=0)
    alpha_q = 1.0 - gate_prob
    p_low_h = np.quantile(p_draws, alpha_q, axis=0)
    p_low_a = np.quantile(1.0 - p_draws, alpha_q, axis=0)

    bet_side = np.zeros(len(df), dtype=np.int8)
    bet_side[valid & (prob_pos_h >= gate_prob) & (prob_pos_h >= prob_pos_a)] = 1
    bet_side[valid & (prob_pos_a >= gate_prob) & (prob_pos_a > prob_pos_h)] = -1

    mask = bet_side != 0
    n_games, n_bets = int(valid.sum()), int(mask.sum())
    if n_bets == 0:
        return (
            EvGateSummary(
                model_name=model_name, market_tier=market_tier, gate_prob=gate_prob, ev_margin=ev_margin,
                n_games=n_games, n_bets=0, bet_rate_pct=0.0, win_rate_pct=0.0, avg_dec_odds=0.0,
                mean_pred_ev_pct=0.0, mean_clv_pct=0.0, clv_z_stat=0.0, roi_flat_pct=0.0, units_profit=0.0,
                roi_se_pct=0.0, roi_z_stat=0.0, roi_p_value=1.0, bayes_prob_pos_roi=0.0, max_dd_units=0.0,
                kelly_clb_final_mult=1.0, kelly_clb_cagr_pct=0.0, kelly_clb_max_dd_pct=0.0,
                kelly_q25_final_mult=1.0, kelly_q25_max_dd_pct=0.0, season_rois={},
            ),
            pd.DataFrame(),
        )

    is_h = bet_side[mask] == 1
    dec = np.where(is_h, dec_h[mask], dec_a[mask])
    won = np.where(is_h, y_h[mask] == 1, y_h[mask] == 0).astype(np.float64)
    p_hat = np.where(is_h, p_mean_h[mask], 1.0 - p_mean_h[mask])
    p_low = np.where(is_h, p_low_h[mask], p_low_a[mask])
    p_cl = np.where(is_h, p_close_h[mask], 1.0 - p_close_h[mask])
    pnl = np.where(won > 0.5, dec - 1.0, -1.0)
    pred_ev = p_hat * dec - 1.0
    clv = p_cl * dec - 1.0

    units_profit = float(np.sum(pnl))
    roi_flat = units_profit / n_bets
    roi_se = float(np.sqrt(np.sum(dec - 1.0)) / n_bets)
    roi_z = float(roi_flat / max(roi_se, 1e-12))
    roi_pval = float(1.0 - norm.cdf(roi_z))

    clv_valid = clv[np.isfinite(clv)]
    mean_clv = float(np.mean(clv_valid)) if len(clv_valid) else 0.0
    clv_se = float(np.std(clv_valid, ddof=1) / np.sqrt(len(clv_valid))) if len(clv_valid) > 1 else 1.0
    clv_z = float(mean_clv / max(clv_se, 1e-12))

    rng = np.random.default_rng(seed)
    bayes_p_pos = float(np.mean((rng.dirichlet(np.ones(n_bets), size=2000) @ pnl) > 0.0))

    cum_u = np.cumsum(pnl)
    run_max = np.maximum.accumulate(np.concatenate([[0.0], cum_u]))[1:]
    max_dd_u = float(np.max(run_max - cum_u))

    f_clb = np.clip(kelly_frac_clb * np.maximum(0.0, (p_low * dec - 1.0) / (dec - 1.0)), 0.0, max_bet_frac)
    f_q25 = np.clip(kelly_frac_point * np.maximum(0.0, (p_hat * dec - 1.0) / (dec - 1.0)), 0.0, max_bet_frac)
    eq_clb, dd_clb = _simulate_bankroll(f_clb, pnl)
    eq_q25, dd_q25 = _simulate_bankroll(f_q25, pnl)

    b_seasons = seasons[mask]
    uniq_s = np.unique(b_seasons)
    n_years = float(len(uniq_s) - 1) + 0.70 if (2025 in uniq_s and len(uniq_s) >= 2) else max(float(len(uniq_s)), 1.0)
    cagr_clb = float((eq_clb[-1] ** (1.0 / n_years) - 1.0) * 100.0) if eq_clb[-1] > 0 else -100.0

    season_rois: dict[str, dict[str, float]] = {}
    for yr in sorted(uniq_s):
        sm = b_seasons == yr
        s_n = int(sm.sum())
        s_prof = float(np.sum(pnl[sm]))
        season_rois[str(int(yr))] = {
            "n_bets": s_n,
            "units_profit": round(s_prof, 2),
            "roi_pct": round((s_prof / s_n) * 100.0, 2),
            "clv_pct": round(float(np.nanmean(clv[sm])) * 100.0, 2),
            "win_rate_pct": round(float(np.mean(won[sm])) * 100.0, 2),
        }

    ledger = pd.DataFrame(
        {
            "game_date": dates[mask],
            "season": b_seasons,
            "side": np.where(is_h, "HOME", "AWAY"),
            "dec_odds": dec,
            "p_model_mean": p_hat,
            "p_model_lower": p_low,
            "p_close_cons": p_cl,
            "pred_ev": pred_ev,
            "clv": clv,
            "won": won,
            "pnl_flat": pnl,
            "cum_units": cum_u,
            "eq_clb": eq_clb,
            "eq_q25": eq_q25,
        }
    )
    summary = EvGateSummary(
        model_name=model_name, market_tier=market_tier, gate_prob=gate_prob, ev_margin=ev_margin,
        n_games=n_games, n_bets=n_bets, bet_rate_pct=round(100.0 * n_bets / max(n_games, 1), 2),
        win_rate_pct=round(float(np.mean(won)) * 100.0, 2), avg_dec_odds=round(float(np.mean(dec)), 3),
        mean_pred_ev_pct=round(float(np.mean(pred_ev)) * 100.0, 2), mean_clv_pct=round(mean_clv * 100.0, 3),
        clv_z_stat=round(clv_z, 2), roi_flat_pct=round(roi_flat * 100.0, 3), units_profit=round(units_profit, 2),
        roi_se_pct=round(roi_se * 100.0, 3), roi_z_stat=round(roi_z, 2), roi_p_value=round(roi_pval, 4),
        bayes_prob_pos_roi=round(bayes_p_pos, 4), max_dd_units=round(max_dd_u, 2),
        kelly_clb_final_mult=round(float(eq_clb[-1]), 4), kelly_clb_cagr_pct=round(cagr_clb, 2),
        kelly_clb_max_dd_pct=round(dd_clb * 100.0, 2), kelly_q25_final_mult=round(float(eq_q25[-1]), 4),
        kelly_q25_max_dd_pct=round(dd_q25 * 100.0, 2), season_rois=season_rois,
    )
    return summary, ledger


def compute_bankroll_requirements(
    *,
    roi_pct: float,
    bets_per_season: int,
    avg_dec_odds: float = 2.05,
    target_annual_profit_usd: float = 10_000.0,
    max_acceptable_dd_pct: float = 25.0,
    dd_risk_tolerance: float = 0.05,
    n_sims: int = 10_000,
    seed: int = 20261206,
) -> dict[str, float]:
    """Monte Carlo bankroll & single-season losing-year calculator under flat unit variance."""
    edge = roi_pct / 100.0
    if edge <= 0.0 or bets_per_season <= 0:
        return {
            "edge_pct": roi_pct,
            "bets_per_season": float(bets_per_season),
            "required_units_for_25pct_dd_guard": float("inf"),
            "required_bankroll_usd_for_10k_yr": float("inf"),
            "prob_losing_season_pct": 100.0,
        }

    p_win = (1.0 + edge) / avg_dec_odds
    rng = np.random.default_rng(seed)
    pnls = np.where(rng.random((n_sims, bets_per_season)) < p_win, avg_dec_odds - 1.0, -1.0)
    cum = np.cumsum(pnls, axis=1)
    season_end = cum[:, -1]
    peaks = np.maximum.accumulate(np.hstack([np.zeros((n_sims, 1)), cum]), axis=1)[:, 1:]
    dd_q = float(np.quantile(np.max(peaks - cum, axis=1), 1.0 - dd_risk_tolerance))
    req_units = dd_q / (max_acceptable_dd_pct / 100.0)
    exp_units = edge * bets_per_season
    unit_usd = target_annual_profit_usd / exp_units
    req_bankroll = req_units * unit_usd

    return {
        "edge_pct": round(roi_pct, 2),
        "bets_per_season": float(bets_per_season),
        "expected_units_per_season": round(exp_units, 1),
        "season_sd_units": round(float(np.std(season_end)), 1),
        "prob_losing_season_pct": round(float(np.mean(season_end < 0.0)) * 100.0, 1),
        "dd_95th_pct_units": round(dd_q, 1),
        "required_units_for_25pct_dd_guard": round(req_units, 1),
        "unit_size_usd_for_10k_yr": round(unit_usd, 1),
        "required_bankroll_usd_for_10k_yr": round(req_bankroll, 0),
        "required_bankroll_usd_for_25k_yr": round(req_bankroll * 2.5, 0),
    }


def run_market_residual_check(
    df: pd.DataFrame,
    p_midas_draws: np.ndarray,
    *,
    mkt_prob_col: str = "open_p_home_cons",
    min_train_games: int = 400,
    refit_step: int = 250,
    n_draws: int = 1000,
    seed: int = 20261206,
) -> tuple[np.ndarray, dict[str, object]]:
    """Strictly chronological Bayesian residual test of incremental MIDAS alpha beyond market odds."""
    n_games = len(df)
    y = df["home_win"].to_numpy(dtype=np.float64)
    l_mkt = logit(np.clip(df[mkt_prob_col].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4))
    rng = np.random.default_rng(seed)
    l_m1_draws = logit(np.clip(p_midas_draws[rng.integers(0, p_midas_draws.shape[0], size=n_draws), :], 1e-4, 1.0 - 1e-4))
    l_m1_mean = logit(np.clip(p_midas_draws.mean(axis=0), 1e-4, 1.0 - 1e-4))
    X_all = np.column_stack([np.ones(n_games), l_mkt, l_m1_mean - l_mkt])

    def _fit_laplace(X: np.ndarray, yv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu0 = np.array([0.0, 1.0, 0.0])
        inv_v = np.array([1.0 / 0.3**2, 1.0 / 0.3**2, 1.0 / 0.5**2])

        def nll(w: np.ndarray) -> float:
            eta = X @ w
            return float(np.sum(np.logaddexp(0.0, eta) - yv * eta) + 0.5 * np.sum(inv_v * (w - mu0) ** 2))

        def grad(w: np.ndarray) -> np.ndarray:
            return X.T @ (expit(X @ w) - yv) + inv_v * (w - mu0)

        w_map = minimize(nll, x0=mu0, jac=grad, method="BFGS").x
        p_map = expit(X @ w_map)
        cov = np.linalg.inv((X.T * (p_map * (1.0 - p_map))) @ X + np.diag(inv_v))
        return w_map, cov

    out_draws = np.full((n_draws, n_games), np.nan, dtype=np.float64)
    for start in range(min_train_games, n_games, refit_step):
        end = min(start + refit_step, n_games)
        w_map, cov = _fit_laplace(X_all[:start], y[:start])
        w_draws = rng.multivariate_normal(w_map, cov, size=n_draws)
        eta = w_draws[:, 0:1] + w_draws[:, 1:2] * l_mkt[None, start:end] + w_draws[:, 2:3] * (l_m1_draws[:, start:end] - l_mkt[None, start:end])
        out_draws[:, start:end] = expit(eta)

    w_full, cov_full = _fit_laplace(X_all, y)
    w_full_draws = rng.multivariate_normal(w_full, cov_full, size=4000)
    diag = {
        "n_oos_games": n_games,
        "mkt_col": mkt_prob_col,
        "b0_mean": round(float(w_full[0]), 4),
        "kappa_mkt_mean": round(float(w_full[1]), 4),
        "beta_midas_mean": round(float(w_full[2]), 4),
        "beta_midas_se": round(float(np.sqrt(cov_full[2, 2])), 4),
        "beta_midas_ci90": [round(float(np.quantile(w_full_draws[:, 2], 0.05)), 4), round(float(np.quantile(w_full_draws[:, 2], 0.95)), 4)],
        "prob_beta_midas_gt_0": round(float(np.mean(w_full_draws[:, 2] > 0.0)), 4),
    }
    return out_draws, diag


def run_multibook_judge_calibration(
    df: pd.DataFrame,
    *,
    prefix: str = "close",
    min_train_games: int = 400,
    refit_step: int = 250,
    n_draws: int = 1000,
    seed: int = 20261206,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Chronological Judge-BT sharpness-weighted calibration across multiple sportsbooks."""
    n_games = len(df)
    y = df["home_win"].to_numpy(dtype=np.float64)
    book_logits = np.full((n_games, len(TRACKED_SPORTSBOOKS)), np.nan, dtype=np.float64)
    for j, sb in enumerate(TRACKED_SPORTSBOOKS):
        dh = df[f"{prefix}_{sb}_dec_home"].to_numpy(dtype=np.float64)
        da = df[f"{prefix}_{sb}_dec_away"].to_numpy(dtype=np.float64)
        for i in range(n_games):
            if np.isfinite(dh[i]) and np.isfinite(da[i]) and dh[i] > 1.01 and da[i] > 1.01:
                ph, _, _ = power_devig(dh[i], da[i])
                if np.isfinite(ph):
                    book_logits[i, j] = float(logit(np.clip(ph, 1e-4, 1.0 - 1e-4)))

    rng = np.random.default_rng(seed)
    out_draws = np.full((n_draws, n_games), np.nan, dtype=np.float64)
    book_stats: dict[str, dict[str, float]] = {}

    for start in range(min_train_games, n_games, refit_step):
        end = min(start + refit_step, n_games)
        weights = np.zeros(len(TRACKED_SPORTSBOOKS), dtype=np.float64)
        kappas = np.ones(len(TRACKED_SPORTSBOOKS), dtype=np.float64)
        b0s = np.zeros(len(TRACKED_SPORTSBOOKS), dtype=np.float64)

        for j, sb in enumerate(TRACKED_SPORTSBOOKS):
            lj = book_logits[:start, j]
            ok = np.isfinite(lj)
            if ok.sum() < 100:
                continue
            Xj = np.column_stack([np.ones(ok.sum()), lj[ok]])
            yj = y[:start][ok]

            def nll_b(w: np.ndarray, Xm=Xj, ym=yj) -> float:
                eta = Xm @ w
                return float(np.sum(np.logaddexp(0.0, eta) - ym * eta) + 0.5 * (w[0] / 0.25) ** 2 + 0.5 * ((w[1] - 1.0) / 0.25) ** 2)

            res = minimize(nll_b, x0=np.array([0.0, 1.0]), method="BFGS")
            b0s[j], kappas[j] = float(res.x[0]), float(res.x[1])
            p_raw = np.clip(expit(lj[ok]), 1e-6, 1.0 - 1e-6)
            ll = float(-np.mean(yj * np.log(p_raw) + (1.0 - yj) * np.log(1.0 - p_raw)))
            weights[j] = float(np.exp(-200.0 * ll))
            book_stats[sb] = {"n_train": int(ok.sum()), "b0_bias": round(b0s[j], 4), "kappa_sharpness": round(kappas[j], 4), "raw_logloss": round(ll, 5)}

        weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(TRACKED_SPORTSBOOKS)) / len(TRACKED_SPORTSBOOKS)
        for j, sb in enumerate(TRACKED_SPORTSBOOKS):
            if sb in book_stats:
                book_stats[sb]["weight"] = round(float(weights[j]), 4)

        for i in range(start, end):
            row_l = book_logits[i]
            ok = np.isfinite(row_l) & (weights > 0)
            if ok.sum() < 2:
                continue
            cal_l = b0s[ok] + kappas[ok] * row_l[ok]
            w_ok = weights[ok] / weights[ok].sum()
            mu_eta = float(np.sum(w_ok * cal_l))
            sd_eta = float(np.sqrt(max(float(np.sum(w_ok * (cal_l - mu_eta) ** 2)), 0.0) + 0.025**2))
            out_draws[:, i] = expit(rng.normal(mu_eta, sd_eta, size=n_draws))

    return out_draws, book_stats


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yv = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))
