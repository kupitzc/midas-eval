"""Reproducible Case Study (Post 3): MLB Latent Score Generators & Sports Market Efficiency.

Demonstrates domain transfer of `midas-eval` beyond AI benchmarks on 12,148 real MLB games
(2021–2025) and 10,985 score-verified multi-book opening/closing moneyline odds records:
  - `--mode fetch`       : Download MLB Stats API schedules & SBR historical odds into `data/raw/mlb_midas/`.
  - `--mode validate`    : Run PyMC 6 + `nutpie` synthetic parameter recovery for 4-outcome F5/Bullpen MIDAS.
  - `--mode walkforward` : Run 40 chronological rolling-window HMC/NUTS blocks across 2022–2025 (8,801 games).
  - `--mode analyze`     : Compute OOS log-loss, market-residual alpha, Judge-BT multi-book calibration,
                           posterior EV gating, Monte Carlo bankroll math, and render Figures 10 & 11.
  - `--mode all`         : Run fetch -> validate -> walkforward -> analyze end-to-end.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logit
from scipy.stats import spearmanr

from midas_eval.models.sports_midas import (
    TRACKED_SPORTSBOOKS,
    american_to_decimal,
    binary_log_loss,
    brier_score,
    build_bt_matchup_model,
    build_f5_bullpen_score_model,
    build_mlb_design,
    compute_bankroll_requirements,
    evaluate_posterior_ev_gate,
    power_devig,
    predict_bt_posterior_probs,
    predict_f5_bullpen_posterior_probs,
    run_market_residual_check,
    run_multibook_judge_calibration,
    simulate_synthetic_mlb,
)

MLB_ID_TO_CODE: dict[int, str] = {
    108: "LAA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHC", 113: "CIN",
    114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KC", 119: "LAD",
    120: "WSH", 121: "NYM", 133: "ATH", 134: "PIT", 135: "SD", 136: "SEA",
    137: "SF", 138: "STL", 139: "TB", 140: "TEX", 141: "TOR", 142: "MIN",
    143: "PHI", 144: "ATL", 145: "CHW", 146: "MIA", 147: "NYY", 158: "MIL",
}

SBR_SHORT_TO_CODE: dict[str, str] = {
    "ARI": "ARI", "AZ": "ARI", "ATH": "ATH", "OAK": "ATH", "ATL": "ATL",
    "BAL": "BAL", "BOS": "BOS", "CHC": "CHC", "CHW": "CHW", "CIN": "CIN",
    "CLE": "CLE", "COL": "COL", "DET": "DET", "HOU": "HOU", "KC": "KC",
    "LAA": "LAA", "LAD": "LAD", "MIA": "MIA", "MIL": "MIL", "MIN": "MIN",
    "NYM": "NYM", "NYY": "NYY", "PHI": "PHI", "PIT": "PIT", "SD": "SD",
    "SEA": "SEA", "SF": "SF", "STL": "STL", "TB": "TB", "TEX": "TEX",
    "TOR": "TOR", "WAS": "WSH", "WSH": "WSH",
}

SBR_RELEASE_URL = (
    "https://github.com/ArnavSaraogi/mlb-odds-scraper/releases/download/dataset/mlb_odds_dataset.json"
)


def _is_valid_american(odds: object) -> bool:
    if odds is None or isinstance(odds, bool):
        return False
    try:
        val = float(odds)
    except (TypeError, ValueError):
        return False
    return np.isfinite(val) and ((100.0 <= val <= 1200.0) or (-1200.0 <= val <= -100.0))


def _summarize_quotes(quotes: list[tuple[str, float, float]], prefix: str) -> dict[str, object]:
    out: dict[str, object] = {
        f"{prefix}_n_books": 0,
        f"{prefix}_p_home_cons": np.nan,
        f"{prefix}_p_home_std": np.nan,
        f"{prefix}_dec_home_med": np.nan,
        f"{prefix}_dec_away_med": np.nan,
        f"{prefix}_dec_home_best": np.nan,
        f"{prefix}_dec_away_best": np.nan,
        f"{prefix}_dec_home_2nd": np.nan,
        f"{prefix}_dec_away_2nd": np.nan,
        f"{prefix}_vig_med": np.nan,
        f"{prefix}_vig_best": np.nan,
        f"{prefix}_outlier_dropped": 0,
    }
    for sb in TRACKED_SPORTSBOOKS:
        out[f"{prefix}_{sb}_dec_home"] = np.nan
        out[f"{prefix}_{sb}_dec_away"] = np.nan
    if not quotes:
        return out

    rows = []
    for sb, dh, da in quotes:
        ph, _, ov = power_devig(dh, da)
        if not np.isfinite(ph) or ov < 0.99 or ov > 1.15:
            out[f"{prefix}_outlier_dropped"] = int(out[f"{prefix}_outlier_dropped"]) + 1
            continue
        rows.append((sb, dh, da, ph, ov))
    if not rows:
        return out
    if len(rows) >= 3:
        med = float(np.median([r[3] for r in rows]))
        clean = [r for r in rows if abs(r[3] - med) <= 0.08]
        out[f"{prefix}_outlier_dropped"] = int(out[f"{prefix}_outlier_dropped"]) + (len(rows) - len(clean))
        if clean:
            rows = clean

    phs = np.array([r[3] for r in rows], dtype=np.float64)
    dhs = np.array([r[1] for r in rows], dtype=np.float64)
    das = np.array([r[2] for r in rows], dtype=np.float64)
    ovs = np.array([r[4] for r in rows], dtype=np.float64)
    for sb, dh, da, _, _ in rows:
        if sb in TRACKED_SPORTSBOOKS:
            out[f"{prefix}_{sb}_dec_home"] = dh
            out[f"{prefix}_{sb}_dec_away"] = da

    oh, oa = np.argsort(dhs)[::-1], np.argsort(das)[::-1]
    out[f"{prefix}_n_books"] = len(rows)
    out[f"{prefix}_p_home_cons"] = float(np.median(phs))
    out[f"{prefix}_p_home_std"] = float(np.std(phs, ddof=1)) if len(phs) >= 2 else 0.0
    out[f"{prefix}_dec_home_med"] = float(np.median(dhs))
    out[f"{prefix}_dec_away_med"] = float(np.median(das))
    out[f"{prefix}_dec_home_best"] = float(dhs[oh[0]])
    out[f"{prefix}_dec_away_best"] = float(das[oa[0]])
    out[f"{prefix}_dec_home_2nd"] = float(dhs[oh[1]]) if len(dhs) >= 2 else float(dhs[oh[0]])
    out[f"{prefix}_dec_away_2nd"] = float(das[oa[1]]) if len(das) >= 2 else float(das[oa[0]])
    out[f"{prefix}_vig_med"] = float(np.median(ovs) - 1.0)
    out[f"{prefix}_vig_best"] = float((1.0 / dhs[oh[0]]) + (1.0 / das[oa[0]]) - 1.0)
    return out


def fetch_and_prepare_dataset(raw_dir: Path) -> Path:
    """Download 2021–2025 MLB Stats API schedules & SBR historical odds and merge into parquet."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = raw_dir / "mlb_games_2021_2025.parquet"
    if parquet_path.exists():
        print(f"Using existing prepared dataset: {parquet_path}")
        return parquet_path

    odds_path = raw_dir / "mlb_odds_dataset.json"
    if not odds_path.exists():
        print(f"Downloading SBR historical MLB odds -> {odds_path} ...")
        req = urllib.request.Request(SBR_RELEASE_URL, headers={"User-Agent": "midas-eval/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            odds_path.write_bytes(resp.read())

    for yr in (2021, 2022, 2023, 2024, 2025):
        sched_path = raw_dir / f"mlb_schedule_{yr}.json"
        if not sched_path.exists():
            print(f"Fetching MLB Stats API {yr} regular-season schedule & linescores...")
            url = (
                f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={yr}"
                "&gameTypes=R&hydrate=probablePitcher,linescore,venue"
            )
            with urllib.request.urlopen(url, timeout=60) as resp:
                sched_path.write_bytes(resp.read())

    # Parse schedules
    by_pk: dict[int, dict[str, object]] = {}
    for yr in (2021, 2022, 2023, 2024, 2025):
        payload = json.loads((raw_dir / f"mlb_schedule_{yr}.json").read_text(encoding="utf-8"))
        for dblk in payload.get("dates", []):
            for g in dblk.get("games", []):
                if g.get("gameType") != "R":
                    continue
                st = g.get("status", {})
                if st.get("abstractGameState") != "Final" or st.get("detailedState") not in ("Final", "Completed Early"):
                    continue
                hb, ab = g["teams"]["home"], g["teams"]["away"]
                hr, ar = hb.get("score"), ab.get("score")
                if hr is None or ar is None or hr == ar:
                    continue
                ls = g.get("linescore") or {}
                h_f5 = a_f5 = h_68 = a_69 = hf5_n = af5_n = h68_n = a69_n = 0
                for inn in ls.get("innings") or []:
                    num = int(inn.get("num", 0) or 0)
                    hri = (inn.get("home") or {}).get("runs")
                    ari = (inn.get("away") or {}).get("runs")
                    if 1 <= num <= 5:
                        if hri is not None:
                            h_f5 += int(hri)
                            hf5_n += 1
                        if ari is not None:
                            a_f5 += int(ari)
                            af5_n += 1
                    elif 6 <= num <= 8:
                        if hri is not None:
                            h_68 += int(hri)
                            h68_n += 1
                        if ari is not None:
                            a_69 += int(ari)
                            a69_n += 1
                    elif num == 9 and ari is not None:
                        a_69 += int(ari)
                        a69_n += 1

                pk = int(g["gamePk"])
                hsp, asp = hb.get("probablePitcher") or {}, ab.get("probablePitcher") or {}
                by_pk[pk] = {
                    "game_pk": pk,
                    "season": yr,
                    "game_date": dblk["date"],
                    "game_ts": datetime.fromisoformat(g["gameDate"]).timestamp(),
                    "home_team": MLB_ID_TO_CODE[int(hb["team"]["id"])],
                    "away_team": MLB_ID_TO_CODE[int(ab["team"]["id"])],
                    "venue_id": int((g.get("venue") or {}).get("id", -1)),
                    "home_sp_id": int(hsp["id"]) if hsp.get("id") else -1,
                    "away_sp_id": int(asp["id"]) if asp.get("id") else -1,
                    "home_runs": int(hr),
                    "away_runs": int(ar),
                    "home_runs_f5": h_f5,
                    "away_runs_f5": a_f5,
                    "home_runs_6to8": h_68,
                    "away_runs_6to9": a_69,
                    "home_inns_f5": hf5_n,
                    "away_inns_f5": af5_n,
                    "home_inns_6to8": h68_n,
                    "away_inns_6to9": a69_n,
                    "home_win": int(hr > ar),
                    "innings": int(ls.get("currentInning", 9) or 9),
                }
    sched = pd.DataFrame(by_pk.values()).sort_values(["game_ts", "game_pk"]).reset_index(drop=True)

    # Parse SBR odds
    odds_raw = json.loads(odds_path.read_text(encoding="utf-8"))
    orecs = []
    for games in odds_raw.values():
        for g in games:
            gv = g.get("gameView") or {}
            if gv.get("gameType") != "R":
                continue
            hs = (gv.get("homeTeam") or {}).get("shortName")
            as_ = (gv.get("awayTeam") or {}).get("shortName")
            if hs not in SBR_SHORT_TO_CODE or as_ not in SBR_SHORT_TO_CODE or not gv.get("startDate"):
                continue
            mls = (g.get("odds") or {}).get("moneyline") or []
            oq, cq = [], []
            for m in mls:
                sb = str(m.get("sportsbook", "unknown"))
                ol, cl = m.get("openingLine") or {}, m.get("currentLine") or {}
                if _is_valid_american(ol.get("homeOdds")) and _is_valid_american(ol.get("awayOdds")):
                    oq.append((sb, american_to_decimal(float(ol["homeOdds"])), american_to_decimal(float(ol["awayOdds"]))))
                if _is_valid_american(cl.get("homeOdds")) and _is_valid_american(cl.get("awayOdds")):
                    cq.append((sb, american_to_decimal(float(cl["homeOdds"])), american_to_decimal(float(cl["awayOdds"]))))
            tots = (g.get("odds") or {}).get("totals") or []
            t_ln, t_ov, t_un = [], [], []
            for t in tots:
                cl = t.get("currentLine") or {}
                if cl.get("total") is not None and _is_valid_american(cl.get("overOdds")) and _is_valid_american(cl.get("underOdds")):
                    t_ln.append(float(cl["total"]))
                    t_ov.append(american_to_decimal(float(cl["overOdds"])))
                    t_un.append(american_to_decimal(float(cl["underOdds"])))
            rec: dict[str, object] = {
                "sbr_ts": datetime.fromisoformat(gv["startDate"]).timestamp(),
                "home_team": SBR_SHORT_TO_CODE[hs],
                "away_team": SBR_SHORT_TO_CODE[as_],
                "sbr_home_runs": gv.get("homeTeamScore"),
                "sbr_away_runs": gv.get("awayTeamScore"),
                "close_total_line_med": float(np.median(t_ln)) if t_ln else np.nan,
                "close_over_dec_med": float(np.median(t_ov)) if t_ov else np.nan,
                "close_under_dec_med": float(np.median(t_un)) if t_un else np.nan,
            }
            rec.update(_summarize_quotes(oq, "open"))
            rec.update(_summarize_quotes(cq, "close"))
            orecs.append(rec)
    odds_df = pd.DataFrame(orecs)

    # Merge strictly by team matchup + nearest timestamp + exact score verification
    groups = {k: v.reset_index(drop=True) for k, v in odds_df.groupby(["home_team", "away_team"])}
    used: set[tuple[str, str, int]] = set()
    merged_rows = []
    for row in sched.itertuples(index=False):
        key = (row.home_team, row.away_team)
        cand = groups.get(key)
        best_i, best_dt = None, float("inf")
        if cand is not None:
            dts = np.abs(cand["sbr_ts"].to_numpy(dtype=np.float64) - float(row.game_ts))
            for idx in np.argsort(dts):
                if dts[idx] > 18 * 3600:
                    break
                if (key[0], key[1], int(idx)) in used:
                    continue
                s_ok = (cand.at[idx, "sbr_home_runs"] == row.home_runs) and (cand.at[idx, "sbr_away_runs"] == row.away_runs)
                eff_dt = float(dts[idx]) - (6 * 3600 if s_ok else 0.0)
                if eff_dt < best_dt:
                    best_dt, best_i = eff_dt, int(idx)
        rec = row._asdict()
        if best_i is not None and cand is not None:
            used.add((key[0], key[1], best_i))
            orow = cand.iloc[best_i].to_dict()
            s_ok = (orow.get("sbr_home_runs") == row.home_runs) and (orow.get("sbr_away_runs") == row.away_runs)
            for col, val in orow.items():
                if col not in ("home_team", "away_team"):
                    rec[col] = val
            rec["odds_matched"] = bool(s_ok)
        else:
            rec["odds_matched"] = False
        merged_rows.append(rec)

    merged = pd.DataFrame(merged_rows)
    merged.to_parquet(parquet_path, index=False)
    print(f"Prepared {len(merged):,} MLB games ({int(merged['odds_matched'].sum()):,} score-verified odds) -> {parquet_path}")
    return parquet_path


def run_synthetic_validation(out_dir: Path) -> None:
    """Verify M1 parameter recovery & nutpie convergence on synthetic 4-outcome MLB data."""
    import arviz as az
    import pymc as pm

    sim_df, truth = simulate_synthetic_mlb(n_teams=30, n_seasons=2, n_games_per_season=2400, n_pitchers_per_team=6, seed=20261206)
    design = build_mlb_design(sim_df)
    model = build_f5_bullpen_score_model(design)
    with model:
        idata = pm.sample(draws=400, tune=400, chains=4, random_seed=20261206, nuts_sampler="nutpie", target_accept=0.88, progressbar=False)
    post = idata.posterior
    off_d = post["team_off"].values.reshape(-1, len(design.periods), len(design.teams))[:, -1, :]
    bp_d = post["team_bp"].values.reshape(-1, len(design.periods), len(design.teams))[:, -1, :]
    sp_d = post["sp_career"].values.reshape(-1, len(design.pitchers))
    pk_d = post["park_eff"].values.reshape(-1, len(design.venues))
    sp_ord = [int(np.where(truth["sp_ids"] == pid)[0][0]) for pid in design.pitchers]
    summ = az.summary(idata, var_names=["alpha_f5", "alpha_lt", "rho_team_off_bp", "sigma_sp_career", "sigma_park"])
    res = {
        "max_rhat": round(float(summ["r_hat"].max()), 4),
        "divergences": int(idata.sample_stats["diverging"].values.sum()),
        "team_off_spearman": round(float(spearmanr(off_d.mean(axis=0), truth["team_off_last"]).statistic), 4),
        "team_bp_spearman": round(float(spearmanr(bp_d.mean(axis=0), truth["team_bp_last"]).statistic), 4),
        "sp_career_spearman": round(float(spearmanr(sp_d.mean(axis=0), truth["sp_career"][sp_ord]).statistic), 4),
        "park_spearman": round(float(spearmanr(pk_d.mean(axis=0), truth["park_eff"]).statistic), 4),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Synthetic recovery:", json.dumps(res, indent=2))


def _nb_over_under(mu_tot: np.ndarray, alpha_tot: np.ndarray, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(33, dtype=np.float64)[None, None, :]
    a, m = alpha_tot[:, None, None], mu_tot[..., None]
    pmf = np.exp(gammaln(k + a) - gammaln(a) - gammaln(k + 1.0) + a * np.log(a / (a + m)) + k * np.log(m / (a + m)))
    pmf /= np.maximum(pmf.sum(axis=-1, keepdims=True), 1e-12)
    lv = lines[None, :, None]
    return np.clip(np.sum(pmf * (k > lv), axis=-1), 1e-6, 1.0 - 1e-6), np.clip(np.sum(pmf * (k < lv), axis=-1), 1e-6, 1.0 - 1e-6)


def _walkforward_worker(args: tuple[dict[str, object], str, str, int, int, int, int]) -> dict[str, object]:
    import arviz as az
    import pymc as pm

    block, parquet_str, cache_str, lookback_days, draws, tune, chains = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    bid, s_dt, e_dt = int(block["block_id"]), str(block["start_date"]), str(block["end_date"])
    npz_p = Path(cache_str) / f"block_{bid:03d}_{s_dt}.npz"
    meta_p = Path(cache_str) / f"block_{bid:03d}_{s_dt}.json"
    if npz_p.exists() and meta_p.exists():
        return json.loads(meta_p.read_text(encoding="utf-8"))

    df = pd.read_parquet(parquet_str)
    tr_start = (pd.Timestamp(s_dt) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    tr = df[(df["game_date"] >= tr_start) & (df["game_date"] < s_dt)].copy()
    te = df[(df["game_date"] >= s_dt) & (df["game_date"] < e_dt) & df["odds_matched"] & df["open_p_home_cons"].notna() & df["close_p_home_cons"].notna()].sort_values(["game_ts", "game_pk"]).copy()

    design = build_mlb_design(tr)
    seed = 20260000 + bid * 17
    rng = np.random.default_rng(seed)

    m0 = build_bt_matchup_model(design)
    with m0:
        id0 = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed, nuts_sampler="nutpie", target_accept=0.88, progressbar=False)
    p0 = predict_bt_posterior_probs(id0, design, te, rng=rng)

    m1 = build_f5_bullpen_score_model(design)
    with m1:
        id1 = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed + 1, nuts_sampler="nutpie", target_accept=0.88, progressbar=False)
    r1 = predict_f5_bullpen_posterior_probs(id1, design, te, rng=rng)

    a_f5 = id1.posterior["alpha_f5"].values.reshape(-1)
    a_lt = id1.posterior["alpha_lt"].values.reshape(-1)
    p_ov, p_un = _nb_over_under(r1["mu_home"] + r1["mu_away"], 2.0 / (0.58**2 / a_f5 + 0.42**2 / a_lt), te["close_total_line_med"].fillna(8.5).to_numpy(dtype=np.float64))

    np.savez_compressed(
        npz_p,
        game_pk=te["game_pk"].to_numpy(dtype=np.int64),
        p_m0=p0.astype(np.float32),
        p_m1_nb=r1["p_win_nb"].astype(np.float32),
        mu_home=r1["mu_home"].astype(np.float32),
        mu_away=r1["mu_away"].astype(np.float32),
        p_over=p_ov.astype(np.float32),
        p_under=p_un.astype(np.float32),
    )
    s1 = az.summary(id1, var_names=["alpha_f5", "alpha_lt", "rho_team_off_bp", "sigma_sp_career", "sigma_park"])
    meta = {
        "block_id": bid,
        "start_date": s_dt,
        "end_date": e_dt,
        "n_test": len(te),
        "m1_max_rhat": round(float(s1["r_hat"].max()), 4),
        "m0_divergences": int(id0.sample_stats["diverging"].values.sum()),
        "m1_divergences": int(id1.sample_stats["diverging"].values.sum()),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_walkforward(parquet_path: Path, out_dir: Path, *, step_days: int = 21, draws: int = 300, tune: int = 300, chains: int = 4, workers: int = 4) -> Path:
    """Run all chronological rolling-window PyMC 6 + `nutpie` blocks across 2022–2025."""
    df = pd.read_parquet(parquet_path)
    df_eval = df[df["season"].isin([2022, 2023, 2024, 2025]) & df["odds_matched"] & df["open_p_home_cons"].notna() & df["close_p_home_cons"].notna()].sort_values(["game_ts", "game_pk"]).reset_index(drop=True)

    blocks = []
    bid = 0
    for yr in (2022, 2023, 2024, 2025):
        sub = df_eval[df_eval["season"] == yr]
        cur = pd.Timestamp(sub["game_date"].min())
        end = pd.Timestamp(sub["game_date"].max()) + pd.Timedelta(days=1)
        while cur < end:
            nxt = min(cur + pd.Timedelta(days=14 if cur.month <= 4 else step_days), end)
            c_s, n_s = cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
            if int(((sub["game_date"] >= c_s) & (sub["game_date"] < n_s)).sum()) > 0:
                blocks.append({"block_id": bid, "start_date": c_s, "end_date": n_s})
                bid += 1
            cur = nxt

    cache_dir = out_dir / "blocks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(b, str(parquet_path), str(cache_dir), 730, draws, tune, chains) for b in blocks]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_walkforward_worker, jobs):
            print(f"  Block {res['block_id']:02d} [{res['start_date']}..{res['end_date']}] n={res['n_test']} rhat={res['m1_max_rhat']} div=({res['m0_divergences']},{res['m1_divergences']})", flush=True)

    pk_to_row = {int(pk): i for i, pk in enumerate(df_eval["game_pk"].to_numpy())}
    n_tot, n_d = len(df_eval), draws * chains
    arrs = {k: np.full((n_d, n_tot), np.nan, dtype=np.float32) for k in ("p_m0", "p_m1_nb", "mu_home", "mu_away", "p_over", "p_under")}
    for b in blocks:
        z = np.load(cache_dir / f"block_{int(b['block_id']):03d}_{b['start_date']}.npz")
        idxs = [pk_to_row[int(pk)] for pk in z["game_pk"]]
        for k, arr in arrs.items():
            arr[:, idxs] = z[k]

    stitched = out_dir / "walkforward_2022_2025_draws.npz"
    np.savez_compressed(stitched, game_pk=df_eval["game_pk"].to_numpy(dtype=np.int64), **arrs)
    print(f"Completed {len(blocks)} chronological blocks in {time.perf_counter() - t0:.1f}s -> {stitched}")
    return stitched


def _paired_ll_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict[str, float]:
    yv = np.asarray(y, dtype=np.float64)
    a, b = np.clip(pa, 1e-6, 1.0 - 1e-6), np.clip(pb, 1e-6, 1.0 - 1e-6)
    diff = (-(yv * np.log(a) + (1.0 - yv) * np.log(1.0 - a))) - (-(yv * np.log(b) + (1.0 - yv) * np.log(1.0 - b)))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    return {"diff": round(float(np.mean(diff)), 5), "se": round(se, 5), "z_stat": round(float(np.mean(diff)) / max(se, 1e-12), 2)}


def analyze_and_render_figures(parquet_path: Path, draws_path: Path, out_dir: Path, fig_dir: Path) -> None:
    """Evaluate all models, decision gates, Judge-BT multi-book calibration & render Figures 10–11."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_parquet(parquet_path)
    df = df_all[df_all["season"].isin([2022, 2023, 2024, 2025]) & df_all["odds_matched"] & df_all["open_p_home_cons"].notna() & df_all["close_p_home_cons"].notna()].sort_values(["game_ts", "game_pk"]).reset_index(drop=True)
    z = np.load(draws_path)
    assert np.array_equal(z["game_pk"], df["game_pk"].to_numpy(dtype=np.int64)), "game_pk mismatch!"

    p_m0 = z["p_m0"].astype(np.float64)
    p_m1 = z["p_m1_nb"].astype(np.float64)
    p_m2_open, m2_open_diag = run_market_residual_check(df, p_m1, mkt_prob_col="open_p_home_cons")
    _, m2_close_diag = run_market_residual_check(df, p_m1, mkt_prob_col="close_p_home_cons")
    p_m3_open, _ = run_multibook_judge_calibration(df, prefix="open")
    p_m3_close, _ = run_multibook_judge_calibration(df, prefix="close")

    valid_m23 = np.isfinite(p_m2_open[0]) & np.isfinite(p_m3_open[0]) & np.isfinite(p_m3_close[0])
    df_s = df.loc[valid_m23].reset_index(drop=True)
    y_full, y_s = df["home_win"].to_numpy(), df_s["home_win"].to_numpy()

    # Pure Open-Consensus Line-Shopping ablation (zero M1 latent skill!)
    rng = np.random.default_rng(42)
    p_op = np.clip(df_s["open_p_home_cons"].to_numpy(), 1e-4, 1.0 - 1e-4)
    sd_op = np.sqrt(np.maximum(df_s["open_p_home_std"].fillna(0.01).to_numpy() / (p_op * (1.0 - p_op)), 0.0) ** 2 + 0.025**2)
    p_pure_open = expit(rng.normal(logit(p_op)[None, :], sd_op[None, :], size=(1000, len(df_s))))

    pred = {
        "n_full": len(df),
        "n_shared_m23": len(df_s),
        "logloss_full": {
            "B0_HomeBaseRate": round(binary_log_loss(y_full, np.full(len(df), 0.530)), 5),
            "M0_BT_Classic": round(binary_log_loss(y_full, p_m0.mean(axis=0)), 5),
            "M1_MIDAS_F5_NB": round(binary_log_loss(y_full, p_m1.mean(axis=0)), 5),
            "B_OpenMkt_Cons": round(binary_log_loss(y_full, df["open_p_home_cons"].to_numpy()), 5),
            "B_CloseMkt_Cons": round(binary_log_loss(y_full, df["close_p_home_cons"].to_numpy()), 5),
        },
        "brier_full": {
            "B0_HomeBaseRate": round(brier_score(y_full, np.full(len(df), 0.530)), 5),
            "M0_BT_Classic": round(brier_score(y_full, p_m0.mean(axis=0)), 5),
            "M1_MIDAS_F5_NB": round(brier_score(y_full, p_m1.mean(axis=0)), 5),
            "B_OpenMkt_Cons": round(brier_score(y_full, df["open_p_home_cons"].to_numpy()), 5),
            "B_CloseMkt_Cons": round(brier_score(y_full, df["close_p_home_cons"].to_numpy()), 5),
        },
        "logloss_shared": {
            "M0_BT_Classic": round(binary_log_loss(y_s, p_m0[:, valid_m23].mean(axis=0)), 5),
            "M1_MIDAS_F5_NB": round(binary_log_loss(y_s, p_m1[:, valid_m23].mean(axis=0)), 5),
            "B_OpenMkt_Cons": round(binary_log_loss(y_s, df_s["open_p_home_cons"].to_numpy()), 5),
            "M2_MIDAS_OpenResidual": round(binary_log_loss(y_s, p_m2_open[:, valid_m23].mean(axis=0)), 5),
            "B_CloseMkt_Cons": round(binary_log_loss(y_s, df_s["close_p_home_cons"].to_numpy()), 5),
            "M3_JudgeBT_Close": round(binary_log_loss(y_s, p_m3_close[:, valid_m23].mean(axis=0)), 5),
        },
        "paired_contrasts": {
            "M1_minus_M0": _paired_ll_diff(y_full, p_m1.mean(axis=0), p_m0.mean(axis=0)),
            "M1_minus_OpenMkt": _paired_ll_diff(y_full, p_m1.mean(axis=0), df["open_p_home_cons"].to_numpy()),
            "M1_minus_CloseMkt": _paired_ll_diff(y_full, p_m1.mean(axis=0), df["close_p_home_cons"].to_numpy()),
        },
        "m2_open_residual": m2_open_diag,
        "m2_close_residual": m2_close_diag,
    }

    # Evaluate primary betting matrix at gate 0.75 + gate sweep 0.75..0.95
    tiers = [
        ("M0_BT_Classic", df, p_m0, "Close_MedBook", "close_dec_home_med", "close_dec_away_med"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Close_MedBook", "close_dec_home_med", "close_dec_away_med"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Close_BestBook", "close_dec_home_best", "close_dec_away_best"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Open_MedBook", "open_dec_home_med", "open_dec_away_med"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("M2_MIDAS_OpenRes", df_s, p_m2_open[:, valid_m23], "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("M3_JudgeBT_Open", df_s, p_m3_open[:, valid_m23], "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("Pure_OpenCons", df_s, p_pure_open, "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("M3_JudgeBT_Close", df_s, p_m3_close[:, valid_m23], "Close_2ndBest", "close_dec_home_2nd", "close_dec_away_2nd"),
        ("M3_JudgeBT_Close", df_s, p_m3_close[:, valid_m23], "Close_BestBook", "close_dec_home_best", "close_dec_away_best"),
    ]
    bm_rows, ledgers = [], {}
    for m_n, m_df, m_p, t_n, hc, ac in tiers:
        s, led = evaluate_posterior_ev_gate(m_df, m_p, model_name=m_n, market_tier=t_n, dec_home_col=hc, dec_away_col=ac, gate_prob=0.75)
        bm_rows.append(s.to_dict())
        ledgers[f"{m_n}__{t_n}"] = led

    sweep_rows = []
    for m_n, m_df, m_p, t_n, hc, ac in [
        ("M0_BT_Classic", df, p_m0, "Close_MedBook", "close_dec_home_med", "close_dec_away_med"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Close_MedBook", "close_dec_home_med", "close_dec_away_med"),
        ("M1_MIDAS_F5_NB", df, p_m1, "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("M3_JudgeBT_Open", df_s, p_m3_open[:, valid_m23], "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("Pure_OpenCons", df_s, p_pure_open, "Open_BestBook", "open_dec_home_best", "open_dec_away_best"),
        ("M3_JudgeBT_Close", df_s, p_m3_close[:, valid_m23], "Close_BestBook", "close_dec_home_best", "close_dec_away_best"),
    ]:
        for gp in (0.75, 0.80, 0.85, 0.90, 0.95):
            s, _ = evaluate_posterior_ev_gate(m_df, m_p, model_name=m_n, market_tier=t_n, dec_home_col=hc, dec_away_col=ac, gate_prob=gp)
            sweep_rows.append(s.to_dict())

    cap_grid = [
        compute_bankroll_requirements(roi_pct=e, bets_per_season=v, avg_dec_odds=2.05, target_annual_profit_usd=10_000.0)
        for e in (1.5, 2.5, 3.5, 4.5, 6.0)
        for v in (250, 500, 1000)
    ]

    (out_dir / "mlb_midas_public_summary.json").write_text(
        json.dumps({"predictive": pred, "betting_gate75": bm_rows, "gate_sweep": sweep_rows, "capital_grid": cap_grid}, indent=2),
        encoding="utf-8",
    )

    _render_fig10(pred, fig_dir / "fig10_mlb_midas_predictive_and_alpha.png")
    _render_fig11(bm_rows, sweep_rows, ledgers, cap_grid, fig_dir / "fig11_mlb_midas_decision_gates_and_capital.png")
    print(f"Rendered Figure 10 & Figure 11 -> {fig_dir}")


def _render_fig10(pred: dict[str, object], out_path: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.4, 5.3), dpi=160)
    s = pred["logloss_shared"]
    labels = [
        "Home Base Rate\n(B0: 53.0%)",
        "Classic BT W/L\n(M0 Team × SP)",
        "MIDAS F5+Bullpen\n(M1 Pure Latent)",
        "Market Open\n(Vig-Free Cons.)",
        "MIDAS + Open\n(M2 Residual)",
        "Market Close\n(Vig-Free Cons.)",
        "Judge-BT Close\n(M3 Multi-Book)",
    ]
    vals = [
        pred["logloss_full"]["B0_HomeBaseRate"],
        s["M0_BT_Classic"],
        s["M1_MIDAS_F5_NB"],
        s["B_OpenMkt_Cons"],
        s["M2_MIDAS_OpenResidual"],
        s["B_CloseMkt_Cons"],
        s["M3_JudgeBT_Close"],
    ]
    colors = ["#888888", "#d97706", "#1d4ed8", "#64748b", "#0f766e", "#1e293b", "#7c3aed"]
    y_pos = np.arange(len(labels))
    bars = ax0.barh(y_pos, vals, color=colors, alpha=0.88, edgecolor="#111111", linewidth=0.7)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=8.8)
    ax0.invert_yaxis()
    ax0.set_xlim(min(vals) - 0.0038, max(vals) + 0.0052)
    for bar, v in zip(bars, vals, strict=True):
        ax0.text(v + 0.0004, bar.get_y() + bar.get_height() / 2.0, f"{v:.5f}", va="center", fontsize=8.4, fontweight="bold")
    ax0.axvline(s["B_CloseMkt_Cons"], color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.75)
    ax0.set_xlabel("Out-of-Sample Binary Log-Loss (Lower = Sharper)")
    ax0.set_title("A. Chronological Predictive Ladder (2022–2025, 8,394–8,801 MLB Games)")
    ax0.grid(axis="x", alpha=0.25)

    rng = np.random.default_rng(42)
    for lbl, diag, col in [
        ("Incremental Alpha Beyond OPENING Line", pred["m2_open_residual"], "#0f766e"),
        ("Incremental Alpha Beyond CLOSING Line", pred["m2_close_residual"], "#c0392b"),
    ]:
        draws = rng.normal(diag["beta_midas_mean"], diag["beta_midas_se"], size=6000)
        ax1.hist(
            draws, bins=45, density=True, alpha=0.38, color=col, edgecolor=col, linewidth=1.2,
            label=(
                f"{lbl}\n"
                f"  mean = {diag['beta_midas_mean']:+.3f}, 90% CI = [{diag['beta_midas_ci90'][0]:+.3f}, {diag['beta_midas_ci90'][1]:+.3f}]\n"
                f"  P(beta_MIDAS > 0) = {diag['prob_beta_midas_gt_0']:.3f}"
            ),
        )
    ax1.axvline(0.0, color="#111111", linestyle="--", linewidth=1.3)
    ax1.set_xlabel(r"Residual Weight $\beta_{\mathrm{MIDAS}}$ on $(\mathrm{logit}\, p_{\mathrm{M1}} - \mathrm{logit}\, p_{\mathrm{Market}})$")
    ax1.set_ylabel("Posterior Density")
    ax1.set_title("B. Does Pure Latent Skill Add Alpha Beyond Modern Sportsbook Odds?")
    ax1.legend(fontsize=8.0, loc="upper right", framealpha=0.93)
    ax1.grid(alpha=0.25)

    fig.suptitle(
        "Figure 10: Domain-Transfer MLB-MIDAS Out-of-Sample Predictive Accuracy vs. 2022–2025 Sportsbook Markets",
        fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def _render_fig11(
    bm_rows: list[dict[str, object]],
    sweep_rows: list[dict[str, object]],
    ledgers: dict[str, pd.DataFrame],
    cap_grid: list[dict[str, object]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), dpi=160)
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    bm = pd.DataFrame(bm_rows)

    # Panel A: Realized ROI vs CLV at P(EV > 0) >= 0.75
    sel = [
        ("M0_BT_Classic", "Close_MedBook", "M0 Close\n(Med)"),
        ("M1_MIDAS_F5_NB", "Close_MedBook", "M1 Close\n(Med)"),
        ("M1_MIDAS_F5_NB", "Open_BestBook", "M1 Open\n(Best)"),
        ("M1_MIDAS_F5_NB", "Close_BestBook", "M1 Close\n(Best)"),
        ("M2_MIDAS_OpenRes", "Open_BestBook", "M2 OpenRes\n(Best)"),
        ("M3_JudgeBT_Open", "Open_BestBook", "M3 JudgeBT\nOpen (Best)"),
        ("Pure_OpenCons", "Open_BestBook", "Pure Open\nCons (Best)"),
        ("M3_JudgeBT_Close", "Close_2ndBest", "M3 JudgeBT\nClose (2nd)"),
    ]
    x = np.arange(len(sel))
    rois, clvs, ses, lbls = [], [], [], []
    for m, t, lbl in sel:
        r = bm[(bm["model_name"] == m) & (bm["market_tier"] == t)].iloc[0]
        rois.append(float(r["roi_flat_pct"]))
        clvs.append(float(r["mean_clv_pct"]))
        ses.append(float(r["roi_se_pct"]))
        lbls.append(f"{lbl}\n(n={int(r['n_bets'])})")
    w = 0.36
    ax0.bar(x - w / 2, rois, width=w, yerr=[1.645 * s for s in ses], capsize=3, color="#1f5a96", alpha=0.88, label="Realized Flat ROI (%) ± 90% SE")
    ax0.bar(x + w / 2, clvs, width=w, color="#2a7b4f", alpha=0.84, label="Mean Closing Line Value — CLV (%)")
    ax0.axhline(0.0, color="#111111", linewidth=1.1)
    ax0.set_xticks(x)
    ax0.set_xticklabels(lbls, fontsize=7.6)
    ax0.set_ylabel("Expected / Realized Return (%)")
    ax0.set_title("A. Realized Flat ROI & CLV at Gate P(EV > 0) ≥ 0.75")
    ax0.legend(fontsize=8.0, loc="upper left", framealpha=0.92)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Posterior Confidence Gate Sweep (0.75 -> 0.95)
    gs = pd.DataFrame(sweep_rows)
    for m, t, lbl, col, ls, mk, offs in [
        ("M0_BT_Classic", "Close_MedBook", "M0 Classic — Close Med", "#d97706", "--", "s", {2: (0, -12), 4: (-16, 6)}),
        ("M1_MIDAS_F5_NB", "Close_MedBook", "M1 MIDAS F5+BP — Close Med", "#1d4ed8", "-", "o", {2: (0, 8), 4: (-4, 8)}),
        ("M3_JudgeBT_Open", "Open_BestBook", "M3 Judge-BT — Open Best", "#7c3aed", "-", "D", {2: (0, -13), 4: (0, -13)}),
        ("Pure_OpenCons", "Open_BestBook", "Pure Open Cons. (Zero M1) — Best", "#0f766e", "-", "^", {2: (0, 8), 4: (4, -13)}),
        ("M3_JudgeBT_Close", "Close_BestBook", "M3 Judge-BT — Close Best", "#be185d", "-", "P", {2: (0, 8), 4: (-10, 7)}),
    ]:
        sub = gs[(gs["model_name"] == m) & (gs["market_tier"] == t)].sort_values("gate_prob")
        sub = sub[sub["n_bets"] >= 20]
        ax1.plot(sub["gate_prob"] * 100.0, sub["roi_flat_pct"], color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.8, label=lbl)
        for idx_r, r in enumerate(sub.itertuples()):
            if idx_r in offs:
                dx, dy = offs[idx_r]
                ax1.annotate(f"n={r.n_bets}", (r.gate_prob * 100.0, r.roi_flat_pct), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.0, color=col, fontweight="bold")
    ax1.axhline(0.0, color="#111111", linestyle="--", linewidth=1.1)
    ax1.set_xlabel("Posterior Confidence Gate: 100 × P(EV > 0 | data) (%)")
    ax1.set_ylabel("Out-of-Sample Flat ROI (%)")
    ax1.set_title("B. Posterior EV Decision-Gate Sweep (Adverse Selection at 95%)")
    ax1.legend(fontsize=7.6, loc="lower left", framealpha=0.92)
    ax1.grid(alpha=0.25)

    # Panel C: Chronological Cumulative P&L (Flat 1-Unit Stakes)
    for key, lbl, col, ls in [
        ("M0_BT_Classic__Close_MedBook", "M0 Classic — Close Med", "#d97706", "--"),
        ("M1_MIDAS_F5_NB__Close_MedBook", "M1 MIDAS F5+BP — Close Med", "#1d4ed8", "-"),
        ("M1_MIDAS_F5_NB__Open_BestBook", "M1 MIDAS F5+BP — Open Best", "#0284c7", "-"),
        ("M3_JudgeBT_Open__Open_BestBook", "M3 Judge-BT — Open Best", "#7c3aed", "-"),
        ("Pure_OpenCons__Open_BestBook", "Pure Open Cons. (Zero M1) — Best", "#0f766e", "-"),
    ]:
        led = ledgers.get(key)
        if led is not None and not led.empty:
            ax2.plot(pd.to_datetime(led["game_date"]), led["cum_units"], color=col, linestyle=ls, linewidth=1.9, label=f"{lbl} ({led['cum_units'].iloc[-1]:+.1f}u)")
    ax2.axhline(0.0, color="#111111", linestyle=":", linewidth=1.1)
    ax2.set_ylabel("Cumulative Profit (Flat 1-Unit Stakes)")
    ax2.set_title("C. Chronological Out-of-Sample P&L Trajectories (2022–2025)")
    ax2.legend(fontsize=7.6, loc="lower left", framealpha=0.92)
    ax2.grid(alpha=0.25)

    # Panel D: Monte Carlo Capital Requirements vs Sustainable Edge
    cg = pd.DataFrame(cap_grid)
    for vol, col, mk in [(250, "#c0392b", "o"), (500, "#1d4ed8", "s"), (1000, "#0f766e", "^")]:
        sub = cg[cg["bets_per_season"] == vol].sort_values("edge_pct")
        ax3.plot(sub["edge_pct"], sub["required_bankroll_usd_for_10k_yr"] / 1000.0, color=col, marker=mk, linewidth=2.2, markersize=6.2, label=f"{vol} bets / season")
    ax3.axhline(70.0, color="#444444", linestyle="--", linewidth=1.2, label="~$70k Bankroll Benchmark (+6% @ 250 bets)")
    ax3.set_yscale("log")
    ax3.set_xlabel("True Sustainable Flat ROI (%)")
    ax3.set_ylabel("Required Starting Bankroll ($ Thousands, Log Scale)")
    ax3.set_title("D. Bankroll Needed for $10k/yr (<5% Risk of ≥25% Drawdown)")
    ax3.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    ax3.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Figure 11: MLB-MIDAS Out-of-Sample Decision Gating, Multi-Book Ablation & Capital-Requirement Math (2022–2025)",
        fontsize=11.0, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Reproduce Post 3 MLB-MIDAS domain-transfer study.")
    parser.add_argument("--mode", choices=["fetch", "validate", "walkforward", "analyze", "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "raw" / "mlb_midas")
    parser.add_argument("--out-dir", type=Path, default=root / "outputs" / "mlb_midas")
    parser.add_argument("--fig-dir", type=Path, default=root / "docs" / "figures")
    parser.add_argument("--draws-path", type=Path, default=None, help="Optional pre-computed walkforward .npz path.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    parquet_path = args.data_dir / "mlb_games_2021_2025.parquet"
    if args.mode in ("fetch", "all"):
        parquet_path = fetch_and_prepare_dataset(args.data_dir)
    if args.mode in ("validate", "all"):
        run_synthetic_validation(args.out_dir)
    draws_path = args.draws_path or (args.out_dir / "walkforward_2022_2025_draws.npz")
    if args.mode in ("walkforward", "all"):
        draws_path = run_walkforward(parquet_path, args.out_dir, workers=args.workers)
    if args.mode in ("analyze", "all"):
        analyze_and_render_figures(parquet_path, draws_path, args.out_dir, args.fig_dir)


if __name__ == "__main__":
    main()
