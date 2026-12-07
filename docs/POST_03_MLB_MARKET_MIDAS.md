# Domain Transfer: Latent Score Generators, Market Efficiency, and Decision Gating in MLB (`midas-eval`)

*Colin N. Kupitz, Ph.D.*  
*Reproducible PyMC 6 + `nutpie` module & script:* [`src/midas_eval/models/sports_midas.py`](../src/midas_eval/models/sports_midas.py), [`scripts/run_mlb_market_midas.py`](../scripts/run_mlb_market_midas.py)

---

## Why Put a Sports-Betting Negative Result in an AI Evaluation Library?

A legitimate question for any hierarchical Bayesian measurement framework is whether it is **over-specialized to one benchmark family** or reflects a **general scientific recipe** that transfers cleanly across domains—and, equally important, whether it tells you an uncomfortable **"no"** *before* you commit capital or ship a model.

This case study tests `midas-eval` on a completely different domain: **12,148 Major League Baseball regular-season games (2021–2025)** paired with **10,985 score-verified historical multi-book opening and closing moneyline odds** across six US sportsbooks (`FanDuel`, `DraftKings`, `Bet365`, `BetMGM`, `Caesars`, `BetRivers NY`). Every single principle from Tracks A & B carries over directly:

| `midas-eval` Principle (AI Evals / Cognitive Modeling) | Exact Structural Analog in MLB Sports Markets |
|---|---|
| **Match likelihood to the physical DGP** | Replace binary win/loss Bradley–Terry (`M0`) with a 4-outcome Negative Binomial **latent score generator** (`M1`) separating **Innings 1–5 (Starter)** from **Late Innings (Bullpen)** |
| **Handle censoring without collider bias** | Winning home teams skip the bottom of the 9th (~4.5% run truncation); modeling **Home Innings 6–8 vs. Away Innings 6–9** with exact exposure removes walk-off censoring cleanly |
| **Coupled LKJ-Cholesky latent manifolds** | Jointly couple Team Offense and Team Bullpen/Defense ($`\rho_{\text{off,bp}} \approx +0.72\text{ to }+0.76`$) while isolating zero-sum ballpark run factors |
| **Pre-fit integrity auditing & zero ghost parameters** | Verify schedule and pitcher-by-team connectedness; drop corrupted single-book scraper quotes (`164` opening, `771` closing) and `15` score mismatches; eliminate 1-season pitcher collinearity ridges |
| **Judge-BT sharpness calibration** | Treat the 6 sportsbooks as noisy judges with chronologically calibrated temperature ($`\kappa_b`$) and cross-book dispersion |
| **Posterior decision gating before committing resources** | Gate bets on posterior expected value $`P(\text{EV} > 0 \mid \text{data}) \ge 1 - \alpha`$ and quantify required bankroll via Monte Carlo drawdown math *before* risking a dollar |

**Headline verdict:** Modernizing classic Bradley–Terry Team × Starting Pitcher win/loss modeling (`M0`) into a 4-outcome F5+Bullpen latent score generator (`M1`) produces a **statistically significant out-of-sample predictive gain** across `8,801` chronological MLB games (2022–2025) and recovers **~71% of modern closing-market predictive skill** using zero odds, Statcast, lineup, or weather inputs. **Yet pure latent skill from game outcomes and starting pitchers alone no longer beats 2022–2025 MLB betting markets** (`-2.1%` to `-3.3%` flat ROI at single-book closing lines; incremental alpha beyond opening odds indistinguishable from zero). Where positive EV *did* appear (`+5.2%` to `+6.9%` ROI), ablation proved it came entirely from **cross-book opening price discovery**, a window US sportsbooks tightened by **~75% between 2022–2023 and 2024–2025**—and Monte Carlo drawdown math shows why even a real `+2.5%` to `+6.0%` edge requires **`$69k–$134k+`** in capital to safely target `$10k/yr`.

---

## 1. Data Hygiene & Chronological Walk-Forward Design

To prevent hindsight leakage, **2021** (`2,429` games) serves strictly as warm-up history and **2022–2025** (`8,801` score-verified odds games through `2025-08-16`) are evaluated across **40 chronological rolling-window blocks** (`14`-day refresh in April while rosters settle, `21`-day May–September; rolling 2-year training lookback strictly prior to each block's start date).

- **Official MLB Schedules, Starters & Inning Linescores:** `12,148` completed regular-season games, `30` franchises, `852` unique starting pitchers, `42` venues, `99.8%–99.96%` probable starter coverage, `99.98%` complete F5 linescores, `100%` connected team-schedule and pitcher-by-team bipartite graphs.
- **Pre-Fit Odds Hygiene:** Rejecting `15` doubleheader/schedule score mismatches and dropping `164` opening + `771` closing outlier quotes (`> 8 pp` deviation from book median or invalid vig) prevents phantom "best-book" arbitrage from scraper glitches.
- **Structural Censoring Discovery:** Raw full-game run totals make home-field advantage appear tiny because winning home teams skip the bottom of the 9th. Inspecting uncensored half-innings immediately exposes the true run-scoring edge: **`0.5255` vs. `0.4799` runs/inning (`+9.5%`) in Innings 1–5**, and **`0.5117` vs. `0.4763` (`+7.5%`) in Late Innings (Home 6–8 vs. Away 6–9)**.

---

## 2. Model Ladder & Synthetic Parameter Recovery

### M0: Classic Hierarchical Bradley–Terry Team × Starting Pitcher (`build_bt_matchup_model`)

```math
\text{logit}\, P(Y_g = 1) = \beta_{\text{home}} + (\theta_{h[g], p[g]} - \theta_{a[g], p[g]}) + (\phi_{sp_h[g], s[g]} - \phi_{sp_a[g], s[g]})
```

with zero-sum franchise baselines + orthogonal half-season deviations, and ridge-free starting pitcher skill (career baseline plus within-pitcher zero-centered season deviations allocated strictly to pitchers active in `≥ 2` seasons within the training window).

### M1: 4-Outcome Joint F5 (Starter) + Late-Inning (Bullpen) Latent Score Generator (`build_f5_bullpen_score_model`)

```math
\log \mu^{\text{F5}}_{H,g} = \mu_{\text{F5}} + \beta^{\text{F5}}_{\text{home}} + \alpha^{\text{off}}_{h,p} - \phi^{\text{sp}}_{sp_a, s} - w_{\text{def}} \delta^{\text{bp}}_{a,p} + \gamma^{\text{park}}_v + \log(E^{\text{F5}}_{H,g}/5)
```

```math
\log \mu^{\text{LT}}_{H,g} = \mu_{\text{LT}} + \beta^{\text{LT}}_{\text{home}} + \alpha^{\text{off}}_{h,p} - \delta^{\text{bp}}_{a,p} + \gamma^{\text{park}}_v + \log(E^{\text{6-8}}_{H,g}/3)
```

(and symmetrically for away runs over Innings 1–5 and complete Innings 6–9 with fixed `4`-inning exposure), with $`(\alpha^{\text{off}}_t, \delta^{\text{bp}}_t) \sim \mathcal{N}_2(\mathbf{0}, \Sigma_{\text{team}})`$ via LKJ-Cholesky covariance and overdispersed Negative Binomial run likelihoods. Out-of-sample win probabilities are derived directly via exact analytical discrete NegBin convolution over symmetric 9-inning expected runs (`nb_win_prob_exact`)—no ad-hoc calibration parameters.

- **Synthetic Ground-Truth Recovery (`4,800` simulated games, 4 chains × 400 draws in `nutpie`):** `0` divergences, $`\max \hat{R} = 1.013`$; Spearman rank recovery of **`0.855`** (Team Offense, `86.7%` CrI90), **`0.775`** (Bullpen, `90.0%` CrI90), **`0.801`** (Starting Pitcher Career, `91.1%` CrI90), and **`0.752`** (Ballpark, `83.3%` CrI90); accurate dispersion (`3.03` vs. `3.20`, `1.99` vs. `2.00`) and LKJ correlation (`0.43` vs. `0.55`).
- **Real MLB Physics & Convergence (`80` total MCMC fits across `40` blocks):** **`0` divergences across all 80 models** (`M1` $`\max \hat{R} \le 1.029`$). Stripping out bullpen innings **boosted latent starting-pitcher standard deviation `2.6×`** ($`\sigma_{\text{sp}}`$: `0.0535` on full-game runs → `0.1371` on F5 runs), while real team offense and bullpen skill coupled strongly ($`\rho_{\text{off,bp}} \approx +0.72\text{ to }+0.76`$).

---

## 3. Out-of-Sample Predictive Accuracy vs. Modern Markets

![Figure 10: Domain-Transfer MLB-MIDAS Predictive Accuracy and Incremental Alpha](figures/fig10_mlb_midas_predictive_and_alpha.png)

| Model | OOS Log-Loss (`8,801` Games) | Brier Score | Paired Contrast (`SE`, `z`) |
|---|---:|---:|---|
| **`B0_HomeBaseRate`** (`53.0%`) | `0.69111` | `0.24898` | Reference base rate |
| **`M0_BT_Classic`** (Grad-School BT Team × SP) | `0.68031` | `0.24363` | `-0.01080` vs. `B0` |
| **`M1_MIDAS_F5_NB`** (Pure Generative Score Generator) | **`0.67878`** | **`0.24290`** | **`-0.00153` vs. `M0`** (`SE 0.00071`, `z = -2.15`, `p = 0.016`) |
| **`B_OpenMkt_Cons`** (Vig-Free Opening Consensus) | `0.67441` | `0.24080` | `-0.00437` vs. `M1` (`SE 0.00114`, `z = -3.83`) |
| **`B_CloseMkt_Cons`** (Vig-Free Closing Consensus) | **`0.67372`** | **`0.24045`** | `-0.00505` vs. `M1` (`SE 0.00128`, `z = -3.94`) |

1. **The generative score upgrade is real:** Modeling F5 + Bullpen runs beat binary Bradley–Terry decisively (`z = -2.15`), recovered **`70.9%`** of the closing market's log-loss gain over base rate, and correlated **`r = 0.645`** with sportsbook closing Over/Under run totals—using zero market, Statcast, lineup, injury, or weather data.
2. **Modern sportsbooks price a clean `0.005` log-loss moat above pure historical latent skill:** In a strictly out-of-sample Bayesian residual regression (`M2`: $`\text{logit}\, p = \beta_0 + \kappa_{\text{mkt}} \text{logit}\, p_{\text{mkt}} + \beta_{\text{MIDAS}}(\text{logit}\, p_{\text{M1}} - \text{logit}\, p_{\text{mkt}})`$), incremental latent-skill weight is indistinguishable from zero: $`\beta_{\text{MIDAS}} = +0.045 \pm 0.123`$ (`90% CI [-0.157, +0.249]`, $`P(>0) = 0.644`$) beyond opening lines and `+0.060 ± 0.115` ($`P(>0) = 0.698`$) beyond closing lines.

---

## 4. Decision Gating, Multi-Book Ablation & Capital Math

![Figure 11: MLB-MIDAS Decision Gating, Multi-Book Ablation and Capital Math](figures/fig11_mlb_midas_decision_gates_and_capital.png)

| Model | Execution Tier | Gate | Bets | Mean CLV (`z`) | Realized Flat ROI | Units | One-Sided `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`M0_BT_Classic`** | Close MedBook (~4.3% vig) | `0.75` | 2,335 | `-5.67%` (`-126.6`) | **`-2.16%`** | `-50.5u` | `0.813` |
| **`M1_MIDAS_F5_NB`** | Close MedBook (~4.3% vig) | `0.75` | 2,648 | `-6.08%` (`-144.1`) | **`-3.30%`** | `-87.3u` | `0.917` |
| **`M1_MIDAS_F5_NB`** | Open BestBook (6-book shop) | `0.75` | 3,361 | `-1.83%` (`-14.0`) | **`-0.82%`** | `-27.5u` | `0.653` |
| **`M1` Totals (O/U)** | Close MedBook | `0.75` | 2,884 | — | **`-6.92%`** | `-199.7u` | `>0.99` |
| **`M2_MIDAS_OpenRes`** | Open BestBook | `0.75` | 1,465 | **`+2.86%`** (`+16.8`) | `+1.82%` | `+26.6u` | `0.243` |
| **`M3_JudgeBT_Open`** | Open BestBook | **`0.85`** | **811** | **`+2.76%`** (`+12.0`) | **`+5.17%`** | **`+42.0u`** | `0.057` |
| **`Pure_OpenCons` (Zero `M1`)** | Open BestBook | **`0.85`** | **537** | **`+5.67%`** (`+20.1`) | **`+6.88%`** | **`+37.0u`** | `0.053` |

### Four Concrete Lessons Answered Before Risking Capital

1. **Adverse selection punishes incomplete models when confidence is highest:** On MLB Over/Under totals (where wind, weather, and daily lineups dominate), raising `M1`'s confidence gate from `0.75 → 0.90` *worsened* ROI monotonically (`-6.92% → -7.95% → -8.95%`). Even in `M3_JudgeBT`, pushing the gate to `0.95` caused ROI to collapse (`-6.6%` to `-16.1%`, Panel B) because extreme single-book outliers frequently represent the *sharpest* book reacting first to breaking injury/lineup news rather than a stale soft quote.
2. **Ablation separates true signal from execution artifacts:** `M2_MIDAS_OpenRes` and `M3_JudgeBT_Open` both posted positive CLV and flat ROI on `Open_BestBook`, yet removing `M1` entirely (`Pure_OpenCons`, gate `0.85`) *improved* performance to **`+6.88%` ROI (`+37.0u`, `CLV +5.67%`, `p = 0.053`)**—proving the surviving edge came strictly from cross-book price discovery, not latent team/pitcher skill.
3. **Sportsbooks rapidly compressed cross-book dispersion after 2023:** Across our 6 tracked US books, median best-book opening vig rose from **`1.32%–1.40%`** (2022–2023) to **`2.38%`** (2024–2025), and cross-book opening arbitrage collapsed from **`18.9%–21.6%`** to **`4.3%–4.8%`**, shrinking `Pure_OpenCons` (`0.85` gate) volume from `189–239` bets/yr down to `53–56` bets/yr (before accounting for asynchronous opening timestamps and retail account limiting).
4. **Variance & capital math remain unforgiving (Panel D):** Monte Carlo simulation (`10,000` seasons/cell at odds `2.05`, targeting `$10k/yr` with `< 5%` probability of a `≥ 25%` drawdown) shows that even a genuine **`+6.0%` ROI** at `250` bets/season demands **`103` units (`$68,667`)** and still suffers a losing season `17.1%` of the time. At a realistic modern `+2.5%` edge (`500` bets/season), safe bankroll rises to **`$134,088`** with a **`28.7%`** single-season loss probability.

---

## 5. Part II: Phased Complexity Expansion (`V0 → V1 → V2a → V2b → V2c`) & Knowing When to Stop

In real-world applied modeling, you rarely stop at the first negative result—nor do you blindly spend three months building the most complex system imaginable. Instead, you expand complexity **in targeted, time-boxed phases** (`build_v2_score_model` in [`sports_midas.py`](../src/midas_eval/models/sports_midas.py)), measuring the exact marginal predictive and economic lift of each new physical layer on the **identical 40 chronological blocks (2022–2025, `8,801` games)**.

Using the same official MLB Stats API, we hydrated **game-time weather (`100%`)**, **complete 9-man starting batting lineups (`100%`)**, player handedness, **`246,214` batter-games**, and **`104,537` pitcher-games** across 2021–2025, built strictly pre-game causal features (`date < game_date`), and ran **120 additional PyMC 6 + `nutpie` models (`V2a`, `V2b`, `V2c` × 40 blocks, `0` divergences)**:

- **`V2a` (+Weather):** Shared game-level scoring modifier (`temp_z`, signed center-field `wind_out_z`, `is_dome`).
- **`V2b` (+Starting-9 Lineup Batter Pool & F5 Platoon):** Batting-order PA-weighted hierarchical shrunk `wOBA` across the exact 9 starting hitters + exact F5 opposite-handed platoon fraction vs. opposing starter.
- **`V2c` (+Starter `K-BB-HR` FIP, Dynamic Expected IP & 3-Day Bullpen Fatigue):** Strictly causal starting-pitcher FIP components (`K/BF`, `BB/BF`, `HR/BF`), pitcher-specific expected innings pitched blending the F5/Late rates, and 3-day rolling team relief pitch workload.

![Figure 12: Phased MIDAS Complexity Expansion Across 8,801 MLB Games](figures/fig12_mlb_midas_v2_complexity_ladder.png)

| Complexity Phase | New Physical Layer Added | ML Log-Loss (`8,801` Games) | Marginal Step `ΔLL` (`z`) | Totals Corr (Actual / Close Line) | Close O/U ROI (`0.75`) | Open O/U ROI (`Best`, `0.75`) | Close ML ROI (`Med`, `0.75`) | Close Run-Line ROI (`Med`, `0.75`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`V0_BT_Classic`** | Win/Loss BT Team × SP | `0.68031` | — | — | — | — | `-2.16%` | — |
| **`V1_MIDAS_F5`** | 4-Outcome F5+Bullpen Score Gen | `0.67878` | **`-0.00153`** (`-2.15`) | `0.123 / 0.645` | `-6.92%` | — | `-3.30%` | — |
| **`V2a_Weather`** | +Temp, Signed Wind, Dome | `0.67875` | `-0.00003` (`-0.40`) | **`0.150 / 0.681`** | **`-3.66%`** | `+0.16%` | `-2.63%` | `-5.95%` |
| **`V2b_Lineup`** | +Starting-9 wOBA & F5 Platoon | **`0.67774`** | **`-0.00101`** (`-2.56`) | **`0.157 / 0.702`** | **`-2.58%`** | **`+2.11%`** (`+69.5u`) | **`-1.03%`** | **`-2.29%`** |
| **`V2c_Full`** | +Starter FIP, Exp IP & BP Fatigue | **`0.67673`** | **`-0.00101`** (`-2.19`) | **`0.166 / 0.742`** | `-5.29%` | **`+2.06%`** (`+73.0u`) | `-4.40%` | `-4.15%` |
| **`Open / Close Mkt`** | Vig-Free Market Consensus | `0.67441 / 0.67372` | — | `0.181 / 0.213` | — | — | — | — |

### What the Phased Expansion Proved—and Why It Triggers a Clean Stopping Rule

1. **Every physical mechanism landed cleanly with exact baseball-physics sign:** Across the 40 chronological blocks (Panel D), `V2c` learned `+4.13%` run rate per `+10°F`, `+3.59%` per `+10 mph` wind blowing out, `-1.49%` dome roof, `+5.97%` per `+10 pts` Starting-9 lineup `wOBA`, `+6.49%` F5 opposite-hand platoon, `+8.65%` starter FIP run suppression, and `+0.43%` per `+50` extra 3-day relief pitches. Causal `K-BB-HR` FIP alone **explained `90%` of latent starting-pitcher variance** ($`\sigma_{\text{sp}}`$: `0.1294 → 0.0410`), delivering a highly significant cumulative gain over `V1` (`ΔLL = -0.00204`, `z = -3.31`, `p = 0.0005`) and reaching **`82.7%` of modern closing-market predictive skill** (`r = 0.742` vs. closing Over/Under lines).
2. **Weather behaves exactly as predicted—huge on Totals, neutral on Moneylines:** Shared game-level weather barely touched Moneyline log-loss (`-0.00003`) because symmetric multipliers cancel out of $`\log(\mu_H / \mu_A)`$, yet lifted Totals correlation `0.123 → 0.150` and cut Closing O/U losses nearly in half (`-6.92% → -3.66%`).
3. **Against Closing Lines (apples-to-apples real-time deployment), zero low-hanging fruit remains:** Once sportsbooks also observe starting lineups and game-time weather, `V2c` still trails Closing Moneylines by `0.00301` (`z = +3.05`) with **zero orthogonal residual alpha** ($`\beta_{\text{MIDAS}} = +0.012 \pm 0.140`$, $`P(>0) = 0.539`$, Panel C) and remains negative on single-book Closing Moneylines, Closing Totals, and Closing Run Lines.
4. **Against Opening Lines, V2 quantifies the ceiling value of information speed:** Because official starting lineups drop 2–4 hours pre-game and MLB weather is recorded at first pitch (after Opening Lines open the night before), `V2b`/`V2c` flipping **Opening Totals positive (`+1.56%` to `+2.11%` flat ROI, `+40u` to `+73u`, `52.3%–53.1%` win rate)** and flipping Opening Moneyline CLV positive (`+0.88%` at the `0.85` gate, $`\beta_{\text{MIDAS}} = +0.106`$ vs. Open) measures the exact value of forecasting weather & lineups *faster* than bookmakers—not free alpha on stale openers.
5. **The deployment takeaway:** Scaling data ingestion `10×` (`350k+` player-game logs + weather + lineups) closed `40%` of `V1`’s remaining gap to closing markets (`0.00505 → 0.00301`) while revealing clear diminishing marginal returns. The final `0.0030` moat belongs to pitch-level Statcast (`Stuff+`/exit-velocity), home-plate umpire zones, and sub-minute execution—giving a principled, evidence-backed **stopping rule** before sinking months of engineering or capital into an efficient market.

---

## Reproducibility

```powershell
# 1. Verify unit tests for sports_midas (power devig, exact NegBin convolution, ridge-free design, EV gating, capital math)
uv run pytest -v tests/test_sports_midas.py

# 2. Fetch 2021–2025 MLB schedules & SBR historical multi-book odds into gitignored data/raw/mlb_midas/
uv run python scripts/run_mlb_market_midas.py --mode fetch

# 3. Run synthetic parameter recovery (M1 in PyMC 6 + nutpie)
uv run python scripts/run_mlb_market_midas.py --mode validate

# 4. Run full 40-block chronological walk-forward (2022–2025, 8,801 games) & render Figures 10–11
uv run python scripts/run_mlb_market_midas.py --mode walkforward --workers 4
uv run python scripts/run_mlb_market_midas.py --mode analyze
```
