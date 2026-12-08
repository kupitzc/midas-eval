# MIDAS-Eval

**Hierarchical Bayesian Measurement for Sparse Frontier AI Evaluations, Scaffold Contrasts, and Human–AI Decision Systems**

**Author & Webpage:** [kupitzc.github.io](https://kupitzc.github.io/) · [Playable Demo: Would You Ship It?](https://kupitzc.github.io/would-you-ship-it.html) · [Sample SWE-bench Dossier](https://kupitzc.github.io/sample-dossier.html) · [Research CV (PDF)](https://kupitzc.github.io/assets/Colin_Kupitz_PhD_AI_Eval_Bayesian_CV_2026.pdf) · [UC Irvine Ph.D. Dissertation](https://escholarship.org/uc/item/0zh727fz)

`midas-eval` provides a reproducible **PyMC 6 + Rust `nutpie`** framework for analyzing frontier AI evaluations with sparse task coverage, overlapping scaffolds, right-censored compute limits, and measurement uncertainty—grounded in **Model-based Integrative Data Analysis (MIDAS)** from hierarchical cognitive modeling (Kupitz, 2020, UC Irvine).

---

## Headline Empirical Result: Repeated Sparse-Evaluation Prediction on METR

Leading with the clearest reproducible test of mechanism ([`scripts/run_metr_sparse_benchmark_curve.py`](scripts/run_metr_sparse_benchmark_curve.py)): across **12 random splits** (`4` observed task fractions $\times$ `3` seeds: `101, 202, 303`) on real **METR HCAST + RE-Bench** logs for 5 frontier target models (`Claude Opus 4.6`, `GPT-5.3-Codex`, `GPT-5.2`, `Gemini 3 Pro`, `o3`), we compare three accuracy-only models on held-out tasks from the shared benchmark pool—and explicitly contrast that with the **5-fold unseen task-family limit** where learned task/family effects cannot be reused:

![Headline Benchmark: Repeated Multi-Sparsity Prediction on METR](docs/figures/fig0_sparse_eval_headline.png)

| Evaluation Regime | Unpooled Logistic Log-Loss | Pooled Model-Only (No IRT) | **Hierarchical MIDAS** | Mean Per-Seed Reduction vs. Unpooled | ECE (Unpooled → MIDAS) |
|---|---:|---:|---:|---:|---:|
| **`10%` observed** *(3 seeds, ~3,776 held-out trials)* | `0.600 ± 0.152` | `0.479 ± 0.051` | **`0.305 ± 0.034`** | **`-47.6% ± 10.4%`** | `0.083 → 0.047` |
| **`20%` observed** *(3 seeds, ~3,359 held-out trials)* | `0.522 ± 0.066` | `0.487 ± 0.053` | **`0.288 ± 0.031`** | **`-44.7% ± 2.7%`** | `0.083 → 0.045` |
| **`40%` observed** *(3 seeds, ~2,501 held-out trials)* | `0.450 ± 0.028` | `0.443 ± 0.024` | **`0.269 ± 0.026`** | **`-40.3% ± 3.7%`** | `0.065 → 0.037` |
| **`70%` observed** *(3 seeds, ~1,271 held-out trials)* | `0.425 ± 0.041` | `0.423 ± 0.041` | **`0.246 ± 0.028`** | **`-42.2% ± 1.9%`** | `0.076 → 0.039` |
| **Unseen Task Families** *(5-fold CV on HCAST)* | `0.464` | — | **`0.470`** | `+1.2%` *(dead heat)* | `0.026 → 0.038` |

*Summary & validation protocol:* All `±` values are sample standard deviations across the 3 seeds (`101, 202, 303`). `Mean Per-Seed Reduction` is the mean ± SD of the three seed-specific percentage reductions (comparing cross-seed mean losses directly gives `-49.1%` at `10%`, `-44.8%` at `20%`, `-40.3%` at `40%`, and `-42.2%` at `70%`, matching the mean-bar annotations in Figure 0B). For every withheld `(model, task)` pair, the entire trial rows (both binary success and token observations) are excluded prior to fitting, and both the model-only ablation and full MIDAS run strictly accuracy-only (`include_compute_submodel=False, couple_model_effects=False`) under identical specifications toggling only `include_task_family_effects` and `include_task_effects`.

**Core finding:** Across the tested METR splits, reusing task and family difficulty estimates improves held-out prediction at observation rates from `10%` to `70%`. Pooling model parameters explains part of the improvement at low coverage (`10%`, cutting cross-seed SD ~`3×`, or ~`9×` in variance, from `0.152` to `0.051`); shared task structure accounts for the persistent advantage at higher coverage (`40%–70%`), where model-only pooling converges to the unpooled fit. The unseen-family comparison establishes the boundary: the decisive factor is whether learned task/family information can be reused (noting that the two benchmarks vary both coverage and task familiarity, not density alone).

---

## Positioning Against Related Work

Hierarchical Bayesian modeling and IRT for AI evaluation are active, well-established lines of research. `midas-eval` builds directly alongside—not in isolation from—four closely related efforts:

| Neighboring Work | Primary Focus | Distinct Complement in `midas-eval` |
|---|---|---|
| **HiBayES** *(Luettgau, Coppock, Dubois, Summerfield, & Ududec, UK AISI, [arXiv:2505.05602](https://arxiv.org/abs/2505.05602))* | General-purpose hierarchical Bayesian GLMs tightly integrated with `Inspect AI` logs and DVC workflows for small-sample AI evals. | Adds **joint accuracy + exact right-censored compute (`pm.logccdf`)**, **pre-fit bipartite connectedness auditing** (`design.py`), **coupled cross-benchmark LKJ manifolds**, and a **fused Numba `WienerFPT` kernel** for human–AI sequential sampling. |
| **tinyBenchmarks** *(Maia Polo et al., ICML 2024, [PMLR v235](https://proceedings.mlr.press/v235/maia-polo24a.html))* | Low-cost benchmark approximation via IRT-informed anchor subsets and example reweighting. | Focuses on **full trial-level Bayesian uncertainty propagation**, horizon-curve extrapolation sensitivity, right-censored compute caps, and ablation of model shrinkage vs. reusable item/family structure. |
| **Cost-Efficient Estimation of General Abilities Across Benchmarks** *(Krumdick, Wiemerslage, Ebner, Lovering, & Tanner, 2026, [arXiv:2604.01418](https://arxiv.org/abs/2604.01418))* | Cross-task prediction on the WILD item-level dataset via multidimensional IRT and cost-aware adaptive experimental design. | Targets **multi-suite agentic horizon & scaffold evaluations** (METR + SWE-bench) with explicit bipartite identifiability auditing, right-censored compute ceilings, and shared-task vs. unseen-family boundary testing. |
| **Quantifying Biases in LLM-as-a-Judge Evaluations** *(Dubois, Coppock, Giulianelli, Jorgensen, & Flesch, 2026, [PMLR v306](https://proceedings.mlr.press/v306/dubois26a.html))* | Bayesian GLMs (in HiBayES) for quantifying autograder length, self-preference, position, and severity biases with counterfactual simulations. | Extends the shared `midas-eval` toolkit with **judge-specific inverse temperature ($`\kappa_j`$)** on paired human vs. LLM judgments (separating judge sharpness from asymmetric-slot position intercepts) under the same PyMC 6 + `nutpie` backend. |

---

## Additional Modules & Empirical Case Studies

- **Post 1 — METR Horizons, Right-Censored Compute & Sparse Validation:** [`docs/POST_01_METR_MIDAS.md`](docs/POST_01_METR_MIDAS.md)
- **Post 2 — Cross-Scaffold Contrasts, METR × SWE-bench Manifold & Judge Bias:** [`docs/POST_02_UNIFIED_MANIFOLD_AND_SCAFFOLDS.md`](docs/POST_02_UNIFIED_MANIFOLD_AND_SCAFFOLDS.md)
- **Post 3 — Domain Transfer: MLB Latent Score Generators, Market Efficiency & Decision Gating:** [`docs/POST_03_MLB_MARKET_MIDAS.md`](docs/POST_03_MLB_MARKET_MIDAS.md)
- **Post 4 — DAIRA-20 Full Technical Report (20-Domain Robustness Audit + Separate `v0.3` R&D):** [`docs/POST_04_DAIRA20_ROBUSTNESS_AUDIT.md`](docs/POST_04_DAIRA20_ROBUSTNESS_AUDIT.md) ([PDF](docs/reports/DAIRA20_Full_Technical_Report.pdf))
- **Executive Highlights Packet (2–3 Page Headlines Brief):** [`docs/DAIRA20_EXECUTIVE_HIGHLIGHTS.md`](docs/DAIRA20_EXECUTIVE_HIGHLIGHTS.md) ([PDF](docs/reports/DAIRA20_Executive_Highlights_Packet.pdf))
- **DAIRA-20 Preregistration, Amendment v1.1 & Consolidated Ledger:** [`docs/PREREGISTRATION_DAIRA20.md`](docs/PREREGISTRATION_DAIRA20.md) · [`docs/DAIRA20_AMENDMENT_V1_1.md`](docs/DAIRA20_AMENDMENT_V1_1.md) · [`docs/DAIRA20_CONSOLIDATED_RESULTS.md`](docs/DAIRA20_CONSOLIDATED_RESULTS.md)
- **Separate `v0.3` R&D Benchmarks (Compression, Marginalization & Residual Stacking):** [`docs/V03_PROTOTYPE_BENCHMARKS.md`](docs/V03_PROTOTYPE_BENCHMARKS.md)
- **Fast PyMC 6 + `nutpie` `WienerFPT` Guide:** [`docs/PYMC6_WIENER_FPT_GUIDE.md`](docs/PYMC6_WIENER_FPT_GUIDE.md)
- **Mathematical Specification:** [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md)
- **Data Provenance & Upstream License Manifest:** [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md)

| Case Study | Dataset & Scale | Convergence (`nutpie`) | Calibrated Empirical Summary | Figures |
|---|---:|---|---|---|
| **METR `time-horizon-1-1` Joint Model** | `23,233` trials (`20` models; `997` explicit `usageLimits`, `1,083` combined with `>=98%` elapsed-time flag) | $\max \hat{R} = 1.0030$, ESS `1,652`, `0` div | Pre-fit audit flags no direct same-model `react`/`triframe` overlap on HCAST + RE-Bench (full dataset connects the 18 modern models only via `SWAA`); `30.8%` (`146/474`) RE-Bench explicit `usageLimits` (`48.9%`, `232/474` combined with elapsed-time rule) and `3×–5.5×` modeled token contrast under the right-censored specification; removing `SWAA` attenuates Opus 4.6 $`H_{50}`$ by `22%` (`1,658 → 1,285 min`) while holding #2–#10 within `5%` | [`fig1`](docs/figures/fig1_metr_frontier_midas.png), [`fig2`](docs/figures/fig2_metr_diagnostics_and_sensitivity.png), [`fig3`](docs/figures/fig3_metr_cv_benchmark.png) |
| **SWE-bench Verified Cross-Scaffold** | `10,500` trials (`10` models $\times$ `5` scaffolds $\times$ `500` issues) | $\max \hat{R} = 1.0214$, ESS `203`, `0` div | Under the additive 500-issue IRT standardization, estimated scaffold contrast spans `+6.08 pp` (`OpenHands` vs. `mini-v1`, $P(>0)=1.000$); standardized ordering favors `GPT-5.2` over `Claude Sonnet 4.5` with posterior probability $P = 0.888$ (`Opus 4.5` vs. `Gemini 3 Pro`: $P = 0.588$); caught corrupted `0/500` upstream JSON | [`fig6`](docs/figures/fig6_swebench_cross_scaffold_midas.png) |
| **METR × SWE-bench Coupled Model** | `37,733` trials (`25` models, `11` bridges, `7` scaffolds, `728` tasks) | $\max \hat{R} = 1.0045$, ESS `996`, `0` div | Correlation $\rho = 0.843$ (`90% CI [0.58, 0.96]`) between METR agent-system intercepts at $\bar{h}$ and scaffold-adjusted SWE-bench capability; refitting from scratch after withholding 4 bridge models' SWE-bench trials yields `4/4` inside 90% intervals vs. a METR-free SWE-only reference (`MAE = 4.18 pp`) and `5/5` vs. raw observed `k/500` submissions (`MAE = 4.12 pp`; initial small-$n$ check) | [`fig7`](docs/figures/fig7_unified_frontier_manifold.png) |
| **Arena 55k + MT-Bench Judge Biases** | `14,463` Arena + `4,375` MT-Bench battles | $\max \hat{R} \le 1.0050$, `0` div | Observational length association of `+45.4` Elo per 2× length and `+32.5` Elo per markdown unit on Arena (non-causal without content-preserving rewrites); on MT-Bench ($`\kappa_{\text{GPT4}} = 1.34\times`$ human), GPT-4 shows `+144` Elo self-preference and `4.3×` stronger length association than human raters | [`fig8`](docs/figures/fig8_judge_bias_bt_midas.png) |
| **PyMC 6 `WienerFPT` Prototype (Track B Synthetic)** | `1,152` synthetic Human–AI trials (`16` agents) | `0` div, `8.77 ms` single-call 67k kernel benchmark | Low-allocation fused Numba Navarro–Fuss `pm.Potential` Op (avoids trial-by-series intermediates; `~1e-9–2.4e-9` interior FD grad checks; shifted log-domain tail support; `UQmat` compression) recovers 5 simulated Human–AI parameters under generating assumptions (`7/8` 90% CI; synthetic recovery benchmark, not empirical field validation) | [`fig4`](docs/figures/fig4_track_b_wdm_recovery.png) |
| **Domain Transfer: MLB Market MIDAS (2021–2025)** | `12,148` MLB games (`8,801` OOS w/ 6-book open & close odds across `40` blocks; V2 adds `350k+` player logs, weather & lineups) | `200` `nutpie` fits (`V0`–`V2c`), `0` div | Phased complexity expansion (`V0` BT W/L `0.68031` → `V1` F5+Bullpen `0.67878` → `V2b` +Weather/Lineups `0.67774` → `V2c` +FIP/IP/Fatigue `0.67673`, `z = -3.31` vs. `V1`; `82.7%` of closing-market skill, `90%` of latent SP variance explained by causal FIP)—yet zero orthogonal alpha beyond closing lines ($`\beta_{\text{MIDAS}} = +0.012 \pm 0.140`$), giving an evidence-backed stopping rule before committing capital or Statcast infrastructure | [`fig10`](docs/figures/fig10_mlb_midas_predictive_and_alpha.png), [`fig11`](docs/figures/fig11_mlb_midas_decision_gates_and_capital.png), [`fig12`](docs/figures/fig12_mlb_midas_v2_complexity_ladder.png) |
| **DAIRA-20 Robustness Audit (`v0.1.1` / `v0.2`, Closed)** | Fixed `20`-domain preregistered roster (`10` Tier I + `10` Tier II; `10` confirmatory executed, `4` pilot quarantined, `6` Bucket C blocked) | Strict gate (`R̂ ≤ 1.02`, `ESS ≥ 200`, `0` div): `6/10` converged, `4/10` locked `CONVERGENCE_FAILED` | Honest cross-domain stress test: `4` `NEAR-TIE` domain comparisons (`Q2` VerbAgg `+0.85%`, `Q3` Lichess `-1.23%`†, `Q6` Cipriani NMA `+0.09%`, `U8` NYC Food `+0.10%`), `2` transparent `LOSS` boundaries vs. `HistGBDT` (`Q8` `-6.92%`, `Q9` `-6.24%`), and `4` locked convergence failures (`Q7, U3, U9, U6`). Original Tier II `6/10` majority claim **not demonstrated** (`0/10` fixed / `0/4` eligible confirmatory `GAIN`) | [`fig13`](docs/figures/fig13_daira20_wave1_pilot.png), [`fig14`](docs/figures/fig14_daira20_cannon2_confirmatory.png), [`fig15`](docs/figures/fig15_daira20_cannon3_v02.png), [`fig19`](docs/figures/fig19_daira20_20domain_master_overview.png) |
| **Separate `v0.3` R&D Track (Exploratory)** | Synthetic scaling (`T=50..4k`, `46.7k` NMA, sparsity ladder) + post-DAIRA-20 nested date-blocked retrospective demos (`Q8, U8, U6`) | Exact `≤ 1e-10` `logp/dlogp` identities; enforced SHA-256 & failed-fit headline gates (`69/69` tests) | Lossless sufficient-statistic compression (`13.6×` ESS/s on NMA; `28.5k → 13.6k` cells on `U6`, valid `86.7s` fit `lpd=-3.7442`), exact closed-form Sherman–Morrison marginalization (`3.1–20.9×` ESS/s), honest GH negative boundaries (`13.1`-nat error on heavy-censoring `U6`), and cross-fitted `HistGBDT + α_g` residual stacking (`Q8` `+1.85%` vs `GBDT(X)` / `-3.84%` vs `GBDT+Stn`; `U8` exploratory `+1.22% [+0.10%, +2.37%]` vs `GBDT+TE`, CI vs `L2` crosses `0`) | [`fig16`](docs/figures/fig16_v03_marginalization_scaling.png), [`fig17`](docs/figures/fig17_v03_sparsity_ladder_stacking.png), [`fig18`](docs/figures/fig18_v03_stage4_retrospective_demos.png) |

---

## Quickstart & Reproducibility

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install isolated Python 3.12 Bayesian environment (PyMC 6 + nutpie + ArviZ + Numba + pytest)
uv sync --python 3.12 --extra bayes --extra dev

# 2. Verify code hygiene & all unit tests (Inspect AI, lm-eval, Design Audit, Unified Manifold, Judge BT, WienerFPT, Sports MIDAS)
uv run ruff check src tests scripts
uv run pytest -v

# 3. Reproduce the headline repeated multi-sparsity benchmark (Figure 0)
uv run python scripts/run_metr_sparse_benchmark_curve.py

# 4. Reproduce the additional empirical studies (Figures 1–4, 6–8, 10–11)
uv run python scripts/run_metr_publication_suite.py
uv run python scripts/run_swebench_cross_scaffold_midas.py
uv run python scripts/run_unified_frontier_manifold.py
uv run python scripts/run_judge_bias_midas.py
uv run python scripts/run_track_b_wdm_recovery.py
uv run python scripts/run_mlb_market_midas.py --mode all
```

---

## License, Data Provenance & Consulting

- **Code License (`Apache-2.0`):** `midas-eval` source code and original documentation are licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Data Provenance:** Third-party benchmark datasets are **not** bundled or relicensed under Apache-2.0. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for upstream sources, fetch scripts, and external licensing boundaries.
- **Release-Decision Diagnostics & Consulting:** If your team has existing evaluation logs (`Inspect AI`, `lm-eval`, or internal JSONL/Parquet) and needs an independent hierarchical audit for a model, prompt, or agent-scaffold shipping decision—or specialized PyMC 6 / `nutpie` measurement modeling—reach out at **`kupitzc@gmail.com`**.

