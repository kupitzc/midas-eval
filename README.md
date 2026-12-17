# MIDAS-Eval

**Hierarchical Bayesian Measurement for Sparse Frontier AI Evaluations, Scaffold Contrasts, and Human–AI Decision Systems**

**Author & Webpage:** [kupitzc.github.io](https://kupitzc.github.io/) · [Playable Demo: Would You Ship It?](https://kupitzc.github.io/would-you-ship-it.html) · [Sample SWE-bench Dossier](https://kupitzc.github.io/sample-dossier.html) · [Research CV (PDF)](https://kupitzc.github.io/assets/Colin_Kupitz_PhD_AI_Eval_Bayesian_CV_2026.pdf) · [UC Irvine Ph.D. Dissertation](https://escholarship.org/uc/item/0zh727fz)

`midas-eval` is a reproducible **PyMC 6 + Rust `nutpie`** framework for turning messy evaluation logs into interpretable measurement models—handling sparse task coverage, overlapping scaffolds, right-censored compute ceilings, judge biases, and choice/reaction-time processes inside one hierarchical Bayesian workflow grounded in **Model-based Integrative Data Analysis (MIDAS)** (Kupitz, 2020, UC Irvine).

---

## Codebase Reading Guide (Where to Poke First)

Every module follows the same four-stage **data → artifact** pipeline so you can open any file and trace the exact contract from raw logs to audited posteriors:

| Stage | Module | Plain-English Role |
|---|---|---|
| **1. Ingest & Validate** | [`schema.py`](src/midas_eval/schema.py), [`adapters/inspect_log.py`](src/midas_eval/adapters/inspect_log.py), [`adapters/lm_eval_harness.py`](src/midas_eval/adapters/lm_eval_harness.py) | Normalizes METR JSONL, UK AISI `Inspect AI` (`.eval`), and `lm-eval` logs into one canonical trial table with explicit censoring and crash flags. |
| **2. Audit Design** | [`design.py`](src/midas_eval/design.py) | Checks bipartite connectedness across models, scaffolds, suites, and tasks *before* sampling so unidentifiable contrasts fail loudly. |
| **3. Generative Models** | [`models/agent_midas.py`](src/midas_eval/models/agent_midas.py) | Joint hierarchical IRT (accuracy + time-horizon slope) and right-censored log-compute (`pm.logccdf`). |
| | [`models/unified_manifold.py`](src/midas_eval/models/unified_manifold.py) | Coupled LKJ-Cholesky capability manifold joining METR and SWE-bench Verified. |
| | [`models/judge_bt_midas.py`](src/midas_eval/models/judge_bt_midas.py) | Temperature-adjusted Bradley–Terry model separating latent skill from position, length, formatting, and self-preference biases. |
| | [`models/wiener_fpt.py`](src/midas_eval/models/wiener_fpt.py), [`models/fast_wiener_op.py`](src/midas_eval/models/fast_wiener_op.py), [`models/human_ai_wdm.py`](src/midas_eval/models/human_ai_wdm.py) | Fused Numba Navarro–Fuss Wiener first-passage kernel (`UQmat` cell compression + exact analytical gradients) for human–AI choice/RT modeling. |
| | [`models/sports_midas.py`](src/midas_eval/models/sports_midas.py) | Domain-transfer case study: phased MLB latent score generators, market-residual checks, and EV stopping rules. |
| | [`models/continuous_ordinal_midas.py`](src/midas_eval/models/continuous_ordinal_midas.py) | Native continuous/logit-bounded Student-t (`ContinuousBoundedMidas`), cumulative `OrderedLogistic` (`OrdinalMidas`), and competing-cause multinomial models. |
| | [`models/marginalization.py`](src/midas_eval/models/marginalization.py), [`models/fast_marginal_op.py`](src/midas_eval/models/fast_marginal_op.py), [`models/residual_stacking.py`](src/midas_eval/models/residual_stacking.py) | Exact sufficient-statistic compression, closed-form/Gauss–Hermite 1D marginalization, and out-of-fold GBDT residual stacking (`v0.3` R&D). |
| | [`agreement.py`](src/midas_eval/agreement.py) | Binary rater agreement for judge audits: Cohen's kappa beside PABAK (chance fixed at 50/50, so a rater who passes nearly everything no longer forces kappa to 0) and an exact beta-binomial posterior interval for agreement. |
| **4. Escalate & Present** | [`workflow.py`](src/midas_eval/workflow.py), [`simulate.py`](src/midas_eval/simulate.py), [`palette.py`](src/midas_eval/palette.py) | 5-tier MCMC compute ladder (`dry → final`), exception-first convergence auditing, synthetic recovery generators, and the shared Orange–Teal–Lavender figure palette. |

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

| Case Study | Dataset & Scale | Convergence (`nutpie`) | Headline Empirical Summary | Figures |
|---|---:|---|---|---|
| **METR `time-horizon-1-1` Joint Model** | `23,233` trials (`20` models; `997` explicit `usageLimits` caps) | $\max \hat{R} = 1.0030$, ESS `1,652`, `0` div | Pre-fit audit catches zero direct `react`/`triframe` overlap on HCAST + RE-Bench (connected only via `SWAA`); exact survival likelihoods handle `30.8%` RE-Bench `usageLimits` (`48.9%` with elapsed-time flags) and expose a `3×–5.5×` token-burn split; dropping `SWAA` pulls Opus 4.6 $`H_{50}`$ down `22%` (`1,658 → 1,285 min`) while ranks #2–#10 move `< 5%`. | [`fig1`](docs/figures/fig1_metr_frontier_midas.png), [`fig2`](docs/figures/fig2_metr_diagnostics_and_sensitivity.png), [`fig3`](docs/figures/fig3_metr_cv_benchmark.png) |
| **SWE-bench Verified Cross-Scaffold** | `10,500` trials (`21` observed model–scaffold combinations spanning `10` models and `5` scaffolds, each evaluated on the same `500` issues) | $\max \hat{R} = 1.0053$, ESS `791`, `0` div | Additive 500-issue IRT models a common scaffold shift **on the logit scale**, translating to an `OpenHands` vs. `mini-v1` contrast of `+6.1 pp` (90% interval `4.9` to `7.4`) evaluated at reference model `Claude Opus 4.5`. **A connected graph alone is not evidence of a common effect, and observed raw gains differ across models:** `+14.2 pp` for `Qwen3-Coder-480B`, `+6.8 pp` for `GPT-5`, `+3.2 pp` for `Claude Opus 4.5`. It also yields direct ordering probabilities (`GPT-5.2 > Sonnet 4.5`: $P = 0.893$; `Opus 4.5 > Gemini 3 Pro`: $P = 0.591$), and caught a live corrupted `0/500` upstream JSON file. | [`fig6`](docs/figures/fig6_swebench_cross_scaffold_midas.png) |
| **METR × SWE-bench Coupled Model** | `37,733` trials (`25` models, `11` bridges, `728` tasks) | $\max \hat{R} = 1.0045$, ESS `996`, `0` div | Cross-benchmark correlation $\rho = 0.843$ (`90% CI [0.58, 0.96]`); withholding 4 bridge models' SWE-bench trials recovers `4/4` inside 90% intervals (`MAE = 4.18 pp` vs. SWE-only; `5/5`, `4.12 pp` vs. raw submissions). | [`fig7`](docs/figures/fig7_unified_frontier_manifold.png) |
| **Arena 55k + MT-Bench Judge Biases** | `14,463` Arena + `4,375` MT-Bench battles | $\max \hat{R} \le 1.0050$, `0` div | Separates judge sharpness ($`\kappa_{\text{GPT4}} = 1.34\times`$ human) from style and slot biases: observational `+45.4` Elo per 2× length and `+32.5` Elo per markdown unit on Arena; `+144` Elo GPT-4 self-preference and `4.3×` stronger length association than humans on MT-Bench. | [`fig8`](docs/figures/fig8_judge_bias_bt_midas.png) |
| **PyMC 6 `WienerFPT` Kernel (Synthetic)** | `1,152` synthetic Human–AI trials (`16` agents) | `0` div, `8.77 ms` warmed 67k kernel | Fused Numba Navarro–Fuss `pm.Potential` Op with analytical gradients (`~1e-9` interior FD error) and `UQmat` cell compression recovers simulated Human–AI parameters cleanly (`7/8` in 90% CI; synthetic recovery benchmark, not an empirical field study). | [`fig4`](docs/figures/fig4_track_b_wdm_recovery.png) |
| **Domain Transfer: MLB Market MIDAS** | `12,148` MLB games (`8,801` OOS across `40` blocks; `350k+` player logs) | `200` `nutpie` fits (`V0`–`V2c`), `0` div | Phased physical expansion (`V0` `0.68031` → `V1` `0.67878` → `V2c` `0.67673`, `z = -3.31` vs. `V1`; `82.7%` of closing-market skill) proves each layer helps yet triggers a disciplined *"don't deploy capital"* stopping rule against closing lines ($`\beta_{\text{MIDAS}} = +0.012 \pm 0.140`$). | [`fig10`](docs/figures/fig10_mlb_midas_predictive_and_alpha.png), [`fig11`](docs/figures/fig11_mlb_midas_decision_gates_and_capital.png), [`fig12`](docs/figures/fig12_mlb_midas_v2_complexity_ladder.png) |
| **DAIRA-20 Robustness Audit (20/20 Complete)** | `20`-domain roster (`10` Tier I + `10` Tier II; all `20` SHA-256 pinned) | Strict gate (`R̂ ≤ 1.02`, `ESS ≥ 200`, `0` div): First-pass `R05` `6/10` → Wave 5 **`20/20 VALID_CONVERGED`** (`0` div) | Two-track full audit: preserves locked First-Pass `R05` (`1c58b6d`) verbatim while completing principled root-cause engine repairs + all 6 Bucket C domains → **vs. Summary: `14 GAIN, 6 INTERM, 0 LOSS`**; **vs. Equal-Info Domain: `3 GAIN` (`Q10, U2, U4`), `3 INTERM` (`U1, U6, U10`), `10 NEAR-TIE`, `4` honest `LOSS`** (`Q1, Q7, Q8, Q9`). | [`fig13`](docs/figures/fig13_daira20_wave1_pilot.png), [`fig14`](docs/figures/fig14_daira20_cannon2_confirmatory.png), [`fig15`](docs/figures/fig15_daira20_cannon3_v02.png), [`fig19`](docs/figures/fig19_daira20_20domain_master_overview.png) |
| **Separate `v0.3` R&D Track (Exploratory)** | Synthetic scaling + nested retrospective demos (`Q8, U8, U6`) | Exact `≤ 1e-10` logp/grad identities (`73/73` tests) | Lossless sufficient-statistic compression (`13.6×` ESS/s on NMA; `28.5k → 13.6k` cells on `U6`), closed-form Sherman–Morrison marginalization (`3.1–20.9×` ESS/s), honest GH failure boundary on heavy censoring (`U6`), and cross-fitted `HistGBDT + α_g` residual stacking. | [`fig16`](docs/figures/fig16_v03_marginalization_scaling.png), [`fig17`](docs/figures/fig17_v03_sparsity_ladder_stacking.png), [`fig18`](docs/figures/fig18_v03_stage4_retrospective_demos.png) |

---

## Quickstart & Reproducibility

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install isolated Python 3.12 Bayesian environment (PyMC 6 + nutpie + ArviZ + Numba + pytest)
uv sync --python 3.12 --extra bayes --extra dev --extra benchmarks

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

