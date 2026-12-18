# HiBayES x midas-eval cross-check

The notebook proposed in HiBayES issue #132: fit both packages on the same Inspect logs, show where the posteriors agree, and show where treating limit stops as censored changes the answer.

The two packages can't share one environment: HiBayES pins `arviz<1.0` and `rich<14`, while PyMC 6 needs `arviz>=1.3`. So each side runs in its own environment and `compare.py` lines up their outputs.

## Run it

```bash
# 1. logs (synthetic with known truth; swap in any real Inspect logs)
python ../make_logs.py logs --json          # .eval for HiBayES, logs_json/ for midas-eval

# 2. HiBayES side (hibayes-midas env)
hibayes-full --config config_hibayes.yaml --out out --no-tui

# 3. midas-eval side (midas-eval env, from the midas-eval repo root)
uv run python integrations/hibayes_midas/examples/cross_check/run_midas_eval.py \
    integrations/hibayes_midas/examples/cross_check/logs_json \
    integrations/hibayes_midas/examples/cross_check/out_midas --tier long

# 4. compare (hibayes-midas env)
python compare.py out out_midas
```

## What `compare.py` checks

Before comparing any estimate, it checks that both sides fit the same data, run by run (model, scaffold, task, epoch): the same runs, scores, censor flags and token counts, and the same models one to one. Both sides censor only runs with a recorded Inspect limit stop. midas-eval's near-limit heuristic for older logs is turned off (`censor_fraction=None`).

Agreement criteria are fixed in `compare.py` before any real-log run:

* rank correlation of centred abilities ≥ 0.9;
* every model's centred ability within 0.25 logits;
* r-hat ≤ 1.01 on the compared abilities on both sides.

The worst r-hat over all parameters is printed alongside. Exit code: 0 agree, 1 disagree, 2 different data.

These are descriptive screening thresholds, not an equivalence test. The two sides also use different priors (each package's defaults), so small differences are expected.

## Result on synthetic logs (2026-12-18)

Setup: 6 models × 30 tasks, 2 scaffolds, 2 epochs. 474 runs after dropping errors, 4 of them limit-censored, the same on both sides.

| Quantity | HiBayES + plugin (NumPyro) | midas-eval (PyMC + nutpie, `long` tier) | Result |
|---|---|---|---|
| Per-model ability, centred (crossed IRT) | `crossed_irt_binomial` | `agent_midas`, accuracy only | ρ = 1.000, max \|diff\| = 0.018 logits: **AGREE** |
| Per-model compute level, centred log (joint, censored) | `joint_accuracy_censored_compute` | `agent_midas`, joint | max \|diff\| = 0.003 (report only) |

Diagnostics, reported as they are:

* **HiBayES crossed fit:** every check passed.
* **HiBayES joint fit:** at HiBayES's default `target_accept` (0.95) it had 6 divergences in 8,000 draws, and the divergence checker flagged them. At `target_accept: 0.99` (set in `config_hibayes.yaml`) it has none, and every check passes. The estimates were essentially unchanged.
* **Row check:** all 474 runs match one to one on model, scaffold, task and epoch, with the same score, censor flag and token count.
* **midas-eval accuracy fit:** the compared abilities converged (r-hat 1.010, at the threshold), but the between-model spread `sigma_theta` mixed poorly (r-hat 1.058, bulk ESS 45). With only 6 models that's a weakly identified scale. It doesn't move the abilities, but it is a midas-eval issue to fix, not a reason to trust the screen more.

Only 4 runs hit a limit in this synthetic set, so this run shows that the two packages agree, not what censoring changes. The censoring contrast needs a real log set with frequent limit stops (agentic tasks with tight token or time limits), still to be agreed with the HiBayES maintainers. The censor-versus-competing-risk contrast on synthetic data is in `../time_to_success/`.
