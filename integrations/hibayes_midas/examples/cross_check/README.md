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
    integrations/hibayes_midas/examples/cross_check/out_midas --tier quick

# 4. compare (hibayes-midas env)
python compare.py out out_midas
```

## First result (synthetic logs, 2026-12-18)

Setup: 6 models × 30 tasks, 2 scaffolds, 2 epochs, 474 runs after dropping errors.

| Quantity | HiBayES + plugin (NumPyro) | midas-eval (PyMC + nutpie) | Agreement |
|---|---|---|---|
| Per-model ability, centred (crossed IRT) | `crossed_irt_binomial` | `agent_midas`, accuracy only | Spearman ρ = 1.000, max \|diff\| = 0.014 logits |
| Per-model compute level, centred log (joint, censored) | `joint_accuracy_censored_compute` | `agent_midas`, joint | max \|diff\| = 0.004 |

Diagnostics:
* HiBayES crossed fit: all checks passed.
* HiBayES joint fit: r-hat, ESS and connectedness passed, with 1 divergence in 8,000 draws. That's a small-group funnel (6 models feeding a 2×2 trait correlation). Not tuned away; flagged.

This synthetic set has only 5 limit-censored runs, so the censoring contrast is small here. The contrast the cross-check exists to show needs a real log set with frequent limit stops: agentic tasks with tight token or time limits. The log set is to be agreed with the HiBayES maintainers.

Agreement criteria are fixed in `compare.py` before any real-log run.
