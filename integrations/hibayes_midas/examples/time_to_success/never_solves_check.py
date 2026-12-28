"""Simulation behind the never-solves share (Harry Coppock's review point 1).

A share of model x task pairs can never be solved; every other run has a
log-normal success time. Runs stop at a shared token limit. We fit
time_to_success_lognormal with and without never_solves and compare average
success across tasks at the limit and at 10x the limit with the truth.

Run:  python never_solves_check.py   (about a minute or two on CPU)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer import MCMC, NUTS

from hibayes_midas.models import time_to_success_lognormal

SEED, M, T, EPOCHS = 0, 6, 30, 3
P_UNSOLVABLE, LIMIT = 0.3, 2e5


def simulate(rng):
    speed = rng.normal(0, 0.5, M)
    length = rng.normal(0, 0.8, T)
    unsolvable = rng.random((M, T)) < P_UNSOLVABLE
    rows = []
    for m in range(M):
        for t in range(T):
            for _ in range(EPOCHS):
                ts = np.exp(np.log(1e5) + speed[m] + length[t] + 0.8 * rng.standard_normal())
                if unsolvable[m, t] or ts > LIMIT:
                    rows.append((m, t, LIMIT, 1))
                else:
                    rows.append((m, t, ts, 0))
    return speed, length, unsolvable, np.array(rows)


def truth(speed, length, unsolvable, budget, rng, n=20000):
    out = np.zeros(M)
    for m in range(M):
        z = rng.standard_normal((T, n))
        ts = np.exp(np.log(1e5) + speed[m] + length[:, None] + 0.8 * z)
        p_task = np.where(unsolvable[m], 0.0, (ts <= budget).mean(axis=1))
        out[m] = p_task.mean()
    return out


def main():
    rng = np.random.default_rng(SEED)
    speed, length, unsolvable, rows = simulate(rng)
    y = rows[:, 2].astype(np.float32)
    feats = {
        "obs": jnp.asarray(y),
        "censored": jnp.asarray(rows[:, 3].astype(np.int32)),
        "model_index": jnp.asarray(rows[:, 0].astype(np.int32)),
        "task_index": jnp.asarray(rows[:, 1].astype(np.int32)),
        "num_model": M,
        "num_task": T,
        "log_time_center": float(np.log(y).mean()),
        "log_time_scale": float(np.log(y).std()),
    }
    budgets = [LIMIT, 10 * LIMIT]
    true = {b: truth(speed, length, unsolvable, b, np.random.default_rng(1)) for b in budgets}
    print(f"runs {len(rows)}, limit stops {rows[:, 3].mean():.0%}, unsolvable pairs {unsolvable.mean():.0%}")
    for flag in (False, True):
        m = time_to_success_lognormal(budgets=budgets, never_solves=flag)
        mcmc = MCMC(NUTS(m, target_accept_prob=0.9), num_warmup=800, num_samples=800, num_chains=2,
                    chain_method="sequential", progress_bar=False)
        mcmc.run(jax.random.PRNGKey(SEED), feats)
        p = np.asarray(mcmc.get_samples()["p_success_by_budget"])  # draws x model x budget
        avg = p.mean(axis=1)  # average over models too, for one headline number
        for k, b in enumerate(budgets):
            lo, hi = np.quantile(avg[:, k], [0.05, 0.95])
            print(
                f"never_solves={flag!s:5}  budget {b:>9,.0f}: posterior mean {avg[:, k].mean():.2f} "
                f"(90% credible {lo:.2f}-{hi:.2f}), truth {true[b].mean():.2f}"
            )


if __name__ == "__main__":
    main()
