import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import norm
from numpyro import handlers
from numpyro.infer import Predictive
from scipy import stats

from hibayes_midas.models import (
    censored_lognormal_compute,
    crossed_irt_binomial,
    cumulative_incidence,
    joint_accuracy_censored_compute,
    time_to_success_lognormal,
)

RNG = jax.random.PRNGKey(0)


def _base(n=40, n_model=4, n_task=10, seed=0):
    r = np.random.default_rng(seed)
    return {
        "model_index": jnp.asarray(r.integers(0, n_model, n)),
        "task_index": jnp.asarray(r.integers(0, n_task, n)),
        "num_model": n_model,
        "num_task": n_task,
    }


def _prior(model, feats, sites):
    draws = Predictive(model, num_samples=7)(RNG, feats)
    for s in sites:
        assert s in draws, s
    return draws


def test_crossed_irt_prior_shapes_with_condition_and_family():
    f = _base()
    f["scaffold_index"] = jnp.asarray(np.arange(40) % 3)
    f["num_scaffold"] = 3
    task = np.asarray(f["task_index"])
    f["task_family_index"] = jnp.asarray(task % 2)  # nested: family = task parity
    f["num_task_family"] = 2
    f["obs"] = None
    m = crossed_irt_binomial(item_group_factor="task_family", condition_factor="scaffold")
    d = _prior(m, f, ["obs", "model_effects", "task_effects", "scaffold_effects", "task_family_effects"])
    assert d["scaffold_effects"].shape == (7, 3)
    assert np.all(np.asarray(d["scaffold_effects"][:, 0]) == 0)  # reference level pinned


def test_crossed_irt_rejects_non_nested_family():
    f = _base(n=4, n_task=2)
    f["task_index"] = jnp.asarray([0, 0, 1, 1])
    f["task_family_index"] = jnp.asarray([0, 1, 1, 1])  # task 0 in two families
    f["num_task_family"] = 2
    f["obs"] = jnp.ones(4)
    with pytest.raises(ValueError, match="nest"):
        handlers.seed(crossed_irt_binomial(item_group_factor="task_family"), 0)(f)


def _tte(n=40, competing=False):
    f = _base(n)
    r = np.random.default_rng(1)
    f["obs"] = jnp.asarray(r.lognormal(10, 1, n).astype(np.float32))
    f["censored"] = jnp.asarray((r.random(n) < 0.3).astype(np.int32))
    if competing:
        f["give_up"] = jnp.asarray(((r.random(n) < 0.2) & (np.asarray(f["censored"]) == 1)).astype(np.int32))
    f["log_time_center"], f["log_time_scale"] = 10.0, 1.0
    return f


def test_time_to_success_prior_and_budget_dims():
    f = _tte(competing=True)
    m = time_to_success_lognormal(competing=True, budgets=[1e4, 5e4])
    d = _prior(m, {**f, "obs": None}, ["obs", "give_up_obs", "p_success_by_budget", "median_success_time"])
    assert d["p_success_by_budget"].shape == (7, 4, 2)
    coords, dims = m.coords_and_dims({"model": list("abcd")}, {})
    assert dims["p_success_by_budget"] == ["model", "budget"] and coords["budget"] == [1e4, 5e4]


def test_competing_requires_give_up_feature():
    with pytest.raises(ValueError, match="give_up"):
        handlers.seed(time_to_success_lognormal(competing=True), 0)(_tte())


def test_censored_likelihood_is_exact():
    """obs log-likelihood = log pdf for events + log survival for censored rows."""
    f = _tte()
    m = censored_lognormal_compute()
    params = {"alpha": 0.3, "sigma": 0.7, "sigma_model": 0.5, "z_model": jnp.array([0.1, -0.2, 0.4, 0.0]),
              "sigma_task": 0.4, "z_task": jnp.linspace(-1, 1, 10)}
    tr = handlers.trace(handlers.substitute(handlers.seed(m, 0), params)).get_trace(f)
    got = float(tr["obs"]["fn"].log_prob(tr["obs"]["value"]).sum())

    mu = 0.3 + 0.5 * params["z_model"][f["model_index"]] + 0.4 * params["z_task"][f["task_index"]]
    loc, sd = 10.0 + mu, 0.7
    y = np.log(np.asarray(f["obs"]))
    cens = np.asarray(f["censored"]).astype(bool)
    want = np.where(cens, stats.norm.logsf(y, loc, sd), stats.norm.logpdf(y, loc, sd) - y).sum()
    assert got == pytest.approx(float(want), rel=1e-4)


def test_joint_model_prior_mode_and_mask():
    f = _base()
    r = np.random.default_rng(2)
    f.update(
        obs=None,
        compute_obs=jnp.asarray(r.lognormal(9, 1, 40).astype(np.float32)),
        compute_censored=jnp.zeros(40, dtype=jnp.int32),
        compute_mask=jnp.asarray(r.random(40) > 0.2),
        compute_log_center=9.0,
        compute_log_scale=1.0,
    )
    d = _prior(joint_accuracy_censored_compute(), f, ["obs", "compute_obs", "ability_compute_corr"])
    assert np.all(np.abs(np.asarray(d["ability_compute_corr"])) <= 1)


def test_cumulative_incidence_net_and_competing():
    lb, ls, ss = jnp.log(5e4), jnp.array([10.5]), jnp.array([0.8])
    assert float(cumulative_incidence(lb, ls, ss)[0]) == pytest.approx(float(norm.cdf((lb - 10.5) / 0.8)))
    lg, sg = jnp.array([11.0]), jnp.array([0.5])
    r = np.random.default_rng(0)
    ts = r.normal(10.5, 0.8, 400_000)
    tg = r.normal(11.0, 0.5, 400_000)
    mc = np.mean((ts <= float(lb)) & (ts < tg))
    assert float(cumulative_incidence(lb[None], ls, ss, lg, sg)[0]) == pytest.approx(mc, abs=3e-3)
    # budget far below support -> ~0
    assert float(cumulative_incidence(jnp.log(1.0)[None], ls, ss, lg, sg)[0]) < 1e-6


def test_censored_tail_is_stable():
    """Far in the tail the censored log-likelihood matches scipy and keeps a gradient."""
    from hibayes_midas.models import RightCensoredLogNormal

    z = 8.0
    value = jnp.exp(jnp.array([z]))

    def lp(loc):
        return RightCensoredLogNormal(loc, 1.0, jnp.array([True])).log_prob(value).sum()

    assert float(lp(0.0)) == pytest.approx(float(stats.norm.logsf(z)), rel=1e-5)
    assert abs(float(jax.grad(lp)(0.0))) > 1.0


@pytest.mark.parametrize("sd_g", [0.5, 0.05, 0.01])
def test_cumulative_incidence_bounded_and_monotone(sd_g):
    """Equal locations: P(success before give-up) can never exceed 1/2-ish ceilings or fall with budget."""
    budgets = jnp.linspace(8.0, 14.0, 61)
    loc, sd_s = jnp.array(11.0), jnp.array(0.6)
    p = np.asarray(cumulative_incidence(budgets, loc, sd_s, jnp.array(11.0), jnp.array(sd_g)))
    ceiling = 0.5  # P(T_s < T_g) for equal medians, independent normals
    assert p.max() <= ceiling + 2e-3
    assert np.all(np.diff(p) >= -1e-6)
    r = np.random.default_rng(1)
    ts, tg = r.normal(11.0, 0.6, 400_000), r.normal(11.0, sd_g, 400_000)
    for b in (10.5, 11.0, 12.0):
        mc = np.mean((ts <= b) & (ts < tg))
        got = float(cumulative_incidence(jnp.array(b), loc, sd_s, jnp.array(11.0), jnp.array(sd_g)))
        assert got == pytest.approx(mc, abs=4e-3)


def test_cumulative_incidence_fuzz_monotone_and_accurate():
    """Random location/spread pairs, including very narrow success times."""
    from scipy import integrate

    r = np.random.default_rng(0)
    for _ in range(150):
        ls, lg = r.normal(11, 1.5, 2)
        ss, sg = np.exp(r.uniform(np.log(0.005), np.log(3), 2))
        b = jnp.linspace(min(ls, lg) - 6, max(ls, lg) + 6, 200)
        p = np.asarray(cumulative_incidence(b, jnp.array(ls), jnp.array(ss), jnp.array(lg), jnp.array(sg)))
        assert np.diff(p).min() >= -1e-5
        budget = float(r.uniform(min(ls, lg) - 2, max(ls, lg) + 2))
        pts = [x for x in sorted({ls, lg, ls - 3 * ss, ls + 3 * ss, lg - 3 * sg, lg + 3 * sg}) if x < budget]
        exact = integrate.quad(
            lambda u, ls=ls, ss=ss, lg=lg, sg=sg: stats.norm.pdf(u, ls, ss) * stats.norm.sf(u, lg, sg),
            ls - 12 * ss, budget, points=pts or None, limit=500,
        )[0]
        got = float(cumulative_incidence(jnp.array(budget), jnp.array(ls), jnp.array(ss), jnp.array(lg), jnp.array(sg)))
        assert got == pytest.approx(exact, abs=1e-4)


def test_give_up_task_effects_enter_the_budget_probability():
    """With give_up_factors [model, task], p_success_by_budget uses the mean task give-up effect."""
    f = _tte(competing=True)
    m = time_to_success_lognormal(budgets=[3e4], competing=True, give_up_factors=["model", "task"])
    base = {"alpha": 0.0, "sigma": 0.5, "sigma_model": 0.5, "z_model": jnp.zeros(4),
            "sigma_task": 0.5, "z_task": jnp.zeros(10), "alpha_give_up": 0.0, "sigma_give_up": 0.5,
            "sigma_give_up_model": 0.5, "z_give_up_model": jnp.zeros(4), "sigma_give_up_task": 1.0}

    def p(z_task_g):
        params = {**base, "z_give_up_task": z_task_g}
        tr = handlers.trace(handlers.substitute(handlers.seed(m, 0), params)).get_trace(f)
        return np.asarray(tr["p_success_by_budget"]["value"])[:, 0]

    zero = p(jnp.zeros(10))
    early = p(jnp.full(10, -2.0))  # every task gives up much earlier on average
    assert np.all(early < zero - 0.05)
