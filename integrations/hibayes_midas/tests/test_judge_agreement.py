import numpy as np
import pytest

from hibayes_midas.judge_agreement import judge_agreement


def test_kappa_paradox_pabak_stays_high():
    # judge a passes everything; b fails 5 of 100. Agreement 95%, kappa 0.
    a = np.ones(100)
    b = np.r_[np.ones(95), np.zeros(5)]
    res = judge_agreement(a, b)
    assert res.observed_agreement == pytest.approx(0.95)
    assert res.cohen_kappa == pytest.approx(0.0, abs=1e-12)
    assert res.pabak == pytest.approx(0.90)
    assert res.pabak_lower < 0.90 < res.pabak_upper
    assert res.prevalence_index == pytest.approx(0.95)
    assert res.bias_index == pytest.approx(0.05)


def test_interval_is_beta_binomial():
    from scipy import stats

    a = np.r_[np.ones(30), np.zeros(20)]
    b = np.r_[np.ones(25), np.zeros(25)]
    res = judge_agreement(a, b, prior=(1, 1), interval=0.9)
    lo, hi = stats.beta.ppf([0.05, 0.95], 1 + res.n_agree, 1 + res.n - res.n_agree)
    assert res.pabak_lower == pytest.approx(2 * lo - 1)
    assert res.pabak_upper == pytest.approx(2 * hi - 1)


def test_missing_dropped_and_validation():
    res = judge_agreement(np.array([1, 0, np.nan]), np.array([1, 0, 1]))
    assert res.n == 2 and res.observed_agreement == 1.0
    with pytest.raises(ValueError):
        judge_agreement(np.array([0, 2]), np.array([0, 1]))
    with pytest.raises(ValueError):
        judge_agreement(np.array([]), np.array([]))


def test_prior_must_be_positive():
    with pytest.raises(ValueError, match="prior"):
        judge_agreement(np.array([1, 0]), np.array([1, 0]), prior=(1.0, 0.0))
