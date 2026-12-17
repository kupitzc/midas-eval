import pytest

from midas_eval.agreement import beta_cdf, beta_ppf, binary_agreement


def test_beta_cdf_closed_forms():
    assert beta_cdf(0.3, 1.0, 1.0) == pytest.approx(0.3, abs=1e-12)
    assert beta_cdf(0.4, 3.0, 1.0) == pytest.approx(0.4**3, abs=1e-12)
    assert beta_cdf(0.4, 1.0, 3.0) == pytest.approx(1 - 0.6**3, abs=1e-12)
    assert beta_cdf(0.5, 7.0, 7.0) == pytest.approx(0.5, abs=1e-12)
    # Reflection identity I_x(a, b) = 1 - I_{1-x}(b, a).
    assert beta_cdf(0.27, 15.0, 4.0) + beta_cdf(0.73, 4.0, 15.0) == pytest.approx(1.0, abs=1e-12)


def test_beta_ppf_inverts_cdf():
    assert beta_ppf(0.9, 3.0, 1.0) == pytest.approx(0.9 ** (1 / 3), abs=1e-10)
    for a, b, q in [(18.0, 4.0, 0.025), (18.0, 4.0, 0.975), (0.5, 0.5, 0.2)]:
        assert beta_cdf(beta_ppf(q, a, b), a, b) == pytest.approx(q, abs=1e-10)


def test_kappa_and_pabak_match_hand_values():
    a = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
    b = [1, 1, 0, 0, 0, 1, 1, 0, 0, 0]
    res = binary_agreement(a, b)
    assert res.agree == 5 and res.p_o == pytest.approx(0.5)
    assert res.p_e == pytest.approx(0.42)
    assert res.cohen_kappa == pytest.approx(0.08 / 0.58)
    assert res.pabak == pytest.approx(0.0)
    assert res.bias_index == pytest.approx(0.5)


def test_kappa_paradox_constant_rater():
    # One rater passes everything: kappa is undefined or zero, PABAK still reports agreement.
    a = [1] * 17 + [0] * 3
    b = [1] * 20
    res = binary_agreement(a, b)
    assert res.cohen_kappa == pytest.approx(0.0)
    assert res.pabak == pytest.approx(0.7)
    both = binary_agreement([1] * 8, [1] * 8)
    assert both.kappa_undefined
    assert both.pabak == pytest.approx(1.0)


def test_beta_binomial_posterior():
    res = binary_agreement([1] * 9 + [0], [1] * 10)  # 9 of 10 agree
    # Uniform prior -> Beta(10, 2).
    assert res.p_o_post_mean == pytest.approx(10 / 12)
    lo, hi = res.p_o_interval
    assert beta_cdf(lo, 10, 2) == pytest.approx(0.025, abs=1e-9)
    assert beta_cdf(hi, 10, 2) == pytest.approx(0.975, abs=1e-9)
    assert res.pabak_interval == pytest.approx((2 * lo - 1, 2 * hi - 1))
    # I_0.5(10, 2) = P(Binomial(11, 0.5) >= 10) = 12 / 2048.
    assert res.prob_pabak_positive == pytest.approx(1.0 - 12 / 2048, abs=1e-12)


def test_input_validation():
    with pytest.raises(ValueError):
        binary_agreement([1, 0], [1])
    with pytest.raises(ValueError):
        binary_agreement([2, 0], [1, 0])
    with pytest.raises(ValueError):
        binary_agreement([1], [1], prior=(0.0, 1.0))
