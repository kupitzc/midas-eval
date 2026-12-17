"""Binary rater agreement with a 50/50 (PABAK) baseline and a beta-binomial posterior.

Cohen's kappa divides by ``1 - p_e``, the agreement expected from each rater's own
marginal pass rate. When one rater passes (or fails) almost everything, ``p_e``
approaches ``p_o`` and kappa collapses toward 0, or is undefined when a rater has
no variance at all, even if the raters agree on nearly every item (the "kappa
paradox"; Feinstein and Cicchetti 1990). This module reports three things side by side:

* **Cohen's kappa**, unchanged, with ``None`` where it is undefined.
* **PABAK**, the prevalence- and bias-adjusted kappa of Byrt, Bishop and Carlin
  (1993): chance agreement is fixed at 50/50, so ``PABAK = 2 * p_o - 1``. The
  prevalence index and bias index are returned so the gap between kappa and
  PABAK can be explained rather than hidden.
* **A beta-binomial posterior** for the agreement rate: with a ``Beta(alpha, beta)``
  prior and ``k`` agreements out of ``n`` items, ``p_o | data ~ Beta(alpha + k,
  beta + n - k)``. Because PABAK is linear in ``p_o``, its credible interval and
  ``P(PABAK > 0)`` (agreement better than a coin flip) follow exactly. This keeps
  small-``n`` audits honest about how little ten items can say.

Pure Python plus NumPy; no SciPy or PyMC required.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "BinaryAgreement",
    "beta_cdf",
    "beta_ppf",
    "binary_agreement",
]


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``, the Beta(a, b) CDF."""
    if a <= 0 or b <= 0:
        raise ValueError("Beta shape parameters must be positive.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Beta(a, b) quantile by bisection on :func:`beta_cdf` (accurate to ~1e-12)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1].")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BinaryAgreement:
    """Agreement between two raters on the same binary items."""

    n: int
    agree: int
    both_pass: int
    both_fail: int
    a_only_pass: int
    b_only_pass: int
    p_o: float
    p_e: float
    cohen_kappa: float | None
    pabak: float
    prevalence_index: float
    bias_index: float
    prior_alpha: float
    prior_beta: float
    p_o_post_mean: float
    p_o_interval: tuple[float, float]
    pabak_post_mean: float
    pabak_interval: tuple[float, float]
    prob_pabak_positive: float
    interval_level: float

    @property
    def kappa_undefined(self) -> bool:
        return self.cohen_kappa is None

    def to_dict(self) -> dict:
        out = asdict(self)
        out["p_o_interval"] = list(self.p_o_interval)
        out["pabak_interval"] = list(self.pabak_interval)
        out["kappa_undefined"] = self.kappa_undefined
        return out


def binary_agreement(
    a: Sequence[int | bool],
    b: Sequence[int | bool],
    *,
    prior: tuple[float, float] = (1.0, 1.0),
    level: float = 0.95,
) -> BinaryAgreement:
    """Compare two raters' pass/fail labels on the same items.

    Parameters
    ----------
    a, b
        Equal-length sequences of 0/1 (or bool) labels, aligned item by item.
        Items one rater left unlabeled should be dropped before calling.
    prior
        ``(alpha, beta)`` of the Beta prior on the agreement rate ``p_o``.
        The default ``(1, 1)`` is uniform; ``(0.5, 0.5)`` is Jeffreys.
    level
        Central credible-interval mass.
    """
    xa = np.asarray(a, dtype=int)
    xb = np.asarray(b, dtype=int)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError("a and b must be 1-D sequences of equal length.")
    if xa.size == 0:
        raise ValueError("Need at least one item.")
    if not (np.isin(xa, (0, 1)).all() and np.isin(xb, (0, 1)).all()):
        raise ValueError("Labels must be 0/1.")
    alpha, beta = (float(v) for v in prior)
    if alpha <= 0 or beta <= 0:
        raise ValueError("Prior shape parameters must be positive.")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1).")

    n = int(xa.size)
    both_pass = int(((xa == 1) & (xb == 1)).sum())
    both_fail = int(((xa == 0) & (xb == 0)).sum())
    a_only = int(((xa == 1) & (xb == 0)).sum())
    b_only = int(((xa == 0) & (xb == 1)).sum())
    agree = both_pass + both_fail

    p_o = agree / n
    pa, pb = xa.mean(), xb.mean()
    p_e = float(pa * pb + (1.0 - pa) * (1.0 - pb))
    kappa = None if math.isclose(p_e, 1.0) else float((p_o - p_e) / (1.0 - p_e))

    a_post, b_post = alpha + agree, beta + (n - agree)
    tail = 0.5 * (1.0 - level)
    lo, hi = beta_ppf(tail, a_post, b_post), beta_ppf(1.0 - tail, a_post, b_post)
    mean = a_post / (a_post + b_post)

    return BinaryAgreement(
        n=n,
        agree=agree,
        both_pass=both_pass,
        both_fail=both_fail,
        a_only_pass=a_only,
        b_only_pass=b_only,
        p_o=float(p_o),
        p_e=p_e,
        cohen_kappa=kappa,
        pabak=float(2.0 * p_o - 1.0),
        prevalence_index=float((both_pass - both_fail) / n),
        bias_index=float((a_only - b_only) / n),
        prior_alpha=alpha,
        prior_beta=beta,
        p_o_post_mean=float(mean),
        p_o_interval=(float(lo), float(hi)),
        pabak_post_mean=float(2.0 * mean - 1.0),
        pabak_interval=(float(2.0 * lo - 1.0), float(2.0 * hi - 1.0)),
        prob_pabak_positive=float(1.0 - beta_cdf(0.5, a_post, b_post)),
        interval_level=float(level),
    )
