"""Agreement between two binary judges that stays meaningful when one judge passes nearly everything.

Cohen's kappa corrects observed agreement for chance agreement computed from
the two judges' marginal pass rates. When one judge passes almost every item,
chance agreement approaches observed agreement and kappa collapses towards 0
even if the judges agree on 95% of items (the "kappa paradox"; Feinstein &
Cicchetti, 1990). Byrt, Bishop & Carlin (1993) proposed reporting

* PABAK = 2 * p_o - 1  (prevalence- and bias-adjusted kappa), alongside
* the prevalence index  |p_11 - p_00|  and the bias index  |p_10 - p_01|,

so a reader can see *why* kappa and raw agreement disagree.

Uncertainty: the number of agreeing items is Binomial(n, p_o). With a
Beta(a, b) prior, p_o | data ~ Beta(a + agree, b + n - agree), and PABAK is a
linear map of p_o, so its posterior interval is exact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class JudgeAgreement:
    n: int
    n_agree: int
    observed_agreement: float
    cohen_kappa: float
    pabak: float
    pabak_lower: float
    pabak_upper: float
    agreement_lower: float
    agreement_upper: float
    prevalence_index: float
    bias_index: float
    pass_rate_a: float
    pass_rate_b: float
    interval: float

    def as_dict(self) -> dict:
        return asdict(self)


def judge_agreement(
    a: np.ndarray,
    b: np.ndarray,
    *,
    prior: tuple[float, float] = (1.0, 1.0),
    interval: float = 0.9,
) -> JudgeAgreement:
    """Agreement summary for paired binary verdicts ``a`` and ``b`` (0/1 or bool).

    Rows where either verdict is missing are dropped. The interval treats each
    pair as an independent agree/disagree trial (Beta-binomial). Repeated
    attempts at one task are not independent; for those, compare per task or
    read the interval as optimistic.
    """
    if len(prior) != 2 or not all(np.isfinite(x) and x > 0 for x in prior):
        raise ValueError("prior must be two positive, finite Beta parameters")
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("judge verdict arrays must have the same length")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if not np.all(np.isin(a, (0.0, 1.0))) or not np.all(np.isin(b, (0.0, 1.0))):
        raise ValueError("judge verdicts must be binary (0/1)")
    n = int(a.size)
    if n == 0:
        raise ValueError("no paired verdicts to compare")
    if not (0.0 < interval < 1.0):
        raise ValueError("interval must be in (0, 1)")

    p11 = float(np.mean((a == 1) & (b == 1)))
    p00 = float(np.mean((a == 0) & (b == 0)))
    p10 = float(np.mean((a == 1) & (b == 0)))
    p01 = float(np.mean((a == 0) & (b == 1)))
    p_o = p11 + p00
    pa, pb = float(a.mean()), float(b.mean())
    p_e = pa * pb + (1 - pa) * (1 - pb)
    # kappa is undefined when chance agreement is 1 (both judges constant and equal)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")

    n_agree = int(np.sum(a == b))
    alpha, beta = prior[0] + n_agree, prior[1] + n - n_agree
    tail = (1 - interval) / 2
    lo, hi = stats.beta.ppf([tail, 1 - tail], alpha, beta)

    return JudgeAgreement(
        n=n,
        n_agree=n_agree,
        observed_agreement=p_o,
        cohen_kappa=float(kappa),
        pabak=2 * p_o - 1,
        pabak_lower=float(2 * lo - 1),
        pabak_upper=float(2 * hi - 1),
        agreement_lower=float(lo),
        agreement_upper=float(hi),
        prevalence_index=abs(p11 - p00),
        bias_index=abs(p10 - p01),
        pass_rate_a=pa,
        pass_rate_b=pb,
        interval=interval,
    )
