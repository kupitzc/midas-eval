"""Public PyMC 6 + `nutpie` Wiener First-Passage-Time (WienerFPT) prototype & UQ Cell Compressor.

Provides a summed-likelihood `pm.Potential` prototype for hierarchical Drift Diffusion Modeling
(DDM / WDM) in PyMC 6—combining a low-allocation fused Numba Navarro-Fuss kernel (avoiding
trial-by-series intermediate tensors), analytical derivatives of the implemented series, and
Colin Kupitz's `UQmat`/`UQindex` unique design-cell compression.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from midas_eval.models.fast_wiener_op import WienerUQLogpOp


@dataclass(frozen=True)
class CompressedWienerDesign:
    """Result of compressing trial-level choice/RT data into unique `UQmat` design cells."""

    uq_table: pd.DataFrame
    uq_index: np.ndarray
    rt_obs: np.ndarray
    resp_upper: np.ndarray
    min_rt_uq: np.ndarray
    n_trials: int
    n_uq: int

    @property
    def compression_ratio(self) -> float:
        return float(self.n_trials) / max(float(self.n_uq), 1.0)


def compress_wiener_design(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    rt_col: str = "rt",
    response_col: str = "response_upper",
) -> CompressedWienerDesign:
    """Compress trial-level choice/RT records into `NUQ` unique factor combinations (`UQmat`).

    Every linear predictor and parameter transform (`alpha`, `beta`, `tau`, `delta`) is
    evaluated only `NUQ` times instead of `NTotal` times, while exact per-cell minimum RT
    floors (`min_rt_uq`) are computed automatically for smooth non-decision time bounding.
    """
    cols = list(factor_cols)
    missing = set(cols + [rt_col, response_col]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for Wiener compression: {sorted(missing)}")

    work = df.reset_index(drop=True)
    uq_table = work[cols].drop_duplicates().reset_index(drop=True)
    uq_table["uq_id"] = np.arange(len(uq_table), dtype=int)

    merged = work[cols + [rt_col, response_col]].merge(uq_table, on=cols, how="left")
    uq_index = merged["uq_id"].to_numpy(dtype=np.int64)
    rt_obs = merged[rt_col].to_numpy(dtype=np.float64)
    resp_upper = merged[response_col].to_numpy(dtype=bool)
    min_rt_uq = merged.groupby("uq_id", sort=True)[rt_col].min().to_numpy(dtype=np.float64)

    if np.any(rt_obs <= 0.0) or not np.all(np.isfinite(rt_obs)):
        raise ValueError("All reaction times in `rt_col` must be strictly positive and finite.")

    return CompressedWienerDesign(
        uq_table=uq_table,
        uq_index=uq_index,
        rt_obs=rt_obs,
        resp_upper=resp_upper,
        min_rt_uq=min_rt_uq,
        n_trials=len(work),
        n_uq=len(uq_table),
    )


def add_wiener_fpt_likelihood(
    name: str,
    *,
    alpha_uq,
    beta_uq,
    tau_uq,
    delta_uq,
    design: CompressedWienerDesign,
    k_small: int = 4,
    k_large: int = 6,
    lapse_prob: float = 0.0,
    lapse_rt_max: float = 10.0,
):
    """Attach a fused Numba Navarro-Fuss Wiener FPT likelihood to the active PyMC 6 model.

    Example
    -------
    >>> uq = compress_wiener_design(df, ["participant", "condition"])
    >>> with pm.Model():
    ...     alpha_uq = pt.exp(mu_a + u_a[p_idx])
    ...     beta_uq = pm.math.sigmoid(eta_b)
    ...     tau_uq = 0.04 + (0.97 * uq.min_rt_uq - 0.04) * pm.math.sigmoid(eta_t)
    ...     delta_uq = stim_sign * delta_sig + advice_sign * lambda_adv
    ...     add_wiener_fpt_likelihood(
    ...         "wiener_lik", alpha_uq=alpha_uq, beta_uq=beta_uq,
    ...         tau_uq=tau_uq, delta_uq=delta_uq, design=uq
    ...     )
    ...     idata = pm.sample(nuts_sampler="nutpie")
    """
    import pymc as pm

    op = WienerUQLogpOp(
        k_small=k_small,
        k_large=k_large,
        lapse_prob=lapse_prob,
        lapse_rt_max=lapse_rt_max,
    )
    return pm.Potential(
        name,
        op(
            alpha_uq,
            beta_uq,
            tau_uq,
            delta_uq,
            design.rt_obs,
            design.resp_upper,
            design.uq_index,
        ),
    )
