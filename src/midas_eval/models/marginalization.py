"""Exact sufficient-statistic compression and scalar random-intercept marginalization (v0.3).

Implements mathematically verified speedups for hierarchical MIDAS models while keeping
the statistical model (priors and likelihood) unchanged:

1. Exact uncensored Normal/LogNormal sufficient-statistic compression within identical
   predictor cells: ``(n, mean_z, sse_z, sum_z)`` in log-space, keeping right-censored
   rows separate.
2. Exact closed-form Sherman-Morrison marginalization for conditionally independent
   Gaussian random intercepts ``b_g ~ Normal(0, sigma_b)`` in uncensored log-duration
   models (supporting both constant and varying within-group predictors, plus exact
   analytical conditional posterior recovery of ``b_g``).
3. Gauss-Hermite quadrature marginalization for conditionally independent scalar random
   intercepts in Bernoulli, Binomial, and right-censored LogNormal likelihoods, paired
   with a high-precision numerical audit helper comparing ``15``, ``31``, and ``63``
   nodes against ``scipy.integrate.quad`` and reporting quadrature effective sample size.

Scope note:
    Scalar 1D marginalization applies strictly to **conditionally independent** scalar
    random intercepts (e.g., high-cardinality task/study/restaurant intercepts once
    low-cardinality entity effects and fixed slopes are conditioned on). Correlated
    vector random effects or simultaneously marginalized crossed effects do not factorize
    into independent 1D integrals and are intentionally outside this primitive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import integrate, special

_LOG_2PI = float(np.log(2.0 * np.pi))
_LOG_SQRT_PI = float(0.5 * np.log(np.pi))
_SQRT_2 = float(np.sqrt(2.0))


@dataclass(frozen=True)
class CompressedNormalCells:
    """Lossless sufficient statistics for uncensored log-space Normal/LogNormal cells."""

    n_rows: int
    n_cells: int
    cell_n: np.ndarray  # int64, shape (C,)
    cell_mean_z: np.ndarray  # float64, shape (C,)
    cell_sse_z: np.ndarray  # float64, shape (C,)
    cell_sum_z: np.ndarray  # float64, shape (C,)
    representative_idx: np.ndarray  # int64 indices into input uncensored array, shape (C,)

    @property
    def compression_ratio(self) -> float:
        return float(self.n_rows / max(self.n_cells, 1))


def compress_uncensored_lognormal_cells(
    z_uncensored: np.ndarray,
    group_keys: dict[str, np.ndarray],
    x_cov: np.ndarray | None = None,
) -> CompressedNormalCells:
    """Compress uncensored log-observations ``z = log(y)`` by bitwise-identical predictor cells.

    Only rows with identical ``group_keys`` AND bitwise-identical rows of ``x_cov`` (when
    provided) are merged. Within each cell ``c``:
        ``sum_{i in c} (z_i - mu_c)^2 == cell_sse_z[c] + cell_n[c] * (cell_mean_z[c] - mu_c)^2``
    so the log-likelihood and all gradients with respect to ``mu_c`` and ``sigma`` are
    algebraically identical to the row-level likelihood.
    """
    z = np.asarray(z_uncensored, dtype=np.float64)
    if z.ndim != 1 or not np.all(np.isfinite(z)):
        raise ValueError("z_uncensored must be a finite 1D float array.")
    n_rows = len(z)
    if n_rows == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return CompressedNormalCells(0, 0, empty_i, empty_f, empty_f, empty_f, empty_i)

    cols: dict[str, np.ndarray] = {}
    key_names: list[str] = []
    for name, arr in group_keys.items():
        v = np.asarray(arr)
        if v.ndim != 1 or len(v) != n_rows:
            raise ValueError(f"group_keys[{name!r}] must have shape ({n_rows},); got {v.shape}.")
        cols[f"__k_{name}"] = v
        key_names.append(f"__k_{name}")

    if x_cov is not None:
        X = np.asarray(x_cov, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != n_rows or not np.all(np.isfinite(X)):
            raise ValueError(f"x_cov must be finite with shape ({n_rows}, P); got {X.shape}.")
        for j in range(X.shape[1]):
            cname = f"__x_{j}"
            # Normalize -0.0 to +0.0 so bitwise equality treats signed zeros identically
            col = np.where(X[:, j] == 0.0, 0.0, X[:, j])
            cols[cname] = col
            key_names.append(cname)

    cols["__z"] = z
    cols["__row"] = np.arange(n_rows, dtype=np.int64)
    df = pd.DataFrame(cols)

    if not key_names:
        mean_z = float(np.mean(z))
        sse_z = float(np.sum((z - mean_z) ** 2))
        sum_z = float(np.sum(z))
        return CompressedNormalCells(
            n_rows=n_rows,
            n_cells=1,
            cell_n=np.array([n_rows], dtype=np.int64),
            cell_mean_z=np.array([mean_z], dtype=np.float64),
            cell_sse_z=np.array([sse_z], dtype=np.float64),
            cell_sum_z=np.array([sum_z], dtype=np.float64),
            representative_idx=np.array([0], dtype=np.int64),
        )

    grouped = df.groupby(key_names, sort=False, observed=True)
    cell_id = grouped.ngroup().to_numpy(dtype=np.int64)
    n_cells = int(cell_id.max()) + 1

    cell_n = np.bincount(cell_id, minlength=n_cells).astype(np.int64)
    cell_sum_z = np.bincount(cell_id, weights=z, minlength=n_cells).astype(np.float64)
    cell_mean_z = cell_sum_z / cell_n
    # Centered sum of squares avoids catastrophic cancellation
    z_centered = z - cell_mean_z[cell_id]
    cell_sse_z = np.bincount(cell_id, weights=z_centered * z_centered, minlength=n_cells).astype(np.float64)

    # First occurrence index of each cell in original array order
    rep_idx = np.empty(n_cells, dtype=np.int64)
    rep_idx.fill(-1)
    # Reverse iteration assigns the earliest index for each cell_id in O(n_rows)
    rep_idx[cell_id[::-1]] = np.arange(n_rows - 1, -1, -1, dtype=np.int64)

    return CompressedNormalCells(
        n_rows=n_rows,
        n_cells=n_cells,
        cell_n=cell_n,
        cell_mean_z=cell_mean_z,
        cell_sse_z=cell_sse_z,
        cell_sum_z=cell_sum_z,
        representative_idx=rep_idx,
    )


def compressed_normal_logp_numpy(
    mu_cell: np.ndarray,
    sigma: float,
    cells: CompressedNormalCells,
    *,
    include_log_jacobian: bool = False,
) -> float:
    """Exact NumPy log-likelihood for compressed uncensored Normal/LogNormal cells."""
    if cells.n_cells == 0:
        return 0.0
    mu = np.asarray(mu_cell, dtype=np.float64)
    if mu.shape != (cells.n_cells,):
        raise ValueError(f"mu_cell shape {mu.shape} != ({cells.n_cells},).")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be finite and > 0; got {sigma}.")
    n = cells.cell_n.astype(np.float64)
    quad = cells.cell_sse_z + n * (cells.cell_mean_z - mu) ** 2
    ll = -0.5 * n * _LOG_2PI - n * np.log(sigma) - 0.5 * quad / (sigma * sigma)
    if include_log_jacobian:
        ll = ll - cells.cell_sum_z
    return float(np.sum(ll))


def compressed_normal_logp_pytensor(
    mu_cell,
    sigma,
    cells: CompressedNormalCells,
    *,
    include_log_jacobian: bool = False,
):
    """Exact PyTensor scalar log-likelihood for compressed uncensored Normal/LogNormal cells."""
    import pytensor.tensor as pt

    if cells.n_cells == 0:
        return pt.as_tensor_variable(0.0, dtype="float64")
    n = pt.as_tensor_variable(cells.cell_n.astype(np.float64))
    mean_z = pt.as_tensor_variable(cells.cell_mean_z)
    sse_z = pt.as_tensor_variable(cells.cell_sse_z)
    quad = sse_z + n * pt.square(mean_z - mu_cell)
    ll = -0.5 * n * _LOG_2PI - n * pt.log(sigma) - 0.5 * quad / pt.square(sigma)
    if include_log_jacobian:
        ll = ll - pt.as_tensor_variable(cells.cell_sum_z)
    return pt.sum(ll)


def gaussian_intercept_marginal_logp_numpy(
    z_obs: np.ndarray,
    mu_obs: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b: float,
    sigma_eps: float,
    *,
    cell_n: np.ndarray | None = None,
    cell_sse: np.ndarray | None = None,
    cell_sum_z: np.ndarray | None = None,
    include_log_jacobian: bool = False,
) -> float:
    """Exact Sherman-Morrison marginal log-likelihood integrating out ``b_g ~ N(0, sigma_b^2)``.

    Supports both row-level inputs (``cell_n=None``, ``cell_sse=None``) and pre-compressed
    sufficient-statistic cell inputs (``z_obs = cell_mean_z``, ``cell_n``, ``cell_sse``),
    including when ``mu_obs`` varies across observations/cells inside the same group ``g``.
    """
    z = np.asarray(z_obs, dtype=np.float64)
    mu = np.asarray(mu_obs, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    if z.shape != mu.shape or z.shape != g.shape or z.ndim != 1:
        raise ValueError("z_obs, mu_obs, and group_idx must be 1D arrays of matching length.")
    if len(z) == 0:
        return 0.0
    if not np.isfinite(sigma_b) or sigma_b < 0.0 or not np.isfinite(sigma_eps) or sigma_eps <= 0.0:
        raise ValueError("Require finite sigma_b >= 0 and sigma_eps > 0.")

    w = np.ones(len(z), dtype=np.float64) if cell_n is None else np.asarray(cell_n, dtype=np.float64)
    sse_c = np.zeros(len(z), dtype=np.float64) if cell_sse is None else np.asarray(cell_sse, dtype=np.float64)

    n_g = np.bincount(g, weights=w, minlength=n_groups).astype(np.float64)
    active = n_g > 0.0
    d = z - mu
    r_sum_g = np.bincount(g, weights=w * d, minlength=n_groups).astype(np.float64)
    r_bar_g = np.zeros(n_groups, dtype=np.float64)
    r_bar_g[active] = r_sum_g[active] / n_g[active]

    d_centered = d - r_bar_g[g]
    s_g = np.bincount(g, weights=sse_c + w * d_centered * d_centered, minlength=n_groups).astype(np.float64)

    var_eps = sigma_eps * sigma_eps
    var_b = sigma_b * sigma_b
    n_act = n_g[active]
    s_act = s_g[active]
    rbar_act = r_bar_g[active]
    denom = var_eps + n_act * var_b

    ll = (
        -0.5 * n_act * _LOG_2PI
        - 0.5 * (n_act - 1.0) * np.log(var_eps)
        - 0.5 * np.log(denom)
        - 0.5 * s_act / var_eps
        - 0.5 * (n_act * rbar_act * rbar_act) / denom
    )
    total = float(np.sum(ll))
    if include_log_jacobian:
        sum_z = float(np.sum(z)) if cell_sum_z is None else float(np.sum(cell_sum_z))
        total -= sum_z
    return total


def gaussian_intercept_marginal_logp_pytensor(
    z_obs: np.ndarray,
    mu_obs,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b,
    sigma_eps,
    *,
    cell_n: np.ndarray | None = None,
    cell_sse: np.ndarray | None = None,
    cell_sum_z: np.ndarray | None = None,
    include_log_jacobian: bool = False,
    use_fast_numba: bool = False,
    already_sorted: bool = False,
    force_permuted: bool = False,
):
    """Exact PyTensor Sherman-Morrison marginal log-likelihood for ``b_g ~ N(0, sigma_b^2)``.

    Set ``use_fast_numba=True`` to dispatch to the zero-allocation fused ``nogil=True``
    Numba Op (``fast_sherman_morrison_logp``); set ``already_sorted=True`` when rows are
    pre-sorted in non-decreasing ``group_idx`` order to eliminate inner-loop ``perm[p]``
    gather/scatter indirection.
    """
    import pytensor.tensor as pt

    z_arr = np.asarray(z_obs, dtype=np.float64)
    g_raw = np.asarray(group_idx, dtype=np.int64)
    if len(z_arr) == 0:
        return pt.as_tensor_variable(0.0, dtype="float64")
    w_arr = np.ones(len(z_arr), dtype=np.float64) if cell_n is None else np.asarray(cell_n, dtype=np.float64)
    sse_arr = np.zeros(len(z_arr), dtype=np.float64) if cell_sse is None else np.asarray(cell_sse, dtype=np.float64)
    jac_offset = (
        (float(np.sum(z_arr)) if cell_sum_z is None else float(np.sum(cell_sum_z)))
        if include_log_jacobian
        else 0.0
    )

    if use_fast_numba:
        try:
            from midas_eval.models.fast_marginal_op import fast_sherman_morrison_logp

            return fast_sherman_morrison_logp(
                z_obs=z_arr,
                mu_obs=mu_obs,
                group_idx=g_raw,
                n_groups=n_groups,
                sigma_b=sigma_b,
                sigma_eps=sigma_eps,
                cell_n=w_arr,
                cell_sse=sse_arr,
                jacobian_offset=jac_offset,
                already_sorted=already_sorted,
                force_permuted=force_permuted,
            )
        except ImportError:
            pass

    # Compact to active groups only so n_act >= 1 everywhere (no division by zero in graph)
    n_g_full = np.bincount(g_raw, weights=w_arr, minlength=n_groups).astype(np.float64)
    active_ids = np.flatnonzero(n_g_full > 0.0)
    remap = np.full(n_groups, -1, dtype=np.int64)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int64)
    g_act = remap[g_raw]
    n_act_arr = n_g_full[active_ids]
    n_active = len(active_ids)

    z_t = pt.as_tensor_variable(z_arr)
    w_t = pt.as_tensor_variable(w_arr)
    sse_t = pt.as_tensor_variable(sse_arr)
    g_t = pt.as_tensor_variable(g_act)
    n_act_t = pt.as_tensor_variable(n_act_arr)

    d = z_t - mu_obs
    r_sum = pt.inc_subtensor(pt.zeros(n_active, dtype="float64")[g_t], w_t * d)
    r_bar = r_sum / n_act_t
    d_centered = d - r_bar[g_t]
    s_g = pt.inc_subtensor(pt.zeros(n_active, dtype="float64")[g_t], sse_t + w_t * pt.square(d_centered))

    var_eps = pt.square(sigma_eps)
    var_b = pt.square(sigma_b)
    denom = var_eps + n_act_t * var_b

    ll = (
        -0.5 * n_act_t * _LOG_2PI
        - 0.5 * (n_act_t - 1.0) * pt.log(var_eps)
        - 0.5 * pt.log(denom)
        - 0.5 * s_g / var_eps
        - 0.5 * (n_act_t * pt.square(r_bar)) / denom
    )
    total = pt.sum(ll)
    if include_log_jacobian:
        total = total - jac_offset
    return total


def sample_gaussian_group_intercepts_posterior(
    z_obs: np.ndarray,
    mu_draws: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b_draws: np.ndarray,
    sigma_eps_draws: np.ndarray,
    *,
    cell_n: np.ndarray | None = None,
    seed: int = 20261207,
) -> dict[str, np.ndarray]:
    """Exact conjugate conditional posterior recovery of marginalized Gaussian intercepts ``b_g``.

    Given posterior draws ``(mu_draws[s, :], sigma_b_draws[s], sigma_eps_draws[s])`` from
    the marginalized model, computes exact conditional posterior means, variances, and
    independent posterior draws ``b_draws[s, g]`` for every group ``g = 0..n_groups-1``
    (including unseen groups with ``n_g == 0``, which recover exact prior draws ``N(0, sigma_b^2)``).
    """
    z = np.asarray(z_obs, dtype=np.float64)
    mu = np.asarray(mu_draws, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    sb = np.asarray(sigma_b_draws, dtype=np.float64)
    se = np.asarray(sigma_eps_draws, dtype=np.float64)
    if mu.ndim != 2 or mu.shape[1] != len(z):
        raise ValueError(f"mu_draws must have shape (S, {len(z)}); got {mu.shape}.")
    n_draws = mu.shape[0]
    if sb.shape != (n_draws,) or se.shape != (n_draws,):
        raise ValueError("sigma_b_draws and sigma_eps_draws must have shape (S,).")

    w = np.ones(len(z), dtype=np.float64) if cell_n is None else np.asarray(cell_n, dtype=np.float64)
    n_g = np.bincount(g, weights=w, minlength=n_groups).astype(np.float64)
    active = n_g > 0.0

    # Residual sums per draw and group via dense indicator aggregation
    d = z[None, :] - mu  # (S, N)
    wd = d * w[None, :]
    r_bar = np.zeros((n_draws, n_groups), dtype=np.float64)
    for col_i in range(len(z)):
        r_bar[:, g[col_i]] += wd[:, col_i]
    r_bar[:, active] /= n_g[None, active]

    var_b = (sb * sb)[:, None]  # (S, 1)
    var_e = (se * se)[:, None]  # (S, 1)
    denom = var_e + n_g[None, :] * var_b  # (S, G)
    post_mean = (n_g[None, :] * var_b / denom) * r_bar
    post_var = (var_e * var_b) / denom

    rng = np.random.default_rng(seed)
    b_draws = post_mean + np.sqrt(np.maximum(post_var, 0.0)) * rng.standard_normal((n_draws, n_groups))
    return {
        "post_mean": post_mean,
        "post_var": post_var,
        "b_draws": b_draws,
        "n_per_group": n_g,
    }


def gauss_hermite_standard_normal_rule(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes ``u_k = sqrt(2) * x_k`` and log-weights ``log(w_k / sqrt(pi))`` for ``Z ~ N(0, 1)``.

    Satisfies ``E_{Z~N(0,1)}[f(Z)] ≈ sum_k exp(log_w[k]) * f(u_k)`` with ``sum_k exp(log_w[k]) == 1``.
    """
    if not isinstance(n_nodes, (int, np.integer)) or int(n_nodes) < 3:
        raise ValueError(f"n_nodes must be an integer >= 3; got {n_nodes}.")
    x, w = np.polynomial.hermite.hermgauss(int(n_nodes))
    u = (_SQRT_2 * x).astype(np.float64)
    log_w = (np.log(w) - _LOG_SQRT_PI).astype(np.float64)
    return u, log_w


def _binomial_log_comb(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return special.gammaln(n + 1.0) - special.gammaln(k + 1.0) - special.gammaln(n - k + 1.0)


def gh_binary_intercept_marginal_logp_numpy(
    y_obs: np.ndarray,
    eta_obs: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b: float,
    *,
    n_nodes: int = 31,
    n_trials: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Gauss-Hermite marginal log-likelihood for Bernoulli/Binomial logit model with ``b_g ~ N(0, sigma_b^2)``.

    Returns ``(total_logp, gh_ess_per_active_group)`` where ``gh_ess = 1 / sum_k pi_{g,k}^2``
    diagnoses whether the conditional posterior inside each group is well-resolved by the
    ``n_nodes`` prior-centered quadrature grid.
    """
    y = np.asarray(y_obs, dtype=np.float64)
    eta = np.asarray(eta_obs, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    if y.shape != eta.shape or y.shape != g.shape or y.ndim != 1:
        raise ValueError("y_obs, eta_obs, and group_idx must be 1D arrays of matching length.")
    if len(y) == 0:
        return 0.0, np.zeros(0, dtype=np.float64)
    if not np.isfinite(sigma_b) or sigma_b < 0.0:
        raise ValueError(f"sigma_b must be finite and >= 0; got {sigma_b}.")

    n_arr = np.ones_like(y) if n_trials is None else np.asarray(n_trials, dtype=np.float64)
    log_const = np.zeros_like(y) if n_trials is None else _binomial_log_comb(n_arr, y)

    u_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
    k_nodes = len(u_nodes)
    eta_nk = eta[:, None] + (sigma_b * u_nodes)[None, :]
    # Numerically stable y*eta - n*log(1 + exp(eta))
    row_ll = log_const[:, None] + y[:, None] * eta_nk - n_arr[:, None] * np.logaddexp(0.0, eta_nk)

    active_mask = np.bincount(g, minlength=n_groups) > 0
    active_ids = np.flatnonzero(active_mask)
    remap = np.full(n_groups, -1, dtype=np.int64)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int64)
    g_act = remap[g]

    group_ll = np.zeros((len(active_ids), k_nodes), dtype=np.float64)
    np.add.at(group_ll, g_act, row_ll)

    log_joint = group_ll + log_w[None, :]
    log_marg = special.logsumexp(log_joint, axis=1)
    log_post_w = log_joint - log_marg[:, None]
    post_w = np.exp(log_post_w)
    gh_ess = 1.0 / np.sum(post_w * post_w, axis=1)
    return float(np.sum(log_marg)), gh_ess


def aghq_binary_intercept_marginal_logp_numpy(
    y_obs: np.ndarray,
    eta_obs: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b: float,
    *,
    n_nodes: int = 31,
    n_trials: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Mode-centered Adaptive Gauss-Hermite (AGHQ) marginal log-likelihood for binary/binomial intercepts.

    Centers and scales each group's quadrature nodes at its exact 1D conditional posterior
    mode ``u_hat_g`` and local curvature ``s_tilde_g = (1 + sigma_b^2 * sum w_i)^(-1/2)``,
    avoiding prior-centered GH peak collapse on dense or high-dispersion groups.
    Returns ``(total_logp, aghq_ess_per_active_group)``.
    """
    y = np.asarray(y_obs, dtype=np.float64)
    eta = np.asarray(eta_obs, dtype=np.float64)
    g = np.asarray(group_idx, dtype=np.int64)
    if y.shape != eta.shape or y.shape != g.shape or y.ndim != 1:
        raise ValueError("y_obs, eta_obs, and group_idx must be 1D arrays of matching length.")
    if len(y) == 0:
        return 0.0, np.zeros(0, dtype=np.float64)
    if not np.isfinite(sigma_b) or sigma_b < 0.0:
        raise ValueError(f"sigma_b must be finite and >= 0; got {sigma_b}.")

    n_arr = np.ones_like(y) if n_trials is None else np.asarray(n_trials, dtype=np.float64)
    const_sum = 0.0 if n_trials is None else float(np.sum(_binomial_log_comb(n_arr, y)))
    v_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
    c_tilde = log_w + 0.5 * v_nodes * v_nodes

    perm = np.argsort(g, kind="mergesort").astype(np.int64)
    g_s = g[perm]
    y_s = y[perm]
    n_s = n_arr[perm]
    eta_s = eta[perm]
    counts = np.bincount(g_s, minlength=n_groups)
    active_counts = counts[counts > 0].astype(np.int64)
    group_ptr = np.empty(len(active_counts) + 1, dtype=np.int64)
    group_ptr[0] = 0
    np.cumsum(active_counts, out=group_ptr[1:])

    n_active = len(active_counts)
    aghq_ess = np.empty(n_active, dtype=np.float64)
    total_lp = const_sum
    sig2 = sigma_b * sigma_b

    for a in range(n_active):
        start, end = int(group_ptr[a]), int(group_ptr[a + 1])
        y_g = y_s[start:end]
        n_g = n_s[start:end]
        eta_g = eta_s[start:end]

        if sigma_b == 0.0:
            u_hat = 0.0
            s_tilde = 1.0
        else:
            u_lo = -sigma_b * float(np.sum(np.maximum(n_g - y_g, 0.0))) - 1.0
            u_hi = sigma_b * float(np.sum(np.maximum(y_g, 0.0))) + 1.0
            u = 0.0
            for _ in range(80):
                p = special.expit(eta_g + sigma_b * u)
                g1 = sigma_b * float(np.sum(y_g - n_g * p)) - u
                h = 1.0 + sig2 * float(np.sum(n_g * p * (1.0 - p)))
                if g1 > 0.0:
                    u_lo = u
                else:
                    u_hi = u
                step = g1 / h
                u_cand = u + step
                tol = 1e-13 * (1.0 + abs(u))
                if abs(step) <= tol or (u_hi - u_lo) <= tol:
                    if u_lo < u_cand < u_hi:
                        u = u_cand
                    break
                u = u_cand if (u_lo < u_cand < u_hi) else 0.5 * (u_lo + u_hi)
            u_hat = u
            p0 = special.expit(eta_g + sigma_b * u_hat)
            s_tilde = float(1.0 / np.sqrt(1.0 + sig2 * float(np.sum(n_g * p0 * (1.0 - p0)))))

        u_prime = u_hat + s_tilde * v_nodes
        z_pk = eta_g[:, None] + (sigma_b * u_prime)[None, :]
        ll_pk = np.where(
            z_pk >= 0.0,
            (y_g - n_g)[:, None] * z_pk - n_g[:, None] * np.log1p(np.exp(-np.maximum(z_pk, 0.0))),
            y_g[:, None] * z_pk - n_g[:, None] * np.log1p(np.exp(np.minimum(z_pk, 0.0))),
        )
        log_joint = c_tilde + np.sum(ll_pk, axis=0) - 0.5 * u_prime * u_prime
        log_z = float(special.logsumexp(log_joint))
        total_lp += float(np.log(s_tilde)) + log_z
        pi = np.exp(log_joint - log_z)
        aghq_ess[a] = float(1.0 / np.sum(pi * pi))

    return float(total_lp), aghq_ess


def sample_aghq_binary_group_intercepts_posterior(
    y_obs: np.ndarray,
    eta_draws: np.ndarray,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b_draws: np.ndarray,
    *,
    n_trials: np.ndarray | None = None,
    n_nodes: int = 31,
    seed: int = 20261207,
) -> dict[str, np.ndarray]:
    """Recover conditional posterior means, variances, and draws of marginalized binary intercepts via AGHQ.

    For every posterior draw ``s = 0..S-1`` and group ``g = 0..n_groups-1``, evaluates the
    exact mode-centered AGHQ conditional posterior ``p(b_g | y_g, eta^{(s)}, sigma_b^{(s)})``
    and draws ``b_draws[s, g]`` via inverse-CDF sampling (unseen groups with zero
    observations recover exact prior draws ``Normal(0, sigma_b^2)``).
    """
    y_arr = np.asarray(y_obs, dtype=np.float64)
    eta_d = np.asarray(eta_draws, dtype=np.float64)
    g_arr = np.asarray(group_idx, dtype=np.int64)
    sb_d = np.asarray(sigma_b_draws, dtype=np.float64)
    if eta_d.ndim != 2 or eta_d.shape[1] != len(y_arr):
        raise ValueError(f"eta_draws must have shape (S, {len(y_arr)}); got {eta_d.shape}.")
    n_draws = eta_d.shape[0]
    if sb_d.shape != (n_draws,):
        raise ValueError(f"sigma_b_draws must have shape ({n_draws},); got {sb_d.shape}.")
    n_arr = np.ones_like(y_arr) if n_trials is None else np.asarray(n_trials, dtype=np.float64)

    v_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
    c_tilde = np.ascontiguousarray(log_w + 0.5 * v_nodes * v_nodes, dtype=np.float64)
    v_nodes = np.ascontiguousarray(v_nodes, dtype=np.float64)

    perm = np.argsort(g_arr, kind="mergesort").astype(np.int64)
    g_s = g_arr[perm]
    counts = np.bincount(g_s, minlength=n_groups)
    active_group_ids = np.flatnonzero(counts > 0).astype(np.int64)
    active_counts = counts[active_group_ids].astype(np.int64)
    group_ptr = np.empty(len(active_counts) + 1, dtype=np.int64)
    group_ptr[0] = 0
    np.cumsum(active_counts, out=group_ptr[1:])

    rng = np.random.default_rng(seed)
    u_rand = np.ascontiguousarray(rng.random((n_draws, n_groups)), dtype=np.float64)
    prior_z = np.ascontiguousarray(rng.standard_normal((n_draws, n_groups)), dtype=np.float64)

    eta_sorted = np.ascontiguousarray(eta_d[:, perm], dtype=np.float64)
    y_sorted = np.ascontiguousarray(y_arr[perm], dtype=np.float64)
    n_sorted = np.ascontiguousarray(n_arr[perm], dtype=np.float64)

    try:
        from midas_eval.models.fast_marginal_op import _aghq_sample_group_intercepts_numba

        post_mean, post_var, b_draws = _aghq_sample_group_intercepts_numba(
            eta_sorted,
            np.ascontiguousarray(sb_d, dtype=np.float64),
            y_sorted,
            n_sorted,
            group_ptr,
            active_group_ids,
            v_nodes,
            c_tilde,
            u_rand,
            prior_z,
            int(n_groups),
        )
    except ImportError:
        post_mean = np.zeros((n_draws, n_groups), dtype=np.float64)
        post_var = np.broadcast_to((sb_d * sb_d)[:, None], (n_draws, n_groups)).copy()
        b_draws = sb_d[:, None] * prior_z
        for s in range(n_draws):
            sb = float(sb_d[s])
            sig2 = sb * sb
            for a, gid in enumerate(active_group_ids):
                start, end = int(group_ptr[a]), int(group_ptr[a + 1])
                if sb <= 0.0:
                    post_mean[s, gid] = 0.0
                    post_var[s, gid] = 0.0
                    b_draws[s, gid] = 0.0
                    continue
                y_g = y_sorted[start:end]
                n_g = n_sorted[start:end]
                eta_g = eta_sorted[s, start:end]
                u_lo = -sb * float(np.sum(np.maximum(n_g - y_g, 0.0))) - 1.0
                u_hi = sb * float(np.sum(np.maximum(y_g, 0.0))) + 1.0
                u = 0.0
                for _ in range(80):
                    p = special.expit(eta_g + sb * u)
                    g1 = sb * float(np.sum(y_g - n_g * p)) - u
                    h = 1.0 + sig2 * float(np.sum(n_g * p * (1.0 - p)))
                    if g1 > 0.0:
                        u_lo = u
                    else:
                        u_hi = u
                    step = g1 / h
                    u_cand = u + step
                    tol = 1e-13 * (1.0 + abs(u))
                    if abs(step) <= tol or (u_hi - u_lo) <= tol:
                        if u_lo < u_cand < u_hi:
                            u = u_cand
                        break
                    u = u_cand if (u_lo < u_cand < u_hi) else 0.5 * (u_lo + u_hi)
                p0 = special.expit(eta_g + sb * u)
                s_tilde = float(1.0 / np.sqrt(1.0 + sig2 * float(np.sum(n_g * p0 * (1.0 - p0)))))
                u_prime = u + s_tilde * v_nodes
                b_nodes = sb * u_prime
                z_pk = eta_g[:, None] + b_nodes[None, :]
                ll_pk = y_g[:, None] * z_pk - n_g[:, None] * np.logaddexp(0.0, z_pk)
                log_joint = c_tilde + np.sum(ll_pk, axis=0) - 0.5 * u_prime * u_prime
                pi = np.exp(log_joint - special.logsumexp(log_joint))
                mean_g = float(np.sum(pi * b_nodes))
                post_mean[s, gid] = mean_g
                post_var[s, gid] = float(np.sum(pi * (b_nodes - mean_g) ** 2))
                cdf = np.cumsum(pi)
                idx_k = int(np.searchsorted(cdf, u_rand[s, gid], side="left"))
                b_draws[s, gid] = float(b_nodes[min(idx_k, len(b_nodes) - 1)])

    return {
        "post_mean": post_mean,
        "post_var": post_var,
        "b_draws": b_draws,
        "n_per_group": counts.astype(np.float64),
    }


def gh_binary_intercept_marginal_logp_pytensor(
    y_obs: np.ndarray,
    eta_obs,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b,
    *,
    n_nodes: int = 31,
    n_trials: np.ndarray | None = None,
    use_fast_numba: bool = False,
    already_sorted: bool = False,
    force_permuted: bool = False,
    adaptive: bool = False,
):
    """PyTensor Gauss-Hermite (or Adaptive GH) marginal log-likelihood for Bernoulli/Binomial ``b_g ~ N(0, sigma_b^2)``.

    Set ``use_fast_numba=True`` to dispatch to the zero-allocation fused ``nogil=True``
    Numba Op (``fast_gh_binary_marginal_logp``). Set ``already_sorted=True`` when rows are
    pre-sorted in non-decreasing ``group_idx`` order to eliminate inner-loop ``perm[p]``
    gather/scatter indirection. Set ``adaptive=True`` for mode-centered Adaptive GH (AGHQ)
    with exact Implicit-Function-Theorem analytical gradients (recommended for dense or
    high-dispersion groups where prior-centered GH loses accuracy).
    """
    import pytensor.tensor as pt

    y_arr = np.asarray(y_obs, dtype=np.float64)
    g_raw = np.asarray(group_idx, dtype=np.int64)
    if len(y_arr) == 0:
        return pt.as_tensor_variable(0.0, dtype="float64")
    n_arr = np.ones_like(y_arr) if n_trials is None else np.asarray(n_trials, dtype=np.float64)
    log_const_arr = np.zeros_like(y_arr) if n_trials is None else _binomial_log_comb(n_arr, y_arr)
    const_sum = float(np.sum(log_const_arr))
    u_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)

    if use_fast_numba or adaptive:
        try:
            from midas_eval.models.fast_marginal_op import fast_gh_binary_marginal_logp

            return fast_gh_binary_marginal_logp(
                y_obs=y_arr,
                eta_obs=eta_obs,
                group_idx=g_raw,
                n_groups=n_groups,
                sigma_b=sigma_b,
                u_nodes=u_nodes,
                log_w=log_w,
                n_trials=n_arr,
                const_sum=const_sum,
                already_sorted=already_sorted,
                force_permuted=force_permuted,
                adaptive=adaptive,
            )
        except ImportError:
            if adaptive:
                raise RuntimeError(
                    "adaptive=True requires the optional `bayes` dependency `numba`."
                ) from None

    active_ids = np.flatnonzero(np.bincount(g_raw, minlength=n_groups) > 0)
    remap = np.full(n_groups, -1, dtype=np.int64)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int64)
    g_act = remap[g_raw]
    n_active = len(active_ids)

    k_nodes = len(u_nodes)

    u_t = pt.as_tensor_variable(u_nodes)
    log_w_t = pt.as_tensor_variable(log_w)
    y_t = pt.as_tensor_variable(y_arr)
    n_t = pt.as_tensor_variable(n_arr)
    g_t = pt.as_tensor_variable(g_act)

    eta_nk = eta_obs[:, None] + sigma_b * u_t[None, :]
    row_ll = y_t[:, None] * eta_nk - n_t[:, None] * pt.softplus(eta_nk)
    group_ll = pt.inc_subtensor(pt.zeros((n_active, k_nodes), dtype="float64")[g_t], row_ll)
    log_marg = pt.logsumexp(group_ll + log_w_t[None, :], axis=1)
    return pt.sum(log_marg) + const_sum


def gh_censored_normal_intercept_marginal_logp_pytensor(
    z_uncens: np.ndarray,
    mu_uncens,
    g_uncens: np.ndarray,
    c_cens: np.ndarray,
    mu_cens,
    g_cens: np.ndarray,
    n_groups: int,
    sigma_b,
    sigma_eps,
    *,
    n_nodes: int = 31,
    include_log_jacobian: bool = False,
):
    """Exact closed-form + conjugate-centered GH marginal log-likelihood for right-censored Normal groups.

    For every group ``g``, the Gaussian prior ``N(b_g | 0, sigma_b^2)`` and all uncensored
    Normal observations in group ``g`` are first integrated in **exact closed form** via
    Sherman-Morrison, yielding:
        ``p(z_{g,u}) * N(b_g | b_hat_{g,u}, v_{g,u})``
    where ``(b_hat_{g,u}, v_{g,u})`` is the exact conjugate posterior given the uncensored
    observations (collapsing to ``(0, sigma_b^2)`` if ``n_{g,u} == 0``).

    - Purely uncensored groups have exact marginal log-likelihood ``log p(z_{g,u})`` (zero
      quadrature error).
    - Groups with ``>= 1`` right-censored observations integrate the smooth bounded product
      of survival probabilities ``prod_j logccdf(c_j | mu_j + b_g, sigma_eps)`` against the
      **conjugate-centered** Gaussian ``N(b_g | b_hat_{g,u}, v_{g,u})`` via ``n_nodes``
      Gauss-Hermite quadrature—preventing prior-centered peak collapse even for large ``n_{g,u}``.
    """
    import pymc as pm
    import pytensor.tensor as pt

    g_u = np.asarray(g_uncens, dtype=np.int64)
    g_c = np.asarray(g_cens, dtype=np.int64)
    z_u = np.asarray(z_uncens, dtype=np.float64)
    c_c = np.asarray(c_cens, dtype=np.float64)

    total = pt.as_tensor_variable(0.0, dtype="float64")

    # 1. Exact Sherman-Morrison marginal log-likelihood of ALL uncensored rows across ALL groups
    if len(g_u) > 0:
        total = total + gaussian_intercept_marginal_logp_pytensor(
            z_obs=z_u,
            mu_obs=mu_uncens,
            group_idx=g_u,
            n_groups=n_groups,
            sigma_b=sigma_b,
            sigma_eps=sigma_eps,
            include_log_jacobian=include_log_jacobian,
        )

    # 2. For groups with >= 1 right-censored observation, integrate survival factors against
    #    the exact uncensored conjugate posterior N(b_hat_{g,u}, v_{g,u})
    if len(g_c) > 0:
        has_cens_group = np.zeros(n_groups, dtype=bool)
        has_cens_group[g_c] = True
        cens_group_ids = np.flatnonzero(has_cens_group)
        remap = np.full(n_groups, -1, dtype=np.int64)
        remap[cens_group_ids] = np.arange(len(cens_group_ids), dtype=np.int64)
        n_cg = len(cens_group_ids)

        var_b = pt.square(sigma_b)
        var_eps = pt.square(sigma_eps)

        # Compute exact conjugate posterior (b_hat, sd_post) per censored group from its uncensored rows
        n_u_per_cg = np.zeros(n_cg, dtype=np.float64)
        r_sum_cg = pt.zeros(n_cg, dtype="float64")
        if len(g_u) > 0:
            mix_u_idx = np.flatnonzero(has_cens_group[g_u])
            if len(mix_u_idx) > 0:
                g_mix_cg = remap[g_u[mix_u_idx]]
                n_u_per_cg = np.bincount(g_mix_cg, minlength=n_cg).astype(np.float64)
                z_mix_t = pt.as_tensor_variable(z_u[mix_u_idx])
                d_mix = z_mix_t - mu_uncens[mix_u_idx]
                r_sum_cg = pt.inc_subtensor(r_sum_cg[pt.as_tensor_variable(g_mix_cg)], d_mix)

        n_u_t = pt.as_tensor_variable(n_u_per_cg)
        denom_cg = var_eps + n_u_t * var_b
        # Note: n_u * r_bar == r_sum, so b_hat = (var_b / denom) * r_sum works seamlessly even when n_u == 0!
        b_hat_cg = (var_b / denom_cg) * r_sum_cg
        sd_post_cg = pt.sqrt((var_eps * var_b) / denom_cg)

        u_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
        k_nodes = len(u_nodes)
        u_t = pt.as_tensor_variable(u_nodes)
        log_w_t = pt.as_tensor_variable(log_w)

        g_c_cg = remap[g_c]
        g_c_t = pt.as_tensor_variable(g_c_cg)
        c_t = pt.as_tensor_variable(c_c)

        # Evaluate b_g at conjugate-centered GH nodes: b_{g,k} = b_hat_g + sd_post_g * u_k
        b_c_nk = b_hat_cg[g_c_t][:, None] + sd_post_cg[g_c_t][:, None] * u_t[None, :]
        mu_c_nk = mu_cens[:, None] + b_c_nk
        right_cens_dist = pm.Normal.dist(mu=mu_c_nk, sigma=sigma_eps)
        ll_c_nk = pm.logccdf(right_cens_dist, c_t[:, None])

        group_ll = pt.inc_subtensor(pt.zeros((n_cg, k_nodes), dtype="float64")[g_c_t], ll_c_nk)
        log_marg_c = pt.logsumexp(group_ll + log_w_t[None, :], axis=1)
        total = total + pt.sum(log_marg_c)

    return total


def predict_gh_binary_posterior_probs(
    y_train: np.ndarray,
    eta_train_draws: np.ndarray,
    g_train: np.ndarray,
    eta_test_draws: np.ndarray,
    g_test: np.ndarray,
    n_groups: int,
    sigma_b_draws: np.ndarray,
    *,
    n_nodes: int = 31,
) -> np.ndarray:
    """Rao-Blackwellized marginal posterior predictive probabilities under GH marginalization.

    For each posterior draw ``s = 1..S``:
    - Computes exact discrete quadrature posterior weights ``pi_{g,k}^{(s)}`` over the ``K``
      GH nodes using the training observations in group ``g``.
    - For an unseen test group (``g_test[j] < 0`` or zero training observations in ``g``),
      uses the prior GH weights ``exp(log_w[k])``.
    - Evaluates ``p_j^{(s)} = sum_k pi_{g[j], k}^{(s)} * sigmoid(eta_test[s, j] + sigma_b[s] * u_k)``
      and returns the draw-marginalized predictive probability ``mean_s p_j^{(s)}``.
    """
    y_tr = np.asarray(y_train, dtype=np.float64)
    eta_tr = np.asarray(eta_train_draws, dtype=np.float64)
    g_tr = np.asarray(g_train, dtype=np.int64)
    eta_te = np.asarray(eta_test_draws, dtype=np.float64)
    g_te = np.asarray(g_test, dtype=np.int64)
    sb = np.asarray(sigma_b_draws, dtype=np.float64)

    n_draws = eta_tr.shape[0]
    n_test = eta_te.shape[1]
    u_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
    k_nodes = len(u_nodes)
    prior_w = np.exp(log_w)

    probs_sum = np.zeros(n_test, dtype=np.float64)
    seen_mask = np.zeros(n_groups, dtype=bool)
    if len(g_tr) > 0:
        seen_mask[g_tr] = True
    is_seen_test = (g_te >= 0) & (g_te < n_groups)
    is_seen_test[is_seen_test] = seen_mask[g_te[is_seen_test]]

    for s in range(n_draws):
        shift = sb[s] * u_nodes  # (K,)
        # Training group quadrature posteriors
        group_ll = np.zeros((n_groups, k_nodes), dtype=np.float64)
        if len(y_tr) > 0:
            eta_nk = eta_tr[s, :, None] + shift[None, :]
            row_ll = y_tr[:, None] * eta_nk - np.logaddexp(0.0, eta_nk)
            np.add.at(group_ll, g_tr, row_ll)

        log_joint = group_ll + log_w[None, :]
        log_z = special.logsumexp(log_joint, axis=1, keepdims=True)
        post_w = np.exp(log_joint - log_z)  # (G, K)

        # Test predictive probabilities
        p_te_nk = special.expit(eta_te[s, :, None] + shift[None, :])  # (N_test, K)
        w_te = np.broadcast_to(prior_w[None, :], (n_test, k_nodes)).copy()
        if np.any(is_seen_test):
            w_te[is_seen_test] = post_w[g_te[is_seen_test]]
        probs_sum += np.sum(w_te * p_te_nk, axis=1)

    return probs_sum / float(n_draws)


def predict_censored_normal_group_marginal_lpd(
    z_train_uncens: np.ndarray,
    mu_train_uncens_draws: np.ndarray,
    g_train_uncens: np.ndarray,
    c_train_cens: np.ndarray,
    mu_train_cens_draws: np.ndarray,
    g_train_cens: np.ndarray,
    y_test_log: np.ndarray,
    is_cens_test: np.ndarray,
    mu_test_draws: np.ndarray,
    g_test: np.ndarray,
    n_groups: int,
    sigma_b_draws: np.ndarray,
    sigma_eps_draws: np.ndarray,
    *,
    n_nodes: int = 31,
    include_log_jacobian: bool = True,
) -> np.ndarray:
    """Marginal posterior predictive log-density per test row for marginalized right-censored Normal/LogNormal.

    Integrates out conditionally independent scalar group intercepts ``b_g ~ Normal(0, sigma_b)``:
    - Unseen test groups (``g_test < 0`` or zero training observations) and purely uncensored
      training groups use the **exact closed-form** conjugate Gaussian predictive distribution
      ``Normal(mu_test + b_hat_g, sqrt(sigma_eps^2 + v_g))`` (zero quadrature error).
    - Mixed uncensored + right-censored training groups weight conjugate-centered Gauss-Hermite
      nodes by their exact training survival likelihood ``prod_j logsf(c_j | mu_j + b_{g,k}, sigma_eps)``.
    - Returns per-test-observation ``lpd_i = log(mean_s p(y_i | D_train, theta^{(s)}))``; when
      ``include_log_jacobian=True`` (default), uncensored observations include ``-y_test_log``
      to yield exact original-scale LogNormal predictive density matching ``U6`` scoring.
    """
    from scipy import stats

    z_u = np.asarray(z_train_uncens, dtype=np.float64)
    mu_u = np.asarray(mu_train_uncens_draws, dtype=np.float64)
    g_u = np.asarray(g_train_uncens, dtype=np.int64)
    c_c = np.asarray(c_train_cens, dtype=np.float64)
    mu_c = np.asarray(mu_train_cens_draws, dtype=np.float64)
    g_c = np.asarray(g_train_cens, dtype=np.int64)
    y_te = np.asarray(y_test_log, dtype=np.float64)
    cens_te = np.asarray(is_cens_test, dtype=bool)
    mu_te = np.asarray(mu_test_draws, dtype=np.float64)
    g_te = np.asarray(g_test, dtype=np.int64)
    sb = np.asarray(sigma_b_draws, dtype=np.float64)
    se = np.asarray(sigma_eps_draws, dtype=np.float64)

    n_draws = mu_te.shape[0]
    n_test = len(y_te)
    if mu_te.shape != (n_draws, n_test):
        raise ValueError(f"mu_test_draws shape {mu_te.shape} incompatible with len(y_test_log)={n_test}.")

    n_u_g = np.bincount(g_u, minlength=n_groups).astype(np.float64) if len(g_u) > 0 else np.zeros(n_groups)
    has_cens_g = np.zeros(n_groups, dtype=bool)
    if len(g_c) > 0:
        has_cens_g[g_c] = True

    u_nodes, log_w = gauss_hermite_standard_normal_rule(n_nodes)
    k_nodes = len(u_nodes)

    in_range = (g_te >= 0) & (g_te < n_groups)
    is_mixed_te = np.zeros(n_test, dtype=bool)
    is_mixed_te[in_range] = has_cens_g[g_te[in_range]]
    closed_te_idx = np.flatnonzero(~is_mixed_te)
    mixed_te_idx = np.flatnonzero(is_mixed_te)

    # Pre-index mixed training censored groups
    mixed_groups = np.flatnonzero(has_cens_g)
    mg_remap = np.full(n_groups, -1, dtype=np.int64)
    mg_remap[mixed_groups] = np.arange(len(mixed_groups), dtype=np.int64)
    g_c_mg = mg_remap[g_c] if len(g_c) > 0 else np.zeros(0, dtype=np.int64)
    g_te_mg = mg_remap[g_te[mixed_te_idx]] if len(mixed_te_idx) > 0 else np.zeros(0, dtype=np.int64)

    log_lik_draws = np.empty((n_draws, n_test), dtype=np.float64)
    jac_te = np.where((~cens_te) & include_log_jacobian, -y_te, 0.0)

    for s in range(n_draws):
        var_b = sb[s] * sb[s]
        var_e = se[s] * se[s]

        # Exact conjugate Gaussian posterior from uncensored training rows per group
        r_sum_g = np.zeros(n_groups, dtype=np.float64)
        if len(g_u) > 0:
            np.add.at(r_sum_g, g_u, z_u - mu_u[s])
        denom = var_e + n_u_g * var_b
        b_hat_g = (var_b / denom) * r_sum_g
        post_var_g = (var_e * var_b) / denom

        # 1. Exact closed-form predictive for unseen + purely uncensored groups
        if len(closed_te_idx) > 0:
            g_sub = g_te[closed_te_idx]
            valid = (g_sub >= 0) & (g_sub < n_groups)
            mean_pred = mu_te[s, closed_te_idx].copy()
            sd_pred = np.full(len(closed_te_idx), np.sqrt(var_e + var_b), dtype=np.float64)
            if np.any(valid):
                mean_pred[valid] += b_hat_g[g_sub[valid]]
                sd_pred[valid] = np.sqrt(var_e + post_var_g[g_sub[valid]])
            c_sub = cens_te[closed_te_idx]
            y_sub = y_te[closed_te_idx]
            ll_sub = np.empty(len(closed_te_idx), dtype=np.float64)
            if np.any(~c_sub):
                ll_sub[~c_sub] = stats.norm.logpdf(y_sub[~c_sub], loc=mean_pred[~c_sub], scale=sd_pred[~c_sub])
            if np.any(c_sub):
                ll_sub[c_sub] = stats.norm.logsf(y_sub[c_sub], loc=mean_pred[c_sub], scale=sd_pred[c_sub])
            log_lik_draws[s, closed_te_idx] = ll_sub + jac_te[closed_te_idx]

        # 2. Survival-weighted conjugate-centered GH predictive for mixed censored groups
        if len(mixed_te_idx) > 0:
            n_mg = len(mixed_groups)
            b_hat_mg = b_hat_g[mixed_groups]
            sd_post_mg = np.sqrt(np.maximum(post_var_g[mixed_groups], 0.0))
            b_nodes_mg = b_hat_mg[:, None] + sd_post_mg[:, None] * u_nodes[None, :]  # (n_mg, K)

            # Survival log-likelihood weights from training censored rows
            mu_c_nk = mu_c[s, :, None] + b_nodes_mg[g_c_mg]
            ll_c_nk = stats.norm.logsf(c_c[:, None], loc=mu_c_nk, scale=se[s])
            group_surv = np.zeros((n_mg, k_nodes), dtype=np.float64)
            np.add.at(group_surv, g_c_mg, ll_c_nk)
            log_joint_mg = group_surv + log_w[None, :]
            log_pi_mg = log_joint_mg - special.logsumexp(log_joint_mg, axis=1, keepdims=True)

            # Evaluate test observations across the K nodes for their respective mixed group
            mu_te_nk = mu_te[s, mixed_te_idx, None] + b_nodes_mg[g_te_mg]
            y_sub = y_te[mixed_te_idx]
            c_sub = cens_te[mixed_te_idx]
            ll_te_nk = np.empty((len(mixed_te_idx), k_nodes), dtype=np.float64)
            if np.any(~c_sub):
                ll_te_nk[~c_sub] = stats.norm.logpdf(y_sub[~c_sub, None], loc=mu_te_nk[~c_sub], scale=se[s])
            if np.any(c_sub):
                ll_te_nk[c_sub] = stats.norm.logsf(y_sub[c_sub, None], loc=mu_te_nk[c_sub], scale=se[s])
            ll_mix = special.logsumexp(log_pi_mg[g_te_mg] + ll_te_nk, axis=1)
            log_lik_draws[s, mixed_te_idx] = ll_mix + jac_te[mixed_te_idx]

    return special.logsumexp(log_lik_draws, axis=0) - np.log(float(n_draws))


def exact_1d_binary_marginal_logp_quad(
    y_group: np.ndarray,
    eta_group: np.ndarray,
    sigma_b: float,
) -> float:
    """High-precision adaptive numerical reference via ``scipy.integrate.quad`` for a single group.

    Computes ``log integral_{-inf}^{inf} prod_i Bern(y_i | sigmoid(eta_i + b)) N(b | 0, sigma_b^2) db``
    by centering the integrand at its exact 1D log-posterior mode ``b_hat`` to prevent
    numerical underflow even for large group sizes ``n_g >= 1000``.
    """
    from scipy.optimize import minimize_scalar

    y = np.asarray(y_group, dtype=np.float64)
    eta = np.asarray(eta_group, dtype=np.float64)
    if sigma_b <= 0.0:
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    inv_var = 1.0 / (sigma_b * sigma_b)
    log_norm = -0.5 * _LOG_2PI - np.log(sigma_b)

    def log_integrand(b: float) -> float:
        e = eta + b
        return float(np.sum(y * e - np.logaddexp(0.0, e)) - 0.5 * b * b * inv_var + log_norm)

    # Find exact 1D mode and local curvature to bracket adaptive quadrature cleanly
    bracket = max(8.0 * sigma_b, 12.0)
    opt = minimize_scalar(lambda b: -log_integrand(b), bounds=(-bracket, bracket), method="bounded")
    b_mode = float(opt.x)
    log_max = log_integrand(b_mode)
    p_mode = special.expit(eta + b_mode)
    hess = float(np.sum(p_mode * (1.0 - p_mode)) + inv_var)
    local_sd = 1.0 / np.sqrt(max(hess, 1e-12))

    # Integrate over mode +/- 18 local SDs (where exp(-18^2 / 2) < 1e-70) with high precision
    half_width = max(18.0 * local_sd, 12.0 * sigma_b)
    val, _err = integrate.quad(
        lambda b: float(np.exp(log_integrand(b) - log_max)),
        b_mode - half_width,
        b_mode + half_width,
        epsabs=1e-13,
        epsrel=1e-12,
        limit=400,
    )
    return float(log_max + np.log(val))


def audit_gauss_hermite_accuracy(
    group_sizes: tuple[int, ...] = (1, 3, 10, 50, 200, 1000),
    sigma_grid: tuple[float, ...] = (0.2, 0.8, 1.5, 2.5),
    node_counts: tuple[int, ...] = (15, 31, 63),
    seed: int = 20261207,
) -> pd.DataFrame:
    """Benchmark prior-centered GH quadrature (15, 31, 63 nodes) against adaptive ``quad`` reference.

    Evaluates exact log-marginal error and central finite-difference gradient error with
    respect to ``sigma_b`` and ``eta`` shift across sparse-to-dense group sizes and
    low-to-high random-intercept dispersions, plus quadrature effective sample size.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    eps = 1e-5

    for n_g in group_sizes:
        # Generate a challenging non-trivial binary group with shifted intercept & varying eta
        eta_base = rng.normal(loc=0.35, scale=0.7, size=n_g)
        for sigma_b in sigma_grid:
            b_true = float(rng.normal(loc=0.75 * sigma_b, scale=0.4 * sigma_b))
            y_g = rng.binomial(1, special.expit(eta_base + b_true)).astype(np.float64)

            ref_logp = exact_1d_binary_marginal_logp_quad(y_g, eta_base, sigma_b)
            ref_deta = (
                exact_1d_binary_marginal_logp_quad(y_g, eta_base + eps, sigma_b)
                - exact_1d_binary_marginal_logp_quad(y_g, eta_base - eps, sigma_b)
            ) / (2.0 * eps)
            ref_dsig = (
                exact_1d_binary_marginal_logp_quad(y_g, eta_base, sigma_b + eps)
                - exact_1d_binary_marginal_logp_quad(y_g, eta_base, sigma_b - eps)
            ) / (2.0 * eps)

            g_idx = np.zeros(n_g, dtype=np.int64)
            for k_nodes in node_counts:
                gh_logp, gh_ess = gh_binary_intercept_marginal_logp_numpy(
                    y_g, eta_base, g_idx, 1, sigma_b, n_nodes=k_nodes
                )
                gh_deta = (
                    gh_binary_intercept_marginal_logp_numpy(
                        y_g, eta_base + eps, g_idx, 1, sigma_b, n_nodes=k_nodes
                    )[0]
                    - gh_binary_intercept_marginal_logp_numpy(
                        y_g, eta_base - eps, g_idx, 1, sigma_b, n_nodes=k_nodes
                    )[0]
                ) / (2.0 * eps)
                gh_dsig = (
                    gh_binary_intercept_marginal_logp_numpy(
                        y_g, eta_base, g_idx, 1, sigma_b + eps, n_nodes=k_nodes
                    )[0]
                    - gh_binary_intercept_marginal_logp_numpy(
                        y_g, eta_base, g_idx, 1, sigma_b - eps, n_nodes=k_nodes
                    )[0]
                ) / (2.0 * eps)

                rows.append(
                    {
                        "n_group": int(n_g),
                        "sigma_b": float(sigma_b),
                        "n_nodes": int(k_nodes),
                        "ref_logp": ref_logp,
                        "gh_logp": gh_logp,
                        "abs_err_logp": abs(gh_logp - ref_logp),
                        "abs_err_deta": abs(gh_deta - ref_deta),
                        "abs_err_dsigma": abs(gh_dsig - ref_dsig),
                        "gh_ess": float(gh_ess[0]),
                    }
                )
    return pd.DataFrame(rows)
