"""Fused zero-allocation nogil Numba PyTensor Ops for exact & GH scalar intercept marginalization (v0.3).

Mirrors the battle-tested ``fast_wiener_op.py`` pattern with two critical ``nutpie`` optimizations:
1. ``nogil=True`` on all compiled Numba kernels and ``@numba_funcify`` dispatches so ``nutpie``'s
   multi-threaded Rust sampler runs all chains in true parallel without GIL serialization.
2. Separate minimal forward-only (``logp``) and fused gradient (``grad``) kernels so forward
   evaluations never waste work computing unused gradients, with zero ``(N, K)`` heap allocations
   and zero ``inc_subtensor`` scatter-sum autodiff overhead.
"""

from __future__ import annotations

import math

import numba
import numpy as np
import pytensor.tensor as pt
from pytensor.gradient import DisconnectedType
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.link.numba.dispatch import numba_funcify

_LOG_2PI = math.log(2.0 * math.pi)


def prepare_group_slices(group_idx: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(perm, group_ptr)`` partitioning rows into contiguous active-group slices.

    For active group ``a in 0..len(group_ptr)-2``, its original row indices are
    ``perm[group_ptr[a] : group_ptr[a + 1]]``.
    """
    g = np.asarray(group_idx, dtype=np.int64)
    if len(g) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    perm = np.argsort(g, kind="mergesort").astype(np.int64)
    g_sorted = g[perm]
    counts = np.bincount(g_sorted, minlength=n_groups)
    active_counts = counts[counts > 0].astype(np.int64)
    group_ptr = np.empty(len(active_counts) + 1, dtype=np.int64)
    group_ptr[0] = 0
    np.cumsum(active_counts, out=group_ptr[1:])
    return np.ascontiguousarray(perm), np.ascontiguousarray(group_ptr)


@numba.njit(cache=True, nogil=True, fastmath=False)
def _gh_binary_marginal_logp_numba(
    eta: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    perm: np.ndarray,
    group_ptr: np.ndarray,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    const_sum: float,
) -> float:
    """Forward-only nogil L1-cache GH marginal log-likelihood."""
    if not math.isfinite(sigma_b) or sigma_b < 0.0:
        return -math.inf

    n_groups = group_ptr.shape[0] - 1
    k_nodes = u_nodes.shape[0]
    shift = np.empty(k_nodes, dtype=np.float64)
    for k in range(k_nodes):
        shift[k] = sigma_b * u_nodes[k]

    ll_k = np.empty(k_nodes, dtype=np.float64)
    total_lp = const_sum

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        for k in range(k_nodes):
            ll_k[k] = log_w[k]

        for p in range(start, end):
            e_i = eta[perm[p]]
            if not math.isfinite(e_i):
                return -math.inf
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z > 0.0:
                    sp = z + math.log1p(math.exp(-z))
                else:
                    sp = math.log1p(math.exp(z))
                ll_k[k] += y_i * z - n_i * sp

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            s_exp += math.exp(ll_k[k] - m)
        total_lp += m + math.log(s_exp)

    return total_lp


@numba.njit(cache=True, nogil=True, fastmath=False)
def _gh_binary_marginal_grads_numba(
    eta: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    perm: np.ndarray,
    group_ptr: np.ndarray,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, float]:
    """Nogil L1-cache exact analytical gradients for GH binary/binomial marginalization."""
    n_obs = eta.shape[0]
    n_groups = group_ptr.shape[0] - 1
    k_nodes = u_nodes.shape[0]

    g_eta = np.zeros(n_obs, dtype=np.float64)
    if not math.isfinite(sigma_b) or sigma_b < 0.0 or scale == 0.0:
        return g_eta, 0.0

    shift = np.empty(k_nodes, dtype=np.float64)
    for k in range(k_nodes):
        shift[k] = sigma_b * u_nodes[k]

    ll_k = np.empty(k_nodes, dtype=np.float64)
    pi_k = np.empty(k_nodes, dtype=np.float64)
    g_sigma = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        for k in range(k_nodes):
            ll_k[k] = log_w[k]

        for p in range(start, end):
            e_i = eta[perm[p]]
            if not math.isfinite(e_i):
                g_eta[:] = 0.0
                return g_eta, 0.0
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z > 0.0:
                    sp = z + math.log1p(math.exp(-z))
                else:
                    sp = math.log1p(math.exp(z))
                ll_k[k] += y_i * z - n_i * sp

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            v = math.exp(ll_k[k] - m)
            pi_k[k] = v
            s_exp += v
        inv_s = scale / s_exp
        for k in range(k_nodes):
            pi_k[k] *= inv_s

        for p in range(start, end):
            idx = perm[p]
            e_i = eta[idx]
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            d_eta_i = 0.0
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z >= 0.0:
                    sig = 1.0 / (1.0 + math.exp(-z))
                else:
                    ez = math.exp(z)
                    sig = ez / (1.0 + ez)
                w_r = pi_k[k] * (y_i - n_i * sig)
                d_eta_i += w_r
                g_sigma += w_r * u_nodes[k]
            g_eta[idx] = d_eta_i

    return g_eta, g_sigma


class _GHBinaryMarginalGradOp(Op):
    """Exact analytical gradient Op for ``GaussHermiteBinaryMarginalOp``."""

    def make_node(self, eta, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, gz):
        inputs = [
            pt.as_tensor_variable(eta, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(perm, dtype="int64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(u_nodes, dtype="float64"),
            pt.as_tensor_variable(log_w, dtype="float64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inputs[0].type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, gz = inputs
        g_eta, g_sig = _gh_binary_marginal_grads_numba(
            eta, float(sigma_b), y_s, n_s, perm, g_ptr, u_n, log_w, float(gz)
        )
        outputs[0][0] = g_eta
        outputs[1][0] = np.asarray(g_sig, dtype=np.float64)


class GaussHermiteBinaryMarginalOp(Op):
    """Fused nogil Numba PyTensor Op for GH-marginalized binary/binomial scalar random intercepts."""

    def __init__(self) -> None:
        self._grad_op = _GHBinaryMarginalGradOp()

    def make_node(self, eta, sigma_b, y_sorted, n_sorted, perm, group_ptr, u_nodes, log_w, const_sum):
        inputs = [
            pt.as_tensor_variable(eta, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(perm, dtype="int64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(u_nodes, dtype="float64"),
            pt.as_tensor_variable(log_w, dtype="float64"),
            pt.as_tensor_variable(const_sum, dtype="float64"),
        ]
        return Apply(self, inputs, [pt.dscalar().type()])

    def perform(self, node, inputs, outputs) -> None:
        eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, const_sum = inputs
        lp = _gh_binary_marginal_logp_numba(
            eta, float(sigma_b), y_s, n_s, perm, g_ptr, u_n, log_w, float(const_sum)
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)

    def connection_pattern(self, node):
        return [[True], [True], [False], [False], [False], [False], [False], [False], [False]]

    def pullback(self, inputs, outputs, output_grads):
        eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, _const_sum = inputs
        gz = output_grads[0]
        g_eta, g_sig = self._grad_op(eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, gz)
        disc = DisconnectedType()()
        return [g_eta, g_sig, disc, disc, disc, disc, disc, disc, disc]


@numba_funcify.register(GaussHermiteBinaryMarginalOp)
def _numba_funcify_gh_binary_logp(op: GaussHermiteBinaryMarginalOp, **kwargs):
    @numba.njit(nogil=True)
    def gh_logp_fn(eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, const_sum):
        lp = _gh_binary_marginal_logp_numba(
            eta, sigma_b.item(), y_s, n_s, perm, g_ptr, u_n, log_w, const_sum.item()
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return gh_logp_fn


@numba_funcify.register(_GHBinaryMarginalGradOp)
def _numba_funcify_gh_binary_grad(op: _GHBinaryMarginalGradOp, **kwargs):
    @numba.njit(nogil=True)
    def gh_grad_fn(eta, sigma_b, y_s, n_s, perm, g_ptr, u_n, log_w, gz):
        g_eta, g_sig = _gh_binary_marginal_grads_numba(
            eta, sigma_b.item(), y_s, n_s, perm, g_ptr, u_n, log_w, gz.item()
        )
        out_sig = np.empty((), dtype=np.float64)
        out_sig[()] = g_sig
        return g_eta, out_sig

    return gh_grad_fn


@numba.njit(cache=True, nogil=True, fastmath=False)
def _sherman_morrison_logp_numba(
    mu: np.ndarray,
    sigma_b: float,
    sigma_eps: float,
    z_sorted: np.ndarray,
    w_sorted: np.ndarray,
    sse_sorted: np.ndarray,
    perm: np.ndarray,
    group_ptr: np.ndarray,
    jacobian_offset: float,
) -> float:
    """Forward-only nogil exact Sherman-Morrison closed-form Gaussian marginal logp."""
    if (
        not math.isfinite(sigma_b)
        or sigma_b < 0.0
        or not math.isfinite(sigma_eps)
        or sigma_eps <= 0.0
    ):
        return -math.inf

    n_groups = group_ptr.shape[0] - 1
    var_b = sigma_b * sigma_b
    var_e = sigma_eps * sigma_eps
    inv_ve = 1.0 / var_e
    log_ve = math.log(var_e)
    total_lp = -jacobian_offset

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        n_g = 0.0
        r_sum = 0.0
        for p in range(start, end):
            m_i = mu[perm[p]]
            if not math.isfinite(m_i):
                return -math.inf
            w_p = w_sorted[p]
            n_g += w_p
            r_sum += w_p * (z_sorted[p] - m_i)

        r_bar = r_sum / n_g
        s_g = 0.0
        for p in range(start, end):
            diff = (z_sorted[p] - mu[perm[p]]) - r_bar
            s_g += sse_sorted[p] + w_sorted[p] * diff * diff

        denom = var_e + n_g * var_b
        total_lp += (
            -0.5 * n_g * _LOG_2PI
            - 0.5 * (n_g - 1.0) * log_ve
            - 0.5 * math.log(denom)
            - 0.5 * s_g * inv_ve
            - 0.5 * (n_g * r_bar * r_bar) / denom
        )
    return total_lp


@numba.njit(cache=True, nogil=True, fastmath=False)
def _sherman_morrison_grads_numba(
    mu: np.ndarray,
    sigma_b: float,
    sigma_eps: float,
    z_sorted: np.ndarray,
    w_sorted: np.ndarray,
    sse_sorted: np.ndarray,
    perm: np.ndarray,
    group_ptr: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, float, float]:
    """Nogil exact analytical gradients for Sherman-Morrison closed-form marginalization."""
    n_obs = mu.shape[0]
    n_groups = group_ptr.shape[0] - 1

    g_mu = np.zeros(n_obs, dtype=np.float64)
    if (
        not math.isfinite(sigma_b)
        or sigma_b < 0.0
        or not math.isfinite(sigma_eps)
        or sigma_eps <= 0.0
        or scale == 0.0
    ):
        return g_mu, 0.0, 0.0

    var_b = sigma_b * sigma_b
    var_e = sigma_eps * sigma_eps
    inv_ve = 1.0 / var_e
    inv_ve2 = inv_ve * inv_ve
    g_sb = 0.0
    g_se = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        n_g = 0.0
        r_sum = 0.0
        for p in range(start, end):
            m_i = mu[perm[p]]
            if not math.isfinite(m_i):
                g_mu[:] = 0.0
                return g_mu, 0.0, 0.0
            w_p = w_sorted[p]
            n_g += w_p
            r_sum += w_p * (z_sorted[p] - m_i)

        r_bar = r_sum / n_g
        denom = var_e + n_g * var_b
        inv_d = 1.0 / denom
        inv_d2 = inv_d * inv_d

        s_g = 0.0
        for p in range(start, end):
            idx = perm[p]
            w_p = w_sorted[p]
            diff = (z_sorted[p] - mu[idx]) - r_bar
            s_g += sse_sorted[p] + w_p * diff * diff
            g_mu[idx] = scale * w_p * (diff * inv_ve + r_bar * inv_d)

        nr2 = n_g * r_bar * r_bar
        g_sb += sigma_b * n_g * inv_d * (nr2 * inv_d - 1.0)
        g_se += sigma_eps * (s_g * inv_ve2 - (n_g - 1.0) * inv_ve + nr2 * inv_d2 - inv_d)

    return g_mu, g_sb * scale, g_se * scale


class _ShermanMorrisonGradOp(Op):
    """Exact analytical gradient Op for ``ShermanMorrisonGaussianMarginalOp``."""

    def make_node(self, mu, sigma_b, sigma_eps, z_s, w_s, sse_s, perm, g_ptr, gz):
        inputs = [
            pt.as_tensor_variable(mu, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(sigma_eps, dtype="float64"),
            pt.as_tensor_variable(z_s, dtype="float64"),
            pt.as_tensor_variable(w_s, dtype="float64"),
            pt.as_tensor_variable(sse_s, dtype="float64"),
            pt.as_tensor_variable(perm, dtype="int64"),
            pt.as_tensor_variable(g_ptr, dtype="int64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inputs[0].type(), pt.dscalar().type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, gz = inputs
        g_mu, g_sb, g_se = _sherman_morrison_grads_numba(
            mu, float(sb), float(se), z_s, w_s, sse_s, perm, g_ptr, float(gz)
        )
        outputs[0][0] = g_mu
        outputs[1][0] = np.asarray(g_sb, dtype=np.float64)
        outputs[2][0] = np.asarray(g_se, dtype=np.float64)


class ShermanMorrisonGaussianMarginalOp(Op):
    """Fused nogil Numba PyTensor Op for exact closed-form Sherman-Morrison Gaussian marginalization."""

    def __init__(self) -> None:
        self._grad_op = _ShermanMorrisonGradOp()

    def make_node(self, mu, sigma_b, sigma_eps, z_s, w_s, sse_s, perm, g_ptr, jac_off):
        inputs = [
            pt.as_tensor_variable(mu, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(sigma_eps, dtype="float64"),
            pt.as_tensor_variable(z_s, dtype="float64"),
            pt.as_tensor_variable(w_s, dtype="float64"),
            pt.as_tensor_variable(sse_s, dtype="float64"),
            pt.as_tensor_variable(perm, dtype="int64"),
            pt.as_tensor_variable(g_ptr, dtype="int64"),
            pt.as_tensor_variable(jac_off, dtype="float64"),
        ]
        return Apply(self, inputs, [pt.dscalar().type()])

    def perform(self, node, inputs, outputs) -> None:
        mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, jac_off = inputs
        lp = _sherman_morrison_logp_numba(
            mu, float(sb), float(se), z_s, w_s, sse_s, perm, g_ptr, float(jac_off)
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)

    def connection_pattern(self, node):
        return [[True], [True], [True], [False], [False], [False], [False], [False], [False]]

    def pullback(self, inputs, outputs, output_grads):
        mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, _jac_off = inputs
        gz = output_grads[0]
        g_mu, g_sb, g_se = self._grad_op(mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, gz)
        disc = DisconnectedType()()
        return [g_mu, g_sb, g_se, disc, disc, disc, disc, disc, disc]


@numba_funcify.register(ShermanMorrisonGaussianMarginalOp)
def _numba_funcify_sm_logp(op: ShermanMorrisonGaussianMarginalOp, **kwargs):
    @numba.njit(nogil=True)
    def sm_logp_fn(mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, jac_off):
        lp = _sherman_morrison_logp_numba(
            mu, sb.item(), se.item(), z_s, w_s, sse_s, perm, g_ptr, jac_off.item()
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return sm_logp_fn


@numba_funcify.register(_ShermanMorrisonGradOp)
def _numba_funcify_sm_grad(op: _ShermanMorrisonGradOp, **kwargs):
    @numba.njit(nogil=True)
    def sm_grad_fn(mu, sb, se, z_s, w_s, sse_s, perm, g_ptr, gz):
        g_mu, g_sb, g_se = _sherman_morrison_grads_numba(
            mu, sb.item(), se.item(), z_s, w_s, sse_s, perm, g_ptr, gz.item()
        )
        out_sb = np.empty((), dtype=np.float64)
        out_se = np.empty((), dtype=np.float64)
        out_sb[()] = g_sb
        out_se[()] = g_se
        return g_mu, out_sb, out_se

    return sm_grad_fn


_GH_BINARY_OP = GaussHermiteBinaryMarginalOp()
_SM_GAUSSIAN_OP = ShermanMorrisonGaussianMarginalOp()


def fast_gh_binary_marginal_logp(
    y_obs: np.ndarray,
    eta_obs,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    *,
    n_trials: np.ndarray | None = None,
    const_sum: float = 0.0,
):
    """Build fused nogil Numba PyTensor scalar logp node for GH binary/binomial marginalization."""
    y_arr = np.asarray(y_obs, dtype=np.float64)
    n_arr = np.ones_like(y_arr) if n_trials is None else np.asarray(n_trials, dtype=np.float64)
    perm, group_ptr = prepare_group_slices(group_idx, n_groups)
    return _GH_BINARY_OP(
        eta_obs,
        sigma_b,
        np.ascontiguousarray(y_arr[perm], dtype=np.float64),
        np.ascontiguousarray(n_arr[perm], dtype=np.float64),
        perm,
        group_ptr,
        np.ascontiguousarray(u_nodes, dtype=np.float64),
        np.ascontiguousarray(log_w, dtype=np.float64),
        float(const_sum),
    )


def fast_sherman_morrison_logp(
    z_obs: np.ndarray,
    mu_obs,
    group_idx: np.ndarray,
    n_groups: int,
    sigma_b,
    sigma_eps,
    *,
    cell_n: np.ndarray | None = None,
    cell_sse: np.ndarray | None = None,
    jacobian_offset: float = 0.0,
):
    """Build fused nogil Numba PyTensor scalar logp node for exact Sherman-Morrison marginalization."""
    z_arr = np.asarray(z_obs, dtype=np.float64)
    w_arr = np.ones_like(z_arr) if cell_n is None else np.asarray(cell_n, dtype=np.float64)
    sse_arr = np.zeros_like(z_arr) if cell_sse is None else np.asarray(cell_sse, dtype=np.float64)
    perm, group_ptr = prepare_group_slices(group_idx, n_groups)
    return _SM_GAUSSIAN_OP(
        mu_obs,
        sigma_b,
        sigma_eps,
        np.ascontiguousarray(z_arr[perm], dtype=np.float64),
        np.ascontiguousarray(w_arr[perm], dtype=np.float64),
        np.ascontiguousarray(sse_arr[perm], dtype=np.float64),
        perm,
        group_ptr,
        float(jacobian_offset),
    )
