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


def is_group_sorted(group_idx: np.ndarray) -> bool:
    """Return True if ``group_idx`` is already ordered in non-decreasing group order."""
    g = np.asarray(group_idx, dtype=np.int64)
    if g.ndim != 1:
        raise ValueError(f"group_idx must be 1D; got shape {g.shape}.")
    return len(g) <= 1 or bool(np.all(g[:-1] <= g[1:]))


def prepare_contiguous_group_ptr(group_idx: np.ndarray, n_groups: int) -> np.ndarray:
    """Build active-group ``group_ptr`` directly from pre-sorted non-decreasing ``group_idx``.

    Fails closed with ``ValueError`` if ``group_idx`` is not sorted in non-decreasing order
    or contains indices outside ``[0, n_groups)``.
    """
    g = np.asarray(group_idx, dtype=np.int64)
    if g.ndim != 1:
        raise ValueError(f"group_idx must be 1D; got shape {g.shape}.")
    if len(g) == 0:
        return np.zeros(1, dtype=np.int64)
    if not is_group_sorted(g):
        raise ValueError(
            "group_idx must be sorted in non-decreasing group order when already_sorted=True."
        )
    if int(g[0]) < 0 or int(g[-1]) >= n_groups:
        raise ValueError(f"group_idx out of bounds for n_groups={n_groups}.")
    counts = np.bincount(g, minlength=n_groups)
    active_counts = counts[counts > 0].astype(np.int64)
    group_ptr = np.empty(len(active_counts) + 1, dtype=np.int64)
    group_ptr[0] = 0
    np.cumsum(active_counts, out=group_ptr[1:])
    return np.ascontiguousarray(group_ptr)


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


@numba.njit(cache=True, nogil=True, fastmath=False)
def _gh_binary_marginal_logp_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    const_sum: float,
) -> float:
    """Forward-only nogil L1-cache GH marginal log-likelihood on pre-sorted contiguous rows."""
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
            e_i = eta_sorted[p]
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
def _gh_binary_marginal_grads_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, float]:
    """Nogil L1-cache exact analytical gradients for GH binary/binomial on contiguous rows."""
    n_obs = eta_sorted.shape[0]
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
            e_i = eta_sorted[p]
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
            e_i = eta_sorted[p]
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
            g_eta[p] = d_eta_i

    return g_eta, g_sigma


@numba.njit(cache=True, nogil=True, fastmath=False)
def _gh_binary_marginal_value_and_grads_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    u_nodes: np.ndarray,
    log_w: np.ndarray,
    const_sum: float,
) -> tuple[float, np.ndarray, float]:
    """Single-pass fused nogil L1-cache value + exact analytical gradients for contiguous GH."""
    n_obs = eta_sorted.shape[0]
    n_groups = group_ptr.shape[0] - 1
    k_nodes = u_nodes.shape[0]

    g_eta = np.zeros(n_obs, dtype=np.float64)
    if not math.isfinite(sigma_b) or sigma_b < 0.0:
        return -math.inf, g_eta, 0.0

    max_grp = 0
    for g in range(n_groups):
        sz = group_ptr[g + 1] - group_ptr[g]
        max_grp = max(max_grp, sz)

    shift = np.empty(k_nodes, dtype=np.float64)
    for k in range(k_nodes):
        shift[k] = sigma_b * u_nodes[k]

    ll_k = np.empty(k_nodes, dtype=np.float64)
    pi_k = np.empty(k_nodes, dtype=np.float64)
    diff_buf = np.empty((max(max_grp, 1), k_nodes), dtype=np.float64)
    total_lp = const_sum
    g_sigma = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        for k in range(k_nodes):
            ll_k[k] = log_w[k]

        for p in range(start, end):
            e_i = eta_sorted[p]
            if not math.isfinite(e_i):
                g_eta[:] = 0.0
                return -math.inf, g_eta, 0.0
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            row_i = p - start
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z > 0.0:
                    ez = math.exp(-z)
                    sp = z + math.log1p(ez)
                    sig = 1.0 / (1.0 + ez)
                elif z == 0.0:
                    sp = math.log1p(1.0)
                    sig = 0.5
                else:
                    ez = math.exp(z)
                    sp = math.log1p(ez)
                    sig = ez / (1.0 + ez)
                ll_k[k] += y_i * z - n_i * sp
                diff_buf[row_i, k] = y_i - n_i * sig

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            v = math.exp(ll_k[k] - m)
            pi_k[k] = v
            s_exp += v
        total_lp += m + math.log(s_exp)
        inv_s = 1.0 / s_exp
        for k in range(k_nodes):
            pi_k[k] *= inv_s

        for p in range(start, end):
            row_i = p - start
            d_eta_i = 0.0
            for k in range(k_nodes):
                w_r = pi_k[k] * diff_buf[row_i, k]
                d_eta_i += w_r
                g_sigma += w_r * u_nodes[k]
            g_eta[p] = d_eta_i

    return total_lp, g_eta, g_sigma


class _GHBinaryMarginalContiguousGradOp(Op):
    """Exact analytical gradient Op for ``GaussHermiteBinaryMarginalContiguousOp``."""

    def make_node(self, eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr, u_nodes, log_w, gz):
        inputs = [
            pt.as_tensor_variable(eta_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(u_nodes, dtype="float64"),
            pt.as_tensor_variable(log_w, dtype="float64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inputs[0].type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        eta_s, sigma_b, y_s, n_s, g_ptr, u_n, log_w, gz = inputs
        g_eta, g_sig = _gh_binary_marginal_grads_contiguous_numba(
            eta_s, float(sigma_b), y_s, n_s, g_ptr, u_n, log_w, float(gz)
        )
        outputs[0][0] = g_eta
        outputs[1][0] = np.asarray(g_sig, dtype=np.float64)


class GaussHermiteBinaryMarginalContiguousOp(Op):
    """Single-pass fused nogil Numba Op returning ``(logp, g_eta, g_sigma)`` on contiguous rows."""

    def make_node(
        self, eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr, u_nodes, log_w, const_sum
    ):
        inputs = [
            pt.as_tensor_variable(eta_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(u_nodes, dtype="float64"),
            pt.as_tensor_variable(log_w, dtype="float64"),
            pt.as_tensor_variable(const_sum, dtype="float64"),
        ]
        outputs = [pt.dscalar().type(), inputs[0].type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        eta_s, sigma_b, y_s, n_s, g_ptr, u_n, log_w, const_sum = inputs
        lp, g_eta, g_sig = _gh_binary_marginal_value_and_grads_contiguous_numba(
            eta_s, float(sigma_b), y_s, n_s, g_ptr, u_n, log_w, float(const_sum)
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)
        outputs[1][0] = g_eta
        outputs[2][0] = np.asarray(g_sig, dtype=np.float64)

    def connection_pattern(self, node):
        return [
            [True, False, False],
            [True, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
        ]

    def pullback(self, inputs, outputs, output_grads):
        gz = output_grads[0]
        disc = DisconnectedType()()
        return [gz * outputs[1], gz * outputs[2], disc, disc, disc, disc, disc, disc]


@numba_funcify.register(GaussHermiteBinaryMarginalContiguousOp)
def _numba_funcify_gh_binary_contiguous_logp(op: GaussHermiteBinaryMarginalContiguousOp, **kwargs):
    @numba.njit(nogil=True)
    def gh_contig_val_grad_fn(eta_s, sigma_b, y_s, n_s, g_ptr, u_n, log_w, const_sum):
        lp, g_eta, g_sig = _gh_binary_marginal_value_and_grads_contiguous_numba(
            eta_s, sigma_b.item(), y_s, n_s, g_ptr, u_n, log_w, const_sum.item()
        )
        out_lp = np.empty((), dtype=np.float64)
        out_lp[()] = lp
        out_sig = np.empty((), dtype=np.float64)
        out_sig[()] = g_sig
        return out_lp, g_eta, out_sig

    return gh_contig_val_grad_fn


@numba_funcify.register(_GHBinaryMarginalContiguousGradOp)
def _numba_funcify_gh_binary_contiguous_grad(op: _GHBinaryMarginalContiguousGradOp, **kwargs):
    @numba.njit(nogil=True)
    def gh_contig_grad_fn(eta_s, sigma_b, y_s, n_s, g_ptr, u_n, log_w, gz):
        g_eta, g_sig = _gh_binary_marginal_grads_contiguous_numba(
            eta_s, sigma_b.item(), y_s, n_s, g_ptr, u_n, log_w, gz.item()
        )
        out_sig = np.empty((), dtype=np.float64)
        out_sig[()] = g_sig
        return g_eta, out_sig

    return gh_contig_grad_fn


@numba.njit(cache=True, nogil=True, fastmath=False)
def _aghq_find_mode_contiguous_numba(
    eta_sorted: np.ndarray,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    start: int,
    end: int,
    sigma_b: float,
) -> tuple[bool, float]:
    """Safeguarded 1D Newton-Bisection in standardized u-space for strictly concave logistic-normal."""
    sum_pos = 0.0
    sum_neg = 0.0
    for p in range(start, end):
        e_i = eta_sorted[p]
        if not math.isfinite(e_i):
            return False, 0.0
        y_i = y_sorted[p]
        n_i = n_sorted[p]
        if y_i > 0.0:
            sum_pos += y_i
        rem = n_i - y_i
        if rem > 0.0:
            sum_neg += rem

    if sigma_b == 0.0:
        return True, 0.0

    u_lo = -sigma_b * sum_neg - 1.0
    u_hi = sigma_b * sum_pos + 1.0
    u = 0.0
    sig2 = sigma_b * sigma_b

    for _ in range(80):
        r0 = 0.0
        w0 = 0.0
        for p in range(start, end):
            z = eta_sorted[p] + sigma_b * u
            if z >= 0.0:
                ez = math.exp(-z)
                inv = 1.0 / (1.0 + ez)
                sig = inv
            else:
                ez = math.exp(z)
                inv = 1.0 / (1.0 + ez)
                sig = ez * inv
            n_i = n_sorted[p]
            r0 += y_sorted[p] - n_i * sig
            w0 += n_i * ez * inv * inv

        g1 = sigma_b * r0 - u
        h = 1.0 + sig2 * w0
        if g1 > 0.0:
            u_lo = u
        else:
            u_hi = u
        step = g1 / h
        u_cand = u + step
        tol = 1e-13 * (1.0 + abs(u))
        if abs(step) <= tol or (u_hi - u_lo) <= tol:
            if u_cand > u_lo and u_cand < u_hi:
                u = u_cand
            break
        if u_cand > u_lo and u_cand < u_hi:
            u = u_cand
        else:
            u = 0.5 * (u_lo + u_hi)

    return True, u


@numba.njit(cache=True, nogil=True, fastmath=False)
def _aghq_binary_marginal_logp_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    v_nodes: np.ndarray,
    c_tilde: np.ndarray,
    const_sum: float,
) -> float:
    """Forward-only nogil L1-cache mode-centered Adaptive GH (AGHQ) log-likelihood."""
    if not math.isfinite(sigma_b) or sigma_b < 0.0 or sigma_b > 1e100:
        return -math.inf

    n_groups = group_ptr.shape[0] - 1
    k_nodes = v_nodes.shape[0]
    u_prime = np.empty(k_nodes, dtype=np.float64)
    shift = np.empty(k_nodes, dtype=np.float64)
    ll_k = np.empty(k_nodes, dtype=np.float64)
    sig2 = sigma_b * sigma_b
    total_lp = const_sum

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        ok, u_hat = _aghq_find_mode_contiguous_numba(
            eta_sorted, y_sorted, n_sorted, start, end, sigma_b
        )
        if not ok:
            return -math.inf

        w0 = 0.0
        for p in range(start, end):
            z0 = eta_sorted[p] + sigma_b * u_hat
            if z0 >= 0.0:
                ez = math.exp(-z0)
                inv = 1.0 / (1.0 + ez)
            else:
                ez = math.exp(z0)
                inv = 1.0 / (1.0 + ez)
            w0 += n_sorted[p] * ez * inv * inv

        h = 1.0 + sig2 * w0
        s_tilde = 1.0 / math.sqrt(h)

        for k in range(k_nodes):
            up = u_hat + s_tilde * v_nodes[k]
            u_prime[k] = up
            shift[k] = sigma_b * up
            ll_k[k] = c_tilde[k] - 0.5 * up * up

        for p in range(start, end):
            e_i = eta_sorted[p]
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            y_minus_n = y_i - n_i
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z >= 0.0:
                    ll_k[k] += y_minus_n * z - n_i * math.log1p(math.exp(-z))
                else:
                    ll_k[k] += y_i * z - n_i * math.log1p(math.exp(z))

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            s_exp += math.exp(ll_k[k] - m)
        total_lp += math.log(s_tilde) + m + math.log(s_exp)

    return total_lp


@numba.njit(cache=True, nogil=True, fastmath=False)
def _aghq_binary_marginal_grads_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    v_nodes: np.ndarray,
    c_tilde: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, float]:
    """Nogil exact analytical gradients (direct + Implicit Function Theorem) for AGHQ."""
    n_obs = eta_sorted.shape[0]
    n_groups = group_ptr.shape[0] - 1
    k_nodes = v_nodes.shape[0]

    g_eta = np.zeros(n_obs, dtype=np.float64)
    if not math.isfinite(sigma_b) or sigma_b < 0.0 or sigma_b > 1e100 or scale == 0.0:
        return g_eta, 0.0

    u_prime = np.empty(k_nodes, dtype=np.float64)
    shift = np.empty(k_nodes, dtype=np.float64)
    ll_k = np.empty(k_nodes, dtype=np.float64)
    pi_k = np.empty(k_nodes, dtype=np.float64)
    sum_diff_k = np.empty(k_nodes, dtype=np.float64)

    sig2 = sigma_b * sigma_b
    sig3 = sig2 * sigma_b
    g_sigma = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        ok, u_hat = _aghq_find_mode_contiguous_numba(
            eta_sorted, y_sorted, n_sorted, start, end, sigma_b
        )
        if not ok:
            g_eta[:] = 0.0
            return g_eta, 0.0

        r0 = 0.0
        w0 = 0.0
        t3 = 0.0
        for p in range(start, end):
            z0 = eta_sorted[p] + sigma_b * u_hat
            n_i = n_sorted[p]
            if z0 >= 0.0:
                ez = math.exp(-z0)
                inv = 1.0 / (1.0 + ez)
                sig0 = inv
                one_m_2p = (ez - 1.0) * inv
            else:
                ez = math.exp(z0)
                inv = 1.0 / (1.0 + ez)
                sig0 = ez * inv
                one_m_2p = (1.0 - ez) * inv
            w_p = n_i * ez * inv * inv
            r0 += y_sorted[p] - n_i * sig0
            w0 += w_p
            t3 += w_p * one_m_2p

        h = 1.0 + sig2 * w0
        inv_h = 1.0 / h
        s_tilde = math.sqrt(inv_h)

        for k in range(k_nodes):
            up = u_hat + s_tilde * v_nodes[k]
            u_prime[k] = up
            shift[k] = sigma_b * up
            ll_k[k] = c_tilde[k] - 0.5 * up * up
            sum_diff_k[k] = 0.0

        for p in range(start, end):
            e_i = eta_sorted[p]
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            y_minus_n = y_i - n_i
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z >= 0.0:
                    ez = math.exp(-z)
                    ll_k[k] += y_minus_n * z - n_i * math.log1p(ez)
                    sig = 1.0 / (1.0 + ez)
                else:
                    ez = math.exp(z)
                    ll_k[k] += y_i * z - n_i * math.log1p(ez)
                    sig = ez / (1.0 + ez)
                sum_diff_k[k] += y_i - n_i * sig

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            v = math.exp(ll_k[k] - m)
            pi_k[k] = v
            s_exp += v
        inv_s_exp = 1.0 / s_exp
        for k in range(k_nodes):
            pi_k[k] *= inv_s_exp

        alpha_u = 0.0
        alpha_s = 1.0 / s_tilde
        direct_sig = 0.0
        for k in range(k_nodes):
            pk = pi_k[k]
            rk = sigma_b * sum_diff_k[k] - u_prime[k]
            alpha_u += pk * rk
            alpha_s += pk * rk * v_nodes[k]
            direct_sig += pk * u_prime[k] * sum_diff_k[k]

        beta_h = -0.5 * s_tilde * inv_h * alpha_s
        beta_u = alpha_u + sig3 * t3 * beta_h

        g_sigma += (
            direct_sig
            + beta_u * ((r0 - sigma_b * u_hat * w0) * inv_h)
            + beta_h * (2.0 * sigma_b * w0 + sig2 * u_hat * t3)
        )

        coeff_w = -beta_u * sigma_b * inv_h
        coeff_t = beta_h * sig2
        for p in range(start, end):
            e_i = eta_sorted[p]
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
                d_eta_i += pi_k[k] * (y_i - n_i * sig)

            z0 = e_i + sigma_b * u_hat
            if z0 >= 0.0:
                ez0 = math.exp(-z0)
                inv0 = 1.0 / (1.0 + ez0)
                one_m_2p0 = (ez0 - 1.0) * inv0
            else:
                ez0 = math.exp(z0)
                inv0 = 1.0 / (1.0 + ez0)
                one_m_2p0 = (1.0 - ez0) * inv0
            w_p = n_i * ez0 * inv0 * inv0
            t_p = w_p * one_m_2p0
            g_eta[p] = scale * (d_eta_i + coeff_w * w_p + coeff_t * t_p)

    return g_eta, g_sigma * scale


@numba.njit(cache=True, nogil=True, fastmath=False)
def _aghq_binary_marginal_value_and_grads_contiguous_numba(
    eta_sorted: np.ndarray,
    sigma_b: float,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    v_nodes: np.ndarray,
    c_tilde: np.ndarray,
    const_sum: float,
) -> tuple[float, np.ndarray, float]:
    """Single-pass fused nogil L1-cache value + exact IFT analytical gradients for AGHQ."""
    n_obs = eta_sorted.shape[0]
    n_groups = group_ptr.shape[0] - 1
    k_nodes = v_nodes.shape[0]

    g_eta = np.zeros(n_obs, dtype=np.float64)
    if not math.isfinite(sigma_b) or sigma_b < 0.0 or sigma_b > 1e100:
        return -math.inf, g_eta, 0.0

    max_grp = 0
    for g in range(n_groups):
        sz = group_ptr[g + 1] - group_ptr[g]
        max_grp = max(max_grp, sz)

    u_prime = np.empty(k_nodes, dtype=np.float64)
    shift = np.empty(k_nodes, dtype=np.float64)
    ll_k = np.empty(k_nodes, dtype=np.float64)
    pi_k = np.empty(k_nodes, dtype=np.float64)
    sum_diff_k = np.empty(k_nodes, dtype=np.float64)
    diff_buf = np.empty((max(max_grp, 1), k_nodes), dtype=np.float64)
    w0_buf = np.empty(max(max_grp, 1), dtype=np.float64)
    t0_buf = np.empty(max(max_grp, 1), dtype=np.float64)

    sig2 = sigma_b * sigma_b
    sig3 = sig2 * sigma_b
    total_lp = const_sum
    g_sigma = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        ok, u_hat = _aghq_find_mode_contiguous_numba(
            eta_sorted, y_sorted, n_sorted, start, end, sigma_b
        )
        if not ok:
            g_eta[:] = 0.0
            return -math.inf, g_eta, 0.0

        r0 = 0.0
        w0 = 0.0
        t3 = 0.0
        for p in range(start, end):
            z0 = eta_sorted[p] + sigma_b * u_hat
            n_i = n_sorted[p]
            row_i = p - start
            if z0 >= 0.0:
                ez = math.exp(-z0)
                inv = 1.0 / (1.0 + ez)
                sig0 = inv
                one_m_2p = (ez - 1.0) * inv
            else:
                ez = math.exp(z0)
                inv = 1.0 / (1.0 + ez)
                sig0 = ez * inv
                one_m_2p = (1.0 - ez) * inv
            w_p = n_i * ez * inv * inv
            t_p = w_p * one_m_2p
            w0_buf[row_i] = w_p
            t0_buf[row_i] = t_p
            r0 += y_sorted[p] - n_i * sig0
            w0 += w_p
            t3 += t_p

        h = 1.0 + sig2 * w0
        inv_h = 1.0 / h
        s_tilde = math.sqrt(inv_h)

        for k in range(k_nodes):
            up = u_hat + s_tilde * v_nodes[k]
            u_prime[k] = up
            shift[k] = sigma_b * up
            ll_k[k] = c_tilde[k] - 0.5 * up * up
            sum_diff_k[k] = 0.0

        for p in range(start, end):
            e_i = eta_sorted[p]
            y_i = y_sorted[p]
            n_i = n_sorted[p]
            y_minus_n = y_i - n_i
            row_i = p - start
            for k in range(k_nodes):
                z = e_i + shift[k]
                if z >= 0.0:
                    ez = math.exp(-z)
                    ll_k[k] += y_minus_n * z - n_i * math.log1p(ez)
                    sig = 1.0 / (1.0 + ez)
                else:
                    ez = math.exp(z)
                    ll_k[k] += y_i * z - n_i * math.log1p(ez)
                    sig = ez / (1.0 + ez)
                d_pk = y_i - n_i * sig
                diff_buf[row_i, k] = d_pk
                sum_diff_k[k] += d_pk

        m = ll_k[0]
        for k in range(1, k_nodes):
            m = max(m, ll_k[k])
        s_exp = 0.0
        for k in range(k_nodes):
            v = math.exp(ll_k[k] - m)
            pi_k[k] = v
            s_exp += v
        total_lp += math.log(s_tilde) + m + math.log(s_exp)
        inv_s_exp = 1.0 / s_exp
        for k in range(k_nodes):
            pi_k[k] *= inv_s_exp

        alpha_u = 0.0
        alpha_s = 1.0 / s_tilde
        direct_sig = 0.0
        for k in range(k_nodes):
            pk = pi_k[k]
            rk = sigma_b * sum_diff_k[k] - u_prime[k]
            alpha_u += pk * rk
            alpha_s += pk * rk * v_nodes[k]
            direct_sig += pk * u_prime[k] * sum_diff_k[k]

        beta_h = -0.5 * s_tilde * inv_h * alpha_s
        beta_u = alpha_u + sig3 * t3 * beta_h

        g_sigma += (
            direct_sig
            + beta_u * ((r0 - sigma_b * u_hat * w0) * inv_h)
            + beta_h * (2.0 * sigma_b * w0 + sig2 * u_hat * t3)
        )

        coeff_w = -beta_u * sigma_b * inv_h
        coeff_t = beta_h * sig2
        for p in range(start, end):
            row_i = p - start
            d_eta_i = 0.0
            for k in range(k_nodes):
                d_eta_i += pi_k[k] * diff_buf[row_i, k]
            g_eta[p] = d_eta_i + coeff_w * w0_buf[row_i] + coeff_t * t0_buf[row_i]

    return total_lp, g_eta, g_sigma


class _AdaptiveGHBinaryMarginalContiguousGradOp(Op):
    """Exact analytical gradient Op (direct + IFT) for ``AdaptiveGHBinaryMarginalContiguousOp``."""

    def make_node(self, eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, gz):
        inputs = [
            pt.as_tensor_variable(eta_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(v_nodes, dtype="float64"),
            pt.as_tensor_variable(c_tilde, dtype="float64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inputs[0].type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        eta_s, sigma_b, y_s, n_s, g_ptr, v_n, c_t, gz = inputs
        g_eta, g_sig = _aghq_binary_marginal_grads_contiguous_numba(
            eta_s, float(sigma_b), y_s, n_s, g_ptr, v_n, c_t, float(gz)
        )
        outputs[0][0] = g_eta
        outputs[1][0] = np.asarray(g_sig, dtype=np.float64)


class AdaptiveGHBinaryMarginalContiguousOp(Op):
    """Single-pass fused nogil Numba Op returning ``(logp, g_eta, g_sigma)`` for AGHQ."""

    def make_node(
        self, eta_sorted, sigma_b, y_sorted, n_sorted, group_ptr, v_nodes, c_tilde, const_sum
    ):
        inputs = [
            pt.as_tensor_variable(eta_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(y_sorted, dtype="float64"),
            pt.as_tensor_variable(n_sorted, dtype="float64"),
            pt.as_tensor_variable(group_ptr, dtype="int64"),
            pt.as_tensor_variable(v_nodes, dtype="float64"),
            pt.as_tensor_variable(c_tilde, dtype="float64"),
            pt.as_tensor_variable(const_sum, dtype="float64"),
        ]
        outputs = [pt.dscalar().type(), inputs[0].type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        eta_s, sigma_b, y_s, n_s, g_ptr, v_n, c_t, const_sum = inputs
        lp, g_eta, g_sig = _aghq_binary_marginal_value_and_grads_contiguous_numba(
            eta_s, float(sigma_b), y_s, n_s, g_ptr, v_n, c_t, float(const_sum)
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)
        outputs[1][0] = g_eta
        outputs[2][0] = np.asarray(g_sig, dtype=np.float64)

    def connection_pattern(self, node):
        return [
            [True, False, False],
            [True, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
        ]

    def pullback(self, inputs, outputs, output_grads):
        gz = output_grads[0]
        disc = DisconnectedType()()
        return [gz * outputs[1], gz * outputs[2], disc, disc, disc, disc, disc, disc]


@numba_funcify.register(AdaptiveGHBinaryMarginalContiguousOp)
def _numba_funcify_aghq_binary_contiguous_logp(
    op: AdaptiveGHBinaryMarginalContiguousOp, **kwargs
):
    @numba.njit(nogil=True)
    def aghq_contig_val_grad_fn(eta_s, sigma_b, y_s, n_s, g_ptr, v_n, c_t, const_sum):
        lp, g_eta, g_sig = _aghq_binary_marginal_value_and_grads_contiguous_numba(
            eta_s, sigma_b.item(), y_s, n_s, g_ptr, v_n, c_t, const_sum.item()
        )
        out_lp = np.empty((), dtype=np.float64)
        out_lp[()] = lp
        out_sig = np.empty((), dtype=np.float64)
        out_sig[()] = g_sig
        return out_lp, g_eta, out_sig

    return aghq_contig_val_grad_fn


@numba_funcify.register(_AdaptiveGHBinaryMarginalContiguousGradOp)
def _numba_funcify_aghq_binary_contiguous_grad(
    op: _AdaptiveGHBinaryMarginalContiguousGradOp, **kwargs
):
    @numba.njit(nogil=True)
    def aghq_contig_grad_fn(eta_s, sigma_b, y_s, n_s, g_ptr, v_n, c_t, gz):
        g_eta, g_sig = _aghq_binary_marginal_grads_contiguous_numba(
            eta_s, sigma_b.item(), y_s, n_s, g_ptr, v_n, c_t, gz.item()
        )
        out_sig = np.empty((), dtype=np.float64)
        out_sig[()] = g_sig
        return g_eta, out_sig

    return aghq_contig_grad_fn


@numba.njit(cache=True, nogil=True, fastmath=False)
def _sherman_morrison_logp_contiguous_numba(
    mu_sorted: np.ndarray,
    sigma_b: float,
    sigma_eps: float,
    z_sorted: np.ndarray,
    w_sorted: np.ndarray,
    sse_sorted: np.ndarray,
    group_ptr: np.ndarray,
    jacobian_offset: float,
) -> float:
    """Forward-only nogil exact Sherman-Morrison Gaussian marginal logp on contiguous rows."""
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
            m_i = mu_sorted[p]
            if not math.isfinite(m_i):
                return -math.inf
            w_p = w_sorted[p]
            n_g += w_p
            r_sum += w_p * (z_sorted[p] - m_i)

        r_bar = r_sum / n_g
        s_g = 0.0
        for p in range(start, end):
            diff = (z_sorted[p] - mu_sorted[p]) - r_bar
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
def _sherman_morrison_grads_contiguous_numba(
    mu_sorted: np.ndarray,
    sigma_b: float,
    sigma_eps: float,
    z_sorted: np.ndarray,
    w_sorted: np.ndarray,
    sse_sorted: np.ndarray,
    group_ptr: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, float, float]:
    """Nogil exact analytical gradients for Sherman-Morrison marginalization on contiguous rows."""
    n_obs = mu_sorted.shape[0]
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
            m_i = mu_sorted[p]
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
            w_p = w_sorted[p]
            diff = (z_sorted[p] - mu_sorted[p]) - r_bar
            s_g += sse_sorted[p] + w_p * diff * diff
            g_mu[p] = scale * w_p * (diff * inv_ve + r_bar * inv_d)

        nr2 = n_g * r_bar * r_bar
        g_sb += sigma_b * n_g * inv_d * (nr2 * inv_d - 1.0)
        g_se += sigma_eps * (s_g * inv_ve2 - (n_g - 1.0) * inv_ve + nr2 * inv_d2 - inv_d)

    return g_mu, g_sb * scale, g_se * scale


@numba.njit(cache=True, nogil=True, fastmath=False)
def _sherman_morrison_value_and_grads_contiguous_numba(
    mu_sorted: np.ndarray,
    sigma_b: float,
    sigma_eps: float,
    z_sorted: np.ndarray,
    w_sorted: np.ndarray,
    sse_sorted: np.ndarray,
    group_ptr: np.ndarray,
    jacobian_offset: float,
) -> tuple[float, np.ndarray, float, float]:
    """Single-pass fused nogil exact Sherman-Morrison value + analytical gradients on contiguous rows."""
    n_obs = mu_sorted.shape[0]
    n_groups = group_ptr.shape[0] - 1

    g_mu = np.zeros(n_obs, dtype=np.float64)
    if (
        not math.isfinite(sigma_b)
        or sigma_b < 0.0
        or not math.isfinite(sigma_eps)
        or sigma_eps <= 0.0
    ):
        return -math.inf, g_mu, 0.0, 0.0

    var_b = sigma_b * sigma_b
    var_e = sigma_eps * sigma_eps
    inv_ve = 1.0 / var_e
    inv_ve2 = inv_ve * inv_ve
    log_ve = math.log(var_e)
    total_lp = -jacobian_offset
    g_sb = 0.0
    g_se = 0.0

    for g in range(n_groups):
        start = group_ptr[g]
        end = group_ptr[g + 1]
        n_g = 0.0
        r_sum = 0.0
        for p in range(start, end):
            m_i = mu_sorted[p]
            if not math.isfinite(m_i):
                g_mu[:] = 0.0
                return -math.inf, g_mu, 0.0, 0.0
            w_p = w_sorted[p]
            n_g += w_p
            r_sum += w_p * (z_sorted[p] - m_i)

        r_bar = r_sum / n_g
        denom = var_e + n_g * var_b
        inv_d = 1.0 / denom
        inv_d2 = inv_d * inv_d

        s_g = 0.0
        for p in range(start, end):
            w_p = w_sorted[p]
            diff = (z_sorted[p] - mu_sorted[p]) - r_bar
            s_g += sse_sorted[p] + w_p * diff * diff
            g_mu[p] = w_p * (diff * inv_ve + r_bar * inv_d)

        nr2 = n_g * r_bar * r_bar
        total_lp += (
            -0.5 * n_g * _LOG_2PI
            - 0.5 * (n_g - 1.0) * log_ve
            - 0.5 * math.log(denom)
            - 0.5 * s_g * inv_ve
            - 0.5 * nr2 * inv_d
        )
        g_sb += sigma_b * n_g * inv_d * (nr2 * inv_d - 1.0)
        g_se += sigma_eps * (s_g * inv_ve2 - (n_g - 1.0) * inv_ve + nr2 * inv_d2 - inv_d)

    return total_lp, g_mu, g_sb, g_se


class _ShermanMorrisonContiguousGradOp(Op):
    """Exact analytical gradient Op for ``ShermanMorrisonGaussianMarginalContiguousOp``."""

    def make_node(self, mu_sorted, sigma_b, sigma_eps, z_s, w_s, sse_s, g_ptr, gz):
        inputs = [
            pt.as_tensor_variable(mu_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(sigma_eps, dtype="float64"),
            pt.as_tensor_variable(z_s, dtype="float64"),
            pt.as_tensor_variable(w_s, dtype="float64"),
            pt.as_tensor_variable(sse_s, dtype="float64"),
            pt.as_tensor_variable(g_ptr, dtype="int64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inputs[0].type(), pt.dscalar().type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        mu_s, sb, se, z_s, w_s, sse_s, g_ptr, gz = inputs
        g_mu, g_sb, g_se = _sherman_morrison_grads_contiguous_numba(
            mu_s, float(sb), float(se), z_s, w_s, sse_s, g_ptr, float(gz)
        )
        outputs[0][0] = g_mu
        outputs[1][0] = np.asarray(g_sb, dtype=np.float64)
        outputs[2][0] = np.asarray(g_se, dtype=np.float64)


class ShermanMorrisonGaussianMarginalContiguousOp(Op):
    """Single-pass fused nogil Numba Op returning ``(logp, g_mu, g_sb, g_se)`` on contiguous rows."""

    def make_node(self, mu_sorted, sigma_b, sigma_eps, z_s, w_s, sse_s, g_ptr, jac_off):
        inputs = [
            pt.as_tensor_variable(mu_sorted, dtype="float64"),
            pt.as_tensor_variable(sigma_b, dtype="float64"),
            pt.as_tensor_variable(sigma_eps, dtype="float64"),
            pt.as_tensor_variable(z_s, dtype="float64"),
            pt.as_tensor_variable(w_s, dtype="float64"),
            pt.as_tensor_variable(sse_s, dtype="float64"),
            pt.as_tensor_variable(g_ptr, dtype="int64"),
            pt.as_tensor_variable(jac_off, dtype="float64"),
        ]
        outputs = [pt.dscalar().type(), inputs[0].type(), pt.dscalar().type(), pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        mu_s, sb, se, z_s, w_s, sse_s, g_ptr, jac_off = inputs
        lp, g_mu, g_sb, g_se = _sherman_morrison_value_and_grads_contiguous_numba(
            mu_s, float(sb), float(se), z_s, w_s, sse_s, g_ptr, float(jac_off)
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)
        outputs[1][0] = g_mu
        outputs[2][0] = np.asarray(g_sb, dtype=np.float64)
        outputs[3][0] = np.asarray(g_se, dtype=np.float64)

    def connection_pattern(self, node):
        return [
            [True, False, False, False],
            [True, False, False, False],
            [True, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ]

    def pullback(self, inputs, outputs, output_grads):
        gz = output_grads[0]
        disc = DisconnectedType()()
        return [gz * outputs[1], gz * outputs[2], gz * outputs[3], disc, disc, disc, disc, disc]


@numba_funcify.register(ShermanMorrisonGaussianMarginalContiguousOp)
def _numba_funcify_sm_contiguous_logp(op: ShermanMorrisonGaussianMarginalContiguousOp, **kwargs):
    @numba.njit(nogil=True)
    def sm_contig_val_grad_fn(mu_s, sb, se, z_s, w_s, sse_s, g_ptr, jac_off):
        lp, g_mu, g_sb, g_se = _sherman_morrison_value_and_grads_contiguous_numba(
            mu_s, sb.item(), se.item(), z_s, w_s, sse_s, g_ptr, jac_off.item()
        )
        out_lp = np.empty((), dtype=np.float64)
        out_lp[()] = lp
        out_sb = np.empty((), dtype=np.float64)
        out_sb[()] = g_sb
        out_se = np.empty((), dtype=np.float64)
        out_se[()] = g_se
        return out_lp, g_mu, out_sb, out_se

    return sm_contig_val_grad_fn


@numba_funcify.register(_ShermanMorrisonContiguousGradOp)
def _numba_funcify_sm_contiguous_grad(op: _ShermanMorrisonContiguousGradOp, **kwargs):
    @numba.njit(nogil=True)
    def sm_contig_grad_fn(mu_s, sb, se, z_s, w_s, sse_s, g_ptr, gz):
        g_mu, g_sb, g_se = _sherman_morrison_grads_contiguous_numba(
            mu_s, sb.item(), se.item(), z_s, w_s, sse_s, g_ptr, gz.item()
        )
        out_sb = np.empty((), dtype=np.float64)
        out_se = np.empty((), dtype=np.float64)
        out_sb[()] = g_sb
        out_se[()] = g_se
        return g_mu, out_sb, out_se

    return sm_contig_grad_fn


@numba.njit(cache=True, nogil=True, fastmath=False)
def _aghq_sample_group_intercepts_numba(
    eta_draws_sorted: np.ndarray,
    sigma_b_draws: np.ndarray,
    y_sorted: np.ndarray,
    n_sorted: np.ndarray,
    group_ptr: np.ndarray,
    active_group_ids: np.ndarray,
    v_nodes: np.ndarray,
    c_tilde: np.ndarray,
    u_rand: np.ndarray,
    prior_z: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast nogil AGHQ conditional posterior recovery (mean, var, draws) for marginalized binary intercepts."""
    n_draws = eta_draws_sorted.shape[0]
    n_active = group_ptr.shape[0] - 1
    k_nodes = v_nodes.shape[0]

    post_mean = np.zeros((n_draws, n_groups), dtype=np.float64)
    post_var = np.empty((n_draws, n_groups), dtype=np.float64)
    b_draws = np.empty((n_draws, n_groups), dtype=np.float64)

    for s in range(n_draws):
        sb = sigma_b_draws[s]
        sb2 = sb * sb
        for g in range(n_groups):
            post_var[s, g] = sb2
            b_draws[s, g] = sb * prior_z[s, g]

    b_nodes = np.empty(k_nodes, dtype=np.float64)
    ll_k = np.empty(k_nodes, dtype=np.float64)
    pi_k = np.empty(k_nodes, dtype=np.float64)

    for s in range(n_draws):
        sb = sigma_b_draws[s]
        sig2 = sb * sb
        eta_row = eta_draws_sorted[s]
        for a in range(n_active):
            gid = active_group_ids[a]
            start = group_ptr[a]
            end = group_ptr[a + 1]
            if sb <= 0.0:
                post_mean[s, gid] = 0.0
                post_var[s, gid] = 0.0
                b_draws[s, gid] = 0.0
                continue

            ok, u_hat = _aghq_find_mode_contiguous_numba(
                eta_row, y_sorted, n_sorted, start, end, sb
            )
            if not ok:
                continue

            w0 = 0.0
            for p in range(start, end):
                z0 = eta_row[p] + sb * u_hat
                if z0 >= 0.0:
                    ez = math.exp(-z0)
                    inv = 1.0 / (1.0 + ez)
                else:
                    ez = math.exp(z0)
                    inv = 1.0 / (1.0 + ez)
                w0 += n_sorted[p] * ez * inv * inv

            s_tilde = 1.0 / math.sqrt(1.0 + sig2 * w0)
            for k in range(k_nodes):
                up = u_hat + s_tilde * v_nodes[k]
                b_nodes[k] = sb * up
                ll_k[k] = c_tilde[k] - 0.5 * up * up

            for p in range(start, end):
                e_i = eta_row[p]
                y_i = y_sorted[p]
                n_i = n_sorted[p]
                y_minus_n = y_i - n_i
                for k in range(k_nodes):
                    z = e_i + b_nodes[k]
                    if z >= 0.0:
                        ll_k[k] += y_minus_n * z - n_i * math.log1p(math.exp(-z))
                    else:
                        ll_k[k] += y_i * z - n_i * math.log1p(math.exp(z))

            m = ll_k[0]
            for k in range(1, k_nodes):
                m = max(m, ll_k[k])
            s_exp = 0.0
            for k in range(k_nodes):
                v = math.exp(ll_k[k] - m)
                pi_k[k] = v
                s_exp += v
            inv_s = 1.0 / s_exp
            mean_g = 0.0
            for k in range(k_nodes):
                pi_k[k] *= inv_s
                mean_g += pi_k[k] * b_nodes[k]
            var_g = 0.0
            for k in range(k_nodes):
                d = b_nodes[k] - mean_g
                var_g += pi_k[k] * d * d
            post_mean[s, gid] = mean_g
            post_var[s, gid] = var_g

            # Inverse-CDF sample from normalized AGHQ discrete conditional posterior
            target_u = u_rand[s, gid]
            cdf = 0.0
            chosen = b_nodes[k_nodes - 1]
            for k in range(k_nodes):
                cdf += pi_k[k]
                if target_u <= cdf:
                    chosen = b_nodes[k]
                    break
            b_draws[s, gid] = chosen

    return post_mean, post_var, b_draws


_GH_BINARY_OP = GaussHermiteBinaryMarginalOp()
_GH_BINARY_CONTIGUOUS_OP = GaussHermiteBinaryMarginalContiguousOp()
_AGHQ_BINARY_CONTIGUOUS_OP = AdaptiveGHBinaryMarginalContiguousOp()
_SM_GAUSSIAN_OP = ShermanMorrisonGaussianMarginalOp()
_SM_GAUSSIAN_CONTIGUOUS_OP = ShermanMorrisonGaussianMarginalContiguousOp()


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
    already_sorted: bool = False,
    force_permuted: bool = False,
    adaptive: bool = False,
):
    """Build fused nogil Numba PyTensor scalar logp node for GH/AGHQ binary/binomial marginalization.

    When ``already_sorted=True`` (or when ``group_idx`` is already non-decreasing and
    ``force_permuted=False``), dispatches to the zero-indirection contiguous Op without
    ``perm[p]`` gather/scatter inside the Numba loop. Set ``adaptive=True`` for mode-centered
    Adaptive Gauss-Hermite Quadrature (AGHQ) with exact Implicit-Function-Theorem gradients.
    """
    if already_sorted and force_permuted:
        raise ValueError("already_sorted=True and force_permuted=True are mutually exclusive.")
    y_arr = np.asarray(y_obs, dtype=np.float64)
    n_arr = np.ones_like(y_arr) if n_trials is None else np.asarray(n_trials, dtype=np.float64)
    u_arr = np.ascontiguousarray(u_nodes, dtype=np.float64)
    lw_arr = np.ascontiguousarray(log_w, dtype=np.float64)

    if adaptive:
        c_tilde = np.ascontiguousarray(lw_arr + 0.5 * u_arr * u_arr, dtype=np.float64)
        if already_sorted or is_group_sorted(group_idx):
            group_ptr = prepare_contiguous_group_ptr(group_idx, n_groups)
            return _AGHQ_BINARY_CONTIGUOUS_OP(
                eta_obs,
                sigma_b,
                np.ascontiguousarray(y_arr, dtype=np.float64),
                np.ascontiguousarray(n_arr, dtype=np.float64),
                group_ptr,
                u_arr,
                c_tilde,
                float(const_sum),
            )[0]
        perm, group_ptr = prepare_group_slices(group_idx, n_groups)
        eta_sorted = pt.as_tensor_variable(eta_obs, dtype="float64")[
            pt.as_tensor_variable(perm, dtype="int64")
        ]
        return _AGHQ_BINARY_CONTIGUOUS_OP(
            eta_sorted,
            sigma_b,
            np.ascontiguousarray(y_arr[perm], dtype=np.float64),
            np.ascontiguousarray(n_arr[perm], dtype=np.float64),
            group_ptr,
            u_arr,
            c_tilde,
            float(const_sum),
        )[0]

    if already_sorted or (not force_permuted and is_group_sorted(group_idx)):
        group_ptr = prepare_contiguous_group_ptr(group_idx, n_groups)
        return _GH_BINARY_CONTIGUOUS_OP(
            eta_obs,
            sigma_b,
            np.ascontiguousarray(y_arr, dtype=np.float64),
            np.ascontiguousarray(n_arr, dtype=np.float64),
            group_ptr,
            u_arr,
            lw_arr,
            float(const_sum),
        )[0]

    perm, group_ptr = prepare_group_slices(group_idx, n_groups)
    return _GH_BINARY_OP(
        eta_obs,
        sigma_b,
        np.ascontiguousarray(y_arr[perm], dtype=np.float64),
        np.ascontiguousarray(n_arr[perm], dtype=np.float64),
        perm,
        group_ptr,
        u_arr,
        lw_arr,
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
    already_sorted: bool = False,
    force_permuted: bool = False,
):
    """Build fused nogil Numba PyTensor scalar logp node for exact Sherman-Morrison marginalization.

    When ``already_sorted=True`` (or when ``group_idx`` is already non-decreasing and
    ``force_permuted=False``), dispatches to the zero-indirection contiguous Op.
    """
    if already_sorted and force_permuted:
        raise ValueError("already_sorted=True and force_permuted=True are mutually exclusive.")
    z_arr = np.asarray(z_obs, dtype=np.float64)
    w_arr = np.ones_like(z_arr) if cell_n is None else np.asarray(cell_n, dtype=np.float64)
    sse_arr = np.zeros_like(z_arr) if cell_sse is None else np.asarray(cell_sse, dtype=np.float64)

    if already_sorted or (not force_permuted and is_group_sorted(group_idx)):
        group_ptr = prepare_contiguous_group_ptr(group_idx, n_groups)
        return _SM_GAUSSIAN_CONTIGUOUS_OP(
            mu_obs,
            sigma_b,
            sigma_eps,
            np.ascontiguousarray(z_arr, dtype=np.float64),
            np.ascontiguousarray(w_arr, dtype=np.float64),
            np.ascontiguousarray(sse_arr, dtype=np.float64),
            group_ptr,
            float(jacobian_offset),
        )[0]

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
