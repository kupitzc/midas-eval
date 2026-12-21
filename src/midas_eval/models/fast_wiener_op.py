"""Low-allocation fused Numba Navarro-Fuss Wiener FPT PyTensor Op with analytical gradients.

Exploits Colin Kupitz's `UQmat` / `UQindex` unique design-cell compression directly inside
a single fused Numba machine-code kernel:
  - Accepts cell-level parameters `(alpha_uq, beta_uq, tau_uq, delta_uq)` of length `NUQ`
    together with explicit observed trial arrays `(rt_obs, resp_upper, uq_index)`
  - Evaluates ONLY the active small-time (`tt < 0.25`) or large-time (`tt >= 0.25`)
    Navarro & Fuss (2009) expansion per trial in the shifted log domain (preventing
    supported-tail float64 underflow) without trial-by-series intermediate tensors
  - Accumulates analytical partial derivatives of the implemented series directly into
    length-`NUQ` gradient arrays, with order-invariant support rejection (`-inf` logp and
    all-zero gradients) and sound PyTensor Op identity
"""

from __future__ import annotations

import hashlib
import math

import numba
import numpy as np
import pytensor.tensor as pt
from pytensor.gradient import DisconnectedType
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.link.numba.dispatch import numba_funcify

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_PI = math.log(math.pi)


def _compute_data_key(
    rt_obs: np.ndarray,
    resp_upper: np.ndarray,
    uq_index: np.ndarray,
) -> tuple[int, int, int, str]:
    """Return an immutable content digest uniquely identifying bound trial arrays."""
    h = hashlib.sha256()
    h.update(rt_obs.tobytes())
    h.update(resp_upper.tobytes())
    h.update(uq_index.tobytes())
    return (int(rt_obs.shape[0]), int(resp_upper.shape[0]), int(uq_index.shape[0]), h.hexdigest())


@numba.njit(cache=True)
def _wiener_uq_logp_and_grads_numba(
    alpha_uq: np.ndarray,
    beta_uq: np.ndarray,
    tau_uq: np.ndarray,
    delta_uq: np.ndarray,
    rt_obs: np.ndarray,
    resp_upper: np.ndarray,
    uq_index: np.ndarray,
    k_small: int = 4,
    k_large: int = 6,
    lapse_prob: float = 0.0,
    lapse_rt_max: float = 10.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute summed Wiener log-likelihood and analytical gradients w.r.t. UQ cells.

    Supports an optional Ratcliff-Tuerlinckx uniform lapse/contaminant mixture when
    `0 < lapse_prob < 1`:
        f_mix(rt, resp) = (1 - lapse_prob) * f_Wiener(rt, resp) + lapse_prob / (2 * lapse_rt_max)
    with exact analytical chain-rule gradient weighting `w_wiener = P(non-lapse | rt, resp)`.
    When `lapse_prob == 0.0` (default), evaluates the pure 4-parameter Wiener density identically.
    """
    n_uq = alpha_uq.shape[0]
    n_trials = rt_obs.shape[0]

    g_alpha = np.zeros(n_uq, dtype=np.float64)
    g_beta = np.zeros(n_uq, dtype=np.float64)
    g_tau = np.zeros(n_uq, dtype=np.float64)
    g_delta = np.zeros(n_uq, dtype=np.float64)

    use_lapse = lapse_prob > 0.0
    if use_lapse:
        if not (0.0 < lapse_prob < 1.0 and lapse_rt_max > 0.0 and math.isfinite(lapse_rt_max)):
            return -math.inf, g_alpha, g_beta, g_tau, g_delta
        log_1m_eps = math.log(1.0 - lapse_prob)
        log_lapse_term = math.log(lapse_prob) - math.log(2.0 * lapse_rt_max)
    else:
        log_1m_eps = 0.0
        log_lapse_term = -math.inf

    total_lp = 0.0
    pi = math.pi
    pi2 = pi * pi

    for i in range(n_trials):
        u = uq_index[i]
        if u < 0 or u >= n_uq:
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        a = alpha_uq[u]
        b = beta_uq[u]
        tau = tau_uq[u]
        d = delta_uq[u]
        rt_i = rt_obs[i]

        if not (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isfinite(tau)
            and math.isfinite(d)
            and math.isfinite(rt_i)
        ):
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        if a <= 1e-9 or b <= 1e-9 or b >= 1.0 - 1e-9:
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        t = rt_i - tau
        if t <= 1e-12:
            if use_lapse and 0.0 < rt_i <= lapse_rt_max:
                total_lp += log_lapse_term
                continue
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        if resp_upper[i]:
            w = 1.0 - b
            v = -d
            sign_w = -1.0
            sign_v = -1.0
        else:
            w = b
            v = d
            sign_w = 1.0
            sign_v = 1.0

        inv_a = 1.0 / a
        inv_a2 = inv_a * inv_a
        tt = t * inv_a2
        if tt <= 1e-150 or not math.isfinite(tt):
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        # Log prefactor and its analytical partial derivatives
        lp_pre = -v * a * w - 0.5 * v * v * t - 2.0 * math.log(a)
        dlp_dv = -a * w - v * t
        dlp_da_pre = -v * w - 2.0 * inv_a
        dlp_dw_pre = -v * a
        dlp_dtau_pre = 0.5 * v * v

        if tt < 0.25:
            # Small-time Navarro-Fuss expansion in shifted log domain.
            # For all w in (0, 1), k=0 maximizes -(w + 2k)^2 / (2*tt), with shift:
            #   m_s = -0.5 * w^2 / tt
            #   e_k - m_s = -2 * k * (w + k) / tt <= 0  (exact, zero cancellation).
            # The shift cancels identically inside the derivative ratios.
            inv_tt = 1.0 / tt
            m_s = -0.5 * w * w * inv_tt
            s_val = 0.0
            s_u3 = 0.0
            s_dw = 0.0
            for k in range(-k_small, k_small + 1):
                uk = w + 2.0 * k
                uk2 = uk * uk
                delta_exp = -2.0 * k * (w + k) * inv_tt
                ek = math.exp(delta_exp)
                s_val += uk * ek
                s_u3 += uk * uk2 * ek
                s_dw += (1.0 - uk2 * inv_tt) * ek

            if s_val <= 0.0 or not math.isfinite(s_val):
                g_alpha[:] = 0.0
                g_beta[:] = 0.0
                g_tau[:] = 0.0
                g_delta[:] = 0.0
                return -math.inf, g_alpha, g_beta, g_tau, g_delta

            lp_norm = -0.5 * _LOG_2PI - 1.5 * math.log(tt) + m_s + math.log(s_val)
            d_lpn_dtt = -1.5 * inv_tt + 0.5 * inv_tt * inv_tt * (s_u3 / s_val)
            d_lpn_dw = s_dw / s_val
        else:
            # Large-time Navarro-Fuss expansion in shifted log domain.
            # k=1 strictly maximizes -0.5 * k^2 * pi^2 * tt for all k >= 1:
            #   m_l = -0.5 * pi^2 * tt
            #   e_k - m_l = -0.5 * (k^2 - 1) * pi^2 * tt <= 0.
            m_l = -0.5 * pi2 * tt
            l_val = 0.0
            l_dtt = 0.0
            l_dw = 0.0
            for k in range(1, k_large + 1):
                kpi = k * pi
                kpi2 = kpi * kpi
                delta_exp = -0.5 * (k * k - 1.0) * pi2 * tt
                ek = math.exp(delta_exp)
                sk = math.sin(kpi * w)
                ck = math.cos(kpi * w)
                term = k * ek * sk
                l_val += term
                l_dtt -= 0.5 * kpi2 * term
                l_dw += k * kpi * ek * ck

            if l_val <= 0.0 or not math.isfinite(l_val):
                g_alpha[:] = 0.0
                g_beta[:] = 0.0
                g_tau[:] = 0.0
                g_delta[:] = 0.0
                return -math.inf, g_alpha, g_beta, g_tau, g_delta

            lp_norm = _LOG_PI + m_l + math.log(l_val)
            d_lpn_dtt = l_dtt / l_val
            d_lpn_dw = l_dw / l_val

        trial_lp = lp_pre + lp_norm
        if not (
            math.isfinite(trial_lp)
            and math.isfinite(d_lpn_dtt)
            and math.isfinite(d_lpn_dw)
        ):
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta

        if use_lapse:
            if rt_i <= 0.0 or rt_i > lapse_rt_max:
                g_alpha[:] = 0.0
                g_beta[:] = 0.0
                g_tau[:] = 0.0
                g_delta[:] = 0.0
                return -math.inf, g_alpha, g_beta, g_tau, g_delta
            lw = log_1m_eps + trial_lp
            m_mix = max(lw, log_lapse_term)
            mixed_lp = m_mix + math.log(math.exp(lw - m_mix) + math.exp(log_lapse_term - m_mix))
            w_scale = math.exp(lw - mixed_lp)
            total_lp += mixed_lp
        else:
            w_scale = 1.0
            total_lp += trial_lp

        # Chain rule from (tt, w, v) -> (alpha, beta, tau, delta)
        # dtt/dalpha = -2 * tt / a ; dtt/dtau = -1 / a^2
        g_alpha[u] += w_scale * (dlp_da_pre + d_lpn_dtt * (-2.0 * tt * inv_a))
        g_beta[u] += w_scale * ((dlp_dw_pre + d_lpn_dw) * sign_w)
        g_tau[u] += w_scale * (dlp_dtau_pre + d_lpn_dtt * (-inv_a2))
        g_delta[u] += w_scale * (dlp_dv * sign_v)

    return total_lp, g_alpha, g_beta, g_tau, g_delta


class _WienerUQGradOp(Op):
    """Analytical vector-Jacobian product Op for `WienerUQLogpOp`.

    Takes all observed trial arrays `(rt_obs, resp_upper, uq_index)` as explicit
    PyTensor graph inputs so Op identity and CSE graph rewrites are strictly sound.
    """

    __props__ = ("k_small", "k_large", "lapse_prob", "lapse_rt_max")

    def __init__(
        self,
        k_small: int = 4,
        k_large: int = 6,
        lapse_prob: float = 0.0,
        lapse_rt_max: float = 10.0,
    ) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.lapse_prob = float(lapse_prob)
        self.lapse_rt_max = float(lapse_rt_max)

    def make_node(self, alpha_uq, beta_uq, tau_uq, delta_uq, rt_obs, resp_upper, uq_index, gz):
        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inp.type() for inp in inputs[:4]]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, rt_obs, resp_upper, uq_index, gz = inputs
        _, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(
            a,
            b,
            tau,
            d,
            rt_obs,
            resp_upper,
            uq_index,
            self.k_small,
            self.k_large,
            self.lapse_prob,
            self.lapse_rt_max,
        )
        scale = float(gz)
        outputs[0][0] = ga * scale
        outputs[1][0] = gb * scale
        outputs[2][0] = gt * scale
        outputs[3][0] = gd * scale


class WienerUQLogpOp(Op):
    """Fused Numba Navarro-Fuss summed log-likelihood Op indexed over UQ cells.

    Supports both:
      1. Stateless explicit-input usage (recommended):
         `op = WienerUQLogpOp(k_small=4, k_large=6)`
         `op(alpha_uq, beta_uq, tau_uq, delta_uq, rt_obs, resp_upper, uq_index)`
      2. Bound-data convenience usage (backwards-compatible):
         `op = WienerUQLogpOp(rt_obs, resp_upper, uq_index, k_small=4, k_large=6)`
         `op(alpha_uq, beta_uq, tau_uq, delta_uq)`

    In both modes, observed data enter the PyTensor graph as explicit inputs, and
    bound instances include an immutable content digest in `__props__` so instances
    with different datasets never compare equal or merge under PyTensor CSE rewrites.
    """

    __props__ = ("k_small", "k_large", "lapse_prob", "lapse_rt_max", "_data_key")

    def __init__(
        self,
        rt_obs: np.ndarray | None = None,
        resp_upper: np.ndarray | None = None,
        uq_index: np.ndarray | None = None,
        k_small: int = 4,
        k_large: int = 6,
        lapse_prob: float = 0.0,
        lapse_rt_max: float = 10.0,
    ) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.lapse_prob = float(lapse_prob)
        self.lapse_rt_max = float(lapse_rt_max)
        if not (0.0 <= self.lapse_prob < 1.0):
            raise ValueError("lapse_prob must satisfy 0.0 <= lapse_prob < 1.0.")
        if self.lapse_prob > 0.0 and self.lapse_rt_max <= 0.0:
            raise ValueError("lapse_rt_max must be strictly positive when lapse_prob > 0.")
        has_any = (rt_obs is not None) or (resp_upper is not None) or (uq_index is not None)
        has_all = (rt_obs is not None) and (resp_upper is not None) and (uq_index is not None)
        if has_any and not has_all:
            raise ValueError("Provide all three of (rt_obs, resp_upper, uq_index) or none.")

        if has_all:
            self.rt_obs: np.ndarray | None = np.ascontiguousarray(rt_obs, dtype=np.float64)
            self.resp_upper: np.ndarray | None = np.ascontiguousarray(resp_upper, dtype=np.bool_)
            self.uq_index: np.ndarray | None = np.ascontiguousarray(uq_index, dtype=np.int64)
            self._data_key: tuple[int, int, int, str] | None = _compute_data_key(
                self.rt_obs, self.resp_upper, self.uq_index
            )
        else:
            self.rt_obs = None
            self.resp_upper = None
            self.uq_index = None
            self._data_key = None

        self._grad_op = _WienerUQGradOp(
            self.k_small,
            self.k_large,
            self.lapse_prob,
            self.lapse_rt_max,
        )

    def make_node(
        self,
        alpha_uq,
        beta_uq,
        tau_uq,
        delta_uq,
        rt_obs=None,
        resp_upper=None,
        uq_index=None,
    ):
        if rt_obs is None and resp_upper is None and uq_index is None:
            if self.rt_obs is None or self.resp_upper is None or self.uq_index is None:
                raise ValueError(
                    "Stateless WienerUQLogpOp requires explicit (rt_obs, resp_upper, uq_index) inputs."
                )
            rt_obs = self.rt_obs
            resp_upper = self.resp_upper
            uq_index = self.uq_index
        elif rt_obs is None or resp_upper is None or uq_index is None:
            raise ValueError("Provide all three of (rt_obs, resp_upper, uq_index) or omit all three.")

        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
        ]
        outputs = [pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, rt_obs, resp_upper, uq_index = inputs
        lp, _, _, _, _ = _wiener_uq_logp_and_grads_numba(
            a,
            b,
            tau,
            d,
            rt_obs,
            resp_upper,
            uq_index,
            self.k_small,
            self.k_large,
            self.lapse_prob,
            self.lapse_rt_max,
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)

    def connection_pattern(self, node):
        # Differentiable w.r.t. (alpha_uq, beta_uq, tau_uq, delta_uq);
        # disconnected from observed trial arrays (rt_obs, resp_upper, uq_index).
        return [[True], [True], [True], [True], [False], [False], [False]]

    def pullback(self, inputs, outputs, output_grads):
        a, b, tau, d, rt_obs, resp_upper, uq_index = inputs
        gz = output_grads[0]
        ga, gb, gt, gd = self._grad_op(a, b, tau, d, rt_obs, resp_upper, uq_index, gz)
        disc = DisconnectedType()()
        return [ga, gb, gt, gd, disc, disc, disc]


@numba_funcify.register(WienerUQLogpOp)
def _numba_funcify_wiener_uq_logp(op: WienerUQLogpOp, **kwargs):
    k_small = op.k_small
    k_large = op.k_large
    lapse_prob = op.lapse_prob
    lapse_rt_max = op.lapse_rt_max

    @numba.njit
    def wiener_logp_fn(a, b, tau, d, rt_obs, resp_upper, uq_index):
        lp, _, _, _, _ = _wiener_uq_logp_and_grads_numba(
            a, b, tau, d, rt_obs, resp_upper, uq_index, k_small, k_large, lapse_prob, lapse_rt_max
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return wiener_logp_fn


@numba_funcify.register(_WienerUQGradOp)
def _numba_funcify_wiener_uq_grad(op: _WienerUQGradOp, **kwargs):
    k_small = op.k_small
    k_large = op.k_large
    lapse_prob = op.lapse_prob
    lapse_rt_max = op.lapse_rt_max

    @numba.njit
    def wiener_grad_fn(a, b, tau, d, rt_obs, resp_upper, uq_index, gz):
        _, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(
            a, b, tau, d, rt_obs, resp_upper, uq_index, k_small, k_large, lapse_prob, lapse_rt_max
        )
        scale = gz.item()
        return ga * scale, gb * scale, gt * scale, gd * scale

    return wiener_grad_fn


@numba.njit(cache=True)
def _wiener_uq_lapse_logp_and_grads_numba(
    alpha_uq: np.ndarray,
    beta_uq: np.ndarray,
    tau_uq: np.ndarray,
    delta_uq: np.ndarray,
    lapse_uq: np.ndarray,
    rt_obs: np.ndarray,
    resp_upper: np.ndarray,
    uq_index: np.ndarray,
    k_small: int = 4,
    k_large: int = 6,
    lapse_rt_max: float = 10.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused Navarro-Fuss Wiener + per-cell learned uniform lapse ("whoopsie") kernel.

    Evaluates:
        f_mix(rt, resp) = (1 - eps_u) * f_Wiener(rt, resp; a_u, b_u, tau_u, d_u) + eps_u / (2 * lapse_rt_max)
    with exact analytical gradients w.r.t. `(alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq)`.
    """
    n_uq = alpha_uq.shape[0]
    n_trials = rt_obs.shape[0]

    g_alpha = np.zeros(n_uq, dtype=np.float64)
    g_beta = np.zeros(n_uq, dtype=np.float64)
    g_tau = np.zeros(n_uq, dtype=np.float64)
    g_delta = np.zeros(n_uq, dtype=np.float64)
    g_lapse = np.zeros(n_uq, dtype=np.float64)

    if not (lapse_rt_max > 0.0 and math.isfinite(lapse_rt_max)):
        return -math.inf, g_alpha, g_beta, g_tau, g_delta, g_lapse

    log_2T = math.log(2.0 * lapse_rt_max)
    total_lp = 0.0
    pi = math.pi
    pi2 = pi * pi

    for i in range(n_trials):
        u = uq_index[i]
        if u < 0 or u >= n_uq:
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            g_lapse[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta, g_lapse

        a = alpha_uq[u]
        b = beta_uq[u]
        tau = tau_uq[u]
        d = delta_uq[u]
        eps = lapse_uq[u]
        rt_i = rt_obs[i]

        if not (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isfinite(tau)
            and math.isfinite(d)
            and math.isfinite(eps)
            and math.isfinite(rt_i)
        ):
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            g_lapse[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta, g_lapse

        if a <= 1e-9 or b <= 1e-9 or b >= 1.0 - 1e-9 or eps <= 1e-12 or eps >= 1.0 - 1e-12:
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            g_lapse[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta, g_lapse

        if rt_i <= 0.0 or rt_i > lapse_rt_max:
            g_alpha[:] = 0.0
            g_beta[:] = 0.0
            g_tau[:] = 0.0
            g_delta[:] = 0.0
            g_lapse[:] = 0.0
            return -math.inf, g_alpha, g_beta, g_tau, g_delta, g_lapse

        log_1m_eps = math.log(1.0 - eps)
        log_lapse_term = math.log(eps) - log_2T

        t = rt_i - tau
        if t <= 1e-12:
            total_lp += log_lapse_term
            g_lapse[u] += 1.0 / eps
            continue

        if resp_upper[i]:
            w = 1.0 - b
            v = -d
            sign_w = -1.0
            sign_v = -1.0
        else:
            w = b
            v = d
            sign_w = 1.0
            sign_v = 1.0

        inv_a = 1.0 / a
        inv_a2 = inv_a * inv_a
        tt = t * inv_a2
        if tt <= 1e-150 or not math.isfinite(tt):
            total_lp += log_lapse_term
            g_lapse[u] += 1.0 / eps
            continue

        lp_pre = -v * a * w - 0.5 * v * v * t - 2.0 * math.log(a)
        dlp_dv = -a * w - v * t
        dlp_da_pre = -v * w - 2.0 * inv_a
        dlp_dw_pre = -v * a
        dlp_dtau_pre = 0.5 * v * v

        if tt < 0.25:
            inv_tt = 1.0 / tt
            m_s = -0.5 * w * w * inv_tt
            s_val = 0.0
            s_u3 = 0.0
            s_dw = 0.0
            for k in range(-k_small, k_small + 1):
                uk = w + 2.0 * k
                uk2 = uk * uk
                delta_exp = -2.0 * k * (w + k) * inv_tt
                ek = math.exp(delta_exp)
                s_val += uk * ek
                s_u3 += uk * uk2 * ek
                s_dw += (1.0 - uk2 * inv_tt) * ek
            if s_val <= 0.0 or not math.isfinite(s_val):
                total_lp += log_lapse_term
                g_lapse[u] += 1.0 / eps
                continue
            lp_norm = -0.5 * _LOG_2PI - 1.5 * math.log(tt) + m_s + math.log(s_val)
            d_lpn_dtt = -1.5 * inv_tt + 0.5 * inv_tt * inv_tt * (s_u3 / s_val)
            d_lpn_dw = s_dw / s_val
        else:
            m_l = -0.5 * pi2 * tt
            l_val = 0.0
            l_dtt = 0.0
            l_dw = 0.0
            for k in range(1, k_large + 1):
                kpi = k * pi
                kpi2 = kpi * kpi
                delta_exp = -0.5 * (k * k - 1.0) * pi2 * tt
                ek = math.exp(delta_exp)
                sk = math.sin(kpi * w)
                ck = math.cos(kpi * w)
                term = k * ek * sk
                l_val += term
                l_dtt -= 0.5 * kpi2 * term
                l_dw += k * kpi * ek * ck
            if l_val <= 0.0 or not math.isfinite(l_val):
                total_lp += log_lapse_term
                g_lapse[u] += 1.0 / eps
                continue
            lp_norm = _LOG_PI + m_l + math.log(l_val)
            d_lpn_dtt = l_dtt / l_val
            d_lpn_dw = l_dw / l_val

        trial_lp = lp_pre + lp_norm
        if not (math.isfinite(trial_lp) and math.isfinite(d_lpn_dtt) and math.isfinite(d_lpn_dw)):
            total_lp += log_lapse_term
            g_lapse[u] += 1.0 / eps
            continue

        lw = log_1m_eps + trial_lp
        m_mix = max(lw, log_lapse_term)
        mixed_lp = m_mix + math.log(math.exp(lw - m_mix) + math.exp(log_lapse_term - m_mix))
        w_scale = math.exp(lw - mixed_lp)
        w_lapse = 1.0 - w_scale
        total_lp += mixed_lp

        g_alpha[u] += w_scale * (dlp_da_pre + d_lpn_dtt * (-2.0 * tt * inv_a))
        g_beta[u] += w_scale * ((dlp_dw_pre + d_lpn_dw) * sign_w)
        g_tau[u] += w_scale * (dlp_dtau_pre + d_lpn_dtt * (-inv_a2))
        g_delta[u] += w_scale * (dlp_dv * sign_v)
        g_lapse[u] += (w_lapse / eps) - (w_scale / (1.0 - eps))

    return total_lp, g_alpha, g_beta, g_tau, g_delta, g_lapse


class _WienerUQLapseGradOp(Op):
    __props__ = ("k_small", "k_large", "lapse_rt_max")

    def __init__(self, k_small: int = 4, k_large: int = 6, lapse_rt_max: float = 10.0) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.lapse_rt_max = float(lapse_rt_max)

    def make_node(self, alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq, rt_obs, resp_upper, uq_index, gz):
        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(lapse_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inp.type() for inp in inputs[:5]]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index, gz = inputs
        _, ga, gb, gt, gd, ge = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, self.k_small, self.k_large, self.lapse_rt_max
        )
        scale = float(gz)
        outputs[0][0] = ga * scale
        outputs[1][0] = gb * scale
        outputs[2][0] = gt * scale
        outputs[3][0] = gd * scale
        outputs[4][0] = ge * scale


class WienerUQLapseLogpOp(Op):
    """Fused Numba Wiener FPT + learnable per-cell uniform lapse Op for PyMC 6 + nutpie."""

    __props__ = ("k_small", "k_large", "lapse_rt_max")

    def __init__(self, k_small: int = 4, k_large: int = 6, lapse_rt_max: float = 10.0) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.lapse_rt_max = float(lapse_rt_max)
        if self.lapse_rt_max <= 0.0:
            raise ValueError("lapse_rt_max must be strictly positive.")
        self._grad_op = _WienerUQLapseGradOp(self.k_small, self.k_large, self.lapse_rt_max)

    def make_node(self, alpha_uq, beta_uq, tau_uq, delta_uq, lapse_uq, rt_obs, resp_upper, uq_index):
        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(lapse_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
        ]
        outputs = [pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index = inputs
        lp, _, _, _, _, _ = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, self.k_small, self.k_large, self.lapse_rt_max
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)

    def connection_pattern(self, node):
        return [[True], [True], [True], [True], [True], [False], [False], [False]]

    def pullback(self, inputs, outputs, output_grads):
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index = inputs
        ga, gb, gt, gd, ge = self._grad_op(a, b, tau, d, eps, rt_obs, resp_upper, uq_index, output_grads[0])
        disc = DisconnectedType()()
        return [ga, gb, gt, gd, ge, disc, disc, disc]


@numba_funcify.register(WienerUQLapseLogpOp)
def _numba_funcify_wiener_uq_lapse_logp(op: WienerUQLapseLogpOp, **kwargs):
    k_small, k_large, lapse_rt_max = op.k_small, op.k_large, op.lapse_rt_max

    @numba.njit
    def fn(a, b, tau, d, eps, rt_obs, resp_upper, uq_index):
        lp, _, _, _, _, _ = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, k_small, k_large, lapse_rt_max
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return fn


@numba_funcify.register(_WienerUQLapseGradOp)
def _numba_funcify_wiener_uq_lapse_grad(op: _WienerUQLapseGradOp, **kwargs):
    k_small, k_large, lapse_rt_max = op.k_small, op.k_large, op.lapse_rt_max

    @numba.njit
    def fn(a, b, tau, d, eps, rt_obs, resp_upper, uq_index, gz):
        _, ga, gb, gt, gd, ge = _wiener_uq_lapse_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, k_small, k_large, lapse_rt_max
        )
        scale = gz.item()
        return ga * scale, gb * scale, gt * scale, gd * scale, ge * scale

    return fn


@numba.njit
def _wiener_log_sf_and_grads_scalar(
    t_cap: float,
    a: float,
    b: float,
    tau: float,
    d: float,
) -> tuple[bool, float, float, float, float, float]:
    """Exact log survival log P(FPT > t_cap | a, b, tau, d) and gradients w.r.t. (a, b, tau, d).

    Uses the absorbing-boundary Brownian motion eigenfunction expansion on [0, a] with
    overflow-safe log-factoring. Valid across all drifts d and t_tilde = (t_cap - tau)/a^2 >= 0.05.
    """
    t = t_cap - tau
    if not (
        math.isfinite(t_cap)
        and math.isfinite(a)
        and math.isfinite(b)
        and math.isfinite(tau)
        and math.isfinite(d)
    ):
        return False, -math.inf, 0.0, 0.0, 0.0, 0.0
    if a <= 0.0 or b <= 0.0 or b >= 1.0 or t <= 0.0:
        return False, -math.inf, 0.0, 0.0, 0.0, 0.0

    inv_a = 1.0 / a
    inv_a2 = inv_a * inv_a
    tt = t * inv_a2
    if tt <= 1e-12 or not math.isfinite(tt):
        return False, -math.inf, 0.0, 0.0, 0.0, 0.0

    # Choose series truncation so trailing exp(-0.5 * k^2 * pi^2 * tt) < 1e-100.
    k_terms = 36 if tt >= 0.15 else (64 if tt >= 0.05 else 96)
    pi = math.pi
    pi2 = pi * pi
    v = d * a
    v2 = v * v

    x0 = -v * b
    x1 = v * (1.0 - b)
    m_e = x0 if x0 >= x1 else x1
    e0 = math.exp(x0 - m_e)
    e1 = math.exp(x1 - m_e)
    m_t = -0.5 * (v2 + pi2) * tt

    acc = 0.0
    acc_dv = 0.0
    acc_db = 0.0
    acc_dtt = 0.0

    for k in range(1, k_terms + 1):
        kpi = k * pi
        kpi2 = kpi * kpi
        sign = 1.0 if (k & 1) else -1.0  # -(-1)^k
        bracket = e0 + sign * e1
        d_bracket_dv = -b * e0 + sign * (1.0 - b) * e1
        denom = v2 + kpi2
        inv_denom = 1.0 / denom
        decay = math.exp(-0.5 * (kpi2 - pi2) * tt)
        sk = math.sin(kpi * b)
        ck = math.cos(kpi * b)

        base = k * sk * inv_denom * decay
        term = base * bracket
        acc += term
        acc_dv += k * sk * inv_denom * decay * (d_bracket_dv - 2.0 * v * inv_denom * bracket)
        acc_db += k * kpi * ck * inv_denom * decay * bracket
        acc_dtt += -0.5 * k * sk * bracket * decay

    if acc <= 0.0 or not math.isfinite(acc):
        return False, -math.inf, 0.0, 0.0, 0.0, 0.0

    log_sf = math.log(2.0 * pi) + m_e + m_t + math.log(acc)
    if log_sf > 0.0:
        # Guard tiny numerical overshoot near 0 (survival cannot exceed 1.0).
        if log_sf < 1e-12:
            log_sf = 0.0
        else:
            return False, -math.inf, 0.0, 0.0, 0.0, 0.0

    inv_acc = 1.0 / acc
    d_dv = -v * tt + acc_dv * inv_acc
    d_db = -v + acc_db * inv_acc
    d_dtt = acc_dtt * inv_acc

    g_a = d_dv * d + d_dtt * (-2.0 * tt * inv_a)
    g_b = d_db
    g_tau = d_dtt * (-inv_a2)
    g_d = d_dv * a

    if not (
        math.isfinite(log_sf)
        and math.isfinite(g_a)
        and math.isfinite(g_b)
        and math.isfinite(g_tau)
        and math.isfinite(g_d)
    ):
        return False, -math.inf, 0.0, 0.0, 0.0, 0.0
    return True, log_sf, g_a, g_b, g_tau, g_d


@numba.njit
def _wiener_uq_lapse_censored_logp_and_grads_numba(
    alpha_uq: np.ndarray,
    beta_uq: np.ndarray,
    tau_uq: np.ndarray,
    delta_uq: np.ndarray,
    lapse_uq: np.ndarray,
    rt_obs: np.ndarray,
    resp_upper: np.ndarray,
    uq_index: np.ndarray,
    cens_uq_index: np.ndarray,
    cens_count: np.ndarray,
    k_small: int,
    k_large: int,
    t_cap: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joint Wiener FPT + learnable uniform lapse + exact right-censored survival at t_cap.

    Stop observations on (0, t_cap]:
      p_stop(t, y) = (1 - eps_u) * f_W(t, y) + eps_u / (2 * t_cap)
    Right-censored observations at exact t_cap:
      P(T > t_cap) = (1 - eps_u) * S_W(t_cap)
    Sums strictly to 1.0 over (0, t_cap] U (t_cap, inf).
    """
    lp, g_a, g_b, g_tau, g_d, g_eps = _wiener_uq_lapse_logp_and_grads_numba(
        alpha_uq,
        beta_uq,
        tau_uq,
        delta_uq,
        lapse_uq,
        rt_obs,
        resp_upper,
        uq_index,
        k_small,
        k_large,
        t_cap,
    )
    if not math.isfinite(lp):
        return -math.inf, g_a, g_b, g_tau, g_d, g_eps

    n_cens = cens_uq_index.shape[0]
    for j in range(n_cens):
        cnt = cens_count[j]
        if cnt <= 0.0:
            continue
        u = cens_uq_index[j]
        eps = lapse_uq[u]
        if eps <= 0.0 or eps >= 1.0 or not math.isfinite(eps):
            g_a[:] = 0.0
            g_b[:] = 0.0
            g_tau[:] = 0.0
            g_d[:] = 0.0
            g_eps[:] = 0.0
            return -math.inf, g_a, g_b, g_tau, g_d, g_eps
        ok, log_sf, da, db, dtau, dd = _wiener_log_sf_and_grads_scalar(
            t_cap, alpha_uq[u], beta_uq[u], tau_uq[u], delta_uq[u]
        )
        if not ok:
            g_a[:] = 0.0
            g_b[:] = 0.0
            g_tau[:] = 0.0
            g_d[:] = 0.0
            g_eps[:] = 0.0
            return -math.inf, g_a, g_b, g_tau, g_d, g_eps
        lp += cnt * (math.log(1.0 - eps) + log_sf)
        g_a[u] += cnt * da
        g_b[u] += cnt * db
        g_tau[u] += cnt * dtau
        g_d[u] += cnt * dd
        g_eps[u] += cnt * (-1.0 / (1.0 - eps))

    if not math.isfinite(lp):
        g_a[:] = 0.0
        g_b[:] = 0.0
        g_tau[:] = 0.0
        g_d[:] = 0.0
        g_eps[:] = 0.0
        return -math.inf, g_a, g_b, g_tau, g_d, g_eps
    return lp, g_a, g_b, g_tau, g_d, g_eps


class _WienerUQLapseCensoredGradOp(Op):
    __props__ = ("k_small", "k_large", "t_cap")

    def __init__(self, k_small: int = 4, k_large: int = 6, t_cap: float = 8.192) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.t_cap = float(t_cap)

    def make_node(
        self,
        alpha_uq,
        beta_uq,
        tau_uq,
        delta_uq,
        lapse_uq,
        rt_obs,
        resp_upper,
        uq_index,
        cens_uq_index,
        cens_count,
        gz,
    ):
        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(lapse_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
            pt.as_tensor_variable(cens_uq_index, dtype="int64"),
            pt.as_tensor_variable(cens_count, dtype="float64"),
            pt.as_tensor_variable(gz, dtype="float64"),
        ]
        outputs = [inp.type() for inp in inputs[:5]]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count, gz = inputs
        _, ga, gb, gt, gd, ge = _wiener_uq_lapse_censored_logp_and_grads_numba(
            a,
            b,
            tau,
            d,
            eps,
            rt_obs,
            resp_upper,
            uq_index,
            cens_uq_index,
            cens_count,
            self.k_small,
            self.k_large,
            self.t_cap,
        )
        scale = float(gz)
        outputs[0][0] = ga * scale
        outputs[1][0] = gb * scale
        outputs[2][0] = gt * scale
        outputs[3][0] = gd * scale
        outputs[4][0] = ge * scale


class WienerUQLapseCensoredLogpOp(Op):
    """Fused Numba Wiener FPT + learnable uniform lapse + exact right-censored survival Op."""

    __props__ = ("k_small", "k_large", "t_cap")

    def __init__(self, k_small: int = 4, k_large: int = 6, t_cap: float = 8.192) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
        self.t_cap = float(t_cap)
        if self.t_cap <= 0.0:
            raise ValueError("t_cap must be strictly positive.")
        self._grad_op = _WienerUQLapseCensoredGradOp(self.k_small, self.k_large, self.t_cap)

    def make_node(
        self,
        alpha_uq,
        beta_uq,
        tau_uq,
        delta_uq,
        lapse_uq,
        rt_obs,
        resp_upper,
        uq_index,
        cens_uq_index,
        cens_count,
    ):
        inputs = [
            pt.as_tensor_variable(alpha_uq, dtype="float64"),
            pt.as_tensor_variable(beta_uq, dtype="float64"),
            pt.as_tensor_variable(tau_uq, dtype="float64"),
            pt.as_tensor_variable(delta_uq, dtype="float64"),
            pt.as_tensor_variable(lapse_uq, dtype="float64"),
            pt.as_tensor_variable(rt_obs, dtype="float64"),
            pt.as_tensor_variable(resp_upper, dtype="bool"),
            pt.as_tensor_variable(uq_index, dtype="int64"),
            pt.as_tensor_variable(cens_uq_index, dtype="int64"),
            pt.as_tensor_variable(cens_count, dtype="float64"),
        ]
        outputs = [pt.dscalar().type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs) -> None:
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count = inputs
        lp, _, _, _, _, _ = _wiener_uq_lapse_censored_logp_and_grads_numba(
            a,
            b,
            tau,
            d,
            eps,
            rt_obs,
            resp_upper,
            uq_index,
            cens_uq_index,
            cens_count,
            self.k_small,
            self.k_large,
            self.t_cap,
        )
        outputs[0][0] = np.asarray(lp, dtype=np.float64)

    def connection_pattern(self, node):
        return [[True], [True], [True], [True], [True], [False], [False], [False], [False], [False]]

    def pullback(self, inputs, outputs, output_grads):
        a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count = inputs
        ga, gb, gt, gd, ge = self._grad_op(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count, output_grads[0]
        )
        disc = DisconnectedType()()
        return [ga, gb, gt, gd, ge, disc, disc, disc, disc, disc]


@numba_funcify.register(WienerUQLapseCensoredLogpOp)
def _numba_funcify_wiener_uq_lapse_censored_logp(op: WienerUQLapseCensoredLogpOp, **kwargs):
    k_small, k_large, t_cap = op.k_small, op.k_large, op.t_cap

    @numba.njit
    def fn(a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count):
        lp, _, _, _, _, _ = _wiener_uq_lapse_censored_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count, k_small, k_large, t_cap
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return fn


@numba_funcify.register(_WienerUQLapseCensoredGradOp)
def _numba_funcify_wiener_uq_lapse_censored_grad(op: _WienerUQLapseCensoredGradOp, **kwargs):
    k_small, k_large, t_cap = op.k_small, op.k_large, op.t_cap

    @numba.njit
    def fn(a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count, gz):
        _, ga, gb, gt, gd, ge = _wiener_uq_lapse_censored_logp_and_grads_numba(
            a, b, tau, d, eps, rt_obs, resp_upper, uq_index, cens_uq_index, cens_count, k_small, k_large, t_cap
        )
        scale = gz.item()
        return ga * scale, gb * scale, gt * scale, gd * scale, ge * scale

    return fn
