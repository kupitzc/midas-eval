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
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute summed Wiener log-likelihood and analytical gradients w.r.t. UQ cells.

    Numerical support contract:
      - Requires finite parameters with `alpha > 1e-9`, `1e-9 < beta < 1 - 1e-9`,
        finite `rt_obs`, valid `0 <= uq_index < len(alpha_uq)`, and decision time
        `t = rt_obs - tau > 1e-12` (with scaled time `tt = t / alpha^2 > 1e-150`).
      - Any out-of-support or non-finite trial returns `(-inf, zeros, zeros, zeros, zeros)`,
        strictly independent of trial row ordering.
      - Both small-time (`tt < 0.25`) and large-time (`tt >= 0.25`) Navarro & Fuss (2009)
        series use exact leading-term log-domain shifting (`k=0` for small-time, `k=1` for
        large-time) so supported tails evaluate stably without float64 underflow.
    """
    n_uq = alpha_uq.shape[0]
    n_trials = rt_obs.shape[0]

    g_alpha = np.zeros(n_uq, dtype=np.float64)
    g_beta = np.zeros(n_uq, dtype=np.float64)
    g_tau = np.zeros(n_uq, dtype=np.float64)
    g_delta = np.zeros(n_uq, dtype=np.float64)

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

        t = rt_i - tau
        if a <= 1e-9 or b <= 1e-9 or b >= 1.0 - 1e-9 or t <= 1e-12:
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

        total_lp += trial_lp

        # Chain rule from (tt, w, v) -> (alpha, beta, tau, delta)
        # dtt/dalpha = -2 * tt / a ; dtt/dtau = -1 / a^2
        g_alpha[u] += dlp_da_pre + d_lpn_dtt * (-2.0 * tt * inv_a)
        g_beta[u] += (dlp_dw_pre + d_lpn_dw) * sign_w
        g_tau[u] += dlp_dtau_pre + d_lpn_dtt * (-inv_a2)
        g_delta[u] += dlp_dv * sign_v

    return total_lp, g_alpha, g_beta, g_tau, g_delta


class _WienerUQGradOp(Op):
    """Analytical vector-Jacobian product Op for `WienerUQLogpOp`.

    Takes all observed trial arrays `(rt_obs, resp_upper, uq_index)` as explicit
    PyTensor graph inputs so Op identity and CSE graph rewrites are strictly sound.
    """

    __props__ = ("k_small", "k_large")

    def __init__(self, k_small: int = 4, k_large: int = 6) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)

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
            a, b, tau, d, rt_obs, resp_upper, uq_index, self.k_small, self.k_large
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

    __props__ = ("k_small", "k_large", "_data_key")

    def __init__(
        self,
        rt_obs: np.ndarray | None = None,
        resp_upper: np.ndarray | None = None,
        uq_index: np.ndarray | None = None,
        k_small: int = 4,
        k_large: int = 6,
    ) -> None:
        self.k_small = int(k_small)
        self.k_large = int(k_large)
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

        self._grad_op = _WienerUQGradOp(self.k_small, self.k_large)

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
            a, b, tau, d, rt_obs, resp_upper, uq_index, self.k_small, self.k_large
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

    @numba.njit
    def wiener_logp_fn(a, b, tau, d, rt_obs, resp_upper, uq_index):
        lp, _, _, _, _ = _wiener_uq_logp_and_grads_numba(
            a, b, tau, d, rt_obs, resp_upper, uq_index, k_small, k_large
        )
        out = np.empty((), dtype=np.float64)
        out[()] = lp
        return out

    return wiener_logp_fn


@numba_funcify.register(_WienerUQGradOp)
def _numba_funcify_wiener_uq_grad(op: _WienerUQGradOp, **kwargs):
    k_small = op.k_small
    k_large = op.k_large

    @numba.njit
    def wiener_grad_fn(a, b, tau, d, rt_obs, resp_upper, uq_index, gz):
        _, ga, gb, gt, gd = _wiener_uq_logp_and_grads_numba(
            a, b, tau, d, rt_obs, resp_upper, uq_index, k_small, k_large
        )
        scale = gz.item()
        return ga * scale, gb * scale, gt * scale, gd * scale

    return wiener_grad_fn
