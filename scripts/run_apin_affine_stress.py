"""APIN-style secret affine-twist stress benchmark for right-censored Wiener+lapse posteriors.

Inspired by Numenomics/apin (Apache-2.0):
  - Black-box oracle contract: dim, log_density(x), log_density_gradient(x), *_batch
  - Secret random affine transform u = A z + b, where A = Q diag(s) couples axes with
    condition number kappa so diagonal mass matrices cannot align with the ridge.
  - Split-reference Bias-ESS and properly scaled functional errors (location, log-SD, q05/q95).

Part A: Geometry audit of REAL Stage 4 posteriors (M4b_Long vs M5_Censored, 43 condition-level dims)
        explaining why diagonal mass matrices struggle on right-censored boundary ridges.
Part B: Synthetic 4D right-censored Wiener+lapse posterior (exact Numba survival kernel) under
        kappa in {1, 10, 100}, comparing diag-MALA, diag-HMC, and dense-HMC at fixed eval budget.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from midas_eval.models.fast_wiener_op import _wiener_uq_lapse_censored_logp_and_grads_numba
from midas_eval.palette import INK_BLACK, LAV_MID, ORANGE_WILL, SLATE, TEAL_DEEP

ROOT = Path(__file__).resolve().parents[1]
STAGE4_DIR = ROOT / "outputs" / "reasoning_ddm" / "stage4"
OUT_DIR = ROOT / "outputs" / "reasoning_ddm" / "apin_stress"
T_CAP = 8.192
K_SMALL = 10
K_LARGE = 10


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _condition_number_summary(mat_2d: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Return raw cov and corr eigenvalue condition numbers + top correlated pairs."""
    cov = np.cov(mat_2d, rowvar=False)
    evals_cov = np.linalg.eigvalsh(cov)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    corr = cov / np.outer(sd, sd)
    evals_corr = np.linalg.eigvalsh(corr)
    kappa_cov = float(evals_cov[-1] / max(evals_cov[0], 1e-30))
    kappa_corr = float(evals_corr[-1] / max(evals_corr[0], 1e-30))
    d = len(names)
    pairs = []
    for i in range(d):
        for j in range(i + 1, d):
            pairs.append((abs(float(corr[i, j])), float(corr[i, j]), names[i], names[j]))
    pairs.sort(reverse=True)
    return {
        "dim": d,
        "kappa_cov": kappa_cov,
        "kappa_corr": kappa_corr,
        "min_eig_corr": float(evals_corr[0]),
        "max_eig_corr": float(evals_corr[-1]),
        "top_pairs": [
            {"a": a, "b": b, "r": round(r, 4)} for _, r, a, b in pairs[:8]
        ],
    }


def audit_stage4_geometry() -> dict[str, Any]:
    """Audit covariance/correlation conditioning of real Stage 4 M4b_Long and M5_Censored posteriors."""
    results: dict[str, Any] = {}
    for label, fname in [("M4b_Long", "M4b_Long_posterior.npz"), ("M5_Censored", "M5_Censored_posterior.npz")]:
        z = np.load(STAGE4_DIR / fname)
        cols: list[np.ndarray] = []
        names: list[str] = []
        for key in ("log_alpha", "logit_beta", "delta", "mu_eta_tau", "logit_lapse"):
            arr = z[key]  # (chains, draws, 8)
            for c in range(arr.shape[2]):
                cols.append(arr[:, :, c].reshape(-1))
                names.append(f"{key}[{c}]")
        for key in ("sd_tau_p", "sd_alpha_p", "sd_delta_p"):
            arr = z[key]
            cols.append(np.log(np.maximum(arr.reshape(-1), 1e-12)))
            names.append(f"log_{key}")
        mat = np.column_stack(cols)
        global_sum = _condition_number_summary(mat, names)
        n_chains_npz = int(z["log_alpha"].shape[0])
        per_chain_kcorr: list[float] = []
        for ch in range(n_chains_npz):
            ch_cols: list[np.ndarray] = []
            for key in ("log_alpha", "logit_beta", "delta", "mu_eta_tau", "logit_lapse"):
                arr = z[key]
                for c in range(arr.shape[2]):
                    ch_cols.append(arr[ch, :, c])
            for key in ("sd_tau_p", "sd_alpha_p", "sd_delta_p"):
                ch_cols.append(np.log(np.maximum(z[key][ch, :], 1e-12)))
            ch_sum = _condition_number_summary(np.column_stack(ch_cols), names)
            per_chain_kcorr.append(round(ch_sum["kappa_corr"], 2))
        global_sum["per_chain_kappa_corr"] = per_chain_kcorr
        global_sum["kappa_corr_chain_range"] = [min(per_chain_kcorr), max(per_chain_kcorr)]

        per_cond: list[dict[str, Any]] = []
        for c in range(8):
            sub_names = [f"{k}[{c}]" for k in ("log_alpha", "logit_beta", "delta", "mu_eta_tau", "logit_lapse")]
            sub_cols = [z[k][:, :, c].reshape(-1) for k in ("log_alpha", "logit_beta", "delta", "mu_eta_tau", "logit_lapse")]
            sub_sum = _condition_number_summary(np.column_stack(sub_cols), sub_names)
            per_cond.append(
                {
                    "cond_id": c,
                    "kappa_cov": round(sub_sum["kappa_cov"], 2),
                    "kappa_corr": round(sub_sum["kappa_corr"], 2),
                    "top_pair": sub_sum["top_pairs"][0],
                }
            )
        results[label] = {
            "n_draws_total": int(mat.shape[0]),
            "global_43d": global_sum,
            "per_condition_5d": per_cond,
        }
    return results


@dataclass
class WienerCensoredData:
    rt_obs: np.ndarray
    resp_upper: np.ndarray
    uq_index: np.ndarray
    cens_uq_index: np.ndarray
    cens_count: np.ndarray
    tau_fixed: float = 0.25


def _simulate_wiener_censored_cell(seed: int = 20261222) -> WienerCensoredData:
    """Simulate a realistic hard-problem right-censored Wiener+lapse cell via Euler-Maruyama."""
    rng = np.random.default_rng(seed)
    # Match Level-5 MATH-500 geometry (~15-25% genuine timeouts at T_cap=8.192).
    a_true, b_true, tau_true, d_true, eps_true = 4.6, 0.50, 0.25, 0.05, 0.04
    dt = 0.002
    sqrt_dt = math.sqrt(dt)
    rts: list[float] = []
    resps: list[float] = []
    n_cens = 0
    for _ in range(96):
        if rng.random() < eps_true:
            rts.append(float(rng.uniform(0.02, T_CAP)))
            resps.append(float(rng.integers(0, 2)))
            continue
        x = b_true * a_true
        t = 0.0
        hit = -1
        while t < T_CAP - tau_true:
            x += d_true * dt + sqrt_dt * rng.standard_normal()
            t += dt
            if x >= a_true:
                hit = 1
                break
            if x <= 0.0:
                hit = 0
                break
        if hit == -1:
            n_cens += 1
        else:
            rts.append(tau_true + t)
            resps.append(float(hit))
    return WienerCensoredData(
        rt_obs=np.asarray(rts, dtype=np.float64),
        resp_upper=np.asarray(resps, dtype=np.float64),
        uq_index=np.zeros(len(rts), dtype=np.int64),
        cens_uq_index=np.array([0], dtype=np.int64),
        cens_count=np.array([float(n_cens)], dtype=np.float64),
        tau_fixed=tau_true,
    )


class AffineWienerOracle:
    """APIN-style black-box oracle wrapping the exact 4D right-censored Wiener+lapse posterior.

    Latent z = [log(a), logit(b), delta, logit(eps)], observed u = A z + b_shift.
    Log-density uses the exact affine Jacobian (constant wrt u, dropped identically across samplers)
    and exact chain-rule gradient grad_u = A^{-T} grad_z.
    """

    def __init__(self, data: WienerCensoredData, kappa: float, seed: int) -> None:
        self.data = data
        self.dim = 4
        self.kappa = float(kappa)
        rng = np.random.default_rng(seed)
        if kappa <= 1.0:
            Q = np.eye(self.dim)
            scales = np.ones(self.dim)
            shift = np.zeros(self.dim)
        else:
            Q, _ = np.linalg.qr(rng.standard_normal((self.dim, self.dim)))
            scales = rng.permutation(np.geomspace(1.0 / math.sqrt(kappa), math.sqrt(kappa), self.dim))
            shift = rng.normal(0.0, 0.5, size=self.dim)
        self.A = Q @ np.diag(scales)
        self.A_inv = np.diag(1.0 / scales) @ Q.T
        self.shift = shift
        # Fixed prior center in z-space
        self.prior_mu = np.array([math.log(2.5), 0.0, 0.0, -3.5], dtype=np.float64)
        self.prior_sd = np.array([0.8, 1.0, 1.0, 1.5], dtype=np.float64)
        self.evals = 0

    def _base_lp_grad_z(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, logit_b, delta, logit_eps = float(z[0]), float(z[1]), float(z[2]), float(z[3])
        if abs(log_a) > 4.0 or abs(logit_b) > 12.0 or abs(delta) > 8.0 or abs(logit_eps) > 12.0:
            return -math.inf, np.zeros(4, dtype=np.float64)
        a = math.exp(log_a)
        b = _sigmoid(logit_b)
        eps = _sigmoid(logit_eps)
        if a <= 0.1 or b <= 1e-6 or b >= 1.0 - 1e-6 or eps <= 1e-7 or eps >= 1.0 - 1e-7:
            return -math.inf, np.zeros(4, dtype=np.float64)
        ll, g_a, g_b, _g_tau, g_d, g_eps = _wiener_uq_lapse_censored_logp_and_grads_numba(
            np.array([a], dtype=np.float64),
            np.array([b], dtype=np.float64),
            np.array([self.data.tau_fixed], dtype=np.float64),
            np.array([delta], dtype=np.float64),
            np.array([eps], dtype=np.float64),
            self.data.rt_obs,
            self.data.resp_upper,
            self.data.uq_index,
            self.data.cens_uq_index,
            self.data.cens_count,
            K_SMALL,
            K_LARGE,
            T_CAP,
        )
        if not math.isfinite(ll):
            return -math.inf, np.zeros(4, dtype=np.float64)
        diff = (z - self.prior_mu) / self.prior_sd
        lp_prior = -0.5 * float(np.sum(diff * diff))
        g_prior = -diff / self.prior_sd
        gz = np.array(
            [
                float(g_a[0]) * a + g_prior[0],
                float(g_b[0]) * b * (1.0 - b) + g_prior[1],
                float(g_d[0]) + g_prior[2],
                float(g_eps[0]) * eps * (1.0 - eps) + g_prior[3],
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(gz)):
            return -math.inf, np.zeros(4, dtype=np.float64)
        return float(ll + lp_prior), gz

    def log_density_gradient(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        self.evals += 1
        z = self.A_inv @ (u - self.shift)
        lp, gz = self._base_lp_grad_z(z)
        if not math.isfinite(lp):
            return -math.inf, np.zeros(self.dim, dtype=np.float64)
        gu = self.A_inv.T @ gz
        return lp, gu

    def u_to_z(self, u_draws: np.ndarray) -> np.ndarray:
        return (u_draws - self.shift[None, :]) @ self.A_inv.T


def _run_diag_mala(
    oracle: AffineWienerOracle,
    max_evals: int,
    rng: np.random.Generator,
    n_chains: int = 4,
    *,
    init_z: np.ndarray | None = None,
) -> np.ndarray:
    """APIN starter_sampler-style diagonally preconditioned MALA."""
    d = oracle.dim
    oracle.evals = 0
    if init_z is None:
        x = rng.normal(0.0, 0.3, size=(n_chains, d))
    else:
        # Jitter in z-space before applying A so kappa does not amplify log_alpha noise by sqrt(kappa).
        z_start = init_z + rng.normal(0.0, 0.15, size=(n_chains, d))
        x = z_start @ oracle.A.T + oracle.shift[None, :]
    lp = np.empty(n_chains)
    g = np.empty((n_chains, d))
    for c in range(n_chains):
        lp[c], g[c] = oracle.log_density_gradient(x[c])
    scale = np.ones(d)
    step = np.full(n_chains, 0.4 / math.sqrt(d))
    warm_evals = int(0.4 * max_evals)
    warm_hist: list[np.ndarray] = []
    samples: list[np.ndarray] = []
    it = 0
    while oracle.evals + n_chains <= max_evals:
        it += 1
        accept = np.zeros(n_chains)
        for c in range(n_chains):
            h = np.clip(step[c], 1e-4, 2.0) * scale
            mf = x[c] + 0.5 * h * h * g[c]
            y = mf + h * rng.standard_normal(d)
            lp_y, g_y = oracle.log_density_gradient(y)
            if math.isfinite(lp_y):
                mb = y + 0.5 * h * h * g_y
                lqf = -0.5 * float(np.sum(((y - mf) / h) ** 2))
                lqb = -0.5 * float(np.sum(((x[c] - mb) / h) ** 2))
                if math.log(rng.random()) < (lp_y - lp[c] + lqb - lqf):
                    x[c], lp[c], g[c] = y, lp_y, g_y
                    accept[c] = 1.0
        if oracle.evals < warm_evals:
            step *= np.exp((accept - 0.57) / math.sqrt(it))
            warm_hist.append(x.copy())
            if it % 40 == 0 and len(warm_hist) >= 20:
                arr = np.concatenate(warm_hist[-100:], axis=0)
                scale = np.sqrt(np.clip(np.var(arr, axis=0), 1e-6, 1e6))
        else:
            samples.append(x.copy())
    return np.concatenate(samples, axis=0) if samples else x.copy()


def _leapfrog(oracle: AffineWienerOracle, q0: np.ndarray, p0: np.ndarray, g0: np.ndarray, eps: float, L: int, M_inv: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray, float, np.ndarray]:
    q = q0.copy()
    p = p0.copy()
    g = g0.copy()
    p += 0.5 * eps * g
    lp = -math.inf
    for i in range(L):
        q += eps * (M_inv @ p)
        lp, g = oracle.log_density_gradient(q)
        if not math.isfinite(lp) or not np.all(np.isfinite(g)):
            return False, q0, p0, -math.inf, g0
        if i != L - 1:
            p += eps * g
    p += 0.5 * eps * g
    return True, q, -p, lp, g


def _run_hmc(
    oracle: AffineWienerOracle,
    max_evals: int,
    rng: np.random.Generator,
    *,
    dense: bool,
    n_chains: int = 4,
    L: int = 8,
    warm_frac: float = 0.50,
    init_z: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fixed-trajectory HMC with diagonal or fixed-shrinkage (0.15/0.05) dense mass matrix."""
    d = oracle.dim
    oracle.evals = 0
    M_inv = np.eye(d)
    L_mass = np.eye(d)  # Cholesky(M) so p = L_mass @ z has Cov(p) = M
    if init_z is None:
        q = rng.normal(0.0, 0.3, size=(n_chains, d))
    else:
        z_start = init_z + rng.normal(0.0, 0.15, size=(n_chains, d))
        q = z_start @ oracle.A.T + oracle.shift[None, :]
    lp = np.empty(n_chains)
    g = np.empty((n_chains, d))
    for c in range(n_chains):
        lp[c], g[c] = oracle.log_density_gradient(q[c])
    eps = 0.12
    warm_evals = int(warm_frac * max_evals)
    warm_pts: list[np.ndarray] = []
    chains_out: list[list[np.ndarray]] = [[] for _ in range(n_chains)]
    acc_total = 0
    prop_total = 0
    adapted_stage = 0
    while oracle.evals + n_chains * L <= max_evals:
        acc_step = 0
        for c in range(n_chains):
            p0 = L_mass @ rng.standard_normal(d)
            k0 = 0.5 * float(p0 @ (M_inv @ p0))
            ok, q1, p1, lp1, g1 = _leapfrog(oracle, q[c], p0, g[c], eps, L, M_inv)
            prop_total += 1
            if ok:
                k1 = 0.5 * float(p1 @ (M_inv @ p1))
                log_a = (lp1 - k1) - (lp[c] - k0)
                if math.isfinite(log_a) and math.log(rng.random()) < min(0.0, log_a):
                    q[c], lp[c], g[c] = q1, lp1, g1
                    acc_step += 1
                    acc_total += 1
        in_warm = oracle.evals < warm_evals
        if in_warm:
            rate = acc_step / n_chains
            eps = float(np.clip(eps * math.exp(0.18 * (rate - 0.65)), 1e-4, 2.0))
            warm_pts.append(q.copy())
            # Two-stage warmup adaptation (coarse -> refined) mirroring Stan/PyMC windowed metric.
            trigger_1 = adapted_stage == 0 and oracle.evals >= int(0.35 * warm_evals) and len(warm_pts) >= 25
            trigger_2 = adapted_stage == 1 and oracle.evals >= int(0.70 * warm_evals) and len(warm_pts) >= 50
            if trigger_1 or trigger_2:
                arr = np.concatenate(warm_pts[-(120 if trigger_1 else 200) :], axis=0)
                if dense:
                    cov = np.cov(arr, rowvar=False)
                    shrink = 0.15 if trigger_1 else 0.05
                    diag_c = np.diag(np.maximum(np.diag(cov), 1e-6))
                    M_inv = (1.0 - shrink) * cov + shrink * diag_c + 1e-6 * np.eye(d)
                    M = np.linalg.inv(M_inv)
                    M = 0.5 * (M + M.T)
                    evals, evecs = np.linalg.eigh(M)
                    evals = np.maximum(evals, 1e-8)
                    M = evecs @ np.diag(evals) @ evecs.T
                    L_mass = np.linalg.cholesky(M)
                else:
                    var = np.clip(np.var(arr, axis=0), 1e-6, 1e6)
                    M_inv = np.diag(var)
                    L_mass = np.diag(1.0 / np.sqrt(var))
                eps = 0.25 if dense else 0.12
                adapted_stage += 1
        else:
            for c in range(n_chains):
                chains_out[c].append(q[c].copy())
    if not chains_out[0]:
        return q.copy(), acc_total / max(prop_total, 1)
    draws = np.concatenate([np.asarray(ch) for ch in chains_out], axis=0)
    return draws, acc_total / max(prop_total, 1)


def _split_rhat(chains: np.ndarray) -> np.ndarray:
    """Pure-NumPy split R-hat for shape (m_chains, n_draws, d)."""
    _m, n, _d = chains.shape
    half = n // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    ns = split.shape[1]
    means = split.mean(axis=1)
    vars_ = split.var(axis=1, ddof=1)
    W = vars_.mean(axis=0)
    B = ns * means.var(axis=0, ddof=1)
    var_hat = ((ns - 1.0) / ns) * W + (1.0 / ns) * B
    return np.sqrt(np.maximum(var_hat / np.maximum(W, 1e-30), 1.0))


def _eval_against_split_ref(draws_z: np.ndarray, ref_a: np.ndarray, ref_b: np.ndarray) -> dict[str, float]:
    """APIN-inspired scaled functional error + split-reference Bias-ESS across linear + tail features."""
    ref = np.concatenate([ref_a, ref_b], axis=0)
    mu_ref = ref.mean(axis=0)
    sd_ref = ref.std(axis=0)
    mu_err = float(np.max(np.abs(draws_z.mean(axis=0) - mu_ref) / np.maximum(sd_ref, 1e-9)))
    sd_err = float(np.max(np.abs(np.log(np.maximum(draws_z.std(axis=0), 1e-12) / np.maximum(sd_ref, 1e-12)))))
    q05_ref = np.quantile(ref, 0.05, axis=0)
    q95_ref = np.quantile(ref, 0.95, axis=0)
    q05_hat = np.quantile(draws_z, 0.05, axis=0)
    q95_hat = np.quantile(draws_z, 0.95, axis=0)
    tail_err = float(
        max(
            max(abs(float(np.mean(ref[:, j] <= q05_hat[j])) - 0.05) for j in range(4)),
            max(abs(float(np.mean(ref[:, j] <= q95_hat[j])) - 0.95) for j in range(4)),
        )
    )
    # Split-reference unbiased MSE estimate across 8 standardized moments (4 linear + 4 bounded tanh(z^2))
    def _feats(X: np.ndarray) -> np.ndarray:
        z = (X - mu_ref[None, :]) / np.maximum(sd_ref[None, :], 1e-9)
        return np.concatenate([z, np.tanh(z * z)], axis=1)

    fa, fb, fh = _feats(ref_a), _feats(ref_b), _feats(draws_z)
    var_f = np.var(np.concatenate([fa, fb], axis=0), axis=0)
    mse = (fh.mean(axis=0) - fa.mean(axis=0)) * (fh.mean(axis=0) - fb.mean(axis=0))
    # Cap per-feature ESS at N_ref (matches APIN V3_SPEC)
    n_ref = len(ref)
    ess_f = var_f / np.maximum(mse, var_f / n_ref)
    worst_err = max(mu_err / 0.15, sd_err / 0.15, tail_err / 0.03)
    return {
        "max_std_mean_err": round(mu_err, 4),
        "max_log_sd_err": round(sd_err, 4),
        "max_tail_q_err": round(tail_err, 4),
        "min_split_ref_ess": round(float(np.min(ess_f)), 1),
        "median_split_ref_ess": round(float(np.median(ess_f)), 1),
        "open_accuracy_digits": round(-math.log10(min(1e6, max(worst_err, 1e-6))), 3),
        "q05_ref_0": float(q05_ref[0]),
        "q95_ref_0": float(q95_ref[0]),
    }


def _plot_summary(geom: dict[str, Any], df_bench: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160)
    # Left: real Stage 4 per-condition 5D correlation condition number
    ax = axes[0]
    x = np.arange(8)
    w = 0.36
    m4 = [r["kappa_corr"] for r in geom["M4b_Long"]["per_condition_5d"]]
    m5 = [r["kappa_corr"] for r in geom["M5_Censored"]["per_condition_5d"]]
    ax.bar(x - w / 2, m4, width=w, color=SLATE, label="M4b_Long (uncensored)")
    ax.bar(x + w / 2, m5, width=w, color=TEAL_DEEP, label="M5_Censored (survival)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"c{i}" for i in range(8)])
    ax.set_ylabel("5D correlation condition number (log)")
    ax.set_title("Real Stage 4 within-condition ridge")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Right: APIN affine-twist benchmark open_accuracy_bits vs kappa
    ax2 = axes[1]
    palette = {"diag_mala": ORANGE_WILL, "diag_hmc": LAV_MID, "dense_hmc": TEAL_DEEP}
    labels = {"diag_mala": "diag-MALA (starter)", "diag_hmc": "diag-HMC (L=8)", "dense_hmc": "dense-HMC (L=8)"}
    kappas = sorted(df_bench["kappa"].unique())
    for method in ("diag_mala", "diag_hmc", "dense_hmc"):
        sub = df_bench[df_bench["method"] == method].groupby("kappa")["open_accuracy_digits"].agg(["median", "min", "max"])
        ax2.plot(kappas, sub["median"].values, marker="o", lw=2.0, color=palette[method], label=labels[method])
        ax2.fill_between(kappas, sub["min"].values, sub["max"].values, color=palette[method], alpha=0.14)
    ax2.set_xscale("log")
    ax2.set_xticks(kappas)
    ax2.set_xticklabels([f"kappa={int(k)}" for k in kappas])
    ax2.axhline(0.0, color=INK_BLACK, ls="--", lw=0.9, alpha=0.7)
    ax2.set_ylabel("APIN-style -log10(err) digits (higher better)")
    ax2.set_title("Affine-twist Wiener+lapse (24K evals, z-jitter)")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_png = OUT_DIR / "apin_affine_stress.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    geom = audit_stage4_geometry()
    print("=== REAL STAGE 4 POSTERIOR GEOMETRY ===")
    for name in ("M4b_Long", "M5_Censored"):
        g = geom[name]["global_43d"]
        worst_c = max(geom[name]["per_condition_5d"], key=lambda r: r["kappa_corr"])
        print(
            f"  {name}: kappa_corr={g['kappa_corr']:.1f} (chains {g['kappa_corr_chain_range']}), "
            f"worst_5d=c{worst_c['cond_id']} (kappa_corr={worst_c['kappa_corr']}), "
            f"top_pair={g['top_pairs'][0]}"
        )

    data = _simulate_wiener_censored_cell(seed=20261222)
    print(f"=== SYNTHETIC CELL: {len(data.rt_obs)} stops, {int(data.cens_count[0])} censored @ T_cap={T_CAP} ===")

    # Whoopsie-safe init (lapse near 0, moderate boundary a) for Regime 1 geometry benchmark.
    safe_z0 = np.array([math.log(3.5), 0.0, 0.0, -5.0], dtype=np.float64)

    # Build gold-standard reference in z-space using 8 independent single-chain dense HMC runs.
    ref_oracle = AffineWienerOracle(data, kappa=1.0, seed=101)
    ref_chains: list[np.ndarray] = []
    for ch_seed in range(8):
        draws, _acc = _run_hmc(
            ref_oracle,
            max_evals=24_000,
            rng=np.random.default_rng(700 + ch_seed),
            dense=True,
            n_chains=1,
            L=10,
            init_z=safe_z0,
        )
        ref_chains.append(draws)
    min_len = min(len(c) for c in ref_chains)
    ref_arr = np.stack([c[:min_len] for c in ref_chains], axis=0)  # (8, N, 4)
    rhat = _split_rhat(ref_arr)
    ref_flat_a = ref_arr[:4].reshape(-1, 4)
    ref_flat_b = ref_arr[4:].reshape(-1, 4)
    ref_lp_mean, _ = ref_oracle.log_density_gradient(ref_arr.reshape(-1, 4).mean(axis=0))
    print(f"  Reference: shape={ref_arr.shape}, max_rhat={float(np.max(rhat)):.4f}, lp(mean)={ref_lp_mean:.2f}, z_mean={np.round(ref_arr.reshape(-1,4).mean(axis=0), 3)}")

    # Regime 2: Cold-start lapse-trap check (uninformed init u~N(0,0.3) begins near trap region a~1, eps~0.5).
    trap_hits = 0
    trap_chains = 0
    trap_end_lps: list[float] = []
    all_end_lps: list[float] = []
    for rep in range(3):
        to = AffineWienerOracle(data, kappa=1.0, seed=500 + rep)
        td, _ = _run_hmc(to, max_evals=16_000, rng=np.random.default_rng(800 + rep), dense=True, n_chains=4, init_z=None)
        ch_len = max(len(td) // 4, 1)
        for c in range(4):
            ch_tail = td[c * ch_len : (c + 1) * ch_len][-50:]
            if len(ch_tail) == 0:
                continue
            z_end = ch_tail.mean(axis=0)
            lp_end, _ = to.log_density_gradient(z_end)
            trap_chains += 1
            all_end_lps.append(round(float(lp_end), 2))
            if z_end[0] < 0.5 and z_end[3] > -1.0:
                trap_hits += 1
                trap_end_lps.append(round(float(lp_end), 2))
    print(f"  Cold-start lapse-trap rate (a<1.65, eps>0.27): {trap_hits}/{trap_chains} chains (trapped_lps={trap_end_lps})")

    rows: list[dict[str, Any]] = []
    max_evals = 24_000
    n_reps = 6
    method_seed_offset = {"diag_mala": 100, "diag_hmc": 200, "dense_hmc": 300}
    for kappa in (1.0, 10.0, 100.0):
        for rep in range(n_reps):
            twist_seed = int(1000 * kappa + rep)
            for method in ("diag_mala", "diag_hmc", "dense_hmc"):
                oracle = AffineWienerOracle(data, kappa=kappa, seed=twist_seed)
                rng = np.random.default_rng(9000 + twist_seed + method_seed_offset[method])
                ts = time.perf_counter()
                if method == "diag_mala":
                    u_draws = _run_diag_mala(oracle, max_evals=max_evals, rng=rng, init_z=safe_z0)
                    acc_rate = float("nan")
                elif method == "diag_hmc":
                    u_draws, acc_rate = _run_hmc(oracle, max_evals=max_evals, rng=rng, dense=False, init_z=safe_z0)
                else:
                    u_draws, acc_rate = _run_hmc(oracle, max_evals=max_evals, rng=rng, dense=True, init_z=safe_z0)
                elapsed = time.perf_counter() - ts
                z_draws = oracle.u_to_z(u_draws)
                trapped_flag = bool(z_draws[:, 0].min() < 0.5 and z_draws[:, 3].max() > -1.0)
                metrics = _eval_against_split_ref(z_draws, ref_flat_a, ref_flat_b)
                rows.append(
                    {
                        "kappa": kappa,
                        "rep": rep,
                        "method": method,
                        "evals": oracle.evals,
                        "n_draws": len(z_draws),
                        "trapped": trapped_flag,
                        "accept_rate": None if math.isnan(acc_rate) else round(acc_rate, 3),
                        "elapsed_s": round(elapsed, 3),
                        **{k: v for k, v in metrics.items() if not k.startswith("q05_ref") and not k.startswith("q95_ref")},
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "apin_affine_bench.csv", index=False)
    plot_path = _plot_summary(geom, df)
    summary = {
        "schema_version": "midas_eval.apin_affine_stress.v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reference_max_rhat": round(float(np.max(rhat)), 4),
        "reference_lp_mean": round(float(ref_lp_mean), 2),
        "reference_shape": list(ref_arr.shape),
        "cold_start_lapse_trap": {
            "trapped_chains": trap_hits,
            "total_chains": trap_chains,
            "trapped_end_lps": trap_end_lps,
            "min_end_lp": min(all_end_lps),
            "max_end_lp": max(all_end_lps),
        },
        "synthetic_stops": len(data.rt_obs),
        "synthetic_censored": int(data.cens_count[0]),
        "budget_evals": max_evals,
        "n_reps": n_reps,
        "stage4_geometry": geom,
        "bench_median_by_kappa_method": (
            df.groupby(["kappa", "method"])
            .agg(
                trapped_runs=("trapped", "sum"),
                max_std_mean_err=("max_std_mean_err", "median"),
                max_log_sd_err=("max_log_sd_err", "median"),
                max_tail_q_err=("max_tail_q_err", "median"),
                min_split_ref_ess=("min_split_ref_ess", "median"),
                open_accuracy_digits=("open_accuracy_digits", "median"),
            )
            .reset_index()
            .to_dict(orient="records")
        ),
        "plot": str(plot_path.name),
    }
    (OUT_DIR / "apin_affine_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== BENCH MEDIAN BY (KAPPA, METHOD) ===")
    print(
        df.groupby(["kappa", "method"])
        .agg(
            trapped=("trapped", "sum"),
            max_std_mean_err=("max_std_mean_err", "median"),
            max_log_sd_err=("max_log_sd_err", "median"),
            max_tail_q_err=("max_tail_q_err", "median"),
            min_split_ref_ess=("min_split_ref_ess", "median"),
            open_accuracy_digits=("open_accuracy_digits", "median"),
        )
        .to_string()
    )
    print(f"DONE in {summary['elapsed_s']}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
