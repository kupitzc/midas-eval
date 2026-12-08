"""Stage 3 v0.3 experiment: Cross-fitted GBDT + Hierarchical Residual Stacking across a sparsity ladder.

Compares four models on identical train/test splits (strictly zero leakage):
1. ``gbdt_x``: Tuned HistGradientBoostingClassifier on features X only.
2. ``gbdt_x_id``: Tuned HistGradientBoostingClassifier on X + native categorical entity ID.
3. ``midas_linear``: Hierarchical logistic MIDAS (linear X + entity random intercept alpha_g,
   GH-marginalized with exact Rao-Blackwellized posterior predictive probabilities).
4. ``stacked_gbdt_midas``: Cross-fitted GroupKFold GBDT(X) logit offset + hierarchical residual
   alpha_g (``logit(p_i) = logit(p_hat_gbdt_oof) + mu_res + alpha_{g[i]}``).

Evaluates:
- Factorial grid over entity heterogeneity ``sigma_alpha in {0.0, 0.5, 1.0, 1.8}`` and
  nonlinear feature strength ``gamma_nl in {0.6, 1.6}``, sliced strictly by support bucket:
  ``unseen (0)``, ``sparse (1-5)``, ``moderate (6-20)``, ``dense (>20)``, and ``overall``.
- Smooth sparsity-density crossover curve over exact ``n_train_per_entity in {0, 1, 2, 4, 8, 16, 32, 64}``.

Saves structured results to ``docs/v03_results/sparsity_ladder_stacking.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy import special
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from midas_eval.models.marginalization import predict_gh_binary_posterior_probs
from midas_eval.models.residual_stacking import (
    binary_nll,
    evaluate_by_support_bucket,
    fit_and_predict_residual_stacking,
    fit_cross_fitted_gbdt_offset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "docs" / "v03_results" / "sparsity_ladder_stacking.json"


def _nonlinear_feature_surface(X: np.ndarray, gamma_nl: float) -> np.ndarray:
    """Nonlinear feature signal with interactions, thresholds, sinusoid, and quadratic terms."""
    raw = (
        0.75 * X[:, 0] * X[:, 1]
        + 0.65 * np.sin(1.6 * X[:, 2])
        + 0.75 * ((X[:, 3] > 0.25) & (X[:, 4] < 0.25)).astype(np.float64)
        - 0.50 * (X[:, 5] ** 2 - 1.0)
        + 0.35 * X[:, 6]
        - 0.25 * X[:, 7]
    )
    # Normalize to unit theoretical SD (~1.16) so gamma_nl is directly the feature log-odds SD
    return gamma_nl * (raw / 1.16)


def generate_mixed_support_dataset(
    *,
    sigma_alpha: float,
    gamma_nl: float,
    seed: int,
    n_known_entities: int = 420,
    n_unseen_entities: int = 100,
) -> dict[str, np.ndarray]:
    """Generate train/test split with explicit unseen, sparse (1-5), moderate (6-20), and dense (>20) entities."""
    rng = np.random.default_rng(seed)
    n_total_entities = n_known_entities + n_unseen_entities
    alpha_true = rng.normal(0.0, sigma_alpha, size=n_total_entities) if sigma_alpha > 0.0 else np.zeros(n_total_entities)

    # Known entity support distribution: 220 sparse (1-5), 140 moderate (6-20), 60 dense (25-60)
    n_sparse = 220
    n_mod = 140
    n_dense = n_known_entities - n_sparse - n_mod
    counts_tr = np.concatenate([
        rng.integers(1, 6, size=n_sparse),
        rng.integers(6, 21, size=n_mod),
        rng.integers(25, 61, size=n_dense),
    ]).astype(np.int64)
    rng.shuffle(counts_tr)

    g_tr = np.repeat(np.arange(n_known_entities, dtype=np.int64), counts_tr)
    n_tr = len(g_tr)
    X_tr = rng.normal(0.0, 1.0, size=(n_tr, 8))
    f_tr = _nonlinear_feature_surface(X_tr, gamma_nl)
    eta_tr = -0.15 + f_tr + alpha_true[g_tr]
    y_tr = rng.binomial(1, special.expit(eta_tr)).astype(np.int64)

    # Balanced test set across all 4 support regimes (~3,000 rows)
    test_groups_list = []
    # 6 test rows per unseen entity -> 600 unseen rows
    test_groups_list.append(np.repeat(np.arange(n_known_entities, n_total_entities, dtype=np.int64), 6))
    # 4 test rows per sparse entity (~880), 6 per moderate (~840), 10 per dense (~600)
    for g_id in range(n_known_entities):
        c = int(counts_tr[g_id])
        n_te_g = 4 if c <= 5 else (6 if c <= 20 else 10)
        test_groups_list.append(np.full(n_te_g, g_id, dtype=np.int64))
    g_te_raw = np.concatenate(test_groups_list)
    n_te = len(g_te_raw)
    X_te = rng.normal(0.0, 1.0, size=(n_te, 8))
    f_te = _nonlinear_feature_surface(X_te, gamma_nl)
    eta_te = -0.15 + f_te + alpha_true[g_te_raw]
    y_te = rng.binomial(1, special.expit(eta_te)).astype(np.int64)

    # Map unseen entities to -1 for model API; keep true support count per test row
    g_te_model = np.where(g_te_raw < n_known_entities, g_te_raw, -1).astype(np.int64)
    tr_count_per_test = np.where(
        g_te_raw < n_known_entities, counts_tr[np.minimum(g_te_raw, n_known_entities - 1)], 0
    ).astype(np.int64)

    # Exact finite-sample Bayes optimal predictive probability given true f_NL and true sigma_alpha
    if sigma_alpha > 0.0:
        p_oracle = predict_gh_binary_posterior_probs(
            y_train=y_tr,
            eta_train_draws=(-0.15 + f_tr)[None, :],
            g_train=g_tr,
            eta_test_draws=(-0.15 + f_te)[None, :],
            g_test=g_te_model,
            n_groups=n_known_entities,
            sigma_b_draws=np.array([sigma_alpha], dtype=np.float64),
            n_nodes=63,
        )
    else:
        p_oracle = special.expit(-0.15 + f_te)

    return {
        "X_tr": X_tr,
        "y_tr": y_tr,
        "g_tr": g_tr,
        "X_te": X_te,
        "y_te": y_te,
        "g_te": g_te_model,
        "tr_count_per_test": tr_count_per_test,
        "n_known_entities": np.int64(n_known_entities),
        "p_oracle": p_oracle,
    }


def _fit_gbdt_with_entity_target_encoding(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te: np.ndarray,
    g_te: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    """Tuned HistGradientBoostingClassifier given X + leak-free empirical-Bayes TargetEncoded entity_id.

    Standard high-cardinality tabular SOTA comparator (sklearn native categorical features cap at 255).
    TargetEncoder fits strictly inside each inner training fold using empirical-Bayes smoothing.
    """
    g_tr_col = g_tr.reshape(-1, 1)
    g_te_col = g_te.reshape(-1, 1)

    grid = (
        {"max_depth": 4, "learning_rate": 0.05, "max_iter": 180, "min_samples_leaf": 20, "l2_regularization": 1.0},
        {"max_depth": 5, "learning_rate": 0.05, "max_iter": 220, "min_samples_leaf": 20, "l2_regularization": 5.0},
        {"max_depth": 6, "learning_rate": 0.05, "max_iter": 250, "min_samples_leaf": 30, "l2_regularization": 10.0},
    )
    skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X_tr, y_tr))

    # Precompute leak-free fold-internal target-encoded feature matrices once across grid
    fold_data = []
    for fi, (ti, vi) in enumerate(skf):
        te = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=seed + fi)
        g_ti_enc = te.fit_transform(g_tr_col[ti], y_tr[ti])
        g_vi_enc = te.transform(g_tr_col[vi])
        fold_data.append((np.column_stack([X_tr[ti], g_ti_enc]), y_tr[ti], np.column_stack([X_tr[vi], g_vi_enc]), vi))

    best_nll = float("inf")
    best_cfg = grid[0]
    for cfg in grid:
        oof = np.empty(len(y_tr), dtype=np.float64)
        for fi, (X_ti, y_ti, X_vi, vi) in enumerate(fold_data):
            clf = HistGradientBoostingClassifier(random_state=seed + fi, **cfg)
            clf.fit(X_ti, y_ti)
            oof[vi] = clf.predict_proba(X_vi)[:, 1]
        ll = float(log_loss(y_tr, np.clip(oof, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        if ll < best_nll:
            best_nll = ll
            best_cfg = cfg

    te_full = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=seed)
    X_tr_full = np.column_stack([X_tr, te_full.fit_transform(g_tr_col, y_tr)])
    X_te_full = np.column_stack([X_te, te_full.transform(g_te_col)])
    final_clf = HistGradientBoostingClassifier(random_state=seed, **best_cfg)
    final_clf.fit(X_tr_full, y_tr)
    return final_clf.predict_proba(X_te_full)[:, 1]


def _fit_midas_linear_nuts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    n_groups: int,
    X_te: np.ndarray,
    g_te: np.ndarray,
    *,
    seed: int = 20261207,
) -> dict[str, object]:
    """Hierarchical logistic MIDAS (linear X + explicit non-centered entity intercept alpha_g).

    Uses explicit non-centered nutpie (zero quadrature approximation even on dense n=64 entities,
    directly guided by Stage 2's GH accuracy & speed scaling findings).
    """
    import nutpie

    t0 = time.perf_counter()
    x_mean = X_tr.mean(axis=0)
    x_sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z_tr = (X_tr - x_mean) / x_sd
    Z_te = (X_te - x_mean) / x_sd

    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0.0, sigma=1.5)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, shape=Z_tr.shape[1])
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1.5)
        z_alpha = pm.Normal("z_alpha", mu=0.0, sigma=1.0, shape=n_groups)
        alpha = pm.Deterministic("alpha", z_alpha * sigma_alpha)
        eta = mu + pt.dot(pt.as_tensor_variable(Z_tr), beta) + alpha[g_tr]
        pm.Bernoulli("y_obs", logit_p=eta, observed=y_tr)

    compiled = nutpie.compile_pymc_model(model)
    idata = nutpie.sample(compiled, draws=500, tune=500, chains=4, target_accept=0.92, seed=seed, progress_bar=False)
    elapsed = time.perf_counter() - t0

    summ = az.summary(idata, var_names=["mu", "beta", "sigma_alpha"])
    mu_s = np.asarray(idata.posterior["mu"].values).reshape(-1)
    beta_s = np.asarray(idata.posterior["beta"].values).reshape(-1, Z_tr.shape[1])
    sig_s = np.asarray(idata.posterior["sigma_alpha"].values).reshape(-1)
    alpha_s = np.asarray(idata.posterior["alpha"].values).reshape(-1, n_groups)

    rng = np.random.default_rng(seed + 777)
    n_s = len(mu_s)
    unseen = g_te < 0
    seen = ~unseen
    probs_sum = np.zeros(len(g_te), dtype=np.float64)
    for s in range(n_s):
        eta_s = mu_s[s] + Z_te @ beta_s[s]
        if np.any(seen):
            eta_s[seen] += alpha_s[s, g_te[seen]]
        if np.any(unseen):
            eta_s[unseen] += rng.normal(0.0, sig_s[s], size=int(unseen.sum()))
        probs_sum += special.expit(eta_s)
    probs = probs_sum / float(n_s)
    return {
        "probs": probs,
        "sigma_alpha_mean": float(np.mean(sig_s)),
        "max_rhat": float(np.nanmax(summ["r_hat"].to_numpy(dtype=float))),
        "divergences": int(np.asarray(idata.sample_stats["diverging"].values).sum()),
        "sec": round(elapsed, 2),
    }


def run_factorial_experiment() -> list[dict[str, object]]:
    """Grid over sigma_alpha x gamma_nl (2 seeds per cell) sliced by unseen / sparse / moderate / dense."""
    results: list[dict[str, object]] = []
    for gamma_nl in (0.6, 1.6):
        for sigma_alpha in (0.0, 0.5, 1.0, 1.8):
            seed_tables = []
            diag_runs = []
            for rep, seed in enumerate((20261207, 20261208)):
                data = generate_mixed_support_dataset(sigma_alpha=sigma_alpha, gamma_nl=gamma_nl, seed=seed)
                n_g = int(data["n_known_entities"])

                gbdt_x = fit_cross_fitted_gbdt_offset(
                    data["X_tr"], data["y_tr"], data["g_tr"], data["X_te"], n_splits=5, use_group_cv=True, seed=seed
                )
                gbdt_x_te_probs = _fit_gbdt_with_entity_target_encoding(
                    data["X_tr"], data["y_tr"], data["g_tr"], data["X_te"], data["g_te"], seed=seed
                )
                midas_lin = _fit_midas_linear_nuts(
                    data["X_tr"], data["y_tr"], data["g_tr"], n_g, data["X_te"], data["g_te"], seed=seed
                )
                stacked = fit_and_predict_residual_stacking(
                    data["y_tr"],
                    data["g_tr"],
                    n_g,
                    gbdt_x.oof_logit_offset,
                    data["g_te"],
                    gbdt_x.test_logit_offset,
                    marginalize_groups=False,
                    draws=500,
                    tune=500,
                    chains=4,
                    target_accept=0.92,
                    seed=seed,
                )

                bucket_df = evaluate_by_support_bucket(
                    data["y_te"],
                    {
                        "gbdt_x": gbdt_x.test_probs,
                        "gbdt_x_te": gbdt_x_te_probs,
                        "midas_linear": midas_lin["probs"],
                        "stacked": stacked.test_probs,
                        "bayes_oracle": data["p_oracle"],
                    },
                    data["tr_count_per_test"],
                )
                seed_tables.append(bucket_df)
                diag_runs.append(
                    {
                        "rep": rep,
                        "stacked_sigma_alpha": round(stacked.sigma_alpha_mean, 4),
                        "stacked_max_rhat": round(stacked.max_rhat, 4),
                        "stacked_div": stacked.divergences,
                        "stacked_sec": round(stacked.compile_and_sample_sec, 2),
                        "midas_sigma_alpha": round(float(midas_lin["sigma_alpha_mean"]), 4),
                        "midas_max_rhat": round(float(midas_lin["max_rhat"]), 4),
                        "midas_sec": midas_lin["sec"],
                    }
                )

            # Average NLL & Brier across seeds per bucket
            avg_buckets: dict[str, dict[str, float]] = {}
            for bucket in seed_tables[0]["bucket"].tolist():
                row_agg: dict[str, float] = {}
                for col in seed_tables[0].columns:
                    if col == "bucket":
                        continue
                    vals = [float(df.loc[df["bucket"] == bucket, col].iloc[0]) for df in seed_tables]
                    row_agg[col] = round(float(np.mean(vals)), 5)
                avg_buckets[bucket] = row_agg

            ov = avg_buckets["overall"]
            sp = avg_buckets["sparse (1-5)"]
            un = avg_buckets["unseen (0)"]
            print(
                f"[Factorial] gamma={gamma_nl:.1f} sigma={sigma_alpha:.1f} | "
                f"OVERALL: gbdtX={ov['gbdt_x_nll']:.4f} gbdtTE={ov['gbdt_x_te_nll']:.4f} "
                f"midas={ov['midas_linear_nll']:.4f} STACK={ov['stacked_nll']:.4f} (oracle={ov['bayes_oracle_nll']:.4f}) | "
                f"SPARSE(1-5): gbdtX={sp['gbdt_x_nll']:.4f} gbdtTE={sp['gbdt_x_te_nll']:.4f} STACK={sp['stacked_nll']:.4f} | "
                f"UNSEEN: gbdtX={un['gbdt_x_nll']:.4f} STACK={un['stacked_nll']:.4f}",
                flush=True,
            )
            results.append(
                {
                    "gamma_nl": gamma_nl,
                    "sigma_alpha": sigma_alpha,
                    "buckets": avg_buckets,
                    "diagnostics": diag_runs,
                }
            )
    return results


def run_density_crossover_curve() -> list[dict[str, object]]:
    """Controlled exact n_train_per_entity ladder (0, 1, 2, 4, 8, 16, 32, 64) at sigma=1.1, gamma=1.4."""
    sigma_alpha = 1.1
    gamma_nl = 1.4
    n_known = 200
    n_unseen = 80
    seed = 20261209
    ladder_n = (1, 2, 4, 8, 16, 32, 64)

    curve: list[dict[str, object]] = []
    for n_per in ladder_n:
        rng = np.random.default_rng(seed + n_per)
        alpha_true = rng.normal(0.0, sigma_alpha, size=n_known + n_unseen)
        g_tr = np.repeat(np.arange(n_known, dtype=np.int64), n_per)
        X_tr = rng.normal(0.0, 1.0, size=(len(g_tr), 8))
        f_tr = _nonlinear_feature_surface(X_tr, gamma_nl)
        y_tr = rng.binomial(1, special.expit(-0.15 + f_tr + alpha_true[g_tr])).astype(np.int64)

        # Test set: 8 rows per known entity + 8 rows per unseen entity
        g_te_known = np.repeat(np.arange(n_known, dtype=np.int64), 8)
        g_te_unseen = np.repeat(np.arange(n_known, n_known + n_unseen, dtype=np.int64), 8)
        g_te_raw = np.concatenate([g_te_known, g_te_unseen])
        X_te = rng.normal(0.0, 1.0, size=(len(g_te_raw), 8))
        f_te = _nonlinear_feature_surface(X_te, gamma_nl)
        y_te = rng.binomial(1, special.expit(-0.15 + f_te + alpha_true[g_te_raw])).astype(np.int64)
        g_te_model = np.where(g_te_raw < n_known, g_te_raw, -1).astype(np.int64)
        known_mask = g_te_model >= 0
        unseen_mask = ~known_mask

        gbdt_x = fit_cross_fitted_gbdt_offset(X_tr, y_tr, g_tr, X_te, n_splits=5, use_group_cv=True, seed=seed)
        gbdt_te_p = _fit_gbdt_with_entity_target_encoding(X_tr, y_tr, g_tr, X_te, g_te_model, seed=seed)
        midas_lin = _fit_midas_linear_nuts(X_tr, y_tr, g_tr, n_known, X_te, g_te_model, seed=seed)
        stacked = fit_and_predict_residual_stacking(
            y_tr,
            g_tr,
            n_known,
            gbdt_x.oof_logit_offset,
            g_te_model,
            gbdt_x.test_logit_offset,
            marginalize_groups=False,
            draws=500,
            tune=500,
            chains=4,
            target_accept=0.92,
            seed=seed,
        )
        p_oracle = predict_gh_binary_posterior_probs(
            y_train=y_tr,
            eta_train_draws=(-0.15 + f_tr)[None, :],
            g_train=g_tr,
            eta_test_draws=(-0.15 + f_te)[None, :],
            g_test=g_te_model,
            n_groups=n_known,
            sigma_b_draws=np.array([sigma_alpha], dtype=np.float64),
            n_nodes=63,
        )

        rec = {
            "n_train_per_entity": n_per,
            "n_train_total": len(y_tr),
            "sigma_alpha": sigma_alpha,
            "gamma_nl": gamma_nl,
            "known_nll": {
                "gbdt_x": round(binary_nll(y_te[known_mask], gbdt_x.test_probs[known_mask]), 5),
                "gbdt_x_te": round(binary_nll(y_te[known_mask], gbdt_te_p[known_mask]), 5),
                "midas_linear": round(binary_nll(y_te[known_mask], midas_lin["probs"][known_mask]), 5),
                "stacked": round(binary_nll(y_te[known_mask], stacked.test_probs[known_mask]), 5),
                "bayes_oracle": round(binary_nll(y_te[known_mask], p_oracle[known_mask]), 5),
            },
            "unseen_nll": {
                "gbdt_x": round(binary_nll(y_te[unseen_mask], gbdt_x.test_probs[unseen_mask]), 5),
                "gbdt_x_te": round(binary_nll(y_te[unseen_mask], gbdt_te_p[unseen_mask]), 5),
                "midas_linear": round(binary_nll(y_te[unseen_mask], midas_lin["probs"][unseen_mask]), 5),
                "stacked": round(binary_nll(y_te[unseen_mask], stacked.test_probs[unseen_mask]), 5),
                "bayes_oracle": round(binary_nll(y_te[unseen_mask], p_oracle[unseen_mask]), 5),
            },
            "stacked_sigma_alpha": round(stacked.sigma_alpha_mean, 4),
            "stacked_max_rhat": round(stacked.max_rhat, 4),
            "stacked_sec": round(stacked.compile_and_sample_sec, 2),
        }
        kn = rec["known_nll"]
        un = rec["unseen_nll"]
        print(
            f"[Ladder] n={n_per:2d}/ent (N={len(y_tr):5d}) | "
            f"KNOWN: gbdtX={kn['gbdt_x']:.4f} gbdtTE={kn['gbdt_x_te']:.4f} midas={kn['midas_linear']:.4f} "
            f"STACK={kn['stacked']:.4f} (oracle={kn['bayes_oracle']:.4f}) | "
            f"UNSEEN: gbdtX={un['gbdt_x']:.4f} STACK={un['stacked']:.4f}",
            flush=True,
        )
        curve.append(rec)
    return curve


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("=== Stage 3A: Factorial Grid (sigma_alpha x gamma_nl x support buckets) ===", flush=True)
    factorial = run_factorial_experiment()
    print("\n=== Stage 3B: Exact Sparsity-Ladder Density Crossover Curve ===", flush=True)
    ladder = run_density_crossover_curve()

    payload = {
        "experiment": "v0.3_sparsity_ladder_residual_stacking",
        "factorial_grid": factorial,
        "density_ladder": ladder,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3 results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
