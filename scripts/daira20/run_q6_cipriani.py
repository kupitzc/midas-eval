#!/usr/bin/env python3
"""DAIRA-20 Q6 (Cipriani et al. 2018 Antidepressant NMA) executable contract runner (D04).

Source pin:
  DOI 10.17632/83rthbp8ys.2 / file_id=8bd604c3-6b8f-4d32-a904-5e191a80b859
  File: `Cipriani et al_GRISELDA_Lancet 2018_Open data.xlsx` (189,027 B)

Contract rules:
- Reject negative, non-integer, n <= 0, or r > n arm counts loudly.
- Pool repeated multi-dose arms of identical (StudyID, Drug) by summing (r, n) and logging.
- Primary score is exact patient-weighted MARGINAL binary NLL:
    pbar_a = mean_s p_a^(s)
    L = -sum_a [r_a * log(pbar_a) + (n_a - r_a) * log(1 - pbar_a)] / sum_a n_a
  Joint Binomial count log predictive density `log(mean_s Binomial(r_a | n_a, p_a^(s)))`
  is computed ONLY as a separate named secondary absolute delta-lpd diagnostic.
- Expand counts ONLY inside training arms (exact n) for `use_binomial_aggregation=True`;
  never split expanded pseudo-patients across train/test.
- Audit Drug x StudyID bipartite connectedness per training fold via `audit_entity_item_graph`.
- Domain baseline: arm-based additive Drug + StudyID ridge logistic regression weighted by
  exact patient counts (r, n-r) with finite L2 grid [0.01, 0.1, 1.0, 10.0] selected via
  deterministic inner arm-completion CV on training arms only.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln, logsumexp

try:
    from scripts.daira20.common import (
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        PROB_CLIP_EPS,
        clip_probs,
        fit_l2_logistic,
        marginal_probs_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from scripts.daira20.validate_registry import evaluate_domain_scorecard
except ImportError:
    from common import (  # type: ignore[no-redef]
        FROZEN_BOOTSTRAP_REPS,
        FROZEN_BOOTSTRAP_SEED,
        PROB_CLIP_EPS,
        clip_probs,
        fit_l2_logistic,
        marginal_probs_from_draws,
        paired_cluster_bootstrap_diff,
        predict_agent_midas_draws,
        run_with_convergence_retry,
        safe_predict_l2_logistic,
        sample_agent_midas_worker,
    )
    from validate_registry import evaluate_domain_scorecard  # type: ignore[no-redef]

from midas_eval.design import audit_entity_item_graph, build_agent_design
from midas_eval.models.agent_midas import AgentMidasConfig

Q6_L2_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
Q6_HEADLINE_VARS: tuple[str, ...] = ("mu_acc", "theta", "sigma_theta", "sigma_task_acc")


def _require_exact_nonneg_int(series: pd.Series, name: str) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Column `{name}` contains missing or non-finite values.")
    if np.any(vals < 0.0) or not np.all(vals == np.floor(vals)):
        bad = vals[(vals < 0.0) | (vals != np.floor(vals))][:5].tolist()
        raise ValueError(f"Column `{name}` must contain non-negative exact integers; found {bad}.")
    return vals.astype(int)


def clean_cipriani_arms_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate integer (r, n) arm counts and deterministically pool repeated (StudyID, Drug) arms."""
    required = {"StudyID", "Drug", "responders", "randomized_n"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Cipriani arms DataFrame missing required columns: {sorted(missing)}")

    work = raw_df[list(required)].copy()
    if work[["StudyID", "Drug"]].isna().any().any():
        raise ValueError("Cipriani arms DataFrame contains missing StudyID or Drug identifiers.")

    r = _require_exact_nonneg_int(work["responders"], "responders")
    n = _require_exact_nonneg_int(work["randomized_n"], "randomized_n")
    if np.any(n <= 0):
        raise ValueError("Cipriani arms require strictly positive randomized_n > 0.")
    if np.any(r > n):
        bad_idx = np.where(r > n)[0][:5].tolist()
        raise ValueError(f"Cipriani arms violate responders <= randomized_n at rows {bad_idx}.")

    work["StudyID"] = work["StudyID"].astype(str).str.strip()
    work["Drug"] = work["Drug"].astype(str).str.strip()
    work["responders"] = r
    work["randomized_n"] = n

    n_raw_arms = len(work)
    n_repeated = int(work.duplicated(subset=["StudyID", "Drug"]).sum())
    pooled = (
        work.groupby(["StudyID", "Drug"], sort=True, as_index=False)
        .agg(responders=("responders", "sum"), randomized_n=("randomized_n", "sum"))
    )
    pooled["arm_id"] = pooled["StudyID"] + "::" + pooled["Drug"]
    pooled = pooled.sort_values(["StudyID", "Drug"], kind="mergesort").reset_index(drop=True)

    meta = {
        "n_raw_arms": n_raw_arms,
        "n_repeated_dose_arms_pooled": n_repeated,
        "n_unique_arms": len(pooled),
        "n_studies": int(pooled["StudyID"].nunique()),
        "n_drugs": int(pooled["Drug"].nunique()),
        "total_patients": int(pooled["randomized_n"].sum()),
    }
    return pooled, meta


def marginal_patient_binary_nll(
    r: np.ndarray,
    n: np.ndarray,
    p_bar: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> tuple[float, np.ndarray]:
    """Exact primary patient-weighted marginal binary NLL (and per-arm average NLL).

    Formula: L = -sum_a [r_a * log(pbar_a) + (n_a - r_a) * log(1 - pbar_a)] / sum_a n_a.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    p_arr = clip_probs(p_bar, eps=eps)
    if np.any(n_arr <= 0) or np.any(r_arr < 0) or np.any(r_arr > n_arr):
        raise ValueError("Invalid (r, n) in marginal_patient_binary_nll.")
    arm_total_nll = -(r_arr * np.log(p_arr) + (n_arr - r_arr) * np.log(1.0 - p_arr))
    arm_per_patient_nll = arm_total_nll / n_arr
    pooled_mean = float(arm_total_nll.sum() / n_arr.sum())
    return pooled_mean, arm_per_patient_nll


def joint_binomial_count_lpd_per_arm(
    r: np.ndarray,
    n: np.ndarray,
    p_draws: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> tuple[float, np.ndarray]:
    """Secondary diagnostic: exact joint Binomial count log predictive density per arm.

    Computes `log(mean_s Binomial(r_a | n_a, p_a^(s)))` including the exact combinatorial
    log-choose(n_a, r_a) term. Strictly secondary (absolute delta-lpd), never primary NLL.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    p_arr = clip_probs(p_draws, eps=eps)
    if p_arr.ndim != 2 or p_arr.shape[1] != len(r_arr):
        raise ValueError("p_draws must have shape (n_draws, n_arms).")
    log_comb = gammaln(n_arr + 1.0) - gammaln(r_arr + 1.0) - gammaln(n_arr - r_arr + 1.0)
    log_pmf = log_comb[None, :] + r_arr[None, :] * np.log(p_arr) + (n_arr - r_arr)[None, :] * np.log(1.0 - p_arr)
    lpd_arm = logsumexp(log_pmf, axis=0) - math.log(p_arr.shape[0])
    return float(lpd_arm.mean()), lpd_arm


def make_q6_arm_completion_folds(
    arms_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    seed: int = 101,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic within-trial arm-completion folds guaranteeing >=1 train arm per trial & drug.

    Returns an integer array `fold_ids` of length `len(arms_df)` where values in `0..n_folds-1`
    mark test-fold assignment and `-1` marks train-only arms (single-arm studies, rare drugs
    with < 2 arms, or arms that cannot be placed in any fold without emptying a StudyID or Drug).
    """
    ordered = arms_df.sort_values(["StudyID", "Drug"], kind="mergesort").reset_index(drop=True)
    study_counts = ordered["StudyID"].value_counts().to_dict()
    drug_counts = ordered["Drug"].value_counts().to_dict()

    rng = np.random.default_rng(seed)
    fold_ids = np.full(len(ordered), -1, dtype=int)

    # Track per-fold held-out counts per study and per drug so every fold keeps >=1 train arm
    study_in_fold: dict[tuple[str, int], int] = {}
    drug_in_fold: dict[tuple[str, int], int] = {}
    fold_loads = np.zeros(n_folds, dtype=int)

    n_singleton_study_arms = 0
    n_rare_drug_arms = 0
    n_unplaceable_arms = 0

    # Iterate deterministically over sorted studies; shuffle arm order within study by seeded RNG
    for study in sorted(ordered["StudyID"].unique().tolist()):
        s_indices = ordered.index[ordered["StudyID"] == study].to_numpy(dtype=int)
        if study_counts[study] < 2:
            n_singleton_study_arms += len(s_indices)
            continue
        perm_indices = rng.permutation(s_indices)
        for idx in perm_indices:
            drug = str(ordered.loc[idx, "Drug"])
            if drug_counts[drug] < 2:
                n_rare_drug_arms += 1
                continue
            # Valid folds keep strictly >=1 arm of `study` and >=1 arm of `drug` outside that fold
            valid_folds = [
                f
                for f in range(n_folds)
                if study_in_fold.get((study, f), 0) + 1 < study_counts[study]
                and drug_in_fold.get((drug, f), 0) + 1 < drug_counts[drug]
            ]
            if not valid_folds:
                n_unplaceable_arms += 1
                continue
            # Pick least-loaded valid fold (tie-broken by seeded RNG)
            min_load = min(int(fold_loads[f]) for f in valid_folds)
            best_folds = [f for f in valid_folds if int(fold_loads[f]) == min_load]
            chosen = int(rng.choice(best_folds))
            fold_ids[idx] = chosen
            fold_loads[chosen] += 1
            study_in_fold[(study, chosen)] = study_in_fold.get((study, chosen), 0) + 1
            drug_in_fold[(drug, chosen)] = drug_in_fold.get((drug, chosen), 0) + 1

    ineligible_mask = fold_ids < 0
    info = {
        "n_folds": n_folds,
        "n_eligible_test_arms": int((~ineligible_mask).sum()),
        "n_eligible_test_patients": int(ordered.loc[~ineligible_mask, "randomized_n"].sum()),
        "n_train_only_excluded_arms": int(ineligible_mask.sum()),
        "n_train_only_excluded_patients": int(ordered.loc[ineligible_mask, "randomized_n"].sum()),
        "n_singleton_study_arms": n_singleton_study_arms,
        "n_rare_drug_arms": n_rare_drug_arms,
        "n_unplaceable_arms": n_unplaceable_arms,
        "fold_arm_counts": [int((fold_ids == f).sum()) for f in range(n_folds)],
    }
    return fold_ids, info


def expand_arms_to_binary_trials(arms_df: pd.DataFrame) -> pd.DataFrame:
    """Expand training arms ONLY to exact binary patient rows for `agent_midas` Binomial aggregation."""
    rows: list[dict[str, Any]] = []
    for row in arms_df.itertuples(index=False):
        r_int = int(row.responders)
        n_int = int(row.randomized_n)
        study = str(row.StudyID)
        drug = str(row.Drug)
        for _ in range(r_int):
            rows.append(
                {
                    "model": drug,
                    "scaffold": "rct",
                    "suite": "cipriani_nma",
                    "task_family": "antidepressant_rct",
                    "task_id": study,
                    "human_minutes": 1.0,
                    "score_binarized": 1,
                }
            )
        for _ in range(n_int - r_int):
            rows.append(
                {
                    "model": drug,
                    "scaffold": "rct",
                    "suite": "cipriani_nma",
                    "task_family": "antidepressant_rct",
                    "task_id": study,
                    "human_minutes": 1.0,
                    "score_binarized": 0,
                }
            )
    return pd.DataFrame(rows)


def load_cipriani_griselda_xlsx(xlsx_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read Cipriani et al. (2018) GRISELDA Excel sheet via stdlib zipfile+XML (zero openpyxl dep).

    Normalizes dose/formulation suffixes (e.g. `venlafaxine xr`, `fluoxetine 20mg`) to the
    22 canonical drugs (21 antidepressants + placebo), logs missing/`*` arms, snaps IEEE-754
    float artifacts within `1e-6` of an integer (e.g. `125.99999999999999 -> 126`), and
    explicitly excludes & logs genuinely fractional back-calculated responder arms.
    """
    def _col_to_idx(ref: str) -> int:
        col = "".join(ch for ch in ref if ch.isalpha())
        idx = 0
        for ch in col:
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        return idx - 1

    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        # Resolve exact worksheet named 'DATA' via workbook.xml + workbook.xml.rels (R02-F05)
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rel_root.findall("pr:Relationship", ns)
        }
        data_sheet_path: str | None = None
        for s_el in wb_root.findall(".//m:sheet", ns):
            if s_el.attrib.get("name") == "DATA":
                rid = s_el.attrib.get(f"{{{ns['r']}}}id")
                target = rel_map.get(rid or "")
                if target:
                    data_sheet_path = target.lstrip("/") if target.startswith("xl/") else f"xl/{target.lstrip('/')}"
                break
        if data_sheet_path is None or data_sheet_path not in zf.namelist():
            raise ValueError("GRISELDA workbook missing required worksheet named 'DATA'.")

        ss = (
            [
                "".join(t.text or "" for t in si.findall(".//m:t", ns))
                for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", ns)
            ]
            if "xl/sharedStrings.xml" in zf.namelist()
            else []
        )
        sh = ET.fromstring(zf.read(data_sheet_path))
        rows: list[dict[int, str]] = []
        for r_el in sh.findall(".//m:sheetData/m:row", ns):
            rm: dict[int, str] = {}
            for c_el in r_el.findall("m:c", ns):
                t_attr = c_el.attrib.get("t")
                if t_attr == "inlineStr":
                    txt = "".join(t.text or "" for t in c_el.findall(".//m:t", ns))
                    rm[_col_to_idx(c_el.attrib["r"])] = txt
                    continue
                v_el = c_el.find("m:v", ns)
                if v_el is None or v_el.text is None:
                    continue
                rm[_col_to_idx(c_el.attrib["r"])] = (
                    ss[int(v_el.text)] if t_attr == "s" else v_el.text
                )
            rows.append(rm)

    header = rows[2]
    if header.get(0) != "StudyID" or header.get(2) != "Drug" or header.get(3) != "No_randomised" or header.get(4) != "Responders":
        raise ValueError(f"Unexpected GRISELDA Excel header row 3: {header}")

    parsed: list[dict[str, Any]] = []
    n_missing_star = 0
    n_fractional_excluded = 0
    n_direct_responder_arms = 0
    n_imputed_responder_arms = 0
    fractional_examples: list[tuple[str, str, str]] = []
    for row_idx_0, rm in enumerate(rows[3:], start=4):
        sid = rm.get(0)
        drug_raw = rm.get(2)
        n_raw = rm.get(3)
        r_raw = rm.get(4)
        imp_raw = rm.get(5)
        def_raw = str(rm.get(9) or "").strip()
        wks_raw = str(rm.get(15) or "").strip()
        if not sid or not drug_raw:
            continue
        if n_raw in (None, "", "*") or r_raw in (None, "", "*"):
            n_missing_star += 1
            continue
        n_val = float(n_raw)
        r_val = float(r_raw)
        if abs(n_val - round(n_val)) > 1e-6 or abs(r_val - round(r_val)) > 1e-6:
            n_fractional_excluded += 1
            fractional_examples.append((str(sid), str(drug_raw), str(r_raw)))
            continue
        if str(imp_raw or "").strip() == "1":
            n_imputed_responder_arms += 1
        else:
            n_direct_responder_arms += 1
        drug_canon = re.sub(
            r"\s+(?:(?:ir|xr|cr|er|sr|xl)\b.*|\d.*)$",
            "",
            str(drug_raw).strip().lower(),
        ).strip()
        parsed.append(
            {
                "source_row": row_idx_0,
                "StudyID": str(sid).strip(),
                "raw_drug": str(drug_raw).strip(),
                "Drug": drug_canon,
                "responders": round(r_val),
                "randomized_n": round(n_val),
                "weeks": wks_raw,
                "response_def": def_raw,
            }
        )

    df_out = pd.DataFrame(parsed)

    # R02-F05 arm-identity receipt: verify every repeated (StudyID, Drug) group consists of distinct
    # raw dose/formulation arms under identical follow-up weeks and response definition; quarantine
    # any unresolved identical-raw-drug or conflicting-endpoint collisions loudly.
    quarantined_collision_groups: list[dict[str, Any]] = []
    verified_multi_arm_groups = 0
    verified_multi_arm_rows = 0
    if len(df_out) > 0:
        dup_mask = df_out.duplicated(subset=["StudyID", "Drug"], keep=False)
        keep_mask = np.ones(len(df_out), dtype=bool)
        for (sid_g, drug_g), grp in df_out.loc[dup_mask].groupby(["StudyID", "Drug"], sort=True):
            distinct_raw = grp["raw_drug"].nunique() == len(grp)
            same_endpoint = (grp["weeks"].nunique() <= 1) and (grp["response_def"].nunique() <= 1)
            if distinct_raw and same_endpoint:
                verified_multi_arm_groups += 1
                verified_multi_arm_rows += len(grp)
            else:
                keep_mask[grp.index.to_numpy(dtype=int)] = False
                quarantined_collision_groups.append(
                    {
                        "StudyID": str(sid_g),
                        "Drug": str(drug_g),
                        "source_rows": grp["source_row"].tolist(),
                        "raw_drugs": grp["raw_drug"].tolist(),
                        "weeks": grp["weeks"].tolist(),
                        "response_defs": grp["response_def"].tolist(),
                        "reason": "identical_raw_drug_collision" if not distinct_raw else "conflicting_endpoint_collision",
                    }
                )
        df_out = df_out.loc[keep_mask].reset_index(drop=True)

    meta = {
        "xlsx_sheet": "DATA",
        "xlsx_sheet_path": data_sheet_path,
        "xlsx_header_row": 3,
        "xlsx_rows_scanned": len(rows) - 3,
        "n_missing_or_star_arms_excluded": n_missing_star,
        "n_fractional_backcalc_arms_excluded": n_fractional_excluded,
        "n_direct_responder_arms_included": n_direct_responder_arms,
        "n_imputed_responder_arms_included": n_imputed_responder_arms,
        "fractional_examples": fractional_examples,
        "arm_identity_receipt": {
            "verified_distinct_dose_or_formulation_groups": verified_multi_arm_groups,
            "verified_distinct_dose_or_formulation_rows": verified_multi_arm_rows,
            "quarantined_collision_groups": quarantined_collision_groups,
        },
        "n_canonical_drugs": int(df_out["Drug"].nunique()) if len(df_out) else 0,
        "n_exact_integer_arms": len(df_out),
    }
    return df_out, meta


def _encode_arm_design(
    arms_df: pd.DataFrame,
    drugs: tuple[str, ...],
    studies: tuple[str, ...],
) -> sparse.csr_matrix:
    """Sparse arm-based additive Drug + StudyID indicator matrix mapped by training universes."""
    d_map = {k: i for i, k in enumerate(drugs)}
    s_map = {k: i for i, k in enumerate(studies)}
    n_d = len(drugs)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row_idx, (d_lbl, s_lbl) in enumerate(
        zip(arms_df["Drug"].astype(str), arms_df["StudyID"].astype(str), strict=True)
    ):
        if d_lbl in d_map:
            rows.append(row_idx)
            cols.append(d_map[d_lbl])
            data.append(1.0)
        if s_lbl in s_map:
            rows.append(row_idx)
            cols.append(n_d + s_map[s_lbl])
            data.append(1.0)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(arms_df), n_d + len(studies)), dtype=np.float64)


def _fit_arm_logistic_weighted(arms_df: pd.DataFrame, drugs: tuple[str, ...], studies: tuple[str, ...], l2: float):
    """Exact patient-weighted arm-based additive Drug + StudyID ridge logistic regression."""
    X_arm = _encode_arm_design(arms_df, drugs, studies)
    r = arms_df["responders"].to_numpy(dtype=np.float64)
    n = arms_df["randomized_n"].to_numpy(dtype=np.float64)
    X_pair = sparse.vstack([X_arm, X_arm], format="csr")
    y_pair = np.concatenate([np.ones(len(arms_df)), np.zeros(len(arms_df))])
    w_pair = np.concatenate([r, n - r])
    keep = w_pair > 0.0
    return fit_l2_logistic(X_pair[keep], y_pair[keep], l2_penalty=l2, sample_weight=w_pair[keep], fit_intercept=True)


def fit_q6_baselines(
    train_arms: pd.DataFrame,
    test_arms: pd.DataFrame,
    *,
    seed: int = 101,
    l2_grid: tuple[float, ...] = Q6_L2_GRID,
) -> dict[str, Any]:
    """Fit Q6 summary (Laplace pooled drug rate) and arm-based additive ridge logistic NMA."""
    # 1. Summary baseline: Laplace (+1, +2) pooled patient response rate per Drug
    grp = train_arms.groupby("Drug")[["responders", "randomized_n"]].sum()
    global_p = (float(train_arms["responders"].sum()) + 1.0) / (float(train_arms["randomized_n"].sum()) + 2.0)
    drug_rate = {
        str(k): (float(row["responders"]) + 1.0) / (float(row["randomized_n"]) + 2.0)
        for k, row in grp.iterrows()
    }
    p_summary = clip_probs(
        np.array([drug_rate.get(str(d), global_p) for d in test_arms["Drug"]], dtype=np.float64)
    )

    # 2. Domain baseline: arm-based additive Drug + StudyID ridge logistic NMA (inner CV)
    drugs = tuple(sorted(train_arms["Drug"].astype(str).unique().tolist()))
    studies = tuple(sorted(train_arms["StudyID"].astype(str).unique().tolist()))

    inner_folds, inner_info = make_q6_arm_completion_folds(train_arms, n_folds=3, seed=seed + 20_000)
    best_l2: float | None = None
    best_cv_nll = math.inf
    cv_scores: dict[float, float] = {}
    failed_l2s: list[float] = []
    has_inner = inner_info["n_eligible_test_arms"] > 0

    for l2 in l2_grid:
        all_inner_ok = True
        if has_inner:
            tot_nll = 0.0
            tot_n = 0.0
            for f in range(3):
                val_m = inner_folds == f
                if not np.any(val_m):
                    continue
                sub_tr = train_arms.loc[~val_m].reset_index(drop=True)
                sub_val = train_arms.loc[val_m].reset_index(drop=True)
                sub_d = tuple(sorted(sub_tr["Drug"].astype(str).unique().tolist()))
                sub_s = tuple(sorted(sub_tr["StudyID"].astype(str).unique().tolist()))
                fit_sub = _fit_arm_logistic_weighted(sub_tr, sub_d, sub_s, l2)
                p_val, sub_ok = safe_predict_l2_logistic(fit_sub, _encode_arm_design(sub_val, sub_d, sub_s))
                if not sub_ok:
                    all_inner_ok = False
                    break
                mean_f, _ = marginal_patient_binary_nll(
                    sub_val["responders"].to_numpy(), sub_val["randomized_n"].to_numpy(), p_val
                )
                n_f = float(sub_val["randomized_n"].sum())
                tot_nll += mean_f * n_f
                tot_n += n_f
            cv_val = (tot_nll / max(tot_n, 1.0)) if all_inner_ok else math.nan
        else:
            cv_val = 0.0
        cv_scores[float(l2)] = cv_val
        if all_inner_ok and math.isfinite(cv_val) and cv_val < best_cv_nll:
            best_cv_nll = cv_val
            best_l2 = l2
        elif not all_inner_ok:
            failed_l2s.append(float(l2))

    inner_cv_all_failed = best_l2 is None
    if best_l2 is None:
        best_l2 = float(max(l2_grid))

    dom_fit = _fit_arm_logistic_weighted(train_arms, drugs, studies, best_l2)
    p_domain, dom_ok = safe_predict_l2_logistic(dom_fit, _encode_arm_design(test_arms, drugs, studies))

    return {
        "p_summary": p_summary,
        "p_domain": p_domain,
        "summary_converged": True,
        "domain_converged": dom_ok,
        "selected_l2": float(best_l2),
        "inner_cv_nll_by_l2": cv_scores,
        "inner_cv_failed_l2s": failed_l2s,
        "inner_cv_all_failed": inner_cv_all_failed,
    }


def evaluate_q6_dataset(
    raw_df: pd.DataFrame,
    *,
    n_folds: int = 5,
    split_seeds: tuple[int, ...] = (101, 202, 303),
    attempts: list[dict[str, Any]] | None = None,
    bootstrap_seed: int = FROZEN_BOOTSTRAP_SEED,
    bootstrap_reps: int = FROZEN_BOOTSTRAP_REPS,
    enforce_hard_deadline: bool = True,
) -> dict[str, Any]:
    """Run full Q6 Cipriani NMA contract pipeline on supplied arm table."""
    arms_df, clean_meta = clean_cipriani_arms_df(raw_df)
    cfg = AgentMidasConfig(
        include_compute_submodel=False,
        couple_model_effects=False,
        include_model_horizon_slopes=False,
        include_scaffold_effects=False,
        include_suite_effects=False,
        include_task_family_effects=False,
        include_task_effects=True,
        use_binomial_aggregation=True,
    )

    all_studies: list[str] = []
    all_weights: list[np.ndarray] = []
    all_summary_nll: list[np.ndarray] = []
    all_domain_nll: list[np.ndarray] = []
    all_midas_nll: list[np.ndarray] = []
    seed_reports: list[dict[str, Any]] = []
    overall_status = "VALID_CONVERGED"

    for s_idx, seed in enumerate(split_seeds):
        fold_ids, fold_info = make_q6_arm_completion_folds(arms_df, n_folds=n_folds, seed=seed)
        seed_r: list[np.ndarray] = []
        seed_n: list[np.ndarray] = []
        seed_p_sum: list[np.ndarray] = []
        seed_p_dom: list[np.ndarray] = []
        seed_p_midas: list[np.ndarray] = []
        seed_arm_count_lpd_midas: list[np.ndarray] = []
        seed_arm_count_lpd_sum: list[np.ndarray] = []
        seed_arm_count_lpd_dom: list[np.ndarray] = []
        seed_sum_conv: list[bool] = []
        seed_dom_conv: list[bool] = []
        fold_graph_audits: list[dict[str, Any]] = []
        fold_retries: list[dict[str, Any]] = []

        for f in range(n_folds):
            val_m = fold_ids == f
            if not np.any(val_m):
                continue
            train_arms = arms_df.loc[~val_m].reset_index(drop=True)
            test_arms = arms_df.loc[val_m].reset_index(drop=True)

            # Explicit per-fold Drug x StudyID bipartite connectedness audit (D04)
            g_audit = audit_entity_item_graph(train_arms, entity_col="Drug", item_col="StudyID")
            fold_graph_audits.append(
                {
                    "fold": f,
                    "is_connected": g_audit.is_connected,
                    "n_components": g_audit.n_components,
                    "component_entity_counts": list(g_audit.component_entity_counts),
                    "warnings": list(g_audit.warnings),
                }
            )

            base = fit_q6_baselines(train_arms, test_arms, seed=seed + f)
            seed_sum_conv.append(bool(base.get("summary_converged", True)))
            seed_dom_conv.append(bool(base.get("domain_converged", True)))
            train_trials = expand_arms_to_binary_trials(train_arms)
            train_design = build_agent_design(train_trials, drop_fatal_errors=False)

            fit_worker = partial(sample_agent_midas_worker, train_design, cfg, s_idx * 10 + f)
            status, idata, retry_logs = run_with_convergence_retry(
                fit_worker,
                Q6_HEADLINE_VARS,
                attempts=attempts,
                enforce_hard_deadline=enforce_hard_deadline,
            )
            if status != "VALID_CONVERGED":
                overall_status = status
            fold_retries.append({"fold": f, "status": status, "retry_logs": retry_logs})

            r_arr = test_arms["responders"].to_numpy(dtype=np.float64)
            n_arr = test_arms["randomized_n"].to_numpy(dtype=np.float64)
            seed_r.append(r_arr)
            seed_n.append(n_arr)
            seed_p_sum.append(base["p_summary"])
            seed_p_dom.append(base["p_domain"])

            if idata is None:
                continue

            test_as_trials = pd.DataFrame(
                {
                    "model": test_arms["Drug"].astype(str),
                    "scaffold": "rct",
                    "suite": "cipriani_nma",
                    "task_family": "antidepressant_rct",
                    "task_id": test_arms["StudyID"].astype(str),
                    "human_minutes": 1.0,
                }
            )
            p_draws = predict_agent_midas_draws(
                idata,
                train_design,
                test_as_trials,
                include_scaffold_effects=False,
                include_suite_effects=False,
                include_task_family_effects=False,
                include_task_effects=True,
                include_horizon_term=False,
                seed=bootstrap_seed + s_idx * 10 + f,
            )
            p_midas_bar = marginal_probs_from_draws(p_draws)

            _, sum_arm_nll = marginal_patient_binary_nll(r_arr, n_arr, base["p_summary"])
            _, dom_arm_nll = marginal_patient_binary_nll(r_arr, n_arr, base["p_domain"])
            _, mid_arm_nll = marginal_patient_binary_nll(r_arr, n_arr, p_midas_bar)
            _, arm_count_midas = joint_binomial_count_lpd_per_arm(r_arr, n_arr, p_draws)
            _, arm_count_sum = joint_binomial_count_lpd_per_arm(r_arr, n_arr, base["p_summary"][None, :])
            _, arm_count_dom = joint_binomial_count_lpd_per_arm(r_arr, n_arr, base["p_domain"][None, :])

            all_studies.extend(test_arms["StudyID"].astype(str).tolist())
            all_weights.append(n_arr)
            all_summary_nll.append(sum_arm_nll)
            all_domain_nll.append(dom_arm_nll)
            all_midas_nll.append(mid_arm_nll)

            seed_p_midas.append(p_midas_bar)
            seed_arm_count_lpd_midas.append(arm_count_midas)
            seed_arm_count_lpd_sum.append(arm_count_sum)
            seed_arm_count_lpd_dom.append(arm_count_dom)

        r_s = np.concatenate(seed_r)
        n_s = np.concatenate(seed_n)
        sum_seed_mean, _ = marginal_patient_binary_nll(r_s, n_s, np.concatenate(seed_p_sum))
        dom_seed_mean, _ = marginal_patient_binary_nll(r_s, n_s, np.concatenate(seed_p_dom))

        if len(seed_p_midas) == len(seed_r):
            mid_seed_mean: float | None = marginal_patient_binary_nll(r_s, n_s, np.concatenate(seed_p_midas))[0]
            # Pool per-arm joint Binomial count lpd across all arms in the seed (NOT equal fold means!)
            pooled_cm = np.concatenate(seed_arm_count_lpd_midas)
            pooled_cs = np.concatenate(seed_arm_count_lpd_sum)
            pooled_cd = np.concatenate(seed_arm_count_lpd_dom)
            sec_mid: float | None = float(pooled_cm.mean())
            sec_sum: float | None = float(pooled_cs.mean())
            sec_dom: float | None = float(pooled_cd.mean())
            sec_d_sum: float | None = float((pooled_cm - pooled_cs).mean())
            sec_d_dom: float | None = float((pooled_cm - pooled_cd).mean())
        else:
            mid_seed_mean = None
            sec_mid = None
            sec_sum = None
            sec_dom = None
            sec_d_sum = None
            sec_d_dom = None

        seed_sum_ok = all(seed_sum_conv)
        seed_dom_ok = all(seed_dom_conv)
        seed_reports.append(
            {
                "split_seed": int(seed),
                "fold_info": fold_info,
                "summary_converged": seed_sum_ok,
                "domain_converged": seed_dom_ok,
                "summary_marginal_patient_nll": sum_seed_mean if seed_sum_ok else None,
                "domain_marginal_patient_nll": dom_seed_mean if seed_dom_ok else None,
                "midas_marginal_patient_nll": mid_seed_mean,
                "secondary_midas_count_lpd_per_arm": sec_mid,
                "secondary_summary_count_lpd_per_arm": sec_sum if seed_sum_ok else None,
                "secondary_domain_count_lpd_per_arm": sec_dom if seed_dom_ok else None,
                "secondary_count_delta_lpd_vs_summary": sec_d_sum if seed_sum_ok else None,
                "secondary_count_delta_lpd_vs_domain": sec_d_dom if seed_dom_ok else None,
                "fold_graph_audits": fold_graph_audits,
                "fold_retries": fold_retries,
            }
        )

    summary_valid = all(r["summary_converged"] for r in seed_reports)
    domain_valid = all(r["domain_converged"] for r in seed_reports)
    mean_sum: float | None = (
        float(np.mean([r["summary_marginal_patient_nll"] for r in seed_reports])) if summary_valid else None
    )
    mean_dom: float | None = (
        float(np.mean([r["domain_marginal_patient_nll"] for r in seed_reports])) if domain_valid else None
    )

    if all_midas_nll and all(r["midas_marginal_patient_nll"] is not None for r in seed_reports):
        cat_w = np.concatenate(all_weights)
        cat_sum = np.concatenate(all_summary_nll)
        cat_dom = np.concatenate(all_domain_nll)
        cat_mid = np.concatenate(all_midas_nll)
        boot_vs_summary: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_studies, cat_sum, cat_mid, weights=cat_w, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if summary_valid
            else None
        )
        boot_vs_domain: dict[str, Any] | None = (
            paired_cluster_bootstrap_diff(
                all_studies, cat_dom, cat_mid, weights=cat_w, seed=bootstrap_seed, n_boot=bootstrap_reps
            )
            if domain_valid
            else None
        )
        mean_mid: float | None = float(np.mean([r["midas_marginal_patient_nll"] for r in seed_reports]))
        sec_delta_sum_mean: float | None = (
            float(np.mean([r["secondary_count_delta_lpd_vs_summary"] for r in seed_reports]))
            if summary_valid
            else None
        )
        sec_delta_dom_mean: float | None = (
            float(np.mean([r["secondary_count_delta_lpd_vs_domain"] for r in seed_reports]))
            if domain_valid
            else None
        )
    else:
        boot_vs_summary = None
        boot_vs_domain = None
        mean_mid = None
        sec_delta_sum_mean = None
        sec_delta_dom_mean = None

    scorecard = evaluate_domain_scorecard(
        domain_id="Q6",
        execution_status=overall_status,
        score_family="binary_nll",
        midas_score=mean_mid,
        summary_baseline_score=mean_sum if (summary_valid and mean_sum is not None) else math.nan,
        domain_baseline_score=mean_dom if (domain_valid and mean_dom is not None) else math.nan,
        diagnostics={
            "clean_meta": clean_meta,
            "summary_converged": summary_valid,
            "domain_converged": domain_valid,
            "seed_reports": seed_reports,
        },
        ranking_sensitivity={"note": "Descriptive Drug log-odds sensitivity only."},
    )
    return {
        "domain_id": "Q6",
        "execution_status": scorecard.execution_status,
        "vs_summary_band": scorecard.vs_summary_band,
        "vs_domain_band": scorecard.vs_domain_band,
        "summary_converged": summary_valid,
        "domain_converged": domain_valid,
        "summary_nll_mean": mean_sum,
        "domain_nll_mean": mean_dom,
        "midas_nll_mean": mean_mid,
        "secondary_count_delta_lpd_vs_summary": sec_delta_sum_mean,
        "secondary_count_delta_lpd_vs_domain": sec_delta_dom_mean,
        "bootstrap_vs_summary": boot_vs_summary,
        "bootstrap_vs_domain": boot_vs_domain,
        "seed_reports": seed_reports,
        "clean_meta": clean_meta,
    }
