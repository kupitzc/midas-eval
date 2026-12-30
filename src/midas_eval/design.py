"""Integrative design matrix construction and pre-fit identifiability auditing.

Data -> Artifact Seam (Stage 1b: Canonical Table -> Audited Indexed Design)
---------------------------------------------------------------------------
Why this file exists:
    Before burning MCMC compute, check whether the experimental design can
    actually identify the effects you want to estimate. Generalizing Table 4.1
    (the experiment-by-feature overlap matrix) from Kupitz (2020), this module
    audits bipartite connectedness across models, suites, scaffolds, and tasks,
    counts right-censored compute ceilings, flags infrastructure errors, and
    emits contiguous integer index arrays ready for PyMC / nutpie.

Where to look first:
    - ``audit_design_overlap``: pre-fit identifiability check (catches disconnected
      scaffolds, zero-bridge suites, and unidentifiable contrasts up front).
    - ``build_agent_design``: turns a validated trial DataFrame into an
      ``IndexedAgentDesign`` with clean factor maps and optional covariates.
    - ``audit_entity_item_graph``: general bipartite graph check for any
      entity-by-item evaluation table.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from midas_eval.schema import validate_agent_trials


@dataclass(frozen=True)
class DesignAudit:
    """Summary of design coverage, connectedness, censoring, and infrastructure errors."""

    n_trials: int
    n_models: int
    n_scaffolds: int
    n_suites: int
    n_task_families: int
    n_tasks: int
    n_fatal_errors: int
    n_compute_observed: int
    n_right_censored: int
    model_suite_counts: pd.DataFrame
    model_scaffold_counts: pd.DataFrame
    model_suite_connected: bool
    model_scaffold_connected: bool
    warnings: tuple[str, ...]

    def format_report(self) -> str:
        lines = [
            "=== MIDAS-Eval Integrative Design Audit ===",
            (
                f"Trials: {self.n_trials:,} | Models: {self.n_models} | Suites: {self.n_suites} | "
                f"Scaffolds: {self.n_scaffolds} | Task Families: {self.n_task_families} | "
                f"Tasks: {self.n_tasks}"
            ),
            (
                f"Compute observed: {self.n_compute_observed:,}/{self.n_trials:,} "
                f"({100.0 * self.n_compute_observed / max(self.n_trials, 1):.1f}%) | "
                f"Right-censored: {self.n_right_censored:,} | "
                f"Fatal errors flagged: {self.n_fatal_errors:,}"
            ),
            (
                f"Bipartite graph connected — model x suite: {self.model_suite_connected} | "
                f"model x scaffold: {self.model_scaffold_connected}"
            ),
        ]
        if self.warnings:
            lines.append("Identifiability / Data Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        else:
            lines.append("Identifiability / Data Warnings: None.")
        return "\n".join(lines)


@dataclass(frozen=True)
class IndexedAgentDesign:
    """Deterministic integer-indexed arrays ready for hierarchical Bayesian modeling."""

    df: pd.DataFrame
    models: tuple[str, ...]
    scaffolds: tuple[str, ...]
    suites: tuple[str, ...]
    task_families: tuple[str, ...]
    tasks: tuple[str, ...]
    model_idx: np.ndarray
    scaffold_idx: np.ndarray
    suite_idx: np.ndarray
    family_idx: np.ndarray
    task_idx: np.ndarray
    log2_human_minutes_centered: np.ndarray
    log2_human_minutes_mean: float
    y: np.ndarray
    log_compute: np.ndarray
    log_compute_cap: np.ndarray
    has_compute: np.ndarray
    is_right_censored: np.ndarray
    audit: DesignAudit
    X_cov: np.ndarray | None = None
    cov_names: tuple[str, ...] = ()
    X_dur_cov: np.ndarray | None = None
    dur_cov_names: tuple[str, ...] = ()


def _is_bipartite_connected(count_table: pd.DataFrame) -> bool:
    """Check whether a row-by-column count matrix forms a single connected component."""
    if count_table.shape[0] <= 1 or count_table.shape[1] <= 1:
        return True

    adj: dict[tuple[str, int], list[tuple[str, int]]] = {}
    nonzero_nodes: set[tuple[str, int]] = set()
    values = count_table.to_numpy()
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            if values[r, c] > 0:
                u = ("r", r)
                v = ("c", c)
                nonzero_nodes.add(u)
                nonzero_nodes.add(v)
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)

    if not nonzero_nodes:
        return False

    start = next(iter(nonzero_nodes))
    visited = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nbr in adj.get(node, ()):
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)

    return len(visited) == len(nonzero_nodes)


def audit_design_overlap(df: pd.DataFrame, *, require_accuracy: bool = True) -> DesignAudit:
    """Audit trial-level design overlap, bipartite connectedness, and data hygiene."""
    clean = validate_agent_trials(df, drop_fatal_errors=False, require_accuracy=require_accuracy)

    model_suite = pd.crosstab(clean["model"], clean["suite"])
    model_scaffold = pd.crosstab(clean["model"], clean["scaffold"])

    ms_conn = _is_bipartite_connected(model_suite)
    msc_conn = _is_bipartite_connected(model_scaffold)

    compute_raw = clean["compute_value"].to_numpy(dtype=float)
    cap_raw = clean["compute_cap"].to_numpy(dtype=float)
    cens_flag = clean["is_right_censored"].to_numpy(dtype=bool)
    has_val = np.isfinite(compute_raw) & (compute_raw > 0)
    cens_from_cap = cens_flag & (~has_val) & np.isfinite(cap_raw) & (cap_raw > 0)
    cens_missing_both = cens_flag & (~has_val) & (~cens_from_cap)
    has_compute = has_val | cens_from_cap
    n_fatal = int(clean["fatal_error_from"].notna().sum())
    n_cens = int((has_compute & cens_flag).sum())

    warnings: list[str] = []
    if int(cens_from_cap.sum()) > 0:
        warnings.append(
            f"{int(cens_from_cap.sum())} right-censored trials lacked `compute_value` and "
            "used positive `compute_cap` as observed follow-up time."
        )
    if int(cens_missing_both.sum()) > 0:
        warnings.append(
            f"{int(cens_missing_both.sum())} right-censored trials lack both positive "
            "`compute_value` and positive `compute_cap` and are excluded from duration likelihood."
        )
    if not ms_conn:
        warnings.append(
            "Model-by-suite bipartite graph is DISCONNECTED: the design cannot separate "
            "cross-component model and suite differences; the split depends on pooling "
            "assumptions and priors."
        )
    if not msc_conn:
        warnings.append(
            "Model-by-scaffold bipartite graph is DISCONNECTED: some scaffold effects are "
            "confounded with specific models."
        )
    if n_fatal > 0:
        warnings.append(
            f"{n_fatal} trials have non-null `fatal_error_from`; audit or exclude before "
            "interpreting capability estimates."
        )
    if int(has_compute.sum()) == 0:
        warnings.append("No positive compute values observed; only the accuracy submodel is active.")

    return DesignAudit(
        n_trials=len(clean),
        n_models=int(clean["model"].nunique()),
        n_scaffolds=int(clean["scaffold"].nunique()),
        n_suites=int(clean["suite"].nunique()),
        n_task_families=int(clean["task_family"].nunique()),
        n_tasks=int(clean["task_id"].nunique()),
        n_fatal_errors=n_fatal,
        n_compute_observed=int(has_compute.sum()),
        n_right_censored=n_cens,
        model_suite_counts=model_suite,
        model_scaffold_counts=model_scaffold,
        model_suite_connected=ms_conn,
        model_scaffold_connected=msc_conn,
        warnings=tuple(warnings),
    )


def _validate_cov_matrix(
    arr: np.ndarray | None,
    names: tuple[str, ...] | list[str] | None,
    *,
    n_expected: int,
    label: str,
) -> tuple[np.ndarray | None, tuple[str, ...]]:
    if arr is None:
        return None, ()
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != n_expected or mat.shape[1] == 0:
        raise ValueError(
            f"{label} must be a 2D array with shape ({n_expected}, n_cov > 0); got {mat.shape}."
        )
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) entries.")
    if names is None:
        out_names = tuple(f"{label}_{k}" for k in range(mat.shape[1]))
    else:
        out_names = tuple(str(c) for c in names)
        if len(out_names) != mat.shape[1]:
            raise ValueError(f"{label} names length ({len(out_names)}) != columns ({mat.shape[1]}).")
    return mat, out_names


def build_agent_design(
    df: pd.DataFrame,
    *,
    drop_fatal_errors: bool = True,
    require_accuracy: bool = True,
    X_cov: np.ndarray | None = None,
    cov_names: tuple[str, ...] | list[str] | None = None,
    X_dur_cov: np.ndarray | None = None,
    dur_cov_names: tuple[str, ...] | list[str] | None = None,
) -> IndexedAgentDesign:
    """Build deterministic integer indices and centered covariates for Track A MIDAS."""
    raw_audit = audit_design_overlap(df, require_accuracy=require_accuracy)
    validated_all = validate_agent_trials(df, drop_fatal_errors=False, require_accuracy=require_accuracy)
    x_cov_all, c_names = _validate_cov_matrix(X_cov, cov_names, n_expected=len(validated_all), label="X_cov")
    x_dur_all, d_names = _validate_cov_matrix(
        X_dur_cov, dur_cov_names, n_expected=len(validated_all), label="X_dur_cov"
    )

    if drop_fatal_errors:
        keep_mask = validated_all["fatal_error_from"].isna().to_numpy(dtype=bool)
        clean = validated_all.loc[keep_mask].reset_index(drop=True)
        x_cov_clean = x_cov_all[keep_mask] if x_cov_all is not None else None
        x_dur_clean = x_dur_all[keep_mask] if x_dur_all is not None else None
    else:
        clean = validated_all.reset_index(drop=True)
        x_cov_clean = x_cov_all
        x_dur_clean = x_dur_all

    if len(clean) == 0:
        raise ValueError("Zero trials remaining after filtering.")

    final_audit = (
        audit_design_overlap(clean, require_accuracy=require_accuracy)
        if drop_fatal_errors and raw_audit.n_fatal_errors > 0
        else raw_audit
    )

    models = tuple(sorted(clean["model"].unique().tolist()))
    scaffolds = tuple(sorted(clean["scaffold"].unique().tolist()))
    suites = tuple(sorted(clean["suite"].unique().tolist()))
    task_families = tuple(sorted(clean["task_family"].unique().tolist()))
    tasks = tuple(sorted(clean["task_id"].unique().tolist()))

    model_map = {k: i for i, k in enumerate(models)}
    scaffold_map = {k: i for i, k in enumerate(scaffolds)}
    suite_map = {k: i for i, k in enumerate(suites)}
    family_map = {k: i for i, k in enumerate(task_families)}
    task_map = {k: i for i, k in enumerate(tasks)}

    # Center log2(human_minutes) on unique tasks so repeated trials don't skew the horizon anchor.
    unique_task_minutes = clean.groupby("task_id", sort=True)["human_minutes"].first()
    log2_mean = float(np.log2(unique_task_minutes.to_numpy(dtype=float)).mean())
    log2_centered = np.log2(clean["human_minutes"].to_numpy(dtype=float)) - log2_mean

    compute_raw = clean["compute_value"].to_numpy(dtype=float)
    cap_raw = clean["compute_cap"].to_numpy(dtype=float)
    cens_flag = clean["is_right_censored"].to_numpy(dtype=bool)
    has_val = np.isfinite(compute_raw) & (compute_raw > 0)
    cens_from_cap = cens_flag & (~has_val) & np.isfinite(cap_raw) & (cap_raw > 0)
    effective_compute = np.where(cens_from_cap, cap_raw, compute_raw)
    has_compute = has_val | cens_from_cap
    is_cens = cens_flag & has_compute

    log_compute = np.full(len(clean), np.nan, dtype=float)
    log_compute[has_compute] = np.log(effective_compute[has_compute])

    log_cap = np.full(len(clean), np.inf, dtype=float)
    valid_cap = is_cens & np.isfinite(cap_raw) & (cap_raw > 0)
    log_cap[valid_cap] = np.log(cap_raw[valid_cap])
    # Ensure observed censored value does not numerically exceed its own upper bound.
    log_compute[valid_cap] = np.minimum(log_compute[valid_cap], log_cap[valid_cap])

    return IndexedAgentDesign(
        df=clean,
        models=models,
        scaffolds=scaffolds,
        suites=suites,
        task_families=task_families,
        tasks=tasks,
        model_idx=clean["model"].map(model_map).to_numpy(dtype=int),
        scaffold_idx=clean["scaffold"].map(scaffold_map).to_numpy(dtype=int),
        suite_idx=clean["suite"].map(suite_map).to_numpy(dtype=int),
        family_idx=clean["task_family"].map(family_map).to_numpy(dtype=int),
        task_idx=clean["task_id"].map(task_map).to_numpy(dtype=int),
        log2_human_minutes_centered=log2_centered,
        log2_human_minutes_mean=log2_mean,
        y=clean["score_binarized"].to_numpy(dtype=int),
        log_compute=log_compute,
        log_compute_cap=log_cap,
        has_compute=has_compute,
        is_right_censored=is_cens,
        audit=final_audit,
        X_cov=x_cov_clean,
        cov_names=c_names,
        X_dur_cov=x_dur_clean,
        dur_cov_names=d_names,
    )


@dataclass(frozen=True)
class EntityItemGraphAudit:
    """Bipartite connectedness audit for any entity x item table (e.g. Drug x StudyID)."""

    entity_col: str
    item_col: str
    n_entities: int
    n_items: int
    n_components: int
    is_connected: bool
    component_entity_counts: tuple[int, ...]
    entity_to_component: dict[str, int]
    warnings: tuple[str, ...]


def _distinct_labels(values: pd.Series) -> pd.Series:
    """One string label per distinct value, keeping e.g. ``1`` and ``"1"`` apart.

    Labels are ``str(value)``; if two distinct values would print the same,
    every label uses ``repr`` instead, so no two levels merge.
    """
    codes, uniques = pd.factorize(values, sort=False)
    labels = [str(v) for v in uniques]
    if len(set(labels)) < len(labels):
        labels = [repr(v) for v in uniques]
    return pd.Series([labels[c] for c in codes], index=values.index, dtype=object)


def audit_entity_item_graph(
    df: pd.DataFrame,
    *,
    entity_col: str = "model",
    item_col: str = "task_id",
) -> EntityItemGraphAudit:
    """Audit bipartite connectedness on arbitrary `(entity_col, item_col)` incidence graphs.

    Unlike `audit_design_overlap` (which checks model x suite and model x scaffold), this
    explicitly audits direct/indirect entity-to-entity bridges through shared items—crucial
    for single-suite NMA/IRT designs such as Drug x StudyID where disconnected components
    cannot identify between-component contrasts from likelihood alone.
    """
    if entity_col not in df.columns or item_col not in df.columns:
        raise ValueError(f"DataFrame must contain both `{entity_col}` and `{item_col}`.")

    sub = df[[entity_col, item_col]].dropna()
    ent_labels = _distinct_labels(sub[entity_col])
    item_labels = _distinct_labels(sub[item_col])
    entities = sorted(ent_labels.unique().tolist())
    items = sorted(item_labels.unique().tolist())
    if not entities or not items:
        return EntityItemGraphAudit(
            entity_col=entity_col,
            item_col=item_col,
            n_entities=len(entities),
            n_items=len(items),
            n_components=0,
            is_connected=False,
            component_entity_counts=(),
            entity_to_component={},
            warnings=(f"Empty `{entity_col}` x `{item_col}` bipartite graph.",),
        )

    adj: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for ent, itm in zip(ent_labels, item_labels, strict=True):
        u = ("E", ent)
        v = ("I", itm)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    visited: set[tuple[str, str]] = set()
    entity_to_comp: dict[str, int] = {}
    comp_entity_counts: list[int] = []
    comp_id = 0

    for ent in entities:
        start = ("E", ent)
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        ent_in_comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur[0] == "E":
                ent_in_comp.append(cur[1])
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        for e_name in ent_in_comp:
            entity_to_comp[e_name] = comp_id
        comp_entity_counts.append(len(ent_in_comp))
        comp_id += 1

    is_conn = len(comp_entity_counts) == 1
    warnings: list[str] = []
    if not is_conn:
        warnings.append(
            f"`{entity_col}` x `{item_col}` bipartite graph is DISCONNECTED into "
            f"{len(comp_entity_counts)} components (entity counts: {comp_entity_counts}); "
            "the design cannot separate between-component differences, so those "
            "contrasts depend on pooling assumptions and priors."
        )

    return EntityItemGraphAudit(
        entity_col=entity_col,
        item_col=item_col,
        n_entities=len(entities),
        n_items=len(items),
        n_components=len(comp_entity_counts),
        is_connected=is_conn,
        component_entity_counts=tuple(comp_entity_counts),
        entity_to_component=entity_to_comp,
        warnings=tuple(warnings),
    )
