"""Pre-fit design connectedness: can the data separate the effects we want to estimate?

A crossed design (models x tasks, models x scaffolds, ...) is an incidence graph.
If that graph splits into several connected components, then with separate
additive effects for both factors the observed combinations cannot distinguish
differences between components from differences in the other factor.
Estimates across components then depend on modelling assumptions, including
the pooling structure and priors.

This module is pure numpy/pandas so it can be called from a processor (on the
data frame) or from a pre-fit checker (on the integer index features).

Ported from midas-eval ``design.py`` (Kupitz, 2020, Table 4.1 generalised).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConnectednessReport:
    """Connected components of one two-factor incidence graph."""

    row_factor: str
    col_factor: str
    n_rows: int
    n_cols: int
    n_cells_observed: int
    n_components: int
    component_sizes: tuple[tuple[int, int], ...]  # (n_row_levels, n_col_levels) per component
    row_component: dict[str, int] = field(default_factory=dict)
    col_component: dict[str, int] = field(default_factory=dict)

    @property
    def is_connected(self) -> bool:
        return self.n_components <= 1

    @property
    def coverage(self) -> float:
        """Fraction of the full row x column grid that has any observation."""
        return self.n_cells_observed / max(self.n_rows * self.n_cols, 1)

    def message(self) -> str:
        head = (
            f"{self.row_factor} x {self.col_factor}: {self.n_rows} x {self.n_cols} levels, "
            f"{self.n_cells_observed} observed cells ({100 * self.coverage:.1f}% of grid), "
            f"{self.n_components} connected component(s)"
        )
        if self.is_connected:
            return head + "."
        parts = ", ".join(
            f"[{r} {self.row_factor} / {c} {self.col_factor}]" for r, c in self.component_sizes
        )
        return (
            head
            + f": {parts}. The design cannot separate cross-component differences in "
            f"{self.row_factor} and {self.col_factor}. Estimates depend on pooling "
            "assumptions and priors."
        )

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {"factor": self.row_factor, "level": k, "component": v}
            for k, v in self.row_component.items()
        ] + [
            {"factor": self.col_factor, "level": k, "component": v}
            for k, v in self.col_component.items()
        ]
        return pd.DataFrame(rows, columns=["factor", "level", "component"])


def _find(parent: np.ndarray, i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:  # path compression
        parent[i], i = root, parent[i]
    return root


def connected_components_from_codes(
    row_codes: np.ndarray, col_codes: np.ndarray, n_rows: int, n_cols: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Union-find over a bipartite graph given integer codes per observation.

    Returns ``(row_label, col_label, n_components)``. Levels with no
    observation get label ``-1`` and are not counted as components (they are
    unobserved, which is a different problem from being disconnected).
    """
    row_codes = np.asarray(row_codes, dtype=np.int64).ravel()
    col_codes = np.asarray(col_codes, dtype=np.int64).ravel()
    if row_codes.shape != col_codes.shape:
        raise ValueError("row and column codes must have the same length")

    parent = np.arange(n_rows + n_cols)
    seen = np.zeros(n_rows + n_cols, dtype=bool)
    pairs = np.unique(np.stack([row_codes, col_codes + n_rows], axis=1), axis=0)
    for a, b in pairs:
        seen[a] = seen[b] = True
        ra, rb = _find(parent, int(a)), _find(parent, int(b))
        if ra != rb:
            parent[rb] = ra

    roots = np.array([_find(parent, i) if seen[i] else -1 for i in range(n_rows + n_cols)])
    observed_roots = sorted({r for r in roots if r >= 0})
    relabel = {r: k for k, r in enumerate(observed_roots)}
    labels = np.array([relabel[r] if r >= 0 else -1 for r in roots])
    return labels[:n_rows], labels[n_rows:], len(observed_roots)


def _factorize_levels(values: pd.Series) -> tuple[np.ndarray, list[str], list]:
    """Integer codes for distinct values, keeping e.g. ``1`` and ``"1"`` apart.

    Levels are sorted where the values allow it. Labels are ``str(value)``;
    if two distinct values would print the same, ``repr`` is used instead so
    the membership table stays unambiguous.
    """
    codes, uniques = pd.factorize(values, sort=False)
    uniques = list(uniques)
    try:
        order = sorted(range(len(uniques)), key=lambda i: uniques[i])
    except TypeError:  # mixed types that do not compare
        order = list(range(len(uniques)))
    remap = np.empty(len(uniques), dtype=np.int64)
    remap[order] = np.arange(len(uniques))
    levels = [uniques[i] for i in order]
    labels = [str(v) for v in levels]
    if len(set(labels)) < len(labels):
        labels = [repr(v) for v in levels]
    return remap[codes], labels, levels


def _factorize(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    codes, labels, _ = _factorize_levels(values)
    return codes, labels


def audit_pair(
    df: pd.DataFrame, row_factor: str, col_factor: str
) -> ConnectednessReport:
    """Connectedness of the ``row_factor`` x ``col_factor`` graph in a data frame.

    Rows missing either value are left out. Distinct values stay distinct
    levels even when they print the same (``1`` and ``"1"``).
    """
    missing = [c for c in (row_factor, col_factor) if c not in df.columns]
    if missing:
        raise ValueError(f"Columns {missing} not in data. Available: {list(df.columns)}")
    sub = df[[row_factor, col_factor]].dropna()
    r, row_levels = _factorize(sub[row_factor])
    c, col_levels = _factorize(sub[col_factor])
    return audit_codes(r, c, row_factor, col_factor, row_levels, col_levels)


def audit_codes(
    row_codes: np.ndarray,
    col_codes: np.ndarray,
    row_factor: str,
    col_factor: str,
    row_levels: list | None = None,
    col_levels: list | None = None,
    n_rows: int | None = None,
    n_cols: int | None = None,
) -> ConnectednessReport:
    """Connectedness from integer codes (e.g. ``model_index`` / ``task_index`` features)."""
    row_codes = np.asarray(row_codes).ravel()
    col_codes = np.asarray(col_codes).ravel()
    if len(row_codes) == 0:
        raise ValueError(f"{row_factor} x {col_factor}: no observations to audit")
    if not (np.issubdtype(row_codes.dtype, np.integer) and np.issubdtype(col_codes.dtype, np.integer)):
        raise ValueError(f"{row_factor} x {col_factor}: codes must be integers")
    n_rows = n_rows if n_rows is not None else (len(row_levels) if row_levels else int(row_codes.max(initial=-1)) + 1)
    n_cols = n_cols if n_cols is not None else (len(col_levels) if col_levels else int(col_codes.max(initial=-1)) + 1)
    if row_codes.min() < 0 or col_codes.min() < 0 or row_codes.max() >= n_rows or col_codes.max() >= n_cols:
        raise ValueError(f"{row_factor} x {col_factor}: codes out of range for {n_rows} x {n_cols} levels")
    row_levels = row_levels or [str(i) for i in range(n_rows)]
    col_levels = col_levels or [str(i) for i in range(n_cols)]

    row_lab, col_lab, n_comp = connected_components_from_codes(row_codes, col_codes, n_rows, n_cols)
    sizes = tuple(
        (int((row_lab == k).sum()), int((col_lab == k).sum())) for k in range(n_comp)
    )
    n_cells = len(np.unique(np.stack([row_codes, col_codes], axis=1), axis=0)) if len(row_codes) else 0
    return ConnectednessReport(
        row_factor=row_factor,
        col_factor=col_factor,
        n_rows=n_rows,
        n_cols=n_cols,
        n_cells_observed=n_cells,
        n_components=n_comp,
        component_sizes=sizes,
        row_component={str(row_levels[i]): int(row_lab[i]) for i in range(n_rows)},
        col_component={str(col_levels[i]): int(col_lab[i]) for i in range(n_cols)},
    )


def largest_component_mask(
    df: pd.DataFrame, report: ConnectednessReport, audited: pd.Series | None = None
) -> pd.Series:
    """Rows of ``df`` that fall inside the component holding the most observations.

    ``audited`` marks the rows the report was computed from (default: all
    rows). Levels are matched the same way ``audit_pair`` built them, so the
    component is chosen by audited observations; any row, audited or not, is
    kept only if both its levels sit in that component.
    """
    audited = pd.Series(True, index=df.index) if audited is None else audited.astype(bool)
    pair = df[[report.row_factor, report.col_factor]]
    base = pair.loc[audited].dropna()

    def component_of(factor: str, table: dict[str, int]) -> np.ndarray:
        _, labels, levels = _factorize_levels(base[factor])
        comp = np.array([table[label] for label in labels] + [-1])
        # Index lookup keeps 1 and "1" apart, like factorize; unseen or missing -> -1.
        idx = pd.Index(levels, dtype=object).get_indexer(pair[factor].astype(object))
        return comp[idx]  # idx == -1 picks the trailing -1

    row_comp = pd.Series(component_of(report.row_factor, report.row_component), index=df.index)
    col_comp = pd.Series(component_of(report.col_factor, report.col_component), index=df.index)
    counts = row_comp.loc[audited & (row_comp >= 0)].value_counts()
    keep = counts.idxmax() if len(counts) else -2
    return (row_comp == keep) & (col_comp == keep)
