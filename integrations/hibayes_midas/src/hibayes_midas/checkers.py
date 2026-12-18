"""Pre-fit checker: is each model's design connected, given the features it will see?

This runs per model just before fitting, on the integer index features made
by ``extract_features`` (``{factor}_index`` / ``num_{factor}``), so it checks
exactly what the sampler gets, after every processor has run. It returns
``fail`` on a disconnected pair; HiBayES logs that and still fits. For a hard
stop use the ``audit_design_connectedness`` processor with ``on_disconnected: raise``.
"""

from __future__ import annotations

import numpy as np
from hibayes.analysis_state import ModelAnalysisState
from hibayes.check import Checker, CheckerResult, checker
from hibayes.ui import ModellingDisplay

from .design import audit_codes


@checker(when="before")
def design_connectedness(pairs: list[list[str]] | None = None) -> Checker:
    """Pass if every ``[row_factor, col_factor]`` index graph is one connected component.

    Pairs whose index features are absent are skipped (``NA`` if none are present).
    Diagnostics stored: ``design_components_{row}_x_{col}`` (component count).
    """
    pairs = pairs or [["model", "task"]]

    def check(
        state: ModelAnalysisState, display: ModellingDisplay | None = None
    ) -> tuple[ModelAnalysisState, CheckerResult]:
        feats = state.features or {}
        coords = state.coords or {}
        ran, ok = 0, True
        for row_f, col_f in pairs:
            ri, ci = f"{row_f}_index", f"{col_f}_index"
            if ri not in feats or ci not in feats:
                if display:
                    display.logger.info(f"design_connectedness: skipping {row_f} x {col_f} (no index features)")
                continue
            ran += 1
            rep = audit_codes(
                np.asarray(feats[ri]),
                np.asarray(feats[ci]),
                row_f,
                col_f,
                row_levels=coords.get(row_f),
                col_levels=coords.get(col_f),
                n_rows=int(feats.get(f"num_{row_f}", 0)) or None,
                n_cols=int(feats.get(f"num_{col_f}", 0)) or None,
            )
            state.add_diagnostic(f"design_components_{row_f}_x_{col_f}", rep.n_components)
            if display:
                display.logger.info(rep.message())
            ok &= rep.is_connected
        if ran == 0:
            return state, "NA"
        return state, "pass" if ok else "fail"

    return check
