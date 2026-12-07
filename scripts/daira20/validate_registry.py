#!/usr/bin/env python3
"""Executable contract validator, rubric classifier, and split-leakage guard for DAIRA-20 v1.1.1.

Strictly separates structural schema validation (for drafted contracts) from formal
scientific sign-off required before promoting any domain to `readiness_status == "ready"`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_DOMAIN_IDS: tuple[str, ...] = (
    "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10",
    "U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8", "U9", "U10",
)

VALID_READINESS_STATUSES: frozenset[str] = frozenset(
    {
        "ready",
        "contract_drafted_pending_signoff",
        "exploratory_pilot_accessed",
        "blocked",
    }
)

VALID_DATA_ACCESS_STATUSES: frozenset[str] = frozenset(
    {
        "accessed_in_wave1_pilot",
        "unaccessed_this_session_prior_unknown",
        "accessed_confirmatory",
    }
)

VALID_SCORE_FAMILIES: frozenset[str] = frozenset(
    {"binary_nll", "continuous_lpd", "censored_lpd"}
)

REQUIRED_CONTRACT_SECTIONS: tuple[str, ...] = (
    "source",
    "outcome",
    "model",
    "estimand",
    "split",
    "baselines",
    "scoring",
    "survival",
)

DISALLOWED_READY_ACCESS_TYPES: frozenset[str] = frozenset(
    {
        "gated_login_required",
        "metadata_only_missing_eval_matrix",
        "public_socrata_unpinned_rolling",
    }
)

MUTABLE_PIN_TOKENS: tuple[str, ...] = ("@master", "@main", "UNRESOLVED", "UNPINNED", "TBD")


@dataclass(frozen=True)
class DomainScorecard:
    """Five orthogonal DAIRA-20 v1.1 scorecard fields (never collapsed into one verdict)."""

    domain_id: str
    execution_status: str
    vs_summary_band: str
    vs_domain_band: str
    diagnostics: dict[str, Any]
    ranking_sensitivity: dict[str, Any]


def classify_binary_nll_gain(baseline_nll: float, midas_nll: float) -> str:
    """Classify relative binary NLL change using complete non-contradictory v1.1 bands.

    Requires finite strictly positive baseline NLL (> 0) and finite non-negative MIDAS NLL.
    Relative gain r = (baseline_nll - midas_nll) / baseline_nll:
      - GAIN         : r >= 0.05
      - NEAR-TIE     : -0.02 <= r <= 0.02
      - LOSS         : r < -0.05
      - INTERMEDIATE : all remaining finite values in [-0.05, -0.02) U (0.02, 0.05)
    """
    if (
        isinstance(baseline_nll, bool)
        or not isinstance(baseline_nll, (int, float))
        or not math.isfinite(float(baseline_nll))
        or float(baseline_nll) <= 0.0
    ):
        return "INVALID_BASELINE"
    if (
        isinstance(midas_nll, bool)
        or not isinstance(midas_nll, (int, float))
        or not math.isfinite(float(midas_nll))
        or float(midas_nll) < 0.0
    ):
        return "INVALID_PREDICTION"

    rel_gain = (float(baseline_nll) - float(midas_nll)) / float(baseline_nll)
    eps = 1e-12
    if rel_gain >= 0.05 - eps:
        return "GAIN"
    if abs(rel_gain) <= 0.02 + eps:
        return "NEAR-TIE"
    if rel_gain < -0.05 - eps:
        return "LOSS"
    return "INTERMEDIATE"


def classify_continuous_lpd_diff(
    baseline_lpd: float,
    midas_lpd: float,
    margin_nats: float | None,
) -> str:
    """Classify absolute posterior predictive lpd difference (nats/obs), invariant to units."""
    if (
        margin_nats is None
        or isinstance(margin_nats, bool)
        or not isinstance(margin_nats, (int, float))
        or not math.isfinite(float(margin_nats))
        or float(margin_nats) <= 0.0
    ):
        return "UNRESOLVED_MARGIN"
    if isinstance(baseline_lpd, bool) or not isinstance(baseline_lpd, (int, float)) or not math.isfinite(float(baseline_lpd)):
        return "INVALID_BASELINE"
    if isinstance(midas_lpd, bool) or not isinstance(midas_lpd, (int, float)) or not math.isfinite(float(midas_lpd)):
        return "INVALID_PREDICTION"

    delta = float(midas_lpd) - float(baseline_lpd)
    m = float(margin_nats)
    eps = 1e-12
    if delta >= m - eps:
        return "GAIN"
    if abs(delta) <= 0.4 * m + eps:
        return "NEAR-TIE"
    if delta <= -m + eps:
        return "LOSS"
    return "INTERMEDIATE"


def evaluate_domain_scorecard(
    *,
    domain_id: str,
    execution_status: str,
    score_family: str,
    midas_score: float | None,
    summary_baseline_score: float | None,
    domain_baseline_score: float | None = None,
    margin_nats: float | None = None,
    diagnostics: dict[str, Any] | None = None,
    ranking_sensitivity: dict[str, Any] | None = None,
) -> DomainScorecard:
    """Compute orthogonal vs_summary_band and vs_domain_band without contradiction."""
    if execution_status not in {"VALID_CONVERGED", "EXPLORATORY_PILOT_ACCESSED"}:
        return DomainScorecard(
            domain_id=domain_id,
            execution_status=execution_status,
            vs_summary_band="UNAVAILABLE",
            vs_domain_band="UNAVAILABLE",
            diagnostics=dict(diagnostics or {}),
            ranking_sensitivity=dict(ranking_sensitivity or {}),
        )

    def _score_pair(base: float | None) -> str:
        if base is None:
            return "UNAVAILABLE"
        if midas_score is None:
            return "INVALID_PREDICTION"
        if score_family == "binary_nll":
            return classify_binary_nll_gain(base, midas_score)
        if score_family in {"continuous_lpd", "censored_lpd"}:
            return classify_continuous_lpd_diff(base, midas_score, margin_nats)
        raise ValueError(f"Unsupported score_family: {score_family!r}")

    return DomainScorecard(
        domain_id=domain_id,
        execution_status=execution_status,
        vs_summary_band=_score_pair(summary_baseline_score),
        vs_domain_band=_score_pair(domain_baseline_score),
        diagnostics=dict(diagnostics or {}),
        ranking_sensitivity=dict(ranking_sensitivity or {}),
    )


def assert_pairs_respect_source_split(
    source_split_map: Mapping[Any, str],
    derived_pairs: Sequence[Mapping[str, Any]],
    *,
    left_source_key: str = "source_id_a",
    right_source_key: str = "source_id_b",
    pair_split_key: str = "split",
) -> None:
    """Verify every derived pairwise comparison stays strictly inside its source split."""
    for idx, row in enumerate(derived_pairs):
        a_id = row.get(left_source_key)
        b_id = row.get(right_source_key)
        if a_id not in source_split_map:
            raise ValueError(f"Pair row {idx}: left source unit {a_id!r} missing from source_split_map.")
        if b_id not in source_split_map:
            raise ValueError(f"Pair row {idx}: right source unit {b_id!r} missing from source_split_map.")
        split_a = source_split_map[a_id]
        split_b = source_split_map[b_id]
        if split_a != split_b:
            raise ValueError(
                f"Split leakage at pair row {idx}: source units {a_id!r} ({split_a}) "
                f"and {b_id!r} ({split_b}) cross train/test boundary."
            )
        if pair_split_key in row and row[pair_split_key] != split_a:
            raise ValueError(
                f"Split mismatch at pair row {idx}: pair split {row[pair_split_key]!r} "
                f"!= source split {split_a!r}."
            )


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val.strip()) > 0


def _is_unit_prob(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
        and 0.0 <= float(val) <= 1.0
    )


def validate_registry(
    registry: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Validate DAIRA-20 v1.1.1 registry structure, typed fields, and strict readiness gates.

    - Blocked and exploratory-pilot domains are NOT forced to pretend unsupported contracts
      are complete.
    - Entries marked `contract_drafted_pending_signoff` or `ready` must have valid finite
      split fractions in [0, 1], non-empty typed fields, immutable source pins, non-empty
      `model.builder_config`, and concrete `execution_contract` runner/test/bootstrap specs.
    - Entries marked `ready` MUST ADDITIONALLY carry an explicit `author_signoff` record
      (`signed_off=True`, `author`, `date`, `prior_access_confirmed=True`).
    """
    errors: list[str] = []

    if registry.get("schema_version") != "daira20.registry.v1.1":
        errors.append(f"Unexpected schema_version: {registry.get('schema_version')!r}")

    if not _is_nonempty_str(registry.get("original_prereg_commit")):
        errors.append("Missing original_prereg_commit reference.")

    domains = registry.get("domains")
    if not isinstance(domains, list):
        return [*errors, "'domains' must be a list."]

    ids = [d.get("id") for d in domains if isinstance(d, Mapping)]
    if tuple(ids) != EXPECTED_DOMAIN_IDS:
        errors.append(f"Domain IDs mismatch: expected {list(EXPECTED_DOMAIN_IDS)}, got {ids}")

    t2_rule = registry.get("tier2_aggregate_rule") or {}
    if t2_rule.get("fixed_denominator") != 10 or t2_rule.get("literal_majority_threshold") != 6:
        errors.append("tier2_aggregate_rule must lock fixed_denominator=10 and literal_majority_threshold=6.")

    retry = registry.get("retry_schedule") or {}
    if retry.get("trigger") != "convergence_only_never_score":
        errors.append("retry_schedule.trigger must be 'convergence_only_never_score'.")
    if not isinstance(retry.get("max_attempts"), int) or retry["max_attempts"] < 1 or retry["max_attempts"] > 3:
        errors.append("retry_schedule.max_attempts must be a small finite integer (1..3).")

    counts = {k: 0 for k in VALID_READINESS_STATUSES}

    for entry in domains:
        if not isinstance(entry, Mapping):
            errors.append("Non-object item found in domains list.")
            continue
        did = str(entry.get("id", "?"))
        status = entry.get("readiness_status")
        access = entry.get("data_access_status")
        blockers = entry.get("blockers")

        if status not in VALID_READINESS_STATUSES:
            errors.append(f"{did}: invalid readiness_status {status!r}")
        else:
            counts[status] += 1

        if access not in VALID_DATA_ACCESS_STATUSES:
            errors.append(f"{did}: invalid data_access_status {access!r}")

        if not isinstance(blockers, list):
            errors.append(f"{did}: blockers must be a list.")
            blockers = []

        for sec in REQUIRED_CONTRACT_SECTIONS:
            if not isinstance(entry.get(sec), Mapping):
                errors.append(f"{did}: missing structured contract section '{sec}'.")

        # Validate observed and masked fractions strictly inside [0, 1] whenever numeric
        split = entry.get("split") if isinstance(entry.get("split"), Mapping) else {}
        obs_f = split.get("observed_fraction")
        msk_f = split.get("masked_fraction")
        if obs_f is not None and not _is_unit_prob(obs_f):
            errors.append(f"{did}: split.observed_fraction ({obs_f!r}) must be finite in [0, 1].")
        if msk_f is not None and not _is_unit_prob(msk_f):
            errors.append(f"{did}: split.masked_fraction ({msk_f!r}) must be finite in [0, 1].")
        if (
            obs_f is not None
            and msk_f is not None
            and _is_unit_prob(obs_f)
            and _is_unit_prob(msk_f)
            and not math.isclose(float(obs_f) + float(msk_f), 1.0, abs_tol=1e-3)
        ):
            errors.append(
                f"{did}: split observed_fraction ({obs_f}) + masked_fraction ({msk_f}) != 1.0"
            )

        scoring = entry.get("scoring") if isinstance(entry.get("scoring"), Mapping) else {}
        score_family = scoring.get("score_family")
        if score_family not in VALID_SCORE_FAMILIES:
            errors.append(f"{did}: invalid scoring.score_family {score_family!r}")

        if status == "blocked" and len(blockers) == 0:
            errors.append(f"{did}: marked 'blocked' but blockers list is empty.")

        if status in {"ready", "contract_drafted_pending_signoff"}:
            if len(blockers) > 0:
                errors.append(f"{did}: status={status!r} cannot have active blockers: {blockers}")

            if access == "accessed_in_wave1_pilot":
                errors.append(
                    f"{did}: already accessed in Wave 1 pilot; cannot be marked {status!r} for untouched confirmatory execution."
                )

            source = entry.get("source") or {}
            urls = source.get("urls") or []
            objects = source.get("objects") or []
            if not urls or not objects:
                errors.append(f"{did}: status={status!r} missing source urls or objects.")
            if any("MISSING" in str(o).upper() or "UNRESOLVED" in str(o).upper() or "GATED" in str(o).upper() for o in objects):
                errors.append(f"{did}: status={status!r} has unresolved/missing source objects: {objects}")
            if not source.get("verified_accessible"):
                errors.append(f"{did}: status={status!r} requires source.verified_accessible=true.")
            if source.get("access_type") in DISALLOWED_READY_ACCESS_TYPES:
                errors.append(f"{did}: status={status!r} has disallowed source.access_type={source.get('access_type')!r}.")

            imm_pin = source.get("immutable_pin")
            if not _is_nonempty_str(imm_pin) or any(tok.lower() in str(imm_pin).lower() for tok in MUTABLE_PIN_TOKENS):
                errors.append(
                    f"{did}: status={status!r} requires immutable source.immutable_pin (commit SHA or DOI+exact file); got {imm_pin!r}."
                )

            outcome = entry.get("outcome") or {}
            lik = str(outcome.get("likelihood") or "")
            if not _is_nonempty_str(lik) or "UNRESOLVED" in lik.upper() or "UNIMPLEMENTED" in lik.upper():
                errors.append(f"{did}: status={status!r} has unsupported/unresolved likelihood {lik!r}.")

            model = entry.get("model") or {}
            if not model.get("builder_supported_today"):
                errors.append(f"{did}: status={status!r} requires model.builder_supported_today=true.")
            b_api = str(model.get("builder_api") or "")
            if not _is_nonempty_str(b_api) or "UNIMPLEMENTED" in b_api.upper() or "BLOCKED" in b_api.upper():
                errors.append(f"{did}: status={status!r} has unresolved builder_api {b_api!r}.")
            b_cfg = model.get("builder_config")
            if not isinstance(b_cfg, Mapping) or len(b_cfg) == 0:
                errors.append(f"{did}: status={status!r} requires non-empty model.builder_config.")

            # Typed non-empty split and scoring fields (D01 counterexample protection)
            for sfield in ("split_unit", "strategy", "cutoff_or_mask_rule"):
                if not _is_nonempty_str(split.get(sfield)):
                    errors.append(f"{did}: status={status!r} requires non-empty split.{sfield}.")
            if not (_is_unit_prob(obs_f) and _is_unit_prob(msk_f)):
                errors.append(f"{did}: status={status!r} requires finite observed_fraction and masked_fraction in [0, 1].")

            for scfield in ("primary_endpoint", "primary_score", "scoring_unit", "aggregation_rule", "uncertainty_method"):
                if not _is_nonempty_str(scoring.get(scfield)):
                    errors.append(f"{did}: status={status!r} requires non-empty scoring.{scfield}.")

            margin = scoring.get("practical_margin") or {}
            if not margin.get("resolved"):
                errors.append(f"{did}: status={status!r} has unresolved scoring.practical_margin.")
            if score_family in {"continuous_lpd", "censored_lpd"}:
                mn = margin.get("margin_nats")
                if mn is None or isinstance(mn, bool) or not isinstance(mn, (int, float)) or float(mn) <= 0.0:
                    errors.append(
                        f"{did}: status={status!r} continuous/censored domain requires positive practical_margin.margin_nats."
                    )

            # Executable contract metadata (runner script, synthetic test, frozen bootstrap, posterior mixing rule)
            exec_c = entry.get("execution_contract")
            if not isinstance(exec_c, Mapping):
                errors.append(f"{did}: status={status!r} requires structured execution_contract.")
            else:
                r_script = exec_c.get("runner_script")
                s_test = exec_c.get("synthetic_test")
                if not _is_nonempty_str(r_script):
                    errors.append(f"{did}: execution_contract.runner_script must be non-empty.")
                elif repo_root is not None and not (repo_root / str(r_script)).is_file():
                    errors.append(f"{did}: execution_contract.runner_script not found: {r_script}")
                if not _is_nonempty_str(s_test):
                    errors.append(f"{did}: execution_contract.synthetic_test must be non-empty.")
                elif repo_root is not None and not (repo_root / str(s_test)).is_file():
                    errors.append(f"{did}: execution_contract.synthetic_test not found: {s_test}")
                b_seed = exec_c.get("bootstrap_seed")
                b_reps = exec_c.get("bootstrap_reps")
                if isinstance(b_seed, bool) or not isinstance(b_seed, int):
                    errors.append(f"{did}: execution_contract.bootstrap_seed must be an integer.")
                if isinstance(b_reps, bool) or not isinstance(b_reps, int) or b_reps < 500:
                    errors.append(f"{did}: execution_contract.bootstrap_reps must be an integer >= 500.")
                pp_rule = exec_c.get("posterior_predictive_rule")
                expected_pp = (
                    "mean_p_across_draws_before_log_score"
                    if score_family == "binary_nll"
                    else "log_mean_exp_density_across_draws"
                )
                if pp_rule != expected_pp:
                    errors.append(
                        f"{did}: execution_contract.posterior_predictive_rule={pp_rule!r} != {expected_pp!r}."
                    )

        # Author scientific sign-off gate: ONLY `ready` requires explicit sign-off record
        if status == "ready":
            signoff = entry.get("author_signoff")
            if not isinstance(signoff, Mapping) or signoff.get("signed_off") is not True:
                errors.append(
                    f"{did}: status='ready' requires author_signoff.signed_off=true (schema validation != scientific sign-off)."
                )
            else:
                if not _is_nonempty_str(signoff.get("author")) or not _is_nonempty_str(signoff.get("date")):
                    errors.append(f"{did}: author_signoff requires non-empty author and date.")
                if signoff.get("prior_access_confirmed") is not True:
                    errors.append(f"{did}: author_signoff requires prior_access_confirmed=true before confirmatory fitting.")

    declared_summary = registry.get("readiness_summary")
    if isinstance(declared_summary, Mapping):
        for k, actual in counts.items():
            if declared_summary.get(k) != actual:
                errors.append(
                    f"readiness_summary['{k}']={declared_summary.get(k)} != actual count {actual}."
                )

    return errors


def validate_registry_file(path: Path, *, check_paths: bool = True) -> tuple[list[str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    repo_root = path.resolve().parents[1] if check_paths else None
    return validate_registry(data, repo_root=repo_root), data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate DAIRA-20 v1.1.1 contract registry.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "daira20_registry.json",
        help="Path to daira20_registry.json",
    )
    args = parser.parse_args(argv)
    errors, data = validate_registry_file(args.registry, check_paths=True)
    summary = data.get("readiness_summary", {})
    print(f"Registry : {args.registry}")
    print(f"Schema   : {data.get('schema_version')} (rev {data.get('contract_revision', '1.1')}) | Status: {data.get('status')}")
    print(
        "Readiness: "
        f"ready={summary.get('ready', 0)}, "
        f"contract_drafted_pending_signoff={summary.get('contract_drafted_pending_signoff', 0)}, "
        f"exploratory_pilot_accessed={summary.get('exploratory_pilot_accessed', 0)}, "
        f"blocked={summary.get('blocked', 0)}"
    )
    if errors:
        print(f"STRUCTURAL VALIDATION FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("STRUCTURAL VALIDATION: PASS (0 errors; note scientific sign-off remains separate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
