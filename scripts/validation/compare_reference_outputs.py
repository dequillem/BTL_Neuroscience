#!/usr/bin/env python3
"""Validate single-MRI pipeline outputs and gate cross-GPU reference comparison.

Strictly separates:
  1. ``internal_stage_validation``: NIfTI geometry, affine, orientation (RAS),
     binary masks, finite values, Fixed Crop v2 shape, MedicalNet 512D float32
     embedding finiteness/norm, atomic checkpoint integrity, and PASS provenance
     across all 5 stages.
  2. ``reference_equivalence``: read-only quantitative comparison against a
     reference subject directory (e.g. Windows RTX 3050 run).

CRITICAL THRESHOLD POLICY:
  - This module NEVER invents numerical cross-GPU thresholds.
  - The repository's existing ``scientific_equivalence.json`` ("zero output
    change") applies strictly to same-GPU MedicalNet persistent-worker reuse
    with identical upstream inputs; no approved cross-GPU numerical equivalence
    thresholds currently exist in the repository.
  - Therefore, when ``reference_root`` is provided WITHOUT an explicit,
    authorized ``equivalence_thresholds`` specification, this comparator
    computes all diagnostic metrics and returns ``NOT_EVALUATED`` (NEVER
    ``PASS``).
  - When ``equivalence_thresholds`` IS provided, every applicable threshold is
    evaluated strictly: any violation or missing required metric produces
    ``FAIL``; any unsupported threshold key produces ``NOT_EVALUATED``.

No participant identifiers are logged or written.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.mri_batch_executor import STAGE_ORDER
from scripts.portable_pipeline import (
    PortablePipelineError,
    validate_portable_stage_outputs,
)
from scripts.provenance import compute_scientific_fingerprints
from scripts.run_pipeline import (
    _valid_sha256,
    atomic_write_json,
    inspect_stage_resume_state,
    sha256_file,
)
from scripts.runtime_config import RuntimeConfig, load_runtime_config

PILOT_VALIDATION_SCHEMA = "BTL_PORTABLE_PILOT_VALIDATION_V2"

COMPARISON_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("synthstrip_mask", "synthstrip/brain_mask.nii.gz", "mask"),
    ("synthstrip_stripped", "synthstrip/stripped.nii.gz", "volume"),
    ("resampled_mask", "resample/resampled_brain_mask.nii.gz", "mask"),
    ("resampled_intensity", "resample/resampled_intensity.nii.gz", "volume"),
    ("cropped_mask", "zscore_crop/cropped_brain_mask.nii.gz", "mask"),
    ("preprocessed_volume", "zscore_crop/preprocessed.nii.gz", "volume"),
    ("medicalnet_embedding", "medicalnet/embedding.npy", "embedding"),
)

SUPPORTED_THRESHOLD_KEYS: dict[str, frozenset[str]] = {
    "mask": frozenset(
        (
            "min_dice",
            "max_disagreement_voxels",
            "max_disagreement_fraction",
            "require_affine_match",
        )
    ),
    "volume": frozenset(
        (
            "max_abs_difference",
            "max_mean_abs_difference",
            "max_relative_l2_difference",
            "require_affine_match",
        )
    ),
    "embedding": frozenset(
        (
            "min_cosine_similarity_float64",
            "max_abs_difference",
            "max_mean_abs_difference",
            "max_relative_l2_difference",
        )
    ),
}

NO_APPROVED_CROSS_GPU_THRESHOLDS_REASON = (
    "No approved cross-GPU numerical equivalence thresholds exist in the repository. "
    "The existing scientific_equivalence.json policy ('zero output change') applies "
    "only to same-GPU MedicalNet worker reuse with identical upstream inputs. "
    "Provide explicit authorized thresholds to evaluate cross-GPU equivalence."
)


def compare_binary_masks(candidate_path: Path, reference_path: Path) -> dict[str, Any]:
    cand_img = nib.load(str(candidate_path))
    ref_img = nib.load(str(reference_path))
    cand_arr = np.asarray(cand_img.dataobj) > 0
    ref_arr = np.asarray(ref_img.dataobj) > 0

    if cand_arr.shape != ref_arr.shape:
        raise RuntimeError("Mask shapes do not match reference.")
    affine_match = bool(np.allclose(cand_img.affine, ref_img.affine, atol=1e-5, rtol=0))

    intersection = int(np.logical_and(cand_arr, ref_arr).sum())
    union = int(np.logical_or(cand_arr, ref_arr).sum())
    cand_sum = int(cand_arr.sum())
    ref_sum = int(ref_arr.sum())
    disagreement = int(np.count_nonzero(cand_arr != ref_arr))
    total = int(cand_arr.size)
    dice = (2.0 * intersection / (cand_sum + ref_sum)) if (cand_sum + ref_sum) > 0 else 0.0

    cand_hash = sha256_file(candidate_path)
    ref_hash = sha256_file(reference_path)

    return {
        "candidate_sha256": cand_hash,
        "reference_sha256": ref_hash,
        "byte_equal": cand_hash == ref_hash,
        "array_equal": disagreement == 0,
        "affine_match": affine_match,
        "shape": list(cand_arr.shape),
        "total_voxels": total,
        "disagreement_voxels": disagreement,
        "disagreement_fraction": float(disagreement / total) if total else 0.0,
        "intersection_voxels": intersection,
        "union_voxels": union,
        "dice": float(dice),
    }


def compare_float_volumes(candidate_path: Path, reference_path: Path) -> dict[str, Any]:
    cand_img = nib.load(str(candidate_path))
    ref_img = nib.load(str(reference_path))
    cand_arr = np.asarray(cand_img.dataobj, dtype=np.float64)
    ref_arr = np.asarray(ref_img.dataobj, dtype=np.float64)

    if cand_arr.shape != ref_arr.shape:
        raise RuntimeError("Volume shapes do not match reference.")
    affine_match = bool(np.allclose(cand_img.affine, ref_img.affine, atol=1e-5, rtol=0))

    diff = np.abs(cand_arr - ref_arr)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref_arr))
    diff_norm = float(np.linalg.norm(cand_arr - ref_arr))
    rel_l2 = float(diff_norm / ref_norm) if ref_norm > 0 else float("inf")

    cand_hash = sha256_file(candidate_path)
    ref_hash = sha256_file(reference_path)

    return {
        "candidate_sha256": cand_hash,
        "reference_sha256": ref_hash,
        "byte_equal": cand_hash == ref_hash,
        "array_equal": bool(np.array_equal(cand_arr, ref_arr)),
        "affine_match": affine_match,
        "shape": list(cand_arr.shape),
        "orientation_candidate": list(nib.aff2axcodes(cand_img.affine)),
        "orientation_reference": list(nib.aff2axcodes(ref_img.affine)),
        "all_finite": bool(np.isfinite(cand_arr).all()),
        "max_abs_difference": max_abs,
        "mean_abs_difference": mean_abs,
        "relative_l2_difference": rel_l2,
    }


def compare_embeddings(candidate_path: Path, reference_path: Path) -> dict[str, Any]:
    cand = np.load(candidate_path, allow_pickle=False).astype(np.float64)
    ref = np.load(reference_path, allow_pickle=False).astype(np.float64)

    if cand.shape != ref.shape:
        raise RuntimeError("Embedding shapes do not match reference.")
    diff = np.abs(cand - ref)
    cand_norm = float(np.linalg.norm(cand))
    ref_norm = float(np.linalg.norm(ref))
    cosine = (
        float(np.dot(cand, ref) / (cand_norm * ref_norm))
        if cand_norm > 0 and ref_norm > 0
        else 0.0
    )
    rel_l2 = (
        float(np.linalg.norm(cand - ref) / ref_norm)
        if ref_norm > 0
        else float("inf")
    )

    cand_hash = sha256_file(candidate_path)
    ref_hash = sha256_file(reference_path)

    return {
        "candidate_sha256": cand_hash,
        "reference_sha256": ref_hash,
        "byte_equal": cand_hash == ref_hash,
        "array_equal": bool(np.array_equal(cand, ref)),
        "shape": list(cand.shape),
        "all_finite": bool(np.isfinite(cand).all()),
        "candidate_l2_norm": cand_norm,
        "reference_l2_norm": ref_norm,
        "max_abs_difference": float(diff.max()),
        "mean_abs_difference": float(diff.mean()),
        "relative_l2_difference": rel_l2,
        "cosine_similarity_float64": cosine,
    }


def evaluate_reference_thresholds(
    metrics: Mapping[str, Mapping[str, Any]],
    equivalence_thresholds: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Evaluate computed comparison metrics against explicit authorized thresholds.

    Returns a structured evaluation dictionary with status in
    ``{"PASS", "FAIL", "NOT_EVALUATED"}``. Never invents thresholds.
    """
    if not equivalence_thresholds:
        return {
            "status": "NOT_EVALUATED",
            "reason": NO_APPROVED_CROSS_GPU_THRESHOLDS_REASON,
            "thresholds_applied": None,
            "violations": [],
            "missing_metrics": [],
            "unsupported_thresholds": [],
        }

    if not isinstance(equivalence_thresholds, Mapping):
        return {
            "status": "NOT_EVALUATED",
            "reason": "Equivalence thresholds must be a mapping.",
            "thresholds_applied": None,
            "violations": [],
            "missing_metrics": [],
            "unsupported_thresholds": ["<root>"],
        }

    label_to_kind = {label: kind for label, _rel, kind in COMPARISON_PAIRS}
    unsupported: list[str] = []
    missing_metrics: list[str] = []
    violations: list[dict[str, Any]] = []
    evaluated_rule_count = 0

    for label, rules in equivalence_thresholds.items():
        if label not in label_to_kind:
            unsupported.append(f"artifact:{label}")
            continue
        if not isinstance(rules, Mapping) or not rules:
            unsupported.append(f"artifact:{label}:empty_or_invalid_rules")
            continue
        kind = label_to_kind[label]
        allowed_keys = SUPPORTED_THRESHOLD_KEYS[kind]
        for rule_key in rules:
            if rule_key not in allowed_keys:
                unsupported.append(f"{label}.{rule_key}")

    if unsupported:
        return {
            "status": "NOT_EVALUATED",
            "reason": "Unsupported or unrecognized equivalence threshold key(s) supplied.",
            "thresholds_applied": dict(equivalence_thresholds),
            "violations": [],
            "missing_metrics": [],
            "unsupported_thresholds": sorted(unsupported),
        }

    for label, rules in equivalence_thresholds.items():
        observed = metrics.get(label)
        if not isinstance(observed, Mapping):
            missing_metrics.append(label)
            continue

        for rule_key, bound in rules.items():
            evaluated_rule_count += 1
            if rule_key == "require_affine_match":
                val = observed.get("affine_match")
                if not isinstance(val, bool):
                    missing_metrics.append(f"{label}.affine_match")
                elif bool(bound) and not val:
                    violations.append(
                        {"artifact": label, "rule": rule_key, "observed": val, "limit": bool(bound)}
                    )
                continue

            metric_key_map = {
                "min_dice": ("dice", "min"),
                "max_disagreement_voxels": ("disagreement_voxels", "max"),
                "max_disagreement_fraction": ("disagreement_fraction", "max"),
                "max_abs_difference": ("max_abs_difference", "max"),
                "max_mean_abs_difference": ("mean_abs_difference", "max"),
                "max_relative_l2_difference": ("relative_l2_difference", "max"),
                "min_cosine_similarity_float64": ("cosine_similarity_float64", "min"),
            }
            metric_key, direction = metric_key_map[rule_key]
            raw_val = observed.get(metric_key)
            if raw_val is None or isinstance(raw_val, bool):
                missing_metrics.append(f"{label}.{metric_key}")
                continue
            try:
                numeric_val = float(raw_val)
                numeric_bound = float(bound)
            except (TypeError, ValueError):
                unsupported.append(f"{label}.{rule_key}:non_numeric")
                continue
            if not math.isfinite(numeric_val) or not math.isfinite(numeric_bound):
                violations.append(
                    {
                        "artifact": label,
                        "rule": rule_key,
                        "observed": raw_val,
                        "limit": bound,
                        "reason": "non_finite",
                    }
                )
                continue
            if direction == "min" and numeric_val < numeric_bound:
                violations.append(
                    {
                        "artifact": label,
                        "rule": rule_key,
                        "observed": numeric_val,
                        "limit": numeric_bound,
                    }
                )
            elif direction == "max" and numeric_val > numeric_bound:
                violations.append(
                    {
                        "artifact": label,
                        "rule": rule_key,
                        "observed": numeric_val,
                        "limit": numeric_bound,
                    }
                )

    if unsupported:
        return {
            "status": "NOT_EVALUATED",
            "reason": "Non-numeric threshold bound supplied.",
            "thresholds_applied": dict(equivalence_thresholds),
            "violations": violations,
            "missing_metrics": missing_metrics,
            "unsupported_thresholds": sorted(unsupported),
        }

    if missing_metrics or violations:
        return {
            "status": "FAIL",
            "reason": (
                "Reference comparison violated threshold(s) or lacked required metric(s)."
            ),
            "thresholds_applied": dict(equivalence_thresholds),
            "violations": violations,
            "missing_metrics": sorted(missing_metrics),
            "unsupported_thresholds": [],
        }

    if evaluated_rule_count == 0:
        return {
            "status": "NOT_EVALUATED",
            "reason": "No applicable equivalence thresholds were evaluated.",
            "thresholds_applied": None,
            "violations": [],
            "missing_metrics": [],
            "unsupported_thresholds": [],
        }

    return {
        "status": "PASS",
        "reason": "All configured reference equivalence thresholds satisfied.",
        "thresholds_applied": dict(equivalence_thresholds),
        "violations": [],
        "missing_metrics": [],
        "unsupported_thresholds": [],
    }


def validate_and_compare_subject(
    *,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
    expected_source_hash: str,
    reference_root: Path | None = None,
    equivalence_thresholds: Mapping[str, Mapping[str, Any]] | None = None,
    require_reference_comparison: bool = False,
) -> dict[str, Any]:
    """Validate all 5 stage outputs and optionally gate cross-GPU equivalence.

    Strictly read-only with respect to both ``sample_root`` and ``reference_root``.
    """
    scientific = compute_scientific_fingerprints(config)
    stage_hashes = scientific["stage_fingerprints"]

    resume_state = inspect_stage_resume_state(
        sample_root, expected_source_hash, stage_hashes
    )
    checkpoint_ok = resume_state.get("state") == "COMPLETE_VERIFIED"

    stage_validation: dict[str, str] = {}
    stage_errors: dict[str, str] = {}
    for stage_name in STAGE_ORDER:
        try:
            validate_portable_stage_outputs(stage_name, config, source_path, sample_root)
            stage_validation[stage_name] = "PASS"
        except Exception as exc:
            stage_validation[stage_name] = "FAIL"
            stage_errors[stage_name] = type(exc).__name__

    internal_ok = bool(
        checkpoint_ok and all(v == "PASS" for v in stage_validation.values())
    )
    internal_section: dict[str, Any] = {
        "status": "PASS" if internal_ok else "FAIL",
        "checkpoint_state": resume_state.get("state"),
        "checkpoint_verified": checkpoint_ok,
        "stage_validation": stage_validation,
        "stage_errors": stage_errors,
    }

    # Cross-runtime reference comparison (distinct from internal stage validation)
    if reference_root is None:
        if require_reference_comparison:
            ref_section: dict[str, Any] = {
                "requested": False,
                "required": True,
                "status": "NOT_EVALUATED",
                "reason": "Reference comparison is required but no reference_root was supplied.",
                "thresholds_applied": None,
                "metrics": None,
                "missing_artifacts": [],
                "violations": [],
                "missing_metrics": [],
                "unsupported_thresholds": [],
            }
        else:
            ref_section = {
                "requested": False,
                "required": False,
                "status": "NOT_REQUESTED",
                "reason": (
                    "Reference comparison was not requested; internal validation alone "
                    "does NOT establish cross-GPU scientific equivalence."
                ),
                "thresholds_applied": None,
                "metrics": None,
                "missing_artifacts": [],
                "violations": [],
                "missing_metrics": [],
                "unsupported_thresholds": [],
            }
    else:
        ref_root = Path(reference_root)
        metrics: dict[str, Any] = {}
        missing_artifacts: list[str] = []
        comparison_errors: list[dict[str, str]] = []
        for label, rel, kind in COMPARISON_PAIRS:
            cand_p = sample_root / rel
            ref_p = ref_root / rel
            if not cand_p.is_file() or not ref_p.is_file():
                missing_artifacts.append(label)
                continue
            try:
                if kind == "mask":
                    metrics[label] = compare_binary_masks(cand_p, ref_p)
                elif kind == "volume":
                    metrics[label] = compare_float_volumes(cand_p, ref_p)
                else:
                    metrics[label] = compare_embeddings(cand_p, ref_p)
            except Exception as exc:
                comparison_errors.append({"artifact": label, "error": type(exc).__name__})

        if comparison_errors:
            ref_section = {
                "requested": True,
                "required": bool(require_reference_comparison),
                "status": "FAIL",
                "reason": "One or more reference artifacts failed structural/geometry comparison.",
                "thresholds_applied": dict(equivalence_thresholds)
                if isinstance(equivalence_thresholds, Mapping)
                else None,
                "metrics": metrics,
                "missing_artifacts": missing_artifacts,
                "comparison_errors": comparison_errors,
                "violations": [],
                "missing_metrics": [],
                "unsupported_thresholds": [],
            }
        else:
            eval_res = evaluate_reference_thresholds(metrics, equivalence_thresholds)
            ref_section = {
                "requested": True,
                "required": bool(require_reference_comparison),
                "status": eval_res["status"],
                "reason": eval_res["reason"],
                "thresholds_applied": eval_res["thresholds_applied"],
                "metrics": metrics,
                "missing_artifacts": missing_artifacts,
                "comparison_errors": [],
                "violations": eval_res["violations"],
                "missing_metrics": eval_res["missing_metrics"],
                "unsupported_thresholds": eval_res["unsupported_thresholds"],
            }

    # Overall status propagation (never promote NOT_EVALUATED or FAIL to PASS)
    if internal_section["status"] != "PASS":
        overall_status = "FAIL"
    elif ref_section["status"] == "FAIL":
        overall_status = "FAIL"
    elif ref_section["status"] == "NOT_EVALUATED":
        overall_status = "NOT_EVALUATED"
    else:
        overall_status = "PASS"

    return {
        "schema_version": PILOT_VALIDATION_SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "batch_namespace": config.batch_namespace,
        "source_sha256": str(expected_source_hash).strip().lower(),
        "status": overall_status,
        "internal_stage_validation": internal_section,
        "reference_equivalence": ref_section,
        "scientifically_equivalent_to_reference": (
            True
            if ref_section["status"] == "PASS"
            else False
            if ref_section["status"] == "FAIL"
            else None
        ),
        "scientific_fingerprint": scientific["overall_scientific_sha256"],
        "stage_fingerprints": stage_hashes,
        # Preserve legacy keys for backwards clarity without conflating statuses.
        "checkpoint_state": internal_section["checkpoint_state"],
        "checkpoint_verified": internal_section["checkpoint_verified"],
        "stage_validation": internal_section["stage_validation"],
        "reference_comparison": ref_section["metrics"],
        "participant_identifiers_included": False,
    }


def write_pilot_validation_report(
    report_path: Path, report: Mapping[str, Any]
) -> Path:
    """Persist pilot validation report atomically outside per-subject dirs."""
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, dict(report))
    return target


def verify_pilot_validation_gate(
    *,
    report_path: Path,
    config: RuntimeConfig,
    expected_pilot_namespace: str,
    expected_source_sha256: str | None = None,
    eligible_source_hashes: set[str] | None = None,
    pilot_sample_root: Path | None = None,
    require_reference_comparison: bool = False,
) -> dict[str, Any]:
    """Independently verify persisted pilot_validation_report.json before batch execution.

    Blocks batch execution if the report is missing, failed, NOT_EVALUATED,
    stale (scientific fingerprint changed), associated with a different
    namespace or pilot MRI, or missing required reference equivalence PASS.
    """
    path = Path(report_path)
    if path.is_symlink() or not path.is_file():
        raise PortablePipelineError(
            "PILOT_GATE_MISSING",
            "Pilot validation report is missing. Run Cell 7 pilot validation before batch execution.",
        )

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PortablePipelineError(
            "PILOT_GATE_INVALID",
            "Pilot validation report is not valid JSON.",
        ) from exc

    if not isinstance(report, dict) or report.get("schema_version") != PILOT_VALIDATION_SCHEMA:
        raise PortablePipelineError(
            "PILOT_GATE_INVALID",
            "Pilot validation report schema version is missing or unsupported.",
        )

    if report.get("batch_namespace") != expected_pilot_namespace:
        raise PortablePipelineError(
            "PILOT_GATE_NAMESPACE_MISMATCH",
            "Pilot validation report namespace does not match expected pilot namespace.",
        )

    report_source_hash = str(report.get("source_sha256", "")).strip().lower()
    if not _valid_sha256(report_source_hash):
        raise PortablePipelineError(
            "PILOT_GATE_INVALID",
            "Pilot validation report has an invalid source_sha256.",
        )

    if expected_source_sha256 is not None:
        if report_source_hash != str(expected_source_sha256).strip().lower():
            raise PortablePipelineError(
                "PILOT_GATE_PILOT_MISMATCH",
                "Pilot validation report belongs to a different MRI than the current pilot selection.",
            )

    if eligible_source_hashes is not None and report_source_hash not in {
        h.lower() for h in eligible_source_hashes
    }:
        raise PortablePipelineError(
            "PILOT_GATE_COHORT_MISMATCH",
            "Pilot validation report MRI is not in the approved 147-candidate cohort.",
        )

    # Verify scientific fingerprint freshness (blocks stale reports after code/config/asset edits)
    current_sci = compute_scientific_fingerprints(config)
    if report.get("scientific_fingerprint") != current_sci["overall_scientific_sha256"]:
        raise PortablePipelineError(
            "PILOT_GATE_STALE",
            "Pilot validation report is stale: scientific fingerprint differs from current runtime.",
        )
    if report.get("stage_fingerprints") != current_sci["stage_fingerprints"]:
        raise PortablePipelineError(
            "PILOT_GATE_STALE",
            "Pilot validation report stage fingerprints differ from current runtime.",
        )

    internal = report.get("internal_stage_validation")
    if not isinstance(internal, dict) or internal.get("status") != "PASS":
        raise PortablePipelineError(
            "PILOT_GATE_FAILED",
            "Pilot internal stage validation did not PASS.",
        )
    if internal.get("checkpoint_verified") is not True:
        raise PortablePipelineError(
            "PILOT_GATE_FAILED",
            "Pilot checkpoint verification did not PASS.",
        )
    stage_val = internal.get("stage_validation", {})
    if not isinstance(stage_val, dict) or any(
        stage_val.get(stage_name) != "PASS" for stage_name in STAGE_ORDER
    ):
        raise PortablePipelineError(
            "PILOT_GATE_FAILED",
            "Not all 5 pipeline stages passed in pilot validation report.",
        )

    ref_eq = report.get("reference_equivalence")
    if not isinstance(ref_eq, dict):
        raise PortablePipelineError(
            "PILOT_GATE_INVALID",
            "Pilot validation report is missing reference_equivalence section.",
        )
    ref_status = ref_eq.get("status")
    if ref_status == "FAIL":
        raise PortablePipelineError(
            "PILOT_GATE_REFERENCE_FAILED",
            "Pilot cross-GPU reference comparison FAILED.",
        )
    if require_reference_comparison:
        if ref_eq.get("requested") is not True or ref_status != "PASS":
            raise PortablePipelineError(
                "PILOT_GATE_REFERENCE_REQUIRED",
                f"Required cross-GPU reference comparison did not PASS (status={ref_status}).",
            )
    elif ref_status == "NOT_EVALUATED":
        raise PortablePipelineError(
            "PILOT_GATE_NOT_EVALUATED",
            "Pilot reference comparison was requested but returned NOT_EVALUATED; "
            "resolve equivalence thresholds before starting batch execution.",
        )

    if report.get("status") != "PASS":
        raise PortablePipelineError(
            "PILOT_GATE_FAILED",
            f"Pilot validation report overall status is '{report.get('status')}', not PASS.",
        )

    # Optionally re-verify on-disk pilot checkpoint state so deleted/tampered pilot blocks batch
    if pilot_sample_root is not None:
        decision = inspect_stage_resume_state(
            pilot_sample_root, report_source_hash, current_sci["stage_fingerprints"]
        )
        if decision.get("state") != "COMPLETE_VERIFIED":
            raise PortablePipelineError(
                "PILOT_GATE_ONDISK_MISMATCH",
                "On-disk pilot output directory is not COMPLETE_VERIFIED.",
            )

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate portable single-MRI outputs and gate reference comparison."
    )
    parser.add_argument("--runtime-config", type=Path, default=None)
    parser.add_argument("--source-mri", required=True, type=Path)
    parser.add_argument("--sample-root", required=True, type=Path)
    parser.add_argument("--source-sha256", required=True, type=str)
    parser.add_argument("--reference-root", type=Path, default=None)
    parser.add_argument(
        "--thresholds-json",
        type=Path,
        default=None,
        help="Optional explicit JSON file of approved cross-GPU equivalence thresholds.",
    )
    parser.add_argument(
        "--require-reference-comparison",
        action="store_true",
        help="Require reference comparison to PASS (not NOT_REQUESTED / NOT_EVALUATED).",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_runtime_config(args.runtime_config)
    thresholds = None
    if args.thresholds_json is not None:
        thresholds = json.loads(args.thresholds_json.read_text(encoding="utf-8"))
    report = validate_and_compare_subject(
        config=config,
        source_path=args.source_mri,
        sample_root=args.sample_root,
        expected_source_hash=args.source_sha256,
        reference_root=args.reference_root,
        equivalence_thresholds=thresholds,
        require_reference_comparison=args.require_reference_comparison,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        write_pilot_validation_report(args.output_json, report)
    print(rendered)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
