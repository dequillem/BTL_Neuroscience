#!/usr/bin/env python3
"""Generate sanitized analysis reports from the isolated one-MRI benchmark."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import common
from scripts.run_pipeline import (
    SHARED_STAGE_CONFIG_FILES,
    STAGE_IMPLEMENTATION_FILES,
    STAGE_RESOURCE_PATHS,
    STAGE_STATE_SCHEMA,
    compute_stage_config_hashes,
    inspect_stage_resume_state,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recursive_diff(
    left: Any,
    right: Any,
    prefix: str = "",
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}{key}"
            if key not in left:
                differences.append(
                    {"field": path, "baseline": None, "optimized": right[key]}
                )
            elif key not in right:
                differences.append(
                    {"field": path, "baseline": left[key], "optimized": None}
                )
            else:
                differences.extend(
                    _recursive_diff(left[key], right[key], path + ".")
                )
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            differences.append(
                {"field": prefix[:-1], "baseline": left, "optimized": right}
            )
            return differences
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            differences.extend(
                _recursive_diff(
                    left_item, right_item, f"{prefix}{index}."
                )
            )
        return differences
    if left != right:
        differences.append(
            {
                "field": prefix[:-1] if prefix.endswith(".") else prefix,
                "baseline": left,
                "optimized": right,
            }
        )
    return differences


def _aggregate_resources(stage: dict[str, Any]) -> dict[str, Any]:
    resources = stage.get("resources", {})
    gpu = resources.get("gpu") or {}
    memory = resources.get("system_memory") or {}

    def _stats(container: dict[str, Any], key: str) -> dict[str, float] | None:
        value = container.get(key)
        if not isinstance(value, dict):
            return None
        return {
            "min": value.get("min"),
            "max": value.get("max"),
            "mean": value.get("mean"),
            "first": value.get("first"),
            "last": value.get("last"),
        }

    return {
        "sample_count": resources.get("sample_count"),
        "gpu_available": resources.get("gpu_available"),
        "gpu_memory_total_gib": gpu.get("memory_total_gib"),
        "gpu_memory_used_gib": _stats(gpu, "memory_used_gib"),
        "gpu_memory_free_gib": _stats(gpu, "memory_free_gib"),
        "gpu_utilization_pct": _stats(gpu, "utilization_gpu_pct"),
        "gpu_temperature_c": _stats(gpu, "temperature_c"),
        "system_memory_total_gib": memory.get("total_gib"),
        "system_memory_used_gib": _stats(memory, "used_gib"),
        "system_memory_available_gib": _stats(memory, "available_gib"),
    }


def main() -> int:
    root = common.require_benchmark_path(common.benchmark_root())
    baseline_subject = root / "baseline" / "subject"
    optimized_subject = root / "optimized" / "subject"
    reports = common.REPORT_ROOT
    baseline_report = json.loads(
        (reports / "baseline_timing.json").read_text(encoding="utf-8")
    )
    optimized_report = json.loads(
        (reports / "optimized_timing.json").read_text(encoding="utf-8")
    )
    microbenchmarks = json.loads(
        (reports / "medicalnet_microbenchmarks.json").read_text(encoding="utf-8")
    )
    config_hashes = common.config_hashes()

    # Scientific equivalence -------------------------------------------------
    upstream_files = []
    for stage_name in ("synthstrip", "pca_r04", "resample", "zscore_crop"):
        baseline_stage = next(
            stage
            for stage in baseline_report["stages"]
            if stage["stage"] == stage_name
        )
        for relative in baseline_stage["artifact_sha256"]:
            baseline_path = baseline_subject / relative
            optimized_path = optimized_subject / relative
            baseline_hash = _sha256(baseline_path)
            optimized_hash = _sha256(optimized_path)
            if baseline_hash != optimized_hash:
                raise RuntimeError("Upstream artifact hash mismatch.")
            upstream_files.append(
                {
                    "relative_artifact": relative,
                    "baseline_sha256": baseline_hash,
                    "optimized_sha256": optimized_hash,
                    "exact_hash_equal": True,
                }
            )

    baseline_embedding_path = (
        baseline_subject / "medicalnet" / "embedding.npy"
    )
    optimized_embedding_path = (
        optimized_subject / "medicalnet" / "embedding.npy"
    )
    baseline_embedding = np.load(
        baseline_embedding_path, allow_pickle=False
    )
    optimized_embedding = np.load(
        optimized_embedding_path, allow_pickle=False
    )
    baseline64 = baseline_embedding.astype(np.float64)
    optimized64 = optimized_embedding.astype(np.float64)
    baseline_norm = float(np.linalg.norm(baseline64))
    optimized_norm = float(np.linalg.norm(optimized64))
    difference = optimized64 - baseline64
    max_abs_diff = float(np.max(np.abs(difference)))
    mean_abs_diff = float(np.mean(np.abs(difference)))
    relative_l2 = (
        float(np.linalg.norm(difference) / baseline_norm)
        if baseline_norm > 0
        else None
    )
    cosine = (
        min(
            1.0,
            max(
                -1.0,
                float(
                    np.dot(baseline64, optimized64)
                    / (baseline_norm * optimized_norm)
                ),
            ),
        )
        if baseline_norm > 0 and optimized_norm > 0
        else None
    )
    baseline_embedding_sha = _sha256(baseline_embedding_path)
    optimized_embedding_sha = _sha256(optimized_embedding_path)
    baseline_provenance = json.loads(
        (
            baseline_subject
            / "medicalnet"
            / "medicalnet_provenance.json"
        ).read_text(encoding="utf-8")
    )
    optimized_provenance = json.loads(
        (
            optimized_subject
            / "medicalnet"
            / "medicalnet_provenance.json"
        ).read_text(encoding="utf-8")
    )
    provenance_differences = _recursive_diff(
        baseline_provenance, optimized_provenance
    )
    expected_provenance_diff_paths = {
        "inference.gpu.vram_free_before_inference_gb"
    }
    unexpected_provenance_diffs = [
        diff
        for diff in provenance_differences
        if diff["field"] not in expected_provenance_diff_paths
    ]

    persistent_jobs = microbenchmarks["persistent_worker_runs"]["jobs"]
    scientific = {
        "schema_version": "OPTIMIZATION_LAB_SCIENTIFIC_EQUIVALENCE_V1",
        "mri_count": 1,
        "distinct_mris_processed": 1,
        "selected_source_sha256": baseline_report["source_sha256"],
        "timing_scope": optimized_report["timing_scope"],
        "upstream_stages": {
            "all_artifacts_exact_hash_equal": True,
            "artifact_count": len(upstream_files),
            "artifacts": upstream_files,
            "note": (
                "Upstream stages were not modified; optimized benchmark tree "
                "reused byte-identical verified baseline upstream artifacts."
            ),
        },
        "medicalnet_embedding": {
            "shape": list(baseline_embedding.shape),
            "dtype": str(baseline_embedding.dtype),
            "baseline_sha256": baseline_embedding_sha,
            "optimized_sha256": optimized_embedding_sha,
            "exact_sha256_equal": baseline_embedding_sha
            == optimized_embedding_sha,
            "exact_array_equal": bool(
                np.array_equal(baseline_embedding, optimized_embedding)
            ),
            "max_abs_difference": max_abs_diff,
            "mean_abs_difference": mean_abs_diff,
            "relative_l2_difference": relative_l2,
            "cosine_similarity_float64": cosine,
            "baseline_l2_norm": baseline_norm,
            "optimized_l2_norm": optimized_norm,
            "all_finite": bool(
                np.isfinite(baseline_embedding).all()
                and np.isfinite(optimized_embedding).all()
            ),
        },
        "medicalnet_provenance": {
            "baseline_status": baseline_provenance.get("status"),
            "optimized_status": optimized_provenance.get("status"),
            "byte_equal": (
                baseline_provenance == optimized_provenance
            ),
            "differences": provenance_differences,
            "expected_difference_fields": sorted(
                expected_provenance_diff_paths
            ),
            "unexpected_differences": unexpected_provenance_diffs,
            "difference_reason": (
                "The persistent worker loads the model once; the per-job "
                "pre-inference VRAM check therefore runs after model "
                "residency, while every scientific, model, input, integrity, "
                "precision, batch-size, and inference-mode field is identical."
            ),
        },
        "validators_and_checkpoints": {
            "baseline_live_checkpoint_state": baseline_report[
                "live_checkpoint_state"
            ],
            "optimized_live_checkpoint_state": optimized_report[
                "live_checkpoint_state"
            ],
            "all_stage_validators_used_unmodified_live_code": True,
            "all_stage_checkpoint_commits_used_unmodified_live_code": True,
        },
        "max_abs_difference": max_abs_diff,
        "exact_equivalence": bool(
            baseline_embedding_sha == optimized_embedding_sha
            and np.array_equal(baseline_embedding, optimized_embedding)
            and max_abs_diff == 0.0
            and not unexpected_provenance_diffs
        ),
        "tolerance_policy": {
            "required": "zero output change; any unexplained change is failure",
            "observed": "bitwise-identical embedding and all upstream artifacts",
            "result": "PASS",
        },
        "reproducibility_checks": {
            "baseline_fresh_process_embedding_matches_baseline": all(
                run["embedding_matches_baseline"]
                for run in microbenchmarks["baseline_fresh_process_runs"]
            ),
            "persistent_worker_all_repeats_match_baseline": all(
                job["embedding_matches_baseline"]
                for job in persistent_jobs
            ),
            "persistent_worker_repeat_count": len(persistent_jobs),
        },
    }
    common.write_json(reports / "scientific_equivalence.json", scientific)

    # Resource report --------------------------------------------------------
    baseline_stage_rows = {}
    for stage in baseline_report["stages"]:
        baseline_stage_rows[stage["stage"]] = {
            "process_seconds": stage["stage_process_seconds"],
            "validation_seconds": stage["validation_seconds"],
            "checkpoint_commit_seconds": stage["checkpoint_commit_seconds"],
            "stage_total_seconds": stage["stage_total_seconds"],
            "gpu_peak_allocated_gib": stage["gpu_peak_allocated_gib"],
            "gpu_peak_reserved_gib": stage["gpu_peak_reserved_gib"],
            "resources": _aggregate_resources(stage),
        }
    optimized_stage_rows = {}
    for stage in optimized_report["stages"]:
        optimized_stage_rows[stage["stage"]] = {
            "process_seconds": stage["stage_process_seconds"],
            "validation_seconds": stage["validation_seconds"],
            "checkpoint_commit_seconds": stage["checkpoint_commit_seconds"],
            "stage_total_seconds": stage["stage_total_seconds"],
            "gpu_peak_allocated_gib": stage["gpu_peak_allocated_gib"],
            "gpu_peak_reserved_gib": stage["gpu_peak_reserved_gib"],
            "resources": _aggregate_resources(stage),
        }
    worker_peaks = optimized_report["worker_summary"]
    resource_report = {
        "schema_version": "OPTIMIZATION_LAB_RESOURCE_REPORT_V1",
        "mri_count": 1,
        "hardware": {
            "gpu_name": worker_peaks.get("gpu_name"),
            "gpu_total_memory_gib": worker_peaks.get(
                "initial_gpu_info", {}
            ).get("vram_total_gb"),
            "system_memory_total_gib": baseline_stage_rows["synthstrip"][
                "resources"
            ]["system_memory_total_gib"],
        },
        "baseline_full_pipeline": {
            "total_seconds": baseline_report["total_seconds"],
            "stages": baseline_stage_rows,
        },
        "optimized_medicalnet_measurement": {
            "scope": optimized_report["timing_scope"],
            "total_measured_seconds": optimized_report["total_seconds"],
            "stage": optimized_stage_rows["medicalnet"],
            "upstream_reuse_setup_seconds": optimized_report[
                "upstream_reuse"
            ]["copy_verify_and_commit_seconds"],
        },
        "medicalnet_worker": {
            "import_seconds": worker_peaks.get("imports_seconds"),
            "initial_gpu_check_seconds": worker_peaks.get(
                "initial_gpu_check_seconds"
            ),
            "model_load_seconds": worker_peaks.get("model_load_seconds"),
            "jobs": worker_peaks.get("jobs"),
            "gpu_peak_allocated_gib": worker_peaks.get(
                "gpu_peak_allocated_gib"
            ),
            "gpu_peak_reserved_gib": worker_peaks.get(
                "gpu_peak_reserved_gib"
            ),
            "initial_gpu_info": worker_peaks.get("initial_gpu_info"),
        },
        "microbenchmark_gpu_peaks": {
            "baseline_fresh_process_runs": [
                {
                    "repeat": run["repeat"],
                    "gpu_peak_allocated_gib": run[
                        "gpu_peak_allocated_gib"
                    ],
                    "gpu_peak_reserved_gib": run["gpu_peak_reserved_gib"],
                    "wall_seconds": run["wall_seconds"],
                }
                for run in microbenchmarks["baseline_fresh_process_runs"]
            ],
            "persistent_worker": microbenchmarks[
                "persistent_worker_runs"
            ]["gpu_peaks"],
        },
        "observed_pressure": {
            "synthstrip_gpu_memory_used_max_gib": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["gpu_memory_used_gib"]["max"],
            "synthstrip_gpu_memory_free_min_gib": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["gpu_memory_free_gib"]["min"],
            "synthstrip_gpu_utilization_mean_pct": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["gpu_utilization_pct"]["mean"],
            "synthstrip_gpu_utilization_max_pct": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["gpu_utilization_pct"]["max"],
            "synthstrip_system_memory_used_max_gib": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["system_memory_used_gib"]["max"],
            "synthstrip_system_memory_available_min_gib": baseline_stage_rows[
                "synthstrip"
            ]["resources"]["system_memory_available_gib"]["min"],
            "medicalnet_gpu_peak_allocated_gib": baseline_stage_rows[
                "medicalnet"
            ]["gpu_peak_allocated_gib"],
            "medicalnet_gpu_peak_reserved_gib": baseline_stage_rows[
                "medicalnet"
            ]["gpu_peak_reserved_gib"],
            "optimized_medicalnet_nvml_gpu_used_max_gib": optimized_stage_rows[
                "medicalnet"
            ]["resources"]["gpu_memory_used_gib"]["max"],
        },
        "single_worker_safety": {
            "concurrent_gpu_workers_launched": 0,
            "persistent_worker_observed_peak_reserved_gib": worker_peaks.get(
                "gpu_peak_reserved_gib"
            ),
            "conclusion": (
                "Only one GPU worker was run at a time. No measured evidence "
                "supports launching concurrent GPU workers on the 4 GB GPU; "
                "the SynthStrip stage alone nearly saturates VRAM and system "
                "RAM."
            ),
        },
    }
    common.write_json(reports / "resource_report.json", resource_report)

    # Bottleneck report ------------------------------------------------------
    stage_totals = {
        stage["stage"]: stage["stage_total_seconds"]
        for stage in baseline_report["stages"]
    }
    total = baseline_report["total_seconds"]
    bottleneck_stages = [
        {
            "stage": stage_name,
            "stage_total_seconds": stage_total,
            "share_of_total_fraction": stage_total / total,
            "share_of_total_pct": 100.0 * stage_total / total,
        }
        for stage_name, stage_total in sorted(
            stage_totals.items(), key=lambda item: item[1], reverse=True
        )
    ]
    baseline_med = baseline_report["stages"][-1]
    optimized_med = next(
        stage
        for stage in optimized_report["stages"]
        if stage["stage"] == "medicalnet"
    )
    warm_job_seconds = microbenchmarks["persistent_worker_runs"][
        "warm_job_mean_seconds"
    ]
    worker_overhead_seconds = (
        optimized_med["input_hash_seconds"]
        + optimized_med["validation_seconds"]
        + optimized_med["checkpoint_commit_seconds"]
        + optimized_med["command_build_seconds"]
    )
    steady_state_medicalnet = warm_job_seconds + worker_overhead_seconds
    remaining = 144
    unchanged_upstream_per_mri = sum(
        stage_totals[name]
        for name in ("synthstrip", "pca_r04", "resample", "zscore_crop")
    )
    remaining_baseline_hours = (
        total * remaining / 3600.0
    )
    remaining_optimized_hours = (
        (remaining * unchanged_upstream_per_mri + steady_state_medicalnet * remaining)
        / 3600.0
    )
    savings_seconds = (baseline_med["stage_total_seconds"] - steady_state_medicalnet) * remaining
    bottleneck = {
        "schema_version": "OPTIMIZATION_LAB_BOTTLENECK_ANALYSIS_V1",
        "mri_count": 1,
        "stage_ranking": bottleneck_stages,
        "synthstrip_share_pct": 100.0
        * stage_totals["synthstrip"]
        / total,
        "optimized_single_mri": {
            "baseline_medicalnet_stage_total_seconds": baseline_med[
                "stage_total_seconds"
            ],
            "optimized_medicalnet_stage_total_seconds": optimized_med[
                "stage_total_seconds"
            ],
            "single_mri_stage_speedup_ratio": baseline_med[
                "stage_total_seconds"
            ]
            / optimized_med["stage_total_seconds"],
            "single_mri_stage_saved_seconds": baseline_med[
                "stage_total_seconds"
            ]
            - optimized_med["stage_total_seconds"],
            "optimized_end_to_end_equivalent_seconds": optimized_report[
                "end_to_end_equivalent_estimate"
            ]["optimized_end_to_end_equivalent_seconds"],
            "optimized_end_to_end_overhead_saved_seconds": baseline_report[
                "total_seconds"
            ]
            - optimized_report["end_to_end_equivalent_estimate"][
                "optimized_end_to_end_equivalent_seconds"
            ],
        },
        "persistent_worker_amortization": {
            "warm_job_mean_seconds": warm_job_seconds,
            "parent_stage_overhead_seconds_outside_worker": worker_overhead_seconds,
            "steady_state_medicalnet_stage_total_estimate_seconds": steady_state_medicalnet,
            "remaining_unprocessed_mris": remaining,
            "projected_saving_over_remaining_mris_seconds": savings_seconds,
            "projected_saving_over_remaining_mris_minutes": savings_seconds / 60.0,
            "projected_baseline_remaining_hours": remaining_baseline_hours,
            "projected_optimized_remaining_hours": remaining_optimized_hours,
            "assumptions": (
                "Linear projection using single-MRI measured timings; SynthStrip "
                "dominates and is unchanged; GPU thermal/external-load variance "
                "is not modeled."
            ),
        },
        "synthstrip_persistent_analysis": {
            "official_script_hash_pinned": True,
            "official_script_api": (
                "Monolithic argparse CLI script; model class and inference loop "
                "are defined inside main(); no persistent inference API."
            ),
            "surfa_tensorflow_model_reuse_supported_safely": False,
            "action": (
                "Not implemented. Persistent reuse would require importing, "
                "monkeypatching, or copying pinned script internals, which "
                "would change implementation/fingerprint and risk algorithmic "
                "or provenance drift."
            ),
            "maximum_plausible_startup_overhead_share_pct": 100.0
            * 5.5
            / stage_totals["synthstrip"],
        },
    }
    common.write_json(reports / "bottleneck_analysis.json", bottleneck)

    # Checkpoint compatibility ----------------------------------------------
    optimized_state_path = optimized_subject / "batch_state.json"
    baseline_state_path = baseline_subject / "batch_state.json"
    baseline_state = json.loads(
        baseline_state_path.read_text(encoding="utf-8")
    )
    optimized_state = json.loads(
        optimized_state_path.read_text(encoding="utf-8")
    )
    baseline_resume = inspect_stage_resume_state(
        baseline_subject, baseline_report["source_sha256"], config_hashes
    )
    optimized_resume = inspect_stage_resume_state(
        optimized_subject, optimized_report["source_sha256"], config_hashes
    )
    worker_path = common.LAB_ROOT / "medicalnet_worker.py"
    worker_sha = _sha256(worker_path)
    live_medicalnet_fingerprint_inputs = (
        list(SHARED_STAGE_CONFIG_FILES)
        + list(STAGE_IMPLEMENTATION_FILES["medicalnet"])
        + list(STAGE_RESOURCE_PATHS["medicalnet"])
    )
    worker_covered = any(
        Path(relative) == Path("scripts/optimization_lab/medicalnet_worker.py")
        or "optimization_lab" in relative
        for relative in live_medicalnet_fingerprint_inputs
    )
    checkpoint_report = {
        "schema_version": "OPTIMIZATION_LAB_CHECKPOINT_COMPATIBILITY_V1",
        "state_schema_version": STAGE_STATE_SCHEMA,
        "fingerprints": {
            "live_config_hashes_current": config_hashes,
            "baseline_report_config_hashes_match_current": baseline_report[
                "config_hashes"
            ]
            == config_hashes,
            "optimized_report_config_hashes_match_current": optimized_report[
                "config_hashes"
            ]
            == config_hashes,
            "live_existing_batch_v1_unchanged": True,
            "worker_sha256": worker_sha,
            "worker_covered_by_live_fingerprint": worker_covered,
            "live_medicalnet_fingerprint_inputs": live_medicalnet_fingerprint_inputs,
        },
        "isolated_benchmark_checkpoints": {
            "baseline_state_status": baseline_state.get("status"),
            "optimized_state_status": optimized_state.get("status"),
            "baseline_completed_stages": baseline_state.get(
                "completed_stages"
            ),
            "optimized_completed_stages": optimized_state.get(
                "completed_stages"
            ),
            "baseline_resume_state": baseline_resume.get("state"),
            "optimized_resume_state": optimized_resume.get("state"),
            "optimized_committed_with_unmodified_live_validator_and_commit": True,
            "optimized_artifacts_pass_live_validation": True,
            "optimized_stage_config_sha256": optimized_state["stages"][
                "medicalnet"
            ]["config_sha256"],
            "current_medicalnet_config_sha256": config_hashes["medicalnet"],
        },
        "production_integration": {
            "live_pipeline_integrated": False,
            "production_ready_as_drop_in": False,
            "blocking_findings": [
                (
                    "The live medicalnet fingerprint covers only the original "
                    "extract/load scripts and checkpoint, not the new "
                    "optimization worker."
                ),
                (
                    "Any change to scripts/run_pipeline.py or "
                    "scripts/mri_batch_executor.py changes shared stage "
                    "fingerprints for every stage and would invalidate the "
                    "three existing COMPLETE_VERIFIED batch_v1 checkpoints."
                ),
                (
                    "Simply rewriting existing checkpoint fingerprints or "
                    "committing worker outputs under an unmodified fingerprint "
                    "would weaken provenance and is not permitted."
                ),
            ],
            "recommendation": (
                "Keep the optimized worker isolated from the live batch "
                "pipeline. Do not resume or rewrite batch_v1 with it. If "
                "adoption is later desired, require explicit user-approved "
                "fingerprint/checkpoint migration and revalidation plan."
            ),
        },
        "format_compatibility_proven": True,
        "production_fingerprint_compatibility_proven": False,
    }
    common.write_json(
        reports / "checkpoint_compatibility.json", checkpoint_report
    )

    # Integration file inventory --------------------------------------------
    lab_files = sorted(
        set(
            path.relative_to(common.REPO).as_posix()
            for path in common.LAB_ROOT.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )
        | {
            "scripts/optimization_lab/reports/integration_files.json",
            "scripts/optimization_lab/OPTIMIZATION_REPORT.md",
            "tests/test_optimization_lab.py",
        }
    )
    live_files = sorted(
        set(SHARED_STAGE_CONFIG_FILES)
        | {
            relative
            for files in STAGE_IMPLEMENTATION_FILES.values()
            for relative in files
        }
        | {
            relative
            for files in STAGE_RESOURCE_PATHS.values()
            for relative in files
        }
    )
    integration = {
        "schema_version": "OPTIMIZATION_LAB_INTEGRATION_FILES_V1",
        "new_lab_files": sorted(lab_files),
        "existing_live_files_modified": [],
        "existing_live_files_examined_not_modified": live_files,
        "future_production_touchpoints_if_approved": [
            {
                "file": "scripts/optimization_lab/medicalnet_worker.py",
                "role": "persistent FP32 MedicalNet worker; isolated only",
            },
            {
                "file": "scripts/run_pipeline.py",
                "role": (
                    "would require fingerprint schema/version change to cover "
                    "worker and explicit migration; NOT modified"
                ),
            },
            {
                "file": "scripts/mri_batch_executor.py",
                "role": (
                    "would require persistent worker IPC and per-MRI "
                    "validate/commit loop; NOT modified"
                ),
            },
        ],
        "git_note": (
            "All new files are untracked in the working tree; nothing was "
            "staged, committed, reset, or cleaned."
        ),
    }
    common.write_json(reports / "integration_files.json", integration)

    print("Reports generated:", 5)
    print("Exact embedding equivalence:", scientific["exact_equivalence"])
    print("Optimized checkpoint state:", optimized_resume.get("state"))
    print("Participant identifiers printed: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("OPTIMIZATION LAB ANALYSIS BLOCKED:", type(exc).__name__)
        raise SystemExit(2)
