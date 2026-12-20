#!/usr/bin/env python3
"""Repeated single-MRI MedicalNet microbenchmarks in the isolated lab.

Only the already selected benchmark MRI's verified preprocessing artifacts in
benchmark_v1 are used. Baseline comparisons run the unchanged live stage in a
fresh process. Persistent comparisons run the same MRI several times as
sequential jobs in one unchanged-model worker process.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time as time_module
from pathlib import Path
from typing import Any

from . import common
from scripts.process_lifecycle import run_process_tree


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gpu_peak_lines(stdout: str) -> dict[str, float | None]:
    result: dict[str, float | None] = {
        "gpu_peak_allocated_gib": None,
        "gpu_peak_reserved_gib": None,
    }
    for key, label in (
        ("gpu_peak_allocated_gib", "GPU peak allocated"),
        ("gpu_peak_reserved_gib", "GPU peak reserved"),
    ):
        match = re.search(rf"{label}:\s*([0-9]+(?:\.[0-9]+)?)\s*GB", stdout)
        if match:
            result[key] = float(match.group(1))
    return result


def main() -> int:
    root = common.require_benchmark_path(common.benchmark_root())
    baseline_root = root / "baseline" / "subject"
    inputs = {
        "volume": baseline_root / "zscore_crop" / "preprocessed.nii.gz",
        "mask": baseline_root / "zscore_crop" / "cropped_brain_mask.nii.gz",
        "preprocessing_provenance": (
            baseline_root / "zscore_crop" / "zscore_crop_provenance.json"
        ),
    }
    baseline_embedding = baseline_root / "medicalnet" / "embedding.npy"
    for path in (*inputs.values(), baseline_embedding):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("Verified benchmark input artifact is missing or unsafe.")
    baseline_embedding_sha = _sha256(baseline_embedding)

    work_root = common.require_benchmark_path(root / "work")
    work_root.mkdir(parents=True, exist_ok=True)

    profiler = common.LAB_ROOT / "profile_baseline_medicalnet.py"
    worker = common.LAB_ROOT / "medicalnet_worker.py"
    baseline_runs: list[dict[str, Any]] = []
    for repeat in range(2):
        output_dir = common.require_benchmark_path(
            work_root / f"baseline_medicalnet_repeat_{repeat}"
        )
        report_path = common.require_benchmark_path(
            work_root / f"baseline_medicalnet_repeat_{repeat}_profile.json"
        )
        if output_dir.exists() or report_path.exists():
            raise FileExistsError("Baseline microbenchmark output already exists.")
        command = [
            sys.executable,
            str(profiler),
            "--volume",
            str(inputs["volume"]),
            "--mask",
            str(inputs["mask"]),
            "--preprocessing-provenance",
            str(inputs["preprocessing_provenance"]),
            "--output-dir",
            str(output_dir),
            "--report-file",
            str(report_path),
        ]
        started = time_module.perf_counter()
        process = run_process_tree(command, cwd=common.REPO, timeout=300)
        wall_seconds = time_module.perf_counter() - started
        if process.returncode != 0:
            raise RuntimeError(
                f"Baseline profiler repeat {repeat} failed with exit code "
                f"{process.returncode}."
            )
        if not report_path.is_file():
            raise RuntimeError("Baseline profiler report is missing.")
        profile = json.loads(report_path.read_text(encoding="utf-8"))
        embedding_sha = _sha256(output_dir / "embedding.npy")
        if embedding_sha != baseline_embedding_sha:
            raise RuntimeError("Baseline profiler embedding differs from baseline.")
        baseline_runs.append(
            {
                "repeat": repeat,
                "wall_seconds": wall_seconds,
                "module_elapsed_seconds": profile["module_elapsed_seconds"],
                "module_import_seconds": profile["module_import_seconds"],
                "main_total_seconds": profile["main_total_seconds"],
                "components": profile["components"],
                "component_call_counts": profile["component_call_counts"],
                "output_write_and_other_seconds": profile[
                    "output_write_and_other_seconds"
                ],
                "output_embedding_sha256": embedding_sha,
                "embedding_matches_baseline": True,
                **_gpu_peak_lines(process.stdout or ""),
            }
        )

    persistent_repeats = 4
    jobs = []
    job_output_dirs = []
    for repeat in range(persistent_repeats):
        output_dir = common.require_benchmark_path(
            work_root / f"persistent_medicalnet_repeat_{repeat}"
        )
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError("Persistent microbenchmark output already exists.")
        job_output_dirs.append(output_dir)
        jobs.append(
            {
                "volume": str(inputs["volume"]),
                "mask": str(inputs["mask"]),
                "preprocessing_provenance": str(
                    inputs["preprocessing_provenance"]
                ),
                "output_dir": str(output_dir),
            }
        )
    jobs_path = common.require_benchmark_path(
        work_root / "persistent_medicalnet_repeat_jobs.json"
    )
    summary_path = common.require_benchmark_path(
        work_root / "persistent_medicalnet_repeat_worker_summary.json"
    )
    if jobs_path.exists() or summary_path.exists():
        raise FileExistsError("Persistent microbenchmark job or summary exists.")
    jobs_path.write_text(
        json.dumps(
            {"schema_version": "OPTIMIZATION_LAB_JOBS_V1", "jobs": jobs},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(worker),
        "--jobs-file",
        str(jobs_path),
        "--summary-file",
        str(summary_path),
        "--device",
        "cuda",
    ]
    started = time_module.perf_counter()
    process = run_process_tree(command, cwd=common.REPO, timeout=600)
    persistent_wall_seconds = time_module.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            "Persistent worker microbenchmark failed with exit code "
            f"{process.returncode}."
        )
    if not summary_path.is_file():
        raise RuntimeError("Persistent worker summary is missing.")
    worker_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not worker_summary.get("success"):
        raise RuntimeError("Persistent worker did not report success.")

    persistent_jobs: list[dict[str, Any]] = []
    for repeat, job_report in enumerate(worker_summary["jobs"]):
        embedding_sha = _sha256(
            job_output_dirs[repeat] / "embedding.npy"
        )
        persistent_jobs.append(
            {
                **job_report,
                "embedding_matches_baseline": (
                    embedding_sha == baseline_embedding_sha
                ),
            }
        )
    if any(not job["embedding_matches_baseline"] for job in persistent_jobs):
        raise RuntimeError("Persistent worker embedding differs from baseline.")

    warm_job_seconds = [
        float(job["job_total_seconds"]) for job in persistent_jobs[1:]
    ]
    baseline_total_stage = None
    baseline_report_path = common.REPORT_ROOT / "baseline_timing.json"
    if baseline_report_path.is_file():
        baseline_report = json.loads(
            baseline_report_path.read_text(encoding="utf-8")
        )
        baseline_stage = next(
            (
                stage
                for stage in baseline_report.get("stages", [])
                if stage.get("stage") == "medicalnet"
            ),
            None,
        )
        if baseline_stage is not None:
            baseline_total_stage = baseline_stage["stage_total_seconds"]

    report = {
        "schema_version": "OPTIMIZATION_LAB_MEDICALNET_MICROBENCHMARKS_V1",
        "mri_count": 1,
        "distinct_mris": 1,
        "baseline_embedding_sha256": baseline_embedding_sha,
        "baseline_stage_total_seconds_from_full_run": baseline_total_stage,
        "baseline_fresh_process_runs": baseline_runs,
        "persistent_worker_runs": {
            "job_count": persistent_repeats,
            "wall_seconds": persistent_wall_seconds,
            "worker_summary": worker_summary,
            "jobs": persistent_jobs,
            "all_embeddings_match_baseline": True,
            "warm_job_mean_seconds": (
                sum(warm_job_seconds) / len(warm_job_seconds)
                if warm_job_seconds
                else None
            ),
            "warm_job_min_seconds": min(warm_job_seconds) if warm_job_seconds else None,
            "warm_job_max_seconds": max(warm_job_seconds) if warm_job_seconds else None,
            "gpu_peaks": _gpu_peak_lines(process.stdout or ""),
        },
        "note": (
            "Repeated measurements use the same single COMPLETE_VERIFIED MRI "
            "artifacts in benchmark_v1; no additional MRI was processed."
        ),
    }
    report_path = common.REPORT_ROOT / "medicalnet_microbenchmarks.json"
    common.write_json(report_path, report)

    print("Distinct MRIs processed: 1")
    print("Baseline fresh-process repeats:", len(baseline_runs))
    print(
        "Baseline wall seconds:",
        [round(run["wall_seconds"], 3) for run in baseline_runs],
    )
    print(
        "Baseline import seconds:",
        [round(run["module_import_seconds"], 3) for run in baseline_runs],
    )
    print(
        "Persistent worker warm job mean seconds:",
        round(report["persistent_worker_runs"]["warm_job_mean_seconds"] or 0.0, 3),
    )
    print("All embeddings match baseline: YES")
    print("Participant identifiers printed: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "OPTIMIZATION LAB MICROBENCHMARK BLOCKED:",
            type(exc).__name__,
        )
        raise SystemExit(2)
