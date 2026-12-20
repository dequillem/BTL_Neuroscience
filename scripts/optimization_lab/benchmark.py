"""Isolated one-MRI baseline/optimized benchmark harness.

The harness selects one existing COMPLETE_VERIFIED MRI, verifies its manifest
source hash, and writes only under
``%LOCALAPPDATA%/BTL_Neuroscience/adni_mri/benchmark_v1``.

Optimized mode can either rerun the full pipeline or reuse the verified,
byte-identical upstream artifacts from the baseline benchmark tree and measure
only the optimized MedicalNet stage. The latter is explicit and records the
reuse setup separately from the measured stage.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import common
from scripts.mri_batch_executor import (
    STAGE_ORDER,
    STAGE_OUTPUT_DIRS,
    STAGE_TIMEOUT_SECONDS,
    _sanitize_child_text,
    build_stage_command,
    build_stage_input_hashes,
    validate_stage_outputs,
)
from scripts.process_lifecycle import ProcessTimeoutError, run_process_tree
from scripts.run_pipeline import (
    STAGE_ARTIFACTS,
    commit_stage_checkpoint,
    inspect_stage_resume_state,
    sha256_file,
)

from .monitoring import ResourceMonitor


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in ("torch", "numpy", "scipy", "nibabel", "pandas", "surfa"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
    }


def _parse_gpu_peak_lines(stdout: str) -> dict[str, float | None]:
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


def _run_subprocess_stage(
    stage_name: str,
    command: list[str],
    repo: Path,
    source_path: Path,
    sample_root: Path,
) -> dict[str, Any]:
    monitor = ResourceMonitor(interval_seconds=0.25)
    monitor.start()
    started = time.perf_counter()
    timed_out = False
    result = None
    try:
        try:
            result = run_process_tree(
                command,
                cwd=repo,
                timeout=STAGE_TIMEOUT_SECONDS[stage_name],
            )
        except ProcessTimeoutError:
            timed_out = True
    finally:
        process_seconds = time.perf_counter() - started
        resources = monitor.stop()

    if timed_out:
        raise RuntimeError(f"Stage '{stage_name}' exceeded its timeout.")
    if result is None:
        raise RuntimeError(f"Stage '{stage_name}' did not return a result.")
    if result.returncode != 0:
        sanitized = _sanitize_child_text(
            (result.stderr or "") + "\n" + (result.stdout or ""),
            repo,
            source_path,
            sample_root,
        )
        tail = sanitized.splitlines()[-1] if sanitized.splitlines() else ""
        raise RuntimeError(
            f"Stage '{stage_name}' failed with exit code {result.returncode}."
            + (f" Sanitized last line category: {tail[:160]}" if tail else "")
        )
    return {
        "process_seconds": process_seconds,
        "resources": resources,
        "gpu_peaks": _parse_gpu_peak_lines(result.stdout or ""),
    }


def _optimized_medicalnet_command(
    *,
    sample_root: Path,
    output_root: Path,
) -> tuple[list[str], Path, Path]:
    work_root = output_root / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    jobs_path = work_root / "medicalnet_jobs.json"
    if jobs_path.exists():
        raise FileExistsError("Optimization lab job file already exists.")
    jobs = [
        {
            "volume": str(sample_root / "zscore_crop/preprocessed.nii.gz"),
            "mask": str(sample_root / "zscore_crop/cropped_brain_mask.nii.gz"),
            "preprocessing_provenance": str(
                sample_root / "zscore_crop/zscore_crop_provenance.json"
            ),
            "output_dir": str(sample_root / "medicalnet"),
        }
    ]
    jobs_path.write_text(
        json.dumps(
            {"schema_version": "OPTIMIZATION_LAB_JOBS_V1", "jobs": jobs},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = work_root / "medicalnet_worker_summary.json"
    if summary_path.exists():
        raise FileExistsError("Optimization lab worker summary already exists.")
    worker = common.LAB_ROOT / "medicalnet_worker.py"
    if worker.is_symlink() or not worker.is_file():
        raise FileNotFoundError("Optimized MedicalNet worker is missing.")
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
    return command, jobs_path, summary_path


def run_timed_pipeline(
    record: dict[str, Any],
    *,
    output_root: Path,
    optimized: bool = False,
    stages: tuple[str, ...] | None = None,
    existing_output: bool = False,
) -> dict[str, Any]:
    repo = common.REPO
    source_path = Path(record["source_path"])
    expected_source_hash = str(record["source_sha256"]).lower()
    config_hashes = record["config_hashes"]
    selected_stages = tuple(STAGE_ORDER if stages is None else stages)
    if not selected_stages or any(stage not in STAGE_ORDER for stage in selected_stages):
        raise ValueError("Invalid stage selection.")

    output_root = common.require_benchmark_path(output_root)
    sample_root = output_root / "subject"
    if existing_output:
        if output_root.is_symlink() or not output_root.is_dir():
            raise RuntimeError("Existing optimized output root is missing or unsafe.")
        if sample_root.is_symlink() or not sample_root.is_dir():
            raise RuntimeError("Existing optimized subject root is missing or unsafe.")
    else:
        if output_root.exists() or output_root.is_symlink():
            raise FileExistsError(
                "Benchmark output root already exists; refusing overwrite."
            )
        if sample_root.exists() or sample_root.is_symlink():
            raise FileExistsError(
                "Benchmark subject output already exists; refusing overwrite."
            )

    overall_started = time.perf_counter()
    hash_started = time.perf_counter()
    if sha256_file(source_path).lower() != expected_source_hash:
        raise RuntimeError("Selected MRI source hash verification failed.")
    source_hash_seconds = time.perf_counter() - hash_started

    stage_reports: list[dict[str, Any]] = []
    worker_summary: dict[str, Any] | None = None

    for stage_name in selected_stages:
        stage_started = time.perf_counter()
        stage_dir = sample_root / STAGE_OUTPUT_DIRS[stage_name]
        if stage_dir.exists() or stage_dir.is_symlink():
            raise RuntimeError(
                f"Stage output directory already exists for '{stage_name}'."
            )

        source_recheck_seconds = 0.0
        if stage_name in {"synthstrip", "resample"}:
            recheck_started = time.perf_counter()
            if sha256_file(source_path).lower() != expected_source_hash:
                raise RuntimeError("Native source hash changed during benchmark.")
            source_recheck_seconds = time.perf_counter() - recheck_started

        command_started = time.perf_counter()
        worker_sha256 = None
        summary_path = None
        if optimized and stage_name == "medicalnet":
            worker_path = common.LAB_ROOT / "medicalnet_worker.py"
            worker_sha256 = sha256_file(worker_path)
            command, _jobs_path, summary_path = _optimized_medicalnet_command(
                sample_root=sample_root,
                output_root=output_root,
            )
        else:
            command = build_stage_command(
                stage_name, repo, source_path, sample_root
            )
        command_build_seconds = time.perf_counter() - command_started

        input_hash_started = time.perf_counter()
        input_hashes = build_stage_input_hashes(
            stage_name,
            repo,
            source_path,
            sample_root,
            expected_source_hash,
        )
        input_hash_seconds = time.perf_counter() - input_hash_started

        process_report = _run_subprocess_stage(
            stage_name, command, repo, source_path, sample_root
        )

        validation_started = time.perf_counter()
        validate_stage_outputs(
            stage_name, repo, source_path, sample_root
        )
        validation_seconds = time.perf_counter() - validation_started

        commit_started = time.perf_counter()
        commit_stage_checkpoint(
            sample_root=sample_root,
            expected_source_hash=expected_source_hash,
            stage_name=stage_name,
            input_hashes=input_hashes,
            config_sha256=config_hashes[stage_name],
            expected_config_hashes=config_hashes,
        )
        commit_seconds = time.perf_counter() - commit_started

        if optimized and stage_name == "medicalnet" and summary_path is not None:
            if not summary_path.is_file() or summary_path.is_symlink():
                raise RuntimeError("Optimized worker summary is missing.")
            worker_summary = json.loads(
                summary_path.read_text(encoding="utf-8")
            )

        stage_total_seconds = time.perf_counter() - stage_started
        artifact_hashes = {}
        for relative in STAGE_ARTIFACTS[stage_name]:
            artifact_hashes[relative] = sha256_file(sample_root / relative)

        stage_reports.append(
            {
                "stage": stage_name,
                "command_build_seconds": command_build_seconds,
                "source_recheck_seconds": source_recheck_seconds,
                "input_hash_seconds": input_hash_seconds,
                "stage_process_seconds": process_report["process_seconds"],
                "validation_seconds": validation_seconds,
                "checkpoint_commit_seconds": commit_seconds,
                "stage_total_seconds": stage_total_seconds,
                "optimization_worker_sha256": worker_sha256,
                "gpu_peak_allocated_gib": process_report["gpu_peaks"][
                    "gpu_peak_allocated_gib"
                ],
                "gpu_peak_reserved_gib": process_report["gpu_peaks"][
                    "gpu_peak_reserved_gib"
                ],
                "resources": process_report["resources"],
                "artifact_sha256": artifact_hashes,
            }
        )

    final_state = inspect_stage_resume_state(
        sample_root, expected_source_hash, config_hashes
    )
    total_seconds = time.perf_counter() - overall_started
    return {
        "mode": "optimized" if optimized else "baseline",
        "mri_count": 1,
        "measured_stages": list(selected_stages),
        "source_sha256": expected_source_hash,
        "source_hash_verification_seconds": source_hash_seconds,
        "isolated_output_label": (
            "benchmark_v1/optimized" if optimized else "benchmark_v1/baseline"
        ),
        "config_hashes": config_hashes,
        "stages": stage_reports,
        "total_seconds": total_seconds,
        "live_checkpoint_state": final_state.get("state"),
        "worker_summary": worker_summary,
        "live_pipeline_integrated": False,
        "checkpoint_commit_note": (
            "Uses the unmodified live validator and commit_stage_checkpoint "
            "inside the isolated benchmark_v1 tree."
        ),
    }


def _copy_regular_tree(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise RuntimeError("Baseline stage directory is missing or unsafe.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Optimized stage directory already exists.")
    destination.mkdir(parents=True, exist_ok=False)
    for root, dirnames, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        for dirname in dirnames:
            item = root_path / dirname
            if item.is_symlink():
                raise RuntimeError("Baseline tree contains a symbolic link.")
            (destination / item.relative_to(source)).mkdir(
                parents=True, exist_ok=True
            )
        for filename in filenames:
            item = root_path / filename
            if item.is_symlink() or not item.is_file():
                raise RuntimeError("Baseline tree contains a non-regular file.")
            target = destination / item.relative_to(source)
            shutil.copy2(item, target)


def run_baseline() -> dict[str, Any]:
    records = common.complete_verified_records()
    record = records[0]
    root = common.require_benchmark_path(common.benchmark_root())
    if root.exists() and root.is_symlink():
        raise RuntimeError("Benchmark root is a symbolic link.")
    root.mkdir(parents=True, exist_ok=True)
    selection_path = root / "selection.json"
    selection = {
        "schema_version": "OPTIMIZATION_LAB_SELECTION_V1",
        "selected_source_sha256": record["source_sha256"],
        "complete_verified_count": len(records),
    }
    if selection_path.exists():
        existing = json.loads(selection_path.read_text(encoding="utf-8"))
        if existing.get("selected_source_sha256") != record["source_sha256"]:
            raise RuntimeError("Benchmark selection changed.")
    else:
        common.write_json(selection_path, selection)

    result = run_timed_pipeline(
        record,
        output_root=common.benchmark_root() / "baseline",
        optimized=False,
    )
    result["generated_at_unix"] = time.time()
    result["environment"] = _environment_info()
    result["selection"] = selection
    result["timing_scope"] = "full_pipeline_all_five_stages"
    return result


def _select_record_for_optimized() -> tuple[dict[str, Any], dict[str, Any]]:
    records = common.complete_verified_records()
    record = records[0]
    root = common.require_benchmark_path(common.benchmark_root())
    selection_path = root / "selection.json"
    if not selection_path.is_file():
        raise RuntimeError("Baseline selection file is missing.")
    existing = json.loads(selection_path.read_text(encoding="utf-8"))
    if existing.get("selected_source_sha256") != record["source_sha256"]:
        raise RuntimeError("Benchmark selection differs from baseline.")
    return record, existing


def _run_optimized_reusing_upstream(
    record: dict[str, Any],
    selection: dict[str, Any],
    baseline_report: dict[str, Any],
) -> dict[str, Any]:
    repo = common.REPO
    root = common.benchmark_root()
    baseline_subject = root / "baseline" / "subject"
    expected_source_hash = str(record["source_sha256"]).lower()
    config_hashes = record["config_hashes"]

    baseline_state = inspect_stage_resume_state(
        baseline_subject, expected_source_hash, config_hashes
    )
    if baseline_state.get("state") != "COMPLETE_VERIFIED":
        raise RuntimeError("Baseline benchmark tree is not COMPLETE_VERIFIED.")
    if baseline_report.get("live_checkpoint_state") != "COMPLETE_VERIFIED":
        raise RuntimeError("Baseline timing report did not verify.")
    if baseline_report.get("config_hashes") != config_hashes:
        raise RuntimeError("Baseline timing report fingerprints differ.")

    baseline_stages = {
        stage["stage"]: stage for stage in baseline_report.get("stages", [])
    }
    if set(baseline_stages) != set(STAGE_ORDER):
        raise RuntimeError("Baseline timing report stages are incomplete.")

    output_root = root / "optimized"
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(
            "Optimized benchmark root already exists; refusing overwrite."
        )
    output_root.mkdir(parents=True, exist_ok=False)
    sample_root = output_root / "subject"
    sample_root.mkdir(parents=True, exist_ok=False)

    setup_started = time.perf_counter()
    upstream_reports: list[dict[str, Any]] = []
    for stage_name in STAGE_ORDER[:-1]:
        stage_setup_started = time.perf_counter()
        baseline_stage_dir = baseline_subject / STAGE_OUTPUT_DIRS[stage_name]
        optimized_stage_dir = sample_root / STAGE_OUTPUT_DIRS[stage_name]
        _copy_regular_tree(baseline_stage_dir, optimized_stage_dir)

        copied_hashes = {}
        for relative, expected_hash in baseline_stages[stage_name][
            "artifact_sha256"
        ].items():
            copied_path = sample_root / relative
            actual_hash = sha256_file(copied_path)
            if actual_hash.lower() != str(expected_hash).lower():
                raise RuntimeError(
                    f"Copied upstream artifact hash mismatch for '{stage_name}'."
                )
            copied_hashes[relative] = actual_hash

        input_hashes = build_stage_input_hashes(
            stage_name,
            repo,
            Path(record["source_path"]),
            sample_root,
            expected_source_hash,
        )
        commit_stage_checkpoint(
            sample_root=sample_root,
            expected_source_hash=expected_source_hash,
            stage_name=stage_name,
            input_hashes=input_hashes,
            config_sha256=config_hashes[stage_name],
            expected_config_hashes=config_hashes,
        )
        upstream_reports.append(
            {
                "stage": stage_name,
                "copy_verify_and_commit_seconds": (
                    time.perf_counter() - stage_setup_started
                ),
                "artifact_sha256": copied_hashes,
            }
        )
    setup_seconds = time.perf_counter() - setup_started

    result = run_timed_pipeline(
        record,
        output_root=output_root,
        optimized=True,
        stages=("medicalnet",),
        existing_output=True,
    )
    result["generated_at_unix"] = time.time()
    result["environment"] = _environment_info()
    result["selection"] = selection
    result["timing_scope"] = (
        "optimized_medicalnet_stage_only_with_verified_baseline_upstream_reuse"
    )
    result["upstream_reuse"] = {
        "reused_stages": list(STAGE_ORDER[:-1]),
        "source": "benchmark_v1/baseline/subject",
        "destination": "benchmark_v1/optimized/subject",
        "artifact_hashes_verified_against_baseline_report": True,
        "copy_verify_and_commit_seconds": setup_seconds,
        "stage_setup": upstream_reports,
        "upstream_not_reexecuted_reason": (
            "Upstream stage implementations, inputs, and fingerprints are "
            "unchanged. Re-executing the 644 s SynthStrip stage was avoided; "
            "an earlier full optimized rerun did not complete under current "
            "GPU memory contention."
        ),
    }
    baseline_total = float(baseline_report["total_seconds"])
    baseline_medicalnet_total = float(
        baseline_stages["medicalnet"]["stage_total_seconds"]
    )
    optimized_medicalnet = next(
        stage for stage in result["stages"] if stage["stage"] == "medicalnet"
    )
    optimized_medicalnet_total = float(
        optimized_medicalnet["stage_total_seconds"]
    )
    result["end_to_end_equivalent_estimate"] = {
        "formula": (
            "baseline_full_pipeline_total - baseline_medicalnet_stage_total "
            "+ optimized_medicalnet_stage_total"
        ),
        "baseline_full_pipeline_total_seconds": baseline_total,
        "baseline_medicalnet_stage_total_seconds": baseline_medicalnet_total,
        "optimized_medicalnet_stage_total_seconds": optimized_medicalnet_total,
        "optimized_end_to_end_equivalent_seconds": (
            baseline_total - baseline_medicalnet_total
            + optimized_medicalnet_total
        ),
        "medicalnet_stage_speedup_ratio": (
            baseline_medicalnet_total / optimized_medicalnet_total
            if optimized_medicalnet_total > 0
            else None
        ),
    }
    return result


def run_optimized(reuse_baseline_upstream: bool = False) -> dict[str, Any]:
    record, selection = _select_record_for_optimized()
    if not reuse_baseline_upstream:
        result = run_timed_pipeline(
            record,
            output_root=common.benchmark_root() / "optimized",
            optimized=True,
        )
        result["generated_at_unix"] = time.time()
        result["environment"] = _environment_info()
        result["selection"] = selection
        result["timing_scope"] = "full_pipeline_all_five_stages"
        return result

    baseline_report_path = common.REPORT_ROOT / "baseline_timing.json"
    if not baseline_report_path.is_file():
        raise RuntimeError("Baseline timing report is missing.")
    baseline_report = json.loads(
        baseline_report_path.read_text(encoding="utf-8")
    )
    return _run_optimized_reusing_upstream(
        record, selection, baseline_report
    )


def _sanitized_error_message(exc: BaseException) -> str:
    text = str(exc)
    replacements = [
        (str(common.REPO), "<REPOSITORY>"),
        (str(common.mri_local_root()), "<LOCAL_MRI_ROOT>"),
        (str(common.benchmark_root()), "<BENCHMARK_ROOT>"),
        (str(common.batch_root()), "<BATCH_V1>"),
        (str(Path(os.environ.get("LOCALAPPDATA", ""))), "<LOCALAPPDATA>"),
    ]
    for value, placeholder in sorted(
        replacements, key=lambda item: len(item[0]), reverse=True
    ):
        if value and value != ".":
            text = text.replace(value, placeholder)
    text = re.sub(r"[A-Za-z]:\\[^\s\"']+", "<PATH>", text)
    text = " ".join(text.split())
    return text[:400]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated one-MRI optimization benchmark harness."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--baseline", action="store_true")
    modes.add_argument("--optimized", action="store_true")
    parser.add_argument(
        "--reuse-baseline-upstream",
        action="store_true",
        help=(
            "Optimized mode only: reuse verified baseline upstream stage "
            "artifacts and measure the optimized MedicalNet stage only."
        ),
    )
    args = parser.parse_args(argv)
    if args.reuse_baseline_upstream and not args.optimized:
        parser.error("--reuse-baseline-upstream requires --optimized.")

    if args.baseline:
        result = run_baseline()
        report_path = common.REPORT_ROOT / "baseline_timing.json"
        common.write_json(report_path, result)
    else:
        result = run_optimized(
            reuse_baseline_upstream=args.reuse_baseline_upstream
        )
        report_path = common.REPORT_ROOT / "optimized_timing.json"
        common.write_json(report_path, result)

    print(f"Benchmark mode: {result['mode']}")
    print(f"Timing scope: {result['timing_scope']}")
    print(f"MRI count: {result['mri_count']}")
    print(f"Measured total seconds: {result['total_seconds']:.3f}")
    for stage in result["stages"]:
        print(
            f"Stage {stage['stage']}: "
            f"process={stage['stage_process_seconds']:.3f}s "
            f"validation={stage['validation_seconds']:.3f}s "
            f"commit={stage['checkpoint_commit_seconds']:.3f}s "
            f"total={stage['stage_total_seconds']:.3f}s"
        )
    if "upstream_reuse" in result:
        print(
            "Upstream reuse setup seconds: "
            f"{result['upstream_reuse']['copy_verify_and_commit_seconds']:.3f}"
        )
        estimate = result["end_to_end_equivalent_estimate"]
        print(
            "Optimized end-to-end equivalent seconds: "
            f"{estimate['optimized_end_to_end_equivalent_seconds']:.3f}"
        )
    print(f"Live checkpoint state: {result['live_checkpoint_state']}")
    print("Participant identifiers printed: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "OPTIMIZATION LAB BENCHMARK BLOCKED: "
            f"{type(exc).__name__}: {_sanitized_error_message(exc)}"
        )
        raise SystemExit(1)
