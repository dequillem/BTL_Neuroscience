#!/usr/bin/env python3
"""Isolated persistent MedicalNet worker for the optimization lab.

The worker reuses the unchanged live MedicalNet helpers from
``scripts/feature_extraction/extract_medicalnet_embeddings.py`` and
``load_medicalnet.py`` so validation, tensor conversion, model architecture,
strict checkpoint loading, FP32 precision, batch size 1, inference mode, and
output provenance remain identical to the live stage.

It loads the checkpoint once and processes one or more jobs sequentially. This
file is intentionally outside the live pipeline and is never imported by the
batch executor.
"""
from __future__ import annotations

_MODULE_IMPORT_STARTED = __import__("time").perf_counter()

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
FEATURE_DIR = REPO / "scripts" / "feature_extraction"
LAB_DIR = Path(__file__).resolve().parent
for entry in (str(FEATURE_DIR), str(REPO), str(LAB_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

_IMPORT_STARTED = time.perf_counter()
import numpy as np
import torch
import extract_medicalnet_embeddings as baseline
from load_medicalnet import load_medicalnet_encoder

_IMPORT_SECONDS = time.perf_counter() - _IMPORT_STARTED

from worker_protocol import (  # noqa: E402
    atomic_write_json as _atomic_write_json,
    load_jobs as _load_jobs,
    require_regular_input as _require_regular_input,
)

EXPECTED_SHAPE = (165, 205, 175)
EXPECTED_EMBEDDING_DIM = 512


def _run_job(
    job_index: int,
    job: dict[str, str],
    *,
    model: torch.nn.Module,
    model_metadata: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], float, float]:
    volume_path = _require_regular_input(Path(job["volume"]))
    mask_path = _require_regular_input(Path(job["mask"]))
    provenance_path = _require_regular_input(
        Path(job["preprocessing_provenance"])
    )
    output_dir = Path(job["output_dir"])
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            "MedicalNet output directory already exists. No overwrite performed."
        )

    job_started = time.perf_counter()

    gpu_started = time.perf_counter()
    gpu_info = baseline.check_gpu(device)
    gpu_check_seconds = time.perf_counter() - gpu_started

    validation_started = time.perf_counter()
    volume, mask, volume_img, _preprocessing_provenance = baseline.validate_inputs(
        volume_path,
        mask_path,
        provenance_path,
    )
    validation_seconds = time.perf_counter() - validation_started

    if tuple(volume.shape) != EXPECTED_SHAPE:
        raise RuntimeError("Optimized MedicalNet input shape mismatch.")

    device_index = None
    if device.type == "cuda":
        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.reset_peak_memory_stats(device_index)

    inference_started = time.perf_counter()
    embedding, tensor_shape = baseline.run_inference(volume, model, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device_index)
    inference_seconds = time.perf_counter() - inference_started

    if device.type == "cuda":
        job_peak_allocated_gib = torch.cuda.max_memory_allocated(device_index) / (
            1024 ** 3
        )
        job_peak_reserved_gib = torch.cuda.max_memory_reserved(device_index) / (
            1024 ** 3
        )
    else:
        job_peak_allocated_gib = 0.0
        job_peak_reserved_gib = 0.0

    embedding_norm = float(np.linalg.norm(embedding))
    if not np.isfinite(embedding_norm) or embedding_norm <= 0:
        raise RuntimeError("Embedding norm is invalid.")

    write_started = time.perf_counter()

    # Preserve the live script's no-overwrite checks and output format exactly.
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            "Output directory appeared during inference. No overwrite."
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    embedding_path = output_dir / "embedding.npy"
    output_provenance_path = output_dir / "medicalnet_provenance.json"

    temporary_embedding = output_dir / ".embedding.npy.tmp"
    with temporary_embedding.open("wb") as stream:
        np.save(stream, embedding.astype(np.float32, copy=False))
    os.replace(temporary_embedding, embedding_path)

    provenance: dict[str, Any] = {
        "schema_version": "MEDICALNET_SINGLE_MRI_EMBEDDING_V1",
        "status": "PASS",
        "source_convention": "original_colab_notebook_CELL_BATCH_03",
        "model": model_metadata,
        "input": {
            "format": "NIfTI",
            "shape_xyz": list(EXPECTED_SHAPE),
            "tensor_shape_ncdhw": list(tensor_shape),
            "dtype": "float32",
            "mask_applied_to_input": False,
            "normalization": "mask-based per-volume Z-score already applied",
            "crop": {
                "start": list(baseline.EXPECTED_CROP_START),
                "stop_exclusive": list(baseline.EXPECTED_CROP_STOP),
            },
            "sha256_volume": baseline.sha256_file(volume_path),
            "sha256_mask": baseline.sha256_file(mask_path),
            "sha256_preprocessing_provenance": baseline.sha256_file(
                provenance_path
            ),
        },
        "inference": {
            "device": str(device),
            "batch_size": 1,
            "precision": "float32",
            "autocast": False,
            "inference_mode": True,
            "embedding_dimension": EXPECTED_EMBEDDING_DIM,
            "embedding_norm_l2": embedding_norm,
            "embedding_all_finite": True,
            "gpu": gpu_info,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "scope": {
            "medicalnet_inference_performed": True,
            "batch_processing_performed": False,
            "participant_identifiers_written": False,
        },
        "integrity": {
            "checkpoint_sha256": model_metadata["checkpoint_sha256"],
            "embedding_sha256": baseline.sha256_file(embedding_path),
        },
    }

    temporary_json = output_dir / ".medicalnet_provenance.json.tmp"
    temporary_json.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_json, output_provenance_path)

    write_seconds = time.perf_counter() - write_started
    job_total_seconds = time.perf_counter() - job_started

    report = {
        "job_index": job_index,
        "status": "PASS",
        "gpu_check_seconds": gpu_check_seconds,
        "validation_seconds": validation_seconds,
        "inference_seconds": inference_seconds,
        "write_outputs_seconds": write_seconds,
        "job_total_seconds": job_total_seconds,
        "embedding_sha256": provenance["integrity"]["embedding_sha256"],
        "embedding_norm_l2": embedding_norm,
        "embedding_shape": list(embedding.shape),
        "tensor_shape_ncdhw": list(tensor_shape),
        "gpu_peak_allocated_gib": job_peak_allocated_gib,
        "gpu_peak_reserved_gib": job_peak_reserved_gib,
    }
    return report, job_peak_allocated_gib, job_peak_reserved_gib


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persistent isolated MedicalNet worker."
    )
    parser.add_argument("--jobs-file", required=True, type=Path)
    parser.add_argument("--summary-file", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary_path = Path(args.summary_file)
    if summary_path.exists() or summary_path.is_symlink():
        raise FileExistsError("Worker summary already exists.")
    jobs = _load_jobs(args.jobs_file)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    gpu_started = time.perf_counter()
    initial_gpu_info = baseline.check_gpu(device)
    initial_gpu_check_seconds = time.perf_counter() - gpu_started

    model_started = time.perf_counter()
    model, model_metadata = load_medicalnet_encoder(device=device)
    if device.type == "cuda":
        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.synchronize(device_index)
    if model.training:
        raise RuntimeError("MedicalNet must be in eval mode.")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MedicalNet parameters are not frozen.")
    model_load_seconds = time.perf_counter() - model_started

    job_reports: list[dict[str, Any]] = []
    overall_peak_allocated_gib = 0.0
    overall_peak_reserved_gib = 0.0
    summary: dict[str, Any] = {
        "schema_version": "OPTIMIZATION_LAB_MEDICALNET_WORKER_SUMMARY_V1",
        "success": False,
    }
    try:
        for index, job in enumerate(jobs):
            report, peak_allocated, peak_reserved = _run_job(
                index,
                job,
                model=model,
                model_metadata=model_metadata,
                device=device,
            )
            job_reports.append(report)
            overall_peak_allocated_gib = max(
                overall_peak_allocated_gib, peak_allocated
            )
            overall_peak_reserved_gib = max(
                overall_peak_reserved_gib, peak_reserved
            )
    except Exception as exc:
        summary.update(
            {
                "success": False,
                "error_type": type(exc).__name__,
                "completed_jobs": len(job_reports),
                "jobs": job_reports,
                "imports_seconds": _IMPORT_SECONDS,
                "initial_gpu_check_seconds": initial_gpu_check_seconds,
                "initial_gpu_info": initial_gpu_info,
                "model_load_seconds": model_load_seconds,
                "worker_elapsed_seconds": time.perf_counter()
                - _MODULE_IMPORT_STARTED,
            }
        )
        _atomic_write_json(summary_path, summary)
        print("MEDICALNET WORKER STATUS: FAIL", type(exc).__name__, flush=True)
        return 2

    summary = {
        "schema_version": "OPTIMIZATION_LAB_MEDICALNET_WORKER_SUMMARY_V1",
        "success": True,
        "job_count": len(jobs),
        "completed_jobs": len(job_reports),
        "device": str(device),
        "precision": "float32",
        "batch_size": 1,
        "inference_mode": True,
        "cudnn_benchmark": False,
        "gpu_name": initial_gpu_info.get("gpu_name"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_metadata": model_metadata,
        "imports_seconds": _IMPORT_SECONDS,
        "initial_gpu_check_seconds": initial_gpu_check_seconds,
        "initial_gpu_info": initial_gpu_info,
        "model_load_seconds": model_load_seconds,
        "jobs": job_reports,
        "gpu_peak_allocated_gib": overall_peak_allocated_gib,
        "gpu_peak_reserved_gib": overall_peak_reserved_gib,
        "worker_elapsed_seconds": time.perf_counter() - _MODULE_IMPORT_STARTED,
        "per_job_marginal_seconds": sum(
            report["job_total_seconds"] for report in job_reports
        ),
        "warm_job_cost_estimate_seconds": (
            sum(report["job_total_seconds"] for report in job_reports)
            / len(job_reports)
        ),
    }
    _atomic_write_json(summary_path, summary)

    if device.type == "cuda":
        print(
            f"GPU peak allocated: {overall_peak_allocated_gib:.3f} GB"
        )
        print(
            f"GPU peak reserved: {overall_peak_reserved_gib:.3f} GB"
        )
    print("MedicalNet persistent worker: PASS")
    print("Worker jobs completed:", len(job_reports))
    print("Participant identifiers printed: NO")
    print("Batch processing performed: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "MEDICALNET WORKER STATUS: FAIL",
            type(exc).__name__,
            flush=True,
        )
        raise SystemExit(2)
