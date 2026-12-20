"""Separation of scientific fingerprints from runtime environment provenance.

Scientific fingerprints depend ONLY on:
  - Scientific configuration (``configs/preprocessing_config.json``)
  - Shared and per-stage implementation source code
  - Content SHA-256 of pinned models, scripts, and reference templates

They deliberately exclude absolute input/output paths and host/GPU metadata so
that identical scientific inputs and code yield identical scientific
fingerprints across Windows and Linux/Colab.

Runtime provenance separately records OS, Python, PyTorch, CUDA/cuDNN, GPU,
installed package versions, and sanitized runtime configuration.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.run_pipeline import (
    GPU_RUNTIME_STAGES,
    SHARED_STAGE_CONFIG_FILES,
    STAGE_ARTIFACTS,
    STAGE_IMPLEMENTATION_FILES,
    STAGE_RUNTIME_PACKAGES,
    _hash_dependency_path,
    sha256_file,
)
from scripts.runtime_config import RuntimeConfig, load_scientific_config

SCIENTIFIC_FINGERPRINT_SCHEMA = "BTL_ADNI_SCIENTIFIC_FINGERPRINT_V1"
RUNTIME_PROVENANCE_SCHEMA = "BTL_ADNI_RUNTIME_PROVENANCE_V1"

PORTABLE_SHARED_CODE_FILES = (
    "scripts/runtime_config.py",
    "scripts/provenance.py",
    "scripts/portable_pipeline.py",
    "scripts/feature_extraction/run_medicalnet_portable.py",
)


def _resolve_stage_scientific_assets(
    stage_name: str, config: RuntimeConfig
) -> dict[str, Path]:
    """Map logical scientific asset names to their configured files."""
    if stage_name == "synthstrip":
        return {
            "synthstrip_script": config.synthstrip_assets_dir / "mri_synthstrip",
            "synthstrip_model": config.synthstrip_assets_dir / "synthstrip.1.pt",
        }
    if stage_name in ("pca_r04", "resample"):
        return {
            "fixed_reference_image": config.reference_image,
            "fixed_reference_mask": config.reference_mask,
        }
    if stage_name == "zscore_crop":
        return {
            "fixed_reference_image": config.reference_image,
        }
    if stage_name == "medicalnet":
        return {
            "medicalnet_checkpoint": config.medicalnet_checkpoint,
        }
    raise RuntimeError(f"Unknown pipeline stage: {stage_name}")


def compute_scientific_fingerprints(
    config: RuntimeConfig,
) -> dict[str, Any]:
    """Compute path-independent scientific fingerprints for every stage.

    Absolute filesystem paths never enter the hashed payload; only canonical
    logical keys and file content SHA-256 digests are hashed.
    """
    scientific_cfg = load_scientific_config(config.repo_root)
    repo = config.repo_root.resolve()

    scientific_config_canonical = json.dumps(
        scientific_cfg, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    scientific_config_sha256 = hashlib.sha256(scientific_config_canonical).hexdigest()

    stage_hashes: dict[str, str] = {}
    stage_details: dict[str, dict[str, Any]] = {}

    for stage_name, impl_files in STAGE_IMPLEMENTATION_FILES.items():
        code_hashes: dict[str, str] = {}
        for rel in SHARED_STAGE_CONFIG_FILES + PORTABLE_SHARED_CODE_FILES + impl_files:
            code_hashes[rel] = _hash_dependency_path(repo / rel)

        asset_hashes: dict[str, str] = {}
        for logical_name, asset_path in _resolve_stage_scientific_assets(
            stage_name, config
        ).items():
            if asset_path.is_symlink() or not asset_path.is_file():
                raise FileNotFoundError(
                    f"Required scientific asset '{logical_name}' is missing or unsafe."
                )
            asset_hashes[logical_name] = sha256_file(asset_path)

        payload = {
            "schema_version": SCIENTIFIC_FINGERPRINT_SCHEMA,
            "stage": stage_name,
            "scientific_config_sha256": scientific_config_sha256,
            "code_sha256": code_hashes,
            "asset_sha256": asset_hashes,
        }
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        stage_hashes[stage_name] = hashlib.sha256(canonical).hexdigest()
        stage_details[stage_name] = payload

    overall_canonical = json.dumps(
        {
            "schema_version": SCIENTIFIC_FINGERPRINT_SCHEMA,
            "scientific_config_sha256": scientific_config_sha256,
            "stage_fingerprints": stage_hashes,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return {
        "schema_version": SCIENTIFIC_FINGERPRINT_SCHEMA,
        "scientific_config_sha256": scientific_config_sha256,
        "overall_scientific_sha256": hashlib.sha256(overall_canonical).hexdigest(),
        "stage_fingerprints": stage_hashes,
        "stages": stage_details,
    }


def inspect_runtime_environment(*, require_gpu: bool = True) -> dict[str, Any]:
    """Inspect OS, Python, packages, PyTorch, CUDA, cuDNN, and GPU memory."""
    all_packages = sorted(
        {pkg for pkgs in STAGE_RUNTIME_PACKAGES.values() for pkg in pkgs}
    )
    packages: dict[str, str | None] = {}
    missing_packages: list[str] = []
    for dist in all_packages:
        try:
            packages[dist] = importlib_metadata.version(dist)
        except importlib_metadata.PackageNotFoundError:
            packages[dist] = None
            missing_packages.append(dist)

    gpu_info: dict[str, Any] = {
        "torch_importable": False,
        "torch_version": None,
        "cuda_build": None,
        "cudnn_version": None,
        "cuda_available": False,
        "device_count": 0,
        "gpu_name": None,
        "gpu_capability": None,
        "vram_total_gib": None,
        "vram_free_gib": None,
        "gpu_ready": False,
        "gpu_error": None,
    }

    try:
        import torch

        gpu_info["torch_importable"] = True
        gpu_info["torch_version"] = str(torch.__version__)
        gpu_info["cuda_build"] = torch.version.cuda
        cudnn_ver = torch.backends.cudnn.version()
        gpu_info["cudnn_version"] = int(cudnn_ver) if cudnn_ver is not None else None
        cuda_ok = bool(torch.cuda.is_available())
        gpu_info["cuda_available"] = cuda_ok
        if cuda_ok:
            gpu_info["device_count"] = int(torch.cuda.device_count())
            idx = int(torch.cuda.current_device())
            props = torch.cuda.get_device_properties(idx)
            cap = torch.cuda.get_device_capability(idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            gpu_info["gpu_name"] = str(torch.cuda.get_device_name(idx)).strip()
            gpu_info["gpu_capability"] = [int(cap[0]), int(cap[1])]
            gpu_info["vram_total_gib"] = round(total_bytes / (1024 ** 3), 3)
            gpu_info["vram_free_gib"] = round(free_bytes / (1024 ** 3), 3)
            gpu_info["gpu_ready"] = bool(
                gpu_info["gpu_name"] and total_bytes > 0 and free_bytes > 0
            )
            if not gpu_info["gpu_ready"]:
                gpu_info["gpu_error"] = "CUDA device reported invalid memory metadata."
        else:
            gpu_info["gpu_error"] = (
                "CUDA is unavailable. SynthStrip and MedicalNet require a CUDA GPU; "
                "CPU fallback is disabled."
            )
    except Exception as exc:
        gpu_info["gpu_error"] = f"{type(exc).__name__}: {exc}"

    if require_gpu and not gpu_info["gpu_ready"]:
        status = "GPU_UNAVAILABLE"
    elif missing_packages:
        status = "DEPENDENCIES_INCOMPLETE"
    else:
        status = "READY"

    return {
        "schema_version": RUNTIME_PROVENANCE_SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "os": {
            "os_name": os.name,
            "sys_platform": sys.platform,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "packages": packages,
        "missing_packages": missing_packages,
        "gpu": gpu_info,
        "gpu_required_stages": sorted(GPU_RUNTIME_STAGES),
        "stage_names": list(STAGE_ARTIFACTS),
    }


def collect_runtime_provenance(
    config: RuntimeConfig,
    *,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full non-sensitive runtime provenance separated from scientific hash."""
    env_info = (
        environment
        if environment is not None
        else inspect_runtime_environment(require_gpu=config.require_gpu)
    )
    scientific = compute_scientific_fingerprints(config)
    return {
        "schema_version": RUNTIME_PROVENANCE_SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_fingerprint": {
            "schema_version": scientific["schema_version"],
            "scientific_config_sha256": scientific["scientific_config_sha256"],
            "overall_scientific_sha256": scientific["overall_scientific_sha256"],
            "stage_fingerprints": scientific["stage_fingerprints"],
        },
        "runtime_environment": env_info,
        "runtime_config": config.to_sanitized_dict(),
    }
