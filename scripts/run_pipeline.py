import argparse
from importlib import metadata as importlib_metadata
import hashlib
import json
import os
import platform
import re
import sys
from pathlib import Path

import pandas as pd
import nibabel as nib
import numpy as np
import math


APPROVED_RULE = "Not needed - one QC-selected eligible record."
EXPECTED_TOTAL = 150
EXPECTED_PILOTS = 2
EXPECTED_PENDING_APPROVAL = 1
EXPECTED_CANDIDATES = 147
COMPLETION_SCHEMA = "BTL_ADNI_MRI_BATCH_COMPLETION_V1"
STAGE_STATE_SCHEMA = "BTL_ADNI_MRI_STAGE_STATE_V1"
STAGE_STATE_FILENAME = "batch_state.json"
STAGE_STATE_TEMP_SUFFIX = ".tmp"

# Canonical per-subject output layout for a future batch executor.
STAGE_ARTIFACTS = {
    "synthstrip": (
        "synthstrip/stripped.nii.gz",
        "synthstrip/brain_mask.nii.gz",
    ),
    "pca_r04": (
        "pca_r04/r04_subject_to_fixed_ras.npy",
        "pca_r04/pca_r04_provenance.json",
    ),
    "resample": (
        "resample/resampled_intensity.nii.gz",
        "resample/resampled_brain_mask.nii.gz",
        "resample/resampling_provenance.json",
    ),
    "zscore_crop": (
        "zscore_crop/preprocessed.nii.gz",
        "zscore_crop/cropped_brain_mask.nii.gz",
        "zscore_crop/zscore_crop_provenance.json",
    ),
    "medicalnet": (
        "medicalnet/embedding.npy",
        "medicalnet/medicalnet_provenance.json",
    ),
}

# Resume is allowed only when the implementation and shared preprocessing
# configuration are unchanged from the stage checkpoint.
STAGE_IMPLEMENTATION_FILES = {
    "synthstrip": (
        "scripts/preprocessing/run_synthstrip.py",
        "scripts/preprocessing/setup_synthstrip_runtime.py",
    ),
    "pca_r04": ("scripts/preprocessing/pca_geometry.py",),
    "resample": ("scripts/preprocessing/resample_mri.py",),
    "zscore_crop": ("scripts/preprocessing/zscore_crop_mri.py",),
    "medicalnet": (
        "scripts/feature_extraction/extract_medicalnet_embeddings.py",
        "scripts/feature_extraction/load_medicalnet.py",
    ),
}
STAGE_RESOURCE_PATHS = {
    "synthstrip": ("assets/public/synthstrip",),
    "pca_r04": (
        "data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
        "data/reference/MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
    ),
    "resample": (
        "data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
        "data/reference/MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
    ),
    "zscore_crop": (
        "data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
    ),
    "medicalnet": (
        "results/pretrained_weights/resnet_18_23dataset.pth",
    ),
}
SHARED_STAGE_CONFIG_FILES = (
    "scripts/run_pipeline.py",
    "configs/preprocessing_config.json",
    "scripts/mri_batch_executor.py",
    "scripts/process_lifecycle.py",
)

STAGE_RUNTIME_PACKAGES = {
    # pandas is imported by the shared runner for manifest handling, so it is
    # a common dependency of every stage fingerprint.
    "synthstrip": ("pandas", "numpy", "scipy", "nibabel", "torch", "surfa", "Pillow", "xxhash"),
    "pca_r04": ("pandas", "numpy", "nibabel"),
    "resample": ("pandas", "numpy", "scipy", "nibabel"),
    "zscore_crop": ("pandas", "numpy", "nibabel"),
    "medicalnet": ("pandas", "numpy", "nibabel", "torch"),
}
GPU_RUNTIME_STAGES = frozenset(("synthstrip", "medicalnet"))



def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_dependency_path(path):
    """Hash a file or a deterministic directory tree without following links."""
    path = Path(path)
    if path.is_symlink() or not path.exists():
        raise RuntimeError("A stage dependency is missing or unsafe.")
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise RuntimeError("A stage dependency is not a regular file or directory.")

    digest = hashlib.sha256()
    files = []
    for current, dirnames, filenames in os.walk(path, followlinks=False):
        current_path = Path(current)
        for dirname in list(dirnames):
            if (current_path / dirname).is_symlink():
                raise RuntimeError("Symlink found in a stage dependency directory.")
        for filename in filenames:
            item = current_path / filename
            if item.is_symlink() or not item.is_file():
                raise RuntimeError("Non-regular file found in a stage dependency directory.")
            files.append(item)
    for item in sorted(files, key=lambda p: p.relative_to(path).as_posix()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(relative + b"\0" + sha256_file(item).encode("ascii") + b"\n")
    return digest.hexdigest()


def collect_stage_runtime_metadata(stage_name):
    """Collect only the runtime dependencies that can affect this stage."""
    if stage_name not in STAGE_RUNTIME_PACKAGES:
        raise RuntimeError("Unknown pipeline stage for runtime fingerprinting.")

    package_versions = {}
    for distribution in STAGE_RUNTIME_PACKAGES[stage_name]:
        try:
            package_versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"Required runtime dependency is missing for stage '{stage_name}'."
            ) from exc

    cuda_metadata = None
    if stage_name in GPU_RUNTIME_STAGES:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                f"PyTorch is unavailable for GPU stage '{stage_name}'."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA is required but unavailable for stage '{stage_name}'."
            )
        if not isinstance(torch.version.cuda, str) or not torch.version.cuda:
            raise RuntimeError("PyTorch CUDA build version is unavailable.")

        device_index = int(torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device_index)
        capability = torch.cuda.get_device_capability(device_index)
        gpu_name = str(torch.cuda.get_device_name(device_index)).strip()
        total_memory = int(properties.total_memory)
        if not gpu_name or total_memory <= 0:
            raise RuntimeError("CUDA device metadata is incomplete.")

        cuda_metadata = {
            "pytorch_cuda_build": str(torch.version.cuda),
            "cuda_runtime_initialized": bool(torch.cuda.is_initialized()),
            "gpu_name": gpu_name,
            "gpu_capability": [int(capability[0]), int(capability[1])],
            "gpu_total_memory_bytes": total_memory,
        }

    metadata = {
        "python_version": str(platform.python_version()),
        "packages": package_versions,
        "cuda": cuda_metadata,
    }
    _validate_stage_runtime_metadata(stage_name, metadata)
    return metadata


def _validate_stage_runtime_metadata(stage_name, metadata):
    """Fail closed when any required stage runtime value is absent or invalid."""
    if stage_name not in STAGE_RUNTIME_PACKAGES:
        raise RuntimeError("Unknown pipeline stage for runtime fingerprinting.")
    if not isinstance(metadata, dict):
        raise RuntimeError("Stage runtime metadata must be a mapping.")
    if set(metadata) != {"python_version", "packages", "cuda"}:
        raise RuntimeError("Stage runtime metadata has missing or unexpected fields.")

    python_version = metadata.get("python_version")
    if not isinstance(python_version, str) or not python_version.strip():
        raise RuntimeError("Python runtime version is missing.")

    packages = metadata.get("packages")
    required_packages = set(STAGE_RUNTIME_PACKAGES[stage_name])
    if not isinstance(packages, dict) or set(packages) != required_packages:
        raise RuntimeError("Required package-version metadata is incomplete.")
    if any(not isinstance(value, str) or not value.strip() for value in packages.values()):
        raise RuntimeError("A required package version is missing.")

    cuda = metadata.get("cuda")
    if stage_name in GPU_RUNTIME_STAGES:
        required_cuda_fields = {
            "pytorch_cuda_build",
            "cuda_runtime_initialized",
            "gpu_name",
            "gpu_capability",
            "gpu_total_memory_bytes",
        }
        if not isinstance(cuda, dict) or set(cuda) != required_cuda_fields:
            raise RuntimeError("Required CUDA/GPU runtime metadata is incomplete.")
        if not isinstance(cuda["pytorch_cuda_build"], str) or not cuda["pytorch_cuda_build"].strip():
            raise RuntimeError("PyTorch CUDA build version is missing.")
        if cuda["cuda_runtime_initialized"] is not True:
            raise RuntimeError("CUDA runtime is not initialized.")
        if not isinstance(cuda["gpu_name"], str) or not cuda["gpu_name"].strip():
            raise RuntimeError("GPU name is missing.")
        capability = cuda["gpu_capability"]
        if (
            not isinstance(capability, list)
            or len(capability) != 2
            or any(type(value) is not int or value < 0 for value in capability)
        ):
            raise RuntimeError("GPU compute capability is invalid.")
        if type(cuda["gpu_total_memory_bytes"]) is not int or cuda["gpu_total_memory_bytes"] <= 0:
            raise RuntimeError("GPU memory metadata is invalid.")
    elif cuda is not None:
        raise RuntimeError("Unexpected CUDA metadata for a non-GPU stage.")

    # Ensure all values can be serialized deterministically as JSON.
    try:
        json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Stage runtime metadata is not deterministic JSON.") from exc


def compute_stage_config_hashes(repo, runtime_metadata_by_stage=None):
    """Fingerprint runner, config, implementation, assets and stage runtime."""
    repo = Path(repo).resolve()
    if runtime_metadata_by_stage is None:
        runtime_metadata_by_stage = {
            stage_name: collect_stage_runtime_metadata(stage_name)
            for stage_name in STAGE_IMPLEMENTATION_FILES
        }
    if (
        not isinstance(runtime_metadata_by_stage, dict)
        or set(runtime_metadata_by_stage) != set(STAGE_IMPLEMENTATION_FILES)
    ):
        raise RuntimeError("Runtime metadata must cover every pipeline stage exactly once.")

    fingerprints = {}
    for stage_name, implementation_files in STAGE_IMPLEMENTATION_FILES.items():
        runtime_metadata = runtime_metadata_by_stage[stage_name]
        _validate_stage_runtime_metadata(stage_name, runtime_metadata)
        relative_files = (
            SHARED_STAGE_CONFIG_FILES
            + implementation_files
            + STAGE_RESOURCE_PATHS[stage_name]
        )
        dependency_hashes = {}
        for relative in relative_files:
            path = repo / relative
            dependency_hashes[relative] = _hash_dependency_path(path)
        canonical = json.dumps(
            {
                "stage": stage_name,
                "dependencies": dependency_hashes,
                "runtime": runtime_metadata,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        fingerprints[stage_name] = hashlib.sha256(canonical).hexdigest()
    return fingerprints


def safe_count(series):
    return series.replace("", "<EMPTY>").value_counts(dropna=False)


def require(condition):
    if not condition:
        raise RuntimeError("Dry-run precondition failed.")


def require_execution(condition, message):
    if not condition:
        raise RuntimeError(message)



def resolve_candidate_nifti(repo, nifti_root, row):
    image_id = row["image_id"]
    require(bool(re.fullmatch(r"[A-Za-z0-9_-]+", image_id)))

    expected_path = (nifti_root / image_id / "volume.nii.gz").resolve()
    manifest_path = Path(row["nifti_path"])
    if not manifest_path.is_absolute():
        manifest_path = repo / manifest_path
    manifest_path = manifest_path.resolve(strict=True)

    require(
        os.path.commonpath([str(nifti_root), str(manifest_path)])
        == str(nifti_root)
    )
    require(manifest_path == expected_path)
    require(manifest_path.is_file())
    return manifest_path


def run_source_preflight(candidates, repo, nifti_root):
    # Recompute hashes and inspect NIfTI headers without loading voxel arrays.
    hash_ok = 0
    header_ok = 0
    metadata_ok = 0
    total = len(candidates)

    for _, row in candidates.iterrows():
        source = resolve_candidate_nifti(repo, nifti_root, row)
        expected_hash = str(row["output_sha256"]).lower()
        require(bool(re.fullmatch(r"[0-9a-f]{64}", expected_hash)))

        actual_hash = sha256_file(source)
        require(actual_hash == expected_hash)
        hash_ok += 1

        # Nibabel reads the NIfTI header; voxel data are not materialized.
        image = nib.load(str(source))
        shape = tuple(int(x) for x in image.shape)
        affine = image.affine
        zooms = tuple(float(x) for x in image.header.get_zooms()[:3])

        require(len(shape) == 3 and all(x > 0 for x in shape))
        require(affine.shape == (4, 4))
        require(bool(np.isfinite(affine).all()))
        require(abs(float(np.linalg.det(affine[:3, :3]))) > 1e-8)
        require(
            len(zooms) == 3
            and all(math.isfinite(x) and x > 0 for x in zooms)
        )

        qform, qcode = image.header.get_qform(coded=True)
        sform, scode = image.header.get_sform(coded=True)
        require(int(qcode) > 0 or int(scode) > 0)
        if int(qcode) > 0 and int(scode) > 0:
            require(np.allclose(qform, sform, rtol=0, atol=1e-4))
        header_ok += 1

        require(row["series_type"] == "T1w")
        require(row["mri_protocol_phase"] == "ADNI3")
        require(row["acquisition_type"] == "3D")
        metadata_ok += 1

        if hash_ok % 25 == 0 or hash_ok == total:
            print(
                f"Preflight checked {hash_ok}/{total} candidate MRI files",
                flush=True,
            )

    return {
        "total": total,
        "hash_ok": hash_ok,
        "header_ok": header_ok,
        "metadata_ok": metadata_ok,
    }


def verify_completion_record(sample_root, expected_source_hash):
    # Verify a completed subject folder; never modifies it.
    try:
        if _has_symlink_ancestor(sample_root) or not sample_root.is_dir():
            return False

        marker = sample_root / "batch_completion.json"
        if marker.is_symlink() or not marker.is_file():
            return False

        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("schema_version") != COMPLETION_SCHEMA:
            return False
        if record.get("status") != "COMPLETE":
            return False
        if str(record.get("source_image_sha256", "")).lower() != expected_source_hash:
            return False

        stages = record.get("stages", {})
        if not isinstance(stages, dict) or set(stages) != set(STAGE_ARTIFACTS):
            return False
        if any(
            not isinstance(stages[name], dict)
            or stages[name].get("status") != "PASS"
            for name in STAGE_ARTIFACTS
        ):
            return False

        expected_artifacts = {
            item for values in STAGE_ARTIFACTS.values() for item in values
        }
        artifacts = record.get("artifacts", {})
        if not isinstance(artifacts, dict) or set(artifacts) != expected_artifacts:
            return False

        actual_files = set()
        for path in sample_root.rglob("*"):
            if path.is_symlink():
                return False
            if path.is_file() and path.resolve() != marker.resolve():
                actual_files.add(path.relative_to(sample_root).as_posix())

        if actual_files != expected_artifacts:
            return False

        resolved_root = sample_root.resolve()
        for relative, expected_hash in artifacts.items():
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                return False

            artifact = (sample_root / relative_path).resolve(strict=True)
            if os.path.commonpath([str(resolved_root), str(artifact)]) != str(resolved_root):
                return False
            if not artifact.is_file():
                return False
            if not re.fullmatch(r"[0-9a-f]{64}", str(expected_hash).lower()):
                return False
            if sha256_file(artifact) != str(expected_hash).lower():
                return False

            if relative.endswith("_provenance.json"):
                provenance = json.loads(artifact.read_text(encoding="utf-8"))
                if provenance.get("status") != "PASS":
                    return False

        return True
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError):
        return False


def _valid_sha256(value):
    return bool(re.fullmatch(r"[0-9a-f]{64}", str(value).lower()))


def _safe_relative_path(root, relative):
    """Resolve a canonical POSIX artifact path without following symlinks."""
    from pathlib import PurePosixPath

    if not isinstance(relative, str) or not relative:
        return None
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "." in rel.parts:
        return None
    if rel.as_posix() != relative:
        return None

    candidate = root.joinpath(*rel.parts)
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return None
    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
        if os.path.commonpath(
            [str(resolved_root), str(resolved_candidate)]
        ) != str(resolved_root):
            return None
    except (OSError, ValueError):
        return None
    return candidate


def _has_symlink_ancestor(path):
    current = Path(path).absolute()
    while True:
        if current.is_symlink():
            return True
        if current.parent == current:
            return False
        current = current.parent


def _collect_output_tree(sample_root):
    """Return regular relative files/directories; reject all symlinks."""
    if _has_symlink_ancestor(sample_root) or not sample_root.is_dir():
        return None

    files = set()
    directories = set()
    for current, dirnames, filenames in os.walk(
        sample_root, topdown=True, followlinks=False
    ):
        current_path = Path(current)
        for name in list(dirnames):
            path = current_path / name
            if path.is_symlink():
                return None
            directories.add(path.relative_to(sample_root).as_posix())
        for name in filenames:
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                return None
            files.add(path.relative_to(sample_root).as_posix())
    return files, directories


def _expected_directories(relative_files):
    from pathlib import PurePosixPath

    result = set()
    for relative in relative_files:
        for parent in PurePosixPath(relative).parents:
            if parent.as_posix() != ".":
                result.add(parent.as_posix())
    return result


def _tree_matches(sample_root, expected_files):
    tree = _collect_output_tree(sample_root)
    if tree is None:
        return False
    actual_files, actual_directories = tree
    expected_files = set(expected_files)
    return (
        actual_files == expected_files
        and actual_directories == _expected_directories(expected_files)
    )


def _verify_provenance_file(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("status") == "PASS"
    except (OSError, ValueError, TypeError):
        return False


def _verify_stage_artifact_map(sample_root, stage_name, artifact_map):
    expected = set(STAGE_ARTIFACTS[stage_name])
    if not isinstance(artifact_map, dict) or set(artifact_map) != expected:
        return False

    for relative in STAGE_ARTIFACTS[stage_name]:
        path = _safe_relative_path(sample_root, relative)
        if path is None or not path.is_file():
            return False
        expected_hash = str(artifact_map.get(relative, "")).lower()
        if not _valid_sha256(expected_hash):
            return False
        try:
            if sha256_file(path) != expected_hash:
                return False
        except OSError:
            return False
        if relative.endswith("_provenance.json"):
            if not _verify_provenance_file(path):
                return False
    return True


def _validate_stage_state(
    sample_root,
    expected_source_hash,
    expected_config_hashes,
    allowed_extra_artifacts=(),
):
    """Validate a contiguous PASS prefix and exact on-disk tree.

    allowed_extra_artifacts is only used by commit_stage_checkpoint after the
    next stage has produced its outputs but before its checkpoint is committed.
    """
    try:
        if sample_root.is_symlink() or not sample_root.is_dir():
            return None
        state_path = sample_root / STAGE_STATE_FILENAME
        if state_path.is_symlink() or not state_path.is_file():
            return None

        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            return None
        if state.get("schema_version") != STAGE_STATE_SCHEMA:
            return None
        if str(state.get("source_image_sha256", "")).lower() != str(
            expected_source_hash
        ).lower():
            return None
        if not _valid_sha256(expected_source_hash):
            return None
        if not isinstance(expected_config_hashes, dict):
            return None
        if set(expected_config_hashes) != set(STAGE_ARTIFACTS):
            return None
        if any(not _valid_sha256(v) for v in expected_config_hashes.values()):
            return None

        order = list(STAGE_ARTIFACTS)
        completed = state.get("completed_stages")
        stages = state.get("stages")
        if not isinstance(completed, list) or not isinstance(stages, dict):
            return None
        if len(completed) > len(order):
            return None
        if completed != order[:len(completed)]:
            return None
        if set(stages) != set(completed):
            return None

        expected_status = (
            "READY" if len(completed) == 0
            else "COMPLETE" if len(completed) == len(order)
            else "IN_PROGRESS"
        )
        if state.get("status") != expected_status:
            return None

        accumulated_artifacts = {}
        for stage_name in completed:
            record = stages.get(stage_name)
            if not isinstance(record, dict) or record.get("status") != "PASS":
                return None

            input_hashes = record.get("input_hashes")
            config_hash = str(record.get("config_sha256", "")).lower()
            upstream = record.get("upstream_stage_artifacts")
            artifact_hashes = record.get("artifacts")

            if not isinstance(input_hashes, dict) or not input_hashes:
                return None
            if str(input_hashes.get("source_image", "")).lower() != str(
                expected_source_hash
            ).lower():
                return None
            if any(not isinstance(k, str) or not k or not _valid_sha256(v)
                   for k, v in input_hashes.items()):
                return None
            if not _valid_sha256(config_hash):
                return None
            if config_hash != str(expected_config_hashes[stage_name]).lower():
                return None
            if not isinstance(upstream, dict):
                return None
            if upstream != accumulated_artifacts:
                return None
            if not _verify_stage_artifact_map(
                sample_root, stage_name, artifact_hashes
            ):
                return None
            accumulated_artifacts.update(artifact_hashes)

        expected_files = set(accumulated_artifacts)
        expected_files.add(STAGE_STATE_FILENAME)
        extra = set(allowed_extra_artifacts)
        if any(
            relative not in {
                item for name in order for item in STAGE_ARTIFACTS[name]
            }
            for relative in extra
        ):
            return None
        if expected_files & extra:
            return None
        expected_files |= extra
        if not _tree_matches(sample_root, expected_files):
            return None

        return {
            "state": state,
            "completed_stages": completed,
            "next_stage": order[len(completed)] if len(completed) < len(order) else None,
            "artifact_hashes": accumulated_artifacts,
        }
    except (OSError, ValueError, KeyError, TypeError, RuntimeError,
            AttributeError, IndexError):
        return None


def atomic_write_json(path, payload):
    """Atomically replace a JSON checkpoint using a sibling temporary file."""
    path = Path(path)
    if _has_symlink_ancestor(path.parent) or not path.parent.is_dir():
        raise RuntimeError("Checkpoint directory is unavailable or unsafe.")
    temp_path = path.with_name(path.name + STAGE_STATE_TEMP_SUFFIX)
    if temp_path.exists() or temp_path.is_symlink():
        raise FileExistsError("A checkpoint temporary file already exists.")

    try:
        with temp_path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        # Clean up after a handled exception. A hard process/power loss may
        # leave the temp file; resume validation then blocks the folder.
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def commit_stage_checkpoint(
    sample_root,
    expected_source_hash,
    stage_name,
    input_hashes,
    config_sha256,
    expected_config_hashes,
):
    """Commit one fully produced stage; intended for a future executor.

    This function is not called by --dry-run, --preflight or --resume-check.
    The executor must call it only after the stage artifacts have been fully
    written and independently validated.
    """
    sample_root = Path(sample_root)
    if stage_name not in STAGE_ARTIFACTS:
        raise ValueError("Unknown pipeline stage.")
    if _has_symlink_ancestor(sample_root) or not sample_root.is_dir():
        raise RuntimeError("Subject output directory is missing or unsafe.")
    if not _valid_sha256(expected_source_hash):
        raise ValueError("Invalid source SHA256.")
    if not isinstance(input_hashes, dict) or not input_hashes:
        raise ValueError("Stage input hashes are required.")
    if str(input_hashes.get("source_image", "")).lower() != str(
        expected_source_hash
    ).lower():
        raise ValueError("Stage source hash does not match the manifest source.")
    if any(not isinstance(k, str) or not k or not _valid_sha256(v)
           for k, v in input_hashes.items()):
        raise ValueError("Invalid stage input hash mapping.")
    if not _valid_sha256(config_sha256):
        raise ValueError("Invalid stage configuration SHA256.")
    if not isinstance(expected_config_hashes, dict):
        raise ValueError("Expected stage configuration fingerprints are required.")
    if set(expected_config_hashes) != set(STAGE_ARTIFACTS):
        raise ValueError("Expected fingerprints must cover every pipeline stage.")
    if any(not _valid_sha256(v) for v in expected_config_hashes.values()):
        raise ValueError("Invalid expected stage configuration fingerprint.")
    if str(config_sha256).lower() != str(expected_config_hashes[stage_name]).lower():
        raise ValueError("Stage configuration fingerprint does not match current code/config.")

    state_path = sample_root / STAGE_STATE_FILENAME
    completion_path = sample_root / "batch_completion.json"
    if completion_path.exists() or completion_path.is_symlink():
        raise RuntimeError("A completion marker already exists; refusing update.")

    stage_order = list(STAGE_ARTIFACTS)
    if state_path.exists() or state_path.is_symlink():
        current = _validate_stage_state(
            sample_root,
            expected_source_hash,
            expected_config_hashes,
            allowed_extra_artifacts=STAGE_ARTIFACTS[stage_name],
        )
        if current is None:
            raise RuntimeError("Existing stage checkpoint is invalid.")
        completed = list(current["completed_stages"])
        upstream_artifacts = dict(current["artifact_hashes"])
    else:
        completed = []
        upstream_artifacts = {}
        if stage_name != stage_order[0]:
            raise RuntimeError("The first stage must be committed first.")
        expected_first_files = set(STAGE_ARTIFACTS[stage_name])
        if not _tree_matches(sample_root, expected_first_files):
            raise RuntimeError("Uncheckpointed output collision detected.")

    expected_next = stage_order[len(completed)] if len(completed) < len(stage_order) else None
    if stage_name != expected_next:
        raise RuntimeError("Stages must be committed in canonical order.")

    current_artifacts = {}
    for relative in STAGE_ARTIFACTS[stage_name]:
        path = _safe_relative_path(sample_root, relative)
        if path is None or not path.is_file():
            raise RuntimeError("A required stage artifact is missing or unsafe.")
        if relative.endswith("_provenance.json") and not _verify_provenance_file(path):
            raise RuntimeError("Stage provenance is missing or not PASS.")
        current_artifacts[relative] = sha256_file(path)

    # Recheck the complete output tree immediately before committing state.
    expected_files = set(upstream_artifacts)
    expected_files.update(current_artifacts)
    if state_path.is_file():
        expected_files.add(STAGE_STATE_FILENAME)
    if not _tree_matches(sample_root, expected_files):
        raise RuntimeError("Unexpected or partial output artifacts detected.")

    stage_record = {
        "status": "PASS",
        "input_hashes": {
            key: str(value).lower() for key, value in input_hashes.items()
        },
        "config_sha256": str(config_sha256).lower(),
        "upstream_stage_artifacts": upstream_artifacts,
        "artifacts": current_artifacts,
    }
    new_stages = dict()
    if state_path.is_file():
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
        new_stages.update(old_state["stages"])
    new_stages[stage_name] = stage_record
    new_completed = completed + [stage_name]
    status = "COMPLETE" if len(new_completed) == len(stage_order) else "IN_PROGRESS"

    new_state = {
        "schema_version": STAGE_STATE_SCHEMA,
        "status": status,
        "source_image_sha256": str(expected_source_hash).lower(),
        "completed_stages": new_completed,
        "stages": new_stages,
    }
    atomic_write_json(state_path, new_state)
    return new_state


def inspect_stage_resume_state(
    sample_root, expected_source_hash, expected_config_hashes
):
    """Return a safe resume decision without changing any files."""
    sample_root = Path(sample_root)
    if not sample_root.exists() and not sample_root.is_symlink():
        if _has_symlink_ancestor(sample_root.parent):
            return {"state": "INCOMPLETE_BLOCKED", "resume_stage": None}
        return {"state": "NEW", "resume_stage": "synthstrip"}
    if _has_symlink_ancestor(sample_root) or not sample_root.is_dir():
        return {"state": "INCOMPLETE_BLOCKED", "resume_stage": None}

    stage_state_path = sample_root / STAGE_STATE_FILENAME
    legacy_marker = sample_root / "batch_completion.json"

    if stage_state_path.exists() or stage_state_path.is_symlink():
        if legacy_marker.exists() or legacy_marker.is_symlink():
            return {"state": "INCOMPLETE_BLOCKED", "resume_stage": None}
        verified = _validate_stage_state(
            sample_root, expected_source_hash, expected_config_hashes
        )
        if verified is None:
            return {"state": "INCOMPLETE_BLOCKED", "resume_stage": None}
        if verified["next_stage"] is None:
            return {"state": "COMPLETE_VERIFIED", "resume_stage": None}
        return {
            "state": f"RESUME_FROM_{verified['next_stage'].upper()}",
            "resume_stage": verified["next_stage"],
        }

    if legacy_marker.exists() or legacy_marker.is_symlink():
        if verify_completion_record(sample_root, expected_source_hash):
            return {"state": "COMPLETE_VERIFIED", "resume_stage": None}
    return {"state": "INCOMPLETE_BLOCKED", "resume_stage": None}


def classify_resume_states(
    candidates, batch_root, source_hashes, expected_config_hashes
):
    labels = [
        "NEW",
        "RESUME_FROM_SYNTHSTRIP",
        "RESUME_FROM_PCA_R04",
        "RESUME_FROM_RESAMPLE",
        "RESUME_FROM_ZSCORE_CROP",
        "RESUME_FROM_MEDICALNET",
        "COMPLETE_VERIFIED",
        "INCOMPLETE_BLOCKED",
    ]
    counts = {label: 0 for label in labels}

    for _, row in candidates.iterrows():
        image_id = row["image_id"]
        sample_root = batch_root / image_id
        decision = inspect_stage_resume_state(
            sample_root, source_hashes[image_id], expected_config_hashes
        )
        counts[decision["state"]] += 1

    return counts



def main():
    parser = argparse.ArgumentParser(
        description="Read-only MRI batch planner and execution preflight."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast metadata-only planning; no image processing or file writes.",
    )
    modes.add_argument(
        "--preflight",
        action="store_true",
        help="Recompute candidate NIfTI SHA256 and inspect headers; read-only.",
    )
    modes.add_argument(
        "--resume-check",
        action="store_true",
        help="Run preflight and classify output folders for safe resume; read-only.",
    )
    modes.add_argument(
        "--execute-batch",
        action="store_true",
        help="Run all verified candidates sequentially after full preflight; explicit opt-in.",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    data_root = repo / "data"

    manifest_root = data_root / "manifests" / "mri"
    download_path = (
        manifest_root / "baseline" / "download"
        / "ADNI3_baseline_MRI_download_manifest_v2.csv"
    )
    selected_path = (
        manifest_root / "baseline" / "selected"
        / "ADNI3_selected_MRI_manifest.csv"
    )
    conversion_path = (
        manifest_root / "baseline" / "conversion"
        / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"
    )

    nifti_root_unresolved = (
        data_root / "processed" / "mri" / "nifti"
        / "ADNI3_BASELINE_DOWNLOAD_V1"
    )
    nifti_root = nifti_root_unresolved.resolve()

    local_appdata = os.environ.get("LOCALAPPDATA")
    require(bool(local_appdata))

    pilot_root = (
        Path(local_appdata) / "BTL_Neuroscience" / "adni_mri"
    )

    batch_root = pilot_root / "batch_v1"

    for path in [
        download_path, selected_path, conversion_path, nifti_root
    ]:
        require(path.exists())

    # Read all three manifests without modifying them.
    download = pd.read_csv(
        download_path, dtype=str, keep_default_na=False
    )
    selected = pd.read_csv(
        selected_path, dtype=str, keep_default_na=False
    )
    conversion = pd.read_csv(
        conversion_path, dtype=str, keep_default_na=False
    )

    required_columns = {
        "download": {
            "image_id", "subject_id", "download_status",
            "nifti_validation_status", "dicom_validation_status",
            "conversion_status", "series_type",
            "mri_protocol_phase", "acquisition_type",
        },
        "selected": {
            "image_id", "subject_id", "selection_rule_status",
            "date_delta_days",
        },
        "conversion": {
            "image_id", "subject_id", "conversion_status",
            "validation_status", "nifti_path", "output_sha256",
        },
    }

    for label, df in [
        ("download", download),
        ("selected", selected),
        ("conversion", conversion),
    ]:
        require(required_columns[label].issubset(df.columns))
        require(not df["image_id"].duplicated().any())

    # Preserve separate names for status fields from different manifests.
    d = download[
        [
            "image_id", "subject_id", "download_status",
            "nifti_validation_status", "dicom_validation_status",
            "conversion_status", "series_type",
            "mri_protocol_phase", "acquisition_type",
        ]
    ].rename(
        columns={
            "subject_id": "subject_download",
            "conversion_status": "conversion_status_download",
        }
    )

    s = selected[
        [
            "image_id", "subject_id",
            "selection_rule_status", "date_delta_days",
        ]
    ].rename(columns={"subject_id": "subject_selected"})

    c = conversion[
        [
            "image_id", "subject_id",
            "conversion_status", "validation_status",
            "nifti_path", "output_sha256",
        ]
    ].rename(columns={"subject_id": "subject_conversion"})

    merged = d.merge(
        s, on="image_id", how="outer",
        validate="one_to_one", indicator="selection_join",
    )

    merged = merged.merge(
        c, on="image_id", how="outer",
        validate="one_to_one", indicator="conversion_join",
    )

    require(len(merged) == EXPECTED_TOTAL)
    require((merged["selection_join"] == "both").all())
    require((merged["conversion_join"] == "both").all())

    merged["subject_consistent"] = (
        (merged["subject_download"] != "")
        & (merged["subject_download"] == merged["subject_selected"])
        & (merged["subject_download"] == merged["subject_conversion"])
    )

    # Identify the two pilots by source-volume hashes from their
    # resampling provenance, not by printing or hardcoding participant IDs.
    pilot_subjects = set()
    pilot_image_ids = set()
    pilot_provenance_paths = []

    for number in (1, 2):
        provenance_path = (
            pilot_root
            / f"pilot_resample_0{number}"
            / "resampling_provenance.json"
        )
        pilot_provenance_paths.append(provenance_path)
        require(provenance_path.is_file())

        provenance = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        source_hash = (
            provenance.get("integrity", {})
            .get("source_image_sha256", "")
            .lower()
        )

        require(bool(re.fullmatch(r"[0-9a-f]{64}", source_hash)))

        matches = conversion[
            conversion["output_sha256"].str.lower() == source_hash
        ]
        require(len(matches) == 1)

        pilot_row = matches.iloc[0]
        image_id = pilot_row["image_id"]
        subject_id = pilot_row["subject_id"]

        require(bool(image_id) and bool(subject_id))

        source_path = nifti_root / image_id / "volume.nii.gz"
        require(source_path.is_file())
        require(sha256_file(source_path) == source_hash)

        pilot_image_ids.add(image_id)
        pilot_subjects.add(subject_id)

    require(len(pilot_subjects) == EXPECTED_PILOTS)
    require(len(pilot_image_ids) == EXPECTED_PILOTS)

    # Validate every manifest-declared local NIfTI path.
    local_path_ok = []
    hash_format_ok = []

    for _, row in merged.iterrows():
        image_id = row["image_id"]

        # Restrict manifest identifiers to safe directory components.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            local_path_ok.append(False)
            hash_format_ok.append(False)
            continue

        expected_path = (
            nifti_root / image_id / "volume.nii.gz"
        ).resolve()

        raw_path = row["nifti_path"]
        try:
            manifest_path = Path(raw_path)
            if not manifest_path.is_absolute():
                manifest_path = repo / manifest_path
            manifest_path = manifest_path.resolve()

            same_path = manifest_path == expected_path
            inside_root = (
                os.path.commonpath(
                    [str(nifti_root), str(manifest_path)]
                ) == str(nifti_root)
            )
            exists = expected_path.is_file()

            local_path_ok.append(
                same_path and inside_root and exists
            )
        except (OSError, ValueError):
            local_path_ok.append(False)

        expected_hash = row["output_sha256"].lower()
        hash_format_ok.append(
            bool(re.fullmatch(r"[0-9a-f]{64}", expected_hash))
        )

    merged["local_path_ok"] = local_path_ok
    merged["hash_format_ok"] = hash_format_ok

    approved = merged["selection_rule_status"] == APPROVED_RULE
    pending_approval = merged["selection_rule_status"].str.contains(
        "PENDING TEAM APPROVAL", case=False, regex=False
    )

    conversion_ok = (
        (merged["conversion_status"] == "CONVERTED")
        & (merged["validation_status"] == "PASS")
    )

    metadata_ok = (
        merged["subject_consistent"]
        & merged["local_path_ok"]
        & merged["hash_format_ok"]
        & conversion_ok
    )

    candidate_mask = (
        approved
        & metadata_ok
        & ~merged["subject_download"].isin(pilot_subjects)
    )

    candidates = merged[candidate_mask].copy()

    # A planned output folder must not already exist.
    collisions = 0
    for image_id in candidates["image_id"]:
        planned_output = batch_root / image_id
        if planned_output.exists():
            collisions += 1

    # ---------- Guarded sequential batch execution ----------

    if args.execute_batch:
        print("=== GUARDED MRI BATCH EXECUTION ===")
        for label, path in (
            ("download manifest", download_path),
            ("selected manifest", selected_path),
            ("conversion manifest", conversion_path),
        ):
            require_execution(
                path.is_file()
                and not path.is_symlink()
                and not _has_symlink_ancestor(path),
                f"{label} is missing or unsafe.",
            )
        for provenance_path in pilot_provenance_paths:
            require_execution(
                provenance_path.is_file()
                and not provenance_path.is_symlink()
                and not _has_symlink_ancestor(provenance_path),
                "Pilot provenance path is missing or unsafe.",
            )
        require_execution(
            not _has_symlink_ancestor(nifti_root_unresolved),
            "Native MRI input root is unsafe.",
        )
        require_execution(
            not _has_symlink_ancestor(pilot_root)
            and not _has_symlink_ancestor(batch_root),
            "Batch output root has a symbolic-link ancestor.",
        )
        if batch_root.exists() or batch_root.is_symlink():
            require_execution(
                not batch_root.is_symlink() and batch_root.is_dir(),
                "Batch output root is missing or unsafe.",
            )
        require_execution(
            len(candidates) == EXPECTED_CANDIDATES,
            "Candidate count is not the approved 147.",
        )
        require_execution(
            candidates["image_id"].is_unique,
            "Duplicate candidate identifier detected.",
        )
        require_execution(
            not candidates["output_sha256"].str.lower().duplicated().any(),
            "Duplicate candidate source hash detected.",
        )
        for _, row in candidates.iterrows():
            image_id = str(row["image_id"])
            require_execution(
                bool(re.fullmatch(r"[A-Za-z0-9_-]+", image_id)),
                "Candidate identifier is invalid.",
            )
            require_execution(
                row["selection_rule_status"] == APPROVED_RULE,
                "Candidate selection metadata is invalid.",
            )
            require_execution(
                bool(row["subject_consistent"]),
                "Candidate subject metadata is inconsistent.",
            )
            require_execution(
                row["conversion_status"] == "CONVERTED"
                and row["validation_status"] == "PASS",
                "Candidate conversion metadata is invalid.",
            )
            require_execution(
                row["series_type"] == "T1w"
                and row["mri_protocol_phase"] == "ADNI3"
                and row["acquisition_type"] == "3D",
                "Candidate series metadata is invalid.",
            )
            expected_hash = str(row["output_sha256"]).lower()
            require_execution(
                bool(re.fullmatch(r"[0-9a-f]{64}", expected_hash)),
                "Candidate source hash is invalid.",
            )
            expected_source = (
                nifti_root_unresolved / image_id / "volume.nii.gz"
            )
            require_execution(
                not expected_source.is_symlink()
                and not _has_symlink_ancestor(expected_source.parent),
                "Candidate source path is a symbolic link or unsafe.",
            )
            require_execution(
                expected_source.is_file(),
                "Candidate source file is missing.",
            )
            raw_manifest_path = Path(row["nifti_path"])
            if not raw_manifest_path.is_absolute():
                raw_manifest_path = repo / raw_manifest_path
            require_execution(
                not raw_manifest_path.is_symlink()
                and not _has_symlink_ancestor(raw_manifest_path),
                "Candidate manifest source path is unsafe.",
            )
            resolve_candidate_nifti(repo, nifti_root, row)

        metrics = run_source_preflight(candidates, repo, nifti_root)
        print(f"Candidate count: {metrics['total']}")
        print(
            "Native NIfTI SHA256 verified: "
            f"{metrics['hash_ok']}/{metrics['total']}"
        )
        print(
            "NIfTI header geometry verified: "
            f"{metrics['header_ok']}/{metrics['total']}"
        )
        print(
            "Series metadata verified (T1w/ADNI3/3D): "
            f"{metrics['metadata_ok']}/{metrics['total']}"
        )
        require_execution(
            metrics["total"] == EXPECTED_CANDIDATES
            and metrics["hash_ok"] == EXPECTED_CANDIDATES
            and metrics["header_ok"] == EXPECTED_CANDIDATES
            and metrics["metadata_ok"] == EXPECTED_CANDIDATES,
            "Batch source preflight failed.",
        )

        expected_config_hashes = compute_stage_config_hashes(repo)
        require_execution(
            isinstance(expected_config_hashes, dict)
            and set(expected_config_hashes) == set(STAGE_ARTIFACTS)
            and all(
                _valid_sha256(value)
                for value in expected_config_hashes.values()
            ),
            "Stage configuration fingerprints are incomplete or invalid.",
        )
        shared_relative_paths = list(SHARED_STAGE_CONFIG_FILES)
        for values in STAGE_IMPLEMENTATION_FILES.values():
            shared_relative_paths.extend(values)
        for values in STAGE_RESOURCE_PATHS.values():
            shared_relative_paths.extend(values)
        for relative in shared_relative_paths:
            resource_path = repo / relative
            require_execution(
                not _has_symlink_ancestor(resource_path),
                "Shared stage resource path is unsafe.",
            )
            require_execution(
                resource_path.exists(),
                "Shared stage resource is missing.",
            )

        repo_str = str(repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from scripts.mri_batch_executor import (
            execute_batch,
            validate_batch_output_plan,
        )

        candidate_records = [
            {
                "image_id": str(row["image_id"]),
                "source_hash": str(row["output_sha256"]).lower(),
            }
            for _, row in candidates.iterrows()
        ]
        state_counts = validate_batch_output_plan(
            candidate_records,
            batch_root=batch_root,
            expected_config_hashes=expected_config_hashes,
        )
        for label in (
            "NEW",
            "RESUME_FROM_SYNTHSTRIP",
            "RESUME_FROM_PCA_R04",
            "RESUME_FROM_RESAMPLE",
            "RESUME_FROM_ZSCORE_CROP",
            "RESUME_FROM_MEDICALNET",
            "COMPLETE_VERIFIED",
        ):
            print(f"{label}: {state_counts.get(label, 0)}")
        print(
            "Current stage implementation/config fingerprints: "
            f"{len(expected_config_hashes)}/{len(STAGE_ARTIFACTS)}"
        )
        print("Voxel data loaded: NO")
        print("Preprocessing performed: NO")
        print("Files modified during preflight: NO")
        print("Directories created during preflight: NO")
        print("Participant identifiers printed: NO")
        print("Batch execution preflight: PASS", flush=True)

        def _progress(index, total, status):
            print(f"Batch progress: {index}/{total} ({status})", flush=True)

        summary = execute_batch(
            candidate_records,
            repo=repo,
            nifti_root=nifti_root,
            batch_root=batch_root,
            expected_config_hashes=expected_config_hashes,
            progress_callback=_progress,
        )
        print("\n=== AGGREGATE MRI BATCH RESULT ===")
        print(f"Total candidates: {summary['total']}")
        print(f"Completed verified: {summary['completed']}")
        print(f"Failed: {summary['failed']}")
        for name, count in sorted(summary.get("failure_types", {}).items()):
            print(f"Failure type {name}: {count}")
        print("Participant identifiers printed: NO")
        print("Processing finished: YES")
        if summary["failed"] or summary["completed"] != summary["total"]:
            raise RuntimeError("Batch execution finished with failed candidates.")
        print("MRI BATCH EXECUTION: COMPLETE")
        return

    # ---------- Read-only execution preflight / resume inspection ----------

    if args.preflight or args.resume_check:
        print("=== READ-ONLY MRI EXECUTION PREFLIGHT ===")
        metrics = run_source_preflight(candidates, repo, nifti_root)

        print(f"Candidate count: {metrics['total']}")
        print(f"Native NIfTI SHA256 verified: {metrics['hash_ok']}/{metrics['total']}")
        print(f"NIfTI header geometry verified: {metrics['header_ok']}/{metrics['total']}")
        print(f"Series metadata verified (T1w/ADNI3/3D): {metrics['metadata_ok']}/{metrics['total']}")
        print("Voxel data loaded: NO")
        print("Preprocessing performed: NO")
        print("Files modified: NO")
        print("Directories created: NO")
        print("Participant identifiers printed: NO")

        require(metrics["total"] == EXPECTED_CANDIDATES)
        require(metrics["hash_ok"] == EXPECTED_CANDIDATES)
        require(metrics["header_ok"] == EXPECTED_CANDIDATES)
        require(metrics["metadata_ok"] == EXPECTED_CANDIDATES)

        if args.resume_check:
            source_hashes = dict(
                zip(candidates["image_id"], candidates["output_sha256"].str.lower())
            )
            expected_config_hashes = compute_stage_config_hashes(repo)
            states = classify_resume_states(
                candidates, batch_root, source_hashes, expected_config_hashes
            )

            print("Current stage implementation/config fingerprints: "
                  f"{len(expected_config_hashes)}/{len(STAGE_ARTIFACTS)}")
            print("\n=== STAGE-LEVEL RESUME CLASSIFICATION ===")
            for label, count in states.items():
                print(f"{label}: {count}")

            require(sum(states.values()) == EXPECTED_CANDIDATES)

            print("Only contiguous, fully verified stage checkpoints are resume candidates.")
            print("Partial, tampered, non-contiguous or untracked outputs are blocked.")
            print("Resume check: PASS")
        else:
            print("Execution preflight: PASS")

        print("Processing started: NO")
        return

    # ---------- Report ----------

    print("=== READ-ONLY MRI PIPELINE DRY-RUN ===")
    print(f"Manifest records: {len(merged)}")
    print(
        "Cross-manifest image matches: "
        f"{int((merged['selection_join'] == 'both').sum())}/{len(merged)}"
    )
    print(
        "Subject identity consistent: "
        f"{int(merged['subject_consistent'].sum())}/{len(merged)}"
    )
    print(
        "Conversion CONVERTED + validation PASS: "
        f"{int(conversion_ok.sum())}/{len(merged)}"
    )
    print(
        "Manifest NIfTI path exists and matches local layout: "
        f"{int(merged['local_path_ok'].sum())}/{len(merged)}"
    )
    print(
        "Conversion SHA256 format valid: "
        f"{int(merged['hash_format_ok'].sum())}/{len(merged)}"
    )

    print("\n=== DOWNLOAD MANIFEST STATUS (DICOM PILOT TREE) ===")
    for column in [
        "download_status",
        "nifti_validation_status",
        "dicom_validation_status",
        "conversion_status_download",
    ]:
        print(f"\n{column}:")
        for value, count in safe_count(merged[column]).items():
            print(f"  {value}: {count}")

    print("\n=== SELECTION AND EXCLUSIONS ===")
    print(f"Selection-rule approved records: {int(approved.sum())}")
    print(f"Pending team approval: {int(pending_approval.sum())}")
    print(f"Pilot subjects identified by source hash: {len(pilot_subjects)}")
    print(f"Pilot subjects excluded: {len(pilot_subjects)}")
    print(f"Remaining eligible candidates: {len(candidates)}")

    print("\n=== OUTPUT COLLISION CHECK ===")
    print(f"Planned output root exists: {batch_root.exists()}")
    print(f"Candidate output collisions: {collisions}")

    print("\n=== EXECUTION SAFETY ===")
    print("NIfTI voxel data read: NO")
    print("All candidate NIfTI hashes recomputed: NO (deferred to execution preflight)")
    print("SynthStrip performed: NO")
    print("PCA/R04 performed: NO")
    print("Resampling performed: NO")
    print("Z-score/crop performed: NO")
    print("MedicalNet inference performed: NO")
    print("Directories created: NO")
    print("Files modified: NO")
    print("Participant identifiers printed: NO")

    # Fail closed if the expected planning conditions changed.
    require(int(approved.sum()) == 149)
    require(int(pending_approval.sum()) == EXPECTED_PENDING_APPROVAL)
    require(int(merged["subject_consistent"].sum()) == EXPECTED_TOTAL)
    require(int(merged["local_path_ok"].sum()) == EXPECTED_TOTAL)
    require(int(conversion_ok.sum()) == EXPECTED_TOTAL)
    require(len(candidates) == EXPECTED_CANDIDATES)
    require(collisions == 0)

    print("\nDRY-RUN RESULT: PASS")
    print(f"Planned MRI count: {len(candidates)}")
    print("Processing started: NO")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("PIPELINE INTERRUPTED: KeyboardInterrupt")
        sys.exit(130)
    except Exception as exc:
        # Deliberately omit exception details to avoid leaking paths or IDs.
        print(f"PIPELINE CHECK BLOCKED: {type(exc).__name__}")
        sys.exit(1)