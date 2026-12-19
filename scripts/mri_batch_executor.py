"""Sequential, checkpointed orchestration for the validated single-MRI stages.

This module deliberately exposes no command-line entry point. The main pipeline
must not enable real batch execution until the orchestration and synthetic tests
have been reviewed and passed.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np

from scripts.run_pipeline import (
    STAGE_ARTIFACTS,
    commit_stage_checkpoint,
    inspect_stage_resume_state,
    sha256_file,
    _has_symlink_ancestor,
)
from scripts.process_lifecycle import ProcessTimeoutError, run_process_tree

STAGE_ORDER = tuple(STAGE_ARTIFACTS)
STAGE_OUTPUT_DIRS = {
    "synthstrip": "synthstrip",
    "pca_r04": "pca_r04",
    "resample": "resample",
    "zscore_crop": "zscore_crop",
    "medicalnet": "medicalnet",
}
STAGE_TIMEOUT_SECONDS = {
    "synthstrip": 3900,  # Inner SynthStrip timeout is 3600 seconds.
    "pca_r04": 3600,
    "resample": 7200,
    "zscore_crop": 3600,
    "medicalnet": 3600,
}
FIXED_REFERENCE_IMAGE = "data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz"
FIXED_REFERENCE_MASK = "data/reference/MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz"
MEDICALNET_CHECKPOINT = "results/pretrained_weights/resnet_18_23dataset.pth"
EXPECTED_FIXED_SHAPE = (193, 229, 197)
EXPECTED_CROP_START = (14, 12, 0)
EXPECTED_CROP_SHAPE = (165, 205, 175)
EXPECTED_EMBEDDING_DIM = 512
MIN_FREE_GPU_GB = 2.5


class StageExecutionError(RuntimeError):
    """A stage process failed or exceeded its timeout."""


def _require_regular_file(path: Path, label: str) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Required {label} is missing or unsafe.")
    return path


def _read_pass_provenance(path: Path) -> dict:
    _require_regular_file(path, "stage provenance")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Stage provenance is unreadable.") from exc
    if not isinstance(payload, dict) or payload.get("status") != "PASS":
        raise RuntimeError("Stage provenance does not report PASS.")
    return payload


def _assert_integrity_hashes(provenance: dict, expected: dict[str, Path]) -> None:
    integrity = provenance.get("integrity")
    if not isinstance(integrity, dict):
        raise RuntimeError("Stage provenance has no integrity mapping.")
    for key, path in expected.items():
        observed = integrity.get(key)
        actual = sha256_file(_require_regular_file(path, "stage input or output"))
        if not isinstance(observed, str) or observed.lower() != actual.lower():
            raise RuntimeError("Stage provenance integrity hash mismatch.")


def _load_mask(path: Path, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
    image = nib.load(str(_require_regular_file(path, "NIfTI mask")))
    if len(image.shape) != 3:
        raise RuntimeError("NIfTI mask is not three-dimensional.")
    if expected_shape is not None and tuple(image.shape) != tuple(expected_shape):
        raise RuntimeError("NIfTI mask shape mismatch.")
    data = np.asarray(image.dataobj)
    if not np.isfinite(data).all() or not np.isin(np.unique(data), (0, 1)).all():
        raise RuntimeError("NIfTI mask is not finite and binary.")
    if int(np.count_nonzero(data)) == 0:
        raise RuntimeError("NIfTI mask is empty.")
    return data


def _check_affine(left: np.ndarray, right: np.ndarray, label: str) -> None:
    if not np.allclose(left, right, atol=1e-5, rtol=0):
        raise RuntimeError(f"{label} affine mismatch.")


def validate_stage_outputs(
    stage_name: str,
    repo: Path,
    source_path: Path,
    sample_root: Path,
) -> None:
    """Independently verify canonical artifacts and stage provenance."""
    if stage_name not in STAGE_ARTIFACTS:
        raise ValueError("Unknown pipeline stage.")
    repo = Path(repo).resolve()
    source_path = _require_regular_file(Path(source_path), "native source MRI")
    sample_root = Path(sample_root)

    artifact_paths = {}
    for relative in STAGE_ARTIFACTS[stage_name]:
        path = sample_root / relative
        artifact_paths[relative] = _require_regular_file(path, "stage artifact")
        if path.stat().st_size <= 0:
            raise RuntimeError("Stage artifact is empty.")

    ref_image = repo / FIXED_REFERENCE_IMAGE
    ref_mask = repo / FIXED_REFERENCE_MASK
    checkpoint = repo / MEDICALNET_CHECKPOINT

    if stage_name == "synthstrip":
        stripped_path = sample_root / "synthstrip/stripped.nii.gz"
        mask_path = sample_root / "synthstrip/brain_mask.nii.gz"
        source_img = nib.load(str(source_path))
        stripped_img = nib.load(stripped_path)
        mask_img = nib.load(str(mask_path))
        if len(source_img.shape) != 3:
            raise RuntimeError("Native source MRI is not three-dimensional.")
        if tuple(stripped_img.shape) != tuple(source_img.shape):
            raise RuntimeError("SynthStrip image shape differs from source.")
        if tuple(mask_img.shape) != tuple(source_img.shape):
            raise RuntimeError("SynthStrip mask shape differs from source.")
        _check_affine(stripped_img.affine, source_img.affine, "SynthStrip image")
        _check_affine(mask_img.affine, source_img.affine, "SynthStrip mask")
        _load_mask(mask_path, tuple(source_img.shape))
        return

    if stage_name == "pca_r04":
        provenance_path = sample_root / "pca_r04/pca_r04_provenance.json"
        provenance = _read_pass_provenance(provenance_path)
        transform_path = sample_root / "pca_r04/r04_subject_to_fixed_ras.npy"
        _assert_integrity_hashes(
            provenance,
            {
                "subject_image_sha256": sample_root / "synthstrip/stripped.nii.gz",
                "subject_mask_sha256": sample_root / "synthstrip/brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "fixed_reference_mask_sha256": ref_mask,
                "transform_sha256": transform_path,
            },
        )
        transform = np.load(transform_path, allow_pickle=False)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise RuntimeError("R04 transform is not a finite 4x4 matrix.")
        rotation = np.asarray(transform[:3, :3], dtype=np.float64)
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
            raise RuntimeError("R04 rotation is not orthogonal.")
        determinant = float(np.linalg.det(rotation))
        if not math.isclose(determinant, 1.0, abs_tol=1e-5, rel_tol=0):
            raise RuntimeError("R04 rotation determinant is not +1.")
        r04 = provenance.get("r04", {})
        if (
            r04.get("transform_direction")
            != "subject_physical_RAS_to_fixed_physical_RAS"
            or r04.get("no_reflection") is not True
        ):
            raise RuntimeError("R04 provenance convention mismatch.")
        if not np.allclose(
            np.asarray(r04.get("transform_matrix"), dtype=np.float64),
            transform,
            atol=1e-10,
            rtol=0,
        ):
            raise RuntimeError("R04 transform differs from provenance.")
        return

    if stage_name == "resample":
        provenance_path = sample_root / "resample/resampling_provenance.json"
        intensity_path = sample_root / "resample/resampled_intensity.nii.gz"
        mask_path = sample_root / "resample/resampled_brain_mask.nii.gz"
        transform_path = sample_root / "pca_r04/r04_subject_to_fixed_ras.npy"
        provenance = _read_pass_provenance(provenance_path)
        _assert_integrity_hashes(
            provenance,
            {
                "source_image_sha256": source_path,
                "subject_mask_sha256": sample_root / "synthstrip/brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "fixed_reference_mask_sha256": ref_mask,
                "transform_sha256": transform_path,
                "resampled_intensity_sha256": intensity_path,
                "resampled_mask_sha256": mask_path,
            },
        )
        reference_img = nib.load(str(_require_regular_file(ref_image, "fixed MNI reference")))
        intensity_img = nib.load(str(intensity_path))
        mask_img = nib.load(str(mask_path))
        if tuple(reference_img.shape) != EXPECTED_FIXED_SHAPE:
            raise RuntimeError("Fixed reference shape is not the validated geometry.")
        if tuple(intensity_img.shape) != EXPECTED_FIXED_SHAPE or tuple(mask_img.shape) != EXPECTED_FIXED_SHAPE:
            raise RuntimeError("Resampled output shape mismatch.")
        _check_affine(intensity_img.affine, reference_img.affine, "Resampled intensity")
        _check_affine(mask_img.affine, reference_img.affine, "Resampled mask")
        if intensity_img.get_data_dtype() != np.dtype("float32"):
            raise RuntimeError("Resampled intensity datatype is not float32.")
        if mask_img.get_data_dtype() != np.dtype("uint8"):
            raise RuntimeError("Resampled mask datatype is not uint8.")
        intensity = np.asarray(intensity_img.dataobj, dtype=np.float32)
        if not np.isfinite(intensity).all():
            raise RuntimeError("Resampled intensity contains non-finite values.")
        _load_mask(mask_path, EXPECTED_FIXED_SHAPE)
        return

    if stage_name == "zscore_crop":
        provenance_path = sample_root / "zscore_crop/zscore_crop_provenance.json"
        volume_path = sample_root / "zscore_crop/preprocessed.nii.gz"
        mask_path = sample_root / "zscore_crop/cropped_brain_mask.nii.gz"
        provenance = _read_pass_provenance(provenance_path)
        _assert_integrity_hashes(
            provenance,
            {
                "input_resampled_intensity_sha256": sample_root / "resample/resampled_intensity.nii.gz",
                "input_resampled_mask_sha256": sample_root / "resample/resampled_brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "preprocessed_volume_sha256": volume_path,
                "cropped_mask_sha256": mask_path,
            },
        )
        volume_img = nib.load(str(volume_path))
        mask_img = nib.load(str(mask_path))
        if tuple(volume_img.shape) != EXPECTED_CROP_SHAPE or tuple(mask_img.shape) != EXPECTED_CROP_SHAPE:
            raise RuntimeError("Fixed Crop v2 output shape mismatch.")
        if volume_img.get_data_dtype() != np.dtype("float32"):
            raise RuntimeError("Cropped volume datatype is not float32.")
        if mask_img.get_data_dtype() != np.dtype("uint8"):
            raise RuntimeError("Cropped mask datatype is not uint8.")
        reference_img = nib.load(str(_require_regular_file(ref_image, "fixed MNI reference")))
        expected_affine = np.asarray(reference_img.affine, dtype=np.float64).copy()
        start = np.asarray(EXPECTED_CROP_START, dtype=np.float64)
        expected_affine[:3, 3] = expected_affine[:3, :3] @ start + expected_affine[:3, 3]
        _check_affine(volume_img.affine, expected_affine, "Cropped volume")
        _check_affine(mask_img.affine, expected_affine, "Cropped mask")
        volume = np.asarray(volume_img.dataobj, dtype=np.float32)
        mask = _load_mask(mask_path, EXPECTED_CROP_SHAPE)
        if not np.isfinite(volume).all() or np.any(volume[mask == 0] != 0):
            raise RuntimeError("Cropped volume is non-finite or has nonzero background.")
        crop = provenance.get("crop", {})
        if (
            crop.get("name") != "Fixed Crop v2"
            or crop.get("start") != list(EXPECTED_CROP_START)
            or crop.get("stop_exclusive") != [179, 217, 175]
            or crop.get("shape") != list(EXPECTED_CROP_SHAPE)
        ):
            raise RuntimeError("Crop provenance does not match Fixed Crop v2.")
        return

    if stage_name == "medicalnet":
        provenance_path = sample_root / "medicalnet/medicalnet_provenance.json"
        embedding_path = sample_root / "medicalnet/embedding.npy"
        provenance = _read_pass_provenance(provenance_path)
        integrity = provenance.get("integrity", {})
        input_metadata = provenance.get("input", {})

        expected_input_hashes = {
            "sha256_volume": (
                sample_root / "zscore_crop/preprocessed.nii.gz"
            ),
            "sha256_mask": (
                sample_root / "zscore_crop/cropped_brain_mask.nii.gz"
            ),
            "sha256_preprocessing_provenance": (
                sample_root / "zscore_crop/zscore_crop_provenance.json"
            ),
        }

        for key, path in expected_input_hashes.items():
            actual_path = _require_regular_file(
                path, f"MedicalNet input: {key}"
            )
            recorded_hash = input_metadata.get(key)
            actual_hash = sha256_file(actual_path)

            if (
                not isinstance(recorded_hash, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", recorded_hash) is None
                or recorded_hash.lower() != actual_hash.lower()
            ):
                raise RuntimeError(
                    f"MedicalNet input provenance mismatch: {key}."
                )
        if integrity.get("checkpoint_sha256") != sha256_file(
            _require_regular_file(checkpoint, "MedicalNet checkpoint")
        ):
            raise RuntimeError("MedicalNet checkpoint provenance mismatch.")
        if integrity.get("embedding_sha256") != sha256_file(embedding_path):
            raise RuntimeError("MedicalNet embedding provenance mismatch.")
        model = provenance.get("model", {})
        if model.get("checkpoint_sha256") != integrity.get("checkpoint_sha256"):
            raise RuntimeError("MedicalNet model checkpoint metadata mismatch.")
        inference = provenance.get("inference", {})
        if (
            inference.get("embedding_dimension") != EXPECTED_EMBEDDING_DIM
            or inference.get("precision") != "float32"
            or inference.get("batch_size") != 1
            or inference.get("inference_mode") is not True
        ):
            raise RuntimeError("MedicalNet inference provenance mismatch.")
        embedding = np.load(embedding_path, allow_pickle=False)
        if (
            embedding.shape != (EXPECTED_EMBEDDING_DIM,)
            or embedding.dtype != np.dtype("float32")
            or not np.isfinite(embedding).all()
            or float(np.linalg.norm(embedding)) <= 0
        ):
            raise RuntimeError("MedicalNet embedding is invalid.")
        return

    raise ValueError("Unknown pipeline stage.")


def build_stage_command(
    stage_name: str,
    repo: Path,
    source_path: Path,
    sample_root: Path,
) -> list[str]:
    """Build explicit CLI arguments; Resample always receives native source MRI."""
    if stage_name not in STAGE_ORDER:
        raise ValueError("Unknown pipeline stage.")
    repo = Path(repo).resolve()
    source_path = Path(source_path).resolve(strict=True)
    sample_root = Path(sample_root).resolve()
    ref_image = repo / FIXED_REFERENCE_IMAGE
    ref_mask = repo / FIXED_REFERENCE_MASK
    py = sys.executable

    if stage_name == "synthstrip":
        return [
            py, str(repo / "scripts/preprocessing/run_synthstrip.py"),
            "--input", str(source_path),
            "--output-dir", str(sample_root / "synthstrip"),
            "--timeout", "3600",
        ]
    if stage_name == "pca_r04":
        return [
            py, str(repo / "scripts/preprocessing/pca_geometry.py"),
            "--subject-image", str(sample_root / "synthstrip/stripped.nii.gz"),
            "--subject-mask", str(sample_root / "synthstrip/brain_mask.nii.gz"),
            "--reference-image", str(ref_image),
            "--reference-mask", str(ref_mask),
            "--output-dir", str(sample_root / "pca_r04"),
        ]
    if stage_name == "resample":
        return [
            py, str(repo / "scripts/preprocessing/resample_mri.py"),
            "--source-image", str(source_path),
            "--subject-mask", str(sample_root / "synthstrip/brain_mask.nii.gz"),
            "--reference-image", str(ref_image),
            "--reference-mask", str(ref_mask),
            "--transform", str(sample_root / "pca_r04/r04_subject_to_fixed_ras.npy"),
            "--output-dir", str(sample_root / "resample"),
        ]
    if stage_name == "zscore_crop":
        return [
            py, str(repo / "scripts/preprocessing/zscore_crop_mri.py"),
            "--intensity", str(sample_root / "resample/resampled_intensity.nii.gz"),
            "--mask", str(sample_root / "resample/resampled_brain_mask.nii.gz"),
            "--reference-image", str(ref_image),
            "--output-dir", str(sample_root / "zscore_crop"),
        ]
    return [
        py, str(repo / "scripts/feature_extraction/extract_medicalnet_embeddings.py"),
        "--volume", str(sample_root / "zscore_crop/preprocessed.nii.gz"),
        "--mask", str(sample_root / "zscore_crop/cropped_brain_mask.nii.gz"),
        "--preprocessing-provenance", str(sample_root / "zscore_crop/zscore_crop_provenance.json"),
        "--output-dir", str(sample_root / "medicalnet"),
        "--device", "cuda",
    ]


def build_stage_input_hashes(
    stage_name: str,
    repo: Path,
    source_path: Path,
    sample_root: Path,
    expected_source_hash: str,
) -> dict[str, str]:
    """Hash every direct stage input while retaining the required native source hash."""
    repo = Path(repo).resolve()
    source_path = Path(source_path)
    sample_root = Path(sample_root)
    paths = {"source_image": source_path}
    ref_image = repo / FIXED_REFERENCE_IMAGE
    ref_mask = repo / FIXED_REFERENCE_MASK

    if stage_name == "synthstrip":
        pass
    elif stage_name == "pca_r04":
        paths.update({
            "synthstrip_stripped": sample_root / "synthstrip/stripped.nii.gz",
            "synthstrip_mask": sample_root / "synthstrip/brain_mask.nii.gz",
            "fixed_reference_image": ref_image,
            "fixed_reference_mask": ref_mask,
        })
    elif stage_name == "resample":
        paths.update({
            "synthstrip_mask": sample_root / "synthstrip/brain_mask.nii.gz",
            "fixed_reference_image": ref_image,
            "fixed_reference_mask": ref_mask,
            "r04_transform": sample_root / "pca_r04/r04_subject_to_fixed_ras.npy",
        })
    elif stage_name == "zscore_crop":
        paths.update({
            "resampled_intensity": sample_root / "resample/resampled_intensity.nii.gz",
            "resampled_mask": sample_root / "resample/resampled_brain_mask.nii.gz",
            "fixed_reference_image": ref_image,
        })
    elif stage_name == "medicalnet":
        paths.update({
            "preprocessed_volume": sample_root / "zscore_crop/preprocessed.nii.gz",
            "cropped_mask": sample_root / "zscore_crop/cropped_brain_mask.nii.gz",
            "preprocessing_provenance": sample_root / "zscore_crop/zscore_crop_provenance.json",
            "medicalnet_checkpoint": repo / MEDICALNET_CHECKPOINT,
        })
    else:
        raise ValueError("Unknown pipeline stage.")

    result = {key: sha256_file(_require_regular_file(path, "stage input")) for key, path in paths.items()}
    if result.get("source_image", "").lower() != str(expected_source_hash).lower():
        raise RuntimeError("Native source hash changed during batch processing.")
    return result


def _sanitize_child_text(
    text: str,
    repo: Path,
    source_path: Path,
    sample_root: Path,
) -> str:
    sanitized = str(text or "")
    for path, replacement in (
        (Path(source_path), "<NATIVE_MRI>"),
        (Path(sample_root), "<SUBJECT_OUTPUT>"),
        (Path(repo), "<REPOSITORY>"),
    ):
        variants = {str(path)}
        try:
            resolved = path.resolve()
            variants.add(str(resolved))
            variants.add(resolved.as_posix())
        except OSError:
            pass
        variants.add(path.as_posix())
        for variant in sorted(variants, key=len, reverse=True):
            if variant and variant != ".":
                sanitized = re.sub(
                    re.escape(variant),
                    replacement,
                    sanitized,
                    flags=re.IGNORECASE,
                )
    identifier_tokens = {
        Path(sample_root).name,
        Path(source_path).parent.name,
    }
    for token in sorted(identifier_tokens, key=len, reverse=True):
        if token and token not in {"volume", "batch"}:
            sanitized = re.sub(
                rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])",
                "<SUBJECT>",
                sanitized,
            )
    return "\n".join(sanitized.splitlines()[-20:])


def run_stage_process(
    stage_name: str,
    command: list[str],
    repo: Path,
    source_path: Path,
    sample_root: Path,
    *,
    timeout_seconds: float | None = None,
) -> None:
    """Run one stage in its own process tree; never stream participant output."""
    if stage_name not in STAGE_TIMEOUT_SECONDS:
        raise ValueError("Unknown pipeline stage.")
    timeout = (
        STAGE_TIMEOUT_SECONDS[stage_name]
        if timeout_seconds is None
        else timeout_seconds
    )
    try:
        result = run_process_tree(
            command,
            cwd=repo,
            timeout=timeout,
        )
    except ProcessTimeoutError as exc:
        combined = (exc.stderr or "") + "\n" + (exc.stdout or "")
        tail = _sanitize_child_text(combined, repo, source_path, sample_root)
        message = f"Stage '{stage_name}' exceeded its timeout ({timeout:g}s)."
        if tail.strip():
            message += f"\n{tail}"
        raise StageExecutionError(message) from exc
    if result.returncode != 0:
        combined = (result.stderr or "") + "\n" + (result.stdout or "")
        tail = _sanitize_child_text(combined, repo, source_path, sample_root)
        raise StageExecutionError(
            f"Stage '{stage_name}' failed with exit code {result.returncode}.\n{tail}"
        )


def execute_candidate(
    *,
    repo: Path,
    source_path: Path,
    sample_root: Path,
    expected_source_hash: str,
    expected_config_hashes: dict[str, str],
    stage_runner: Callable = run_stage_process,
    stage_validator: Callable = validate_stage_outputs,
    checkpoint_committer: Callable = commit_stage_checkpoint,
) -> str:
    """Execute or resume one MRI sequentially; stop on the first unsafe condition."""
    repo = Path(repo).resolve()
    source_input = Path(source_path)
    sample_input = Path(sample_root)
    if source_input.is_symlink() or sample_input.is_symlink():
        raise RuntimeError("A source or output path is a symbolic link.")
    if _has_symlink_ancestor(source_input.parent):
        raise RuntimeError("Native source path has a symbolic-link ancestor.")
    if _has_symlink_ancestor(sample_input.parent):
        raise RuntimeError("Output path has a symbolic-link ancestor.")
    source_path = _require_regular_file(source_input.resolve(strict=True), "native source MRI")
    sample_root = Path(os.path.abspath(str(sample_input)))
    if (
        not isinstance(expected_config_hashes, dict)
        or set(expected_config_hashes) != set(STAGE_ARTIFACTS)
        or any(
            not isinstance(value, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None
            for value in expected_config_hashes.values()
        )
    ):
        raise RuntimeError("Stage configuration fingerprints are incomplete or invalid.")
    if sha256_file(source_path).lower() != str(expected_source_hash).lower():
        raise RuntimeError("Native source MRI does not match the approved manifest hash.")

    decision = inspect_stage_resume_state(
        sample_root, expected_source_hash, expected_config_hashes
    )
    state = decision.get("state")
    if state == "COMPLETE_VERIFIED":
        return state
    if state == "INCOMPLETE_BLOCKED":
        raise RuntimeError("Existing output state is incomplete or unsafe; refusing execution.")
    next_stage = decision.get("resume_stage")
    if next_stage not in STAGE_ORDER:
        raise RuntimeError("Resume decision has no valid next stage.")

    start_index = STAGE_ORDER.index(next_stage)
    for stage_name in STAGE_ORDER[start_index:]:
        stage_dir = sample_root / STAGE_OUTPUT_DIRS[stage_name]
        if stage_dir.exists() or stage_dir.is_symlink():
            raise RuntimeError("Next stage output directory already exists; refusing overwrite.")
        if stage_name in {"synthstrip", "resample"}:
            if sha256_file(source_path).lower() != str(expected_source_hash).lower():
                raise RuntimeError("Native source MRI changed during execution.")
        # The MedicalNet child process performs its own free-VRAM check before
        # loading weights; the parent deliberately does not initialize CUDA.
        command = build_stage_command(stage_name, repo, source_path, sample_root)
        input_hashes = build_stage_input_hashes(
            stage_name, repo, source_path, sample_root, expected_source_hash
        )
        stage_runner(stage_name, command, repo, source_path, sample_root)
        stage_validator(stage_name, repo, source_path, sample_root)
        checkpoint_committer(
            sample_root=sample_root,
            expected_source_hash=expected_source_hash,
            stage_name=stage_name,
            input_hashes=input_hashes,
            config_sha256=expected_config_hashes[stage_name],
            expected_config_hashes=expected_config_hashes,
        )

    final_decision = inspect_stage_resume_state(
        sample_root, expected_source_hash, expected_config_hashes
    )
    if final_decision.get("state") != "COMPLETE_VERIFIED":
        raise RuntimeError("All stages returned, but the final checkpoint is not verified.")
    return "COMPLETE_VERIFIED"


def normalize_batch_candidates(candidate_records: list[dict]) -> list[dict[str, str]]:
    """Validate candidate identifiers/hashes and reject duplicates."""
    if not isinstance(candidate_records, list):
        raise RuntimeError("Batch candidates must be a list of records.")
    normalized = []
    seen_ids = set()
    seen_hashes = set()
    for record in candidate_records:
        if not isinstance(record, dict):
            raise RuntimeError("Batch candidate record is invalid.")
        image_id = record.get("image_id")
        source_hash = record.get("source_hash", record.get("output_sha256"))
        if (
            not isinstance(image_id, str)
            or re.fullmatch(r"[A-Za-z0-9_-]+", image_id) is None
        ):
            raise RuntimeError("Batch candidate identifier is invalid.")
        if (
            not isinstance(source_hash, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", source_hash) is None
        ):
            raise RuntimeError("Batch candidate source hash is invalid.")
        normalized_hash = source_hash.lower()
        if image_id in seen_ids:
            raise RuntimeError("Duplicate batch candidate identifier detected.")
        if normalized_hash in seen_hashes:
            raise RuntimeError("Duplicate batch candidate source hash detected.")
        seen_ids.add(image_id)
        seen_hashes.add(normalized_hash)
        normalized.append({"image_id": image_id, "source_hash": normalized_hash})
    return normalized


def validate_batch_output_plan(
    candidate_records: list[dict],
    *,
    batch_root: Path,
    expected_config_hashes: dict[str, str],
) -> dict[str, int]:
    """Reject blocked/untracked output states before any candidate starts."""
    records = normalize_batch_candidates(candidate_records)
    batch_root = Path(batch_root)
    if _has_symlink_ancestor(batch_root):
        raise RuntimeError("Batch output root has a symbolic-link ancestor.")
    if batch_root.exists() or batch_root.is_symlink():
        if batch_root.is_symlink() or not batch_root.is_dir():
            raise RuntimeError("Batch output root is missing or unsafe.")
        candidate_ids = {record["image_id"] for record in records}
        for entry in batch_root.iterdir():
            if entry.name not in candidate_ids:
                raise RuntimeError(
                    "Unexpected output entry found in batch output root."
                )
            if entry.is_symlink() or not entry.is_dir():
                raise RuntimeError("Candidate output path is missing or unsafe.")
    counts: dict[str, int] = {}
    for record in records:
        sample_root = batch_root / record["image_id"]
        decision = inspect_stage_resume_state(
            sample_root,
            record["source_hash"],
            expected_config_hashes,
        )
        state = decision.get("state")
        if state not in {
            "NEW",
            "COMPLETE_VERIFIED",
            "RESUME_FROM_SYNTHSTRIP",
            "RESUME_FROM_PCA_R04",
            "RESUME_FROM_RESAMPLE",
            "RESUME_FROM_ZSCORE_CROP",
            "RESUME_FROM_MEDICALNET",
        }:
            raise RuntimeError(
                "Candidate output state is incomplete or unsafe."
            )
        counts[state] = counts.get(state, 0) + 1
    return counts


def execute_batch(
    candidate_records: list[dict],
    *,
    repo: Path,
    nifti_root: Path,
    batch_root: Path,
    expected_config_hashes: dict[str, str],
    stage_runner: Callable = run_stage_process,
    stage_validator: Callable = validate_stage_outputs,
    checkpoint_committer: Callable = commit_stage_checkpoint,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    """Process verified candidates strictly sequentially.

    A per-candidate stage failure is recorded as an aggregate failure count;
    no identifiers or paths are included. The candidate's verified checkpoints
    or explicitly blocked partial state remain on disk for safe resume. The
    loop continues with the next candidate so one failed candidate does not
    prevent later candidates from being attempted or recorded safely.
    """
    records = normalize_batch_candidates(candidate_records)
    validate_batch_output_plan(
        records,
        batch_root=batch_root,
        expected_config_hashes=expected_config_hashes,
    )
    total = len(records)
    completed = 0
    failed = 0
    failure_types: dict[str, int] = {}
    repo = Path(repo)
    nifti_root = Path(nifti_root)
    batch_root = Path(batch_root)

    for index, record in enumerate(records, start=1):
        image_id = record["image_id"]
        source_path = nifti_root / image_id / "volume.nii.gz"
        sample_root = batch_root / image_id
        try:
            state = execute_candidate(
                repo=repo,
                source_path=source_path,
                sample_root=sample_root,
                expected_source_hash=record["source_hash"],
                expected_config_hashes=expected_config_hashes,
                stage_runner=stage_runner,
                stage_validator=stage_validator,
                checkpoint_committer=checkpoint_committer,
            )
        except KeyboardInterrupt:
            if progress_callback is not None:
                progress_callback(index, total, "INTERRUPTED")
            raise
        except Exception as exc:
            failed += 1
            name = type(exc).__name__
            failure_types[name] = failure_types.get(name, 0) + 1
            if progress_callback is not None:
                progress_callback(index, total, "FAILED")
        else:
            completed += 1
            if progress_callback is not None:
                progress_callback(index, total, str(state))

    return {
        "total": total,
        "completed": completed,
        "failed": failed,
        "failure_types": failure_types,
    }
