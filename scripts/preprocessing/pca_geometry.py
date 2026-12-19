#!/usr/bin/env python3
"""Run the BATCH-03 PCA geometry and R04 transform check for one MRI.

This is a standalone extraction of the PCA/R04 conventions in the original
Colab notebook's CELL BATCH-03. It stops after generating the subject-to-fixed
physical-RAS transform; it does NOT resample, normalize, crop, or run MedicalNet.

No participant identifiers or absolute input paths are written to logs or the
provenance JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


EXPECTED_FIXED_SHAPE = (193, 229, 197)
EXPECTED_FIXED_EIGENVALUES = np.array(
    [1681.3054908, 1121.9101307, 971.7983211],
    dtype=np.float64,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pca_geometry(mask: np.ndarray, affine: np.ndarray) -> dict[str, Any]:
    """Exact BATCH-03 geometry convention (historical CELL 21)."""
    mask = np.asarray(mask, dtype=bool)
    voxel_coordinates = np.argwhere(mask).astype(np.float64)
    assert len(voxel_coordinates) > 3, "PCA mask has too few voxels."

    linear = np.asarray(affine[:3, :3], dtype=np.float64)
    translation = np.asarray(affine[:3, 3], dtype=np.float64)
    world_coordinates = voxel_coordinates @ linear.T + translation

    center_world = world_coordinates.mean(axis=0)
    centered = world_coordinates - center_world
    covariance = (centered.T @ centered) / (len(world_coordinates) - 1)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Historical pivot-positive sign convention from BATCH-03.
    for axis in range(3):
        pivot = np.argmax(np.abs(eigenvectors[:, axis]))
        if eigenvectors[pivot, axis] < 0:
            eigenvectors[:, axis] *= -1

    assert np.isfinite(center_world).all(), "PCA center is non-finite."
    assert np.isfinite(covariance).all(), "PCA covariance is non-finite."
    assert np.isfinite(eigenvalues).all(), "PCA eigenvalues are non-finite."
    assert np.isfinite(eigenvectors).all(), "PCA eigenvectors are non-finite."
    assert np.all(eigenvalues > 0), "PCA eigenvalues must be positive."
    assert np.all(np.diff(eigenvalues) < 0), (
        "PCA eigenvalues are not strictly descending; cannot apply the "
        "BATCH-03 convention without review."
    )
    assert np.allclose(eigenvectors.T @ eigenvectors, np.eye(3), atol=1e-8), (
        "PCA eigenvectors are not orthonormal."
    )

    return {
        "voxel_count": int(len(voxel_coordinates)),
        "center_world": center_world,
        "covariance": covariance,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
    }


def build_r04_transform(
    subject_mask: np.ndarray,
    subject_affine: np.ndarray,
    fixed_pca: dict[str, Any],
) -> dict[str, Any]:

    subject_pca = pca_geometry(
        subject_mask,
        subject_affine
    )

    fixed_axes = np.asarray(
        fixed_pca["eigenvectors"],
        dtype=np.float64
    ).copy()

    subject_axes = np.asarray(
        subject_pca["eigenvectors"],
        dtype=np.float64
    ).copy()

    fixed_basis_det = float(
        np.linalg.det(fixed_axes)
    )

    subject_basis_det_before = float(
        np.linalg.det(subject_axes)
    )

    assert abs(abs(fixed_basis_det) - 1.0) < 1e-5
    assert abs(abs(subject_basis_det_before) - 1.0) < 1e-5

    correction_axis = None

    # Exact BATCH-09 handedness policy.
    # Preserve component order and flip PC3 only when required.
    if fixed_basis_det * subject_basis_det_before < 0:

        subject_axes[:, 2] *= -1
        correction_axis = 2

    subject_basis_det_after = float(
        np.linalg.det(subject_axes)
    )

    assert fixed_basis_det * subject_basis_det_after > 0

    rotation = fixed_axes @ subject_axes.T

    determinant = float(
        np.linalg.det(rotation)
    )

    assert abs(determinant - 1.0) < 1e-5

    assert np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-6
    )

    translation = (
        fixed_pca["center_world"]
        - rotation @ subject_pca["center_world"]
    )

    transform = np.eye(4, dtype=np.float64)

    transform[:3, :3] = rotation
    transform[:3, 3] = translation

    assert np.allclose(
        transform[3],
        [0, 0, 0, 1]
    )

    # Store corrected axes for provenance.
    subject_pca["eigenvectors"] = subject_axes

    return {
        "transform": transform,
        "rotation": rotation,
        "translation": translation,
        "det_rotation": determinant,
        "subject_pca": subject_pca,

        "fixed_eigenvalues":
            fixed_pca["eigenvalues"].copy(),

        "subject_eigenvalues":
            subject_pca["eigenvalues"].copy(),

        "permutation": (0, 1, 2),
        "signs": (1, 1, 1),
        "candidate": "R04",

        "fixed_basis_det": fixed_basis_det,
        "subject_basis_det_before": subject_basis_det_before,
        "subject_basis_det_after": subject_basis_det_after,
        "handedness_correction_axis": correction_axis,
    }


def load_3d_nifti(path: Path, description: str):
    if not path.is_file():
        raise FileNotFoundError(f"{description} file not found.")
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"{description} must be a 3D NIfTI.")
    return image


def json_ready_pca(pca: dict[str, Any]) -> dict[str, Any]:
    return {
        "voxel_count": pca["voxel_count"],
        "center_world": pca["center_world"].tolist(),
        "covariance": pca["covariance"].tolist(),
        "eigenvalues": pca["eigenvalues"].tolist(),
        "eigenvectors": pca["eigenvectors"].tolist(),
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    default_pilot = local_app_data / "BTL_Neuroscience" / "adni_mri" / "pilot_output_01"
    default_reference = project_root / "data" / "reference"

    parser = argparse.ArgumentParser(
        description=(
            "Compute BATCH-03 physical-RAS PCA geometry and strict R04 transform "
            "for one SynthStrip output. No resampling is performed."
        )
    )
    parser.add_argument(
        "--subject-image",
        type=Path,
        default=default_pilot / "stripped.nii.gz",
        help="SynthStrip stripped.nii.gz (default: pilot_output_01).",
    )
    parser.add_argument(
        "--subject-mask",
        type=Path,
        default=default_pilot / "brain_mask.nii.gz",
        help="SynthStrip brain_mask.nii.gz (default: pilot_output_01).",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=default_reference / "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
        help="Expanded fixed MNI T1w reference.",
    )
    parser.add_argument(
        "--reference-mask",
        type=Path,
        default=default_reference / "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
        help="Expanded fixed MNI brain mask.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=local_app_data / "BTL_Neuroscience" / "adni_mri" / "pilot_pca_r04_01",
        help="New or empty output directory for transform and provenance.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        subject_img = load_3d_nifti(args.subject_image, "SynthStrip image")
        subject_mask_img = load_3d_nifti(args.subject_mask, "SynthStrip mask")
        fixed_img = load_3d_nifti(args.reference_image, "Fixed reference image")
        fixed_mask_img = load_3d_nifti(args.reference_mask, "Fixed reference mask")

        if tuple(subject_img.shape) != tuple(subject_mask_img.shape):
            raise ValueError("SynthStrip image and mask shapes differ.")
        if not np.allclose(subject_img.affine, subject_mask_img.affine, atol=1e-5, rtol=0):
            raise ValueError("SynthStrip image and mask affines differ.")

        if tuple(fixed_img.shape) != EXPECTED_FIXED_SHAPE:
            raise ValueError("Fixed reference image has unexpected shape.")
        if tuple(fixed_mask_img.shape) != EXPECTED_FIXED_SHAPE:
            raise ValueError("Fixed reference mask has unexpected shape.")
        if not np.allclose(fixed_img.affine, fixed_mask_img.affine, atol=1e-5, rtol=0):
            raise ValueError("Fixed reference image and mask affines differ.")
        fixed_affine = np.asarray(fixed_img.affine, dtype=np.float64)
        if "".join(nib.aff2axcodes(fixed_affine)) != "RAS":
            raise ValueError("Fixed reference affine is not RAS-oriented.")

        subject_data = np.asarray(subject_img.dataobj, dtype=np.float32)
        subject_mask = np.asanyarray(subject_mask_img.dataobj) > 0
        fixed_mask = np.asanyarray(fixed_mask_img.dataobj) > 0

        if not np.isfinite(subject_data).all():
            raise ValueError("SynthStrip image contains non-finite values.")
        if int(subject_mask.sum()) <= 1000:
            raise ValueError("SynthStrip mask contains 1000 or fewer nonzero voxels.")
        if not fixed_mask.any():
            raise ValueError("Fixed reference mask is empty.")

        fixed_pca = pca_geometry(fixed_mask, fixed_affine)
        relative_error = np.abs(
            (fixed_pca["eigenvalues"] - EXPECTED_FIXED_EIGENVALUES)
            / EXPECTED_FIXED_EIGENVALUES
        )
        if not np.all(relative_error <= 0.005):
            raise ValueError("Fixed-reference PCA does not match BATCH-03 tolerance (0.5%).")

        r04 = build_r04_transform(subject_mask, subject_mask_img.affine, fixed_pca)

        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise FileExistsError("Output directory is not empty; no files were overwritten.")

        transform_path = output_dir / "r04_subject_to_fixed_ras.npy"
        provenance_path = output_dir / "pca_r04_provenance.json"

        # Save transform atomically.
        temp_transform = output_dir / ".r04_subject_to_fixed_ras.npy.tmp"
        with temp_transform.open("wb") as stream:
            np.save(stream, r04["transform"], allow_pickle=False)
        temp_transform.replace(transform_path)

        provenance = {
            "schema_version": "BATCH03_PCA_R04_SINGLE_MRI_V1",
            "status": "PASS",
            "source_convention": "original_colab_notebook_CELL_BATCH_03",
            "geometry_method": "mask_voxel_centers_transformed_to_physical_RAS",
            "covariance_normalization": "n_voxels_minus_1",
            "eigenvalue_order": "descending",
            "eigenvector_sign_convention": "pivot_positive",
            "r04": {
                "candidate": "R04",
                "permutation": [0, 1, 2],
                "signs": [1, 1, 1],
                "pivot_positive_base_signs": [1, 1, 1],

                "effective_signs_after_handedness": (
                    [1, 1, -1]
                    if r04["handedness_correction_axis"] == 2
                    else [1, 1, 1]
                ),

                "handedness_correction_component": (
                    "PC3"
                    if r04["handedness_correction_axis"] == 2
                    else None
                ),

                "fixed_basis_det": r04["fixed_basis_det"],
                "subject_basis_det_before": r04["subject_basis_det_before"],
                "subject_basis_det_after": r04["subject_basis_det_after"],

                "det_rotation": r04["det_rotation"],
                "transform_direction": (
                    "subject_physical_RAS_to_fixed_physical_RAS"
                ),
                "transform_matrix": r04["transform"].tolist(),
                "no_reflection": True,
            },
            "fixed_reference": {
                "shape": list(fixed_img.shape),
                "axis_codes": list(nib.aff2axcodes(fixed_affine)),
                "eigenvalues": fixed_pca["eigenvalues"].tolist(),
                "expected_eigenvalues": EXPECTED_FIXED_EIGENVALUES.tolist(),
                "relative_error": relative_error.tolist(),
                "relative_error_tolerance": 0.005,
            },
            "subject": {
                "shape": list(subject_img.shape),
                "voxel_size_mm": [float(v) for v in subject_img.header.get_zooms()[:3]],
                "mask_voxel_count": int(subject_mask.sum()),
                "pca": json_ready_pca(r04["subject_pca"]),
            },
            "integrity": {
                "subject_image_sha256": sha256_file(args.subject_image),
                "subject_mask_sha256": sha256_file(args.subject_mask),
                "fixed_reference_image_sha256": sha256_file(args.reference_image),
                "fixed_reference_mask_sha256": sha256_file(args.reference_mask),
                "transform_sha256": sha256_file(transform_path),
            },
            "scope": {
                "synthstrip_rerun": False,
                "resampling_performed": False,
                "zscore_performed": False,
                "crop_performed": False,
                "medicalnet_inference_performed": False,
                "participant_identifiers_written": False,
            },
        }

        temp_json = output_dir / ".pca_r04_provenance.json.tmp"
        temp_json.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
        temp_json.replace(provenance_path)

        print("Fixed reference geometry: PASS")
        print("Fixed reference PCA tolerance: PASS")
        print("Subject PCA geometry: PASS")
        print("R04 determinant +1: PASS")
        print("R04 transform orthogonality: PASS")
        print("Transform direction: subject physical RAS -> fixed physical RAS")
        print("Subject shape:", tuple(subject_img.shape))
        print("Subject mask voxel count:", int(subject_mask.sum()))
        print("Subject PCA eigenvalues:", np.array2string(r04["subject_eigenvalues"], precision=6))
        print("R04 det(R):", f"{r04['det_rotation']:.12f}")
        print("Output files: r04_subject_to_fixed_ras.npy, pca_r04_provenance.json")
        print("Participant identifiers printed: NO")
        print("PCA R04 SINGLE-MRI STATUS: PASS")
        return 0

    except Exception as exc:  # Never echo input paths that may contain participant identifiers.
        print(f"PCA R04 SINGLE-MRI STATUS: FAIL ({type(exc).__name__})", file=sys.stderr)
        print("Details were withheld to avoid exposing input paths or participant identifiers.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
