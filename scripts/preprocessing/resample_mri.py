
#!/usr/bin/env python3
"""Single-MRI resampling stage extracted from original notebook CELL BATCH-03.

Uses:
- Native source MRI for intensity data.
- SynthStrip brain mask for mask resampling.
- Previously verified subject-to-fixed physical-RAS transform.

Stops after resampling. No Z-score, crop, or MedicalNet inference.
No participant identifiers or absolute input paths are logged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


FIXED_SHAPE = (193, 229, 197)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_3d(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"{label} missing.")
    img = nib.load(str(path))
    if len(img.shape) != 3:
        raise ValueError(f"{label} must be 3D.")
    return img


def make_nifti(data, reference, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_data_shape(data.shape)

    image = nib.Nifti1Image(
        data,
        reference.affine,
        header=header,
    )

    image.set_qform(reference.affine, code=1)
    image.set_sform(reference.affine, code=1)

    return image


def parse_args():
    root = Path(__file__).resolve().parents[2]

    local = Path(
        os.environ.get(
            "LOCALAPPDATA",
            Path.home() / "AppData" / "Local",
        )
    )

    runtime = local / "BTL_Neuroscience" / "adni_mri"
    reference = root / "data" / "reference"

    parser = argparse.ArgumentParser(
        description="Single-MRI BATCH-03 resampling only."
    )

    parser.add_argument(
        "--source-image",
        type=Path,
        required=True,
        help="Original native volume.nii.gz, NOT stripped.nii.gz.",
    )

    parser.add_argument(
        "--subject-mask",
        type=Path,
        default=runtime / "pilot_output_01" / "brain_mask.nii.gz",
    )

    parser.add_argument(
        "--reference-image",
        type=Path,
        default=reference /
        "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
    )

    parser.add_argument(
        "--reference-mask",
        type=Path,
        default=reference /
        "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
    )

    parser.add_argument(
        "--transform",
        type=Path,
        default=runtime / "pilot_pca_r04_01" /
        "r04_subject_to_fixed_ras.npy",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=runtime / "pilot_resample_01",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        # --------------------------------------------------
        # 1. LOAD INPUTS
        # --------------------------------------------------

        source_img = load_3d(
            args.source_image, "Native source MRI"
        )

        mask_img = load_3d(
            args.subject_mask, "SynthStrip brain mask"
        )

        fixed_img = load_3d(
            args.reference_image, "Fixed MNI reference"
        )

        fixed_mask_img = load_3d(
            args.reference_mask, "Fixed MNI mask"
        )

        if tuple(source_img.shape) != tuple(mask_img.shape):
            raise ValueError("Source and subject mask shapes differ.")

        if not np.allclose(
            source_img.affine,
            mask_img.affine,
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Source and mask affines differ.")

        if tuple(fixed_img.shape) != FIXED_SHAPE:
            raise ValueError("Unexpected fixed reference shape.")

        if tuple(fixed_mask_img.shape) != FIXED_SHAPE:
            raise ValueError("Unexpected fixed mask shape.")

        if not np.allclose(
            fixed_img.affine,
            fixed_mask_img.affine,
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Fixed reference and mask affines differ.")

        # --------------------------------------------------
        # 2. LOAD DATA
        # --------------------------------------------------

        source_data = np.asarray(
            source_img.dataobj,
            dtype=np.float32,
        )

        subject_mask = (
            np.asanyarray(mask_img.dataobj) > 0
        )

        fixed_mask = (
            np.asanyarray(fixed_mask_img.dataobj) > 0
        )

        if not np.isfinite(source_data).all():
            raise ValueError("Source MRI has non-finite values.")

        if int(subject_mask.sum()) <= 1000:
            raise ValueError("Subject mask is too small.")

        if not fixed_mask.any():
            raise ValueError("Fixed mask is empty.")

        # --------------------------------------------------
        # 3. LOAD VERIFIED R04 TRANSFORM
        # --------------------------------------------------

        transform = np.load(
            args.transform,
            allow_pickle=False,
        )

        if transform.shape != (4, 4):
            raise ValueError("R04 transform must be 4x4.")

        if not np.isfinite(transform).all():
            raise ValueError("R04 transform contains non-finite values.")

        rotation = transform[:3, :3]

        det_rotation = float(np.linalg.det(rotation))

        if abs(det_rotation - 1.0) >= 1e-5:
            raise ValueError("R04 rotation determinant is invalid.")

        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-6,
        ):
            raise ValueError("R04 rotation is not orthogonal.")

        if not np.allclose(
            transform[3],
            [0, 0, 0, 1],
            atol=1e-10,
        ):
            raise ValueError("Invalid homogeneous transform.")

        # --------------------------------------------------
        # 4. EXACT BATCH-03 VOXEL TRANSFORM
        # --------------------------------------------------

        inverse_world_transform = np.linalg.inv(transform)

        voxel_transform = (
            np.linalg.inv(source_img.affine)
            @ inverse_world_transform
            @ fixed_img.affine
        )

        matrix = voxel_transform[:3, :3]
        offset = voxel_transform[:3, 3]

        # --------------------------------------------------
        # 5. INTENSITY RESAMPLING
        # Exact BATCH-03 settings.
        # --------------------------------------------------

        resampled_intensity = ndi.affine_transform(
            source_data,
            matrix=matrix,
            offset=offset,
            output_shape=FIXED_SHAPE,
            output=np.float32,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )

        # --------------------------------------------------
        # 6. MASK RESAMPLING
        # Exact BATCH-03 settings.
        # --------------------------------------------------

        resampled_mask = ndi.affine_transform(
            subject_mask.astype(np.uint8),
            matrix=matrix,
            offset=offset,
            output_shape=FIXED_SHAPE,
            output=np.uint8,
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ) > 0

        if not resampled_mask.any():
            raise ValueError("Resampled mask is empty.")

        if not np.isfinite(resampled_intensity).all():
            raise ValueError("Resampled MRI contains non-finite values.")

        # --------------------------------------------------
        # 7. GEOMETRY DIAGNOSTICS
        # Same calculations as BATCH-03.
        # No normalization or cropping.
        # --------------------------------------------------

        intersection = int(
            np.logical_and(
                resampled_mask,
                fixed_mask,
            ).sum()
        )

        subject_count = int(resampled_mask.sum())
        template_count = int(fixed_mask.sum())

        dice = (
            2.0 * intersection /
            (subject_count + template_count)
        )

        subject_coverage = intersection / subject_count
        template_coverage = intersection / template_count

        # --------------------------------------------------
        # 8. SAFETY CHECK BEFORE WRITING
        # --------------------------------------------------

        if args.output_dir.exists():
            raise FileExistsError(
                "Output directory already exists. "
                "No existing output was overwritten."
            )

        # --------------------------------------------------
        # 9. SAVE RESAMPLED NIFTI FILES
        # --------------------------------------------------

        args.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        intensity_path = (
            args.output_dir / "resampled_intensity.nii.gz"
        )

        mask_path = (
            args.output_dir / "resampled_brain_mask.nii.gz"
        )

        intensity_img = make_nifti(
            resampled_intensity,
            fixed_img,
            np.float32,
        )

        mask_img_out = make_nifti(
            resampled_mask.astype(np.uint8),
            fixed_img,
            np.uint8,
        )

        nib.save(intensity_img, str(intensity_path))
        nib.save(mask_img_out, str(mask_path))

        # --------------------------------------------------
        # 10. PROVENANCE
        # --------------------------------------------------

        provenance = {
            "schema_version": "BATCH03_RESAMPLING_SINGLE_MRI_V1",
            "status": "PASS",
            "source_convention": "original_colab_notebook_CELL_BATCH_03",
            "source_image_type": "native_T1w_original",
            "transform_direction": (
                "subject_physical_RAS_to_fixed_physical_RAS"
            ),
            "voxel_transform": "inverse(source_affine) @ inverse(R04) @ fixed_affine",
            "fixed_shape": list(FIXED_SHAPE),
            "intensity": {
                "interpolation": "linear",
                "order": 1,
                "mode": "constant",
                "cval": 0.0,
                "prefilter": False,
            },
            "mask": {
                "interpolation": "nearest",
                "order": 0,
                "mode": "constant",
                "cval": 0,
                "prefilter": False,
            },
            "r04": {
                "det_rotation": det_rotation,
                "no_reflection": True,
            },
            "geometry_metrics": {
                "dice": float(dice),
                "subject_coverage": float(subject_coverage),
                "template_coverage": float(template_coverage),
                "resampled_subject_mask_voxels": subject_count,
                "intersection_voxels": intersection,
            },
            "integrity": {
                "source_image_sha256": sha256_file(args.source_image),
                "subject_mask_sha256": sha256_file(args.subject_mask),
                "fixed_reference_image_sha256": sha256_file(args.reference_image),
                "fixed_reference_mask_sha256": sha256_file(args.reference_mask),
                "transform_sha256": sha256_file(args.transform),
                "resampled_intensity_sha256": sha256_file(intensity_path),
                "resampled_mask_sha256": sha256_file(mask_path),
            },
            "scope": {
                "resampling_performed": True,
                "zscore_performed": False,
                "crop_performed": False,
                "medicalnet_inference_performed": False,
                "participant_identifiers_written": False,
            },
        }

        provenance_path = (
            args.output_dir / "resampling_provenance.json"
        )

        provenance_tmp = (
            args.output_dir / ".resampling_provenance.json.tmp"
        )

        provenance_tmp.write_text(
            json.dumps(provenance, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        provenance_tmp.replace(provenance_path)

        print("R04 transform validation: PASS")
        print("Intensity resampling: PASS")
        print("Brain-mask resampling: PASS")
        print("Output geometry:", FIXED_SHAPE)
        print("Resampled mask voxel count:", subject_count)
        print("Dice:", f"{dice:.6f}")
        print("Subject coverage:", f"{subject_coverage:.6f}")
        print("Template coverage:", f"{template_coverage:.6f}")
        print("Output files: 2 NIfTI + provenance")
        print("Z-score performed: NO")
        print("Crop performed: NO")
        print("MedicalNet inference performed: NO")
        print("Participant identifiers printed: NO")
        print("RESAMPLING SINGLE-MRI STATUS: PASS")

        return 0

    except Exception as exc:
        print(
            f"RESAMPLING SINGLE-MRI STATUS: FAIL ({type(exc).__name__})",
            file=sys.stderr,
        )
        print(
            "Details withheld to avoid exposing input paths or identifiers.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
