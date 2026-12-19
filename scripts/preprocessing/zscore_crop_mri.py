#!/usr/bin/env python3
"""Single-MRI BATCH-03 mask-based Z-score and Fixed Crop v2 only.

Extracted from original_colab_notebook.ipynb BATCH_PREPROCESS_ONE.
Does not rerun SynthStrip, PCA, or resampling.
Does not run MedicalNet or batch processing.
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


FIXED_SHAPE = (193, 229, 197)
CROP_START = (14, 12, 0)
CROP_STOP = (179, 217, 175)
CROP_SHAPE = tuple(
    stop - start for start, stop in zip(CROP_START, CROP_STOP)
)

assert CROP_SHAPE == (165, 205, 175)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_nifti(
    data: np.ndarray,
    reference: nib.spatialimages.SpatialImage,
    affine: np.ndarray,
    path: Path,
    dtype: np.dtype,
) -> None:
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_data_shape(data.shape)

    image = nib.Nifti1Image(data, affine, header=header)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]

    local_root = Path(
        os.environ.get("LOCALAPPDATA", str(Path.home()))
    ) / "BTL_Neuroscience" / "adni_mri"

    input_dir = local_root / "pilot_resample_01"

    parser = argparse.ArgumentParser(
        description="Single-MRI BATCH-03 Z-score and Fixed Crop v2 only."
    )

    parser.add_argument(
        "--intensity",
        type=Path,
        default=input_dir / "resampled_intensity.nii.gz",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=input_dir / "resampled_brain_mask.nii.gz",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=(
            repo_root
            / "data"
            / "reference"
            / "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=local_root / "pilot_zscore_crop_01",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    intensity_path = args.intensity
    mask_path = args.mask
    reference_path = args.reference_image
    output_dir = args.output_dir

    # Never overwrite an existing output directory.
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            "Output directory already exists. No overwrite performed."
        )

    for label, path in (
        ("Resampled intensity", intensity_path),
        ("Resampled mask", mask_path),
        ("Fixed reference image", reference_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{label} is missing or is not a file."
            )

    intensity_img = nib.load(str(intensity_path))
    mask_img = nib.load(str(mask_path))
    reference_img = nib.load(str(reference_path))

    # --------------------------------------------------------
    # 1. Input and geometry validation
    # --------------------------------------------------------

    assert tuple(intensity_img.shape) == FIXED_SHAPE
    assert tuple(mask_img.shape) == FIXED_SHAPE
    assert tuple(reference_img.shape) == FIXED_SHAPE

    assert np.allclose(
        intensity_img.affine,
        reference_img.affine,
        atol=1e-5,
        rtol=0,
    )

    assert np.allclose(
        mask_img.affine,
        reference_img.affine,
        atol=1e-5,
        rtol=0,
    )

    assert intensity_img.get_data_dtype() == np.dtype("float32")
    assert mask_img.get_data_dtype() == np.dtype("uint8")

    resampled_intensity = np.asarray(
        intensity_img.dataobj,
        dtype=np.float32,
    )

    raw_mask = np.asarray(mask_img.dataobj)
    assert set(np.unique(raw_mask).tolist()).issubset({0, 1})

    resampled_mask = raw_mask > 0

    assert np.isfinite(resampled_intensity).all()
    assert int(resampled_mask.sum()) > 1000

    # --------------------------------------------------------
    # 2. Exact BATCH-03 per-volume mask-based Z-score
    # --------------------------------------------------------

    brain_values = resampled_intensity[
        resampled_mask
    ].astype(np.float64)

    z_mean = float(brain_values.mean())
    z_std = float(brain_values.std(ddof=0))

    assert np.isfinite(z_mean)
    assert np.isfinite(z_std)
    assert z_std > 1e-6

    z_volume = np.zeros(
        FIXED_SHAPE,
        dtype=np.float32,
    )

    z_volume[resampled_mask] = (
        (
            resampled_intensity[resampled_mask]
            - z_mean
        ) / z_std
    ).astype(np.float32)

    assert np.isfinite(z_volume).all()
    assert np.all(z_volume[~resampled_mask] == 0)

    # --------------------------------------------------------
    # 3. Exact BATCH-03 Fixed Crop v2
    # --------------------------------------------------------

    crop_slice = (
        slice(CROP_START[0], CROP_STOP[0]),
        slice(CROP_START[1], CROP_STOP[1]),
        slice(CROP_START[2], CROP_STOP[2]),
    )

    cropped_volume = np.ascontiguousarray(
        z_volume[crop_slice],
        dtype=np.float32,
    )

    cropped_mask = np.ascontiguousarray(
        resampled_mask[crop_slice],
        dtype=np.uint8,
    )

    assert cropped_volume.shape == CROP_SHAPE
    assert cropped_mask.shape == CROP_SHAPE

    assert np.isfinite(cropped_volume).all()
    assert int(cropped_mask.sum()) > 0
    assert np.all(cropped_volume[cropped_mask == 0] == 0)

    # --------------------------------------------------------
    # 4. Exact BATCH_CROP_AFFINE convention
    # --------------------------------------------------------

    fixed_affine = np.asarray(
        reference_img.affine,
        dtype=np.float64,
    )

    crop_affine = fixed_affine.copy()

    start = np.asarray(
        CROP_START,
        dtype=np.float64,
    )

    crop_affine[:3, 3] = (
        fixed_affine[:3, :3] @ start
        + fixed_affine[:3, 3]
    )

    assert np.isfinite(crop_affine).all()

    # Notebook's post-Z-score diagnostics are computed on
    # cropped_volume[cropped_mask > 0].
    cropped_brain_values = cropped_volume[cropped_mask > 0]

    z_mean_after = float(cropped_brain_values.mean())
    z_std_after = float(cropped_brain_values.std(ddof=0))

    assert np.isfinite(z_mean_after)
    assert np.isfinite(z_std_after)

    # --------------------------------------------------------
    # 5. Create output only after all numerical checks pass
    # --------------------------------------------------------

    output_dir.mkdir(parents=True, exist_ok=False)

    volume_path = output_dir / "preprocessed.nii.gz"
    mask_output_path = output_dir / "cropped_brain_mask.nii.gz"
    provenance_path = output_dir / "zscore_crop_provenance.json"

    save_nifti(
        cropped_volume,
        reference_img,
        crop_affine,
        volume_path,
        np.dtype("float32"),
    )

    save_nifti(
        cropped_mask,
        reference_img,
        crop_affine,
        mask_output_path,
        np.dtype("uint8"),
    )

    # --------------------------------------------------------
    # 6. Provenance and integrity
    # --------------------------------------------------------

    provenance: dict[str, Any] = {
        "schema_version": "BATCH03_ZSCORE_FIXED_CROP_SINGLE_MRI_V1",
        "status": "PASS",
        "source_convention": "original_colab_notebook_CELL_BATCH_03",
        "normalization": {
            "method": "per-volume Z-score",
            "scope": "resampled_subject_mask_only",
            "statistics_dtype": "float64",
            "ddof": 0,
            "background_value": 0.0,
        },
        "zscore_metrics": {
            "mean_before": z_mean,
            "std_before": z_std,
            "mean_after_crop_inside_mask": z_mean_after,
            "std_after_crop_inside_mask": z_std_after,
        },
        "crop": {
            "name": "Fixed Crop v2",
            "start": list(CROP_START),
            "stop_exclusive": list(CROP_STOP),
            "shape": list(CROP_SHAPE),
            "affine": crop_affine.tolist(),
        },
        "scope": {
            "zscore_performed": True,
            "crop_performed": True,
            "medicalnet_inference_performed": False,
            "participant_identifiers_written": False,
        },
        "integrity": {
            "input_resampled_intensity_sha256": sha256_file(intensity_path),
            "input_resampled_mask_sha256": sha256_file(mask_path),
            "fixed_reference_image_sha256": sha256_file(reference_path),
            "preprocessed_volume_sha256": sha256_file(volume_path),
            "cropped_mask_sha256": sha256_file(mask_output_path),
        },
    }

    with provenance_path.open("w", encoding="utf-8") as stream:
        json.dump(
            provenance,
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")

    print("Input MNI geometry: PASS")
    print("Mask-based Z-score: PASS")
    print("Z-score ddof: 0")
    print("Background remains zero: PASS")
    print("Fixed Crop v2: PASS")
    print("Cropped shape:", cropped_volume.shape)
    print("Crop affine: PASS")
    print("Output volume datatype: float32")
    print("Output mask datatype: uint8")
    print("Post-crop brain mean:", f"{z_mean_after:.8f}")
    print("Post-crop brain std:", f"{z_std_after:.8f}")
    print("Output files: 2 NIfTI + provenance")
    print("MedicalNet inference performed: NO")
    print("Participant identifiers printed: NO")
    print("Z-SCORE + FIXED CROP SINGLE-MRI STATUS: PASS")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "Z-SCORE + CROP STATUS: FAIL",
            type(exc).__name__,
        )
        raise SystemExit(2)