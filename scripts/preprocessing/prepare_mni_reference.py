#!/usr/bin/env python3
"""Build the expanded MNI152NLin2009cSym reference grid used by the MRI pipeline.

This implementation follows the reference-expansion logic in the uploaded
original Colab notebook:
  - CELL 5: pinned MNI T1w identity and source geometry
  - CELL 6: pinned MNI brain-mask identity and source geometry
  - CELL 7: zero-pad four voxels on the negative-Z edge
  - CELL BATCH-02: explicit source/expanded geometry and qform/sform checks

The script does NOT download TemplateFlow assets. It expects the exact,
previously verified source files to be present locally. Existing output files
are validated and never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

nib: Any = None
np: Any = None
EXPECTED_SOURCE_AFFINE: Any = None
EXPECTED_EXPANDED_AFFINE: Any = None


def load_dependencies() -> None:
    """Load imaging dependencies only when an operation needs them."""
    global nib, np, EXPECTED_SOURCE_AFFINE, EXPECTED_EXPANDED_AFFINE
    try:
        import nibabel as nib_module
        import numpy as np_module
    except ModuleNotFoundError as exc:
        missing = exc.name or "required package"
        raise RuntimeError(
            f"Missing dependency: {missing}. Install project requirements before running this script."
        ) from exc
    nib = nib_module
    np = np_module
    EXPECTED_SOURCE_AFFINE = np.array(
        [
            [1.0, 0.0, 0.0, -96.0],
            [0.0, 1.0, 0.0, -132.0],
            [0.0, 0.0, 1.0, -78.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    EXPECTED_EXPANDED_AFFINE = EXPECTED_SOURCE_AFFINE.copy()
    EXPECTED_EXPANDED_AFFINE[:3, 3] -= (
        EXPECTED_EXPANDED_AFFINE[:3, 2] * PADDING_VOXELS
    )


# SHA256 values copied from original Colab CELL 7 (compressed .nii.gz files).
EXPECTED_T1W_SHA256 = (
    "317e112c49d086b971e4a26cba853b041"
    "ee210faf750a6fe02e04f15909b6b6b"
)
EXPECTED_MASK_SHA256 = (
    "6fdb662663d5c0a32ae88c51ef126a99"
    "de82200f29030a84333c5fcf944d7459"
)

EXPECTED_SOURCE_SHAPE = (193, 229, 193)
EXPECTED_EXPANDED_SHAPE = (193, 229, 197)
PADDING_VOXELS = 4

SOURCE_T1W_NAME = "MNI152NLin2009cSym_T1w.nii.gz"
SOURCE_MASK_NAME = "tpl-MNI152NLin2009cSym_res-1_desc-brain_mask.nii.gz"
OUTPUT_T1W_NAME = "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz"
OUTPUT_MASK_NAME = "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz"
PROVENANCE_NAME = "MNI152NLin2009cSym_expanded_zneg4.provenance.json"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ReferenceValidationError(RuntimeError):
    """Raised when a source or output reference fails a locked invariant."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_qform_sform(img: nib.spatialimages.SpatialImage, label: str) -> None:
    qform, qcode = img.get_qform(coded=True)
    sform, scode = img.get_sform(coded=True)
    if qform is None or int(qcode) <= 0:
        raise ReferenceValidationError(f"{label}: qform is missing or has code 0")
    if sform is None or int(scode) <= 0:
        raise ReferenceValidationError(f"{label}: sform is missing or has code 0")
    if not np.allclose(qform, sform, atol=1e-5, rtol=0):
        raise ReferenceValidationError(f"{label}: qform and sform do not match")


def _check_geometry(
    img: nib.spatialimages.SpatialImage,
    *,
    expected_shape: tuple[int, int, int],
    expected_affine: np.ndarray,
    label: str,
) -> None:
    if tuple(img.shape) != expected_shape:
        raise ReferenceValidationError(
            f"{label}: shape {tuple(img.shape)} != expected {expected_shape}"
        )

    affine = np.asarray(img.affine, dtype=np.float64)
    if not np.allclose(affine, expected_affine, atol=1e-5, rtol=0):
        raise ReferenceValidationError(f"{label}: affine does not match the locked affine")

    orientation = nib.aff2axcodes(affine)
    if orientation != ("R", "A", "S"):
        raise ReferenceValidationError(
            f"{label}: orientation {orientation} != ('R', 'A', 'S')"
        )

    spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    if not np.allclose(spacing, (1.0, 1.0, 1.0), atol=1e-5, rtol=0):
        raise ReferenceValidationError(f"{label}: voxel spacing is not 1 mm isotropic")

    _check_qform_sform(img, label)


def load_and_validate_source(path: Path, *, kind: str) -> tuple[nib.Nifti1Image, np.ndarray, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    expected_hash = EXPECTED_T1W_SHA256 if kind == "t1w" else EXPECTED_MASK_SHA256
    observed_hash = sha256_file(path)
    if observed_hash != expected_hash:
        raise ReferenceValidationError(
            f"{kind} source SHA256 mismatch: expected {expected_hash}, got {observed_hash}"
        )

    img = nib.load(str(path), mmap=True)
    _check_geometry(
        img,
        expected_shape=EXPECTED_SOURCE_SHAPE,
        expected_affine=EXPECTED_SOURCE_AFFINE,
        label=f"source {kind}",
    )

    data = np.asanyarray(img.dataobj)
    if kind == "t1w":
        if not np.isfinite(data).all():
            raise ReferenceValidationError("T1w source contains non-finite voxel values")
    else:
        values = np.unique(data)
        if not np.isin(values, (0, 1)).all():
            raise ReferenceValidationError("Brain-mask source is not binary (0/1)")
        if int(np.count_nonzero(data)) == 0:
            raise ReferenceValidationError("Brain-mask source contains no foreground voxels")

    return img, data, observed_hash


def make_expanded_image(
    data: np.ndarray,
    source_img: nib.Nifti1Image,
) -> nib.Nifti1Image:
    header = source_img.header.copy()
    header.set_data_shape(data.shape)
    header.set_data_dtype(data.dtype)

    expanded = nib.Nifti1Image(data, EXPECTED_EXPANDED_AFFINE, header=header)
    qcode = int(source_img.header["qform_code"]) or 1
    scode = int(source_img.header["sform_code"]) or 1
    expanded.set_qform(EXPECTED_EXPANDED_AFFINE, code=qcode)
    expanded.set_sform(EXPECTED_EXPANDED_AFFINE, code=scode)
    expanded.header.set_xyzt_units("mm")
    return expanded


def validate_expanded_file(
    path: Path,
    *,
    expected_data: np.ndarray,
    label: str,
    is_mask: bool,
) -> str:
    img = nib.load(str(path), mmap=True)
    _check_geometry(
        img,
        expected_shape=EXPECTED_EXPANDED_SHAPE,
        expected_affine=EXPECTED_EXPANDED_AFFINE,
        label=label,
    )
    observed_data = np.asanyarray(img.dataobj)
    if not np.array_equal(observed_data, expected_data):
        raise ReferenceValidationError(
            f"{label}: voxel data differs from exact negative-Z zero-padding result"
        )
    if np.count_nonzero(observed_data[:, :, :PADDING_VOXELS]) != 0:
        raise ReferenceValidationError(f"{label}: negative-Z padding is not all zero")
    if is_mask and not np.isin(np.unique(observed_data), (0, 1)).all():
        raise ReferenceValidationError(f"{label}: expanded mask is not binary")
    return sha256_file(path)


def save_nifti_without_overwrite(
    image: nib.Nifti1Image,
    destination: Path,
    *,
    expected_data: np.ndarray,
    label: str,
    is_mask: bool,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        print(f"Existing {label} found; validating without overwrite.")
        return validate_expanded_file(
            destination,
            expected_data=expected_data,
            label=label,
            is_mask=is_mask,
        )

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".nii.gz",
        dir=str(destination.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)

    try:
        nib.save(image, str(temp_path))
        # Verify the temporary file before publishing it.
        validate_expanded_file(
            temp_path,
            expected_data=expected_data,
            label=f"temporary {label}",
            is_mask=is_mask,
        )

        # Hard-link publication is atomic and fails rather than replacing an
        # output that may have appeared after the initial existence check.
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            print(f"{label} appeared during execution; validating existing file.")
        except OSError as exc:
            raise OSError(
                f"Cannot publish {label} without overwrite using an atomic hard link. "
                "Use a local filesystem that supports hard links, or publish manually "
                "after reviewing the temporary output."
            ) from exc

        return validate_expanded_file(
            destination,
            expected_data=expected_data,
            label=label,
            is_mask=is_mask,
        )
    finally:
        temp_path.unlink(missing_ok=True)


def write_json_without_overwrite(path: Path, record: dict[str, Any]) -> None:
    serialized = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != record:
            raise ReferenceValidationError(
                f"Existing provenance does not match this run; refusing to overwrite: {path}"
            )
        print("Existing provenance matches; no overwrite.")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp_path, path)
        except FileExistsError:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != record:
                raise ReferenceValidationError(
                    f"Provenance appeared during execution with different content: {path}"
                )
    finally:
        temp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the pinned MNI152NLin2009cSym T1w/mask sources and "
            "create the exact 4-voxel negative-Z expanded reference grid."
        )
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "reference",
        help="Directory containing the two verified source .nii.gz files (default: data/reference).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: same as --reference-dir).",
    )
    parser.add_argument(
        "--t1w-source",
        type=Path,
        default=None,
        help=f"Optional explicit T1w source path (default: --reference-dir/{SOURCE_T1W_NAME}).",
    )
    parser.add_argument(
        "--mask-source",
        type=Path,
        default=None,
        help=f"Optional explicit mask source path (default: --reference-dir/{SOURCE_MASK_NAME}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source hashes/geometry and print the output plan without writing files.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    load_dependencies()
    reference_dir = args.reference_dir.expanduser().resolve()
    output_dir = (args.output_dir or reference_dir).expanduser().resolve()
    t1w_source = (args.t1w_source or (reference_dir / SOURCE_T1W_NAME)).expanduser().resolve()
    mask_source = (args.mask_source or (reference_dir / SOURCE_MASK_NAME)).expanduser().resolve()

    print("=== MNI REFERENCE SOURCE VALIDATION ===")
    print(f"T1w source: {t1w_source}")
    print(f"Brain-mask source: {mask_source}")

    t1w_img, t1w_data, t1w_hash = load_and_validate_source(t1w_source, kind="t1w")
    mask_img, mask_data, mask_hash = load_and_validate_source(mask_source, kind="mask")

    if tuple(t1w_data.shape) != tuple(mask_data.shape):
        raise ReferenceValidationError("T1w and brain-mask source shapes differ")
    if not np.allclose(t1w_img.affine, mask_img.affine, atol=1e-5, rtol=0):
        raise ReferenceValidationError("T1w and brain-mask source affines differ")

    print("T1w compressed SHA256: PASS")
    print("Brain-mask compressed SHA256: PASS")
    print("Source shape / affine / spacing / RAS / qform-sform: PASS")
    print("Source brain mask binary check: PASS")

    # This is the exact CELL 7 operation: add zeros at [:, :, 0:4].
    t1w_expanded = np.pad(
        t1w_data,
        ((0, 0), (0, 0), (PADDING_VOXELS, 0)),
        mode="constant",
        constant_values=0,
    )
    mask_expanded = np.pad(
        mask_data,
        ((0, 0), (0, 0), (PADDING_VOXELS, 0)),
        mode="constant",
        constant_values=0,
    )

    if tuple(t1w_expanded.shape) != EXPECTED_EXPANDED_SHAPE:
        raise ReferenceValidationError("Expanded T1w shape is incorrect")
    if tuple(mask_expanded.shape) != EXPECTED_EXPANDED_SHAPE:
        raise ReferenceValidationError("Expanded mask shape is incorrect")
    if not np.array_equal(t1w_expanded[:, :, PADDING_VOXELS:], t1w_data):
        raise ReferenceValidationError("Original T1w voxels were not preserved exactly")
    if not np.array_equal(mask_expanded[:, :, PADDING_VOXELS:], mask_data):
        raise ReferenceValidationError("Original mask voxels were not preserved exactly")
    if np.count_nonzero(t1w_expanded[:, :, :PADDING_VOXELS]) != 0:
        raise ReferenceValidationError("T1w negative-Z padding is not zero")
    if np.count_nonzero(mask_expanded[:, :, :PADDING_VOXELS]) != 0:
        raise ReferenceValidationError("Mask negative-Z padding is not zero")

    print("Expanded shape: PASS", EXPECTED_EXPANDED_SHAPE)
    print("Expanded RAS affine: PASS")
    print("Original voxels preserved exactly: PASS")
    print("Four-voxel negative-Z zero padding: PASS")

    output_dir.mkdir(parents=True, exist_ok=True) if not args.dry_run else None
    t1w_output = output_dir / OUTPUT_T1W_NAME
    mask_output = output_dir / OUTPUT_MASK_NAME
    provenance_output = output_dir / PROVENANCE_NAME

    if args.dry_run:
        for path in (t1w_output, mask_output, provenance_output):
            state = "EXISTS (will validate if run)" if path.exists() else "WOULD CREATE"
            print(f"{state}: {path}")
        print("DRY-RUN STATUS: PASS (no files written)")
        return 0

    t1w_expanded_img = make_expanded_image(t1w_expanded, t1w_img)
    mask_expanded_img = make_expanded_image(mask_expanded, mask_img)

    t1w_output_hash = save_nifti_without_overwrite(
        t1w_expanded_img,
        t1w_output,
        expected_data=t1w_expanded,
        label="expanded T1w",
        is_mask=False,
    )
    mask_output_hash = save_nifti_without_overwrite(
        mask_expanded_img,
        mask_output,
        expected_data=mask_expanded,
        label="expanded brain mask",
        is_mask=True,
    )

    # Final cross-file geometry and mask checks.
    final_t1w = nib.load(str(t1w_output), mmap=True)
    final_mask = nib.load(str(mask_output), mmap=True)
    _check_geometry(
        final_t1w,
        expected_shape=EXPECTED_EXPANDED_SHAPE,
        expected_affine=EXPECTED_EXPANDED_AFFINE,
        label="final expanded T1w",
    )
    _check_geometry(
        final_mask,
        expected_shape=EXPECTED_EXPANDED_SHAPE,
        expected_affine=EXPECTED_EXPANDED_AFFINE,
        label="final expanded brain mask",
    )
    if not np.allclose(final_t1w.affine, final_mask.affine, atol=1e-5, rtol=0):
        raise ReferenceValidationError("Final expanded T1w and mask affines differ")

    provenance: dict[str, Any] = {
        "protocol": "expanded_mni_reference_zneg4",
        "template_space": "MNI152NLin2009cSym",
        "padding_axis": "Z",
        "padding_side": "negative",
        "padding_voxels": PADDING_VOXELS,
        "padding_value": 0,
        "original_shape": list(EXPECTED_SOURCE_SHAPE),
        "expanded_shape": list(EXPECTED_EXPANDED_SHAPE),
        "original_affine": EXPECTED_SOURCE_AFFINE.tolist(),
        "expanded_affine": EXPECTED_EXPANDED_AFFINE.tolist(),
        "voxel_spacing_mm": [1.0, 1.0, 1.0],
        "orientation": ["R", "A", "S"],
        "source": {
            "t1w_filename": t1w_source.name,
            "t1w_sha256": t1w_hash,
            "brain_mask_filename": mask_source.name,
            "brain_mask_sha256": mask_hash,
        },
        "outputs": {
            "t1w": {"filename": t1w_output.name, "sha256": t1w_output_hash},
            "brain_mask": {"filename": mask_output.name, "sha256": mask_output_hash},
        },
        "validation": {
            "source_hashes": "PASS",
            "source_geometry": "PASS",
            "original_t1w_region_exact": True,
            "original_mask_region_exact": True,
            "padding_zero": True,
            "t1w_mask_affine_match": True,
            "mask_binary": True,
            "geometry": "PASS",
        },
        "source_notebook_cells": ["CELL 5", "CELL 6", "CELL 7", "CELL BATCH-02"],
        "status": "PASS",
    }
    write_json_without_overwrite(provenance_output, provenance)

    print("Expanded T1w: PASS", t1w_output)
    print("Expanded brain mask: PASS", mask_output)
    print("T1w-mask affine alignment: PASS")
    print("Provenance: PASS", provenance_output)
    print("Source files modified: NO")
    print("Existing outputs overwritten: NO")
    print("FINAL STATUS: PASS")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:  # Keep CLI errors concise and actionable.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
