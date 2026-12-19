#!/usr/bin/env python3
"""Run the pinned FreeSurfer SynthStrip script on one 3D MRI using the project .venv.

The SciPy compatibility shim is injected only into the child SynthStrip process,
matching the behavior authored in CELL BATCH-03 of the source Colab notebook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence

import nibabel as nib
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from scripts.process_lifecycle import ProcessTimeoutError, run_process_tree

EXPECTED_SCRIPT_SHA256 = (
    "291c253ab2f7c0cbcb84afa769ae10909549537e727db5b92d268754b7cc7871"
)
EXPECTED_MODEL_SHA256 = (
    "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"
)

# Compatibility code copied from CELL BATCH-03, with no algorithmic changes.
SCIPY_COMPAT_SOURCE = r'''import scipy.ndimage as ndi

_original_find_objects = ndi.find_objects

def _find_objects_compat(input, max_label=0):
    if getattr(input, "dtype", None) == bool:
        input = input.astype("int32", copy=False)

    if max_label is None:
        return _original_find_objects(input)

    return _original_find_objects(input, max_label=max_label)

ndi.find_objects = _find_objects_compat
'''


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_home() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA is not defined; cannot locate SynthStrip runtime.")
    return Path(local_app_data) / "BTL_Neuroscience" / "freesurfer-synthstrip"


def install_compat_shim(runtime: Path) -> Path:
    compat_dir = runtime / "compat"
    compat_dir.mkdir(parents=True, exist_ok=True)
    shim_path = compat_dir / "sitecustomize.py"

    # Do not overwrite a different shim silently.
    if shim_path.exists():
        existing = shim_path.read_text(encoding="utf-8")
        if existing != SCIPY_COMPAT_SOURCE:
            raise RuntimeError(
                "A different sitecustomize.py already exists in the SynthStrip runtime. "
                "Inspect it before replacing; no file was overwritten."
            )
    else:
        shim_path.write_text(SCIPY_COMPAT_SOURCE, encoding="utf-8", newline="\n")

    return compat_dir


def validate_nifti_pair(
    input_path: Path,
    stripped_path: Path,
    mask_path: Path,
) -> tuple[tuple[int, ...], int]:
    source_img = nib.load(str(input_path))
    stripped_img = nib.load(str(stripped_path))
    mask_img = nib.load(str(mask_path))

    if len(source_img.shape) != 3:
        raise RuntimeError("Input MRI is not 3D.")
    if len(stripped_img.shape) != 3 or len(mask_img.shape) != 3:
        raise RuntimeError("SynthStrip outputs must both be 3D.")
    if tuple(stripped_img.shape) != tuple(mask_img.shape):
        raise RuntimeError("Stripped image and mask shapes do not match.")
    if tuple(source_img.shape) != tuple(stripped_img.shape):
        raise RuntimeError("SynthStrip output shape differs from the input MRI.")

    for label, image in (("stripped", stripped_img), ("mask", mask_img)):
        if not np.allclose(image.affine, source_img.affine, atol=1e-5, rtol=0):
            raise RuntimeError(f"{label} affine differs from input MRI affine.")

    mask_data = np.asanyarray(mask_img.dataobj)
    if not np.isfinite(mask_data).all():
        raise RuntimeError("Brain mask contains non-finite values.")
    values = np.unique(mask_data)
    if not np.isin(values, (0, 1)).all():
        raise RuntimeError("Brain mask is not binary (expected only 0 and 1).")
    voxel_count = int(np.count_nonzero(mask_data))
    if voxel_count == 0:
        raise RuntimeError("Brain mask is empty.")

    return tuple(int(x) for x in stripped_img.shape), voxel_count


def run_synthstrip(input_path: Path, output_dir: Path, timeout: int) -> int:
    runtime = runtime_home()
    script_path = runtime / "mri_synthstrip"
    model_path = runtime / "models" / "synthstrip.1.pt"

    if not script_path.is_file() or not model_path.is_file():
        raise RuntimeError("SynthStrip script or model is missing. Run setup_synthstrip_runtime.py first.")
    if sha256_file(script_path) != EXPECTED_SCRIPT_SHA256:
        raise RuntimeError("Official SynthStrip script SHA256 mismatch.")
    if sha256_file(model_path) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("SynthStrip model SHA256 mismatch.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This pipeline requires SynthStrip --gpu.")

    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError("Input MRI file does not exist.")
    if input_path.suffix.lower() != ".gz" and input_path.suffix.lower() != ".nii":
        raise ValueError("Input must be a .nii or .nii.gz file.")
    if input_path.name.lower().endswith(".nii.gz") is False and input_path.suffix.lower() != ".nii":
        raise ValueError("Input must be a .nii or .nii.gz file.")

    # Verify the input is readable and 3D before launching the model.
    source_img = nib.load(str(input_path))
    if len(source_img.shape) != 3:
        raise ValueError("Input MRI must be a 3D NIfTI volume.")

    output_dir.mkdir(parents=True, exist_ok=True)
    stripped_path = output_dir / "stripped.nii.gz"
    mask_path = output_dir / "brain_mask.nii.gz"
    if stripped_path.exists() or mask_path.exists():
        raise FileExistsError("One or both SynthStrip outputs already exist; refusing to overwrite.")

    compat_dir = install_compat_shim(runtime)
    env = os.environ.copy()
    env["FREESURFER_HOME"] = str(runtime)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(compat_dir) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )

    command = [
        sys.executable,
        str(script_path),
        "-i", str(input_path),
        "-o", str(stripped_path),
        "-m", str(mask_path),
        "--gpu",
    ]

    try:
        result = run_process_tree(
            command,
            cwd=Path.cwd(),
            timeout=timeout,
            env=env,
        )
    except ProcessTimeoutError as exc:
        raise RuntimeError("SynthStrip exceeded the configured timeout.") from exc

    if result.returncode != 0:
        # Avoid printing participant-bearing paths from tool output.
        stderr = (result.stderr or "").replace(str(input_path), "<INPUT_MRI>")
        stderr = stderr.replace(str(output_dir), "<OUTPUT_DIR>")
        tail = "\n".join(stderr.splitlines()[-30:])
        raise RuntimeError(
            "SynthStrip subprocess failed (non-zero exit code). "
            "Sanitized stderr tail:\n" + (tail or "<no stderr captured>")
        )

    for path, label in ((stripped_path, "stripped image"), (mask_path, "brain mask")):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"SynthStrip did not create a valid {label} file.")

    shape, mask_voxels = validate_nifti_pair(input_path, stripped_path, mask_path)
    print("SynthStrip subprocess: PASS")
    print("GPU mode: --gpu")
    print("Output geometry: PASS")
    print("Binary non-empty brain mask: PASS")
    print("Output shape:", shape)
    print("Brain-mask voxel count:", mask_voxels)
    print("Output files: stripped.nii.gz, brain_mask.nii.gz")
    print("Participant identifiers printed: NO")
    print("SYNTHSTRIP SINGLE-MRI STATUS: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run official SynthStrip on one 3D MRI using the existing project .venv."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input 3D NIfTI (.nii or .nii.gz).")
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty output directory.")
    parser.add_argument("--timeout", type=int, default=3600, help="Subprocess timeout in seconds (default: 3600).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be a positive integer")
    try:
        return run_synthstrip(args.input, args.output_dir, args.timeout)
    except Exception as exc:
        parser.exit(1, f"SYNTHSTRIP FAILED: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
