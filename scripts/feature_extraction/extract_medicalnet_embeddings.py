#!/usr/bin/env python3
"""Single-MRI MedicalNet 512D embedding extraction.

Uses the verified notebook-compatible MedicalNet encoder.
Input: Fixed Crop v2 NIfTI (XYZ).
Tensor conversion: XYZ -> DHW, then NCDHW.
Inference: FP32, batch size 1, inference_mode.
No training, no gradients, no batch processing.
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
import torch

from load_medicalnet import load_medicalnet_encoder


EXPECTED_SHAPE = (165, 205, 175)
EXPECTED_CROP_START = (14, 12, 0)
EXPECTED_CROP_STOP = (179, 217, 175)
EXPECTED_EMBEDDING_DIM = 512
MIN_FREE_GPU_GB = 2.5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def default_paths() -> tuple[Path, Path, Path]:
    local_root = (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        / "BTL_Neuroscience"
        / "adni_mri"
    )

    crop_dir = local_root / "pilot_zscore_crop_01"

    return (
        crop_dir / "preprocessed.nii.gz",
        crop_dir / "cropped_brain_mask.nii.gz",
        crop_dir / "zscore_crop_provenance.json",
    )


def parse_args() -> argparse.Namespace:
    default_volume, default_mask, default_provenance = default_paths()

    local_root = (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        / "BTL_Neuroscience"
        / "adni_mri"
    )

    parser = argparse.ArgumentParser(
        description="Single-MRI MedicalNet 512D embedding extraction."
    )

    parser.add_argument(
        "--volume",
        type=Path,
        default=default_volume,
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=default_mask,
    )
    parser.add_argument(
        "--preprocessing-provenance",
        type=Path,
        default=default_provenance,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=local_root / "pilot_medicalnet_01",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )

    return parser.parse_args()


def validate_inputs(
    volume_path: Path,
    mask_path: Path,
    provenance_path: Path,
) -> tuple[np.ndarray, np.ndarray, nib.spatialimages.SpatialImage, dict[str, Any]]:
    for label, path in (
        ("Preprocessed volume", volume_path),
        ("Cropped mask", mask_path),
        ("Preprocessing provenance", provenance_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} is missing.")

    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )

    if provenance.get("status") != "PASS":
        raise RuntimeError("Preprocessing provenance is not PASS.")

    if provenance.get("schema_version") != (
        "BATCH03_ZSCORE_FIXED_CROP_SINGLE_MRI_V1"
    ):
        raise RuntimeError("Unexpected preprocessing provenance schema.")

    scope = provenance.get("scope", {})

    if scope.get("zscore_performed") is not True:
        raise RuntimeError("Input has not passed Z-score stage.")

    if scope.get("crop_performed") is not True:
        raise RuntimeError("Input has not passed Fixed Crop v2.")

    if scope.get("medicalnet_inference_performed") is not False:
        raise RuntimeError("Unexpected preprocessing scope.")

    if scope.get("participant_identifiers_written") is not False:
        raise RuntimeError("Unexpected participant identifier policy.")

    integrity = provenance.get("integrity", {})

    expected_volume_hash = integrity.get(
        "preprocessed_volume_sha256"
    )
    expected_mask_hash = integrity.get(
        "cropped_mask_sha256"
    )

    if not isinstance(expected_volume_hash, str):
        raise RuntimeError("Missing preprocessed volume hash.")

    if not isinstance(expected_mask_hash, str):
        raise RuntimeError("Missing cropped mask hash.")

    if sha256_file(volume_path).lower() != expected_volume_hash.lower():
        raise RuntimeError("Preprocessed volume SHA256 mismatch.")

    if sha256_file(mask_path).lower() != expected_mask_hash.lower():
        raise RuntimeError("Cropped mask SHA256 mismatch.")

    crop = provenance.get("crop", {})

    if tuple(crop.get("start", [])) != EXPECTED_CROP_START:
        raise RuntimeError("Fixed Crop v2 start mismatch.")

    if tuple(crop.get("stop_exclusive", [])) != EXPECTED_CROP_STOP:
        raise RuntimeError("Fixed Crop v2 stop mismatch.")

    if tuple(crop.get("shape", [])) != EXPECTED_SHAPE:
        raise RuntimeError("Fixed Crop v2 shape mismatch.")

    normalization = provenance.get("normalization", {})

    if (
        normalization.get("method") != "per-volume Z-score"
        or normalization.get("scope") != "resampled_subject_mask_only"
        or normalization.get("statistics_dtype") != "float64"
        or normalization.get("ddof") != 0
        or normalization.get("background_value") != 0.0
    ):
        raise RuntimeError("Unexpected normalization protocol.")

    volume_img = nib.load(str(volume_path))
    mask_img = nib.load(str(mask_path))

    if tuple(volume_img.shape) != EXPECTED_SHAPE:
        raise RuntimeError("Preprocessed volume shape mismatch.")

    if tuple(mask_img.shape) != EXPECTED_SHAPE:
        raise RuntimeError("Cropped mask shape mismatch.")

    if volume_img.get_data_dtype() != np.dtype("float32"):
        raise RuntimeError("Preprocessed volume must be float32.")

    if mask_img.get_data_dtype() != np.dtype("uint8"):
        raise RuntimeError("Cropped mask must be uint8.")

    if not np.allclose(
        volume_img.affine,
        mask_img.affine,
        atol=1e-6,
        rtol=0,
    ):
        raise RuntimeError("Volume/mask affine mismatch.")

    expected_affine = np.asarray(
        crop.get("affine"),
        dtype=np.float64,
    )

    if expected_affine.shape != (4, 4):
        raise RuntimeError("Invalid crop affine in provenance.")

    if not np.allclose(
        volume_img.affine,
        expected_affine,
        atol=1e-5,
        rtol=0,
    ):
        raise RuntimeError("NIfTI affine differs from crop provenance.")

    volume_qform, volume_qcode = volume_img.get_qform(coded=True)
    volume_sform, volume_scode = volume_img.get_sform(coded=True)

    if (
        volume_qcode is None
        or int(volume_qcode) <= 0
        or volume_scode is None
        or int(volume_scode) <= 0
    ):
        raise RuntimeError("Invalid volume qform/sform codes.")

    if not np.allclose(
        volume_qform, expected_affine, atol=1e-4, rtol=0
    ):
        raise RuntimeError("Volume qform mismatch.")

    if not np.allclose(
        volume_sform, expected_affine, atol=1e-5, rtol=0
    ):
        raise RuntimeError("Volume sform mismatch.")

    volume = np.asarray(
        volume_img.dataobj,
        dtype=np.float32,
    )
    mask_data = np.asarray(mask_img.dataobj)

    if not np.isfinite(volume).all():
        raise RuntimeError("Volume contains non-finite values.")

    if not set(np.unique(mask_data).tolist()).issubset({0, 1}):
        raise RuntimeError("Mask is not binary.")

    mask = mask_data > 0

    if int(mask.sum()) <= 1000:
        raise RuntimeError("Cropped brain mask is unexpectedly small.")

    if not np.all(volume[~mask] == 0):
        raise RuntimeError("Volume background is not zero.")

    brain_values = volume[mask]

    brain_mean = float(brain_values.mean())
    brain_std = float(brain_values.std(ddof=0))

    if abs(brain_mean) >= 1e-5:
        raise RuntimeError("Post-crop brain mean is outside tolerance.")

    if abs(brain_std - 1.0) >= 1e-5:
        raise RuntimeError("Post-crop brain std is outside tolerance.")

    return volume, mask, volume_img, provenance


def check_gpu(device: torch.device) -> dict[str, Any]:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.set_device(device_index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)

        free_gb = free_bytes / (1024 ** 3)

        if free_gb < MIN_FREE_GPU_GB:
            raise RuntimeError(
                "Insufficient free GPU memory. "
                f"Required at least {MIN_FREE_GPU_GB:.1f} GB."
            )

        return {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device_index),
            "vram_total_gb": round(total_bytes / (1024 ** 3), 3),
            "vram_free_before_inference_gb": round(free_gb, 3),
        }

    return {
        "device": "cpu",
        "gpu_name": None,
        "vram_total_gb": None,
        "vram_free_before_inference_gb": None,
    }


def run_inference(
    volume_xyz: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, tuple[int, ...]]:
    # Exact original notebook convention:
    # NIfTI XYZ -> PyTorch D,H,W.
    volume_dhw = np.transpose(
        volume_xyz,
        (2, 1, 0),
    ).copy()

    tensor = torch.from_numpy(
        volume_dhw
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(
        device=device,
        dtype=torch.float32,
    )

    if tuple(tensor.shape) != (1, 1, 175, 205, 165):
        raise RuntimeError("PyTorch tensor shape mismatch.")

    with torch.inference_mode():
        output = model(tensor)

    if isinstance(output, (tuple, list)):
        output = output[0]

    if isinstance(output, dict):
        if "embedding" in output:
            output = output["embedding"]
        elif "features" in output:
            output = output["features"]
        else:
            raise RuntimeError("Unsupported model output dictionary.")

    if not torch.is_tensor(output):
        raise TypeError("MedicalNet output is not a tensor.")

    embedding_tensor = output.reshape(output.shape[0], -1)

    if tuple(embedding_tensor.shape) != (1, EXPECTED_EMBEDDING_DIM):
        raise RuntimeError("MedicalNet output is not a 512D embedding.")

    if not torch.isfinite(embedding_tensor).all().item():
        raise RuntimeError("MedicalNet embedding contains non-finite values.")

    embedding = (
        embedding_tensor[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=True)
    )

    if not np.isfinite(embedding).all():
        raise RuntimeError("CPU embedding contains non-finite values.")

    return embedding, tuple(tensor.shape)


def main() -> int:
    args = parse_args()

    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(
            "MedicalNet output directory already exists. "
            "No overwrite performed."
        )

    device = torch.device(args.device)

    # Avoid autotuning workspaces; preserve FP32 behavior.
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    gpu_info = check_gpu(device)

    volume, mask, volume_img, preprocessing_provenance = validate_inputs(
        args.volume,
        args.mask,
        args.preprocessing_provenance,
    )

    model, model_metadata = load_medicalnet_encoder(
        device=device,
    )

    if model.training:
        raise RuntimeError("MedicalNet must be in eval mode.")

    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MedicalNet parameters are not frozen.")

    embedding, tensor_shape = run_inference(
        volume,
        model,
        device,
    )

    embedding_norm = float(np.linalg.norm(embedding))

    if not np.isfinite(embedding_norm) or embedding_norm <= 0:
        raise RuntimeError("Embedding norm is invalid.")

    # Recheck output path immediately before writing.
    if args.output_dir.exists():
        raise FileExistsError(
            "Output directory appeared during inference. No overwrite."
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)

    embedding_path = args.output_dir / "embedding.npy"
    provenance_path = args.output_dir / "medicalnet_provenance.json"

    temporary_embedding = args.output_dir / ".embedding.npy.tmp"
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
                "start": list(EXPECTED_CROP_START),
                "stop_exclusive": list(EXPECTED_CROP_STOP),
            },
            "sha256_volume": sha256_file(args.volume),
            "sha256_mask": sha256_file(args.mask),
            "sha256_preprocessing_provenance": sha256_file(
                args.preprocessing_provenance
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
            "embedding_sha256": sha256_file(embedding_path),
        },
    }

    temporary_json = args.output_dir / ".medicalnet_provenance.json.tmp"
    temporary_json.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_json, provenance_path)

    if device.type == "cuda":
        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.synchronize(device_index)
        allocated_gb = torch.cuda.max_memory_allocated(device_index) / (1024 ** 3)
        reserved_gb = torch.cuda.max_memory_reserved(device_index) / (1024 ** 3)
        print(f"GPU peak allocated: {allocated_gb:.3f} GB")
        print(f"GPU peak reserved: {reserved_gb:.3f} GB")

    print("Preprocessing provenance: PASS")
    print("Input volume geometry: PASS")
    print("Input mask validation: PASS")
    print("Preprocessing input SHA256: PASS")
    print("MedicalNet checkpoint SHA256: PASS")
    print("MedicalNet encoder strict loading: PASS")
    print("MedicalNet eval/frozen: PASS")
    print("Tensor XYZ -> DHW:", tensor_shape)
    print("Inference precision: float32")
    print("Inference batch size: 1")
    print("Embedding shape:", embedding.shape)
    print("Embedding finite: PASS")
    print("Embedding L2 norm:", f"{embedding_norm:.8f}")
    print("Output files: 1 NPY + provenance")
    print("Participant identifiers printed: NO")
    print("Batch processing performed: NO")
    print("MEDICALNET SINGLE-MRI INFERENCE: PASS")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("MEDICALNET INFERENCE STATUS: FAIL", type(exc).__name__, str(exc), flush=True)
        import traceback
        traceback.print_exc()
        raise SystemExit(2)