#!/usr/bin/env python3
"""Portable CLI adapter for MedicalNet 512D embedding extraction.

Delegates all validation, model loading, and FP32 inference directly to the
existing shared modules ``extract_medicalnet_embeddings.py`` and
``load_medicalnet.py`` without duplicating or altering any numerical logic,
while accepting an explicit ``--checkpoint`` path for cross-platform runtimes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_medicalnet_embeddings as _base
from load_medicalnet import default_checkpoint_path, load_medicalnet_encoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Portable single-MRI MedicalNet 512D embedding extraction."
    )
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--preprocessing-provenance", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint_path(),
        help="Path to pinned MedicalNet resnet_18_23dataset.pth checkpoint.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda",),
        default="cuda",
        help="Execution device (CUDA required; CPU fallback disabled).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(
            "MedicalNet output directory already exists. No overwrite performed."
        )

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    gpu_info = _base.check_gpu(device)
    volume, _mask, _volume_img, _preproc_prov = _base.validate_inputs(
        args.volume,
        args.mask,
        args.preprocessing_provenance,
    )

    model, model_metadata = load_medicalnet_encoder(
        checkpoint_path=args.checkpoint,
        device=device,
    )
    if model.training:
        raise RuntimeError("MedicalNet must be in eval mode.")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MedicalNet parameters are not frozen.")

    embedding, tensor_shape = _base.run_inference(volume, model, device)
    embedding_norm = float(np.linalg.norm(embedding))
    if not np.isfinite(embedding_norm) or embedding_norm <= 0:
        raise RuntimeError("Embedding norm is invalid.")

    if args.output_dir.exists():
        raise FileExistsError(
            "Output directory appeared during inference. No overwrite."
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    embedding_path = args.output_dir / "embedding.npy"
    provenance_path = args.output_dir / "medicalnet_provenance.json"

    temp_embedding = args.output_dir / ".embedding.npy.tmp"
    with temp_embedding.open("wb") as stream:
        np.save(stream, embedding.astype(np.float32, copy=False))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_embedding, embedding_path)

    provenance: dict[str, Any] = {
        "schema_version": "MEDICALNET_SINGLE_MRI_EMBEDDING_V1",
        "status": "PASS",
        "source_convention": "original_colab_notebook_CELL_BATCH_03",
        "model": model_metadata,
        "input": {
            "format": "NIfTI",
            "shape_xyz": list(_base.EXPECTED_SHAPE),
            "tensor_shape_ncdhw": list(tensor_shape),
            "dtype": "float32",
            "mask_applied_to_input": False,
            "normalization": "mask-based per-volume Z-score already applied",
            "crop": {
                "start": list(_base.EXPECTED_CROP_START),
                "stop_exclusive": list(_base.EXPECTED_CROP_STOP),
            },
            "sha256_volume": _base.sha256_file(args.volume),
            "sha256_mask": _base.sha256_file(args.mask),
            "sha256_preprocessing_provenance": _base.sha256_file(
                args.preprocessing_provenance
            ),
        },
        "inference": {
            "device": str(device),
            "batch_size": 1,
            "precision": "float32",
            "autocast": False,
            "inference_mode": True,
            "embedding_dimension": _base.EXPECTED_EMBEDDING_DIM,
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
            "embedding_sha256": _base.sha256_file(embedding_path),
        },
    }

    temp_json = args.output_dir / ".medicalnet_provenance.json.tmp"
    with temp_json.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_json, provenance_path)

    print("MedicalNet checkpoint SHA256: PASS")
    print("MedicalNet encoder strict loading: PASS")
    print("MedicalNet eval/frozen: PASS")
    print("Tensor XYZ -> DHW:", tensor_shape)
    print("Embedding shape:", embedding.shape)
    print("Embedding L2 norm:", f"{embedding_norm:.8f}")
    print("Participant identifiers printed: NO")
    print("MEDICALNET SINGLE-MRI INFERENCE: PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "MEDICALNET INFERENCE STATUS: FAIL",
            type(exc).__name__,
            flush=True,
        )
        raise SystemExit(2)
