#!/usr/bin/env python3
"""Prepare official FreeSurfer SynthStrip assets in the existing Python environment.

This is a Windows-friendly adaptation of CELL 4 in original_colab_notebook.ipynb.
It does NOT create a virtual environment or install Python packages. It verifies
that the current interpreter can import Surfa/PyTorch and that CUDA is available,
then downloads the official SynthStrip script and checkpoint into LOCALAPPDATA.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_URL = (
    "https://raw.githubusercontent.com/"
    "freesurfer/freesurfer/dev/"
    "mri_synthstrip/mri_synthstrip"
)
MODEL_URL = (
    "https://www.freesurfer.net/pub/dist/"
    "freesurfer/synthstrip/models/synthstrip.1.pt"
)
MIN_SCRIPT_BYTES = 5_000
MIN_MODEL_BYTES = 20_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_atomic(url: str, destination: Path, minimum_bytes: int) -> None:
    """Download to .part and atomically rename; never overwrite existing files."""
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing asset: {destination}. "
            "Inspect it or choose a new runtime directory."
        )

    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        raise FileExistsError(
            f"Temporary download already exists: {temporary}. Inspect it first."
        )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "BTL-Neuroscience-SynthStrip-Setup/1.0",
            "Accept-Encoding": "identity",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("xb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        actual_size = temporary.stat().st_size
        if actual_size < minimum_bytes:
            raise RuntimeError(
                f"Downloaded asset is too small ({actual_size} bytes): {temporary}"
            )
        temporary.replace(destination)
    except Exception:
        # Keep .part for inspection; do not silently discard a failed transfer.
        raise


def verify_synthstrip_imports() -> dict[str, Any]:
    import numpy as np
    import nibabel as nib
    import scipy
    import surfa
    import torch
    import xxhash
    from PIL import Image

    # Import the two compiled extensions explicitly, not just the top-level package.
    import surfa.image.interp  # noqa: F401
    import surfa.mesh.intersection  # noqa: F401

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment; the notebook protocol uses --gpu."
        )

    gpu_name = torch.cuda.get_device_name(0)
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "surfa": metadata.version("surfa"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nibabel": nib.__version__,
        "pillow": Image.__version__ if hasattr(Image, "__version__") else metadata.version("Pillow"),
        "xxhash": metadata.version("xxhash"),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": gpu_name,
    }


def main() -> int:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA is not defined; expected a Windows user session.")

    runtime_home = Path(local_app_data) / "BTL_Neuroscience" / "freesurfer-synthstrip"
    models_dir = runtime_home / "models"
    script_path = runtime_home / "mri_synthstrip"
    model_path = models_dir / "synthstrip.1.pt"
    manifest_path = runtime_home / "synthstrip_setup_manifest.json"

    runtime_home.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=== EXISTING .venv RUNTIME CHECK ===")
    environment = verify_synthstrip_imports()
    for key in ("python_executable", "surfa", "numpy", "scipy", "nibabel", "pillow", "xxhash", "torch", "torch_cuda_build", "cuda_available", "gpu_name"):
        print(f"{key}: {environment[key]}")

    print("\n=== OFFICIAL SYNTHSTRIP ASSETS ===")
    if script_path.exists():
        script_size = script_path.stat().st_size
        if script_size < MIN_SCRIPT_BYTES:
            raise RuntimeError(f"Existing SynthStrip script is unexpectedly small: {script_path}")
        print(f"Script already exists; preserving: {script_path}")
    else:
        print(f"Downloading official script from: {SCRIPT_URL}")
        download_atomic(SCRIPT_URL, script_path, MIN_SCRIPT_BYTES)

    script_text = script_path.read_text(encoding="utf-8")
    required_markers = ("--gpu", "--image", "--out", "--mask", "FREESURFER_HOME")
    missing = [marker for marker in required_markers if marker not in script_text]
    if missing:
        raise RuntimeError(f"Official SynthStrip script is missing expected CLI markers: {missing}")

    if model_path.exists():
        model_size = model_path.stat().st_size
        if model_size < MIN_MODEL_BYTES:
            raise RuntimeError(f"Existing SynthStrip checkpoint is unexpectedly small: {model_path}")
        print(f"Checkpoint already exists; preserving: {model_path}")
    else:
        print(f"Downloading official checkpoint from: {MODEL_URL}")
        download_atomic(MODEL_URL, model_path, MIN_MODEL_BYTES)

    # The official script handles --help before importing torch/Surfa and exits
    # with status 1 after printing usage; the notebook validates the usage text.
    child_env = os.environ.copy()
    child_env["FREESURFER_HOME"] = str(runtime_home)
    help_result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        env=child_env,
        timeout=60,
        check=False,
    )
    help_text = (help_result.stdout or "") + "\n" + (help_result.stderr or "")
    if "usage:" not in help_text.lower():
        raise RuntimeError(
            "SynthStrip CLI help did not produce usage text.\n"
            f"Return code: {help_result.returncode}\n"
            f"STDOUT:\n{help_result.stdout[-4000:]}\n"
            f"STDERR:\n{help_result.stderr[-4000:]}"
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_notebook": "CELL 4 — SYNTHSTRIP SETUP",
        "environment": environment,
        "runtime_home": str(runtime_home),
        "script": {
            "url": SCRIPT_URL,
            "path": str(script_path),
            "size_bytes": script_path.stat().st_size,
            "sha256": sha256_file(script_path),
        },
        "model": {
            "url": MODEL_URL,
            "path": str(model_path),
            "size_bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        },
        "cli_help": {
            "usage_found": True,
            "return_code": help_result.returncode,
            "note": "The official script exits with status 1 after printing --help; usage text is the validation criterion used by the notebook.",
        },
        "mri_processed": False,
    }

    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)

    print("\n========== SYNTHSTRIP SETUP ==========")
    print("Existing .venv imports: PASS")
    print("Surfa image extension: PASS")
    print("Surfa mesh extension: PASS")
    print("CUDA: PASS")
    print(f"Official script: PASS ({script_path.stat().st_size:,} bytes)")
    print(f"Model: PASS ({model_path.stat().st_size:,} bytes)")
    print(f"Script SHA256: {manifest['script']['sha256']}")
    print(f"Model SHA256: {manifest['model']['sha256']}")
    print("CLI help usage: PASS")
    print(f"Manifest: {manifest_path}")
    print("MRI processed: NO")
    print("SYNTHSTRIP ASSET SETUP: PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"SYNTHSTRIP ASSET SETUP: FAIL — {exc}", file=sys.stderr)
        raise SystemExit(1)
