"""Shared, sanitized helpers for the isolated optimization lab."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd

from scripts.run_pipeline import (
    APPROVED_RULE,
    EXPECTED_CANDIDATES,
    EXPECTED_TOTAL,
    STAGE_ARTIFACTS,
    _has_symlink_ancestor,
    compute_stage_config_hashes,
    inspect_stage_resume_state,
    sha256_file,
)

LAB_ROOT = REPO / "scripts" / "optimization_lab"
REPORT_ROOT = LAB_ROOT / "reports"
NIFTI_ROOT = (
    REPO / "data" / "processed" / "mri" / "nifti"
    / "ADNI3_BASELINE_DOWNLOAD_V1"
)
EXPECTED_BATCH_STATES = {
    "COMPLETE_VERIFIED": 3,
    "NEW": 144,
    "INCOMPLETE_BLOCKED": 0,
}


def mri_local_root() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        raise RuntimeError("LOCALAPPDATA is unavailable.")
    return Path(local) / "BTL_Neuroscience" / "adni_mri"


def batch_root() -> Path:
    return mri_local_root() / "batch_v1"


def benchmark_root() -> Path:
    return mri_local_root() / "benchmark_v1"


def require_benchmark_path(path: Path) -> Path:
    path = Path(path).resolve()
    root = benchmark_root().resolve()
    batch = batch_root().resolve()
    try:
        common = os.path.commonpath([str(path), str(root)])
    except ValueError as exc:
        raise RuntimeError("Benchmark path is outside benchmark_v1.") from exc
    if common != str(root):
        raise RuntimeError("Benchmark path is outside benchmark_v1.")
    try:
        if os.path.commonpath([str(path), str(batch)]) == str(batch):
            raise RuntimeError("Refusing to touch batch_v1.")
    except ValueError:
        pass
    if _has_symlink_ancestor(path):
        raise RuntimeError("Benchmark path has a symbolic-link ancestor.")
    return path


def write_json(path: Path, payload: dict[str, Any], *, replace: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError("Refusing to overwrite an existing report.")
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        raise FileExistsError("Temporary report path already exists.")
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp.write_text(text, encoding="utf-8", newline="\n")
    if replace:
        os.replace(temp, path)
    else:
        try:
            os.link(temp, path)
        except OSError:
            # os.link is not available on every filesystem; exclusive create
            # still avoids overwriting an existing report.
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            temp.unlink()
        else:
            temp.unlink()


def read_manifests() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_root = REPO / "data" / "manifests" / "mri" / "baseline"
    download = pd.read_csv(
        manifest_root / "download"
        / "ADNI3_baseline_MRI_download_manifest_v2.csv",
        dtype=str,
        keep_default_na=False,
    )
    selected = pd.read_csv(
        manifest_root / "selected" / "ADNI3_selected_MRI_manifest.csv",
        dtype=str,
        keep_default_na=False,
    )
    conversion = pd.read_csv(
        manifest_root / "conversion"
        / "ADNI3_baseline_MRI_conversion_manifest_v2.csv",
        dtype=str,
        keep_default_na=False,
    )
    return download, selected, conversion


def _validate_manifest_row(
    download_row: pd.Series,
    selected_row: pd.Series,
    conversion_row: pd.Series,
) -> Path:
    image_id = conversion_row["image_id"]
    if re.fullmatch(r"[A-Za-z0-9_-]+", image_id) is None:
        raise RuntimeError("Manifest image identifier is unsafe.")
    if (
        download_row["image_id"] != image_id
        or selected_row["image_id"] != image_id
    ):
        raise RuntimeError("Manifest image identifiers disagree.")
    subject_values = {
        download_row["subject_id"],
        selected_row["subject_id"],
        conversion_row["subject_id"],
    }
    if len(subject_values) != 1 or not next(iter(subject_values)):
        raise RuntimeError("Manifest subject identifiers are inconsistent.")
    if selected_row["selection_rule_status"] != APPROVED_RULE:
        raise RuntimeError("Selected record is not an approved candidate.")
    if (
        conversion_row["conversion_status"] != "CONVERTED"
        or conversion_row["validation_status"] != "PASS"
    ):
        raise RuntimeError("Conversion manifest record is not validated.")
    if (
        download_row["series_type"] != "T1w"
        or download_row["mri_protocol_phase"] != "ADNI3"
        or download_row["acquisition_type"] != "3D"
    ):
        raise RuntimeError("Series metadata is not T1w/ADNI3/3D.")
    expected_path = (NIFTI_ROOT / image_id / "volume.nii.gz").resolve()
    raw_path = Path(conversion_row["nifti_path"])
    if not raw_path.is_absolute():
        raw_path = REPO / raw_path
    if raw_path.resolve(strict=True) != expected_path:
        raise RuntimeError("Manifest source path does not match local layout.")
    if expected_path.is_symlink() or _has_symlink_ancestor(expected_path.parent):
        raise RuntimeError("Manifest source path is a symbolic link.")
    if not expected_path.is_file():
        raise RuntimeError("Manifest source file is missing.")
    expected_hash = str(conversion_row["output_sha256"]).lower()
    if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
        raise RuntimeError("Manifest source hash format is invalid.")
    actual_hash = sha256_file(expected_path)
    if actual_hash != expected_hash:
        raise RuntimeError("Manifest source SHA256 mismatch.")
    return expected_path


def complete_verified_records() -> list[dict[str, Any]]:
    """Select the existing COMPLETE_VERIFIED records using manifests/state."""
    download, selected, conversion = read_manifests()
    download_by_id = download.set_index("image_id", drop=False)
    selected_by_id = selected.set_index("image_id", drop=False)
    conversion_by_id = conversion.set_index("image_id", drop=False)
    if len(conversion_by_id) != EXPECTED_TOTAL:
        raise RuntimeError("Unexpected manifest record count.")
    if len(download_by_id) != EXPECTED_TOTAL or len(selected_by_id) != EXPECTED_TOTAL:
        raise RuntimeError("Unexpected manifest record count.")

    config_hashes = compute_stage_config_hashes(REPO)
    root = batch_root()
    if not root.is_dir() or _has_symlink_ancestor(root):
        raise RuntimeError("Existing batch root is missing or unsafe.")

    records: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir():
            raise RuntimeError("Unexpected unsafe entry in batch root.")
        state_path = entry / "batch_state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") != "COMPLETE":
            continue
        image_id = entry.name
        if image_id not in conversion_by_id.index:
            raise RuntimeError("Completed folder is not in conversion manifest.")
        source_hash = str(state.get("source_image_sha256", "")).lower()
        if re.fullmatch(r"[0-9a-f]{64}", source_hash) is None:
            raise RuntimeError("Completed state source hash is invalid.")
        conversion_row = conversion_by_id.loc[image_id]
        if str(conversion_row["output_sha256"]).lower() != source_hash:
            raise RuntimeError("Completed state source hash differs from manifest.")
        source_path = _validate_manifest_row(
            download_by_id.loc[image_id],
            selected_by_id.loc[image_id],
            conversion_row,
        )
        decision = inspect_stage_resume_state(
            entry, source_hash, config_hashes
        )
        if decision.get("state") != "COMPLETE_VERIFIED":
            raise RuntimeError(
                "Existing completed folder is no longer COMPLETE_VERIFIED."
            )
        stage_configs = state.get("stages", {})
        if set(stage_configs) != set(STAGE_ARTIFACTS):
            raise RuntimeError("Completed state stage set is incomplete.")
        if any(
            str(stage_configs[name].get("config_sha256", "")).lower()
            != str(config_hashes[name]).lower()
            for name in STAGE_ARTIFACTS
        ):
            raise RuntimeError("Completed state fingerprint mismatch.")
        records.append(
            {
                "image_id": image_id,
                "source_path": source_path,
                "source_sha256": source_hash,
                "existing_output_root": entry,
                "config_hashes": config_hashes,
            }
        )

    if len(records) != EXPECTED_BATCH_STATES["COMPLETE_VERIFIED"]:
        raise RuntimeError("Unexpected number of COMPLETE_VERIFIED records.")
    # Deterministic choice that never depends on manifest ordering.
    records.sort(key=lambda record: record["source_sha256"])
    return records


def select_one_complete_record() -> dict[str, Any]:
    return complete_verified_records()[0]


def config_hashes() -> dict[str, str]:
    return compute_stage_config_hashes(REPO)


def sanitized_source_hash(source_hash: str) -> str:
    return str(source_hash).lower()


def elapsed() -> float:
    return time.perf_counter()
