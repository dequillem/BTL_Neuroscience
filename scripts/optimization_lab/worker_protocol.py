"""Pure filesystem/job-protocol helpers for the isolated MedicalNet worker.

Kept free of torch/CUDA imports so synthetic tests can validate fail-closed
path and job-schema handling without touching real MRI data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

EXPECTED_JOB_KEYS = {
    "volume",
    "mask",
    "preprocessing_provenance",
    "output_dir",
}
EXPECTED_JOBS_SCHEMA = "OPTIMIZATION_LAB_JOBS_V1"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Worker summary target already exists.")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError("Worker summary temporary path already exists.")
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def load_jobs(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Optimization lab jobs file is missing or unsafe.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("Optimization lab jobs file must be a JSON object.")
    if payload.get("schema_version") != EXPECTED_JOBS_SCHEMA:
        raise RuntimeError("Unexpected optimization lab jobs schema.")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise RuntimeError("Optimization lab jobs list is empty or invalid.")
    normalized: list[dict[str, str]] = []
    for job in jobs:
        if not isinstance(job, dict) or set(job) != EXPECTED_JOB_KEYS:
            raise RuntimeError("Optimization lab job schema is invalid.")
        if any(
            not isinstance(job[key], str) or not job[key]
            for key in EXPECTED_JOB_KEYS
        ):
            raise RuntimeError("Optimization lab job path is invalid.")
        normalized.append(dict(job))
    return normalized


def require_regular_input(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("MedicalNet input is missing or unsafe.")
    return path
