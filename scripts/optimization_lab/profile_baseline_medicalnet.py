#!/usr/bin/env python3
"""Profile the unchanged live MedicalNet stage in a fresh process.

This lab-only wrapper imports the unchanged live module, wraps its public
helper calls with timers, delegates to its original ``main()``, and records
component timings. It never modifies the live script and writes only to the
requested isolated benchmark_v1 paths.
"""
from __future__ import annotations

_MODULE_STARTED = __import__("time").perf_counter()

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
FEATURE_DIR = REPO / "scripts" / "feature_extraction"
for entry in (str(FEATURE_DIR), str(REPO)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

_IMPORT_STARTED = time.perf_counter()
import extract_medicalnet_embeddings as baseline

_IMPORT_SECONDS = time.perf_counter() - _IMPORT_STARTED


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile unchanged live MedicalNet stage in a fresh process."
    )
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--preprocessing-provenance", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report-file", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report_path = args.report_file
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError("Profiler report already exists.")

    timings: dict[str, float] = {}
    counts: dict[str, int] = {}

    def wrap(name: str, key: str) -> None:
        original = getattr(baseline, name)

        def wrapped(*call_args: Any, **call_kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(*call_args, **call_kwargs)
            finally:
                timings[key] = timings.get(key, 0.0) + (
                    time.perf_counter() - started
                )
                counts[key] = counts.get(key, 0) + 1

        setattr(baseline, name, wrapped)

    wrap("check_gpu", "check_gpu_seconds")
    wrap("validate_inputs", "validate_inputs_seconds")
    wrap("load_medicalnet_encoder", "load_model_seconds")
    wrap("run_inference", "inference_seconds")

    sys.argv = [
        str(Path(baseline.__file__)),
        "--volume",
        str(args.volume),
        "--mask",
        str(args.mask),
        "--preprocessing-provenance",
        str(args.preprocessing_provenance),
        "--output-dir",
        str(args.output_dir),
        "--device",
        "cuda",
    ]
    main_started = time.perf_counter()
    result = baseline.main()
    main_total = time.perf_counter() - main_started

    embedding_path = args.output_dir / "embedding.npy"
    if not embedding_path.is_file():
        raise RuntimeError("Profiled baseline embedding is missing.")
    digest = hashlib.sha256(embedding_path.read_bytes()).hexdigest()
    embedding = baseline.np.load(embedding_path, allow_pickle=False)

    measured_components = sum(timings.values())
    report = {
        "schema_version": "OPTIMIZATION_LAB_BASELINE_MEDICALNET_PROFILE_V1",
        "status": "PASS" if result == 0 else "FAIL",
        "module_import_seconds": _IMPORT_SECONDS,
        "module_elapsed_seconds": time.perf_counter() - _MODULE_STARTED,
        "main_total_seconds": main_total,
        "components": timings,
        "component_call_counts": counts,
        "output_write_and_other_seconds": max(
            0.0, main_total - measured_components
        ),
        "output_embedding_sha256": digest,
        "output_embedding_shape": list(embedding.shape),
        "output_embedding_norm_l2": float(
            baseline.np.linalg.norm(embedding)
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError("Profiler report appeared during run.")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Baseline MedicalNet profiler: PASS")
    print("Participant identifiers printed: NO")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "BASELINE MEDICALNET PROFILER: FAIL",
            type(exc).__name__,
            flush=True,
        )
        raise SystemExit(2)
