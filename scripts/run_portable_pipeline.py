#!/usr/bin/env python3
"""Standardized cross-platform entry point for the BTL_Neuroscience MRI pipeline.

Runs the exact same shared preprocessing and MedicalNet embedding stages on
both Windows and Linux/Google Colab GPU environments using an external runtime
configuration JSON file or ``BTL_*`` environment variables.

Full-cohort 147-candidate validation (150 matched manifest rows, 149 approved,
1 pending approval, exactly 2 unique excluded historical pilot source SHA-256
hashes -> 147 eligible candidates) is ENFORCED BY DEFAULT for --preflight,
--pilot, and --execute-batch.

Modes:
  --inspect-env    Inspect OS, Python, packages, PyTorch, CUDA, and GPU memory.
  --preflight      Read-only validation of manifests (147 cohort), MRI hashes
                   and headers, checkpoints, GPU readiness, output-root safety,
                   and resume state.
  --pilot          Validate the full 147-candidate cohort, then run exactly ONE
                   explicitly selected MRI into an isolated pilot namespace
                   (default: ``colab_pilot_v1``) and persist pilot state.
  --execute-batch  Sequential guarded batch execution into an isolated batch
                   namespace (default: ``colab_batch_v1``). Refuses to target
                   ``batch_v1`` while production protection is enabled.

No participant identifiers, private ADNI paths, credentials, or private source
hashes are printed by this CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.portable_pipeline import (
    PortablePipelineError,
    execute_portable_run,
    format_safe_cli_error,
    load_manifest_candidates,
    load_pilot_selection_state,
    pilot_state_path,
    pilot_validation_report_path,
    run_preflight,
    save_pilot_selection_state,
    select_pilot_candidate,
)
from scripts.provenance import compute_scientific_fingerprints, inspect_runtime_environment
from scripts.runtime_config import load_runtime_config, validate_safe_output_root
from scripts.validation.compare_reference_outputs import verify_pilot_validation_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Portable cross-platform entry point for BTL_Neuroscience MRI pipeline."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--inspect-env",
        action="store_true",
        help="Inspect Python, PyTorch, CUDA, GPU memory, and installed dependencies.",
    )
    modes.add_argument(
        "--preflight",
        action="store_true",
        help="Run full read-only preflight checks (no MRI processing or file writes).",
    )
    modes.add_argument(
        "--pilot",
        action="store_true",
        help="Validate 147-candidate cohort and run exactly one selected MRI into an isolated namespace.",
    )
    modes.add_argument(
        "--execute-batch",
        action="store_true",
        help="Run all 147 eligible MRI candidates sequentially with atomic checkpoints.",
    )

    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=None,
        help="Path to runtime configuration JSON (or set BTL_RUNTIME_CONFIG).",
    )
    parser.add_argument(
        "--batch-namespace",
        type=str,
        default=None,
        help="Override output namespace (e.g. colab_pilot_v1 or colab_batch_v1).",
    )
    parser.add_argument(
        "--candidate-sha256",
        type=str,
        default=None,
        help="Select one pilot candidate by its manifest output_sha256.",
    )
    parser.add_argument(
        "--candidate-index",
        type=int,
        default=None,
        help="Select one pilot candidate by deterministic 0-based index (sorted by SHA256).",
    )
    parser.add_argument(
        "--require-full-cohort",
        action="store_true",
        default=True,
        help="Require exact 150-row / 2-exclusion / 147-candidate cohort (enabled by default).",
    )
    parser.add_argument(
        "--allow-non-full-cohort-dev",
        action="store_true",
        default=False,
        help="RESTRICTED TO SYNTHETIC TESTS/DEV ONLY: bypass 150->147 cardinality checks.",
    )
    parser.add_argument(
        "--pilot-validation-report",
        type=Path,
        default=None,
        help="Optional explicit path to persisted pilot_validation_report.json to gate --execute-batch.",
    )
    parser.add_argument(
        "--pilot-namespace",
        type=str,
        default="colab_pilot_v1",
        help="Pilot namespace expected when validating --pilot-validation-report (default: colab_pilot_v1).",
    )
    parser.add_argument(
        "--require-reference-comparison",
        action="store_true",
        default=False,
        help="When gating on pilot validation report, require cross-GPU reference comparison PASS.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.inspect_env:
        info = inspect_runtime_environment(require_gpu=True)
        print(json.dumps(info, indent=2, sort_keys=True))
        if not info["gpu"]["gpu_ready"]:
            print(
                "ENVIRONMENT CHECK: FAIL — Suitable CUDA GPU is required; "
                "CPU fallback is disabled.",
                file=sys.stderr,
            )
            return 1
        if info["missing_packages"]:
            print(
                "ENVIRONMENT CHECK: INCOMPLETE — Missing packages: "
                + ", ".join(info["missing_packages"]),
                file=sys.stderr,
            )
            return 2
        print("ENVIRONMENT CHECK: PASS")
        return 0

    enforce_full_cohort = not bool(args.allow_non_full_cohort_dev)

    overrides = {}
    if args.batch_namespace is not None:
        overrides["batch_namespace"] = args.batch_namespace
    elif args.pilot:
        overrides["batch_namespace"] = "colab_pilot_v1"

    config = load_runtime_config(args.runtime_config, overrides=overrides)

    if args.preflight:
        candidates, manifest_summary = load_manifest_candidates(
            config, require_full_cohort=enforce_full_cohort
        )
        if args.candidate_sha256 is not None or args.candidate_index is not None:
            candidates = select_pilot_candidate(
                candidates,
                candidate_sha256=args.candidate_sha256,
                candidate_index=args.candidate_index,
            )
        result = run_preflight(
            config,
            candidates=candidates,
            require_full_cohort=False,
            check_gpu=True,
        )
        result["manifest_summary"] = manifest_summary
        print(json.dumps(result, indent=2, sort_keys=True))
        print("PORTABLE PREFLIGHT: PASS")
        return 0

    if args.pilot:
        # Always validate the complete 147-candidate cohort first, then select 1 MRI.
        candidates, manifest_summary = load_manifest_candidates(
            config, require_full_cohort=enforce_full_cohort
        )
        cand_sha = args.candidate_sha256
        cand_idx = args.candidate_index
        if cand_sha is None and cand_idx is None:
            # Reload persisted pilot selection if already saved for this namespace.
            persisted = load_pilot_selection_state(config, pilot_namespace=config.batch_namespace)
            cand_sha = persisted["source_sha256"]

        selected = select_pilot_candidate(
            candidates,
            candidate_sha256=cand_sha,
            candidate_index=cand_idx,
        )
        selected_sha = str(selected.iloc[0]["output_sha256"]).lower()
        validate_safe_output_root(config)

        # Prevent silent replacement of an existing pilot in the same namespace.
        existing_state_file = pilot_state_path(config, config.batch_namespace)
        if existing_state_file.exists():
            existing_state = load_pilot_selection_state(
                config, pilot_namespace=config.batch_namespace
            )
            if existing_state["source_sha256"] != selected_sha:
                raise PortablePipelineError(
                    "PILOT_NAMESPACE_OCCUPIED",
                    "This pilot namespace already belongs to a different MRI candidate. "
                    "Choose a new pilot namespace (e.g. colab_pilot_v2) instead of overwriting.",
                )

        summary = execute_portable_run(
            config,
            selected,
            progress_callback=lambda i, n, st: print(
                f"Pilot progress: {i}/{n} ({st})", flush=True
            ),
        )
        sci_fp = compute_scientific_fingerprints(config)["overall_scientific_sha256"]
        save_pilot_selection_state(
            config,
            source_sha256=selected_sha,
            candidate_index=cand_idx,
            pilot_namespace=config.batch_namespace,
            scientific_fingerprint=sci_fp,
        )
        summary["manifest_summary"] = manifest_summary
        print(json.dumps(summary, indent=2, sort_keys=True))
        if summary["failed"] or summary["completed"] != 1:
            return 1
        print("PORTABLE PILOT: COMPLETE")
        return 0

    # --execute-batch
    candidates, manifest_summary = load_manifest_candidates(
        config, require_full_cohort=enforce_full_cohort
    )
    if args.pilot_validation_report is not None:
        report_path = args.pilot_validation_report
    else:
        report_path = None
    if report_path is not None:
        eligible_hashes = set(candidates["output_sha256"].str.lower())
        verify_pilot_validation_gate(
            report_path=report_path,
            config=config,
            expected_pilot_namespace=args.pilot_namespace,
            eligible_source_hashes=eligible_hashes,
            require_reference_comparison=args.require_reference_comparison,
        )

    summary = execute_portable_run(
        config,
        candidates,
        progress_callback=lambda i, n, st: print(
            f"Batch progress: {i}/{n} ({st})", flush=True
        ),
    )
    summary["manifest_summary"] = manifest_summary
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failed"] or summary["completed"] != summary["total"]:
        return 1
    print("PORTABLE BATCH: COMPLETE")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("PORTABLE PIPELINE INTERRUPTED: KeyboardInterrupt", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(format_safe_cli_error(exc), file=sys.stderr)
        raise SystemExit(1)
