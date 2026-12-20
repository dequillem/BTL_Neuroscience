"""Cross-platform portable runtime adapter for the validated MRI pipeline.

Reuses the shared preprocessing scripts, validation checks, atomic stage
checkpoints, resume classifier, and process-tree lifecycle management on both
Windows and Linux/Colab without duplicating any scientific algorithms or
invalidating existing Windows ``batch_v1`` checkpoints.

No participant identifiers are logged by this module.
"""
from __future__ import annotations

import contextlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import nibabel as nib
import numpy as np
import pandas as pd

from scripts.feature_extraction.load_medicalnet import EXPECTED_CHECKPOINT_SHA256
from scripts.mri_batch_executor import (
    EXPECTED_CROP_SHAPE,
    EXPECTED_CROP_START,
    EXPECTED_EMBEDDING_DIM,
    EXPECTED_FIXED_SHAPE,
    STAGE_ORDER,
    STAGE_OUTPUT_DIRS,
    STAGE_TIMEOUT_SECONDS,
    StageExecutionError,
    _assert_integrity_hashes,
    _check_affine,
    _load_mask,
    _read_pass_provenance,
    _require_regular_file,
    _sanitize_child_text,
    execute_batch,
    execute_candidate,
    validate_batch_output_plan,
)
from scripts.preprocessing.run_synthstrip import (
    EXPECTED_MODEL_SHA256,
    EXPECTED_SCRIPT_SHA256,
    install_compat_shim,
)
from scripts.process_lifecycle import ProcessTimeoutError, run_process_tree
from scripts.provenance import (
    collect_runtime_provenance,
    compute_scientific_fingerprints,
    inspect_runtime_environment,
)
from scripts.run_pipeline import (
    APPROVED_RULE,
    EXPECTED_CANDIDATES,
    EXPECTED_PENDING_APPROVAL,
    EXPECTED_PILOTS,
    EXPECTED_TOTAL,
    STAGE_ARTIFACTS,
    _has_symlink_ancestor,
    _valid_sha256,
    atomic_write_json,
    classify_resume_states,
    commit_stage_checkpoint,
    inspect_stage_resume_state,
    sha256_file,
)
from scripts.runtime_config import (
    RuntimeConfig,
    load_scientific_config,
    normalize_portable_path,
    validate_safe_output_root,
)

EXPECTED_SYNTHSTRIP_SCRIPT_NAME = "mri_synthstrip"
EXPECTED_SYNTHSTRIP_MODEL_NAME = "synthstrip.1.pt"
PILOT_STATE_SCHEMA = "BTL_PORTABLE_PILOT_STATE_V1"


class PortablePipelineError(RuntimeError):
    """Structured error carrying a pre-sanitized code and safe diagnostic message."""

    def __init__(self, code: str, safe_message: str) -> None:
        self.code = str(code).strip().upper()
        self.safe_message = str(safe_message).strip()
        super().__init__(f"[{self.code}] {self.safe_message}")


_SENSITIVE_PATTERNS = (
    # ADNI participant IDs (e.g. 002_S_1234 / 941_S_6581)
    (re.compile(r"\b\d{3}_S_\d{4,6}\b", re.IGNORECASE), "<REDACTED_SUBJECT>"),
    # ADNI numeric image IDs (e.g. I123456 / I1508611)
    (re.compile(r"\bI\d{5,9}\b"), "<REDACTED_IMAGE_ID>"),
    # 64-character hex SHA-256 digests
    (re.compile(r"\b[0-9a-fA-F]{64}\b"), "<REDACTED_SHA256>"),
    # Windows drive / UNC absolute paths
    (re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+"), "<REDACTED_PATH>"),
    (re.compile(r"\\\\[^\s'\"<>|]+"), "<REDACTED_PATH>"),
    # POSIX absolute paths (at least two segments so error codes/fractions stay intact)
    (re.compile(r"(?<![A-Za-z0-9_.-])/(?:[A-Za-z0-9_.+-]+/)+[A-Za-z0-9_.+-]*"), "<REDACTED_PATH>"),
    # Common credential/token patterns
    (re.compile(r"(?i)(token|secret|password|api[_-]?key)\s*[:=]\s*\S+"), r"\1=<REDACTED>"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "<REDACTED_TOKEN>"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]+\b", re.IGNORECASE), "Bearer <REDACTED_TOKEN>"),
)


def redact_sensitive_text(text: str) -> str:
    """Scrub participant IDs, image IDs, SHA-256 hashes, paths, and tokens."""
    sanitized = str(text or "").strip()
    if not sanitized:
        return ""
    # Collapse to single line to avoid accidental multi-line dumps.
    sanitized = " ".join(sanitized.splitlines())
    for pattern, replacement in _SENSITIVE_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    if len(sanitized) > 320:
        sanitized = sanitized[:317] + "..."
    return sanitized


def format_safe_cli_error(exc: BaseException) -> str:
    """Format a safe, actionable CLI diagnostic without exposing sensitive details."""
    if isinstance(exc, PortablePipelineError):
        return f"PORTABLE PIPELINE BLOCKED [{exc.code}]: {redact_sensitive_text(exc.safe_message)}"

    if isinstance(exc, StageExecutionError):
        return (
            "PORTABLE PIPELINE BLOCKED [STAGE_EXECUTION_FAILED]: "
            "A pipeline stage failed or timed out; inspect sanitized stage validation output."
        )

    known_codes = {
        FileNotFoundError: "MISSING_REQUIRED_FILE",
        FileExistsError: "OUTPUT_COLLISION",
        PermissionError: "PERMISSION_DENIED",
        ValueError: "INVALID_CONFIGURATION",
        IndexError: "INVALID_CANDIDATE_INDEX",
        RuntimeError: "VALIDATION_FAILED",
    }
    for exc_type, code in known_codes.items():
        if type(exc) is exc_type:
            cleaned = redact_sensitive_text(str(exc))
            if cleaned:
                return f"PORTABLE PIPELINE BLOCKED [{code}]: {cleaned}"
            return f"PORTABLE PIPELINE BLOCKED [{code}]: {exc_type.__name__}."

    return (
        "PORTABLE PIPELINE BLOCKED [UNEXPECTED_ERROR]: "
        f"Unexpected {type(exc).__name__} occurred; sensitive details suppressed."
    )


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(version_str))
    return tuple(int(n) for n in nums) if nums else (0,)


def _version_satisfies_spec(installed_version: str, specifier: str) -> bool:
    """Check whether installed_version satisfies a PEP 440 specifier string."""
    spec = specifier.strip()
    if not spec:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return Version(installed_version) in SpecifierSet(spec)
    except Exception:
        pass

    inst = _parse_version_tuple(installed_version)
    for clause in [c.strip() for c in spec.split(",") if c.strip()]:
        m = re.fullmatch(r"(==|!=|>=|<=|>|<)\s*([0-9][0-9A-Za-z._+-]*)", clause)
        if not m:
            return False
        op, target_str = m.groups()
        target = _parse_version_tuple(target_str)
        width = max(len(inst), len(target))
        lhs = inst + (0,) * (width - len(inst))
        rhs = target + (0,) * (width - len(target))
        if op == "==" and not (lhs == rhs):
            return False
        if op == "!=" and not (lhs != rhs):
            return False
        if op == ">=" and not (lhs >= rhs):
            return False
        if op == "<=" and not (lhs <= rhs):
            return False
        if op == ">" and not (lhs > rhs):
            return False
        if op == "<" and not (lhs < rhs):
            return False
    return True


def check_colab_requirements(
    requirements_path: Path,
    *,
    installed_versions: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Validate installed versions against configs/requirements_colab.txt specs.

    Returns lists of compatible, missing, and incompatible requirement specs
    without upgrading preinstalled PyTorch/CUDA/NumPy/SciPy.
    """
    req_file = Path(requirements_path)
    if req_file.is_symlink() or not req_file.is_file():
        raise PortablePipelineError(
            "MISSING_REQUIREMENTS_FILE",
            "Colab requirements file is missing or unsafe.",
        )

    compatible: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    incompatible: list[dict[str, str]] = []

    for raw_line in req_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)$", line)
        if not m:
            raise PortablePipelineError(
                "INVALID_REQUIREMENTS_SPEC",
                "Unparseable package requirement entry in requirements_colab.txt.",
            )
        pkg_name, specifier = m.group(1), m.group(2).strip()
        if installed_versions is not None:
            installed = installed_versions.get(pkg_name)
        else:
            try:
                installed = importlib_metadata.version(pkg_name)
            except importlib_metadata.PackageNotFoundError:
                installed = None

        if installed is None:
            missing.append({"package": pkg_name, "spec": line, "specifier": specifier})
        elif _version_satisfies_spec(installed, specifier):
            compatible.append(
                {
                    "package": pkg_name,
                    "installed": installed,
                    "spec": line,
                    "specifier": specifier,
                }
            )
        else:
            incompatible.append(
                {
                    "package": pkg_name,
                    "installed": installed,
                    "spec": line,
                    "specifier": specifier,
                }
            )

    return {
        "compatible": compatible,
        "missing": missing,
        "incompatible": incompatible,
        "to_install": [item["spec"] for item in missing + incompatible],
        "all_satisfied": not missing and not incompatible,
    }


def pilot_state_path(config: RuntimeConfig, pilot_namespace: str | None = None) -> Path:
    ns = (pilot_namespace or config.batch_namespace).strip()
    return config.provenance_dir / f"{ns}_pilot_state.json"


def pilot_validation_report_path(
    config: RuntimeConfig, pilot_namespace: str | None = None
) -> Path:
    ns = (pilot_namespace or config.batch_namespace).strip()
    return config.provenance_dir / f"{ns}_pilot_validation_report.json"


def save_pilot_selection_state(
    config: RuntimeConfig,
    *,
    source_sha256: str,
    candidate_index: int | None = None,
    pilot_namespace: str | None = None,
    scientific_fingerprint: str | None = None,
) -> Path:
    """Persist pilot selection outside Git and outside per-subject checkpoint dirs."""
    src_hash = str(source_sha256).strip().lower()
    if not _valid_sha256(src_hash):
        raise PortablePipelineError(
            "PILOT_SELECTION_INVALID",
            "Pilot source SHA-256 must be a valid 64-character hex digest.",
        )
    ns = (pilot_namespace or config.batch_namespace).strip()
    target = pilot_state_path(config, ns)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": PILOT_STATE_SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "batch_namespace": ns,
        "source_sha256": src_hash,
        "candidate_index": candidate_index,
        "scientific_fingerprint": scientific_fingerprint,
        "participant_identifiers_included": False,
    }
    atomic_write_json(target, payload)
    return target


def load_pilot_selection_state(
    config: RuntimeConfig, *, pilot_namespace: str | None = None
) -> dict[str, Any]:
    """Load and validate persisted pilot selection state."""
    ns = (pilot_namespace or config.batch_namespace).strip()
    target = pilot_state_path(config, ns)
    if target.is_symlink() or not target.is_file():
        raise PortablePipelineError(
            "PILOT_STATE_MISSING",
            "Persisted pilot selection state is missing; run preflight/pilot setup first.",
        )
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PortablePipelineError(
            "PILOT_STATE_INVALID",
            "Persisted pilot selection state is unreadable JSON.",
        ) from exc
    if not isinstance(data, dict) or data.get("schema_version") != PILOT_STATE_SCHEMA:
        raise PortablePipelineError(
            "PILOT_STATE_INVALID",
            "Persisted pilot selection state schema is invalid.",
        )
    if data.get("batch_namespace") != ns:
        raise PortablePipelineError(
            "PILOT_STATE_MISMATCH",
            "Persisted pilot selection namespace does not match requested namespace.",
        )
    if not _valid_sha256(str(data.get("source_sha256", "")).lower()):
        raise PortablePipelineError(
            "PILOT_STATE_INVALID",
            "Persisted pilot selection source SHA-256 is invalid.",
        )
    return data


@contextlib.contextmanager
def acquire_batch_lock(lock_path: Path) -> Iterator[None]:
    """Cross-platform non-blocking advisory lock (msvcrt on Windows, fcntl on POSIX)."""
    lock_path = Path(lock_path)
    if lock_path.is_symlink() or _has_symlink_ancestor(lock_path.parent):
        raise RuntimeError("Batch lock path is unsafe.")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    handle = lock_path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if handle.tell() == 0 and lock_path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise RuntimeError(
                    "Another process already holds the lock for this output namespace."
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                raise RuntimeError(
                    "Another process already holds the lock for this output namespace."
                ) from exc
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            handle.close()
        except OSError:
            pass


def _copy_or_link_verified(source: Path, destination: Path, expected_sha256: str) -> None:
    """Publish a verified read-only asset into the staged SynthStrip runtime."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise RuntimeError("SynthStrip runtime contains a symbolic link.")
    if destination.is_file():
        if sha256_file(destination).lower() == expected_sha256.lower():
            return
        raise RuntimeError(
            "Existing staged SynthStrip asset hash mismatch; refusing overwrite."
        )
    if sha256_file(source).lower() != expected_sha256.lower():
        raise RuntimeError("Source SynthStrip asset SHA256 mismatch.")
    tmp = destination.with_name(destination.name + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    shutil.copy2(source, tmp)
    os.replace(tmp, destination)
    if sha256_file(destination).lower() != expected_sha256.lower():
        raise RuntimeError("Staged SynthStrip asset verification failed.")


def verify_and_prepare_synthstrip_runtime(
    config: RuntimeConfig, *, stage_files: bool = True
) -> tuple[Path, Path]:
    """Verify official SynthStrip assets and optionally stage FREESURFER_HOME layout.

    Returns ``(localappdata_base, freesurfer_home)`` where
    ``freesurfer_home == localappdata_base / "BTL_Neuroscience" / "freesurfer-synthstrip"``
    so the unmodified ``scripts/preprocessing/run_synthstrip.py`` runs identically
    on both Windows and Linux/Colab.
    """
    assets_dir = config.synthstrip_assets_dir
    script_src = assets_dir / EXPECTED_SYNTHSTRIP_SCRIPT_NAME
    model_src = assets_dir / EXPECTED_SYNTHSTRIP_MODEL_NAME
    if not model_src.is_file():
        alt_model = assets_dir / "models" / EXPECTED_SYNTHSTRIP_MODEL_NAME
        if alt_model.is_file():
            model_src = alt_model

    script_src = _require_regular_file(script_src, "official SynthStrip script")
    model_src = _require_regular_file(model_src, "official SynthStrip checkpoint")

    if sha256_file(script_src).lower() != EXPECTED_SCRIPT_SHA256:
        raise RuntimeError("Official SynthStrip script SHA256 mismatch.")
    if sha256_file(model_src).lower() != EXPECTED_MODEL_SHA256:
        raise RuntimeError("Official SynthStrip model SHA256 mismatch.")

    base = config.synthstrip_runtime_dir
    if base.is_symlink() or _has_symlink_ancestor(base):
        raise RuntimeError("SynthStrip runtime directory is unsafe.")

    freesurfer_home = base / "BTL_Neuroscience" / "freesurfer-synthstrip"
    if stage_files:
        _copy_or_link_verified(
            script_src,
            freesurfer_home / EXPECTED_SYNTHSTRIP_SCRIPT_NAME,
            EXPECTED_SCRIPT_SHA256,
        )
        _copy_or_link_verified(
            model_src,
            freesurfer_home / "models" / EXPECTED_SYNTHSTRIP_MODEL_NAME,
            EXPECTED_MODEL_SHA256,
        )
        install_compat_shim(freesurfer_home)
    return base, freesurfer_home


def verify_static_assets(config: RuntimeConfig) -> dict[str, str]:
    """Verify scientific config, SynthStrip, MNI references, and MedicalNet weights."""
    load_scientific_config(config.repo_root)

    # SynthStrip assets
    verify_and_prepare_synthstrip_runtime(config, stage_files=False)

    # MNI expanded references
    ref_img = _require_regular_file(config.reference_image, "expanded MNI T1w reference")
    ref_mask = _require_regular_file(config.reference_mask, "expanded MNI mask reference")

    # MedicalNet checkpoint
    ckpt = _require_regular_file(config.medicalnet_checkpoint, "MedicalNet checkpoint")
    ckpt_hash = sha256_file(ckpt).lower()
    if ckpt_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("MedicalNet checkpoint SHA256 mismatch.")

    return {
        "synthstrip_script_sha256": EXPECTED_SCRIPT_SHA256,
        "synthstrip_model_sha256": EXPECTED_MODEL_SHA256,
        "reference_image_sha256": sha256_file(ref_img),
        "reference_mask_sha256": sha256_file(ref_mask),
        "medicalnet_checkpoint_sha256": ckpt_hash,
    }


def resolve_portable_candidate_nifti(
    config: RuntimeConfig, row: Mapping[str, Any]
) -> Path:
    """Resolve candidate NIfTI path portably across Windows and POSIX manifests."""
    image_id = str(row["image_id"])
    if re.fullmatch(r"[A-Za-z0-9_-]+", image_id) is None:
        raise RuntimeError("Manifest image identifier is invalid.")

    nifti_root = config.input_root.resolve(strict=True)
    candidate_path = nifti_root / image_id / "volume.nii.gz"
    if candidate_path.is_symlink() or _has_symlink_ancestor(candidate_path.parent):
        raise RuntimeError("Candidate NIfTI path is unsafe.")
    if not candidate_path.is_file():
        raise FileNotFoundError("Candidate NIfTI file is missing.")
    expected_path = candidate_path.resolve(strict=True)
    if os.path.commonpath([str(nifti_root), str(expected_path)]) != str(nifti_root):
        raise RuntimeError("Candidate NIfTI path escapes input root.")

    # Verify manifest's declared relative/suffix path agrees with `<image_id>/volume.nii.gz`.
    raw_manifest_path = str(row["nifti_path"]).replace("\\", "/").strip()
    parts = [p for p in raw_manifest_path.split("/") if p and p != "."]
    if len(parts) < 2 or parts[-2:] != [image_id, "volume.nii.gz"]:
        raise RuntimeError(
            "Manifest nifti_path suffix does not match canonical <image_id>/volume.nii.gz layout."
        )
    return expected_path


def _load_excluded_pilot_hashes(
    config: RuntimeConfig,
    merged: pd.DataFrame,
    approved_mask: pd.Series,
    *,
    require_full_cohort: bool,
) -> tuple[set[str], set[str], set[str]]:
    """Resolve and strictly validate excluded native source MRI SHA-256 hashes.

    Returns ``(excluded_hashes, excluded_image_ids, excluded_subject_ids)``.
    In full-cohort mode, requires exactly ``EXPECTED_PILOTS`` (2) unique valid
    hashes matching two distinct approved rows (distinct ``image_id`` and
    ``subject_id``). Never prints private hashes or participant identifiers.
    """
    raw_list: list[str] = []
    for raw_h in config.excluded_source_hashes:
        normalized = str(raw_h).strip().lower()
        if not _valid_sha256(normalized):
            raise PortablePipelineError(
                "COHORT_EXCLUSIONS_INVALID",
                "An entry in excluded_source_hashes is not a valid 64-character hex SHA-256.",
            )
        raw_list.append(normalized)

    if len(raw_list) != len(set(raw_list)):
        raise PortablePipelineError(
            "COHORT_EXCLUSIONS_INVALID",
            "Duplicate hashes detected in excluded_source_hashes.",
        )

    excluded_list = list(raw_list)

    if config.pilot_provenance_root is not None:
        prov_hashes: list[str] = []
        for number in (1, 2):
            prov_path = (
                config.pilot_provenance_root
                / f"pilot_resample_0{number}"
                / "resampling_provenance.json"
            )
            if not prov_path.is_file() or prov_path.is_symlink():
                raise PortablePipelineError(
                    "COHORT_EXCLUSIONS_INVALID",
                    "Configured pilot provenance file is missing or unsafe.",
                )
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            src_hash = str(
                prov.get("integrity", {}).get("source_image_sha256", "")
            ).lower()
            if not _valid_sha256(src_hash):
                raise PortablePipelineError(
                    "COHORT_EXCLUSIONS_INVALID",
                    "Pilot provenance source_image_sha256 is invalid.",
                )
            prov_hashes.append(src_hash)
        if len(set(prov_hashes)) != EXPECTED_PILOTS:
            raise PortablePipelineError(
                "COHORT_EXCLUSIONS_INVALID",
                "Pilot provenance files did not resolve two distinct source hashes.",
            )
        for h in prov_hashes:
            if h not in excluded_list:
                excluded_list.append(h)

    if require_full_cohort and len(excluded_list) != EXPECTED_PILOTS:
        raise PortablePipelineError(
            "COHORT_EXCLUSIONS_INVALID",
            f"Full-cohort mode requires exactly {EXPECTED_PILOTS} unique excluded "
            f"historical pilot source SHA-256 hashes (received {len(excluded_list)}). "
            "Provide them via private runtime config or BTL_EXCLUDED_SOURCE_HASHES.",
        )

    excluded_hashes: set[str] = set()
    excluded_image_ids: set[str] = set()
    excluded_subjects: set[str] = set()

    lower_col = merged["output_sha256"].str.lower()
    for src_hash in excluded_list:
        matches = merged[lower_col == src_hash]
        if len(matches) != 1:
            raise PortablePipelineError(
                "COHORT_EXCLUSIONS_INVALID",
                "An excluded source SHA-256 did not uniquely match a manifest row.",
            )
        match_idx = matches.index[0]
        if not bool(approved_mask.loc[match_idx]):
            raise PortablePipelineError(
                "COHORT_EXCLUSIONS_INVALID",
                "An excluded source SHA-256 matched a non-approved manifest row.",
            )
        row = matches.iloc[0]
        excluded_hashes.add(src_hash)
        excluded_image_ids.add(str(row["image_id"]))
        excluded_subjects.add(str(row["subject_download"]))

    if len(excluded_image_ids) != len(excluded_hashes) or len(excluded_subjects) != len(
        excluded_hashes
    ):
        raise PortablePipelineError(
            "COHORT_EXCLUSIONS_INVALID",
            "Excluded source hashes do not map to distinct image_id and subject_id records.",
        )

    if require_full_cohort and (
        len(excluded_image_ids) != EXPECTED_PILOTS
        or len(excluded_subjects) != EXPECTED_PILOTS
    ):
        raise PortablePipelineError(
            "COHORT_EXCLUSIONS_INVALID",
            f"Expected {EXPECTED_PILOTS} distinct excluded image/subject records.",
        )

    return excluded_hashes, excluded_image_ids, excluded_subjects


def load_manifest_candidates(
    config: RuntimeConfig,
    *,
    require_full_cohort: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and join the three ADNI MRI manifests portably.

    Fails closed for the exact 147-candidate cohort by default
    (``require_full_cohort=True``). Setting ``require_full_cohort=False`` is
    intended exclusively for synthetic unit tests or isolated development.
    """
    for label, path in (
        ("download manifest", config.download_manifest),
        ("selected manifest", config.selected_manifest),
        ("conversion manifest", config.conversion_manifest),
    ):
        _require_regular_file(path, label)
        if _has_symlink_ancestor(path):
            raise PortablePipelineError(
                "MANIFEST_UNSAFE",
                f"{label} has a symbolic-link ancestor.",
            )

    download = pd.read_csv(config.download_manifest, dtype=str, keep_default_na=False)
    selected = pd.read_csv(config.selected_manifest, dtype=str, keep_default_na=False)
    conversion = pd.read_csv(config.conversion_manifest, dtype=str, keep_default_na=False)

    required_columns = {
        "download": {
            "image_id",
            "subject_id",
            "download_status",
            "nifti_validation_status",
            "dicom_validation_status",
            "conversion_status",
            "series_type",
            "mri_protocol_phase",
            "acquisition_type",
        },
        "selected": {
            "image_id",
            "subject_id",
            "selection_rule_status",
            "date_delta_days",
        },
        "conversion": {
            "image_id",
            "subject_id",
            "conversion_status",
            "validation_status",
            "nifti_path",
            "output_sha256",
        },
    }

    for label, df in (
        ("download", download),
        ("selected", selected),
        ("conversion", conversion),
    ):
        if not required_columns[label].issubset(df.columns):
            raise PortablePipelineError(
                "MANIFEST_SCHEMA_INVALID",
                f"Manifest '{label}' is missing required columns.",
            )
        if df["image_id"].duplicated().any():
            raise PortablePipelineError(
                "MANIFEST_DUPLICATE_ID",
                f"Manifest '{label}' contains duplicate image_id rows.",
            )
        if df["subject_id"].duplicated().any():
            raise PortablePipelineError(
                "MANIFEST_DUPLICATE_SUBJECT",
                f"Manifest '{label}' contains duplicate subject_id rows.",
            )

    conv_hashes_lower = conversion["output_sha256"].str.strip().str.lower()
    if conv_hashes_lower.duplicated().any():
        raise PortablePipelineError(
            "MANIFEST_DUPLICATE_HASH",
            "Conversion manifest contains duplicate output_sha256 rows.",
        )

    d = download[sorted(required_columns["download"])].rename(
        columns={
            "subject_id": "subject_download",
            "conversion_status": "conversion_status_download",
        }
    )
    s = selected[sorted(required_columns["selected"])].rename(
        columns={"subject_id": "subject_selected"}
    )
    c = conversion[sorted(required_columns["conversion"])].rename(
        columns={"subject_id": "subject_conversion"}
    )

    merged = d.merge(s, on="image_id", how="outer", validate="one_to_one", indicator="selection_join")
    merged = merged.merge(c, on="image_id", how="outer", validate="one_to_one", indicator="conversion_join")

    if not (merged["selection_join"] == "both").all() or not (merged["conversion_join"] == "both").all():
        raise PortablePipelineError(
            "MANIFEST_JOIN_INVALID",
            "Cross-manifest 1-to-1 image_id join is incomplete.",
        )
    if require_full_cohort and len(merged) != EXPECTED_TOTAL:
        raise PortablePipelineError(
            "COHORT_CARDINALITY_MISMATCH",
            f"Expected {EXPECTED_TOTAL} matched manifest records; found {len(merged)}.",
        )

    subject_consistent = (
        (merged["subject_download"] != "")
        & (merged["subject_download"] == merged["subject_selected"])
        & (merged["subject_download"] == merged["subject_conversion"])
    )
    if not subject_consistent.all():
        raise PortablePipelineError(
            "MANIFEST_SUBJECT_MISMATCH",
            "Subject identity mismatch detected across manifests.",
        )

    approved = merged["selection_rule_status"] == APPROVED_RULE
    pending = merged["selection_rule_status"].str.contains(
        "PENDING TEAM APPROVAL", case=False, regex=False
    )
    expected_approved = EXPECTED_TOTAL - EXPECTED_PENDING_APPROVAL
    if require_full_cohort:
        if int(pending.sum()) != EXPECTED_PENDING_APPROVAL:
            raise PortablePipelineError(
                "COHORT_CARDINALITY_MISMATCH",
                f"Expected {EXPECTED_PENDING_APPROVAL} PENDING TEAM APPROVAL row; "
                f"found {int(pending.sum())}.",
            )
        if int(approved.sum()) != expected_approved:
            raise PortablePipelineError(
                "COHORT_CARDINALITY_MISMATCH",
                f"Expected {expected_approved} approved manifest rows; "
                f"found {int(approved.sum())}.",
            )

    conversion_ok = (merged["conversion_status"] == "CONVERTED") & (
        merged["validation_status"] == "PASS"
    )
    series_ok = (
        (merged["series_type"] == "T1w")
        & (merged["mri_protocol_phase"] == "ADNI3")
        & (merged["acquisition_type"] == "3D")
    )
    hash_ok = merged["output_sha256"].str.lower().str.fullmatch(r"[0-9a-f]{64}")

    excluded_hashes, excluded_image_ids, excluded_subjects = _load_excluded_pilot_hashes(
        config,
        merged,
        approved,
        require_full_cohort=require_full_cohort,
    )

    eligible_mask = (
        approved
        & conversion_ok
        & series_ok
        & hash_ok
        & ~merged["subject_download"].isin(excluded_subjects)
        & ~merged["image_id"].isin(excluded_image_ids)
        & ~merged["output_sha256"].str.lower().isin(excluded_hashes)
    )
    candidates = merged[eligible_mask].copy().reset_index(drop=True)

    if candidates["image_id"].duplicated().any():
        raise PortablePipelineError(
            "MANIFEST_DUPLICATE_ID",
            "Duplicate image_id detected in eligible candidates.",
        )
    if candidates["subject_download"].duplicated().any():
        raise PortablePipelineError(
            "MANIFEST_DUPLICATE_SUBJECT",
            "Duplicate subject_id detected in eligible candidates.",
        )
    if candidates["output_sha256"].str.lower().duplicated().any():
        raise PortablePipelineError(
            "MANIFEST_DUPLICATE_HASH",
            "Duplicate output_sha256 detected in eligible candidates.",
        )

    if require_full_cohort and len(candidates) != EXPECTED_CANDIDATES:
        raise PortablePipelineError(
            "COHORT_CARDINALITY_MISMATCH",
            f"Expected exactly {EXPECTED_CANDIDATES} eligible MRI candidates after "
            f"exclusions; found {len(candidates)}.",
        )

    summary = {
        "manifest_total": int(len(merged)),
        "approved_count": int(approved.sum()),
        "pending_approval_count": int(pending.sum()),
        "excluded_hash_count": int(len(excluded_hashes)),
        "excluded_subject_count": int(len(excluded_subjects)),
        "eligible_candidates": int(len(candidates)),
        "full_cohort_enforced": bool(require_full_cohort),
    }
    return candidates, summary


def select_pilot_candidate(
    candidates: pd.DataFrame,
    *,
    candidate_sha256: str | None = None,
    candidate_index: int | None = None,
) -> pd.DataFrame:
    """Select exactly one MRI candidate deterministically without using participant IDs."""
    if candidate_sha256 and candidate_index is not None:
        raise ValueError("Provide either candidate_sha256 or candidate_index, not both.")
    if candidate_sha256:
        target = candidate_sha256.strip().lower()
        if not _valid_sha256(target):
            raise ValueError("candidate_sha256 must be a valid 64-character hex SHA256.")
        matched = candidates[candidates["output_sha256"].str.lower() == target]
        if len(matched) != 1:
            raise RuntimeError(
                f"Expected exactly 1 candidate matching candidate_sha256; found {len(matched)}."
            )
        return matched.reset_index(drop=True)

    index = 0 if candidate_index is None else int(candidate_index)
    ordered = candidates.sort_values(by="output_sha256", kind="mergesort").reset_index(drop=True)
    if index < 0 or index >= len(ordered):
        raise IndexError(
            f"candidate_index {index} out of range for {len(ordered)} eligible candidates."
        )
    return ordered.iloc[[index]].reset_index(drop=True)


def run_portable_source_preflight(
    candidates: pd.DataFrame, config: RuntimeConfig
) -> dict[str, int]:
    """Verify candidate NIfTI SHA-256 and headers without loading voxel arrays."""
    hash_ok = 0
    header_ok = 0
    metadata_ok = 0
    total = len(candidates)

    for _, row in candidates.iterrows():
        source = resolve_portable_candidate_nifti(config, row)
        expected_hash = str(row["output_sha256"]).lower()
        if not _valid_sha256(expected_hash):
            raise RuntimeError("Invalid output_sha256 in manifest.")
        if sha256_file(source).lower() != expected_hash:
            raise RuntimeError("Native MRI SHA256 mismatch against manifest.")
        hash_ok += 1

        img = nib.load(str(source))
        shape = tuple(int(x) for x in img.shape)
        affine = img.affine
        zooms = tuple(float(x) for x in img.header.get_zooms()[:3])
        if len(shape) != 3 or any(x <= 0 for x in shape):
            raise RuntimeError("Candidate NIfTI is not a valid 3D volume.")
        if affine.shape != (4, 4) or not bool(np.isfinite(affine).all()):
            raise RuntimeError("Candidate NIfTI affine is invalid.")
        if abs(float(np.linalg.det(affine[:3, :3]))) <= 1e-8:
            raise RuntimeError("Candidate NIfTI affine is singular.")
        if len(zooms) != 3 or any(not math.isfinite(x) or x <= 0 for x in zooms):
            raise RuntimeError("Candidate NIfTI voxel zooms are invalid.")
        qform, qcode = img.header.get_qform(coded=True)
        sform, scode = img.header.get_sform(coded=True)
        if int(qcode) <= 0 and int(scode) <= 0:
            raise RuntimeError("Candidate NIfTI lacks valid qform/sform.")
        if int(qcode) > 0 and int(scode) > 0:
            if not np.allclose(qform, sform, rtol=0, atol=1e-4):
                raise RuntimeError("Candidate NIfTI qform and sform disagree.")
        header_ok += 1

        if (
            row["series_type"] != "T1w"
            or row["mri_protocol_phase"] != "ADNI3"
            or row["acquisition_type"] != "3D"
        ):
            raise RuntimeError("Candidate series metadata is not T1w/ADNI3/3D.")
        metadata_ok += 1

    return {
        "total": total,
        "hash_ok": hash_ok,
        "header_ok": header_ok,
        "metadata_ok": metadata_ok,
    }


def build_portable_stage_command(
    stage_name: str,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
    *,
    python_executable: str | None = None,
) -> list[str]:
    """Construct OS-independent CLI commands for each shared pipeline stage."""
    if stage_name not in STAGE_ORDER:
        raise ValueError(f"Unknown pipeline stage: {stage_name}")
    repo = config.repo_root.resolve()
    py = python_executable or sys.executable
    source = Path(source_path)
    out = Path(sample_root)

    if stage_name == "synthstrip":
        return [
            py,
            str(repo / "scripts" / "preprocessing" / "run_synthstrip.py"),
            "--input",
            str(source),
            "--output-dir",
            str(out / "synthstrip"),
            "--timeout",
            "3600",
        ]
    if stage_name == "pca_r04":
        return [
            py,
            str(repo / "scripts" / "preprocessing" / "pca_geometry.py"),
            "--subject-image",
            str(out / "synthstrip" / "stripped.nii.gz"),
            "--subject-mask",
            str(out / "synthstrip" / "brain_mask.nii.gz"),
            "--reference-image",
            str(config.reference_image),
            "--reference-mask",
            str(config.reference_mask),
            "--output-dir",
            str(out / "pca_r04"),
        ]
    if stage_name == "resample":
        return [
            py,
            str(repo / "scripts" / "preprocessing" / "resample_mri.py"),
            "--source-image",
            str(source),
            "--subject-mask",
            str(out / "synthstrip" / "brain_mask.nii.gz"),
            "--reference-image",
            str(config.reference_image),
            "--reference-mask",
            str(config.reference_mask),
            "--transform",
            str(out / "pca_r04" / "r04_subject_to_fixed_ras.npy"),
            "--output-dir",
            str(out / "resample"),
        ]
    if stage_name == "zscore_crop":
        return [
            py,
            str(repo / "scripts" / "preprocessing" / "zscore_crop_mri.py"),
            "--intensity",
            str(out / "resample" / "resampled_intensity.nii.gz"),
            "--mask",
            str(out / "resample" / "resampled_brain_mask.nii.gz"),
            "--reference-image",
            str(config.reference_image),
            "--output-dir",
            str(out / "zscore_crop"),
        ]
    return [
        py,
        str(repo / "scripts" / "feature_extraction" / "run_medicalnet_portable.py"),
        "--volume",
        str(out / "zscore_crop" / "preprocessed.nii.gz"),
        "--mask",
        str(out / "zscore_crop" / "cropped_brain_mask.nii.gz"),
        "--preprocessing-provenance",
        str(out / "zscore_crop" / "zscore_crop_provenance.json"),
        "--checkpoint",
        str(config.medicalnet_checkpoint),
        "--output-dir",
        str(out / "medicalnet"),
        "--device",
        config.device,
    ]


def validate_portable_stage_outputs(
    stage_name: str,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
) -> None:
    """Validate stage artifacts and provenance using configured reference/checkpoint paths."""
    if stage_name not in STAGE_ARTIFACTS:
        raise ValueError(f"Unknown pipeline stage: {stage_name}")
    source_path = _require_regular_file(Path(source_path), "native source MRI")
    sample_root = Path(sample_root)

    for relative in STAGE_ARTIFACTS[stage_name]:
        path = sample_root / relative
        _require_regular_file(path, "stage artifact")
        if path.stat().st_size <= 0:
            raise RuntimeError("Stage artifact is empty.")

    ref_image = config.reference_image
    ref_mask = config.reference_mask
    checkpoint = config.medicalnet_checkpoint

    if stage_name == "synthstrip":
        stripped_path = sample_root / "synthstrip" / "stripped.nii.gz"
        mask_path = sample_root / "synthstrip" / "brain_mask.nii.gz"
        source_img = nib.load(str(source_path))
        stripped_img = nib.load(str(stripped_path))
        mask_img = nib.load(str(mask_path))
        if len(source_img.shape) != 3:
            raise RuntimeError("Native source MRI is not 3D.")
        if tuple(stripped_img.shape) != tuple(source_img.shape):
            raise RuntimeError("SynthStrip image shape differs from source.")
        if tuple(mask_img.shape) != tuple(source_img.shape):
            raise RuntimeError("SynthStrip mask shape differs from source.")
        _check_affine(stripped_img.affine, source_img.affine, "SynthStrip image")
        _check_affine(mask_img.affine, source_img.affine, "SynthStrip mask")
        _load_mask(mask_path, tuple(source_img.shape))
        return

    if stage_name == "pca_r04":
        provenance = _read_pass_provenance(sample_root / "pca_r04" / "pca_r04_provenance.json")
        transform_path = sample_root / "pca_r04" / "r04_subject_to_fixed_ras.npy"
        _assert_integrity_hashes(
            provenance,
            {
                "subject_image_sha256": sample_root / "synthstrip" / "stripped.nii.gz",
                "subject_mask_sha256": sample_root / "synthstrip" / "brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "fixed_reference_mask_sha256": ref_mask,
                "transform_sha256": transform_path,
            },
        )
        transform = np.load(transform_path, allow_pickle=False)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise RuntimeError("R04 transform is not a finite 4x4 matrix.")
        rotation = np.asarray(transform[:3, :3], dtype=np.float64)
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
            raise RuntimeError("R04 rotation is not orthogonal.")
        if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-5, rel_tol=0):
            raise RuntimeError("R04 rotation determinant is not +1.")
        r04 = provenance.get("r04", {})
        if (
            r04.get("transform_direction") != "subject_physical_RAS_to_fixed_physical_RAS"
            or r04.get("no_reflection") is not True
        ):
            raise RuntimeError("R04 provenance convention mismatch.")
        if not np.allclose(np.asarray(r04.get("transform_matrix"), dtype=np.float64), transform, atol=1e-10, rtol=0):
            raise RuntimeError("R04 transform differs from provenance.")
        return

    if stage_name == "resample":
        provenance = _read_pass_provenance(sample_root / "resample" / "resampling_provenance.json")
        intensity_path = sample_root / "resample" / "resampled_intensity.nii.gz"
        mask_path = sample_root / "resample" / "resampled_brain_mask.nii.gz"
        transform_path = sample_root / "pca_r04" / "r04_subject_to_fixed_ras.npy"
        _assert_integrity_hashes(
            provenance,
            {
                "source_image_sha256": source_path,
                "subject_mask_sha256": sample_root / "synthstrip" / "brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "fixed_reference_mask_sha256": ref_mask,
                "transform_sha256": transform_path,
                "resampled_intensity_sha256": intensity_path,
                "resampled_mask_sha256": mask_path,
            },
        )
        reference_img = nib.load(str(_require_regular_file(ref_image, "fixed MNI reference")))
        intensity_img = nib.load(str(intensity_path))
        mask_img = nib.load(str(mask_path))
        if tuple(reference_img.shape) != EXPECTED_FIXED_SHAPE:
            raise RuntimeError("Fixed reference shape is not the validated geometry.")
        if tuple(intensity_img.shape) != EXPECTED_FIXED_SHAPE or tuple(mask_img.shape) != EXPECTED_FIXED_SHAPE:
            raise RuntimeError("Resampled output shape mismatch.")
        _check_affine(intensity_img.affine, reference_img.affine, "Resampled intensity")
        _check_affine(mask_img.affine, reference_img.affine, "Resampled mask")
        if intensity_img.get_data_dtype() != np.dtype("float32"):
            raise RuntimeError("Resampled intensity datatype is not float32.")
        if mask_img.get_data_dtype() != np.dtype("uint8"):
            raise RuntimeError("Resampled mask datatype is not uint8.")
        intensity = np.asarray(intensity_img.dataobj, dtype=np.float32)
        if not np.isfinite(intensity).all():
            raise RuntimeError("Resampled intensity contains non-finite values.")
        _load_mask(mask_path, EXPECTED_FIXED_SHAPE)
        return

    if stage_name == "zscore_crop":
        provenance = _read_pass_provenance(sample_root / "zscore_crop" / "zscore_crop_provenance.json")
        volume_path = sample_root / "zscore_crop" / "preprocessed.nii.gz"
        mask_path = sample_root / "zscore_crop" / "cropped_brain_mask.nii.gz"
        _assert_integrity_hashes(
            provenance,
            {
                "input_resampled_intensity_sha256": sample_root / "resample" / "resampled_intensity.nii.gz",
                "input_resampled_mask_sha256": sample_root / "resample" / "resampled_brain_mask.nii.gz",
                "fixed_reference_image_sha256": ref_image,
                "preprocessed_volume_sha256": volume_path,
                "cropped_mask_sha256": mask_path,
            },
        )
        volume_img = nib.load(str(volume_path))
        mask_img = nib.load(str(mask_path))
        if tuple(volume_img.shape) != EXPECTED_CROP_SHAPE or tuple(mask_img.shape) != EXPECTED_CROP_SHAPE:
            raise RuntimeError("Fixed Crop v2 output shape mismatch.")
        if volume_img.get_data_dtype() != np.dtype("float32"):
            raise RuntimeError("Cropped volume datatype is not float32.")
        if mask_img.get_data_dtype() != np.dtype("uint8"):
            raise RuntimeError("Cropped mask datatype is not uint8.")
        reference_img = nib.load(str(_require_regular_file(ref_image, "fixed MNI reference")))
        expected_affine = np.asarray(reference_img.affine, dtype=np.float64).copy()
        start = np.asarray(EXPECTED_CROP_START, dtype=np.float64)
        expected_affine[:3, 3] = expected_affine[:3, :3] @ start + expected_affine[:3, 3]
        _check_affine(volume_img.affine, expected_affine, "Cropped volume")
        _check_affine(mask_img.affine, expected_affine, "Cropped mask")
        volume = np.asarray(volume_img.dataobj, dtype=np.float32)
        mask = _load_mask(mask_path, EXPECTED_CROP_SHAPE)
        if not np.isfinite(volume).all() or np.any(volume[mask == 0] != 0):
            raise RuntimeError("Cropped volume is non-finite or has nonzero background.")
        crop = provenance.get("crop", {})
        if (
            crop.get("name") != "Fixed Crop v2"
            or crop.get("start") != list(EXPECTED_CROP_START)
            or crop.get("stop_exclusive") != [179, 217, 175]
            or crop.get("shape") != list(EXPECTED_CROP_SHAPE)
        ):
            raise RuntimeError("Crop provenance does not match Fixed Crop v2.")
        return

    if stage_name == "medicalnet":
        provenance = _read_pass_provenance(sample_root / "medicalnet" / "medicalnet_provenance.json")
        embedding_path = sample_root / "medicalnet" / "embedding.npy"
        integrity = provenance.get("integrity", {})
        input_metadata = provenance.get("input", {})
        for key, path in (
            ("sha256_volume", sample_root / "zscore_crop" / "preprocessed.nii.gz"),
            ("sha256_mask", sample_root / "zscore_crop" / "cropped_brain_mask.nii.gz"),
            ("sha256_preprocessing_provenance", sample_root / "zscore_crop" / "zscore_crop_provenance.json"),
        ):
            recorded = input_metadata.get(key)
            actual = sha256_file(_require_regular_file(path, f"MedicalNet input: {key}"))
            if not isinstance(recorded, str) or recorded.lower() != actual.lower():
                raise RuntimeError(f"MedicalNet input provenance mismatch: {key}.")
        if integrity.get("checkpoint_sha256") != sha256_file(
            _require_regular_file(checkpoint, "MedicalNet checkpoint")
        ):
            raise RuntimeError("MedicalNet checkpoint provenance mismatch.")
        if integrity.get("embedding_sha256") != sha256_file(embedding_path):
            raise RuntimeError("MedicalNet embedding provenance mismatch.")
        inference = provenance.get("inference", {})
        if (
            inference.get("embedding_dimension") != EXPECTED_EMBEDDING_DIM
            or inference.get("precision") != "float32"
            or inference.get("batch_size") != 1
            or inference.get("inference_mode") is not True
        ):
            raise RuntimeError("MedicalNet inference provenance mismatch.")
        embedding = np.load(embedding_path, allow_pickle=False)
        if (
            embedding.shape != (EXPECTED_EMBEDDING_DIM,)
            or embedding.dtype != np.dtype("float32")
            or not np.isfinite(embedding).all()
            or float(np.linalg.norm(embedding)) <= 0
        ):
            raise RuntimeError("MedicalNet embedding is invalid.")
        return


def build_portable_stage_input_hashes(
    stage_name: str,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
    expected_source_hash: str,
) -> dict[str, str]:
    """Hash direct stage inputs using RuntimeConfig paths."""
    paths: dict[str, Path] = {"source_image": Path(source_path)}
    sample_root = Path(sample_root)

    if stage_name == "synthstrip":
        pass
    elif stage_name == "pca_r04":
        paths.update(
            {
                "synthstrip_stripped": sample_root / "synthstrip" / "stripped.nii.gz",
                "synthstrip_mask": sample_root / "synthstrip" / "brain_mask.nii.gz",
                "fixed_reference_image": config.reference_image,
                "fixed_reference_mask": config.reference_mask,
            }
        )
    elif stage_name == "resample":
        paths.update(
            {
                "synthstrip_mask": sample_root / "synthstrip" / "brain_mask.nii.gz",
                "fixed_reference_image": config.reference_image,
                "fixed_reference_mask": config.reference_mask,
                "r04_transform": sample_root / "pca_r04" / "r04_subject_to_fixed_ras.npy",
            }
        )
    elif stage_name == "zscore_crop":
        paths.update(
            {
                "resampled_intensity": sample_root / "resample" / "resampled_intensity.nii.gz",
                "resampled_mask": sample_root / "resample" / "resampled_brain_mask.nii.gz",
                "fixed_reference_image": config.reference_image,
            }
        )
    elif stage_name == "medicalnet":
        paths.update(
            {
                "preprocessed_volume": sample_root / "zscore_crop" / "preprocessed.nii.gz",
                "cropped_mask": sample_root / "zscore_crop" / "cropped_brain_mask.nii.gz",
                "preprocessing_provenance": sample_root / "zscore_crop" / "zscore_crop_provenance.json",
                "medicalnet_checkpoint": config.medicalnet_checkpoint,
            }
        )
    else:
        raise ValueError(f"Unknown pipeline stage: {stage_name}")

    result = {
        k: sha256_file(_require_regular_file(p, f"stage input '{k}'"))
        for k, p in paths.items()
    }
    if result["source_image"].lower() != str(expected_source_hash).lower():
        raise RuntimeError("Native source hash changed during execution.")
    return result


def run_portable_stage_process(
    stage_name: str,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
    *,
    synthstrip_localappdata: Path | None = None,
    timeout_seconds: float | None = None,
) -> None:
    """Execute one shared pipeline stage in an isolated process tree."""
    command = build_portable_stage_command(stage_name, config, source_path, sample_root)
    timeout = (
        STAGE_TIMEOUT_SECONDS[stage_name]
        if timeout_seconds is None
        else float(timeout_seconds)
    )
    env = os.environ.copy()
    repo_str = str(config.repo_root.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_str + (os.pathsep + existing_pp if existing_pp else "")
    if stage_name == "synthstrip" and synthstrip_localappdata is not None:
        env["LOCALAPPDATA"] = str(synthstrip_localappdata)

    try:
        result = run_process_tree(
            command,
            cwd=config.repo_root.resolve(),
            timeout=timeout,
            env=env,
        )
    except ProcessTimeoutError as exc:
        tail = _sanitize_child_text(
            (exc.stderr or "") + "\n" + (exc.stdout or ""),
            config.repo_root,
            source_path,
            sample_root,
        )
        msg = f"Stage '{stage_name}' exceeded timeout ({timeout:g}s)."
        if tail.strip():
            msg += f"\n{tail}"
        raise StageExecutionError(msg) from exc

    if result.returncode != 0:
        tail = _sanitize_child_text(
            (result.stderr or "") + "\n" + (result.stdout or ""),
            config.repo_root,
            source_path,
            sample_root,
        )
        raise StageExecutionError(
            f"Stage '{stage_name}' failed with exit code {result.returncode}.\n{tail}"
        )


def execute_portable_candidate(
    *,
    config: RuntimeConfig,
    source_path: Path,
    sample_root: Path,
    expected_source_hash: str,
    scientific_stage_hashes: dict[str, str],
    synthstrip_localappdata: Path | None = None,
    stage_runner: Callable | None = None,
    stage_validator: Callable | None = None,
    checkpoint_committer: Callable = commit_stage_checkpoint,
) -> str:
    """Execute or resume a single MRI candidate using scientific stage fingerprints."""
    source_input = Path(source_path)
    sample_input = Path(sample_root)
    if source_input.is_symlink() or sample_input.is_symlink():
        raise RuntimeError("A source or output path is a symbolic link.")
    if _has_symlink_ancestor(source_input.parent) or _has_symlink_ancestor(sample_input.parent):
        raise RuntimeError("Source or output path has a symbolic-link ancestor.")

    resolved_source = _require_regular_file(source_input.resolve(strict=True), "native source MRI")
    resolved_sample = Path(os.path.abspath(str(sample_input)))
    if sha256_file(resolved_source).lower() != str(expected_source_hash).lower():
        raise RuntimeError("Native source MRI does not match approved manifest hash.")

    decision = inspect_stage_resume_state(
        resolved_sample, expected_source_hash, scientific_stage_hashes
    )
    state = decision.get("state")
    if state == "COMPLETE_VERIFIED":
        return state
    if state == "INCOMPLETE_BLOCKED":
        raise RuntimeError("Existing output state is incomplete or unsafe; refusing execution.")
    next_stage = decision.get("resume_stage")
    if next_stage not in STAGE_ORDER:
        raise RuntimeError("Resume decision has no valid next stage.")

    runner = stage_runner or (
        lambda st, cfg, src, out: run_portable_stage_process(
            st,
            cfg,
            src,
            out,
            synthstrip_localappdata=synthstrip_localappdata,
        )
    )
    validator = stage_validator or validate_portable_stage_outputs

    start_index = STAGE_ORDER.index(next_stage)
    for stage_name in STAGE_ORDER[start_index:]:
        stage_dir = resolved_sample / STAGE_OUTPUT_DIRS[stage_name]
        if stage_dir.exists() or stage_dir.is_symlink():
            raise RuntimeError("Next stage output directory already exists; refusing overwrite.")
        if stage_name in ("synthstrip", "resample"):
            if sha256_file(resolved_source).lower() != str(expected_source_hash).lower():
                raise RuntimeError("Native source MRI changed during execution.")

        input_hashes = build_portable_stage_input_hashes(
            stage_name, config, resolved_source, resolved_sample, expected_source_hash
        )
        runner(stage_name, config, resolved_source, resolved_sample)
        validator(stage_name, config, resolved_source, resolved_sample)
        checkpoint_committer(
            sample_root=resolved_sample,
            expected_source_hash=expected_source_hash,
            stage_name=stage_name,
            input_hashes=input_hashes,
            config_sha256=scientific_stage_hashes[stage_name],
            expected_config_hashes=scientific_stage_hashes,
        )

    final_decision = inspect_stage_resume_state(
        resolved_sample, expected_source_hash, scientific_stage_hashes
    )
    if final_decision.get("state") != "COMPLETE_VERIFIED":
        raise RuntimeError("All stages returned, but final checkpoint is not verified.")
    return "COMPLETE_VERIFIED"


def run_preflight(
    config: RuntimeConfig,
    *,
    candidates: pd.DataFrame | None = None,
    require_full_cohort: bool = True,
    check_gpu: bool = True,
) -> dict[str, Any]:
    """Comprehensive read-only preflight before any pilot or batch execution."""
    validate_safe_output_root(config)
    env_info = inspect_runtime_environment(require_gpu=config.require_gpu)
    if check_gpu and not env_info["gpu"]["gpu_ready"]:
        raise PortablePipelineError(
            "GPU_UNAVAILABLE",
            env_info["gpu"]["gpu_error"] or "CUDA GPU is required but unavailable.",
        )
    if env_info["missing_packages"]:
        raise PortablePipelineError(
            "MISSING_PACKAGES",
            "Missing required runtime packages: "
            + ", ".join(env_info["missing_packages"]),
        )

    asset_hashes = verify_static_assets(config)
    scientific = compute_scientific_fingerprints(config)
    scientific_stage_hashes = scientific["stage_fingerprints"]

    if candidates is None:
        loaded_candidates, manifest_summary = load_manifest_candidates(
            config, require_full_cohort=require_full_cohort
        )
    else:
        loaded_candidates = candidates
        manifest_summary = {"eligible_candidates": int(len(candidates))}

    source_metrics = run_portable_source_preflight(loaded_candidates, config)
    source_hashes = dict(
        zip(
            loaded_candidates["image_id"],
            loaded_candidates["output_sha256"].str.lower(),
        )
    )
    resume_states = classify_resume_states(
        loaded_candidates,
        config.batch_root,
        source_hashes,
        scientific_stage_hashes,
    )
    if resume_states.get("INCOMPLETE_BLOCKED", 0) > 0:
        raise PortablePipelineError(
            "RESUME_STATE_BLOCKED",
            "Preflight blocked: INCOMPLETE_BLOCKED candidate output(s) detected.",
        )

    return {
        "status": "PASS",
        "environment": env_info,
        "manifest_summary": manifest_summary,
        "source_preflight": source_metrics,
        "asset_hashes": asset_hashes,
        "scientific_fingerprint": {
            "scientific_config_sha256": scientific["scientific_config_sha256"],
            "overall_scientific_sha256": scientific["overall_scientific_sha256"],
            "stage_fingerprints": scientific_stage_hashes,
        },
        "resume_states": resume_states,
        "batch_namespace": config.batch_namespace,
    }


def execute_portable_run(
    config: RuntimeConfig,
    candidates: pd.DataFrame,
    *,
    stage_runner: Callable | None = None,
    stage_validator: Callable | None = None,
    checkpoint_committer: Callable = commit_stage_checkpoint,
    progress_callback: Callable[[int, int, str], None] | None = None,
    check_gpu: bool = True,
) -> dict[str, Any]:
    """Run guarded sequential execution (1 pilot or N-MRI batch) with lock & provenance."""
    preflight = run_preflight(
        config,
        candidates=candidates,
        require_full_cohort=False,
        check_gpu=check_gpu,
    )
    scientific_stage_hashes = preflight["scientific_fingerprint"]["stage_fingerprints"]
    records = [
        {
            "image_id": str(row["image_id"]),
            "source_hash": str(row["output_sha256"]).lower(),
            "source_path": resolve_portable_candidate_nifti(config, row),
        }
        for _, row in candidates.iterrows()
    ]

    with acquire_batch_lock(config.lock_file):
        validate_batch_output_plan(
            records,
            batch_root=config.batch_root,
            expected_config_hashes=scientific_stage_hashes,
        )
        synthstrip_base = None
        if stage_runner is None:
            synthstrip_base, _ = verify_and_prepare_synthstrip_runtime(
                config, stage_files=True
            )

        # Persist runtime provenance outside per-subject directories so exact
        # per-subject checkpoint tree validation remains strict.
        config.provenance_dir.mkdir(parents=True, exist_ok=True)
        prov_path = config.provenance_dir / f"{config.batch_namespace}_runtime_provenance.json"
        atomic_write_json(
            prov_path,
            collect_runtime_provenance(config, environment=preflight["environment"]),
        )

        total = len(records)
        completed = 0
        failed = 0
        failure_types: dict[str, int] = {}

        for index, record in enumerate(records, start=1):
            image_id = record["image_id"]
            source_path = record["source_path"]
            sample_root = config.batch_root / image_id
            try:
                state = execute_portable_candidate(
                    config=config,
                    source_path=source_path,
                    sample_root=sample_root,
                    expected_source_hash=record["source_hash"],
                    scientific_stage_hashes=scientific_stage_hashes,
                    synthstrip_localappdata=synthstrip_base,
                    stage_runner=stage_runner,
                    stage_validator=stage_validator,
                    checkpoint_committer=checkpoint_committer,
                )
            except KeyboardInterrupt:
                if progress_callback is not None:
                    progress_callback(index, total, "INTERRUPTED")
                raise
            except Exception as exc:
                failed += 1
                name = type(exc).__name__
                failure_types[name] = failure_types.get(name, 0) + 1
                if progress_callback is not None:
                    progress_callback(index, total, "FAILED")
            else:
                completed += 1
                if progress_callback is not None:
                    progress_callback(index, total, str(state))

    return {
        "total": total,
        "completed": completed,
        "failed": failed,
        "failure_types": failure_types,
        "batch_namespace": config.batch_namespace,
        "scientific_fingerprint": preflight["scientific_fingerprint"],
    }
