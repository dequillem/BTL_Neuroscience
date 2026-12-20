"""Cross-platform runtime configuration separated from scientific configuration.

Scientific parameters stay locked in ``configs/preprocessing_config.json`` and
are verified read-only. Environment-dependent paths, device selection, and
output namespaces are provided via a runtime JSON file or ``BTL_*`` environment
variables so the same shared pipeline runs on both Windows and Linux/Colab.

No participant identifiers are logged or stored by this module.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from scripts.run_pipeline import _has_symlink_ancestor

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
SCIENTIFIC_CONFIG_RELATIVE = Path("configs") / "preprocessing_config.json"

PROTECTED_REPO_SUBDIRS = frozenset(
    (
        "assets",
        "configs",
        "data",
        "deepsurv_mlp",
        "docs",
        "MedicalNet",
        "ml_classification",
        "notebooks",
        "Quick_Start",
        "scientific_report",
        "scripts",
        "tests",
    )
)

EXPECTED_SCIENTIFIC_INVARIANTS = {
    "reference_shape": [193, 229, 197],
    "reference_orientation": ["R", "A", "S"],
    "crop_name": "Fixed Crop v2",
    "crop_start": [14, 12, 0],
    "crop_stop_exclusive": [179, 217, 175],
    "crop_shape": [165, 205, 175],
    "norm_method": "mask_based_zscore",
    "norm_scope": "resampled_subject_mask_only",
    "norm_stats_dtype": "float64",
    "norm_dtype": "float32",
    "norm_ddof": 0,
    "norm_background": 0,
    "medicalnet_architecture": "3D ResNet-18",
    "medicalnet_embedding_dim": 512,
    "medicalnet_encoder_frozen": True,
    "medicalnet_checkpoint_sha256": (
        "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
    ),
    "synthstrip_mode": "GPU",
    "synthstrip_gpu_flag": "--gpu",
    "synthstrip_script_sha256": (
        "291c253ab2f7c0cbcb84afa769ae10909549537e727db5b92d268754b7cc7871"
    ),
    "synthstrip_model_sha256": (
        "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"
    ),
}

DEFAULT_MANIFEST_FILES = {
    "download": (
        Path("baseline") / "download" / "ADNI3_baseline_MRI_download_manifest_v2.csv"
    ),
    "selected": (
        Path("baseline") / "selected" / "ADNI3_selected_MRI_manifest.csv"
    ),
    "conversion": (
        Path("baseline") / "conversion" / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"
    ),
}

DEFAULT_REFERENCE_FILES = {
    "image": "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
    "mask": "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
}


def normalize_portable_path(raw: str | os.PathLike[str], base: Path | None = None) -> Path:
    """Parse Windows- or POSIX-style path strings safely without relying on CWD.

    Relative paths are resolved against ``base`` (if given). Absolute paths in
    the host OS syntax are returned expanded and normalized without requiring
    them to exist yet.
    """
    text = os.path.expandvars(os.path.expanduser(os.fspath(raw).strip()))
    if not text:
        raise ValueError("Path value must not be empty.")

    # Detect Windows-style absolute paths (drive letter or UNC) or POSIX roots.
    is_win_abs = bool(PureWindowsPath(text).is_absolute()) and (
        (len(text) >= 2 and text[1] == ":") or text.startswith("\\\\")
    )
    is_posix_abs = PurePosixPath(text).is_absolute()

    if is_win_abs or is_posix_abs:
        return Path(text)

    parts = [part for part in text.replace("\\", "/").split("/") if part and part != "."]
    rel = Path(*parts) if parts else Path(".")
    if base is not None:
        return base / rel
    return rel


def load_scientific_config(repo_root: Path) -> dict[str, Any]:
    """Load and verify the locked scientific configuration read-only."""
    repo_root = Path(repo_root).resolve()
    config_path = repo_root / SCIENTIFIC_CONFIG_RELATIVE
    if config_path.is_symlink() or not config_path.is_file():
        raise FileNotFoundError("Scientific configuration file is missing or unsafe.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Scientific configuration must be a JSON object.")

    ref = config.get("reference", {})
    crop = config.get("crop", {})
    norm = config.get("intensity_normalization", {})
    med = config.get("medicalnet", {})
    ss = config.get("synthstrip", {})

    checks = (
        (ref.get("shape") == EXPECTED_SCIENTIFIC_INVARIANTS["reference_shape"], "reference.shape"),
        (ref.get("orientation") == EXPECTED_SCIENTIFIC_INVARIANTS["reference_orientation"], "reference.orientation"),
        (crop.get("name") == EXPECTED_SCIENTIFIC_INVARIANTS["crop_name"], "crop.name"),
        (crop.get("start") == EXPECTED_SCIENTIFIC_INVARIANTS["crop_start"], "crop.start"),
        (crop.get("stop_exclusive") == EXPECTED_SCIENTIFIC_INVARIANTS["crop_stop_exclusive"], "crop.stop_exclusive"),
        (crop.get("shape") == EXPECTED_SCIENTIFIC_INVARIANTS["crop_shape"], "crop.shape"),
        (norm.get("method") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_method"], "intensity_normalization.method"),
        (norm.get("scope") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_scope"], "intensity_normalization.scope"),
        (norm.get("statistics_dtype") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_stats_dtype"], "intensity_normalization.statistics_dtype"),
        (norm.get("dtype") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_dtype"], "intensity_normalization.dtype"),
        (norm.get("ddof") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_ddof"], "intensity_normalization.ddof"),
        (norm.get("background") == EXPECTED_SCIENTIFIC_INVARIANTS["norm_background"], "intensity_normalization.background"),
        (med.get("architecture") == EXPECTED_SCIENTIFIC_INVARIANTS["medicalnet_architecture"], "medicalnet.architecture"),
        (med.get("embedding_dimension") == EXPECTED_SCIENTIFIC_INVARIANTS["medicalnet_embedding_dim"], "medicalnet.embedding_dimension"),
        (med.get("encoder_frozen") is EXPECTED_SCIENTIFIC_INVARIANTS["medicalnet_encoder_frozen"], "medicalnet.encoder_frozen"),
        (str(med.get("checkpoint_sha256", "")).lower() == EXPECTED_SCIENTIFIC_INVARIANTS["medicalnet_checkpoint_sha256"], "medicalnet.checkpoint_sha256"),
        (ss.get("mode") == EXPECTED_SCIENTIFIC_INVARIANTS["synthstrip_mode"], "synthstrip.mode"),
        (ss.get("gpu_flag") == EXPECTED_SCIENTIFIC_INVARIANTS["synthstrip_gpu_flag"], "synthstrip.gpu_flag"),
        (str(ss.get("script_sha256", "")).lower() == EXPECTED_SCIENTIFIC_INVARIANTS["synthstrip_script_sha256"], "synthstrip.script_sha256"),
        (str(ss.get("model_sha256", "")).lower() == EXPECTED_SCIENTIFIC_INVARIANTS["synthstrip_model_sha256"], "synthstrip.model_sha256"),
    )
    failed = [name for ok, name in checks if not ok]
    if failed:
        raise RuntimeError(
            "Scientific configuration invariant mismatch: " + ", ".join(failed)
        )
    return config


@dataclass(frozen=True)
class RuntimeConfig:
    """Environment-dependent runtime paths and execution settings."""

    repo_root: Path
    input_root: Path
    manifest_root: Path
    download_manifest: Path
    selected_manifest: Path
    conversion_manifest: Path
    output_root: Path
    batch_namespace: str
    temp_dir: Path
    synthstrip_assets_dir: Path
    synthstrip_runtime_dir: Path
    reference_dir: Path
    reference_image: Path
    reference_mask: Path
    medicalnet_checkpoint: Path
    device: str = "cuda"
    require_gpu: bool = True
    protect_production_batch: bool = True
    pilot_provenance_root: Path | None = None
    excluded_source_hashes: tuple[str, ...] = ()

    @property
    def batch_root(self) -> Path:
        return self.output_root / self.batch_namespace

    @property
    def provenance_dir(self) -> Path:
        return self.output_root / "_provenance"

    @property
    def lock_file(self) -> Path:
        return self.output_root / f".{self.batch_namespace}.lock"

    def to_sanitized_dict(self) -> dict[str, Any]:
        """Return non-sensitive runtime settings for provenance records."""
        return {
            "batch_namespace": self.batch_namespace,
            "device": self.device,
            "require_gpu": self.require_gpu,
            "protect_production_batch": self.protect_production_batch,
            "excluded_source_hash_count": len(self.excluded_source_hashes),
            "pilot_provenance_configured": self.pilot_provenance_root is not None,
        }


def _default_output_root(env: Mapping[str, str], os_name: str) -> Path:
    if os_name == "nt":
        local_appdata = env.get("LOCALAPPDATA")
        if local_appdata:
            return Path(local_appdata) / "BTL_Neuroscience" / "adni_mri"
    xdg_data = env.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "BTL_Neuroscience" / "adni_mri"
    return Path(tempfile.gettempdir()) / "BTL_Neuroscience" / "adni_mri"


def _default_temp_dir(env: Mapping[str, str]) -> Path:
    for key in ("BTL_TEMP_DIR", "TMPDIR", "TEMP", "TMP"):
        value = env.get(key)
        if value:
            return Path(value) / "BTL_Neuroscience"
    return Path(tempfile.gettempdir()) / "BTL_Neuroscience"


def _pick_value(
    key: str,
    env_key: str,
    raw_config: Mapping[str, Any],
    env: Mapping[str, str],
) -> Any:
    env_val = env.get(env_key)
    if env_val is not None and str(env_val).strip() != "":
        return env_val
    return raw_config.get(key)


def load_runtime_config(
    config_path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    os_name: str | None = None,
) -> RuntimeConfig:
    """Resolve RuntimeConfig from JSON file, environment variables, and overrides.

    Precedence (highest to lowest):
      1. Explicit ``overrides`` dict
      2. ``BTL_*`` environment variables
      3. Runtime JSON file (``config_path`` or ``BTL_RUNTIME_CONFIG``)
      4. Portable platform-aware defaults
    """
    env_map = dict(os.environ if env is None else env)
    active_os = os.name if os_name is None else os_name

    resolved_cfg_path = config_path or env_map.get("BTL_RUNTIME_CONFIG")
    raw: dict[str, Any] = {}
    if resolved_cfg_path:
        cfg_file = Path(resolved_cfg_path).expanduser()
        if cfg_file.is_symlink() or not cfg_file.is_file():
            raise FileNotFoundError("Runtime configuration file is missing or unsafe.")
        loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Runtime configuration JSON must be an object.")
        raw.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                raw[k] = v

    # Allow overrides to take highest precedence even over env vars.
    override_keys = {k for k, v in (overrides or {}).items() if v is not None}

    def get_opt(key: str, env_key: str) -> Any:
        if key in override_keys:
            return raw[key]
        return _pick_value(key, env_key, raw, env_map)

    repo_val = get_opt("repo_root", "BTL_REPO_ROOT")
    if repo_val is None or str(repo_val).strip() in ("", "."):
        repo_root = REPO_ROOT_DEFAULT
    else:
        repo_root = normalize_portable_path(repo_val, base=REPO_ROOT_DEFAULT)
    if repo_root.exists():
        repo_root = repo_root.resolve()

    input_val = get_opt("input_root", "BTL_INPUT_ROOT")
    input_root = (
        normalize_portable_path(input_val, base=repo_root)
        if input_val is not None
        else repo_root / "data" / "processed" / "mri" / "nifti" / "ADNI3_BASELINE_DOWNLOAD_V1"
    )

    manifest_root_val = get_opt("manifest_root", "BTL_MANIFEST_ROOT")
    manifest_root = (
        normalize_portable_path(manifest_root_val, base=repo_root)
        if manifest_root_val is not None
        else repo_root / "data" / "manifests" / "mri"
    )

    def resolve_manifest(key: str, env_key: str, default_rel: Path) -> Path:
        val = get_opt(key, env_key)
        if val is not None:
            return normalize_portable_path(val, base=manifest_root)
        # Support either hierarchical manifest_root/baseline/<kind>/... or flat manifest_root/<filename>
        nested = manifest_root / default_rel
        if nested.exists():
            return nested
        flat = manifest_root / default_rel.name
        if flat.exists():
            return flat
        return nested

    download_manifest = resolve_manifest(
        "download_manifest", "BTL_DOWNLOAD_MANIFEST", DEFAULT_MANIFEST_FILES["download"]
    )
    selected_manifest = resolve_manifest(
        "selected_manifest", "BTL_SELECTED_MANIFEST", DEFAULT_MANIFEST_FILES["selected"]
    )
    conversion_manifest = resolve_manifest(
        "conversion_manifest", "BTL_CONVERSION_MANIFEST", DEFAULT_MANIFEST_FILES["conversion"]
    )

    output_val = get_opt("output_root", "BTL_OUTPUT_ROOT")
    output_root = (
        normalize_portable_path(output_val)
        if output_val is not None
        else _default_output_root(env_map, active_os)
    )

    namespace_val = get_opt("batch_namespace", "BTL_BATCH_NAMESPACE")
    batch_namespace = str(namespace_val).strip() if namespace_val else "colab_batch_v1"
    if not batch_namespace or any(ch in batch_namespace for ch in ("/", "\\", "..", " ")):
        raise ValueError("Invalid batch_namespace.")

    temp_val = get_opt("temp_dir", "BTL_TEMP_DIR")
    temp_dir = (
        normalize_portable_path(temp_val)
        if temp_val is not None
        else _default_temp_dir(env_map)
    )

    synthstrip_assets_val = get_opt("synthstrip_assets_dir", "BTL_SYNTHSTRIP_ASSETS_DIR")
    synthstrip_assets_dir = (
        normalize_portable_path(synthstrip_assets_val, base=repo_root)
        if synthstrip_assets_val is not None
        else repo_root / "assets" / "public" / "synthstrip"
    )

    synthstrip_runtime_val = get_opt("synthstrip_runtime_dir", "BTL_SYNTHSTRIP_RUNTIME_DIR")
    synthstrip_runtime_dir = (
        normalize_portable_path(synthstrip_runtime_val)
        if synthstrip_runtime_val is not None
        else temp_dir / "synthstrip_runtime"
    )

    ref_dir_val = get_opt("reference_dir", "BTL_REFERENCE_DIR")
    reference_dir = (
        normalize_portable_path(ref_dir_val, base=repo_root)
        if ref_dir_val is not None
        else repo_root / "data" / "reference"
    )

    ref_img_val = get_opt("reference_image", "BTL_REFERENCE_IMAGE")
    reference_image = (
        normalize_portable_path(ref_img_val, base=reference_dir)
        if ref_img_val is not None
        else reference_dir / DEFAULT_REFERENCE_FILES["image"]
    )

    ref_mask_val = get_opt("reference_mask", "BTL_REFERENCE_MASK")
    reference_mask = (
        normalize_portable_path(ref_mask_val, base=reference_dir)
        if ref_mask_val is not None
        else reference_dir / DEFAULT_REFERENCE_FILES["mask"]
    )

    checkpoint_val = get_opt("medicalnet_checkpoint", "BTL_MEDICALNET_CHECKPOINT")
    medicalnet_checkpoint = (
        normalize_portable_path(checkpoint_val, base=repo_root)
        if checkpoint_val is not None
        else repo_root / "results" / "pretrained_weights" / "resnet_18_23dataset.pth"
    )

    device_val = get_opt("device", "BTL_DEVICE")
    device = str(device_val).strip().lower() if device_val else "cuda"
    if device not in ("cuda",):
        raise ValueError(
            "Unsupported device for portable SynthStrip/MedicalNet pipeline: "
            f"'{device}'. CUDA GPU is required; CPU fallback is disabled."
        )

    require_gpu_val = get_opt("require_gpu", "BTL_REQUIRE_GPU")
    if isinstance(require_gpu_val, str):
        require_gpu = require_gpu_val.strip().lower() not in ("0", "false", "no")
    elif require_gpu_val is None:
        require_gpu = True
    else:
        require_gpu = bool(require_gpu_val)
    if not require_gpu:
        raise ValueError("CPU fallback is disabled; require_gpu must be True.")

    protect_val = get_opt("protect_production_batch", "BTL_PROTECT_PRODUCTION_BATCH")
    if isinstance(protect_val, str):
        protect_production_batch = protect_val.strip().lower() not in ("0", "false", "no")
    elif protect_val is None:
        protect_production_batch = True
    else:
        protect_production_batch = bool(protect_val)

    pilot_prov_val = get_opt("pilot_provenance_root", "BTL_PILOT_PROVENANCE_ROOT")
    pilot_provenance_root = (
        normalize_portable_path(pilot_prov_val)
        if pilot_prov_val is not None
        else None
    )

    excluded_raw = get_opt("excluded_source_hashes", "BTL_EXCLUDED_SOURCE_HASHES")
    if excluded_raw is None:
        excluded_hashes: tuple[str, ...] = ()
    elif isinstance(excluded_raw, str):
        stripped = excluded_raw.strip()
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if not isinstance(parsed, list):
                raise ValueError("BTL_EXCLUDED_SOURCE_HASHES JSON must be a list.")
            excluded_hashes = tuple(
                str(item).strip().lower() for item in parsed if str(item).strip()
            )
        else:
            excluded_hashes = tuple(
                item.strip().lower()
                for item in stripped.replace(";", ",").split(",")
                if item.strip()
            )
    elif isinstance(excluded_raw, (list, tuple)):
        excluded_hashes = tuple(
            str(item).strip().lower() for item in excluded_raw if str(item).strip()
        )
    else:
        raise ValueError("excluded_source_hashes must be a list or comma-separated string.")

    return RuntimeConfig(
        repo_root=repo_root,
        input_root=input_root,
        manifest_root=manifest_root,
        download_manifest=download_manifest,
        selected_manifest=selected_manifest,
        conversion_manifest=conversion_manifest,
        output_root=output_root,
        batch_namespace=batch_namespace,
        temp_dir=temp_dir,
        synthstrip_assets_dir=synthstrip_assets_dir,
        synthstrip_runtime_dir=synthstrip_runtime_dir,
        reference_dir=reference_dir,
        reference_image=reference_image,
        reference_mask=reference_mask,
        medicalnet_checkpoint=medicalnet_checkpoint,
        device=device,
        require_gpu=require_gpu,
        protect_production_batch=protect_production_batch,
        pilot_provenance_root=pilot_provenance_root,
        excluded_source_hashes=excluded_hashes,
    )


def _is_same_or_inside(child: Path, parent: Path) -> bool:
    try:
        child_abs = Path(os.path.abspath(str(child)))
        parent_abs = Path(os.path.abspath(str(parent)))
        return os.path.commonpath([str(child_abs), str(parent_abs)]) == str(parent_abs)
    except ValueError:
        return False


def validate_safe_output_root(config: RuntimeConfig) -> None:
    """Fail closed if output_root or batch_root could overwrite protected paths."""
    output_root = config.output_root
    batch_root = config.batch_root

    if config.protect_production_batch and config.batch_namespace == "batch_v1":
        raise RuntimeError(
            "Refusing to target production namespace 'batch_v1' while "
            "protect_production_batch is enabled. Use an isolated namespace "
            "such as 'colab_batch_v1' or 'colab_pilot_v1'."
        )

    for candidate in (output_root, batch_root):
        if candidate.is_symlink() or _has_symlink_ancestor(candidate):
            raise RuntimeError("Output root or batch root contains a symbolic link.")
        if candidate.exists() and not candidate.is_dir():
            raise RuntimeError("Output path exists and is not a directory.")

    if _is_same_or_inside(batch_root, config.input_root) or _is_same_or_inside(
        config.input_root, batch_root
    ):
        raise RuntimeError("Batch output root overlaps with MRI input root.")

    if _is_same_or_inside(batch_root, config.manifest_root) or _is_same_or_inside(
        config.manifest_root, batch_root
    ):
        raise RuntimeError("Batch output root overlaps with manifest root.")

    # Never allow ADNI derivatives to be written into tracked repository folders.
    if _is_same_or_inside(batch_root, config.repo_root):
        for subdir in PROTECTED_REPO_SUBDIRS:
            if _is_same_or_inside(batch_root, config.repo_root / subdir):
                raise RuntimeError(
                    "Refusing to write MRI outputs into a tracked repository directory."
                )
        if Path(os.path.abspath(str(batch_root))) == Path(
            os.path.abspath(str(config.repo_root))
        ):
            raise RuntimeError("Refusing to write MRI outputs to repository root.")

    if config.protect_production_batch:
        production_batch = output_root / "batch_v1"
        if _is_same_or_inside(batch_root, production_batch) or _is_same_or_inside(
            production_batch, batch_root
        ):
            raise RuntimeError(
                "Batch output root overlaps with protected production 'batch_v1'."
            )


def _posix_normalized(path: Path | str) -> str:
    raw = os.fspath(path).replace("\\", "/").strip()
    if not raw:
        return ""
    # Collapse duplicate slashes and trailing slash (except root "/").
    while "//" in raw:
        raw = raw.replace("//", "/")
    if len(raw) > 1 and raw.endswith("/"):
        raw = raw.rstrip("/")
    return raw


def is_drivefs_path(path: Path | str) -> bool:
    """Return True if path looks like a Google Colab DriveFS mount."""
    norm = _posix_normalized(path)
    return norm == "/content/drive" or norm.startswith("/content/drive/")


def is_ephemeral_colab_path(path: Path | str) -> bool:
    """Return True if path resides on ephemeral Colab container storage (/content or /tmp).

    Explicit user-mounted external volumes under ``/content/drive/...`` are not
    treated as ephemeral container disk, though DriveFS/FUSE locking and atomic
    replacement remain unvalidated until verified on live Colab.
    """
    norm = _posix_normalized(path)
    if not norm:
        return True
    if is_drivefs_path(norm):
        return False
    ephemeral_prefixes = ("/content", "/tmp", "/var/tmp", "/dev/shm")
    return any(
        norm == prefix or norm.startswith(prefix + "/")
        for prefix in ephemeral_prefixes
    )


def validate_colab_storage_policy(
    output_root: Path | str | None,
    *,
    mode: str,
    allow_ephemeral_pilot: bool = False,
    persistent_storage_acknowledged: bool = False,
) -> dict[str, Any]:
    """Enforce explicit storage policy for Colab pilot vs. full batch runs.

    - ``output_root`` must be explicitly configured (non-empty).
    - Ephemeral ``/content`` or ``/tmp`` storage is allowed for a disposable
      pilot ONLY when ``allow_ephemeral_pilot=True``.
    - Full batch execution blocks ephemeral storage and requires explicit
      ``persistent_storage_acknowledged=True``.
    - DriveFS/FUSE mounts are flagged with an explicit unvalidated-backend
      warning so users verify locking/atomic-replace behavior in live pilot
      before running a 147-MRI batch.
    """
    if mode not in ("pilot", "batch"):
        raise ValueError("Storage policy mode must be 'pilot' or 'batch'.")
    if output_root is None or not str(output_root).strip():
        raise ValueError(
            "OUTPUT_ROOT must be explicitly configured; no silent /content default is allowed."
        )

    ephemeral = is_ephemeral_colab_path(output_root)
    drivefs = is_drivefs_path(output_root)

    if mode == "pilot":
        if ephemeral and not allow_ephemeral_pilot:
            raise RuntimeError(
                "Ephemeral Colab storage (/content or /tmp) is blocked by default. "
                "Configure persistent user-authorized storage or explicitly set "
                "ALLOW_EPHEMERAL_PILOT_OUTPUT = True for a disposable pilot."
            )
    else:
        if ephemeral:
            raise RuntimeError(
                "Full batch execution cannot target ephemeral Colab storage (/content or /tmp) "
                "because checkpoints are lost on runtime reset. Configure persistent "
                "user-authorized storage."
            )
        if not persistent_storage_acknowledged:
            raise RuntimeError(
                "Full batch execution requires explicit persistent-storage acknowledgment "
                "(CONFIRM_PERSISTENT_BATCH_STORAGE = True)."
            )

    warnings: list[str] = []
    if drivefs:
        warnings.append(
            "DriveFS/FUSE detected: advisory flock, fsync, and atomic os.replace are "
            "NOT yet validated on live Colab DriveFS. Verify storage backend behavior "
            "during the single-MRI pilot before enabling full batch execution."
        )
    elif ephemeral:
        warnings.append(
            "Ephemeral container storage explicitly acknowledged for disposable pilot only; "
            "outputs will be lost when the Colab runtime resets."
        )

    return {
        "mode": mode,
        "ephemeral": ephemeral,
        "drivefs": drivefs,
        "drivefs_validated": False,
        "warnings": warnings,
    }
