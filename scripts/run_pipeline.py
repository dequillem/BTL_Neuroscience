import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import nibabel as nib
import numpy as np
import math


APPROVED_RULE = "Not needed - one QC-selected eligible record."
EXPECTED_TOTAL = 150
EXPECTED_PILOTS = 2
EXPECTED_PENDING_APPROVAL = 1
EXPECTED_CANDIDATES = 147
COMPLETION_SCHEMA = "BTL_ADNI_MRI_BATCH_COMPLETION_V1"

# Canonical per-subject output layout for a future batch executor.
STAGE_ARTIFACTS = {
    "synthstrip": (
        "synthstrip/stripped.nii.gz",
        "synthstrip/brain_mask.nii.gz",
    ),
    "pca_r04": (
        "pca_r04/r04_subject_to_fixed_ras.npy",
        "pca_r04/pca_r04_provenance.json",
    ),
    "resample": (
        "resample/resampled_intensity.nii.gz",
        "resample/resampled_brain_mask.nii.gz",
        "resample/resampling_provenance.json",
    ),
    "zscore_crop": (
        "zscore_crop/preprocessed.nii.gz",
        "zscore_crop/cropped_brain_mask.nii.gz",
        "zscore_crop/zscore_crop_provenance.json",
    ),
    "medicalnet": (
        "medicalnet/embedding.npy",
        "medicalnet/medicalnet_provenance.json",
    ),
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_count(series):
    return series.replace("", "<EMPTY>").value_counts(dropna=False)


def require(condition):
    if not condition:
        raise RuntimeError("Dry-run precondition failed.")



def resolve_candidate_nifti(repo, nifti_root, row):
    image_id = row["image_id"]
    require(bool(re.fullmatch(r"[A-Za-z0-9_-]+", image_id)))

    expected_path = (nifti_root / image_id / "volume.nii.gz").resolve()
    manifest_path = Path(row["nifti_path"])
    if not manifest_path.is_absolute():
        manifest_path = repo / manifest_path
    manifest_path = manifest_path.resolve(strict=True)

    require(
        os.path.commonpath([str(nifti_root), str(manifest_path)])
        == str(nifti_root)
    )
    require(manifest_path == expected_path)
    require(manifest_path.is_file())
    return manifest_path


def run_source_preflight(candidates, repo, nifti_root):
    # Recompute hashes and inspect NIfTI headers without loading voxel arrays.
    hash_ok = 0
    header_ok = 0
    metadata_ok = 0
    total = len(candidates)

    for _, row in candidates.iterrows():
        source = resolve_candidate_nifti(repo, nifti_root, row)
        expected_hash = str(row["output_sha256"]).lower()
        require(bool(re.fullmatch(r"[0-9a-f]{64}", expected_hash)))

        actual_hash = sha256_file(source)
        require(actual_hash == expected_hash)
        hash_ok += 1

        # Nibabel reads the NIfTI header; voxel data are not materialized.
        image = nib.load(str(source))
        shape = tuple(int(x) for x in image.shape)
        affine = image.affine
        zooms = tuple(float(x) for x in image.header.get_zooms()[:3])

        require(len(shape) == 3 and all(x > 0 for x in shape))
        require(affine.shape == (4, 4))
        require(bool(np.isfinite(affine).all()))
        require(abs(float(np.linalg.det(affine[:3, :3]))) > 1e-8)
        require(
            len(zooms) == 3
            and all(math.isfinite(x) and x > 0 for x in zooms)
        )

        qform, qcode = image.header.get_qform(coded=True)
        sform, scode = image.header.get_sform(coded=True)
        require(int(qcode) > 0 or int(scode) > 0)
        if int(qcode) > 0 and int(scode) > 0:
            require(np.allclose(qform, sform, rtol=0, atol=1e-4))
        header_ok += 1

        require(row["series_type"] == "T1w")
        require(row["mri_protocol_phase"] == "ADNI3")
        require(row["acquisition_type"] == "3D")
        metadata_ok += 1

        if hash_ok % 25 == 0 or hash_ok == total:
            print(
                f"Preflight checked {hash_ok}/{total} candidate MRI files",
                flush=True,
            )

    return {
        "total": total,
        "hash_ok": hash_ok,
        "header_ok": header_ok,
        "metadata_ok": metadata_ok,
    }


def verify_completion_record(sample_root, expected_source_hash):
    # Verify a completed subject folder; never modifies it.
    try:
        if sample_root.is_symlink() or not sample_root.is_dir():
            return False

        marker = sample_root / "batch_completion.json"
        if marker.is_symlink() or not marker.is_file():
            return False

        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("schema_version") != COMPLETION_SCHEMA:
            return False
        if record.get("status") != "COMPLETE":
            return False
        if str(record.get("source_image_sha256", "")).lower() != expected_source_hash:
            return False

        stages = record.get("stages", {})
        if not isinstance(stages, dict) or set(stages) != set(STAGE_ARTIFACTS):
            return False
        if any(
            not isinstance(stages[name], dict)
            or stages[name].get("status") != "PASS"
            for name in STAGE_ARTIFACTS
        ):
            return False

        expected_artifacts = {
            item for values in STAGE_ARTIFACTS.values() for item in values
        }
        artifacts = record.get("artifacts", {})
        if not isinstance(artifacts, dict) or set(artifacts) != expected_artifacts:
            return False

        actual_files = set()
        for path in sample_root.rglob("*"):
            if path.is_symlink():
                return False
            if path.is_file() and path.resolve() != marker.resolve():
                actual_files.add(path.relative_to(sample_root).as_posix())

        if actual_files != expected_artifacts:
            return False

        resolved_root = sample_root.resolve()
        for relative, expected_hash in artifacts.items():
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                return False

            artifact = (sample_root / relative_path).resolve(strict=True)
            if os.path.commonpath([str(resolved_root), str(artifact)]) != str(resolved_root):
                return False
            if not artifact.is_file():
                return False
            if not re.fullmatch(r"[0-9a-f]{64}", str(expected_hash).lower()):
                return False
            if sha256_file(artifact) != str(expected_hash).lower():
                return False

            if relative.endswith("_provenance.json"):
                provenance = json.loads(artifact.read_text(encoding="utf-8"))
                if provenance.get("status") != "PASS":
                    return False

        return True
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError):
        return False


def classify_resume_states(candidates, batch_root, source_hashes):
    counts = {
        "NEW": 0,
        "COMPLETE_VERIFIED": 0,
        "INCOMPLETE_BLOCKED": 0,
    }

    for _, row in candidates.iterrows():
        image_id = row["image_id"]
        sample_root = batch_root / image_id

        if not sample_root.exists() and not sample_root.is_symlink():
            counts["NEW"] += 1
            continue

        expected_hash = source_hashes[image_id]
        if verify_completion_record(sample_root, expected_hash):
            counts["COMPLETE_VERIFIED"] += 1
        else:
            counts["INCOMPLETE_BLOCKED"] += 1

    return counts



def main():
    parser = argparse.ArgumentParser(
        description="Read-only MRI batch planner and execution preflight."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast metadata-only planning; no image processing or file writes.",
    )
    modes.add_argument(
        "--preflight",
        action="store_true",
        help="Recompute candidate NIfTI SHA256 and inspect headers; read-only.",
    )
    modes.add_argument(
        "--resume-check",
        action="store_true",
        help="Run preflight and classify output folders for safe resume; read-only.",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    data_root = repo / "data"

    manifest_root = data_root / "manifests" / "mri"
    download_path = (
        manifest_root / "baseline" / "download"
        / "ADNI3_baseline_MRI_download_manifest_v2.csv"
    )
    selected_path = (
        manifest_root / "baseline" / "selected"
        / "ADNI3_selected_MRI_manifest.csv"
    )
    conversion_path = (
        manifest_root / "baseline" / "conversion"
        / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"
    )

    nifti_root = (
        data_root / "processed" / "mri" / "nifti"
        / "ADNI3_BASELINE_DOWNLOAD_V1"
    ).resolve()

    local_appdata = os.environ.get("LOCALAPPDATA")
    require(bool(local_appdata))

    pilot_root = (
        Path(local_appdata) / "BTL_Neuroscience" / "adni_mri"
    )

    batch_root = pilot_root / "batch_v1"

    for path in [
        download_path, selected_path, conversion_path, nifti_root
    ]:
        require(path.exists())

    # Read all three manifests without modifying them.
    download = pd.read_csv(
        download_path, dtype=str, keep_default_na=False
    )
    selected = pd.read_csv(
        selected_path, dtype=str, keep_default_na=False
    )
    conversion = pd.read_csv(
        conversion_path, dtype=str, keep_default_na=False
    )

    required_columns = {
        "download": {
            "image_id", "subject_id", "download_status",
            "nifti_validation_status", "dicom_validation_status",
            "conversion_status", "series_type",
            "mri_protocol_phase", "acquisition_type",
        },
        "selected": {
            "image_id", "subject_id", "selection_rule_status",
            "date_delta_days",
        },
        "conversion": {
            "image_id", "subject_id", "conversion_status",
            "validation_status", "nifti_path", "output_sha256",
        },
    }

    for label, df in [
        ("download", download),
        ("selected", selected),
        ("conversion", conversion),
    ]:
        require(required_columns[label].issubset(df.columns))
        require(not df["image_id"].duplicated().any())

    # Preserve separate names for status fields from different manifests.
    d = download[
        [
            "image_id", "subject_id", "download_status",
            "nifti_validation_status", "dicom_validation_status",
            "conversion_status", "series_type",
            "mri_protocol_phase", "acquisition_type",
        ]
    ].rename(
        columns={
            "subject_id": "subject_download",
            "conversion_status": "conversion_status_download",
        }
    )

    s = selected[
        [
            "image_id", "subject_id",
            "selection_rule_status", "date_delta_days",
        ]
    ].rename(columns={"subject_id": "subject_selected"})

    c = conversion[
        [
            "image_id", "subject_id",
            "conversion_status", "validation_status",
            "nifti_path", "output_sha256",
        ]
    ].rename(columns={"subject_id": "subject_conversion"})

    merged = d.merge(
        s, on="image_id", how="outer",
        validate="one_to_one", indicator="selection_join",
    )

    merged = merged.merge(
        c, on="image_id", how="outer",
        validate="one_to_one", indicator="conversion_join",
    )

    require(len(merged) == EXPECTED_TOTAL)
    require((merged["selection_join"] == "both").all())
    require((merged["conversion_join"] == "both").all())

    merged["subject_consistent"] = (
        (merged["subject_download"] != "")
        & (merged["subject_download"] == merged["subject_selected"])
        & (merged["subject_download"] == merged["subject_conversion"])
    )

    # Identify the two pilots by source-volume hashes from their
    # resampling provenance, not by printing or hardcoding participant IDs.
    pilot_subjects = set()
    pilot_image_ids = set()

    for number in (1, 2):
        provenance_path = (
            pilot_root
            / f"pilot_resample_0{number}"
            / "resampling_provenance.json"
        )
        require(provenance_path.is_file())

        provenance = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        source_hash = (
            provenance.get("integrity", {})
            .get("source_image_sha256", "")
            .lower()
        )

        require(bool(re.fullmatch(r"[0-9a-f]{64}", source_hash)))

        matches = conversion[
            conversion["output_sha256"].str.lower() == source_hash
        ]
        require(len(matches) == 1)

        pilot_row = matches.iloc[0]
        image_id = pilot_row["image_id"]
        subject_id = pilot_row["subject_id"]

        require(bool(image_id) and bool(subject_id))

        source_path = nifti_root / image_id / "volume.nii.gz"
        require(source_path.is_file())
        require(sha256_file(source_path) == source_hash)

        pilot_image_ids.add(image_id)
        pilot_subjects.add(subject_id)

    require(len(pilot_subjects) == EXPECTED_PILOTS)
    require(len(pilot_image_ids) == EXPECTED_PILOTS)

    # Validate every manifest-declared local NIfTI path.
    local_path_ok = []
    hash_format_ok = []

    for _, row in merged.iterrows():
        image_id = row["image_id"]

        # Restrict manifest identifiers to safe directory components.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            local_path_ok.append(False)
            hash_format_ok.append(False)
            continue

        expected_path = (
            nifti_root / image_id / "volume.nii.gz"
        ).resolve()

        raw_path = row["nifti_path"]
        try:
            manifest_path = Path(raw_path)
            if not manifest_path.is_absolute():
                manifest_path = repo / manifest_path
            manifest_path = manifest_path.resolve()

            same_path = manifest_path == expected_path
            inside_root = (
                os.path.commonpath(
                    [str(nifti_root), str(manifest_path)]
                ) == str(nifti_root)
            )
            exists = expected_path.is_file()

            local_path_ok.append(
                same_path and inside_root and exists
            )
        except (OSError, ValueError):
            local_path_ok.append(False)

        expected_hash = row["output_sha256"].lower()
        hash_format_ok.append(
            bool(re.fullmatch(r"[0-9a-f]{64}", expected_hash))
        )

    merged["local_path_ok"] = local_path_ok
    merged["hash_format_ok"] = hash_format_ok

    approved = merged["selection_rule_status"] == APPROVED_RULE
    pending_approval = merged["selection_rule_status"].str.contains(
        "PENDING TEAM APPROVAL", case=False, regex=False
    )

    conversion_ok = (
        (merged["conversion_status"] == "CONVERTED")
        & (merged["validation_status"] == "PASS")
    )

    metadata_ok = (
        merged["subject_consistent"]
        & merged["local_path_ok"]
        & merged["hash_format_ok"]
        & conversion_ok
    )

    candidate_mask = (
        approved
        & metadata_ok
        & ~merged["subject_download"].isin(pilot_subjects)
    )

    candidates = merged[candidate_mask].copy()

    # A planned output folder must not already exist.
    collisions = 0
    for image_id in candidates["image_id"]:
        planned_output = batch_root / image_id
        if planned_output.exists():
            collisions += 1

    # ---------- Read-only execution preflight / resume inspection ----------

    if args.preflight or args.resume_check:
        print("=== READ-ONLY MRI EXECUTION PREFLIGHT ===")
        metrics = run_source_preflight(candidates, repo, nifti_root)

        print(f"Candidate count: {metrics['total']}")
        print(f"Native NIfTI SHA256 verified: {metrics['hash_ok']}/{metrics['total']}")
        print(f"NIfTI header geometry verified: {metrics['header_ok']}/{metrics['total']}")
        print(f"Series metadata verified (T1w/ADNI3/3D): {metrics['metadata_ok']}/{metrics['total']}")
        print("Voxel data loaded: NO")
        print("Preprocessing performed: NO")
        print("Files modified: NO")
        print("Directories created: NO")
        print("Participant identifiers printed: NO")

        require(metrics["total"] == EXPECTED_CANDIDATES)
        require(metrics["hash_ok"] == EXPECTED_CANDIDATES)
        require(metrics["header_ok"] == EXPECTED_CANDIDATES)
        require(metrics["metadata_ok"] == EXPECTED_CANDIDATES)

        if args.resume_check:
            source_hashes = dict(
                zip(candidates["image_id"], candidates["output_sha256"].str.lower())
            )
            states = classify_resume_states(candidates, batch_root, source_hashes)

            print("\n=== RESUME STATE CLASSIFICATION ===")
            for label in ["NEW", "COMPLETE_VERIFIED", "INCOMPLETE_BLOCKED"]:
                print(f"{label}: {states[label]}")

            require(sum(states.values()) == EXPECTED_CANDIDATES)

            print("Partial outputs are never automatically resumed.")
            print("Invalid or unverified existing outputs are blocked.")
            print("Resume check: PASS")
        else:
            print("Execution preflight: PASS")

        print("Processing started: NO")
        return

    # ---------- Report ----------

    print("=== READ-ONLY MRI PIPELINE DRY-RUN ===")
    print(f"Manifest records: {len(merged)}")
    print(
        "Cross-manifest image matches: "
        f"{int((merged['selection_join'] == 'both').sum())}/{len(merged)}"
    )
    print(
        "Subject identity consistent: "
        f"{int(merged['subject_consistent'].sum())}/{len(merged)}"
    )
    print(
        "Conversion CONVERTED + validation PASS: "
        f"{int(conversion_ok.sum())}/{len(merged)}"
    )
    print(
        "Manifest NIfTI path exists and matches local layout: "
        f"{int(merged['local_path_ok'].sum())}/{len(merged)}"
    )
    print(
        "Conversion SHA256 format valid: "
        f"{int(merged['hash_format_ok'].sum())}/{len(merged)}"
    )

    print("\n=== DOWNLOAD MANIFEST STATUS (DICOM PILOT TREE) ===")
    for column in [
        "download_status",
        "nifti_validation_status",
        "dicom_validation_status",
        "conversion_status_download",
    ]:
        print(f"\n{column}:")
        for value, count in safe_count(merged[column]).items():
            print(f"  {value}: {count}")

    print("\n=== SELECTION AND EXCLUSIONS ===")
    print(f"Selection-rule approved records: {int(approved.sum())}")
    print(f"Pending team approval: {int(pending_approval.sum())}")
    print(f"Pilot subjects identified by source hash: {len(pilot_subjects)}")
    print(f"Pilot subjects excluded: {len(pilot_subjects)}")
    print(f"Remaining eligible candidates: {len(candidates)}")

    print("\n=== OUTPUT COLLISION CHECK ===")
    print(f"Planned output root exists: {batch_root.exists()}")
    print(f"Candidate output collisions: {collisions}")

    print("\n=== EXECUTION SAFETY ===")
    print("NIfTI voxel data read: NO")
    print("All candidate NIfTI hashes recomputed: NO (deferred to execution preflight)")
    print("SynthStrip performed: NO")
    print("PCA/R04 performed: NO")
    print("Resampling performed: NO")
    print("Z-score/crop performed: NO")
    print("MedicalNet inference performed: NO")
    print("Directories created: NO")
    print("Files modified: NO")
    print("Participant identifiers printed: NO")

    # Fail closed if the expected planning conditions changed.
    require(int(approved.sum()) == 149)
    require(int(pending_approval.sum()) == EXPECTED_PENDING_APPROVAL)
    require(int(merged["subject_consistent"].sum()) == EXPECTED_TOTAL)
    require(int(merged["local_path_ok"].sum()) == EXPECTED_TOTAL)
    require(int(conversion_ok.sum()) == EXPECTED_TOTAL)
    require(len(candidates) == EXPECTED_CANDIDATES)
    require(collisions == 0)

    print("\nDRY-RUN RESULT: PASS")
    print(f"Planned MRI count: {len(candidates)}")
    print("Processing started: NO")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Deliberately omit exception details to avoid leaking paths or IDs.
        print(f"PIPELINE CHECK BLOCKED: {type(exc).__name__}")
        sys.exit(1)