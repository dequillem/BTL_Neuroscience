import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd


APPROVED_RULE = "Not needed - one QC-selected eligible record."
EXPECTED_TOTAL = 150
EXPECTED_PILOTS = 2
EXPECTED_PENDING_APPROVAL = 1
EXPECTED_CANDIDATES = 147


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


def main():
    parser = argparse.ArgumentParser(
        description="Read-only MRI pipeline planner. Dry-run only."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        required=True,
        help="Required. No image processing or output writing is performed.",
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
            "conversion_status",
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
            "conversion_status",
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
        print(f"DRY-RUN BLOCKED: {type(exc).__name__}")
        sys.exit(1)