#!/usr/bin/env python3
"""Build unified master manifests combining ADNI3 (2,706) + ADNI2/GO (872) MRI and clinical cohorts.

Produces balanced, leakage-safe manifests supporting:
  1. Longitudinal MRI (same-day deduplication via ``is_primary_per_visit_date``)
  2. Dynamic clinical features (per-RID visit counts across DXSUM/MMSE/ADAS/FAQ/CDR)
  3. Time-dependent survival (strict pre-event / pre-censor ``in_survival_risk_window``)

Also exports:
  - 3 mutually disjoint patient subsets (MRI_AND_CLINICAL, MRI_ONLY, CLINICAL_ONLY)
  - Priority 308 undownloaded longitudinal MCI scans + LONI IDA paste-ready ID list
  - Anonymized aggregate summary JSON (zero participant identifiers)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
KNOWN_ADNI3_FOLDERS = (
    "ADNI3_BASELINE_DOWNLOAD_V1",
    "ADNI3_150",
    "ADNI3_MRI_3D_P1",
    "ADNI3_MRI_3D_P7",
    "ADNI3_MRI_3D_ P8",
)


def _norm_rid(val: Any) -> str | None:
    s = str(val).strip()
    if not s:
        return None
    try:
        return str(int(float(s)))
    except ValueError:
        return None


def _parse_adni2_metadata_zip(zip_path: Path) -> pd.DataFrame:
    """Parse the 872 ADNI2/ADNIGO IDA XML metadata records from archive."""
    records: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith(".xml"):
                continue
            with zf.open(name) as stream:
                root = ET.fromstring(stream.read())
            subj = root.find(".//subjectIdentifier")
            if subj is None or not (subj.text and subj.text.strip()):
                continue

            def _get(tag: str) -> str:
                el = root.find(f".//{tag}")
                return el.text.strip() if el is not None and el.text else ""

            records.append(
                {
                    "image_id": _get("imageUID").lstrip("Ii"),
                    "subject_id": _get("subjectIdentifier"),
                    "study_id": _get("studyIdentifier"),
                    "series_id": _get("seriesIdentifier"),
                    "image_visit": _get("visitIdentifier"),
                    "image_date": _get("dateAcquired"),
                    "image_description": _get("description"),
                    "research_group": _get("researchGroup"),
                    "source_cohort": "ADNI2_ADNIGO",
                    "download_part": "ADNI2_872",
                }
            )
    df = pd.DataFrame(records)
    if df.empty or df["image_id"].duplicated().any():
        raise RuntimeError(f"Invalid or duplicate ADNI2/GO XML records in {zip_path}")
    return df


def _collect_downloaded_image_map(repo_root: Path, adni2_image_ids: set[str]) -> dict[str, str]:
    """Map every downloaded image_id to its dataset folder (disk + Git HEAD + ADNI2)."""
    dl_map: dict[str, str] = {}
    nifti_root = repo_root / "data" / "processed" / "mri" / "nifti"

    # 1. Git HEAD tracked NIfTI folders (survives temporary local working-tree deletions)
    for folder in KNOWN_ADNI3_FOLDERS:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo_root), "ls-tree", "--name-only", "HEAD", f"data/processed/mri/nifti/{folder}/"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                if line.strip():
                    img_id = line.strip().split("/")[-1]
                    if img_id.isdigit():
                        dl_map[img_id] = folder
        except Exception:
            pass

    # 2. Local on-disk folders (captures newly converted folders like ADNI3_MRI_3D_P1)
    for folder in KNOWN_ADNI3_FOLDERS:
        fdir = nifti_root / folder
        if fdir.is_dir():
            for child in fdir.iterdir():
                if child.is_dir() and child.name.isdigit():
                    dl_map[child.name] = folder

    # 3. ADNI2/GO 872 archive (stored on D:\_adni2.zip / D:\adni2_nifti)
    for img_id in adni2_image_ids:
        dl_map[img_id] = "ADNI2"

    return dl_map


def _protocol_rank(desc: str) -> int:
    """Lower rank is preferred when selecting 1 primary scan among same-day duplicates."""
    d = (desc or "").upper()
    if "SENSE2" in d or "GRAPPA2" in d:
        return 2
    if d.endswith("_ND") or " ND" in d:
        return 1
    return 0


def _count_unique_clinical_visits(csv_path: Path, date_col: str) -> dict[str, int]:
    df = pd.read_csv(csv_path, usecols=["RID", date_col], dtype=str, keep_default_na=False)
    df["RID"] = df["RID"].map(_norm_rid)
    df = df[df["RID"].notna() & (df[date_col].str.strip() != "")]
    return df.groupby("RID")[date_col].nunique().to_dict()


def build_master_manifests(
    repo_root: Path,
    adni2_metadata_zip: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Generate master patient & MRI longitudinal manifests, 3 modality subsets, and 308 LONI list."""
    repo_root = Path(repo_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load MRI sources: ADNI3 (2,706) + ADNI2/GO (872)
    df_a3 = pd.read_csv(
        repo_root / "data" / "manifests" / "mri" / "cohort" / "ADNI3_3D_T1w_MRI_Cohort_Manifest_10Dec2026.csv",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    df_a3["image_id"] = df_a3["image_id"].str.strip().str.lstrip("Ii")
    df_a3["subject_id"] = df_a3["subject_id"].str.strip()
    df_a3["source_cohort"] = "ADNI3"
    df_a3["research_group"] = ""

    df_a2 = _parse_adni2_metadata_zip(adni2_metadata_zip)
    dl_map = _collect_downloaded_image_map(repo_root, set(df_a2["image_id"]))

    common_cols = [
        "image_id", "subject_id", "study_id", "series_id",
        "image_visit", "image_date", "image_description",
        "research_group", "source_cohort", "download_part",
    ]
    mri = pd.concat([df_a3[common_cols], df_a2[common_cols]], ignore_index=True)
    if mri["image_id"].duplicated().any():
        raise RuntimeError("Duplicate image_id across ADNI3 and ADNI2/GO manifests.")

    # 2. Crosswalk PTID <-> RID from PTDEMOG
    ptdemog = pd.read_csv(
        repo_root / "data" / "raw" / "clinical" / "PTDEMOG_29Nov2026.csv",
        usecols=["PTID", "RID"],
        dtype=str,
        keep_default_na=False,
    )
    ptdemog["PTID"] = ptdemog["PTID"].str.strip()
    ptdemog["RID"] = ptdemog["RID"].map(_norm_rid)
    ptdemog = ptdemog.dropna(subset=["RID"]).drop_duplicates(subset=["PTID", "RID"])
    ptid_to_rid = dict(zip(ptdemog["PTID"], ptdemog["RID"]))
    rid_to_ptid = dict(zip(ptdemog["RID"], ptdemog["PTID"]))

    mri["RID"] = mri["subject_id"].map(ptid_to_rid)
    if mri["RID"].isna().any():
        raise RuntimeError(f"Unmapped PTIDs in MRI manifest: {int(mri['RID'].isna().sum())}")
    mri["is_downloaded"] = mri["image_id"].isin(dl_map)
    mri["local_dataset_folder"] = mri["image_id"].map(lambda x: dl_map.get(x, ""))
    mri["scan_dt"] = pd.to_datetime(mri["image_date"], errors="coerce")

    # 3. Load clinical survival cohort (1,154 MCI patients) & longitudinal clinical visit counts
    clin = pd.read_csv(
        repo_root / "data" / "processed" / "clinical" / "adni_baseline.csv",
        dtype={"RID": str},
    )
    clin["RID"] = clin["RID"].map(_norm_rid)
    clin_rids = set(clin["RID"])

    dx = pd.read_csv(
        repo_root / "data" / "raw" / "clinical" / "DXSUM_29Nov2026.csv",
        usecols=["RID", "EXAMDATE", "DIAGNOSIS"],
        dtype=str,
        keep_default_na=False,
    )
    dx["RID"] = dx["RID"].map(_norm_rid)
    dx["dt"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx_valid = dx[dx["RID"].notna() & dx["dt"].notna()]
    dx_visits = dx_valid.groupby("RID")["EXAMDATE"].nunique().to_dict()
    dx_first = dx_valid.sort_values("dt").groupby("RID")["DIAGNOSIS"].first().to_dict()
    mci_bl_dt_map = dx_valid[dx_valid["DIAGNOSIS"] == "2"].groupby("RID")["dt"].min().to_dict()

    mmse_visits = _count_unique_clinical_visits(repo_root / "data" / "raw" / "clinical" / "MMSE_29Nov2026.csv", "VISDATE")
    adas_visits = _count_unique_clinical_visits(repo_root / "data" / "raw" / "clinical" / "ADAS_29Nov2026.csv", "VISDATE")
    faq_visits = _count_unique_clinical_visits(repo_root / "data" / "raw" / "clinical" / "FAQ_29Nov2026.csv", "VISDATE")
    cdr_visits = _count_unique_clinical_visits(repo_root / "data" / "raw" / "clinical" / "CDR_29Nov2026.csv", "VISDATE")

    clin["mci_bl_dt"] = clin["RID"].map(mci_bl_dt_map)
    clin["end_dt"] = clin["mci_bl_dt"] + pd.to_timedelta(clin["time"].astype(float) * 30.4375, unit="D")
    bl_map = dict(zip(clin["RID"], clin["mci_bl_dt"]))
    end_map = dict(zip(clin["RID"], clin["end_dt"]))

    # 4. Compute time-dependent survival risk window & same-day deduplication on MRI scans
    mri["in_mci_survival_cohort"] = mri["RID"].isin(clin_rids)
    bl_series = mri["RID"].map(bl_map)
    end_series = mri["RID"].map(end_map)
    mri["months_from_mci_baseline"] = ((mri["scan_dt"] - bl_series).dt.days / 30.4375).round(2)
    mri["in_survival_risk_window"] = (
        mri["in_mci_survival_cohort"]
        & mri["scan_dt"].notna()
        & bl_series.notna()
        & (mri["scan_dt"] >= bl_series - pd.Timedelta(days=180))
        & (mri["scan_dt"] <= end_series + pd.Timedelta(days=30))
    )

    mri["_proto_rank"] = mri["image_description"].map(_protocol_rank)
    mri["_img_num"] = mri["image_id"].astype(int)
    mri = mri.sort_values(
        by=["RID", "image_date", "in_survival_risk_window", "is_downloaded", "_proto_rank", "_img_num"],
        ascending=[True, True, False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    mri["is_primary_per_visit_date"] = ~mri.duplicated(subset=["RID", "image_date"], keep="first")

    # Visit numbering on primary visits
    mri["visit_order_all"] = pd.NA
    prim_mask = mri["is_primary_per_visit_date"]
    mri.loc[prim_mask, "visit_order_all"] = mri.loc[prim_mask].groupby("RID").cumcount() + 1

    mri["visit_order_in_window"] = pd.NA
    win_prim_mask = prim_mask & mri["in_survival_risk_window"]
    mri.loc[win_prim_mask, "visit_order_in_window"] = mri.loc[win_prim_mask].groupby("RID").cumcount() + 1

    # Priority 308: undownloaded primary in-window MCI scans
    mri["in_priority_308_download"] = win_prim_mask & (~mri["is_downloaded"])
    mri["is_available_after_308"] = mri["is_downloaded"] | mri["in_priority_308_download"]

    # 5. Build patient-level master manifest (1 row per unique RID across MRI + Clinical universe)
    all_rids = sorted(set(mri["RID"]) | clin_rids, key=lambda r: int(r))
    clin_by_rid = clin.set_index("RID")

    dl_mri = mri[mri["is_downloaded"]]
    a308_mri = mri[mri["is_available_after_308"]]

    def _agg_mri_counts(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        if frame.empty:
            return {}
        scans = frame.groupby("RID").size().to_dict()
        visits = frame[frame["is_primary_per_visit_date"]].groupby("RID").size().to_dict()
        win_visits = frame[frame["is_primary_per_visit_date"] & frame["in_survival_risk_window"]].groupby("RID").size().to_dict()
        sources = frame.groupby("RID")["source_cohort"].apply(lambda s: "+".join(sorted(set(s)))).to_dict()

        def _span(sub: pd.DataFrame) -> int:
            dts = sub["scan_dt"].dropna()
            return int((dts.max() - dts.min()).days) if len(dts) >= 2 else 0

        spans = frame.groupby("RID").apply(_span, include_groups=False).to_dict()
        return {
            "scans": scans,
            "visits": visits,
            "win_visits": win_visits,
            "sources": sources,
            "spans": spans,
        }

    agg_all = _agg_mri_counts(mri)
    agg_dl = _agg_mri_counts(dl_mri)
    agg_308 = _agg_mri_counts(a308_mri)

    p308_rids = set(mri.loc[mri["in_priority_308_download"], "RID"])

    def _mod_group(in_clin: bool, has_mri: bool) -> str:
        if in_clin and has_mri:
            return "MRI_AND_CLINICAL"
        if in_clin:
            return "CLINICAL_ONLY"
        if has_mri:
            return "MRI_ONLY"
        return "NOT_DOWNLOADED_MRI_ONLY"

    patient_rows: list[dict[str, Any]] = []
    for rid in all_rids:
        in_clin = rid in clin_rids
        has_dl = agg_dl["scans"].get(rid, 0) > 0
        has_308 = agg_308["scans"].get(rid, 0) > 0
        has_full = agg_all["scans"].get(rid, 0) > 0

        c_row = clin_by_rid.loc[rid] if in_clin else None
        n_dx = int(dx_visits.get(rid, 0))
        n_v_dl = int(agg_dl["visits"].get(rid, 0))
        n_w_dl = int(agg_dl["win_visits"].get(rid, 0))
        n_v_308 = int(agg_308["visits"].get(rid, 0))
        n_w_308 = int(agg_308["win_visits"].get(rid, 0))

        is_long_dl = (n_w_dl >= 2) if in_clin else (n_v_dl >= 2 and agg_dl["spans"].get(rid, 0) >= 90)
        is_long_308 = (n_w_308 >= 2) if in_clin else (n_v_308 >= 2 and agg_308["spans"].get(rid, 0) >= 90)

        patient_rows.append(
            {
                "RID": rid,
                "subject_id": rid_to_ptid.get(rid, ""),
                "in_mci_survival_cohort": in_clin,
                "time": float(c_row["time"]) if in_clin else None,
                "event": int(c_row["event"]) if in_clin else None,
                "outcome_type": str(c_row["outcome_type"]) if in_clin else "",
                "mci_baseline_date": c_row["mci_bl_dt"].strftime("%Y-%m-%d") if (in_clin and pd.notna(c_row["mci_bl_dt"])) else "",
                "followup_end_date": c_row["end_dt"].strftime("%Y-%m-%d") if (in_clin and pd.notna(c_row["end_dt"])) else "",
                "first_dx_code": dx_first.get(rid, ""),
                "AGE": c_row["AGE"] if in_clin else None,
                "SEX": c_row["SEX"] if in_clin else None,
                "EDU": c_row["EDU"] if in_clin else None,
                "MMSE": c_row["MMSE"] if in_clin else None,
                "ADAS13": c_row["ADAS13"] if in_clin else None,
                "FAQ": c_row["FAQ"] if in_clin else None,
                "n_clinical_dx_visits": n_dx,
                "n_clinical_mmse_visits": int(mmse_visits.get(rid, 0)),
                "n_clinical_adas_visits": int(adas_visits.get(rid, 0)),
                "n_clinical_faq_visits": int(faq_visits.get(rid, 0)),
                "n_clinical_cdr_visits": int(cdr_visits.get(rid, 0)),
                "is_dynamic_clinical": n_dx >= 2,
                "source_cohorts_all": agg_all["sources"].get(rid, ""),
                "source_cohorts_downloaded": agg_dl["sources"].get(rid, ""),
                "n_mri_scans_all": int(agg_all["scans"].get(rid, 0)),
                "n_mri_visits_all": int(agg_all["visits"].get(rid, 0)),
                "n_mri_visits_in_window_all": int(agg_all["win_visits"].get(rid, 0)),
                "n_mri_scans_downloaded": int(agg_dl["scans"].get(rid, 0)),
                "n_mri_visits_downloaded": n_v_dl,
                "n_mri_visits_in_window_downloaded": n_w_dl,
                "n_mri_visits_in_window_after_308": n_w_308,
                "mri_span_days_downloaded": int(agg_dl["spans"].get(rid, 0)),
                "mri_span_days_after_308": int(agg_308["spans"].get(rid, 0)),
                "is_longitudinal_mri_downloaded": bool(is_long_dl),
                "is_longitudinal_mri_after_308": bool(is_long_308),
                "has_downloaded_mri": bool(has_dl),
                "has_priority_308_download": rid in p308_rids,
                "modality_group_downloaded": _mod_group(in_clin, has_dl),
                "modality_group_after_308": _mod_group(in_clin, has_308),
                "modality_group_full": _mod_group(in_clin, has_full),
            }
        )

    patients = pd.DataFrame(patient_rows)
    grp_dl_map = dict(zip(patients["RID"], patients["modality_group_downloaded"]))
    grp_308_map = dict(zip(patients["RID"], patients["modality_group_after_308"]))
    grp_full_map = dict(zip(patients["RID"], patients["modality_group_full"]))

    mri["modality_group_downloaded"] = mri["RID"].map(grp_dl_map)
    mri["modality_group_after_308"] = mri["RID"].map(grp_308_map)
    mri["modality_group_full"] = mri["RID"].map(grp_full_map)

    mri_out_cols = [
        "image_id", "subject_id", "RID", "study_id", "series_id",
        "source_cohort", "download_part", "image_visit", "image_date",
        "image_description", "research_group",
        "is_downloaded", "local_dataset_folder",
        "in_mci_survival_cohort", "modality_group_downloaded",
        "modality_group_after_308", "modality_group_full",
        "months_from_mci_baseline", "in_survival_risk_window",
        "is_primary_per_visit_date", "visit_order_all", "visit_order_in_window",
        "in_priority_308_download", "is_available_after_308",
    ]
    mri_clean = mri[mri_out_cols].copy()

    # 6. Write master manifests + 3 clean subsets + Priority 308 LONI download files
    patients.to_csv(output_dir / "master_patient_cohort_manifest.csv", index=False)
    mri_clean.to_csv(output_dir / "master_mri_longitudinal_manifest.csv", index=False)

    sub_both_p = patients[patients["modality_group_downloaded"] == "MRI_AND_CLINICAL"]
    sub_mri_p = patients[patients["modality_group_downloaded"] == "MRI_ONLY"]
    sub_clin_p = patients[patients["modality_group_downloaded"] == "CLINICAL_ONLY"]

    sub_both_s = mri_clean[mri_clean["is_downloaded"] & (mri_clean["modality_group_downloaded"] == "MRI_AND_CLINICAL")]
    sub_mri_s = mri_clean[mri_clean["is_downloaded"] & (mri_clean["modality_group_downloaded"] == "MRI_ONLY")]

    sub_both_p.to_csv(output_dir / "subset_mri_and_clinical_patients.csv", index=False)
    sub_both_s.to_csv(output_dir / "subset_mri_and_clinical_scans.csv", index=False)
    sub_mri_p.to_csv(output_dir / "subset_mri_only_patients.csv", index=False)
    sub_mri_s.to_csv(output_dir / "subset_mri_only_scans.csv", index=False)
    sub_clin_p.to_csv(output_dir / "subset_clinical_only_patients.csv", index=False)

    p308_df = mri_clean[mri_clean["in_priority_308_download"]].sort_values(
        by=["download_part", "image_date", "image_id"]
    )
    p308_df.to_csv(output_dir / "priority_308_longitudinal_mci_manifest.csv", index=False)
    (output_dir / "priority_308_loni_image_ids.txt").write_text(
        ",".join(p308_df["image_id"].tolist()) + "\n",
        encoding="utf-8",
    )

    # 7. Write anonymized summary JSON (ZERO participant IDs)
    mci_p = patients[patients["in_mci_survival_cohort"]]
    summary: dict[str, Any] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "participant_identifiers_included": False,
        "total_unique_patients_full": int(len(patients)),
        "total_mri_scans_full": int(len(mri_clean)),
        "total_mri_scans_downloaded": int(mri_clean["is_downloaded"].sum()),
        "downloaded_folder_counts": dict(Counter(mri_clean.loc[mri_clean["is_downloaded"], "local_dataset_folder"])),
        "modality_groups_downloaded": {
            "MRI_AND_CLINICAL_patients": int(len(sub_both_p)),
            "MRI_AND_CLINICAL_scans": int(len(sub_both_s)),
            "MRI_AND_CLINICAL_ad_events": int(sub_both_p["event"].sum()),
            "MRI_ONLY_patients": int(len(sub_mri_p)),
            "MRI_ONLY_scans": int(len(sub_mri_s)),
            "CLINICAL_ONLY_patients": int(len(sub_clin_p)),
            "CLINICAL_ONLY_ad_events": int(sub_clin_p["event"].sum()),
        },
        "modality_groups_after_308": {
            k: int(v) for k, v in patients["modality_group_after_308"].value_counts().to_dict().items()
            if k != "NOT_DOWNLOADED_MRI_ONLY"
        },
        "modality_groups_full": {
            k: int(v) for k, v in patients["modality_group_full"].value_counts().to_dict().items()
        },
        "longitudinal_and_survival_readiness": {
            "mci_longitudinal_mri_in_window_downloaded": int((mci_p["n_mri_visits_in_window_downloaded"] >= 2).sum()),
            "mci_longitudinal_mri_in_window_downloaded_ad_events": int(
                mci_p.loc[mci_p["n_mri_visits_in_window_downloaded"] >= 2, "event"].sum()
            ),
            "mci_longitudinal_mri_in_window_after_308": int((mci_p["n_mri_visits_in_window_after_308"] >= 2).sum()),
            "mci_longitudinal_mri_in_window_after_308_ad_events": int(
                mci_p.loc[mci_p["n_mri_visits_in_window_after_308"] >= 2, "event"].sum()
            ),
            "mci_dynamic_clinical_patients": int(mci_p["is_dynamic_clinical"].sum()),
            "mri_only_longitudinal_downloaded": int(sub_mri_p["is_longitudinal_mri_downloaded"].sum()),
            "same_day_duplicate_scans_flagged_full": int((~mri_clean["is_primary_per_visit_date"]).sum()),
            "post_event_or_out_of_window_mci_scans_downloaded": int(
                (mri_clean["is_downloaded"] & mri_clean["in_mci_survival_cohort"] & (~mri_clean["in_survival_risk_window"])).sum()
            ),
        },
        "priority_308_download": {
            "scan_count": int(len(p308_df)),
            "unique_patients": int(p308_df["RID"].nunique()),
            "by_download_part": dict(Counter(p308_df["download_part"])),
        },
    }
    (output_dir / "master_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    ap.add_argument("--adni2-metadata-zip", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT_DEFAULT / "data" / "manifests" / "master")
    args = ap.parse_args()
    summary = build_master_manifests(args.repo_root, args.adni2_metadata_zip, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
