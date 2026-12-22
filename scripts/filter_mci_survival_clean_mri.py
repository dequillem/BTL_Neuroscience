"""Filter MRI manifests cleanly to the strict [first_MCI, first_AD/Dementia) survival window.

Rules applied per subject (from official ADNI DXSUM_29Nov2026.csv):
1. Exclude any scan acquired before the subject's first MCI diagnosis if the subject
   had a prior non-MCI diagnosis (e.g., CN -> MCI). For subjects whose first ever
   DXSUM diagnosis is already MCI, retain ADNI protocol screening MRIs acquired up to
   90 days before baseline cognitive visit (`-90d <= img_dt - first_mci_dt`).
2. Exclude any scan acquired at or after the subject's first Dementia / AD diagnosis
   (`img_dt >= first_dementia_dt`) as well as any scan outside the clinical survival
   follow-up window (`in_survival_risk_window != True`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_DIR = REPO_ROOT / "data" / "manifests" / "master"
DXSUM_PATH = REPO_ROOT / "data" / "raw" / "clinical" / "DXSUM_29Nov2026.csv"
MASTER_MANIFEST_PATH = MASTER_DIR / "master_mri_longitudinal_manifest.csv"

ADNI_SCREENING_ALLOWANCE_DAYS = 90


def build_clean_mci_to_ad_manifests(
    master_manifest_path: Path = MASTER_MANIFEST_PATH,
    dxsum_path: Path = DXSUM_PATH,
    out_dir: Path = MASTER_DIR,
) -> dict:
    dx = pd.read_csv(dxsum_path, low_memory=False)
    dx["RID_num"] = pd.to_numeric(dx["RID"], errors="coerce")
    dx["dt"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx = dx.dropna(subset=["RID_num", "dt", "DIAGNOSIS"]).sort_values(["RID_num", "dt"])

    first_any_dx = dx.groupby("RID_num")["DIAGNOSIS"].first()
    first_mci_dt = dx[dx["DIAGNOSIS"] == 2].groupby("RID_num")["dt"].min()
    first_dem_dt = dx[dx["DIAGNOSIS"] == 3].groupby("RID_num")["dt"].min()
    first_ad_dt = dx[(dx["DIAGNOSIS"] == 3) & (dx["DXDDUE"] == 1)].groupby("RID_num")["dt"].min()

    dx_by_rid = {
        rid: grp[["dt", "DIAGNOSIS"]].values
        for rid, grp in dx.groupby("RID_num")
    }

    mdf = pd.read_csv(master_manifest_path, dtype=str, encoding="utf-8-sig")
    mdf["RID_num"] = pd.to_numeric(mdf["RID"], errors="coerce")
    mdf["img_dt"] = pd.to_datetime(mdf["image_date"], errors="coerce")
    mdf["nid"] = mdf["image_id"].str.strip().str.lstrip("I")

    mdf["first_any_dx"] = mdf["RID_num"].map(first_any_dx)
    mdf["first_mci_dt"] = mdf["RID_num"].map(first_mci_dt)
    mdf["first_dem_dt"] = mdf["RID_num"].map(first_dem_dt)
    mdf["first_ad_dt"] = mdf["RID_num"].map(first_ad_dt)

    # Nearest DXSUM diagnosis label at scan date (for audit transparency)
    dx_code_map = {1.0: "CN", 2.0: "MCI", 3.0: "Dementia"}
    nearest_dx_list: list[str] = []
    for rid_val, idt in zip(mdf["RID_num"], mdf["img_dt"]):
        arr = dx_by_rid.get(rid_val)
        if arr is None or pd.isna(idt):
            nearest_dx_list.append("UNKNOWN")
            continue
        best_idx = min(range(len(arr)), key=lambda i: abs((idt - arr[i][0]).days))
        nearest_dx_list.append(dx_code_map.get(float(arr[best_idx][1]), "OTHER"))
    mdf["nearest_dxsum_diagnosis"] = nearest_dx_list

    days_from_mci = (mdf["img_dt"] - mdf["first_mci_dt"]).dt.days
    has_prior_non_mci = mdf["first_any_dx"] != 2

    has_mci = mdf["first_mci_dt"].notna()
    pre_mci_ok = has_mci & (
        ((~has_prior_non_mci) & (days_from_mci >= -ADNI_SCREENING_ALLOWANCE_DAYS))
        | (has_prior_non_mci & (days_from_mci >= 0))
    )
    before_first_dem = mdf["first_dem_dt"].isna() | (mdf["img_dt"] < mdf["first_dem_dt"])
    in_surv_window = mdf["in_survival_risk_window"].str.lower() == "true"

    mdf["days_from_first_mci"] = days_from_mci
    mdf["is_pre_first_mci_excluded"] = (~pre_mci_ok).astype(bool)
    mdf["is_at_or_after_first_dementia_excluded"] = (~before_first_dem).astype(bool)
    # Combined clean MCI [first_MCI, first_AD/Dementia) across BOTH MRI+Clinical & MRI_ONLY
    mdf["is_clean_all_mci_scan"] = (pre_mci_ok & before_first_dem).astype(bool)
    # Strict survival-window clean scan (additionally requires clinical survival window)
    mdf["is_clean_mci_to_ad_scan"] = (pre_mci_ok & before_first_dem & in_surv_window).astype(bool)

    export_cols = [
        c for c in mdf.columns
        if c not in ("RID_num", "img_dt", "nid", "first_any_dx", "first_mci_dt", "first_dem_dt", "first_ad_dt")
    ] + ["first_mci_date", "first_dementia_date"]
    mdf["first_mci_date"] = mdf["first_mci_dt"].dt.strftime("%Y-%m-%d").fillna("")
    mdf["first_dementia_date"] = mdf["first_dem_dt"].dt.strftime("%Y-%m-%d").fillna("")

    summary: dict = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "rules": {
            "subject_eligibility": "Retain subjects with >=1 MCI diagnosis in DXSUM (across BOTH MRI+Clinical and MRI_ONLY); drop CN-only and Dementia-only subjects.",
            "pre_mci_rule": (
                "Drop all scans before first_mci_date if subject had prior non-MCI diagnosis (e.g., CN). "
                f"Allow ADNI screening MRI up to -{ADNI_SCREENING_ALLOWANCE_DAYS} days before first_mci_date "
                "ONLY when subject's first ever DXSUM diagnosis is MCI."
            ),
            "post_ad_dementia_rule": (
                "Drop all scans at or after first_dementia_date (img_dt >= first_dementia_date)."
            ),
        },
        "participant_identifiers_included": False,
        "cohorts": {},
    }

    configs = [
        (
            "all_mci_downloaded",
            mdf["is_downloaded"].str.lower() == "true",
            "is_clean_all_mci_scan",
            "all_mci_clean_scans_downloaded.csv",
            "all_mci_clean_downloaded_image_ids.txt",
        ),
        (
            "all_mci_after_308",
            mdf["is_available_after_308"].str.lower() == "true",
            "is_clean_all_mci_scan",
            "all_mci_clean_scans_after_308.csv",
            "all_mci_clean_after_308_image_ids.txt",
        ),
        (
            "mri_and_clinical_downloaded",
            (mdf["is_downloaded"].str.lower() == "true") & (mdf["modality_group_downloaded"] == "MRI_AND_CLINICAL"),
            "is_clean_mci_to_ad_scan",
            "mci_to_ad_clean_scans_downloaded.csv",
            "mci_to_ad_clean_downloaded_image_ids.txt",
        ),
        (
            "mri_and_clinical_after_308",
            (mdf["is_available_after_308"].str.lower() == "true") & (mdf["modality_group_after_308"] == "MRI_AND_CLINICAL"),
            "is_clean_mci_to_ad_scan",
            "mci_to_ad_clean_scans_after_308.csv",
            "mci_to_ad_clean_after_308_image_ids.txt",
        ),
    ]

    for key, base_mask, clean_col, csv_name, txt_name in configs:
        pool = mdf[base_mask].copy()
        clean = pool[pool[clean_col]].copy()

        # Recompute longitudinal visit order on clean scans
        clean = clean.sort_values(["RID_num", "img_dt", "nid"])
        clean["clean_visit_order"] = clean.groupby("RID_num").cumcount() + 1

        clean[export_cols + ["clean_visit_order"]].to_csv(out_dir / csv_name, index=False)

        ids = sorted(clean["nid"].dropna().unique(), key=lambda x: int(x) if x.isdigit() else 0)
        (out_dir / txt_name).write_text(",".join(ids) + "\n", encoding="utf-8")

        distinct_dates_per_rid = clean.groupby("RID_num")["image_date"].nunique()
        mod_col = "modality_group_after_308" if "after_308" in key else "modality_group_downloaded"
        summary["cohorts"][key] = {
            "input_scans": int(len(pool)),
            "input_patients": int(pool["RID_num"].nunique()),
            "clean_kept_scans": int(len(clean)),
            "clean_kept_patients": int(clean["RID_num"].nunique()),
            "clean_by_modality_group": clean[mod_col].value_counts().to_dict(),
            "clean_longitudinal_patients_ge2_dates": int((distinct_dates_per_rid >= 2).sum()),
            "clean_nearest_dx_breakdown": clean["nearest_dxsum_diagnosis"].value_counts().to_dict(),
            "output_csv": csv_name,
            "output_txt": txt_name,
        }

    (out_dir / "mci_to_ad_clean_filter_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = build_clean_mci_to_ad_manifests()
    print(json.dumps(result, indent=2, sort_keys=True))
