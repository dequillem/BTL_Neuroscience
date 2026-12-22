"""Verification tests for scripts/build_master_manifest.py and generated master manifests."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MASTER_DIR = REPO_ROOT / "data" / "manifests" / "master"


class TestMasterManifestOutputs(unittest.TestCase):
    def test_builder_module_imports(self) -> None:
        from scripts.build_master_manifest import build_master_manifests

        self.assertTrue(callable(build_master_manifests))

    def test_generated_master_manifests_integrity_and_balance(self) -> None:
        patient_p = MASTER_DIR / "master_patient_cohort_manifest.csv"
        mri_p = MASTER_DIR / "master_mri_longitudinal_manifest.csv"
        p308_csv = MASTER_DIR / "priority_308_longitudinal_mci_manifest.csv"
        p308_txt = MASTER_DIR / "priority_308_loni_image_ids.txt"
        summary_p = MASTER_DIR / "master_manifest_summary.json"

        for p in (
            patient_p,
            mri_p,
            p308_csv,
            p308_txt,
            summary_p,
            MASTER_DIR / "subset_mri_and_clinical_patients.csv",
            MASTER_DIR / "subset_mri_and_clinical_scans.csv",
            MASTER_DIR / "subset_mri_only_patients.csv",
            MASTER_DIR / "subset_mri_only_scans.csv",
            MASTER_DIR / "subset_clinical_only_patients.csv",
        ):
            self.assertTrue(p.is_file(), f"Missing generated manifest file: {p}")

        patients = pd.read_csv(patient_p, dtype={"RID": str})
        mri = pd.read_csv(mri_p, dtype={"image_id": str, "RID": str})
        p308 = pd.read_csv(p308_csv, dtype={"image_id": str, "RID": str})
        summary = json.loads(summary_p.read_text(encoding="utf-8"))

        # Uniqueness and completeness
        self.assertTrue(patients["RID"].is_unique)
        self.assertEqual(len(patients), 1952)
        self.assertTrue(mri["image_id"].is_unique)
        self.assertEqual(len(mri), 3578)
        self.assertEqual(int(mri["is_downloaded"].sum()), 2073)

        # Primary scan deduplication: at most 1 primary scan per (RID, image_date)
        prim = mri[mri["is_primary_per_visit_date"]]
        self.assertFalse(prim.duplicated(subset=["RID", "image_date"]).any())

        # Exact 3-group disjoint partition on currently downloaded dataset
        g_dl = patients["modality_group_downloaded"].value_counts().to_dict()
        self.assertEqual(g_dl.get("MRI_AND_CLINICAL"), 623)
        self.assertEqual(g_dl.get("MRI_ONLY"), 423)
        self.assertEqual(g_dl.get("CLINICAL_ONLY"), 531)

        # Subset files match patient counts exactly and are mutually disjoint
        s_both = pd.read_csv(MASTER_DIR / "subset_mri_and_clinical_patients.csv", dtype={"RID": str})
        s_mri = pd.read_csv(MASTER_DIR / "subset_mri_only_patients.csv", dtype={"RID": str})
        s_clin = pd.read_csv(MASTER_DIR / "subset_clinical_only_patients.csv", dtype={"RID": str})
        self.assertEqual(len(s_both), 623)
        self.assertEqual(len(s_mri), 423)
        self.assertEqual(len(s_clin), 531)
        r_both, r_mri, r_clin = set(s_both["RID"]), set(s_mri["RID"]), set(s_clin["RID"])
        self.assertEqual(len(r_both & r_mri), 0)
        self.assertEqual(len(r_both & r_clin), 0)
        self.assertEqual(len(r_mri & r_clin), 0)
        self.assertEqual(len(r_both | r_clin), 1154)

        # Priority 308 LONI download list: exact 308 undownloaded primary in-window MCI scans
        self.assertEqual(len(p308), 308)
        self.assertTrue(p308["in_survival_risk_window"].all())
        self.assertTrue(p308["is_primary_per_visit_date"].all())
        self.assertFalse(p308["is_downloaded"].any())
        self.assertTrue(p308["image_id"].is_unique)

        txt_ids = [x.strip() for x in p308_txt.read_text(encoding="utf-8").strip().split(",") if x.strip()]
        self.assertEqual(len(txt_ids), 308)
        self.assertEqual(set(txt_ids), set(p308["image_id"]))
        self.assertTrue(all(x.isdigit() for x in txt_ids))

        # After-308 longitudinal MCI count reaches 238 patients
        mci_patients = patients[patients["in_mci_survival_cohort"]]
        self.assertEqual(int((mci_patients["n_mri_visits_in_window_downloaded"] >= 2).sum()), 123)
        self.assertEqual(int((mci_patients["n_mri_visits_in_window_after_308"] >= 2).sum()), 238)

        # Privacy: zero ADNI PTIDs in summary JSON
        raw_summary = summary_p.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b\d{3}_S_\d{4}\b", raw_summary))
        self.assertFalse(summary.get("participant_identifiers_included", True))


if __name__ == "__main__":
    unittest.main()
