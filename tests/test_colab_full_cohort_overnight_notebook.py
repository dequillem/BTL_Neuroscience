import ast
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "colab_full_cohort_overnight.ipynb"


def _load_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _exec_functions(src: str, names: tuple[str, ...]) -> dict:
    tree = ast.parse(src)
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("BASELINE_FOLDER",):
                    selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict = {}
    exec(compile(mod, "<nb_cell>", "exec"), ns)
    return ns


class TestColabFullCohortOvernightNotebook(unittest.TestCase):
    def test_notebook_exists_and_all_code_cells_parse(self) -> None:
        self.assertTrue(NB_PATH.is_file(), f"Missing {NB_PATH}")
        code_cells = _load_code_cells(NB_PATH)
        self.assertEqual(len(code_cells), 6)
        for idx, src in enumerate(code_cells, start=1):
            ast.parse(src, filename=f"cell_{idx}.py")

    def test_safety_and_overnight_resilience_invariants(self) -> None:
        all_src = "\n".join(_load_code_cells(NB_PATH))
        for token in (
            'BRANCH = "eval_and_surv"',
            'BASELINE_NAMESPACE = "batch_baseline150_v2"',
            'EXTENDED_NAMESPACE = "batch_full_cohort_v1"',
            'NVIDIA_TF32_OVERRIDE',
            'PYTORCH_CUDA_ALLOC_CONF',
            'threading.Semaphore(n_gpu_slots)',
            'stop_event = threading.Event()',
            'cancel_futures=True',
            'MIN_DRIVE_FREE_GB',
            'redact_sensitive_text',
            'swapped_axis_idx = int(np.where(world_axes_src == world_axes_trg[i])[0][0])',
            '61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4',
        ):
            self.assertIn(token, all_src, f"Missing required invariant token: {token}")

    def test_gpu_worker_helpers_and_priority_discovery(self) -> None:
        code_cells = _load_code_cells(NB_PATH)
        c4 = _exec_functions(
            code_cells[3],
            ("canonical_image_id", "numeric_image_id", "discover_and_prioritize_scans"),
        )
        c5 = _exec_functions(
            code_cells[4],
            ("choose_worker_count", "choose_gpu_slots", "sync_completed_case_to_drive"),
        )

        # GPU / worker sizing checks
        self.assertEqual(c5["choose_gpu_slots"]("auto", 15.6), 1)   # T4
        self.assertEqual(c5["choose_gpu_slots"]("auto", 23.7), 2)   # L4
        self.assertEqual(c5["choose_gpu_slots"]("auto", 42.5), 5)   # A100-40GB
        self.assertEqual(c5["choose_gpu_slots"]("auto", 85.0), 6)   # A100-80GB / G4
        self.assertEqual(c5["choose_worker_count"]("auto", 12, 23.7), 6)
        self.assertEqual(c5["choose_worker_count"]("auto", 12, 42.5), 6)
        self.assertEqual(c5["choose_worker_count"]("auto", 16, 85.0), 8)

        # Canonical ID normalization
        self.assertEqual(c4["canonical_image_id"]("I123456"), "I123456")
        self.assertEqual(c4["canonical_image_id"]("123456"), "I123456")
        self.assertEqual(c4["numeric_image_id"]("I123456"), "123456")

        # Synthetic discovery + 6-tier priority sorting + cross-folder dedup
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            drive = Path(tmp) / "drive"
            nifti = root / "data" / "processed" / "mri" / "nifti"
            for rel in (
                "ADNI3_BASELINE_DOWNLOAD_V1/I100001/volume.nii.gz",  # Tier 0: Baseline 150
                "ADNI3_150/100001/volume.nii.gz",  # duplicate of baseline -> deduped
                "ADNI3_150/200001/volume.nii.gz",  # Tier 1: MCI longitudinal in-window (RID 10)
                "ADNI3_150/200002/volume.nii.gz",  # Tier 1: MCI longitudinal in-window (RID 10)
                "ADNI3_150/200003/volume.nii.gz",  # Tier 2: MCI single in-window (RID 20)
                "ADNI3_MRI_3D_P7/300001/volume.nii.gz",  # Tier 3: MCI clinical out-of-window (RID 30)
                "ADNI2/400001/volume.nii.gz",  # Tier 4: MRI-only longitudinal (RID 40)
                "ADNI2/400002/volume.nii.gz",  # Tier 4: MRI-only longitudinal (RID 40)
                "ADNI2/500001/volume.nii.gz",  # Tier 5: MRI-only single (RID 50)
            ):
                p = nifti / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"synthetic-nifti")

            master_dir = root / "data" / "manifests" / "master"
            master_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {"image_id": "200001", "RID": "10", "in_mci_survival_cohort": "True", "in_survival_risk_window": "True", "modality_group_downloaded": "MRI_AND_CLINICAL"},
                    {"image_id": "200002", "RID": "10", "in_mci_survival_cohort": "True", "in_survival_risk_window": "True", "modality_group_downloaded": "MRI_AND_CLINICAL"},
                    {"image_id": "200003", "RID": "20", "in_mci_survival_cohort": "True", "in_survival_risk_window": "True", "modality_group_downloaded": "MRI_AND_CLINICAL"},
                    {"image_id": "300001", "RID": "30", "in_mci_survival_cohort": "True", "in_survival_risk_window": "False", "modality_group_downloaded": "MRI_AND_CLINICAL"},
                    {"image_id": "400001", "RID": "40", "in_mci_survival_cohort": "False", "in_survival_risk_window": "False", "modality_group_downloaded": "MRI_ONLY"},
                    {"image_id": "400002", "RID": "40", "in_mci_survival_cohort": "False", "in_survival_risk_window": "False", "modality_group_downloaded": "MRI_ONLY"},
                    {"image_id": "500001", "RID": "50", "in_mci_survival_cohort": "False", "in_survival_risk_window": "False", "modality_group_downloaded": "MRI_ONLY"},
                ]
            ).to_csv(master_dir / "master_mri_longitudinal_manifest.csv", index=False)

            q = c4["discover_and_prioritize_scans"](root, drive, "batch_baseline150_v2", "batch_full_cohort_v1")
            self.assertEqual(
                [r["numeric_id"] for r in q],
                ["100001", "200001", "200002", "200003", "300001", "400001", "400002", "500001"],
            )
            self.assertEqual([r["tier"] for r in q], [0, 1, 1, 2, 3, 4, 4, 5])
            self.assertEqual(q[0]["target_namespace"], "batch_baseline150_v2")
            self.assertEqual(q[1]["target_namespace"], "batch_full_cohort_v1")
            self.assertTrue(q[1]["drive_dir"].endswith("I200001"))

            q_clin = c4["discover_and_prioritize_scans"](
                root, drive, "batch_baseline150_v2", "batch_full_cohort_v1", only_mri_and_clinical=True
            )
            self.assertEqual(
                [r["numeric_id"] for r in q_clin],
                ["100001", "200001", "200002", "200003", "300001"],
            )

            # Atomic sync test
            src_case = Path(tmp) / "local_case"
            src_case.mkdir()
            (src_case / "ok.txt").write_text("verified", encoding="utf-8")
            dst_case = drive / "batch_full_cohort_v1" / "I200001"
            c5["sync_completed_case_to_drive"](src_case, dst_case)
            self.assertEqual((dst_case / "ok.txt").read_text(encoding="utf-8"), "verified")


if __name__ == "__main__":
    unittest.main()
