"""Synthetic-only tests for MRI batch stage checkpoints and resume decisions.

Run from the repository root after placing the updated run_pipeline.py at
scripts/run_pipeline.py using the project's Python environment.

All MRI-like files are tiny synthetic byte strings in TemporaryDirectory.
No ADNI data or project outputs are read or modified.
"""

import json
import tempfile
import unittest
import sys
import types
from pathlib import Path

# State tests do not execute NIfTI operations. Permit running in a lightweight
# test environment without nibabel; the project .venv uses the real package.
try:
    import nibabel  # noqa: F401
except ModuleNotFoundError:
    sys.modules["nibabel"] = types.ModuleType("nibabel")

from scripts.run_pipeline import (
    GPU_RUNTIME_STAGES,
    SHARED_STAGE_CONFIG_FILES,
    STAGE_ARTIFACTS,
    STAGE_IMPLEMENTATION_FILES,
    STAGE_RESOURCE_PATHS,
    STAGE_RUNTIME_PACKAGES,
    STAGE_STATE_FILENAME,
    atomic_write_json,
    classify_resume_states,
    commit_stage_checkpoint,
    compute_stage_config_hashes,
    inspect_stage_resume_state,
)

SOURCE_HASH = "a" * 64
CONFIG_HASH = "c" * 64
EXPECTED_CONFIG_HASHES = {name: CONFIG_HASH for name in STAGE_ARTIFACTS}
EXTRA_INPUT_HASH = "b" * 64


def create_stage_outputs(sample_root: Path, stage_name: str):
    """Create placeholder artifacts matching the canonical stage layout."""
    for relative in STAGE_ARTIFACTS[stage_name]:
        path = sample_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith("_provenance.json"):
            path.write_text(
                json.dumps({"schema_version": "SYNTHETIC_TEST_V1", "status": "PASS"}),
                encoding="utf-8",
            )
        else:
            path.write_bytes(f"synthetic:{stage_name}:{relative}".encode("utf-8"))


def commit_stage(sample_root: Path, stage_name: str):
    return commit_stage_checkpoint(
        sample_root=sample_root,
        expected_source_hash=SOURCE_HASH,
        stage_name=stage_name,
        input_hashes={
            "source_image": SOURCE_HASH,
            "synthetic_input": EXTRA_INPUT_HASH,
        },
        config_sha256=CONFIG_HASH,
        expected_config_hashes=EXPECTED_CONFIG_HASHES,
    )


class StageResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="btl_stage_resume_test_")
        self.root = Path(self.temp.name) / "subject_synthetic"

    def tearDown(self):
        self.temp.cleanup()

    def create_and_commit(self, stage_name):
        create_stage_outputs(self.root, stage_name)
        return commit_stage(self.root, stage_name)

    def test_missing_subject_directory_is_new(self):
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "NEW")
        self.assertEqual(result["resume_stage"], "synthstrip")

    def test_batch_classifier_counts_all_new_candidates(self):
        import pandas as pd

        candidates = pd.DataFrame({"image_id": [f"synthetic_{i:03d}" for i in range(147)]})
        source_hashes = {image_id: SOURCE_HASH for image_id in candidates["image_id"]}
        counts = classify_resume_states(
            candidates,
            self.root.parent / "batch_root",
            source_hashes,
            EXPECTED_CONFIG_HASHES,
        )
        self.assertEqual(counts["NEW"], 147)
        self.assertEqual(counts["INCOMPLETE_BLOCKED"], 0)
        self.assertEqual(sum(counts.values()), 147)

    def test_stagewise_resume_reaches_complete(self):
        self.root.mkdir()
        expected_next = [
            "pca_r04",
            "resample",
            "zscore_crop",
            "medicalnet",
        ]

        for index, stage_name in enumerate(STAGE_ARTIFACTS):
            self.create_and_commit(stage_name)
            result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
            if index < len(STAGE_ARTIFACTS) - 1:
                self.assertEqual(result["state"], f"RESUME_FROM_{expected_next[index].upper()}")
                self.assertEqual(result["resume_stage"], expected_next[index])
            else:
                self.assertEqual(result["state"], "COMPLETE_VERIFIED")
                self.assertIsNone(result["resume_stage"])

    def test_tampered_committed_artifact_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        artifact = self.root / STAGE_ARTIFACTS["synthstrip"][0]
        artifact.write_bytes(b"tampered")
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_partial_next_stage_output_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        partial = self.root / STAGE_ARTIFACTS["pca_r04"][0]
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"partial-transform")
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_missing_stage_provenance_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        self.create_and_commit("pca_r04")
        provenance = self.root / STAGE_ARTIFACTS["pca_r04"][1]
        provenance.unlink()
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_source_hash_change_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        result = inspect_stage_resume_state(self.root, "d" * 64, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_changed_stage_configuration_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        changed = dict(EXPECTED_CONFIG_HASHES)
        changed["synthstrip"] = "e" * 64
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, changed)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_existing_untracked_directory_is_blocked(self):
        self.root.mkdir()
        (self.root / "unexpected.txt").write_text("unknown", encoding="utf-8")
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_untracked_file_after_checkpoint_is_blocked(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        (self.root / "manual-note.txt").write_text("unexpected", encoding="utf-8")
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_non_contiguous_stage_ledger_is_blocked(self):
        self.root.mkdir()
        state = {
            "schema_version": "BTL_ADNI_MRI_STAGE_STATE_V1",
            "status": "IN_PROGRESS",
            "source_image_sha256": SOURCE_HASH,
            "completed_stages": ["pca_r04"],
            "stages": {"pca_r04": {"status": "PASS"}},
        }
        atomic_write_json(self.root / STAGE_STATE_FILENAME, state)
        result = inspect_stage_resume_state(self.root, SOURCE_HASH, EXPECTED_CONFIG_HASHES)
        self.assertEqual(result["state"], "INCOMPLETE_BLOCKED")

    def test_out_of_order_stage_commit_is_rejected(self):
        self.root.mkdir()
        create_stage_outputs(self.root, "pca_r04")
        with self.assertRaises(RuntimeError):
            commit_stage(self.root, "pca_r04")

    def test_bad_provenance_prevents_checkpoint_commit(self):
        self.root.mkdir()
        self.create_and_commit("synthstrip")
        create_stage_outputs(self.root, "pca_r04")
        provenance = self.root / STAGE_ARTIFACTS["pca_r04"][1]
        provenance.write_text(json.dumps({"status": "FAIL"}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            commit_stage(self.root, "pca_r04")

    def test_atomic_write_does_not_overwrite_when_temp_exists(self):
        self.root.mkdir()
        target = self.root / STAGE_STATE_FILENAME
        target.write_text('{"old": true}\n', encoding="utf-8")
        temp_path = target.with_name(target.name + ".tmp")
        temp_path.write_text("stale-temp", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            atomic_write_json(target, {"new": True})

        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"old": True})
        self.assertEqual(temp_path.read_text(encoding="utf-8"), "stale-temp")

    def test_atomic_write_leaves_no_temp_file_on_success(self):
        self.root.mkdir()
        target = self.root / STAGE_STATE_FILENAME
        atomic_write_json(target, {"ok": True})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})
        self.assertFalse(target.with_name(target.name + ".tmp").exists())


class RuntimeFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="btl_runtime_fingerprint_test_")
        self.repo = Path(self.temp.name)
        self._create_dependency_tree()

    def tearDown(self):
        self.temp.cleanup()

    def _create_dependency_tree(self):
        relative_paths = set(SHARED_STAGE_CONFIG_FILES)
        for values in STAGE_IMPLEMENTATION_FILES.values():
            relative_paths.update(values)
        for values in STAGE_RESOURCE_PATHS.values():
            relative_paths.update(values)

        for relative in sorted(relative_paths):
            path = self.repo / relative
            if relative == "assets/public/synthstrip":
                path.mkdir(parents=True, exist_ok=True)
                (path / "synthetic_asset.bin").write_bytes(b"synthetic-runtime-test")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"synthetic:{relative}".encode("utf-8"))

    def _runtime_metadata(self):
        metadata = {}
        for stage_name, packages in STAGE_RUNTIME_PACKAGES.items():
            cuda = None
            if stage_name in GPU_RUNTIME_STAGES:
                cuda = {
                    "pytorch_cuda_build": "13.0",
                    "cuda_runtime_initialized": True,
                    "gpu_name": "Synthetic GPU",
                    "gpu_capability": [8, 6],
                    "gpu_total_memory_bytes": 4_000_000_000,
                }
            metadata[stage_name] = {
                "python_version": "3.11.9",
                "packages": {package: "1.0.0" for package in packages},
                "cuda": cuda,
            }
        return metadata

    def test_unique_package_version_changes_only_owning_stage_fingerprint(self):
        baseline_metadata = self._runtime_metadata()
        baseline = compute_stage_config_hashes(self.repo, baseline_metadata)

        changed_metadata = self._runtime_metadata()
        changed_metadata["synthstrip"]["packages"]["xxhash"] = "2.0.0"
        changed = compute_stage_config_hashes(self.repo, changed_metadata)

        self.assertNotEqual(baseline["synthstrip"], changed["synthstrip"])
        for stage_name in STAGE_IMPLEMENTATION_FILES:
            if stage_name != "synthstrip":
                self.assertEqual(baseline[stage_name], changed[stage_name])

    def test_gpu_runtime_change_only_changes_the_stage_whose_runtime_changed(self):
        baseline_metadata = self._runtime_metadata()
        baseline = compute_stage_config_hashes(self.repo, baseline_metadata)

        changed_metadata = self._runtime_metadata()
        changed_metadata["medicalnet"]["cuda"]["gpu_name"] = "Different Synthetic GPU"
        changed = compute_stage_config_hashes(self.repo, changed_metadata)

        self.assertNotEqual(baseline["medicalnet"], changed["medicalnet"])
        for stage_name in STAGE_IMPLEMENTATION_FILES:
            if stage_name != "medicalnet":
                self.assertEqual(baseline[stage_name], changed[stage_name])

    def test_missing_required_package_version_fails_closed(self):
        metadata = self._runtime_metadata()
        del metadata["resample"]["packages"]["scipy"]
        with self.assertRaises(RuntimeError):
            compute_stage_config_hashes(self.repo, metadata)

    def test_missing_required_cuda_metadata_fails_closed(self):
        metadata = self._runtime_metadata()
        metadata["synthstrip"]["cuda"] = None
        with self.assertRaises(RuntimeError):
            compute_stage_config_hashes(self.repo, metadata)



if __name__ == "__main__":
    unittest.main()
