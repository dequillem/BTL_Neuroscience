"""Synthetic-only tests for sequential MRI batch orchestration."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

from scripts.run_pipeline import (
    STAGE_ARTIFACTS,
    _has_symlink_ancestor,
    inspect_stage_resume_state,
    sha256_file,
)
import scripts.mri_batch_executor as mri_batch_executor
import scripts.process_lifecycle as process_lifecycle
from scripts.mri_batch_executor import (
    STAGE_ORDER,
    STAGE_TIMEOUT_SECONDS,
    StageExecutionError,
    build_stage_command,
    execute_batch,
    execute_candidate,
    run_stage_process,
    validate_batch_output_plan,
    validate_stage_outputs,
)
from scripts.process_lifecycle import ProcessTimeoutError, run_process_tree


class BatchExecutorSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="btl_executor_synthetic_")
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        self.source = self.repo / "native_source_synthetic.nii.gz"
        self.source.write_bytes(b"synthetic-native-source")
        (self.repo / "data/reference").mkdir(parents=True)
        (self.repo / "data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz").write_bytes(b"reference")
        (self.repo / "data/reference/MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz").write_bytes(b"reference-mask")
        (self.repo / "results/pretrained_weights").mkdir(parents=True)
        (self.repo / "results/pretrained_weights/resnet_18_23dataset.pth").write_bytes(b"checkpoint")
        self.sample_root = self.repo / "batch" / "synthetic_case"
        self.source_hash = sha256_file(self.source)
        self.config_hashes = {name: (chr(97 + i) * 64) for i, name in enumerate(STAGE_ORDER)}
        self.ran = []

    def tearDown(self):
        self.temp.cleanup()

    def _write_stage_artifacts(self, stage_name, sample_root):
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

    def fake_runner(self, stage_name, command, repo, source_path, sample_root):
        self.ran.append(stage_name)
        self._write_stage_artifacts(stage_name, sample_root)

    @staticmethod
    def fake_validator(stage_name, repo, source_path, sample_root):
        for relative in STAGE_ARTIFACTS[stage_name]:
            assert (sample_root / relative).is_file()

    def run_candidate(self, runner=None):
        return execute_candidate(
            repo=self.repo,
            source_path=self.source,
            sample_root=self.sample_root,
            expected_source_hash=self.source_hash,
            expected_config_hashes=self.config_hashes,
            stage_runner=runner or self.fake_runner,
            stage_validator=self.fake_validator,
        )

    def test_all_stages_run_in_canonical_order_and_complete_checkpoint(self):
        result = self.run_candidate()
        self.assertEqual(result, "COMPLETE_VERIFIED")
        self.assertEqual(self.ran, list(STAGE_ORDER))
        state = inspect_stage_resume_state(
            self.sample_root, self.source_hash, self.config_hashes
        )
        self.assertEqual(state["state"], "COMPLETE_VERIFIED")

    def test_resample_command_uses_native_source_not_stripped_output(self):
        command = build_stage_command("resample", self.repo, self.source, self.sample_root)
        index = command.index("--source-image")
        self.assertEqual(Path(command[index + 1]), self.source.resolve())
        self.assertNotIn("stripped.nii.gz", command[index + 1])

    def test_resume_starts_at_first_uncommitted_stage(self):
        def fail_at_pca(stage_name, command, repo, source_path, sample_root):
            if stage_name == "pca_r04":
                raise RuntimeError("synthetic stop")
            self.fake_runner(stage_name, command, repo, source_path, sample_root)

        with self.assertRaises(RuntimeError):
            self.run_candidate(fail_at_pca)
        self.assertEqual(self.ran, ["synthstrip"])
        decision = inspect_stage_resume_state(
            self.sample_root, self.source_hash, self.config_hashes
        )
        self.assertEqual(decision["state"], "RESUME_FROM_PCA_R04")

        self.ran.clear()
        self.assertEqual(self.run_candidate(), "COMPLETE_VERIFIED")
        self.assertEqual(self.ran, list(STAGE_ORDER[1:]))

    def test_existing_untracked_output_is_blocked_before_any_stage(self):
        self.sample_root.mkdir(parents=True)
        (self.sample_root / "unexpected.txt").write_text("synthetic", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self.run_candidate()
        self.assertEqual(self.ran, [])

    def test_validation_failure_prevents_stage_checkpoint(self):
        def fail_validation(stage_name, repo, source_path, sample_root):
            if stage_name == "pca_r04":
                raise RuntimeError("synthetic validation failure")
            self.fake_validator(stage_name, repo, source_path, sample_root)

        with self.assertRaises(RuntimeError):
            execute_candidate(
                repo=self.repo,
                source_path=self.source,
                sample_root=self.sample_root,
                expected_source_hash=self.source_hash,
                expected_config_hashes=self.config_hashes,
                stage_runner=self.fake_runner,
                stage_validator=fail_validation,
            )
        state = inspect_stage_resume_state(
            self.sample_root, self.source_hash, self.config_hashes
        )
        self.assertEqual(state["state"], "INCOMPLETE_BLOCKED")
        self.assertEqual(self.ran, ["synthstrip", "pca_r04"])

    def test_source_hash_mismatch_stops_before_stage(self):
        with self.assertRaises(RuntimeError):
            execute_candidate(
                repo=self.repo,
                source_path=self.source,
                sample_root=self.sample_root,
                expected_source_hash="0" * 64,
                expected_config_hashes=self.config_hashes,
                stage_runner=self.fake_runner,
                stage_validator=self.fake_validator,
            )
        self.assertEqual(self.ran, [])

    def _prepare_medicalnet_fixture(self):
        """Create a fully synthetic MedicalNet validation fixture."""
        zscore_dir = self.sample_root / "zscore_crop"
        medicalnet_dir = self.sample_root / "medicalnet"
        checkpoint = (
            self.repo
            / "results/pretrained_weights/resnet_18_23dataset.pth"
        )

        zscore_dir.mkdir(parents=True, exist_ok=True)
        medicalnet_dir.mkdir(parents=True, exist_ok=True)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

        volume = zscore_dir / "preprocessed.nii.gz"
        mask = zscore_dir / "cropped_brain_mask.nii.gz"
        preprocessing_provenance = (
            zscore_dir / "zscore_crop_provenance.json"
        )
        embedding_path = medicalnet_dir / "embedding.npy"
        provenance_path = (
            medicalnet_dir / "medicalnet_provenance.json"
        )

        volume.write_bytes(b"synthetic-volume")
        mask.write_bytes(b"synthetic-mask")
        preprocessing_provenance.write_text(
            json.dumps({"status": "PASS", "synthetic": True}),
            encoding="utf-8",
        )
        checkpoint.write_bytes(b"synthetic-checkpoint")

        embedding = np.arange(1, 513, dtype=np.float32)
        with embedding_path.open("wb") as f:
            np.save(f, embedding)

        checkpoint_hash = sha256_file(checkpoint)

        provenance = {
            "schema_version": "MEDICALNET_SINGLE_MRI_EMBEDDING_V1",
            "status": "PASS",
            "model": {
                "checkpoint_sha256": checkpoint_hash,
            },
            "input": {
                "sha256_volume": sha256_file(volume),
                "sha256_mask": sha256_file(mask),
                "sha256_preprocessing_provenance": (
                    sha256_file(preprocessing_provenance)
                ),
            },
            "inference": {
                "embedding_dimension": 512,
                "precision": "float32",
                "batch_size": 1,
                "inference_mode": True,
            },
            "integrity": {
                "checkpoint_sha256": checkpoint_hash,
                "embedding_sha256": sha256_file(embedding_path),
            },
        }

        provenance_path.write_text(
            json.dumps(provenance, indent=2),
            encoding="utf-8",
        )

        return {
            "volume": volume,
            "mask": mask,
            "provenance": provenance_path,
        }

    def test_medicalnet_validator_accepts_valid_synthetic_inputs(self):
        self._prepare_medicalnet_fixture()

        validate_stage_outputs(
            "medicalnet",
            self.repo,
            self.source,
            self.sample_root,
        )

    def test_medicalnet_validator_rejects_modified_input(self):
        paths = self._prepare_medicalnet_fixture()

        paths["volume"].write_bytes(b"modified-synthetic-volume")

        with self.assertRaisesRegex(
            RuntimeError,
            "MedicalNet input provenance mismatch",
        ):
            validate_stage_outputs(
                "medicalnet",
                self.repo,
                self.source,
                self.sample_root,
            )

    def test_medicalnet_validator_rejects_missing_input_hash(self):
        self._prepare_medicalnet_fixture()

        provenance_path = (
            self.sample_root
            / "medicalnet/medicalnet_provenance.json"
        )
        provenance = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        del provenance["input"]["sha256_mask"]

        provenance_path.write_text(
            json.dumps(provenance, indent=2),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "MedicalNet input provenance mismatch",
        ):
            validate_stage_outputs(
                "medicalnet",
                self.repo,
                self.source,
                self.sample_root,
            )

    # ---------- Synthetic subprocess lifecycle tests ----------

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
            ]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(0x00100000, False, int(pid))
            if not handle:
                return False
            try:
                result = kernel32.WaitForSingleObject(handle, 0)
            finally:
                kernel32.CloseHandle(handle)
            return result == 258  # WAIT_TIMEOUT: process still active.

        try:
            os.kill(int(pid), 0)
        except OSError:
            return False
        return True

    def _wait_until_process_gone(self, pid: int, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._pid_is_alive(pid):
                return True
            time.sleep(0.05)
        return not self._pid_is_alive(pid)

    def _write_parent_child_script(self):
        script = self.repo / "synthetic_parent_child.py"
        script.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "parent_pid, child_pid, child_code = sys.argv[1:4]\n"
            "pathlib.Path(parent_pid).write_text(str(os.getpid()), encoding='utf-8')\n"
            "subprocess.Popen([sys.executable, '-c', child_code, child_pid])\n"
            "deadline = time.monotonic() + 10\n"
            "while not pathlib.Path(child_pid).exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.02)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        child_code = (
            "import os, pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
            "time.sleep(60)\n"
        )
        return script, child_code

    def test_successful_subprocess_execution(self):
        marker = self.repo / "success.marker"
        command = [
            sys.executable,
            "-c",
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ok', encoding='utf-8'); print('done')",
            str(marker),
        ]
        run_stage_process(
            "pca_r04",
            command,
            self.repo,
            self.source,
            self.sample_root,
            timeout_seconds=10,
        )
        self.assertEqual(marker.read_text(encoding="utf-8"), "ok")

    def test_nonzero_exit_code_reports_sanitized_failure(self):
        command = [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('failed at ' + sys.argv[1]); sys.exit(7)",
            str(self.source),
        ]
        with self.assertRaises(StageExecutionError) as context:
            run_stage_process(
                "pca_r04",
                command,
                self.repo,
                self.source,
                self.sample_root,
                timeout_seconds=10,
            )
        message = str(context.exception)
        self.assertIn("exit code 7", message)
        self.assertIn("<NATIVE_MRI>", message)
        self.assertNotIn(str(self.source), message)

    def test_timeout_terminates_stage_and_raises(self):
        pid_file = self.repo / "sleep.pid"
        command = [
            sys.executable,
            "-c",
            "import os, pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); time.sleep(60)",
            str(pid_file),
        ]
        started = time.monotonic()
        with self.assertRaises(StageExecutionError) as context:
            run_stage_process(
                "pca_r04",
                command,
                self.repo,
                self.source,
                self.sample_root,
                timeout_seconds=1.0,
            )
        elapsed = time.monotonic() - started
        self.assertIn("exceeded its timeout", str(context.exception))
        self.assertLess(elapsed, 15.0)
        self.assertTrue(pid_file.is_file())
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertTrue(self._wait_until_process_gone(pid))

    @unittest.skipUnless(os.name == "nt", "Windows process-tree termination test")
    def test_timeout_terminates_windows_child_process_tree(self):
        script, child_code = self._write_parent_child_script()
        parent_pid_file = self.repo / "parent.pid"
        child_pid_file = self.repo / "child.pid"
        with self.assertRaises(StageExecutionError):
            run_stage_process(
                "pca_r04",
                [
                    sys.executable,
                    str(script),
                    str(parent_pid_file),
                    str(child_pid_file),
                    child_code,
                ],
                self.repo,
                self.source,
                self.sample_root,
                timeout_seconds=4.0,
            )
        self.assertTrue(parent_pid_file.is_file())
        self.assertTrue(child_pid_file.is_file())
        parent_pid = int(parent_pid_file.read_text(encoding="utf-8").strip())
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        self.assertTrue(self._wait_until_process_gone(parent_pid))
        self.assertTrue(self._wait_until_process_gone(child_pid))

    def test_keyboard_interrupt_cleanup_terminates_tree(self):
        script, child_code = self._write_parent_child_script()
        parent_pid_file = self.repo / "kb_parent.pid"
        child_pid_file = self.repo / "kb_child.pid"
        original_communicate = subprocess.Popen.communicate
        state = {"raised": False}

        def interrupt_during_wait(process, *args, **kwargs):
            if not state["raised"]:
                deadline = time.monotonic() + 10
                while (
                    not child_pid_file.exists()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                state["raised"] = True
                raise KeyboardInterrupt()
            return original_communicate(process, *args, **kwargs)

        with mock.patch.object(
            subprocess.Popen, "communicate", new=interrupt_during_wait
        ):
            with self.assertRaises(KeyboardInterrupt):
                run_stage_process(
                    "pca_r04",
                    [
                        sys.executable,
                        str(script),
                        str(parent_pid_file),
                        str(child_pid_file),
                        child_code,
                    ],
                    self.repo,
                    self.source,
                    self.sample_root,
                    timeout_seconds=30.0,
                )
        self.assertTrue(parent_pid_file.is_file())
        self.assertTrue(child_pid_file.is_file())
        parent_pid = int(parent_pid_file.read_text(encoding="utf-8").strip())
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        self.assertTrue(self._wait_until_process_gone(parent_pid))
        self.assertTrue(self._wait_until_process_gone(child_pid))

    def test_process_timeout_error_from_lifecycle_contains_no_paths(self):
        with self.assertRaises(ProcessTimeoutError):
            run_process_tree(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=self.repo,
                timeout=0.5,
            )

    @unittest.skipUnless(os.name == "nt", "Windows suspended-start test")
    def test_windows_job_assignment_failure_cleans_up_suspended_child(self):
        marker = self.repo / "assignment_failure.marker"
        created = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            created.append((process, kwargs))
            return process

        closed_handles = []
        original_close = process_lifecycle._WindowsJob.close

        def recording_close(job):
            closed_handles.append(job.handle)
            original_close(job)

        command = [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text('ran', encoding='utf-8')"
            ),
            str(marker),
        ]
        with mock.patch.object(
            process_lifecycle.subprocess,
            "Popen",
            side_effect=recording_popen,
        ), mock.patch.object(
            process_lifecycle._WindowsJob,
            "assign",
            return_value=False,
        ), mock.patch.object(
            process_lifecycle._WindowsJob,
            "close",
            new=recording_close,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "assignment failed"
            ):
                run_process_tree(command, cwd=self.repo, timeout=5)

        self.assertEqual(len(created), 1)
        process, kwargs = created[0]
        self.assertEqual(kwargs.get("creationflags"), 0x00000004)
        self.assertIsNotNone(process.poll())
        self.assertTrue(self._wait_until_process_gone(process.pid))
        self.assertFalse(marker.exists())
        self.assertTrue(closed_handles)
        self.assertIsNotNone(closed_handles[0])
        self.assertTrue(all(handle is None for handle in closed_handles[1:]))

    @unittest.skipUnless(os.name == "nt", "Windows suspended-start test")
    def test_windows_job_assignment_exception_cleans_up_suspended_child(self):
        marker = self.repo / "assignment_exception.marker"
        created = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            created.append((process, kwargs))
            return process

        closed_handles = []
        original_close = process_lifecycle._WindowsJob.close

        def recording_close(job):
            closed_handles.append(job.handle)
            original_close(job)

        command = [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text('ran', encoding='utf-8')"
            ),
            str(marker),
        ]
        with mock.patch.object(
            process_lifecycle.subprocess,
            "Popen",
            side_effect=recording_popen,
        ), mock.patch.object(
            process_lifecycle._WindowsJob,
            "assign",
            side_effect=OSError("synthetic assignment error"),
        ), mock.patch.object(
            process_lifecycle._WindowsJob,
            "close",
            new=recording_close,
        ):
            with self.assertRaisesRegex(OSError, "synthetic assignment error"):
                run_process_tree(command, cwd=self.repo, timeout=5)

        self.assertEqual(len(created), 1)
        process, _ = created[0]
        self.assertIsNotNone(process.poll())
        self.assertTrue(self._wait_until_process_gone(process.pid))
        self.assertFalse(marker.exists())
        self.assertTrue(closed_handles)
        self.assertIsNotNone(closed_handles[0])
        self.assertTrue(all(handle is None for handle in closed_handles[1:]))

    @unittest.skipUnless(os.name == "nt", "Windows suspended-start test")
    def test_windows_resume_failure_terminates_assigned_tree_and_closes_handles(self):
        marker = self.repo / "resume_failure.marker"
        created = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            created.append((process, kwargs))
            return process

        closed_handles = []
        original_close = process_lifecycle._WindowsJob.close

        def recording_close(job):
            closed_handles.append(job.handle)
            original_close(job)

        command = [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "pathlib.Path(sys.argv[1]).write_text('ran', encoding='utf-8')"
            ),
            str(marker),
        ]
        with mock.patch.object(
            process_lifecycle.subprocess,
            "Popen",
            side_effect=recording_popen,
        ), mock.patch.object(
            process_lifecycle,
            "_windows_resume_process",
            return_value=False,
        ), mock.patch.object(
            process_lifecycle._WindowsJob,
            "close",
            new=recording_close,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "resume failed"
            ):
                run_process_tree(command, cwd=self.repo, timeout=5)

        self.assertEqual(len(created), 1)
        process, _ = created[0]
        self.assertIsNotNone(process.poll())
        self.assertTrue(self._wait_until_process_gone(process.pid))
        self.assertFalse(marker.exists())
        self.assertTrue(closed_handles)
        self.assertIsNotNone(closed_handles[0])
        self.assertTrue(all(handle is None for handle in closed_handles[1:]))

    def test_stage_process_failure_does_not_commit_checkpoint(self):
        def fail_on_pca(stage_name, command, repo, source_path, sample_root):
            if stage_name == "pca_r04":
                raise StageExecutionError("synthetic stage failure")
            self.fake_runner(stage_name, command, repo, source_path, sample_root)

        with self.assertRaises(StageExecutionError):
            self.run_candidate(fail_on_pca)
        decision = inspect_stage_resume_state(
            self.sample_root, self.source_hash, self.config_hashes
        )
        self.assertEqual(decision["state"], "RESUME_FROM_PCA_R04")
        self.assertEqual(self.ran, ["synthstrip"])
        state = json.loads(
            (self.sample_root / "batch_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["completed_stages"], ["synthstrip"])

    def test_outer_synthstrip_timeout_exceeds_inner_timeout(self):
        self.assertGreater(STAGE_TIMEOUT_SECONDS["synthstrip"], 3600)
        self.assertTrue(all(value > 0 for value in STAGE_TIMEOUT_SECONDS.values()))

    # ---------- Sequential batch execution tests ----------

    def _prepare_batch_candidates(self, image_ids):
        nifti_root = self.repo / "synthetic_nifti"
        batch_root = self.repo / "synthetic_batch"
        records = []
        for image_id in image_ids:
            path = nifti_root / image_id / "volume.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic-source:{image_id}".encode("utf-8"))
            records.append(
                {
                    "image_id": image_id,
                    "source_hash": sha256_file(path),
                }
            )
        return nifti_root, batch_root, records

    def test_batch_executes_candidates_sequentially_in_input_order(self):
        nifti_root, batch_root, records = self._prepare_batch_candidates(
            ["case_a", "case_b", "case_c"]
        )
        order = []
        active = {"count": 0, "maximum": 0}

        def batch_runner(stage_name, command, repo, source_path, sample_root):
            active["count"] += 1
            active["maximum"] = max(active["maximum"], active["count"])
            try:
                order.append((sample_root.name, stage_name))
                time.sleep(0.005)
                self._write_stage_artifacts(stage_name, sample_root)
            finally:
                active["count"] -= 1

        progress = []
        summary = execute_batch(
            records,
            repo=self.repo,
            nifti_root=nifti_root,
            batch_root=batch_root,
            expected_config_hashes=self.config_hashes,
            stage_runner=batch_runner,
            stage_validator=self.fake_validator,
            progress_callback=lambda index, total, status: progress.append(
                (index, total, status)
            ),
        )
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["completed"], 3)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(active["maximum"], 1)
        candidate_sequence = [
            sample_name for sample_name, stage_name in order
            if stage_name == "synthstrip"
        ]
        self.assertEqual(candidate_sequence, ["case_a", "case_b", "case_c"])
        self.assertEqual(
            [entry[0] for entry in progress], [1, 2, 3]
        )
        for record in records:
            decision = inspect_stage_resume_state(
                batch_root / record["image_id"],
                record["source_hash"],
                self.config_hashes,
            )
            self.assertEqual(decision["state"], "COMPLETE_VERIFIED")

    def test_batch_failed_candidate_leaves_resume_state_and_continues(self):
        nifti_root, batch_root, records = self._prepare_batch_candidates(
            ["case_fail", "case_ok"]
        )

        def fail_first_candidate(stage_name, command, repo, source_path, sample_root):
            if sample_root.name == "case_fail" and stage_name == "pca_r04":
                raise StageExecutionError("synthetic failure")
            self._write_stage_artifacts(stage_name, sample_root)

        summary = execute_batch(
            records,
            repo=self.repo,
            nifti_root=nifti_root,
            batch_root=batch_root,
            expected_config_hashes=self.config_hashes,
            stage_runner=fail_first_candidate,
            stage_validator=self.fake_validator,
        )
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["failed"], 1)
        failed_state = inspect_stage_resume_state(
            batch_root / "case_fail",
            records[0]["source_hash"],
            self.config_hashes,
        )
        self.assertEqual(failed_state["state"], "RESUME_FROM_PCA_R04")
        ok_state = inspect_stage_resume_state(
            batch_root / "case_ok",
            records[1]["source_hash"],
            self.config_hashes,
        )
        self.assertEqual(ok_state["state"], "COMPLETE_VERIFIED")

    def test_batch_preflight_rejects_duplicate_candidates_before_stage(self):
        nifti_root, batch_root, records = self._prepare_batch_candidates(
            ["case_dup"]
        )
        duplicate_records = [records[0], dict(records[0])]
        with self.assertRaises(RuntimeError):
            execute_batch(
                duplicate_records,
                repo=self.repo,
                nifti_root=nifti_root,
                batch_root=batch_root,
                expected_config_hashes=self.config_hashes,
                stage_runner=lambda *args: self.fail("stage must not run"),
                stage_validator=self.fake_validator,
            )
        self.assertFalse(batch_root.exists())

    def test_batch_preflight_rejects_unexpected_output_directory(self):
        nifti_root, batch_root, records = self._prepare_batch_candidates(
            ["case_a"]
        )
        batch_root.mkdir(parents=True)
        (batch_root / "unexpected_directory").mkdir()
        ran = []
        with self.assertRaises(RuntimeError):
            validate_batch_output_plan(
                records,
                batch_root=batch_root,
                expected_config_hashes=self.config_hashes,
            )
        with self.assertRaises(RuntimeError):
            execute_batch(
                records,
                repo=self.repo,
                nifti_root=nifti_root,
                batch_root=batch_root,
                expected_config_hashes=self.config_hashes,
                stage_runner=lambda *args: ran.append(args),
                stage_validator=self.fake_validator,
            )
        self.assertEqual(ran, [])

    # ---------- Synthetic CLI mode tests ----------

    @staticmethod
    def _write_csv(path: Path, fieldnames, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _build_synthetic_cli_environment(self):
        import scripts.run_pipeline as run_pipeline

        temp = tempfile.TemporaryDirectory(prefix="btl_cli_synthetic_")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        repo = root / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts" / "run_pipeline.py").write_text(
            "# synthetic placeholder\n", encoding="utf-8"
        )
        nifti_root = (
            repo
            / "data"
            / "processed"
            / "mri"
            / "nifti"
            / "ADNI3_BASELINE_DOWNLOAD_V1"
        )
        image_ids = [f"case_{index:03d}" for index in range(150)]
        pilot_ids = image_ids[:2]
        pending_id = image_ids[2]

        source_hashes = {}
        for image_id in image_ids:
            source = nifti_root / image_id / "volume.nii.gz"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"synthetic-mri:{image_id}".encode("utf-8"))
            source_hashes[image_id] = sha256_file(source)

        download_fields = [
            "image_id",
            "subject_id",
            "download_status",
            "nifti_validation_status",
            "dicom_validation_status",
            "conversion_status",
            "series_type",
            "mri_protocol_phase",
            "acquisition_type",
        ]
        selected_fields = [
            "image_id",
            "subject_id",
            "selection_rule_status",
            "date_delta_days",
        ]
        conversion_fields = [
            "image_id",
            "subject_id",
            "conversion_status",
            "validation_status",
            "nifti_path",
            "output_sha256",
        ]
        download_rows = []
        selected_rows = []
        conversion_rows = []
        for index, image_id in enumerate(image_ids):
            subject_id = f"subject_{index:03d}"
            selection_rule = (
                "PENDING TEAM APPROVAL"
                if image_id == pending_id
                else "Not needed - one QC-selected eligible record."
            )
            relativized = (
                "data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/"
                f"{image_id}/volume.nii.gz"
            )
            download_rows.append(
                {
                    "image_id": image_id,
                    "subject_id": subject_id,
                    "download_status": "DOWNLOADED",
                    "nifti_validation_status": "VALIDATED_EXISTING_NIFTI",
                    "dicom_validation_status": "COMPLETE_READABLE_EXACT_SERIES",
                    "conversion_status": "VALIDATED",
                    "series_type": "T1w",
                    "mri_protocol_phase": "ADNI3",
                    "acquisition_type": "3D",
                }
            )
            selected_rows.append(
                {
                    "image_id": image_id,
                    "subject_id": subject_id,
                    "selection_rule_status": selection_rule,
                    "date_delta_days": "0",
                }
            )
            conversion_rows.append(
                {
                    "image_id": image_id,
                    "subject_id": subject_id,
                    "conversion_status": "CONVERTED",
                    "validation_status": "PASS",
                    "nifti_path": relativized,
                    "output_sha256": source_hashes[image_id],
                }
            )

        manifest_root = repo / "data" / "manifests" / "mri" / "baseline"
        download_path = (
            manifest_root / "download"
            / "ADNI3_baseline_MRI_download_manifest_v2.csv"
        )
        selected_path = (
            manifest_root / "selected"
            / "ADNI3_selected_MRI_manifest.csv"
        )
        conversion_path = (
            manifest_root / "conversion"
            / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"
        )
        self._write_csv(download_path, download_fields, download_rows)
        self._write_csv(selected_path, selected_fields, selected_rows)
        self._write_csv(conversion_path, conversion_fields, conversion_rows)

        local_appdata = root / "localappdata"
        pilot_root = local_appdata / "BTL_Neuroscience" / "adni_mri"
        for number, image_id in enumerate(pilot_ids, start=1):
            provenance_path = (
                pilot_root
                / f"pilot_resample_0{number}"
                / "resampling_provenance.json"
            )
            provenance_path.parent.mkdir(parents=True, exist_ok=True)
            provenance_path.write_text(
                json.dumps(
                    {
                        "integrity": {
                            "source_image_sha256": source_hashes[image_id]
                        }
                    }
                ),
                encoding="utf-8",
            )
        return root, repo, local_appdata, nifti_root, image_ids

    def test_dry_run_never_launches_a_stage(self):
        import scripts.run_pipeline as run_pipeline

        root, repo, local_appdata, nifti_root, image_ids = (
            self._build_synthetic_cli_environment()
        )
        output = io.StringIO()
        with mock.patch.object(
            run_pipeline, "__file__", str(repo / "scripts" / "run_pipeline.py")
        ), mock.patch.dict(
            os.environ, {"LOCALAPPDATA": str(local_appdata)}
        ), mock.patch.object(
            sys,
            "argv",
            ["scripts/run_pipeline.py", "--dry-run"],
        ), mock.patch.object(
            mri_batch_executor,
            "run_stage_process",
            side_effect=AssertionError("dry-run launched a stage"),
        ) as stage_mock, mock.patch.object(
            mri_batch_executor,
            "execute_batch",
            side_effect=AssertionError("dry-run executed batch"),
        ) as batch_mock, contextlib.redirect_stdout(output):
            run_pipeline.main()
        self.assertIn("DRY-RUN RESULT: PASS", output.getvalue())
        self.assertIn("Processing started: NO", output.getvalue())
        self.assertEqual(stage_mock.call_count, 0)
        self.assertEqual(batch_mock.call_count, 0)
        self.assertFalse(
            (local_appdata / "BTL_Neuroscience" / "adni_mri" / "batch_v1").exists()
        )

    def test_execute_batch_preflight_failure_prevents_all_execution(self):
        import scripts.run_pipeline as run_pipeline

        root, repo, local_appdata, nifti_root, image_ids = (
            self._build_synthetic_cli_environment()
        )
        (nifti_root / image_ids[5] / "volume.nii.gz").unlink()
        output = io.StringIO()
        with mock.patch.object(
            run_pipeline, "__file__", str(repo / "scripts" / "run_pipeline.py")
        ), mock.patch.dict(
            os.environ, {"LOCALAPPDATA": str(local_appdata)}
        ), mock.patch.object(
            sys,
            "argv",
            ["scripts/run_pipeline.py", "--execute-batch"],
        ), mock.patch.object(
            mri_batch_executor,
            "run_stage_process",
            side_effect=AssertionError("preflight failure launched a stage"),
        ) as stage_mock, mock.patch.object(
            mri_batch_executor,
            "execute_batch",
            side_effect=AssertionError("preflight failure executed batch"),
        ) as batch_mock, contextlib.redirect_stdout(output):
            with self.assertRaises(RuntimeError):
                run_pipeline.main()
        self.assertEqual(stage_mock.call_count, 0)
        self.assertEqual(batch_mock.call_count, 0)
        self.assertFalse(
            (local_appdata / "BTL_Neuroscience" / "adni_mri" / "batch_v1").exists()
        )

if __name__ == "__main__":
    unittest.main()
