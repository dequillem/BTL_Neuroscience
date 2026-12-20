"""Synthetic-only tests for the isolated optimization lab.

No ADNI data, batch_v1 outputs, checkpoints, or real benchmark_v1 files are
read or written. All fixtures live in TemporaryDirectory.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.optimization_lab import benchmark, common, worker_protocol


class OptimizationLabSyntheticTests(unittest.TestCase):
    def test_jobs_protocol_valid_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jobs_path = tmp_path / "jobs.json"
            job = {
                "volume": "v.nii.gz",
                "mask": "m.nii.gz",
                "preprocessing_provenance": "p.json",
                "output_dir": "out",
            }
            jobs_path.write_text(
                json.dumps(
                    {
                        "schema_version": worker_protocol.EXPECTED_JOBS_SCHEMA,
                        "jobs": [job],
                    }
                ),
                encoding="utf-8",
            )
            loaded = worker_protocol.load_jobs(jobs_path)
            self.assertEqual(loaded, [job])

            jobs_path.write_text(
                json.dumps(
                    {
                        "schema_version": worker_protocol.EXPECTED_JOBS_SCHEMA,
                        "jobs": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                worker_protocol.load_jobs(jobs_path)

            jobs_path.write_text(
                json.dumps(
                    {
                        "schema_version": worker_protocol.EXPECTED_JOBS_SCHEMA,
                        "jobs": [{**job, "extra": "x"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                worker_protocol.load_jobs(jobs_path)

            jobs_path.write_text(
                json.dumps(
                    {
                        "schema_version": "WRONG",
                        "jobs": [job],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                worker_protocol.load_jobs(jobs_path)

    def test_require_regular_input_rejects_missing_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(RuntimeError):
                worker_protocol.require_regular_input(tmp_path / "missing.bin")
            with self.assertRaises(RuntimeError):
                worker_protocol.require_regular_input(tmp_path)
            real = tmp_path / "real.bin"
            real.write_bytes(b"abc")
            self.assertEqual(
                worker_protocol.require_regular_input(real), real
            )
            link = tmp_path / "link.bin"
            try:
                os.symlink(real, link)
            except (OSError, NotImplementedError):
                self.skipTest("Symbolic links are unavailable in this environment.")
            with self.assertRaises(RuntimeError):
                worker_protocol.require_regular_input(link)

    def test_atomic_write_json_and_common_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "summary.json"
            worker_protocol.atomic_write_json(target, {"a": 1})
            self.assertEqual(json.loads(target.read_text()), {"a": 1})
            with self.assertRaises(FileExistsError):
                worker_protocol.atomic_write_json(target, {"a": 2})

            report = tmp_path / "report.json"
            common.write_json(report, {"status": "PASS"})
            with self.assertRaises(FileExistsError):
                common.write_json(report, {"status": "PASS"})

    def test_copy_regular_tree_preserves_bytes_and_rejects_unsafe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "source"
            (source / "nested").mkdir(parents=True)
            (source / "a.txt").write_bytes(b"alpha")
            (source / "nested" / "b.bin").write_bytes(b"beta")
            destination = tmp_path / "destination"
            benchmark._copy_regular_tree(source, destination)
            self.assertEqual(
                (destination / "a.txt").read_bytes(), b"alpha"
            )
            self.assertEqual(
                (destination / "nested" / "b.bin").read_bytes(), b"beta"
            )
            with self.assertRaises(FileExistsError):
                benchmark._copy_regular_tree(source, destination)

            link = source / "link.txt"
            try:
                os.symlink(source / "a.txt", link)
            except (OSError, NotImplementedError):
                return
            with self.assertRaises(RuntimeError):
                benchmark._copy_regular_tree(
                    source, tmp_path / "destination_with_link"
                )

    def test_benchmark_path_boundary_and_batch_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)
            base = local / "BTL_Neuroscience" / "adni_mri"
            benchmark_root = base / "benchmark_v1"
            batch_root = base / "batch_v1"
            benchmark_root.mkdir(parents=True)
            batch_root.mkdir(parents=True)
            with mock.patch.dict(
                os.environ, {"LOCALAPPDATA": str(local)}, clear=False
            ):
                allowed = common.require_benchmark_path(
                    benchmark_root / "new_output"
                )
                self.assertTrue(
                    str(allowed).lower().startswith(
                        str(benchmark_root.resolve()).lower()
                    )
                )
                with self.assertRaises(RuntimeError):
                    common.require_benchmark_path(benchmark_root.parent / "other")
                with self.assertRaises(RuntimeError):
                    common.require_benchmark_path(
                        batch_root / "some_subject"
                    )

    def test_gpu_peak_parser_and_error_sanitizer(self) -> None:
        parsed = benchmark._parse_gpu_peak_lines(
            "noise\nGPU peak allocated: 0.530 GB\n"
            "GPU peak reserved: 0.545 GB\n"
        )
        self.assertEqual(parsed["gpu_peak_allocated_gib"], 0.53)
        self.assertEqual(parsed["gpu_peak_reserved_gib"], 0.545)
        empty = benchmark._parse_gpu_peak_lines("no peaks")
        self.assertIsNone(empty["gpu_peak_allocated_gib"])

        message = benchmark._sanitized_error_message(
            RuntimeError(
                r"failed at C:\FakeRoot\Example\file.nii.gz and "
                r"D:\Other\place\thing.json"
            )
        )
        self.assertNotIn("C:\\", message)
        self.assertNotIn("D:\\", message)
        self.assertIn("<PATH>", message)


if __name__ == "__main__":
    unittest.main()
