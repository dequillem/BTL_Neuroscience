import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_classification"))
import datasets


class DatasetDirectoryTest(unittest.TestCase):
    def test_default_prefers_processed_clinical_over_raw_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            processed = project / "data" / "processed" / "clinical"
            processed.mkdir(parents=True)
            (processed / "clinical_cohort.csv").write_text("time,event\n", encoding="utf-8")
            raw = project / "data" / "raw" / "clinical"
            raw.mkdir(parents=True)
            (raw / "DXSUM_29Nov2026.csv").write_text("RID,DIAGNOSIS\n", encoding="utf-8")

            with patch.object(datasets, "PROJECT", str(project)), \
                    patch.object(datasets, "HERE", str(project / "ml_classification")), \
                    patch.dict(os.environ, {}, clear=True):
                self.assertEqual(datasets.resolve_dir(), str(processed))
                self.assertEqual(set(datasets.discover()), {"clinical_cohort"})

    def test_explicit_directory_overrides_processed_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            project = Path(temp_dir)
            processed = project / "data" / "processed" / "clinical"
            processed.mkdir(parents=True)
            custom = project / "external"
            custom.mkdir()

            with patch.object(datasets, "PROJECT", str(project)), \
                    patch.object(datasets, "HERE", str(project / "ml_classification")), \
                    patch.dict(os.environ, {}, clear=True):
                self.assertEqual(datasets.resolve_dir(str(custom)), str(custom))


if __name__ == "__main__":
    unittest.main()
