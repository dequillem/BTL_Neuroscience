import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from datetime import date
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'deepsurv_mlp' / 'build_cohort.py'
BASELINE = '2020-01-01'


class BuildCohortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name)
        out = folder / 'results'

        def write(name, columns, rows):
            with (folder / f'{name}_test.csv').open('w', newline='') as stream:
                csv.writer(stream).writerows([columns.split(','), *rows])

        diagnosis = [
            (rid, 'ADNI1' if rid == 1 else 'ADNI4', 'bl', BASELINE, 2, '', '', '', '')
            for rid in range(1, 11)
        ]
        diagnosis += [
            (1, 'ADNI1', 'm12', '2021-01-01', 3, '', 1, 2, ''),
            (1, 'ADNI1', 'm48', '2024-01-01', 3, '', 1, 1, ''),
            (2, 'ADNI4', 'm06', '2020-07-01', 2, '', '', '', ''),
            (3, 'ADNI4', 'm24', '2022-01-01', 1, '', '', '', ''),
            (4, 'ADNI4', 'm12', '2021-01-01', 3, 2, '', '', ''),
            (4, 'ADNI4', 'm48', '2024-01-01', 3, 1, '', '', ''),
            (5, 'ADNI4', 'm06', '2020-07-01', 2, '', '', '', ''),
            (5, 'ADNI4', 'm30', '2022-07-01', 3, '', '', '', ''),
            (7, 'ADNI4', 'sc', '2019-12-01', 3, 1, '', '', ''),
            (7, 'ADNI4', 'm12', '2021-01-01', 3, 1, '', '', ''),
            (8, 'ADNI4', 'm36', '2023-01-01', 3, 1, '', '', ''),
            (9, 'ADNI4', 'm24', '2022-01-01', 3, 1, '', '', ''),
            (10, 'ADNI4', 'm24', '2022-01-01', 2, '', '', '', ''),
            (10, 'ADNI4', 'm36', '2023-01-01', 3, '', '', '', ''),
        ]
        write('DXSUM', 'RID,PHASE,VISCODE2,EXAMDATE,DIAGNOSIS,DXDDUE,DXAD,DXAPP,DXOTHDEM', diagnosis)
        write('PTDEMOG', 'RID,VISDATE,PTDOBYY,PTGENDER,PTEDUCAT', [
            (1, '2019-02-01', '1950-01-01', 2, 16),
            (1, '2020-01-02', 1950, 2, 19),
            (2, '2019-02-01', 1951, 1, 14),
        ])
        write('MMSE', 'RID,VISDATE,MMSCORE,DONE,HAS_QC_ERROR', [
            (1, '2019-12-15', 26, 1, 0),
            (1, '2019-12-20', 28, 0, 0),
            (1, '2019-12-26', 29, 1, 1),
            (1, '2019-12-31', -4, 1, 0),
            (1, '2020-01-02', 30, 1, 0),
            (2, '2019-01-01', 23, 1, 0),
        ])
        write('ADAS', 'RID,VISDATE,TOTAL13', [(1, BASELINE, '18.5')])
        write('FAQ', 'RID,VISDATE,FAQTOTAL', [(1, BASELINE, 4), (1, BASELINE, 5)])

        proc = subprocess.run(
            [sys.executable, str(SCRIPT), '--data-dir', str(folder), '--snapshot', 'test', '--output-dir', str(out)],
            capture_output=True, text=True,
        )
        cls.return_code = proc.returncode
        cls.stderr = proc.stderr
        if proc.returncode == 0:
            with (out / 'adni_baseline.csv').open(newline='') as stream:
                reader = csv.DictReader(stream)
                cls.columns = reader.fieldnames
                cls.survival = {row['RID']: row for row in reader}
            with (out / 'adni_24m.csv').open(newline='') as stream:
                reader = csv.DictReader(stream)
                cls.binary_columns = reader.fieldnames
                cls.binary = {row['RID']: row['event_24m'] for row in reader}
            cls.report = json.loads((out / 'cohort_summary.json').read_text())

    def setUp(self):
        self.assertEqual(self.return_code, 0, self.stderr)

    def test_uses_first_alzheimer_diagnosis_and_keeps_only_incident_cases_at_risk(self):
        self.assertEqual(self.columns, ['RID', 'time', 'event', 'AGE', 'SEX', 'EDU', 'MMSE', 'ADAS13', 'FAQ'])
        self.assertEqual(set(self.survival), {'1', '2', '3', '4', '5', '8', '9', '10'})
        self.assertEqual(self.survival['1']['event'], '1')
        self.assertAlmostEqual(float(self.survival['1']['time']), 12.024641, places=5)

    def test_censors_other_dementia_and_stops_before_unknown_etiology(self):
        self.assertEqual(self.survival['4']['event'], '0')
        self.assertAlmostEqual(float(self.survival['4']['time']), 12.024641, places=5)
        self.assertEqual(self.survival['5']['event'], '0')
        self.assertAlmostEqual(float(self.survival['5']['time']), 5.979466, places=5)

    def test_binary_labels_require_observed_status_by_24_months(self):
        self.assertEqual(self.binary_columns, ['RID', 'event_24m', 'AGE', 'SEX', 'EDU', 'MMSE', 'ADAS13', 'FAQ'])
        self.assertEqual(self.binary, {'1': '1', '3': '0', '8': '0', '9': '1', '10': '0'})

    def test_summary_reports_aggregate_validation_counts(self):
        self.assertEqual(self.report['validation']['status'], 'PASS')
        baseline = self.report['validation']['baseline']
        binary = self.report['validation']['binary_24m']
        predictors = self.report['validation']['predictors']
        self.assertEqual((baseline['rows'], baseline['unique_participants']), (8, 8))
        self.assertEqual(baseline['duplicate_participants'], 0)
        self.assertEqual(baseline['missing_participant_ids'], 0)
        self.assertEqual((baseline['events'], baseline['censored']), (3, 5))
        self.assertEqual(baseline['invalid_event_values'], 0)
        self.assertEqual(baseline['event_mismatches'], 0)
        self.assertEqual(baseline['invalid_durations'], 0)
        self.assertEqual(baseline['duration_mismatches'], 0)
        self.assertEqual((binary['rows'], binary['unique_participants']), (5, 5))
        self.assertEqual(binary['missing_participant_ids'], 0)
        self.assertEqual(binary['duplicate_participants'], 0)
        self.assertEqual(binary['not_in_baseline_cohort'], 0)
        self.assertEqual(binary['label_mismatches'], 0)
        self.assertEqual(binary['feature_mismatches'], 0)
        self.assertGreater(predictors['selected_baseline_measurements'], 0)
        self.assertEqual(predictors['post_baseline_measurements_used'], 0)

    def test_validation_rejects_duplicate_participants_without_listing_ids(self):
        sys.path.insert(0, str(SCRIPT.parent))
        from build_cohort import DAYS_PER_MONTH, FollowUp, validate_cohort_rows

        outcome = FollowUp(date(2020, 1, 1), date(2020, 2, 1), 'last_followup')
        row = {
            'RID': 'synthetic',
            'time': 31 / DAYS_PER_MONTH,
            'event': 0,
        }
        with self.assertRaisesRegex(ValueError, 'baseline duplicates=1'):
            validate_cohort_rows([row, dict(row)], [], {'synthetic': outcome}, Counter())

    def test_validation_rejects_invalid_duration(self):
        sys.path.insert(0, str(SCRIPT.parent))
        from build_cohort import FollowUp, validate_cohort_rows

        outcome = FollowUp(date(2020, 1, 1), date(2020, 2, 1), 'last_followup')
        row = {'RID': 'synthetic', 'time': 0, 'event': 0}
        with self.assertRaisesRegex(ValueError, 'duration errors=2'):
            validate_cohort_rows([row], [], {'synthetic': outcome}, Counter())

    def test_keeps_only_valid_baseline_features_and_surfaces_conflicts_as_missing(self):
        row = self.survival['1']
        self.assertEqual([row[k] for k in ('AGE', 'SEX', 'EDU', 'MMSE', 'ADAS13', 'FAQ')],
                         ['70', '2', '16', '26', '18.5', ''])
        self.assertEqual(self.survival['2']['MMSE'], '')
        self.assertEqual(self.survival['2']['AGE'], '69')
        self.assertEqual(self.report['censoring']['other_dementia'], 1)


if __name__ == '__main__':
    unittest.main()
