"""Build the Tier A MCI cohort and labels from a local ADNI CSV snapshot."""

import argparse
import calendar
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT / 'data' / 'raw' / 'clinical'
SCORE_LOOKBACK_DAYS = 90
HORIZON_MONTHS = 24
DAYS_PER_MONTH = 365.25 / 12
DEMOGRAPHICS = {
    'PTDOBYY': (1, 9999),
    'PTGENDER': (1, 2),
    'PTEDUCAT': (0, 20),
}
SCORES = {
    'MMSE': ('MMSCORE', 0, 30),
    'ADAS': ('TOTAL13', 0, 85),
    'FAQ': ('FAQTOTAL', 0, 30),
}
FEATURES = ('AGE', 'SEX', 'EDU', 'MMSE', 'ADAS13', 'FAQ')


@dataclass(frozen=True)
class FollowUp:
    baseline: date
    end: date
    outcome: str

    @property
    def event(self):
        return int(self.outcome == 'alzheimer')

    def label_at_24_months(self):
        year = self.baseline.year + HORIZON_MONTHS // 12
        month = self.baseline.month
        day = min(self.baseline.day, calendar.monthrange(year, month)[1])
        horizon = date(year, month, day)
        if self.event and self.end <= horizon:
            return 1
        if self.end > horizon or (self.end == horizon and self.outcome != 'other_dementia'):
            return 0
        return None


def read_table(data_dir, table, snapshot, required):
    path = data_dir / f'{table}_{snapshot}.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path.name}: missing columns {", ".join(sorted(missing))}')
        for row in reader:
            yield {key: (value or '').strip() for key, value in row.items() if key is not None}


def parse_date(value):
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def diagnosis_status(row):
    if row['DIAGNOSIS'] != '3':
        return 'no_dementia'
    if row['PHASE'] == 'ADNI1':
        if row['DXOTHDEM'] == '1':
            return 'other_dementia'
        if row['DXAD'] == '1' and row['DXAPP'] in {'1', '2'}:
            return 'alzheimer'
    else:
        if row['DXDDUE'] == '1':
            return 'alzheimer'
        if row['DXDDUE'] == '2':
            return 'other_dementia'
    return 'uncertain_diagnosis'


def build_followup(data_dir, snapshot):
    required = ('RID', 'PHASE', 'VISCODE2', 'EXAMDATE', 'DIAGNOSIS', 'DXDDUE', 'DXAD', 'DXAPP', 'DXOTHDEM')
    visits = defaultdict(lambda: defaultdict(set))
    baselines = {}
    for row in read_table(data_dir, 'DXSUM', snapshot, required):
        rid = row['RID']
        day = parse_date(row['EXAMDATE'])
        if not rid or day is None or row['DIAGNOSIS'] not in {'1', '2', '3'} or row.get('HAS_QC_ERROR') == '1':
            continue
        visits[rid][day].add(diagnosis_status(row))
        if row['VISCODE2'] == 'bl' and row['DIAGNOSIS'] == '2':
            baselines[rid] = min(day, baselines.get(rid, day))

    followup = {}
    exclusions = Counter()
    for rid, baseline in baselines.items():
        history = visits[rid]
        if any(day <= baseline and statuses != {'no_dementia'} for day, statuses in history.items()):
            exclusions['dementia_before_or_at_baseline'] += 1
            continue
        result = FollowUp(baseline, baseline, 'last_followup')
        for day in sorted(day for day in history if day > baseline):
            statuses = history[day]
            if statuses == {'no_dementia'}:
                result = FollowUp(baseline, day, 'last_followup')
                continue
            if statuses in ({'alzheimer'}, {'other_dementia'}):
                result = FollowUp(baseline, day, next(iter(statuses)))
            else:
                result = FollowUp(baseline, result.end, 'uncertain_diagnosis')
            break
        if result.end == baseline:
            exclusions['no_usable_followup'] += 1
        else:
            followup[rid] = result
    return followup, len(baselines), dict(exclusions)


def latest_values(data_dir, snapshot, table, fields, followup, lookback_days=None, feature_audit=None):
    observations = defaultdict(dict)
    for row in read_table(data_dir, table, snapshot, ('RID', 'VISDATE', *fields)):
        rid = row['RID']
        if rid not in followup or row.get('DONE') == '0' or row.get('HAS_QC_ERROR') == '1':
            continue
        day = parse_date(row['VISDATE'])
        baseline = followup[rid].baseline
        if day is None or day > baseline:
            continue
        if lookback_days is not None and (baseline - day).days > lookback_days:
            continue
        for field, (low, high) in fields.items():
            raw = row[field]
            if field == 'PTDOBYY':
                birth_date = parse_date(raw)
                if birth_date is not None:
                    raw = str(birth_date.year)
            try:
                value = float(raw) if field == 'TOTAL13' else int(raw)
            except ValueError:
                continue
            if not low <= value <= high:
                continue
            latest_day, values = observations[rid].get(field, (date.min, set()))
            if day > latest_day:
                observations[rid][field] = (day, {value})
            elif day == latest_day:
                values.add(value)
    selected = {}
    for rid, entries in observations.items():
        selected[rid] = {}
        for field, (day, values) in entries.items():
            if len(values) != 1:
                continue
            if feature_audit is not None:
                feature_audit['selected_measurements'] += 1
                if day > followup[rid].baseline:
                    feature_audit['post_baseline_measurements_used'] += 1
            selected[rid][field] = next(iter(values))
    return selected


def build_features(data_dir, snapshot, followup, feature_audit=None):
    demographics = latest_values(data_dir, snapshot, 'PTDEMOG', DEMOGRAPHICS, followup,
                                 feature_audit=feature_audit)
    scores = {
        table: latest_values(data_dir, snapshot, table, {field: (low, high)}, followup,
                             SCORE_LOOKBACK_DAYS, feature_audit=feature_audit)
        for table, (field, low, high) in SCORES.items()
    }
    for rid, outcome in sorted(followup.items()):
        dem = demographics.get(rid, {})
        birth_year = dem.get('PTDOBYY')
        age = outcome.baseline.year - birth_year if birth_year is not None else None
        if age is not None and not 0 < age <= 120:
            age = None
        baseline_scores = [scores[table].get(rid, {}).get(field) for table, (field, _, _) in SCORES.items()]
        yield rid, dict(zip(FEATURES, (age, dem.get('PTGENDER'), dem.get('PTEDUCAT'), *baseline_scores)))


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_cohort_rows(survival_rows, binary_rows, followup, feature_audit):
    survival_ids = [str(row['RID']) for row in survival_rows if row.get('RID') not in (None, '')]
    binary_ids = [str(row['RID']) for row in binary_rows if row.get('RID') not in (None, '')]
    survival_set = set(survival_ids)
    binary_set = set(binary_ids)
    survival_duplicates = len(survival_ids) - len(survival_set)
    binary_duplicates = len(binary_ids) - len(binary_set)
    followup_ids = set(followup)
    missing_survival_ids = len(followup_ids - survival_set)
    unexpected_survival_ids = len(survival_set - followup_ids)
    binary_not_in_survival = len(binary_set - survival_set)

    durations = []
    invalid_durations = 0
    duration_mismatches = 0
    event_mismatches = 0
    for row in survival_rows:
        rid = str(row.get('RID', ''))
        try:
            duration = float(row['time'])
        except (KeyError, TypeError, ValueError):
            duration = float('nan')
        if not math.isfinite(duration) or duration <= 0:
            invalid_durations += 1
        else:
            durations.append(duration)
        if rid in followup:
            result = followup[rid]
            expected_duration = (result.end - result.baseline).days / DAYS_PER_MONTH
            if not math.isfinite(duration) or abs(duration - expected_duration) > 0.00000001:
                duration_mismatches += 1
            try:
                if int(row['event']) != result.event:
                    event_mismatches += 1
            except (KeyError, TypeError, ValueError):
                event_mismatches += 1

    invalid_events = sum(row.get('event') not in (0, 1) for row in survival_rows)
    invalid_binary_labels = sum(row.get('event_24m') not in (0, 1) for row in binary_rows)
    label_mismatches = 0
    feature_mismatches = 0
    survival_by_id = {str(row['RID']): row for row in survival_rows if row.get('RID') not in (None, '')}
    for row in binary_rows:
        rid = str(row.get('RID', ''))
        result = followup.get(rid)
        if result is None or result.label_at_24_months() != row.get('event_24m'):
            label_mismatches += 1
        baseline_row = survival_by_id.get(rid)
        if baseline_row is not None and any(baseline_row.get(field) != row.get(field) for field in FEATURES):
            feature_mismatches += 1

    invalid_participant_ids = (
        len(survival_rows) - len(survival_ids)
        + len(binary_rows) - len(binary_ids)
    )
    post_baseline_measurements = feature_audit['post_baseline_measurements_used']
    validation = {
        'baseline': {
            'rows': len(survival_rows),
            'unique_participants': len(survival_set),
            'missing_participant_ids': len(survival_rows) - len(survival_ids),
            'duplicate_participants': survival_duplicates,
            'events': sum(row.get('event') == 1 for row in survival_rows),
            'censored': sum(row.get('event') == 0 for row in survival_rows),
            'invalid_event_values': invalid_events,
            'event_mismatches': event_mismatches,
            'invalid_durations': invalid_durations,
            'duration_mismatches': duration_mismatches,
            'duration_min_months': round(min(durations), 8) if durations else None,
            'duration_max_months': round(max(durations), 8) if durations else None,
            'missing_from_output': missing_survival_ids,
            'unexpected_participants': unexpected_survival_ids,
        },
        'binary_24m': {
            'rows': len(binary_rows),
            'unique_participants': len(binary_set),
            'missing_participant_ids': len(binary_rows) - len(binary_ids),
            'duplicate_participants': binary_duplicates,
            'not_in_baseline_cohort': binary_not_in_survival,
            'invalid_labels': invalid_binary_labels,
            'label_mismatches': label_mismatches,
            'feature_mismatches': feature_mismatches,
        },
        'predictors': {
            'selected_baseline_measurements': feature_audit['selected_measurements'],
            'post_baseline_measurements_used': post_baseline_measurements,
        },
    }

    failures = (
        invalid_participant_ids,
        survival_duplicates,
        binary_duplicates,
        missing_survival_ids,
        unexpected_survival_ids,
        binary_not_in_survival,
        invalid_durations,
        duration_mismatches,
        event_mismatches,
        invalid_events,
        invalid_binary_labels,
        label_mismatches,
        feature_mismatches,
        post_baseline_measurements,
    )
    if any(failures):
        raise ValueError(
            'Cohort validation failed: '
            f'invalid participant IDs={invalid_participant_ids}, '
            f'baseline duplicates={survival_duplicates}, 24-month duplicates={binary_duplicates}, '
            f'duration errors={invalid_durations + duration_mismatches}, '
            f'event errors={event_mismatches + invalid_events}, '
            f'24-month consistency errors={binary_not_in_survival + invalid_binary_labels + label_mismatches + feature_mismatches}, '
            f'baseline coverage errors={missing_survival_ids + unexpected_survival_ids}, '
            f'post-baseline predictors={post_baseline_measurements}.'
        )
    validation['status'] = 'PASS'
    return validation


def build_cohort(data_dir, snapshot, output_dir):
    followup, baseline_count, exclusions = build_followup(data_dir, snapshot)
    if not followup:
        raise ValueError('No participants with MCI at baseline and positive follow-up time.')
    survival_rows = []
    binary_rows = []
    missing = Counter({field: 0 for field in FEATURES})
    feature_audit = Counter()
    for rid, features in build_features(data_dir, snapshot, followup, feature_audit):
        result = followup[rid]
        time = (result.end - result.baseline).days / DAYS_PER_MONTH
        survival_rows.append(dict(RID=rid, time=round(time, 8), event=result.event, **features))
        label = result.label_at_24_months()
        if label is not None:
            binary_rows.append(dict(RID=rid, event_24m=label, **features))
        missing.update(key for key, value in features.items() if value is None)

    events = sum(row['event'] for row in survival_rows)
    positives = sum(row['event_24m'] for row in binary_rows)
    validation = validate_cohort_rows(survival_rows, binary_rows, followup, feature_audit)
    summary = {
        'input_snapshot': snapshot,
        'score_lookback_days': SCORE_LOOKBACK_DAYS,
        'mci_at_baseline': baseline_count,
        'exclusions': exclusions,
        'survival_rows': len(survival_rows),
        'alzheimer_events': events,
        'censoring': dict(Counter(result.outcome for result in followup.values() if not result.event)),
        'binary_24m': {
            'rows': len(binary_rows),
            'positive': positives,
            'negative': len(binary_rows) - positives,
            'status_unknown': len(survival_rows) - len(binary_rows),
        },
        'missing_features': dict(missing),
        'validation': validation,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staging = Path(temp_dir)
        write_csv(staging / 'adni_baseline.csv', ('RID', 'time', 'event', *FEATURES), survival_rows)
        write_csv(staging / 'adni_24m.csv', ('RID', 'event_24m', *FEATURES), binary_rows)
        (staging / 'cohort_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        for name in ('adni_baseline.csv', 'adni_24m.csv', 'cohort_summary.json'):
            (staging / name).replace(output_dir / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--snapshot', default='29Nov2026')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'results' / 'cohort')
    args = parser.parse_args()
    try:
        summary = build_cohort(args.data_dir, args.snapshot, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
