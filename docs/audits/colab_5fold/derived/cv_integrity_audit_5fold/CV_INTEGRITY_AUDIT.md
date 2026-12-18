# Cross-validation Integrity Audit

## Overall status

`PASS_WITH_SELECTION_CAVEAT`

## 1. Within-fold split integrity

Status: `PASS`

| Fold | Train | Validation | Test | Train∩Val | Train∩Test | Val∩Test | Status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 89 | 30 | 30 | 0 | 0 | 0 | PASS |
| 2 | 89 | 30 | 30 | 0 | 0 | 0 | PASS |
| 3 | 89 | 30 | 30 | 0 | 0 | 0 | PASS |
| 4 | 89 | 30 | 30 | 0 | 0 | 0 | PASS |
| 5 | 90 | 30 | 29 | 0 | 0 | 0 | PASS |

All three partitions within each fold should be pairwise
disjoint and cover the same 149-subject universe.

## 2. Cross-fold role overlap

Status: `PASS`

- Test subjects: 149
- Validation subjects: 102
- Subjects appearing in a test fold and a different fold's
  validation set:
  102
- Cross-fold test/validation overlap pairs:
  150

### Test-fold × validation-fold overlap matrix

Rows are test folds; columns are validation folds.

| | Val 1 | Val 2 | Val 3 | Val 4 | Val 5 |
|---|---:|---:|---:|---:|---:|
| Test fold 1 | 0 | 9 | 5 | 11 | 4 |
| Test fold 2 | 5 | 0 | 7 | 6 | 12 |
| Test fold 3 | 11 | 8 | 0 | 6 | 8 |
| Test fold 4 | 7 | 7 | 6 | 0 | 6 |
| Test fold 5 | 7 | 6 | 12 | 7 | 0 |

A nonzero off-diagonal value is not direct leakage within
that fold. It means the same participant is used for testing
in one fold and validation in another fold.

## 3. Preprocessing fit scope

Overall status: `PASS`

- Source-code audit: `NOT_VERIFIED`
- Fit calls detected: 5
- Fit calls with explicitly train-named arguments:
  0
- Serialized estimator fit-count audit:
  `PASS`

A matching estimator sample count supports train-only fitting,
but sample count alone cannot prove exact row identity.
The strongest evidence combines source-code inspection,
saved split membership and fitted preprocessing artifacts.

## 4. Global model selection independence

Status: `NOT_FULLY_INDEPENDENT_FOR_GLOBAL_SELECTION`

Within each fold, test is separate from that fold's train and validation sets. However, some participants in a fold's test set also appear in validation sets of other folds. Therefore, choosing one global model from the mean validation score across all folds means the selected model's aggregate test result is not fully independent of all validation-based selection.

This matters because the validation mean across five folds
was used to select Fused Cox. If those validation sets include
participants who serve as test subjects in other folds, the
aggregate test result for the globally selected winner should
be treated as exploratory rather than as a fully independent
confirmation of model selection.

A nested cross-validation design would be needed for a more
strictly unbiased estimate of the complete model-selection
procedure.

## 5. BATCH-24 provenance

Status: `PASS`

The source evidence hashes and copied paired-comparison table
were checked independently in this audit.

## 6. Scope

This audit did not:
- train or refit any model;
- regenerate or change any fold split;
- modify preprocessing outputs;
- modify clinical data;
- modify BATCH-24 frozen results;
- print or export participant identifiers.

## 7. Output files

- `cv_integrity_audit.json`
- `CV_INTEGRITY_AUDIT.md`
