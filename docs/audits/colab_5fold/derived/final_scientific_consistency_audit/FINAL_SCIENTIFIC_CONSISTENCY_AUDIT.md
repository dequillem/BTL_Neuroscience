# FINAL SCIENTIFIC CONSISTENCY AUDIT

## Overall status

`PASS_WITH_CAVEATS`

## 1. Cross-artifact checks

| Component | Status |
|---|---|
| clinical_cohort | `PASS` |
| MRI_matched_cohort | `PASS` |
| binary_24m_cohort | `PASS` |
| embedding_matrix | `PASS` |
| embedding_feature_table | `PASS` |
| clinical_builder_source | `PARTIAL_SOURCE_REFERENCE_CHECK` |
| fused_model_config | `PASS` |
| clinical_model_config | `PASS` |
| cross_validation_integrity | `PASS` |
| frozen_model_results | `PASS` |
| discussion_v2_1 | `PASS` |

## 2. Clinical cohort

Status: `PASS`

- Rows: 1154
- AD events: 403
- Event=0 rows: 751

The intended endpoint is Alzheimer diagnosis. Other dementia
is maintained as a separate outcome category and treated as
censoring for the AD-specific endpoint. This is not a
Fine-Gray competing-risks model.

## 3. MRI-matched cohort

Status: `PASS`

- Rows: 149
- AD events: 38
- Event=0 rows: 111

The MRI subset contains fewer subjects than the complete
clinical cohort. Its event rate differs from the clinical
cohort event rate, so potential selection bias remains
a limitation.

## 4. MRI and embedding artifacts

Embedding matrix:
`PASS`

Embedding shape:
`[149, 512]`

PCA transform manifest:
`PRESENT_SCHEMA_REQUIRES_REVIEW`

Full MRI preprocessing source semantics:
`NOT_VERIFIED`

The existence of transform and embedding artifacts does not
independently prove every detail of the preprocessing
implementation.

## 5. Model configurations

- Fused Cox: `PASS`,
  expected input dimension 14.
- Clinical-only Cox:
  `PASS`,
  expected input dimension 9.

## 6. Cross-validation

- Within-fold train/validation/test disjointness:
  `PASS`
- Each subject tested exactly once:
  `True`
- Cross-fold test/validation overlap:
  102
- Preprocessing fitted sample-count audit:
  `PASS`
- Preprocessing source-code audit:
  `NOT_VERIFIED`

The 102 cross-fold role overlaps do not indicate direct
within-fold overlap. They do mean the globally selected
model's aggregate test results are not fully independent
of the validation-based model-selection process.

## 7. Frozen model results

- Fused Cox mean test C-index:
  0.819948
- Clinical Cox mean test C-index:
  0.81865
- Fused minus Clinical:
  0.001298
- Validation leader:
  Fused Cox
- MRI incremental value:
  NOT_ESTABLISHED

No metrics were recalculated or modified by this audit.

## 8. Discussion V2.1

Status: `PASS`

The current V2.1 discussion includes:
- MRI incremental value not established.
- Cross-fold test/validation overlap.
- Unverified source-level preprocessing identity.
- Full-data refit not an independent test.
- Nested CV and external validation as future work.

## 9. Items requiring caution or further verification

- clinical_builder_source

## 10. Hard failures

- None detected.

## 11. Final scientific interpretation

The results support Fused Cox as a provisional candidate
based on validation performance, but do not establish that
MRI provides incremental predictive value over clinical
variables.

The 5-fold results are exploratory. Within-fold split
integrity passed, but cross-fold test/validation role overlap
limits the independence of global validation-based model
selection.

The full-data refit is an artifact for future use and has
not undergone independent test evaluation.

## 12. Non-mutation statement

This audit did not train models or modify the clinical cohort,
MRI preprocessing outputs, embeddings, CV results or previous
drafts.

No participant identifiers were printed or exported.
