# Results Freeze — BTL Neuroscience

## 1. Experiment overview

- Cohort: 149 participants
- Alzheimer events: 38
- Non-events: 111
- Evaluation: patient-level stratified 5-fold cross-validation
- Models: 6
- Audited model runs: 30
- Audited OOF predictions: 894

## 2. Test performance

| Model | Mean test C-index | SD across folds |
|---|---:|---:|
| Clinical Cox | 0.8186 | 0.0740 |
| Clinical DeepSurv | 0.8109 | 0.0915 |
| MRI Cox | 0.5401 | 0.1030 |
| MRI DeepSurv | 0.6010 | 0.1431 |
| Fused Cox | 0.8199 | 0.0994 |
| Fused DeepSurv | 0.8197 | 0.0979 |

The mean and SD are calculated across five fold-specific test
C-indices. They are not a pooled OOF C-index.

## 3. Validation performance

| Model | Mean validation C-index |
|---|---:|
| Clinical Cox | 0.7196 |
| Clinical DeepSurv | 0.7536 |
| MRI Cox | 0.6295 |
| MRI DeepSurv | 0.6314 |
| Fused Cox | 0.7595 |
| Fused DeepSurv | 0.7423 |

The highest mean validation C-index belongs to
**Fused Cox**
(0.7595).

## 4. Paired fold comparisons

| Architecture | Comparison | Mean difference | Better | Tied | Worse |
|---|---|---:|---:|---:|---:|
| Cox | Fused minus Clinical | +0.001298 | 2 | 0 | 3 |
| Cox | MRI minus Clinical | -0.278571 | 0 | 0 | 5 |
| DeepSurv | Fused minus Clinical | +0.008815 | 2 | 1 | 2 |
| DeepSurv | MRI minus Clinical | -0.209943 | 0 | 0 | 5 |

Positive difference means the first modality/model has a higher
fold-specific C-index on average.

## 5. Interpretation

- Fused Cox is the provisional candidate selected by validation.
- Fused Cox test mean C-index is 0.8199.
- Clinical Cox test mean C-index is 0.8186.
- The fused-minus-clinical Cox test difference is
  +0.001298.
- MRI-only models perform substantially below clinical-only models.
- MRI incremental predictive value is **not established**.

## 6. Important limitations

1. Only 149 participants and 38 Alzheimer events were included
   in the MRI-matched modeling subset.
2. The MRI subset event rate is 25.5%, compared with 34.92%
   in the full clinical survival cohort.
3. Each test fold contains only 7–8 Alzheimer events;
   fold-specific C-index estimates are therefore unstable.
4. The full-data refit uses all 149 participants and has no
   independent test evaluation.
5. The CV results are exploratory and do not establish
   clinical utility or external generalization.

## 7. Model selection

`fused_cox` is retained as the provisional primary candidate.
`clinical_only_cox` is retained as the clinical reference model.

This selection is based on validation performance and does not
mean that MRI has demonstrated incremental predictive value.

## 8. Provenance

Original BATCH-22 audit evidence was copied and SHA256 recorded
in `results_freeze.json`.

This freeze does not modify cross-validation outputs, preprocessing
outputs, clinical source data, or final full-data model candidates.

No participant identifiers are included in these summary tables.
