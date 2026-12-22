# Data inventory and governance

## Purpose and protection

This directory contains ADNI clinical exports, MRI metadata, participant-level manifests, raw imaging and converted volumes. Local availability does not imply permission to redistribute. Treat all participant-linked content as restricted and keep it out of public Git.

The current research direction is a baseline 3D CNN encoder (`MedicalNet` 3D ResNet-18, source located at the repository root [`MedicalNet/`](../MedicalNet/)) combined with DeepSurv / Cox survival modeling. The pretrained MedicalNet checkpoint (`resnet_18_23dataset.pth`, `125.88 MiB`) is kept local-only under ignored `results/pretrained_weights/` (see [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md) and [`configs/preprocessing_config.json`](../configs/preprocessing_config.json)). Consolidated processed derivatives for the 149-subject MRI-matched modeling subset (cropped MRI volumes, SynthStrip brain masks, 512-d MedicalNet embeddings, derived metadata, clinical exports, and merged cohort tables) are stored canonically under [`processed/`](processed/DATA_CATALOG.md), while a standalone end-to-end local NIfTI-to-MedicalNet pipeline is not yet integrated into `deepsurv_mlp/`.

The current data layout was reorganized by domain and lifecycle. The migration preserved source filenames and file contents, except that a new versioned conversion-manifest copy was created with corrected output paths. The original conversion manifest and all selection/source manifests remain unchanged.

## Current inventory

Counts are aggregate and do not expose participant, image or series identifiers.

| Location | Contents |
|---|---|
| `raw/clinical/` | 7 source clinical CSVs, including diagnosis, demographics, assessments and genotype data. |
| `raw/mri/archives/ADNI3_BASELINE_DOWNLOAD_V1/` | 2 original ZIP archives. |
| `raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/` | 28,463 extracted DICOM files across 150 image-level folders; the extraction audit passed before migration. |
| `reference/mri/metadata/` | 4 MRI metadata/reference tables. |
| `reference/mri/qc/` | 1 ADNI3 MRI quality table. |
| `reference/mri/dictionaries/` | 1 data dictionary snapshot. |
| `reference/mri/standardized_lists/1.5T/` and `3T/` | 5 standardized-list CSVs per field strength; no AppleDouble sidecars were present. |
| `manifests/mri/cohort/` | 2 cohort/image manifests. |
| `manifests/mri/baseline/` | 8 candidate, selected, download, conversion and audit manifests, including the path-corrected conversion-manifest v2. |
| `manifests/master/` | Unified ADNI3 + ADNI2/ADNIGO master manifests, co-filtered `[first_MCI, first_AD)` clean MRI lists (`1,493` scans), priority `308`-scan longitudinal download list, and unified multimodal counting-process timeline (`unified_mci_multimodal_timeline_downloaded.csv`: `6,511` events across `1,284` MCI patients, `±30d` causal `max(clin_dt, mri_dt)` merge, `0` Dementia leakage). |
| `processed/mri/nifti/` | On `eval_and_surv`: **1,497** pruned clean NIfTI+JSON folders across 6 batches (`ADNI3_BASELINE_DOWNLOAD_V1`: `150`, `ADNI2`: `870`, `ADNI3_MRI_3D_P1`: `187`, `ADNI3_MRI_3D_P7`: `132`, `ADNI3_MRI_3D_ P8`: `123`, `ADNI3_150`: `35`), retaining all `1,493` co-filtered clean MCI scans plus full `150` baseline scans for downstream compatibility. |
| `processed/mri/fixed_crop_v2/` and `additional_volume_candidates_unclassified/` | 149 Fixed Crop v2 MRI volumes and 149 additional MRI volume candidates (consolidated from legacy Colab handoff; see [`processed/DATA_CATALOG.md`](processed/DATA_CATALOG.md)). |
| `processed/brain_masks/` | 149 Fixed Crop v2 brain masks and 149 additional mask candidates. |
| `processed/embeddings/` | 149 per-case 512-d MedicalNet `.npy` embeddings (`cases/`) and 4 aggregated embedding tables/matrices (`derived/`). |
| `processed/clinical/` | Clinical cohort CSV exports (`adni_baseline.csv`, `adni_24m.csv`, `cohort_summary.json`). |
| `processed/metadata/` | Per-case status/metadata (`cases/`), split/PCA/join manifests (`derived/`), and `batch_report.json`. |
| `processed/multimodal/` | Merged 149-subject MRI + clinical tables (`adni_mci_survival_mri_merged.csv`, `adni_mci_24m_mri_merged.csv`). |
| `interim/` | Created for intermediate lifecycle artifacts; currently contains no data files. |

The complete `data/` tree contains 28,799 files including this README. No MRI biomarker table or model-ready clinical/multimodal dataset is currently stored here.

## Directory guide

```text
data/
|-- README.md
|-- raw/
|   |-- clinical/
|   `-- mri/
|       |-- archives/
|       `-- dicom/
|-- reference/
|   `-- mri/
|       |-- metadata/
|       |-- qc/
|       |-- dictionaries/
|       `-- standardized_lists/
|           |-- 1.5T/
|           `-- 3T/
|-- manifests/
|   |-- master/
|   `-- mri/
|       |-- cohort/
|       `-- baseline/
|           |-- candidates/
|           |-- selected/
|           |-- download/
|           |-- conversion/
|           `-- audit/
|-- interim/
|   |-- clinical/
|   `-- mri/
`-- processed/
    |-- DATA_CATALOG.md
    |-- brain_masks/
    |-- clinical/
    |-- embeddings/
    |-- metadata/
    |-- mri/
    |   |-- nifti/
    |   |-- fixed_crop_v2/
    |   `-- additional_volume_candidates_unclassified/
    `-- multimodal/
```

Batch boundaries and the original DICOM folder hierarchy are preserved beneath the relevant lifecycle directories. Do not place participant identifiers in new documentation or public filenames.

## Data lineage and code dependencies

| Flow | Current implementation and status |
|---|---|
| `raw/clinical/` -> survival cohort | `deepsurv_mlp/build_cohort.py` reads the DXSUM, PTDEMOG, MMSE, ADAS and FAQ snapshots. It ran locally on snapshot `29Nov2026` on 2026-12-16 and created `results/cohort/adni_baseline.csv` (1,154 rows), `adni_24m.csv` (900 rows) and `cohort_summary.json` (`validation.status=PASS`). These outputs are under ignored `results/`; they are the full clinical cohort, not a joined 150-MRI cohort. |
| `processed/clinical/` -> classifier discovery | `ml_classification/datasets.py` prefers this directory over raw exports. No model-ready clinical CSV is currently present. |
| MRI metadata/QC and clinical cohort -> baseline manifests | The candidate, selected and download manifests are retained as separate artifacts. No source generator for the original selection manifests is versioned; do not treat them as reproducible outputs of the current code. |
| Extracted DICOM -> NIfTI and JSON | The 150 selected series were converted with `dcm2niix v1.0.20261029`; all 150 volumes and sidecars passed the recorded technical validation, including all 8 enhanced multi-frame volumes. Three non-fatal Patient Position warnings remain recorded. |
| Baseline clinical cohort -> MRI linkage | A prior audit matched the 150 MRI participants to clinical baseline, duration and event in memory; no joined participant-level output was persisted. The full clinical export is now available under `results/cohort/`, but the 150-MRI joined output remains uncreated. |
| NIfTI -> CNN encoder -> DeepSurv / Cox | Partially available via consolidated processed artifacts. Upstream MedicalNet source resides at root [`MedicalNet/`](../MedicalNet/) and local-only checkpoint metadata is documented in [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md). Preprocessed volumes, masks, 512-d embeddings, metadata, and merged 149-subject cohort artifacts are consolidated under [`data/processed/`](processed/DATA_CATALOG.md), with 5-fold CV audit summaries in [`docs/audits/colab_5fold/`](../docs/audits/colab_5fold/) (`PASS_WITH_CAVEATS`). However, end-to-end local NIfTI preprocessing/extraction code is not yet integrated into `deepsurv_mlp/` and full source-level preprocessing verification remains `NOT_VERIFIED`. |

The selected baseline manifest v2 remains unchanged; its recorded SHA-256 is `ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0`. The original conversion manifest is preserved. Its versioned v2 copy adds a schema-version field and updates only the NIfTI/JSON paths to the migrated location.

## Git and access policy

The policy is to keep participant-linked ADNI data out of public Git, but the current repository state does **not** satisfy that policy. A read-only check on 2026-12-16 found 334 tracked paths under `data/`: 7 raw clinical CSVs, 16 reference files, 10 manifests, 300 processed MRI assets (150 NIfTI volumes and 150 JSON sidecars), and this README. No DICOM files were tracked.

The repository-root `.gitignore` currently ignores `results/`, `__pycache__/` and `/data/raw/mri/*`, with an exception for `data/README.md`; there is no `data/.gitignore`. The clinical CSVs, references, manifests and processed NIfTI/JSON assets are not ignored, and representative `git check-ignore` checks did not match them. Ignoring a path would not remove already tracked files. No Git index, data file or ignore rule was changed during this documentation/path audit. Obtain data-owner approval and resolve tracking/history exposure through an authorized process before claiming ADNI data are local-only.

See [`docs/DATA_PROTECTION_REVIEW.md`](../docs/DATA_PROTECTION_REVIEW.md) for the tracking and permission review, and [`docs/DATA_MIGRATION_REPORT.md`](../docs/DATA_MIGRATION_REPORT.md) for the migration map and integrity checks.
