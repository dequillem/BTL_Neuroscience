# Data inventory and governance

## Purpose and protection

This directory contains ADNI clinical exports, MRI metadata, participant-level manifests, raw imaging and converted volumes. Local availability does not imply permission to redistribute. Treat all participant-linked content as restricted and keep it out of public Git.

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
| `processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/` | 150 validated `.nii.gz` volumes and 150 JSON sidecars. |
| `interim/`, `processed/clinical/`, `processed/mri/features/`, `processed/multimodal/` | Created for the agreed lifecycle structure; currently contain no data files. |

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
    |-- clinical/
    |-- mri/
    |   |-- nifti/
    |   `-- features/
    `-- multimodal/
```

Batch boundaries and the original DICOM folder hierarchy are preserved beneath the relevant lifecycle directories. Do not place participant identifiers in new documentation or public filenames.

## Data lineage and code dependencies

| Flow | Current implementation and status |
|---|---|
| `raw/clinical/` -> survival cohort | `deepsurv_mlp/build_cohort.py` reads the DXSUM, PTDEMOG, MMSE, ADAS and FAQ snapshots. Its default input directory is `data/raw/clinical/`; generated cohort outputs remain under ignored `results/cohort/`. |
| `processed/clinical/` -> classifier discovery | `ml_classification/datasets.py` prefers this directory over raw exports. No model-ready clinical CSV is currently present. |
| MRI metadata/QC and clinical cohort -> baseline manifests | The candidate, selected and download manifests are retained as separate artifacts. No source generator for the original selection manifests is versioned; do not treat them as reproducible outputs of the current code. |
| Extracted DICOM -> NIfTI and JSON | The 150 selected series were converted with `dcm2niix v1.0.20261029`; all 150 volumes and sidecars passed the recorded technical validation, including all 8 enhanced multi-frame volumes. Three non-fatal Patient Position warnings remain recorded. |
| NIfTI -> MRI features | Not implemented. No feature extraction or model-ready multimodal table is present. |

The selected baseline manifest v2 remains unchanged; its recorded SHA-256 is `ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0`. The original conversion manifest is preserved. Its versioned v2 copy adds a schema-version field and updates only the NIfTI/JSON paths to the migrated location.

## Git and access policy

`.gitignore` excludes `data/raw/`, `data/reference/`, `data/manifests/`, `data/interim/` and `data/processed/`, while allowing this README. The seven clinical CSVs that were previously tracked have been removed from the current Git index without deleting their local copies; they remain in `HEAD` history. This does not erase historical exposure or establish whether any commit was shared. Obtain ADNI and institutional approval before redistributing any data or changing history.

See [`docs/DATA_PROTECTION_REVIEW.md`](../docs/DATA_PROTECTION_REVIEW.md) for the tracking and permission review, and [`docs/DATA_MIGRATION_REPORT.md`](../docs/DATA_MIGRATION_REPORT.md) for the migration map and integrity checks.
