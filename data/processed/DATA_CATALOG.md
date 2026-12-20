# Canonical Processed Data Catalog (`data/processed/`)

Consolidated canonical derivatives (migrated from legacy `data/handover/colab_v1/` alongside the existing native converted NIfTI cohort in `data/processed/mri/nifti/`).

| Canonical path | Contents | File count | Size (GiB) |
|---|---|---:|---:|
| `data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/` | 150 validated native NIfTI volumes and 150 JSON sidecars | 300 | 1.4849 |
| `data/processed/mri/fixed_crop_v2/` | Fixed Crop v2 MRI volumes (`preprocessed.nii.gz`) | 149 | 0.8224 |
| `data/processed/mri/additional_volume_candidates_unclassified/` | Additional MRI volume candidates (`stripped.nii.gz`) | 149 | 0.3923 |
| `data/processed/brain_masks/fixed_crop_v2/` | Fixed Crop v2 masks (`cropped_brain_mask.nii.gz`) | 149 | 0.0177 |
| `data/processed/brain_masks/additional_mask_candidates_unclassified/` | Additional mask candidates (`brain_mask.nii.gz`) | 149 | 0.0236 |
| `data/processed/embeddings/` | 512-d MedicalNet per-case embeddings (`cases/`) and aggregated matrices/indices (`derived/`) | 153 | 0.0020 |
| `data/processed/clinical/` | Clinical cohort CSV exports (`adni_baseline.csv`, `adni_24m.csv`, `cohort_summary.json`) | 3 | 0.0001 |
| `data/processed/metadata/` | Per-case metadata/status (`cases/`), manifests/splits (`derived/`), and `batch_report.json` | 303 | 0.0008 |
| `data/processed/multimodal/` | Merged 149-subject MRI + clinical tables (`adni_mci_survival_mri_merged.csv`, `adni_mci_24m_mri_merged.csv`) | 2 | 0.0025 |

The additional-volume and additional-mask groups are retained
separately and must not be assumed to be final model inputs.

The raw-input exclusion category from the source inventory
was not copied.
