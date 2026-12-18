# Data Directory Migration Report

## Outcome

**Migration integrity at completion: PASS (historical snapshot).** The data tree was reorganized to the approved lifecycle/domain layout. No archives, DICOM files, NIfTI files, source manifests or local clinical data were deleted. No downloads, conversions, clinical cohort rebuilds or model training were performed.

**Current Git-protection status: FAIL.** A read-only recheck on 2026-12-16 found 334 tracked paths under `data/`, including 7 clinical CSVs, 10 manifests, 150 NIfTI volumes and 150 JSON sidecars. The current `.gitignore` does not exclude these paths. The integrity and Git-protection results below describe the state at migration completion and must not be read as the current tracking state. No data or Git index changes were made by the recheck.

The migration moved **28,797 pre-existing data assets** and left `data/README.md` at the root. One new, versioned conversion-manifest copy was created after the move. The final tree contains **28,799 files** and **789 directories**, including the README and the new manifest copy.

## Source-to-destination mapping

| Source category | Destination | Files |
|---|---|---:|
| Clinical CSV exports | `data/raw/clinical/` | 7 |
| Data dictionary | `data/reference/mri/dictionaries/` | 1 |
| MRI metadata tables | `data/reference/mri/metadata/` | 4 |
| MRI quality table | `data/reference/mri/qc/` | 1 |
| 1.5T and 3T standardized lists | `data/reference/mri/standardized_lists/{1.5T,3T}/` | 10 |
| Cohort and image manifests | `data/manifests/mri/cohort/` | 2 |
| Existing baseline candidate, selection, download, conversion and audit manifests | `data/manifests/mri/baseline/{candidates,selected,download,conversion,audit}/` | 7 |
| Original ZIP archives | `data/raw/mri/archives/ADNI3_BASELINE_DOWNLOAD_V1/` | 2 |
| Extracted DICOM hierarchy | `data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/` | 28,463 |
| NIfTI volumes and JSON sidecars | `data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/` | 300 |
| **Total moved** |  | **28,797** |

Original filenames, snapshots, batch boundaries and nested DICOM hierarchy were preserved. No destination conflicts were present during preflight. The agreed empty lifecycle directories were created without placeholder data files.

## Integrity and MRI validation

| Validation | Result |
|---|---|
| Pre/post asset count, excluding the edited README and new v2 copy | 28,797 / 28,797 |
| Pre/post size total for those assets | 9,463,278,008 / 9,463,278,008 bytes |
| SHA-256 content mismatches | 0 |
| Unexpected post-migration asset hashes | 0 |
| Duplicate hash groups in the pre-migration snapshot | 0 |
| Extracted DICOM files | 28,463 |
| DICOM image folders matched to the 150-row download manifest | 150 / 150 |
| Per-image DICOM file counts matched to the conversion manifest | 150 / 150 |
| NIfTI image folders, volumes and JSON sidecars | 150 / 150 / 150 |
| One non-empty NIfTI/JSON pair per output folder | 150 / 150 |
| JSON sidecars parsed successfully | 150 / 150 |
| Enhanced multi-frame volumes retained | 8 / 8 |
| Conversion metadata warnings retained | 3 |

The DICOM extraction audit and conversion validation predate this migration and were not repeated. The post-move checks confirmed the image-folder mapping, per-image file counts, output pairs and byte-for-byte preservation. The conversion-manifest v2 contains 150 rows and 300 corrected output paths; all referenced NIfTI/JSON files exist. The original conversion manifest remains unchanged.

The selected download-manifest v2 SHA-256 remains:

`ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0`

The original conversion-manifest SHA-256 is `513450a99d57462e94727a20f8842d171306b1e9bc2e1fae70d4622e5f93f58b`. The path-corrected conversion-manifest v2 SHA-256 is `2e10dff53a5afb5c2c1d5755ff3bac8512ae64e23b92d4289e260f207cd7e0ab`.

## Code and documentation references

- `deepsurv_mlp/build_cohort.py` now defaults to `data/raw/clinical/`.
- `ml_classification/datasets.py` prefers `data/processed/clinical/`; associated CLI help and README guidance were updated.
- `README.md`, `ml_classification/README.md`, `data/README.md`, `docs/SURVIVAL_ANALYSIS_DESIGN.md`, `docs/MRI_BASELINE_MANIFEST_REVIEW.md` and this report reflect the new locations.
- `docs/DATA_PROTECTION_REVIEW.md` records the post-migration index and ignore state.
- The active source and documentation scan found no references to the retired MRI input paths. All **22** local Markdown links to `data/` targets checked resolve.
- The original conversion manifest v1 intentionally retains its historical path values; the versioned v2 copy is the path-corrected reference. The original manifest was not overwritten.

## Git protection at migration completion (historical snapshot)

- `.gitignore` now excludes `/data/*` while allowing `data/README.md`.
- `git ls-files data` reports **0** paths in the current index.
- Exactly **7** explicit index removals are staged for the previously tracked clinical CSVs. Their local copies remain under `data/raw/clinical/`; no data file was deleted.
- The seven old paths remain in `HEAD` history. This migration did not rewrite history, inspect or alter remote settings, or commit any data.
- Probes confirmed the README is not ignored and raw, manifest and processed MRI paths are ignored.
- No ADNI data was staged as an addition. Pre-existing unrelated working-tree and staged documentation changes were left untouched.

Removing data from the current index does not erase its historical Git blobs or establish whether a commit was shared. ADNI and institutional data-use permissions, and any decision about historical remediation, remain for the data owner/PI.

## Subsequent read-only Git-state recheck — 2026-12-16

The current index contains 334 paths under `data/`: 7 raw clinical CSVs, 16 reference files, 10 manifests, 300 processed MRI assets (150 NIfTI volumes and 150 JSON sidecars), and `data/README.md`. No DICOM files are tracked. The root `.gitignore` currently ignores `results/`, `__pycache__/` and `/data/raw/mri/*`; it does not ignore the tracked clinical, reference, manifest or processed paths. `data/.gitignore` is absent. This differs from the migration-completion snapshot above and requires an authorized data-protection review. No files were untracked and no ignore rules were changed.

## Tests and unresolved items

`python -m unittest discover -s tests` completed with **12 tests passing**. The first run identified the missing `scikit-learn` dependency; the declared dependency was installed in the local environment, with no dependency-manifest change. `git diff --check` and `git diff --cached --check` passed.

The migration audit found no unmapped or conflicting data files at completion. The canonical survival-design document's links to absent historical archive paths were corrected on 2026-12-16 to point to available reports. The archived audit/protocol files themselves remain absent, and their retention decision is unresolved; see `docs/DATA_PROTECTION_REVIEW.md`.
