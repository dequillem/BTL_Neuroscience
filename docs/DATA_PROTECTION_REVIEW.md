# Data Protection and Documentation Integrity Review

## Scope and method

This document records a non-destructive review of the repository's Git index, `HEAD`, working tree, `.gitignore`, and survival-analysis document paths. The original findings and post-migration addendum are historical snapshots; the current-state recheck is listed separately below. No participant-level values are included.

The Git state in each section is specific to the date of that observation and may change if another process updates the working tree or index.

## Current-state recheck — 2026-12-16

The original review and its post-migration addendum below are historical snapshots, not the current Git state. A read-only recheck found:

- `git ls-files -- data` reports 334 tracked paths: 7 under `data/raw/`, 16 under `data/reference/`, 10 under `data/manifests/`, 300 under `data/processed/`, and `data/README.md`.
- The tracked assets include 7 clinical CSVs, 150 NIfTI volumes and 150 JSON sidecars; no DICOM files are tracked.
- The repository-root `.gitignore` currently ignores `results/`, `__pycache__/` and `/data/raw/mri/*`, while allowing `data/README.md`. `data/.gitignore` does not exist.
- `git check-ignore` did not match a representative clinical CSV, selected manifest or NIfTI path. Therefore participant-linked files are currently tracked/not ignored, contrary to the intended local-only policy.

The old root-level clinical CSV paths listed in Part A are historical and absent; the current clinical CSVs are under `data/raw/clinical/`.

No Git index, data file or ignore rule was changed during this recheck. The current tracking state needs an authorized data-protection decision; do not treat the historical zero-tracked-path result below as current.

## Part A — Git data protection (historical snapshot)

### Tracked paths and status at the time of the original review

Exactly seven paths under `data/` are tracked. Each is present in `HEAD`, present in the current index, and present in the working tree. None has a staged or unstaged content change.

| Path | Data category and sensitivity | HEAD | Index | Working-tree change | Recommended action |
|---|---|---:|---:|---|---|
| `data/ADAS_29Nov2026.csv` | Original clinical assessment; participant-level IDs and scores | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/CDR_29Nov2026.csv` | Original clinical assessment; participant-level IDs and scores | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/DXSUM_29Nov2026.csv` | Original diagnosis/follow-up source; participant-level IDs and diagnoses | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/FAQ_29Nov2026.csv` | Original clinical assessment; participant-level IDs and scores | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/MMSE_29Nov2026.csv` | Original clinical assessment; participant-level IDs and scores | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/PTDEMOG_29Nov2026.csv` | Original demographics; participant-level IDs and demographic attributes | Yes | Yes | None | Confirm ADNI/institutional permission before retaining in Git. |
| `data/RMT_APOERES_29Nov2026.csv` | Original genetic source; participant-linked APOE/genotype data | Yes | Yes | None | Treat as especially sensitive; confirm explicit permission before retaining in Git. |

These are not merely files ignored or present locally: they are committed in `HEAD` and therefore part of the repository's current Git history. This audit did not inspect remote configuration or establish whether any commit was pushed, so it makes no claim about external availability. Permissions to access data do not by themselves establish permission to redistribute it through Git.

The broader local data inventory also identifies participant-linked MRI metadata/QC, candidate and selected manifests, and pilot DICOM/NIfTI imaging. Their local presence and classification are described in [`data/README.md`](../data/README.md). Those files are not among the seven tracked paths found in the current index; their being untracked does not make them public or approved for sharing.

### `.gitignore` findings and proposed protection at the time of the original review

The current [`.gitignore`](../.gitignore) contains only:

```gitignore
results/
__pycache__/
```

No existing rule matches the reviewed `data/` paths. Non-destructive `git check-ignore` probes for a tracked clinical CSV and an untracked selected manifest returned exit code 1, indicating no matching ignore rule.

**Recommendation — not applied:** if repository policy is to keep ADNI data local, add a broad local-data guard while explicitly keeping this inventory document trackable:

```gitignore
# Local/restricted ADNI exports, metadata, manifests, and imaging
/data/*
!/data/README.md
```

Review this rule against any intentionally versioned, permission-cleared data before adopting it. A `.gitignore` rule only affects eligible untracked files; it does **not** untrack the seven existing paths, remove their contents from `HEAD`, or erase historical copies. Do not treat adding this rule as remediation for already committed data.

### Required manual decisions

1. The data owner/PI or institutional compliance contact must confirm whether each tracked ADNI export, especially participant-level clinical/demographic data and APOE/genotype data, is permitted in this repository and in its Git history.
2. Confirm whether untracked MRI metadata, manifests, DICOM and NIfTI data may be stored in this workspace and whether any may be shared or versioned.
3. Decide whether the repository should contain any permission-cleared data at all, or only code and documentation with local data supplied separately.
4. If any tracked data is not permitted, agree on an authorized remediation and remote/history procedure before changing the index or history. This review did not run `git rm`, rewrite history, delete local data, or alter remotes.

### Safe remediation sequence

1. Obtain and record the applicable ADNI data-use and institutional repository decision; do not infer redistribution rights.
2. If local-only storage is required, adopt and verify an ignore policy for new local exports. Separately plan any required removal of already tracked content with the data owner; ignoring alone is insufficient.
3. Keep data files unchanged during this review. After an approved policy change, verify with `git ls-files`, `git check-ignore`, and the relevant staged/unstaged diffs without exposing row-level values.
4. Review remote/history exposure only through an authorized process. This audit did not inspect or change remote settings.

## Part B — Archive integrity

### Observed path state at time of the audit

| Document | Working tree | Index | `HEAD` | Observed state |
|---|---|---|---|---|
| `docs/SURVIVAL_ANALYSIS_AUDIT.md` | Absent | Absent at old path | Present | Staged as a rename to the archive path; old source path is absent from the working tree. |
| `docs/SURVIVAL_ANALYSIS_PROTOCOL.md` | Absent | Absent at old path | Present | Staged as a rename to the archive path; old source path is absent from the working tree. |
| `docs/archive/SURVIVAL_ANALYSIS_AUDIT.md` | Absent | Present | Absent | Staged rename destination, then deleted from the working tree. |
| `docs/archive/SURVIVAL_ANALYSIS_PROTOCOL.md` | Absent | Present | Absent | Staged rename destination, then deleted from the working tree. |
| `docs/SURVIVAL_ANALYSIS_DESIGN.md` | Present | Absent | Absent | Untracked canonical document. |

The two index archive blobs are byte-for-byte identical to their corresponding `HEAD` documents at the old paths. Git reported both moves as staged 100% renames, while the working tree had deletions at both new archive paths. The `README.md` also had an unstaged modification linking to the then-untracked canonical document. These are observations from that audit snapshot, not a claim about the current Git state.

The staged archive copies still contain relative Markdown links written for the old `docs/` location (39 `../` links in the audit and 15 in the protocol). Since the files are now under `docs/archive/`, check each relative target and adjust links as needed before treating the archive move as complete. The counts identify links to review; they do not assert that every target is broken.

### Historical canonical-link finding and current status

At the time of the audit, the canonical document linked to `docs/archive/SURVIVAL_ANALYSIS_AUDIT.md` and `docs/archive/SURVIVAL_ANALYSIS_PROTOCOL.md`, which were absent from the working tree. On 2026-12-16, the canonical document was updated to link to the available MRI manifest review and migration report instead. This resolves those broken working-tree links; it does not restore the missing archive files or establish whether their removal was intentional. The archive-retention decision remains **unconfirmed**.

### Remaining archive decision

Do not restore, delete, rename, or stage archive documents until the owner confirms the intended archive state.

- **If archiving was intended:** the archive versions can be restored from the existing index into their absent working-tree paths without overwriting files. Then validate/fix their relative links before linking to them again.
- **If deletion was intentional:** do not restore the archive files; the canonical document no longer points to those unavailable paths.

After the archive decision, verify all referenced paths from the working tree and the intended commit/index, review `git status --short` and `git diff --cached --find-renames`, and confirm no unrelated changes were staged. The original data-protection review did not alter archive files. The 2026-12-16 documentation update changed the canonical design document's links and related status wording only; it did not restore or modify archive contents.

## Post-migration addendum

The findings above and the following addendum record the original audit and immediate post-migration snapshots. Both are superseded by the current-state recheck at the top of this document.

| Check | Observed result |
|---|---|
| Current index paths under `data/` | 0 tracked data paths remain. |
| Previously tracked clinical CSVs | Exactly 7 explicit index removals are staged; all 7 local copies remain under `data/raw/clinical/`. |
| `HEAD` history | The seven old root-level paths are still present in `HEAD`; staging index removals does not erase historical blobs or establish whether they were shared. No history rewrite or remote change was made. |
| Ignore policy | `.gitignore` now excludes `/data/*` and explicitly allows `/data/README.md`. Probes confirmed the README is not ignored and migrated raw, manifest and processed MRI paths are ignored. |
| Local MRI data | DICOM, NIfTI, sidecars, archives and participant-level manifests remain local and are excluded from Git. No data under `data/` was deleted. |
| Archive documents | The staged archive renames and working-tree deletions described in Part B were left untouched. |

This index cleanup is not a permission determination and does not resolve historical exposure. The data owner/PI must still confirm applicable ADNI and institutional data-use requirements and decide whether separate history remediation is authorized.
