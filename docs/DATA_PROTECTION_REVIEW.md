# Data Protection and Documentation Integrity Review

## Scope and method

This is a non-destructive review of the repository's current Git index, `HEAD`, working tree, `.gitignore`, and the survival-analysis document paths. No data, source files, Git history, remotes, or pre-existing documents were modified during the audit; this review report is the only file created. Participant-level values are intentionally omitted.

The Git state below is the state observed during this review; it may change if another process updates the working tree or index.

## Part A — Git data protection

### Tracked paths and status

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

### `.gitignore` findings and proposed protection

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

### Observed path state

| Document | Working tree | Index | `HEAD` | Observed state |
|---|---|---|---|---|
| `docs/SURVIVAL_ANALYSIS_AUDIT.md` | Absent | Absent at old path | Present | Staged as a rename to the archive path; old source path is absent from the working tree. |
| `docs/SURVIVAL_ANALYSIS_PROTOCOL.md` | Absent | Absent at old path | Present | Staged as a rename to the archive path; old source path is absent from the working tree. |
| `docs/archive/SURVIVAL_ANALYSIS_AUDIT.md` | Absent | Present | Absent | Staged rename destination, then deleted from the working tree. |
| `docs/archive/SURVIVAL_ANALYSIS_PROTOCOL.md` | Absent | Present | Absent | Staged rename destination, then deleted from the working tree. |
| `docs/SURVIVAL_ANALYSIS_DESIGN.md` | Present | Absent | Absent | Untracked canonical document. |

The two index archive blobs are byte-for-byte identical to their corresponding `HEAD` documents at the old paths. Git reports both moves as staged 100% renames. The working tree then has deletions at both new archive paths. Thus the canonical document's archive links point to paths that exist in the index but are absent from the working tree. The `README.md` also has an unstaged modification linking to the untracked canonical document; that link is not part of `HEAD` and will not be available in a commit unless the canonical document is included.

The staged archive copies still contain relative Markdown links written for the old `docs/` location (39 `../` links in the audit and 15 in the protocol). Since the files are now under `docs/archive/`, check each relative target and adjust links as needed before treating the archive move as complete. The counts identify links to review; they do not assert that every target is broken.

### Why the canonical links do not resolve locally

The canonical document links to `docs/archive/SURVIVAL_ANALYSIS_AUDIT.md` and `docs/archive/SURVIVAL_ANALYSIS_PROTOCOL.md` relative to its own location. Those target files are staged in the index, but absent from the current working tree. This mismatch is consistent with the observed staged rename followed by unstaged deletion. The repository state alone does not establish whether the deletion was intentional, so its intent remains **unconfirmed**.

### Smallest safe resolution

Do not restore, delete, rename, or stage documents until the owner confirms the intended archive state.

- **If archiving was intended:** the archive versions can be restored from the existing index into their currently absent working-tree paths without overwriting files. Then validate/fix their relative links and keep the canonical document, archive files, and README link changes together as a coherent documentation change.
- **If deletion was intentional:** do not restore the archive files. Update the canonical document so it does not point to unavailable paths, and ensure the README does not point to a canonical document that is omitted from the resulting commit.

After the decision, verify all referenced paths from the working tree and the intended commit/index, review `git status --short` and `git diff --cached --find-renames`, and confirm no unrelated changes were staged. No archive or canonical document was altered by this review.

## Post-migration addendum

The findings above are the original pre-migration snapshot. The following state was verified after the directory reorganization:

| Check | Observed result |
|---|---|
| Current index paths under `data/` | 0 tracked data paths remain. |
| Previously tracked clinical CSVs | Exactly 7 explicit index removals are staged; all 7 local copies remain under `data/raw/clinical/`. |
| `HEAD` history | The seven old root-level paths are still present in `HEAD`; staging index removals does not erase historical blobs or establish whether they were shared. No history rewrite or remote change was made. |
| Ignore policy | `.gitignore` now excludes `/data/*` and explicitly allows `/data/README.md`. Probes confirmed the README is not ignored and migrated raw, manifest and processed MRI paths are ignored. |
| Local MRI data | DICOM, NIfTI, sidecars, archives and participant-level manifests remain local and are excluded from Git. No data under `data/` was deleted. |
| Archive documents | The staged archive renames and working-tree deletions described in Part B were left untouched. |

This index cleanup is not a permission determination and does not resolve historical exposure. The data owner/PI must still confirm applicable ADNI and institutional data-use requirements and decide whether separate history remediation is authorized.
