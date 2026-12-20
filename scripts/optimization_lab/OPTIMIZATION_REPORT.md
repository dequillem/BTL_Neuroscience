# ADNI MRI Pipeline Optimization Report (Isolated One-MRI Benchmark)

## 1. Executive Summary

- **Benchmark scope:** exactly **one** existing `COMPLETE_VERIFIED` MRI was selected from `batch_v1` metadata and verified against its manifest SHA256. All execution and outputs occurred only under the isolated `benchmark_v1` tree. No other MRI was processed and `--execute-batch` was never run.
- **Live pipeline integrity:** no existing repository file, `batch_v1` output, reference, checkpoint, manifest, weight file, or `.gitignore` was modified. All new files are in `scripts/optimization_lab/` and `tests/test_optimization_lab.py`. Nothing was staged, committed, reset, or cleaned.
- **Baseline total:** **668.807 s** for all five stages.
- **Dominant bottleneck:** SynthStrip consumed **645.127 s (96.46%)** of total time, with GPU utilization averaging **96.7%** (max 100%), VRAM usage peaking at **3.957 / 4.0 GiB** (min free **0.043 GiB**), and system RAM peaking at **15.657 / 15.66 GiB** (min available about **0.001 GiB**).
- **Optimization implemented:** an isolated persistent FP32 MedicalNet worker that loads the strict, SHA256-verified checkpoint once and reuses the unchanged live validation, tensor-conversion, inference, and provenance helpers.
- **Measured MedicalNet result (same MRI):**
  - Baseline full-pipeline MedicalNet stage: **10.201 s** total (**9.654 s** process).
  - Optimized single-job worker stage: **8.245 s** total (**7.681 s** process), a **1.237x** stage speedup and **1.956 s** saved.
  - Persistent warm-job mean from repeated sequential jobs: **0.924 s** per MRI (worker internal job time); estimated steady-state stage total including parent hash/validation/commit overhead: about **1.435 s** per MRI.
  - Projected saving over the 144 remaining MRIs: about **21.0 minutes** (from ~26.75 h to ~26.40 h), roughly **1.3%** of remaining runtime. SynthStrip remains the overwhelming bottleneck.
- **Scientific equivalence:** **exact** for all scientific outputs:
  - All 10 upstream artifacts have identical SHA256 hashes.
  - MedicalNet embeddings are byte-for-byte identical, `max_abs_difference = 0.0`, `relative_l2_difference = 0.0`, cosine similarity = `1.0`, SHA256 equal.
  - Provenance differs in exactly one truthful runtime metadata field: `inference.gpu.vram_free_before_inference_gb` (3.221 baseline vs 3.082 optimized because the persistent worker keeps the model resident before the per-job pre-inference VRAM check). Every scientific, model, input-hash, integrity, precision, batch-size, and mode field is identical.
- **Checkpoint compatibility:** the optimized isolated output passed all unmodified live stage validators and the unmodified live `commit_stage_checkpoint`; its isolated checkpoint state is `COMPLETE_VERIFIED`.
- **Deployment recommendation:** **do not integrate into the live pipeline yet**. The live fingerprint does not cover the new worker code, and changing `scripts/run_pipeline.py` or the shared executor would change shared fingerprints and invalidate the three existing `COMPLETE_VERIFIED` outputs. Keep the worker isolated until an explicit, user-approved fingerprint/checkpoint migration plan exists.

## 2. Pipeline Audit Summary

Stage order and per-stage timeout:

1. `synthstrip` (3900 s outer timeout; 3600 s inner)
2. `pca_r04` (3600 s)
3. `resample` (7200 s)
4. `zscore_crop` (3600 s)
5. `medicalnet` (3600 s)

Each stage runs as its own subprocess through `scripts/process_lifecycle.py`, followed by an independent live validator (`validate_stage_outputs`) and the unmodified live checkpoint commit (`commit_stage_checkpoint`).

Fingerprint inputs:

- Shared across all stages: `scripts/run_pipeline.py`, `configs/preprocessing_config.json`, `scripts/mri_batch_executor.py`, `scripts/process_lifecycle.py`.
- Per-stage implementation scripts, resource/reference paths, and runtime package/CUDA metadata.
- Existing `batch_v1` state before work: 147 approved candidates, **3 `COMPLETE_VERIFIED`**, 144 `NEW`, 0 blocked. After work, the isolated benchmark did not alter that state.

The official pinned SynthStrip script (`mri_synthstrip`, SHA256-pinned) is a monolithic argparse CLI script. Its model class and inference loop are defined inside `main()`; there is no persistent Python API. Persistent reuse would require importing, monkeypatching, or copying pinned internals, which would change implementation/fingerprint and risk algorithmic drift. It was therefore **not implemented**.

## 3. Baseline Timing

| Stage | Process (s) | Validation (s) | Checkpoint commit (s) | Stage total (s) | Share of total |
|---|---:|---:|---:|---:|---:|
| synthstrip | 644.796 | 0.219 | 0.027 | 645.127 | 96.46% |
| pca_r04 | 2.205 | 0.033 | 0.041 | 2.346 | 0.35% |
| resample | 7.162 | 0.490 | 0.085 | 7.790 | 1.16% |
| zscore_crop | 2.546 | 0.443 | 0.104 | 3.177 | 0.47% |
| medicalnet | 9.654 | 0.214 | 0.120 | 10.201 | 1.53% |
| **Total** | | | | **668.807** | 100% |

MedicalNet internal breakdown (fresh unchanged baseline process profiling on the same MRI; two runs to show variance):

| Component | Run 0 (s) | Run 1 (s) |
|---|---:|---:|
| Python process wall (profiled) | 9.634 | 8.583 |
| Heavy module import | 5.588 | 5.332 |
| `check_gpu` | 0.169 | 0.131 |
| `validate_inputs` | 0.528 | 0.425 |
| Model hash + strict load | 0.790 | 0.617 |
| FP32 inference | 1.414 | 0.966 |
| Output write + provenance | 0.050 | 0.043 |

The dominant baseline MedicalNet cost is Python/torch/CUDA startup and import (~5.3–5.6 s), not the ~1 s inference itself.

## 4. Bottleneck Analysis

- **Primary bottleneck:** SynthStrip (`96.46%`). It is GPU compute-bound (mean GPU utilization 96.7%, max 100%) and nearly fills both 4 GiB VRAM and total system RAM. No safe persistent optimization was available under the pinned official API constraint. Even a hypothetical saving of ~5.5 s of startup per MRI would be only ~0.85% of SynthStrip time.
- **Secondary bottleneck:** MedicalNet fresh-process startup/import/model load. This is the only stage with a clearly safe optimization (persistent worker).
- **Tertiary:** CPU/orchestration. Per-MRI repeated hashing and separate Python subprocess startup cost roughly 2 s total across stages; changing shared orchestration code would alter fingerprints and invalidate existing checkpoints, so it was not integrated. Recommended only during a future approved migration.
- **Resource pressure warning:** during SynthStrip, system RAM availability reached ~0 GiB and VRAM free space reached ~0.043 GiB. Running multiple GPU workers concurrently is not supported by measured evidence. Only one GPU worker was ever launched at a time.

## 5. Optimized Implementation

`scripts/optimization_lab/medicalnet_worker.py`:

- Imports and reuses the unchanged live functions from `extract_medicalnet_embeddings.py` and `load_medicalnet.py`: `validate_inputs`, `check_gpu`, `run_inference`, `sha256_file`, and `load_medicalnet_encoder`.
- Preserves FP32, batch size 1, `torch.inference_mode()`, eval/frozen model, strict SHA256-verified CPU-first checkpoint load, `cudnn.benchmark = False`, original tensor XYZ→DHW layout, original validation thresholds, original provenance schema, and no-overwrite output behavior.
- Loads the model once at worker startup and processes one or more jobs sequentially in the same process. Rejects missing/unsafe inputs, existing output directories, existing summary targets, and malformed job files.
- No FP16, AMP, TF32, cuDNN behavior change, or precision relaxation was used.
- No multi-GPU-worker concurrency was attempted.

Pinned script hashes preserved: encoder checkpoint SHA256 matches the expected constant in `load_medicalnet.py`.

## 6. Optimized Timing and Amortization

| Measurement | Seconds |
|---|---:|
| Baseline MedicalNet stage total | 10.201 |
| Optimized single-job stage total | 8.245 |
| Optimized worker process | 7.681 |
| Worker module import | 4.710 |
| Worker initial GPU check | 0.154 |
| Worker model load | 0.627 |
| Worker single job total | 1.238 |
| Worker warm-job mean (4 sequential jobs, jobs 2–4) | 0.924 |
| Persistent worker repeated-run wall (4 jobs) | 11.000 |

Optimized end-to-end equivalent for this MRI = baseline full-pipeline total − baseline MedicalNet stage total + optimized MedicalNet stage total = **666.851 s**.

Linear projection for the remaining 144 MRIs (assumes single MRI timings and no thermal/external-load variance):

- Baseline projected remaining time: **26.75 h**.
- Optimized projected remaining time: **26.40 h**.
- Projected saving: **~21.0 minutes** (~1.3%).

An earlier attempt to re-execute the full optimized pipeline did not complete; an unrelated GPU consumer was later observed holding ~0.9 GiB VRAM, leaving about 3.04 GiB free versus the measured SynthStrip system peak usage of ~3.96 GiB. No user process was killed. The isolated lab therefore reused the verified, byte-identical baseline upstream stage artifacts (re-verifying hashes and reconstructing upstream checkpoints) and measured only the changed MedicalNet stage. This limitation is recorded in `reports/optimized_timing.json` and `reports/bottleneck_analysis.json`.

## 7. Scientific Equivalence Report

Source of truth: `reports/scientific_equivalence.json`.

- Upstream artifacts: **10 / 10** exact SHA256 matches between baseline and optimized benchmark subject trees.
- Embedding:
  - Shape `(512,)`, dtype `float32`, all finite.
  - Baseline SHA256 = optimized SHA256 (exact).
  - Exact array equality: `true`.
  - `max_abs_difference = 0.0`, `mean_abs_difference = 0.0`, `relative_l2_difference = 0.0`.
  - Cosine similarity (float64) = `1.0`.
  - L2 norm = `17.86018372156034` in both.
- Provenance:
  - All required scientific/model/input/integrity/precision/batch/mode fields equal.
  - Only difference: `inference.gpu.vram_free_before_inference_gb`: 3.221 (baseline before load) vs 3.082 (persistent model resident before per-job check). This is a truthful runtime metadata difference with no effect on the embedding or validity.
- Reproducibility:
  - Two fresh baseline-process repeats produced embeddings matching the baseline embedding.
  - Four repeated persistent-worker jobs all produced embeddings matching the baseline embedding exactly.
- Validators/checkpoints: both baseline and optimized isolated trees reached `COMPLETE_VERIFIED` using the unmodified live code.
- Tolerance policy: zero numeric difference required; any unexplained change is failure. Result: **PASS**.

## 8. VRAM / RAM Report

Source of truth: `reports/resource_report.json`.

| Stage | GPU peak allocated (GiB) | GPU peak reserved (GiB) | NVML GPU used max (GiB) | NVML GPU free min (GiB) | GPU util mean/max (%) | System RAM used max (GiB) | System RAM available min (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| synthstrip | n/a | n/a | 3.957 | 0.043 | 96.7 / 100 | 15.66 | 0.001 |
| pca_r04 | n/a | n/a | 0.986 | 3.014 | 38.7 / 46 | 9.23 | 6.43 |
| resample | n/a | n/a | 1.031 | 2.969 | 37.4 / 49 | 9.34 | 6.32 |
| zscore_crop | n/a | n/a | 0.973 | 3.027 | 32.9 / 38 | 9.30 | 6.36 |
| medicalnet (baseline) | 0.530 | 0.545 | 1.585 | 2.415 | 39.6 / 100 | 10.24 | 5.42 |
| medicalnet (optimized) | 0.530 | 0.545 | 1.672 | 2.328 | 47.3 / 100 | 9.97 | 5.69 |

Additional observations:

- GPU temperature during baseline SynthStrip reached 88 °C (mean ~85 °C). Thermal throttling may explain timing variance between runs.
- The medicalnet model resident allocation is small (~0.14 GiB reserved by CUDA allocator at load time); full per-inference peak reserved is ~0.545 GiB.
- System total RAM: 15.66 GiB; GPU total memory: 4.0 GiB.
- **Do not run concurrent GPU workers** based on these measurements; 0 concurrent workers were launched by this task.

## 9. Checkpoint Compatibility Analysis

Source of truth: `reports/checkpoint_compatibility.json`.

Proven:

- Optimized isolated artifacts pass the unmodified live `validate_stage_outputs` for every stage.
- Optimized isolated tree commits successfully through unmodified live `commit_stage_checkpoint`.
- Final isolated optimized state is `COMPLETE_VERIFIED`; baseline is also `COMPLETE_VERIFIED`.
- Current live fingerprints match the baseline/optimized benchmark reports and remain unchanged.
- No existing `batch_v1` checkpoint was touched.

Not proven / blocking for production:

- The live `medicalnet` fingerprint covers only the original MedicalNet implementation files, shared files, and checkpoint; it does **not** include `scripts/optimization_lab/medicalnet_worker.py`.
- Adding the worker to fingerprinting requires modifying `scripts/run_pipeline.py` (a shared fingerprint file), which changes shared stage fingerprints for every stage and invalidates all three existing `COMPLETE_VERIFIED` `batch_v1` completions.
- Rewriting fingerprints or committing optimized outputs under the unchanged fingerprint would weaken provenance and is prohibited.

Recommendation: keep the optimized executor isolated. Any future production integration requires an explicit user-approved versioned fingerprint/checkpoint migration and revalidation plan for the three existing completed MRIs; never mutate existing fingerprints to force resume.

## 10. Deployment Recommendation

1. **Keep current live pipeline unchanged.**
2. **Keep `scripts/optimization_lab/medicalnet_worker.py` isolated** until a migration plan is approved.
3. If future integration is approved, it should:
   - Add persistent worker code and an IPC/job validation/commit loop to the fingerprinted implementation set in a versioned checkpoint scheme.
   - Process MRIs sequentially with one GPU worker only.
   - Keep validation and checkpoint commit between MRIs.
   - Preserve existing `batch_v1` outputs untouched and require explicit acceptance of any new fingerprint state.
4. Do not attempt concurrent GPU workers on this 4 GB GPU without new measured VRAM evidence.
5. Expect the main runtime cost to remain SynthStrip; persistent MedicalNet yields only ~1.3% remaining-batch savings. Further gains require a separately reviewed SynthStrip optimization strategy.

## 11. Tests

Command:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_optimization_lab tests.test_mri_batch_executor tests.test_pipeline_state -v
```

Result: **51 tests run, 50 passed, 1 skipped** (skip was the OS symlink-creation privilege check in the synthetic test; all assertions passed). Tests are synthetic-only and do not read ADNI data or touch `batch_v1`/`benchmark_v1`.

## 12. Integration File List

Source of truth: `reports/integration_files.json`.

Added in isolated lab (untracked, not staged):

- `scripts/optimization_lab/OPTIMIZATION_REPORT.md`
- `scripts/optimization_lab/__init__.py`
- `scripts/optimization_lab/analyze_results.py`
- `scripts/optimization_lab/benchmark.py`
- `scripts/optimization_lab/common.py`
- `scripts/optimization_lab/medicalnet_worker.py`
- `scripts/optimization_lab/microbenchmarks.py`
- `scripts/optimization_lab/monitoring.py`
- `scripts/optimization_lab/profile_baseline_medicalnet.py`
- `scripts/optimization_lab/worker_protocol.py`
- `scripts/optimization_lab/reports/baseline_timing.json`
- `scripts/optimization_lab/reports/bottleneck_analysis.json`
- `scripts/optimization_lab/reports/checkpoint_compatibility.json`
- `scripts/optimization_lab/reports/integration_files.json`
- `scripts/optimization_lab/reports/medicalnet_microbenchmarks.json`
- `scripts/optimization_lab/reports/optimized_timing.json`
- `scripts/optimization_lab/reports/resource_report.json`
- `scripts/optimization_lab/reports/scientific_equivalence.json`
- `tests/test_optimization_lab.py`

Existing live files modified: **none**.

Existing live files examined and preserved unchanged include shared config files (`scripts/run_pipeline.py`, `configs/preprocessing_config.json`, `scripts/mri_batch_executor.py`, `scripts/process_lifecycle.py`), all five stage implementation scripts, SynthStrip assets, MNI references, and the MedicalNet checkpoint.

Future production touchpoints if a migration is separately approved (not modified now): `scripts/optimization_lab/medicalnet_worker.py` (or an equivalent fingerprinted worker), `scripts/run_pipeline.py` (fingerprint versioning), and `scripts/mri_batch_executor.py` (persistent-worker orchestration).
