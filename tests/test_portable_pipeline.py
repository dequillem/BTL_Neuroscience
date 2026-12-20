from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import pandas as pd

from scripts.mri_batch_executor import STAGE_ORDER
from scripts.portable_pipeline import (
    PortablePipelineError,
    acquire_batch_lock,
    build_portable_stage_command,
    check_colab_requirements,
    execute_portable_candidate,
    execute_portable_run,
    format_safe_cli_error,
    load_manifest_candidates,
    load_pilot_selection_state,
    pilot_validation_report_path,
    redact_sensitive_text,
    resolve_portable_candidate_nifti,
    run_portable_source_preflight,
    save_pilot_selection_state,
    select_pilot_candidate,
    verify_and_prepare_synthstrip_runtime,
    verify_static_assets,
)
from scripts.provenance import (
    PORTABLE_SHARED_CODE_FILES,
    collect_runtime_provenance,
    compute_scientific_fingerprints,
)
from scripts.run_pipeline import (
    APPROVED_RULE,
    SHARED_STAGE_CONFIG_FILES,
    STAGE_ARTIFACTS,
    STAGE_IMPLEMENTATION_FILES,
    inspect_stage_resume_state,
    sha256_file,
)
from scripts.runtime_config import (
    EXPECTED_SCIENTIFIC_INVARIANTS,
    REPO_ROOT_DEFAULT,
    RuntimeConfig,
    is_drivefs_path,
    is_ephemeral_colab_path,
    load_runtime_config,
    load_scientific_config,
    normalize_portable_path,
    validate_colab_storage_policy,
    validate_safe_output_root,
)
from scripts.validation.compare_reference_outputs import (
    PILOT_VALIDATION_SCHEMA,
    compare_binary_masks,
    compare_embeddings,
    compare_float_volumes,
    evaluate_reference_thresholds,
    validate_and_compare_subject,
    verify_pilot_validation_gate,
    write_pilot_validation_report,
)


def _write_synthetic_nifti(path: Path, data: np.ndarray, affine: np.ndarray | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    aff = np.eye(4, dtype=np.float64) if affine is None else affine
    img = nib.Nifti1Image(data, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    nib.save(img, str(path))
    return sha256_file(path)


def _write_manifests(
    manifest_root: Path,
    rows: list[dict[str, str]],
    *,
    flat: bool = False,
) -> tuple[Path, Path, Path]:
    if flat:
        dl_path = manifest_root / "ADNI3_baseline_MRI_download_manifest_v2.csv"
        sel_path = manifest_root / "ADNI3_selected_MRI_manifest.csv"
        conv_path = manifest_root / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"
    else:
        dl_path = manifest_root / "baseline" / "download" / "ADNI3_baseline_MRI_download_manifest_v2.csv"
        sel_path = manifest_root / "baseline" / "selected" / "ADNI3_selected_MRI_manifest.csv"
        conv_path = manifest_root / "baseline" / "conversion" / "ADNI3_baseline_MRI_conversion_manifest_v2.csv"

    for p in (dl_path, sel_path, conv_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "image_id": r["image_id"],
                "subject_id": r["subject_id"],
                "download_status": "DOWNLOADED",
                "nifti_validation_status": "PASS",
                "dicom_validation_status": "PASS",
                "conversion_status": "CONVERTED",
                "series_type": r.get("series_type", "T1w"),
                "mri_protocol_phase": r.get("mri_protocol_phase", "ADNI3"),
                "acquisition_type": r.get("acquisition_type", "3D"),
            }
            for r in rows
        ]
    ).to_csv(dl_path, index=False)

    pd.DataFrame(
        [
            {
                "image_id": r["image_id"],
                "subject_id": r["subject_id"],
                "selection_rule_status": r.get("selection_rule_status", APPROVED_RULE),
                "date_delta_days": "0",
            }
            for r in rows
        ]
    ).to_csv(sel_path, index=False)

    pd.DataFrame(
        [
            {
                "image_id": r["image_id"],
                "subject_id": r["subject_id"],
                "conversion_status": r.get("conversion_status", "CONVERTED"),
                "validation_status": r.get("validation_status", "PASS"),
                "nifti_path": r["nifti_path"],
                "output_sha256": r["output_sha256"],
            }
            for r in rows
        ]
    ).to_csv(conv_path, index=False)

    return dl_path, sel_path, conv_path


def _populate_synthetic_repo_and_assets(root: Path) -> RuntimeConfig:
    """Create a self-contained synthetic repo + asset layout at any root path."""
    repo_root = root / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    # Copy locked scientific config verbatim
    real_cfg = (REPO_ROOT_DEFAULT / "configs" / "preprocessing_config.json").read_text(
        encoding="utf-8"
    )
    cfg_dst = repo_root / "configs" / "preprocessing_config.json"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    cfg_dst.write_text(real_cfg, encoding="utf-8", newline="\n")

    # Populate deterministic source files for every hashed dependency
    all_code_files = set(SHARED_STAGE_CONFIG_FILES) | set(PORTABLE_SHARED_CODE_FILES)
    for impls in STAGE_IMPLEMENTATION_FILES.values():
        all_code_files.update(impls)
    for rel in sorted(all_code_files):
        if rel == "configs/preprocessing_config.json":
            continue
        p = repo_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# synthetic deterministic content for {rel}\n", encoding="utf-8")

    assets_dir = root / "assets" / "synthstrip"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "mri_synthstrip").write_bytes(b"synthstrip-script-bytes-v1")
    (assets_dir / "synthstrip.1.pt").write_bytes(b"synthstrip-model-bytes-v1")

    ref_dir = root / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_img = ref_dir / "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz"
    ref_mask = ref_dir / "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz"
    ref_img.write_bytes(b"mni-ref-t1w-bytes-v1")
    ref_mask.write_bytes(b"mni-ref-mask-bytes-v1")

    ckpt = root / "weights" / "resnet_18_23dataset.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"medicalnet-ckpt-bytes-v1")

    return RuntimeConfig(
        repo_root=repo_root,
        input_root=root / "input",
        manifest_root=root / "manifests",
        download_manifest=root / "manifests" / "dl.csv",
        selected_manifest=root / "manifests" / "sel.csv",
        conversion_manifest=root / "manifests" / "conv.csv",
        output_root=root / "output",
        batch_namespace="colab_batch_v1",
        temp_dir=root / "tmp",
        synthstrip_assets_dir=assets_dir,
        synthstrip_runtime_dir=root / "tmp" / "synthstrip_runtime",
        reference_dir=ref_dir,
        reference_image=ref_img,
        reference_mask=ref_mask,
        medicalnet_checkpoint=ckpt,
    )


class TestPathResolutionAndRuntimeConfig(unittest.TestCase):
    def test_normalize_portable_path_handles_windows_posix_relative_and_env(self) -> None:
        base = Path("/virtual/base")
        rel_win = normalize_portable_path(r"assets\public\synthstrip", base=base)
        rel_posix = normalize_portable_path("assets/public/synthstrip", base=base)
        self.assertEqual(rel_win, base / "assets" / "public" / "synthstrip")
        self.assertEqual(rel_posix, base / "assets" / "public" / "synthstrip")

        posix_abs = normalize_portable_path("/content/adni_data/input", base=base)
        self.assertEqual(posix_abs, Path("/content/adni_data/input"))

        win_abs = normalize_portable_path(r"C:\ADNI\input", base=base)
        self.assertEqual(win_abs, Path(r"C:\ADNI\input"))

        with mock.patch.dict(os.environ, {"BTL_TEST_ROOT": "/env/root"}, clear=False):
            expanded = normalize_portable_path("$BTL_TEST_ROOT/sub", base=base)
            self.assertEqual(expanded, Path("/env/root/sub"))

        with self.assertRaises(ValueError):
            normalize_portable_path("   ")

    def test_load_runtime_config_posix_and_windows_styles_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            posix_json = tmp_path / "colab.json"
            posix_json.write_text(
                json.dumps(
                    {
                        "repo_root": ".",
                        "input_root": "/content/adni_data/input",
                        "manifest_root": "/content/adni_data/manifests",
                        "output_root": "/content/adni_data/output",
                        "batch_namespace": "colab_batch_v1",
                        "temp_dir": "/tmp/btl_neuroscience",
                        "medicalnet_checkpoint": "/content/adni_data/checkpoints/resnet_18_23dataset.pth",
                        "device": "cuda",
                        "require_gpu": True,
                    }
                ),
                encoding="utf-8",
            )
            cfg_posix = load_runtime_config(posix_json, env={}, os_name="posix")
            self.assertEqual(cfg_posix.repo_root, REPO_ROOT_DEFAULT.resolve())
            self.assertEqual(cfg_posix.input_root, Path("/content/adni_data/input"))
            self.assertEqual(cfg_posix.output_root, Path("/content/adni_data/output"))
            self.assertEqual(cfg_posix.batch_namespace, "colab_batch_v1")
            self.assertEqual(
                cfg_posix.medicalnet_checkpoint,
                Path("/content/adni_data/checkpoints/resnet_18_23dataset.pth"),
            )

            # Env overrides JSON; explicit overrides beat env
            cfg_prec = load_runtime_config(
                posix_json,
                env={
                    "BTL_BATCH_NAMESPACE": "env_namespace",
                    "BTL_OUTPUT_ROOT": "/env/output",
                },
                overrides={"batch_namespace": "override_namespace"},
                os_name="posix",
            )
            self.assertEqual(cfg_prec.batch_namespace, "override_namespace")
            self.assertEqual(cfg_prec.output_root, Path("/env/output"))

            # Windows-style paths + env var expansion
            win_json = tmp_path / "win.json"
            win_json.write_text(
                json.dumps(
                    {
                        "repo_root": ".",
                        "input_root": r"data\processed\mri\nifti\ADNI3_BASELINE_DOWNLOAD_V1",
                        "manifest_root": r"data\manifests\mri",
                        "output_root": r"C:\Users\Test\AppData\Local\BTL_Neuroscience\adni_mri",
                        "batch_namespace": "win_portable_test",
                        "medicalnet_checkpoint": r"results\pretrained_weights\resnet_18_23dataset.pth",
                    }
                ),
                encoding="utf-8",
            )
            cfg_win = load_runtime_config(win_json, env={}, os_name="nt")
            self.assertEqual(
                cfg_win.input_root,
                REPO_ROOT_DEFAULT.resolve()
                / "data"
                / "processed"
                / "mri"
                / "nifti"
                / "ADNI3_BASELINE_DOWNLOAD_V1",
            )
            self.assertEqual(
                cfg_win.medicalnet_checkpoint,
                REPO_ROOT_DEFAULT.resolve()
                / "results"
                / "pretrained_weights"
                / "resnet_18_23dataset.pth",
            )

            # Reject CPU fallback / require_gpu=False
            with self.assertRaises(ValueError):
                load_runtime_config(posix_json, overrides={"device": "cpu"}, env={})
            with self.assertRaises(ValueError):
                load_runtime_config(posix_json, overrides={"require_gpu": False}, env={})

    def test_manifest_flat_and_nested_auto_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            flat_dir = tmp_path / "flat_manifests"
            dl, sel, conv = _write_manifests(flat_dir, [], flat=True)
            cfg = load_runtime_config(
                overrides={"manifest_root": str(flat_dir), "output_root": str(tmp_path / "out")},
                env={},
            )
            self.assertEqual(cfg.download_manifest, dl)
            self.assertEqual(cfg.selected_manifest, sel)
            self.assertEqual(cfg.conversion_manifest, conv)

    def test_example_runtime_configs_parse_cleanly(self) -> None:
        win_example = REPO_ROOT_DEFAULT / "configs" / "runtime_config.windows.example.json"
        colab_example = REPO_ROOT_DEFAULT / "configs" / "runtime_config.colab.example.json"
        cfg_w = load_runtime_config(win_example, env={"LOCALAPPDATA": r"C:\Temp\LocalAppData"}, os_name="nt")
        cfg_c = load_runtime_config(colab_example, env={}, os_name="posix")
        self.assertEqual(cfg_w.device, "cuda")
        self.assertEqual(cfg_c.device, "cuda")
        self.assertTrue(cfg_w.protect_production_batch)
        self.assertTrue(cfg_c.protect_production_batch)
        self.assertEqual(cfg_c.batch_namespace, "colab_batch_v1")


class TestSafeOutputRootValidation(unittest.TestCase):
    def test_rejects_production_batch_v1_and_repo_dirs_and_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_base = _populate_synthetic_repo_and_assets(root)

            # Safe isolated namespace passes
            validate_safe_output_root(cfg_base)

            # Production batch_v1 blocked when protect_production_batch=True
            cfg_prod = RuntimeConfig(**{**cfg_base.__dict__, "batch_namespace": "batch_v1"})
            with self.assertRaisesRegex(RuntimeError, "batch_v1"):
                validate_safe_output_root(cfg_prod)

            # Tracked repository subdirectory blocked
            cfg_repo_data = RuntimeConfig(
                **{
                    **cfg_base.__dict__,
                    "output_root": cfg_base.repo_root / "data",
                    "batch_namespace": "colab_batch_v1",
                }
            )
            with self.assertRaisesRegex(RuntimeError, "tracked repository"):
                validate_safe_output_root(cfg_repo_data)

            # Overlap with input_root blocked
            cfg_overlap_input = RuntimeConfig(
                **{
                    **cfg_base.__dict__,
                    "output_root": cfg_base.input_root,
                    "batch_namespace": "colab_batch_v1",
                }
            )
            with self.assertRaisesRegex(RuntimeError, "MRI input root"):
                validate_safe_output_root(cfg_overlap_input)

            # Overlap with manifest_root blocked
            cfg_overlap_manifest = RuntimeConfig(
                **{
                    **cfg_base.__dict__,
                    "output_root": cfg_base.manifest_root,
                    "batch_namespace": "colab_batch_v1",
                }
            )
            with self.assertRaisesRegex(RuntimeError, "manifest root"):
                validate_safe_output_root(cfg_overlap_manifest)


class TestScientificConfigAndFingerprintSeparation(unittest.TestCase):
    def test_repo_scientific_config_unchanged_and_mutation_rejected(self) -> None:
        loaded = load_scientific_config(REPO_ROOT_DEFAULT)
        self.assertEqual(loaded["crop"]["shape"], EXPECTED_SCIENTIFIC_INVARIANTS["crop_shape"])
        self.assertEqual(loaded["crop"]["start"], EXPECTED_SCIENTIFIC_INVARIANTS["crop_start"])
        self.assertEqual(
            loaded["medicalnet"]["checkpoint_sha256"],
            EXPECTED_SCIENTIFIC_INVARIANTS["medicalnet_checkpoint_sha256"],
        )

        # Mutated copy must fail closed
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp)
            cfg_path = fake_repo / "configs" / "preprocessing_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            mutated = json.loads(json.dumps(loaded))
            mutated["crop"]["shape"] = [160, 200, 170]
            cfg_path.write_text(json.dumps(mutated), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "crop.shape"):
                load_scientific_config(fake_repo)

    def test_scientific_fingerprint_independent_of_paths_and_runtime_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_win_layout = _populate_synthetic_repo_and_assets(tmp_path / "windows_C_drive_sim")
            cfg_linux_layout = _populate_synthetic_repo_and_assets(
                tmp_path / "content_colab_drive_sim" / "nested_dir"
            )

            fp_a = compute_scientific_fingerprints(cfg_win_layout)
            fp_b = compute_scientific_fingerprints(cfg_linux_layout)

            self.assertEqual(fp_a["scientific_config_sha256"], fp_b["scientific_config_sha256"])
            self.assertEqual(fp_a["overall_scientific_sha256"], fp_b["overall_scientific_sha256"])
            self.assertEqual(fp_a["stage_fingerprints"], fp_b["stage_fingerprints"])

            # Different runtime environments yield identical scientific fingerprint
            # but distinct runtime provenance records
            env_win = {
                "os": {"os_name": "nt", "sys_platform": "win32"},
                "gpu": {"gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU", "gpu_ready": True},
            }
            env_colab = {
                "os": {"os_name": "posix", "sys_platform": "linux"},
                "gpu": {"gpu_name": "Tesla T4", "gpu_ready": True},
            }
            prov_a = collect_runtime_provenance(cfg_win_layout, environment=env_win)
            prov_b = collect_runtime_provenance(cfg_linux_layout, environment=env_colab)
            self.assertEqual(
                prov_a["scientific_fingerprint"]["overall_scientific_sha256"],
                prov_b["scientific_fingerprint"]["overall_scientific_sha256"],
            )
            self.assertNotEqual(
                prov_a["runtime_environment"]["gpu"]["gpu_name"],
                prov_b["runtime_environment"]["gpu"]["gpu_name"],
            )

            # Mutating MedicalNet checkpoint changes ONLY medicalnet + overall fingerprint
            cfg_linux_layout.medicalnet_checkpoint.write_bytes(b"modified-weights")
            fp_changed = compute_scientific_fingerprints(cfg_linux_layout)
            self.assertNotEqual(
                fp_changed["overall_scientific_sha256"], fp_a["overall_scientific_sha256"]
            )
            self.assertNotEqual(
                fp_changed["stage_fingerprints"]["medicalnet"],
                fp_a["stage_fingerprints"]["medicalnet"],
            )
            for unaffected in ("synthstrip", "pca_r04", "resample", "zscore_crop"):
                self.assertEqual(
                    fp_changed["stage_fingerprints"][unaffected],
                    fp_a["stage_fingerprints"][unaffected],
                )


class TestMissingAssetsAndInputValidation(unittest.TestCase):
    def test_missing_or_corrupt_checkpoint_and_synthstrip_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _populate_synthetic_repo_and_assets(root)

            # Synthetic SynthStrip script doesn't match official SHA256 -> fails closed
            with self.assertRaisesRegex(RuntimeError, "SynthStrip script SHA256"):
                verify_static_assets(cfg)

            # Real repo SynthStrip + MNI refs, missing MedicalNet checkpoint -> fails closed
            cfg_real_assets = RuntimeConfig(
                **{
                    **cfg.__dict__,
                    "repo_root": REPO_ROOT_DEFAULT,
                    "synthstrip_assets_dir": REPO_ROOT_DEFAULT / "assets" / "public" / "synthstrip",
                    "reference_dir": REPO_ROOT_DEFAULT / "data" / "reference",
                    "reference_image": REPO_ROOT_DEFAULT
                    / "data"
                    / "reference"
                    / "MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz",
                    "reference_mask": REPO_ROOT_DEFAULT
                    / "data"
                    / "reference"
                    / "MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz",
                    "medicalnet_checkpoint": root / "missing_checkpoint.pth",
                }
            )
            with self.assertRaisesRegex(RuntimeError, "MedicalNet checkpoint is missing"):
                verify_static_assets(cfg_real_assets)

            # Wrong MedicalNet checkpoint bytes -> fails SHA256 verification
            bad_ckpt = root / "bad_resnet_18_23dataset.pth"
            bad_ckpt.write_bytes(b"corrupted-checkpoint")
            cfg_bad_ckpt = RuntimeConfig(
                **{**cfg_real_assets.__dict__, "medicalnet_checkpoint": bad_ckpt}
            )
            with self.assertRaisesRegex(RuntimeError, "MedicalNet checkpoint SHA256"):
                verify_static_assets(cfg_bad_ckpt)

            # Verify SynthStrip staging copies verified assets and compat shim cleanly
            base, fs_home = verify_and_prepare_synthstrip_runtime(
                cfg_real_assets, stage_files=True
            )
            self.assertEqual(base, cfg_real_assets.synthstrip_runtime_dir)
            self.assertTrue((fs_home / "mri_synthstrip").is_file())
            self.assertTrue((fs_home / "models" / "synthstrip.1.pt").is_file())
            self.assertTrue((fs_home / "compat" / "sitecustomize.py").is_file())

    def test_missing_input_nifti_and_hash_mismatch_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _populate_synthetic_repo_and_assets(root)
            cfg.input_root.mkdir(parents=True, exist_ok=True)

            # Missing NIfTI file
            row_missing = {
                "image_id": "I999001",
                "nifti_path": r"C:\old\windows\path\I999001\volume.nii.gz",
            }
            with self.assertRaises(FileNotFoundError):
                resolve_portable_candidate_nifti(cfg, row_missing)

            # Valid synthetic NIfTI with Windows-style manifest path resolves portably
            nifti_path = cfg.input_root / "I999001" / "volume.nii.gz"
            real_hash = _write_synthetic_nifti(
                nifti_path, np.ones((8, 8, 8), dtype=np.float32)
            )
            resolved = resolve_portable_candidate_nifti(cfg, row_missing)
            self.assertEqual(resolved, nifti_path.resolve())

            # Source preflight catches SHA256 mismatch
            bad_df = pd.DataFrame(
                [
                    {
                        "image_id": "I999001",
                        "nifti_path": r"C:\old\windows\path\I999001\volume.nii.gz",
                        "output_sha256": "0" * 64,
                        "series_type": "T1w",
                        "mri_protocol_phase": "ADNI3",
                        "acquisition_type": "3D",
                    }
                ]
            )
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                run_portable_source_preflight(bad_df, cfg)

            # Valid hash passes source preflight
            good_df = bad_df.copy()
            good_df["output_sha256"] = real_hash
            metrics = run_portable_source_preflight(good_df, cfg)
            self.assertEqual(metrics, {"total": 1, "hash_ok": 1, "header_ok": 1, "metadata_ok": 1})


class TestLinuxCommandConstruction(unittest.TestCase):
    def test_build_portable_stage_commands_for_posix_colab(self) -> None:
        cfg = RuntimeConfig(
            repo_root=Path("/content/BTL_Neuroscience"),
            input_root=Path("/content/adni_data/input"),
            manifest_root=Path("/content/adni_data/manifests"),
            download_manifest=Path("/content/adni_data/manifests/dl.csv"),
            selected_manifest=Path("/content/adni_data/manifests/sel.csv"),
            conversion_manifest=Path("/content/adni_data/manifests/conv.csv"),
            output_root=Path("/content/adni_data/output"),
            batch_namespace="colab_pilot_v1",
            temp_dir=Path("/tmp/btl_neuroscience"),
            synthstrip_assets_dir=Path("/content/BTL_Neuroscience/assets/public/synthstrip"),
            synthstrip_runtime_dir=Path("/tmp/btl_neuroscience/synthstrip_runtime"),
            reference_dir=Path("/content/BTL_Neuroscience/data/reference"),
            reference_image=Path(
                "/content/BTL_Neuroscience/data/reference/MNI152NLin2009cSym_T1w_expanded_zneg4.nii.gz"
            ),
            reference_mask=Path(
                "/content/BTL_Neuroscience/data/reference/MNI152NLin2009cSym_brain_mask_expanded_zneg4.nii.gz"
            ),
            medicalnet_checkpoint=Path("/content/adni_data/checkpoints/resnet_18_23dataset.pth"),
            device="cuda",
        )
        source = Path("/content/adni_data/input/I100001/volume.nii.gz")
        sample = Path("/content/adni_data/output/colab_pilot_v1/I100001")
        py = "/usr/bin/python3"

        cmd_ss = build_portable_stage_command("synthstrip", cfg, source, sample, python_executable=py)
        self.assertEqual(cmd_ss[0], py)
        self.assertTrue(cmd_ss[1].endswith("run_synthstrip.py"))
        self.assertIn("--input", cmd_ss)
        self.assertIn(str(source), cmd_ss)

        cmd_pca = build_portable_stage_command("pca_r04", cfg, source, sample, python_executable=py)
        self.assertTrue(cmd_pca[1].endswith("pca_geometry.py"))
        self.assertIn("--reference-image", cmd_pca)
        self.assertIn(str(cfg.reference_image), cmd_pca)

        # Resample MUST use native source MRI, never stripped.nii.gz
        cmd_res = build_portable_stage_command("resample", cfg, source, sample, python_executable=py)
        self.assertTrue(cmd_res[1].endswith("resample_mri.py"))
        src_idx = cmd_res.index("--source-image") + 1
        self.assertEqual(cmd_res[src_idx], str(source))
        self.assertNotIn("stripped.nii.gz", " ".join(cmd_res))

        cmd_zc = build_portable_stage_command("zscore_crop", cfg, source, sample, python_executable=py)
        self.assertTrue(cmd_zc[1].endswith("zscore_crop_mri.py"))

        # MedicalNet MUST pass explicit --checkpoint and --device cuda
        cmd_med = build_portable_stage_command("medicalnet", cfg, source, sample, python_executable=py)
        self.assertTrue(cmd_med[1].endswith("run_medicalnet_portable.py"))
        self.assertEqual(cmd_med[cmd_med.index("--checkpoint") + 1], str(cfg.medicalnet_checkpoint))
        self.assertEqual(cmd_med[cmd_med.index("--device") + 1], "cuda")


class TestResumeCheckpointsAndLocking(unittest.TestCase):
    def _fake_stage_writer(self, stage_name: str, _cfg: RuntimeConfig, _src: Path, sample_root: Path) -> None:
        for rel in STAGE_ARTIFACTS[stage_name]:
            p = sample_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".json"):
                p.write_text(
                    json.dumps({"status": "PASS", "stage": stage_name}) + "\n",
                    encoding="utf-8",
                )
            else:
                p.write_bytes(f"artifact-{stage_name}-{rel}".encode("utf-8"))

    def test_cross_platform_batch_lock_blocks_concurrent_holder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / ".colab_batch_v1.lock"
            with acquire_batch_lock(lock_path):
                with self.assertRaisesRegex(RuntimeError, "already holds the lock"):
                    with acquire_batch_lock(lock_path):
                        pass
            # Re-acquiring after release succeeds
            with acquire_batch_lock(lock_path):
                self.assertTrue(lock_path.is_file())

    def test_resume_skips_completed_and_blocks_fingerprint_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _populate_synthetic_repo_and_assets(root)

            # Build 2 synthetic candidates + manifests
            c1_path = cfg.input_root / "I100001" / "volume.nii.gz"
            c2_path = cfg.input_root / "I100002" / "volume.nii.gz"
            h1 = _write_synthetic_nifti(c1_path, np.ones((8, 8, 8), dtype=np.float32))
            h2 = _write_synthetic_nifti(c2_path, np.ones((8, 8, 8), dtype=np.float32) * 2.0)
            dl, sel, conv = _write_manifests(
                cfg.manifest_root,
                [
                    {
                        "image_id": "I100001",
                        "subject_id": "SYNTH_S01",
                        "nifti_path": r"D:\ADNI\I100001\volume.nii.gz",
                        "output_sha256": h1,
                    },
                    {
                        "image_id": "I100002",
                        "subject_id": "SYNTH_S02",
                        "nifti_path": "/content/adni_data/input/I100002/volume.nii.gz",
                        "output_sha256": h2,
                    },
                ],
            )
            cfg = RuntimeConfig(
                **{
                    **cfg.__dict__,
                    "download_manifest": dl,
                    "selected_manifest": sel,
                    "conversion_manifest": conv,
                }
            )

            candidates, manifest_summary = load_manifest_candidates(cfg, require_full_cohort=False)
            self.assertEqual(manifest_summary["eligible_candidates"], 2)

            pilot_df = select_pilot_candidate(candidates, candidate_sha256=h1)
            self.assertEqual(len(pilot_df), 1)
            self.assertEqual(pilot_df.iloc[0]["image_id"], "I100001")

            sci_hashes = compute_scientific_fingerprints(cfg)["stage_fingerprints"]
            sample_root = cfg.batch_root / "I100001"

            # Simulate disconnect after first 2 stages
            executed_first: list[str] = []

            def fail_at_resample(stage_name: str, c: RuntimeConfig, src: Path, out: Path) -> None:
                executed_first.append(stage_name)
                if stage_name == "resample":
                    raise RuntimeError("Simulated Colab disconnect")
                self._fake_stage_writer(stage_name, c, src, out)

            with self.assertRaisesRegex(RuntimeError, "Simulated Colab disconnect"):
                execute_portable_candidate(
                    config=cfg,
                    source_path=c1_path,
                    sample_root=sample_root,
                    expected_source_hash=h1,
                    scientific_stage_hashes=sci_hashes,
                    stage_runner=fail_at_resample,
                    stage_validator=lambda *_: None,
                )
            self.assertEqual(executed_first, ["synthstrip", "pca_r04", "resample"])

            # Resume should start cleanly at resample and finish all remaining stages
            resumed_stages: list[str] = []

            def complete_remaining(stage_name: str, c: RuntimeConfig, src: Path, out: Path) -> None:
                resumed_stages.append(stage_name)
                self._fake_stage_writer(stage_name, c, src, out)

            state = execute_portable_candidate(
                config=cfg,
                source_path=c1_path,
                sample_root=sample_root,
                expected_source_hash=h1,
                scientific_stage_hashes=sci_hashes,
                stage_runner=complete_remaining,
                stage_validator=lambda *_: None,
            )
            self.assertEqual(state, "COMPLETE_VERIFIED")
            self.assertEqual(resumed_stages, ["resample", "zscore_crop", "medicalnet"])

            # Re-running COMPLETE_VERIFIED skips all stages
            rerun_calls: list[str] = []
            state_again = execute_portable_candidate(
                config=cfg,
                source_path=c1_path,
                sample_root=sample_root,
                expected_source_hash=h1,
                scientific_stage_hashes=sci_hashes,
                stage_runner=lambda st, *_: rerun_calls.append(st),
                stage_validator=lambda *_: None,
            )
            self.assertEqual(state_again, "COMPLETE_VERIFIED")
            self.assertEqual(rerun_calls, [])

            # Different scientific fingerprint MUST NOT overwrite; must fail closed as INCOMPLETE_BLOCKED
            altered_hashes = dict(sci_hashes)
            altered_hashes["medicalnet"] = "f" * 64
            decision = inspect_stage_resume_state(sample_root, h1, altered_hashes)
            self.assertEqual(decision["state"], "INCOMPLETE_BLOCKED")
            with self.assertRaisesRegex(RuntimeError, "incomplete or unsafe"):
                execute_portable_candidate(
                    config=cfg,
                    source_path=c1_path,
                    sample_root=sample_root,
                    expected_source_hash=h1,
                    scientific_stage_hashes=altered_hashes,
                    stage_runner=complete_remaining,
                    stage_validator=lambda *_: None,
                )

            # Full execute_portable_run writes provenance outside subject directories
            # and skips I100001 while completing I100002
            run_stages: list[tuple[str, str]] = []

            def run_writer(stage_name: str, c: RuntimeConfig, src: Path, out: Path) -> None:
                run_stages.append((out.name, stage_name))
                self._fake_stage_writer(stage_name, c, src, out)

            with mock.patch(
                "scripts.portable_pipeline.verify_static_assets",
                return_value={"mocked": "ok"},
            ):
                summary = execute_portable_run(
                    cfg,
                    candidates,
                    stage_runner=run_writer,
                    stage_validator=lambda *_: None,
                    check_gpu=False,
                )
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["completed"], 2)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(
                run_stages,
                [("I100002", s) for s in STAGE_ORDER],
            )
            prov_file = cfg.provenance_dir / f"{cfg.batch_namespace}_runtime_provenance.json"
            self.assertTrue(prov_file.is_file())
            prov_payload = json.loads(prov_file.read_text(encoding="utf-8"))
            self.assertEqual(
                prov_payload["scientific_fingerprint"]["stage_fingerprints"],
                sci_hashes,
            )


class TestReferenceComparisonMetrics(unittest.TestCase):
    def test_compare_masks_volumes_and_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask_ref = np.zeros((10, 10, 10), dtype=np.uint8)
            mask_ref[2:8, 2:8, 2:8] = 1
            mask_cand = mask_ref.copy()
            mask_cand[2, 2, 2] = 0

            p_m_ref = root / "mask_ref.nii.gz"
            p_m_cand = root / "mask_cand.nii.gz"
            _write_synthetic_nifti(p_m_ref, mask_ref)
            _write_synthetic_nifti(p_m_cand, mask_cand)

            mask_res = compare_binary_masks(p_m_cand, p_m_ref)
            self.assertEqual(mask_res["disagreement_voxels"], 1)
            self.assertTrue(mask_res["affine_match"])
            self.assertGreater(mask_res["dice"], 0.995)

            vol_ref = np.linspace(-1.0, 2.0, 1000, dtype=np.float32).reshape(10, 10, 10)
            vol_cand = (vol_ref + np.float32(1e-4)).astype(np.float32)
            p_v_ref = root / "vol_ref.nii.gz"
            p_v_cand = root / "vol_cand.nii.gz"
            _write_synthetic_nifti(p_v_ref, vol_ref)
            _write_synthetic_nifti(p_v_cand, vol_cand)

            vol_res = compare_float_volumes(p_v_cand, p_v_ref)
            self.assertTrue(vol_res["all_finite"])
            self.assertAlmostEqual(vol_res["max_abs_difference"], 1e-4, places=5)
            self.assertLess(vol_res["relative_l2_difference"], 1e-3)

            rng = np.random.default_rng(42)
            emb_ref = rng.standard_normal(512).astype(np.float32)
            emb_cand = (emb_ref + np.float32(1e-5)).astype(np.float32)
            p_e_ref = root / "emb_ref.npy"
            p_e_cand = root / "emb_cand.npy"
            np.save(p_e_ref, emb_ref)
            np.save(p_e_cand, emb_cand)

            emb_res = compare_embeddings(p_e_cand, p_e_ref)
            self.assertEqual(emb_res["shape"], [512])
            self.assertGreater(emb_res["cosine_similarity_float64"], 0.999999)


class TestCohort147Enforcement(unittest.TestCase):
    def _build_150_manifest_cohort(self, root: Path) -> tuple[RuntimeConfig, list[dict[str, str]]]:
        cfg = _populate_synthetic_repo_and_assets(root)
        rows: list[dict[str, str]] = []
        for idx in range(150):
            img_id = f"I{200000 + idx}"
            subj_id = f"SYNTH_SUBJ_{idx:03d}"
            sha = hashlib.sha256(f"synthetic-mri-{idx}".encode("utf-8")).hexdigest()
            rule = (
                "PENDING TEAM APPROVAL - manual review"
                if idx == 149
                else APPROVED_RULE
            )
            rows.append(
                {
                    "image_id": img_id,
                    "subject_id": subj_id,
                    "nifti_path": f"/virtual/input/{img_id}/volume.nii.gz",
                    "output_sha256": sha,
                    "selection_rule_status": rule,
                }
            )
        dl, sel, conv = _write_manifests(cfg.manifest_root, rows)
        cfg = RuntimeConfig(
            **{
                **cfg.__dict__,
                "download_manifest": dl,
                "selected_manifest": sel,
                "conversion_manifest": conv,
            }
        )
        return cfg, rows

    def test_exact_147_cohort_requires_two_unique_approved_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_base, rows = self._build_150_manifest_cohort(root)
            excl_0 = rows[0]["output_sha256"]
            excl_1 = rows[1]["output_sha256"]
            excl_2 = rows[2]["output_sha256"]
            pending_hash = rows[149]["output_sha256"]

            # 1. Correct 2 exclusions -> exactly 147 candidates (pending excluded too)
            cfg_ok = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, excl_1)}
            )
            cands, summary = load_manifest_candidates(cfg_ok)  # default require_full_cohort=True
            self.assertEqual(len(cands), 147)
            self.assertEqual(summary["manifest_total"], 150)
            self.assertEqual(summary["approved_count"], 149)
            self.assertEqual(summary["pending_approval_count"], 1)
            self.assertEqual(summary["excluded_hash_count"], 2)
            self.assertEqual(summary["eligible_candidates"], 147)
            self.assertNotIn(pending_hash, set(cands["output_sha256"].str.lower()))
            self.assertNotIn(excl_0, set(cands["output_sha256"].str.lower()))
            self.assertNotIn(excl_1, set(cands["output_sha256"].str.lower()))

            # Pilot selects exactly 1 candidate without altering 147-cohort cardinality
            pilot_one = select_pilot_candidate(cands, candidate_sha256=rows[10]["output_sha256"])
            self.assertEqual(len(pilot_one), 1)
            self.assertEqual(len(cands), 147)

            # 2. Missing exclusions (0) -> blocked by default
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_base)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 3. One exclusion -> blocked
            cfg_one = RuntimeConfig(**{**cfg_base.__dict__, "excluded_source_hashes": (excl_0,)})
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_one)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 4. Three exclusions -> blocked
            cfg_three = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, excl_1, excl_2)}
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_three)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 5. Duplicate exclusions -> blocked
            cfg_dup = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, excl_0)}
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_dup)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 6. Unknown hash -> blocked
            cfg_unknown = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, "a" * 64)}
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_unknown)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 7. Malformed hash -> blocked
            cfg_malformed = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, "not-a-sha256")}
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_malformed)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 8. Exclusion matching pending row -> blocked
            cfg_pending_excl = RuntimeConfig(
                **{**cfg_base.__dict__, "excluded_source_hashes": (excl_0, pending_hash)}
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_pending_excl)
            self.assertEqual(ctx.exception.code, "COHORT_EXCLUSIONS_INVALID")

            # 9. BTL_EXCLUDED_SOURCE_HASHES env var resolution
            cfg_env = load_runtime_config(
                env={"BTL_EXCLUDED_SOURCE_HASHES": f"{excl_0},{excl_1}"},
                overrides={"output_root": str(root / "out")},
            )
            self.assertEqual(cfg_env.excluded_source_hashes, (excl_0, excl_1))

    def test_duplicate_image_subject_or_hash_rejected_in_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_base, rows = self._build_150_manifest_cohort(root)
            excl_0, excl_1 = rows[0]["output_sha256"], rows[1]["output_sha256"]

            # Duplicate subject_id
            dup_subj_rows = [dict(r) for r in rows]
            dup_subj_rows[5]["subject_id"] = dup_subj_rows[4]["subject_id"]
            dl, sel, conv = _write_manifests(root / "dup_subj", dup_subj_rows)
            cfg_dup_subj = RuntimeConfig(
                **{
                    **cfg_base.__dict__,
                    "download_manifest": dl,
                    "selected_manifest": sel,
                    "conversion_manifest": conv,
                    "excluded_source_hashes": (excl_0, excl_1),
                }
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_dup_subj)
            self.assertEqual(ctx.exception.code, "MANIFEST_DUPLICATE_SUBJECT")

            # Duplicate output_sha256
            dup_hash_rows = [dict(r) for r in rows]
            dup_hash_rows[6]["output_sha256"] = dup_hash_rows[5]["output_sha256"]
            dl2, sel2, conv2 = _write_manifests(root / "dup_hash", dup_hash_rows)
            cfg_dup_hash = RuntimeConfig(
                **{
                    **cfg_base.__dict__,
                    "download_manifest": dl2,
                    "selected_manifest": sel2,
                    "conversion_manifest": conv2,
                    "excluded_source_hashes": (excl_0, excl_1),
                }
            )
            with self.assertRaises(PortablePipelineError) as ctx:
                load_manifest_candidates(cfg_dup_hash)
            self.assertEqual(ctx.exception.code, "MANIFEST_DUPLICATE_HASH")


class TestSanitizedCliDiagnostics(unittest.TestCase):
    def test_safe_diagnostics_preserve_reason_and_redact_sensitive_values(self) -> None:
        raw_secret = (
            "Failed for subject 002_S_1234 image I1508611 hash "
            + ("a" * 64)
            + r" at C:\Users\Private\ADNI\I1508611\volume.nii.gz and "
            "/content/private/adni/file.nii.gz token=ghp_1234567890abcdefghij123456"
        )
        redacted = redact_sensitive_text(raw_secret)
        self.assertNotIn("002_S_1234", redacted)
        self.assertNotIn("I1508611", redacted)
        self.assertNotIn("a" * 64, redacted)
        self.assertNotIn(r"C:\Users\Private", redacted)
        self.assertNotIn("/content/private/adni", redacted)
        self.assertNotIn("ghp_1234567890", redacted)
        self.assertIn("<REDACTED_SUBJECT>", redacted)
        self.assertIn("<REDACTED_SHA256>", redacted)
        self.assertIn("<REDACTED_PATH>", redacted)

        # Structured error keeps exact code and actionable reason
        err = PortablePipelineError("GPU_UNAVAILABLE", "CUDA GPU is required for SynthStrip.")
        formatted = format_safe_cli_error(err)
        self.assertIn("[GPU_UNAVAILABLE]", formatted)
        self.assertIn("CUDA GPU is required", formatted)

        # Unexpected exception produces generic safe diagnostic without leaking raw message
        unexp = KeyError("secret_participant_002_S_9999")
        formatted_unexp = format_safe_cli_error(unexp)
        self.assertIn("[UNEXPECTED_ERROR]", formatted_unexp)
        self.assertNotIn("002_S_9999", formatted_unexp)
        self.assertNotIn("secret_participant", formatted_unexp)


class TestReferenceEquivalenceGating(unittest.TestCase):
    def _sample_metrics(self) -> dict[str, dict[str, object]]:
        return {
            "synthstrip_mask": {
                "dice": 0.9999,
                "disagreement_voxels": 10,
                "disagreement_fraction": 1e-6,
                "affine_match": True,
            },
            "preprocessed_volume": {
                "max_abs_difference": 0.01,
                "mean_abs_difference": 0.0005,
                "relative_l2_difference": 0.002,
                "affine_match": True,
            },
            "medicalnet_embedding": {
                "cosine_similarity_float64": 0.99999,
                "max_abs_difference": 0.0001,
                "mean_abs_difference": 0.00002,
                "relative_l2_difference": 0.00005,
            },
        }

    def test_evaluate_thresholds_pass_fail_missing_and_unsupported(self) -> None:
        metrics = self._sample_metrics()
        thresholds = {
            "synthstrip_mask": {"min_dice": 0.999, "require_affine_match": True},
            "preprocessed_volume": {"max_relative_l2_difference": 0.01},
            "medicalnet_embedding": {"min_cosine_similarity_float64": 0.9999},
        }
        # Within thresholds -> PASS
        res_pass = evaluate_reference_thresholds(metrics, thresholds)
        self.assertEqual(res_pass["status"], "PASS")
        self.assertEqual(res_pass["violations"], [])

        # Violating threshold -> FAIL
        bad_metrics = json.loads(json.dumps(metrics))
        bad_metrics["medicalnet_embedding"]["cosine_similarity_float64"] = 0.95
        res_fail = evaluate_reference_thresholds(bad_metrics, thresholds)
        self.assertEqual(res_fail["status"], "FAIL")
        self.assertEqual(len(res_fail["violations"]), 1)

        # Missing required metric -> FAIL
        incomplete_metrics = dict(metrics)
        del incomplete_metrics["medicalnet_embedding"]
        res_missing = evaluate_reference_thresholds(incomplete_metrics, thresholds)
        self.assertEqual(res_missing["status"], "FAIL")
        self.assertIn("medicalnet_embedding", res_missing["missing_metrics"])

        # Missing thresholds (None / empty) -> NOT_EVALUATED (never PASS)
        res_no_thresh = evaluate_reference_thresholds(metrics, None)
        self.assertEqual(res_no_thresh["status"], "NOT_EVALUATED")

        # Unsupported threshold key -> NOT_EVALUATED (never PASS)
        bad_thresh = {"medicalnet_embedding": {"invented_metric": 0.5}}
        res_unsup = evaluate_reference_thresholds(metrics, bad_thresh)
        self.assertEqual(res_unsup["status"], "NOT_EVALUATED")
        self.assertIn("medicalnet_embedding.invented_metric", res_unsup["unsupported_thresholds"])

    def test_validate_and_compare_subject_status_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _populate_synthetic_repo_and_assets(root)
            sample = root / "sample"
            ref = root / "ref"
            src = root / "src.nii.gz"
            src_hash = _write_synthetic_nifti(src, np.ones((8, 8, 8), dtype=np.float32))

            # Write matching synthetic embedding + mask in sample and ref
            for d in (sample, ref):
                _write_synthetic_nifti(
                    d / "synthstrip" / "brain_mask.nii.gz",
                    np.ones((8, 8, 8), dtype=np.uint8),
                )
                (d / "medicalnet").mkdir(parents=True, exist_ok=True)
                np.save(d / "medicalnet" / "embedding.npy", np.ones(512, dtype=np.float32))

            sci = compute_scientific_fingerprints(cfg)
            fake_resume_ok = {"state": "COMPLETE_VERIFIED", "resume_stage": None}

            with mock.patch(
                "scripts.validation.compare_reference_outputs.inspect_stage_resume_state",
                return_value=fake_resume_ok,
            ), mock.patch(
                "scripts.validation.compare_reference_outputs.validate_portable_stage_outputs",
                return_value=None,
            ):
                # 1. Reference NOT requested -> internal PASS, overall PASS, not claiming equivalence
                r_not_req = validate_and_compare_subject(
                    config=cfg,
                    source_path=src,
                    sample_root=sample,
                    expected_source_hash=src_hash,
                    reference_root=None,
                    require_reference_comparison=False,
                )
                self.assertEqual(r_not_req["internal_stage_validation"]["status"], "PASS")
                self.assertEqual(r_not_req["reference_equivalence"]["status"], "NOT_REQUESTED")
                self.assertIsNone(r_not_req["scientifically_equivalent_to_reference"])
                self.assertEqual(r_not_req["status"], "PASS")

                # 2. Reference REQUIRED but omitted -> NOT_EVALUATED (not PASS)
                r_req_missing = validate_and_compare_subject(
                    config=cfg,
                    source_path=src,
                    sample_root=sample,
                    expected_source_hash=src_hash,
                    reference_root=None,
                    require_reference_comparison=True,
                )
                self.assertEqual(r_req_missing["reference_equivalence"]["status"], "NOT_EVALUATED")
                self.assertEqual(r_req_missing["status"], "NOT_EVALUATED")

                # 3. Reference provided WITHOUT thresholds -> NOT_EVALUATED (not PASS)
                r_no_t = validate_and_compare_subject(
                    config=cfg,
                    source_path=src,
                    sample_root=sample,
                    expected_source_hash=src_hash,
                    reference_root=ref,
                    equivalence_thresholds=None,
                )
                self.assertEqual(r_no_t["internal_stage_validation"]["status"], "PASS")
                self.assertEqual(r_no_t["reference_equivalence"]["status"], "NOT_EVALUATED")
                self.assertEqual(r_no_t["status"], "NOT_EVALUATED")

                # 4. Reference provided WITH passing explicit thresholds -> PASS
                explicit_t = {
                    "synthstrip_mask": {"min_dice": 0.99, "require_affine_match": True},
                    "medicalnet_embedding": {"min_cosine_similarity_float64": 0.9999},
                }
                r_pass = validate_and_compare_subject(
                    config=cfg,
                    source_path=src,
                    sample_root=sample,
                    expected_source_hash=src_hash,
                    reference_root=ref,
                    equivalence_thresholds=explicit_t,
                )
                self.assertEqual(r_pass["reference_equivalence"]["status"], "PASS")
                self.assertTrue(r_pass["scientifically_equivalent_to_reference"])
                self.assertEqual(r_pass["status"], "PASS")

                # 5. Reference provided WITH failing metric -> FAIL
                np.save(sample / "medicalnet" / "embedding.npy", -np.ones(512, dtype=np.float32))
                r_fail = validate_and_compare_subject(
                    config=cfg,
                    source_path=src,
                    sample_root=sample,
                    expected_source_hash=src_hash,
                    reference_root=ref,
                    equivalence_thresholds=explicit_t,
                )
                self.assertEqual(r_fail["reference_equivalence"]["status"], "FAIL")
                self.assertFalse(r_fail["scientifically_equivalent_to_reference"])
                self.assertEqual(r_fail["status"], "FAIL")


class TestColabStorageDepsAndPilotGate(unittest.TestCase):
    def test_storage_policy_distinguishes_ephemeral_persistent_and_drivefs(self) -> None:
        self.assertTrue(is_ephemeral_colab_path("/content/adni_data/output"))
        self.assertTrue(is_ephemeral_colab_path("/tmp/output"))
        self.assertFalse(is_ephemeral_colab_path("/content/drive/MyDrive/adni_out"))
        self.assertTrue(is_drivefs_path("/content/drive/MyDrive/adni_out"))

        # Unconfigured OUTPUT_ROOT blocked
        with self.assertRaises(ValueError):
            validate_colab_storage_policy(None, mode="pilot")

        # Ephemeral pilot blocked without explicit opt-in, allowed with opt-in
        with self.assertRaisesRegex(RuntimeError, "Ephemeral Colab storage"):
            validate_colab_storage_policy(
                "/content/adni_data/output", mode="pilot", allow_ephemeral_pilot=False
            )
        ephem_ok = validate_colab_storage_policy(
            "/content/adni_data/output", mode="pilot", allow_ephemeral_pilot=True
        )
        self.assertTrue(ephem_ok["ephemeral"])

        # Ephemeral batch ALWAYS blocked
        with self.assertRaisesRegex(RuntimeError, "cannot target ephemeral"):
            validate_colab_storage_policy(
                "/content/adni_data/output",
                mode="batch",
                persistent_storage_acknowledged=True,
            )

        # Persistent batch requires explicit acknowledgment
        with self.assertRaisesRegex(RuntimeError, "persistent-storage acknowledgment"):
            validate_colab_storage_policy(
                "/mnt/persistent/output",
                mode="batch",
                persistent_storage_acknowledged=False,
            )

        # DriveFS emits unvalidated warning and marks drivefs_validated=False
        drive_info = validate_colab_storage_policy(
            "/content/drive/MyDrive/adni_out",
            mode="batch",
            persistent_storage_acknowledged=True,
        )
        self.assertTrue(drive_info["drivefs"])
        self.assertFalse(drive_info["drivefs_validated"])
        self.assertTrue(any("NOT yet validated" in w for w in drive_info["warnings"]))

    def test_colab_dependency_version_specifier_validation(self) -> None:
        req_file = REPO_ROOT_DEFAULT / "configs" / "requirements_colab.txt"

        # Compatible preinstalled versions
        ok = check_colab_requirements(
            req_file,
            installed_versions={"nibabel": "5.5.0", "surfa": "0.6.3", "xxhash": "4.1.0"},
        )
        self.assertTrue(ok["all_satisfied"])
        self.assertEqual(ok["to_install"], [])

        # Incompatible preinstalled versions (e.g., wrong nibabel & wrong surfa)
        bad = check_colab_requirements(
            req_file,
            installed_versions={"nibabel": "4.0.2", "surfa": "0.6.2", "xxhash": "3.0.0"},
        )
        self.assertFalse(bad["all_satisfied"])
        self.assertEqual(len(bad["incompatible"]), 3)
        self.assertEqual(len(bad["to_install"]), 3)

        # Missing packages
        miss = check_colab_requirements(
            req_file,
            installed_versions={"nibabel": "5.3.0", "surfa": None, "xxhash": None},
        )
        self.assertFalse(miss["all_satisfied"])
        self.assertEqual(len(miss["compatible"]), 1)
        self.assertEqual(len(miss["missing"]), 2)
        self.assertIn("surfa==0.6.3", miss["to_install"])

    def test_pilot_validation_gate_blocks_missing_failed_stale_mismatched_and_passes_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _populate_synthetic_repo_and_assets(root)
            sci = compute_scientific_fingerprints(cfg)
            src_hash = "b" * 64
            report_path = pilot_validation_report_path(cfg, "colab_pilot_v1")

            # 1. Missing report -> blocked
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256=src_hash,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_MISSING")

            base_report = {
                "schema_version": PILOT_VALIDATION_SCHEMA,
                "batch_namespace": "colab_pilot_v1",
                "source_sha256": src_hash,
                "status": "PASS",
                "internal_stage_validation": {
                    "status": "PASS",
                    "checkpoint_state": "COMPLETE_VERIFIED",
                    "checkpoint_verified": True,
                    "stage_validation": {s: "PASS" for s in STAGE_ORDER},
                    "stage_errors": {},
                },
                "reference_equivalence": {
                    "requested": False,
                    "required": False,
                    "status": "NOT_REQUESTED",
                },
                "scientific_fingerprint": sci["overall_scientific_sha256"],
                "stage_fingerprints": sci["stage_fingerprints"],
            }

            # 2. Valid report -> PASS
            write_pilot_validation_report(report_path, base_report)
            verified = verify_pilot_validation_gate(
                report_path=report_path,
                config=cfg,
                expected_pilot_namespace="colab_pilot_v1",
                expected_source_sha256=src_hash,
                eligible_source_hashes={src_hash},
                require_reference_comparison=False,
            )
            self.assertEqual(verified["status"], "PASS")

            # 3. Required reference comparison not passed -> blocked
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256=src_hash,
                    require_reference_comparison=True,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_REFERENCE_REQUIRED")

            # 4. Failed report -> blocked
            failed_report = json.loads(json.dumps(base_report))
            failed_report["status"] = "FAIL"
            failed_report["internal_stage_validation"]["status"] = "FAIL"
            write_pilot_validation_report(report_path, failed_report)
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256=src_hash,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_FAILED")

            # 5. NOT_EVALUATED reference comparison -> blocked
            not_eval_report = json.loads(json.dumps(base_report))
            not_eval_report["status"] = "NOT_EVALUATED"
            not_eval_report["reference_equivalence"] = {
                "requested": True,
                "required": False,
                "status": "NOT_EVALUATED",
            }
            write_pilot_validation_report(report_path, not_eval_report)
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256=src_hash,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_NOT_EVALUATED")

            # 6. Stale report (fingerprint mismatch) -> blocked
            stale_report = json.loads(json.dumps(base_report))
            stale_report["scientific_fingerprint"] = "0" * 64
            write_pilot_validation_report(report_path, stale_report)
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256=src_hash,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_STALE")

            # 7. Mismatched namespace / pilot MRI -> blocked
            write_pilot_validation_report(report_path, base_report)
            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v2",
                    expected_source_sha256=src_hash,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_NAMESPACE_MISMATCH")

            with self.assertRaises(PortablePipelineError) as ctx:
                verify_pilot_validation_gate(
                    report_path=report_path,
                    config=cfg,
                    expected_pilot_namespace="colab_pilot_v1",
                    expected_source_sha256="c" * 64,
                )
            self.assertEqual(ctx.exception.code, "PILOT_GATE_PILOT_MISMATCH")

            # 8. Persisted pilot selection state round-trip
            save_pilot_selection_state(
                cfg,
                source_sha256=src_hash,
                candidate_index=0,
                pilot_namespace="colab_pilot_v1",
                scientific_fingerprint=sci["overall_scientific_sha256"],
            )
            loaded_state = load_pilot_selection_state(cfg, pilot_namespace="colab_pilot_v1")
            self.assertEqual(loaded_state["source_sha256"], src_hash)


class TestColabNotebookStructureAndSafety(unittest.TestCase):
    def test_colab_notebook_has_all_required_cells_and_guards(self) -> None:
        nb_path = REPO_ROOT_DEFAULT / "notebooks" / "colab_mri_pipeline.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 8)
        code_source = "\n".join("".join(c.get("source", [])) for c in code_cells)

        # Required safety invariants across executable code cells
        self.assertIn("check_colab_requirements", "".join(code_cells[2]["source"]))
        self.assertIn("OUTPUT_ROOT = None", "".join(code_cells[3]["source"]))
        self.assertIn("ALLOW_EPHEMERAL_PILOT_OUTPUT = False", "".join(code_cells[3]["source"]))
        self.assertIn("CONFIRM_PERSISTENT_BATCH_STORAGE = False", "".join(code_cells[3]["source"]))
        self.assertIn("validate_colab_storage_policy", "".join(code_cells[3]["source"]))
        self.assertIn("write_pilot_validation_report", "".join(code_cells[6]["source"]))
        self.assertIn("RUN_FULL_BATCH = False", "".join(code_cells[7]["source"]))
        self.assertIn("verify_pilot_validation_gate", "".join(code_cells[7]["source"]))

        # Forbidden shortcuts / leaks
        self.assertNotIn("drive.mount", code_source)
        self.assertNotIn("pip install -U", code_source)
        self.assertNotIn("pip install --upgrade", code_source)
        self.assertNotIn("git reset --hard", code_source)
        self.assertNotIn("--allow-non-full-cohort-dev", code_source)
        self.assertNotIn("EXCLUDED_SOURCE_HASHES = []", code_source)
        # Ensure no hardcoded 64-hex SHA256 hashes appear in notebook code cells
        self.assertIsNone(
            __import__("re").search(r"\b[0-9a-fA-F]{64}\b", code_source)
        )

        # Ensure notebook outputs are stripped clean
        for c in code_cells:
            self.assertEqual(c.get("outputs", []), [])


if __name__ == "__main__":
    unittest.main()
