# Portable MRI Pipeline Guide (Windows & Google Colab GPU)

Tài liệu này mô tả kiến trúc portable cho pipeline tiền xử lý MRI ADNI3 và trích xuất đặc trưng MedicalNet của `BTL_Neuroscience`, dùng **một bộ mã nguồn xử lý duy nhất** trên cả Windows laptop và Google Colab GPU (Linux).

## 1. Kiến trúc tách cấu hình, cohort 147 MRI & bảo toàn checkpoint

| Lớp | Tệp | Nguyên tắc |
|---|---|---|
| **Scientific configuration** | [`configs/preprocessing_config.json`](../configs/preprocessing_config.json) | Khóa bất biến toàn bộ thông số khoa học (SynthStrip `--gpu` FP32, PCA/R04 không reflection, linear/nearest resampling, mask-only Z-score `ddof=0` float64→float32, Fixed Crop v2 `(14,12,0)→(179,217,175)` shape `(165,205,175)`, MedicalNet 3D ResNet-18 512D FP32 strict/frozen/eval). |
| **Runtime configuration & storage policy** | [`scripts/runtime_config.py`](../scripts/runtime_config.py), [`configs/runtime_config.windows.example.json`](../configs/runtime_config.windows.example.json), [`configs/runtime_config.colab.example.json`](../configs/runtime_config.colab.example.json) | Chứa các đường dẫn phụ thuộc môi trường qua JSON (`--runtime-config`) hoặc biến môi trường `BTL_*` (bao gồm `BTL_EXCLUDED_SOURCE_HASHES`). Phân biệt rõ lưu trữ tạm `/content` với lưu trữ bền vững cho batch. |
| **Fingerprint & Provenance** | [`scripts/provenance.py`](../scripts/provenance.py) | Tách riêng **scientific fingerprint** (chỉ hash config khoa học + mã nguồn + nội dung tài nguyên theo tên logic, độc lập đường dẫn tuyệt đối) và **runtime provenance** (OS, Python, PyTorch, CUDA/cuDNN, GPU, phiên bản gói). |
| **Shared pipeline & Linux/Windows adapter** | [`scripts/portable_pipeline.py`](../scripts/portable_pipeline.py), [`scripts/run_portable_pipeline.py`](../scripts/run_portable_pipeline.py), [`scripts/feature_extraction/run_medicalnet_portable.py`](../scripts/feature_extraction/run_medicalnet_portable.py) | Gọi trực tiếp các stage gốc đã kiểm chứng mà không sửa 11 file khóa fingerprint của `batch_v1`. Mặc định cưỡng chế **fail-closed đúng 147 ứng viên** (150 bản ghi khớp 1-1, 149 approved, 1 pending approval, đúng **2** mã SHA-256 nguồn của 2 ca Windows pilot lịch sử) và xuất mã lỗi CLI đã khử thông tin nhạy cảm. |
| **Validation & Cross-GPU comparator** | [`scripts/validation/compare_reference_outputs.py`](../scripts/validation/compare_reference_outputs.py) | Tách biệt `internal_stage_validation` và `reference_equivalence`, không tự bịa ngưỡng số học cross-GPU (trả về `NOT_EVALUATED` nếu chưa có ngưỡng được phê duyệt), và cung cấp cổng `verify_pilot_validation_gate()` cho Cell 8. |

## 2. Yêu cầu bắt buộc về cohort 147 MRI

Ba manifest nguồn chứa 150 bản ghi khớp 1-1 (149 approved, 1 `PENDING TEAM APPROVAL`), trong đó có 2 ca Windows pilot lịch sử. Để giữ đúng tập **147 ứng viên** giống Windows trên Colab:

- Người dùng **bắt buộc** cung cấp đúng **2** mã SHA-256 NIfTI gốc (`output_sha256` trong conversion manifest / `source_image_sha256` trong provenance pilot) qua:
  - Biến môi trường `BTL_EXCLUDED_SOURCE_HASHES="<sha256_1>,<sha256_2>"`, **hoặc**
  - File cấu hình runtime riêng tư nằm ngoài Git (`excluded_source_hashes`).
- Không hardcode 2 mã hash này vào mã nguồn, notebook hay Git; không in ra log.
- Thiếu, thừa, trùng, sai định dạng, hoặc không khớp đúng 2 bản ghi approved riêng biệt sẽ làm `--preflight`, `--pilot` và `--execute-batch` **dừng fail-closed ngay lập tức**.

## 3. Quy trình chạy trên Google Colab GPU

1. Mở [`notebooks/colab_mri_pipeline.ipynb`](../notebooks/colab_mri_pipeline.ipynb) trong Google Colab với runtime **GPU** (`Runtime -> Change runtime type -> GPU`).
2. Chạy lần lượt **Cell 1 → Cell 5**:
   - **Cell 1:** Clone/pull repo vào `/content/BTL_Neuroscience` (không reset thay đổi cục bộ).
   - **Cell 2:** Kiểm tra Python, PyTorch, CUDA và VRAM. Dừng ngay nếu không có GPU phù hợp (không tự động fallback CPU).
   - **Cell 3:** Kiểm tra phiên bản gói có sẵn theo đúng ràng buộc trong [`configs/requirements_colab.txt`](../configs/requirements_colab.txt) (`nibabel>=5.2.0,<6.0`, `surfa==0.6.3`, `xxhash>=3.4.0,<5.0`), bảo toàn `torch`/CUDA/`numpy`/`scipy`/`pandas`/`Pillow`, chỉ cài gói thiếu hoặc sai phiên bản, và kiểm tra extension đã biên dịch của `surfa`.
   - **Cell 4:** Khai báo tường minh `INPUT_ROOT`, `MANIFEST_ROOT`, `MEDICALNET_CHECKPOINT`, `OUTPUT_ROOT` (không mặc định ngầm `/content`), khai báo lưu trữ tạm/bền vững và nguồn 2 mã hash loại trừ riêng tư. Không tự mount Google Drive.
   - **Cell 5:** Chạy `--preflight` read-only kiểm tra toàn bộ cohort 147 MRI, hash MRI/checkpoint, GPU, an toàn `output_root`, trạng thái resume và scientific fingerprint.
3. Chạy **Cell 6 (Pilot 1 MRI)** vào `colab_pilot_v1` (mọi cell đều đọc lại cấu hình từ đĩa nên chạy lại độc lập an toàn; chạy lại đúng ca cũ sẽ bỏ qua không ghi đè; muốn thử ca khác phải dùng namespace mới như `colab_pilot_v2`).
4. Chạy **Cell 7 (Validation & Reference Comparison)** để ghi `pilot_validation_report.json` vào `<OUTPUT_ROOT>/_provenance/`.
5. Chỉ sau khi Cell 7 đạt `status == "PASS"` (và đã xác minh backend lưu trữ bền vững trong pilot), mới bật `RUN_FULL_BATCH = True` và `CONFIRM_PERSISTENT_BATCH_STORAGE = True` ở **Cell 8**. Cell 8 tự kiểm tra lại `pilot_validation_report.json` bằng code (không thể vượt qua chỉ bằng biến boolean).

## 4. Lệnh CLI chuẩn hóa (Windows & Linux)

```bash
# 1. Kiểm tra môi trường & GPU
python scripts/run_portable_pipeline.py --inspect-env

# 2. Preflight read-only (cưỡng chế đủ cohort 147 MRI theo mặc định)
python scripts/run_portable_pipeline.py --runtime-config /tmp/btl_colab_runtime_config.json --preflight

# 3. Pilot 1 MRI (kiểm tra đủ cohort 147 MRI, chỉ chạy 1 ca vào colab_pilot_v1)
python scripts/run_portable_pipeline.py --runtime-config /tmp/btl_colab_runtime_config.json --batch-namespace colab_pilot_v1 --pilot --candidate-index 0

# 4. Chạy batch tuần tự có cổng pilot_validation_report.json
python scripts/run_portable_pipeline.py --runtime-config /tmp/btl_colab_runtime_config.json --batch-namespace colab_batch_v1 --pilot-validation-report /path/to/persistent_output/_provenance/colab_pilot_v1_pilot_validation_report.json --execute-batch
```

## 5. Kết quả xác nhận thực tế trên Google Colab GPU (2026-12-22) & Notebook Production

Toàn bộ các điểm mở ở giai đoạn thiết kế đã được xác minh trực tiếp trên Google Colab GPU (Linux 6.6, Python 3.13.18, PyTorch `2.14.1+cu130`, NumPy `2.4.6`, Tesla T4 & NVIDIA L4 24GB VRAM):

- **Google Drive FUSE (DriveFS) xác nhận ĐẠT:** kiểm thử trực tiếp trên `/content/drive/MyDrive/BTL_Neuroscience_MRI/` cho kết quả `PASS` đối với `fcntl.flock`, `os.fsync` và đổi tên nguyên tử `os.replace`. Tuy nhiên, để đạt tốc độ cao và tránh nghẽn I/O FUSE, runner song song xử lý toàn bộ 5 stage trên **SSD cục bộ `/content/btl_local_work/`** rồi mới copy nguyên tử thư mục `COMPLETE_VERIFIED` lên Google Drive.
- **Tương thích `surfa==0.6.3` trên Python 3.13 + NumPy 2.4:**
  - Cài đặt `surfa==0.6.3` có cơ chế fallback `--no-build-isolation --no-deps` và kiểm tra trực tiếp 2 Cython extension (`surfa.image.interp`, `surfa.mesh.intersection`) mà không đụng vào phiên bản `torch`/`numpy`/`scipy`/`pandas` có sẵn.
  - Trên NumPy 2.4+, `surfa/image/framed.py` dòng 506 ném `ValueError: setting an array element with a sequence` do ép mảng 1 phần tử thành scalar; Cell 2 của các notebook production tự động vá thành `int(np.where(...)[0][0])` (tương đương toán học tuyệt đối, không làm đổi `scientific_fingerprint`).
- **Tái lập số học tuyệt đối (Bit-exact `0.0`) so với bản lịch sử 149 ca:**
  - Chạy với `NVIDIA_TF32_OVERRIDE=0` (tắt TF32 trên Ada L4 / Ampere A100 / Blackwell G4 để giữ chuẩn IEEE FP32) cho kết quả đối chiếu pilot 4 ca đa dạng (`nominal`, `PC3 handedness`, `anisotropic`, `enhanced multiframe`): `synthstrip_mask_dice = 1.0` (`0` voxel lệch), `pca_4x4_max_abs_diff = 0.0`, `cropped_mask_dice = 1.0`, `preprocessed_max_abs = 0.0`, `embedding_max_abs = 0.0`, `embedding_rel_l2 = 0.0`.
- **Chống CUDA OOM khi chạy song song (`gpu_slots` Semaphore):**
  - Mỗi tiến trình `mri_synthstrip --gpu` đạt đỉnh **~6,5–7,5 GiB VRAM**. Vì vậy các notebook production tách riêng giới hạn tiến trình GPU (`threading.Semaphore(n_gpu_slots)`) và luồng CPU/I/O (`ThreadPoolExecutor(max_workers=n_workers)`), cùng `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` và `stop_event` + `cancel_futures=True` để dừng sạch thread con khi bấm Stop:
    - **T4 (16 GB VRAM):** `gpu_slots=1`, `workers=2`
    - **L4 (24 GB VRAM, 12 vCPU):** `gpu_slots=2`, `workers=6` *(tốc độ thực tế ổn định ~33–40 giây/ca, 0 lỗi OOM)*
    - **A100 (40–80 GB VRAM) / G4 (96 GB VRAM):** `gpu_slots=5–6`, `workers=6–8`

### Các notebook production đã bổ sung
1. [`notebooks/colab_baseline150_preprocessing.ipynb`](../notebooks/colab_baseline150_preprocessing.ipynb): sparse-clone nhánh `main` (chỉ kéo bộ `ADNI3_BASELINE_DOWNLOAD_V1` 150 ca), chạy pilot 4 ca đại diện + đối chiếu 5 cây lịch sử (`Cell 6–7`), chạy song song 150 ca (`Cell 8`) và xuất 3 bảng CSV tương thích 100% với code 2 thành viên (`Cell 9`: `embedding_features_149/150.csv`, `mri_index_149/150.csv`, `adni_mci_survival_mri_merged.csv`).
2. [`notebooks/colab_full_cohort_overnight.ipynb`](../notebooks/colab_full_cohort_overnight.ipynb): sparse-clone nhánh `eval_and_surv` (tự nhận toàn bộ **1.497 thư mục MRI sạch** và mọi bộ mới đẩy thêm như 308 ảnh ưu tiên), kế thừa 100% các ca baseline đã `COMPLETE_VERIFIED` trong `batch_baseline150_v2/`, xếp lịch chạy theo 6 bậc ưu tiên khoa học (`Baseline 150 → Longitudinal MCI → Single MCI → MRI_ONLY MCI`), tự ghi tiến độ mỗi 25 ca, chịu lỗi xuyên đêm (skip ca lỗi cục bộ không dừng batch), và tự dừng an toàn nếu Google Drive còn dưới 10 GB trống.

