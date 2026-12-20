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

## 5. Giới hạn & vấn đề cần xác nhận trên Colab thực tế

- **Ngưỡng tương đương cross-GPU chưa được phê duyệt:** Chính sách `"zero output change"` trong `scientific_equivalence.json` chỉ áp dụng cho bài toán dùng lại worker MedicalNet trên cùng 1 GPU với đầu vào upstream giống hệt từng byte. Dự án chưa có ngưỡng số học chính thức cho so sánh chéo khác GPU (vd. RTX 3050 vs T4/L4/A100); vì vậy Cell 7 trả về `NOT_EVALUATED` (không phải `PASS`) khi có `WINDOWS_REFERENCE_ROOT` mà chưa có file ngưỡng được phê duyệt (`EQUIVALENCE_THRESHOLDS_JSON`).
- **Hạn chế Google Drive FUSE (DriveFS):** Các thao tác `fcntl.flock`, `os.fsync` và đổi tên nguyên tử `os.replace` **chưa được kiểm chứng trên Google Drive FUSE thực tế**. Nếu người dùng chọn lưu `OUTPUT_ROOT` trên DriveFS, ca pilot thực tế đầu tiên trên Colab phải xác nhận backend lưu trữ hoạt động ổn định trước khi chạy batch 147 MRI; không sử dụng workaround chưa được kiểm chứng.
- **Môi trường Colab chưa chạy thực tế:** Cần thực hiện Cell 1–7 trên Colab GPU thật để xác nhận bánh xe/build của `surfa==0.6.3` và các chỉ số chéo GPU.
