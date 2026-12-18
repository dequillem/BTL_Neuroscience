# Kiểm toán manifest MRI baseline ADNI3 — selection, conversion và migration

## Phạm vi và cách làm

Đây là kiểm toán và đóng băng manifest v1 theo working project decision. Tại thời điểm audit MRI, không tải thêm ảnh, không chạy `build_cohort()` (hàm này ghi output), không sửa/xóa manifest nguồn, không đổi endpoint/cohort và không sửa mã nguồn. Cohort được tái dựng bằng hàm chỉ đọc `build_followup()` trong [`deepsurv_mlp/build_cohort.py`](../deepsurv_mlp/build_cohort.py), sau đó đối chiếu RID–PTID từ DXSUM. Tài liệu này không chứa giá trị participant/image/series ID.

Các thống kê pilot trong phần Step 2 là lịch sử trước khi tải đủ cohort. Trạng thái mới nhất là Step 3 đã validation 150/150 volumes; Step 4 chỉ di chuyển cây dữ liệu và tạo bản conversion-manifest v2 cập nhật đường dẫn. Phần migration ở cuối tài liệu là kết quả hiện hành.

**Kiểm tra đường dẫn/export/Git ngày 2026-12-16:** 56/56 liên kết Markdown cục bộ trong repository resolve. Exporter clinical đã chạy trên snapshot `29Nov2026`, tạo `results/cohort/adni_baseline.csv` (1.154 rows), `adni_24m.csv` (900 rows) và `cohort_summary.json` với validation `PASS`; output này chưa được nối thành bảng 150 MRI. Trạng thái Git hiện tại khác với các snapshot cũ trong phần dưới: 334 đường dẫn `data/` đang tracked, gồm 10 manifest và 150 NIfTI cùng 150 JSON sidecar. Vì vậy các câu cũ ghi manifest/NIfTI là “local-only/not tracked” chỉ phản ánh snapshot trước đó; hiện chúng không được xác nhận là local-only. Xem [`data/README.md`](../data/README.md) và [`DATA_MIGRATION_REPORT.md`](DATA_MIGRATION_REPORT.md) để biết chi tiết.

Policy version được ghi trong từng dòng manifest: `ADNI3_BASELINE_T1W3D_QC123_LOOKBACK90_NEAREST_V1`. Đây là working project decision cho phiên bản manifest này; không khẳng định đã có phê duyệt độc lập ngoài quyết định áp dụng trong task.

## Phân giải trạng thái pilot v2 — thay thế thống kê PARTIAL trước đó

Manifest nguồn v1 vẫn được giữ nguyên. Bộ manifest v2 mới tách độc lập trạng thái tải và trạng thái conversion:

- `download_status`: `VERIFIED`, `DOWNLOADED`, `PARTIAL_DOWNLOAD`, `NOT_DOWNLOADED`
- `conversion_status`: `VALIDATED`, `PENDING`, `FAILED`, `NOT_APPLICABLE`

Ba loại trạng thái pilot sau reconciliation:

| Nhóm | Số participant/series | Trạng thái |
|---|---:|---|
| Đã xác thực NIfTI | 1 | `download_status=VERIFIED`, `conversion_status=VALIDATED` |
| DICOM đã tải và series hoàn chỉnh nhưng NIfTI chưa validate | 9 | `download_status=DOWNLOADED`, `conversion_status=PENDING` |
| Không có DICOM pilot | 140 | `download_status=NOT_DOWNLOADED`, `conversion_status=NOT_APPLICABLE` |
| Series thiếu/sai/hỏng hoặc conversion thất bại | 0 | Không có trường hợp `PARTIAL_DOWNLOAD` hay `FAILED` |

Các điều kiện kỹ thuật cho chín series được `DOWNLOADED` đều đạt: exact participant/image/series mapping; DICOM Part-10 preamble và file không rỗng; số file bằng `slices_per_volume` metadata; instance ID duy nhất bằng số file; một series duy nhất trong thư mục; và `dcm2niix v1.0.20261029` tạo một NIfTI có chiều slice khớp metadata cùng sidecar đọc được. Vì tồn tại DICOM hoàn chỉnh và không cần download lại, chúng không còn được ghi là `PARTIAL`.

Manifest revised nằm tại [`data/manifests/mri/baseline/download/ADNI3_baseline_MRI_download_manifest_v2.csv`](../data/manifests/mri/baseline/download/ADNI3_baseline_MRI_download_manifest_v2.csv). Tên file trong link markdown phân biệt rõ manifest gốc v1 và trạng thái reconciled v2. Bản tổng hợp aggregate nằm tại [`data/manifests/mri/baseline/audit/ADNI3_baseline_MRI_status_summary_v2.csv`](../data/manifests/mri/baseline/audit/ADNI3_baseline_MRI_status_summary_v2.csv).

SHA-256:

- Manifest nguồn v1: `14aea3b8414b6a62e98b6491cc35ec33a39daafc866d69798e50b33bdfb24721`
- Manifest reconciled v2: `ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0`
- Bản tổng hợp status v2: `6349c3a9c744440707d6844efabded4c633d40e3cb8558e66434e09af09fc95a`

Kết luận tác vụ tải: **140 series cần tải mới**; **9 series đã có DICOM và chỉ cần conversion/validation NIfTI**; **0 series cần được điều tra thêm hoặc đã tải không đầy đủ**. Manifest v1 và dữ liệu raw DICOM/NIfTI không thay đổi.

## 1. File đầu vào, schema và tình trạng hiện có

| File | Tồn tại | Kích thước dữ liệu | Schema thực tế |
|---|---:|---:|---|
| `data/manifests/mri/baseline/candidates/ADNI3_baseline_MRI_candidates.csv` | Có | 166 dòng × 21 cột | `subject_id, image_id, series_id, study_id, image_date, baseline_date, date_delta_days, series_type, mri_protocol_phase, acquisition_type, image_visit, image_description, SERIES_QUALITY, SERIES_SELECTED, qc_status, duration_months, event, outcome, candidate_status, selection_rule_status, selection_reason` |
| `data/manifests/mri/baseline/selected/ADNI3_selected_MRI_manifest.csv` | Có | 150 dòng × 20 cột | `subject_id, image_id, series_id, study_id, image_date, baseline_date, date_delta_days, SERIES_QUALITY, SERIES_SELECTED, duration_months, event, outcome, selection_reason, selection_rule_status, alternative_image_id, alternative_series_id, alternative_study_id, alternative_image_date, alternative_date_delta_days, alternative_exclusion_reason` |
| `data/manifests/mri/baseline/download/ADNI3_baseline_MRI_download_manifest_v1.csv` | Có | 150 dòng × 29 cột | Manifest tải v1 với khóa truy xuất, policy version, ngày, QC, alternative audit fields, pilot status và download status. |
| `data/manifests/mri/baseline/audit/ADNI3_baseline_MRI_exclusions_unresolved_v1.csv` | Có | 12 dòng aggregate × 5 cột | Số lượng loại trừ, alternative và pilot status; không chứa participant/image/series ID. |
| `data/manifests/mri/cohort/ADNI3_3D_T1w_MRI_Cohort_Manifest_10Dec2026.csv` | Có | 2.706 dòng × 7 cột | `image_id, subject_id, study_id, series_id, image_visit, image_date, image_description` |
| `data/reference/mri/metadata/All_Subjects_Key_MRI_09Dec2026.csv` | Có | 95.384 dòng × 23 cột | `image_id, subject_id, image_visit, image_date, series_type, mri_protocol_phase, series_description, acceleration, acquisition_type, acquisition_plane, number_volumes, slices_per_volume, slice_thickness, scanner_manufacturer, scanner_model, software_version, magnetic_field_strength, receive_coil_name, study_instance_uid, series_instance_uid, loni_study, loni_series, loni_image` |
| `data/reference/mri/qc/MAYOADIRL_MRI_QUALITY_ADNI3_09Dec2026.csv` | Có | 28.244 dòng × 28 cột | `RID, PTID, SERIES_DATE, STUDYINSTANCEUID, STUDY_OVERALLPASS, STUDY_COMMENTS, STUDY_PROTOCOL_STATUS, STUDY_PROTOCOL_COMMENT, STUDY_RESCAN_REQUESTED, SERIESINSTANCEUID, SERIES_DESCRIPTION, SERIES_TYPE, SERIES_QUALITY, SERIES_COMMENTS, PROTOCOL_STATUS, PROTOCOL_COMMENTS, SERIES_SELECTED, LONI_STUDY, LONI_SERIES, LONI_IMAGE, STUDY_MEDICAL_ABNORMALITIES, SERIAL, MEDICAL_EXCLUSION, RELEASE_FROM_QUARANTINE, PAY_SITE, QUALIFICATION, FIELD_STRENGTH, T1_ACCELERATED` |
| `data/raw/clinical/DXSUM_29Nov2026.csv` | Có | 16.701 dòng × 41 cột | `PHASE, PTID, RID, VISCODE, VISCODE2, EXAMDATE, DIAGNOSIS, DXNORM, DXNODEP, DXMCI, DXMDES, DXMPTR1, DXMPTR2, DXMPTR3, DXMPTR4, DXMPTR5, DXMPTR6, DXMDUE, DXMOTHET, DXDSEV, DXDDUE, DXAD, DXAPP, DXAPROB, DXAPOSS, DXPARK, DXPDES, DXPCOG, DXPATYP, DXDEP, DXOTHDEM, DXODES, DXCONFID, ID, SITEID, USERDATE, USERDATE2, DD_CRF_VERSION_LABEL, LANGUAGE_CODE, HAS_QC_ERROR, update_stamp` |
| `results/cohort/adni_baseline.csv`, `adni_24m.csv`, `cohort_summary.json` | Có | 1.154 baseline rows; 900 24m rows | Exporter chạy trên ADNI thật ngày 2026-12-16; summary validation `PASS`. Mapping/outcome subset 150 MRI được audit trong bộ nhớ, nhưng chưa có joined cohort output được lưu. |
| `data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/` | Có | 28.463 DICOM files trong 150 Image ID folders; extraction audit trước migration đạt | Cấu trúc và định danh được giữ nguyên; không in participant/image/series ID. |
| `data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/` | Có | 150 NIfTI gzip và 150 JSON sidecars | 150/150 volume được validation; 8 enhanced multi-frame volumes giữ đủ 211 frames. |

Schema được lấy từ header CSV thực tế. Với DXSUM, phần dựng cohort dùng các trường `RID, PHASE, VISCODE2, EXAMDATE, DIAGNOSIS, DXDDUE, DXAD, DXAPP, DXOTHDEM` và loại dòng `HAS_QC_ERROR = 1`.

## 2. Cohort và ngày baseline tái dựng

`build_followup()` chọn ngày sớm nhất có `VISCODE2 = bl` và `DIAGNOSIS = 2` làm baseline MCI. Dùng DXSUM snapshot `29Nov2026`, hàm trả về **1.154** người có thời gian theo dõi hợp lệ. Crosswalk RID–PTID từ DXSUM xác định được một PTID duy nhất cho mỗi người trong cohort; không có thiếu hoặc mơ hồ trong crosswalk này.

Ngày `baseline_date` được lấy từ kết quả `FollowUp.baseline` của chính hàm trên, không lấy từ cột baseline trong manifest để suy ra cohort. Các ngày baseline lưu trong cả hai manifest được đối chiếu lại với ngày tái dựng.

### Policy v1 được áp dụng

1. Chỉ participant thuộc clinical survival cohort hiện hành; baseline là MCI baseline hiện có.
2. `mri_protocol_phase=ADNI3`, `series_type=T1w`, `acquisition_type=3D`.
3. `baseline_date - 90 ngày <= image_date <= baseline_date`; MRI sau baseline không đủ điều kiện.
4. Chỉ QC grade 1, 2 hoặc 3; phải có `SERIES_SELECTED=TRUE`.
5. Chọn tối đa một series mỗi participant. Nếu có nhiều series QC-selected hợp lệ, chọn ngày gần baseline nhất; nếu đồng hạng gần nhất thì unresolved, không dùng image ID, series ID hoặc thứ tự dòng làm tie-break.
6. Không dùng series `SERIES_SELECTED=FALSE` để lấp participant thiếu series.

## 3. Tái tính eligibility và candidate

Đối chiếu chính xác `manifest.image_id = All_Subjects_Key_MRI.image_id` cho toàn bộ 2.706 dòng: không thiếu khóa hoặc có khóa trùng trong metadata key. Trên cả 2.706 dòng, `subject_id`, ngày ảnh, `study_id` và `series_id` của manifest đều khớp metadata key (so sánh ID sau khi chuẩn hóa tiền tố định dạng `S`). Sau khi áp dụng crosswalk clinical cohort:

| Bước | Đơn vị đếm | Kết quả |
|---|---|---:|
| Ảnh trong manifest thuộc 1.154 người clinical cohort | image record | 997 |
| Trong số đó thỏa `series_type=T1w`, `mri_protocol_phase=ADNI3`, `acquisition_type=3D` | image record | 997 |
| Ngoài cửa sổ baseline đề xuất | image record | 831 |
| Trong `baseline_date - 90 ngày <= image_date <= baseline_date` | image record | 166 |
| Candidate có ngày hợp lệ và khớp baseline tái dựng | image record | 166 |
| Candidate khớp đúng một dòng QC theo `image_id = LONI_IMAGE` | image record | 166 |
| Candidate có grade QC 1–3 | image record | 166 |

166 image records tương ứng **166 series ID duy nhất**, **151 participant-date sessions** và **150 người**. Một người có hai session được QC-selected; 15 record còn lại có grade đạt nhưng `SERIES_SELECTED = FALSE`. Do đó không đồng nhất QC grade đạt với QC-selected.

Phân bố grade trên 166 candidate: grade 1 = 2, grade 2 = 141, grade 3 = 23. Trong đó `SERIES_SELECTED=TRUE` có 151 record; `FALSE` có 15 record.

Candidate manifest hiện có khớp chính xác với tập 166 record tái tính theo image ID: không thiếu/thừa dòng và không có sai khác về subject mapping, series ID, ngày, grade hoặc trạng thái selected. Các 831 record ngoài cửa sổ bị loại theo ngày; không có record trong cửa sổ bị thiếu QC, join một-nhiều, hoặc grade ngoài 1–3.

Trong toàn bộ bảng QC có 28.244 dòng, 28.235 giá trị `LONI_IMAGE` duy nhất và 9 khóa dư do trùng. Không khóa trùng nào nằm trong 166 candidate đủ điều kiện; các candidate đều có đúng một dòng QC.

## 4. Kiểm tra selected manifest và xung đột chọn series

Selected manifest có **150 dòng**, **150 participant duy nhất**, **150 image ID duy nhất**, **150 series ID duy nhất**. Không có participant trùng dòng.

| Kiểm tra trên selected manifest | Kết quả |
|---|---:|
| Participant thuộc clinical cohort | 150/150 |
| Ngày baseline và ngày MRI hợp lệ | 150/150 |
| Ngày MRI trong cửa sổ 90 ngày đến hết baseline | 150/150 |
| Đúng T1w / ADNI3 / 3D theo metadata key | 150/150 |
| QC exact join duy nhất, không thiếu | 150/150 |
| Grade QC 1–3 | 150/150 |
| `SERIES_SELECTED = TRUE` trong QC | 150/150 |
| Duration, event và outcome khớp logic cohort hiện hành | 150/150 |
| Trùng participant / image ID / series ID | 0 / 0 / 0 |

Phân bố grade selected: grade 1 = 2, grade 2 = 131, grade 3 = 17. Outcome trong 150 người: `alzheimer` = 38, `other_dementia` = 2, `last_followup` = 110; cột `event` có 38 giá trị 1 và 112 giá trị 0.

**Xung đột duy nhất giữa các record QC-selected:** hai candidate ở −50 ngày (grade 3) và −48 ngày (grade 2); cả hai đều `SERIES_SELECTED=TRUE` và đạt QC. Working policy v1 chọn −48 ngày vì gần baseline hơn; −50 ngày được giữ trong candidate gốc và trong các cột alternative của manifest v1. Không có tie ở khoảng cách tối thiểu hoặc xung đột chọn chưa giải quyết.

Manifest nguồn `ADNI3_selected_MRI_manifest.csv` vẫn nguyên trạng và chứa nhãn literal `PROPOSED ? PENDING TEAM APPROVAL`; dấu `?` không được sửa trong file nguồn. Manifest v1 ghi policy version mới, selection reason và alternative riêng, không dùng nhãn cũ làm căn cứ cho trạng thái phê duyệt.

## 5. Đối chiếu pilot đã tải

### DICOM

Trong cây pilot có 10 participant folders, 10 series/image folders và 2.080 file DICOM. So khớp participant folder với `subject_id`; phần số của image/series ID trong folder/tên DICOM với ID trong selected manifest (chuẩn hóa tiền tố tên file `I`/`S`):

| Kết quả đối chiếu pilot | Số lượng |
|---|---:|
| Participant đã có DICOM trong pilot | 10 |
| Series pilot khớp đúng selected manifest | 10 |
| Series pilot bất ngờ/không khớp | 0 |
| Series identity trùng trong pilot | 0 |
| Participant có hơn một series pilot | 0 |
| Selected series chưa có trong thư mục pilot cục bộ | 140/150 |

Các kiểm tra tại chỗ: cả 2.080 file không rỗng, có `DICM` preamble, tên file parse được và nhất quán với thư mục; số file và instance duy nhất mỗi image folder là 196, 208 hoặc 211, khớp `slices_per_volume` ở cả 10 series. `dcm2niix v1.0.20261029` đọc và chuyển đổi thành công cả 10 series trong thư mục tạm ngoài repository; output tạm được dọn sau khi kiểm tra.

| Phân loại pilot | Số participant/series | Căn cứ |
|---|---:|---|
| `VERIFIED` | 1 | Exact participant/image/series match; DICOM đọc và chuyển đổi; voxel data, NIfTI header/affine và các trường JSON được so sánh với output tái tạo và khớp. |
| `DOWNLOADED` / `PENDING` | 9 | DICOM exact match, đủ metadata/đọc được và chuyển đổi được; không cần tải lại nhưng vẫn thiếu/đang chờ validate NIfTI hiện hữu. |
| `MISMATCH` | 0 | Không có identity pilot nào lệch selected manifest. |
| `UNRESOLVED` | 0 | Mọi DICOM entry có identity và conversion result đủ để phân loại. |

`pydicom` không có trong môi trường, nhưng dcm2niix đã đọc và chuyển đổi thành công từng series; do đó không còn validation DICOM bị treo chỉ vì thiếu pydicom. Các kiểm tra trên không phải đánh giá lâm sàng hoặc QC ảnh mới.

### NIfTI

Có 2 file NIfTI gzip và 2 JSON sidecar; từng cặp đều đọc được và hai NIfTI có cùng SHA-256, tức là hai bản sao nội dung. So sánh voxel array với các lần chuyển đổi DICOM trong thư mục tạm xác định cả hai NIfTI là cùng một series pilot; header/affine và các trường JSON chính cũng khớp. Vì vậy chỉ **1 participant** được tính `VERIFIED`; không tính hai file NIfTI trùng thành hai lần tải. Chín series còn lại là `DOWNLOADED + PENDING` vì DICOM đã đủ điều kiện, không có NIfTI đã validate tương ứng và không cần tải lại.

## 6. Manifest đóng băng v1 và provenance

Manifest v1 nằm tại [`data/manifests/mri/baseline/download/ADNI3_baseline_MRI_download_manifest_v1.csv`](../data/manifests/mri/baseline/download/ADNI3_baseline_MRI_download_manifest_v1.csv) và có **150 dòng × 29 cột**. Cột gồm:

`selection_policy_version, subject_id, image_id, series_id, study_id, study_instance_uid, series_instance_uid, loni_study, loni_series, loni_image, baseline_date, image_date, date_delta_days, series_type, mri_protocol_phase, acquisition_type, SERIES_QUALITY, SERIES_SELECTED, selection_reason, alternative_image_id, alternative_series_id, alternative_study_id, alternative_image_date, alternative_date_delta_days, alternative_exclusion_reason, download_status, pilot_series_match, pilot_dicom_file_count, pilot_nifti_validation`

Mỗi dòng mang policy version `ADNI3_BASELINE_T1W3D_QC123_LOOKBACK90_NEAREST_V1`. Manifest v2 ghi thêm `manifest_schema_version=ADNI3_BASELINE_MRI_DOWNLOAD_STATUS_V2`. Các khóa truy xuất lấy từ manifest nguồn và metadata key; ngày baseline lấy từ `build_followup()`. `download_status` trong v2 gồm `VERIFIED=1`, `DOWNLOADED=9`, `NOT_DOWNLOADED=140`; `conversion_status` gồm `VALIDATED=1`, `PENDING=9`, `NOT_APPLICABLE=140`.

Thống kê cuối:

- **150 participant**, đúng một dòng/người; 150 image ID và 150 series ID duy nhất.
- **0 participant bị loại** sau khi áp dụng policy; **0 participant unresolved** về ngày, cohort mapping, QC, tie-break hoặc image/series mapping.
- **16 candidate series không được chọn**: 15 record `SERIES_SELECTED=FALSE` và một alternative −50 ngày; không dùng series không-selected để lấp cohort.
- QC selected final: grade 1 = 2, grade 2 = 131, grade 3 = 17. Tất cả ngày MRI nằm trong cửa sổ và không có MRI sau baseline.
- Pilot: 1 `VERIFIED`, 9 `DOWNLOADED/PENDING`, 0 `PARTIAL_DOWNLOAD`, 0 mismatch và 0 unresolved. Còn **140 series không có DICOM trong pilot**.
- Tải mới thực tế: **140 series**. Chín series còn lại không cần tải lại; cần hoàn tất/validate conversion NIfTI.

SHA-256 manifest v1:

`14aea3b8414b6a62e98b6491cc35ec33a39daafc866d69798e50b33bdfb24721`

SHA-256 của các đầu vào được dùng để dựng v1:

| Đầu vào | SHA-256 |
|---|---|
| Candidate manifest nguồn | `9701d5266cafc449f08875cb77bfe717118aa0601276c954f8d9ff1e2f1fd9ff` |
| Selected manifest nguồn | `1086e90d3cf297295ca55aeea5be43c453e8d45cfee75afe812b9bb9d8a8fd19` |
| ADNI3 cohort image manifest | `9437ffcfb522811f710939f6e94b42db6a8af7fc041aa98912d79ef0febf6874` |
| All-subjects MRI metadata key | `26a8f9723e8c24affe38484a1b4f9c0ec349173d31f0e4ac674e578d6863062a` |
| ADNI3 MRI QC | `de3c6a59157837841c08cde2b5bfcb4194262f7006e04973e9b49b5205561e9f` |
| DXSUM clinical source | `beffd0bdfdad5959745a510248fb1a176cb738691b5bf3eab1f5bbd69f7fd829` |

Tệp tổng hợp loại trừ/unresolved là [`data/manifests/mri/baseline/audit/ADNI3_baseline_MRI_exclusions_unresolved_v1.csv`](../data/manifests/mri/baseline/audit/ADNI3_baseline_MRI_exclusions_unresolved_v1.csv); có 12 dòng aggregate, không chứa participant/image/series ID. File ghi rõ image record ngoài clinical cohort/ngoài date window, non-selected/alternative series, pilot status và số participant excluded/unresolved. Chi tiết candidate −50 ngày vẫn nằm trong candidate manifest gốc và các trường alternative của manifest v1.

Tại thời điểm audit Step 2, các manifest tải và báo cáo aggregate được thêm vào `.git/info/exclude` cục bộ và không được stage/track. Kiểm tra hiện tại ở phần đầu tài liệu cho thấy index đã thay đổi; không dùng nhận định lịch sử này làm bằng chứng trạng thái tracking hiện tại.

## 7. Kết luận readiness và bước tiếp theo

**Step 2: PASS.** Selection policy v1 đã được áp dụng nhất quán; manifest có thể tái kiểm tra từ clinical baseline, source manifest, metadata key và QC. Các validation về candidate, uniqueness, ngày, type/phase/acquisition, QC, tie-break và pilot classification đều đạt. Không có participant unresolved.

**Readiness for Step 3: PASS, có lưu ý vận hành.** Dùng manifest v2 làm danh sách trạng thái. Cần tải mới 140 entry `NOT_DOWNLOADED`; chín entry `DOWNLOADED/PENDING` chỉ cần conversion/validation NIfTI, không cần tải lại; không coi hai NIfTI trùng là hai series khác nhau.

## 8. Bảng trạng thái PASS / FAIL / PENDING

| Hạng mục | Trạng thái | Bằng chứng / giới hạn |
|---|---|---|
| Tái dựng clinical cohort và RID–PTID crosswalk | **PASS** | 1.154 người; mapping duy nhất cho toàn cohort; không dùng output cohort đã ghi ra đĩa vì file output không có. |
| MRI type, phase và acquisition | **PASS** | Cả 997 record giao cohort đều là T1w/ADNI3/3D theo metadata key. |
| Cửa sổ ngày baseline v1 | **PASS** | 166 record trong cửa sổ; 831 record ngoài cửa sổ bị loại. |
| Exact QC join và QC grades trên candidates | **PASS** | 166/166 có đúng một QC row; tất cả grade 1–3; 9 duplicate QC keys toàn bảng không giao với candidates. |
| Candidate manifest khớp tập tái tính | **PASS** | 166/166 image ID khớp; không sai khác trường kiểm tra. |
| Selected uniqueness và eligibility | **PASS** | 150/150 participant duy nhất; image/series ID duy nhất; date/type/QC/event/duration kiểm tra đạt. |
| Tie-break −48 ngày so với −50 ngày | **PASS** | Policy v1 chọn −48; −50 được lưu ở alternative fields và candidate gốc không đổi. |
| Manifest uniqueness và retrieval identifiers | **PASS** | 150 dòng/150 participant; image/series/study IDs và metadata UID đầy đủ, duy nhất theo yêu cầu. |
| Selected eligibility/QC/date | **PASS** | 150/150 thuộc cohort, đúng T1w/ADNI3/3D, ngày hợp lệ, grade 1–3 và selected TRUE. |
| DICOM pilot readability/completeness | **PASS** | 10/10 dcm2niix conversions thành công; số slice khớp metadata, không có series trộn hoặc identity mismatch. |
| NIfTI và JSON pilot | **PASS** | 1 series `VERIFIED/VALIDATED`; 9 series `DOWNLOADED/PENDING`; 140 `NOT_DOWNLOADED/NOT_APPLICABLE`. |
| Pilot classification | **PASS** | 1 VERIFIED, 9 DOWNLOADED, 0 PARTIAL_DOWNLOAD, 0 FAILED, 140 NOT_DOWNLOADED. |
| Exclusion/unresolved accounting | **PASS** | 0 participant excluded, 0 participant unresolved; 16 series candidate không chọn được ghi reason aggregate. |
| Manifest local-only / không tracked tại thời điểm Step 2 | **PASS (lịch sử)** | Đây là trạng thái ghi nhận khi audit Step 2; recheck 2026-12-16 tìm thấy 10 manifest paths đang tracked, nên không thể khẳng định manifests hiện local-only. |
| Readiness cho Step 3 | **PASS** | 140 series cần tải mới; 9 series đã có DICOM chỉ cần conversion/validation; 1 series đã validated. |

**Step 2: PASS.** Manifest v1 đã được tạo, đọc lại và kiểm tra độc lập. Không tải thêm MRI; 9 pilot partial được giữ rõ trạng thái thay vì đánh dấu VERIFIED hoặc giả định là chưa có DICOM.

## 9. DICOM-to-NIfTI conversion — Step 3

Chuyển đổi sử dụng DICOM đã có trong `data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/` và giữ nguyên manifest selection v2. Không tải, di chuyển, đổi tên hoặc sửa DICOM trong bước conversion; việc di chuyển theo cấu trúc mới diễn ra sau đó trong Step 4. Không thay đổi logic clinical cohort hay endpoint. Công cụ là `dcm2niix v1.0.20261029`.

### Pilot và batch conversion

Ba pilot đại diện đã được chuyển đổi vào thư mục test riêng trước batch: conventional 208 slices, conventional 211 slices và enhanced multi-frame 211 frames. Cả ba lệnh trả về thành công; NIfTI 3D, dữ liệu intensity hữu hạn, geometry và JSON sidecar đều đọc/kiểm tra được; không có warning trong pilot. Sau khi pilot đạt, batch chạy trên 150 series.

| Chỉ số | Kết quả |
|---|---:|
| DICOM đầu vào theo extraction audit đã có | 28.463 files |
| Series conventional / enhanced multi-frame | 142 / 8 |
| Series chuyển đổi thành công | 150/150 |
| NIfTI được validation | 150/150 |
| Enhanced multi-frame có đủ 211 frames trong volume 3D | 8/8 |
| Series thất bại | 0 |
| Thư mục Image ID đầu ra / `.nii.gz` / JSON sidecar | 150 / 150 / 150 |
| Tổng dung lượng NIfTI và JSON | 1.594.390.898 bytes |

Đầu ra hiện nằm tại [`data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/`](../data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/), mỗi Image ID có thư mục riêng để tránh trùng tên file.

### Kiểm tra header, geometry và dữ liệu

| Kiểm tra | Kết quả |
|---|---:|
| Kích thước `176x240x256` | 26 |
| Kích thước `196x256x256` | 28 |
| Kích thước `208x240x256` | 58 |
| Kích thước `208x256x256` | 1 |
| Kích thước `211x256x256` | 37 |
| Spacing `1x1x1` | 150/150 |
| Orientation `RAS` | 150/150 |
| Datatype `int16` và intensity hữu hạn | 150/150 |
| Thiếu NIfTI hoặc JSON trong thư mục tương ứng | 0 |
| SHA-256 NIfTI khác với giá trị trong conversion manifest | 0 |

Các volume đều là 3D; tám enhanced multi-frame được đọc thành volume với trục 211, không phải ảnh một lát cắt. Tổng số thư mục đầu ra khớp tập Image ID trong conversion manifest; không có Image ID hoặc Series ID trùng trong manifest.

### Warning và visual inspection

Ba series có warning từ `dcm2niix`: `Patient Position (0018,5100) not specified (issue 642)`. 147 series không có warning. Cả ba dòng có warning vẫn vượt qua các kiểm tra đọc NIfTI, dimensions, spacing, affine/orientation, dữ liệu hữu hạn và JSON; warning được giữ trong conversion manifest, không bị bỏ qua. Đây là metadata còn thiếu; báo cáo không suy diễn rằng warning tự nó xác nhận hay phủ định chất lượng lâm sàng.

Đã mở và kiểm tra trực quan trong 3D Slicer 5.12.4 cả **8/8 enhanced multi-frame volumes** và **1 conventional volume đại diện** ở các lát cắt axial, coronal và sagittal. Không thấy lỗi hiển thị thô như volume rỗng, chỉ có một lát cắt, mất toàn bộ cấu trúc não hoặc orientation bất thường. Đây là kiểm tra trực quan tổng quát tại các lát cắt đại diện, không phải rà từng lát cắt, đánh giá radiology hay thay thế MRI QC chuyên môn.

Conversion manifest gốc [`data/manifests/mri/baseline/conversion/ADNI3_baseline_MRI_conversion_manifest.csv`](../data/manifests/mri/baseline/conversion/ADNI3_baseline_MRI_conversion_manifest.csv) được giữ nguyên. Bản v2 [`data/manifests/mri/baseline/conversion/ADNI3_baseline_MRI_conversion_manifest_v2.csv`](../data/manifests/mri/baseline/conversion/ADNI3_baseline_MRI_conversion_manifest_v2.csv) giữ 150 dòng, thêm `manifest_schema_version` và sửa 300 đường dẫn NIfTI/JSON theo vị trí mới; cả hai file local-only. SHA-256 manifest selection v2 vẫn là `ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0`.

| Hạng mục Step 3 | Trạng thái | Bằng chứng / giới hạn |
|---|---|---|
| Pilot conversion trước batch | **PASS** | 3 loại series đại diện đạt; không có warning pilot. |
| Batch conversion và validation | **PASS** | 150/150 conversion, 150/150 validation; 0 thất bại. |
| Enhanced multi-frame | **PASS** | 8/8 volume có trục 211 được giữ. |
| Output paths, sidecars và hash | **PASS** | 150 cặp NIfTI/JSON; không thiếu cặp hay sai hash so với manifest. |
| Visual inspection | **PASS — giới hạn phạm vi** | 8 enhanced và 1 conventional mẫu xem trong ba mặt phẳng; không phải radiological QC. |
| dcm2niix metadata warning | **PASS WITH WARNING** | 3 warning thiếu Patient Position được ghi nhận; validation cấu trúc/geometry vẫn đạt. |

**Step 3 conversion: PASS, có lưu ý metadata.** Toàn bộ 150 series đã chuyển đổi và validation theo các kiểm tra kỹ thuật được ghi nhận; 8 enhanced multi-frame và một conventional mẫu đã được xem trực quan. Ba warning Patient Position cần được giữ kèm dữ liệu khi dùng tiếp. Chưa trích xuất MRI biomarkers và chưa thực hiện đánh giá chất lượng lâm sàng.

## 10. Data-directory migration — Step 4

Phần này supersede các đường dẫn cũ và thống kê pilot trung gian ở trên. Step 4 chỉ tổ chức lại dữ liệu đã có; không tải hoặc chuyển đổi lại MRI, không sửa clinical cohort/endpoint và không tạo feature table.

| Hạng mục | Kết quả |
|---|---|
| Assets có trước migration đã di chuyển | 28.797 files |
| SHA-256 và kích thước so với snapshot trước migration | 28.797/28.797 khớp; 0 hash thiếu hoặc thừa |
| DICOM giữ nguyên tại `data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/` | 28.463 files; 150/150 image folders khớp manifest và 150/150 file counts khớp conversion manifest |
| NIfTI/JSON tại `data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/` | 150 volumes và 150 sidecars; 150 cặp một-một, không rỗng; 150 JSON parse được |
| Enhanced multi-frame volumes / metadata warnings | 8/8 giữ nguyên; 3 warning vẫn được ghi nhận |
| Frozen selection manifest v2 | SHA-256 không đổi: `ac3522d00b64f2f75f93a3e36421b72cb32d222af8288149068653bfcee1d2b0` |
| Conversion manifest | Bản gốc được giữ nguyên; bản v2 tại `data/manifests/mri/baseline/conversion/ADNI3_baseline_MRI_conversion_manifest_v2.csv` cập nhật 300 đường dẫn |
| Git protection tại thời điểm migration | 0 data paths trong index; 7 index removals staged; snapshot lịch sử, hiện đã khác |
| Git protection recheck 2026-12-16 | 334 paths dưới `data/` đang tracked, gồm 150 NIfTI và 150 JSON; cần quyết định xử lý được phê duyệt |
| Data-path documentation links / test suite | 22/22 links resolve tại migration; kiểm tra hiện tại 54/54 Markdown links resolve; 12 tests pass tại migration |

`data/README.md` và [`docs/DATA_MIGRATION_REPORT.md`](DATA_MIGRATION_REPORT.md) ghi lại inventory, source-to-destination mapping, checksum results, code/documentation paths và Git safeguards. Bản conversion manifest v2 có SHA-256 `2e10dff53a5afb5c2c1d5755ff3bac8512ae64e23b92d4289e260f207cd7e0ab`.

**Step 4 migration integrity: PASS tại thời điểm migration.** Không có data file nào bị thiếu, thay đổi nội dung hoặc xung đột đường dẫn khi hoàn tất migration. Điều này không còn chứng minh Git protection hiện tại: recheck ngày 2026-12-16 phát hiện dữ liệu trong `data/` đang tracked. Quyền lưu trữ/redistribution ADNI và lịch sử Git vẫn cần data owner/PI xác nhận. Các archive files lịch sử vẫn absent, nhưng liên kết trong canonical design document đã được sửa ngày 2026-12-16 để trỏ tới các báo cáo hiện có.
