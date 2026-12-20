# Thiết kế phân tích sống còn ADNI MCI → Alzheimer

> **Tài liệu canonical:** đây là nguồn chính về thiết kế Survival Analysis và trạng thái triển khai hiện tại của repository. Kết quả audit dữ liệu MRI được tổng hợp trong [`MRI_BASELINE_MANIFEST_REVIEW.md`](MRI_BASELINE_MANIFEST_REVIEW.md), còn migration được ghi trong [`DATA_MIGRATION_REPORT.md`](DATA_MIGRATION_REPORT.md). Khi tài liệu lịch sử khác với mã hiện hành, ưu tiên mã và test.

## Quy ước trạng thái và bằng chứng

- `IMPLEMENTED`: có trong mã nguồn hiện tại.
- `TESTED`: được bao phủ bởi test hiện có hoặc một xác minh đã chạy; khi chỉ có test mà chưa chạy trong lượt cập nhật này, sẽ ghi rõ.
- `DATA_AVAILABLE`: dữ liệu hoặc manifest có sẵn cục bộ.
- `PARTIALLY_READY`: một phần cần thiết đã có nhưng pipeline chưa hoàn chỉnh.
- `PENDING`: cần thực hiện hoặc xác nhận trước khi dùng downstream.
- `PROPOSED`: phương pháp hoặc kế hoạch tương lai, chưa được triển khai.
- `PENDING TEAM APPROVAL`: quyết định chưa được nhóm phê duyệt.
- `NOT IMPLEMENTED`: không tìm thấy triển khai trong repository.

Ưu tiên bằng chứng: mã nguồn và test → dữ liệu/manifest cục bộ → tài liệu dự án → số liệu kiểm toán trước đây. Các số liệu cohort và MRI dưới đây được tái tính từ snapshot hiện có. Không có mô hình survival nào được tuyên bố là đã huấn luyện.

## 1. Research Objective

**Hướng nghiên cứu trọng tâm hiện tại:** dự đoán nguy cơ và thời gian tiến triển từ MCI tại baseline sang lần chẩn đoán Alzheimer đủ điều kiện đầu tiên bằng **3D CNN (`MedicalNet` 3D ResNet-18) + DeepSurv / Cox**. CNN mã hóa MRI T1w baseline thành embedding 512 chiều (`layer4` + global average pooling); mô hình survival (Cox / DeepSurv) ước lượng log-risk bằng Cox partial likelihood, có thể kết hợp với clinical features. Mã nguồn `Tencent/MedicalNet` được đặt tại [`MedicalNet/`](../MedicalNet/) ở thư mục gốc repo, còn metadata cấu hình/checkpoint local nằm tại [`configs/preprocessing_config.json`](../configs/preprocessing_config.json) và [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md).

Thiết kế nghiên cứu được chia thành hai giai đoạn:

1. **Thiết kế hiện tại — static baseline survival:** một dòng cho mỗi người; một MRI baseline được chọn và clinical features đo tại hoặc trước baseline MCI; thời gian bắt đầu từ baseline và kết thúc tại event/censoring date theo logic cohort hiện hành. CNN + DeepSurv là mô hình trọng tâm nhưng chưa được triển khai. DeepSurv chỉ nhận clinical vectors hiện có và mô hình Cox tuyến tính là prototype/đối chứng phụ, không thay thế mô hình trọng tâm.
2. **Mở rộng tương lai — longitudinal/time-dependent survival:** nhiều phiên MRI trước event/censoring, biomarker MRI theo thời gian và covariate thay đổi theo thời gian. Đây là hướng nghiên cứu riêng, không phải thiết kế DeepSurv tĩnh hiện tại.

## 2. Current Project Status

| Thành phần | Trạng thái | Bằng chứng hiện tại |
|---|---|---|
| Xây cohort MCI và nhãn theo dõi | `IMPLEMENTED` | [`build_cohort.py`](../deepsurv_mlp/build_cohort.py) |
| Tạo hàng survival gồm `time`, `event` và sáu đặc trưng lâm sàng | `IMPLEMENTED` | Đường dẫn `build_cohort()` trong mã; test cohort dùng dữ liệu tổng hợp |
| Xuất cohort CSV từ dữ liệu ADNI thật | `DATA_AVAILABLE` | Chạy cục bộ ngày 2026-12-16 trên snapshot `29Nov2026`; 1.154 baseline rows, 900 nhãn 24 tháng; validation `PASS`, output trong ignored `results/cohort/` |
| Clinical-vector DeepSurv và Cox tuyến tính | `IMPLEMENTED` | [`deepsurv.py`](../deepsurv_mlp/deepsurv.py), [`run_experiment.py`](../deepsurv_mlp/run_experiment.py); đầu vào là vector lâm sàng, chưa đánh giá trên cohort ADNI thật |
| Helper áp dụng patient-level split và preprocessing | `IMPLEMENTED` | [`preprocessing.py`](../deepsurv_mlp/preprocessing.py); một phần được kiểm tra trong [`tests/test_baselines.py`](../tests/test_baselines.py) |
| Survival participant split manifest cố định | `NOT IMPLEMENTED` | Chưa có manifest survival trong workspace |
| Classifier Logistic Regression, Random Forest và MLP | `IMPLEMENTED` | Nhánh phân loại 24 tháng trong [`run_baselines.py`](../deepsurv_mlp/run_baselines.py) và [`ml_classification/`](../ml_classification/) |
| CNN encoder (`MedicalNet`) + DeepSurv / Cox cho MRI baseline | `PARTIALLY_READY` | Mã nguồn `MedicalNet/` đặt tại root; checkpoint `resnet_18_23dataset.pth` lưu local-only tại `results/pretrained_weights/` (mô tả ở [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md)). Artifact embedding 512 chiều và kết quả 5-fold CV (149 người, 38 AD events) đã được hợp nhất vào [`data/processed/`](../data/processed/DATA_CATALOG.md) và [`docs/audits/colab_5fold/`](audits/colab_5fold/) (`PASS_WITH_CAVEATS`, giá trị gia tăng của MRI chưa được chứng minh). Tuy nhiên, pipeline tiền xử lý/trích xuất NIfTI đầu-cuối chạy cục bộ chưa được gộp vào `deepsurv_mlp/` và chưa được xác minh ở mức source code (`NOT_VERIFIED`) |
| Kaplan–Meier và metric survival | `IMPLEMENTED` | Helper trong [`metrics.py`](../deepsurv_mlp/metrics.py), được dùng bởi `run_experiment.py`; đánh giá 5-fold CV thăm dò cho cohort MRI 149 người nằm trong [`docs/audits/colab_5fold/`](audits/colab_5fold/) |
| Competing-risk model | `NOT IMPLEMENTED` | Chưa có mô hình competing-risk/Fine–Gray |
| Cohort output đã nối với MRI baseline | `DATA_AVAILABLE` | Bảng nối 149 người có MRI baseline, embedding 512 chiều và metadata đã được lưu chuẩn hóa tại [`data/processed/`](../data/processed/DATA_CATALOG.md) (`multimodal/`, `embeddings/`, `metadata/`); còn cần giữ kiểm soát truy cập dữ liệu ADNI |
| Kiểm thử | `TESTED` | Test hiện có bao phủ cohort/preprocessing/classification bằng dữ liệu tổng hợp; các test **không được chạy lại trong lần cập nhật tài liệu này** |

`deepsurv_mlp/` có prototype DeepSurv cho clinical feature vectors và Cox partial-likelihood loss; nó chưa trực tiếp đọc NIfTI hoặc gọi `MedicalNet/`. `run_baselines.py` cùng MLP trong `ml_classification/` phục vụ phân loại 24 tháng, không phải mô hình survival trọng tâm. Mã nguồn `MedicalNet/` hiện đặt ở thư mục gốc của repo cùng cấu hình tại `configs/preprocessing_config.json`, assets công khai tại `assets/public/`, và artifact thí nghiệm 5-fold CV (149 người) đã được hợp nhất tại `data/processed/` và `docs/audits/colab_5fold/`.

## 3. Clinical Cohort Construction

**`IMPLEMENTED` — cohort baseline:** [`build_followup()`](../deepsurv_mlp/build_cohort.py) chọn ngày sớm nhất có `VISCODE2 = 'bl'` và `DIAGNOSIS = 2` làm baseline MCI. Dòng chẩn đoán được giữ khi có RID, ngày hợp lệ, `DIAGNOSIS` thuộc `1/2/3`, và không bị đánh dấu `HAS_QC_ERROR = 1`.

Tái dựng trên snapshot DXSUM cục bộ:

| Kết quả | Số người |
|---|---:|
| Ứng viên MCI baseline | 1.287 |
| Loại do dementia vào hoặc trước baseline | 2 |
| Loại do không có thời gian theo dõi dương hợp lệ | 131 |
| Cohort survival cuối | 1.154 |
| `alzheimer` | 403 |
| `other_dementia` | 19 |
| `last_followup` | 732 |

Các tổng số trên được tái tính từ `build_followup()` và dữ liệu hiện có; không thay đổi logic cohort.

`build_followup()` trả về outcome nội bộ; trong lần dựng trên snapshot này, các outcome của 1.154 người là đúng ba nhóm trong bảng và có **0 `uncertain_diagnosis`**. Trạng thái đó không được gộp vào `last_followup`. File survival do `build_cohort()` tạo không có cột `outcome`; chỉ xuất `event` nhị phân cùng `time` và features.

**`IMPLEMENTED` — trạng thái chẩn đoán:** các chẩn đoán `CN`/`MCI` hợp lệ được gom thành `no_dementia`. Baseline MCI không bị đặt lại nếu có lần ghi nhận CN rồi sau đó quay lại MCI. Event là lần khám đầu tiên sau baseline thỏa điều kiện AD trong mã:

- ADNI1: `DIAGNOSIS = 3`, `DXAD = 1`, `DXAPP` thuộc `1/2`, và không có `DXOTHDEM = 1`.
- Các phase khác ADNI1: `DIAGNOSIS = 3` và `DXDDUE = 1`.
- Dementia nguyên nhân khác: `DXOTHDEM = 1` ở ADNI1 hoặc `DXDDUE = 2` ở phase khác.
- Etiology không đủ rõ hoặc trạng thái cùng ngày mâu thuẫn trở thành trạng thái uncertain trong code; code dừng ở bằng chứng không-dementia gần nhất trước đó. Cơ chế xác nhận chẩn đoán ở lần khám tiếp theo không được triển khai.

Điều kiện trên mô tả đúng code hiện tại, không khẳng định chẩn đoán đã được xác nhận độc lập. Quy tắc xử lý `DXCONFID`, uncertain/conflicting diagnosis và các trường hợp ranh giới vẫn cần nhóm xem xét; xem [các quyết định còn mở](#12-limitations-and-pending-decisions).

## 4. Survival Endpoint and Censoring

**`IMPLEMENTED` — thời gian và event trong output:** time origin là ngày baseline. `time = (end_date - baseline_date).days / (365.25 / 12)`, được làm tròn 8 chữ số. Mã xuất `event = 1` chỉ khi `outcome == 'alzheimer'`; mọi outcome khác có `event = 0`.

| Outcome nội bộ | Ngày kết thúc | Giá trị output `event` | Ý nghĩa |
|---|---|---:|---|
| `alzheimer` | Ngày khám đầu tiên đủ điều kiện AD sau baseline | 1 | Event đích |
| `other_dementia` | Ngày khám dementia nguyên nhân khác | 0 | Kết thúc risk interval tại competing event; không được phân biệt khỏi censoring trong cột output |
| `last_followup` | Lần khám hợp lệ cuối cùng còn `no_dementia` | 0 | Censoring thông thường |
| `uncertain_diagnosis` | Ngày còn bằng chứng `no_dementia` gần nhất trước chẩn đoán uncertain | 0 | Nhánh trạng thái nội bộ; không được quy thành `last_followup`. Có 0 trường hợp trong cohort hiện tại và không được xuất thành outcome riêng |

**Diễn giải competing event:** cấu trúc hiện tại có thể dùng cho phân tích *cause-specific AD hazard* nếu dementia nguyên nhân khác được xử lý như censoring tại ngày chẩn đoán. Tuy nhiên, output chỉ có event nhị phân nên không tự cung cấp `event_type` cho cumulative-incidence/Aalen–Johansen hoặc Fine–Gray. Không có phương pháp competing-risk nào được triển khai.

**`PROPOSED` — mở rộng event schema:** trước khi chạy cumulative-incidence hoặc Fine–Gray, cần thêm loại outcome phân biệt AD, dementia khác và censoring thông thường; không ghi đè hay suy diễn loại event từ cột nhị phân hiện có. Quyết định endpoint và xác nhận `DXCONFID` vẫn `PENDING TEAM APPROVAL`.

## 5. Clinical Feature Engineering

**`IMPLEMENTED`** Feature builder chỉ sử dụng sáu biến sau:

| Feature | Nguồn và quy tắc trong code |
|---|---|
| `AGE` | Năm baseline trừ năm sinh từ `PTDEMOG`; giữ tuổi trong khoảng `1–120` |
| `SEX` | `PTGENDER` hợp lệ từ lần `PTDEMOG` mới nhất đến baseline |
| `EDU` | `PTEDUCAT` hợp lệ từ lần `PTDEMOG` mới nhất đến baseline |
| `MMSE` | `MMSCORE` mới nhất trong 90 ngày trước đến hết baseline; phạm vi 0–30 |
| `ADAS13` | `TOTAL13` mới nhất trong 90 ngày trước đến hết baseline; phạm vi 0–85 |
| `FAQ` | `FAQTOTAL` mới nhất trong 90 ngày trước đến hết baseline; phạm vi 0–30 |

Phép đo sau baseline bị loại. Các dòng `DONE = 0` hoặc `HAS_QC_ERROR = 1` bị loại. Nếu có nhiều giá trị hợp lệ mâu thuẫn tại ngày mới nhất, feature đó để thiếu. Nhân khẩu học không có giới hạn lookback riêng ngoài điều kiện đo không muộn hơn baseline.

Missingness được tính lại trên 1.154 người:

| Feature | Thiếu |
|---|---:|
| `MMSE` | 185 |
| `ADAS13` | 83 |
| `FAQ` | 110 |

`CDR` và APOE không được tích hợp làm model features hiện tại. Preprocessor có median imputation và missing indicators; scaling có thể bật/tắt. Các classifier dùng pipeline fit trên train. Đây chưa phải survival-model pipeline đã được xác nhận.

## 6. Baseline MRI Design

**`DATA_AVAILABLE`** Manifest ADNI3 cục bộ có 2.706 image records và 1.132 người; các cột filter được đối chiếu qua khóa image-level trong metadata hiện có: `SERIES_TYPE = T1w`, `MRI_PROTOCOL_PHASE = ADNI3`, `ACQUISITION_TYPE = 3D`.

Trong audit hiện tại, cửa sổ baseline được áp dụng là `baseline_date - 90 days <= image_date <= baseline_date`. Đây là quy tắc dùng để tạo manifest hiện tại và vẫn cần nhóm xác nhận trước khi được coi là tiêu chí lựa chọn MRI chính thức:

| Artifact / kết quả | Số lượng | Trạng thái |
|---|---:|---|
| Candidate image records | 166 | `DATA_AVAILABLE` |
| Người có ít nhất một candidate | 150 | `DATA_AVAILABLE` |
| Candidate MRI sessions (người + ngày) | 151 | `DATA_AVAILABLE` |
| Dòng trong selected baseline manifest | 150 | `DATA_AVAILABLE`, lựa chọn còn tính đề xuất |
| Thành phần outcome của 150 người | 38 AD, 2 dementia khác, 110 last-follow-up | `DATA_AVAILABLE` |

Một trường hợp có hai candidate được `SERIES_SELECTED = TRUE`; manifest tải đã đóng băng chọn ảnh gần baseline hơn (−48 ngày thay vì −50 ngày), đồng thời giữ candidate −50 ngày trong audit trail. Quy tắc được áp dụng theo working project decision cho manifest v2; tài liệu này không khẳng định có một cuộc biểu quyết nhóm riêng.

Thiết kế input tĩnh dự kiến là:

> Một người ↔ một MRI baseline series ↔ một hàng clinical feature ↔ một hàng survival target.

Các giai đoạn dữ liệu cần phân biệt:

1. MRI metadata manifest.
2. Selected baseline MRI manifest.
3. DICOM tải cục bộ.
4. NIfTI đã chuyển đổi.
5. Biomarker MRI dạng số đã trích xuất.
6. Dataset baseline model-ready đã nối với cohort.

Tình trạng ảnh baseline được cập nhật ngày 15/12/2026: 150/150 series đã tải, DICOM được đối chiếu manifest và validation; 150/150 NIfTI cùng JSON sidecar đã tạo và validation. Tám enhanced multi-frame giữ đủ 211 frames. Có ba warning thiếu Patient Position được ghi trong conversion manifest. Visual inspection trong 3D Slicer đã xem cả tám enhanced volumes và một conventional volume mẫu ở ba mặt phẳng; đây không phải đánh giá radiology hay kiểm tra từng lát cắt. NIfTI sẵn có là ảnh đầu vào tiềm năng cho CNN, nhưng chưa có image loader/preprocessing, CNN encoder hay bảng cohort đã nối bền vững với 150 ảnh; vì vậy dữ liệu chưa model-ready cho CNN + DeepSurv.

## 7. Baseline Survival Model Roadmap

**Trạng thái hiện tại:** clinical-vector DeepSurv, Cox partial-likelihood training loop và một số metric/Kaplan–Meier helpers có trong repository, nhưng chưa được chạy trên cohort ADNI thật. **CNN + DeepSurv chưa được triển khai.** Các metric ROC-AUC/Average Precision trong nhánh classification không thay thế đánh giá survival.

**`PROPOSED` — thứ tự triển khai theo hướng nghiên cứu chính:**

1. Dùng cohort output đã validation, rồi nối đúng 150 participant với clinical baseline, `time`, `event` và MRI manifest; lưu crosswalk/output an toàn.
2. Chốt participant-level split dùng chung; bảo đảm không rò rỉ người giữa train/validation/test.
3. Rà soát và đồng bộ pipeline tiền xử lý NIfTI + trích xuất `MedicalNet/` (3D ResNet-18 frozen, `configs/preprocessing_config.json`, checkpoint local `results/pretrained_weights/resnet_18_23dataset.pth`) thành mã nguồn tái lập cục bộ đã được xác minh ở mức source code.
4. Triển khai mô hình trọng tâm CNN encoder + DeepSurv. Bắt đầu bằng encoder frozen và DeepSurv head nhỏ; chỉ đánh giá fine-tuning có kiểm soát nếu validation cho phép.
5. Đánh giá bằng metric survival có censoring phù hợp; so sánh MRI-only và MRI + clinical trên cùng split. Clinical-only DeepSurv hoặc Cox tuyến tính có thể là comparator phụ, không phải mục tiêu chính.

DeepSurv nhận vector feature cho mỗi người. Trong hướng hiện tại, CNN tạo embedding từ volume `.nii.gz` để đưa vào DeepSurv; không bắt buộc phải tạo ROI feature table trước. Prototype `deepsurv_mlp/` hiện chỉ nhận clinical vectors, nên cần một nhánh tích hợp ảnh mới.

## 8. Longitudinal MRI Extension

**`DATA_AVAILABLE`** Audit longitudinal dùng khoảng rủi ro đã hiệu chỉnh:

`baseline_date - 90 days <= image_date < endpoint_date`

Một MRI session là một cặp duy nhất (người, ngày lịch); nhiều image/series cùng ngày vẫn là một session. Endpoint-day MRI bị loại vì thứ tự chụp và chẩn đoán/censoring chưa xác định.

Kết quả trên 334 người thuộc giao giữa clinical cohort và ADNI3 manifest:

| Chỉ số | Số lượng |
|---|---:|
| Eligible image records | 809 |
| Eligible sessions | 711 |
| Người có ít nhất một eligible session | 285 |
| Người không có eligible session | 49 |
| Session-count distribution | 1: 80; 2: 83; 3: 55; 4: 45; 5: 12; 6: 10 |
| Người có ≥2 / ≥3 / ≥4 eligible sessions | 205 / 122 / 67 |
| Người có baseline và ít nhất một follow-up session | 109 |
| Người có ≥2 follow-up sessions | 153 |
| Baseline / follow-up sessions | 151 / 560 |

**`TESTED` — đã xác minh trong lần audit dữ liệu ngày 11/12/2026:** exact join `manifest.image_id = QC.LONI_IMAGE` khớp 809/809 eligible image records. Đây là xác minh metadata/QC, không phải kiểm thử pipeline MRI tự động trong `tests/`. Không có duplicate QC key trong eligible joins. Grade và selected status là hai trường riêng:

| `SERIES_QUALITY` | `SERIES_SELECTED=TRUE` | `SERIES_SELECTED=FALSE` | Tổng |
|---:|---:|---:|---:|
| 1 | 7 | 0 | 7 |
| 2 | 584 | 48 | 632 |
| 3 | 120 | 36 | 156 |
| 4 | 0 | 14 | 14 |
| **Tổng** | **711** | **98** | **809** |

Theo diễn giải QC hiện có, grade 1–3 được chấp nhận và grade 4 không sử dụng được. Mỗi một trong 711 eligible sessions có đúng một series vừa được chọn vừa có grade 1–3; không session nào có nhiều selected series trong các bản ghi eligible. Điều này mô tả **metadata/QC availability**, không phải 711 biomarker MRI đã trích xuất.

Outcome availability dưới đây là **số người**, không phải số image records/session:

| Outcome trong code | Có ≥1 session | Có ≥2 sessions | Có baseline + follow-up | Có ≥2 follow-up |
|---|---:|---:|---:|---:|
| `alzheimer` | 63 | 39 | 24 | 26 |
| `other_dementia` | 7 | 7 | 2 | 6 |
| `last_followup` | 215 | 159 | 83 | 121 |

Không được áp QC/selected của baseline cho scan follow-up khác; từng series follow-up phải qua QC tương ứng.

## 9. Time-dependent Survival Roadmap

**`PROPOSED` — hướng nghiên cứu tương lai, chưa phải implementation:** static DeepSurv không tự hỗ trợ covariate thay đổi theo thời gian. Không được coi các lần chụp lặp lại là các quan sát survival độc lập.

Các bước cần thiết:

1. Xác minh coverage và chất lượng của biomarker MRI longitudinal (ví dụ BSI); Data Dictionary có mô tả BSI nhưng không tìm thấy BSI dataset/feature table cục bộ.
2. Tạo bảng người-ngày với biomarker, baseline và trạng thái event/censor có truy nguyên nguồn.
3. Chỉ đưa vào dự đoán các scan có ngày trước thời điểm dự đoán và trước event/censor; loại scan endpoint-day khi chưa biết thứ tự.
4. Đánh giá phương pháp time-dependent Cox, landmark DeepSurv hoặc joint longitudinal-survival model; chọn sau khi xem số event, lịch chụp và giả định.
5. So sánh với static baseline trên cùng participant-level split.

Longitudinal descriptive analysis khả thi dựa trên metadata counts; dynamic prediction chưa sẵn sàng vì thiếu biomarker số và mô hình time-dependent được kiểm định.

## 10. Evaluation and Validation

**`PROPOSED`** Trước khi huấn luyện mô hình survival:

- Kiểm tra một dòng/người, tính hợp lệ của time/event và cohort inclusion.
- Xác minh dữ liệu feature không vượt mốc baseline trong thiết kế static.
- Triển khai và đánh giá CNN + DeepSurv làm mô hình trọng tâm; clinical-only DeepSurv và Cox tuyến tính/PH chỉ là comparator phụ nếu cần.
- Chọn metric có xử lý censoring; không dùng metric phân loại 24 tháng thay thế metric survival.
- Báo cáo calibration và bất định cùng performance discrimination.
- So sánh MRI-only với MRI + clinical trên đúng cùng participant split; có thể bổ sung clinical-only để đo đóng góp của MRI.
- Định nghĩa riêng phân tích cause-specific và cumulative incidence nếu có competing dementia.

Các test hiện có (`tests/test_build_cohort.py`, `tests/test_baselines.py`) kiểm tra một phần logic bằng dữ liệu tổng hợp: event AD đầu tiên, other dementia/uncertain, nhãn 24 tháng, feature baseline, split patient-level và preprocessing train-only. Chúng không kiểm thử CNN + DeepSurv, MRI linkage, competing-risk estimation hay longitudinal time-varying model; không có test nào được chạy lại trong lần tạo tài liệu này.

## 11. Data Leakage and Reproducibility

Các nguyên tắc cho pipeline tương lai:

- Baseline clinical feature không dùng phép đo sau baseline.
- Baseline MRI không muộn hơn baseline và phải thuộc cửa sổ MRI được nhóm duyệt; cửa sổ 90 ngày trước đến hết ngày baseline đang dùng trong audit và chờ phê duyệt.
- CNN preprocessing phải áp dụng nhất quán; mọi tham số được học từ dữ liệu (ví dụ normalization hoặc dimensionality reduction) chỉ fit trong training fold.
- Longitudinal scan phải trước event/censor; endpoint-day scan bị loại nếu chưa xác định được thứ tự thời gian.
- Chia train/validation/test theo người; toàn bộ session của cùng một người phải ở cùng split.
- Fit imputation, missing indicators và scaling chỉ trên train.
- Dùng chung participant split cho các so sánh MRI-only, MRI + clinical và clinical-only.
- Giữ dữ liệu ADNI định danh và ảnh thô ngoài GitHub công khai.

`preprocessing.py` có helper áp dụng split manifest patient-level, nhưng không có manifest survival tái sử dụng trong workspace. README và `run_baselines.py` trỏ tới `results/splits/patient_splits.csv` cho classifier; đường dẫn đó không phải split survival và hiện cũng không có trong workspace. Tỷ lệ 70/15/15, seed 42 và stratification theo `event_type` chỉ là đề xuất lịch sử, chưa được phê duyệt hoặc triển khai.

## 12. Limitations and Pending Decisions

| Vấn đề | Trạng thái | Nội dung cần giải quyết |
|---|---|---|
| Endpoint chính và xác nhận AD (`DXCONFID`) | `PENDING TEAM APPROVAL` | Chốt quy tắc event và sensitivity analysis; code hiện tại không dùng confidence làm điều kiện |
| Uncertain/conflicting diagnosis | `PENDING TEAM APPROVAL` | Code dừng ở bằng chứng không-dementia gần nhất; quyết định có tiếp tục theo dõi hay không |
| Other-cause dementia | `PENDING TEAM APPROVAL` | Xác nhận cách báo cáo cause-specific hazard và có cần cumulative incidence/Fine–Gray |
| Baseline MRI lookback window | `PENDING TEAM APPROVAL` | Xác nhận cửa sổ 90 ngày trước baseline đến hết ngày baseline; số liệu audit hiện tại được tính theo cửa sổ này |
| MRI tie-break baseline | `APPLIED — WORKING PROJECT DECISION` | Manifest v2 chọn candidate −48 ngày thay −50 ngày; không tuyên bố có phê duyệt nhóm riêng |
| Survival participant split | `PENDING TEAM APPROVAL` | Tạo manifest cố định và dùng chung giữa CNN + DeepSurv và các comparator |
| CNN encoder/checkpoint | `PARTIALLY_READY` | Mã nguồn `MedicalNet/` đặt tại thư mục gốc repo; metadata/SHA-256 checkpoint `resnet_18_23dataset.pth` (local-only tại `results/pretrained_weights/`) ghi trong `assets/public/pretrained/README.md` và `configs/preprocessing_config.json`; cần xác minh thêm nguồn tiền xử lý MRI ở mức source code (`NOT_VERIFIED` trong audit) |
| CNN + DeepSurv / Cox cohort input & 5-fold CV | `PARTIALLY_READY` | Artifact 149 người (38 AD events) đã hợp nhất tại `data/processed/` (`mri/`, `brain_masks/`, `embeddings/`, `metadata/`, `multimodal/`) và kết quả 5-fold CV đóng băng nằm tại `docs/audits/colab_5fold/` (`PASS_WITH_CAVEATS`); giá trị gia tăng của MRI chưa được chứng minh và pipeline đầu-cuối cục bộ chưa gộp vào `deepsurv_mlp/` |
| Longitudinal/time-dependent survival | `NOT IMPLEMENTED` | Chưa có feature table lặp theo thời gian hoặc mô hình chuyên dụng |
| Số event trong subset MRI baseline | `DATA_AVAILABLE` | 38 AD trong 150 người; hạn chế quy mô cho mô hình phức tạp và cần đánh giá sự kiện theo split |
| MRI follow-up | `PARTIALLY_READY` | Lịch chụp không đều, thiếu ảnh theo thời gian; availability có thể informative |
| MRI QC/scanner/protocol | `PARTIALLY_READY` | QC được match cho eligible ADNI3 metadata; cần kiểm soát khác biệt scanner/protocol và không suy rộng sang phase khác |

## 13. File and Data Inventory

| File/thư mục | Vai trò | Trạng thái |
|---|---|---|
| [`README.md`](../README.md) | Tổng quan cấu trúc repo, export cohort, trạng thái dữ liệu và hướng nghiên cứu MedicalNet + DeepSurv/Cox; liên kết tới tài liệu canonical này | `IMPLEMENTED` reference |
| [`MedicalNet/`](../MedicalNet/) | Mã nguồn upstream `Tencent/MedicalNet` 3D ResNet (commit `20f76aaab5cac8056eaf50b79ed97c09dbfbd3bd`) đặt tại thư mục gốc repo | `IMPLEMENTED` upstream source |
| [`notebooks/colab_pipeline/original_colab_notebook.ipynb`](../notebooks/colab_pipeline/original_colab_notebook.ipynb) | Notebook Colab gốc (44 cells, đã xóa outputs) chứa toàn bộ pipeline tiền xử lý MRI, trích xuất MedicalNet, 5-fold CV, audit và handover | `IMPLEMENTED` provenance source |
| [`scripts/`](../scripts/) | Khung thư mục cho các script theo giai đoạn (`preprocessing/`, `cohort/`, `feature_extraction/`, `modeling/`, `diagnostics/`, `handover/` — hiện mới tạo cấu trúc thư mục) | `PENDING` scaffold |
| [`assets/public/`](../assets/public/README.md), [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md) | Template MNI152, SynthStrip assets, SHA256SUMS và thông tin checkpoint MedicalNet local-only (`results/pretrained_weights/resnet_18_23dataset.pth`) | `DATA_AVAILABLE` |
| [`configs/preprocessing_config.json`](../configs/preprocessing_config.json) | Cấu hình chuẩn hóa không gian MNI152, crop ứng viên, chuẩn hóa cường độ và metadata MedicalNet / SynthStrip | `DATA_AVAILABLE` |
| [`data/processed/`](../data/processed/DATA_CATALOG.md) | Artifact MRI đã xử lý (`mri/`), masks (`brain_masks/`), embedding MedicalNet 512 chiều (`embeddings/`), clinical (`clinical/`), metadata (`metadata/`) và bảng nối 149 người (`multimodal/`) | `DATA_AVAILABLE`, restricted ADNI derivatives |
| [`docs/audits/colab_5fold/`](audits/colab_5fold/) | Kết quả đóng băng 5-fold CV (`RESULTS_SUMMARY.md`), kiểm toán nhất quán khoa học (`FINAL_SCIENTIFIC_CONSISTENCY_AUDIT.md`) và bản thảo kết quả | `TESTED` (`PASS_WITH_CAVEATS`) |
| [`scientific_report/`](../scientific_report/) | Khung báo cáo LaTeX (`main.tex`), bảng tổng hợp CV, biểu đồ và bản thảo tiếng Việt | `PARTIALLY_READY` |
| [`deepsurv_mlp/build_cohort.py`](../deepsurv_mlp/build_cohort.py) | Baseline, follow-up, event/censor, feature và survival output; cohort export `29Nov2026` đã validation `PASS` | `IMPLEMENTED`, output local-only |
| [`deepsurv_mlp/deepsurv.py`](../deepsurv_mlp/deepsurv.py), [`deepsurv_mlp/run_experiment.py`](../deepsurv_mlp/run_experiment.py) | Clinical-vector DeepSurv và Cox tuyến tính prototype; không nhận ảnh MRI | `IMPLEMENTED`, chưa đánh giá trên ADNI thật |
| [`deepsurv_mlp/preprocessing.py`](../deepsurv_mlp/preprocessing.py) | Split manifest patient-level và imputation/scaling helper | `IMPLEMENTED` |
| [`deepsurv_mlp/run_baselines.py`](../deepsurv_mlp/run_baselines.py) | Logistic Regression / Random Forest cho nhãn 24 tháng | `IMPLEMENTED`, không phải survival |
| [`ml_classification/`](../ml_classification/) | Nhánh phân loại; gồm MLP classifier BCE | `IMPLEMENTED`, không phải DeepSurv |
| [`tests/test_build_cohort.py`](../tests/test_build_cohort.py), [`tests/test_baselines.py`](../tests/test_baselines.py) | Test cohort/preprocessing/classification hiện có | `TESTED` coverage một phần |
| [`data/raw/clinical/DXSUM_29Nov2026.csv`](../data/raw/clinical/DXSUM_29Nov2026.csv) | Nguồn diagnosis và follow-up | `DATA_AVAILABLE`, local-only |
| [`data/raw/clinical/PTDEMOG_29Nov2026.csv`](../data/raw/clinical/PTDEMOG_29Nov2026.csv), [`data/raw/clinical/MMSE_29Nov2026.csv`](../data/raw/clinical/MMSE_29Nov2026.csv), [`data/raw/clinical/ADAS_29Nov2026.csv`](../data/raw/clinical/ADAS_29Nov2026.csv), [`data/raw/clinical/FAQ_29Nov2026.csv`](../data/raw/clinical/FAQ_29Nov2026.csv) | Nguồn sáu clinical features | `DATA_AVAILABLE`, local-only |
| [`data/raw/clinical/CDR_29Nov2026.csv`](../data/raw/clinical/CDR_29Nov2026.csv), [`data/raw/clinical/RMT_APOERES_29Nov2026.csv`](../data/raw/clinical/RMT_APOERES_29Nov2026.csv) | Có dữ liệu nguồn nhưng chưa tích hợp trong feature builder hiện tại | `DATA_AVAILABLE`, chưa tích hợp, local-only |
| [`data/manifests/mri/cohort/ADNI3_3D_T1w_MRI_Cohort_Manifest_10Dec2026.csv`](../data/manifests/mri/cohort/ADNI3_3D_T1w_MRI_Cohort_Manifest_10Dec2026.csv) | Manifest ADNI3 T1w 3D | `DATA_AVAILABLE`, local-only |
| [`data/manifests/mri/baseline/candidates/ADNI3_baseline_MRI_candidates.csv`](../data/manifests/mri/baseline/candidates/ADNI3_baseline_MRI_candidates.csv), [`data/manifests/mri/baseline/selected/ADNI3_selected_MRI_manifest.csv`](../data/manifests/mri/baseline/selected/ADNI3_selected_MRI_manifest.csv) | Baseline candidates and selected series; −48-day tie-break applied over −50 days | `DATA_AVAILABLE`, local-only |
| [`data/reference/mri/qc/MAYOADIRL_MRI_QUALITY_ADNI3_09Dec2026.csv`](../data/reference/mri/qc/MAYOADIRL_MRI_QUALITY_ADNI3_09Dec2026.csv) | QC grade/selection for ADNI3 | `DATA_AVAILABLE`, local-only |
| [`data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/`](../data/raw/mri/dicom/ADNI3_BASELINE_DOWNLOAD_V1/extracted/) | 28,463 extracted DICOM files for 150 selected series | `DATA_AVAILABLE`, extraction audit passed, local-only |
| [`data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/`](../data/processed/mri/nifti/ADNI3_BASELINE_DOWNLOAD_V1/) | 150 validated NIfTI volumes and 150 JSON sidecars | `DATA_AVAILABLE`, conversion complete, local-only |
| [`data/reference/mri/dictionaries/DATADIC_09Dec2026.csv`](../data/reference/mri/dictionaries/DATADIC_09Dec2026.csv) | Data Dictionary cục bộ; có mô tả BSI nhưng không có BSI data table cục bộ | `DATA_AVAILABLE`, local-only |
| [`MRI_BASELINE_MANIFEST_REVIEW.md`](MRI_BASELINE_MANIFEST_REVIEW.md), [`DATA_MIGRATION_REPORT.md`](DATA_MIGRATION_REPORT.md) | Audit manifest/cohort/MRI và báo cáo migration | Bằng chứng hiện hành về dữ liệu MRI và vị trí file |

