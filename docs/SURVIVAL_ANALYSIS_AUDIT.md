# Kiểm toán dữ liệu và pipeline Survival Analysis

## 1. Tổng quan kiểm toán

**Trạng thái: OBSERVED.** Dự án nghiên cứu dự đoán nguy cơ và thời gian tiến triển từ suy giảm nhận thức nhẹ (Mild Cognitive Impairment, MCI) sang bệnh Alzheimer (Alzheimer's disease, AD). Tài liệu này ghi nhận những gì quan sát được trong snapshot ADNI ngày `29Nov2026` và mã hiện có; đây không phải xác nhận lâm sàng hoặc phê duyệt protocol.

Mục tiêu kiểm toán là truy nguyên định nghĩa cohort, chẩn đoán, event và censoring từ dữ liệu thực tế; đối chiếu với `build_cohort.py`; xác định các giới hạn liên quan đến phân tích sống còn và competing risks.

Phạm vi gồm:

- Dữ liệu trong `data/`: `DXSUM`, `ADAS`, `CDR`, `FAQ`, `MMSE`, `PTDEMOG` và `RMT_APOERES`.
- Tài liệu `README.md`, `Quick_Start/ADNI_Quickstart_Guide_20250527.pdf` và `Quick_Start/DATADIC_29Nov2026.csv`.
- Mã `deepsurv_mlp/`, phần phân loại có liên quan trong `ml_classification/`, và các test trong `tests/`.

Phương pháp là đọc mã và dictionary, kiểm tra header/giá trị tổng hợp, rồi tính lại các thống kê cohort trong bộ nhớ theo bộ lọc của `build_followup`. Không in RID, không huấn luyện mô hình, không ghi hoặc sửa dữ liệu. Test được đọc để xác định phạm vi kiểm thử nhưng không chạy trong kiểm toán này.

**Giới hạn:** đây là một snapshot dữ liệu và một lần trích xuất chẩn đoán. Ngày ghi nhận trên DXSUM là ngày đánh giá lâm sàng quan sát được, không phải ngày khởi phát sinh học. Các mã chẩn đoán không cung cấp adjudication lâm sàng hoặc quan hệ nhân quả giữa hai lần chẩn đoán. Không có đánh giá mô hình, PH assumption, hoặc validation ngoài mẫu trong kiểm toán này.

## 2. Repository và dữ liệu

| Tệp | Vai trò quan sát được |
|---|---|
| [`README.md`](../README.md) | Hướng dẫn tạo cohort survival và cohort phân loại 24 tháng; mô tả baseline, đặc trưng và mapping event. |
| [`requirements.txt`](../requirements.txt) | Khai báo NumPy, pandas, scikit-learn, matplotlib, PyTorch và openpyxl; không khai báo thư viện survival chuyên dụng. |
| [`Quick_Start/ADNI_Quickstart_Guide_20250527.pdf`](../Quick_Start/ADNI_Quickstart_Guide_20250527.pdf) | Hướng dẫn tìm Diagnostic Summary và Data Dictionary; khuyến nghị dùng ngày khám phù hợp cho phân tích dọc. |
| [`Quick_Start/DATADIC_29Nov2026.csv`](../Quick_Start/DATADIC_29Nov2026.csv) | Dictionary giải thích mã và mapping theo phase. |
| [`data/DXSUM_29Nov2026.csv`](../data/DXSUM_29Nov2026.csv) | Bảng chẩn đoán dọc; nguồn xác định baseline, AD, dementia khác và lần khám theo dõi. 16.701 dòng, 3.817 RID. |
| [`data/ADAS_29Nov2026.csv`](../data/ADAS_29Nov2026.csv) | Đo ADAS; pipeline dùng `TOTAL13` làm `ADAS13`. 13.388 dòng, 2.974 RID. |
| [`data/MMSE_29Nov2026.csv`](../data/MMSE_29Nov2026.csv) | Đo MMSE; pipeline dùng `MMSCORE`. 15.092 dòng, 4.668 RID. |
| [`data/FAQ_29Nov2026.csv`](../data/FAQ_29Nov2026.csv) | Đo Functional Activities Questionnaire; pipeline dùng `FAQTOTAL`. 13.928 dòng, 3.066 RID. |
| [`data/PTDEMOG_29Nov2026.csv`](../data/PTDEMOG_29Nov2026.csv) | Nhân khẩu học; pipeline dùng `PTDOBYY`, `PTGENDER`, `PTEDUCAT`. 6.262 dòng, 4.974 RID. |
| [`data/CDR_29Nov2026.csv`](../data/CDR_29Nov2026.csv) | Bảng CDR có sẵn; không được `build_cohort.py` dùng làm feature hay outcome. 15.242 dòng, 4.412 RID. |
| [`data/RMT_APOERES_29Nov2026.csv`](../data/RMT_APOERES_29Nov2026.csv) | Bảng genotype có 1.108 dòng và các cột `PHASE`, `ADNIOnlineID`, `GENOTYPE`, `update_stamp`; không có `RID`, nên chưa có khóa nối RID được xác minh. Pipeline hiện không dùng bảng này. |
| [`deepsurv_mlp/build_cohort.py`](../deepsurv_mlp/build_cohort.py) | Tạo dữ liệu một dòng/người cho survival và nhãn phân loại 24 tháng. |
| [`deepsurv_mlp/preprocessing.py`](../deepsurv_mlp/preprocessing.py) | Áp dụng manifest chia tập cố định theo bệnh nhân và dựng pipeline imputation/scale. |
| [`deepsurv_mlp/run_baselines.py`](../deepsurv_mlp/run_baselines.py) | Logistic Regression và Random Forest cho nhãn 24 tháng; không phải mô hình survival. |
| [`tests/test_build_cohort.py`](../tests/test_build_cohort.py) | Tạo dữ liệu giả lập tạm thời để test event AD đầu tiên, competing dementia, nhãn 24 tháng và feature baseline. |
| [`tests/test_baselines.py`](../tests/test_baselines.py) | Test split cố định, phát hiện RID trùng/thiếu, và preprocessing chỉ fit trên train. |
| [`ml_classification/README.md`](../ml_classification/README.md) | Hướng dẫn phân loại tại horizon H; mô tả phần Cox/DeepSurv là phần việc dự kiến của TV4, không chứng minh đã có triển khai. |
| [`ml_classification/common.py`](../ml_classification/common.py) | Chia tập, nhãn hóa theo horizon, preprocessing và đánh giá classifier. |
| [`ml_classification/datasets.py`](../ml_classification/datasets.py) | Phát hiện/chọn CSV đầu vào; dữ liệu thật phải có `time` và `event`. |
| [`ml_classification/logistic_regression.py`](../ml_classification/logistic_regression.py) | Wrapper Logistic Regression cho phân loại. |
| [`ml_classification/random_forest.py`](../ml_classification/random_forest.py) | Wrapper Random Forest cho phân loại. |
| [`ml_classification/mlp_model.py`](../ml_classification/mlp_model.py) | MLP phân loại nhị phân bằng BCE; phần mô tả xác nhận không dùng Cox loss. |
| [`ml_classification/run_all.py`](../ml_classification/run_all.py) | Chạy ba classifier trên cùng cohort/horizon. |
| [`ml_classification/synthetic_data.py`](../ml_classification/synthetic_data.py) | Dữ liệu giả lập để kiểm tra classifier; không phải dữ liệu ADNI thật. |

## 3. Data Dictionary chẩn đoán

### Các trường và mã đã xác minh

| Trường | Ý nghĩa/mã trong Data Dictionary và dữ liệu hiện tại |
|---|---|
| `RID` | Mã bệnh nhân dùng để nhóm longitudinal records; báo cáo này không hiển thị giá trị RID. |
| `VISCODE`, `VISCODE2` | Visit codes. `build_cohort.py` dùng `VISCODE2 == 'bl'` để chọn baseline. |
| `EXAMDATE` | Ngày chẩn đoán/đánh giá trong DXSUM; được dùng sắp xếp lịch sử và tính thời gian. |
| `DIAGNOSIS` | Trong ADNI3/ADNI4: `1=CN`, `2=MCI`, `3=Dementia`; TEAM có `10=TEAM_NODX`. Code chỉ nhận `1/2/3`. |
| `DXCURREN` | Trường lịch sử ADNI1: `1=NL`, `2=MCI`, `3=AD`; Data Dictionary ghi đã map sang `DIAGNOSIS` và không còn trong final dataset. |
| `DXCHANGE` | Trường ADNI GO/ADNI2 mô tả ổn định, chuyển đổi hoặc reversion. Mapping sang `DIAGNOSIS`: `1,7,9 → 1`; `2,4,8 → 2`; `3,5,6 → 3`. Không có trong header DXSUM snapshot hiện tại. |
| `DXAD` | ADNI1: `1=Yes` cho Alzheimer. |
| `DXAPP` | ADNI1 và các phase sau: `1=Probable`, `2=Possible` nếu AD/dementia do AD. |
| `DXDDUE` | Từ ADNIGO trở đi: `1=Dementia due to Alzheimer's Disease`; `2=Dementia due to other etiology`. |
| `DXOTHDEM` | ADNI1: cờ “Other Dementia (not Alzheimer's Disease)”, `1=Yes`. |
| `DXODES` | Mã subtype dementia nguyên nhân khác theo phase; danh sách cụ thể thay đổi hoặc được harmonize giữa các phase. |
| `DXOTHDES` | Không thấy trường này trong header DXSUM snapshot; không dùng để diễn giải `DXODES=14`. |
| `DXCONFID` | ADNI1 confidence: `1=Uncertain`, `2=Mildly`, `3=Moderately`, `4=Highly Confident`. Đây là confidence, không phải một lần xác nhận ở lần khám sau. |

Các mapping legacy nằm trong các dòng Data Dictionary về [`DXCURREN`, `DXAD`, `DXAPP`, `DXOTHDEM`, `DXODES`, `DXCONFID`](../Quick_Start/DATADIC_29Nov2026.csv#L28104-L28139); mapping `DXCHANGE`/`DXDDUE` được ghi cho ADNIGO và ADNI2 ([dòng 28149–28196](../Quick_Start/DATADIC_29Nov2026.csv#L28149-L28196)); `DIAGNOSIS` chung CN/MCI/dementia được ghi cho ADNI3/ADNI4 ([dòng 28238–28254](../Quick_Start/DATADIC_29Nov2026.csv#L28238-L28254)).

**Điểm cần giữ rõ:** cùng mã `3` không đồng nghĩa cùng khái niệm ở mọi phase. `DXCURREN=3` lịch sử ADNI1 được mô tả là AD, trong khi `DIAGNOSIS=3` ở ADNI3/ADNI4 là generic dementia. Vì vậy không thể dùng riêng `DIAGNOSIS=3` để gán event AD.

### Mapping qualifying AD trong code hiện tại

`diagnosis_status()` thực hiện:

- **ADNI1:** nếu `DXOTHDEM=1`, phân loại other dementia; nếu không, chỉ nhận AD khi `DXAD=1` và `DXAPP∈{1,2}`.
- **Các phase còn lại:** `DXDDUE=1` là AD; `DXDDUE=2` là other dementia.
- `DIAGNOSIS != 3` thành `no_dementia`; `DIAGNOSIS=3` nhưng không có mã nguyên nhân đủ rõ thành `uncertain_diagnosis`.

Đây là logic thực tế ở [`build_cohort.py:71–84`](../deepsurv_mlp/build_cohort.py#L71-L84), không phải kết luận rằng chẩn đoán đã được xác nhận độc lập. Trong cohort, 1/403 người có `DXCONFID=1` ở dòng event đầu tiên; hiện tại code không dùng confidence làm điều kiện loại. Các số event trong tài liệu này phản ánh code hiện tại; chưa tính lại theo đề xuất coi assessment này là unresolved.

Với ADNIGO trở đi, code hiện tại chấp nhận `DIAGNOSIS=3` và `DXDDUE=1` mà không bắt buộc `DXAPP`. Đây là hành vi code phù hợp với mapping đã kiểm chứng; `DXAPP` lưu likelihood probable/possible nhưng không thay thế trường nguyên nhân `DXDDUE`.

`DXODES` phân biệt được một phần nguyên nhân khác. Trong 33 dòng other-dementia của cohort, các mã quan sát được là `14` (15 dòng), `1` (8), `9` (4), `12` (3), `4` (2), `6` (1). `14` là “Other (specify)”; không có `DXOTHDES` trong DXSUM để khôi phục nội dung tự do.

## 4. Phát hiện về xây dựng cohort

### Cohort và điều kiện loại

Baseline là ngày sớm nhất có `VISCODE2='bl'` và `DIAGNOSIS='2'` ([`build_cohort.py:94–98`](../deepsurv_mlp/build_cohort.py#L94-L98)). Mã loại những người có trạng thái khác `no_dementia` vào hoặc trước baseline ([dòng 104–106](../deepsurv_mlp/build_cohort.py#L104-L106)); tiền sử CN/MCI được gom cùng trạng thái không dementia.

| Kết quả | Số người |
|---|---:|
| Baseline MCI candidate | 1.287 |
| Loại do AD trước baseline | 2 |
| Loại do không có positive follow-up | 131 |
| Cohort survival giữ lại | **1.154** |

Trong cohort 1.154 người: 630 có tiền sử MCI, 17 có tiền sử CN, 507 không có tiền sử CN/MCI; 647/1.154 có ít nhất một lần CN hoặc MCI trước baseline. Người có CN/MCI trước baseline không bị loại.

131 trường hợp không có ngày DXSUM hợp lệ sau baseline: 129 không có visit DXSUM có ngày sau baseline; 2 có visit code `m12`/`m30` nhưng cả `EXAMDATE` và `DIAGNOSIS` trống. Không trường hợp nào có event cùng ngày baseline, dated visit sau baseline nhưng chỉ uncertain, hoặc dated follow-up có QC/diagnosis không hợp lệ. Tất cả đều không có duration dương.

Đặc trưng baseline của nhóm 131 bị loại có tuổi trung bình 70,85 (1 thiếu), `PTGENDER=2` 56,5% (1 thiếu), ADAS13 trung bình 15,19 và FAQ trung bình 3,44; các số tương ứng ở nhóm giữ lại là 73,0, 41,1%, 16,58 và 3,27. Đây là mô tả không điều chỉnh; khác biệt không chứng minh nguyên nhân mất theo dõi.

### Các chuỗi chẩn đoán quan sát được

Đếm trên 1.154 người, bắt đầu bằng MCI baseline, theo các ngày DXSUM hợp lệ; các trạng thái lặp liên tiếp được gộp khi đếm chuỗi chuyển trạng thái.

| Chuỗi | Số người |
|---|---:|
| MCI → CN → MCI | 46 |
| MCI → CN → AD, chuyển trạng thái kế tiếp trực tiếp | 1 |
| MCI → CN → AD theo thứ tự, có thể xen MCI | 5 |
| Trong 5 chuỗi trên: MCI → CN → MCI → AD | 4 |
| Sau AD đầu tiên, có CN hoặc MCI ở lần khám sau | 24 |

Các nhóm “5 theo thứ tự” và “4 có MCI xen giữa” **chồng lấp**, không cộng chúng như hai nhóm độc lập. Reversion sau event không xóa event nếu endpoint là time-to-first AD.

## 5. Event AD và chẩn đoán lặp

Trong lịch sử sau baseline của cohort có **1.161 dòng qualifying AD**, thuộc **409 người**. Trong 409 người đó, 274 có từ hai dòng AD trở lên; các lần ghi nhận lặp nằm ở những ngày khác nhau. Con số 752 người có nhiều dòng AD được tính trên toàn bộ DXSUM snapshot, không phải cohort baseline MCI.

Endpoint A hiện tại chọn ngày đầu tiên có trạng thái AD sau baseline. Có 403 người có AD là event terminal đầu tiên; sáu người còn lại trong nhóm 409 có Other dementia trước rồi mới có AD. Một người có nhiều dòng AD cùng ngày không tạo thành nhiều event ở cấp bệnh nhân.

## 6. Other dementia và competing events

Có 23/1.154 người có ít nhất một bản ghi other dementia, tổng cộng 33 dòng:

- 19 người có Other là terminal event theo logic hiện tại.
- Trong 19 người này, 6 người có AD ở lần khám sau; 13 người không có AD về sau trong snapshot.
- 4 người có AD trước rồi mới có bản ghi Other về sau; event đầu tiên của họ vẫn là AD.
- Trong 6 chuỗi Other → AD, 4 là chuyển tiếp kế tiếp trực tiếp; 2 có chẩn đoán xen giữa.

Ở 13 người không có AD về sau, sáu người có DXSUM date sau Other (các dòng sau đó vẫn ghi Other); bảy người không có ngày chẩn đoán DXSUM sau Other.

`DXODES` cung cấp subtype cho một phần các trường hợp Other, nhưng 15/33 dòng dùng mã `14=Other (specify)` và không có `DXOTHDES` trong snapshot. `build_cohort.py` hiện gộp Other thành một trạng thái, không phân tích subtype.

## 7. Uncertain diagnosis và censoring

Trong cohort có một dòng generic dementia không đủ mã nguyên nhân để phân loại thành AD hay Other; dòng này xuất hiện sau một AD event đã được xác định. Không có uncertain/conflicting record trước event AD đầu tiên; không quan sát thấy ngày có nhiều mã chẩn đoán mâu thuẫn trong cohort.

`build_followup()` cập nhật ngày theo dõi cuối ở mỗi ngày `no_dementia`; dừng tại AD hoặc Other; nếu gặp uncertain/conflict thì dùng ngày `result.end` trước đó và dừng ([`build_cohort.py:108–121`](../deepsurv_mlp/build_cohort.py#L108-L121)). Vì vậy nếu một uncertain/conflict xảy ra trước chẩn đoán rõ ở ngày sau, mã hiện tại sẽ bỏ qua chẩn đoán rõ về sau. Tình huống đó không gây đổi event trong cohort hiện tại, nhưng quy tắc cần được quyết định trước khi thêm dữ liệu/phiên bản khác.

Kết quả hiện tại: 403 AD, 19 Other dementia và 732 censor thông thường. Trong file `adni_baseline.csv`, event nhị phân không giữ riêng event type của Other.

### Quy tắc phương pháp đang đề xuất — không phải kết quả code hiện tại

**PROPOSED, chưa được nhóm phê duyệt:**

- ADNI1 có qualifying `DXAD=1`/`DXAPP∈{1,2}` nhưng `DXCONFID=1` được xem là unresolved trong primary analysis. Tiếp tục theo dõi; dùng lần sau đủ điều kiện và không còn unresolved để xác định AD/competing event. Sensitivity analysis chấp nhận event ADNI1 ban đầu bất kể `DXCONFID=1`.
- Ở phase sau ADNI1, `DIAGNOSIS=3` và `DXDDUE=1` đủ điều kiện AD. `DXAPP` là thông tin hỗ trợ; thiếu `DXAPP` không tự loại event nếu `DXDDUE=1`.
- Uncertain hoặc conflict không tự động kết thúc follow-up. Tiếp tục các assessment hợp lệ; lấy event AD/competing đầu tiên rõ ràng. Nếu chưa được giải quyết đến cuối quan sát, censor tại assessment không-event đáng tin cậy gần nhất. Không phân xử conflict cùng ngày bằng thứ tự dòng.
- Với `DIAGNOSIS=3` và `DXDDUE=2`, phân loại Other-cause dementia competing event kể cả khi `DXODES=14`; subtype được ghi là unspecified. Không suy diễn subtype từ mã 14. Nếu không xác lập được etiology, trạng thái là unresolved, không tự gán competing event.
- Patient split dự kiến 70/15/15, stratify theo `event_type`, seed 42, manifest `data/splits/survival_split_manifest.csv`; cùng assignment cho Cox, DeepSurv và MRI. Đây là đề xuất, chưa triển khai và chưa tạo manifest.

## 8. Kiểm toán pipeline hiện có

### `deepsurv_mlp/`

- [`build_cohort.py`](../deepsurv_mlp/build_cohort.py): đọc DXSUM, xác định baseline và first qualifying diagnosis, trích đặc trưng trước baseline, ghi `time` và `event`. Thời gian là ngày chia 30,4375 nhưng hiện được làm tròn 8 chữ số (`build_cohort.py:192–193`). Nó tạo thêm nhãn `event_24m`; nhãn này là phân loại horizon, không phải survival outcome.
- Đặc trưng tier đang dùng là `AGE`, `SEX`, `EDU`, `MMSE`, `ADAS13`, `FAQ` (`build_cohort.py:18–28`). MMSE/ADAS13/FAQ lấy lần đo hợp lệ gần nhất trong 90 ngày trước đến hết baseline (`build_cohort.py:15,125–159`); demographics chỉ dùng thông tin đến baseline (`build_cohort.py:160–181`). Không thấy feature sau baseline trong pipeline này.
- Cohort hiện có thiếu MMSE ở 185/1.154, ADAS13 ở 83/1.154, FAQ ở 110/1.154; `AGE`, `SEX`, `EDU` đủ trong 1.154 người.
- File survival output chỉ có `event` nhị phân; không đủ để tái tạo Aalen–Johansen/Fine–Gray nếu không bổ sung event type.
- [`preprocessing.py`](../deepsurv_mlp/preprocessing.py): có hỗ trợ split cố định theo patient ID và pipeline median imputation/indicator/scaling. Manifest mặc định được nhắc trong README nhưng không có trong các file hiện diện của repository audit.
- [`run_baselines.py`](../deepsurv_mlp/run_baselines.py): chỉ train Logistic Regression và Random Forest cho `event_24m`; chọn tham số trên validation và báo metric classification. Không phải Cox hoặc DeepSurv.

### `ml_classification/` và tests

- [`common.py:88–108`](../ml_classification/common.py#L88-L108) chia dữ liệu classifier mặc định theo tỷ lệ 60/20/20, stratify theo `event`, rồi chuyển `time/event` thành nhãn tại horizon H và fit imputation/scaling trên train. Đây là phân loại nhị phân; censor trước H bị loại chứ không được đưa vào loss survival. [`ml_classification/README.md:61`](../ml_classification/README.md#L61) cũng ghi tỷ lệ 60/20/20.
- README phân loại nói cách chia ban đầu trùng với `run_experiment.py`, nhưng không có `run_experiment.py` trong repository hiện tại. Điều đó không xác nhận rằng split survival hiện dùng 60/20/20 hay đang dùng chung manifest với classifier.
- [`mlp_model.py:8–9`](../ml_classification/mlp_model.py#L8-L9) nêu rõ MLP là binary classifier và không dùng Cox loss. Logistic Regression, Random Forest và MLP ở đây không phải survival models.
- [`test_build_cohort.py:81–101`](../tests/test_build_cohort.py#L81-L101) kiểm tra first AD, censor Other/unknown, nhãn 24 tháng và feature baseline bằng dữ liệu giả lập. [`test_baselines.py`](../tests/test_baselines.py) kiểm tra split và preprocessing.
- Test hiện có không xác nhận mọi chuỗi ADNI thực, không kiểm thử event type competing-risk ở output, không kiểm thử định nghĩa protocol cuối cùng. Test không được chạy trong kiểm toán này.

## 9. Kết luận kiểm toán

**Đã xác minh (OBSERVED):** cohort positive-follow-up có 1.154 người; baseline và mapping phase-specific có thể truy nguyên; 403 event AD đầu tiên, 19 Other terminal events, 732 ordinary censor; có reversion và Other → AD thực tế; đặc trưng hiện tại chỉ là baseline Tier A.

**Chưa có trong repository:** Kaplan–Meier, Aalen–Johansen, Cox PH, DeepSurv/Cox neural loss, kiểm tra proportional hazards và đánh giá survival có censoring. Tên thư mục `deepsurv_mlp/` không đồng nghĩa các mô hình này đã được triển khai.

**Còn cần quyết định:** phê duyệt endpoint A mà Member 4 đã chọn; quy tắc `DXCONFID=1` và sensitivity analysis; cách tiếp tục theo dõi sau uncertain/conflict; quy tắc etiology/subtype cho competing event; patient split survival 70/15/15; và có thống nhất split này với classifier 60/20/20 hay không. Các nội dung này là **PROPOSED**, không phải phát hiện thực nghiệm hoặc quyết định đã được toàn nhóm phê duyệt; chi tiết nằm trong [`SURVIVAL_ANALYSIS_PROTOCOL.md`](./SURVIVAL_ANALYSIS_PROTOCOL.md).
