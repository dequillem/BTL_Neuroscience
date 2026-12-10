# Đề xuất protocol Survival Analysis

> **Trạng thái:** Đây là đặc tả **PROPOSED**, chưa có bằng chứng Member 1/3/4 hoặc toàn nhóm đã phê duyệt. Các số liệu có nhãn **OBSERVED** là kết quả kiểm toán snapshot hiện tại. **CONFIRMED** chỉ được dùng sau khi có quyết định rõ ràng của nhóm; hiện chưa có quyết định nào được ghi nhận là CONFIRMED.
>
> **Quyết định được ghi nhận:** Member 4 đã chọn endpoint A làm endpoint chính. Đây vẫn là lựa chọn **PROPOSED** cho đến khi toàn nhóm phê duyệt. Mọi quy tắc mới trong tài liệu này cũng mang trạng thái **PROPOSED**, trừ khi được cập nhật sau xác nhận của nhóm.

## 1. Mục tiêu nghiên cứu

**PROPOSED.** Với người được chẩn đoán MCI tại baseline, ước lượng nguy cơ và thời gian đến lần đầu ghi nhận chẩn đoán sa sút trí tuệ do Alzheimer (AD). Đơn vị phân tích là một người; thời gian bắt đầu từ ngày baseline.

- **Quần thể dự đoán:** người có `VISCODE2='bl'`, `DIAGNOSIS=2` và có positive follow-up.
- **Time origin:** `baseline_date`, theo ngày DXSUM sớm nhất đáp ứng baseline rule.
- **Event quan tâm:** lần đầu có bằng chứng AD theo mapping phase ở Mục 5.
- **Right censoring:** chưa có event AD đến ngày kết thúc theo dõi hợp lệ.
- **Competing event:** dementia do nguyên nhân khác xảy ra trước AD, nếu nhóm chọn endpoint A.

Protocol này ước lượng thời gian đến **ngày chẩn đoán quan sát được**, không phải thời gian khởi phát sinh học. Do chỉ biết trạng thái tại các lần khám, event onset nằm giữa lần đánh giá không dementia cuối cùng và lần đầu chẩn đoán AD; dữ liệu có tính chất **interval-censored**. Phân tích Cox chuẩn coi ngày chẩn đoán là event time quan sát được, nên đây là xấp xỉ cần nêu trong báo cáo.

## 2. Dataset và nguồn feature

| Nguồn | Vai trò đã xác minh | Trạng thái sử dụng |
|---|---|---|
| `data/DXSUM_29Nov2026.csv` | Lịch sử chẩn đoán, phase, visit code, ngày khám; nguồn cohort/outcome. | Đang dùng trong `build_cohort.py`. |
| `data/MMSE_29Nov2026.csv` | `MMSCORE`. | Tier A hiện tại. |
| `data/ADAS_29Nov2026.csv` | `TOTAL13`, được đổi tên thành `ADAS13`. | Tier A hiện tại. |
| `data/FAQ_29Nov2026.csv` | `FAQTOTAL`. | Tier A hiện tại. |
| `data/PTDEMOG_29Nov2026.csv` | Năm sinh, giới tính, học vấn. | Tier A hiện tại: `AGE`, `SEX`, `EDU`. |
| `data/CDR_29Nov2026.csv` | CDR có trong repository. | Chưa được `build_cohort.py` tích hợp. |
| `data/RMT_APOERES_29Nov2026.csv` | Có `ADNIOnlineID` và `GENOTYPE`, không có `RID`. | Chưa tích hợp; không coi APOE feature là sẵn sàng nối. |

**OBSERVED:** đặc trưng hiện tại là `AGE`, `SEX`, `EDU`, `MMSE`, `ADAS13`, `FAQ` (`deepsurv_mlp/build_cohort.py:18–28`). MMSE/ADAS13/FAQ dùng phép đo hợp lệ gần nhất trong vòng 90 ngày trước baseline đến hết baseline; nhân khẩu học lấy thông tin hợp lệ mới nhất đến baseline. Tuổi tính bằng năm baseline trừ năm sinh. Tỷ lệ thiếu trong cohort 1.154 người: MMSE 185, ADAS13 83, FAQ 110; AGE/SEX/EDU không thiếu.

**PROPOSED:** chỉ sử dụng feature có ngày thu thập không muộn hơn `baseline_date`. CDR/APOE có thể được xem xét sau khi xác minh liên kết RID, định nghĩa thời điểm và completeness; không thêm chúng chỉ vì file tồn tại.

## 3. Định nghĩa cohort

**PROPOSED — baseline eligibility**

1. Chọn ngày sớm nhất có `VISCODE2='bl'` và `DIAGNOSIS='2'`.
2. Giữ bệnh nhân có tiền sử CN hoặc MCI trước baseline; không yêu cầu toàn bộ lịch sử trước đó phải là MCI.
3. Loại bệnh nhân có qualifying AD trước hoặc tại baseline để đảm bảo event là incident; bản ghi cùng ngày mâu thuẫn cần adjudication trước khi quyết định eligibility.
4. Chỉ đưa vào primary survival cohort khi có positive follow-up time.
5. Ghi riêng số bị loại và lý do, không gán thành nhãn âm.

**OBSERVED:** snapshot hiện tại có 1.287 baseline-MCI candidates; 2 bị loại do AD trước baseline; 131 không có positive follow-up; cohort cuối 1.154. Trong cohort cuối, 630 có tiền sử MCI, 17 có tiền sử CN, 507 không có tiền sử CN/MCI; tổng 647 có tiền sử CN hoặc MCI.

**PENDING:** code hiện loại trạng thái không phải `no_dementia` trước hoặc tại baseline. Hai trường hợp bị loại thực tế đều có AD trước baseline; chưa kiểm chứng cách xử lý người có Other dementia hoặc uncertain trước baseline ở phiên bản dữ liệu khác. Protocol nên loại definite prior dementia theo định nghĩa incident; tiền sử không rõ cần được adjudicate hoặc xử lý theo quy tắc được duyệt, không tự động gộp với AD.

131 người không có thời gian dương gồm 129 không có DXSUM date sau baseline và 2 visit code sau baseline nhưng `EXAMDATE` lẫn `DIAGNOSIS` trống. Nếu khôi phục được ngày/chẩn đoán xác thực, đánh giá lại eligibility; nếu không, không tạo event/censor giả.

## 4. Time origin, ngày kết thúc và duration

Định nghĩa các biến:

- `baseline_date`: ngày DXSUM của baseline MCI đủ điều kiện.
- `event_date`: ngày đầu tiên có qualifying AD (endpoint A hoặc B theo lựa chọn).
- `last_followup_date`: ngày cuối cùng có trạng thái/chẩn đoán hợp lệ phục vụ protocol.
- `end_date`: `event_date` nếu event xảy ra; nếu không, censoring date.
- `duration_months`:

```text
duration_months = (end_date - baseline_date).days / 30.4375
```

**PROPOSED:** không làm tròn duration trong dữ liệu phân tích. **OBSERVED:** `build_cohort.py` hiện làm tròn `time` đến 8 chữ số (`deepsurv_mlp/build_cohort.py:192–193`); thay đổi đó cần thực hiện khi cập nhật pipeline. Ngày đánh giá là ngày chẩn đoán được ghi nhận chứ không phải ngày khởi phát bệnh.

**PENDING:** cân nhắc phương pháp interval-censored nếu mục tiêu/khả năng triển khai cho phép. Nếu Cox/DeepSurv tiêu chuẩn được chọn, báo cáo rõ rằng ngày event được xấp xỉ bằng ngày khám đầu tiên ghi AD.

## 5. Định nghĩa event AD

**PROPOSED:** không dùng `DIAGNOSIS=3` đơn độc làm AD event. Yêu cầu mã cho thấy nguyên nhân Alzheimer:

| Phase | Điều kiện event hiện tại | Mapping đã xác minh |
|---|---|---|
| ADNI1 | `DIAGNOSIS=3`, `DXOTHDEM != 1`, `DXAD=1` và `DXAPP∈{1,2}`. | `DXAD=1` là AD; `DXAPP=1/2` là probable/possible. |
| ADNIGO, ADNI2, ADNI3, ADNI4 | `DIAGNOSIS=3` và `DXDDUE=1`. | `DXDDUE=1` dementia due to AD; `2` due to other etiology. |

Các mô tả/mã nằm trong [`DATADIC_29Nov2026.csv`](../Quick_Start/DATADIC_29Nov2026.csv#L28104-L28268); điều kiện triển khai hiện tại nằm trong [`diagnosis_status()`](../deepsurv_mlp/build_cohort.py#L71-L84). `DXCURREN`/`DXCHANGE` là các trường nguồn lịch sử được Data Dictionary ghi là đã map vào `DIAGNOSIS` và bị loại khỏi final dataset; trong dữ liệu hiện tại cần dùng các cột thực sự có mặt.

**PROPOSED rules, awaiting team approval:**

- **ADNI1 — primary:** nếu bản ghi thỏa `DXAD=1` và `DXAPP∈{1,2}` nhưng `DXCONFID=1`, coi assessment đó là unresolved, không lấy làm event tại thời điểm đó và tiếp tục follow-up. Event là lần sau đầu tiên có qualifying AD đáng tin cậy; assessment ADNI1 về sau vẫn có `DXCONFID=1` tiếp tục được coi unresolved. Nếu chưa có chẩn đoán rõ đến cuối quan sát, áp dụng quy tắc censor tại Mục 6.
- **ADNI1 — sensitivity:** chạy phân tích chấp nhận qualifying AD ban đầu bất kể `DXCONFID=1`.
- **ADNIGO/ADNI2/ADNI3/ADNI4:** `DIAGNOSIS=3` và `DXDDUE=1` đủ làm qualifying AD. `DXAPP` là thông tin hỗ trợ; thiếu `DXAPP` không tự loại event khi `DXDDUE=1`.
- Kiểm tra phase-by-phase vẫn phải giữ phân biệt generic dementia với AD; `DXDDUE=2` không phải AD.

## 6. Xử lý diagnosis reversion

**PROPOSED:**

- Baseline không thay đổi khi bệnh nhân tạm thời có CN sau MCI.
- MCI → CN → MCI tiếp tục thuộc risk set từ baseline; CN không tự động censor.
- MCI → CN → MCI → AD có event tại ngày AD đầu tiên đủ điều kiện.
- Sau qualifying AD đầu tiên, chẩn đoán quay về MCI/CN không xóa event vì endpoint là time-to-first AD.
- Uncertain/conflict không tự động kết thúc follow-up. Tiếp tục kiểm tra các assessment chẩn đoán hợp lệ ở các ngày sau; dùng event AD hoặc competing event rõ đầu tiên tiếp theo.
- Nếu uncertainty/conflict chưa được giải quyết đến cuối quan sát, censor tại assessment không-event đáng tin cậy gần nhất.
- Không giải quyết diagnosis conflict cùng ngày bằng thứ tự dòng hoặc chọn ngẫu nhiên một bản ghi. Coi ngày đó unresolved và tiếp tục follow-up; nếu vẫn chưa rõ đến cuối quan sát thì censor theo quy tắc trên.

**OBSERVED:** có 46 người MCI → CN → MCI; 24 người có MCI/CN sau first AD. Có một generic dementia uncertain record trong cohort, nhưng nó xuất hiện sau AD đầu tiên; không có uncertain/conflict trước first AD và không có same-day conflicting diagnosis codes quan sát được.

Các quy tắc trên giả định câu hỏi là thời gian từ MCI baseline đến **lần đầu** chẩn đoán AD, không phải mô hình trạng thái bệnh theo chuỗi.

## 7. Competing risks — endpoint A đề xuất chính

**PROPOSED — endpoint chính do Member 4 lựa chọn:** thời gian đến dementia do AD đầu tiên; Other-cause dementia xuất hiện trước là competing event. Chỉ chuyển thành **CONFIRMED** sau khi toàn nhóm phê duyệt.

| `event_type` | Ý nghĩa |
|---:|---|
| 0 | Censor thông thường: chưa có AD/Other trước lần theo dõi cuối |
| 1 | Qualifying AD event |
| 2 | Other-cause dementia competing event trước AD |

**OBSERVED accounting theo code hiện tại:** 403 AD + 19 Other dementia + 732 censor thông thường = 1.154 người. Sáu trong 19 trường hợp Other đầu tiên có AD ở lần khám sau; 13 không có AD quan sát về sau. Đây không phải accounting đã tính lại theo các quy tắc PROPOSED `DXCONFID=1`/unresolved; không suy ra số mới trước khi chạy lại cohort sau khi protocol được duyệt.

**PROPOSED mapping competing event:** với `DIAGNOSIS=3` và `DXDDUE=2`, ghi `event_type=2` kể cả khi `DXODES=14`; subtype là unspecified, không suy diễn thành một dementia cụ thể. Nếu không xác lập được etiology (ví dụ thiếu/không rõ `DXDDUE`), ghi assessment unresolved, không tự động gán competing event.

**Phân tích đề xuất:**

- Kaplan–Meier có thể mô tả cause-specific/net survival khi competing event được censor, nhưng không diễn giải đường đó là xác suất tích lũy AD trong hiện diện competing risks.
- Aalen–Johansen để ước lượng cumulative incidence của AD và Other dementia.
- Cause-specific Cox cho cause-specific hazard AD (có thể fit riêng cause hazard Other nếu cần).
- Fine–Gray là lựa chọn bổ sung nếu mục tiêu là subdistribution hazard và quy mô/dữ liệu hỗ trợ.

**Lý do:** nếu Other được coi như censor trong Kaplan–Meier thông thường, giả định không có competing cause không được phản ánh trong cumulative incidence thực tế; estimator đó không trực tiếp cho xác suất AD trước competing event.

**Implementation note:** cohort output hiện chỉ có event nhị phân. Cần giữ `event_type` riêng để chạy Aalen–Johansen/Fine–Gray và báo cáo đúng event accounting.

## 8. Sensitivity analysis — endpoint B

**PROPOSED sensitivity analysis:** endpoint B là thời gian từ baseline đến lần đầu ghi nhận AD, kể cả sau một chẩn đoán Other dementia trước đó. Other không chấm dứt follow-up; tiếp tục đọc DXSUM đến AD hoặc lần theo dõi cuối. B không phải endpoint chính; phạm vi sensitivity analysis vẫn cần nhóm xác nhận.

**OBSERVED accounting nếu áp dụng B lên lịch sử hiện tại, theo mapping code hiện tại:**

- AD: **409** (403 hiện tại + 6 AD được ghi sau Other).
- Competing event: **0** theo định nghĩa B.
- Censor thông thường: **745** (732 hiện tại + 13 Other trước nhưng không có AD về sau).

Trong 13 người không có AD về sau, 6 có ngày DXSUM sau Other và tiếp tục ghi Other; 7 không có ngày DXSUM sau Other. Với B, họ được censor ở lần theo dõi cuối có ngày hợp lệ, không tự động censor tại ngày Other nếu còn dữ liệu sau đó.

B đo “AD được ghi nhận về sau trong cohort khởi đầu ở MCI”, không nhất thiết là tiến triển trực tiếp từ MCI sang AD. Đây là sensitivity analysis đề xuất, không phải primary endpoint. Số đếm trên là accounting theo code/mapping hiện tại; quy tắc `DXCONFID=1` mới có thể làm thay đổi kết quả khi chạy lại.

## 9. Định nghĩa feature baseline và ngăn leakage

**PROPOSED:** chỉ dùng feature được đo không muộn hơn `baseline_date`.

**OBSERVED trong code hiện tại:**

- MMSE=`MMSCORE`, ADAS13=`TOTAL13`, FAQ=`FAQTOTAL`; lấy quan sát hợp lệ mới nhất từ 90 ngày trước đến hết baseline (`deepsurv_mlp/build_cohort.py:15,23–27,125–159`).
- AGE/SEX/EDU lấy giá trị hợp lệ mới nhất đến baseline. Tuổi là chênh lệch năm baseline và năm sinh.
- Không phát hiện dùng giá trị sau baseline trong Tier A.
- CDR chưa được dùng; APOE chưa nối được theo RID.
- Thiếu feature: MMSE 185, ADAS13 83, FAQ 110 trên N=1.154.

**Quy tắc đề xuất:**

1. Chặn mọi feature có ngày sau baseline để tránh future-information leakage.
2. Fit imputation, scaling, feature selection và mọi transformation chỉ trên train.
3. RID chỉ làm khóa nhóm/split, không làm feature.
4. Lưu danh sách feature và nguồn thời điểm cho từng experiment; tách clinical-only và các modality bổ sung.

## 10. Mô hình survival dự kiến

**PROPOSED hierarchy:**

### Mô tả

- Kaplan–Meier cho cause-specific/net survival với caveat competing risks.
- Aalen–Johansen cho cumulative incidence endpoint A.

### Baseline thống kê

- Cox Proportional Hazards (Cox PH), đánh giá proportional hazards và residual diagnostics.
- Cause-specific Cox là baseline phù hợp cho cause-specific hazard; Fine–Gray chỉ thêm khi có mục tiêu và phê duyệt rõ.

### Deep Learning

- DeepSurv/Cox-based neural network là primary neural survival model dự kiến.
- Cox-based DeepSurv thông thường mô hình hóa cause-specific risk/hazard; không tự động tạo cumulative incidence hoàn chỉnh khi có competing event.
- Nếu mục tiêu là competing-risk CIF từ Deep Learning, cần chọn mô hình/kiến trúc multi-event riêng và đánh giá tương ứng.

**OBSERVED:** chưa có Kaplan–Meier, Aalen–Johansen, Cox PH hoặc DeepSurv implementation trong repository hiện tại. `deepsurv_mlp/` có `build_cohort.py`, `preprocessing.py`, `run_baselines.py`; MLP trong `ml_classification/mlp_model.py` là classifier dùng BCE, không dùng Cox loss. Requirements hiện cũng không khai báo survival-specific package.

## 11. Đánh giá mô hình

**PROPOSED:** dùng metric chịu được censoring và nêu rõ thời điểm đánh giá:

- Harrell’s C-index; cân nhắc IPCW concordance nếu phù hợp với censoring.
- Time-dependent AUC.
- Brier Score và Integrated Brier Score.
- Calibration tại các horizon định trước.
- Cox PH diagnostics cho mô hình Cox.

Chọn horizon trong vùng follow-up có đủ dữ liệu và censoring support; không suy rộng metric tới khoảng thời gian gần như không còn người theo dõi. Không dùng test set để chọn tham số, threshold, horizon hay preprocessing.

## 12. Chia tập và tái lập

**PROPOSED:**

- Chia theo bệnh nhân, không theo visit/row.
- Dùng chính cùng một manifest cho Cox và DeepSurv.
- Seed cố định; lưu manifest và phiên bản snapshot.
- Tách train, validation, test rõ ràng; mọi preprocessing được fit trên train.
- Báo số lượng/event/competing/censor trong từng partition.
- Ghi lại lý do loại cohort và mọi trường hợp được khôi phục.

**PROPOSED manifest Survival Analysis:**

- Tỷ lệ **70% train / 15% validation / 15% test**.
- Stratify theo `event_type` của endpoint chính.
- Seed cố định **42**.
- Mỗi RID thuộc chính xác một partition.
- Đường dẫn manifest dự kiến: `data/splits/survival_split_manifest.csv`.
- Dùng đúng assignment đó cho Cox, DeepSurv và các thí nghiệm MRI; subset MRI giữ assignment gốc của từng RID, không chia lại theo modality.

**OBSERVED — split của nhánh phân loại:** [`ml_classification/README.md:61`](../ml_classification/README.md#L61) ghi 60/20/20 theo `event` với `random_state=seed`; [`common.py:88–93`](../ml_classification/common.py#L88-L93) triển khai train 60%, rồi chia phần còn lại thành validation/test 20%/20%. README nói cách này ban đầu trùng với `run_experiment.py`, nhưng file đó không có trong repository hiện tại.

Tỷ lệ survival 70/15/15 ở trên là **đề xuất riêng** và không trùng tỷ lệ classifier 60/20/20. Manifest survival chưa được tạo; split survival chưa triển khai hoặc phê duyệt. `preprocessing.py` hỗ trợ nhận fixed manifest, nhưng điều đó không chứng minh đã có manifest chung. **PROPOSED / PENDING:** nếu cần so sánh trực tiếp survival với classifier, nhóm cần quyết định dùng một manifest chung (và chọn một tỷ lệ) hay giữ split riêng cho classifier; không tự suy ra 60/20/20 là tỷ lệ Survival Analysis.

## 13. Validation và unit tests bắt buộc

1. Baseline MCI eligibility và duplicate baseline records.
2. Prior qualifying AD trước baseline.
3. First qualifying AD theo phase; xác nhận không dùng generic `DIAGNOSIS=3`.
4. MCI → CN → MCI và MCI → CN → MCI → AD.
5. AD → MCI/CN sau event không xóa first event.
6. Other dementia là competing event endpoint A.
7. Other dementia → AD: endpoint A dừng ở Other; endpoint B tiếp tục tới AD.
8. Censor thông thường tại last valid follow-up.
9. ADNI1 `DXCONFID=1`: primary tiếp tục follow-up; sensitivity chấp nhận assessment ban đầu.
10. Later-phase `DXDDUE=1` với `DXAPP` trống vẫn là qualifying AD.
11. Uncertain diagnosis được giải quyết ở lần sau; nếu không, censor ở last reliable non-event assessment.
12. Same-day conflicting diagnosis không phụ thuộc thứ tự dòng; tiếp tục theo dõi để tìm assessment rõ.
13. `DXDDUE=2` với `DXODES=14` là competing event, subtype unspecified; etiology không rõ phải unresolved.
14. Missing/invalid dates, zero duration và negative duration.
15. Feature date không vượt baseline.
16. Mỗi RID chỉ thuộc một split; assignment cố định/stratified theo `event_type`/seed 42 được tái sử dụng giữa Cox, DeepSurv và MRI.
17. Imputation/scaling chỉ fit trên train.
18. Kiểm tra output `event_type` và accounting tổng bằng số người trong cohort.

Các test hiện có trong [`tests/test_build_cohort.py`](../tests/test_build_cohort.py) và [`tests/test_baselines.py`](../tests/test_baselines.py) chỉ bao phủ một phần; danh sách trên là test cần bổ sung/điều chỉnh, không phải test đã chạy.

## 14. Kế hoạch triển khai đề xuất

1. Xin phê duyệt endpoint A làm primary; xác nhận phạm vi sensitivity endpoint B và sensitivity `DXCONFID=1`.
2. Phê duyệt quy tắc uncertain/conflict, `DXODES=14` và competing-event mapping.
3. Tạo survival dataset có `baseline_date`, `end_date`, `duration_months`, `event_type`, feature baseline và lý do loại.
4. Sau khi endpoint A, event typing, tỷ lệ split và quyết định dùng chung/tách riêng với classifier được duyệt, tạo manifest theo cấu hình đã chọn; chưa tạo trước khi phê duyệt.
5. Validate cohort và unit tests theo Mục 13.
6. Kaplan–Meier mô tả; Aalen–Johansen cumulative incidence.
7. Cox PH baseline và diagnostics.
8. Triển khai DeepSurv cùng Member 3 trên cùng split.
9. Đánh giá censoring-aware, so sánh mô hình, ghi rõ giới hạn.
10. Tích hợp kết quả vào báo cáo/demo sau khi pipeline được kiểm chứng.

## 15. Quyết định còn chờ nhóm

- **PROPOSED:** endpoint A làm endpoint chính (Member 4 đã lựa chọn); chờ toàn nhóm phê duyệt.
- **PROPOSED:** endpoint B là sensitivity analysis; phạm vi phân tích chờ nhóm phê duyệt.
- **PROPOSED:** ADNI1 `DXCONFID=1` unresolved trong primary; sensitivity nhận event ban đầu bất kể confidence.
- **PROPOSED:** later-phase `DIAGNOSIS=3` + `DXDDUE=1` đủ; `DXAPP` hỗ trợ, không bắt buộc.
- **PROPOSED:** tiếp tục sau uncertain/conflict; censor ở last reliable non-event assessment nếu chưa giải quyết đến cuối.
- **PROPOSED:** `DXDDUE=2` + `DXODES=14` là competing event subtype unspecified; etiology không rõ là unresolved.
- **PROPOSED:** split 70/15/15, stratify theo primary `event_type`, seed 42, manifest `data/splits/survival_split_manifest.csv`, cùng assignment cho Cox/DeepSurv/MRI.
- **PROPOSED / PENDING:** có dùng chung assignment survival với baseline phân loại đang ghi 60/20/20 hay không; nếu dùng chung, cần phê duyệt tỷ lệ áp dụng.
- **PENDING:** phê duyệt của toàn nhóm đối với các đề xuất trên; manifest chưa được tạo.
- **PENDING:** khả năng khôi phục hai trường hợp visit code sau baseline nhưng thiếu ngày/chẩn đoán.
- **CONFIRMED:** chưa có quyết định nào được xác nhận trong repository hoặc nội dung audit hiện có.

## 16. Tài liệu nguồn và truy nguyên

- [`README.md`](../README.md), đặc biệt phần cohort và mapping hiện tại (`README.md:3–19`).
- [`Quick_Start/ADNI_Quickstart_Guide_20250527.pdf`](../Quick_Start/ADNI_Quickstart_Guide_20250527.pdf).
- [`Quick_Start/DATADIC_29Nov2026.csv`](../Quick_Start/DATADIC_29Nov2026.csv), các dòng mapping DXSUM theo phase (`28104–28284`).
- [`deepsurv_mlp/build_cohort.py`](../deepsurv_mlp/build_cohort.py), đặc biệt `diagnosis_status()` và `build_followup()` (`71–122`), feature/time/output (`125–216`).
- [`deepsurv_mlp/preprocessing.py`](../deepsurv_mlp/preprocessing.py) và [`deepsurv_mlp/run_baselines.py`](../deepsurv_mlp/run_baselines.py).
- [`ml_classification/common.py`](../ml_classification/common.py), [`ml_classification/mlp_model.py`](../ml_classification/mlp_model.py) và [`tests/`](../tests/).

Các kết quả OBSERVED trong tài liệu này chỉ áp dụng cho dữ liệu `29Nov2026` hiện có; quyết định protocol vẫn cần xác nhận của nhóm.
