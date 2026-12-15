# BTL_Neuroscience

Thiết kế, trạng thái và các quyết định phương pháp Survival Analysis được tổng hợp tại [`docs/SURVIVAL_ANALYSIS_DESIGN.md`](docs/SURVIVAL_ANALYSIS_DESIGN.md).

## Tạo cohort và nhãn Tier A

Chạy từ thư mục gốc của repo với các bảng `DXSUM`, `PTDEMOG`, `MMSE`, `ADAS` và `FAQ` trong `data/raw/clinical/`.

```bash
python3 deepsurv_mlp/build_cohort.py
```

Script tạo các tệp trong `results/cohort/`, thư mục cục bộ đã được Git bỏ qua.

- `adni_baseline.csv` cung cấp dữ liệu đầu vào cho phân tích sống còn. Mỗi `RID` có một dòng với `time`, `event` và sáu đặc trưng Tier A.
- `adni_24m.csv` dùng cho Logistic Regression hoặc Random Forest. `event_24m = 1` nếu lần đầu ghi nhận Alzheimer trong vòng 24 tháng lịch kể từ mốc MCI. Nhãn `0` cần bằng chứng theo dõi đến mốc này hoặc xa hơn. Trường hợp kiểm duyệt sớm và sa sút trí tuệ do nguyên nhân khác tại hoặc trước mốc được loại khỏi bảng phân loại.
- `cohort_summary.json` ghi số lượng người được chọn, lý do loại, số biến cố, số bị kiểm duyệt và số giá trị thiếu theo cột.

Mốc ban đầu là lượt `bl` có `DIAGNOSIS = 2` sớm nhất theo `EXAMDATE`. Người đã có sa sút trí tuệ tại hoặc trước mốc, hoặc thiếu thời gian theo dõi dương, bị loại. Điểm `MMSE`, `ADAS13` và `FAQ` lấy từ phép đo hợp lệ gần nhất trong khoảng từ 90 ngày trước mốc đến hết ngày mốc. Thông tin nhân khẩu lấy từ lần ghi hợp lệ gần nhất đến ngày mốc. Tuổi được tính theo năm sinh. Các giá trị thiếu để trống để xử lý sau khi chia tập.

Biến cố dùng ngày khám đầu tiên ghi nhận sa sút trí tuệ do Alzheimer. Ở ADNI1, dùng `DXAD = 1` và `DXAPP` thuộc nhóm *probable* hoặc *possible*. Ở các pha còn lại, dùng `DXDDUE = 1`. Sa sút trí tuệ do nguyên nhân khác được kiểm duyệt tại ngày ghi nhận trong phân tích nguy cơ theo nguyên nhân. Nếu nguyên nhân chưa rõ hoặc kết quả cùng ngày mâu thuẫn, dừng ở lần khám gần nhất có bằng chứng chưa sa sút trí tuệ. `time` được tính từ chênh lệch số ngày, chia cho 30,4375. [Tài liệu chẩn đoán ADNI](https://adni.loni.usc.edu/quick-start-guide-asset101625/diagnostic.html)

## Baseline Tier A trên bộ split cố định

Cài NumPy, pandas và scikit-learn để chạy baseline. Từ thư mục gốc, dùng bảng phân tập đã thống nhất tại `results/splits/patient_splits.csv` với hai cột `RID` và `split`. Mỗi `RID` trong cohort 24 tháng cần có một phân tập `train`, `validation` hoặc `test`. Mỗi tập cần có cả nhãn 0 và 1. Đặc trưng tại baseline gồm `AGE`, `SEX`, `EDU`, `MMSE`, `ADAS13` và `FAQ`.

```bash
python3 deepsurv_mlp/run_baselines.py
```

Cả hai mô hình điền trung vị và thêm cột chỉ báo thiếu dựa trên train. Logistic Regression chuẩn hóa đầu vào. Chương trình chọn `C` của Logistic Regression và `min_samples_leaf` của Random Forest (300 cây) theo Average Precision trên validation. Ngưỡng phân loại tối đa hóa sensitivity + specificity − 1 trên validation. Tệp `results/baselines/classification_24m/metrics.csv` lưu cấu hình, ngưỡng, ROC-AUC, Average Precision, sensitivity, specificity và bốn ô của ma trận nhầm lẫn trên test.

Lệnh chạy DeepSurv
python deepsurv_mlp/run_experiment.py --data adni_baseline --data-dir results/cohort --seeds 5

Lệnh chạy Classification
python ml_classification/run_tuned.py --data adni_baseline --data-dir results/cohort --tier A --patient-col RID --horizon 12 24 36
(Các mốc 12/24/36 tháng có thể chọn cái nào cũng được, có thể chọn nhiều cái)