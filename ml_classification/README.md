# Phần 03 – Machine Learning: dự đoán MCI → Alzheimer trong H tháng (phân loại)

Bài toán: với mỗi bệnh nhân MCI tại baseline, dự đoán **có chuyển sang Alzheimer trong vòng H tháng hay không** (H mặc định 24, có thể 12 hoặc 36).
Ba mô hình: Logistic Regression, Random Forest, MLP (PyTorch).

## Cài và chạy
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python ml_classification/run_all.py --data synthetic                 # thử với dữ liệu giả lập (H = 24)
python ml_classification/run_all.py                                  # hiện menu chọn bộ dữ liệu trong data/
python ml_classification/run_all.py --data clinical_final --horizon 12 24 36
python ml_classification/logistic_regression.py / random_forest.py / mlp_model.py   # chạy riêng từng mô hình
python ml_classification/run_all.py --list                           # liệt kê dữ liệu
```
Kết quả: `results/classification_results.xlsx` (sheet `summary`, `summary_numeric`, `per_seed`) và `results/figures/` (ROC, confusion matrix theo từng H).

## Dữ liệu đầu vào (từ bạn phụ trách dữ liệu)
File csv trong `data/` (hoặc thư mục khác: `--data-dir`, biến môi trường `DEEPSURV_DATA_DIR`), **1 dòng / bệnh nhân MCI**, chỉ đặc trưng tại baseline, gồm: `time` (tháng từ baseline, > 0), `event` (1 = chuyển sang AD, 0 = censored), các cột đặc trưng. Tùy chọn: cột `RID` (kiểm tra trùng bệnh nhân), cột `split` (train/val/test) nếu nhóm đã chia sẵn.

Khai báo tên cột trong `data/datasets.json` (khóa = tên file không có `.csv`):
```json
{"clinical_final": {"time_col": "time", "event_col": "event", "patient_col": "RID",
                    "features": ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"]}}
```
So sánh **clinical-only vs multimodal**: chạy hai lần với hai file (`clinical_final`, `multimodal_final`) và đặt `features` tương ứng.

## Gán nhãn theo mốc H (quan trọng, nên viết vào báo cáo)
- nhãn **1**: chuyển sang AD và `time ≤ H`
- nhãn **0**: còn được theo dõi ≥ H tháng mà chưa chuyển (kể cả người chuyển sau H)
- **loại**: censored và `time < H` (hết theo dõi trước mốc H, không biết kết cục; gán 0 sẽ sai)

Vì vậy H càng lớn thì càng mất nhiều bệnh nhân. Chương trình in số người bị loại và số nhãn 1 ở tập test, và cảnh báo nếu < 20.

## Chia dữ liệu và tiền xử lý
- Chia 60/20/20 theo bệnh nhân, phân tầng theo `event`, `random_state = seed`; **chia trước khi loại** để cùng bệnh nhân nằm cùng tập với phần DeepSurv (đã kiểm tra trùng với `run_experiment.py` của phần survival). Bảo TV4 dùng cùng seed thì so sánh công bằng.
- Impute median + cột chỉ báo thiếu + chuẩn hóa, **chỉ fit trên train** (tránh rò rỉ).
- Lặp `--seeds` lần chia (mặc định 3) và báo mean ± sd. Mô hình cố định, **chưa tinh chỉnh siêu tham số** (mức cơ bản).
- `class_weight="balanced"` (LR, RF) và `pos_weight` (MLP) để bù lớp 1 ít hơn; ngưỡng mặc định 0.5 (`--threshold`).

## Ý nghĩa các thước đo
- **Precision**: trong số người mô hình báo "sẽ chuyển", bao nhiêu % thật sự chuyển.
- **Recall**: trong số người thật sự chuyển, mô hình bắt được bao nhiêu %.
- **F1**: trung bình điều hòa của Precision và Recall.
- **ROC-AUC**: xác suất mô hình xếp một người sẽ chuyển cao hơn một người không chuyển (không phụ thuộc ngưỡng; 0.5 = ngẫu nhiên).
- **PR-AUC**: như AUC nhưng nhạy hơn khi lớp 1 hiếm.
- Accuracy dễ gây hiểu nhầm khi mất cân bằng lớp (ví dụ H = 12: ~14% là nhãn 1).

## Cấu trúc
`common.py` (nhãn, chia, tiền xử lý, đánh giá, biểu đồ) · `logistic_regression.py` · `random_forest.py` · `mlp_model.py` · `run_all.py` · `datasets.py` (chọn dữ liệu theo tên) · `synthetic_data.py` (dữ liệu giả lập).

## Lưu ý khi báo cáo
- Kết quả trong thư mục `results/` là trên **dữ liệu giả lập**, không có ý nghĩa lâm sàng; chạy lại trên dữ liệu thật.
- Số bệnh nhân ít và ít nhãn 1 → sd lớn, đừng kết luận "mô hình A hơn B" nếu chênh lệch nhỏ hơn sd.
- Có thể so với DeepSurv: lấy `1 − S(H | x)` của DeepSurv làm điểm số rồi tính ROC-AUC trên **cùng tập test đã loại censored** (cùng nhãn ở trên).
- Chỉ chạy dữ liệu ADNI thật trên máy của bạn/nhóm; không đưa dữ liệu vào chat/AI/git.
