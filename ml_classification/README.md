# Phần 03 – Machine Learning: dự đoán MCI → Alzheimer trong H tháng (phân loại)

Bài toán: với mỗi bệnh nhân MCI tại baseline, dự đoán **có chuyển sang Alzheimer trong vòng H tháng hay không** (H mặc định 24, có thể 12 hoặc 36).
Ba mô hình: Logistic Regression, Random Forest, MLP (PyTorch).

## Cài và chạy
Chạy từ thư mục gốc dự án `ADNI_MCI_Project/` (chạy từ trong `ml_classification/` cũng được).
```bash
python -m venv .venv
.venv\Scripts\activate               # Windows
source .venv/bin/activate            # macOS / Linux
pip install -r requirements.txt      # cần: numpy, pandas, scikit-learn, matplotlib, torch, openpyxl (openpyxl để ghi file Excel)

python ml_classification/run_all.py --data synthetic                 # thử với dữ liệu giả lập (H = 24)
python ml_classification/run_all.py                                  # hiện menu cohort CSV trong data/processed/clinical/
python ml_classification/run_all.py --data clinical_final --horizon 12 24 36
python ml_classification/run_all.py --list                           # liệt kê dữ liệu
python ml_classification/logistic_regression.py                      # chạy riêng từng mô hình (tương tự random_forest.py, mlp_model.py)
python ml_classification/mlp_model.py --data clinical_final --hidden 64 32 --dropout 0.3
```
Tham số chung của mọi script: `--data`, `--data-dir`, `--list`, `--horizon`, `--tier`, `--seeds`, `--threshold`, `--out` (xem `python ml_classification/run_all.py -h`).

**Kết quả sau khi chạy** được tạo trong `ml_classification/results/` (đổi bằng `--out`); thư mục output này chưa có sẵn:
- `<tên>_results.xlsx` (sheet `summary`, `summary_numeric`, `per_seed`) và `<tên>_per_seed_H*.csv`
- `figures/<tên>_roc_H*.png`, `figures/<tên>_confusion_H*.png`

`<tên>` là `classification` khi chạy `run_all.py`, và `logistic_regression` / `random_forest` / `mlp` khi chạy riêng từng mô hình (nên các lần chạy không ghi đè lên nhau).

## Dữ liệu đầu vào
File cohort `.csv` đặt trong **`data/processed/clinical/`**, **1 dòng / bệnh nhân MCI**, chỉ đặc trưng tại baseline, gồm: `time` (tháng từ baseline, > 0), `event` (1 = chuyển sang AD, 0 = censored), các cột đặc trưng. Tùy chọn: cột mã bệnh nhân (vd `RID`, để kiểm tra trùng) và cột `split` (train/val/test) nếu nhóm đã chia sẵn. Hiện repository chưa có CSV model-ready ở thư mục này; không dùng CSV thô dưới `data/raw/clinical/` thay thế cohort.

Thư mục dữ liệu được chọn theo thứ tự: `--data-dir` > biến môi trường `ADNI_DATA_DIR` (tên cũ `DEEPSURV_DATA_DIR` vẫn dùng được) > `data/processed/clinical/` > các thư mục `data/` tương thích cũ. Menu liệt kê **mọi** file `.csv` ở cấp đầu thư mục được chọn, nhưng chỉ file cohort (có `time`, `event`) mới chạy được.

Nếu cần khai báo tên cột khác mặc định, tạo `datasets.json` trong thư mục chứa cohort CSV (mặc định là `data/processed/clinical/`; file cấu hình này hiện chưa có):
```json
{"clinical_final": {"time_col": "time", "event_col": "event", "patient_col": "RID",
                    "features": ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"]}}
```
- Mục nào không khai báo thì dùng mặc định: `time`, `event`, không kiểm tra mã bệnh nhân, nhóm đặc trưng `A+B+C`.
- Nên khai báo `patient_col` để chương trình kiểm tra mỗi bệnh nhân chỉ một dòng (tránh một bệnh nhân vừa ở train vừa ở test).
- Tên cột đặc trưng trong `synthetic_data.TIERS` chỉ là giả định; với dữ liệu thật hãy liệt kê cột thực tế bằng `features`.

So sánh **clinical-only vs multimodal**: chạy hai lần với hai file (`clinical_final`, `multimodal_final`), đặt `features` tương ứng, và dùng `--out` khác nhau để kết quả không đè lên nhau.

## Ứng với bảng thực nghiệm của nhóm
| Thí nghiệm | Lệnh |
|---|---|
| E1, E2, E3 (lâm sàng: LR, RF, MLP) | `python ml_classification/run_all.py --data clinical_final` |
| E4 (lâm sàng + MRI: MLP) | `python ml_classification/mlp_model.py --data multimodal_final --out ml_classification/results/multimodal` |

E5–E7 là phần survival; hướng nghiên cứu hiện tại của phần đó là CNN + DeepSurv. Tài liệu này chỉ mô tả nhánh phân loại, không triển khai CNN + DeepSurv. MLP tại đây dùng nhãn nhị phân và BCE, không phải survival model.

## Gán nhãn theo mốc H (quan trọng, nên viết vào báo cáo)
- nhãn **1**: chuyển sang AD và `time ≤ H`
- nhãn **0**: còn được theo dõi ≥ H tháng mà chưa chuyển (kể cả người chuyển sau H)
- **loại**: censored và `time < H` (hết theo dõi trước mốc H, không biết kết cục; gán 0 sẽ sai)

Vì vậy H càng lớn thì càng mất nhiều bệnh nhân. Chương trình in số người bị loại và số nhãn 1 ở tập test, và cảnh báo nếu < 20.

## Chia dữ liệu và tiền xử lý
- Chia 60/20/20 theo bệnh nhân, phân tầng theo `event`, `random_state = seed`. Việc chia diễn ra **trước khi loại** người censored, để cùng một bệnh nhân luôn nằm cùng một tập dù đổi H. Cách chia này lúc đầu trùng với phần survival (`run_experiment.py`); nếu TV4 đã đổi cách chia thì sửa `make_split()` trong `common.py` cho trùng, hoặc đưa sẵn cột `split` vào file dữ liệu để cả hai phần dùng chung.
- Nếu file có cột `split` thì dùng cột đó; khi đó `--seeds` chỉ đổi khởi tạo mô hình, không đổi cách chia (thường dùng `--seeds 1`).
- Impute median + cột chỉ báo thiếu + chuẩn hóa, **chỉ fit trên train** (tránh rò rỉ).
- Lặp `--seeds` lần chia (mặc định 3) và báo mean ± sd. Mô hình cố định, **chưa tinh chỉnh siêu tham số** (mức cơ bản).
- `class_weight="balanced"` (LR, RF) và `pos_weight` (MLP) để bù lớp 1 ít hơn; ngưỡng mặc định 0.5 (`--threshold`).

## Ý nghĩa các thước đo
- **Precision**: trong số người mô hình báo "sẽ chuyển", bao nhiêu % thật sự chuyển.
- **Recall**: trong số người thật sự chuyển, mô hình bắt được bao nhiêu %.
- **F1**: trung bình điều hòa của Precision và Recall.
- **ROC-AUC**: xác suất mô hình xếp một người sẽ chuyển cao hơn một người không chuyển (không phụ thuộc ngưỡng; 0.5 = ngẫu nhiên).
- **PR-AUC**: như AUC nhưng nhạy hơn khi lớp 1 hiếm.
- Accuracy dễ gây hiểu nhầm khi mất cân bằng lớp (ví dụ trên dữ liệu giả lập với H = 12, chỉ ~14% là nhãn 1).

## Cấu trúc
`common.py` (nhãn, chia, tiền xử lý, đánh giá, biểu đồ) · `logistic_regression.py` · `random_forest.py` · `mlp_model.py` · `run_all.py` · `datasets.py` (chọn dữ liệu theo tên) · `synthetic_data.py` (dữ liệu giả lập) · `results/` (kết quả).

## Lưu ý khi báo cáo
- Kết quả trong `ml_classification/results/` nếu chạy bằng `--data synthetic` là trên **dữ liệu giả lập**, không có ý nghĩa lâm sàng; chạy lại trên dữ liệu thật rồi mới dùng.
- Số bệnh nhân ít và ít nhãn 1 → sd lớn, đừng kết luận "mô hình A hơn B" nếu chênh lệch nhỏ hơn sd.
- Có thể so với DeepSurv: lấy `1 − S(H | x)` của DeepSurv làm điểm số rồi tính ROC-AUC trên **cùng tập test đã loại censored** (cùng nhãn ở trên).
- Chỉ chạy dữ liệu ADNI thật trên máy của bạn/nhóm; không đưa dữ liệu vào chat/AI/git.