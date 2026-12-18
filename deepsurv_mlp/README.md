# DeepSurv (MLP + Cox) cho bài toán MCI → Alzheimer (ADNI)

Phần việc: **xây mô hình deep learning**. Code PyTorch thuần (không cần pycox), đã kiểm chứng với scikit-survival / lifelines.

> **Phạm vi hiện tại:** module này triển khai DeepSurv trên clinical feature vectors và Cox tuyến tính làm đối chứng; mã nguồn trong `deepsurv_mlp/` chưa trực tiếp tích hợp pipeline đọc/preprocess NIfTI hay gọi encoder MRI. Mã nguồn `Tencent/MedicalNet` 3D ResNet-18 hiện đặt tại thư mục gốc [`MedicalNet/`](../MedicalNet/) (thông tin checkpoint local tại [`assets/public/pretrained/README.md`](../assets/public/pretrained/README.md)), còn artifact embedding 512 chiều và kết quả 5-fold CV từ Colab handover nằm tại [`data/handover/colab_v1/`](../data/handover/colab_v1/) và [`docs/audits/colab_5fold/`](../docs/audits/colab_5fold/). Dùng các lệnh bên dưới cho prototype clinical-only hoặc dữ liệu tổng hợp, không coi là chạy pipeline ảnh đầu-cuối.

## Cấu trúc
| File | Vai trò |
|---|---|
| `deepsurv.py` | Loss Cox (xử lý ties kiểu Breslow), MLP, lớp `DeepSurv` (fit / predict_risk / predict_survival / predict_event_prob / **predict_median_time / predict_time_to_prob / predict_rmst** / **save / load**), early stopping, hazard nền Breslow |
| `metrics.py` | C-index, Kaplan-Meier, Brier có IPCW, Integrated Brier, **AUC@H** (`binary_auc_at_horizon`, cùng quy tắc nhãn với `ml_classification`) |
| `synthetic_data.py` | Dữ liệu giả lập giống ADNI (có ties, missing, censoring) + định nghĩa 3 tier đặc trưng `TIERS` |
| `run_experiment.py` | Chia 60/20/20, tiền xử lý (fit trên train), huấn luyện, so với Cox tuyến tính, xuất CSV + 4 biểu đồ vào **thư mục riêng mỗi lần chạy** `results/deepsurv/<tên_lần_chạy>/` (kèm `config.json`) |
| `survival_prediction.py` | Huấn luyện mô hình cuối, lưu/nạp (`load_predictor`), dự đoán 1 bệnh nhân: nhóm nguy cơ, P(chuyển đổi 12/24/36 tháng), thời gian trung vị, RMST, đường sống sót – dùng cho demo Streamlit |

## Chạy
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # lifelines, scikit-survival chỉ để đối chiếu, có thể xóa khỏi file nếu cài lỗi
python run_experiment.py                      # hiện menu chọn bộ dữ liệu (không cần gõ đường dẫn)
python run_experiment.py --data synthetic     # dữ liệu giả lập, ~10 giây
python run_experiment.py --search 20          # random search siêu tham số
python deepsurv_mlp/run_experiment.py --data adni_baseline --data-dir results/cohort --tier A --patient-col RID --run-name dsv_v1
```

### Kết quả mỗi lần chạy
Được tạo ở `<gốc dự án>/results/deepsurv/<tên_lần_chạy>/` sau khi chạy (không ghi đè lần trước; đổi gốc bằng `--out`). Thư mục này hiện chưa có kết quả ADNI:
`metrics_summary.csv` (mean ± sd), `metrics_per_seed.csv`, `config.json` (dữ liệu, đặc trưng, tham số, phiên bản thư viện),
`learning_curves.png`, `km_risk_groups.png`, **`predicted_survival_curves.png`** (đường sống sót dự đoán vs Kaplan-Meier thật theo nhóm nguy cơ), `calibration_24m.png`.

Các chỉ số: `c_index`, `brier_{12,24,36}m` (so với `brier_km_*`), và **`auc_{12,24,36}m`** – AUC của bài toán "chuyển đổi trong H tháng" với *cùng quy tắc nhãn và cùng bệnh nhân test* như `ml_classification` (seed giống nhau → chia giống nhau), nên so sánh trực tiếp được với Logistic/RF/MLP phân loại. AUC@H lấy xác suất `1 - S(H|x)` của mô hình sống sót.

### Dự đoán thời gian & demo
Lệnh `train` tạo artifact ở `results/deepsurv/final_model/`; thư mục chưa tồn tại trước khi chạy.
```bash
python deepsurv_mlp/survival_prediction.py train --data adni_baseline --data-dir results/cohort --tier A --out results/deepsurv/final_model
python deepsurv_mlp/survival_prediction.py predict --model results/deepsurv/final_model --json '{"AGE": 74, "MMSE": 24, "FAQ": 8}'
```
```python
from survival_prediction import load_predictor
pred = load_predictor("results/deepsurv/final_model")
pred.predict({"AGE": 74, "MMSE": 24})        # risk_group, p_convert_12/24/36m, median_time_m, rmst_48m
t, S = pred.survival_curve({"AGE": 74, "MMSE": 24})   # vẽ đường sống sót
```
- `median_time_m` = thời điểm đầu tiên `S(t|x) ≤ 0.5`; **NaN** nếu bệnh nhân nguy cơ thấp chưa tới 50% trong thời gian theo dõi (không ngoại suy) – demo nên hiển thị "chưa đạt 50% trong X tháng".
- `rmst_48m` = số tháng trung bình chưa chuyển sang AD trong 48 tháng đầu (luôn xác định, tối đa 48); `--tau` đổi mốc.
- Cột thiếu khi dự đoán được coi là missing (impute median + cột đánh dấu thiếu như lúc train). Nên nhập đủ đặc trưng để dự đoán đáng tin.
- `preprocess.joblib` là file pickle: chỉ nạp file do nhóm tự tạo. Mô hình cuối khác mô hình đánh giá: đánh giá chính thức vẫn là `run_experiment.py` trên tập test.
- Các số này là **ước lượng của mô hình, không phải thời gian chắc chắn**; thời gian tiến triển thật phụ thuộc lịch khám (dữ liệu ADNI khám mỗi ~6–12 tháng nên `time` có bậc thang).

### Chọn dữ liệu bằng tên (không gõ đường dẫn dài)
1. Bỏ file `.csv` vào một thư mục dữ liệu. Có 3 cách, theo thứ tự ưu tiên:
   - `--data-dir "D:/adni"` trên dòng lệnh;
   - biến môi trường `DEEPSURV_DATA_DIR` (đặt một lần, khỏi gõ lại);
   - tự tìm `data/` cạnh code, rồi `../data` (thư mục **ngoài** dự án), lấy thư mục nào có file `.csv`.
   `data/.gitignore` không tồn tại. `.gitignore` ở repository root hiện không bảo vệ toàn bộ thư mục `data/`, nên không coi CSV đặt trong repo là tự động local-only; xem [`data/README.md`](../data/README.md) trước khi xử lý dữ liệu thật.
   `datasets.json` là file cấu hình tùy chọn đặt cùng thư mục với cohort CSV; file này chưa có sẵn.
2. Chạy `python run_experiment.py` → menu liệt kê các file, nhập số để chọn. Hoặc gõ tên file (không cần `.csv`):
```bash
python run_experiment.py --list                       # xem các bộ dữ liệu
python run_experiment.py --data adni_baseline --tier A
```
3. Nếu tên cột trong file khác mặc định (`time`, `event`), tạo `datasets.json` trong thư mục chứa CSV (ví dụ `results/cohort/datasets.json` khi dùng `--data-dir results/cohort`); file cấu hình này hiện chưa tồn tại và không cần cho schema mặc định:
```json
{"adni_baseline": {"time_col": "TIME_MONTHS", "event_col": "CONVERTED", "patient_col": "RID", "tier": "A"}}
```
Tham số dòng lệnh (`--tier`, `--time-col`...) luôn ghi đè lên `datasets.json`. Cách cũ `--csv đường_dẫn` vẫn dùng được.

CSV thật: 1 dòng / bệnh nhân, chỉ đặc trưng tại baseline; `time` (tháng) > 0; `event` = 1 nếu chuyển sang AD, 0 nếu censored. Sửa tên cột đặc trưng trong `TIERS` (`synthetic_data.py`) cho khớp file thật (tên hiện tại là giả định). Chỉ chạy trên máy mình, không đưa dữ liệu vào chat/AI/git.

### Cohort đầu vào

Dùng exporter hiện hành [`build_cohort.py`](build_cohort.py) và hướng dẫn tại [`README.md`](../README.md); không dùng ví dụ `build_cohort.py --dx ...` từ phiên bản cũ của tài liệu này. Ngày 2026-12-16, exporter đã tạo cohort clinical tổng thể trong `results/cohort/` và validation đạt `PASS`; output chưa được nối thành joined cohort 150 MRI. Trước khi dùng CNN + DeepSurv, cần nối cohort với manifest MRI theo participant mapping đã được audit.

## Đã kiểm chứng gì (trên dữ liệu giả lập)
- Mô hình tuyến tính (`hidden=()`) hội tụ về **đúng hệ số** của `CoxPHSurvivalAnalysis(ties="breslow")` của scikit-survival (khớp 3 chữ số). lifelines mặc định dùng Efron nên hệ số hơi khác – không phải lỗi.
- Kaplan-Meier khớp lifelines (sai khác ~1e-16).
- C-index lệch scikit-survival ~0.002 (khác cách xử lý ties thời gian). Brier lệch ~0.001–0.007 (khác quy ước IPCW ở mốc censoring). Đều chấp nhận được, nên **ghi rõ trong báo cáo** là dùng cài đặt nào.
- Cả hai mô hình đều thắng baseline KM về Brier. Trên dữ liệu giả lập, MLP ≈ Cox tuyến tính (hợp lý vì dữ liệu chủ yếu tuyến tính) – **đừng kỳ vọng MLP thắng lớn trên ADNI thật**; ADNI chỉ vài trăm bệnh nhân.

## Ghi chú học MLP / DeepSurv (tuần này)
**1. MLP là gì.** Chuỗi `Linear → kích hoạt → (Dropout) → Linear → ...`. Mỗi lớp ẩn học tổ hợp phi tuyến của đặc trưng. Không có kích hoạt phi tuyến thì cả mạng chỉ là 1 phép tuyến tính.

**2. DeepSurv = MLP có đúng 1 đầu ra `f(x)` = log-hazard.** Hazard `h(t|x)=h0(t)·exp(f(x))`. Cox cổ điển là `f(x)=βᵀx`; DeepSurv thay bằng MLP để bắt tương tác/phi tuyến. Không có `h0(t)` trong mạng – nó được ước lượng *sau* khi train (Breslow) để ra `S(t|x)=exp(-H0(t)·exp(f(x)))`.

**3. Loss.** Negative partial log-likelihood: với mỗi bệnh nhân có event, so `f(x_i)` với log-sum-exp của `f` trên *tập nguy cơ* (người còn theo dõi tại thời điểm đó). Chỉ cần **thứ tự** thời gian, nên không cần dự đoán số tháng trực tiếp. Dữ liệu ADNI khám 6/12 tháng → nhiều thời gian trùng nhau → dùng Breslow (đã cài).

**4. Chống overfit (quan trọng nhất khi N nhỏ).** Weight decay (1e-4–1e-2), dropout (0.1–0.3), mạng nhỏ (1–2 lớp, 16–64 nút), early stopping theo validation, full-batch (mặc định `batch_size=None`). Mini-batch làm tập nguy cơ chỉ tính trong batch → xấp xỉ, kém ổn khi ít event.

**5. Đầu vào.** Impute theo median + cột chỉ báo thiếu, chuẩn hóa z-score, đều **fit trên train** (không rò rỉ). Giữ số đặc trưng sao cho events/đặc trưng ≳ 10 (in ra là `EPV`). Nếu EPV thấp, dùng tier A hoặc A+B.

**6. Đầu ra dùng cho báo cáo.** `predict_risk` (xếp hạng), `predict_survival(X, times)` (đường sống sót), `predict_event_prob(X, 24)` (xác suất chuyển đổi trong 24 tháng).

**7. Đánh giá.** C-index (xếp hạng), Brier @12/24/36 tháng (hiệu chuẩn + phân biệt, so với baseline KM), KM theo 3 nhóm nguy cơ, calibration. Chỉ đánh giá ở mốc nằm trong thời gian theo dõi.

**8. Hạn chế cần nêu.** Random search trên validation nhỏ dễ overfit validation (lúc test thử, test C còn thấp hơn cấu hình mặc định) → dùng cross-validation hoặc nhiều seed khi chạy thật. Ghi baseline: Cox tuyến tính (+ Random Survival Forest nếu phân công cho người khác).

**Tài liệu đọc:** Katzman et al. 2018, *DeepSurv* (arXiv 1606.00931; chú ý các số liệu trong bản mình đọc là từ văn bản bị lỗi định dạng, hãy tự kiểm tra lại); scikit-survival docs (Cox, Brier, C-index); phần giải thích partial likelihood & Breslow trong tài liệu lifelines.
