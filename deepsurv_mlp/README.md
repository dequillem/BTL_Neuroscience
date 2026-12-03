# DeepSurv (MLP + Cox) cho bài toán MCI → Alzheimer (ADNI)

Phần việc: **xây mô hình deep learning**. Code PyTorch thuần (không cần pycox), đã kiểm chứng với scikit-survival / lifelines.

## Cấu trúc
| File | Vai trò |
|---|---|
| `deepsurv.py` | Loss Cox (xử lý ties kiểu Breslow), MLP, lớp `DeepSurv` (fit / predict_risk / predict_survival / predict_event_prob), early stopping, hazard nền Breslow |
| `metrics.py` | C-index, Kaplan-Meier, Brier có IPCW, Integrated Brier |
| `synthetic_data.py` | Dữ liệu giả lập giống ADNI (có ties, missing, censoring) + định nghĩa 3 tier đặc trưng `TIERS` |
| `preprocessing.py` | Đọc bảng phân tập theo bệnh nhân, điền trung vị, thêm chỉ báo thiếu và chuẩn hóa |
| `run_baselines.py` | Huấn luyện và đánh giá Logistic Regression, Random Forest ở mốc 24 tháng |
| `run_experiment.py` | Huấn luyện Cox tuyến tính và DeepSurv, đánh giá survival, xuất CSV và biểu đồ |

## Chạy
```bash
pip install torch numpy pandas scikit-learn matplotlib   # lifelines, scikit-survival chỉ để đối chiếu
python run_experiment.py                      # dữ liệu giả lập, ~10 giây
python run_experiment.py --search 20          # random search siêu tham số
# ADNI thật (CHỈ chạy trên máy mình, không đưa dữ liệu vào chat/AI/git):
python run_experiment.py --csv adni_baseline.csv --time-col time --event-col event \
       --patient-col RID --tier "A+B+C"
```
CSV thật có một dòng cho mỗi bệnh nhân, với đặc trưng tại mốc ban đầu, `time` (tháng) > 0 và `event` bằng 1 nếu chuyển sang AD hoặc 0 nếu bị kiểm duyệt. Tên cột đầu vào phải khớp với cấu hình `TIERS` trong `synthetic_data.py`.

## Tạo cohort và nhãn Tier A

Chạy từ thư mục gốc của repo với các bảng `DXSUM`, `PTDEMOG`, `MMSE`, `ADAS` và `FAQ` trong `data/`.

```bash
python3 deepsurv_mlp/build_cohort.py
```

Script tạo các tệp trong `results/cohort/`, thư mục cục bộ đã được Git bỏ qua.

- `adni_baseline.csv` dùng cho Cox PH và DeepSurv. Mỗi `RID` có một dòng với `time`, `event` và sáu đặc trưng Tier A.
- `adni_24m.csv` dùng cho Logistic Regression hoặc Random Forest. `event_24m = 1` nếu lần đầu ghi nhận Alzheimer trong vòng 24 tháng lịch kể từ mốc MCI. Nhãn `0` cần bằng chứng theo dõi đến mốc này hoặc xa hơn. Trường hợp kiểm duyệt sớm và sa sút trí tuệ do nguyên nhân khác tại hoặc trước mốc được loại khỏi bảng phân loại.
- `cohort_summary.json` ghi số lượng người được chọn, lý do loại, số biến cố, số bị kiểm duyệt và số giá trị thiếu theo cột.

Mốc ban đầu là lượt `bl` có `DIAGNOSIS = 2` sớm nhất theo `EXAMDATE`. Người đã có sa sút trí tuệ tại hoặc trước mốc, hoặc thiếu thời gian theo dõi dương, bị loại. Điểm `MMSE`, `ADAS13` và `FAQ` lấy từ phép đo hợp lệ gần nhất trong khoảng từ 90 ngày trước mốc đến hết ngày mốc. Thông tin nhân khẩu lấy từ lần ghi hợp lệ gần nhất đến ngày mốc. Tuổi được tính theo năm sinh. Các giá trị thiếu để trống để xử lý sau khi chia tập.

Biến cố dùng ngày khám đầu tiên ghi nhận sa sút trí tuệ do Alzheimer. Ở ADNI1, dùng `DXAD = 1` và `DXAPP` thuộc nhóm *probable* hoặc *possible*. Ở các pha còn lại, dùng `DXDDUE = 1`. Sa sút trí tuệ do nguyên nhân khác được kiểm duyệt tại ngày ghi nhận trong phân tích nguy cơ theo nguyên nhân. Nếu nguyên nhân chưa rõ hoặc kết quả cùng ngày mâu thuẫn, dừng ở lần khám gần nhất có bằng chứng chưa sa sút trí tuệ. `time` được tính từ chênh lệch số ngày, chia cho 30,4375. [Tài liệu chẩn đoán ADNI](https://adni.loni.usc.edu/quick-start-guide-asset101625/diagnostic.html)

## Baseline Tier A trên bộ split cố định

Chạy từ thư mục gốc. Cả hai lệnh dùng bảng `results/splits/patient_splits.csv` với hai cột `RID` và `split`. Mỗi `RID` có một phân tập `train`, `validation` hoặc `test`. Tập 24 tháng dùng phân tập của các bệnh nhân có nhãn từ bảng chung. Đặc trưng tại baseline gồm `AGE`, `SEX`, `EDU`, `MMSE`, `ADAS13` và `FAQ`.

```bash
python3 deepsurv_mlp/run_baselines.py
python3 deepsurv_mlp/run_experiment.py --csv results/cohort/adni_baseline.csv \
  --split-csv results/splits/patient_splits.csv --tier A --out results/baselines/survival
```

- **Phân loại 24 tháng.** Tất cả mô hình điền trung vị và thêm cột chỉ báo thiếu dựa trên train. Logistic Regression chuẩn hóa đầu vào. Chọn `C` của Logistic Regression và `min_samples_leaf` của Random Forest (300 cây) theo Average Precision trên validation. Chọn ngưỡng tối đa hóa sensitivity + specificity − 1 trên validation. Tệp `results/baselines/classification_24m/metrics.csv` lưu cấu hình, ngưỡng, ROC-AUC, Average Precision, sensitivity, specificity và bốn ô của ma trận nhầm lẫn trên test.
- **Survival.** Cox PH tuyến tính có phạt L2 và DeepSurv dùng cùng bộ tiền xử lý, fit trên train, cùng cohort và cùng split. Hai mô hình dừng sớm dựa trên loss ở validation. Tệp `results/baselines/survival/metrics_per_seed.csv` lưu Harrell C-index và Brier có trọng số kiểm duyệt (IPCW) ở tháng 12, 24 và 36, kèm điểm Brier của Kaplan–Meier làm mốc tham chiếu. Với cohort 29Nov2026, 19 ca sa sút trí tuệ do nguyên nhân khác được kiểm duyệt tại ngày ghi nhận. Xác suất từ mô hình survival trong thiết lập này dùng cách tiếp cận theo nguyên nhân.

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
