# DeepSurv (MLP + Cox) cho bài toán MCI → Alzheimer (ADNI)

Phần việc: **xây mô hình deep learning**. Code PyTorch thuần (không cần pycox), đã kiểm chứng với scikit-survival / lifelines.

## Cấu trúc
| File | Vai trò |
|---|---|
| `deepsurv.py` | Loss Cox (xử lý ties kiểu Breslow), MLP, lớp `DeepSurv` (fit / predict_risk / predict_survival / predict_event_prob), early stopping, hazard nền Breslow |
| `metrics.py` | C-index, Kaplan-Meier, Brier có IPCW, Integrated Brier |
| `synthetic_data.py` | Dữ liệu giả lập giống ADNI (có ties, missing, censoring) + định nghĩa 3 tier đặc trưng `TIERS` |
| `run_experiment.py` | Chia 60/20/20, tiền xử lý (fit trên train), huấn luyện, so với Cox tuyến tính, xuất CSV + 3 biểu đồ |

## Chạy
```bash
pip install torch numpy pandas scikit-learn matplotlib   # lifelines, scikit-survival chỉ để đối chiếu
python run_experiment.py                      # dữ liệu giả lập, ~10 giây
python run_experiment.py --search 20          # random search siêu tham số
# ADNI thật (CHỈ chạy trên máy mình, không đưa dữ liệu vào chat/AI/git):
python run_experiment.py --csv adni_baseline.csv --time-col time --event-col event \
       --patient-col RID --tier "A+B+C"
```
CSV thật: 1 dòng / bệnh nhân, chỉ đặc trưng tại baseline; `time` (tháng) > 0; `event` = 1 nếu chuyển sang AD, 0 nếu censored. Sửa tên cột trong `TIERS` (`synthetic_data.py`) cho khớp file thật (tên hiện tại là giả định, cần kiểm tra lại với dữ liệu ADNI của nhóm).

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
