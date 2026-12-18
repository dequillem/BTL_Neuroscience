# KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

> Phiên bản V2.1 cập nhật bản nháp theo BATCH-26
> Cross-validation Integrity Audit.
>
> Các metrics được lấy nguyên trạng từ BATCH-24.
> Không có mô hình nào được huấn luyện lại.

## 1. Thiết lập thực nghiệm

Thí nghiệm sử dụng MRI-matched cohort gồm 149 đối tượng,
trong đó ghi nhận 38 biến cố Alzheimer. Bài toán được thiết lập
dưới dạng phân tích sống còn nhằm mô hình hóa nguy cơ xuất hiện
chẩn đoán Alzheimer theo thời gian.

Đánh giá sử dụng patient-level stratified 5-fold
cross-validation. Ba nhóm đầu vào được so sánh gồm Clinical-only,
MRI-only và Fused. Mỗi nhóm sử dụng hai kiến trúc:
Cox tuyến tính và DeepSurv MLP.

Tổng cộng có 30 lượt chạy mô hình và 894 dự đoán
out-of-fold đã được kiểm toán.

## 2. Kết quả trên tập kiểm tra

Bảng dưới trình bày trung bình và độ lệch chuẩn của Harrell's
C-index trên năm test folds.

| Mô hình | Mean test C-index | SD |
|---|---:|---:|
| Clinical Cox | 0.8186 | 0.0740 |
| Clinical DeepSurv | 0.8109 | 0.0915 |
| MRI Cox | 0.5401 | 0.1030 |
| MRI DeepSurv | 0.6010 | 0.1431 |
| Fused Cox | 0.8199 | 0.0994 |
| Fused DeepSurv | 0.8197 | 0.0979 |

Các giá trị này là trung bình và độ lệch chuẩn của năm
C-index riêng biệt theo fold, không phải C-index tính từ
một tập OOF gộp.

Clinical Cox đạt 0.8186
± 0.0740; Fused Cox đạt
0.8199
± 0.0994.

MRI Cox đạt 0.5401
± 0.1030; MRI DeepSurv đạt
0.6010
± 0.1431.

## 3. Kết quả validation và lựa chọn mô hình

| Mô hình | Mean validation C-index |
|---|---:|
| Clinical Cox | 0.7196 |
| Clinical DeepSurv | 0.7536 |
| MRI Cox | 0.6295 |
| MRI DeepSurv | 0.6314 |
| Fused Cox | 0.7595 |
| Fused DeepSurv | 0.7423 |

Fused Cox đạt mean validation C-index cao nhất
(0.7595).
Do đó, Fused Cox được giữ làm ứng viên chính để refit trên
toàn bộ 149 đối tượng. Clinical-only Cox được giữ làm
mô hình tham chiếu.

Việc lựa chọn này dựa trên validation. Kết quả refit trên
toàn bộ dữ liệu không phải independent test.

## 4. So sánh paired giữa các nhóm đầu vào

| Kiến trúc | So sánh | Mean difference | Tốt hơn | Hòa | Kém hơn |
|---|---|---:|---:|---:|---:|
| Cox | Fused minus Clinical | +0.001298 | 2 | 0 | 3 |
| Cox | MRI minus Clinical | -0.278571 | 0 | 0 | 5 |
| DeepSurv | Fused minus Clinical | +0.008815 | 2 | 1 | 2 |
| DeepSurv | MRI minus Clinical | -0.209943 | 0 | 0 | 5 |

Đối với Cox, chênh lệch test C-index trung bình giữa Fused
và Clinical là +0.001298. Fused Cox tốt hơn
ở 2/5 fold và kém hơn ở
3/5 fold.

Đối với DeepSurv, chênh lệch Fused trừ Clinical là
+0.008815; tốt hơn ở
2 fold, hòa ở
1 fold và kém hơn ở
2 fold.

MRI-only thấp hơn Clinical-only trong cả năm fold đối với
cả hai kiến trúc.

## 5. Kiểm tra tính toàn vẹn cross-validation

### 5.1. Phân chia bên trong từng fold

BATCH-26 xác nhận train, validation và test không giao nhau
trong từng fold. Mỗi fold có cùng tập đối tượng tổng thể
gồm 149 người.

Mỗi đối tượng xuất hiện trong test đúng một lần trên toàn
bộ năm folds.

Do đó, audit không phát hiện giao nhau trực tiếp giữa
train, validation và test bên trong cùng một fold.

### 5.2. Giao nhau vai trò giữa các folds

Audit phát hiện 102 đối tượng có vai trò test ở một fold
nhưng xuất hiện trong validation của một fold khác.

Đây không phải là leakage trực tiếp bên trong từng fold.
Tuy nhiên, đây là điểm cần cân nhắc khi diễn giải quá trình
lựa chọn mô hình toàn cục.

Fused Cox được chọn dựa trên mean validation C-index của
cả năm folds. Vì vậy, một số đối tượng dùng để đánh giá
test ở fold này cũng đã tham gia validation ở fold khác.

Kết quả test tổng hợp của mô hình được chọn do đó không
hoàn toàn độc lập với toàn bộ quá trình lựa chọn mô hình.
Nên xem kết quả này là bằng chứng khám phá, không phải
xác nhận độc lập hoàn toàn sau lựa chọn mô hình.

### 5.3. Phạm vi fit của preprocessing

Đối với các serialized estimator được kiểm tra, số lượng
mẫu dùng để fit khớp với kích thước train của fold tương ứng.

Tuy nhiên, source-code audit chưa xác minh hoàn chỉnh
danh tính chính xác của các đối tượng được dùng để fit.
Do đó, sample-count audit là bằng chứng hỗ trợ, nhưng chưa
thay thế được kiểm tra chính xác tập RID đầu vào của từng
phép fit.

Điểm này cần được ghi nhận như một giới hạn về mức độ
xác minh preprocessing provenance.

## 6. Thảo luận

### 6.1. Vai trò của dữ liệu lâm sàng

Các mô hình sử dụng dữ liệu lâm sàng có C-index cao hơn
rõ rệt so với các mô hình MRI-only trong thí nghiệm hiện tại.

Kết quả cho thấy các biến lâm sàng được đưa vào mô hình
chứa thông tin hữu ích để phân biệt thứ tự nguy cơ xuất hiện
biến cố trong cohort nghiên cứu.

C-index phản ánh khả năng phân biệt thứ tự nguy cơ,
không phải accuracy hoặc hiệu quả chẩn đoán lâm sàng.

### 6.2. Giá trị bổ sung của MRI

Mặc dù Fused Cox dẫn đầu về validation, mean test C-index
chỉ cao hơn Clinical Cox +0.001298.
Fused Cox tốt hơn ở hai fold và kém hơn ở ba fold.

MRI-only cũng thấp hơn Clinical-only trong cả năm fold
ở hai kiến trúc.

Vì vậy, dữ liệu hiện tại chưa chứng minh MRI cung cấp
giá trị dự báo tăng thêm khi kết hợp với biến lâm sàng.

Điều này không chứng minh MRI không có giá trị sinh học
hoặc lâm sàng. Kết luận phù hợp là cách biểu diễn MRI,
quy mô mẫu và thiết lập hiện tại chưa cho thấy lợi ích dự báo
bổ sung ổn định.

### 6.3. Khác biệt giữa cohort lâm sàng và MRI subset

Cohort lâm sàng đầy đủ gồm 1.154 đối tượng và 403 biến cố
Alzheimer, tương ứng event rate 34,92%.

MRI subset gồm 149 đối tượng và 38 biến cố, tương ứng
event rate khoảng 25,5%.

Sự khác biệt này cho thấy MRI subset có thể không đại diện
đầy đủ cho cohort lâm sàng. Selection bias là một khả năng
cần xem xét, nhưng không thể xác định nguyên nhân chỉ từ
sự khác biệt event rate.

### 6.4. Độ ổn định của ước lượng

Mỗi test fold chỉ có 7–8 biến cố Alzheimer. Vì vậy,
C-index từng fold có thể biến động đáng kể.

Độ lệch chuẩn giữa các folds là thống kê mô tả,
không phải khoảng tin cậy và không thay thế kiểm định
thống kê.

Với quy mô hiện tại, chênh lệch nhỏ giữa Fused Cox và
Clinical Cox cần được diễn giải thận trọng.

### 6.5. Lựa chọn mô hình và đánh giá test

Trong từng fold, test độc lập với train và validation
của chính fold đó. Tuy nhiên, mô hình được chọn sau khi
so sánh mean validation C-index trên cả năm folds.

Do 102 đối tượng có vai trò test ở một fold và validation
ở fold khác, kết quả test tổng hợp của mô hình được chọn
không hoàn toàn độc lập với toàn bộ quá trình lựa chọn.

Nested cross-validation hoặc external validation sẽ là
hướng phù hợp để đánh giá nghiêm ngặt hơn quy trình
lựa chọn mô hình trong nghiên cứu tiếp theo.

## 7. Hạn chế

1. MRI subset chỉ gồm 149 đối tượng và 38 biến cố.
2. Mỗi test fold chỉ có 7–8 biến cố, làm tăng độ bất ổn
   của C-index theo fold.
3. Event rate MRI subset thấp hơn cohort lâm sàng đầy đủ,
   gợi ý khả năng tồn tại selection bias.
4. MRI-only có hiệu năng thấp hơn Clinical-only trong
   thiết lập hiện tại; giá trị dự báo bổ sung của MRI
   chưa được xác lập.
5. Có giao nhau vai trò test/validation giữa các folds
   khi xét quy trình lựa chọn mô hình toàn cục.
6. Source-code audit chưa xác minh hoàn chỉnh danh tính
   dữ liệu được dùng để fit preprocessing.
7. Chưa có external validation trên cohort độc lập.
8. Full-data refit trên toàn bộ 149 đối tượng không có
   independent test evaluation.

## 8. Kết luận

Trong MRI-matched cohort gồm 149 đối tượng, Fused Cox
đạt mean validation C-index cao nhất và được giữ làm
ứng viên chính để refit. Tuy nhiên, mean test C-index của
Fused Cox gần như tương đương Clinical Cox.

MRI-only có kết quả thấp hơn Clinical-only trong cả năm
fold ở hai kiến trúc. Do đó, thực nghiệm hiện tại chưa
cung cấp bằng chứng đủ để khẳng định MRI cải thiện dự báo
tiến triển Alzheimer.

Audit xác nhận tính không giao nhau giữa train, validation
và test bên trong từng fold, nhưng phát hiện giao nhau vai
trò giữa các folds có ảnh hưởng đến tính độc lập của quá
trình lựa chọn mô hình toàn cục.

Các kết quả nên được xem là thực nghiệm khám phá.
Cần cohort lớn hơn, xác minh preprocessing đầy đủ hơn
và đánh giá nested cross-validation hoặc external validation
trước khi đưa ra kết luận tổng quát hơn.
