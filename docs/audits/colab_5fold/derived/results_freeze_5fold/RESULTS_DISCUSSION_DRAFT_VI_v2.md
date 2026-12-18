# KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN — V2

> Phiên bản này cập nhật bản nháp V1 theo kết quả
> Cross-validation Integrity Audit (BATCH-26).
>
> Các chỉ số mô hình được giữ nguyên từ BATCH-24.
> Không có mô hình nào được huấn luyện lại trong lần cập nhật này.

## 1. Thiết lập thực nghiệm

Thí nghiệm sử dụng MRI-matched cohort gồm 149 đối tượng,
trong đó có 38 biến cố Alzheimer. Bài toán được thiết lập dưới
dạng phân tích sống còn nhằm mô hình hóa nguy cơ xuất hiện
chẩn đoán Alzheimer theo thời gian.

Đánh giá sử dụng patient-level stratified 5-fold
cross-validation. Mỗi đối tượng xuất hiện trong tập kiểm tra
của đúng một fold. Ba nhóm đầu vào được so sánh gồm
Clinical-only, MRI-only và Fused; mỗi nhóm sử dụng hai kiến trúc
là Cox tuyến tính và DeepSurv MLP.

Tổng cộng có 30 lượt chạy mô hình và 894 dự đoán
out-of-fold đã được kiểm tra.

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

Các thống kê trên được tính từ năm C-index riêng biệt của từng
fold, không phải C-index tính trên một tập OOF gộp.

Clinical Cox đạt 0.8186
± 0.0740; Fused Cox đạt
0.8199
± 0.0994.

Trong nhóm MRI-only, MRI Cox đạt
0.5401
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

Fused Cox có mean validation C-index cao nhất
(0.7595)
và được giữ làm ứng viên chính cho bước refit trên toàn bộ
149 đối tượng. Clinical-only Cox được giữ làm mô hình tham chiếu.

Việc lựa chọn dựa trên validation không đồng nghĩa rằng
Fused Cox đã chứng minh ưu thế trên một tập dữ liệu hoàn toàn
độc lập với quá trình lựa chọn mô hình.

## 4. So sánh paired giữa các nhóm đầu vào

| Kiến trúc | So sánh | Mean difference | Tốt hơn | Hòa | Kém hơn |
|---|---|---:|---:|---:|---:|
| Cox | Fused minus Clinical | +0.001298 | 2 | 0 | 3 |
| Cox | MRI minus Clinical | -0.278571 | 0 | 0 | 5 |
| DeepSurv | Fused minus Clinical | +0.008815 | 2 | 1 | 2 |
| DeepSurv | MRI minus Clinical | -0.209943 | 0 | 0 | 5 |

Đối với Cox, chênh lệch test C-index trung bình giữa Fused và
Clinical là +0.001298. Fused Cox tốt hơn ở
2/5 fold và kém hơn ở
3/5 fold.

Với DeepSurv, chênh lệch trung bình Fused trừ Clinical là
+0.008815. Fused DeepSurv tốt hơn ở
2 fold, hòa ở
1 fold và kém hơn ở
2 fold.

MRI-only thấp hơn Clinical-only trong cả năm fold đối với
cả Cox và DeepSurv.

## 5. Kết quả kiểm tra tính toàn vẹn cross-validation

### 5.1. Tính độc lập trong từng fold

BATCH-26 xác nhận rằng trong từng fold, train, validation và
test không giao nhau. Mỗi fold có đủ 149 đối tượng và cùng
một tập đối tượng tổng thể.

Mỗi đối tượng xuất hiện trong tập test đúng một lần trên
toàn bộ năm fold.

Do đó, audit không phát hiện hiện tượng một đối tượng đồng
thời nằm trong train, validation và test của cùng một fold.

### 5.2. Giao nhau vai trò giữa các fold

Audit phát hiện 102 đối tượng có vai trò test ở một fold nhưng
cũng xuất hiện trong validation của một fold khác.

Đây không phải là giao nhau trực tiếp giữa train, validation
và test trong cùng một fold. Tuy nhiên, kết quả này có ý nghĩa
đối với quá trình lựa chọn mô hình trên toàn bộ cross-validation.

Fused Cox được lựa chọn dựa trên mean validation C-index của
cả năm folds. Vì các tập validation giữa các fold có giao nhau
với các tập test của những fold khác, quá trình lựa chọn mô hình
toàn cục không hoàn toàn độc lập với toàn bộ kết quả test tổng hợp.

Vì vậy, test C-index của mô hình được lựa chọn cần được xem
là kết quả đánh giá khám phá, không phải xác nhận độc lập
hoàn toàn sau lựa chọn mô hình.

### 5.3. Kiểm tra phạm vi fit của preprocessing

Audit các estimator đã lưu cho thấy số lượng mẫu dùng để fit
các estimator được kiểm tra khớp với kích thước train tương
ứng của từng fold.

Tuy nhiên, source-code audit của các hàm preprocessing chưa
được xác minh hoàn chỉnh. Do đó, bằng chứng hiện tại hỗ trợ
việc fit theo train split thông qua sample counts, nhưng chưa
đủ để tuyên bố đã xác minh độc lập chính xác danh tính toàn bộ
các đối tượng được dùng để fit.

Đây là một giới hạn về mức độ xác minh provenance của
preprocessing cần được trình bày minh bạch.

## 6. Thảo luận

### 6.1. Vai trò của dữ liệu lâm sàng

Trong thí nghiệm hiện tại, các mô hình sử dụng dữ liệu lâm sàng
có C-index cao hơn rõ rệt so với các mô hình MRI-only.

Kết quả cho thấy các biến lâm sàng được đưa vào mô hình chứa
thông tin hữu ích để phân biệt thứ tự nguy cơ xuất hiện biến cố
trong cohort được nghiên cứu.

Không nên diễn giải C-index như accuracy hoặc hiệu quả
chẩn đoán lâm sàng.

### 6.2. Giá trị bổ sung của MRI

Mặc dù Fused Cox dẫn đầu về validation C-index, mean test
C-index chỉ cao hơn Clinical Cox +0.001298.
Fused Cox tốt hơn ở hai fold và kém hơn ở ba fold.

MRI-only cũng thấp hơn Clinical-only trong cả năm fold ở
hai kiến trúc.

Vì vậy, kết quả hiện tại chưa chứng minh MRI cung cấp giá trị
dự báo tăng thêm khi kết hợp với biến lâm sàng.

Điều này không có nghĩa MRI không có giá trị sinh học hoặc
lâm sàng. Kết luận phù hợp là cách biểu diễn MRI, cỡ mẫu
và thiết lập thí nghiệm hiện tại chưa cho thấy lợi ích dự báo
bổ sung một cách ổn định.

### 6.3. Khác biệt giữa cohort lâm sàng và MRI subset

Cohort lâm sàng đầy đủ gồm 1.154 đối tượng và 403 biến cố
Alzheimer, tương ứng event rate 34,92%.

MRI subset có 149 đối tượng và 38 biến cố, tương ứng event
rate khoảng 25,5%.

Sự khác biệt này cho thấy MRI subset có thể không đại diện
đầy đủ cho cohort lâm sàng. Selection bias là một khả năng
cần xem xét, nhưng không thể kết luận nguyên nhân chỉ từ
sự khác biệt event rate.

### 6.4. Độ ổn định của ước lượng

Mỗi test fold chỉ có 7–8 biến cố Alzheimer. Do đó,
C-index riêng của từng fold có thể biến động đáng kể.

Độ lệch chuẩn giữa các folds trong báo cáo là thống kê mô tả,
không phải khoảng tin cậy và không thay thế kiểm định
thống kê.

Với quy mô hiện tại, chênh lệch nhỏ giữa Fused Cox và
Clinical Cox cần được diễn giải thận trọng.

### 6.5. Phân biệt đánh giá cross-validation và lựa chọn mô hình

Mặc dù từng fold có các partition độc lập bên trong, mô hình
chính được chọn sau khi xem mean validation C-index của
nhiều mô hình trên cả năm folds.

Việc 102 đối tượng xuất hiện ở test của một fold và validation
của fold khác khiến kết quả test tổng hợp không hoàn toàn
độc lập với toàn bộ quá trình lựa chọn mô hình.

Một thiết kế nested cross-validation có thể được sử dụng
trong nghiên cứu tiếp theo để đánh giá nghiêm ngặt hơn
toàn bộ quy trình lựa chọn mô hình.

## 7. Hạn chế

1. MRI subset gồm 149 đối tượng và 38 biến cố, quy mô còn nhỏ.
2. Mỗi test fold chỉ có 7–8 biến cố, làm tăng độ bất ổn của
   các thống kê C-index theo fold.
3. Event rate MRI subset thấp hơn cohort lâm sàng đầy đủ,
   gợi ý khả năng tồn tại selection bias.
4. MRI-only có hiệu năng thấp hơn Clinical-only trong thiết
   lập hiện tại; giá trị dự báo bổ sung của MRI chưa được xác lập.
5. Có giao nhau vai trò test/validation giữa các folds khi
   xét toàn bộ quy trình lựa chọn mô hình.
6. Source-code audit chưa xác minh hoàn chỉnh danh tính các
   mẫu được dùng để fit preprocessing; bằng chứng sample
   counts đã được kiểm tra nhưng chưa thay thế được kiểm tra
   chính xác danh tính mẫu.
7. Chưa có external validation trên cohort độc lập.
8. Full-data refit trên toàn bộ 149 đối tượng không có
   independent test evaluation.

## 8. Kết luận

Trong MRI-matched cohort gồm 149 đối tượng, Fused Cox đạt
mean validation C-index cao nhất và được giữ làm ứng viên
chính cho bước refit. Tuy nhiên, mean test C-index của
Fused Cox gần như tương đương Clinical Cox.

MRI-only có kết quả thấp hơn Clinical-only trong cả năm fold
ở hai kiến trúc. Do đó, kết quả hiện tại chưa cung cấp bằng
chứng đủ để khẳng định MRI cải thiện dự báo tiến triển Alzheimer.

Cross-validation audit xác nhận tính không giao nhau giữa
train, validation và test trong từng fold, nhưng cũng phát hiện
giao nhau vai trò giữa các folds ảnh hưởng đến tính độc lập
của quy trình lựa chọn mô hình toàn cục.

Các kết quả nên được xem là thực nghiệm khám phá. Cần có
cohort lớn hơn, xác minh preprocessing đầy đủ hơn và đánh giá
nested cross-validation hoặc external validation trước khi
đưa ra kết luận tổng quát hơn.
