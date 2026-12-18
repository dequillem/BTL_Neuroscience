# KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

> Bản nháp được tạo từ kết quả đã kiểm toán và đóng băng tại
> BATCH-24. Cần đối chiếu với yêu cầu báo cáo và thống nhất
> thuật ngữ của nhóm trước khi đưa vào bản nộp cuối cùng.

## 1. Thiết lập thực nghiệm

Thí nghiệm sử dụng tập dữ liệu gồm 149 đối tượng có đủ thông tin
MRI và dữ liệu theo dõi lâm sàng, trong đó ghi nhận 38 biến cố
Alzheimer. Bài toán được thiết lập dưới dạng phân tích sống còn,
với mục tiêu mô hình hóa nguy cơ xuất hiện chẩn đoán Alzheimer
theo thời gian.

Đánh giá được thực hiện bằng patient-level stratified 5-fold
cross-validation. Mỗi đối tượng chỉ xuất hiện trong tập kiểm tra
của đúng một fold. Sáu cấu hình mô hình được so sánh, gồm ba
nhóm đầu vào (Clinical-only, MRI-only và Fused), mỗi nhóm sử dụng
Cox tuyến tính và DeepSurv MLP.

Quá trình đánh giá đã hoàn thành 30 lượt huấn luyện/đánh giá
(5 folds × 3 nhóm đầu vào × 2 kiến trúc). Có 894 dự đoán
out-of-fold được kiểm tra tính đầy đủ và nhất quán.

## 2. Kết quả trên tập kiểm tra

Bảng dưới trình bày trung bình và độ lệch chuẩn của Harrell's
C-index trên năm fold kiểm tra.

| Mô hình | Mean test C-index | SD |
|---|---:|---:|
| Clinical Cox | 0.8186 | 0.0740 |
| Clinical DeepSurv | 0.8109 | 0.0915 |
| MRI Cox | 0.5401 | 0.1030 |
| MRI DeepSurv | 0.6010 | 0.1431 |
| Fused Cox | 0.8199 | 0.0994 |
| Fused DeepSurv | 0.8197 | 0.0979 |

Các giá trị trung bình và độ lệch chuẩn được tính từ năm
C-index riêng của từng fold. Đây không phải C-index tính trên
một tập OOF gộp duy nhất.

Trong nhóm sử dụng dữ liệu lâm sàng, Clinical Cox đạt
0.8186 ±
0.0740, trong khi Clinical DeepSurv
đạt 0.8109
± 0.0915.

Với nhóm MRI-only, MRI Cox đạt
0.5401 ±
0.1030;
MRI DeepSurv đạt
0.6010 ±
0.1431.

Nhóm kết hợp dữ liệu đạt kết quả 0.8199
± 0.0994 với Fused Cox và
0.8197
± 0.0979
với Fused DeepSurv.

## 3. Kết quả trên tập validation và lựa chọn mô hình

| Mô hình | Mean validation C-index |
|---|---:|
| Clinical Cox | 0.7196 |
| Clinical DeepSurv | 0.7536 |
| MRI Cox | 0.6295 |
| MRI DeepSurv | 0.6314 |
| Fused Cox | 0.7595 |
| Fused DeepSurv | 0.7423 |

Fused Cox đạt validation C-index trung bình cao nhất
(0.7595). Vì vậy,
Fused Cox được giữ làm ứng viên chính để refit trên toàn bộ
149 đối tượng. Clinical-only Cox được giữ làm mô hình tham chiếu.

Việc lựa chọn này dựa trên kết quả validation. Nó không đồng nghĩa
với việc Fused Cox đã chứng minh được khả năng cải thiện dự báo
trên dữ liệu độc lập.

## 4. So sánh paired giữa các nhóm đầu vào

Bảng sau trình bày chênh lệch C-index theo từng fold, lấy mô hình
hoặc nhóm đầu vào thứ nhất trừ Clinical-only tương ứng.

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
+0.008815;
mô hình kết hợp tốt hơn ở 2 fold,
hòa ở 1 fold và kém hơn ở
2 fold.

Ngược lại, MRI-only thấp hơn Clinical-only trong cả năm fold
đối với cả Cox và DeepSurv. Kết quả này cho thấy biểu diễn MRI
được sử dụng trong thí nghiệm hiện tại chưa đạt hiệu quả dự báo
tương đương với nhóm biến lâm sàng.

## 5. Thảo luận

### 5.1. Khả năng dự báo từ dữ liệu lâm sàng

Các mô hình sử dụng biến lâm sàng đạt C-index trung bình cao
hơn rõ rệt so với các mô hình MRI-only trong thí nghiệm này.
Điều đó cho thấy các biến lâm sàng được đưa vào mô hình chứa
thông tin hữu ích cho việc phân biệt thứ tự nguy cơ xuất hiện
biến cố trong cohort đang xét.

Tuy nhiên, kết quả hiện tại chỉ phản ánh khả năng phân biệt
trong thiết lập cross-validation của cohort nghiên cứu. Không
nên diễn giải C-index này như độ chính xác chẩn đoán hoặc bằng
chứng về hiệu quả lâm sàng.

### 5.2. Giá trị bổ sung của MRI

Mặc dù Fused Cox đạt điểm validation cao nhất, test C-index
trung bình của nó chỉ cao hơn Clinical Cox
+0.001298. So sánh paired cũng cho thấy Fused Cox kém hơn
Clinical Cox ở ba trong năm fold.

Đối với MRI-only, kết quả thấp hơn Clinical-only ở cả năm fold
trong hai kiến trúc. Vì vậy, dữ liệu thực nghiệm hiện tại chưa
chứng minh MRI cung cấp giá trị dự báo tăng thêm khi kết hợp
với các biến lâm sàng.

Điều này không chứng minh MRI không có giá trị sinh học hoặc
lâm sàng. Kết luận phù hợp hơn là cách biểu diễn MRI, quy mô
mẫu và thiết lập thí nghiệm hiện tại chưa cho thấy lợi ích dự
báo bổ sung một cách ổn định.

### 5.3. Khác biệt giữa cohort lâm sàng và MRI subset

Cohort lâm sàng ban đầu gồm 1.154 đối tượng, trong đó có 403
biến cố Alzheimer, tương ứng event rate 34,92%. MRI subset chỉ
gồm 149 đối tượng với 38 biến cố, tương ứng event rate khoảng
25,5%.

Sự khác biệt này cho thấy tập đối tượng có MRI phù hợp để đưa
vào mô hình không nhất thiết đại diện đầy đủ cho cohort lâm sàng.
Đây có thể là một nguồn selection bias và cần được xem xét khi
diễn giải kết quả.

Không thể kết luận chỉ từ sự khác biệt event rate rằng việc
thiếu MRI là nguyên nhân trực tiếp tạo ra sai lệch. Cần phân tích
thêm đặc điểm nền và cơ chế thiếu dữ liệu để đánh giá vấn đề này.

### 5.4. Độ ổn định của ước lượng

Mỗi test fold chỉ có 7–8 biến cố Alzheimer. Vì vậy, C-index
của từng fold có thể biến động đáng kể khi thứ tự nguy cơ của
một số ít đối tượng thay đổi.

Độ lệch chuẩn giữa các fold trong báo cáo là thống kê mô tả,
không phải khoảng tin cậy và không thay thế kiểm định thống kê.
Với quy mô hiện tại, các chênh lệch nhỏ giữa Fused Cox và
Clinical Cox cần được diễn giải thận trọng.

### 5.5. Xử lý các biến cố không phải Alzheimer

Trong định nghĩa endpoint của dự án, chẩn đoán Alzheimer được
xem là biến cố quan tâm. Các trường hợp chẩn đoán dementia
khác được giữ riêng trong thông tin outcome nhưng được xử lý
như censoring cho endpoint Alzheimer.

Do đó, phân tích hiện tại không phải mô hình competing-risks
Fine–Gray. Cách xử lý này cần được nêu rõ trong phần phương pháp
và hạn chế để tránh diễn giải sai loại endpoint.

## 6. Hạn chế

1. Cỡ mẫu MRI subset còn nhỏ: 149 đối tượng và 38 biến cố.
2. Mỗi test fold có số biến cố thấp, làm tăng độ bất ổn của
   các ước lượng C-index theo fold.
3. MRI subset có event rate thấp hơn cohort lâm sàng đầy đủ,
   gợi ý khả năng tồn tại selection bias.
4. MRI-only có hiệu năng thấp hơn Clinical-only trong thiết lập
   hiện tại; giá trị bổ sung của MRI chưa được xác lập.
5. Chưa có đánh giá external validation trên một cohort độc lập.
6. Các mô hình refit trên toàn bộ 149 đối tượng chưa có
   independent test; không sử dụng kết quả refit để ước lượng
   hiệu năng tổng quát hóa.

## 7. Kết luận thực nghiệm

Trong cohort MRI-matched gồm 149 đối tượng, mô hình Fused Cox
đạt điểm validation trung bình cao nhất và được chọn làm ứng
viên chính để refit trên toàn bộ tập dữ liệu. Tuy nhiên,
hiệu năng test của Fused Cox gần như tương đương Clinical Cox,
trong khi MRI-only thấp hơn Clinical-only trong cả năm fold
ở hai kiến trúc.

Vì vậy, kết quả hiện tại ủng hộ việc sử dụng mô hình lâm sàng
làm đường cơ sở mạnh và chưa cung cấp bằng chứng đủ để khẳng
định MRI cải thiện dự báo tiến triển Alzheimer. Cần cohort MRI
lớn hơn, đánh giá độc lập và phân tích selection bias trước
khi đưa ra kết luận tổng quát hơn.
