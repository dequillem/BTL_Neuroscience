# Chú thích hình — Results Freeze

## Hình 1. So sánh Harrell's C-index trên tập kiểm tra

Biểu đồ thể hiện trung bình C-index của sáu cấu hình mô hình
trên năm test folds. Thanh sai số biểu thị độ lệch chuẩn giữa
các fold. Giá trị này là thống kê mô tả của các fold, không
phải khoảng tin cậy.

**Thông điệp:** Các cấu hình Clinical-only và Fused có kết quả
cao hơn MRI-only trong thí nghiệm hiện tại. Fused Cox và
Clinical Cox có test mean C-index gần tương đương.

## Hình 2. So sánh Harrell's C-index trên tập validation

Biểu đồ thể hiện validation C-index trung bình trên năm folds
của sáu cấu hình mô hình. Fused Cox có giá trị trung bình cao
nhất và được chọn làm ứng viên chính cho bước refit toàn bộ.

**Thông điệp:** Lựa chọn mô hình dựa trên validation; biểu đồ
không phải đánh giá independent test của mô hình refit.

## Lưu ý khi đưa hình vào báo cáo

- Không gọi C-index là accuracy.
- Không diễn giải SD giữa folds thành confidence interval.
- Không kết luận MRI không có giá trị; chỉ nói chưa chứng minh
  được giá trị dự báo bổ sung trong thí nghiệm này.
- Không gọi full-data refit là independent test.
