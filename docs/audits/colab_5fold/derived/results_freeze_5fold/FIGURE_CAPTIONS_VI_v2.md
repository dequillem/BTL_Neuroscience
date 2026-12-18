# CHÚ THÍCH HÌNH — RESULTS FREEZE V2

## Hình 1. So sánh Harrell's C-index trên tập kiểm tra

Biểu đồ thể hiện trung bình C-index của sáu cấu hình mô hình
trên năm test folds. Thanh sai số biểu thị độ lệch chuẩn giữa
các fold.

Các giá trị là thống kê mô tả của từng fold, không phải
khoảng tin cậy và không phải C-index tính trên một tập OOF
gộp duy nhất.

**Diễn giải:** Clinical-only và Fused có kết quả cao hơn
MRI-only trong thí nghiệm hiện tại. Fused Cox và Clinical Cox
có mean test C-index gần tương đương.

Lưu ý: Fused Cox được lựa chọn theo mean validation C-index
trên năm folds. Do có 102 đối tượng giao nhau giữa vai trò
test ở một fold và validation ở fold khác, kết quả test tổng
hợp của mô hình được lựa chọn không phải xác nhận độc lập
hoàn toàn sau quá trình lựa chọn mô hình.

## Hình 2. So sánh Harrell's C-index trên tập validation

Biểu đồ thể hiện validation C-index trung bình của sáu cấu
hình mô hình trên năm folds. Fused Cox có giá trị trung bình
cao nhất và được giữ làm ứng viên chính cho bước full-data refit.

**Diễn giải:** Đây là kết quả dùng cho lựa chọn mô hình,
không phải independent test của mô hình refit.

## Lưu ý khi trình bày

- Không gọi C-index là accuracy.
- Không diễn giải SD giữa folds thành confidence interval.
- Không kết luận MRI không có giá trị.
- Chỉ kết luận chưa chứng minh được giá trị dự báo bổ sung
  của MRI trong thí nghiệm này.
- Phân biệt rõ within-fold disjointness với cross-fold
  validation/test role overlap.
- Không gọi full-data refit là independent test.
