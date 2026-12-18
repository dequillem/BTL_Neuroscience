# CHÚ THÍCH HÌNH — V2.1

## Hình 1. So sánh Harrell's C-index trên tập kiểm tra

Biểu đồ thể hiện mean C-index của sáu cấu hình mô hình
trên năm test folds. Thanh sai số biểu thị độ lệch chuẩn
giữa các folds.

Các giá trị này là thống kê mô tả, không phải khoảng tin cậy
và không phải C-index tính trên một tập OOF gộp.

**Diễn giải:** Clinical-only và Fused có kết quả cao hơn
MRI-only. Fused Cox và Clinical Cox có mean test C-index
gần tương đương.

Fused Cox được chọn theo validation trên năm folds.
Do 102 đối tượng có vai trò test ở một fold và validation
ở fold khác, kết quả test tổng hợp của mô hình được chọn
không phải xác nhận độc lập hoàn toàn sau lựa chọn mô hình.

## Hình 2. So sánh Harrell's C-index trên tập validation

Biểu đồ thể hiện validation C-index trung bình của sáu
cấu hình mô hình trên năm folds. Fused Cox có giá trị trung
bình cao nhất và được giữ làm ứng viên chính cho full-data refit.

Đây là kết quả dùng để lựa chọn mô hình, không phải
independent test của mô hình refit.

## Lưu ý khi trình bày

- Không gọi C-index là accuracy.
- Không diễn giải SD giữa folds thành confidence interval.
- Không kết luận MRI không có giá trị.
- Chỉ kết luận chưa chứng minh được giá trị dự báo bổ sung
  của MRI trong thí nghiệm hiện tại.
- Phân biệt within-fold disjointness với cross-fold
  test/validation role overlap.
- Không gọi full-data refit là independent test.
