# Quy tắc chọn trace demo

Xét checkpoint 40.960.000 của cả bốn cấu hình trên cùng seed, map_id và ngân sách. Dùng nhãn thành công upstream để lập ba nhóm minh họa.

1. Cả bốn cấu hình đạt.
2. Có cấu hình đạt và có cấu hình trượt.
3. Cả bốn cấu hình trượt.

Chọn một bộ bốn trace cho mỗi nhóm. Ưu tiên mức 20% trong từng nhóm. Nếu mức đó không có ví dụ, xét các mức dương còn lại rồi tới 0% danh nghĩa. Trong mỗi tập ưu tiên, chọn theo thứ tự tăng của seed 42, 1042, 2042, map_id và ngân sách. Ghi nhóm không có ví dụ nếu toàn bộ tập không chứa trường hợp tương ứng. Áp dụng cùng quy tắc cho mọi cấu hình và ghi danh sách khóa đã chọn.

Các hình map chỉ biểu diễn ô trống và tường. Chỉ số upstream và đường kính BFS được ghi riêng bằng số, không vẽ đường đi. Bộ demo lấy từ tập đánh giá đã công bố trong manifest và dùng để minh họa tình huống cụ thể.
