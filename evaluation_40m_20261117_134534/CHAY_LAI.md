# Chạy lại đánh giá Binary

Mở PowerShell ở thư mục chứa README, dùng môi trường đã cài và đủ gói model/dữ liệu. Chương trình đọc manifest và CSV đã kiểm toán, sau đó đối chiếu map, con trỏ và seed của toàn bộ 1.320 tổ hợp. Với mỗi tổ hợp được chọn, nó nạp checkpoint đã định trước và dùng vòng lặp lấy mẫu stochastic trong `pcgrl_evaluation_v1/evaluate_pcgrl.py`. Kết quả chạy mới nằm trong `ket-qua-cua-ban`.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --kiem-tra-nguon
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --cau-hinh wide_cnn2 --moc 40960000 --seed 42 --ban-do 0 --ngan-sach 20
```

Bốn khóa cấu hình là `narrow_cnn2`, `turtle_cnn2`, `wide_fullyconv2` và `wide_cnn2`. Chọn seed 42, 1042 hoặc 2042, map từ 0 đến 39, ngân sách từ 0 đến 100 theo bước 10. Chọn mốc 10240000, 20480000 hoặc 40960000. Wide - CNN có dữ liệu ở hai mốc sau. Mốc 0 gọi đối chứng ngẫu nhiên của ba representation. Đối chứng Wide dùng khóa `wide_fullyconv2`.

Khi cần chạy tất cả 18.480 lượt, dùng lệnh sau. Thời gian sẽ dài hơn nhiều so với việc dựng lại bảng từ CSV bằng notebook.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --tat-ca
```

Mỗi lượt được so sánh với trace lưu ở đường dẫn `trace_path`. Các cờ kết thúc, số bước, số lần sửa, tổng reward, bản đồ đầu/cuối và cả hai phép đo đường kính phải khớp. Thời gian chạy phụ thuộc máy. Gói giữ mã đánh giá lịch sử để đối chiếu, còn lệnh trên xử lý đường dẫn tương đối cho cả bản ZIP và bản clone. [Quy tắc chọn trace minh họa](QUY_TAC_CHON_DEMO.md)
