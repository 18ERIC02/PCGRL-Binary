# Chạy lại đánh giá Binary

Mở PowerShell trong thư mục chứa [README](../README.md) sau khi cài môi trường và nạp dữ liệu. Lệnh đầu kiểm tra nguồn và 1.320 tổ hợp seed, bản đồ và ngân sách. Lệnh sau chạy lại **một lượt** trên bản đồ 00.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --kiem-tra-nguon
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --cau-hinh wide_cnn2 --moc 40960000 --seed 42 --ban-do 0 --ngan-sach 20
```

## Chọn lượt cần đối chiếu

| Tham số | Giá trị |
|---|---|
| `--cau-hinh` | `narrow_cnn2`, `turtle_cnn2`, `wide_fullyconv2` hoặc `wide_cnn2` |
| `--moc` | `10240000`, `20480000` hoặc `40960000` cho cả bốn cấu hình |
| `--seed` | 42, 1042 hoặc 2042 |
| `--ban-do` | 0 đến 39 trong nhóm của seed đã chọn |
| `--ngan-sach` | 0 đến 100, cách nhau 10 điểm phần trăm |

Để thử đối chứng ngẫu nhiên, đặt `--moc 0`. Đối chứng Wide dùng khóa `wide_fullyconv2`. Mốc 10,24 triệu của Wide - CNN nằm trong [đợt đánh giá bổ sung](../evaluation_wide_cnn_10240000/summary.csv).

Chương trình lấy mẫu hành động theo xác suất của mô hình, dùng lại bản đồ, con trỏ và seed đã lưu. Mỗi lượt được đối chiếu với tệp `trace_path` về hành động, bản đồ, phần thưởng, số bước, số lần sửa, điều kiện dừng và hai phép đo đường kính. Kết quả mới nằm trong `ket-qua-cua-ban/`.

## Chạy toàn bộ 19.800 lượt

Lệnh dưới đây chạy 18.480 lượt ban đầu và 1.320 lượt bổ sung. Nếu chỉ cần dựng lại bảng và hình, hãy chạy notebook từ CSV để tiết kiệm thời gian.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py --tat-ca
```

[Quy tắc chọn ví dụ để phát lại](QUY_TAC_CHON_DEMO.md)
