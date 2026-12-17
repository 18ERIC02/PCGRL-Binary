# Binary PCGRL

[Đọc báo cáo](Bao-cao-PCGRL.pdf) | [Slide bảo vệ (16 trang)](Slide-bao-ve-PCGRL.pptx) | [Mở notebook](Binary-PCGRL.ipynb) | [Bản Word](bao-cao/Bao-cao-PCGRL.docx)

Binary PCGRL dùng học tăng cường để sửa bản đồ 14 × 14 gồm tường và ô trống. Bản đồ đạt khi các ô trống nối thành một vùng và đường kính ước tính tăng ít nhất 20 bước so với ban đầu.

Bản đồ 00 (seed 42) có 20 vùng và đường kính ban đầu 25 bước. Sau 19 lần sửa, Wide - FullyConv đã vượt ngưỡng 45 bước nhưng vẫn còn bốn vùng. Đến lần sửa thứ 31, các ô trống mới nối thành một vùng và đường kính đạt 67 bước.

## Kết quả ở mức sửa 20%

Mỗi cấu hình có ba lượt huấn luyện độc lập, mỗi lượt 40,96 triệu bước. Các seed 42, 1042 và 2042 gắn với ba bộ riêng, mỗi bộ 40 bản đồ. Bốn cấu hình dùng chung 120 bản đồ. Trên lưới 14 × 14, giới hạn sửa ô 20% cho phép tối đa 39 lần sửa trong mỗi lượt. FullyConv là mạng tích chập hoàn toàn.

| Cấu hình | Cách chọn vị trí | Bản đồ đạt |
|---|---|---:|
| Narrow - CNN | Môi trường chọn ô | 36/120 |
| Turtle - CNN | Tác nhân di chuyển con trỏ | 76/120 |
| Wide - FullyConv | Tác nhân chọn trực tiếp tọa độ | **103/120** |
| Wide - CNN | Tác nhân chọn trực tiếp tọa độ | 40/120 |

Khi so sánh hai cấu hình Wide trên cùng đầu vào, 66 bản đồ chỉ đạt với Wide - FullyConv và 3 bản đồ chỉ đạt với Wide - CNN. Chênh lệch là 52,5 điểm phần trăm. Hai cấu hình khác cả kiến trúc, cách đệm biên và số tham số nên chưa thể tách riêng ảnh hưởng của từng yếu tố.

[Bảng ghép cặp](evaluation_40m_20261117_134534/paired_summary.csv) | [Kết quả theo seed](evaluation_40m_20261117_134534/per_seed.csv)

## Chạy trên Windows

Tải [PCGRL-Binary.zip](https://github.com/18ERIC02/PCGRL-Binary/releases/download/v1.0.5/PCGRL-Binary.zip) và giải nén vào một thư mục ngắn như `D:\PCGRL`. Gói đã bao gồm mô hình và dữ liệu. Các lệnh dưới đây chạy trong PowerShell tại thư mục chứa README, với [Python 3.11.3 x64](https://www.python.org/downloads/release/python-3113/) có Tcl/Tk.

<details>
<summary>Nếu dùng git clone hoặc Download ZIP từ trang mã nguồn</summary>

Tải [PCGRL-Binary-models-data-cap-nhat.zip](https://github.com/18ERIC02/PCGRL-Binary/releases/download/v1.0.0/PCGRL-Binary-models-data-cap-nhat.zip) và đặt tệp cạnh thư mục dự án. Chạy lệnh sau trong thư mục dự án để kiểm tra SHA-256 và giải nén dữ liệu.

```powershell
python -B .\cong-cu\nhan_du_lieu.py ..\PCGRL-Binary-models-data-cap-nhat.zip
```

</details>

Lệnh đầu cài thư viện một lần. Lệnh thứ hai mở demo.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\cong-cu\cai-dat.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\pcgrl_demo\Launch-PCGRL-Demo.ps1
```

- **Phát lại trace đã lưu** - Chọn **Kết quả khác nhau** để so sánh bốn cấu hình trên bản đồ 00.
- **Suy luận trực tiếp** - Chọn **So sánh 4 mô hình**, seed 42, mốc 40,96 triệu, nhóm 42, bản đồ 00 và mức sửa 20%. Giữ seed hành động mặc định, bấm **Nạp và chuẩn bị** rồi **Chạy**.

## Kiểm tra kết quả

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\chay_notebook.py
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py
```

Lệnh đầu dựng lại các bảng và 7 hình trong `ket-qua-cua-ban/`. Lệnh sau đối chiếu một lượt Wide - FullyConv với trace bản đồ 00. [Cách chọn lượt khác](evaluation_40m_20261117_134534/CHAY_LAI.md)

Notebook tổng hợp 19.800 lượt, gồm 18.480 lượt trong [bộ đánh giá ban đầu](evaluation_40m_20261117_134534/) và 1.320 lượt [bổ sung cho Wide - CNN ở mốc 10,24 triệu](evaluation_wide_cnn_10240000/summary.csv). Môi trường dùng đường kính ước tính để tính phần thưởng và xét điều kiện đạt. Đường kính chính xác (BFS) chỉ dùng để chấm lại cùng cặp bản đồ đầu và cuối.

## Mã nguồn

- [Môi trường và mạng](reproduction_binary/) dựa trên [gym-pcgrl](gym-pcgrl/) tại commit `0385b2e7c20ad6726f9855eb83d033f08c6bac02` ([giấy phép MIT](gym-pcgrl/LICENSE)). Trong mã, `FullyConv2` tương ứng với Wide - FullyConv. Ba cấu hình còn lại dùng `Cnn2` với một lớp kết nối đầy đủ sau các lớp tích chập.
- [Huấn luyện](main_training/), [Wide - CNN](main_training_wide_cnn2/), [mốc 20,48 triệu](main_training_extend_20m/) và [mốc 40,96 triệu](main_training_extend_40m/).
- [Demo](pcgrl_demo/) và [danh sách 36 checkpoint](nguon-goc/checkpoints.json). Để kiểm tra tệp sau khi giải nén, chạy `python -B .\cong-cu\nhan_du_lieu.py --kiem-tra`.
