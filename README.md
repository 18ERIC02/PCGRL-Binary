# Binary PCGRL

[Báo cáo PDF](Bao-cao-PCGRL.pdf) | [Tải slide](Slide-PCGRL.pptx?raw=true) | [Xem notebook](Binary-PCGRL.ipynb) | [Tải đồ án kèm mô hình và dữ liệu](https://github.com/18ERIC02/PCGRL-Binary/releases/latest/download/PCGRL-Binary.zip)

Trên bản đồ 14 × 14, tác nhân học cách đổi tường thành lối đi hoặc ngược lại. Bản đồ đạt khi các ô trống nối thành một vùng và đường kính ước tính tăng ít nhất 20 bước so với ban đầu. Đường kính là độ dài lớn nhất trong các đường đi ngắn nhất giữa hai ô trống cùng vùng.

![Bản đồ 00 của Wide - FullyConv, từ 20 vùng xuống 4 vùng rồi 1 vùng sau 31 lần sửa](pcgrl_demo/ban-do-00.png)

Trên [bản đồ 00](evaluation_40m_20261117_134534/demo/mixed_wide_fullyconv2.json), ô tối là tường, ô sáng là lối đi. Sau 19 lần sửa, Wide - FullyConv đã vượt ngưỡng 45 bước nhưng vẫn còn 4 vùng tách rời. Đến lần sửa thứ 31, các lối đi mới nối thông.

## Kết quả trên 120 bản đồ

Mỗi cấu hình được huấn luyện ba lần, mỗi lần 40,96 triệu bước. Ba seed 42, 1042 và 2042 ứng với ba nhóm riêng, mỗi nhóm 40 bản đồ. Bốn cấu hình dùng chung 120 bản đồ với **tối đa 39 lần sửa mỗi bản đồ** (20% của 196 ô, làm tròn xuống).

| Cấu hình | Cách chọn ô | Số bản đồ đạt |
|---|---|---:|
| Narrow - CNN | Môi trường chọn ô | 36/120 |
| Turtle - CNN | Tác nhân di chuyển con trỏ | 76/120 |
| Wide - FullyConv | Tác nhân chọn tọa độ | **103/120** |
| Wide - CNN | Tác nhân chọn tọa độ | 40/120 |

Trên cùng đầu vào, 66 bản đồ chỉ đạt với Wide - FullyConv (mạng tích chập hoàn toàn) và 3 bản đồ chỉ đạt với Wide - CNN. Chênh lệch là 52,5 điểm phần trăm. Hai cấu hình còn khác cách đệm biên và số tham số nên chưa thể quy chênh lệch này cho riêng kiến trúc mạng.

[Kết quả theo seed](evaluation_40m_20261117_134534/per_seed.csv) | [So sánh ghép cặp](evaluation_40m_20261117_134534/paired_summary.csv)

## Chạy demo trên Windows

Giải nén `PCGRL-Binary.zip` từ liên kết đầu trang. Dùng [Python 3.11.3 64-bit](https://www.python.org/downloads/release/python-3113/) có Tcl/Tk. Mở PowerShell tại thư mục chứa README.

<details>
<summary>Nếu đã dùng git clone hoặc Code → Download ZIP</summary>

Bản mã nguồn thiếu mô hình, nhật ký huấn luyện và dữ liệu từng lượt. Tải [gói dữ liệu riêng](https://github.com/18ERIC02/PCGRL-Binary/releases/download/v1.0.0/PCGRL-Binary-models-data-cap-nhat.zip), đặt cạnh thư mục dự án rồi chạy lệnh này trước khi cài đặt.

```powershell
python -B .\cong-cu\nhan_du_lieu.py
```

</details>

Cài thư viện một lần rồi mở demo.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\cong-cu\cai-dat.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\pcgrl_demo\Launch-PCGRL-Demo.ps1
```

- **Phát lại trace đã lưu** – Chọn **Kết quả khác nhau** để xem bốn cấu hình trên bản đồ 00.
- **Suy luận trực tiếp** – Chọn **So sánh 4 mô hình**, seed 42, mốc 40,96 triệu, nhóm 42, bản đồ 00 và mức sửa 20%. Giữ seed hành động mặc định, bấm **Nạp và chuẩn bị** rồi **Chạy**.

## Kiểm tra kết quả

Dựng lại các bảng và 7 hình của notebook trong `ket-qua-cua-ban/`.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\chay_notebook.py
```

Chạy lại Wide - FullyConv trên bản đồ 00 và đối chiếu từng hành động với dữ liệu đã lưu.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py
```

[Cách chọn lượt khác](evaluation_40m_20261117_134534/CHAY_LAI.md) | [18.480 lượt đánh giá ban đầu](evaluation_40m_20261117_134534/) | [1.320 lượt bổ sung của Wide - CNN ở 10,24 triệu bước](evaluation_wide_cnn_10240000/summary.csv)

<details>
<summary>Mã nguồn và cách tính kết quả</summary>

- [Môi trường và mạng](reproduction_binary/) dựa trên [gym-pcgrl](gym-pcgrl/) tại commit `0385b2e7c20ad6726f9855eb83d033f08c6bac02` ([giấy phép MIT](gym-pcgrl/LICENSE)). Trong mã, `FullyConv2` ứng với Wide - FullyConv. Ba cấu hình còn lại dùng `Cnn2`.
- [Huấn luyện ban đầu](main_training/), [Wide - CNN](main_training_wide_cnn2/), [mốc 20,48 triệu](main_training_extend_20m/) và [mốc 40,96 triệu](main_training_extend_40m/).
- Môi trường dùng đường kính ước tính để tính phần thưởng và xét điều kiện đạt. Notebook dùng đường kính chính xác (BFS) để chấm lại trên cùng cặp bản đồ đầu và cuối.
- Kiểm tra dữ liệu sau khi giải nén bằng `python -B .\cong-cu\nhan_du_lieu.py --kiem-tra`.

</details>
