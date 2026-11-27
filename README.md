# Binary PCGRL

**Triển khai và đánh giá thực nghiệm sinh bản đồ nhị phân (Binary) bằng học tăng cường (PCGRL)**

Một bản đồ có 14 × 14 ô. Trong demo, ô tối là tường và ô sáng là ô đi được. Tác nhân lần lượt giữ nguyên hoặc đổi giá trị các ô theo cách biểu diễn đã chọn. Một bản đồ đạt khi tất cả ô đi được thuộc đúng một vùng liên thông bốn hướng và **đường kính ước tính (thuật toán gốc) tăng ít nhất 20 bước so với bản đồ đầu**. Hai đầu mút có thể thay đổi sau mỗi lần sửa.

Ở mốc 40,96 triệu bước huấn luyện và ngân sách sửa 20%, cùng chấm bằng đường kính ước tính, Narrow - CNN đạt **36/120**, Turtle - CNN **76/120**, Wide - FullyConv **103/120** và Wide - CNN **40/120**. Mỗi cấu hình dùng cùng ba nhóm bản đồ. Hai cấu hình Wide cùng chọn tọa độ và loại ô nhưng khác mạng, đệm biên và số tham số. Khoảng cách 63 bản đồ đạt thuộc về hai cấu hình đã chạy. [Bảng kết quả ghép cặp](evaluation_40m_20261117_134534/paired_summary.csv)

## Xem báo cáo và bài bảo vệ

Mở PowerShell **ngay trong thư mục có README này**. Bản ZIP nộp bài có hai bản Word chỉnh sửa được trong `bao-cao`. PDF trong Git đã bỏ tên tác giả ở thuộc tính tệp. PDF nộp bài giữ bản đã nghiệm thu. Cả hai cùng nội dung và liên kết.

```powershell
Invoke-Item .\Bao-cao-PCGRL.pdf
Invoke-Item .\Slide-bao-ve-PCGRL.pptx
```

## Chạy ví dụ bản đồ 00

Dùng Windows x64, cài **Python 3.11.3 64-bit** với Tcl/Tk và kiểm tra bằng `python --version`. Script tạo môi trường riêng cạnh README. Phiên bản Python, Gymnasium, NumPy, PyTorch và Stable-Baselines3 được bộ nạp model đối chiếu với manifest. [Trình cài Windows của Python 3.11.3](https://www.python.org/downloads/release/python-3113/)

**Nếu nhận ZIP từ giảng viên hoặc học viên**, giải nén toàn bộ vào một thư mục riêng, ví dụ `C:\PCGRL Demo`. Model và dữ liệu đã có sẵn. **Nếu clone bằng Git**, lấy thêm `PCGRL-Binary-models-data.zip` đi cùng phiên bản mã này. Đặt tệp cạnh thư mục clone rồi chạy lệnh dưới từ trong repo. Script đọc manifest tại `nguon-goc`, kiểm SHA-256 và đặt từng tệp về đúng vị trí. Gói hiện được bàn giao cục bộ để chủ đồ án đính kèm khi phát hành trên Git.

```powershell
python -B .\cong-cu\nhan_du_lieu.py ..\PCGRL-Binary-models-data.zip
```

Ở cả hai bản, cài thư viện rồi mở cửa sổ demo bằng các lệnh sau. Lần cài đầu cần Internet. Nếu máy có nhiều Python, thêm `-Python 'đường dẫn đến python.exe'` sau tên script cài. Có thể thêm `-Wheelhouse 'thư mục wheel'` nếu đã có đủ các wheel Windows x64 đúng phiên bản.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\cong-cu\cai-dat.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\pcgrl_demo\Launch-PCGRL-Demo.ps1
```

- **Phát lại trace đã lưu.** Chọn nhóm **Kết quả khác nhau**. Bốn khung cùng bắt đầu ở bản đồ **00** của seed **42**, với 20 vùng và đường kính ước tính 25. Bấm **Từng bước**, kéo thanh thời gian để so sánh rồi bấm **Đặt lại**. Ở khung cuối, Narrow - CNN còn một vùng và đạt 57 bước. Wide - CNN còn ba vùng và đạt 42 bước. Ngưỡng trên bản đồ này là 45 bước.
- **Suy luận trực tiếp.** Chọn **So sánh 4 mô hình**, seed model **42**, mốc **40,96**, nguồn **Map đánh giá**, nhóm **42**, map **00**, ngân sách **20%**. Giữ seed hành động theo giao thức rồi bấm **Nạp và chuẩn bị**. Dùng **Từng bước** hoặc **Chạy**. Mỗi khung nhận hành động lấy mẫu từ checkpoint tương ứng. **Đặt lại** cho phép chạy lại điều kiện vừa chọn.
- 196 ô × 20% = 39,2, lấy phần nguyên thành tối đa **39 lần đổi ô**. Hành động giữ nguyên ô hoặc di chuyển con trỏ vẫn tốn một bước. Mức 0% danh nghĩa trong mã cho phép một lần đổi. **Đường kính chính xác (BFS)** đo lại trên cùng bản đồ để kiểm độ nhạy. Phần thưởng, tiêu chí đạt và điều kiện dừng vẫn dùng phép đo gốc.

Demo dùng **CPU, hai luồng PyTorch**. Đồ án đã huấn luyện bằng CUDA trên máy Windows RAM 16 GB, GTX 1650 Ti 4 GB. Môi trường được khóa theo bản PyTorch `2.13.0+cu126` dùng trong thí nghiệm. Bản này cũng chạy suy luận trên CPU. [Danh mục wheel CUDA 12.6 của PyTorch](https://download.pytorch.org/whl/cu126/torch/)

## Chạy notebook và đối chiếu một lượt đánh giá

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\chay_notebook.py
.\.venv\Scripts\python.exe -B -X utf8 .\cong-cu\danh_gia.py
```

Lệnh đầu chạy 15 ô mã bằng một kernel mới, dựng 7 hình và lưu **bản notebook vừa chạy** trong `ket-qua-cua-ban`. Muốn chỉnh trực tiếp, mở `Binary-PCGRL.ipynb` bằng trình đọc notebook và chọn kernel `.venv` của thư mục này. Notebook đọc CSV 18.480 lượt, 13 log của seed 42 và 12 checkpoint cuối trong phụ lục.

Lệnh thứ hai chạy lại một lượt Wide - FullyConv trên map 00, seed 42, mốc 40,96 triệu và ngân sách 20%. Chương trình đối chiếu hành động, map, con trỏ, phần thưởng và chỉ số với trace đã lưu. [Chọn cấu hình, mốc hoặc chạy lại toàn bộ đánh giá](evaluation_40m_20261117_134534/CHAY_LAI.md)

## Tìm mã, mô hình và kết quả

| Vị trí | Nội dung |
|---|---|
| `gym-pcgrl/` | Mã tác giả dùng đối chiếu các luật Binary, Narrow, Turtle, Wide và các kiến trúc. Bản trích từ commit `0385b2e7c20ad6726f9855eb83d033f08c6bac02` đã nằm trong Git. [Mã gym-pcgrl](https://github.com/amidos2006/gym-pcgrl) · [Giấy phép MIT của tác giả](gym-pcgrl/LICENSE) |
| `reproduction_binary/` | Phần chuyển môi trường sang Gymnasium và chính sách CNN sang PyTorch/SB3 của đồ án. `protocol_lock/` chứa giao thức, 120 map cố định, vị trí đầu và các seed đánh giá. |
| `main_training/`, `main_training_extend_20m/`, `main_training_extend_40m/` | Learner PPO, lưu/khôi phục checkpoint và các chiến dịch nối tiếp. `hardware_benchmark/resources.py` được learner dùng để theo dõi tài nguyên. |
| `main_training_wide_cnn2/` | Wide - CNN bổ sung của đồ án dùng đệm cố định bảy ô tường và mạng Cnn2. Tên trong mã của ba cấu hình còn lại là Narrow/Cnn2, Turtle/Cnn2 và Wide/FullyConv2. FullyConv2 cũng là một mạng tích chập. |
| `nguon-goc/checkpoints.json` | 33 checkpoint có đường dẫn và ba SHA-256 tương ứng với `model.zip`, `runtime.pkl` và `COMMITTED.json`. Có 9 bộ ở 10,24 triệu, 12 ở 20,48 triệu và 12 ở 40,96 triệu. Wide - CNN có hai mốc sau. |
| `evaluation_40m_20261117_134534/` | Manifest nối checkpoint với seed–map–ngân sách. `episodes_recomputed.csv` chứa 14.520 lượt PPO và 3.960 lượt ngẫu nhiên. `demo/` có 12 trace để phát lại. Các thư mục đánh giá lịch sử giữ tên mà manifest tham chiếu. |
| `pcgrl_demo/` | Giao diện Tkinter, worker suy luận CPU và bộ đọc trace. Nút lưu trong ứng dụng ghi các phiên mới vào `pcgrl_demo/sessions/`. |

Ba seed huấn luyện 42, 1042, 2042 được ghép với ba nhóm 40 bản đồ riêng. Các so sánh dùng chung map, seed hành động và ngân sách trong mỗi cặp. Các mốc nối tiếp cùng run và các ngân sách ghép cặp có liên hệ với nhau. Kết quả được diễn giải cho giao thức SB3 và bộ bản đồ này. [Bảng từng seed](evaluation_40m_20261117_134534/per_seed.csv) · [Hồ sơ kiểm toán](evaluation_40m_20261117_134534/audit.json)

## Kiểm tra gói phát hành

`nguon-goc/goi-du-lieu.json` ghi kích thước và SHA-256 của ZIP đi kèm. `nguon-goc/tep-du-lieu.tsv` liệt kê đường dẫn tương đối, kích thước và SHA-256 từng tệp. Có thể kiểm lại toàn bộ model và dữ liệu đã giải nén bất cứ lúc nào.

```powershell
python -B .\cong-cu\nhan_du_lieu.py --kiem-tra
```

Nguồn của báo cáo, slide và notebook được ghi tại `nguon-goc/tai-lieu.json`. Bản notebook phân phối tự tìm dữ liệu từ thư mục hiện tại. Những đường dẫn cũ trong hồ sơ vận hành đã chuyển thành đường dẫn tương đối và được đối chiếu SHA trước/sau trong `nguon-goc/duong-dan-di-dong.json`. Các checkpoint cuối chứa cả trạng thái khôi phục. Launcher 40,96 triệu ghi lại mốc đã hoàn thành của chiến dịch.
