# Đánh giá cuối Binary PCGRL tại 40,96 triệu transition

> Hồ sơ của đợt đánh giá 40,96 triệu và các đối chiếu có tại thời điểm đó. Kết quả bổ sung của Wide - CNN ở 10,24 triệu được công bố riêng trong [bảng 11 ngân sách](../evaluation_wide_cnn_10240000/summary.csv).

**PASS trong phạm vi kiểm toán bên dưới.** Đủ 5.280 episode mới và kiểm toán lại 13.200 episode dùng để đối chiếu. Tại 20%, tỷ lệ đạt tăng với Narrow - CNN, Turtle - CNN, Wide - CNN. Tỷ lệ đạt giảm với Wide - FullyConv.

## Kết quả chính tại ngân sách 20%

Mỗi mẫu số 120 gồm ba seed với 40 map/seed. Đpt là điểm phần trăm. Tỷ lệ ± SD là trung bình và độ lệch chuẩn tổng thể (`ddof=0`) trên ba tỷ lệ seed. Mỗi seed dùng nhóm map riêng nên SD phản ánh cả khác biệt run và nhóm map. Bảng đầy đủ ghi số đạt trên 40 cho từng seed ở mọi ngân sách. [Bảng đầy đủ](BANG_DAY_DU.md) · [CSV từng seed](per_seed.csv)

| Cấu hình | Random | 10,24 triệu | 20,48 triệu | 40,96 triệu | Tỷ lệ 40,96 ± SD | Δ từ 20,48 (đpt) | BFS 40,96 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Narrow - CNN | 2/120 | 15/120 | 19/120 | 36/120 | 30,00% ± 3,54 đpt | +14,17 | 36/120 |
| Turtle - CNN | 0/120 | 19/120 | 45/120 | 76/120 | 63,33% ± 5,14 đpt | +25,83 | 74/120 |
| Wide - FullyConv | 0/120 | 51/120 | 105/120 | 103/120 | 85,83% ± 1,18 đpt | -1,67 | 101/120 |
| Wide - CNN | 0/120 | — | 7/120 | 40/120 | 33,33% ± 5,14 đpt | +27,50 | 39/120 |

| Ghép cặp 20,48 → 40,96 | Cả hai đạt | Chỉ 20,48 đạt | Chỉ 40,96 đạt | Cả hai trượt |
| --- | --- | --- | --- | --- |
| Narrow - CNN | 13 | 6 | 23 | 78 |
| Turtle - CNN | 36 | 9 | 40 | 35 |
| Wide - FullyConv | 95 | 10 | 8 | 7 |
| Wide - CNN | 3 | 4 | 37 | 76 |

| Chỉ số 20,48 → 40,96 | Liên thông (%) | Vùng | Δ length | Δ BFS | Lần sửa | Bước/episode |
| --- | --- | --- | --- | --- | --- | --- |
| Narrow - CNN | 27,50 → 50,83 | 3,42 → 2,99 | 13,57 → 15,75 | 13,72 → 15,88 | 37,36 → 35,88 | 224,86 → 227,14 |
| Turtle - CNN | 51,67 → 69,17 | 2,36 → 1,69 | 21,13 → 26,20 | 21,55 → 26,20 | 34,89 → 29,75 | 385,57 → 212,88 |
| Wide - FullyConv | 89,17 → 85,83 | 1,17 → 1,23 | 31,14 → 40,27 | 31,04 → 40,24 | 25,97 → 26,86 | 30,27 → 29,39 |
| Wide - CNN | 30,83 → 50,00 | 3,69 → 2,68 | 12,80 → 19,96 | 13,07 → 20,04 | 38,22 → 34,95 | 160,79 → 139,82 |

Ở Wide - FullyConv, số episode kết thúc không liên thông tăng từ 13 lên 17, trong khi số episode liên thông nhưng thiếu mức tăng đường đi giảm từ 2 xuống 0. Vì vậy, độ tăng path-length trung bình cao hơn vẫn đi cùng tỷ lệ đạt thấp hơn. Số lần sửa và số bước trong bảng tính cả các episode đạt sớm. [Chi tiết ghép cặp](paired_episodes.csv) · [Tổng hợp ghép cặp](paired_summary.csv)

## Thay đổi qua các ngân sách

| Cấu hình | Tăng 20,48 → 40,96 | Giảm | Bằng nhau | Số đạt từng seed ở 20% |
| --- | --- | --- | --- | --- |
| Narrow - CNN | 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100% | — | 0% | 42 7→14/40 · 1042 8→11/40 · 2042 4→11/40 |
| Turtle - CNN | 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100% | — | 0% | 42 18→28/40 · 1042 9→23/40 · 2042 18→25/40 |
| Wide - FullyConv | 30%, 40%, 50%, 60%, 70%, 80% | 10%, 20% | 0%, 90%, 100% | 42 36→34/40 · 1042 32→34/40 · 2042 37→35/40 |
| Wide - CNN | 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100% | 0% | — | 42 3→11/40 · 1042 2→16/40 · 2042 2→13/40 |

![So sánh tỷ lệ qua checkpoint và theo ngân sách](plots/success_by_budget.png)

[Đường cong từng seed tại 40,96 triệu](plots/seed_curves_40m.png) · [Chênh lệch ghép cặp](plots/paired_deltas.png)

Tại 100%, số đạt ở checkpoint cuối lần lượt là Narrow - CNN 117/120, Turtle - CNN 118/120, Wide - FullyConv 120/120, Wide - CNN 107/120. Tại 0% danh nghĩa, các checkpoint cuối có 0/480 episode đạt upstream và 1/480 episode kết thúc với 0 lần sửa. Các episode ở nhiều ngân sách cho một model–map dùng chung tiền tố. Phép so sánh 10,24, 20,48 và 40,96 triệu cũng dùng các checkpoint của cùng run. Các điểm này mô tả kết quả tại mốc đã lưu.

## Hai kiến trúc Wide tại 40,96 triệu

Ở 20%, Wide - FullyConv đạt **103/120** và Wide - CNN đạt **40/120**. Ghép cặp có **37** cả hai đạt, **66** chỉ Wide - FullyConv đạt, **3** chỉ Wide - CNN đạt và **14** cả hai trượt. Chênh lệch Wide - CNN − Wide - FullyConv là **-52,50 đpt**. Trong 11 mức, Wide - FullyConv cao hơn ở 10 mức (10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%), Wide - CNN cao hơn ở 0 (—), bằng nhau ở 1 (0%). Thiết kế hai policy khác nhau đồng thời ở cách biểu diễn đặc trưng, đầu actor, critic, số tham số và padding. Kết quả đo hiệu quả của các cấu hình trọn vẹn trên bộ map này. [Đồ thị hai kiến trúc Wide](plots/wide_40m_comparison.png)

## Độ nhạy với đường kính BFS

| Cấu hình | Random đổi nhãn | 10,24 triệu đổi nhãn | 20,48 triệu đổi nhãn | 40,96 chỉ upstream đạt | 40,96 chỉ BFS đạt |
| --- | --- | --- | --- | --- | --- |
| Narrow - CNN | 9 | 17 | 9 | 0 | 1 |
| Turtle - CNN | 0 | 7 | 10 | 27 | 0 |
| Wide - FullyConv | 0 | 34 | 9 | 19 | 0 |
| Wide - CNN | — | — | 18 | 16 | 0 |

Tại 40,96 triệu có **63/5.280** episode đổi nhãn. Hai chiều đổi nhãn có thể cùng xảy ra vì tiêu chí dùng **độ tăng** từ map đầu, và phép xấp xỉ upstream ảnh hưởng cả hai đầu. Một map cuối được tính lại tại nhiều ngân sách có thể xuất hiện ở nhiều hàng. [CSV các episode đổi nhãn](metric_disagreements.csv)


## Thiết kế và checkpoint

Đánh giá 12 checkpoint cuối đã định trước tại **40.960.000 transition/run**. Manifest liên kết từng run với phiên `COMPLETE`, exit code 0, checkpoint nguồn 20,48 triệu, hash `COMMITTED.json`, `model.zip`, `runtime.pkl` và cấu hình hiệu lực. Mỗi checkpoint cuối có 40.960.000 timesteps, 25.600 epoch PPO cộng dồn và 102.400 optimizer step. Lượt đánh giá thực hiện **0 optimizer step**. CPU hai luồng Torch là thiết bị inference như hai lượt đánh giá trước. `runtime.pkl` được kiểm tra SHA-256. Trạng thái resume trong tệp này nằm ngoài phạm vi đánh giá policy. [Manifest](manifest.json) · [Preflight](preflight.json) · [Smoke 12 model](smoke.json)

| Cấu hình | Tensor CHW | Tiền xử lý | Số hành động | Tổng tham số | Dùng bởi PPO |
| --- | --- | --- | --- | --- | --- |
| Narrow - CNN | 1×28×28 | Crop tịnh tiến theo con trỏ, ngoài map là tường | 3 | 584.135 | 582.596 |
| Turtle - CNN | 1×28×28 | Crop tịnh tiến theo con trỏ, ngoài map là tường | 6 | 587.213 | 584.135 |
| Wide - FullyConv | 1×14×14 | Tensor map gốc | 392 | 247.171 | 247.171 |
| Wide - CNN | 1×28×28 | Đệm tường cố định 7 ô mỗi phía | 392 | 782.153 | 782.153 |

Các quan sát là một kênh `float32` gồm 0 (trống) và 1 (tường). Ba cấu hình có đuôi CNN trải phẳng đặc trưng theo thứ tự NHWC trước lớp kết nối đầy đủ. Wide - FullyConv sắp xếp điểm số hành động theo `(y,x,tile)`. Với hai cấu hình Wide, action `2*(14*y+x)+tile` chỉ định ô và giá trị cần ghi. Narrow có ba hành động gồm bỏ qua, ghi trống, ghi tường. Turtle có bốn hướng di chuyển với kẹp biên và hai hành động ghi tại con trỏ. Smoke kiểm tra cả 392 chỉ số của Wide và các hành động Narrow/Turtle trên fixture tổng hợp. Replay kiểm tra vị trí và chuyển tiếp phát sinh trên toàn bộ trace. Wide - CNN dùng đệm cố định và actor dense do đồ án triển khai.

`run.json` và dữ liệu checkpoint xác nhận huấn luyện dùng SB3 PPO, CUDA, DummyVecEnv(50), 128 bước mỗi env, rollout 6.400 transition, minibatch 1.600, 4 epoch, Adam LR cố định `2,5×10⁻⁴`, clip policy/value `0,2`, `gamma=0,99`, `gae_lambda=0,95`, `ent_coef=0,01`, `vf_coef=0,5`, `max_grad_norm=0,5` và chuẩn hóa advantage. Factory huấn luyện dùng ngân sách sửa 20%. Python 3.11.3, NumPy 2.4.6, PyTorch 2.13.0+cu126, Gymnasium 1.4.0, SB3 2.9.2. Đây là phép so sánh trong bản triển khai SB3 của dự án, dùng luật môi trường theo snapshot `0385b2e7c20ad6726f9855eb83d033f08c6bac02`.

## Giao thức đánh giá

- **5.280 episode mới** từ 12 model × 40 map × 11 ngân sách. Bộ map có 120 map nhị phân 14×14. Seed huấn luyện 42, 1042, 2042 lần lượt gắn với nhóm `g=0,1,2` gồm 40 map riêng, cùng con trỏ khởi tạo đã lưu cho Narrow và Turtle. SHA-256 bộ map `2f1c3364335f470e2709586199ec5598473eb276244c788c4b01bab2697f34b2`.
- Giữ `action_seed = 3030000 + 1000*g + map_id` và `trajectory_seed = 4040000 + 1000*g + map_id`, `map_id` từ 0 tới 39. Với PPO, evaluator CPU chuẩn hóa vector xác suất thành `float64` rồi lấy mẫu categorical bằng inverse CDF với `searchsorted(..., side='right')`. Dùng đúng chuỗi uniform PCG64 cục bộ và tiền tố chung giữa ngân sách. Với Random, lấy mẫu đều trên các hành động nguyên bản. Một episode mỗi tổ hợp, checkpoint cố định.
- Ngân sách từ 0% đến 100% theo bước 10 điểm phần trăm. Với tỷ lệ `p`, tối đa `max(int(p*196),1)` lần sửa thực sự và `196` bước hành động trên mỗi đơn vị của giới hạn sửa. **0% danh nghĩa cho phép một lần sửa thực**, tối đa 196 bước. Episode có thể hết bước với 0 lần sửa. Mức 20% cho phép 39 lần sửa, tối đa 7.644 bước. Ghi lại các cờ dừng đồng thời nếu có.
- Goal upstream yêu cầu đúng một vùng ô trống liên thông 4 hướng và tăng ít nhất 20 ở `calc_longest_path` so với map đầu. Dừng khi đạt goal, chạm edit cap hoặc iteration cap. `terminated=True`, `truncated=False`. Reward giữ nguyên: giảm khoảng cách số vùng tới 1 nhân 5, cộng thay đổi `path-length` upstream. Đếm một lần sửa ngay khi giá trị ô đổi, kể cả ô từng sửa trước đó.
- BFS đo đường kính chính xác là giá trị lớn nhất của khoảng cách ngắn nhất hữu hạn giữa các ô trống trong từng thành phần, lấy lớn nhất toàn map. BFS chạy từ mọi ô trống trên **chính map đầu và cuối của episode upstream**. Nhãn bổ sung yêu cầu liên thông và tăng đường kính ít nhất 20. Đây là phép đo độ nhạy của nhãn trên đầu ra đã có, với điều kiện dừng/reward của lượt chạy giữ nguyên.
- Tái sử dụng **13.200 episode** sau khi xác minh thiết kế, checkpoint, hash, trace và CSV. Gồm 3.960 Random, 3.960 ở 10,24 triệu cho Narrow - CNN, Turtle - CNN, Wide - FullyConv và 5.280 ở 20,48 triệu cho bốn cấu hình. Random Wide là cùng một đối chứng cho cả hai kiến trúc. Mốc 10,24 triệu của Wide - CNN để trống trong so sánh.


## Kiểm toán và phạm vi PASS

| Kiểm tra | Trạng thái | Bằng chứng |
| --- | --- | --- |
| Nguồn, seed, timesteps, cấu hình, SHA-256 của 12 checkpoint cuối | PASS | `preflight.json`, `manifest.json` và chữ ký model khi nạp |
| Smoke cho 12 model, shape actor/critic và action mapping | PASS | `smoke.json`, `smoke.log` |
| Tính toàn vẹn episode và đủ tổ hợp | PASS | 5.280 commit mới, 13.200 trace đối chiếu, 18.480 khóa duy nhất, 0 lỗi kiểm toán |
| Trọng số và Adam giữ nguyên bằng chữ ký trước/sau inference | PASS | 12 mục `weight_checks` trong `evaluation_status.json` |
| Bỏ qua dữ liệu staging, tái dùng commit hợp lệ, phát hiện payload hỏng | PASS | Thử trên bản sao cách ly một episode đã chạy trong `resume_check.json` |
| Phát lại hành động, map cuối, vị trí con trỏ, reward từng bước, cờ dừng, mục tiêu | PASS | 9.912.387 hành động từ toàn bộ trace. Bộ replay bitset độc lập với vòng ghi episode |
| Đường kính BFS so với Floyd–Warshall | PASS | 148 ma trận khác nhau gồm 120 map gốc và các map cuối có đổi nhãn |
| RNG lấy mẫu | PASS trong phạm vi đối chiếu | 2.280.900 uniform mới khớp PCG64 và rơi vào khoảng CDF được lưu. 36 hành động có đối chiếu trực tiếp với model |

Evaluator ghi vào `pending/`, tính checksum và publish nguyên thư mục chỉ sau khi đủ payload. Khi resume, kiểm tra toàn bộ checksum và danh tính trước khi bỏ qua episode đã commit. Commit sai checksum làm evaluator dừng để điều tra. Lượt chạy ghi 5.280 episode mới và bỏ qua 0 commit có sẵn, mất 46,0 phút cho phần đánh giá. [Log](evaluation.log) · [Kết quả kiểm toán](audit.json) · [Checksum trace và kết quả](episode_hashes.csv)

Để tăng tốc, evaluator tái dùng xác suất CPU khi toàn bộ tensor quan sát giống từng byte trong cùng model. Smoke so với evaluator không cache trên 12 episode tổng hợp và thấy trace giống từng phần tử. Với dữ liệu chính, kiểm toán tái tạo uniform ở mọi bước. Giá trị biên CDF được ghi bởi evaluator và được tính lại **trên các probe** trước, giữa và cuối của map 00, ngân sách 20%, cho từng model. Probe đọc quan sát dựng độc lập từ trace và gọi policy CPU trực tiếp, bỏ cache. Dữ liệu ghi gồm biên của action đã chọn. Xác suất ở các action khác và việc toàn bộ vector logits đúng tại từng bước chưa được tái tính độc lập. Trace PPO cũ hỗ trợ kiểm chứng động lực và tiền tố quỹ đạo, với lấy mẫu ở mọi bước được xác minh riêng cho Random. [Các probe policy](policy_spot_checks.csv)


## Demo phát lại

| Nhóm | Khóa chung của bốn cấu hình | Ảnh |
| --- | --- | --- |
| Cả bốn đạt | 42 · map 3 · 20% | [Bản đồ](demo/all_success.png) |
| Có cấu hình đạt và trượt | 42 · map 0 · 20% | [Bản đồ](demo/mixed.png) |
| Cả bốn trượt | 42 · map 5 · 20% | [Bản đồ](demo/all_failure.png) |

Các tệp NPZ có toàn bộ trạng thái, hành động, vị trí, reward và chỉ số từng bước. Quy tắc chọn cố định ưu tiên 20%, sau đó các mức dương khác rồi 0%, thứ tự seed, map và ngân sách. [Quy tắc](QUY_TAC_CHON_DEMO.md) · [Manifest demo](demo/selection.csv) · [Hướng dẫn phát lại](CHAY_LAI.md)

## Phạm vi dùng trong đồ án

Có thể báo số đạt trên 120 map ở 20%, khác biệt trước–sau trên cặp và sự phụ thuộc vào ngân sách, kèm kết quả từng seed và kiểm tra BFS. Đợt kéo dài đến 40,96 triệu được quyết định sau khi đã xem kết quả 20,48 triệu. Bộ map cố định cũng đã được dùng trong các lượt trước. Các chênh lệch là mô tả trên bộ map và ba run ghép cặp này, gồm ảnh hưởng khác biệt nhóm map giữa seed. Dữ liệu của vài mốc và phép so sánh các cấu hình trọn vẹn chưa đủ để kết luận hội tụ, tác động riêng của representation hay số tham số, hoặc tái lập đầy đủ bài báo PCGRL 2020.
