"""Build the Vietnamese report from audited counts and configuration evidence."""
from collections import Counter

from analyze import NAMES, STEPS, episodes
from build_demo import GROUPS
from provenance import HERE, PROTOCOL, PROFILE, SEEDS, BUDGETS, EARLY, MIDDLE, FINAL, read_csv, read_json, require, index, sha


def vn(value, precision=2):
    return f"{float(value):,.{precision}f}".translate(str.maketrans(",.", ".,"))


def integer(value):
    return vn(value, 0)


def signed(value):
    return ("+" if float(value) > 0 else "") + vn(value)


def fraction(row, metric="success"):
    return f"{row[f'{metric}_count']}/{row['n']}"


def percent_mean(row, metric="success"):
    return f"{vn(row[f'{metric}_pct'])}% ± {vn(row[f'seed_sd_{metric}_pct'])} đpt"


def table(headers, rows):
    return "\n".join(("| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)))


def pair_table(rows):
    return table(("Ngân sách", "Cả hai đạt", "Chỉ trái đạt", "Chỉ phải đạt", "Cả hai trượt", "Phải − trái (đpt)"),
                 [(f"{r['budget_pct']}%", r["both_success"], r["left_only"], r["right_only"], r["both_failure"], signed(r["delta_pp"])) for r in rows])


def detail(summary, pairs):
    doc = ["# Bảng đầy đủ đánh giá Binary PCGRL", """
Mỗi hàng có 120 episode, chia đều 40 map cho mỗi seed. Tỷ lệ đạt là trung bình của ba tỷ lệ seed. SD dùng mẫu số 3 (`ddof=0`), đơn vị điểm phần trăm. Cột `Δ length` và `Δ BFS` lần lượt là tăng độ dài upstream và tăng đường kính BFS. Các cột vùng, đường, sửa và bước là trung bình trên 120 episode. `Random Wide` dùng chung cho hai kiến trúc Wide.
"""]
    for profile in PROFILE:
        checkpoints = (MIDDLE, FINAL) if profile == "wide_cnn2" else (0, EARLY, MIDDLE, FINAL)
        for step in checkpoints:
            doc += [f"## {NAMES[profile]} · {STEPS[step]}"]
            rows = [summary[profile, step, b] for b in BUDGETS]
            doc.append(table(("Ngân sách", "42 đạt", "1042 đạt", "2042 đạt", "Đạt tổng", "Tỷ lệ ± SD", "BFS đạt",
                              "Liên thông", "Vùng", "Δ length", "Δ BFS", "Sửa", "Bước"),
                             [(f"{r['budget_pct']}%", *(f"{r[f'seed_{s}_success_count']}/40" for s in SEEDS),
                               fraction(r), percent_mean(r), fraction(r, "exact_success"), fraction(r, "connected"),
                               *(vn(r[f"mean_{m}"]) for m in ("final_regions", "path_delta", "exact_delta", "successful_edits", "steps")))
                              for r in rows]))
    doc += ["## Ghép cặp theo mục tiêu upstream", """
Mỗi cặp có cùng training seed, map, ngân sách, trajectory seed và action seed. Cột chênh lệch lấy số cặp chỉ phải đạt trừ số cặp chỉ trái đạt rồi chia cho 120. Các tệp `paired_per_seed.csv` và `paired_episodes.csv` ghi thêm nhãn BFS và chỉ số ghép cặp ngoài goal upstream.
"""]
    specs = [("20m_to_40m", p, f"{NAMES[p]} · 20,48 → 40,96 triệu") for p in PROFILE]
    specs.append(("wide_at_40m", "wide_fullyconv2", "Wide - FullyConv → Wide - CNN · cùng 40,96 triệu"))
    specs += [("10m_to_40m", p, f"{NAMES[p]} · 10,24 → 40,96 triệu") for p in PROFILE if p != "wide_cnn2"]
    for comparison, p, title in specs:
        doc.extend([f"### {title}", pair_table([pairs[comparison, p, b] for b in BUDGETS])])
    (HERE / "BANG_DAY_DU.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")


def fmt_budgets(budgets):
    return ", ".join(f"{b}%" for b in budgets) or "—"


def methods(manifest):
    upstream_ref = read_json(PROTOCOL)["upstream_commit"]
    return f"""## Thiết kế và checkpoint

Đánh giá 12 checkpoint cuối đã định trước tại **40.960.000 transition/run**. Manifest liên kết từng run với phiên `COMPLETE`, exit code 0, checkpoint nguồn 20,48 triệu, hash `COMMITTED.json`, `model.zip`, `runtime.pkl` và cấu hình hiệu lực. Mỗi checkpoint cuối có 40.960.000 timesteps, 25.600 epoch PPO cộng dồn và 102.400 optimizer step. Lượt đánh giá thực hiện **0 optimizer step**. CPU hai luồng Torch là thiết bị inference như hai lượt đánh giá trước. `runtime.pkl` được kiểm tra SHA-256. Trạng thái resume trong tệp này nằm ngoài phạm vi đánh giá policy. [Manifest](manifest.json) · [Preflight](preflight.json) · [Smoke 12 model](smoke.json)

{table(("Cấu hình", "Tensor CHW", "Tiền xử lý", "Số hành động", "Tổng tham số", "Dùng bởi PPO"), [
        (NAMES[p], "×".join(map(str, sp["shape"])), prep, sp["actions"], integer(sp["total"]), integer(sp["active"]))
        for (p, sp), prep in zip(PROFILE.items(), ("Crop tịnh tiến theo con trỏ, ngoài map là tường",
        "Crop tịnh tiến theo con trỏ, ngoài map là tường", "Tensor map gốc", "Đệm tường cố định 7 ô mỗi phía"), strict=True)])}

Các quan sát là một kênh `float32` gồm 0 (trống) và 1 (tường). Ba cấu hình có đuôi CNN trải phẳng đặc trưng theo thứ tự NHWC trước lớp kết nối đầy đủ. Wide - FullyConv sắp xếp điểm số hành động theo `(y,x,tile)`. Với hai cấu hình Wide, action `2*(14*y+x)+tile` chỉ định ô và giá trị cần ghi. Narrow có ba hành động gồm bỏ qua, ghi trống, ghi tường. Turtle có bốn hướng di chuyển với kẹp biên và hai hành động ghi tại con trỏ. Smoke kiểm tra cả 392 chỉ số của Wide và các hành động Narrow/Turtle trên fixture tổng hợp. Replay kiểm tra vị trí và chuyển tiếp phát sinh trên toàn bộ trace. Wide - CNN dùng đệm cố định và actor dense do đồ án triển khai.

`run.json` và dữ liệu checkpoint xác nhận huấn luyện dùng SB3 PPO, CUDA, DummyVecEnv(50), 128 bước mỗi env, rollout 6.400 transition, minibatch 1.600, 4 epoch, Adam LR cố định `2,5×10⁻⁴`, clip policy/value `0,2`, `gamma=0,99`, `gae_lambda=0,95`, `ent_coef=0,01`, `vf_coef=0,5`, `max_grad_norm=0,5` và chuẩn hóa advantage. Factory huấn luyện dùng ngân sách sửa 20%. Python {manifest['version_info']['python']}, NumPy {manifest['version_info']['libraries']['numpy']}, PyTorch {manifest['version_info']['libraries']['torch']}, Gymnasium {manifest['version_info']['libraries']['gymnasium']}, SB3 {manifest['version_info']['libraries']['stable-baselines3']}. Đây là phép so sánh trong bản triển khai SB3 của dự án, dùng luật môi trường theo snapshot `{upstream_ref}`.

## Giao thức đánh giá

- **5.280 episode mới** từ 12 model × 40 map × 11 ngân sách. Bộ map có 120 map nhị phân 14×14. Seed huấn luyện 42, 1042, 2042 lần lượt gắn với nhóm `g=0,1,2` gồm 40 map riêng, cùng con trỏ khởi tạo đã lưu cho Narrow và Turtle. SHA-256 bộ map `{manifest['pool_sha256']}`.
- Giữ `action_seed = 3030000 + 1000*g + map_id` và `trajectory_seed = 4040000 + 1000*g + map_id`, `map_id` từ 0 tới 39. Với PPO, evaluator CPU chuẩn hóa vector xác suất thành `float64` rồi lấy mẫu categorical bằng inverse CDF với `searchsorted(..., side='right')`. Dùng đúng chuỗi uniform PCG64 cục bộ và tiền tố chung giữa ngân sách. Với Random, lấy mẫu đều trên các hành động nguyên bản. Một episode mỗi tổ hợp, checkpoint cố định.
- Ngân sách từ 0% đến 100% theo bước 10 điểm phần trăm. Với tỷ lệ `p`, tối đa `max(int(p*196),1)` lần sửa thực sự và `196` bước hành động trên mỗi đơn vị của giới hạn sửa. **0% danh nghĩa cho phép một lần sửa thực**, tối đa 196 bước. Episode có thể hết bước với 0 lần sửa. Mức 20% cho phép 39 lần sửa, tối đa 7.644 bước. Ghi lại các cờ dừng đồng thời nếu có.
- Goal upstream yêu cầu đúng một vùng ô trống liên thông 4 hướng và tăng ít nhất 20 ở `calc_longest_path` so với map đầu. Dừng khi đạt goal, chạm edit cap hoặc iteration cap. `terminated=True`, `truncated=False`. Reward giữ nguyên: giảm khoảng cách số vùng tới 1 nhân 5, cộng thay đổi `path-length` upstream. Đếm một lần sửa ngay khi giá trị ô đổi, kể cả ô từng sửa trước đó.
- BFS đo đường kính chính xác là giá trị lớn nhất của khoảng cách ngắn nhất hữu hạn giữa các ô trống trong từng thành phần, lấy lớn nhất toàn map. BFS chạy từ mọi ô trống trên **chính map đầu và cuối của episode upstream**. Nhãn bổ sung yêu cầu liên thông và tăng đường kính ít nhất 20. Đây là phép đo độ nhạy của nhãn trên đầu ra đã có, với điều kiện dừng/reward của lượt chạy giữ nguyên.
- Tái sử dụng **13.200 episode** sau khi xác minh thiết kế, checkpoint, hash, trace và CSV. Gồm 3.960 Random, 3.960 ở 10,24 triệu cho Narrow - CNN, Turtle - CNN, Wide - FullyConv và 5.280 ở 20,48 triệu cho bốn cấu hình. Random Wide là cùng một đối chứng cho cả hai kiến trúc. Mốc 10,24 triệu của Wide - CNN để trống trong so sánh.
"""


def verification(audit, status, resume):
    return f"""## Kiểm toán và phạm vi PASS

| Kiểm tra | Trạng thái | Bằng chứng |
| --- | --- | --- |
| Nguồn, seed, timesteps, cấu hình, SHA-256 của 12 checkpoint cuối | PASS | `preflight.json`, `manifest.json` và chữ ký model khi nạp |
| Smoke cho 12 model, shape actor/critic và action mapping | PASS | `smoke.json`, `smoke.log` |
| Tính toàn vẹn episode và đủ tổ hợp | PASS | 5.280 commit mới, 13.200 trace đối chiếu, 18.480 khóa duy nhất, {len(audit['issues'])} lỗi kiểm toán |
| Trọng số và Adam giữ nguyên bằng chữ ký trước/sau inference | PASS | 12 mục `weight_checks` trong `evaluation_status.json` |
| Bỏ qua dữ liệu staging, tái dùng commit hợp lệ, phát hiện payload hỏng | {resume['status']} | Thử trên bản sao cách ly một episode đã chạy trong `resume_check.json` |
| Phát lại hành động, map cuối, vị trí con trỏ, reward từng bước, cờ dừng, mục tiêu | PASS | {integer(sum(audit['actions_replayed'].values()))} hành động từ toàn bộ trace. Bộ replay bitset độc lập với vòng ghi episode |
| Đường kính BFS so với Floyd–Warshall | PASS | {integer(audit['floyd_warshall_distinct_maps_checked'])} ma trận khác nhau gồm 120 map gốc và các map cuối có đổi nhãn |
| RNG lấy mẫu | PASS trong phạm vi đối chiếu | {integer(audit['new_sampler_action_intervals_checked'])} uniform mới khớp PCG64 và rơi vào khoảng CDF được lưu. {audit['uncached_policy_action_spot_checks']} hành động có đối chiếu trực tiếp với model |

Evaluator ghi vào `pending/`, tính checksum và publish nguyên thư mục chỉ sau khi đủ payload. Khi resume, kiểm tra toàn bộ checksum và danh tính trước khi bỏ qua episode đã commit. Commit sai checksum làm evaluator dừng để điều tra. Lượt chạy ghi {integer(status['computed_this_invocation'])} episode mới và bỏ qua {integer(status['skipped_this_invocation'])} commit có sẵn, mất {vn(status['wall_seconds']/60, 1)} phút cho phần đánh giá. [Log](evaluation.log) · [Kết quả kiểm toán](audit.json) · [Checksum trace và kết quả](episode_hashes.csv)

Để tăng tốc, evaluator tái dùng xác suất CPU khi toàn bộ tensor quan sát giống từng byte trong cùng model. Smoke so với evaluator không cache trên 12 episode tổng hợp và thấy trace giống từng phần tử. Với dữ liệu chính, kiểm toán tái tạo uniform ở mọi bước. Giá trị biên CDF được ghi bởi evaluator và được tính lại **trên các probe** trước, giữa và cuối của map 00, ngân sách 20%, cho từng model. Probe đọc quan sát dựng độc lập từ trace và gọi policy CPU trực tiếp, bỏ cache. Dữ liệu ghi gồm biên của action đã chọn. Xác suất ở các action khác và việc toàn bộ vector logits đúng tại từng bước chưa được tái tính độc lập. Trace PPO cũ hỗ trợ kiểm chứng động lực và tiền tố quỹ đạo, với lấy mẫu ở mọi bước được xác minh riêng cho Random. [Các probe policy](policy_spot_checks.csv)
"""


def interpret(summary, pairs, rows):
    main_rows = []
    effects = []
    step_rows = []
    changes = []
    for p in PROFILE:
        prev, cur = summary[p, MIDDLE, 20], summary[p, FINAL, 20]
        rand = summary["wide_fullyconv2" if p == "wide_cnn2" else p, 0, 20]
        initial = fraction(summary[p, EARLY, 20]) if (p, EARLY, 20) in summary else "—"
        pair = pairs["20m_to_40m", p, 20]
        main_rows.append((NAMES[p], fraction(rand), initial, fraction(prev), fraction(cur), percent_mean(cur), signed(pair["delta_pp"]),
                          fraction(cur, "exact_success")))
        step_rows.append((NAMES[p], *(f"{vn(prev[key])} → {vn(cur[key])}" for key in ("connected_pct", "mean_final_regions",
                          "mean_path_delta", "mean_exact_delta", "mean_successful_edits", "mean_steps"))))
        effects.append((NAMES[p], pair["both_success"], pair["left_only"], pair["right_only"], pair["both_failure"]))
        up = [b for b in BUDGETS if float(pairs["20m_to_40m", p, b]["delta_pp"]) > 0]
        down = [b for b in BUDGETS if float(pairs["20m_to_40m", p, b]["delta_pp"]) < 0]
        same = [b for b in BUDGETS if b not in up and b not in down]
        per_seed = [f"{s} {prev[f'seed_{s}_success_count']}→{cur[f'seed_{s}_success_count']}/40" for s in SEEDS]
        changes.append((NAMES[p], fmt_budgets(up), fmt_budgets(down), fmt_budgets(same), " · ".join(per_seed)))
    fc, cnn = (summary[p, FINAL, 20] for p in ("wide_fullyconv2", "wide_cnn2"))
    fc_prev = summary["wide_fullyconv2", MIDDLE, 20]
    fc_fail_counts = [(int(r["n"]) - int(r["connected_count"]), int(r["connected_count"]) - int(r["success_count"]))
                      for r in (fc_prev, fc)]
    wide = pairs["wide_at_40m", "wide_fullyconv2", 20]
    wide_move = {b: float(pairs["wide_at_40m", "wide_fullyconv2", b]["delta_pp"]) for b in BUDGETS}
    higher = [b for b, delta in wide_move.items() if delta < 0]
    reverse = [b for b, delta in wide_move.items() if delta > 0]
    ties = [b for b, delta in wide_move.items() if delta == 0]
    zero_rows = [row for row in rows if row["checkpoint_step"] == FINAL and row["budget_pct"] == 0]
    counts = Counter((r["profile"], r["checkpoint_step"], r["success"], r["exact_success"])
                     for r in rows if r["success"] != r["exact_success"])
    discrepancy = [(NAMES[p], *(counts[p, s, 1, 0] + counts[p, s, 0, 1] if (p, s, 0) in summary else "—"
                     for s in (0, EARLY, MIDDLE)), counts[p, FINAL, 1, 0], counts[p, FINAL, 0, 1]) for p in PROFILE]
    at_100 = ", ".join(f"{NAMES[p]} {fraction(summary[p, FINAL, 100])}" for p in PROFILE)
    return f"""## Kết quả chính tại ngân sách 20%

Mỗi mẫu số 120 gồm ba seed với 40 map/seed. Đpt là điểm phần trăm. Tỷ lệ ± SD là trung bình và độ lệch chuẩn tổng thể (`ddof=0`) trên ba tỷ lệ seed. Mỗi seed dùng nhóm map riêng nên SD phản ánh cả khác biệt run và nhóm map. Bảng đầy đủ ghi số đạt trên 40 cho từng seed ở mọi ngân sách. [Bảng đầy đủ](BANG_DAY_DU.md) · [CSV từng seed](per_seed.csv)

{table(("Cấu hình", "Random", "10,24 triệu", "20,48 triệu", "40,96 triệu", "Tỷ lệ 40,96 ± SD", "Δ từ 20,48 (đpt)", "BFS 40,96"), main_rows)}

{table(("Ghép cặp 20,48 → 40,96", "Cả hai đạt", "Chỉ 20,48 đạt", "Chỉ 40,96 đạt", "Cả hai trượt"), effects)}

{table(("Chỉ số 20,48 → 40,96", "Liên thông (%)", "Vùng", "Δ length", "Δ BFS", "Lần sửa", "Bước/episode"), step_rows)}

Ở Wide - FullyConv, số episode kết thúc không liên thông tăng từ {fc_fail_counts[0][0]} lên {fc_fail_counts[1][0]}, trong khi số episode liên thông nhưng thiếu mức tăng đường đi giảm từ {fc_fail_counts[0][1]} xuống {fc_fail_counts[1][1]}. Vì vậy, độ tăng path-length trung bình cao hơn vẫn đi cùng tỷ lệ đạt thấp hơn. Số lần sửa và số bước trong bảng tính cả các episode đạt sớm. [Chi tiết ghép cặp](paired_episodes.csv) · [Tổng hợp ghép cặp](paired_summary.csv)

## Thay đổi qua các ngân sách

{table(("Cấu hình", "Tăng 20,48 → 40,96", "Giảm", "Bằng nhau", "Số đạt từng seed ở 20%"), changes)}

![So sánh tỷ lệ qua checkpoint và theo ngân sách](plots/success_by_budget.png)

[Đường cong từng seed tại 40,96 triệu](plots/seed_curves_40m.png) · [Chênh lệch ghép cặp](plots/paired_deltas.png)

Tại 100%, số đạt ở checkpoint cuối lần lượt là {at_100}. Tại 0% danh nghĩa, các checkpoint cuối có {sum(r['success'] for r in zero_rows)}/{len(zero_rows)} episode đạt upstream và {sum(r['successful_edits'] == 0 for r in zero_rows)}/{len(zero_rows)} episode kết thúc với 0 lần sửa. Các episode ở nhiều ngân sách cho một model–map dùng chung tiền tố. Phép so sánh 10,24, 20,48 và 40,96 triệu cũng dùng các checkpoint của cùng run. Các điểm này mô tả kết quả tại mốc đã lưu.

## Hai kiến trúc Wide tại 40,96 triệu

Ở 20%, Wide - FullyConv đạt **{fraction(fc)}** và Wide - CNN đạt **{fraction(cnn)}**. Ghép cặp có **{wide['both_success']}** cả hai đạt, **{wide['left_only']}** chỉ Wide - FullyConv đạt, **{wide['right_only']}** chỉ Wide - CNN đạt và **{wide['both_failure']}** cả hai trượt. Chênh lệch Wide - CNN − Wide - FullyConv là **{signed(wide['delta_pp'])} đpt**. Trong 11 mức, Wide - FullyConv cao hơn ở {len(higher)} mức ({fmt_budgets(higher)}), Wide - CNN cao hơn ở {len(reverse)} ({fmt_budgets(reverse)}), bằng nhau ở {len(ties)} ({fmt_budgets(ties)}). Thiết kế hai policy khác nhau đồng thời ở cách biểu diễn đặc trưng, đầu actor, critic, số tham số và padding. Kết quả đo hiệu quả của các cấu hình trọn vẹn trên bộ map này. [Đồ thị hai kiến trúc Wide](plots/wide_40m_comparison.png)

## Độ nhạy với đường kính BFS

{table(("Cấu hình", "Random đổi nhãn", "10,24 triệu đổi nhãn", "20,48 triệu đổi nhãn", "40,96 chỉ upstream đạt", "40,96 chỉ BFS đạt"), discrepancy)}

Tại 40,96 triệu có **{sum(n for (p, s, a, b), n in counts.items() if s == FINAL)}/5.280** episode đổi nhãn. Hai chiều đổi nhãn có thể cùng xảy ra vì tiêu chí dùng **độ tăng** từ map đầu, và phép xấp xỉ upstream ảnh hưởng cả hai đầu. Một map cuối được tính lại tại nhiều ngân sách có thể xuất hiện ở nhiều hàng. [CSV các episode đổi nhãn](metric_disagreements.csv)
"""


def main():
    manifest, audit, status, resume = (read_json(HERE / name) for name in ("manifest.json", "audit.json",
                                       "evaluation_status.json", "resume_check.json"))
    require(audit["status"] == resume["status"] == "PASS" and status["status"] == "COMPLETE"
            and all(doc["manifest_sha256"] == sha(HERE / "manifest.json") for doc in (audit, status, resume)), "Report evidence differs")
    summary = index(read_csv(HERE / "summary.csv"), ("profile", "checkpoint_step", "budget_pct"))
    summary = {(p, int(t), int(b)): row for (p, t, b), row in summary.items()}
    pairs = index(read_csv(HERE / "paired_summary.csv"), ("comparison", "left_profile", "budget_pct"))
    pairs = {(tag, p, int(b)): row for (tag, p, b), row in pairs.items()}
    detail(summary, pairs)
    selected = index([row for row in read_csv(HERE / "demo/selection.csv") if row["profile"] == "narrow_cnn2"], ("group",))
    demo_rows = [(GROUPS[group], (f"{selected[group,]['seed']} · map {selected[group,]['map_id']} · {selected[group,]['budget_pct']}%"
                  if (group,) in selected else "Không có trường hợp trong dữ liệu"),
                  (f"[Bản đồ](demo/{group}.png)" if (group,) in selected else "—")) for group in GROUPS]
    wins = [NAMES[p] for p in PROFILE if float(pairs["20m_to_40m", p, 20]["delta_pp"]) > 0]
    drops = [NAMES[p] for p in PROFILE if float(pairs["20m_to_40m", p, 20]["delta_pp"]) < 0]
    same = [NAMES[p] for p in PROFILE if NAMES[p] not in wins + drops]
    conclusion = [f"Tại 20%, tỷ lệ đạt tăng với {', '.join(wins)}." if wins else "",
                  f"Tỷ lệ đạt giảm với {', '.join(drops)}." if drops else "",
                  f"Tỷ lệ đạt giữ nguyên với {', '.join(same)}." if same else ""]
    doc = ["# Đánh giá cuối Binary PCGRL tại 40,96 triệu transition",
           "**PASS trong phạm vi kiểm toán bên dưới.** Đủ 5.280 episode mới và kiểm toán lại 13.200 episode dùng để đối chiếu. "
           + " ".join(line for line in conclusion if line),
           interpret(summary, pairs, episodes()), methods(manifest), verification(audit, status, resume),
           "## Demo phát lại\n\n" + table(("Nhóm", "Khóa chung của bốn cấu hình", "Ảnh"), demo_rows)
           + "\n\nCác tệp NPZ có toàn bộ trạng thái, hành động, vị trí, reward và chỉ số từng bước. Quy tắc chọn cố định ưu tiên 20%, sau đó các mức dương khác rồi 0%, thứ tự seed, map và ngân sách. [Quy tắc](QUY_TAC_CHON_DEMO.md) · [Manifest demo](demo/selection.csv) · [Hướng dẫn phát lại](CHAY_LAI.md)",
           "## Phạm vi dùng trong đồ án\n\n"
           "Có thể báo số đạt trên 120 map ở 20%, khác biệt trước–sau trên cặp và sự phụ thuộc vào ngân sách, kèm kết quả từng seed và kiểm tra BFS. "
           "Đợt kéo dài đến 40,96 triệu được quyết định sau khi đã xem kết quả 20,48 triệu. Bộ map cố định cũng đã được dùng trong các lượt trước. "
           "Các chênh lệch là mô tả trên bộ map và ba run ghép cặp này, gồm ảnh hưởng khác biệt nhóm map giữa seed. "
           "Dữ liệu của vài mốc và phép so sánh các cấu hình trọn vẹn chưa đủ để kết luận hội tụ, tác động riêng của representation hay số tham số, hoặc tái lập đầy đủ bài báo PCGRL 2020."]
    (HERE / "BAO_CAO_KET_QUA.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")
    print("REPORT BAO_CAO_KET_QUA.md and BANG_DAY_DU.md", flush=True)


if __name__ == "__main__":
    main()
