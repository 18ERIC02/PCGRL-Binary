"""Display-only terminology. Checkpoint identifiers and recorded values stay in catalog/records."""
from .catalog import Catalog, PROJECT, PROFILES, read_json, require, verify_sha, within


DISPLAY_NAMES = {
    "narrow_cnn2": "Narrow · CNN",
    "turtle_cnn2": "Turtle · CNN",
    "wide_fullyconv2": "Wide · Fully Convolutional",
    "wide_cnn2": "Wide · CNN",
}
METRICS = ("Đường kính ước tính (thuật toán gốc)", "Đường kính chính xác (BFS)")


def target_increase():
    catalog = Catalog()
    name = catalog.manifest["protocol"]
    path = within(PROJECT, name)
    verify_sha(path, catalog.manifest["source_sha256"][name])
    target = read_json(path)["environment"]["target_path_increase"]
    require(isinstance(target, int) and target > 0, "Ngưỡng đường kính trong protocol không hợp lệ")
    return target


def goal_text(target):
    return (f"Mục tiêu: đúng 1 vùng liên thông và đường kính ước tính tăng ít nhất {target} bước "
            "so với map ban đầu.")


def architecture_text():
    mapping = "\n".join(f"{label}  →  {PROFILES[key][0]}" for key, label in DISPLAY_NAMES.items())
    return ("Tên trên giao diện và cấu hình trong dữ liệu\n\n" + mapping + "\n\n"
            "Fully Convolutional cũng thuộc họ CNN. Hai tên Wide phân biệt hai kiến trúc cụ thể của dự án. "
            "Cnn2 và FullyConv2 là tên biến thể trong mã nguồn. Cnn2 hiện có ba lớp convolution trước lớp dense.\n\n")


def metric_help(target):
    return (
        ("Mục tiêu chung theo thuật toán gốc", goal_text(target) +
         " Kết quả chung chỉ Đạt khi đồng thời thỏa liên thông và mức tăng này. "
         "Ngưỡng đường kính bằng giá trị ước tính của map ban đầu cộng mức tăng yêu cầu. "
         "Ví dụ ban đầu 25 và yêu cầu tăng 20 thì ngưỡng là 45. Giá trị trên panel lấy từ phiên đang xem."),
        ("Vùng liên thông", "Một nhóm ô trống có thể đi tới nhau bằng các bước lên, xuống, trái, phải. "
         "Đúng 1 vùng nghĩa là mọi ô trống đều nối với nhau. Không có ô trống thì số vùng bằng 0 và chưa đạt yêu cầu liên thông."),
        ("Đường kính", "Khoảng cách lớn nhất trong các đường đi ngắn nhất giữa các cặp ô trống có thể đi tới nhau. "
         "Không có ô bắt đầu cố định. Hai đầu đường kính có thể thay đổi khi map được sửa. "
         "Khi map có nhiều vùng, mỗi vùng được đo riêng và lấy giá trị lớn nhất toàn map. "
         "Map không có ô trống có giá trị đo bằng 0."),
        ("Đơn vị bước", "Một bước là di chuyển giữa hai ô kề nhau theo bốn hướng. "
         "Đường dài 25 bước đi qua 26 ô. Tăng đường kính 20 bước là yêu cầu về cấu trúc đường đi, "
         "còn số ô được sửa được đếm riêng ở mục Lần sửa."),
        (METRICS[0], "Thuật toán gốc chạy hai lượt tìm khoảng cách trong mỗi thành phần liên thông để ước tính đường kính. "
         "Chỉ số này dùng để xét mục tiêu chính và reward của môi trường. "
         "Dòng giá trị hiển thị ban đầu → hiện tại (mức tăng)."),
        (METRICS[1], "Phép đo này chạy BFS từ mọi ô trống. Nhãn Kiểm tra BFS yêu cầu đúng 1 vùng liên thông "
         f"và đường kính chính xác tăng ít nhất {target} bước so với chính giá trị BFS của map ban đầu. "
         "Đây là kiểm tra bổ sung trên map mà episode thực sự tạo ra. Hai phép đo và hai nhãn có thể bằng nhau hoặc khác nhau. "
         "Episode vẫn dừng theo mục tiêu gốc, giới hạn sửa hoặc giới hạn bước."),
        ("Bước hành động và lần sửa", "Mỗi hành động làm bộ đếm Bước hành động tăng một. "
         "Narrow có thể bỏ qua ô, Turtle có thể di chuyển con trỏ, và ghi cùng giá trị hiện có cũng giữ nguyên map. "
         "Chỉ khi một ô thực sự đổi giá trị thì Lần sửa tăng một. "
         "Đường kính đo cấu trúc map, còn số hành động và quãng di chuyển con trỏ là các đại lượng riêng."),
        ("Lớp hiển thị trên map", "Viền xanh là con trỏ hiện tại của Narrow hoặc Turtle. "
         "Viền tím nét đứt là ô do hành động Wide vừa chọn, kể cả khi ô giữ nguyên giá trị. "
         "Viền cam chỉ đánh dấu ô thực sự thay đổi ở bước đang xem. "
         "Các dấu này được thay thế khi đổi frame. Đường xanh lá là một đường ngắn nhất đạt đường kính chính xác, "
         "với hai vòng tròn ở hai đầu. Đường vẽ mô tả cấu trúc map, còn con trỏ cho biết vị trí agent."),
    )
