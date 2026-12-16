"""Display-only terminology. Checkpoint identifiers and recorded values stay in catalog/records."""
from .catalog import Catalog, PROJECT, PROFILES, read_json, require, verify_sha, within


DISPLAY_NAMES = {key: spec[0] for key, spec in PROFILES.items()}

# Old evaluation records retain their signed labels. Translate them only for display.
_RECORD_LABELS = {
    "Narrow–Cnn2": "narrow_cnn2", "Turtle–Cnn2": "turtle_cnn2",
    "Wide–FullyConv2": "wide_fullyconv2", "Wide–Cnn2": "wide_cnn2",
}


def present_record(text):
    for legacy, profile in _RECORD_LABELS.items():
        for label in (legacy, legacy.replace("–", " - "), legacy.replace("–", " – "), legacy.replace("–", " · ")):
            text = text.replace(label, DISPLAY_NAMES[profile])
    return text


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
    mapping = "\n".join(f"{label}  →  {key}" for key, label in DISPLAY_NAMES.items())
    return ("Tên trên giao diện và cấu hình trong dữ liệu\n\n" + mapping + "\n\n"
            "Wide - FullyConv dùng mạng tích chập hoàn toàn. Ba cấu hình có đuôi CNN dùng thêm lớp kết nối đầy đủ ở đầu ra. "
            "Cnn2 và FullyConv2 là tên trong mã nguồn. Số 2 là một phần của tên trong mã, không phải số lớp tích chập.\n\n")


def metric_help(target):
    return (
        ("Khi nào bản đồ đạt?", goal_text(target) +
         f" Ví dụ, nếu đường kính ban đầu là 25 bước, bản đồ cuối phải có một vùng và đường kính ít nhất {25 + target} bước."),
        ("Vùng liên thông", "Hai ô trống thuộc cùng một vùng nếu có thể đi từ ô này tới ô kia bằng các bước lên, xuống, trái hoặc phải. "
         "Bản đồ toàn tường có 0 vùng nên chưa đạt."),
        ("Đường kính", "Với mỗi cặp ô trống cùng vùng, tìm đường đi ngắn nhất. Đường kính là độ dài lớn nhất trong các đường này. "
         "Nếu có nhiều vùng, lấy giá trị lớn nhất trong các vùng. Hai đầu mút có thể thay đổi sau khi sửa. Bản đồ toàn tường có đường kính bằng 0."),
        ("Đơn vị bước", "Đi giữa hai ô kề nhau tính một bước. Một đường dài 25 bước đi qua 26 ô."),
        (METRICS[0], "Trong mỗi vùng, thuật toán tìm một ô xa nhất từ ô ban đầu, rồi tìm ô xa nhất từ đó. "
         "Môi trường dùng kết quả ước tính để tính thưởng và xét đạt. Mỗi dòng ghi giá trị ban đầu, giá trị hiện tại và mức tăng."),
        (METRICS[1], "BFS tìm đường ngắn nhất từ từng ô trống. Để đạt theo BFS, bản đồ phải có đúng một vùng và đường kính chính xác "
         f"tăng ít nhất {target} bước so với kết quả BFS ban đầu. Phép kiểm tra này không làm thay đổi thời điểm dừng."),
        ("Bước hành động và lần sửa", "Mỗi hành động tính một bước. Chỉ khi giá trị ô thay đổi mới tính một lần sửa. "
         "Bỏ qua ô, di chuyển con trỏ hoặc ghi lại giá trị cũ đều tốn một bước nhưng không tốn lần sửa."),
        ("Ký hiệu trên bản đồ", "Viền xanh đánh dấu con trỏ của Narrow hoặc Turtle. Viền tím nét đứt đánh dấu ô Wide vừa chọn. "
         "Viền cam cho biết ô vừa đổi giá trị. Đường xanh lá nối hai đầu đường kính chính xác. "
         "Hai vòng tròn đánh dấu hai đầu mút. Đường này không biểu diễn chuyển động của tác nhân."),
    )
