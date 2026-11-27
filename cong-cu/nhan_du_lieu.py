"""Install the locally supplied release assets, checking paths, lengths and SHA-256."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def local(name):
    parts = PurePosixPath(name)
    if not parts.parts or parts.is_absolute() or ".." in parts.parts or "\\" in name or ":" in name or str(parts) != name:
        raise ValueError(f"Đường dẫn trong gói không hợp lệ: {name}")
    path = ROOT.joinpath(*parts.parts)
    if path.resolve() != path or not path.is_relative_to(ROOT):
        raise ValueError(f"Đường dẫn đi ra ngoài dự án: {name}")
    return path

def manifest():
    meta = json.loads((ROOT / "nguon-goc/goi-du-lieu.json").read_text(encoding="utf8"))
    index_path = local(meta["index"])
    if digest(index_path) != meta["index_sha256"]:
        raise ValueError("SHA-256 của danh sách tệp dữ liệu không khớp")
    with index_path.open(encoding="utf8", newline="") as stream:
        entries = {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(stream, delimiter="\t")}
    if len(entries) != meta["files"] or len(set(k.casefold() for k in entries)) != len(entries):
        raise ValueError("Số mục hoặc tên tệp trong manifest không hợp lệ")
    return meta, entries

def check(path, size, sha):
    return path.is_file() and path.stat().st_size == size and digest(path) == sha

def install(archive, entries):
    added = existing = 0
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(entries) or set(names) != set(entries):
            raise ValueError("Danh sách thành viên trong ZIP khác manifest")
        for name, (size, wanted) in entries.items():
            target = local(name)
            if target.exists():
                if not check(target, size, wanted):
                    raise FileExistsError(f"Tệp đang có khác checksum, chưa ghi đè: {name}")
                existing += 1
                continue
            info = z.getinfo(name)
            if info.is_dir() or info.file_size != size:
                raise ValueError(f"Sai kích thước: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                h = hashlib.sha256()
                with z.open(info) as reader, NamedTemporaryFile(dir=target.parent, delete=False) as writer:
                    temp = Path(writer.name)
                    for block in iter(lambda: reader.read(CHUNK), b""):
                        h.update(block)
                        writer.write(block)
                if h.hexdigest() != wanted or temp.stat().st_size != size:
                    raise ValueError(f"Sai SHA-256: {name}")
                # Windows rename fails if another installer published the same name first.
                try:
                    os.rename(temp, target)
                except FileExistsError:
                    if not check(target, size, wanted):
                        raise
                added += 1
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
            if added % 10000 == 0:
                print(f"Đã đặt và kiểm tra {added:,} tệp", flush=True)
    return added, existing

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", nargs="?", type=Path)
    parser.add_argument("--kiem-tra", action="store_true", help="Kiểm tất cả các tệp đã đặt trong dự án")
    args = parser.parse_args()
    meta, entries = manifest()
    if args.kiem_tra:
        for name, (size, sha) in entries.items():
            if not check(local(name), size, sha):
                raise ValueError(f"Thiếu hoặc sai SHA-256: {name}")
        print(f"Khớp {len(entries):,} tệp dữ liệu và model.")
    else:
        archive = args.zip or ROOT.parent / meta["filename"]
        if not check(archive, meta["archive_bytes"], meta["archive_sha256"]):
            raise ValueError(f"Thiếu gói hoặc sai SHA-256: {archive}")
        a, e = install(archive, entries)
        print(f"Đã kiểm tra {a+e:,} tệp, trong đó {a:,} tệp vừa được đặt vào dự án.")

if __name__ == "__main__":
    main()
