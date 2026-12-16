"""Chạy notebook từ một kernel mới trong .venv và lưu riêng kết quả."""
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "Binary-PCGRL.ipynb"
PROFILES = {"narrow_cnn2": 36, "turtle_cnn2": 76, "wide_fullyconv2": 103, "wide_cnn2": 40}

def run_cell(client, source):
    key = client.execute(source, allow_stdin=False, store_history=True)
    outputs = []
    start = monotonic()
    while True:
        msg = client.get_iopub_msg(timeout=max(1, 300 - (monotonic() - start)))
        if msg["parent_header"].get("msg_id") != key:
            continue
        kind, data = msg["msg_type"], msg["content"]
        if kind == "status" and data["execution_state"] == "idle":
            break
        if kind == "error":
            raise RuntimeError("\n".join(data["traceback"]))
        if kind == "clear_output":
            outputs.clear()
        if kind == "stream":
            outputs.append({"output_type":kind, "name":data["name"], "text":data["text"]})
        if kind in {"display_data","execute_result"}:
            output = {"output_type":kind,"data":data["data"],"metadata":data.get("metadata",{})}
            if kind == "execute_result":
                output["execution_count"] = data["execution_count"]
            outputs.append(output)
    while True:
        msg = client.get_shell_msg(timeout=30)
        if msg["parent_header"].get("msg_id") == key:
            if msg["content"]["status"] != "ok":
                raise RuntimeError(str(msg["content"]))
            return outputs, msg["content"]["execution_count"]

def main():
    if Path(sys.prefix).resolve() != ROOT / ".venv":
        raise RuntimeError("Hãy dùng .\\.venv\\Scripts\\python.exe từ gốc dự án.")
    doc = json.loads(BOOK.read_text(encoding="utf8"))
    folder = ROOT / "ket-qua-cua-ban" / ("notebook-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1", MPLBACKEND="module://matplotlib_inline.backend_inline")
    for name in ("JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR", "JUPYTER_CONFIG_DIR"):
        path = folder / name.lower()
        path.mkdir()
        env[name] = str(path)
    km = KernelManager(kernel_name="python3",connection_file=str(folder / "jupyter_runtime_dir/kernel.json"))
    km.kernel_spec.argv = [sys.executable,"-B","-X","utf8","-m","ipykernel_launcher","-f","{connection_file}","--HistoryManager.hist_file=:memory:"]
    km.start_kernel(cwd=str(ROOT),env=env)
    client = km.blocking_client()
    figures, done = [], []
    try:
        client.start_channels()
        client.wait_for_ready(timeout=100)
        run_cell(client,"get_ipython().run_line_magic('matplotlib','inline')")
        for idx, cell in enumerate(doc["cells"]):
            if cell["cell_type"] != "code":
                continue
            cell["outputs"], cell["execution_count"] = run_cell(client,"".join(cell["source"]))
            done.append(idx)
            for out in cell["outputs"]:
                png = out.get("data",{}).get("image/png")
                if png:
                    raw = base64.b64decode(png,validate=True)
                    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError("PNG không hợp lệ")
                    figures.append({"cell":idx,"sha256":hashlib.sha256(raw).hexdigest()})
            print(f"Ô mã {len(done)}/15 · {len(figures)} hình",flush=True)
        extra, _ = run_cell(client, """import sys, json, ipykernel
assert Path.cwd() == PROJECT_ROOT and Path(sys.executable).resolve() == PROJECT_ROOT / '.venv/Scripts/python.exe'
assert all(Path(pkg.__file__).is_relative_to(Path(sys.prefix)) for pkg in (np, matplotlib, ipykernel))
sel = [r for r in raw_episodes if r['checkpoint_step'] == 40960000 and r['budget_pct'] == 20]
rates = {p: [sum(int(r['success']) for r in sel if r['profile']==p), sum(r['profile']==p for r in sel)] for p in sorted({r['profile'] for r in sel})}
print(json.dumps(dict(kernel=sys.executable, prefix=sys.prefix, rows=len(raw_episodes), logs=ep_files_used, results=rates)))""")
        receipt = json.loads("".join(x["text"] for x in extra if x["output_type"]=="stream"))
        if not (len(done)==15 and len(figures)==7 and receipt["rows"]==19800 and receipt["logs"]==13 and
                receipt["results"]=={k:[n,120] for k,n in PROFILES.items()} and "5/255 (1,96%)" in json.dumps(doc["cells"][24]["outputs"],ensure_ascii=False)):
            raise ValueError("Kết quả notebook khác số liệu nghiệm thu")
        receipt.update(cells=done,figures=figures,errors=0)
        (folder / BOOK.name).write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding="utf8")
        (folder / "kiem-tra.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")
        print("Đã kiểm tra 15 ô, 7 hình và bốn kết quả trên 120 bản đồ.",flush=True)
        print(folder / BOOK.name)
    finally:
        client.stop_channels()
        km.shutdown_kernel(now=False)

if __name__=="__main__":
    main()
