"""Measure resources without changing system settings."""
import csv
from io import StringIO
import shutil
import subprocess
import sys

from campaign_io import PROJECT, PYTHON, ROOT, require

sys.path.append(str(PROJECT / "hardware_benchmark"))
from resources import system


def gpu_free():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, encoding="utf-8", timeout=10,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    if gpu.returncode == 0:
        name, driver, total, free, temperature = [value.strip() for value in next(csv.reader(StringIO(gpu.stdout)))]
        return {"gpu": name, "driver": driver, "gpu_total": int(total) * 1024 ** 2,
                "gpu_free": int(free) * 1024 ** 2, "gpu_temperature_c": float(temperature), "gpu_source": "NVML"}
    # CUDA can be functional even when NVML is inaccessible in another Windows session.
    fallback = subprocess.run([str(PYTHON), "-B", "-c", "import torch; print(*torch.cuda.mem_get_info())"],
                              cwd=PROJECT, capture_output=True, text=True, timeout=30, check=True,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    free, total = map(int, fallback.stdout.split())
    return {"gpu_total": total, "gpu_free": free, "gpu_source": "CUDA runtime", "nvml_error": gpu.stdout.strip()}


def available():
    state = system()
    return {"ram_total": state["physical_total"], "ram_available": state["physical_available"],
            "commit_headroom": state["commit_limit"] - state["commit_total"],
            "disk_free": shutil.disk_usage(ROOT).free, **gpu_free()}


def preflight(profile, measurements, observed=None):
    observed = available() if observed is None else observed
    thresholds = measurements["profiles"][profile]["preflight_minimum_bytes"]
    insufficient = {field: {"available": observed[field], "required": minimum}
                    for field, minimum in thresholds.items() if observed[field] < minimum}
    require(not insufficient, f"Resource preflight blocked {profile}: {insufficient}")
    return observed, thresholds
