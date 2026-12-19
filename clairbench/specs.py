"""Read the machine's specs without anything personal (no hostname, user name or serials)."""
import os
import platform
import re
import shutil
import subprocess


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _linux_mem():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
    except OSError:
        return None, None
    return info.get("MemTotal"), info.get("MemAvailable")


def _cpu_name():
    sysname = platform.system()
    if sysname == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sysname == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or platform.processor()
    return platform.processor() or platform.machine()


def _gpus():
    gpus = []
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        for line in out.strip().splitlines():
            name, mem = [x.strip() for x in line.split(",")[:2]]
            gpus.append({"name": name, "vram_gb": round(int(mem) / 1024, 1), "kind": "nvidia"})
    if shutil.which("rocm-smi") and not gpus:
        out = _run(["rocm-smi", "--showproductname"])
        for line in out.splitlines():
            if "Card series" in line or "Card SKU" in line:
                gpus.append({"name": line.split(":", 1)[1].strip(), "vram_gb": None, "kind": "amd"})
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        gpus.append({"name": "Apple Silicon GPU (unified memory)", "vram_gb": None, "kind": "apple"})
    if not gpus and shutil.which("lspci"):
        for line in _run(["lspci"]).splitlines():
            if re.search(r"VGA|3D|Display", line):
                name = line.split(":", 2)[-1].strip()
                kind = "integrated" if re.search(r"Intel|UHD|Iris|Radeon Graphics|Vega", name) else "discrete?"
                gpus.append({"name": name, "vram_gb": None, "kind": kind})
    return gpus


def gather():
    total, avail = (None, None)
    if platform.system() == "Linux":
        total, avail = _linux_mem()
    elif platform.system() == "Darwin":
        t = _run(["sysctl", "-n", "hw.memsize"]).strip()
        total = int(t) if t.isdigit() else None
    gpus = _gpus()
    accel = any(g["kind"] in ("nvidia", "amd", "apple") for g in gpus)
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_threads": os.cpu_count(),
        "ram_total_gb": round(total / 1e9, 1) if total else None,
        "ram_available_gb": round(avail / 1e9, 1) if avail else None,
        "gpus": gpus,
        "gpu_accel": accel,
    }


def fingerprint(s):
    cpu = re.sub(r"\(r\)|\(tm\)|cpu|processor|\d+(st|nd|rd|th) gen|@.*$", "", (s.get("cpu") or "cpu").lower())
    cpu = re.sub(r"[^a-z0-9]+", "-", cpu).strip("-")[:30]
    ram = f'{round(s["ram_total_gb"] or 0)}gb'
    acc = "gpu" if s.get("gpu_accel") else "cpu"
    return f"{cpu}_{ram}_{acc}"


def pretty(s):
    lines = [f'OS:     {s["os"]} ({s["arch"]})',
             f'CPU:    {s["cpu"]}, {s["cpu_threads"]} threads',
             f'RAM:    {s["ram_total_gb"]} GB total' + (f', {s["ram_available_gb"]} GB available now' if s["ram_available_gb"] else "")]
    for g in s["gpus"] or [{"name": "none found", "kind": "", "vram_gb": None}]:
        lines.append(f'GPU:    {g["name"]}' + (f' ({g["vram_gb"]} GB)' if g.get("vram_gb") else "") + (f' [{g["kind"]}]' if g["kind"] else ""))
    lines.append("Accel:  " + ("GPU offload likely" if s["gpu_accel"] else "CPU only (Ollama will run models on the CPU)"))
    return "\n".join(lines)
