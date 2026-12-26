"""纯 2 核 CPU + 独立进程树真实峰值内存（RSS）出厂质检门禁。

注意：在 Jupyter/Colab 环境下严禁使用 resource.getrusage(RUSAGE_CHILDREN) 测内存，
因为 fork 子进程会继承父进程历史高水位导致虚高误报。本模块通过 psutil 轮询整个子进程树实时 RSS。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import psutil


@dataclass
class GateResult:
    returncode: int
    stdout: str
    stderr: str
    wall_sec: float
    peak_rss_gb: float
    passed: bool


def run_cpu_rss_gate(
    cmd: List[str],
    max_rss_gb: float,
    cpu_threads: int = 2,
    extra_env: Optional[Dict[str, str]] = None,
    poll_interval_sec: float = 0.25,
) -> GateResult:
    """在强制纯 CPU + taskset 锁核下运行命令并监控真实子进程树峰值 RSS。"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["MKL_NUM_THREADS"] = str(cpu_threads)
    env["MPLBACKEND"] = "Agg"
    if extra_env:
        env.update(extra_env)

    full_cmd = list(cmd)
    if shutil.which("taskset") and cpu_threads >= 1:
        core_range = f"0-{cpu_threads - 1}" if cpu_threads > 1 else "0"
        full_cmd = ["taskset", "-c", core_range] + full_cmd

    t0 = time.time()
    proc = subprocess.Popen(
        full_cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_bytes = 0
    while proc.poll() is None:
        try:
            ps = psutil.Process(proc.pid)
            rss = ps.memory_info().rss
            for child in ps.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if rss > peak_bytes:
                peak_bytes = rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(poll_interval_sec)

    stdout, stderr = proc.communicate()
    wall = time.time() - t0
    peak_gb = peak_bytes / (1024 ** 3)
    passed = (proc.returncode == 0) and (peak_gb <= max_rss_gb)
    return GateResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        wall_sec=round(wall, 2),
        peak_rss_gb=round(peak_gb, 2),
        passed=passed,
    )
