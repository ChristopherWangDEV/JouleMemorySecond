#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
jms_core.py -- JMS (Joule-Memory-Second) 测量核心库

职责：
  1. 以 10 Hz 采样推理进程的 RSS，得到 M(t) 轨迹（GB）
  2. 记录逐 token 到达时间戳，得到 T 与 bar t
  3. 按论文定义计算 bar M / bar t / JMS / pi，并给出多次重复的不确定度

只依赖 Python 标准库；内存口径统一用 RSS（进程驻留集），
在 Apple Silicon 统一内存架构上 RSS 与"显存占用"同源，契合论文 §6.3。

许可：Apache 2.0（满足闭源商用红线；第三方引擎 llama.cpp / Ollama / MLX 为 MIT）
"""

import ctypes
import ctypes.util
import json
import math
import struct
import statistics
import threading
import time
import urllib.request

GB = 1024.0 ** 3  # RSS 原始单位是字节；1 GiB = 1024^3 B

# ---------------------------------------------------------------------------
# 1. M(t) 采样 —— 通过 macOS libproc 的 proc_pidinfo(PROC_PIDTASKINFO) 读取
#    驻留集大小 (resident_size)。不依赖被沙箱屏蔽的 ps 命令。
# ---------------------------------------------------------------------------

_PROC_PIDTASKINFO = 4
_libproc = None
_buf = None


def _init_proc():
    global _libproc, _buf
    if _libproc is None:
        _libproc = ctypes.CDLL(ctypes.util.find_library("proc"))
        _libproc.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int
        ]
        _libproc.proc_pidinfo.restype = ctypes.c_int
        _buf = ctypes.create_string_buffer(200)
    return _libproc, _buf


def _rss_bytes(pid):
    """读取单个进程 RSS（字节）。proc_taskinfo 头两个 uint64 = virtual, resident。"""
    lib, buf = _init_proc()
    try:
        ctypes.memset(buf, 0, 200)
        ret = lib.proc_pidinfo(pid, _PROC_PIDTASKINFO, 0, buf, 200)
        if ret <= 0:
            return 0
        _, resident = struct.unpack_from("<QQ", buf, 0)
        return resident
    except Exception:
        return 0


def list_pids():
    """列出当前用户所有 PID（供进程树采样用）。"""
    lib, _ = _init_proc()
    lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    lib.proc_listpids.restype = ctypes.c_int
    n = lib.proc_listpids(1, 0, None, 0)  # PROC_ALL_PIDS = 1
    if n <= 0:
        return []
    buf = ctypes.create_string_buffer(n * 4)
    lib.proc_listpids(1, 0, buf, n * 4)
    return list(struct.unpack_from("<" + "I" * n, buf, 0))


def _ppid_of(pid):
    lib = _init_proc()[0]
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    buf = ctypes.create_string_buffer(200)
    ret = lib.proc_pidinfo(pid, 1, 0, buf, 200)  # PROC_PIDTBSDINFO = 1
    if ret <= 0:
        return -1
    # proc_bsdinfo: pbi_pid(4) pbi_ppid(4) 在 offset 0
    pid_v, ppid_v = struct.unpack_from("<II", buf, 0)
    return ppid_v


def _rss_tree_bytes(root_pid):
    """读取进程树 RSS 之和（字节）。Ollama 的推理在 runner 子进程中，需整树采样。"""
    try:
        pids = list_pids()
        parent = {p: _ppid_of(p) for p in pids}
        children = {}
        for p, pp in parent.items():
            children.setdefault(pp, []).append(p)
        total, stack, seen = 0, [root_pid], set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            total += _rss_bytes(cur)
            stack.extend(children.get(cur, []))
        return total
    except Exception:
        return _rss_bytes(root_pid)


class RSSSampler:
    """后台线程按固定频率采样 RSS，返回 (t_sec, M_GB) 轨迹。"""

    def __init__(self, pid, hz=10.0, tree=False):
        self.pid = pid
        self.hz = hz
        self.tree = tree
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        read = (lambda p: _rss_tree_bytes(p) / GB) if self.tree else (lambda p: _rss_bytes(p) / GB)
        self.t0 = time.perf_counter()

        def loop():
            dt = 1.0 / self.hz
            while not self._stop.is_set():
                t = time.perf_counter() - self.t0
                self.samples.append((t, read(self.pid)))
                self._stop.wait(dt)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def integral(self):
        """梯形积分 ∫M(t)dt，单位 GB·s。"""
        s = self.samples
        if len(s) < 2:
            return 0.0
        return sum(
            (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
            for i in range(len(s) - 1)
        )


# ---------------------------------------------------------------------------
# 2. 后端请求 + 逐 token 时间戳
# ---------------------------------------------------------------------------


def generate_llamacpp(base_url, prompt, n_predict, timeout=600):
    """llama-server OpenAI 兼容流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(
            {"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload in ("[DONE]", ""):
                continue
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text", "")
            if text:
                stamps.append(time.perf_counter())
                parts.append(text)
            if choices[0].get("finish_reason"):
                break
    return stamps, "".join(parts)


def generate_ollama(base_url, model, prompt, n_predict, keep_alive="5m", timeout=600):
    """Ollama /api/generate 流式端点；返回 (逐token时间列表, 文本)。"""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/generate",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "keep_alive": keep_alive,
                "options": {"temperature": 0, "num_predict": n_predict},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    stamps, parts = [], []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            token = obj.get("response", "")
            if token:
                stamps.append(time.perf_counter())
                parts.append(token)
            if obj.get("done"):
                break
    return stamps, "".join(parts)


# ---------------------------------------------------------------------------
# 3. JMS 计算
# ---------------------------------------------------------------------------


def compute_jms(samples, stamps, t_request_start):
    """
    按论文定义计算：
      T     = 末 token 完成 - 首 token 请求（含 prefill）
      bar M = ∫M dt / T                  [GB]
      bar t = T / N                      [s/tok]
      JMS   = bar M * bar t = ∫M dt / N  [GB·s/tok]
      pi    = 脉冲面积占比（传入 pulse_fn 时另算）
    """
    N = len(stamps)
    if N == 0:
        raise ValueError("没有收到任何 token")
    T = stamps[-1] - t_request_start
    s = samples
    area = sum(
        (s[i + 1][0] - s[i][0]) * (s[i][1] + s[i + 1][1]) / 2.0
        for i in range(len(s) - 1)
    )
    M_bar = area / T
    t_bar = T / N
    return {
        "N": N,
        "T": T,
        "area_GBs": area,
        "M_bar_GB": M_bar,
        "t_bar_s_tok": t_bar,
        "JMS": M_bar * t_bar,
        "samples": s,
    }


def summarize(runs):
    """多次重复的均值 ± 标准不确定度（论文 §6.6）。"""
    keys = ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k] = {"mean": mean, "sd": sd, "se": sd / math.sqrt(len(vals))}
    # 相对不确定度合成：u_JMS/JMS = sqrt((u_M/M)^2 + (u_t/t)^2)
    rel_M = out["M_bar_GB"]["se"] / out["M_bar_GB"]["mean"]
    rel_t = out["t_bar_s_tok"]["se"] / out["t_bar_s_tok"]["mean"]
    out["JMS_rel_u"] = math.sqrt(rel_M ** 2 + rel_t ** 2)
    out["JMS_u"] = out["JMS"]["mean"] * out["JMS_rel_u"]
    out["n_runs"] = len(runs)
    return out


def significant(a, b, level=2.0):
    """判优显著性：|JMS_A-JMS_B| > level*sqrt(u_A^2+u_B^2)。"""
    diff = abs(a["JMS"]["mean"] - b["JMS"]["mean"])
    thresh = level * math.sqrt(a["JMS_u"] ** 2 + b["JMS_u"] ** 2)
    return diff > thresh, diff, thresh
