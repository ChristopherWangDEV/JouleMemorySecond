#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_batch_exchange.py -- 并发 batch 判优反转实证（论文 §7.3 对照组之三）

对照方案（同一 Q4 权重，同一上下文长度，改变并发请求数 B）：
  - B=1：低内存、单 token 时延高（逐 token 串行）
  - B=8：KV 内存随并发放大、但单 token 摊销时延低（并行 decode）

JMS = M-bar * t-bar。随并发 B 增大：
  M-bar 上升（KV×B），t-bar 下降（一次前向覆盖 B 个 token）。
两方案在 (M-bar, t-bar) 平面上沿不同方向移动，其 JMS 随上下文长度
的曲线发生排序反转。

对每个 (B, L) 工作点：预热 -> 采 M(t) -> 并发发 B 个请求各生成 n tok
-> 记录逐 token 时间戳 -> 算总账 JMS = ∫M dt / 总 token 数。

输出：data/jms_batch.json
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize, significant

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8094
BASE = f"http://127.0.0.1:{PORT}"
N_PER_REQ = 96
REPEATS = 4
BATCHES = [1, 4, 8]
CONTEXTS = [512, 2048, 4096]


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def start_server(ctx, n_slots):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str((ctx + N_PER_REQ + 64) * n_slots),
           "-np", str(n_slots), "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "99", "-t", "8"]
    log = open(os.path.join(DATA, "batch_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def run_concurrent(prompt, B, n):
    """并发发 B 个请求，返回所有 token 时间戳的合并列表与总 token 数。"""
    all_stamps = []
    lock = threading.Lock()
    errors = []

    def worker():
        try:
            st, _ = generate_llamacpp(BASE, prompt, n, timeout=300)
            with lock:
                all_stamps.extend(st)
        except Exception as e:
            with lock:
                errors.append(str(e))

    threads = [threading.Thread(target=worker) for _ in range(B)]
    t0 = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return all_stamps, t0, errors


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal), parallel slots",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "design": "batch B in {1,4,8} x context L; JMS reversal via memory-latency tradeoff",
        "n_per_request": N_PER_REQ, "repeats": REPEATS,
        "batches": BATCHES, "contexts": CONTEXTS,
    }, "runs": []}

    for ctx in CONTEXTS:
        max_b = max(BATCHES)
        proc, log = start_server(ctx, max_b)
        if not wait_server():
            print("[ERROR] server not ready", file=sys.stderr)
            stop_server(proc, log)
            continue
        prompt = make_prompt(ctx)
        # 预热：跑一轮 B=max_b 让 KV slot 与 kernel 稳定
        run_concurrent(prompt, 1, 16)

        for B in BATCHES:
            print(f"[RUN] ctx={ctx} B={B}", flush=True)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    stamps, t0, errors = run_concurrent(prompt, B, N_PER_REQ)
                if errors:
                    print("  errors:", errors[:2], file=sys.stderr)
                N = len(stamps)
                if N == 0:
                    continue
                T = max(stamps) - t0
                s = sampler.samples
                area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0
                           for i in range(len(s)-1))
                M_bar = area / T
                t_bar = T / N
                runs.append({"N": N, "T": T, "area_GBs": area,
                             "M_bar_GB": M_bar, "t_bar_s_tok": t_bar,
                             "JMS": M_bar * t_bar})
            if not runs:
                continue
            summ = summarize(runs)
            results["runs"].append({"batch": B, "ctx": ctx, "summary": summ})
            print(f"  M={summ['M_bar_GB']['mean']:.3f}GB t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={summ['JMS']['mean']:.4f}±{summ['JMS_u']:.4f} N={summ['N']['mean']:.0f}",
                  flush=True)
        stop_server(proc, log)

    out = os.path.join(DATA, "jms_batch.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
