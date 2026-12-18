#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_experiment.py -- 判优反转实证（论文 §7.3）

实验设计：
  后端：llama.cpp llama-server（单进程，RSS 干净）
  模型：Qwen2.5-1.5B-Instruct 的两种量化
    - Q4_K_M：低内存
    - Q8_0  ：高内存、单位 token 计算量可能更低（判优反转的候选）
  工作点：上下文长度 L ∈ {512, 1024, 2048, 4096}
  每个工作点重复 R 次，算 JMS ± 95% 置信带
  观测：两方案 JMS 随 L 的曲线是否交叉（判优反转）

输出：data/jms_sweep.json
"""

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize, significant

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

MODEL_DIR = os.environ.get("JMS_MODEL_DIR", os.path.join(HERE, "models"))
SERVER_BIN = os.environ.get("JMS_SERVER_BIN", "llama-server")
PORT = int(os.environ.get("JMS_PORT", "8080"))
BASE = f"http://127.0.0.1:{PORT}"
N_PREDICT = int(os.environ.get("JMS_N", "128"))
REPEATS = int(os.environ.get("JMS_REPEATS", "3"))

# (名称, gguf 文件) —— 运行时按实际下载情况填充
VARIANTS = [
    ("Q4_K_M", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ("Q8_0", "qwen2.5-1.5b-instruct-q8_0.gguf"),
]
CONTEXTS = [512, 1024, 2048, 4096]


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
    """用可复现的填充文本构造近似固定长度的 prompt。"""
    unit = "The quick brown fox jumps over the lazy dog. "  # ~10 tokens
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize the above.\nAnswer:"


def start_server(gguf, ctx):
    import subprocess

    path = os.path.join(MODEL_DIR, gguf)
    # llama.cpp 官方二进制需带 DYLD_LIBRARY_PATH 指向解包目录
    llama_dir = os.path.join(HERE, "bin", "llama-b13368")
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = llama_dir + ":" + env.get("DYLD_LIBRARY_PATH", "")
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [
        SERVER_BIN,
        "-m", path,
        "-c", str(max(ctx + N_PREDICT + 64, 512)),
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-ngl", "99",          # Metal 全 offload
        "-t", "8",
    ]
    log = open(os.path.join(DATA, "server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    log.close()
    time.sleep(1.0)


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal)",
        "n_predict": N_PREDICT, "repeats": REPEATS,
        "contexts": CONTEXTS, "models": [v[0] for v in VARIANTS],
    }, "runs": []}

    for name, gguf in VARIANTS:
        path = os.path.join(MODEL_DIR, gguf)
        if not os.path.exists(path):
            print(f"[SKIP] 模型文件不存在: {path}", file=sys.stderr)
            continue
        for ctx in CONTEXTS:
            print(f"[RUN] {name} ctx={ctx}")
            proc, log = start_server(gguf, ctx)
            if not wait_server():
                print("[ERROR] server 未就绪", file=sys.stderr)
                stop_server(proc, log)
                continue
            prompt = make_prompt(ctx)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    t0 = time.perf_counter()
                    stamps, _ = generate_llamacpp(BASE, prompt, N_PREDICT)
                # 采样器退出后 samples 已定稿
                rec = compute_jms(sampler.samples, stamps, t0)
                runs.append(rec)
                print(f"  rep{r+1}: M={rec['M_bar_GB']:.3f}GB "
                      f"t={rec['t_bar_s_tok']*1000:.2f}ms JMS={rec['JMS']:.4f}")
            summary = summarize(runs)
            results["runs"].append({
                "variant": name, "ctx": ctx,
                "summary": summary,
                "raw": runs,
            })
            stop_server(proc, log)

    out = os.path.join(DATA, "jms_sweep.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
