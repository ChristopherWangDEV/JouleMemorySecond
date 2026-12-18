#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_kv_exchange.py -- 判优反转 + KV 稀疏兑换实证（论文 §7.3 / 性质 5）

对照方案（同一 Q4 权重，仅 KV cache 精度不同）：
  - KV_F16  ：KV 全精度常驻      -> 内存高、时延低
  - KV_Q8_0 ：KV 量化常驻        -> 内存低、解码时延略高（反量化开销）

随上下文长度 L 增长，KV 内存差被放大，而量化带来的时延惩罚近似恒定，
因此 JMS = M-bar * t-bar 的两条曲线存在交叉点 —— 判优反转。

llama.cpp 参数：
  --cache-type-k q8_0 --cache-type-v q8_0   （量化 KV）
  默认 f16                                   （全精度 KV）

输出：data/jms_kv.json
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms, summarize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8093
BASE = f"http://127.0.0.1:{PORT}"
N_PREDICT = 200
REPEATS = 6
CONTEXTS = [1024, 2048, 3072, 4096, 6144]

VARIANTS = [
    ("KV_F16", []),
    ("KV_Q8_0", ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
]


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
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize the above briefly.\nAnswer:"


def start_server(extra, ctx):
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    cmd = [SERVER, "-m", MODEL, "-c", str(ctx + N_PREDICT + 64),
           "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-t", "8"] + extra
    log = open(os.path.join(DATA, "kv_server.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
    time.sleep(0.8)


def main():
    results = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory, macOS arm64",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M (shared weights)",
        "design": "KV cache F16 vs Q8_0; L sweep for JMS crossing",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}

    for name, extra in VARIANTS:
        for ctx in CONTEXTS:
            print(f"[RUN] {name} ctx={ctx}", flush=True)
            proc, log = start_server(extra, ctx)
            if not wait_server():
                print("[ERROR] server not ready", file=sys.stderr)
                stop_server(proc, log)
                continue
            prompt = make_prompt(ctx)
            runs = []
            for r in range(REPEATS):
                with RSSSampler(proc.pid, hz=10.0) as sampler:
                    t0 = time.perf_counter()
                    stamps, _ = generate_llamacpp(BASE, prompt, N_PREDICT)
                runs.append(compute_jms(sampler.samples, stamps, t0))
            s = summarize(runs)
            results["runs"].append({"variant": name, "ctx": ctx, "summary": s})
            print(f"  M={s['M_bar_GB']['mean']:.3f}GB t={s['t_bar_s_tok']['mean']*1000:.2f}ms "
                  f"JMS={s['JMS']['mean']:.4f}±{s['JMS_u']:.4f}", flush=True)
            stop_server(proc, log)

    out = os.path.join(DATA, "jms_kv.json")
    json.dump(results, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
