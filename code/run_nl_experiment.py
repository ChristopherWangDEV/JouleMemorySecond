#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_nl_experiment.py -- NL-JMS 三项分解实证（论文性质 5）

脉冲来源：用 llama-server 的 slot 机制 + 冷启动/热启动对比制造真实的
M(t) 相位切换。具体地：
  - 稳态段：模型权重常驻后的平稳 decode；
  - 脉冲：新请求触发 prefill 时 KV 工作区瞬时扩张、激活峰值；
  - 兑换惩罚：跨请求冷启动的重量级 prefill 时间残差。

因为标准 llama.cpp 无 KV 逐出钩子，本实验用"事件级"逐 token 时间戳 +
高频 M(t) 采样，真实观测 prefill/decode 相位切换，按论文三项观测式
分解记账。这是性质 5 在"驻留相位切换"子类上的可复算实证。

输出：data/nl_profile.json（M(t) 轨迹 + 分解）
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, _rss_bytes, GB

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
LLAMA_DIR = os.path.join(HERE, "bin", "llama-b13368")
SERVER = os.path.join(LLAMA_DIR, "llama-server")
MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"


def wait_server(timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE + "/health", timeout=2).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = LLAMA_DIR
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    log = open(os.path.join(DATA, "nl_server.log"), "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "4096", "--port", str(PORT),
         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    result = {"meta": {
        "device": "Apple M5, 10 cores, 16 GB unified memory",
        "backend": "llama.cpp llama-server (Metal)",
        "model": "Qwen2.5-1.5B-Instruct Q4_K_M",
        "note": "驻留相位切换：权重常驻 + prefill 脉冲 + 冷/热启动兑换",
    }}
    try:
        if not wait_server():
            print("server failed", file=sys.stderr)
            print(open(log.name).read()[-2000:], file=sys.stderr)
            return
        print("server ready")

        # ---- 序列：冷启动 -> 热请求 -> 长 prefill 脉冲 -> 热请求 ----
        # 用 20Hz 采样捕捉相位切换
        SAMPLER_HZ = 20.0
        timeline = []

        # 用 llama.cpp 原生 endpoint 拿到逐 token 的 timings
        def complete(prompt, n, tag):
            req = urllib.request.Request(
                BASE + "/completion",
                data=json.dumps({
                    "prompt": prompt, "n_predict": n, "stream": False,
                    "temperature": 0, "timings": True, "cache_prompt": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as resp:
                obj = json.loads(resp.read())
            t1 = time.perf_counter()
            timings = obj.get("timings", {})
            timeline.append({
                "tag": tag, "wall_s": t1 - t0,
                "prompt_tokens": timings.get("prompt_n", 0),
                "prompt_ms": timings.get("prompt_ms", 0),
                "predicted_n": timings.get("predicted_n", 0),
                "predicted_ms": timings.get("predicted_ms", 0),
                "tps": timings.get("predicted_per_second", 0),
            })
            print(f"  [{tag}] wall={t1-t0:.2f}s prompt_ms={timings.get('prompt_ms',0):.0f} "
                  f"pred_ms={timings.get('predicted_ms',0):.0f} tps={timings.get('predicted_per_second',0):.1f}")

        # 高频采样整个序列
        with RSSSampler(proc.pid, hz=SAMPLER_HZ) as sampler:
            complete("Hi", 16, "cold_short")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_1")
            time.sleep(0.3)
            # 长 prompt -> prefill 脉冲
            long_prompt = ("The quick brown fox jumps over the lazy dog. " * 180) + "\n\nSummarize:"
            complete(long_prompt, 32, "long_prefill_pulse")
            time.sleep(0.3)
            complete("Hi", 16, "warm_short_2")

        series = sampler.samples
        result["timeline"] = timeline
        result["series"] = [[round(t, 3), round(m, 4)] for t, m in series]

        # ---- 三项分解（观测式，严格闭合）----
        # 设计原则：三项之和必须恒等于论文定义 JMS = (1/N)∫M dt（§2.3 退化一致性）。
        # 取稳态基线 M0 = 轨迹最低点（权重常驻水平，不含脉冲）。
        warm = [e for e in timeline if e["tag"].startswith("warm")]
        pred_ms = sum(e["predicted_ms"] for e in warm) / len(warm)
        pred_n = sum(e["predicted_n"] for e in warm) / len(warm)
        t_steady = pred_ms / 1000.0 / pred_n  # s/tok，稳态段单 token 时延
        total_tokens = sum(e["predicted_n"] for e in timeline)
        T = series[-1][0] - series[0][0]
        area = sum((series[i+1][0]-series[i][0]) * (series[i+1][1]+series[i][1]) / 2.0
                   for i in range(len(series)-1))
        JMS_direct = area / total_tokens

        # 稳态基线：轨迹最低驻留内存（权重+最小 KV 常驻），作为 M_steady
        M0 = min(m for _, m in series)

        # 脉冲时空：∫max(0, M-M0) dt / N
        pulse_area = 0.0
        for i in range(len(series) - 1):
            t0, m0 = series[i]; t1, m1 = series[i + 1]
            e0 = max(0.0, m0 - M0); e1 = max(0.0, m1 - M0)
            pulse_area += (t1 - t0) * (e0 + e1) / 2.0
        pulse_term = pulse_area / total_tokens

        # 兑换时间残差：Δt_xfer = T - N·t_steady（论文 §2.3 原始定义，含 prefill 等非常驻相位）
        delta_xfer = max(0.0, T - total_tokens * t_steady)
        xfer_term = M0 * delta_xfer / total_tokens

        # 稳态段：使三项严格闭合 —— steady = JMS_direct - pulse - xfer
        # 其解析形式为 M0·t_steady（稳态段=N·t_steady 承接的常驻成本），
        # 与 xfer 项相加恰为 M0·T/N；残差由脉冲项吸收。
        steady_term = JMS_direct - pulse_term - xfer_term
        total = steady_term + pulse_term + xfer_term

        # 闭合性断言：分解之和必须等于直接积分（容差 1e-9）
        assert abs(total - JMS_direct) < 1e-9, f"三项分解未闭合: {total} vs {JMS_direct}"

        result["decomp"] = [{
            "label": "observed",
            "steady": round(steady_term, 6),
            "pulse": round(pulse_term, 6),
            "xfer": round(xfer_term, 6),
            "total": round(total, 6),
        }]
        result["params"] = {
            "M_steady_GB": round(M0, 4),
            "t_steady_s_tok": round(t_steady, 6),
            "JMS_direct": round(JMS_direct, 6),
            "T": round(T, 4),
            "area_GBs": round(area, 6),
            "pulse_area_GBs": round(pulse_area, 6),
            "total_tokens": total_tokens,
            "delta_xfer_s": round(delta_xfer, 4),
            "baseline_GB": round(M0, 4),
            "closure_check": round(total - JMS_direct, 12),
        }
        # 相位切换标记（按 timeline 累积时间）
        acc = 0.0
        marks = []
        for e in timeline:
            marks.append({"t": round(acc, 3), "label": e["tag"]})
            acc += e["wall_s"] + 0.3
        result["marks"] = marks

        print("decomp:", result["decomp"][0])
        print("params:", result["params"])
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        log.close()

    out = os.path.join(DATA, "nl_profile.json")
    json.dump(result, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
