#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
run_mlx_crosscheck.py -- 独立引擎交叉验证（孤证不立）

引擎：MLX LM（Apple 官方 MLX 框架，MIT 许可，Metal 后端）
目的：用完全独立于 llama.cpp 的推理栈，在同一模型（Qwen2.5-1.5B）
      上复测 JMS，验证 JMS 随上下文增长的幅度行为不是引擎特有假象。
      注意：本脚本只扫单一 4-bit 配置，能复核增长趋势，不能复核 KV 精度排序反转。

测量口径与 jms_core 完全一致：M(t)=本进程 RSS(libproc)，逐 token 时间戳，
JMS = ∫M dt / N。

输出：data/jms_mlx.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler

from mlx_lm import load
from mlx_lm.sample_utils import make_sampler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
MODEL = os.path.join(HERE, "models", "mlx", "qwen25-1.5b-4bit")
N_PREDICT = 128
REPEATS = 4
CONTEXTS = [512, 2048, 4096]


def make_prompt(n_tokens):
    unit = "The quick brown fox jumps over the lazy dog. "
    reps = max(1, n_tokens // 10)
    return (unit * reps)[: n_tokens * 4] + "\n\nQuestion: Summarize briefly.\nAnswer:"


def compute(prompt, model, tokenizer):
    """在进程内生成，采集逐 token 时间戳，用 RSS 积分算 JMS。"""
    from mlx_lm import stream_generate
    tok_sampler = make_sampler(temp=0.0)
    stamps = []

    def stream():
        # stream_generate 逐个 yield 响应，每次 yield 即一个新 token
        for _ in stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=N_PREDICT, sampler=tok_sampler
        ):
            stamps.append(time.perf_counter())

    with RSSSampler(os.getpid(), hz=10.0) as rss:
        t0 = time.perf_counter()
        stream()
    N = len(stamps)
    T = (stamps[-1] - t0) if stamps else 0.0
    s = rss.samples
    area = sum((s[i+1][0]-s[i][0])*(s[i][1]+s[i+1][1])/2.0 for i in range(len(s)-1))
    M_bar = area / T if T > 0 else 0.0
    t_bar = T / N if N else 0.0
    return {"N": N, "T": T, "area_GBs": area, "M_bar_GB": M_bar,
            "t_bar_s_tok": t_bar, "JMS": M_bar * t_bar}


def main():
    result = {"meta": {
        "device": "Apple M5, 16 GB unified memory",
        "engine": "MLX LM (Apple, MIT) - independent of llama.cpp",
        "model": "Qwen2.5-1.5B-Instruct 4-bit (MLX format)",
        "purpose": "cross-engine replication of JMS magnitude & ranking",
        "n_predict": N_PREDICT, "repeats": REPEATS, "contexts": CONTEXTS,
    }, "runs": []}
    print("loading model...", flush=True)
    model, tokenizer = load(MODEL)
    print("model loaded", flush=True)
    for ctx in CONTEXTS:
        prompt = make_prompt(ctx)
        runs = []
        for r in range(REPEATS):
            rec = compute(prompt, model, tokenizer)
            runs.append(rec)
        import statistics, math
        def agg(k):
            v = [x[k] for x in runs]
            m = statistics.mean(v)
            sd = statistics.stdev(v) if len(v) > 1 else 0.0
            return {"mean": m, "sd": sd, "se": sd/math.sqrt(len(v))}
        summ = {k: agg(k) for k in ["M_bar_GB", "t_bar_s_tok", "JMS", "T", "N"]}
        result["runs"].append({"ctx": ctx, "summary": summ})
        print(f"ctx={ctx}: M={summ['M_bar_GB']['mean']:.3f}GB "
              f"t={summ['t_bar_s_tok']['mean']*1000:.2f}ms "
              f"JMS={summ['JMS']['mean']:.4f}±{2*summ['JMS']['se']:.4f}", flush=True)
    out = os.path.join(DATA, "jms_mlx.json")
    json.dump(result, open(out, "w"), indent=2)
    print("[DONE]", out)


if __name__ == "__main__":
    main()
