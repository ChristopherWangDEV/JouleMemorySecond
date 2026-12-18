#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""冒烟测试：单进程内启动 llama-server，验证采样+SSE+JMS 全链路。"""
import os, sys, time, subprocess, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jms_core import RSSSampler, generate_llamacpp, compute_jms

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
llama_dir = os.path.join(HERE, "bin", "llama-b13368")
server = os.path.join(llama_dir, "llama-server")
model = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
log = open(os.path.join(HERE, "data", "smoke.log"), "w")
env = os.environ.copy()
env["DYLD_LIBRARY_PATH"] = llama_dir
env["NO_PROXY"] = "127.0.0.1,localhost"
env["no_proxy"] = "127.0.0.1,localhost"
proc = subprocess.Popen([server, "-m", model, "-c", "1024", "--port", "8091",
                         "--host", "127.0.0.1", "-ngl", "99", "-t", "8"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2).read()
            break
        except Exception:
            time.sleep(0.5)
    else:
        print("server failed"); print(open(log.name).read()[-2000:]); sys.exit(1)
    print("server ready pid=", proc.pid)
    with RSSSampler(proc.pid, hz=10.0) as s:
        t0 = time.perf_counter()
        stamps, txt = generate_llamacpp("http://127.0.0.1:8091", "Hello, who are you?", 24)
    r = compute_jms(s.samples, stamps, t0)
    print(f"N={r['N']} T={r['T']:.2f}s M={r['M_bar_GB']:.3f}GB "
          f"t={r['t_bar_s_tok']*1000:.1f}ms JMS={r['JMS']:.4f} samples={len(s.samples)}")
    print("text[:100]=", txt[:100])
finally:
    proc.terminate()
    try: proc.wait(timeout=15)
    except Exception: proc.kill()
    log.close()
