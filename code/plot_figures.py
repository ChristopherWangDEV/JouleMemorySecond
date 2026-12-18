#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ChristopherWangDev
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE-2.0.txt).
"""
plot_figures.py -- 用实验数据生成 SVG 折线图 / 归因图 / 分解图 / 剖面图

纯标准库手写 SVG，零第三方依赖（规避任何许可证争议）。
每张图生成中英两个版本：figures/zh_*.svg 与 figures/en_*.svg。

数据来源：
  data/jms_kv.json      -> 判优反转折线图 + 双轴归因图（KV_F16 vs KV_Q8_0）
  data/jms_batch.json   -> 并发 batch 的 JMS 曲线（辅助图）
  data/nl_profile.json  -> NL-JMS 三项分解图 + M(t) 剖面图
"""

import json
import math
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 交付包根目录
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

L = {
    "zh": {
        "rev_title": "判优反转：KV 精度两方案 JMS 随上下文长度交叉",
        "rev_sub": "实线=均值，浅带=95% 置信带；竖线为标量化总序变号区（两点始终 Pareto 不可比）",
        "x_ctx": "上下文长度 L (tokens)",
        "y_jms": "JMS (GiB·s/tok)",
        "f16": "KV_F16（高内存·低时延）",
        "q8": "KV_Q8_0（低内存·高时延）",
        "cross": "判优反转交叉区",
        "ns": "差异不显著 (ns)",
        "ns_legend": "灰色空心点 = 该工作点两方案差异未达 95% 显著，不得强行排序",
        "memwin": "内存口径判优：KV_Q8_0 全程更优",
        "latwin": "时延口径判优：KV_F16 全程更优",
        "attr_title": "双轴归因：等 JMS 双曲线（标量化偏好的无差异曲线）与实测工作点",
        "x_m": "平均驻留内存 M̄ (GiB)",
        "y_t": "单 token 时延 t̄ (ms/tok)",
        "batch_title": "并发摊销：JMS 随并发数 B 下降（同 L）",
        "x_b": "并发请求数 B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS 三项分解（驻留相位切换实测）",
        "x_scheme": "观测方案",
        "y_stack": "JMS (GiB·s/tok)",
        "steady": "稳态段", "pulse": "脉冲时空", "xfer": "兑换惩罚",
        "observed": "实测轨迹",
        "obs_full": "全窗口（含等待）", "obs_clip": "裁剪等待后",
        "stack_sub": "左柱含 3×0.3 s 协议等待（T=2.686 s）；右柱按请求窗口裁剪（T′=1.788 s）",
        "share_full": "全窗口（含 3×0.3 s 协议等待，T=2.686 s）", "share_clip": "裁剪等待后（请求窗口，T′=1.788 s）",
        "prof_title": "M(t) 内存剖面：prefill 脉冲与相位切换（竖线为估算时刻，仅作相位示意）",
        "x_time": "时间 (s)",
        "y_mem": "驻留内存 M(t) (GiB)",
        "cold": "冷启动", "warm1": "热请求1", "pulse_tag": "长 prefill 脉冲", "warm2": "热请求2",
        "cross_title": "独立引擎交叉验证：llama.cpp 与 MLX LM 的 JMS 趋势",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "分组柱状对比：各上下文长度下两方案 JMS（带 95% 误差棒）",
        "share_title": "NL-JMS 三项占比（横向条形）",
        "share_steady": "稳态段占比", "share_pulse": "脉冲时空占比", "share_xfer": "兑换惩罚占比",
        "note": "数据来源：Apple M5 / llama.cpp Metal / Qwen2.5-1.5B，2026-12-17",
    },
    "en": {
        "rev_title": "Ranking Reversal: JMS Curves of Two KV Precisions Cross",
        "rev_sub": "Solid = mean, shaded = 95% CI; vertical band = scalarized-order sign change (points remain Pareto-incomparable)",
        "x_ctx": "Context length L (tokens)",
        "y_jms": "JMS (GiB·s/tok)",
        "f16": "KV_F16 (high memory, low latency)",
        "q8": "KV_Q8_0 (low memory, high latency)",
        "cross": "Ranking reversal zone",
        "ns": "not significant (ns)",
        "ns_legend": "Gray open markers = pointwise difference below 95% significance; no ranking should be forced",
        "memwin": "Memory metric favors KV_Q8_0 throughout",
        "latwin": "Latency metric favors KV_F16 throughout",
        "attr_title": "Two-Axis Attribution: Iso-JMS Hyperbolas (scalarization indifference curves) and Measured Points",
        "x_m": "Avg. resident memory M-bar (GiB)",
        "y_t": "Per-token latency t-bar (ms/tok)",
        "batch_title": "Concurrency Amortization: JMS vs. Batch Size B (fixed L)",
        "x_b": "Concurrent requests B",
        "b1": "B=1", "b4": "B=4", "b8": "B=8",
        "stack_title": "NL-JMS Three-Term Decomposition (Measured Phase Switch)",
        "x_scheme": "Observed scheme",
        "y_stack": "JMS (GiB·s/tok)",
        "steady": "Steady", "pulse": "Pulse space-time", "xfer": "Exchange penalty",
        "observed": "Observed trace",
        "obs_full": "Full window (incl. waits)", "obs_clip": "Wait-clipped",
        "stack_sub": "Left bar includes 3×0.3 s protocol waits (T=2.686 s); right bar clipped to request windows (T′=1.788 s)",
        "share_full": "Full window (incl. 3×0.3 s protocol waits, T=2.686 s)", "share_clip": "Wait-clipped (request windows, T′=1.788 s)",
        "prof_title": "M(t) Memory Profile: prefill Pulse and Phase Switch (dashed lines = estimated times, phase illustration only)",
        "x_time": "Time (s)",
        "y_mem": "Resident memory M(t) (GiB)",
        "cold": "cold start", "warm1": "warm-1", "pulse_tag": "long-prefill pulse", "warm2": "warm-2",
        "cross_title": "Cross-Engine Replication: JMS Trends of llama.cpp vs. MLX LM",
        "llama": "llama.cpp Q4_K_M", "mlx": "MLX LM 4-bit",
        "bar_title": "Grouped Bar Comparison: JMS of Two Schemes by Context (95% error bars)",
        "share_title": "NL-JMS Term Shares (Horizontal Bars)",
        "share_steady": "Steady share", "share_pulse": "Pulse share", "share_xfer": "Exchange share",
        "note": "Source: Apple M5 / llama.cpp Metal / Qwen2.5-1.5B, 2026-12-17",
    },
}

C_F16 = "#2563eb"
C_Q8 = "#dc2626"
COLORS_B = {1: "#2563eb", 4: "#f59e0b", 8: "#10b981"}
C_STEADY, C_PULSE, C_XFER = "#3b82f6", "#f59e0b", "#10b981"
GRID, AXIS, MUTED = "#e5e7eb", "#374151", "#6b7280"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_head(w, h, title, sub=""):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{w/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{esc(title)}</text>']
    if sub:
        o.append(f'<text x="{w/2}" y="47" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{MUTED}">{esc(sub)}</text>')
    return o


def add_note(o, w, h, note):
    o.append(f'<text x="{w/2}" y="{h-6}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="{MUTED}">{esc(note)}</text>')


def axes(o, x0, y0, x1, y1, xlab, ylab, xticks, yticks):
    for tv, _ in xticks:
        o.append(f'<line x1="{tv:.1f}" y1="{y0}" x2="{tv:.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
    for tv, _ in yticks:
        o.append(f'<line x1="{x0}" y1="{tv:.1f}" x2="{x1}" y2="{tv:.1f}" stroke="{GRID}" stroke-width="1"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{AXIS}" stroke-width="1.5"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}" stroke-width="1.5"/>')
    for tv, lab in xticks:
        o.append(f'<text x="{tv:.1f}" y="{y0+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    for tv, lab in yticks:
        o.append(f'<text x="{x0-7}" y="{tv+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+40}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}">{esc(xlab)}</text>')
    o.append(f'<text x="16" y="{(y0+y1)/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12.5" fill="{AXIS}" transform="rotate(-90 16 {(y0+y1)/2:.1f})">{esc(ylab)}</text>')


def save(o, name):
    o.append("</svg>")
    path = os.path.join(FIG, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print("saved", path)


def series_from_kv(data, key="JMS"):
    out = {}
    for r in data["runs"]:
        out.setdefault(r["variant"], []).append({
            "ctx": r["ctx"],
            "mean": r["summary"][key]["mean"],
            "u": 2 * r["summary"][key]["se"],  # 95% ≈ 2*SE
            "M": r["summary"]["M_bar_GB"]["mean"],
            "t": r["summary"]["t_bar_s_tok"]["mean"] * 1000,
        })
    for v in out.values():
        v.sort(key=lambda x: x["ctx"])
    return out


def plot_reversal(data, lang):
    w, h = 780, 470
    o = svg_head(w, h, lang["rev_title"], lang["rev_sub"])
    x0, y0, x1, y1 = 78, 70, 745, 405
    s = series_from_kv(data)
    xs = sorted({p["ctx"] for pts in s.values() for p in pts})
    allv = [p["mean"] for pts in s.values() for p in pts]
    upper = max(p["mean"] + p["u"] for pts in s.values() for p in pts)
    vmin, vmax = min(allv) * 0.8, upper * 1.05
    xlo, xhi = xs[0] * 0.9, xs[-1] * 1.05
    def X(v): return x0 + (v - xlo) / (xhi - xlo) * (x1 - x0)
    def Y(v): return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)
    xt = [(X(v), str(v)) for v in xs]
    yt = [(y0 + i * (y1 - y0) / 4, f"{vmax - i*(vmax-vmin)/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)

    # 交叉区（两条曲线排序改变的区间）：找 winner 变化处
    wins = []
    for i, ctx in enumerate(xs):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if a and b:
            wins.append((ctx, "F16" if a["mean"] < b["mean"] else "Q8"))
    for i in range(1, len(wins)):
        if wins[i][1] != wins[i-1][1]:
            xc = (X(wins[i-1][0]) + X(wins[i][0])) / 2
            o.append(f'<rect x="{xc-45:.1f}" y="{y0}" width="90" height="{y1-y0}" fill="#fde68a" opacity="0.35"/>')
            o.append(f'<text x="{xc:.1f}" y="{y0+14}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#92400e">{esc(lang["cross"])}</text>')

    # 逐工作点显著性判定：u 已是 95% 半径，判据 |mA-mB| > sqrt(uA^2+uB^2)
    def is_sig(ctx):
        a = next((p for p in s.get("KV_F16", []) if p["ctx"] == ctx), None)
        b = next((p for p in s.get("KV_Q8_0", []) if p["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    cfg = [("KV_F16", C_F16, lang["f16"]), ("KV_Q8_0", C_Q8, lang["q8"])]
    for name, col, lab in cfg:
        pts = s.get(name, [])
        if not pts: continue
        up = [(X(p["ctx"]), Y(p["mean"] + p["u"])) for p in pts]
        dn = [(X(p["ctx"]), Y(p["mean"] - p["u"])) for p in pts]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in up + dn[::-1])
        o.append(f'<polygon points="{poly}" fill="{col}" opacity="0.13"/>')
        path = " ".join(("M" if i == 0 else "L") + f"{X(p['ctx']):.1f},{Y(p['mean']):.1f}" for i, p in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for p in pts:
            cx, cy = X(p["ctx"]), Y(p["mean"])
            if is_sig(p["ctx"]):
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>')
            else:
                # 差异不显著：空心灰点 + ns 标记
                o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
                o.append(f'<text x="{cx:.1f}" y="{cy-9:.1f}" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#9ca3af">ns</text>')
    # 图例 + 单点口径说明
    for i, (name, col, lab) in enumerate(cfg):
        yy = y0 + 16 + i * 18
        o.append(f'<line x1="{x0+16}" y1="{yy}" x2="{x0+42}" y2="{yy}" stroke="{col}" stroke-width="2.6"/>')
        o.append(f'<text x="{x0+48}" y="{yy+4}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    # ns 图例
    o.append(f'<circle cx="{x0+20}" cy="{y0+64}" r="4.5" fill="#ffffff" stroke="#9ca3af" stroke-width="1.6"/>')
    o.append(f'<text x="{x0+30}" y="{y0+68}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-34}" font-family="sans-serif" font-size="9.5" fill="#1d4ed8">{esc(lang["memwin"])}</text>')
    o.append(f'<text x="{x0+16}" y="{y1-18}" font-family="sans-serif" font-size="9.5" fill="#b91c1c">{esc(lang["latwin"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_attribution(data, lang):
    w, h = 780, 500
    o = svg_head(w, h, lang["attr_title"])
    x0, y0, x1, y1 = 82, 60, 745, 435
    s = series_from_kv(data)
    pts = []
    for name, col in [("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]:
        for p in s.get(name, []):
            pts.append((p["M"], p["t"], name, p["ctx"], col))
    if not pts:
        return o
    ms = [p[0] for p in pts]; ts = [p[1] for p in pts]
    ml, mh = min(ms) * 0.98, max(ms) * 1.02
    tl, th = min(ts) * 0.94, max(ts) * 1.06
    def X(v): return x0 + (v - ml) / (mh - ml) * (x1 - x0)
    def Y(v): return y1 - (v - tl) / (th - tl) * (y1 - y0)
    xt = [(X(ml + i*(mh-ml)/5), f"{ml+i*(mh-ml)/5:.2f}") for i in range(6)]
    yt = [(Y(tl + i*(th-tl)/5), f"{tl+i*(th-tl)/5:.0f}") for i in range(6)]
    axes(o, x0, y0, x1, y1, lang["x_m"], lang["y_t"], xt, yt)
    # 等 JMS 双曲线：t(ms) = JMS*1000/M
    jms_vals = [p[0]*p[1]/1000 for p in pts]
    for jv in [min(jms_vals)*1.02, (min(jms_vals)+max(jms_vals))/2, max(jms_vals)*0.98]:
        seg = []
        for i in range(121):
            m = ml + (mh-ml)*i/120
            tv = jv*1000/m
            if tl <= tv <= th:
                seg.append(f"{X(m):.1f},{Y(tv):.1f}")
        if len(seg) > 1:
            o.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="#b0b7c3" stroke-width="1" stroke-dasharray="4 3"/>')
            o.append(f'<text x="{x1-70}" y="{Y(jv*1000/(mh*0.995))-4:.1f}" font-family="sans-serif" font-size="9.5" fill="{MUTED}">JMS={jv:.3f}</text>')
    for m, t, name, ctx, col in pts:
        o.append(f'<circle cx="{X(m):.1f}" cy="{Y(t):.1f}" r="5.5" fill="{col}" opacity="0.85"/>')
        o.append(f'<text x="{X(m)+7:.1f}" y="{Y(t)-7:.1f}" font-family="sans-serif" font-size="9" fill="{AXIS}">{esc(name.replace("KV_",""))}-{ctx}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_batch(data, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["batch_title"])
    x0, y0, x1, y1 = 80, 55, 745, 375
    series = {}
    for r in data["runs"]:
        series.setdefault(r["batch"], []).append((r["ctx"], r["summary"]["JMS"]["mean"]))
    ctxs = sorted({c for pts in series.values() for c, _ in pts})
    allj = [j for pts in series.values() for _, j in pts]
    jlo, jhi = 0, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c)+1)/(len(ctxs)+1)*(x1-x0)
    def Y(j): return y1 - (j-jlo)/(jhi-jlo)*(y1-y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jhi*i/4), f"{jhi*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for b in sorted(series):
        pts = sorted(series[b])
        path = " ".join(("M" if i==0 else "L")+f"{X(c):.1f},{Y(j):.1f}" for i,(c,j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        for c,j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4" fill="{COLORS_B.get(b,"#333")}"/>')
    lx, ly = x0+20, y0+14
    for i,b in enumerate(sorted(series)):
        o.append(f'<line x1="{lx+i*95}" y1="{ly}" x2="{lx+i*95+22}" y2="{ly}" stroke="{COLORS_B.get(b,"#333")}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*95+26}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lang.get("b"+str(b), "B="+str(b)))}</text>')
    add_note(o, w, h, lang["note"])
    return o


def clipped_decomp(prof):
    """按 marks + wall_s 裁剪掉请求间协议等待后的三项分解（与 §7.5.2 口径说明一致）。

    窗口取 [mark.t, mark.t + timeline[i].wall_s]；对 RSS 轨迹分段线性积分；
    Δt_xfer' = T' − N·t_steady；脉冲项取裁剪窗内 ∫max(0, M−M0)dt/N；
    稳态项 = JMS' − 脉冲 − 兑换（闭合残差）。返回 None 表示数据不足。
    """
    series = prof.get("series", [])
    marks = prof.get("marks", [])
    tl = prof.get("timeline", [])
    p = prof.get("params", {})
    if not (series and marks and tl and p):
        return None
    N = p["total_tokens"]
    M0 = min(m for _, m in series)

    def M_at(t):
        if t <= series[0][0]:
            return series[0][1]
        if t >= series[-1][0]:
            return series[-1][1]
        for i in range(len(series) - 1):
            t0, m0 = series[i]
            t1, m1 = series[i + 1]
            if t0 <= t <= t1:
                return m0 + (m1 - m0) * (t - t0) / (t1 - t0) if t1 > t0 else m0
        return series[-1][1]

    def integ(a, b, f):
        ts = [a] + [t for t, _ in series if a < t < b] + [b]
        acc = 0.0
        for i in range(len(ts) - 1):
            acc += (f(ts[i]) + f(ts[i + 1])) / 2.0 * (ts[i + 1] - ts[i])
        return acc

    wins = []
    for i, mk in enumerate(marks):
        if i >= len(tl):
            break
        wins.append((mk["t"], mk["t"] + tl[i]["wall_s"]))
    T_clip = sum(b - a for a, b in wins)
    area = sum(integ(a, b, M_at) for a, b in wins)
    pulse_area = sum(integ(a, b, lambda t: max(0.0, M_at(t) - M0)) for a, b in wins)
    JMS = area / N
    dx = max(0.0, T_clip - N * p["t_steady_s_tok"])
    xfer = M0 * dx / N
    pulse = pulse_area / N
    steady = JMS - pulse - xfer
    return {"steady": steady, "pulse": pulse, "xfer": xfer, "total": JMS,
            "T": T_clip, "delta_xfer": dx, "area": area}


def plot_stack(prof, lang):
    w, h = 780, 470
    o = svg_head(w, h, lang["stack_title"], lang.get("stack_sub", ""))
    x0, y0, x1, y1 = 90, 66, 745, 390
    items = prof.get("decomp", [])
    if not items:
        return o
    rows = [(lang["obs_full"], items[0])]
    cd = clipped_decomp(prof)
    if cd is not None:
        rows.append((lang["obs_clip"], cd))
    vmax = max(it["steady"] + it["pulse"] + it["xfer"] for _, it in rows) * 1.2
    yt = [(y1 - (vmax * i / 4) / vmax * (y1 - y0), f"{vmax * i / 4:.4f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_scheme"], lang["y_stack"], [], yt)
    n = len(rows)
    bw = (x1 - x0) / (n + 2)
    for i, (lab, it) in enumerate(rows):
        x = x0 + (i + 0.6) * bw - bw * 0.3
        yb = y1
        for val, col in [(it["steady"], C_STEADY), (it["pulse"], C_PULSE), (it["xfer"], C_XFER)]:
            hh = val / vmax * (y1 - y0)
            o.append(f'<rect x="{x:.1f}" y="{yb - hh:.1f}" width="{bw * 0.6:.1f}" height="{hh:.1f}" fill="{col}"/>')
            yb -= hh
        o.append(f'<text x="{x + bw * 0.3:.1f}" y="{y1 + 17}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lab)}</text>')
        o.append(f'<text x="{x + bw * 0.3:.1f}" y="{yb - 6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{AXIS}">{it["steady"] + it["pulse"] + it["xfer"]:.4f}</text>')
    lx, ly = x0 + 20, y0 - 2
    for i, (lab, col) in enumerate([(lang["steady"], C_STEADY), (lang["pulse"], C_PULSE), (lang["xfer"], C_XFER)]):
        o.append(f'<rect x="{lx + i * 150}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx + i * 150 + 17}" y="{ly + 11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_profile(prof, lang):
    w, h = 780, 440
    o = svg_head(w, h, lang["prof_title"])
    x0, y0, x1, y1 = 80, 58, 745, 375
    series = prof.get("series", [])
    if not series:
        return o
    ts = [p[0] for p in series]; ms = [p[1] for p in series]
    tl, th = min(ts), max(ts)
    ml, mh = 0, max(ms)*1.12
    def X(v): return x0 + (v-tl)/(th-tl+1e-9)*(x1-x0)
    def Y(v): return y1 - (v-ml)/(mh-ml+1e-9)*(y1-y0)
    xt = [(X(tl+i*(th-tl)/5), f"{tl+i*(th-tl)/5:.1f}") for i in range(6)]
    yt = [(Y(ml+i*(mh-ml)/4), f"{ml+i*(mh-ml)/4:.2f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_time"], lang["y_mem"], xt, yt)
    path = " ".join(("M" if i==0 else "L")+f"{X(t):.1f},{Y(m):.1f}" for i,(t,m) in enumerate(series))
    o.append(f'<path d="{path}" fill="none" stroke="{C_F16}" stroke-width="1.8"/>')
    marks = prof.get("marks", [])
    keys = ["cold","warm1","pulse_tag","warm2"]
    for i, mark in enumerate(marks):
        mx = X(mark["t"])
        o.append(f'<line x1="{mx:.1f}" y1="{y0}" x2="{mx:.1f}" y2="{y1}" stroke="#dc2626" stroke-width="1" stroke-dasharray="3 3"/>')
        lab = lang.get(keys[i], mark.get("label","")) if i < len(keys) else mark.get("label","")
        o.append(f'<text x="{mx+3:.1f}" y="{y0+13}" font-family="sans-serif" font-size="9" fill="#dc2626">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_bar_compare(data, lang):
    """分组柱状图：每个 ctx 下两方案 JMS 并列柱 + 误差棒。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["bar_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    s = series_from_kv(data)
    ctxs = sorted({p["ctx"] for pts in s.values() for p in pts})
    vmax = max(p["mean"] + p["u"] for pts in s.values() for p in pts) * 1.1
    def Y(v): return y1 - v / vmax * (y1 - y0)
    yt = [(Y(vmax*i/4), f"{vmax*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], [], yt)
    gw = (x1 - x0) / len(ctxs)
    bw = gw * 0.32
    def is_sig(ctx):
        a = next((q for q in s.get("KV_F16", []) if q["ctx"] == ctx), None)
        b = next((q for q in s.get("KV_Q8_0", []) if q["ctx"] == ctx), None)
        if not a or not b:
            return True
        return abs(a["mean"] - b["mean"]) > math.sqrt(a["u"]**2 + b["u"]**2)

    for i, ctx in enumerate(ctxs):
        cx = x0 + i * gw + gw / 2
        sig = is_sig(ctx)
        for j, (name, col) in enumerate([("KV_F16", C_F16), ("KV_Q8_0", C_Q8)]):
            p = next((q for q in s.get(name, []) if q["ctx"] == ctx), None)
            if not p: continue
            bx = cx - gw*0.34 + j * (bw + 6)
            hh = p["mean"] / vmax * (y1 - y0)
            o.append(f'<rect x="{bx:.1f}" y="{Y(p["mean"]):.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" opacity="{0.9 if sig else 0.35}"/>')
            # 误差棒
            yu = Y(p["mean"] + p["u"]); yd = Y(p["mean"] - p["u"])
            o.append(f'<line x1="{bx+bw/2:.1f}" y1="{yu:.1f}" x2="{bx+bw/2:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yu:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yu:.1f}" stroke="#111827" stroke-width="1"/>')
            o.append(f'<line x1="{bx+bw/2-4:.1f}" y1="{yd:.1f}" x2="{bx+bw/2+4:.1f}" y2="{yd:.1f}" stroke="#111827" stroke-width="1"/>')
        if not sig:
            o.append(f'<text x="{cx:.1f}" y="{y1-8:.1f}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#9ca3af">ns</text>')
        o.append(f'<text x="{cx:.1f}" y="{y1+17}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{ctx}</text>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["f16"], C_F16), (lang["q8"], C_Q8)]):
        o.append(f'<rect x="{lx+i*230}" y="{ly}" width="13" height="13" fill="{col}"/>')
        o.append(f'<text x="{lx+i*230+17}" y="{ly+11}" font-family="sans-serif" font-size="10.5" fill="{AXIS}">{esc(lab)}</text>')
    o.append(f'<text x="{lx}" y="{ly+28}" font-family="sans-serif" font-size="9" fill="#6b7280">{esc(lang["ns_legend"])}</text>')
    add_note(o, w, h, lang["note"])
    return o


def plot_share(prof, lang):
    """横向条形图：NL-JMS 三项占总账的比例（全窗口 / 裁剪等待两口径）。"""
    w, h = 760, 560
    o = svg_head(w, h, lang["share_title"])
    x0, y0, x1 = 190, 66, 710
    items = prof.get("decomp", [])
    if not items:
        return o
    groups = [(lang["share_full"], items[0])]
    cd = clipped_decomp(prof)
    if cd is not None:
        groups.append((lang["share_clip"], cd))
    head, rowh, gap = 24, 46, 14
    y = y0
    ytop = y
    for glab, it in groups:
        total = it["steady"] + it["pulse"] + it["xfer"]
        o.append(f'<text x="{x0 - 10}" y="{y + 14:.1f}" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="{AXIS}">{esc(glab)}</text>')
        y += head
        shares = [(lang["share_steady"], it["steady"] / total, C_STEADY),
                  (lang["share_pulse"], it["pulse"] / total, C_PULSE),
                  (lang["share_xfer"], it["xfer"] / total, C_XFER)]
        for lab, sh, col in shares:
            yy = y + rowh * 0.18
            bh = rowh * 0.56
            bw = (x1 - x0) * sh
            o.append(f'<text x="{x0 - 10}" y="{yy + bh / 2 + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11.5" fill="{AXIS}">{esc(lab)}</text>')
            o.append(f'<rect x="{x0}" y="{yy:.1f}" width="{max(bw, 1):.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
            pct = sh * 100
            tx = x0 + max(bw, 1) + 8
            o.append(f'<text x="{tx:.1f}" y="{yy + bh / 2 + 4:.1f}" font-family="sans-serif" font-size="11" fill="{AXIS}">{pct:.1f}%</text>')
            y += rowh
        y += gap
    o.append(f'<line x1="{x0}" y1="{ytop}" x2="{x0}" y2="{y - gap:.0f}" stroke="{AXIS}" stroke-width="1.2"/>')
    add_note(o, w, h, lang["note"])
    return o


def plot_crossengine(sweep, mlx, lang):
    """双独立引擎 JMS 趋势对比折线图。"""
    w, h = 780, 460
    o = svg_head(w, h, lang["cross_title"])
    x0, y0, x1, y1 = 82, 62, 745, 390
    # 取 llama Q4_K_M 与 MLX 各 ctx 的 JMS
    ll = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in sweep["runs"]
                 if r["variant"] == "Q4_K_M"])
    ml = sorted([(r["ctx"], r["summary"]["JMS"]["mean"]) for r in mlx["runs"]])
    ctxs = [c for c, _ in ll]
    allj = [j for _, j in ll + ml]
    jlo, jhi = min(allj) * 0.85, max(allj) * 1.1
    def X(c): return x0 + (ctxs.index(c) + 1) / (len(ctxs) + 1) * (x1 - x0)
    def Y(j): return y1 - (j - jlo) / (jhi - jlo) * (y1 - y0)
    xt = [(X(c), str(c)) for c in ctxs]
    yt = [(Y(jlo + (jhi-jlo)*i/4), f"{jlo+(jhi-jlo)*i/4:.3f}") for i in range(5)]
    axes(o, x0, y0, x1, y1, lang["x_ctx"], lang["y_jms"], xt, yt)
    for pts, col, lab in [(ll, C_F16, lang["llama"]), (ml, C_Q8, lang["mlx"])]:
        path = " ".join(("M" if i == 0 else "L") + f"{X(c):.1f},{Y(j):.1f}"
                        for i, (c, j) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for c, j in pts:
            o.append(f'<circle cx="{X(c):.1f}" cy="{Y(j):.1f}" r="4.5" fill="{col}"/>')
    lx, ly = x0 + 20, y0 + 12
    for i, (lab, col) in enumerate([(lang["llama"], C_F16), (lang["mlx"], C_Q8)]):
        o.append(f'<line x1="{lx+i*230}" y1="{ly}" x2="{lx+i*230+24}" y2="{ly}" stroke="{col}" stroke-width="2.5"/>')
        o.append(f'<text x="{lx+i*230+28}" y="{ly+4}" font-family="sans-serif" font-size="11" fill="{AXIS}">{esc(lab)}</text>')
    add_note(o, w, h, lang["note"])
    return o


def main():
    kv = json.load(open(os.path.join(DATA, "jms_kv.json")))
    batch = json.load(open(os.path.join(DATA, "jms_batch.json")))
    prof = json.load(open(os.path.join(DATA, "nl_profile.json")))
    sweep = json.load(open(os.path.join(DATA, "jms_sweep.json")))
    mlx = json.load(open(os.path.join(DATA, "jms_mlx.json")))
    for code in ("zh", "en"):
        lang = L[code]
        save(plot_reversal(kv, lang), f"{code}_reversal.svg")
        save(plot_attribution(kv, lang), f"{code}_attribution.svg")
        save(plot_bar_compare(kv, lang), f"{code}_bar.svg")
        save(plot_batch(batch, lang), f"{code}_batch.svg")
        save(plot_stack(prof, lang), f"{code}_stack.svg")
        save(plot_share(prof, lang), f"{code}_share.svg")
        save(plot_profile(prof, lang), f"{code}_profile.svg")
        save(plot_crossengine(sweep, mlx, lang), f"{code}_crossengine.svg")


if __name__ == "__main__":
    main()
