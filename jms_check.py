"""Offline check for ChristopherWangDEV/JouleMemorySecond @ c1163b7d72556131b5073599befe59dfce8e4f4c.
Python 3.9+ standard library. Run: python3 jms_check.py /path/to/JouleMemorySecond
Only reads published files. No inference or server code is executed.
"""
import ast
import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
def read(name):
    return json.loads((root / "data" / name).read_text(encoding="utf-8"))

d = read("nl_profile.json")
s = d["series"]
p = d["params"]
events = d["timeline"]
n = sum(e["predicted_n"] for e in events)
assert n == p["total_tokens"] and n > 0
assert all(x[0] < y[0] for x,y in zip(s,s[1:]))
def area(series, left=-math.inf, right=math.inf):
    """Integrate linear interpolants on the intersection with the sampled domain."""
    total = 0.
    for (a,m),(b,v) in zip(series,series[1:]):
        lo,hi = max(a,left),min(b,right)
        if lo < hi:
            total += (hi-lo)*(m+(v-m)*((lo-a)+(hi-a))/(2*(b-a)))
    return total

A = area(s)
T = s[-1][0]-s[0][0]
ms = statistics.median(m for t,m in s)
print("samples, N, duration, min, median, max:",len(s),n,T,min(m for t,m in s),ms,max(m for t,m in s))
print("area, sampled JMS, reported sum, relative gap:",A,A/n,d["decomp"][0]["total"],d["decomp"][0]["total"]*n/A-1)
print("pulse / reported sum, pulse area / sampled area:", d["decomp"][0]["pulse"]/d["decomp"][0]["total"],p["pulse_area_GBs"]/A)
for factor in [.92,.95,.98,1.0]:
    # Match the source: clip at sample nodes before trapezoidal quadrature.
    pulse = area([(t,max(0,m-factor*ms)) for t,m in s])
    print("baseline factor, area, share:",factor,pulse,pulse/A)
print("upper bound using observed range and median:",(max(m for t,m in s)-ms)/ms)
marks = {x["label"]:x["t"] for x in d["marks"]}
windows = [(marks[e["tag"]],marks[e["tag"]]+e["wall_s"]) for e in events]
assert all(b<=c for (_,b),(c,_) in zip(windows,windows[1:]))
print("approx. request-only JMS (marks estimated, clipped to samples):",sum(area(s,a,b) for a,b in windows)/n)
warm = [e for e in events if e["tag"].startswith("warm")]
tau = sum(e["predicted_ms"] for e in warm)/1000/sum(e["predicted_n"] for e in warm)
dt = max(0,events[0]["prompt_ms"]-warm[0]["prompt_ms"])/1000
print("steady time/token, duration residual, cold-warm prefill:",tau,T-n*tau,dt)
print("xfer per cold token, per all tokens:",ms*dt/events[0]["predicted_n"],ms*dt/n)
print("steady, positive excess, negative deviation, signed total:")
plus = area([(t,max(m-ms,0)) for t,m in s])
minus = area([(t,max(ms-m,0)) for t,m in s])
print(ms*T/n,plus/n,minus/n,(ms*T+plus-minus)/n)
assert math.isclose(ms*T+plus-minus,A,rel_tol=1e-12)
kv=read("jms_kv.json")
tree=ast.parse((root/"code"/"run_kv_exchange.py").read_text(encoding="utf-8"))
for stmt in tree.body:
    if isinstance(stmt,ast.Assign) and isinstance(stmt.targets[0],ast.Name):
        key=stmt.targets[0].id
        if key in ("N_PREDICT","REPEATS","CONTEXTS"):
            print(key,"script vs data:",ast.literal_eval(stmt.value),kv["meta"][key.lower()])
runs={(r["variant"],r["ctx"]):r["summary"] for r in kv["runs"]}
print("L, Q8-F16, SE assuming independence, difference/SE")
for L in kv["meta"]["contexts"]:
    q,f=[runs[k,L]["JMS"] for k in ("KV_Q8_0","KV_F16")]
    se=math.hypot(q["se"],f["se"])
    print(L,q["mean"]-f["mean"],se,(q["mean"]-f["mean"])/se)
print("MLX: context, JMS",[(r["ctx"],r["summary"]["JMS"]["mean"]) for r in read("jms_mlx.json")["runs"]])
