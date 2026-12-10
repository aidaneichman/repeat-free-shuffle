"""E20. Margin check for the floating-point mixing times of E3b: for every chain and pattern in E3b, compute the
worst-start variation distance d(t) at t = tmix - 1 and t = tmix and report how far each is from 1/4.
d(t) is nonincreasing in t (M&U Section 12.3), so a crossing with a clear margin on both sides is not a
rounding artifact (double precision errors here are around 1e-12)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from chains import words, nb, insert_nbrs, matrix
from data import ROOT

E = json.load(open(os.path.join(ROOT, "results", "e3b_chains.json")))
rows = E["patterns"] + [r for v in E["families"].values() for r in v]
worst = 1.0; out = []
for r in rows:
    c = tuple(r["c"]); S = words(c); N = sum(c); n = len(S)
    T = matrix(S, nb, N * (N - 1) // 2); I = matrix(S, insert_nbrs, N * (N - 1)); M = 0.5 * T + 0.5 * I
    for name, P in (("swap", T), ("insert", I), ("mix", M)):
        t = r[name]["tmix"]
        if not t: continue
        d = lambda k: 0.5 * np.abs(np.linalg.matrix_power(P, k) - 1.0 / n).sum(1).max()
        a, b = (d(t - 1) if t > 1 else 1.0), d(t)
        m = min(a - 0.25, 0.25 - b); worst = min(worst, m)
        out.append([list(c), name, t, a, b])
json.dump({"smallest_margin": worst, "rows": out}, open(os.path.join(ROOT, "results", "e20_tmix_margins.json"), "w"), indent=1)
print("rows", len(out), "smallest margin from 1/4 on either side:", worst)
