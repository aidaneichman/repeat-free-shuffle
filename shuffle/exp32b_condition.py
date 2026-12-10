"""E32b. Condition numbers (2-norm) of I - Q for the absorbing-chain solves of E2b, all 17 patterns and
three methods. With double precision (eps ~1.1e-16) the relative error of the solve is at most about
cond * eps. Writes results/e32b_condition.json."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, 'exp2b_exact_bias.py')).read()
exec(_src[:_src.index('def exact_dist')])  # imports, PAT and all_words only
from shuf import has_repeat
def Tmat(c, method):
    W = all_words(c); idx = {w: i for i, w in enumerate(W)}; n = len(W); N = len(W[0]); T = np.zeros((n, n))
    for w in W:
        a = idx[w]; bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
        if not bp: continue
        ch = [bp[0]] if method == "hs_leftmost" else bp; pc = 1 / len(ch)
        for i in ch:
            if method.startswith("hs"):
                for j in range(N):
                    for k in range(N):
                        if k == i: continue
                        x = list(w); x[i], x[j] = x[j], x[i]; x[i + 1], x[k] = x[k], x[i + 1]
                        T[a, idx[tuple(x)]] += pc / (N * (N - 1))
            else:
                for e in (0, 1):
                    for j in range(N):
                        x = list(w); x[i + e], x[j] = x[j], x[i + e]; T[a, idx[tuple(x)]] += pc / (2 * N)
    bad = [i for i, w in enumerate(W) if has_repeat(w)]
    return np.eye(len(bad)) - T[np.ix_(bad, bad)]
out = []
for c in PAT:
    for m in ["hs_random", "hs_leftmost", "local_fix"]:
        out.append({"pattern": list(c), "method": m, "cond": float(np.linalg.cond(Tmat(c, m)))})
json.dump(out, open(os.path.join(ROOT, "results", "e32b_condition.json"), "w"), indent=1)
print(max(r["cond"] for r in out), max(out, key=lambda r: r["cond"]))
