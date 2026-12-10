"""E32. Accuracy of the double-precision absorbing-chain solves of E2b. For each of the 17 patterns and
each repair method: the variation distance from uniform from the float solve. For patterns with at most MAXW words the solve is repeated in exact
rational arithmetic (fractions) and the largest difference in output probability and in distance is
recorded (condition numbers are in exp32b_condition.py). Writes results/e32_solve_accuracy.json."""
import os, sys, json
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
_src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp2b_exact_bias.py')).read()
exec(_src[:_src.index('def tv_counts')])  # functions only; the module runs E2b at import
from shuf import has_repeat
from data import ROOT
MAXW = int(os.environ.get("MAXW", 420))

def T_exact(c, method):
    W = all_words(c); idx = {w: i for i, w in enumerate(W)}; n = len(W); N = len(W[0])
    T = [dict() for _ in range(n)]
    for w in W:
        a = idx[w]; bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
        if not bp: continue
        ch = [bp[0]] if method == "hs_leftmost" else bp; pc = Fraction(1, len(ch))
        for i in ch:
            if method.startswith("hs"):
                for j in range(N):
                    for k in range(N):
                        if k == i: continue
                        x = list(w); x[i], x[j] = x[j], x[i]; x[i + 1], x[k] = x[k], x[i + 1]
                        b = idx[tuple(x)]; T[a][b] = T[a].get(b, 0) + pc / (N * (N - 1))
            else:
                for e in (0, 1):
                    for j in range(N):
                        x = list(w); x[i + e], x[j] = x[j], x[i + e]
                        b = idx[tuple(x)]; T[a][b] = T[a].get(b, 0) + pc / (2 * N)
    return W, T

def solve_exact(c, method):
    W, T = T_exact(c, method)
    good = [i for i, w in enumerate(W) if not has_repeat(w)]; bad = [i for i, w in enumerate(W) if has_repeat(w)]
    bi = {b: r for r, b in enumerate(bad)}; gi = {g: r for r, g in enumerate(good)}
    m, g = len(bad), len(good)
    A = [[Fraction(int(r == s)) for s in range(m)] + [Fraction(0)] * g for r in range(m)]
    for r, b in enumerate(bad):
        for u, p in T[b].items():
            if u in bi: A[r][bi[u]] -= p
            else: A[r][m + gi[u]] += p
    for col in range(m):                       # Gauss-Jordan, exact
        piv = next(r for r in range(col, m) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        inv = 1 / A[col][col]; A[col] = [x * inv for x in A[col]]
        for r in range(m):
            if r != col and A[r][col] != 0:
                f = A[r][col]; A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    n = len(W)
    q = [Fraction(1, n) + sum(Fraction(1, n) * A[r][m + j] for r in range(m)) for j in range(g)]
    return q

out = []
for c in PAT:
    W = all_words(c); n = len(W)
    for method in ["hs_random", "hs_leftmost", "local_fix"]:
        q, G = exact_dist(c, method)
        tv = 0.5 * float(np.abs(q - 1 / len(G)).sum())
        Wl = W; idx = {w: i for i, w in enumerate(Wl)}
        bad = [i for i, w in enumerate(Wl) if has_repeat(w)]
        row = {"pattern": list(c), "method": method, "words": n, "tv_float": tv}
        if n <= MAXW:
            qe = solve_exact(c, method)
            tve = 0.5 * sum(abs(x - Fraction(1, len(G))) for x in qe)
            row.update(max_prob_err=max(abs(float(a) - b) for a, b in zip(qe, q)), tv_exact=float(tve), tv_err=abs(float(tve) - tv))
        out.append(row); print(row, flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "e32_solve_accuracy.json"), "w"), indent=1)
print("E32 DONE")
