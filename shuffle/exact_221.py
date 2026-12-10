"""Exact rational output distribution of HS swap (random and leftmost rule) on pattern (2,2,1).

The repair acts on artist words: songs of one artist are interchangeable, so the word process is a
Markov chain. Start: uniform word (each word stands for the same number of song orders). One HS step on
a repeat at (i,i+1): swap position i with uniform j in 1..N, then swap position i+1 with uniform j' != i.
Solves the absorbing chain with Fractions and prints the variation distance from uniform."""
from fractions import Fraction as F
from itertools import permutations

def words(c):
    letters = "".join(chr(65 + a) * n for a, n in enumerate(c))
    return sorted(set(permutations(letters)))

def repeats(w): return [i for i in range(len(w) - 1) if w[i] == w[i + 1]]

def step(w, rule):
    N = len(w); out = {}
    rs = repeats(w); choices = rs if rule == "random" else rs[:1]
    for i in choices:
        for j in range(N):
            for jp in [x for x in range(N) if x != i]:
                u = list(w); u[i], u[j] = u[j], u[i]; u[i + 1], u[jp] = u[jp], u[i + 1]
                u = tuple(u)
                out[u] = out.get(u, 0) + F(1, len(choices) * N * (N - 1))
    return out

def solve(c, rule):
    W = words(c); bad = [w for w in W if repeats(w)]; good = [w for w in W if not repeats(w)]
    idx = {w: k for k, w in enumerate(bad)}; n = len(bad)
    # (I - Q) H = R, solved by Gauss-Jordan over the rationals
    A = [[F(int(r == s)) for s in range(n)] + [F(0)] * len(good) for r in range(n)]
    for w in bad:
        r = idx[w]
        for u, p in step(w, rule).items():
            if u in idx: A[r][idx[u]] -= p
            else: A[r][n + good.index(u)] += p
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0); A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]; A[col] = [x / pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]; A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    out = [F(1, len(W)) + sum(F(1, len(W)) * A[idx[w]][n + g] for w in bad) for g in range(len(good))]
    assert sum(out) == 1
    return len(W), len(good), sum(abs(p - F(1, len(good))) for p in out) / 2

if __name__ == "__main__":
    for rule in ("random", "leftmost"):
        nw, ng, tv = solve((2, 2, 1), rule)
        print(f"(2,2,1) {rule}: {nw} words, {ng} repeat-free, TV = {tv} = {float(tv):.6f}")
