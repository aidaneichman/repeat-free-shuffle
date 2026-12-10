"""E25. Chains under a stronger rule: no artist twice within three songs (two songs of one artist
must be at least three positions apart). The insertion sampler does not handle this rule; a chain
can, by rejecting moves that break it. For every pattern with 6 <= N <= 10, every pattern, some artist with >= 2
songs, and at least two valid words, check whether the transposition, insert-only and mixed chains
connect all valid words, and compute exact worst-start mixing times where the chain is irreducible
and there are at most 3000 valid words. Writes results/e25_distance3.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from chains import matrix, components, tmix  # noqa: E402
from data import ROOT  # noqa: E402

GAP = 3


def okw(w):
    last = {}
    for i, a in enumerate(w):
        if a in last and i - last[a] < GAP:
            return False
        last[a] = i
    return True


def words(counts):
    counts = list(counts); N = sum(counts); out = []; w = []

    def rec():
        if len(w) == N:
            out.append(tuple(w)); return
        for a in range(len(counts)):
            if counts[a] and a not in w[-(GAP - 1):]:
                counts[a] -= 1; w.append(a); rec(); w.pop(); counts[a] += 1
    rec()
    return out


def swap_n(w):
    N = len(w); r = []
    for i in range(N):
        for j in range(i + 1, N):
            if w[i] != w[j]:
                v = list(w); v[i], v[j] = v[j], v[i]; v = tuple(v)
                if okw(v):
                    r.append(v)
    return r


def ins_n(w):
    N = len(w); r = []
    for i in range(N):
        rest = w[:i] + w[i + 1:]
        for j in range(N):
            if j != i:
                v = rest[:j] + (w[i],) + rest[j:]
                if okw(v):
                    r.append(v)
    return r


def mix_n(w):
    return swap_n(w) + ins_n(w)


def parts(n, k=None):
    if k is None:
        k = n
    if n == 0:
        yield (); return
    for x in range(min(n, k), 0, -1):
        for p in parts(n - x, x):
            yield (x,) + p


rows = []
for N in range(6, 11):
    for c in parts(N):
        if c[0] < 2:
            continue
        S = words(c)
        if len(S) < 2:
            continue
        r = {"c": list(c), "N": N, "states": len(S)}
        for name, f in (("swap", swap_n), ("insert", ins_n), ("mix", mix_n)):
            cc, _ = components(S, f)
            r[name] = {"irreducible": cc == 1, "components": cc}
        if len(S) <= 3000:
            T = matrix(S, swap_n, N * (N - 1) // 2)
            I = matrix(S, ins_n, N * (N - 1))
            for name, P in (("swap", T), ("insert", I), ("mix", 0.5 * T + 0.5 * I)):
                if r[name]["irreducible"]:
                    r[name]["tmix"] = tmix(P)
        rows.append(r)
        print(c, len(S), {m: (r[m]["components"], r[m].get("tmix")) for m in ("swap", "insert", "mix")}, flush=True)
summ = {m: {"patterns": len(rows), "reducible": sum(not r[m]["irreducible"] for r in rows)} for m in ("swap", "insert", "mix")}
json.dump({"gap": GAP, "rows": rows, "summary": summ}, open(os.path.join(ROOT, "results", "e25_distance3.json"), "w"), indent=1)
print(json.dumps(summ)); print("E25 DONE")
