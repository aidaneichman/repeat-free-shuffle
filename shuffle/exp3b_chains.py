"""E3b. Exact mixing times of three chains on repeat-free words: swap (Metropolis transpositions),
insert (move one song to another position), and a 50-50 mix. Also the (k,k-1,1) family against the
proved lower bound (k-1)^2 C(2k,2)/8, plus the (k,k,1) and (k,k-2,2) families, and reducibility."""
import os, sys, json
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from chains import words, nb, insert_nbrs, matrix, tmix, components
from data import ROOT

PAT = [(3, 2, 1), (2, 2, 2), (3, 2, 2), (3, 3, 1), (4, 2, 1), (4, 2, 1, 1), (3, 3, 2), (4, 3, 1), (2, 2, 2, 2),
       (4, 3, 2), (5, 2, 2), (3, 3, 3), (5, 3, 2), (5, 4, 1), (4, 4, 2), (6, 3, 2), (5, 2, 1, 1, 1), (3, 2, 2, 1),
       (2, 2), (3, 3), (4, 4), (1, 1, 1, 1)]
FAM = [("k,k-1,1", lambda k: (k, k - 1, 1), range(3, 11)),
       ("k,k,1", lambda k: (k, k, 1), range(3, 8)),
       ("k,k-2,2", lambda k: (k, k - 2, 2), range(4, 8))]


def mix_nbrs(w):
    return nb(w) + insert_nbrs(w)


def run(c, maxstates=2500):
    S = words(c); N = sum(c); n = len(S)
    if n > maxstates or n < 2:
        return None
    T = matrix(S, nb, N * (N - 1) // 2)
    I = matrix(S, insert_nbrs, N * (N - 1))
    M = 0.5 * T + 0.5 * I
    r = {"c": list(c), "N": N, "states": n}
    for name, P, f in (("swap", T, nb), ("insert", I, insert_nbrs), ("mix", M, mix_nbrs)):
        cc, _ = components(S, f)
        lazy = 0.5 * np.eye(n) + 0.5 * P
        r[name] = {"irreducible": cc == 1, "components": cc,
                   "tmix": tmix(P) if cc == 1 else None, "tmix_lazy": tmix(lazy) if cc == 1 else None}
    return r


out = {"patterns": [], "families": {}}
for c in PAT:
    r = run(c)
    if r:
        out["patterns"].append(r)
        print(c, r["states"], " ".join(f"{m}={r[m]['tmix']}" + ("" if r[m]["irreducible"] else f"(reducible,{r[m]['components']})") for m in ("swap", "insert", "mix")), flush=True)
for name, f, ks in FAM:
    rows = []
    for k in ks:
        r = run(f(k), maxstates=4000)
        if not r:
            continue
        if name == "k,k-1,1":
            r["lower_bound"] = (k - 1) ** 2 * comb(2 * k, 2) / 8
        rows.append(r)
        print(name, k, r["states"], "swap", r["swap"]["tmix"], "insert", r["insert"]["tmix"], "mix", r["mix"]["tmix"], "LB", r.get("lower_bound"), flush=True)
    out["families"][name] = rows
json.dump(out, open(os.path.join(ROOT, "results", "e3b_chains.json"), "w"), indent=1)
print("E3b DONE")
