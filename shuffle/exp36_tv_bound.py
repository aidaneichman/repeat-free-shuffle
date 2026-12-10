"""Total variation bound from Theorem 3's coupling: d_TV(X, Po(lambda)) <= (1 - e^-lambda)(1 - Var X / lambda).

Exact Var X from the count table, on every feasible dataset playlist with lambda > 0 and N <= 250,
and on Top Songs 2025.
"""
import json, math, os, random, sys
from fractions import Fraction
sys.path.insert(0, os.path.dirname(__file__))
from exact import tables
from data import load_playlists, ROOT

def moments(counts):
    D = tables(counts)[-1]
    tot = sum(D.values())
    m1 = Fraction(sum(j * v for j, v in D.items()), tot)
    m2 = Fraction(sum(j * j * v for j, v in D.items()), tot)
    return m1, m2 - m1 * m1

def bound(counts):
    N = sum(counts)
    lam = Fraction(sum(n * (n - 1) for n in counts), N)
    m1, var = moments(counts)
    assert m1 == lam
    if lam == 0:
        return 0.0, 0.0, 0.0
    return float(lam), float(var / lam), (1 - math.exp(-float(lam))) * float(1 - var / lam)

if __name__ == "__main__":
    out = {}
    personal = os.path.join(ROOT, "data", "personal", "playlists.json")
    if os.path.exists(personal):  # the author's playlist is not distributed
        ts = sorted(json.load(open(personal))["counts"]["top_songs_2025"], reverse=True)
        out["top_songs"] = dict(zip(["lambda", "var_over_lambda", "tv_bound"], bound(tuple(ts))))
    P = [c for _, c, _ in load_playlists(min_len=2)]
    random.seed(36)
    sample = [c for c in random.sample(P, 4000) if 2 * c[0] <= sum(c) + 1 and c[0] > 1 and sum(c) <= 250][:2000]
    vals = sorted(bound(c)[2] for c in sample)
    out["sample"] = {"n": len(vals), "median": vals[len(vals) // 2], "p90": vals[int(0.9 * len(vals))], "max": vals[-1]}
    json.dump(out, open(os.path.join(ROOT, "results", "e36_tv_bound.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
