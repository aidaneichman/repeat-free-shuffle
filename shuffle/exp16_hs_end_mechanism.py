"""E16. Where does HS swap's end bias come from? Exact computation on small patterns.

HS swap (random rule) is an absorbing chain on artist words. With v(w) the expected number of visits to
bad word w from a uniform start and P(w, s) the one-step probability, the output is
    q(s) = start(s) + sum_w v(w) P(w, s).
Let e(s) = (1[s_1 = top] + 1[s_N = top]) / 2 be the top artist's end share and ebar its fair mean over
repeat-free words. The start is uniform, so the excess end share is
    q.e - ebar = sum_w sum_s v(w) P(w, s) (e(s) - ebar).
Every term is one final step w -> s. We split the terms by
  (a) the artist of the repeat that was fixed (top / other) and whether it touched an end;
  (b) for each end of s separately, where its song came from in the final step: kept from w, one of
      the two songs of the fixed repeat moved in, or another song moved in.
Linear algebra in float64; (3,2,1) is cross-checked in exact rationals.
Writes results/e16_hs_end_mechanism.json."""
import os, sys, json, itertools
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import labels_from_counts, has_repeat
from data import ROOT

PAT = [(3, 2, 1), (3, 2, 2), (4, 3, 1), (4, 3, 2), (5, 3, 2), (4, 2, 1, 1), (3, 2, 2, 1)]   # top artist strictly largest, not forced to open


def transitions(w, N):
    """Yield (prob, new word, chosen repeat i, moved positions) for one HS step, random rule."""
    bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
    for i in bp:
        for j in range(N):
            for k in range(N):
                if k == i:
                    continue
                x = list(w); x[i], x[j] = x[j], x[i]; x[i + 1], x[k] = x[k], x[i + 1]
                src = list(range(N)); src[i], src[j] = src[j], src[i]; src[i + 1], src[k] = src[k], src[i + 1]
                yield len(bp) * N * (N - 1), tuple(x), i, src


def solve_frac(A, b):
    """Gaussian elimination in exact rationals."""
    n = len(A); M = [row[:] + [b[r]] for r, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fct = M[r][col]
                M[r] = [x - fct * y for x, y in zip(M[r], M[col])]
    return [M[r][n] for r in range(n)]


def analyse(c, exact=False):
    W = sorted(set(itertools.permutations(labels_from_counts(c))))
    N = len(W[0]); idx = {w: a for a, w in enumerate(W)}
    good = [a for a, w in enumerate(W) if not has_repeat(w)]
    bad = [a for a, w in enumerate(W) if has_repeat(w)]
    bpos = {a: b for b, a in enumerate(bad)}
    nb = len(bad)
    one = Fraction(1) if exact else 1.0
    if exact:
        Q = [[Fraction(0)] * nb for _ in range(nb)]
    else:
        Q = np.zeros((nb, nb))
    steps = {}
    for a in bad:
        w = W[a]
        lst = []
        for den, x, i, moved in transitions(w, N):  # moved = source position of each slot
            p = Fraction(1, den) if exact else 1.0 / den
            b = idx[x]
            if b in bpos:
                Q[bpos[a]][bpos[b]] += p
            else:
                lst.append((p, x, i, moved))
        steps[a] = lst
    start = one / len(W) if exact else 1.0 / len(W)
    if exact:
        v = solve_frac([[(1 if r == cc else 0) - Q[cc][r] for cc in range(nb)] for r in range(nb)], [start] * nb)
    else:
        v = np.linalg.solve((np.eye(nb) - Q).T, np.full(nb, start))
    e = lambda s: ((s[0] == 0) + (s[-1] == 0)) * one / 2
    ebar = sum(e(W[g]) for g in good) / len(good)
    q = {g: start for g in good}
    split_a = {}
    KEYS = ("kept", "repeat_song_moved_in", "other_song_moved_in")
    split_b = {k: 0 * one for k in KEYS}
    n_moved = {k: 0 * one for k in KEYS}
    top_moved = {k: 0 * one for k in KEYS}
    for a in bad:
        w = W[a]
        for p, x, i, moved in steps[a]:
            m = v[bpos[a]] * p
            q[idx[x]] += m
            art = "top" if w[i] == 0 else "other"
            loc = "end" if (i == 0 or i + 1 == N - 1) else "interior"
            split_a[(art, loc)] = split_a.get((art, loc), 0 * one) + m * (e(x) - ebar)
            for pos in (0, N - 1):
                sp = moved[pos]
                key = "kept" if sp == pos else ("repeat_song_moved_in" if sp in (i, i + 1) else "other_song_moved_in")
                split_b[key] += m * ((x[pos] == 0) - ebar) / 2
                n_moved[key] += m / 2
                top_moved[key] += m * (x[pos] == 0) / 2
    excess = sum(q[g] * e(W[g]) for g in good) - ebar
    f = float
    res = {"c": list(c), "N": N, "words": len(W), "repeat_free": len(good),
           "fair_end_share": f(ebar), "hs_end_share": f(ebar + excess), "excess_end_share": f(excess),
           "p_start_bad": f(len(bad) * start),
           "excess_by_fixed_repeat": {f"{k[0]}|{k[1]}": f(val) for k, val in sorted(split_a.items())},
           "excess_by_end_source": {k: f(val) for k, val in split_b.items()},
           "end_slots_mass": {k: f(val) for k, val in n_moved.items()},
           "top_rate_at_end_given": {k: f(top_moved[k] / n_moved[k]) if n_moved[k] else None for k in n_moved},
           "tv": f(sum(abs(q[g] - one / len(good)) for g in good) / 2)}
    return res


if __name__ == "__main__":
    out = {"patterns": []}
    for c in PAT:
        r = analyse(c)
        out["patterns"].append(r)
        print(json.dumps(r), flush=True)
    rx = analyse((3, 2, 1), exact=True)
    rf = out["patterns"][0]
    out["exact_check_321_abs_diff"] = abs(rx["excess_end_share"] - rf["excess_end_share"])
    assert out["exact_check_321_abs_diff"] < 1e-12
    json.dump(out, open(os.path.join(ROOT, "results", "e16_hs_end_mechanism.json"), "w"), indent=1)
    print("E16 DONE")
