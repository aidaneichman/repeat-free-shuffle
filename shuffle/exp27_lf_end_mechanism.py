"""E27. Where does local fix's deficit at the ends come from? Exact computation on small patterns.

Same decomposition as E16, for local fix: pick a repeat uniformly, one of its two songs uniformly, and
swap it with a uniformly random position (possibly itself). Each final step w -> s is split
  (a) by the artist of the fixed repeat and whether the repeat touched an end;
  (b) for each end of s, by where its song came from: kept from w, the moved repeat song landed there,
      or another song was swapped in (into the place the moved repeat song left).
Writes results/e27_lf_end_mechanism.json."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import labels_from_counts, has_repeat
from data import ROOT

PAT = [(3, 2, 1), (3, 2, 2), (4, 3, 1), (4, 3, 2), (5, 3, 2), (4, 2, 1, 1), (3, 2, 2, 1)]   # as E16


def transitions(w, N):
    bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
    for i in bp:
        for m in (i, i + 1):
            for j in range(N):
                x = list(w); x[m], x[j] = x[j], x[m]
                src = list(range(N)); src[m], src[j] = src[j], src[m]
                yield 1.0 / (len(bp) * 2 * N), tuple(x), i, m, src


def analyse(c):
    W = sorted(set(itertools.permutations(labels_from_counts(c))))
    N = len(W[0]); idx = {w: a for a, w in enumerate(W)}
    good = [a for a, w in enumerate(W) if not has_repeat(w)]
    bad = [a for a, w in enumerate(W) if has_repeat(w)]
    bpos = {a: b for b, a in enumerate(bad)}
    Q = np.zeros((len(bad), len(bad))); steps = {}
    for a in bad:
        lst = []
        for p, x, i, m, src in transitions(W[a], N):
            b = idx[x]
            if b in bpos: Q[bpos[a], bpos[b]] += p
            else: lst.append((p, x, i, m, src))
        steps[a] = lst
    start = 1.0 / len(W)
    v = np.linalg.solve((np.eye(len(bad)) - Q).T, np.full(len(bad), start))
    e = lambda s: ((s[0] == 0) + (s[-1] == 0)) / 2
    ebar = sum(e(W[g]) for g in good) / len(good)
    q = {g: start for g in good}
    split_a = {}; K = ("kept", "moved_repeat_song_in", "other_song_in")
    split_b = dict.fromkeys(K, 0.0); mass = dict.fromkeys(K, 0.0); top = dict.fromkeys(K, 0.0)
    end_repeat = {"mass": 0.0, "moved_end_song": 0.0, "top_at_that_end_after": 0.0}
    for a in bad:
        w = W[a]
        for p, x, i, m, src in steps[a]:
            mm = v[bpos[a]] * p
            q[idx[x]] += mm
            art = "top" if w[i] == 0 else "other"
            touches = i == 0 or i + 1 == N - 1
            loc = "end" if touches else "interior"
            split_a[f"{art}|{loc}"] = split_a.get(f"{art}|{loc}", 0.0) + mm * (e(x) - ebar)
            if art == "top" and touches:
                endpos = 0 if i == 0 else N - 1
                end_repeat["mass"] += mm
                end_repeat["moved_end_song"] += mm * (m == endpos)
                end_repeat["top_at_that_end_after"] += mm * (x[endpos] == 0)
            for pos in (0, N - 1):
                sp = src[pos]
                k = "kept" if sp == pos else ("moved_repeat_song_in" if sp == m else "other_song_in")
                split_b[k] += mm * ((x[pos] == 0) - ebar) / 2
                mass[k] += mm / 2; top[k] += mm * (x[pos] == 0) / 2
    excess = sum(q[g] * e(W[g]) for g in good) - ebar
    er = end_repeat
    return {"c": list(c), "N": N, "fair_end_share": ebar, "lf_end_share": ebar + excess, "excess_end_share": excess,
            "excess_by_fixed_repeat": split_a, "excess_by_end_source": split_b, "end_slots_mass": mass,
            "top_rate_at_end_given": {k: (top[k] / mass[k] if mass[k] else None) for k in K},
            "top_end_repeat_fixed": {"mass": er["mass"],
                                     "share_moving_the_end_song": er["moved_end_song"] / er["mass"] if er["mass"] else None,
                                     "top_still_at_that_end": er["top_at_that_end_after"] / er["mass"] if er["mass"] else None}}


if __name__ == "__main__":
    out = {"patterns": [analyse(c) for c in PAT]}
    for r in out["patterns"]: print(json.dumps(r))
    json.dump(out, open(os.path.join(ROOT, "results", "e27_lf_end_mechanism.json"), "w"), indent=1)
    print("E27 DONE")
