"""E2b. Exact output distributions of the repair methods on small patterns (no sampling noise).
Each repair method is a Markov chain on artist words that stops at the first repeat-free word. Starting
from a uniform shuffle, solve the absorbing chain exactly to get the output distribution. Report total
variation (TV) from uniform over repeat-free words, the largest/smallest probability ratio, and
P(first song is by the biggest artist) against the exact uniform value.
Spotify's 2014 method is not a repair chain, so it is sampled (R draws): report its repeat rate and,
separately, TV from uniform given no repeat, next to the TV of R exact-uniform draws (the noise floor)."""
import os, sys, json, itertools, random
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import labels_from_counts, has_repeat, spotify_2014
from exact import sample_word, tables
from data import ROOT

PAT = [(3, 2, 1), (2, 2, 2), (3, 1, 1, 1), (3, 2, 2), (3, 3, 1), (4, 2, 1), (2, 2, 2, 1), (4, 2, 1, 1), (3, 3, 2),
       (4, 3, 1), (5, 2, 2), (3, 2, 2, 1), (4, 3, 2), (3, 3, 3), (5, 4, 1), (4, 4, 2), (5, 3, 2)]
R = int(os.environ.get("R", 400000))


def all_words(c):
    return sorted(set(itertools.permutations(labels_from_counts(c))))


def exact_dist(c, method):
    W = all_words(c); idx = {w: i for i, w in enumerate(W)}; n = len(W); N = len(W[0])
    T = np.zeros((n, n))
    for w in W:
        a = idx[w]
        bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
        if not bp:
            T[a, a] = 1; continue
        choices = [bp[0]] if method == "hs_leftmost" else bp
        pc = 1 / len(choices)
        for i in choices:
            if method in ("hs_random", "hs_leftmost"):     # swap i with uniform j, then i+1 with uniform k != i
                for j in range(N):
                    for k in range(N):
                        if k == i:
                            continue
                        x = list(w); x[i], x[j] = x[j], x[i]; x[i + 1], x[k] = x[k], x[i + 1]
                        T[a, idx[tuple(x)]] += pc / (N * (N - 1))
            else:                                           # local fix: one of the two songs, uniform j
                for e in (0, 1):
                    for j in range(N):
                        x = list(w); x[i + e], x[j] = x[j], x[i + e]
                        T[a, idx[tuple(x)]] += pc / (2 * N)
    good = [i for i, w in enumerate(W) if not has_repeat(w)]
    bad = [i for i, w in enumerate(W) if has_repeat(w)]
    # uniform song shuffle = uniform over artist words (each word has prod n_a! song orders)
    start = np.ones(n) / n
    B = np.linalg.solve(np.eye(len(bad)) - T[np.ix_(bad, bad)], T[np.ix_(bad, good)])
    q = start[good] + start[bad] @ B
    return q, [W[g] for g in good]


def tv_counts(C, G, R):
    u = 1 / len(G)
    return 0.5 * sum(abs(C.get(w, 0) / R - u) for w in G)


out = []
rng = random.Random(2026)
for c in PAT:
    row = {"c": list(c)}
    G = None
    for m in ("hs_random", "hs_leftmost", "local_fix"):
        q, G = exact_dist(c, m)
        u = 1 / len(G)
        row[m] = {"tv": float(0.5 * np.abs(q - u).sum()), "max_ratio": float(q.max() / u), "min_ratio": float(q.min() / u),
                  "p_first_top": float(sum(p for p, w in zip(q, G) if w[0] == 0)),
                  "p_last_top": float(sum(p for p, w in zip(q, G) if w[-1] == 0))}
    row["states"] = len(G)
    row["uniform_p_first_top"] = sum(w[0] == 0 for w in G) / len(G)
    lab = labels_from_counts(c)
    sp = [tuple(spotify_2014(lab, rng)) for _ in range(R)]
    ok = [w for w in sp if not has_repeat(w)]
    D = tables(c)
    ex = Counter(tuple(sample_word(c, rng, D)) for _ in range(len(ok)))
    row["spotify"] = {"repeat_rate": 1 - len(ok) / R, "tv_given_no_repeat": tv_counts(Counter(ok), G, len(ok)),
                      "p_first_top": sum(w[0] == 0 for w in sp) / R,
                      "noise_floor_tv": tv_counts(ex, G, len(ok)), "samples_no_repeat": len(ok)}
    out.append(row)
    print(c, len(G), "unif_first=%.3f" % row["uniform_p_first_top"],
          " ".join("%s tv=%.4f first=%.3f" % (m, row[m]["tv"], row[m]["p_first_top"]) for m in ("hs_random", "hs_leftmost", "local_fix")),
          "| spotify rep=%.3f tv|ok=%.3f floor=%.3f" % (row["spotify"]["repeat_rate"], row["spotify"]["tv_given_no_repeat"], row["spotify"]["noise_floor_tv"]), flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "e2b_exact_bias.json"), "w"), indent=1)
print("E2b DONE")
