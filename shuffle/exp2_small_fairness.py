"""E2. Exact fairness on small artist patterns. Enumerate every repeat-free word, run each algorithm
R times, and report the total variation distance from uniform over repeat-free words (mass on words
with a repeat counts as off-target), the largest over-representation ratio, and the noise floor
(TV of R exactly uniform draws). Also records the most over-represented words for each method."""
import os, sys, json, random, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import *
from data import ROOT
import numpy as np

R = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
random.seed(7)
rng_np = np.random.default_rng(7)
PATTERNS = [(3, 2, 1), (2, 2, 2), (3, 1, 1, 1), (3, 2, 2), (3, 3, 1), (4, 2, 1), (2, 2, 2, 1), (4, 2, 1, 1),
            (3, 3, 2), (4, 3, 1), (2, 2, 2, 2), (3, 2, 1, 1, 1), (4, 3, 2), (5, 2, 2), (3, 3, 3), (4, 2, 2, 1),
            (5, 3, 2), (5, 4, 1), (4, 4, 2), (6, 3, 2), (4, 1, 1, 1, 1, 1, 1), (5, 2, 1, 1, 1)]
METHODS = {
    "rejection": lambda l: rejection(l)[0],
    "spotify_2014": spotify_2014,
    "local_fix": lambda l: local_fix(l)[0],
    "hs_swap_random": lambda l: hs_swap(l, choose="random")[0],
    "hs_swap_leftmost": lambda l: hs_swap(l, choose="left")[0],
    "metropolis_20N_from_hs": None,   # filled per pattern
}
results = []
for c in PATTERNS:
    lab = labels_from_counts(c)
    N = len(lab)
    valid = sorted({p for p in itertools.permutations(lab) if not has_repeat(p)})
    assert len(valid) == no_repeat_words(c)
    if len(valid) > 1500:
        print("skip", c, len(valid)); continue
    vi = {p: i for i, p in enumerate(valid)}
    u = rng_np.multinomial(R, np.ones(len(valid)) / len(valid)) / R
    floor = 0.5 * np.abs(u - 1 / len(valid)).sum()
    rec = {"counts": c, "N": N, "repeat_free_words": len(valid), "noise_floor_tv": float(floor), "methods": {}}
    for name, f in METHODS.items():
        if name.startswith("metropolis"):
            f = lambda l, N=N: metropolis(l, 20 * N)
        t = time.time()
        cnt = np.zeros(len(valid)); off = 0
        for _ in range(R):
            w = tuple(f(lab))
            i = vi.get(w)
            if i is None: off += 1
            else: cnt[i] += 1
        q = cnt / R
        tv = 0.5 * (np.abs(q - 1 / len(valid)).sum() + off / R)
        top = np.argsort(-q)[:3]
        rec["methods"][name] = {"tv": float(tv), "repeat_rate": off / R,
                                "max_ratio": float(q.max() * len(valid)), "min_ratio": float(q.min() * len(valid)),
                                "most_favored": [["".join("ABCDEFG"[x] for x in valid[k]), float(q[k] * len(valid))] for k in top],
                                "us_per_run": (time.time() - t) / R * 1e6}
    results.append(rec)
    print(c, len(valid), "floor %.3f" % floor, " ".join("%s=%.3f" % (k, v["tv"]) for k, v in rec["methods"].items()), flush=True)
json.dump(results, open(os.path.join(ROOT, "results", "e2_small_fairness.json"), "w"), indent=1)
