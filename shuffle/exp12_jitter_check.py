"""E12: Spotify 2014 with jitter never has fewer expected repeats than the no-jitter formula.

For each count pattern and each jitter level (0, +-10% and +-45% of the artist's gap) this runs
shuf.spotify_2014 DRAWS times with a fixed seed and records the mean number of repeats (adjacent equal
letters) and its standard error, next to the exact no-jitter value
    E[R] = sum_a (n_a - 1) prod_{b != a} (1 - n_b/n_a)_+ .
Writes results/e12_jitter_check.json.
"""
import json
import math
import os
import random
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from shuf import spotify_2014, labels_from_counts  # noqa: E402

ROOT = os.path.dirname(HERE)
DRAWS = 400000
JITTERS = [0.0, 0.10, 0.45]
PATTERNS = [(2, 1, 1), (3, 2, 1), (2, 2, 2), (4, 3, 2, 1), (3, 3, 2, 1), (5, 3, 3, 1), (6, 4, 2, 2, 1)]


def formula(c):
    tot = 0.0
    for a, na in enumerate(c):
        pr = 1.0
        for b, nb in enumerate(c):
            if b != a:
                pr *= max(0.0, 1 - nb / na)
        tot += (na - 1) * pr
    return tot


def run(job):
    pi, ji = job
    c, jit = PATTERNS[pi], JITTERS[ji]
    rng = random.Random(12000 + 10 * pi + ji)
    lab = labels_from_counts(c)
    s = s2 = 0
    for _ in range(DRAWS):
        w = spotify_2014(lab, rng, jitter=jit)
        r = sum(w[i] == w[i + 1] for i in range(len(w) - 1))
        s += r
        s2 += r * r
    mean = s / DRAWS
    se = math.sqrt(max(s2 / DRAWS - mean ** 2, 0) / DRAWS)
    return pi, ji, mean, se


if __name__ == "__main__":
    jobs = [(p, j) for p in range(len(PATTERNS)) for j in range(len(JITTERS))]
    with Pool(int(os.environ.get("WORKERS", 6))) as pool:
        res = pool.map(run, jobs)
    rows = []
    for pi, ji, mean, se in sorted(res):
        f = formula(PATTERNS[pi])
        rows.append({"c": list(PATTERNS[pi]), "jitter": JITTERS[ji], "mean_repeats": mean, "se": se,
                     "formula_no_jitter": f, "z_vs_formula": (mean - f) / se if se > 0 else 0.0})
    zero = [r for r in rows if r["jitter"] == 0]
    jit = [r for r in rows if r["jitter"] > 0]
    out = {"draws": DRAWS, "jitters": JITTERS, "patterns": [list(p) for p in PATTERNS],
           "tied_patterns": [list(p) for p in PATTERNS if p[0] == p[1]],
           "rows": rows,
           "max_abs_z_no_jitter": max(abs(r["z_vs_formula"]) for r in zero),
           "min_z_with_jitter": min(r["z_vs_formula"] for r in jit),
           "jitter_never_below_formula": all(r["mean_repeats"] >= r["formula_no_jitter"] - 3 * r["se"] for r in jit)}
    json.dump(out, open(os.path.join(ROOT, "results", "e12_jitter_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
