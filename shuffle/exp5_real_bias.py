"""E5. Bias on real playlists. For playlists where rejection is affordable (P(no repeat) between 0.01
and 0.5), compare each method's output with the exactly uniform rejection sampler on two statistics a
fair repeat-free shuffle must get right:
  (a) the position of the first song by the playlist's biggest artist,
  (b) the gaps between consecutive songs by the biggest artist.
For each playlist and statistic: TV distance between the method's distribution and the rejection
distribution, minus the same TV between two independent rejection runs (the noise floor)."""
import os, sys, json, random, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import *
from data import load_playlists, ROOT
import numpy as np

random.seed(13)
RUNS = 3000
P = [x for x in load_playlists(min_len=15) if feasible(x[1])]
cand = [x for x in P if 0.01 <= float(p_no_repeat(x[1])) <= 0.5 and len(x[1]) >= 3]
chosen = random.sample(cand, min(120, len(cand)))
METHODS = {"spotify_2014": spotify_2014, "local_fix": lambda l: local_fix(l)[0],
           "hs_swap_random": lambda l: hs_swap(l)[0], "hs_swap_leftmost": lambda l: hs_swap(l, choose="left")[0],
           "metropolis_20N_from_hs": lambda l: metropolis(l, 20 * len(l))}


def stats(words, N):
    first = np.zeros(N); gaps = np.zeros(N)
    for w in words:
        pos = [i for i, a in enumerate(w) if a == 0]
        first[pos[0]] += 1
        for a, b in zip(pos, pos[1:]): gaps[b - a] += 1
    return first / first.sum(), gaps / max(gaps.sum(), 1)


def tv(a, b): return 0.5 * np.abs(a - b).sum()


rows = []
for k, (pid, c, arts) in enumerate(chosen):
    lab = labels_from_counts(c); N = len(lab)
    ref1 = stats([rejection(lab)[0] for _ in range(RUNS)], N)
    ref2 = stats([rejection(lab)[0] for _ in range(RUNS)], N)
    floor = (tv(ref1[0], ref2[0]), tv(ref1[1], ref2[1]))
    row = {"pid": pid, "N": N, "lambda": poisson_lambda(c), "p_exact": float(p_no_repeat(c)), "floor_first": floor[0], "floor_gap": floor[1]}
    for name, f in METHODS.items():
        s = stats([f(lab) if name != "spotify_2014" else f(lab) for _ in range(RUNS)], N)
        row[name + "_first"] = tv(s[0], ref1[0]); row[name + "_gap"] = tv(s[1], ref1[1])
    rows.append(row)
    print(k, pid, N, " ".join("%s=%.3f/%.3f" % (m, row[m + "_first"], row[m + "_gap"]) for m in METHODS), "floor %.3f/%.3f" % floor, flush=True)
with open(os.path.join(ROOT, "results", "e5_real_bias.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {"playlists": len(rows), "runs_per_method": RUNS}
for m in ["floor"] + list(METHODS):
    for s in ("first", "gap"):
        key = (m + "_" + s)
        v = np.array([r[key] for r in rows])
        summ[key + "_median"] = float(np.median(v))
for m in METHODS:
    for s in ("first", "gap"):
        exc = np.array([r[m + "_" + s] - r["floor_" + s] for r in rows])
        summ[m + "_" + s + "_frac_above_2x_floor"] = float(np.mean([r[m + "_" + s] > 2 * r["floor_" + s] for r in rows]))
json.dump(summ, open(os.path.join(ROOT, "results", "e5_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
