"""E30. Is the repair bias confined to the ends? Same playlist selection as E6 (seed 7), first PER per
lambda band. For each playlist: exact sampler (RE draws), HS swap random rule and local fix (R runs,
cap 20,000, capped runs dropped). Records how often the top artist is at each position. Reports, per
band and method, mean excess over the exact sampler's rate (percentage points) at the ends (1 and N),
next to the ends (2 and N-1), and averaged over the middle third of positions. Exact-sampler rates are
themselves simulated, so the standard errors include its noise. Writes results/e30_position_profile.json
(or $OUT). Playlists on which more than 1% of E6 repair runs hit the 20,000-step cap are skipped (8
playlists; their capped runs make this experiment take hours). The reported run used R=20000."""
import os, sys, json, random, math, gc
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, hs_swap, local_fix, poisson_lambda, feasible
from exact import sample_word, tables

R = int(os.environ.get("R", 100000)); RE = int(os.environ.get("RE", 40000)); PER = int(os.environ.get("PER", 20))
CAP = 20000
STRATA = [(1, 3), (3, 8), (8, 1e9)]
METHODS = ["exact", "hs_random", "local_fix"]

def heavy_cap_playlists():
    import csv
    from data import ROOT
    bad = set()
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "e6_end_bias.csv"))):
        if r["method"] in ("hs_random", "hs_leftmost", "local_fix") and int(r["fails"]) > 0.01 * (int(r["runs"]) + int(r["fails"])):
            bad.add(int(r["pid"]))
    return bad

def run(args):
    pid, c, m, seed = args
    rng = random.Random(seed); lab = labels_from_counts(c); N = sum(c)
    D = tables(c) if m == "exact" else None
    cnt = [0] * N; n = 0
    for _ in range(RE if m == "exact" else R):
        if m == "exact": w = sample_word(c, rng, D)
        elif m == "hs_random": w, _ = hs_swap(lab, rng, "random", CAP)
        else: w, _ = local_fix(lab, rng, CAP)
        if w is None: continue
        n += 1
        for p, a in enumerate(w):
            if a == 0: cnt[p] += 1
    return pid, m, cnt, n

if __name__ == "__main__":
    from data import load_playlists, ROOT
    SKIP = heavy_cap_playlists()
    rng = random.Random(7)
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=15) if feasible(c) and sum(c) <= 150]
    gc.collect(); rng.shuffle(P)
    chosen = []
    for lo, hi in STRATA:
        pool = [(pid, c) for pid, c in P if pid not in SKIP and lo <= poisson_lambda(c) < hi and (len(c) == 1 or c[0] > c[1]) and c[0] <= 0.4 * sum(c)]
        chosen += [(pid, c, f"{lo}-{hi}") for pid, c in pool[:PER]]
    del P; gc.collect()
    tasks = [(pid, c, m, 3000 * pid + i) for pid, c, _ in chosen for i, m in enumerate(METHODS)]
    res = {}
    with Pool(int(os.environ.get("WORKERS", 11))) as pool:
        for k, (pid, m, cnt, n) in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            res[(pid, m)] = (cnt, n)
            with open(os.path.join(ROOT, "results", "e30_partial.jsonl"), "a") as fh: fh.write(json.dumps([pid, m, cnt, n]) + "\n")
            if k % 20 == 0: print(k, "/", len(tasks), flush=True)
    out = {}
    for s in sorted({s for *_, s in chosen}):
        for m in METHODS[1:]:
            vals = {"ends": [], "next": [], "middle": []}; var = {"ends": 0.0, "next": 0.0, "middle": 0.0}
            for pid, c, ss in chosen:
                if ss != s: continue
                ce, ne = res[(pid, "exact")]; cm, nm = res[(pid, m)]; N = sum(c)
                groups = {"ends": [0, N - 1], "next": [1, N - 2], "middle": list(range(N // 3, N - N // 3))}
                for g, ps in groups.items():
                    pm = sum(cm[p] for p in ps) / (len(ps) * nm); pe = sum(ce[p] for p in ps) / (len(ps) * ne)
                    vals[g].append(100 * (pm - pe))
                    var[g] += 1e4 * (pm * (1 - pm) / (len(ps) * nm) + pe * (1 - pe) / (len(ps) * ne))
            k = len(vals["ends"])
            out[f"{s}|{m}"] = {g: {"mean_excess_pts": sum(v) / k, "se_sim_pts": math.sqrt(var[g]) / k,
                                   "sd_between_playlists_pts": (sum((x - sum(v) / k) ** 2 for x in v) / (k - 1)) ** .5} for g, v in vals.items()}
            out[f"{s}|{m}"]["playlists"] = k
    json.dump(out, open(os.path.join(ROOT, "results", os.environ.get("OUT", "e30_position_profile.json")), "w"), indent=1)
    print(json.dumps(out, indent=1)); print("E30 DONE")
