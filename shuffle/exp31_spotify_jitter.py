"""E31. How much does the Spotify 2014 row of Table 2 depend on our 10% jitter? Same 300 playlists as E6
(seed 7, 100 per lambda band). Runs shuf.spotify_2014 R times per playlist at jitter 0, 0.1 and 0.25 of
the gap, plus a variant with 10% jitter for multi-song artists and none for one-song artists. Excess =
end share minus exact fair first-position chance, in points, as in E6. Writes results/e31_spotify_jitter.json."""
import os, sys, json, random, gc
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, spotify_2014, poisson_lambda, feasible
from exact import p_first

R = int(os.environ.get("R", 100000)); PER = 100
STRATA = [(1, 3), (3, 8), (8, 1e9)]
VARIANTS = ["j0", "j0.1", "j0.25", "j0.1_no_single"]

def spot(lab, rng, v, by):
    if v != "j0.1_no_single": return spotify_2014(lab, rng, float(v[1:]))
    keyed = []
    for a, n in by.items():
        gap = 1.0 / n; off = rng.random() * gap; j = 0.1 if n > 1 else 0.0
        for i in range(n): keyed.append((off + i * gap + rng.uniform(-j * gap, j * gap), a))
    keyed.sort(); return [a for _, a in keyed]

def run(args):
    pid, c, v, seed = args
    rng = random.Random(seed); lab = labels_from_counts(c)
    by = {}
    for a in lab: by[a] = by.get(a, 0) + 1
    f = l = rep = 0
    for _ in range(R):
        w = spot(lab, rng, v, by); f += w[0] == 0; l += w[-1] == 0
        rep += any(w[i] == w[i + 1] for i in range(len(w) - 1))
    return pid, v, (f + l) / (2 * R), rep / R

if __name__ == "__main__":
    from data import load_playlists, ROOT
    rng = random.Random(7)
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=15) if feasible(c) and sum(c) <= 150]
    gc.collect(); rng.shuffle(P)
    chosen = []
    for lo, hi in STRATA:
        pool = [(pid, c) for pid, c in P if lo <= poisson_lambda(c) < hi and (len(c) == 1 or c[0] > c[1]) and c[0] <= 0.4 * sum(c)]
        chosen += [(pid, c, f"{lo}-{hi}") for pid, c in pool[:PER]]
    del P; gc.collect()
    exact = {pid: float(p_first(c, 0)) for pid, c, _ in chosen}
    tasks = [(pid, c, v, 5000 * pid + i) for pid, c, _ in chosen for i, v in enumerate(VARIANTS)]
    res = {}
    with Pool(int(os.environ.get("WORKERS", 11))) as pool:
        for pid, v, share, rep in pool.imap_unordered(run, tasks, chunksize=4): res[(pid, v)] = (share, rep)
    out = {}
    for s in sorted({s for *_, s in chosen}):
        for v in VARIANTS:
            ex = [100 * (res[(pid, v)][0] - exact[pid]) for pid, c, ss in chosen if ss == s]
            rp = [res[(pid, v)][1] for pid, c, ss in chosen if ss == s]
            out[f"{s}|{v}"] = {"mean_excess_pts": sum(ex) / len(ex), "frac_below_fair": sum(x < 0 for x in ex) / len(ex), "mean_repeat_rate": sum(rp) / len(rp)}
    json.dump(out, open(os.path.join(ROOT, "results", "e31_spotify_jitter.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)); print("E31 DONE")
