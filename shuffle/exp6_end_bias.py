"""E6. Do repair methods put the biggest artist at the ends too often on real playlists?
Small exact cases (E2b) show HS swap favours the top artist in the first slot. Here: 300 feasible
playlists stratified by lambda (1-3, 3-8, >8). For each, the exact uniform P(first song is by the top
artist) comes from the insertion tables (exact.p_first). Each method runs R times; we record whether
the top artist is first and whether it is last. Uniform is reversal-symmetric, so the end share
(first + last)/2 has the same exact target. Excess = method share - exact share, pooled with a standard
error per stratum."""
import os, sys, json, csv, random, time, gc, math
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, hs_swap, local_fix, spotify_2014, poisson_lambda, feasible
from exact import p_first, sample_word, tables
from chains import valid_swap

R = int(os.environ.get("R", 100000))
PER = int(os.environ.get("PER", 100))
CAP = 20000
STRATA = [(1, 3), (3, 8), (8, 1e9)]
METHODS = ["hs_random", "hs_leftmost", "local_fix", "spotify_2014", "exact"]
F = int(os.environ.get("F", 2000))          # outputs per task on which fragility is computed (O(N^2) each)


def fragility(w):
    """Number of swaps of two different-artist songs that would create a repeat. Exact small cases show
    the repair methods favour orders with high fragility (they are reachable from more bad orders)."""
    N, bad = len(w), 0
    for i in range(N):
        for j in range(i + 1, N):
            if w[i] != w[j] and not valid_swap(w, i, j):
                bad += 1
    return bad


def run_task(args):
    pid, counts, method, seed = args
    rng = random.Random(seed)
    lab = labels_from_counts(counts)          # artist 0 = top artist
    first = last = fails = 0
    fs = fq = nf = 0
    D = tables(counts) if method == "exact" else None
    t0 = time.time()
    runs = F if method == "exact" else R      # exact target is known; exact runs only give the fragility reference
    for _ in range(runs):
        if method == "hs_random":
            w, _s = hs_swap(lab, rng, "random", CAP)
        elif method == "hs_leftmost":
            w, _s = hs_swap(lab, rng, "leftmost", CAP)
        elif method == "local_fix":
            w, _s = local_fix(lab, rng, CAP)
        elif method == "spotify_2014":
            w = spotify_2014(lab, rng)
        else:
            w = sample_word(counts, rng, D)
        if w is None:
            fails += 1; continue
        first += w[0] == 0
        last += w[-1] == 0
        if nf < F and method != "spotify_2014":
            fr = fragility(w); fs += fr; fq += fr * fr; nf += 1
    return pid, method, first, last, runs - fails, fails, time.time() - t0, fs, fq, nf


if __name__ == "__main__":
    from data import load_playlists, ROOT
    rng = random.Random(7)
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=15) if feasible(c) and sum(c) <= 150]
    gc.collect()
    rng.shuffle(P)
    chosen = []
    for lo, hi in STRATA:
        # top artist strictly largest so "top artist" is well defined; skip near-tight playlists (HS cap)
        pool = [(pid, c) for pid, c in P if lo <= poisson_lambda(c) < hi and (len(c) == 1 or c[0] > c[1]) and c[0] <= 0.4 * sum(c)]
        chosen += [(pid, c, (lo, hi)) for pid, c in pool[:PER]]
    del P; gc.collect()
    exact = {pid: float(p_first(c, 0)) for pid, c, _ in chosen}
    tasks = [(pid, c, m, 1000 * pid + METHODS.index(m)) for pid, c, _ in chosen for m in METHODS]
    rows = []
    with Pool(int(os.environ.get("WORKERS", 15))) as pool:
        for k, r in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1)):
            rows.append(r)
            if k % 50 == 0:
                print(k, "/", len(tasks), flush=True)
    meta = {pid: (c, s) for pid, c, s in chosen}
    out = os.path.join(ROOT, "results", "e6_end_bias.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["pid", "N", "artists", "top", "lambda", "stratum", "method", "exact_p_first", "first", "last", "runs", "fails",
                     "seconds", "frag_sum", "frag_sumsq", "frag_n"])
        for pid, m, f, l, n, fails, dt, fs, fq, nf in rows:
            c, s = meta[pid]
            wr.writerow([pid, sum(c), len(c), c[0], poisson_lambda(c), f"{s[0]}-{s[1]}", m, exact[pid], f, l, n, fails, round(dt, 1), fs, fq, nf])
    by = {(r[0], r[1]): r for r in rows}
    summ = {}
    for s in STRATA:
        for m in METHODS:
            ex, var, pos, k, ds = [], 0.0, 0, 0, []
            for pid, c, ss in chosen:
                if ss != s or (pid, m) not in by:
                    continue
                _, _, f, l, n, fails, dt, fs, fq, nf = by[(pid, m)]
                if n == 0:
                    continue
                p0 = exact[pid]
                share = (f + l) / (2 * n)
                ex.append(share - p0)
                var += p0 * (1 - p0) / (2 * n)     # binomial variance of the end share (approx.)
                pos += share > p0; k += 1
                e = by.get((pid, "exact"))
                if m not in ("exact", "spotify_2014") and e and nf and e[9]:
                    me, ve = e[7] / e[9], e[8] / e[9] - (e[7] / e[9]) ** 2
                    if ve > 0:
                        ds.append((fs / nf - me) / math.sqrt(ve))   # fragility shift in SD units of the exact sampler
            if k:
                mean = sum(ex) / k
                se = math.sqrt(var) / k
                d = {}
                if ds:
                    md = sum(ds) / len(ds)
                    d = {"fragility_shift_sd_mean": md, "fragility_shift_frac_positive": sum(x > 0 for x in ds) / len(ds),
                         "fragility_shift_sd_q10_q90": [sorted(ds)[len(ds) // 10], sorted(ds)[(9 * len(ds)) // 10]]}
                summ[f"{s[0]}-{s[1]}|{m}"] = {"playlists": k, "mean_excess_end_share": mean, "se": se, "z": mean / se if se else None,
                                              "frac_positive": pos / k, "mean_exact_p_first": sum(exact[pid] for pid, c, ss in chosen if ss == s) / k, **d}
    json.dump(summ, open(os.path.join(ROOT, "results", "e6_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("E6 DONE")
