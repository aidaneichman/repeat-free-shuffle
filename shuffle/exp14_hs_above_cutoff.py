"""E14. Does HS swap's bias grow where the anchor theorem says nothing?

Same playlist pool as E8 (LIMIT_SLICES=20 slices), feasible, N <= 150, top artist with >= 2 songs.
Bands of top share: 9-12%, 12-15%, 15-25%, 25-40% (the local lemma condition mostly fails above 9%).
The top band stops at 40%, as in E6: near 50% repair runs take very many steps.
PER playlists per band, drawn in a fixed shuffled order, keeping only those where the local lemma
condition FAILS (exp8 solver), so the theorem says nothing about them. For each: the exact fair chance
that the top artist opens (exact.p_first) and R runs of HS swap with the random rule. Excess = estimate - fair; its SE is the binomial SE of the estimate.
Per band: mean excess, SE of the mean (root sum of squared SEs over the band's playlists, divided by
their number), z, and the fraction of playlists with positive excess.
Runs per playlist: R, cut down for slow playlists so that the expected total number of repair steps
(from a 200-run pilot) is at most STEPS (default 3e7).
Writes results/e14_hs_above_cutoff.json.  Env: R (default 200000), PER (30), WORKERS (6)."""
import json, math, os, random, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import hs_swap, labels_from_counts, feasible  # noqa: E402
from exact import p_first  # noqa: E402
from exp8_lll_bound import solve_mu, bound_first  # noqa: E402

BANDS = [(0.09, 0.12, "9-12%"), (0.12, 0.15, "12-15%"), (0.15, 0.25, "15-25%"), (0.25, 0.40, "25-40%")]
CAP = 20000                                           # steps per run, as in E6; a capped run is dropped
PILOT = 200
STEPS = int(os.environ.get("STEPS", 3 * 10 ** 7))


def run(args):
    pid, c, R, seed = args
    rng = random.Random(seed)
    lab = labels_from_counts(c)
    # pilot of PILOT runs (own seed) fixes the number of runs: at most R, and at most STEPS repair steps
    # expected in total. This keeps the slowest playlists to a few minutes and stays deterministic.
    prng = random.Random(seed ^ 0x5EED)
    pst = 0
    for _ in range(PILOT):
        pst += hs_swap(lab, prng, "random", CAP)[1]
    R = max(1000, min(R, int(STEPS / max(pst / PILOT, 1))))
    hit = ok = steps = 0
    t0 = time.time()
    for _ in range(R):
        w, k = hs_swap(lab, rng, "random", CAP)
        if w is None:
            continue
        ok += 1
        steps += k
        hit += w[0] == 0
    return pid, hit, ok, steps, time.time() - t0, R


def main():
    R = int(os.environ.get("R", 200000))
    PER = int(os.environ.get("PER", 30))
    W = int(os.environ.get("WORKERS", 6))
    ONLY = os.environ.get("ONLY")                     # comma-separated pids, for timing
    os.environ.setdefault("LIMIT_SLICES", "20")
    from data import load_playlists, ROOT
    t0 = time.time()
    pool_by_band = {b[2]: [] for b in BANDS}
    seen = set()
    for pid, c, _ in load_playlists(min_len=2):
        N = sum(c)
        if N > 150 or not feasible(c) or c[0] < 2 or pid in seen:
            continue
        seen.add(pid)
        s = c[0] / N
        for lo, hi, name in BANDS:
            if lo < s <= hi:
                pool_by_band[name].append((pid, c))
    rng = random.Random(14)
    rows, scanned = {}, {}
    for name, grp in pool_by_band.items():
        grp.sort()
        rng.shuffle(grp)
        n_scan = n_hold = n_take = 0
        for pid, c in grp:                       # keep only playlists where the condition FAILS
            if n_take == PER:
                break
            n_scan += 1
            if solve_mu(c)[1] is not None:
                n_hold += 1
                continue
            n_take += 1
            rows[pid] = dict(pid=pid, band=name, N=sum(c), top=c[0], top_share=c[0] / sum(c), counts=list(c),
                             fair=float(p_first(c, 0)), criterion_holds=False)
        scanned[name] = {"scanned": n_scan, "condition_holds": n_hold}
    if ONLY:
        keep = {int(x) for x in ONLY.split(",")}
        rows = {k: v for k, v in rows.items() if k in keep}
    tasks = sorted([(pid, tuple(r["counts"]), R, (pid * 1000003 + 14) & 0xFFFFFFFF) for pid, r in rows.items()],
                   key=lambda t: -sum(t[1]))
    print(f"{len(tasks)} playlists, pool sizes " + str({k: len(v) for k, v in pool_by_band.items()}), flush=True)
    with Pool(W) as pool:
        for k, (pid, hit, ok, steps, sec, Rp) in enumerate(pool.imap_unordered(run, tasks), 1):
            r = rows[pid]
            P = hit / ok
            r.update(P_hs=P, se=math.sqrt(max(P * (1 - P), 1e-12) / ok), runs=ok, runs_planned=Rp, caps=Rp - ok,
                     mean_steps=steps / ok, seconds=sec)
            r["excess"] = P - r["fair"]
            print(f"{k}/{len(tasks)} pid {pid} N {r['N']} share {r['top_share']:.3f} "
                  f"excess {r['excess']:+.4f} se {r['se']:.4f} {sec:.0f}s total {time.time() - t0:.0f}s", flush=True)
    bands = {}
    for _, _, name in BANDS:
        rs = [r for r in rows.values() if r["band"] == name and "P_hs" in r]
        if not rs:
            continue
        n = len(rs)
        mean = sum(r["excess"] for r in rs) / n
        se = math.sqrt(sum(r["se"] ** 2 for r in rs)) / n
        bands[name] = {"playlists": n, "pool": len(pool_by_band[name]),
                       "mean_excess": mean, "se_mean": se, "z": mean / se,
                       "mean_rel_excess": sum(r["excess"] / r["fair"] for r in rs) / n,
                       "frac_positive": sum(r["excess"] > 0 for r in rs) / n,
                       "n_sig_pos_z2": sum(r["excess"] / r["se"] > 2 for r in rs),
                       "median_se": sorted(r["se"] for r in rs)[n // 2],
                       "mean_fair": sum(r["fair"] for r in rs) / n,
                       "scanned_before_reaching_PER": scanned[name]["scanned"],
                       "scanned_where_condition_holds": scanned[name]["condition_holds"],
                       "median_N": sorted(r["N"] for r in rs)[n // 2],
                       "caps": sum(r["caps"] for r in rs),
                       "min_runs": min(r["runs"] for r in rs), "n_reduced": sum(r["runs_planned"] < R for r in rs)}
    out = {"R": R, "per_band": PER, "slices": int(os.environ["LIMIT_SLICES"]), "rule": "hs_random",
           "bands": bands, "rows": sorted(rows.values(), key=lambda r: (r["band"], r["N"], r["pid"])),
           "runtime_s": time.time() - t0}
    if not ONLY:
        json.dump(out, open(os.path.join(ROOT, "results", "e14_hs_above_cutoff.json"), "w"), indent=1)
    print(json.dumps(bands, indent=1))


if __name__ == "__main__":
    main()
