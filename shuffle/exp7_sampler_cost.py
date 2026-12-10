"""E7. Cost of exact fair shuffling on real playlists.
For a random sample of feasible playlists: time to build the insertion tables (once per playlist),
time per exact shuffle after that, and, for comparison, time per HS-swap repair and the expected number
of rejection tries 1/P(no repeat)."""
import os, sys, json, csv, random, time, gc
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, hs_swap, feasible, p_no_repeat, poisson_lambda, has_repeat
from exact import tables, sample_word

M = int(os.environ.get("M", 2000))
REP = 20


def task(args):
    pid, c = args
    rng = random.Random(pid)
    t = time.perf_counter(); D = tables(c); t_tab = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(REP):
        w = sample_word(c, rng, D)
    t_samp = (time.perf_counter() - t) / REP
    assert not has_repeat(w)
    lab = labels_from_counts(c)
    t = time.perf_counter(); steps = 0
    for _ in range(REP):
        ww, s = hs_swap(lab, rng, "random", 200000); steps += s
    t_hs = (time.perf_counter() - t) / REP
    p = float(p_no_repeat(c))
    return pid, sum(c), len(c), c[0], poisson_lambda(c), p, t_tab, t_samp, t_hs, steps / REP


if __name__ == "__main__":
    from data import load_playlists, ROOT
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=10) if feasible(c)]
    random.Random(11).shuffle(P)
    P = P[:M]; gc.collect()
    with Pool(int(os.environ.get("WORKERS", 15))) as pool:
        rows = pool.map(task, P, chunksize=4)
    with open(os.path.join(ROOT, "results", "e7_sampler_cost.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["pid", "N", "artists", "top", "lambda", "p_no_repeat", "t_tables", "t_sample", "t_hs", "hs_steps"])
        wr.writerows(rows)
    import numpy as np
    A = np.array([r[1:] for r in rows], float)
    N, art, top, lam, p, tt, ts, th, hs = A.T
    q = lambda x: [float(np.quantile(x, v)) for v in (0.5, 0.9, 0.99)] + [float(x.max())]
    summ = {"playlists": len(rows), "median_N": float(np.median(N)),
            "t_tables_s_q50_90_99_max": q(tt), "t_sample_s_q50_90_99_max": q(ts), "t_hs_s_q50_90_99_max": q(th),
            "frac_exact_first_shuffle_under_10ms": float(((tt + ts) < 0.01).mean()),
            "frac_rejection_tries_over_20": float((p < 0.05).mean()),
            "largest_N": float(N.max()), "t_tables_at_largest_N": float(tt[N.argmax()])}
    json.dump(summ, open(os.path.join(ROOT, "results", "e7_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("E7 DONE")
