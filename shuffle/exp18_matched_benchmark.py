"""E18. Matched cost benchmark: every method on the same playlists, same machine, one process.
Same 2000 feasible playlists as E7 (seed 11). Per playlist:
  table build time; mean time per exact draw after the table (20 draws); table size in bytes;
  HS swap (random rule) and local fix: 20 runs each, mean time and steps, cap 200000 steps;
  rejection: exact expected tries 1/P(no repeat) times the measured time of one shuffle plus check.
Run single-threaded so timings are not affected by other workers."""
import os, sys, json, csv, random, time, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, hs_swap, local_fix, feasible, p_no_repeat, has_repeat
from exact import tables, sample_word
from data import load_playlists, ROOT
import numpy as np

M, REP, CAP = int(os.environ.get("M", 2000)), 20, 200000


def size_of_table(D):
    return sum(sys.getsizeof(d) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in d.items()) for d in D)


def task(pid, c):
    rng = random.Random(pid)
    t = time.perf_counter(); D = tables(c); t_tab = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(REP):
        w = sample_word(c, rng, D)
    t_samp = (time.perf_counter() - t) / REP
    assert not has_repeat(w)
    lab = labels_from_counts(c)
    out = {}
    for name, fn in (("hs", lambda: hs_swap(lab, rng, "random", CAP)), ("lf", lambda: local_fix(lab, rng, CAP))):
        t = time.perf_counter(); steps = caps = 0
        for _ in range(REP):
            ww, s = fn(); steps += s; caps += ww is None
        out[name] = ((time.perf_counter() - t) / REP, steps / REP, caps)
    w = list(lab); K = 200
    t = time.perf_counter()
    for _ in range(K):
        rng.shuffle(w); has_repeat(w)
    t_one = (time.perf_counter() - t) / K
    p = float(p_no_repeat(c))
    return [pid, sum(c), t_tab, t_samp, size_of_table(D), *out["hs"], *out["lf"], t_one, 1 / p]


if __name__ == "__main__":
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=10) if feasible(c)]
    random.Random(11).shuffle(P)
    P = P[:M]
    rows, t0 = [], time.time()
    for k, (pid, c) in enumerate(P):
        rows.append(task(pid, c))
        if k % 200 == 0: print(k, "%.0fs" % (time.time() - t0), flush=True)
    hdr = ["pid", "N", "t_table", "t_draw", "table_bytes", "t_hs", "hs_steps", "hs_caps", "t_lf", "lf_steps",
           "lf_caps", "t_one_shuffle", "rejection_expected_tries"]
    with open(os.path.join(ROOT, "results", "e18_matched_benchmark.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([hdr] + rows)
    A = {h: np.array([r[i] for r in rows], float) for i, h in enumerate(hdr)}
    q = lambda x: [float(np.percentile(x, s)) for s in (50, 90, 99)] + [float(x.max())]
    S = {"machine": platform.machine(), "processor": os.popen("sysctl -n machdep.cpu.brand_string").read().strip(),
         "python": platform.python_version(), "playlists": len(rows), "median_N": float(np.median(A["N"])),
         "max_N": float(A["N"].max()), "q50_90_99_max": {
             "first_shuffle_s": q(A["t_table"] + A["t_draw"]), "table_s": q(A["t_table"]), "draw_s": q(A["t_draw"]),
             "table_kB": q(A["table_bytes"] / 1000), "hs_s": q(A["t_hs"]), "hs_steps": q(A["hs_steps"]),
             "lf_s": q(A["t_lf"]), "lf_steps": q(A["lf_steps"]),
             "rejection_expected_s": q(A["t_one_shuffle"] * A["rejection_expected_tries"]),
             "rejection_expected_tries": q(A["rejection_expected_tries"])},
         "hs_runs_capped": int(A["hs_caps"].sum()), "lf_runs_capped": int(A["lf_caps"].sum()),
         "playlists_hs_capped": int((A["hs_caps"] > 0).sum()), "playlists_lf_capped": int((A["lf_caps"] > 0).sum()),
         "runs_per_method": REP * len(rows), "elapsed_s": time.time() - t0}
    json.dump(S, open(os.path.join(ROOT, "results", "e18_summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))
