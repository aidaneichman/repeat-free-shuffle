"""E9: the running example. Every method on three playlists from the author's Spotify account
(data/personal/playlists.json), plus the chain numbers for (10,9,1) from E3b.
Writes results/e9_personal.json. Deterministic seeds."""
import json, math, random, statistics, time, sys, os
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from exact import tables, sample_word, p_first
from shuf import labels_from_counts, has_repeat, local_fix, hs_swap, spotify_2014, fisher_yates

ROOT = os.path.dirname(HERE)
P = json.load(open(os.path.join(ROOT, "data/personal/playlists.json")))
R = int(os.environ.get("E9_R", 200000))
out = {"R": R, "playlists": {}}

def multinom(c):
    t = math.factorial(sum(c))
    for n in c: t //= math.factorial(n)
    return t

for name, c in P["counts"].items():
    c = sorted(c, reverse=True); N = sum(c); lab = labels_from_counts(c)
    lam = sum(n * (n - 1) for n in c) / N
    t0 = time.perf_counter(); D = tables(c); t_tab = time.perf_counter() - t0
    pn = Fraction(D[-1].get(0, 0), multinom(c))
    pf = p_first(c, 0)
    rng = random.Random(9000 + len(name))
    ts = []
    for _ in range(200):
        t0 = time.perf_counter(); sample_word(c, rng, D); ts.append(time.perf_counter() - t0)
    rec = {"N": N, "artists": len(c), "top": c[0], "second": c[1], "lambda": lam,
           "p_norep": float(pn), "e_minus_lambda": math.exp(-lam), "p_repeat": 1 - float(pn),
           "expected_rejection_tries": float(1 / pn),
           "p_top_first_uniform_perm": c[0] / N, "p_top_first_fair": float(pf),
           "table_ms": 1000 * t_tab, "sample_ms_median": 1000 * statistics.median(ts)}
    top = lab[0] if False else max(set(lab), key=lab.count)
    for m in ("hs_random", "local_fix", "spotify_2014"):
        rng = random.Random(9100 + 7 * len(name) + len(m))
        first = 0; steps = []; reps = 0; t0 = time.perf_counter()
        for _ in range(R):
            if m == "hs_random": w, s = hs_swap(lab, rng, "random")
            elif m == "local_fix": w, s = local_fix(lab, rng)
            else: w, s = spotify_2014(lab, rng), None
            if s is not None: steps.append(s)
            if has_repeat(w): reps += 1
            first += (w[0] == top)
        dt = time.perf_counter() - t0
        p = first / R; se = math.sqrt(p * (1 - p) / R)
        r = {"p_top_first": p, "se": se, "z_vs_fair": (p - float(pf)) / se, "repeat_rate": reps / R,
             "ms_per_shuffle": 1000 * dt / R}
        if steps:
            steps.sort(); r["steps_median"] = steps[len(steps)//2]; r["steps_p99"] = steps[int(.99*len(steps))]; r["steps_max"] = steps[-1]
        rec[m] = r
    out["playlists"][name] = rec
    print(name, json.dumps(rec)[:400], flush=True)

F = json.load(open(os.path.join(ROOT, "results/e3b_chains.json")))["families"]["k,k-1,1"]
out["duo_plus_one"] = [x for x in F if x["c"] == [10, 9, 1]] + [x for x in F if x["c"] == [9, 8, 1]]
out["note"] = "(10,9,1) = Noah Kahan 10, Olivia Dean 9 (all-time) plus one song by a third artist; tmix is exact tau(1/4) from E3b."
json.dump(out, open(os.path.join(ROOT, "results/e9_personal.json"), "w"), indent=1)
print("E9 DONE")
