"""E39. Implementation-level speedups of the exact methods (exact_fast.py), verified and timed.

Verification (stage V):
  V1 top-first rejection: exhaustive check on every feasible pattern with N <= 9 that the successful
     (order of others, gap set) pairs map one-to-one onto the repeat-free words; success probability
     D(0) / (orders of others * C(N-m+1, m)).
  V2 top-first rejection as implemented: chi-square against uniform, and mean tries against the exact value.
  V3 pruned tables: values, key order and D(0) equal exact.tables on every partition with N <= 20 and
     on large scaled patterns; identical draws under the same seed (exact.sample_word on the full table,
     exact.sample_word on the pruned table, FastSampler) on every feasible pattern with N <= 12.
  V4 hybrid: chi-square against uniform with a try limit that forces the table branch often.
Timing (stage T): the 2000 playlists of Table 2 (exp7/exp18 selection, seed 11), WORKERS processes.
"""
import os, sys, json, random, time, itertools, tracemalloc, platform, statistics
from collections import Counter
from fractions import Fraction
from math import comb
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact import tables, sample_word
from exact_fast import (tables_pruned, table_states, table_bytes, multinomial, FastSampler, TopFirst,
                        hybrid_draw, has_repeat, plain_try)
from shuf import p_no_repeat, feasible, labels_from_counts

WORKERS = 4
REP, K, TRIES = 20, 200, 10
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e39_exact_speed.json")


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k):
            yield (k,) + p


def multiset_perms(counts):
    """All distinct words with letter a used counts[a] times."""
    c = list(counts)
    N = sum(c)
    w = [0] * N

    def rec(pos):
        if pos == N:
            yield tuple(w)
            return
        for a in range(len(c)):
            if c[a]:
                c[a] -= 1
                w[pos] = a
                yield from rec(pos + 1)
                c[a] += 1
    yield from rec(0)


def chi2_uniform(samples, W):
    from scipy.stats import chi2
    C = Counter(samples)
    assert set(C) <= set(W), "sample outside the repeat-free words"
    e = len(samples) / len(W)
    x = sum((C.get(w, 0) - e) ** 2 / e for w in W)
    return {"words": len(W), "draws": len(samples), "chi2": x, "df": len(W) - 1,
            "p_value": float(chi2.sf(x, len(W) - 1)), "all_words_hit": len(C) == len(W)}


# ---------------- verification ----------------

def v1_bijection(maxN=9):
    npat = 0
    for N in range(1, maxN + 1):
        for c in partitions(N):
            if not feasible(c):
                continue
            tf = TopFirst(c)
            oc = [n for a, n in enumerate(c) if a != tf.top]
            olab = [a for a in range(len(c)) if a != tf.top]
            hits, pairs = Counter(), 0
            for ow in multiset_perms(oc):
                o = [olab[x] for x in ow]
                for gs in itertools.combinations(range(tf.ngaps), tf.m):
                    pairs += 1
                    word, prev = [], 0
                    for gp in gs:
                        word += o[prev:gp] + [tf.top]
                        prev = gp
                    word += o[prev:]
                    if not has_repeat(word):
                        hits[tuple(word)] += 1
            W = [w for w in multiset_perms(c) if not has_repeat(w)]
            D0 = tables(c)[-1].get(0, 0)
            num, den = tf.expected_tries(D0)
            assert pairs == multinomial(oc) * comb(tf.ngaps, tf.m)
            assert set(hits) == set(W) and all(v == 1 for v in hits.values()), c
            assert len(W) == D0 and num == pairs and den == len(W)
            npat += 1
    return {"feasible_patterns_checked": npat, "max_N": maxN,
            "claim": "successful (order, gap set) pairs are in bijection with repeat-free words; "
                     "pairs = orders(others)*C(N-m+1,m); successes = D(0)", "passed": True}


def v2_topfirst_chi2():
    out = []
    rng = random.Random(39001)
    for c, R in [((3, 2, 2, 1), 80000), ((4, 3, 2), 40000), ((3, 3, 1), 20000), ((4, 2, 2, 1, 1), 80000),
                 ((5, 4, 2), 40000), ((3, 3, 3), 20000)]:
        tf = TopFirst(c)
        W = [w for w in multiset_perms(c) if not has_repeat(w)]
        S, tries = [], 0
        for _ in range(R):
            w, t = tf.sample(rng)
            S.append(tuple(w)); tries += t
        num, den = tf.expected_tries(len(W))
        r = chi2_uniform(S, W)
        r.update(pattern=list(c), mean_tries=tries / R, exact_expected_tries=num / den,
                 plain_expected_tries=multinomial(c) / len(W))
        out.append(r)
    return out


def compare_tables(c):
    D, P = tables(c), tables_pruned(c)
    N, R = sum(c), sum(c)
    assert len(D) == len(P)
    for t in range(len(D)):
        if t > 0:
            R -= c[t - 1]
        assert all(D[t][j] == v for j, v in P[t].items())
        assert [j for j in D[t] if j in P[t]] == list(P[t])           # same order
        assert all(j > R for j in D[t] if j not in P[t])              # only j > R dropped
    assert D[-1].get(0, 0) == P[-1].get(0, 0)
    return D, P


def v3_pruned():
    npart = 0
    for N in range(1, 21):
        for c in partitions(N):
            compare_tables(c)
            npart += 1
    nsamp, draws = 0, 0
    for N in range(2, 13):
        for c in partitions(N):
            if not feasible(c):
                continue
            D, P = compare_tables(c)
            S = FastSampler(c, P)
            for s in range(30):
                a = sample_word(c, random.Random(s), D)
                b = sample_word(c, random.Random(s), P)
                f = S.draw(random.Random(s))
                assert a == b == f, (c, s)
                draws += 1
            nsamp += 1
    return {"partitions_N_le_20_tables_identical": npart, "feasible_patterns_N_le_12_draws_identical": nsamp,
            "draws_compared": draws, "passed": True}


def v3_large(bench):
    """Scaled versions of the three longest benchmark playlists, plus one N=1000 synthetic pattern."""
    big = sorted(bench, key=lambda x: -sum(x[1]))[:3]
    pats = []
    for pid, c in big:
        for f in (2, 4):
            cc = tuple(x * f for x in c)
            if not feasible(cc):
                cc = tuple(x * f for x in c[:1]) + tuple(x * f for x in c[1:]) + (1,)
            if feasible(cc):
                pats.append(("benchmark_longest_x%d" % f, cc))
    pats.append(("synthetic_N1000", tuple([200, 100, 75, 50, 40, 30, 25, 20, 15, 15, 10, 10] + [5] * 40 + [1] * 210)))
    out = []
    for name, c in pats:
        t = time.perf_counter(); D = tables(c); td = time.perf_counter() - t
        t = time.perf_counter(); P = tables_pruned(c); tp = time.perf_counter() - t
        compare_tables(c) if sum(c) <= 600 else None
        assert D[-1][0] == P[-1][0] and all(all(D[s][j] == v for j, v in P[s].items()) for s in range(len(D)))
        S = FastSampler(c, P)
        for s in range(5):
            assert sample_word(c, random.Random(s), D) == S.draw(random.Random(s))
        out.append({"name": name, "N": sum(c), "artists": len(c), "states_full": table_states(D),
                    "states_pruned": table_states(P), "build_s_full": td, "build_s_pruned": tp,
                    "draws_identical": 5, "count_digits": len(str(D[-1][0]))})
    return out


def v4_hybrid():
    out = []
    rng = random.Random(39004)
    for c, R, tries in [((4, 3, 2), 40000, 1), ((3, 3, 3), 20000, 10), ((3, 2, 2, 1), 80000, 1)]:
        W = [w for w in multiset_perms(c) if not has_repeat(w)]
        tf, S, samples, fb = TopFirst(c), None, [], 0
        for _ in range(R):
            w, S, used = hybrid_draw(c, rng, tf, S, tries)
            samples.append(tuple(w)); fb += used
        num, den = tf.expected_tries(len(W))
        r = chi2_uniform(samples, W)
        r.update(pattern=list(c), tries=tries, fallback_fraction=fb / R,
                 exact_fallback_probability=float((1 - Fraction(den, num)) ** tries))
        out.append(r)
    return out


# ---------------- timing ----------------

def med_time(f, reps=3):
    ts, r = [], None
    for _ in range(reps):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts), r


def peak_mem(f):
    tracemalloc.start()
    f()
    p = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return p


def task(args):
    pid, c = args
    N, m = sum(c), max(c)
    t_full, D = med_time(lambda: tables(c))
    t_prun, P = med_time(lambda: tables_pruned(c))
    assert D[-1][0] == P[-1][0] and all(all(D[s][j] == v for j, v in P[s].items()) for s in range(len(D)))
    mem_full, mem_prun = peak_mem(lambda: tables(c)), peak_mem(lambda: tables_pruned(c))
    D0 = D[-1][0]
    E_plain = Fraction(multinomial(c), D0)
    assert E_plain == 1 / p_no_repeat(c)
    tf = TopFirst(c)
    num, den = tf.expected_tries(D0)
    E_top = Fraction(num, den)
    assert E_plain / E_top == Fraction(comb(N, m), comb(N - m + 1, m))
    # time per try (exp18 method: K tries, mean)
    rng = random.Random(pid)
    lab = labels_from_counts(c)
    t = time.perf_counter()
    for _ in range(K):
        plain_try(lab, rng)
    t_plain_try = (time.perf_counter() - t) / K
    t = time.perf_counter()
    for _ in range(K):
        tf.try_once(rng)
    t_top_try = (time.perf_counter() - t) / K
    # draws: original vs cached, same seeds, identical outputs
    r1, r2 = random.Random(pid), random.Random(pid)
    t = time.perf_counter()
    A = [sample_word(c, r1, D) for _ in range(REP)]
    t_draw_orig = (time.perf_counter() - t) / REP
    A += [sample_word(c, r1, D) for _ in range(REP)]
    S = FastSampler(c, P)
    t = time.perf_counter()
    B = [S.draw(r2) for _ in range(REP)]
    t_draw_cold = (time.perf_counter() - t) / REP
    t = time.perf_counter()
    B += [S.draw(r2) for _ in range(REP)]
    t_draw_warm = (time.perf_counter() - t) / REP
    assert A == B
    cache_bytes = sum(sys.getsizeof(cu) + sum(sys.getsizeof(x) for x in cu) + sys.getsizeof(tr) + 64 * len(tr)
                      for cu, tr in S.cache.values())
    # hybrid timed directly
    rng = random.Random(pid + 10 ** 7)
    fb_new = fb_old = 0
    t = time.perf_counter()
    for _ in range(REP):
        w, _, used = hybrid_draw(c, rng, None, None, TRIES)     # TopFirst and table built from scratch
        fb_new += used
    t_hyb_new_first = (time.perf_counter() - t) / REP
    assert not has_repeat(w) and Counter(w) == Counter(lab)
    t = time.perf_counter()
    for _ in range(REP):
        w = None
        for _ in range(TRIES):
            w = plain_try(lab, rng)
            if w is not None:
                break
        if w is None:
            w = sample_word(c, rng, tables(c)); fb_old += 1
    t_hyb_old_first = (time.perf_counter() - t) / REP
    t = time.perf_counter()
    for _ in range(REP):
        w, _, _ = hybrid_draw(c, rng, tf, S, TRIES)
    t_hyb_new_later = (time.perf_counter() - t) / REP
    t = time.perf_counter()
    for _ in range(REP):
        w = None
        for _ in range(TRIES):
            w = plain_try(lab, rng)
            if w is not None:
                break
        if w is None:
            w = sample_word(c, rng, D)
    t_hyb_old_later = (time.perf_counter() - t) / REP
    p_top = 1 / E_top
    return {"pid": pid, "N": N, "artists": len(c), "top": m, "top_share": m / N,
            "states_full": table_states(D), "states_pruned": table_states(P),
            "bytes_full": table_bytes(D), "bytes_pruned": table_bytes(P),
            "peak_alloc_full": mem_full, "peak_alloc_pruned": mem_prun,
            "t_build_full": t_full, "t_build_pruned": t_prun,
            "E_plain": float(E_plain), "E_top": float(E_top),
            "t_plain_try": t_plain_try, "t_top_try": t_top_try,
            "t_draw_orig": t_draw_orig, "t_draw_cached_cold": t_draw_cold, "t_draw_cached_warm": t_draw_warm,
            "cache_entries": S.cache_entries(), "cache_bytes_approx": cache_bytes,
            "t_hybrid_new_first": t_hyb_new_first, "t_hybrid_old_first": t_hyb_old_first,
            "t_hybrid_new_later": t_hyb_new_later, "t_hybrid_old_later": t_hyb_old_later,
            "fallbacks_new": fb_new, "fallbacks_old": fb_old,
            "p_fallback_new_exact": float((1 - p_top) ** TRIES),
            "p_fallback_old_exact": float((1 - 1 / E_plain) ** TRIES)}


def q(x):
    import numpy as np
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def summarize(rows):
    import numpy as np
    A = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    ms = lambda x: {k: v * 1e3 for k, v in q(x).items()}
    conc = A["top_share"] >= 0.25
    rej = {}
    for name, mask in (("all", np.ones(len(rows), bool)), ("top_share_ge_quarter", conc)):
        rej[name] = {"playlists": int(mask.sum()),
                     "plain_expected_tries": q(A["E_plain"][mask]), "top_first_expected_tries": q(A["E_top"][mask]),
                     "plain_expected_ms": ms((A["E_plain"] * A["t_plain_try"])[mask]),
                     "top_first_expected_ms": ms((A["E_top"] * A["t_top_try"])[mask]),
                     "tries_ratio_plain_over_top": q((A["E_plain"] / A["E_top"])[mask]),
                     "plain_try_ms": ms(A["t_plain_try"][mask]), "top_first_try_ms": ms(A["t_top_try"][mask]),
                     "frac_top_first_expected_time_lower": float(((A["E_top"] * A["t_top_try"]) <
                                                                  (A["E_plain"] * A["t_plain_try"]))[mask].mean())}
    return {
        "rejection": rej,
        "tables": {"states_full": q(A["states_full"]), "states_pruned": q(A["states_pruned"]),
                   "states_retained_fraction": q(A["states_pruned"] / A["states_full"]),
                   "states_retained_fraction_overall": float(A["states_pruned"].sum() / A["states_full"].sum()),
                   "build_ms_full": ms(A["t_build_full"]), "build_ms_pruned": ms(A["t_build_pruned"]),
                   "build_speedup_full_over_pruned": q(A["t_build_full"] / A["t_build_pruned"]),
                   "table_kB_full": {k: v / 1e3 for k, v in q(A["bytes_full"]).items()},
                   "table_kB_pruned": {k: v / 1e3 for k, v in q(A["bytes_pruned"]).items()},
                   "peak_alloc_kB_full": {k: v / 1e3 for k, v in q(A["peak_alloc_full"]).items()},
                   "peak_alloc_kB_pruned": {k: v / 1e3 for k, v in q(A["peak_alloc_pruned"]).items()}},
        "draws": {"orig_avg_draw_ms": ms(A["t_draw_orig"]),
                  "cached_avg_draw_ms_first20_cold_cache": ms(A["t_draw_cached_cold"]),
                  "cached_avg_draw_ms_next20_warm_cache": ms(A["t_draw_cached_warm"]),
                  "speedup_orig_over_cached_cold": q(A["t_draw_orig"] / A["t_draw_cached_cold"]),
                  "speedup_orig_over_cached_warm": q(A["t_draw_orig"] / A["t_draw_cached_warm"]),
                  "cache_entries_after_40_draws": q(A["cache_entries"]),
                  "cache_kB_approx_after_40_draws": {k: v / 1e3 for k, v in q(A["cache_bytes_approx"]).items()}},
        "hybrid": {"new_first_draw_incl_build_ms": ms(A["t_hybrid_new_first"]),
                   "old_first_draw_incl_build_ms": ms(A["t_hybrid_old_first"]),
                   "new_later_draw_cached_table_ms": ms(A["t_hybrid_new_later"]),
                   "old_later_draw_cached_table_ms": ms(A["t_hybrid_old_later"]),
                   "mean_ms": {k: float(A[k].mean() * 1e3) for k in ("t_hybrid_new_first", "t_hybrid_old_first",
                                                                     "t_hybrid_new_later", "t_hybrid_old_later")},
                   "fallback_rate_new_measured": float(A["fallbacks_new"].sum() / (REP * len(rows))),
                   "fallback_rate_new_exact_mean": float(A["p_fallback_new_exact"].mean()),
                   "fallback_rate_old_measured": float(A["fallbacks_old"].sum() / (REP * len(rows))),
                   "fallback_rate_old_exact_mean": float(A["p_fallback_old_exact"].mean())},
    }


if __name__ == "__main__":
    from data import load_playlists
    t0 = time.time()
    res = {"workers": WORKERS, "rep": REP, "tries_per_try_timing": K, "hybrid_tries": TRIES,
           "machine": platform.machine(), "python": platform.python_version()}
    Pl = [(pid, c) for pid, c, _ in load_playlists(min_len=10) if feasible(c)]
    random.Random(11).shuffle(Pl)
    Pl = Pl[:2000]
    import csv
    e18 = [int(r["pid"]) for r in csv.DictReader(open(os.path.join(ROOT, "results", "e18_matched_benchmark.csv")))]
    res["same_playlists_as_e18"] = e18 == [p for p, _ in Pl]
    print("loaded", len(Pl), res["same_playlists_as_e18"], flush=True)

    V = {}
    V["v1_topfirst_bijection"] = v1_bijection(); print("V1", V["v1_topfirst_bijection"], flush=True)
    V["v2_topfirst_chi2"] = v2_topfirst_chi2(); print("V2 done", flush=True)
    V["v3_pruned_small"] = v3_pruned(); print("V3", V["v3_pruned_small"], flush=True)
    V["v3_pruned_large"] = v3_large(Pl); print("V3 large done", flush=True)
    V["v4_hybrid_chi2"] = v4_hybrid(); print("V4 done", flush=True)
    res["verification"] = V
    json.dump(res, open(OUT, "w"), indent=1)

    order = sorted(Pl, key=lambda x: -sum(x[1]))       # big ones first for load balance
    rows, t1 = [], time.time()
    with Pool(WORKERS) as pool:
        for k, r in enumerate(pool.imap_unordered(task, order, chunksize=1)):
            rows.append(r)
            if k % 250 == 0:
                print(k, "%.0fs" % (time.time() - t1), flush=True)
    rows.sort(key=lambda r: r["pid"])
    res["timing_note"] = ("all methods timed in the same worker process per playlist; %d worker processes "
                          "ran in parallel with other jobs on the machine" % WORKERS)
    res["summary"] = summarize(rows)
    res["per_playlist"] = rows
    res["elapsed_s"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))
    print("E39 DONE")
