"""E38. Post-repair fixes for the end bias of HS swap (random rule) and local fix.

Every fix is a kernel that keeps the uniform distribution pi on repeat-free words stationary, applied to
the word the repair returns (see postfix.py):
  top      conditional redraw of the top artist's positions given the order of the other songs
  sweep    top redraw, then a redraw of every other artist once (systematic-scan Gibbs on artists)
  mixed_T  T steps of the mixed chain, T in {ceil(N/2), N, 2N, 5N}
  end16    16 end-targeted transposition proposals
  trans16  16 ordinary transposition proposals
Phases (PHASE env var, comma list; default all):
  checks  implementation checks: fast repairs equal shuf.py run for run; the gap enumeration of the
          redraw equals pi conditioned on the other songs (exact Fractions); the proposal kernels equal
          the chains.py kernels; every kernel fixes pi; chi-square of each sampled pipeline against its
          exact output distribution.
  exact   exact variation distance from uniform on the small patterns of Section 6.2.
  sim     end excess on the 100 lambda >= 8 playlists of Table 3 and on sweep B, m = 16, 20, 24.
  timing  time per shuffle, single process.
Results go to results/e38b_postfix_sim.json (each phase updates its own key)."""
import os, sys, json, random, time, math, zlib, gc, platform
from math import comb
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import chi2
from postfix import (fast_hs, fast_lf, redraw, sweep_rest, mixed_run, trans_run, end_run, mixed_T,
                     all_words, exact_repair_dist, K_redraw_enum, K_conditional_brute, to_dense,
                     mixed_kernel, trans_kernel, end_kernel, tv)
from shuf import labels_from_counts, hs_swap, local_fix, has_repeat, poisson_lambda, feasible

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e38b_postfix_sim.json")
WORKERS = int(os.environ.get("WORKERS", 6))
CAP = 20000
FIXES = ["none", "top", "sweep", "mixed_N/2", "mixed_N", "mixed_2N", "mixed_5N", "end16", "trans16"]
BASES = ["hs_random", "local_fix"]
PAT = [(2, 2, 1), (3, 2, 1), (2, 2, 2), (3, 1, 1, 1), (3, 2, 2), (3, 3, 1), (4, 2, 1), (2, 2, 2, 1), (4, 2, 1, 1),
       (3, 3, 2), (4, 3, 1), (5, 2, 2), (3, 2, 2, 1), (4, 3, 2), (3, 3, 3), (5, 4, 1), (4, 4, 2), (5, 3, 2)]


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    json.dump(d, open(OUT, "w"), indent=1)


def repair(base, lab, rng):
    return fast_hs(lab, rng, "random", CAP) if base == "hs_random" else fast_lf(lab, rng, CAP)


def all_fixes(w, counts, rng):
    """Apply every fix to the repaired word w. Returns {fix: word}. The mixed chain runs once to 5N and
    is read at each checkpoint, and the sweep continues from the top redraw; each output still has the
    exact law of its own fix (the estimates for different fixes are correlated, which is harmless)."""
    N = len(w)
    out = {"none": list(w)}
    top = redraw(w, 0, rng)
    out["top"] = top
    out["sweep"] = sweep_rest(top, list(range(len(counts))), rng, counts)
    Ts = mixed_T(N)
    names = dict(zip(Ts, ["mixed_N/2", "mixed_N", "mixed_2N", "mixed_5N"]))
    if len(set(Ts)) < 4:
        raise ValueError("N too small")

    def rec(t, x):
        out[names[t]] = list(x)
    mixed_run(list(w), rng, Ts, rec)
    out["end16"] = end_run(list(w), rng, 16)
    out["trans16"] = trans_run(list(w), rng, 16)
    return out


# ------------------------------------------------------------------------------------------- checks

def chisq(counts_obs, probs, n):
    """Pearson chi-square, merging cells with expected count < 5 into one."""
    exp_ = np.asarray(probs) * n
    obs = np.asarray(counts_obs, float)
    small = exp_ < 5
    e2 = list(exp_[~small]); o2 = list(obs[~small])
    if small.any():
        e2.append(exp_[small].sum()); o2.append(obs[small].sum())
    e2 = np.array(e2); o2 = np.array(o2)
    keep = e2 > 0
    assert obs[~(np.asarray(probs) > 0)].sum() == 0, "sampled an outcome of exact probability 0"
    stat = float(((o2[keep] - e2[keep]) ** 2 / e2[keep]).sum())
    df = int(keep.sum()) - 1
    return {"stat": stat, "df": df, "p": float(chi2.sf(stat, df))}


def exact_fix_dists(c, base, need_kernels=None):
    q, G = exact_repair_dist(c, base)
    n = len(G); N = sum(c)
    Ktop = to_dense(K_redraw_enum(G, 0), n)
    Ks = [Ktop] + [to_dense(K_redraw_enum(G, a), n) for a in range(1, len(c))]
    Ksweep = Ks[0]
    for K in Ks[1:]:
        Ksweep = Ksweep @ K
    P = mixed_kernel(G); S = trans_kernel(G); E = end_kernel(G)
    d = {"none": q, "top": q @ Ktop, "sweep": q @ Ksweep}
    for name, T in zip(["mixed_N/2", "mixed_N", "mixed_2N", "mixed_5N"], mixed_T(N)):
        d[name] = q @ np.linalg.matrix_power(P, T)
    d["end16"] = q @ np.linalg.matrix_power(E, 16)
    d["trans16"] = q @ np.linalg.matrix_power(S, 16)
    return d, G, {"top": Ktop, "sweep": Ksweep, "mixed": P, "trans": S, "end": E}


def chi_task(args):
    c, base, seed, n = args
    rng = random.Random(seed)
    lab = labels_from_counts(c)
    G = [w for w in all_words(c) if not has_repeat(w)]
    idx = {w: i for i, w in enumerate(G)}
    cnt = {f: np.zeros(len(G)) for f in FIXES}
    for _ in range(n):
        w, _s = repair(base, lab, rng)
        for f, x in all_fixes(w, c, rng).items():
            cnt[f][idx[tuple(x)]] += 1
    return c, base, {f: v.tolist() for f, v in cnt.items()}


def phase_checks():
    import chains
    res = {}
    # 1. fast repairs reproduce shuf.py exactly (same seeds -> same words and step counts)
    tests = [[3, 2, 2, 1], [5, 4, 1], [10] + [3] * 10 + [1] * 10, [30] + [3] * 15 + [1] * 25, [24] + [1] * 36,
             [12, 11, 10, 9, 8, 2, 1, 1]]
    same = tot = 0
    for c in tests:
        lab = labels_from_counts(c)
        for s in range(500):
            a = hs_swap(lab, random.Random(s), "random", CAP); b = fast_hs(lab, random.Random(s), "random", CAP)
            same += a == b; tot += 1
            a = local_fix(lab, random.Random(s), CAP); b = fast_lf(lab, random.Random(s), CAP)
            same += a == b; tot += 1
    res["fast_repairs_identical_runs"] = [same, tot]
    print("identical", same, tot, flush=True)
    # 2. exact kernel checks on every small pattern
    kern = {}
    for c in PAT:
        G = [w for w in all_words(c) if not has_repeat(w)]
        n = len(G); N = sum(c)
        r = {}
        eq = all(K_redraw_enum(G, a) == K_conditional_brute(G, a) for a in range(len(c)))
        r["redraw_enum_equals_pi_conditional_exact"] = eq
        from fractions import Fraction
        Kt = K_redraw_enum(G, 0)
        col = [sum((row.get(j, 0) for row in Kt), Fraction(0)) for j in range(n)]
        r["redraw_top_fixes_pi_exact"] = all(x == 1 for x in col)   # pi K = pi  <=>  column sums 1
        P = mixed_kernel(G); S = trans_kernel(G); E = end_kernel(G)
        P_ch = 0.5 * chains.matrix(G, chains.swap_nbrs, comb(N, 2)) + 0.5 * chains.matrix(G, chains.insert_nbrs, N * (N - 1))
        S_ch = chains.matrix(G, chains.swap_nbrs, comb(N, 2))
        r["mixed_kernel_vs_chains_maxdiff"] = float(np.abs(P - P_ch).max())
        r["trans_kernel_vs_chains_maxdiff"] = float(np.abs(S - S_ch).max())
        u = np.ones(n) / n
        r["stationarity_maxdiff"] = {k: float(np.abs(u @ M - u).max()) for k, M in (("mixed", P), ("trans", S), ("end", E))}
        r["end_kernel_symmetric_maxdiff"] = float(np.abs(E - E.T).max())
        kern[str(c)] = r
        print(c, r, flush=True)
    res["kernels"] = kern
    res["all_redraw_exact"] = all(v["redraw_enum_equals_pi_conditional_exact"] and v["redraw_top_fixes_pi_exact"] for v in kern.values())
    res["max_kernel_vs_chains_diff"] = max(max(v["mixed_kernel_vs_chains_maxdiff"], v["trans_kernel_vs_chains_maxdiff"]) for v in kern.values())
    res["max_stationarity_diff"] = max(max(v["stationarity_maxdiff"].values()) for v in kern.values())
    # 3. chi-square: sampled pipelines (fast repair + fix sampler) against exact composed distributions
    NCHI = int(os.environ.get("NCHI", 200000))
    pats = [(3, 2, 2, 1), (4, 3, 2), (3, 1, 1, 1)]
    tasks = []
    for c in pats:
        for b in BASES:
            for k in range(4):
                tasks.append((c, b, zlib.crc32(f"chi|{c}|{b}|{k}".encode()), NCHI // 4))
    acc = {}
    with Pool(WORKERS) as pool:
        for c, b, cnt in pool.imap_unordered(chi_task, tasks):
            a = acc.setdefault((c, b), {f: np.zeros(len(v)) for f, v in cnt.items()})
            for f, v in cnt.items():
                a[f] += np.array(v)
    chis = {}
    for c in pats:
        for b in BASES:
            d, G, _ = exact_fix_dists(c, b)
            Gs = [w for w in all_words(c) if not has_repeat(w)]
            assert Gs == G
            chis[f"{c}|{b}"] = {f: chisq(acc[(c, b)][f], d[f], NCHI) for f in FIXES}
            print(c, b, {f: round(v["p"], 3) for f, v in chis[f"{c}|{b}"].items()}, flush=True)
    res["chisq_n"] = NCHI
    res["chisq"] = chis
    ps = [v["p"] for x in chis.values() for v in x.values()]
    res["chisq_min_p"] = min(ps); res["chisq_count"] = len(ps)
    save("checks", res)


# ------------------------------------------------------------------------------------------- exact

def phase_exact():
    rows = []
    for c in PAT:
        row = {"c": list(c), "N": sum(c)}
        for b in BASES:
            d, G, K = exact_fix_dists(c, b)
            n = len(G)
            pf = np.array([w[0] == 0 for w in G], float); pl = np.array([w[-1] == 0 for w in G], float)
            fair = pf.mean()
            r = {}
            for f in FIXES:
                q = d[f]
                r[f] = {"tv": tv(q), "max_ratio": float(q.max() * n), "min_ratio": float(q.min() * n),
                        "end_excess_pts": float(100 * ((q @ pf + q @ pl) / 2 - fair)), "mass_err": float(abs(q.sum() - 1))}
            # identity: after the top redraw, TV from uniform = TV of the law of the non-top order
            key = [tuple(x for x in w if x != 0) for w in G]
            mu, pi = {}, {}
            for k, p in zip(key, d["none"]):
                mu[k] = mu.get(k, 0) + p; pi[k] = pi.get(k, 0) + 1 / n
            r["tv_nontop_order_marginal"] = 0.5 * sum(abs(mu[k] - pi[k]) for k in mu)
            row[b] = r
        row["states"] = n
        row["fair_p_first_top"] = float(fair)
        rows.append(row)
        print(c, n, {b: {f: round(row[b][f]["tv"], 4) for f in FIXES} for b in BASES}, flush=True)
    summ = {}
    for b in BASES:
        for f in FIXES:
            v = [r[b][f]["tv"] for r in rows if r["c"] != [2, 2, 1]]
            v17 = [r[b][f]["tv"] for r in rows]
            summ[f"{b}|{f}"] = {"tv_mean_17": float(np.mean(v)), "tv_max_17": float(np.max(v)), "tv_min_17": float(np.min(v)),
                                "tv_221": [r[b][f]["tv"] for r in rows if r["c"] == [2, 2, 1]][0],
                                "ratio_to_base_mean_17": float(np.mean([r[b][f]["tv"] / r[b]["none"]["tv"] for r in rows if r["c"] != [2, 2, 1]]))}
        summ[f"{b}|max_abs(tv_top - tv_nontop_marginal)"] = float(max(abs(r[b]["top"]["tv"] - r[b]["tv_nontop_order_marginal"]) for r in rows))
    save("exact", {"rows": rows, "summary": summ})


# ------------------------------------------------------------------------------------------- simulation

def sim_task(args):
    key, counts, base, seed, n = args
    rng = random.Random(seed)
    lab = labels_from_counts(counts)
    first = {f: 0 for f in FIXES}; last = {f: 0 for f in FIXES}
    ok = fails = 0
    for _ in range(n):
        w, _s = repair(base, lab, rng)
        if w is None:
            fails += 1; continue
        ok += 1
        for f, x in all_fixes(w, counts, rng).items():
            first[f] += x[0] == 0; last[f] += x[-1] == 0
    return key, base, first, last, ok, fails


def select_playlists():
    """Reproduce the lambda >= 8 band of exp6_end_bias.py (same filters, seed 7, same order)."""
    from data import load_playlists
    rng = random.Random(7)
    P = [(pid, c) for pid, c, _ in load_playlists(min_len=15) if feasible(c) and sum(c) <= 150]
    gc.collect()
    rng.shuffle(P)
    chosen = {}
    for lo, hi in [(1, 3), (3, 8), (8, 1e9)]:
        pool = [(pid, c) for pid, c in P if lo <= poisson_lambda(c) < hi and (len(c) == 1 or c[0] > c[1]) and c[0] <= 0.4 * sum(c)]
        chosen[(lo, hi)] = pool[:100]
    del P; gc.collect()
    return chosen[(8, 1e9)]


def phase_sim():
    import csv
    from exact import p_first
    sel = select_playlists()
    e6 = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "e6_end_bias.csv"))) if r["stratum"].startswith("8") and r["method"] == "hs_random"]
    e6p = {int(r["pid"]): (float(r["exact_p_first"]), int(r["N"]), int(r["top"])) for r in e6}
    match = sorted(p for p, _ in sel) == sorted(e6p)
    print("selection matches e6:", match, len(sel), flush=True)
    configs = [(("real", pid), list(c)) for pid, c in sel]
    for m in (16, 20, 24):
        configs.append((("B", f"m={m}"), [m] + [1] * (60 - m)))
    fair = {k: float(p_first(c, 0)) for k, c in configs}
    fair_vs_e6 = max(abs(fair[("real", p)] - e6p[p][0]) for p, _ in sel)
    R_REAL = int(os.environ.get("R_REAL", 40000)); R_B = int(os.environ.get("R_B", 100000)); CH = 5000
    tasks = []
    for k, c in configs:
        R = R_REAL if k[0] == "real" else R_B
        for b in BASES:
            for i in range(R // CH):
                tasks.append((k, c, b, zlib.crc32(f"e38|{k}|{b}|{i}".encode()), CH))
    # heavy first: longest playlists and HS first, for load balance
    tasks.sort(key=lambda t: (t[2] != "hs_random", -sum(t[1]) * poisson_lambda(t[1])))
    acc = {}
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, (k, b, f, l, ok, fails) in enumerate(pool.imap_unordered(sim_task, tasks, chunksize=1)):
            a = acc.setdefault((k, b), {"first": {x: 0 for x in FIXES}, "last": {x: 0 for x in FIXES}, "ok": 0, "fails": 0})
            for x in FIXES:
                a["first"][x] += f[x]; a["last"][x] += l[x]
            a["ok"] += ok; a["fails"] += fails
            if i % 50 == 0:
                print(i, "/", len(tasks), "%.0fs" % (time.time() - t0), flush=True)
    rows = []
    for k, c in configs:
        p0 = fair[k]
        row = {"set": k[0], "id": str(k[1]), "N": sum(c), "top": c[0], "lambda": poisson_lambda(c), "fair_p_first": p0}
        for b in BASES:
            a = acc[(k, b)]
            n = a["ok"]
            row[b] = {"runs": n, "capped": a["fails"], "se_pts": 100 * math.sqrt(p0 * (1 - p0) / (2 * n)) if n else None,
                      "excess_pts": {x: (100 * ((a["first"][x] + a["last"][x]) / (2 * n) - p0) if n else None) for x in FIXES},
                      "first_minus_last_pts": {x: (100 * (a["first"][x] - a["last"][x]) / n if n else None) for x in FIXES}}
        rows.append(row)
    summ = {}
    real = [r for r in rows if r["set"] == "real"]
    for b in BASES:
        use = [r for r in real if r[b]["runs"] > 0]
        for x in FIXES:
            ex = [r[b]["excess_pts"][x] for r in use]
            se = math.sqrt(sum(r[b]["se_pts"] ** 2 for r in use)) / len(use)
            summ[f"real|{b}|{x}"] = {"playlists": len(use), "mean_excess_pts": float(np.mean(ex)), "se_pts": se,
                                     "mean_abs_excess_pts": float(np.mean(np.abs(ex))), "frac_positive": float(np.mean(np.array(ex) > 0))}
        summ[f"real|{b}|runs_capped"] = int(sum(r[b]["capped"] for r in real))
        summ[f"real|{b}|playlists_with_capped"] = int(sum(r[b]["capped"] > 0 for r in real))
        summ[f"real|{b}|playlists_all_capped"] = int(sum(r[b]["runs"] == 0 for r in real))
    save("sim", {"R_real": R_REAL, "R_B": R_B, "cap": CAP, "selection_matches_e6": match, "playlists": len(sel),
                 "max_abs_fair_p_first_vs_e6": fair_vs_e6, "elapsed_s": time.time() - t0, "rows": rows, "summary": summ})


# ------------------------------------------------------------------------------------------- timing

def phase_timing():
    from exact import tables, sample_word
    d = json.load(open(OUT))
    rows_sim = d["sim"]["rows"]
    REP = int(os.environ.get("REP", 30))
    rows = []
    t0 = time.time()
    for r in rows_sim:
        if r["set"] == "real":
            c = None
        if r["set"] == "B":
            m = int(r["id"].split("=")[1]); c = [m] + [1] * (60 - m)
        rows.append((r, c))
    sel = None
    if any(c is None for _, c in rows):
        sel = dict((str(pid), list(c)) for pid, c in select_playlists())
    out = []
    for r, c in rows:
        if c is None:
            c = sel[r["id"]]
        lab = labels_from_counts(c); N = len(lab)
        rng = random.Random(zlib.crc32(f"time|{r['id']}".encode()))
        row = {"set": r["set"], "id": r["id"], "N": N}
        D = tables(c)
        t = time.perf_counter()
        for _ in range(REP):
            sample_word(c, rng, D)
        row["exact_draw_us"] = 1e6 * (time.perf_counter() - t) / REP
        for name, fn in (("hs_paper_impl", lambda: hs_swap(lab, rng, "random", CAP)), ("lf_paper_impl", lambda: local_fix(lab, rng, CAP)),
                         ("hs_random", lambda: fast_hs(lab, rng, "random", CAP)), ("local_fix", lambda: fast_lf(lab, rng, CAP))):
            t = time.perf_counter(); outs = []
            for _ in range(REP):
                outs.append(fn()[0])
            row[name + "_us"] = 1e6 * (time.perf_counter() - t) / REP
            row[name + "_capped"] = sum(o is None for o in outs)
            if name == "hs_random":
                pool_ = [o for o in outs if o is not None]
        if not pool_:
            pool_ = [sample_word(c, rng, D) for _ in range(REP)]      # fixes cost the same on any repeat-free word
            row["fix_inputs_from_exact"] = True
        order = list(range(len(c)))
        Ts = mixed_T(N)
        fx = {"top": lambda w: redraw(w, 0, rng),
              "sweep": lambda w: sweep_rest(redraw(w, 0, rng), order, rng, c),
              "mixed_N/2": lambda w: mixed_run(list(w), rng, [Ts[0]], lambda t, x: None),
              "mixed_N": lambda w: mixed_run(list(w), rng, [Ts[1]], lambda t, x: None),
              "mixed_2N": lambda w: mixed_run(list(w), rng, [Ts[2]], lambda t, x: None),
              "mixed_5N": lambda w: mixed_run(list(w), rng, [Ts[3]], lambda t, x: None),
              "end16": lambda w: end_run(list(w), rng, 16), "trans16": lambda w: trans_run(list(w), rng, 16)}
        k = len(pool_); reps = max(1, (3 * REP) // k)
        for f, fn in fx.items():
            t = time.perf_counter()
            for _ in range(reps):
                for w in pool_:
                    fn(w)
            row["fix_" + f + "_us"] = 1e6 * (time.perf_counter() - t) / (reps * k)
        out.append(row)
    def med(set_, key):
        v = [x[key] for x in out if x["set"] == set_]
        return {"median": float(np.median(v)), "mean": float(np.mean(v))}
    summ = {}
    keys = ["exact_draw_us", "hs_paper_impl_us", "lf_paper_impl_us", "hs_random_us", "local_fix_us"] + ["fix_" + f + "_us" for f in FIXES[1:]]
    for s in ("real", "B"):
        summ[s] = {k: med(s, k) for k in keys}
    save("timing", {"rep": REP, "machine": platform.machine(), "python": platform.python_version(),
                    "note": "single process; two other jobs were running on the machine", "elapsed_s": time.time() - t0,
                    "rows": out, "summary": summ})


def phase_report():
    """Fairness per microsecond on the lambda >= 8 playlists: points of |mean excess| removed per
    median microsecond added, and the same for the per-playlist mean |excess|."""
    d = json.load(open(OUT))
    S = d["sim"]["summary"]; T = d["timing"]["summary"]["real"]; X = d["exact"]["summary"]
    rep = {}
    for b in BASES:
        base_ex = S[f"real|{b}|none"]
        for f in FIXES[1:]:
            ex = S[f"real|{b}|{f}"]
            us = T["fix_" + f + "_us"]["median"]
            rep[f"{b}|{f}"] = {"mean_excess_pts": ex["mean_excess_pts"], "mean_abs_excess_pts": ex["mean_abs_excess_pts"],
                               "fix_median_us": us,
                               "removed_mean_excess_pts_per_us": (abs(base_ex["mean_excess_pts"]) - abs(ex["mean_excess_pts"])) / us,
                               "removed_mean_abs_excess_pts_per_us": (base_ex["mean_abs_excess_pts"] - ex["mean_abs_excess_pts"]) / us,
                               "small_pattern_tv_mean_17": X[f"{b}|{f}"]["tv_mean_17"],
                               "removed_tv_per_us_on_real_timing": (X[f"{b}|none"]["tv_mean_17"] - X[f"{b}|{f}"]["tv_mean_17"]) / us}
    save("fairness_per_us", rep)


if __name__ == "__main__":
    phases = os.environ.get("PHASE", "checks,exact,sim,timing,report").split(",")
    for p in phases:
        t = time.time()
        {"checks": phase_checks, "exact": phase_exact, "sim": phase_sim, "timing": phase_timing, "report": phase_report}[p]()
        print("PHASE", p, "done %.0fs" % (time.time() - t), flush=True)
