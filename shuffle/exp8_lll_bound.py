"""E8. Test the anchor theorem on real playlists.

Harris, Iliopoulos and Kolmogorov (ToC 21(5), 2025), Thm 4.2 with Prop 4.3(3): for the Search
Algorithm under ANY flaw-selection rule, if x satisfies the asymmetric criterion
    w(f) <= x(f) prod_{g in Gamma(f)} (1 - x(g))       for all flaws f,
then P_alg(E) <= mu(E) prod_{f in Gamma-check(E)} 1 / (1 - x(f)).

Our setting (HIK Section 6, permutation atoms pi_x = y, flaws built from stable pairs of atoms):
  * Omega = uniform permutations of the N songs; mu(E) is the unconditioned probability.
  * flaw f = (i, s, t): positions i, i+1 hold distinct songs s, t of one artist. It is the AND of the
    atoms pi_i = s and pi_{i+1} = t. The atom oracle is regenerating, so w(f) = mu(f) = 1/(N(N-1)).
  * f ~ g iff some atom of f and some atom of g share a position with different songs, or share a song
    at different positions. Two flaws that overlap in one identical atom, e.g. (i, s, t) and
    (i+1, t, u), are NOT dependent ("hik" relation). The coarser relation of Harris and Srinivasan
    treats any shared position or song as dependent ("hs" relation).
  * The composite oracle of HIK is the same Markov kernel as Swap(pi; i, i+1) in shuf.hs_swap
    (checked exhaustively for N = 5), so hs_swap with any `choose` rule is covered. local_fix resamples
    only one song of the pair; it is a different oracle and the theorem says nothing about it.
  * E_s = "song s is at position 1". Gamma-check(E_s) = flaws at positions (1, 2) of any artist, plus
    flaws containing song s anywhere. (The song that lands in position 1 after Swap(pi; i, i+1) is
    always one of the two songs of the resampled flaw, or the flaw already used position 1.)
  * E = "a song by the top artist is first" = disjoint union of E_s over the top artist's n_0 songs.
    Bound used: B(E) = sum_s B(E_s) = n_0 * B(E_s) (union bound; all E_s have the same bound).

Substitute mu_f = x(f) / (1 - x(f)). The criterion becomes mu_f >= p prod_{g in Gamma(f) + f}(1 + mu_g),
and the bound becomes mu(E) prod_{Gamma-check(E)} (1 + mu_f). The map is monotone, so iterating from 0
converges iff some x satisfies the criterion, and the limit is the smallest valid x, which gives the
smallest bound Prop 4.3(3) allows. By symmetry mu_f depends only on (artist, position).

Outputs results/e8_lll_bound.csv and results/e8_summary.json.
Env: R (runs per method, default 20000), WORKERS (default 4), LIMIT_SLICES (default 20), K (60).
"""
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import hs_swap, local_fix, labels_from_counts, feasible, poisson_lambda, p_no_repeat  # noqa: E402
from exact import p_first  # noqa: E402

METHODS = ("hs_random", "hs_left", "local_fix")


# ---------- the bound ----------

def solve_mu(counts, rel="hik", tol=1e-13, max_iter=200000, blow=1.0):
    """Smallest fixed point mu[a, i] (a over artists with >= 2 songs, i over positions 0..N-2).
    Returns (arts, mu) or (arts, None) if the criterion cannot be met."""
    N = sum(counts)
    arts = [a for a, n in enumerate(counts) if n >= 2]
    if not arts:
        return arts, np.zeros((0, N - 1))
    n = np.array([counts[a] for a in arts], dtype=float)[:, None]
    c = n * (n - 1)                                  # ordered same-artist pairs at one position
    d = c - (n - 2) * (n - 3)                        # pairs that contain song s or song t
    compat = (n - 2) if rel == "hik" else 0 * n      # pairs (t, u) at i+1 sharing atom pi_{i+1} = t
    p = 1.0 / (N * (N - 1))
    mu = np.zeros((len(arts), N - 1))
    for _ in range(max_iter):
        L = np.log1p(mu)
        Lpad = np.pad(L, ((0, 0), (1, 1)))
        near = Lpad[:, :-2] + Lpad[:, 1:-1] + Lpad[:, 2:]      # positions j with |j - i| <= 1
        near_all = (c * near).sum(axis=0)[None, :]             # over all artists b
        far_own = L.sum(axis=1, keepdims=True) - near          # own artist, |j - i| >= 2
        side_own = Lpad[:, :-2] + Lpad[:, 2:]                  # own artist, j = i - 1 and i + 1
        S = near_all + d * far_own - compat * side_own
        new = p * np.exp(S)
        if not np.all(np.isfinite(new)) or new.max() > blow:
            return arts, None
        if np.max(np.abs(new - mu) / new) < tol:
            return arts, new
        mu = new
    return arts, None


def bound_first(counts, arts, mu):
    """B(E_s) for one song s of artist 0 (the top artist) and B(E) = n_0 B(E_s)."""
    N = sum(counts)
    if mu.shape[0] == 0:
        return 1.0 / N, counts[0] / N
    L = np.log1p(mu)
    n = np.array([counts[a] for a in arts], dtype=float)
    lp = float((n * (n - 1) * L[:, 0]).sum())                  # every flaw at positions (1, 2)
    if counts[0] >= 2:                                         # flaws holding s at positions >= 2
        lp += 2 * (counts[0] - 1) * float(L[arts.index(0), 1:].sum())
    bs = math.exp(lp) / N
    return bs, counts[0] * bs


def lll_lower(counts, arts, mu):
    """LLL lower bound on P(no repeat) = prod_f (1 - x(f)) = exp(-sum_f log(1 + mu_f))."""
    n = np.array([counts[a] for a in arts], dtype=float)[:, None]
    return math.exp(-float((n * (n - 1) * np.log1p(mu)).sum()))


# ---------- simulation ----------

def run_method(args):
    pid, counts, method, R, seed = args
    rng = random.Random(seed)
    lab = labels_from_counts(counts)
    hit = steps = caps = 0
    for _ in range(R):
        if method == "hs_random":
            w, k = hs_swap(lab, rng, "random")
        elif method == "hs_left":
            w, k = hs_swap(lab, rng, "leftmost")
        else:
            w, k = local_fix(lab, rng)
        if w is None:
            caps += 1
            continue
        steps += k
        hit += w[0] == 0
    return pid, method, hit, R - caps, steps, caps


# ---------- synthetic check against values from an earlier independent implementation ----------

SYNTH = [((2, 2) + (1,) * 8, 0.2114, 0.6464, 1.0782), ((2, 2) + (1,) * 10, 0.1727, 0.7025, 1.0481),
         ((3,) + (1,) * 15, 0.2540, 0.5411, 1.2684), ((3,) + (1,) * 20, 0.1692, 0.6829, 1.0998),
         ((3, 2) + (1,) * 13, None, 0.4497, 1.3606), ((2, 2, 2) + (1,) * 10, None, 0.6294, 1.0687)]


def synthetic_check():
    out = []
    for c, bE_old, low_old, word_old in SYNTH:
        row = {"counts": "%s+1^%d" % (list(c[:c.index(1)] if 1 in c else c), c.count(1)), "N": sum(c),
               "P_unif": float(p_first(c, 0)), "mu_E": c[0] / sum(c)}
        for rel in ("hs", "hik"):
            arts, mu = solve_mu(c, rel)
            if mu is None:
                row["B_" + rel] = None
                continue
            row["B_" + rel] = bound_first(c, arts, mu)[1]
            low = lll_lower(c, arts, mu)
            row["lll_lower_" + rel] = low
            row["word_bound_" + rel] = float(p_no_repeat(c)) / low
        row["lll_out_B"] = bE_old
        row["lll_out_lower"] = low_old
        row["lll_out_word_bound"] = word_old
        row["reproduced"] = (abs(row["lll_lower_hs"] - low_old) < 6e-5
                             and abs(row["word_bound_hs"] - word_old) < 6e-5
                             and (bE_old is None or abs(row["B_hs"] - bE_old) < 6e-5))
        out.append(row)
    return out


# ---------- main ----------

def main():
    R = int(os.environ.get("R", 20000))
    W = int(os.environ.get("WORKERS", 4))
    K = int(os.environ.get("K", 60))
    os.environ.setdefault("LIMIT_SLICES", "20")
    from data import load_playlists, ROOT
    t0 = time.time()

    synth = synthetic_check()
    for r in synth:
        print("synthetic", r["counts"], "B_hs %.4f" % r["B_hs"] if r["B_hs"] else "B_hs fails",
              "lll.out", r["lll_out_B"], "reproduced", r["reproduced"], flush=True)

    allp = load_playlists(min_len=2)
    pool_size = len(allp)
    cand, seen = [], set()
    n_share = n_crit_hik = n_crit_hs = 0
    cov = {}
    for pid, c, _ in allp:
        N = sum(c)
        if N > 150 or not feasible(c) or c[0] < 2 or pid in seen:
            continue
        seen.add(pid)
        arts, mu = solve_mu(c, "hik")
        b = min(int(c[0] / N / 0.03), 5)                 # share bins of width 3%, last is >= 15%
        cov.setdefault(b, [0, 0])
        cov[b][0] += 1
        cov[b][1] += mu is not None
        if c[0] / N > 0.09:
            continue
        n_share += 1
        if mu is None:
            continue
        n_crit_hik += 1
        cand.append((pid, c, arts, mu))
    del allp
    for pid, c, _, _ in cand:
        n_crit_hs += solve_mu(c, "hs")[1] is not None
    print(f"{pool_size} playlists loaded; {n_share} with 2 <= top, share <= 9%, N <= 150; "
          f"criterion holds (hik) {n_crit_hik}, (hs) {n_crit_hs}", flush=True)

    edges = [0, 50, 80, 110, 151]
    rng = random.Random(8)
    chosen = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        grp = [x for x in cand if lo <= sum(x[1]) < hi]
        rng.shuffle(grp)
        chosen += [(x, f"{lo}-{hi - 1}") for x in grp[:K // 4]]
    print(f"chosen {len(chosen)}", flush=True)

    rows = {}
    for (pid, c, arts, mu), stratum in chosen:
        N = sum(c)
        bs, bE = bound_first(c, arts, mu)
        arts2, mu2 = solve_mu(c, "hs")
        pu = float(p_first(c, 0))
        rows[pid] = dict(pid=pid, stratum=stratum, N=N, n_artists=len(c), top=c[0], top_share=c[0] / N,
                         lam=poisson_lambda(c), p_norep=float(p_no_repeat(c)), mu_E=c[0] / N, P_unif=pu,
                         B=bE, B_song=bs, B_hs=(bound_first(c, arts2, mu2)[1] if mu2 is not None else None),
                         max_x=float((mu / (1 + mu)).max()), counts=c)
        assert pu <= bE + 1e-12, (pid, pu, bE)          # the LLL-distribution itself obeys the bound

    tasks = [(pid, r["counts"], m, R, hash((pid, m, 8)) & 0xFFFFFFFF)
             for pid, r in rows.items() for m in METHODS]
    tasks.sort(key=lambda t: -sum(t[1]))
    with Pool(W) as pool:
        for k, (pid, m, hit, ok, steps, caps) in enumerate(pool.imap_unordered(run_method, tasks), 1):
            r = rows[pid]
            P = hit / ok
            se = math.sqrt(max(P * (1 - P), 1e-12) / ok)
            r[f"P_{m}"], r[f"se_{m}"], r[f"steps_{m}"], r[f"caps_{m}"] = P, se, steps / ok, caps
            if k % 20 == 0:
                print(f"{k}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)

    # per-playlist derived columns
    for r in rows.values():
        mu_E, B, pu = r["mu_E"], r["B"], r["P_unif"]
        r["B_over_mu"], r["B_over_Punif"] = B / mu_E, B / pu
        r["Punif_over_mu"] = pu / mu_E
        r["allowed_excess"] = B - mu_E
        for m in METHODS:
            P, se = r[f"P_{m}"], r[f"se_{m}"]
            r[f"holds_{m}"] = P <= B
            r[f"z_vs_B_{m}"] = (P - B) / se
            r[f"bias_{m}"] = P - pu
            r[f"z_bias_{m}"] = (P - pu) / se
            r[f"excess_{m}"] = P - mu_E
            r[f"loose_{m}"] = (B - mu_E) / (P - mu_E) if P - mu_E > 2 * se else None

    cols = ["pid", "stratum", "N", "n_artists", "top", "top_share", "lam", "p_norep", "mu_E", "P_unif",
            "B", "B_song", "B_hs", "max_x", "B_over_mu", "B_over_Punif", "Punif_over_mu", "allowed_excess"]
    for m in METHODS:
        cols += [f"P_{m}", f"se_{m}", f"holds_{m}", f"z_vs_B_{m}", f"bias_{m}", f"z_bias_{m}",
                 f"excess_{m}", f"loose_{m}", f"steps_{m}", f"caps_{m}"]
    order = sorted(rows.values(), key=lambda r: (r["N"], r["pid"]))
    with open(os.path.join(ROOT, "results", "e8_lll_bound.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in order:
            f.write(",".join("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]))
                             for k in cols) + "\n")

    def pooled(rs):
        s = {"n": len(rs), "mean_mu_E": float(np.mean([r["mu_E"] for r in rs])),
             "mean_P_unif": float(np.mean([r["P_unif"] for r in rs])),
             "mean_B": float(np.mean([r["B"] for r in rs])),
             "median_B_over_mu": float(np.median([r["B_over_mu"] for r in rs])),
             "median_B_over_Punif": float(np.median([r["B_over_Punif"] for r in rs])),
             "range_B_over_Punif": [float(min(r["B_over_Punif"] for r in rs)),
                                    float(max(r["B_over_Punif"] for r in rs))],
             "median_Punif_over_mu": float(np.median([r["Punif_over_mu"] for r in rs])),
             "unif_excess_over_mu_sum": float(sum(r["P_unif"] - r["mu_E"] for r in rs)),
             "allowed_excess_sum": float(sum(r["allowed_excess"] for r in rs))}
        s["pooled_looseness_unif"] = s["allowed_excess_sum"] / s["unif_excess_over_mu_sum"]
        for m in METHODS:
            bias = np.array([r[f"bias_{m}"] for r in rs])
            se = np.array([r[f"se_{m}"] for r in rs])
            exc = sum(r[f"excess_{m}"] for r in rs)
            lo = [r[f"loose_{m}"] for r in rs if r[f"loose_{m}"] is not None]
            s[m] = {"holds_all": all(r[f"holds_{m}"] for r in rs),
                    "n_violations_point": sum(not r[f"holds_{m}"] for r in rs),
                    "max_z_vs_B": float(max(r[f"z_vs_B_{m}"] for r in rs)),
                    "min_B_minus_P": float(min(r["B"] - r[f"P_{m}"] for r in rs)),
                    "mean_P": float(np.mean([r[f"P_{m}"] for r in rs])),
                    "mean_bias": float(bias.mean()), "se_mean_bias": float(math.sqrt((se ** 2).sum()) / len(rs)),
                    "mean_rel_bias": float(np.mean([r[f"bias_{m}"] / r["P_unif"] for r in rs])),
                    "n_bias_z_gt2": int((bias / se > 2).sum()), "n_bias_z_lt-2": int((bias / se < -2).sum()),
                    "pooled_looseness": s["allowed_excess_sum"] / exc if exc > 0 else None,
                    "observed_excess_sum": float(exc),
                    "n_loose_defined": len(lo),
                    "median_loose": float(np.median(lo)) if lo else None,
                    "mean_steps": float(np.mean([r[f"steps_{m}"] for r in rs])),
                    "caps": int(sum(r[f"caps_{m}"] for r in rs))}
        return s

    allr = list(rows.values())
    summary = {
        "theorem": "HIK ToC 21(5) 2025, Thm 4.2 + Prop 4.3(3): P_alg(E_s) <= (1/N) prod_{f in Gamma-check(E_s)} "
                   "1/(1-x(f)); x = smallest solution of w(f) = x(f) prod_{g in Gamma(f)} (1-x(g)), w(f) = 1/(N(N-1)); "
                   "E = top artist first, B(E) = n_top * B(E_s) (union bound over the top artist's songs)",
        "covered_methods": ["hs_random", "hs_left"], "not_covered": ["local_fix"],
        "R": R, "slices_loaded": int(os.environ["LIMIT_SLICES"]), "playlists_loaded": pool_size,
        "eligible_share_le_9pct_N_le_150_top_ge2": n_share, "criterion_holds_hik": n_crit_hik,
        "criterion_holds_hs_relation": n_crit_hs,
        "criterion_coverage_by_top_share (feasible, N<=150, top>=2)": {
            ("%d-%d%%" % (3 * b, 3 * b + 3) if b < 5 else ">=15%"): {"playlists": v[0], "criterion_holds": v[1]}
            for b, v in sorted(cov.items())},
        "synthetic_check": synth,
        "pooled": pooled(allr),
        "by_stratum": {s: pooled([r for r in allr if r["stratum"] == s])
                       for s in sorted({r["stratum"] for r in allr}, key=lambda z: int(z.split("-")[0]))},
        "runtime_s": time.time() - t0,
    }
    with open(os.path.join(ROOT, "results", "e8_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary["pooled"], indent=1), flush=True)


if __name__ == "__main__":
    main()
