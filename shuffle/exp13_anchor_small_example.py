"""E13. A small pattern where the local lemma condition of Harris, Iliopoulos and Kolmogorov holds,
with every quantity of the anchor bound and the exact output of HS swap.

Pattern (2,2,1,1,1,1), N = 8: the smallest pattern with two repeated artists where exp8's solver finds
weights. (The smallest overall is (2,1,1,1,1), N = 6, but HS swap is exactly uniform there.)
  * Pr(E) = 2/8, the top artist (artist 0) opens in a uniform permutation;
  * fair = exact.p_first;
  * weights x(f) = mu/(1+mu) from exp8.solve_mu, one per (artist, position);
  * B(E) over the clash set Gamma(E_s) (bad events putting another song first or song s elsewhere),
    listed event by event, and over the code's larger set (exp8.bound_first);
  * HS swap output, exactly: an absorbing Markov chain on the 10,080 artist words (songs of one artist are
    interchangeable for every quantity here), solved with numpy in double precision, for the random and
    leftmost rules. A simulation with a fixed seed checks it.
Also, for the heuristic in the paper: on Top Songs 2025, the exact number of bad events that clash with
one bad event of the top artist in the middle of the list, split into the top artist's own events and
other artists' events (clashes by position), and e * p * (d + 1) for that d.
Writes results/e13_anchor_small.json."""
import itertools, json, math, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp8_lll_bound import solve_mu, bound_first  # noqa: E402
from exact import p_first  # noqa: E402
from shuf import hs_swap, labels_from_counts, has_repeat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = (2, 2, 1, 1, 1, 1)


def clash_bound(c, arts, mu):
    N = sum(c)
    x = mu / (1 + mu)
    songs = [(a, k) for a, n in enumerate(c) for k in range(n)]
    s = (0, 0)
    lp, n_clash, n_bad = 0.0, 0, 0
    for i in range(N - 1):
        for a in arts:
            mine = [t for t in songs if t[0] == a]
            for u in mine:
                for v in mine:
                    if u == v:
                        continue
                    n_bad += 1
                    if any((p == 0 and t != s) or (t == s and p != 0) for p, t in [(i, u), (i + 1, v)]):
                        n_clash += 1
                        lp -= math.log1p(-x[arts.index(a), i])
    return c[0] * math.exp(lp) / N, n_clash, n_bad


def hs_exact(c, rule):
    N = sum(c)
    W = sorted(set(itertools.permutations(labels_from_counts(c))))
    idx = {w: i for i, w in enumerate(W)}
    bad = [w for w in W if has_repeat(w)]
    bi = {w: i for i, w in enumerate(bad)}
    P = np.zeros((len(bad), len(W)))
    for w in bad:
        bp = [i for i in range(N - 1) if w[i] == w[i + 1]]
        ch = bp if rule == "random" else bp[:1]
        for i in ch:
            for j in range(N):
                for k in range(N):
                    if k == i:
                        continue
                    x = list(w)
                    x[i], x[j] = x[j], x[i]
                    x[i + 1], x[k] = x[k], x[i + 1]
                    P[bi[w], idx[tuple(x)]] += 1.0 / (len(ch) * N * (N - 1))
    # multinomial start: each artist word has probability prod n_a! / N!, i.e. uniform over W
    start = np.full(len(W), 1.0 / len(W))
    Pbb = P[:, [idx[w] for w in bad]]
    v = np.linalg.solve(np.eye(len(bad)) - Pbb.T, start[[idx[w] for w in bad]])
    out = start.copy()
    out += v @ P
    out[[idx[w] for w in bad]] = 0             # flow into bad words is the v term, already counted
    assert abs(out.sum() - 1) < 1e-12
    good = [w for w in W if not has_repeat(w)]
    first = sum(out[idx[w]] for w in good if w[0] == 0)
    tv = 0.5 * sum(abs(out[idx[w]] - 1 / len(good)) for w in good)
    return float(first), float(tv), len(W), len(good)


def clash_counts(c, i):
    """Bad events clashing with f = (positions i, i+1 hold songs 0 and 1 of artist 0), by artist."""
    N = sum(c)
    songs = [(a, k) for a, n in enumerate(c) for k in range(n)]
    fa = [(i, (0, 0)), (i + 1, (0, 1))]
    own = other = 0
    for j in range(N - 1):
        for a, n in enumerate(c):
            if n < 2:
                continue
            mine = [t for t in songs if t[0] == a]
            for u in mine:
                for v in mine:
                    if u == v:
                        continue
                    ga = [(j, u), (j + 1, v)]
                    if any((p == q and x != y) or (x == y and p != q) for p, x in fa for q, y in ga):
                        own += a == 0
                        other += a != 0
    return own, other


def main():
    c = C
    N = sum(c)
    arts, mu = solve_mu(c)
    assert mu is not None
    x = mu / (1 + mu)
    bs_code, b_code = bound_first(c, arts, mu)
    b_clash, n_clash, n_bad = clash_bound(c, arts, mu)
    fair = float(p_first(c, 0))
    res = {"pattern": list(c), "N": N, "P_E": c[0] / N, "p_bad_event": 1 / (N * (N - 1)), "n_bad_events": n_bad,
           "weights_by_position_repeated_artist": [float(v) for v in x[0]],
           "weights_equal_across_repeated_artists": bool(np.allclose(x[0], x[1])),
           "max_weight": float(x.max()), "min_weight": float(x.min()),
           "n_clash_set": n_clash, "B_E_clash": b_clash, "B_E_code_set": b_code, "fair": fair}
    for rule in ("random", "leftmost"):
        first, tv, nw, ng = hs_exact(c, rule)
        res[f"hs_{rule}_first_exact"] = first
        res[f"hs_{rule}_tv_exact"] = tv
        res["artist_words"], res["repeat_free_words"] = nw, ng
    rng = random.Random(13)
    R = 200000
    hit = sum(hs_swap(labels_from_counts(c), rng, "random")[0][0] == 0 for _ in range(R))
    p = hit / R
    res["hs_random_first_sim"] = p
    res["hs_random_first_sim_se"] = math.sqrt(p * (1 - p) / R)
    res["sim_runs"] = R
    res["sim_z_vs_exact"] = (p - res["hs_random_first_exact"]) / res["hs_random_first_sim_se"]
    ts = sorted(json.load(open(os.path.join(ROOT, "data", "personal", "playlists.json")))["counts"]["top_songs_2025"],
                reverse=True)
    Nt = sum(ts)
    own, other = clash_counts(ts, Nt // 2 - 1)
    lam = sum(n * (n - 1) for n in ts) / Nt
    res["top_songs"] = {"N": Nt, "top": ts[0], "lambda": lam, "clash_own": own, "clash_other": other,
                        "four_n_N": 4 * ts[0] * Nt, "three_lambda_N": 3 * lam * Nt,
                        "e_p_dplus1": math.e * (own + other + 1) / (Nt * (Nt - 1))}
    json.dump(res, open(os.path.join(ROOT, "results", "e13_anchor_small.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
