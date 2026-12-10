"""E19. Certificate check for the local-lemma weights used in Section 7.
(1) Brute force: on small labeled playlists, list every bad event, decide clashes from the definition
    (two assignments clash when their union is not a consistent partial permutation), and compare the
    clash counts with the closed-form counts used by solve_mu.
(2) For every playlist where solve_mu returned weights (same eligibility as E8), convert to
    x = mu/(1+mu) and check the condition Pr(f) <= x(f) prod_{g in Gamma(f)} (1 - x(g)) directly,
    for every bad event f. Report the largest ratio of left side to right side (must be <= 1)."""
import os, sys, json, itertools, math
os.environ.setdefault("LIMIT_SLICES", "20")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import feasible
from exp8_lll_bound import solve_mu


def clash_counts_formula(n, a, i, b, j):
    """Number of bad events of artist b at positions (j, j+1) clashing with one of artist a at (i, i+1)."""
    nb = n[b]; tot = nb * (nb - 1)
    if j == i:
        return tot - (1 if a == b else 0)
    if abs(j - i) == 1:
        return tot - ((nb - 2) if a == b else 0)
    return tot - (nb - 2) * (nb - 3) if a == b else 0


def brute(counts):
    songs = [(a, k) for a, n in enumerate(counts) for k in range(n)]
    N = len(songs)
    flaws = [(i, s, t) for i in range(N - 1) for s in songs for t in songs if s != t and s[0] == t[0]]
    def clash(f, g):
        if f == g: return False
        asg = {}
        for (i, s, t) in (f, g):
            for pos, song in ((i, s), (i + 1, t)):
                if asg.get(pos, song) != song: return True
                asg[pos] = song
        return len(set(asg.values())) < len(asg)
    bad = 0
    for f in flaws[:: max(1, len(flaws) // 60)]:
        i, s, _ = f
        cnt = {}
        for g in flaws:
            if clash(f, g):
                cnt[(g[1][0], g[0])] = cnt.get((g[1][0], g[0]), 0) + 1
        for b, nb in enumerate(counts):
            if nb < 2: continue
            for j in range(N - 1):
                if cnt.get((b, j), 0) != clash_counts_formula(counts, s[0], i, b, j):
                    bad += 1
    return bad


def check_condition(counts, arts, mu):
    N = sum(counts)
    x = mu / (1 + mu)
    L = np.log1p(-x)                               # log(1 - x), shape (artists, N-1)
    p = 1.0 / (N * (N - 1))
    worst = -np.inf
    n = counts
    for ai, a in enumerate(arts):
        for i in range(N - 1):
            s = 0.0
            for bi, b in enumerate(arts):
                nb = n[b]; tot = nb * (nb - 1)
                for j in range(max(0, i - 1), min(N - 1, i + 2)):
                    s += clash_counts_formula(n, a, i, b, j) * L[bi, j]
                if a == b:
                    far = L[bi].sum() - L[bi, max(0, i - 1):min(N - 1, i + 2)].sum()
                    s += (tot - (nb - 2) * (nb - 3)) * far
            worst = max(worst, math.log(p) - (math.log(x[ai, i]) + s))
    return math.exp(worst)


if __name__ == "__main__":
    from data import load_playlists, ROOT
    small = [(2, 2, 1, 1), (3, 2, 1, 1, 1), (2, 2, 2, 1, 1), (3, 3, 1, 1, 1, 1), (4, 2, 1, 1, 1, 1)]
    mism = {str(c): brute(c) for c in small}
    print("brute-force clash count mismatches:", mism, flush=True)
    ratios, n_cert = [], 0
    for pid, c, _ in load_playlists(min_len=2):
        N = sum(c)
        if N > 150 or not feasible(c) or c[0] < 2 or c[0] / N > 0.09:
            continue
        arts, mu = solve_mu(c, "hik")
        if mu is None: continue
        n_cert += 1
        ratios.append(check_condition(c, arts, mu))
    r = np.array(ratios)
    out = {"brute_mismatches": mism, "certified_playlists": n_cert, "max_lhs_over_rhs": float(r.max()),
           "n_ratio_above_1": int((r > 1).sum()), "n_ratio_above_1_plus_1e-9": int((r > 1 + 1e-9).sum()),
           "median_ratio": float(np.median(r))}
    json.dump(out, open(os.path.join(ROOT, "results", "e19_weights_certificate.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
