"""E9b: the anchor bound B(E) (E = top artist first) on the author's playlists, using exp8's solver.
Also: the number of bad events in the product of B(E_s) and their weights, and the tiny patterns
where the local lemma condition fails. Writes results/e9b_anchor_personal.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from exp8_lll_bound import solve_mu, bound_first
ROOT = os.path.dirname(HERE)
P = json.load(open(os.path.join(ROOT, "data/personal/playlists.json")))["counts"]


def product_factors(c, arts, mu):
    """Weights x(f) of the bad events in the product of bound_first (same set, listed one by one)."""
    N = sum(c); x = mu / (1 + mu); xs = []
    for r, a in enumerate(arts):                      # every bad event at positions (1, 2)
        xs += [x[r, 0]] * (c[a] * (c[a] - 1))
    if c[0] >= 2:                                     # bad events holding song s at a later position
        r0 = arts.index(0)
        for i in range(1, N - 1):
            xs += [x[r0, i]] * (2 * (c[0] - 1))
    return np.array(xs)


def clash_sets(c, arts, mu):
    """Enumerate bad events (i, u, v) one by one. Return the number that clash with E_s (s = first song of
    artist 0 at position 1: an event clashes if it puts another song at position 1 or s at another
    position), the number in the code's set (every event at positions 1, 2 plus every event holding s
    later), whether the clash set is inside the code's set, and the bound for E using the clash set."""
    N = sum(c); x = mu / (1 + mu)
    songs = []                                         # (artist, song id)
    for a, n in enumerate(c):
        songs += [(a, k) for k in range(n)]
    s = (0, 0)
    by_art = {}
    for t in songs:
        by_art.setdefault(t[0], []).append(t)
    n_clash = n_code = 0; inside = True; lp = 0.0
    for i in range(N - 1):                             # positions i, i+1 (0-based)
        for a in arts:
            for u in by_art[a]:
                for v in by_art[a]:
                    if u == v:
                        continue
                    atoms = [(i, u), (i + 1, v)]
                    clash = any((p == 0 and t != s) or (t == s and p != 0) for p, t in atoms)
                    code = i == 0 or s in (u, v)
                    n_clash += clash; n_code += code
                    if clash and not code:
                        inside = False
                    if clash:
                        lp += -np.log1p(-x[arts.index(a), i])
    return n_clash, n_code, inside, float(np.exp(lp) / N * c[0])


out = {}
for k, c in P.items():
    c = sorted(c, reverse=True); arts, mu = solve_mu(c)
    rec = {"criterion_holds": mu is not None, "P_E_uniform_perm": c[0] / sum(c)}
    if mu is not None:
        bs, b = bound_first(c, arts, mu)
        xs = product_factors(c, arts, mu)
        assert abs(np.prod(1 / (1 - xs)) / sum(c) - bs) < 1e-12 * bs
        rec.update({"B_song": bs, "B_E": b, "max_x": float((mu / (1 + mu)).max()),
                    "n_product": int(len(xs)), "x_median_product": float(np.median(xs)),
                    "x_mean_product": float(xs.mean()),
                    "n_bad_events": int(sum(c[a] * (c[a] - 1) for a in arts) * (sum(c) - 1))})
        nc, nk, inside, b_clash = clash_sets(c, arts, mu)
        assert nk == len(xs) and inside
        allx = np.concatenate([np.repeat((mu / (1 + mu))[r], c[a] * (c[a] - 1)) for r, a in enumerate(arts)])
        rec.update({"n_clash_set": nc, "n_code_set": nk, "clash_set_inside_code_set": inside,
                    "B_E_clash_set": b_clash, "x_median_all_bad_events": float(np.median(allx)),
                    "p_bad_event": 1 / (sum(c) * (sum(c) - 1))})
    out[k] = rec
out["tiny_criterion_holds"] = {str(t): solve_mu(list(t))[1] is not None for t in [(2, 1, 1), (2, 2, 1), (3, 2, 1)]}
json.dump(out, open(os.path.join(ROOT, "results/e9b_anchor_personal.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
