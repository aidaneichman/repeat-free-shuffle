"""E19c. Strict certificate for the local-lemma weights. Write the update as mu -> F(mu) = p exp(S(log(1+mu))),
where S is linear. At the computed fixed point mu*, the Jacobian is J v = mu* * S(v / (1 + mu*)). Solve
v = 1 + J v by iteration (it converges when J has spectral radius below 1, which holds at the least fixed
point). Then mu' = mu* + eps v satisfies F(mu') < mu' to first order, for small eps. Check the original
condition Pr(f) <= x(f) prod (1 - x(g)) with x = mu'/(1+mu') for every bad event, and report how many
playlists pass strictly and the largest relative change in the bound B(E)."""
import os, sys, json
os.environ.setdefault("LIMIT_SLICES", "20")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import feasible
from exp8_lll_bound import solve_mu, bound_first
from exp19_weights_certificate import check_condition


def S_lin(counts, arts, L):
    n = np.array([counts[a] for a in arts], dtype=float)[:, None]
    c = n * (n - 1); d = c - (n - 2) * (n - 3); compat = n - 2
    Lpad = np.pad(L, ((0, 0), (1, 1)))
    near = Lpad[:, :-2] + Lpad[:, 1:-1] + Lpad[:, 2:]
    near_all = (c * near).sum(axis=0)[None, :]
    far_own = L.sum(axis=1, keepdims=True) - near
    side_own = Lpad[:, :-2] + Lpad[:, 2:]
    return near_all + d * far_own - compat * side_own


def certify(counts, arts, mu):
    v = np.ones_like(mu)
    for _ in range(20000):
        nv = 1 + mu * S_lin(counts, arts, v / (1 + mu))
        if np.max(np.abs(nv - v) / nv) < 1e-12:
            v = nv; break
        v = nv
    else:
        return None
    for eps_rel in (1e-7, 1e-6, 1e-5, 1e-4):
        eps = eps_rel * mu.min() / v.max()
        mu2 = mu + eps * v
        if check_condition(counts, arts, mu2) < 1:
            return mu2
    return None


if __name__ == "__main__":
    from data import load_playlists, ROOT
    n = ok = 0; dB = 0.0; fails = []
    for pid, c, _ in load_playlists(min_len=2):
        N = sum(c)
        if N > 150 or not feasible(c) or c[0] < 2 or c[0] / N > 0.09:
            continue
        arts, mu = solve_mu(c, "hik")
        if mu is None: continue
        n += 1
        mu2 = certify(c, arts, mu)
        if mu2 is None:
            fails.append(pid); continue
        ok += 1
        dB = max(dB, bound_first(c, arts, mu2)[1] / bound_first(c, arts, mu)[1] - 1)
    out = {"playlists": n, "strictly_certified": ok, "failed_pids": fails, "max_relative_change_in_B": dB}
    json.dump(out, open(os.path.join(ROOT, "results", "e19c_strict_certificate.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
