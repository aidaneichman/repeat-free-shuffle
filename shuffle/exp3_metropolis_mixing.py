"""E3. Exact mixing of the Metropolis swap chain on small patterns. Build the transition matrix on
repeat-free words (propose a uniformly random pair of positions, swap, accept if still repeat-free),
then compute d(t) = max over starting words of TV(P^t(x, .), uniform), the mixing time t_mix(1/4),
and the spectral gap."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, has_repeat
from data import ROOT
import numpy as np

PATTERNS = [(3, 2, 1), (2, 2, 2), (3, 2, 2), (3, 3, 1), (4, 2, 1), (4, 2, 1, 1), (3, 3, 2), (4, 3, 1),
            (2, 2, 2, 2), (4, 3, 2), (5, 2, 2), (3, 3, 3), (5, 3, 2), (5, 4, 1), (4, 4, 2), (6, 3, 2), (5, 2, 1, 1, 1)]
out = []
for c in PATTERNS:
    lab = labels_from_counts(c); N = len(lab)
    S = sorted({p for p in itertools.permutations(lab) if not has_repeat(p)})
    if len(S) > 1000: continue
    idx = {s: i for i, s in enumerate(S)}
    n = len(S); P = np.zeros((n, n)); pairs = N * (N - 1)
    for s in S:
        i = idx[s]
        for a in range(N):
            for b in range(N):
                if a == b: continue
                w = list(s); w[a], w[b] = w[b], w[a]; w = tuple(w)
                j = idx.get(w, i) if not has_repeat(w) else i
                P[i, j] += 1 / pairs
    assert np.allclose(P.sum(1), 1) and np.allclose(P, P.T)
    ev = np.sort(np.abs(np.linalg.eigvalsh(P)))[::-1]
    gap = 1 - ev[1]
    D = []; Pt = np.eye(n); t = 0; tmix = None
    while t < 5000:
        Pt = Pt @ P; t += 1
        d = 0.5 * np.abs(Pt - 1 / n).sum(1).max()
        if t in (1, 2, 5, 10, 20, 50, 100, 200, 500): D.append([t, float(d)])
        if tmix is None and d <= 0.25: tmix = t
        if tmix is not None and t >= max(2 * tmix, 50): break
    rec = {"counts": c, "N": N, "states": n, "spectral_gap": float(gap), "relaxation_time": float(1 / gap) if gap > 0 else None,
           "t_mix_quarter": tmix, "d_t": D, "connected": bool(gap > 1e-12)}
    out.append(rec); print(rec, flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "e3_metropolis_mixing.json"), "w"), indent=1)
