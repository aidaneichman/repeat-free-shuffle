"""E33. The bound of Theorem 6 (the HIK product) next to the Harris-Srinivasan product on the 60
certified playlists of E8. The HIK product drops, for each song s of the top artist, the n_top - 1 bad
events at positions (1, 2) that already put s first. Reads results/e8_lll_bound.csv and the slices."""
import csv, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("LIMIT_SLICES", "20")
from exp8_lll_bound import solve_mu, bound_first
from data import load_playlists

rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "e8_lll_bound.csv"))))
want = {int(r["pid"]): r for r in rows}
got = {}
for pid, c, _ in load_playlists(min_len=2):
    if pid in want and pid not in got:
        got[pid] = c
out = []
for pid, r in want.items():
    c = got[pid]
    arts, mu = solve_mu(c, "hik")
    _, b_hs = bound_first(c, arts, mu)
    b_hik = b_hs * math.exp(-(c[0] - 1) * math.log1p(mu[arts.index(0), 0]))
    out.append((float(r["P_unif"]), b_hs, b_hik, float(r["P_hs_random"]), float(r["P_hs_left"])))
for name, k in (("Harris-Srinivasan product", 1), ("Theorem 6 product", 2)):
    v = [o[k] for o in out]
    print(f"{name}: median {st.median(v):.4f}, range {min(v):.4f} to {max(v):.4f}, "
          f"median ratio to fair {st.median(o[k] / o[0] for o in out):.3f}, "
          f"median room {100 * st.median(o[k] - o[0] for o in out):.2f} points")
print(f"largest relative gap between the products: {max(o[1] / o[2] - 1 for o in out):.4f}")
print("HS swap estimates above the Theorem 6 bound:", sum(o[3] > o[2] for o in out) + sum(o[4] > o[2] for o in out))
