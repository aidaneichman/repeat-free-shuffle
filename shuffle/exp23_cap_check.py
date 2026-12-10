"""E23. Does the give-up threshold in the weight search (stop if some x(f) passes 1/2, i.e. theta > 1)
cost certificates? Same playlists as E8 (LIMIT_SLICES=20, feasible, N <= 150, top artist >= 2 songs).
For every playlist whose search fails at the default threshold, rerun with no threshold (blow = 1e300)
and count how many converge, by top-artist share bin. Writes results/e23_cap_check.json."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIMIT_SLICES", "20")
from exp8_lll_bound import solve_mu, bound_first, feasible  # noqa: E402
from exact import p_first  # noqa: E402
from data import load_playlists, ROOT  # noqa: E402

t0 = time.time()
bins = {}
seen = set()
newly = []
for pid, c, _ in load_playlists(min_len=2):
    N = sum(c)
    if N > 150 or not feasible(c) or c[0] < 2 or pid in seen:
        continue
    seen.add(pid)
    b = min(int(c[0] / N / 0.03), 5)
    s = bins.setdefault(b, {"n": 0, "cert_default": 0, "cert_nocap": 0})
    s["n"] += 1
    arts, mu = solve_mu(c, "hik")
    if mu is not None:
        s["cert_default"] += 1; s["cert_nocap"] += 1
        continue
    arts2, mu2 = solve_mu(c, "hik", blow=1e300)
    if mu2 is not None:
        s["cert_nocap"] += 1
        x = mu2 / (1 + mu2)
        try:
            B = bound_first(list(c), arts2, mu2)[1]
        except Exception:
            B = None
        newly.append({"pid": pid, "N": N, "top_share": c[0] / N, "max_x": float(x.max()),
                      "B": None if B is None else float(B),
                      "fair": float(p_first(list(c)))})
labels = ["0-3%", "3-6%", "6-9%", "9-12%", "12-15%", ">=15%"]
out = {"bins": {labels[k]: v for k, v in sorted(bins.items())}, "newly_certified": newly,
       "runtime_s": time.time() - t0}
json.dump(out, open(os.path.join(ROOT, "results", "e23_cap_check.json"), "w"), indent=1)
print(json.dumps(out["bins"], indent=1)); print("newly certified", len(newly))
