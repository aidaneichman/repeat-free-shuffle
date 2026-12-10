"""E10. Which feasible patterns make the insert-only chain reducible? Exhaustive over all patterns
with N <= NMAX (default 9). Writes results/e10_insert_reducible.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chains import words, insert_nbrs, components
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NMAX = int(os.environ.get("NMAX", 9))


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k):
            yield (k,) + p


rows = []
for N in range(2, NMAX + 1):
    for c in partitions(N):
        if c[0] > (N + 1) // 2:
            continue                                   # infeasible
        S = words(c)
        cc, _ = components(S, insert_nbrs)
        half = (N % 2 == 1 and c[0] == (N + 1) // 2)    # one artist holds (N+1)/2 songs
        rows.append({"c": list(c), "N": N, "states": len(S), "components": cc,
                     "reducible": cc > 1, "half": half})
red = [r for r in rows if r["reducible"]]
half = [r for r in rows if r["half"]]
half_multi = [r for r in half if r["states"] > 1]
out = {"NMAX": NMAX, "patterns": len(rows), "reducible": len(red),
       "reducible_patterns": [r["c"] for r in red],
       "half_patterns": len(half), "half_with_one_word": len(half) - len(half_multi),
       "reducible_iff_half_and_multi": all(r["reducible"] == (r["half"] and r["states"] > 1) for r in rows),
       "rows": rows}
json.dump(out, open(os.path.join(ROOT, "results", "e10_insert_reducible.json"), "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
