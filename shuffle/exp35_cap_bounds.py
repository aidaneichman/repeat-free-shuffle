"""E35. Bounds on the end excess of HS swap in the highest band of E6 when every capped run is counted
as putting the top artist at neither end or at both. Reads results/e6_end_bias.csv."""
import csv, os, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "e6_end_bias.csv"))))
for m in ("hs_random", "hs_leftmost"):
    xs = [r for r in rows if r["stratum"].startswith("8") and r["method"] == m]
    dropped, low, high = [], [], []
    for r in xs:
        n, f = int(r["runs"]), int(r["fails"]); T = n + f
        fair = float(r["exact_p_first"]); ends = int(r["first"]) + int(r["last"])
        dropped.append(100 * (ends / (2 * n) - fair))
        low.append(100 * (ends / (2 * T) - fair)); high.append(100 * ((ends + 2 * f) / (2 * T) - fair))
    print(f"{m}: capped runs dropped {st.mean(dropped):+.2f}, bounds {st.mean(low):+.2f} to {st.mean(high):+.2f} points")
