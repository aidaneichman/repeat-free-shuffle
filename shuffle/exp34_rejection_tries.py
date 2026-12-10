"""E34. Expected time of 'try rejection r times, then build the table' on the 2,000 playlists of E18,
for several r, from the exact success chance and the measured costs. Reads results/e18_matched_benchmark.csv."""
import csv, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "e18_matched_benchmark.csv"))))
p = np.array([1 / float(r["rejection_expected_tries"]) for r in rows])
t1 = np.array([float(r["t_one_shuffle"]) for r in rows])
tab = np.array([float(r["t_table"]) + float(r["t_draw"]) for r in rows])
q = 1 - p
for tries in (0, 1, 2, 5, 10, 20, 50, 100):
    ms = ((1 - q ** tries) / p * t1 + q ** tries * tab) * 1000
    print(f"{tries:>3} tries: median {np.median(ms):.4f} ms, mean {ms.mean():.3f} ms, max {ms.max():.1f} ms")
