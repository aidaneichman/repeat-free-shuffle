"""E4. Cost and repeat rates on real playlists.
- Rejection: expected number of shuffles is exactly 1/P(no repeat) (from E1); no simulation needed.
- Spotify 2014: repeat rate over 200 shuffles, on a random sample of playlists.
- HS swap and local fix: number of resampling steps and wall time per playlist.
Playlists with no repeat-free order are excluded."""
import os, sys, json, random, time, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import *
from data import load_playlists, ROOT
import numpy as np

random.seed(11)
CAP = 200000
P = [x for x in load_playlists(min_len=10) if feasible(x[1])]
sample = random.sample(P, min(20000, len(P)))
rows = []
t0 = time.time()
for k, (pid, c, arts) in enumerate(sample):
    lab = labels_from_counts(c)
    lam = poisson_lambda(c)
    rep = sum(has_repeat(spotify_2014(lab)) for _ in range(200)) / 200
    t = time.perf_counter(); _, hs_steps = hs_swap(lab, cap=CAP); t_hs = time.perf_counter() - t
    t = time.perf_counter(); _, lf_steps = local_fix(lab, cap=CAP); t_lf = time.perf_counter() - t
    t = time.perf_counter(); fisher_yates(lab); t_fy = time.perf_counter() - t
    rows.append((pid, len(lab), c[0], lam, float(p_no_repeat(c)), rep, hs_steps, t_hs, lf_steps, t_lf, t_fy))
    if k % 2000 == 0: print(k, "%.0fs" % (time.time() - t0), flush=True)
with open(os.path.join(ROOT, "results", "e4_real_cost.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pid", "N", "max_count", "lambda", "p_exact", "spotify_repeat_rate", "hs_steps", "hs_seconds", "localfix_steps", "localfix_seconds", "fy_seconds"]); w.writerows(rows)
A = np.array([r[1:] for r in rows], float)
N, M, lam, p, rep, hs, ths, lf, tlf, tfy = A.T
summ = {"playlists": len(A),
        "spotify_mean_repeat_rate": float(rep.mean()), "spotify_frac_playlists_repeat_gt_half": float((rep > 0.5).mean()),
        "spotify_frac_playlists_never_repeat": float((rep == 0).mean()),
        "rejection_expected_tries_quantiles(50,90,99,max)": [float(np.quantile(1 / p, q)) for q in (0.5, 0.9, 0.99)] + [float((1 / p).max())],
        "hs_steps_quantiles(50,90,99,max)": [float(np.quantile(hs, q)) for q in (0.5, 0.9, 0.99)] + [float(hs.max())],
        "localfix_steps_quantiles(50,90,99,max)": [float(np.quantile(lf, q)) for q in (0.5, 0.9, 0.99)] + [float(lf.max())],
        "hs_frac_hit_cap": float((hs >= CAP).mean()), "localfix_frac_hit_cap": float((lf >= CAP).mean()),
        "hs_hit_cap_max_share_min": float((M / N)[hs >= CAP].min()) if (hs >= CAP).any() else None,
        "hs_steps_over_lambda_median": float(np.median(hs[lam > 1] / lam[lam > 1]))}
for lo, hi in [(0, 1), (1, 3), (3, 8), (8, 1e9)]:
    m = (lam >= lo) & (lam < hi)
    if m.sum():
        summ["lambda_%g_%g" % (lo, hi)] = {"n": int(m.sum()), "spotify_repeat": float(rep[m].mean()), "median_hs_steps": float(np.median(hs[m])),
                                           "median_expected_rejection_tries": float(np.median(1 / p[m]))}
json.dump(summ, open(os.path.join(ROOT, "results", "e4_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
