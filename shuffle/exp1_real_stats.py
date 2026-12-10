"""E1. For every playlist: length, artists, expected repeats lambda, exact P(no repeat) under a uniform
shuffle, the Poisson approximation exp(-lambda), and whether a repeat-free order exists at all.
Also a Monte Carlo spot check of the exact formula on 300 random playlists."""
import os, sys, json, csv, random, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import p_no_repeat, poisson_lambda, feasible, fisher_yates, has_repeat
from data import load_playlists, ROOT
import numpy as np

random.seed(2026)
P = load_playlists(min_len=2)
rows = []
for pid, c, arts in P:
    N = sum(c)
    lam = poisson_lambda(c)
    feas = feasible(c)
    p = float(p_no_repeat(c)) if feas else 0.0
    rows.append((pid, N, len(c), c[0], lam, p, math.exp(-lam), int(feas), int(arts[1:].tolist() != [] and any(arts[i] == arts[i + 1] for i in range(len(arts) - 1)))))
out = os.path.join(ROOT, "results", "e1_playlists.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pid", "N", "artists", "max_count", "lambda", "p_exact", "p_poisson", "feasible", "user_order_has_repeat"])
    w.writerows(rows)

R = np.array([r[1:] for r in rows], float)
N, A, M, lam, p, pp, feas, user = R.T
big = N >= 10
summ = {
    "playlists": int(len(R)), "playlists_N_ge_10": int(big.sum()),
    "median_N": float(np.median(N[big])), "median_artists": float(np.median(A[big])),
    "median_P_some_repeat": float(np.median(1 - p[big])),
    "frac_P_some_repeat_gt_half": float((p[big] < 0.5).mean()),
    "frac_P_no_repeat_lt_1pct": float((p[big] < 0.01).mean()),
    "frac_infeasible": float((feas[big] == 0).mean()),
    "frac_user_order_has_repeat": float(user[big].mean()),
    "frac_expected_rejection_tries_gt_1000": float((p[big] < 1e-3).mean()),
}
ok = big & (p > 0.02)
ratio = pp[ok] / p[ok]
summ["poisson_over_exact_ratio_quantiles(10,50,90)"] = [float(np.quantile(ratio, q)) for q in (0.1, 0.5, 0.9)]
summ["poisson_median_abs_log_ratio"] = float(np.median(np.abs(np.log(ratio))))
summ["frac_poisson_overestimates"] = float((ratio > 1).mean())

# Monte Carlo spot check of the exact formula
idx = random.sample([i for i in range(len(P)) if big[i] and feas[i] and 0.01 < p[i] < 0.99], 300)
z = []
for i in idx:
    c = P[i][1]
    lab = [a for a, n in enumerate(c) for _ in range(n)]
    T = 4000
    mc = sum(not has_repeat(fisher_yates(lab)) for _ in range(T)) / T
    z.append((mc - p[i]) / math.sqrt(p[i] * (1 - p[i]) / T))
summ["mc_check_zscores_mean_sd_maxabs"] = [float(np.mean(z)), float(np.std(z)), float(np.max(np.abs(z)))]
json.dump(summ, open(os.path.join(ROOT, "results", "e1_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
