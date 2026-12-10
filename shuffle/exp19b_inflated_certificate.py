"""E19b. Strict certificate: inflate every weight mu by a factor (1 + d), d = 1e-6, and check the
local-lemma condition with a margin on every certified playlist (same set as E8/E19). Also report the
largest relative change this makes to the bound B(E) on the top artist opening."""
import os, sys, json
os.environ.setdefault("LIMIT_SLICES", "20")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shuf import feasible
from exp8_lll_bound import solve_mu, bound_first
from exp19_weights_certificate import check_condition

D = 1e-6
if __name__ == "__main__":
    from data import load_playlists, ROOT
    worst, dB, n = 0.0, 0.0, 0
    for pid, c, _ in load_playlists(min_len=2):
        N = sum(c)
        if N > 150 or not feasible(c) or c[0] < 2 or c[0] / N > 0.09:
            continue
        arts, mu = solve_mu(c, "hik")
        if mu is None: continue
        n += 1
        mu2 = mu * (1 + D)
        worst = max(worst, check_condition(c, arts, mu2))
        dB = max(dB, bound_first(c, arts, mu2)[1] / bound_first(c, arts, mu)[1] - 1)
    out = {"inflation": D, "playlists": n, "max_lhs_over_rhs": worst, "all_strict": worst < 1,
           "max_relative_change_in_B": dB}
    json.dump(out, open(os.path.join(ROOT, "results", "e19b_inflated_certificate.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
