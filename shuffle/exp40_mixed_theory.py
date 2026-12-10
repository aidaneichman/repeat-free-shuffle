"""E40. Theory check for the mixed chain on (k,k-1,1), N=2k.

Builds the exact transition matrix of the mixed chain (fair coin between a transposition
proposal and an insert proposal) by brute-force enumeration of every proposal from every
word, then
  1. computes tau(1/4) (worst start), lambda_2, lambda_min, the gap and the relaxation time;
  2. checks every structural claim and every inequality used in results/e40_theorem.tex.
All transition weights are kept as integers in units of q = 1/(2N(N-1)): a transposition
proposal has probability 2q and an insert proposal has probability q.

Writes results/e40_mixed_chain.json. Deterministic except for the random test functions,
which use a fixed seed. WORKERS = 2.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, math, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chains

WORKERS = 2
SEED = 40
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "e40_mixed_chain.json")
KS = list(range(3, 31)) + [35, 40, 50, 60, 80, 100, 120]
CROSS_K = [3, 4, 5, 6, 7]          # full cross-check against chains.py
A, B, C = 0, 1, 2


def word_list(k):
    """Closed-form list: path words W_1..W_2k, left jump J_1..J_{k-1}, right jump J'_1..J'_{k-1}."""
    alpha = [A] + [B, A] * (k - 1)
    names, ws = [], []
    for i in range(1, 2 * k + 1):
        ws.append(tuple(alpha[:i - 1] + [C] + alpha[i - 1:])); names.append(("P", i))
    for i in range(1, k):
        ws.append(tuple([B, A] * i + [C] + [A, B] * (k - 1 - i) + [A])); names.append(("L", i))
    for i in range(1, k):
        ws.append(tuple([A] + [B, A] * (k - 1 - i) + [C] + [A, B] * i)); names.append(("R", i))
    return names, ws


def build_counts(k):
    """Integer matrices: Cs[x,y] = # transposition pairs taking x to y != x, Ci same for inserts."""
    N = 2 * k
    names, ws = word_list(k)
    idx = {bytes(bytearray(w)): t for t, w in enumerate(ws)}
    n = len(ws)
    Cs = np.zeros((n, n), dtype=np.int64); Ci = np.zeros((n, n), dtype=np.int64)
    I, J = np.triu_indices(N, 1)
    M = len(I); rows = np.arange(M)
    p = np.arange(N)
    for t, w in enumerate(ws):
        w = np.array(w, dtype=np.uint8)
        # transpositions
        arr = np.tile(w, (M, 1)); arr[rows, I] = w[J]; arr[rows, J] = w[I]
        good = (arr[:, 1:] != arr[:, :-1]).all(1) & (w[I] != w[J])
        for r in np.nonzero(good)[0]:
            Cs[t, idx[arr[r].tobytes()]] += 1          # KeyError here would mean an unlisted word
        # inserts: take out position i, put back so that it lands at index j != i
        for i in range(N):
            rest = np.delete(w, i); x = w[i]
            js = np.array([j for j in range(N) if j != i])
            res = np.where(p[None, :] < js[:, None], rest[np.minimum(p, N - 2)][None, :],
                           rest[np.maximum(p - 1, 0)][None, :]).astype(np.uint8)
            res[np.arange(N - 1), js] = x
            good = (res[:, 1:] != res[:, :-1]).all(1)
            for r in np.nonzero(good)[0]:
                u = idx[res[r].tobytes()]
                if u != t:
                    Ci[t, u] += 1
    return names, ws, Cs, Ci


def to_P(Wt, N):
    q = 1.0 / (2 * N * (N - 1))
    P = Wt.astype(float) * q
    np.fill_diagonal(P, 0.0)
    P[np.diag_indices_from(P)] = 1.0 - P.sum(1)
    return P


def run(k):
    t0 = time.time()
    N = 2 * k; n = 4 * k - 2; q = 1.0 / (2 * N * (N - 1))
    names, ws, Cs, Ci = build_counts(k)
    Wt = 2 * Cs + Ci                       # off-diagonal weights in units of q
    P = to_P(Wt, N)
    pos = {nm: t for t, nm in enumerate(names)}
    Pth = [pos[("P", i)] for i in range(1, 2 * k + 1)]
    L = [pos[("L", i)] for i in range(1, k)]
    R = [pos[("R", i)] for i in range(1, k)]
    out = {"k": k, "N": N, "states": n}
    chk = {}

    # ---- cross-check against chains.py (independent enumeration) ----
    if k in CROSS_K:
        S = chains.words([k, k - 1, 1])
        chk["same_word_set_as_chains_py"] = bool(set(S) == set(ws) and len(S) == n)
        T = chains.matrix(ws, chains.nb, N * (N - 1) // 2)
        Ins = chains.matrix(ws, chains.insert_nbrs, N * (N - 1))
        chk["max_abs_diff_vs_chains_py"] = float(np.abs(0.5 * T + 0.5 * Ins - P).max())

    # ---- structure (exact integer checks) ----
    chk["symmetric"] = bool((Wt == Wt.T).all())
    chk["path_path_weight_ge_1"] = bool(all(Wt[x, y] >= 1 for x in Pth for y in Pth if x != y))
    chk["jump_jump_same_cluster_weight_eq_2"] = bool(
        all(Wt[x, y] == 2 for cl in (L, R) for x in cl for y in cl if x != y))
    # jump -> path: exact list
    ok_list = True
    for i in range(1, k):
        row = Wt[pos[("L", i)]]
        want = {pos[("P", 1)]: 2, pos[("P", 2 * i)]: 1, pos[("P", 2 * i + 1)]: 2, pos[("P", 2 * i + 2)]: 1}
        if i == 1:
            want[pos[("P", 3)]] += 2
        got = {y: int(row[y]) for y in Pth if row[y]}
        ok_list &= (got == want)
        # mirror image for the right cluster: W_j <-> W_{N+1-j}
        row = Wt[pos[("R", i)]]
        wantR = {pos[("P", N + 1 - (j + 1))]: v for j, v in
                 {names[y][1] - 1: v for y, v in want.items()}.items()}
        gotR = {y: int(row[y]) for y in Pth if row[y]}
        ok_list &= (gotR == wantR)
    chk["jump_to_path_moves_match_list"] = bool(ok_list)
    esc = Wt[np.ix_(L + R, Pth)].sum(1)
    chk["jump_to_path_total_is_6_or_8"] = bool(sorted(set(esc.tolist())) in ([6, 8], [8]) and
                                              int((esc == 8).sum()) == 2)
    LR = Wt[np.ix_(L, R)]
    okLR = True
    for i in range(1, k):
        want = {j for j in (k - i, k - i - 1) if 1 <= j <= k - 1}
        got = {j for j in range(1, k) if LR[i - 1, j - 1]}
        okLR &= (got == want) and all(LR[i - 1, j - 1] == 1 for j in want)
    chk["left_right_moves_match_list"] = bool(okLR)
    chk["left_right_total_weight"] = int(LR.sum()); chk["left_right_total_expected_2k-3"] = 2 * k - 3
    out["max_move_weight_units_q"] = int(Wt.sum(1).max())
    out["min_holding_prob"] = float(np.diag(P).min())

    # ---- exact numbers ----
    ev, vec = np.linalg.eigh((P + P.T) / 2)
    lam2 = float(ev[-2]); lam_min = float(ev[0])
    gap2 = 1 - lam2; lam_star = max(lam2, abs(lam_min))
    tau = chains.tmix(P, 0.25, tmax=10 ** 7)
    out.update({"tau_quarter": int(tau), "lambda2": lam2, "lambda_min": lam_min,
                "gap": gap2, "abs_gap": 1 - lam_star, "t_rel": 1 / gap2,
                "tau_over_N2": tau / N ** 2, "gap_times_k2": gap2 * k * k,
                "t_rel_over_N2": 1 / gap2 / N ** 2})

    # ---- lower bound ----
    lb = {}
    f = np.zeros(n); f[L] = 1; f[R] = -1
    dir_f = 0.5 * (P * (f[:, None] - f[None, :]) ** 2).sum()      # sum form, pi = 1/n dropped on both sides
    ray = dir_f / (f @ f)
    lb["rayleigh_test_function"] = float(ray)
    lb["claimed_5_over_N(N-1)"] = 5.0 / (N * (N - 1))
    lb["rayleigh_matches_claim"] = bool(abs(ray - 5.0 / (N * (N - 1))) < 1e-14)
    lb["gap_le_rayleigh"] = bool(gap2 <= ray + 1e-14)
    lb["tau_ge_ln2_over_ln(1/lam2)"] = bool(tau >= math.log(2) / math.log(1 / lam2) - 1e-9)
    lb["thm_lower_bound"] = (N * (N - 1) / 5 - 1) * math.log(2)
    lb["tau_ge_thm_lower_bound"] = bool(tau >= lb["thm_lower_bound"])
    lb["tau_over_lower_bound"] = tau / lb["thm_lower_bound"]
    Sset = L + R
    phi = P[np.ix_(Sset, Pth)].sum() / len(Sset)
    lb["escape_prob_from_jump_words"] = float(phi)
    lb["escape_formula_(3k-2)/((k-1)N(N-1))"] = (3 * k - 2) / ((k - 1) * N * (N - 1))
    lb["escape_matches_formula"] = bool(abs(phi - lb["escape_formula_(3k-2)/((k-1)N(N-1))"]) < 1e-14)
    lb["elementary_lower_bound_N(N-1)/12"] = N * (N - 1) / 12
    lb["tau_ge_elementary"] = bool(tau >= N * (N - 1) / 12)
    out["lower"] = lb

    # ---- upper bound ----
    ub = {}
    a = (k - 1) / (N * (N - 1))
    # regeneration: P >= a U entrywise, U = uniform on own cluster
    U = np.zeros((n, n))
    for cl in (Pth, L, R):
        U[np.ix_(cl, cl)] = 1.0 / len(cl)
    ub["a"] = a
    ub["P_ge_aU_entrywise"] = bool((P - a * U >= -1e-15).all())
    ub["lambda_min_ge_-(1-a)"] = bool(lam_min >= -(1 - a) - 1e-12)
    # return probabilities
    ms = sorted({1, 2, N, 4 * N, N * N // 4, N * N, 4 * N * N})
    okret = True; worst = -1.0
    for m in ms:
        d = np.diag(np.linalg.matrix_power(P, m)).max()
        bound = (1 - a) ** m + 1.0 / (k - 1)
        okret &= bool(d <= bound + 1e-12); worst = max(worst, d / bound)
    ub["return_prob_bound_holds"] = okret; ub["return_prob_max_ratio"] = float(worst); ub["return_prob_m_tested"] = ms
    # comparison weights (units of q): clique edges, the four inserts jump->path, the 2k-3 left-right inserts
    Wc = np.zeros((n, n), dtype=np.int64)
    for x in Pth:
        for y in Pth:
            if x != y: Wc[x, y] = 1
    for cl in (L, R):
        for x in cl:
            for y in cl:
                if x != y: Wc[x, y] = 2
    Bw = np.zeros((n, n), dtype=np.int64)       # between-cluster part
    for i in range(1, k):
        for j, v in ((2 * i, 1), (2 * i + 1, 2), (2 * i + 2, 1)):
            x, y = pos[("L", i)], pos[("P", j)]; Bw[x, y] = Bw[y, x] = v
            x, y = pos[("R", i)], pos[("P", N + 1 - j)]; Bw[x, y] = Bw[y, x] = v
        for j in (k - i, k - i - 1):
            if 1 <= j <= k - 1:
                x, y = pos[("L", i)], pos[("R", j)]; Bw[x, y] = Bw[y, x] = 1
    Wc += Bw
    ub["comparison_weights_le_true"] = bool((Wc <= Wt).all())
    ub["between_weight_per_word_max"] = int(Bw.sum(1).max())
    ub["between_weight_per_word_le_6"] = bool(Bw.sum(1).max() <= 6)
    ub["between_LP_total_eq_4(k-1)"] = bool(Bw[np.ix_(L, Pth)].sum() == 4 * (k - 1))
    ub["between_LR_total_eq_2k-3"] = bool(Bw[np.ix_(L, R)].sum() == 2 * k - 3)
    Pc = to_P(Wc, N)
    evc = np.linalg.eigvalsh(Pc)
    gapc = 1 - float(evc[-2])
    ub["gap_comparison_chain"] = gapc
    ub["gap_ge_gap_comparison"] = bool(gap2 >= gapc - 1e-13)
    # three-point inequality: 4q(k-1)(x^2+y^2) + q(2k-3)(x-y)^2 >= (1/k^2) * n * Var
    M3 = np.array([[k - 1, 0, 0], [0, 2 * k, 0], [0, 0, k - 1]], float)   # masses L, P, R
    L3 = q * np.array([[4 * (k - 1) + (2 * k - 3), -4 * (k - 1), -(2 * k - 3)],
                       [-4 * (k - 1), 8 * (k - 1), -4 * (k - 1)],
                       [-(2 * k - 3), -4 * (k - 1), 4 * (k - 1) + (2 * k - 3)]])
    ev3 = np.sort(np.linalg.eigvals(np.linalg.solve(M3, L3)).real)
    ub["three_point_gap"] = float(ev3[1]); ub["three_point_gap_claim_1/k^2"] = 1.0 / k ** 2
    ub["three_point_gap_matches"] = bool(abs(ev3[1] - 1.0 / k ** 2) < 1e-12)
    ub["three_point_antisym_ratio"] = float(ev3[2])
    ub["three_point_antisym_claim"] = (4 * k - 5) / ((k - 1) * N * (N - 1))
    # Poincare bound
    if k >= 6:
        eps = 6.0 / (k + 1)
        gam = (1 - eps) / k ** 2
        ub["gap_lower_bound_(k-5)/((k+1)k^2)"] = gam
        ub["gap_ge_bound"] = bool(gap2 >= gam)
        ub["gap_comparison_ge_bound"] = bool(gapc >= gam)
        ub["gap_over_bound"] = gap2 / gam
        ub["a_ge_gap_bound"] = bool(a >= gam)
        ub["abs_gap_ge_bound"] = bool(1 - lam_star >= gam)
        # the displayed chain of inequalities on test functions (random, plus the slow eigenvectors)
        rng = np.random.default_rng(SEED + k)
        tests = [vec[:, -2], vec[:, -3]] + [rng.standard_normal(n) for _ in range(200)] + \
                [rng.standard_normal(n) * 0.05 + np.where(np.isin(np.arange(n), L), 1.0, 0.0) * rng.standard_normal()
                 + np.where(np.isin(np.arange(n), R), 1.0, 0.0) * rng.standard_normal() for _ in range(200)]
        ok1 = ok2 = ok3 = True
        for f in tests:
            cm = np.zeros(n)
            for cl in (Pth, L, R):
                cm[cl] = f[cl].mean()
            g = f - cm
            Wv = (g ** 2).sum() / n; V = ((cm - f.mean()) ** 2).sum() / n
            D2 = (f[:, None] - f[None, :]) ** 2
            E_true = 0.5 * (P * D2).sum() / n
            E_within = 0.5 * q * ((Wc - Bw) * D2).sum() / n
            E_betw = 0.5 * q * (Bw * D2).sum() / n
            E3 = 0.5 * q * (Bw * (cm[:, None] - cm[None, :]) ** 2).sum() / n
            tol = 1e-12 * max(1.0, E_true)
            ok1 &= bool(E_within >= 2 * q * (k - 1) * Wv - tol) and bool(E3 >= V / k ** 2 - tol)
            ok2 &= bool(E_betw >= (1 - eps) * E3 - (1 / eps - 1) * 12 * q * Wv - tol)
            ok3 &= bool(E_true >= E_within + E_betw - tol) and bool(E_within + E_betw >= gam * (Wv + V) - tol)
        ub["poincare_steps_hold_on_tests"] = bool(ok1 and ok2 and ok3)
        ub["poincare_n_tests"] = len(tests)
    if k >= 6:
        s = math.ceil(math.log(2 * n) / (2 * a)); t = math.ceil(math.log(4) / gam)
        ub["burn_in_s"] = s; ub["decay_t"] = t; ub["upper_bound_s_plus_t"] = s + t
        d2s = float(np.diag(np.linalg.matrix_power(P, 2 * s)).max())
        ub["n*P^{2s}(x,x)-1_max"] = n * d2s - 1
        ub["l2_after_burn_in_le_4"] = bool(n * d2s - 1 <= 4 + 1e-9)
        ub["tau_le_upper_bound"] = bool(tau <= s + t)
        ub["upper_bound_over_tau"] = (s + t) / tau
        ub["upper_bound_over_N2"] = (s + t) / N ** 2
        ub["N2_minus_upper_bound"] = N * N - (s + t)
        simple = N * N / 4 * (k + 1) / (k - 5) * math.log(4) + (N + 2) * math.log(4 * N) + 2
        ub["closed_form_bound"] = simple
        ub["s_plus_t_le_closed_form"] = bool(s + t <= simple)
        ub["dist_at_s_plus_t"] = float(chains.dist_at(P, s + t))
    ub["tau_le_N2"] = bool(tau <= N * N)
    out["upper"] = ub
    out["checks"] = chk
    out["seconds"] = round(time.time() - t0, 2)
    return out


def all_true(d):
    bad = []
    for key, v in d.items():
        if isinstance(v, dict):
            bad += [key + "." + b for b in all_true(v)]
        elif v is False:
            bad.append(key)
    return bad


if __name__ == "__main__":
    ks = [int(a) for a in sys.argv[1:]] or KS
    with Pool(WORKERS) as pool:
        rows = []
        for r in pool.imap(run, ks):
            rows.append(r)
            print(r["k"], r["tau_quarter"], round(r["tau_over_N2"], 4), "gap*k^2", round(r["gap_times_k2"], 4),
                  "UB", r["upper"].get("upper_bound_s_plus_t"), "failed:", all_true(r), r["seconds"], "s", flush=True)
    failed = {r["k"]: all_true(r) for r in rows if all_true(r)}
    summary = {
        "k_values": [r["k"] for r in rows],
        "all_checks_pass_except": failed,
        "tau_over_N2": {r["k"]: r["tau_over_N2"] for r in rows},
        "gap_times_k2": {r["k"]: r["gap_times_k2"] for r in rows},
        "smallest_k_with_proved_bound_le_N2_onward": None,
        "cross_checked_against_chains_py": CROSS_K,
    }
    good = [r["k"] for r in rows if r["upper"].get("N2_minus_upper_bound", -1) >= 0]
    badk = [r["k"] for r in rows if r["k"] >= 6 and r["upper"]["N2_minus_upper_bound"] < 0]
    summary["smallest_k_with_proved_bound_le_N2_onward"] = (max(badk) + 1) if badk else (min(good) if good else None)
    json.dump({"experiment": "E40 mixed chain on (k,k-1,1)", "units": "weights in units of q=1/(2N(N-1))",
               "seed": SEED, "workers": WORKERS, "summary": summary, "rows": rows},
              open(OUT, "w"), indent=1)
    print("wrote", os.path.normpath(OUT), "failed:", failed)
