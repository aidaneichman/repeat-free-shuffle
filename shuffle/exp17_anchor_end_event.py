"""E17. The anchor bound on the end event, and the small example worked by hand.

Part A (small example (2,2,1,1,1,1), N = 8). For E_s = "song s of artist A is first", list the bad events
that clash with E_s: those at positions (1,2) that put another song first, and those that hold s at a later
position. Also the first two rounds of the weight iteration x <- Pr(f) / prod_{g in Gamma(f)} (1 - x(g))
started from x = 0, with |Gamma(f)| counted event by event.

Part B (real playlists). The theorem bounds E_s = "song s at position p" for any fixed p. For p = N the
clash set is the mirror image of the one for p = 1 and the smallest weights are reversal-symmetric, so the
bound B(last) for "a song of the top artist is last" (disjoint union over the top artist's songs) equals
B(first). We compute it directly from the weights to check this. Then:
  * on the E6 playlists (end-bias test) where the condition holds, compare HS swap's measured last share
    and end share (first + last) / 2, each of which the theorem bounds by B, with no new runs;
  * on the E8 playlists (anchor test), run HS swap (random and leftmost rules) R times recording the last
    position.
Writes results/e17_anchor_end_event.json."""
import csv, json, math, os, random, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp8_lll_bound import solve_mu, bound_first  # noqa: E402
from shuf import hs_swap, labels_from_counts  # noqa: E402
from exact import p_first  # noqa: E402
from data import ROOT  # noqa: E402

R = int(os.environ.get("R", 100000))


def bad_events(c):
    songs = [(a, k) for a, n in enumerate(c) for k in range(n)]
    N = sum(c)
    out = []
    for i in range(N - 1):
        for a, n in enumerate(c):
            if n < 2:
                continue
            mine = [t for t in songs if t[0] == a]
            out += [(i, u, v) for u in mine for v in mine if u != v]
    return out


def clash(f, g):
    fa = [(f[0], f[1]), (f[0] + 1, f[2])]
    ga = [(g[0], g[1]), (g[0] + 1, g[2])]
    return any((p == q and x != y) or (x == y and p != q) for p, x in fa for q, y in ga)


def part_a():
    c = (2, 2, 1, 1, 1, 1)
    N = sum(c)
    F = bad_events(c)
    s = (0, 0)
    cl = [f for f in F if any((p == 0 and t != s) or (t == s and p != 0) for p, t in [(f[0], f[1]), (f[0] + 1, f[2])])]
    at12 = [f for f in cl if f[0] == 0]
    elsewhere = [f for f in cl if f[0] != 0]
    assert all(s in (f[1], f[2]) for f in elsewhere)
    gam = {f: [g for g in F if g != f and clash(f, g)] for f in F}
    p = 1 / (N * (N - 1))
    x1 = {f: p for f in F}
    x2 = {f: p / (1 - p) ** len(gam[f]) for f in F}
    # converged weights from exp8's solver, by position, for artist 0
    arts, mu = solve_mu(c)
    xs = mu / (1 + mu)
    deg = {i: len(gam[(i, (0, 0), (0, 1))]) for i in range(N - 1)}
    B = c[0] / N
    for f in cl:
        B /= 1 - xs[arts.index(f[1][0]), f[0]]
    return {"pattern": list(c), "N": N, "n_bad": len(F), "n_clash": len(cl), "n_clash_at_12": len(at12),
            "n_clash_holding_s_elsewhere": len(elsewhere), "p": p,
            "clash_degree_by_position": deg,
            "x_round1": p, "x_round2_by_position": {i: x2[(i, (0, 0), (0, 1))] for i in range(N - 1)},
            "x_final_by_position": [float(v) for v in xs[0]], "B": B,
            "x_round2_end": x2[(0, (0, 0), (0, 1))], "x_round2_mid": x2[(3, (0, 0), (0, 1))]}


def bound_last(counts, arts, mu):
    N = sum(counts)
    L = np.log1p(mu)
    n = np.array([counts[a] for a in arts], dtype=float)
    lp = float((n * (n - 1) * L[:, N - 2]).sum())             # every flaw at positions (N-1, N)
    if counts[0] >= 2:                                         # flaws holding s at positions <= N-1
        lp += 2 * (counts[0] - 1) * float(L[arts.index(0), :N - 2].sum())
    return counts[0] * math.exp(lp) / N


def run(args):
    pid, c, rule, seed = args
    rng = random.Random(seed)
    lab = labels_from_counts(c)
    first = last = ok = 0
    for _ in range(R):
        w, _k = hs_swap(lab, rng, rule)
        if w is None:
            continue
        ok += 1
        first += w[0] == 0
        last += w[-1] == 0
    return pid, rule, first, last, ok


def main():
    t0 = time.time()
    out = {"R": R, "small_example": part_a()}
    print(json.dumps(out["small_example"], indent=1), flush=True)
    from data import load_playlists
    r6 = list(csv.DictReader(open(os.path.join(ROOT, "results", "e6_end_bias.csv"))))
    r8 = list(csv.DictReader(open(os.path.join(ROOT, "results", "e8_lll_bound.csv"))))
    want6 = {int(r["pid"]) for r in r6}
    want8 = {int(r["pid"]) for r in r8}
    counts = {}
    for pid, c, _ in load_playlists(min_len=2):
        if pid in want6 or pid in want8:
            counts[pid] = c
    assert want6 <= set(counts) and want8 <= set(counts)

    # E6 playlists: no new runs
    by6 = {}
    for r in r6:
        by6.setdefault(int(r["pid"]), {})[r["method"]] = r
    e6rows = []
    for pid in sorted(want6):
        c = counts[pid]
        arts, mu = solve_mu(c)
        if mu is None:
            continue
        bf = bound_first(c, arts, mu)[1]
        bl = bound_last(c, arts, mu)
        assert abs(bf - bl) < 1e-9 * bf
        row = {"pid": pid, "N": sum(c), "top_share": c[0] / sum(c), "B": bl, "fair": float(by6[pid]["exact"]["exact_p_first"])}
        for m in ("hs_random", "hs_leftmost"):
            d = by6[pid][m]
            n = int(d["runs"])
            row[m] = {"last": int(d["last"]) / n, "end_share": (int(d["first"]) + int(d["last"])) / (2 * n), "runs": n}
        e6rows.append(row)
    out["e6_condition_holds"] = len(e6rows)
    out["e6_playlists"] = len(want6)
    out["e6_rows"] = e6rows

    # E8 playlists: new runs recording the last position
    tasks, rows8 = [], {}
    for pid in sorted(want8):
        c = counts[pid]
        arts, mu = solve_mu(c)
        assert mu is not None
        bf = bound_first(c, arts, mu)[1]
        bl = bound_last(c, arts, mu)
        assert abs(bf - bl) < 1e-9 * bf
        rows8[pid] = {"pid": pid, "N": sum(c), "B": bl, "fair": float(p_first(c, 0)), "P_E": c[0] / sum(c)}
        for rule in ("random", "leftmost"):
            tasks.append((pid, c, rule, pid * 17 + (rule == "random")))
    tasks.sort(key=lambda t: -sum(t[1]))
    with Pool(int(os.environ.get("WORKERS", 10))) as pool:
        for k, (pid, rule, f, l, ok) in enumerate(pool.imap_unordered(run, tasks), 1):
            pl = l / ok
            rows8[pid][rule] = {"last": pl, "first": f / ok, "runs": ok, "se_last": math.sqrt(pl * (1 - pl) / ok),
                                "z_last_vs_B": (pl - rows8[pid]["B"]) / math.sqrt(pl * (1 - pl) / ok),
                                "z_last_vs_fair": (pl - rows8[pid]["fair"]) / math.sqrt(pl * (1 - pl) / ok)}
            if k % 20 == 0:
                print(k, "/", len(tasks), f"{time.time() - t0:.0f}s", flush=True)
    rr = list(rows8.values())
    out["e8_rows"] = rr
    summ = {"n": len(rr)}
    for rule in ("random", "leftmost"):
        ex = np.array([r[rule]["last"] - r["fair"] for r in rr])
        se = np.array([r[rule]["se_last"] for r in rr])
        gap = np.array([r["B"] - r[rule]["last"] for r in rr])
        summ[rule] = {"violations_point": int((gap < 0).sum()), "max_z_vs_B": float(max(r[rule]["z_last_vs_B"] for r in rr)),
                      "mean_excess_last": float(ex.mean()), "se_mean_excess_last": float(math.sqrt((se ** 2).sum()) / len(rr)),
                      "median_gap_B_minus_last": float(np.median(gap)),
                      "median_last": float(np.median([r[rule]["last"] for r in rr]))}
    summ["median_B"] = float(np.median([r["B"] for r in rr]))
    summ["median_fair"] = float(np.median([r["fair"] for r in rr]))
    out["e8_summary"] = summ
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(os.path.join(ROOT, "results", "e17_anchor_end_event.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("e6_rows", "e8_rows")}, indent=1))
    print("E17 DONE")


if __name__ == "__main__":
    main()
