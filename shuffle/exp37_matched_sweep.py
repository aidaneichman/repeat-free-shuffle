"""E37. Matched synthetic sweep: what drives the end bias of HS swap and local fix?
On real playlists, lambda, length and the top artist's share move together (E6). Here each sweep
changes one of them while holding the others fixed, and the exact sampler's tables give the fair target.
  A: N = 60, top artist 10 songs; the other 50 songs are split into artists of g songs each
     (remainder as one smaller artist), g = 1..9. Top share fixed, lambda grows with g.
  B: N = 60, all other artists have one song; the top artist has m songs. Top share and lambda grow together.
  C: top share 1/6 and other artists of 3 songs; N = 30..240. Shape fixed, lambda grows with N.
For each playlist and method: R runs, end share = (first + last) / 2 for the top artist, excess = end share
minus the exact P(top artist first). Standard error from the binomial variance."""
import os, sys, json, random, math, zlib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, hs_swap, local_fix, poisson_lambda, feasible
from exact import p_first

R = int(os.environ.get("R", 1000000))
CAP = 20000
METHODS = ["hs_random", "hs_leftmost", "local_fix"]
CHUNK = min(100000, R)


def split(rest, g):
    out = [g] * (rest // g)
    if rest % g:
        out.append(rest % g)
    return out


def configs():
    cs = []
    for g in range(1, 10):
        cs.append(("A", f"g={g}", [10] + split(50, g)))
    for m in range(4, 25, 2):
        cs.append(("B", f"m={m}", [m] + [1] * (60 - m)))
    for N in (30, 60, 120, 180, 240):
        m = N // 6
        cs.append(("C", f"N={N}", [m] + split(N - m, 3)))
    return [(s, name, sorted(c, reverse=True)) for s, name, c in cs]


def run(args):
    key, counts, method, seed, n = args
    rng = random.Random(seed)
    lab = labels_from_counts(counts)
    first = last = ok = 0
    for _ in range(n):
        if method == "local_fix":
            w, _s = local_fix(lab, rng, CAP)
        else:
            w, _s = hs_swap(lab, rng, "random" if method == "hs_random" else "leftmost", CAP)
        if w is None:
            continue
        ok += 1
        first += w[0] == 0
        last += w[-1] == 0
    return key, method, first, last, ok, n - ok


if __name__ == "__main__":
    cs = configs()
    for s, name, c in cs:
        assert feasible(c) and c[0] > (c[1] if len(c) > 1 else 0), (name, c)
    exact = {(s, name): float(p_first(c, 0)) for s, name, c in cs}
    tasks = []
    for s, name, c in cs:
        for mi, m in enumerate(METHODS):
            for k in range(R // CHUNK):
                tasks.append(((s, name), c, m, zlib.crc32(f"{s}|{name}|{m}|{k}".encode()), CHUNK))
    acc = {}
    with Pool(int(os.environ.get("WORKERS", 11))) as pool:
        for i, (key, m, f, l, ok, fail) in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            a = acc.setdefault((key, m), [0, 0, 0, 0])
            a[0] += f; a[1] += l; a[2] += ok; a[3] += fail
            if i % 100 == 0:
                print(i, "/", len(tasks), flush=True)
    rows = []
    for s, name, c in cs:
        N = sum(c)
        row = {"sweep": s, "config": name, "N": N, "top": c[0], "top_share": c[0] / N, "artists": len(c),
               "lambda": poisson_lambda(c), "exact_p_first": exact[(s, name)]}
        for m in METHODS:
            f, l, ok, fail = acc[((s, name), m)]
            p0 = exact[(s, name)]
            share = (f + l) / (2 * ok)
            row[m] = {"excess_pts": 100 * (share - p0), "se_pts": 100 * math.sqrt(p0 * (1 - p0) / (2 * ok)),
                      "first_excess_pts": 100 * (f / ok - p0), "last_excess_pts": 100 * (l / ok - p0), "runs": ok, "fails": fail}
        rows.append(row)
        print(s, name, f"lam={row['lambda']:.2f}", {m: round(row[m]["excess_pts"], 3) for m in METHODS}, flush=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump({"R": R, "cap": CAP, "rows": rows}, open(os.path.join(root, "results", "e37_matched_sweep.json"), "w"), indent=1)
    print("E37 DONE")
