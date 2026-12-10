"""E29. Chains under the three-apart rule on real playlists. Pick dataset playlists of 50 to 100 songs
whose top artist has at most a quarter of the songs. Start each chain from a valid word with the top
artist pushed to the front (greedy). By reversal symmetry the uniform distribution on valid words has
mean top-artist position exactly (N+1)/2, so we track f = mean position of the top artist's songs,
averaged over CH independent chains, and report the number of proposals until the gap to (N+1)/2 first
first falls below 10% of its starting size (absolute values). Transposition chain vs mixed chain (fair coin between a
transposition and an insert proposal). Writes results/e29_distance3_real.json."""
import os, sys, json, random
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, load_playlists

GAP, CH, MAXP, EVERY, NPL = 3, 40, 2_000_000, 5, 6


def okw(w):
    last = {}
    for i, a in enumerate(w):
        if a in last and i - last[a] < GAP:
            return False
        last[a] = i
    return True


def front_start(counts):
    c = list(counts); w = []
    while len(w) < sum(counts):
        cand = [a for a in range(len(c)) if c[a] and a not in w[-(GAP - 1):]]
        if not cand:
            return None
        a = 0 if 0 in cand else max(cand, key=lambda b: c[b])
        w.append(a); c[a] -= 1
    return w


def f(w):
    p = [i + 1 for i, a in enumerate(w) if a == 0]
    return sum(p) / len(p)


def run(args):
    pid, counts, kind, seed = args
    rng = random.Random(seed); N = sum(counts); target = (N + 1) / 2
    W = [front_start(counts) for _ in range(CH)]
    gap0 = f(W[0]) - target
    acc = prop = 0
    while prop < MAXP:
        for _ in range(EVERY):
            for w in W:
                if kind == "swap" or rng.random() < 0.5:
                    i, j = rng.sample(range(N), 2)
                    if w[i] == w[j]:
                        continue
                    w[i], w[j] = w[j], w[i]
                    if okw(w): acc += 1
                    else: w[i], w[j] = w[j], w[i]
                else:
                    i, j = rng.sample(range(N), 2)
                    v = w[:i] + w[i + 1:]; v.insert(j, w[i])
                    if okw(v): w[:] = v; acc += 1
            prop += 1
        gap = sum(f(w) for w in W) / CH - target
        if abs(gap) <= 0.1 * abs(gap0):
            return pid, kind, prop, gap0, acc / (prop * CH)
    return pid, kind, None, gap0, acc / (prop * CH)


if __name__ == "__main__":
    P = []
    for pid, c, _ in load_playlists(min_len=50):
        N = sum(c)
        if N <= 100 and len(c) >= 2 and c[0] > c[1] and c[0] >= 4 and c[0] <= N / 4 and front_start(c):
            P.append((pid, c))
        if len(P) >= NPL:
            break
    tasks = [(pid, c, k, 31 * pid + (k == "mix")) for pid, c in P for k in ("swap", "mix")]
    with Pool() as pool:
        res = pool.map(run, tasks)
    rows = [{"pid": pid, "N": sum(dict(P)[pid]), "top": dict(P)[pid][0], "chain": k, "proposals_to_10pct": t,
             "start_gap": g, "acceptance": a} for pid, k, t, g, a in res]
    for r in rows: print(json.dumps(r))
    json.dump({"rows": rows, "CH": CH, "MAXP": MAXP}, open(os.path.join(ROOT, "results", "e29_distance3_real.json"), "w"), indent=1)
    print("E29 DONE")
