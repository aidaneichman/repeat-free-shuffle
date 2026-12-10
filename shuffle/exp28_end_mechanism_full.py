"""E28. Full-scale version of E16/E27: on the real playlists of the end-bias experiment (E6), simulate
local fix and HS swap (random rule) and, for each end of the output, record where its song came from in
the final repair step: kept, a song of the fixed repeat moved in, or another song moved in. Excess is
measured against the exact fair chance (E6's exact_p_first). Writes results/e28_end_mechanism_full.json."""
import os, sys, json, csv, random
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shuf import labels_from_counts, bad_pairs
from data import ROOT, load_playlists

PER, RUNS, CAP = 30, 4000, 20000
K = ("kept", "repeat_song_in", "other_song_in")


def run(args):
    pid, counts, method, pfair, seed = args
    rng = random.Random(seed); lab = labels_from_counts(counts); N = len(lab)
    acc = {k: [0.0, 0, 0] for k in K}    # [sum of (top - pfair)/2, end slots, top hits]
    done = 0
    for _ in range(RUNS):
        w = list(lab); rng.shuffle(w)
        last = None
        for _step in range(CAP):
            bp = bad_pairs(w)
            if not bp:
                break
            i = rng.choice(bp)
            src = None
            if method == "local_fix":
                m = i + rng.randrange(2); j = rng.randrange(N)
                w[m], w[j] = w[j], w[m]
                last = ({j: m, m: j} if j != m else {}, {m})            # dest -> source; repeat songs' sources
                rep = {i, i + 1}
            else:
                j = rng.randrange(N); w[i], w[j] = w[j], w[i]
                k = rng.randrange(N - 1); k = k if k < i else k + 1
                src = list(range(N)); src[i], src[j] = src[j], src[i]
                w[i + 1], w[k] = w[k], w[i + 1]; src[i + 1], src[k] = src[k], src[i + 1]
                last = ({d: s for d, s in enumerate(src) if s != d}, None); rep = {i, i + 1}
        else:
            continue
        if last is None:
            continue                                                   # started repeat-free: no repair step
        done += 1
        mp, _ = last
        for pos in (0, N - 1):
            s = mp.get(pos, pos)
            key = "kept" if s == pos else ("repeat_song_in" if s in rep else "other_song_in")
            t = w[pos] == 0
            acc[key][0] += (t - pfair) / 2; acc[key][1] += 1; acc[key][2] += t
    return pid, method, done, acc


if __name__ == "__main__":
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "e6_end_bias.csv"))))
    meta = {}
    for r in rows:
        if r["method"] == "local_fix":
            meta.setdefault(r["stratum"], []).append((int(r["pid"]), float(r["exact_p_first"])))
    want = {pid for s in meta for pid, _ in meta[s][:PER]}
    counts = {pid: c for pid, c, _ in load_playlists(min_len=15) if pid in want}
    tasks = [(pid, counts[pid], m, pf, 7919 * pid + (m == "hs")) for s in meta for pid, pf in meta[s][:PER] for m in ("local_fix", "hs")]
    with Pool() as pool:
        res = pool.map(run, tasks)
    band = {pid: s for s in meta for pid, _ in meta[s][:PER]}
    out = {}
    for pid, m, done, acc in res:
        b = out.setdefault(f"{band[pid]}|{m}", {"repaired_runs": 0, **{k: [0.0, 0, 0] for k in K}})
        b["repaired_runs"] += done
        for k in K:
            for t in range(3): b[k][t] += acc[k][t]
    summ = {}
    for key, b in out.items():
        slots = sum(b[k][1] for k in K)
        summ[key] = {"repaired_runs": b["repaired_runs"],
                     **{k: {"share_of_end_slots": b[k][1] / slots, "top_rate": b[k][2] / b[k][1] if b[k][1] else None,
                            "excess_points_per_repaired_run": 100 * b[k][0] / b["repaired_runs"]} for k in K}}
    json.dump({"per_band": summ, "PER": PER, "RUNS": RUNS, "CAP": CAP}, open(os.path.join(ROOT, "results", "e28_end_mechanism_full.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("E28 DONE")
