"""E24. Insertion sampler beyond the dataset's 250-song limit. Take 5 random MPD playlists with
100 to 250 songs and scale each artist count by f so that N is about 500, 1000, 2000 (and 4000):
a library with the same proportions. For each, time the count table and one draw, and measure the
table's size (bytes of the big integers), with artists added in decreasing, increasing and random order.
Writes results/e24_sampler_scaling.json (rewritten after each instance)."""
import os, sys, json, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIMIT_SLICES", "2")
from exact import tables, sample_word  # noqa: E402
from data import load_playlists, ROOT  # noqa: E402

TARGETS = [int(x) for x in os.environ.get("TARGETS", "500,1000,2000,4000").split(",")]
rng = random.Random(24)
pool = [c for _, c, _ in load_playlists(min_len=100) if sum(c) <= 250]
base = rng.sample(pool, 5)
rows = []
outp = os.path.join(ROOT, "results", os.environ.get("OUT", "e24_sampler_scaling.json"))
for T in TARGETS:
    for bi, c in enumerate(base):
        f = T / sum(c)
        cc = sorted([max(1, round(x * f)) for x in c], reverse=True)
        N = sum(cc)
        if cc[0] > (N + 1) // 2:
            continue
        for order in os.environ.get("ORDERS", "decreasing,increasing,random").split(","):
            if order == "decreasing":
                o = cc
            elif order == "increasing":
                o = cc[::-1]
            else:
                o = cc[:]; random.Random(bi).shuffle(o)
            t0 = time.perf_counter(); D = tables(o); tb = time.perf_counter() - t0
            nbytes = sum((v.bit_length() + 7) // 8 for row in D for v in row.values())
            t0 = time.perf_counter(); sample_word(o, random.Random(1), D); td = time.perf_counter() - t0
            r = {"target": T, "base": bi, "N": N, "artists": len(cc), "top": cc[0], "order": order,
                 "table_s": tb, "draw_s": td, "table_MB": nbytes / 1e6,
                 "digits_count": len(str(D[-1][0]))}
            rows.append(r); print(r, flush=True)
            json.dump(rows, open(outp, "w"), indent=1)
print("E24 DONE")
