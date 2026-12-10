"""E21: Spotify 2014 on Top Songs 2025 with and without jitter for one-song artists.
The 2014 post does not say how to jitter an artist with one song. shuf.spotify_2014 jitters it by
+-10% of its gap 1/1, i.e. of the whole interval. Variant: one-song artists get no jitter (their
offset is already uniform on [0,1)). Same R and seeds as E9. Writes results/e21_spotify_singleton.json."""
import json, math, random, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shuf import labels_from_counts, has_repeat, spotify_2014
from exact import p_first
ROOT = os.path.dirname(HERE)
P = json.load(open(os.path.join(ROOT, "data/personal/playlists.json")))
R = int(os.environ.get("R", 200000))

def spotify_no_singleton_jitter(lab, rng, jitter=0.1):
    by = {}
    for a in lab: by[a] = by.get(a, 0) + 1
    keyed = []
    for a, n in by.items():
        gap = 1.0 / n; off = rng.random() * gap; j = jitter if n > 1 else 0.0
        for i in range(n): keyed.append((off + i * gap + rng.uniform(-j * gap, j * gap), a))
    keyed.sort()
    return [a for _, a in keyed]

c = sorted(P["counts"]["top_songs_2025"], reverse=True); lab = labels_from_counts(c)
top = max(set(lab), key=lab.count); fair = float(p_first(c, 0))
out = {"R": R, "fair": fair}
for name, f in (("as_in_paper", spotify_2014), ("no_singleton_jitter", spotify_no_singleton_jitter)):
    rng = random.Random(9100 + 7 * len("top_songs_2025") + len("spotify_2014"))
    first = reps = 0
    for _ in range(R):
        w = f(lab, rng); reps += has_repeat(w); first += (w[0] == top)
    p = first / R
    out[name] = {"p_top_first": p, "se": math.sqrt(p * (1 - p) / R), "repeat_rate": reps / R}
json.dump(out, open(os.path.join(ROOT, "results/e21_spotify_singleton.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
