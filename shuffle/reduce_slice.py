"""Reduce one MPD slice (JSON) to artist-id sequences. Usage: reduce_slice.py SLICE.json OUT.npz ARTISTMAP.json"""
import json, sys, numpy as np, os
src, out, amap_path = sys.argv[1:4]
amap = json.load(open(amap_path)) if os.path.exists(amap_path) else {}
d = json.load(open(src))
pids, lens, arts = [], [], []
for p in d['playlists']:
    seq = []
    for t in p['tracks']:
        u = t['artist_uri']
        if u not in amap: amap[u] = len(amap)
        seq.append(amap[u])
    pids.append(p['pid']); lens.append(len(seq)); arts.extend(seq)
np.savez_compressed(out, pid=np.array(pids, np.int32), length=np.array(lens, np.int32), artist=np.array(arts, np.int32))
tmp = amap_path + '.tmp'; json.dump(amap, open(tmp, 'w')); os.replace(tmp, amap_path)
print(os.path.basename(src), len(pids), 'playlists', len(arts), 'tracks', len(amap), 'artists so far')
