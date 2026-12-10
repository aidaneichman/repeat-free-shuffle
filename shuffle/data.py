"""Load the reduced playlists: one (pid, counts) record per playlist, counts sorted descending."""
import glob, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_playlists(min_len=1):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "slices", "*.npz")))[:int(os.environ.get("LIMIT_SLICES", "100000"))]:
        d = np.load(f)
        pids, lens, allart = d["pid"], d["length"], d["artist"]  # read each array once
        pos = 0
        for pid, L in zip(pids, lens):
            arts = allart[pos:pos + L].copy()
            pos += L
            if L < min_len:
                continue
            _, c = np.unique(arts, return_counts=True)
            out.append((int(pid), tuple(sorted(c.tolist(), reverse=True)), arts))
    return out
