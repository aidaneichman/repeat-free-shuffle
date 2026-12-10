"""Figure 2 (fig:endbias), v6: the per-playlist panel alone (band means are in Table 2).
No legend: methods are labelled directly at the right end of their median lines. Colour carries the message
(HS swap blue, local fix red); the exact sampler is grey. Light horizontal grid, no left spine.
Printed size 120 x 50 mm (include at width=120mm). Reads results only."""
import csv, os, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parent
G = Path(os.environ.get("TEXGYRE_DIR", str(Path.home() / "Library/TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre")))
for f in sorted(G.glob("texgyretermes-*.otf")):
    fm.fontManager.addfont(str(f))
INK = "#1a1a1a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes"], "mathtext.fontset": "cm",
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out", "axes.spines.left": False,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
})
def mm(x): return x / 25.4

# --- data -------------------------------------------------------------------------------------------
S = json.loads((RES / "e6_summary.json").read_text())
rows = list(csv.DictReader(open(RES / "e6_end_bias.csv")))
BANDS = [("1-3", "1 to 3"), ("3-8", "3 to 8"), ("8-1000000000.0", "8 or more")]
def excess(r): return 100 * ((int(r["first"]) + int(r["last"])) / (2 * int(r["runs"])) - float(r["exact_p_first"]))
def band_stats(key):
    ys, es = [], []
    for bk, _ in BANDS:
        ex = np.array([excess(r) for r in rows if r["method"] == key and r["stratum"] == bk and int(r["runs"]) > 0])
        assert len(ex) == 100 and abs(ex.mean() - 100 * S[f"{bk}|{key}"]["mean_excess_end_share"]) < 1e-6
        ys.append(ex.mean()); es.append(2 * ex.std(ddof=1) / np.sqrt(len(ex)))
    return np.array(ys), np.array(es)
def per_playlist(key):
    R = [r for r in rows if r["method"] == key and int(r["runs"]) > 0]
    L = np.array([float(r["lambda"]) for r in R]); E = np.array([excess(r) for r in R])
    o = np.argsort(L); return L[o], E[o]
def binned_median(L, E):
    edges = np.geomspace(1, 40, 11); mid, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (L >= lo) & (L < hi)
        if m.sum() >= 8: mid.append(np.sqrt(lo * hi)); med.append(np.median(E[m]))
    return np.array(mid), np.array(med)


DB, LB, RED, DG, REF = "#1f4e79", "#6a9fcf", "#c0504d", "#555555", "#999999"
DASH, DOT = (0, (3.2, 1.6)), (0, (1.2, 1.4))
# key, colour, line width, linestyle, marker face, label, label y in (a) (None = at the line end)
M = [("hs_random",   DB,  1.2, "-",  DB,      "HS swap, random rule",   3.15),
     ("hs_leftmost", LB,  1.0, DASH, "white", "HS swap, leftmost rule", 5.85),
     ("local_fix",   RED, 1.2, "-",  RED,     "local fix",              None),
     ("exact",       DG,  1.0, DOT,  DG,      "exact sampler",          0.55)]

W, H = 120.0, 50.0
LX = 48.0
LABELY = {"hs_leftmost": 6.4, "hs_random": 3.6, "exact": 0.6, "local_fix": -2.0}
fig, b = plt.subplots(figsize=(mm(W), mm(H)), layout="constrained")
fig.get_layout_engine().set(w_pad=mm(1.5), h_pad=mm(1))
b.set_yticks([-3, 0, 3, 6, 9]); b.yaxis.grid(True, color="#e8e8e8", lw=0.5); b.set_axisbelow(True)
b.tick_params(axis="y", length=0, pad=3); b.set_ylim(-4.8, 10.4)
b.axhline(0, xmax=0.70, color=REF, lw=0.7, zorder=1)
for key, col, lw, ls, mfc, lab, ly in M:
    L, E = per_playlist(key)
    if key in ("hs_random", "local_fix"):
        b.scatter(L, E, s=4.5, color=col, alpha=0.3, lw=0, zorder=2)
expected = {}
LABY = {"hs_random": None, "hs_leftmost": None, "local_fix": None, "exact": None}
ends = {}
for key, col, lw, ls, mfc, lab, ly in [M[0], M[2], M[3], M[1]]:
    L, E = per_playlist(key)
    mid, med = binned_median(L, E)
    b.plot(mid, med, color="white", lw=lw + 1.6, zorder=4, solid_capstyle="round")
    b.plot(mid, med, color=col, lw=lw, ls=ls, zorder=5, solid_capstyle="round", dash_capstyle="butt", label=lab)
    expected[lab] = (mid, med); ends[key] = (mid[-1], med[-1], col, lab)
# direct labels right of the line ends
print({k: (round(v[0], 2), round(v[1], 2)) for k, v in ends.items()})
L, E = per_playlist("hs_random"); print("max lambda", L.max())
TY = dict(LABELY)
for k, (x, y, col, lab) in ends.items():
    b.text(LX, TY[k], lab, color=col, va="center", ha="left", fontsize=8)
    b.plot([x * 1.04, LX * 0.96], [y, TY[k]], color=col, lw=0.5, zorder=2)
b.set_xscale("log"); b.set_xlim(0.95, 160); b.set_xticks([1, 2, 5, 10, 20]); b.set_xticklabels(["1", "2", "5", "10", "20"])
b.minorticks_off(); b.spines["bottom"].set_bounds(0.95, 40)
b.set_xlabel(r"expected repeats $\lambda$ (log scale)", x=0.36)
b.set_ylabel("excess at the ends (points)")

pdf = OUT / "fig2_end.pdf"
fig.savefig(pdf); fig.savefig(OUT / "fig2_end.png", dpi=200)
