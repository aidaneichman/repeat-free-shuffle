"""Figure 1 (fig:bias), final. Dot plot: one row per pattern, three methods on a shared axis, a
hairline spanning each row's three distances. Shared paper palette. Reads results/e2b_exact_bias.json only."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parent
G = Path(os.environ.get("TEXGYRE_DIR", str(Path.home() / "Library/TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre")))
for f in sorted(G.glob("texgyretermes-*.otf")):
    fm.fontManager.addfont(str(f))
INK, TICK = "#1a1a1a", "#333333"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": TICK, "ytick.color": INK, "pdf.fonttype": 42,
})
def mm(x): return x / 25.4
W, H = 165.0, 62.0
XMAX = 0.1235
RAND, LEFT, LFIX, REF = "#1f4e79", "#6a9fcf", "#c0504d", "#999999"
KEYS = ("hs_random", "hs_leftmost", "local_fix")
ALL = json.loads((RES / "e2b_exact_bias.json").read_text())
E = [r for r in ALL if r["states"] >= 10]               # the 15 patterns with >= 10 repeat-free words
E.sort(key=lambda r: max(r[k]["tv"] for k in KEYS))     # rows sorted by the largest of the three
names = ["(" + ",".join(map(str, r["c"])) + ")" for r in E]
tv = {k: np.array([r[k]["tv"] for r in E]) for k in KEYS}
y = np.arange(len(E))

fig, ax = plt.subplots(figsize=(mm(W), mm(H)), layout="constrained")
for s in ax.spines.values(): s.set_visible(False)
for xt in (0.04, 0.08, 0.12):
    ax.axvline(xt, color="#ebebeb", lw=0.5, zorder=0)
ax.axvline(0, color="#555555", lw=0.8, zorder=0)        # exact uniformity
lo = np.min([tv[k] for k in KEYS], axis=0); hi = np.max([tv[k] for k in KEYS], axis=0)
ax.hlines(y, lo, hi, color="#cfcfcf", lw=0.8, zorder=1)
# leftmost rule: open ring, so a coinciding dot stays visible inside it
ax.scatter(tv["hs_leftmost"], y, s=34, facecolor="white", edgecolor=LEFT, lw=1.4, zorder=3)
# local fix slightly larger and underneath, random rule smaller on top with a white edge:
# where the two nearly coincide (gap ~0.0006) the red still shows as a rim
ax.scatter(tv["local_fix"], y, s=20, color=LFIX, lw=0, zorder=4)
ax.scatter(tv["hs_random"], y, s=15, color=RAND, lw=0.7, edgecolor="white", zorder=5)

h = [Line2D([], [], ls="", marker="o", ms=4.0, mfc=RAND, mec="white", mew=0.5),
     Line2D([], [], ls="", marker="o", ms=5.2, mfc="white", mec=LEFT, mew=1.4),
     Line2D([], [], ls="", marker="o", ms=4.2, mfc=LFIX, mec="none")]
ax.legend(h, ["HS swap, random rule", "HS swap, leftmost rule", "local fix"], loc="lower right", bbox_to_anchor=(0.117 / XMAX, 0.0),
          frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.35)

ax.set_yticks(y); ax.set_yticklabels(names); ax.set_ylim(-0.6, len(E) - 0.4)
ax.tick_params(axis="y", length=0, pad=2)
ax.tick_params(axis="x", length=0, pad=2)
ax.set_xlim(0, XMAX); ax.set_xticks([0, 0.04, 0.08, 0.12])
ax.set_xticklabels(["0", "0.04", "0.08", "0.12"])
ax.set_xlabel("variation distance from uniform", labelpad=3)

pdf = OUT / "fig1_bias_final.pdf"
fig.savefig(pdf); fig.savefig(OUT / "fig1_bias_final.png", dpi=200)
# numbers for the caption/text, from the data
t = lambda r: [r[k]["tv"] for k in KEYS]
print("all 17 range", min(min(t(r)) for r in ALL), max(max(t(r)) for r in ALL))
print("plotted range", lo.min(), hi.max())
print("leftmost worst (17)", sum(r["hs_leftmost"]["tv"] == max(t(r)) for r in ALL),
      "random<local (17)", sum(r["hs_random"]["tv"] < r["local_fix"]["tv"] for r in ALL))
