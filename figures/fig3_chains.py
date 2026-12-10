"""Figure 3 (fig:chains), final. Editorial minimal, direct labels at line ends.
Blue = transposition moves only; red family = chains with insert moves.
Every plotted number and every annotation is computed from results/e3b_chains.json."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parent
G = Path(os.environ.get("TEXGYRE_DIR", str(Path.home() / "Library/TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre")))
for f in sorted(G.glob("texgyretermes-*.otf")):
    fm.fontManager.addfont(str(f))
INK, GRID, NOTE = "#1a1a1a", "#e6e6e6", "#666666"
TRANS, MIXED, INS, REF = "#1f4e79", "#c0504d", "#dfa09e", "#999999"   # INS: light tint of MIXED
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes"],
    "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Termes", "mathtext.it": "TeX Gyre Termes:italic",
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.edgecolor": "#444444", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "pdf.fonttype": 42, "lines.linewidth": 1.3,
})
mm = lambda x: x / 25.4
MS, LW = 3.0, 1.3
E3 = json.loads((RES / "e3b_chains.json").read_text())["families"]
def col(fam, key):
    rr = E3[fam]
    return (np.array([r["N"] for r in rr], float),
            np.array([r[key]["tmix"] if isinstance(r[key], dict) else r[key] for r in rr], float))

W, H = 165.0, 44.0
fig, (a, b) = plt.subplots(1, 2, figsize=(mm(W), mm(H)), layout="constrained", sharey=True,
                           gridspec_kw={"width_ratios": [1.12, 1]})
fig.get_layout_engine().set(w_pad=mm(1.5), wspace=0.06)

# ---- (a) pattern (k,k-1,1)
N, sw = col("k,k-1,1", "swap"); _, ins = col("k,k-1,1", "insert")
_, mx = col("k,k-1,1", "mix"); _, lb = col("k,k-1,1", "lower_bound")
keep = N >= 8                      # bound drawn from N=8 so it does not knot with the two red lines at N=6
a.plot(N[keep], lb[keep], color=REF, lw=0.9, ls=(0, (4, 2)))
a.plot(N, ins, color=INS, lw=LW, marker="o", ms=MS)
a.plot(N, mx, color=MIXED, lw=LW, marker="o", ms=MS)
a.plot(N, sw, color=TRANS, lw=LW, marker="o", ms=MS)
x_end = N[-1] * 1.10
lab = dict(va="center", ha="left", fontsize=8)
a.text(x_end, sw[-1], "transposition", color=TRANS, **lab)
a.text(x_end, lb[-1], "proved bound", color="#777777", **lab)
a.text(x_end, ins[-1] * 1.45, "insert-only", color="#b8706d", **lab)
a.text(x_end, mx[-1] / 1.45, "mixed", color=MIXED, **lab)
cap = dict(arrowstyle="|-|, widthA=0.22, widthB=0.22", color=NOTE, lw=0.6, shrinkA=0, shrinkB=0)
# gap to the bound at N=12
i = list(N).index(12)
a.annotate("", xy=(N[i], lb[i] * 1.15), xytext=(N[i], sw[i] / 1.15), arrowprops=cap)
a.text(N[i] * 1.025, np.sqrt(lb[i] * sw[i]) * 1.3, rf"${sw[i] / lb[i]:.1f}\times$",
       color=NOTE, fontsize=7.5, va="center", ha="left")
# speedup of mixed over transposition at the largest N
j = len(N) - 1; xb = N[j] * 1.045
a.annotate("", xy=(xb, mx[j] * 1.15), xytext=(xb, sw[j] / 1.15), arrowprops=cap)
a.text(xb / 1.02, 330, rf"${sw[j] / mx[j]:.0f}\times$", color=NOTE, fontsize=7.5, va="center", ha="right")

# ---- (b) patterns (k,k,1) and (k,k-2,2)
n1, s1 = col("k,k,1", "swap"); _, m1 = col("k,k,1", "mix")
n2, s2 = col("k,k-2,2", "swap"); _, m2 = col("k,k-2,2", "mix")
b.plot(n2, s2, color=TRANS, lw=LW, ls=(0, (3, 1.5)), marker="o", ms=MS, mfc="white", mew=0.9)
b.plot(n1, s1, color=TRANS, lw=LW, marker="o", ms=MS)
b.plot(n1, m1, color=MIXED, lw=LW, marker="o", ms=MS)
b.plot(n2, m2, ls="none", color=MIXED, marker="o", ms=MS, mfc="white", mew=0.9, zorder=3)
xb_end = 15 * 1.10
xb_end = 15 * 1.06
b.text(xb_end, np.sqrt(s1[-1] * s2[-1]), "transposition", color=TRANS, **lab)
b.text(xb_end, m1[-1], "mixed", color=MIXED, **lab)

for ax, xt, xl in ((a, [6, 8, 10, 12, 14, 16, 20], (5.7, 34)), (b, [7, 8, 10, 12, 15], (6.7, 20.5))):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in xt]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlim(*xl)
    ax.spines["bottom"].set_bounds(xt[0], xt[-1])
    ax.set_ylim(5, 3e4)
    ax.yaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    ax.yaxis.set_major_formatter(FixedFormatter(["10", "100", "1000", "10000"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel(r"songs $N$")
b.tick_params(axis="y", labelleft=True)
a.set_ylabel(r"mixing time $\tau(1/4)$")
a.set_title(r"(a)  pattern $(k,k-1,1)$", loc="left", fontsize=8.5, pad=3)
b.set_title(r"(b)  patterns $(k,k,1)$ and $(k,k-2,2)$", loc="left", fontsize=8.5, pad=3)

print("ratio to bound:", dict(zip(N.astype(int), np.round(sw / lb, 2))))
print("speedup at N=%d: %.2f" % (N[j], sw[j] / mx[j]))
pdf = OUT / "fig3_chains_final.pdf"
fig.savefig(pdf); fig.savefig(OUT / "fig3_chains_final.png", dpi=200)
