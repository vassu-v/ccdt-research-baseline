"""Vector figures for main.tex, drawn from the P1 function_summary.json."""
import json, os
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "../../results/qr-topic-a-e1-reversion/results/e1/"
                   "P1_r1distill_to_deepscaler/function_summary.json")
with open(SRC) as f:
    D = json.load(f)
SUM, READ = D["summary"], D["readout"]

plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{lmodern}\usepackage[T1]{fontenc}",
    "font.family": "serif", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 10,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, 
    "axes.unicode_minus": False,
})
BLUE, RED, GREY, BAND, INK = "#0072B2", "#D55E00", "#6E6E6E", "#E4E4E4", "#222222"
META = {"Creator": None, "Producer": None, "CreationDate": None}


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)


def point(ax, v, y, color, marker, filled=True, size=6):
    m, lo, hi = v
    ax.plot([lo, hi], [y, y], color=color, lw=1.8, solid_capstyle="butt", zorder=3)
    ax.plot(m, y, marker, color=color, ms=size, mfc=color if filled else "white",
            mew=1.3, zorder=4)


def survival():
    fig, ax = plt.subplots(figsize=(6.5, 2.35))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.80, bottom=0.18)
    for y, key, label in ((1, "rtn_w3", "RTN-3"), (0, "gptq_w3", "GPTQ-3")):
        r, band = READ[key], READ[key]["null_band"]
        ax.add_patch(Rectangle((band["low"], y - 0.29), band["high"] - band["low"],
                               0.58, color=BAND, lw=0, zorder=1))
        ax.plot([band["mean"]] * 2, [y - 0.29, y + 0.29], color=GREY, lw=1, zorder=2)
        seeds = band["seeds"]
        ax.plot(seeds, [y - 0.18] * len(seeds), "o", color=GREY, ms=3, mew=0,
                alpha=0.75, zorder=2)
        point(ax, r["S"], y + 0.12, BLUE, "o")
        point(ax, r["S_injected"], y + 0.12, RED, "D", filled=False, size=5)
        ax.text(r["S"][0], y + 0.34, f"observed {r['S'][0]:.3f}", color=BLUE,
                ha="center", va="bottom", fontsize=9)
        ax.text(r["S_injected"][0], y + 0.34, f"injected {r['S_injected'][0]:.3f}",
                color=RED, ha="center", va="bottom", fontsize=9)
    ax.set_yticks([1, 0], ["RTN-3", "GPTQ-3"])
    ax.set_ylim(-0.45, 1.6)
    ax.set_xlim(0.40, 0.95)
    ax.set_xlabel(r"share of RL-vs-parent output difference kept, $S$")
    clean(ax)
    ax.legend(handles=[
        Patch(color=BAND, label="null band"),
        Line2D([], [], color=GREY, marker="|", ls="none", ms=10, label="null mean"),
        Line2D([], [], color=GREY, marker="o", ls="none", ms=3.5, label="null seeds"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3, frameon=False,
        fontsize=9, borderaxespad=0, handlelength=1.2)
    fig.savefig(os.path.join(HERE, "fig_survival.pdf"), metadata=META)


def widths():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.75), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.86, bottom=0.26, wspace=0.12)
    names = {"rtn": "RTN", "gptq": "GPTQ", "noise": "Weight noise"}
    for ax, b, xlim in zip(axes, (4, 3), ((0.87, 1.0), (0.55, 0.80))):
        for y, q in zip((2, 1, 0), names):
            v = SUM[f"{q}_w{b}"]["all"]["S"]
            if q == "noise":
                draws = [SUM[f"noise_w{b}_s{i}"]["all"]["S"][0] for i in range(3)]
            elif q == "gptq":
                s1, s2 = (SUM[f"gptq_w{b}_s{i}"]["all"]["S"][0] for i in (1, 2))
                draws = [3 * v[0] - s1 - s2, s1, s2]
            else:
                draws = []
            ax.plot(draws, [y - 0.25] * len(draws), "o", color=GREY, ms=3, mew=0)
            point(ax, v, y, GREY if q == "noise" else BLUE, "o")
            ax.annotate(f"{v[0]:.3f}", (v[0], y), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_title(f"{b}-bit", fontsize=10, pad=2)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.45, 2.55)
        ax.set_xlabel(r"$S$")
        clean(ax)
    axes[0].set_yticks([2, 1, 0], list(names.values()))
    fig.savefig(os.path.join(HERE, "fig_widths.pdf"), metadata=META)


survival()
widths()
for k in ("rtn_w4", "gptq_w4", "noise_w4", "rtn_w3", "gptq_w3", "noise_w3"):
    print(k, round(SUM[k]["all"]["S"][0], 3))
