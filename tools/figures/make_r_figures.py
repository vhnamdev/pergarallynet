"""Render the PargaRallyNet README/paper figures.

* pargarallynet-architecture-en.png: the full pipeline (beacons -> Kalman filter -> two 64-layer
  bilateral policies -> NIS-gated forecaster -> command selector).
* pargarallynet-gains-en.png: paired reunion-rate gain over KF-CV on the locked test and in MuJoCo.

Usage: python3 tools/figures/make_r_figures.py [REPO_ROOT]
Reads perga64/runs/final-10init/summary.json and perga64/runs/mujoco-test/summary.json,
writes to docs/figures/.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "docs/figures")
RUNS = os.path.join(ROOT, "perga64/runs")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "path"})
TEAL, BLUE, PURP, ORNG, GREY, MAG = "#0f7b6c", "#2b55a6", "#7b4ea3", "#b4531b", "#5c6470", "#b0287a"

T = {
 "en": dict(
  A="A  Beacons and Kalman filter", B="B  64-layer bilateral policies", C="C  Forecast and selection",
  beacon="Beacon every 5 s\n(delay, outliers, burst loss)", cache="Cache ≤ 6 timed marks",
  kf="KF-CV filter", feat="6 Kalman features\n(position, 1 s motion, intercept)",
  orig="14 beacon features", inp="20 inputs per branch",
  bridge="Bridge", control="Control", wheels="2 wheels",
  nis="NIS test\nχ²(99%) over 3 beacons", lf="Learned residual\nforecaster (MLP 3×96)",
  kff="KF-CV forecast", sw="alarm: learned\nelse: KF-CV", icpt="Intercept",
  sel="Score each command\nMargin 0.01 · stale rule", exe="Executed wheel pair",
  new="Kalman-state inputs and gated forecaster",
  pA="A  Locked test (10 initializations)", pB="B  MuJoCo physics (3 initializations)",
  ylab="Reunion rate minus KF-CV (pp)", kfc="vs KF-CV (95% CI)", immc="vs IMM",
  fac=dict(ideal="Ideal", delay="Delay", outliers="Outliers", ge_loss="Burst\nloss", drift_50="Drift\n50%", all="All\nfactors")),
}

def box(ax, x, y, w, h, fc, ec=None, lw=0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.12",
                                fc=fc, ec=ec or fc, lw=lw, ls=ls))

def arrow(ax, a, b, c, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=c, lw=1.1, ls=ls))

def net(ax, x0, y0):
    for side, col, dy in ((0, BLUE, 0.0), (1, PURP, -0.42)):
        for i in range(4):
            for j in range(3):
                ax.plot(x0 + i * 0.32, y0 + dy - j * 0.13, "o", ms=3.2, mfc="white", mec=col, mew=1)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    ax.plot([x0 + i * 0.32, x0 + (i + 1) * 0.32], [y0 + dy - j * .13, y0 + dy - k * .13],
                            color=col, lw=0.3, alpha=0.35)

def pipeline(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    ax.set_xlim(0, 15.3); ax.set_ylim(0, 6.2); ax.axis("off")
    box(ax, 0.1, 0.2, 4.5, 5.8, "#e8f5f1"); box(ax, 4.8, 0.2, 4.8, 5.8, "#eef1fa"); box(ax, 9.8, 0.2, 5.4, 5.8, "#fdf1e8")
    for x, s, c in ((0.3, t["A"], TEAL), (5.0, t["B"], BLUE), (10.0, t["C"], ORNG)):
        ax.text(x, 5.6, s, color=c, weight="bold", fontsize=10)
    cx = 2.35
    ax.text(cx, 4.85, t["beacon"], ha="center", color=TEAL, weight="bold", va="center", fontsize=8.5)
    ax.text(cx, 4.05, t["cache"], ha="center", color=TEAL, va="center")
    ax.text(cx, 3.15, t["kf"], ha="center", color=TEAL, weight="bold", va="center")
    box(ax, 0.25, 1.45, 4.2, 0.95, "white", MAG, 1.2, "--")
    ax.text(cx, 1.92, t["feat"], ha="center", va="center", color=MAG, fontsize=8)
    ax.text(cx, 0.75, t["orig"], ha="center", va="center", color=TEAL)
    arrow(ax, (cx, 4.4), (cx, 4.22), TEAL); arrow(ax, (cx, 3.85), (cx, 3.4), TEAL)
    arrow(ax, (cx, 2.9), (cx, 2.45), MAG)
    ax.text(7.2, 0.75, t["inp"], ha="center", color=BLUE, weight="bold")
    x0 = 6.6
    for src, col in (((4.45, 1.9), MAG), ((3.9, 0.75), TEAL)):
        arrow(ax, src, (x0 - 0.15, 4.2), col); arrow(ax, src, (x0 - 0.15, 2.5), col)
    for y, lab in ((4.55, t["bridge"]), (2.85, t["control"])):
        ax.text(5.0, y - 0.2, lab, weight="bold", ha="left", fontsize=8.5)
        net(ax, x0, y)
        arrow(ax, (x0 + 1.15, y - 0.2), (x0 + 1.75, y - 0.2), GREY)
        ax.text(x0 + 1.8, y - 0.2, t["wheels"], va="center", fontsize=8.5)
    ax.plot([x0 + .32, x0 + .64], [4.55 - .26, 4.55 - .42], color=ORNG, lw=1.4)
    ax.plot([x0 + .32, x0 + .64], [4.55 - .42, 4.55 - .26], color=ORNG, lw=1.4)
    box(ax, 9.95, 4.35, 2.75, 0.85, "white", MAG, 1.2, "--"); ax.text(11.32, 4.77, t["nis"], ha="center", va="center", color=MAG, fontsize=8)
    box(ax, 9.95, 3.0, 2.75, 0.85, "white", MAG, 1.2, "--"); ax.text(11.32, 3.42, t["lf"], ha="center", va="center", color=MAG, fontsize=8)
    ax.text(11.32, 2.2, t["kff"], ha="center", va="center", color=TEAL, weight="bold")
    ax.text(14.05, 3.42, t["sw"], ha="center", va="center", color=MAG, fontsize=8)
    arrow(ax, (12.7, 4.77), (13.9, 3.75), MAG, "--"); arrow(ax, (12.7, 3.42), (12.95, 3.42), MAG)
    arrow(ax, (12.4, 2.3), (13.3, 3.1), TEAL)
    ax.text(14.05, 2.1, t["icpt"], ha="center", va="center", color=ORNG, weight="bold")
    arrow(ax, (14.05, 3.1), (14.05, 2.35), ORNG)
    ax.text(12.0, 1.15, t["sel"], ha="center", va="center", color=ORNG, weight="bold", fontsize=8.5)
    arrow(ax, (13.7, 1.85), (13.1, 1.45), ORNG)
    arrow(ax, (x0 + 2.5, 4.2), (11.3, 1.5), GREY); arrow(ax, (x0 + 2.5, 2.5), (11.0, 1.45), GREY)
    ax.text(12.0, 0.45, t["exe"], ha="center", va="center", color=ORNG, fontsize=8.5)
    arrow(ax, (12.0, 0.8), (12.0, 0.62), ORNG)
    ax.add_patch(FancyArrowPatch((4.5, 4.2), (9.95, 4.77), connectionstyle="arc3,rad=-0.12",
                                 arrowstyle="-|>", mutation_scale=9, color=TEAL, lw=1.0))
    ax.plot([], [], ls="--", color=MAG, label=t["new"]); ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.08), frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, f"pargarallynet-architecture-{lang}.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"pargarallynet-architecture-{lang}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)

def gains(lang):
    t = T[lang]
    runs = [("final-10init", t["pA"]), ("mujoco-test", t["pB"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw=dict(width_ratios=[6, 5]), sharey=True)
    for ax, (run, title) in zip(axes, runs):
        c = json.load(open(os.path.join(RUNS, run, "summary.json")))["comparisons"]
        facs = list(dict.fromkeys(k.split(":")[1].split("/")[0] for k in c))
        for i, f in enumerate(facs):
            for j, (off, col) in enumerate((("3m", "#8fb3e0"), ("9m", BLUE))):
                x = i + (j - 0.5) * 0.36
                r = c[f"final_vs_kf_cv:{f}/{off}"]; lo, hi = r["ci_pp"]
                ax.bar(x, r["diff_pp"], 0.34, color=col, label=("+3 m " if off == "3m" else "+9 m ") + t["kfc"] if i == 0 else None)
                ax.errorbar(x, r["diff_pp"], yerr=[[r["diff_pp"] - lo], [hi - r["diff_pp"]]], color="k", lw=0.8, capsize=2)
                m = c[f"final_vs_imm:{f}/{off}"]["diff_pp"]
                ax.plot(x, m, "D", ms=4, mfc="white", mec=ORNG, mew=1.2, label=t["immc"] if i == 0 and j == 0 else None)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(range(len(facs))); ax.set_xticklabels([t["fac"][f] for f in facs], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.3, alpha=0.6)
    axes[0].set_ylabel(t["ylab"]); axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"pargarallynet-gains-{lang}.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"pargarallynet-gains-{lang}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)

os.makedirs(OUT, exist_ok=True)
for lang in ("en",):
    pipeline(lang); gains(lang)
print("ok")
