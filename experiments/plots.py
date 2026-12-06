"""Figures for the report. Palette: validated categorical slots 1-4 in fixed order
(blue, orange, aqua, yellow); identity is also carried by direct labels, line style
and markers (the light-mode contrast WARN of slots 2-4 requires this relief)."""
import os, json, csv, math, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
os.makedirs(F, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STY = ["-", "--", ":", "-."]
MK = ["o", "s", "^", "D"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 200})


def read(name):
    with open(os.path.join(R, name)) as f:
        return list(csv.DictReader(f))


def fig_ax(w=6.4, h=3.8):
    f, ax = plt.subplots(figsize=(w, h))
    return f, ax


_pending = []


def label_end(ax, x, y, text, color, dy=1.0):
    _pending.append((ax, x, y, text))


def flush_labels():
    """place end labels, pushing neighbours apart by >= 11 px so they never collide"""
    from itertools import groupby
    for ax, grp in groupby(sorted(_pending, key=lambda t: id(t[0])), key=lambda t: t[0]):
        items = list(grp)
        pts = sorted([(ax.transData.transform((x, y))[1], x, y, text) for _, x, y, text in items])
        ys = [p[0] for p in pts]
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < 22:
                ys[i] = ys[i - 1] + 22
        for (y0, x, y, text), yy in zip(pts, ys):
            ax.annotate(text, (x, y), xytext=(6, (yy - y0) / 2.0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")
    _pending.clear()


def save(f, name):
    flush_labels()
    f.tight_layout()
    f.savefig(os.path.join(F, name))
    plt.close(f)


def curves(rows, key_x, series_key, order, ax, labels=None, seeds=False, lw=1.8):
    for k, name in enumerate(order):
        rr = [r for r in rows if r[series_key] == name]
        if not rr:
            continue
        xs = sorted(set(float(r[key_x]) for r in rr))
        ys = []
        lo, hi = [], []
        for x in xs:
            v = [float(r["nashconv"]) for r in rr if float(r[key_x]) == x]
            ys.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
        ax.plot(xs, ys, STY[k], color=C[k], lw=lw, marker=MK[k], markevery=max(1, len(xs) // 8),
                ms=4.5, mec="white", mew=0.8)
        if seeds and max(hi) > 0:
            ax.fill_between(xs, lo, hi, color=C[k], alpha=0.15, lw=0)
        label_end(ax, xs[-1], ys[-1], (labels or {}).get(name, name), C[k])


# ---------------- E1, E2 ----------------
for fn, title, name in (("E1_kuhn_curves.csv", "Kuhn poker (2 players)", "fig_E1_kuhn.png"),
                        ("E2_leduc_cfr_variants.csv", "Leduc Hold'em (2 players)", "fig_E2_leduc.png")):
    if not os.path.exists(os.path.join(R, fn)):
        continue
    rows = read(fn)
    f, ax = fig_ax()
    curves(rows, "iter", "variant", ["vanilla", "cfr+", "linear"], ax,
           {"vanilla": "CFR", "cfr+": "CFR+", "linear": "Linear CFR"})
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iterations"); ax.set_ylabel("NashConv (utility units)")
    ax.set_title(title + ": full-tree CFR variants", loc="left", fontsize=11, color=INK)
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    save(f, name)

# ---------------- E3 ----------------
if os.path.exists(os.path.join(R, "E3_leduc_mccfr.csv")):
    m = read("E3_leduc_mccfr.csv")
    e2 = read("E2_leduc_cfr_variants.csv")
    f, ax = fig_ax(7.0, 4.0)
    order = ["mccfr", "mccfr+linear", "mccfr-P (linear+pruning)"]
    curves(m, "nodes", "variant", order, ax,
           {"mccfr": "ES-MCCFR", "mccfr+linear": "+ Linear CFR", "mccfr-P (linear+pruning)": "MCCFR-P"},
           seeds=True)
    rows = [r for r in e2 if r["variant"] == "cfr+"]
    ax.plot([float(r["nodes"]) for r in rows], [float(r["nashconv"]) for r in rows], STY[3],
            color=C[3], lw=1.8, marker=MK[3], markevery=max(1, len(rows) // 8), ms=4.5, mec="white")
    label_end(ax, float(rows[-1]["nodes"]), float(rows[-1]["nashconv"]), "full-tree CFR+", C[3])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nodes touched (work)"); ax.set_ylabel("NashConv")
    ax.set_title("Leduc: sampling vs full traversal, same amount of work", loc="left", fontsize=11, color=INK)
    ax.set_xlim(right=ax.get_xlim()[1] * 12)
    save(f, "fig_E3_mccfr.png")

# ---------------- E4 ----------------
if os.path.exists(os.path.join(R, "E4_pruning_sweep.csv")):
    rows = read("E4_pruning_sweep.csv")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["C"]].append(r)
    base_nodes = np.mean([float(r["nodes"]) for r in by["none"]])
    f, ax = fig_ax(6.4, 3.8)
    for k, key in enumerate(["none", "-1000.0", "-300.0", "-100.0", "-30.0"]):
        if key not in by:
            continue
        xs = [100 * float(r["nodes"]) / base_nodes for r in by[key]]
        ys = [float(r["nashconv"]) for r in by[key]]
        ax.scatter(xs, ys, s=28, color=C[0] if key == "none" else C[1], zorder=3,
                   edgecolor="white", linewidth=0.8)
        ax.annotate("no pruning" if key == "none" else f"C = {float(key):.0f}",
                    (np.mean(xs), np.mean(ys)), xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("work relative to unpruned run (%)"); ax.set_ylabel("NashConv after 2M iterations")
    ax.set_title("Negative-regret pruning: work saved vs quality (3 seeds each)", loc="left", fontsize=11, color=INK)
    save(f, "fig_E4_pruning.png")

# ---------------- E5 ----------------
if os.path.exists(os.path.join(R, "E5_search.csv")):
    rows = read("E5_search.csv")
    f, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=False)
    for ax, kind in zip(axes, ["full-game blueprint", "abstracted blueprint"]):
        rr = [r for r in rows if r["blueprint"] == kind]
        x = np.arange(len(rr)); w = 0.2
        cols = ["nashconv_blueprint", "search_K1", "search_K2", "search_K4"]
        labs = ["blueprint", "+ search, K=1", "+ search, K=2", "+ search, K=4"]
        for k, (cname, lab) in enumerate(zip(cols, labs)):
            ys = [float(r[cname]) for r in rr]
            ax.bar(x + (k - 1.5) * w, ys, w * 0.92, color=C[k], label=lab)
        ax.set_xticks(x); ax.set_xticklabels([f"{r['blueprint_iters']} it" for r in rr])
        ax.set_xlabel("blueprint training (CFR+ iterations)")
        ax.set_title(kind, loc="left", fontsize=10.5, color=INK)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NashConv in the full game (log scale)")
    axes[1].set_ylabel("NashConv in the full game")
    axes[1].set_ylim(0, 2.4)
    h, l = axes[0].get_legend_handles_labels()
    f.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4)
    f.tight_layout(rect=(0, 0.07, 1, 1))
    flush_labels()
    f.savefig(os.path.join(F, "fig_E5_search.png")); plt.close(f)

# ---------------- E6 ----------------
if os.path.exists(os.path.join(R, "E6_kuhn3_cfr.csv")):
    rows = read("E6_kuhn3_cfr.csv")
    f, ax = fig_ax()
    curves(rows, "iter", "variant", ["vanilla", "cfr+", "linear"], ax,
           {"vanilla": "CFR", "cfr+": "CFR+", "linear": "Linear CFR"})
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iterations"); ax.set_ylabel("NashConv")
    ax.set_title("3-player Kuhn: CFR variants", loc="left", fontsize=11, color=INK)
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    save(f, "fig_E6_kuhn3.png")

# ---------------- Part B ----------------
hp = os.path.join(R, "partB_allin_ev.json")
if os.path.exists(hp):
    d = json.load(open(hp))["res"]
    hc = json.load(open(os.path.join(R, "partB_holecard.json")))["out"]
    act = np.array([x["actual"] for x in d], float); ev = np.array([x["ev"] for x in d], float)
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a)) / 100 * 1000
    mm = lambda a: a.mean() / 100 * 1000
    items = [("raw result in the released logs", mm(act), se(act), C[0]),
             ("+ all-in EV (chance after all-in)", mm(ev), se(ev), C[0]),
             ("+ hole-card control variate", hc["all-in EV + hole-card control"][0],
              hc["all-in EV + hole-card control"][1], C[0]),
             ("paper: AIVAT (5H+1AI)", 47.7, 25.0, C[1])]
    f, ax = fig_ax(7.2, 3.3)
    for k, (name, m_, s_, col) in enumerate(items):
        y = len(items) - 1 - k
        ax.errorbar(m_, y, xerr=1.96 * s_, fmt="o" if col == C[0] else "s", color=col, ms=7, mec="white",
                    mew=1, capsize=3, lw=1.8)
        ax.annotate(f"{m_:+.0f}  (SE {s_:.0f})", (m_, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i[0] for i in items][::-1])
    ax.set_xlabel("Pluribus win rate, mbb/hand (bars: 95% interval)")
    ax.grid(axis="y", visible=False)
    ax.set_title("10,000 released hands vs the published estimate", loc="left", fontsize=11, color=INK, pad=16)
    ax.set_ylim(-0.5, len(items) - 0.2)
    save(f, "fig_B_winrate.png")

    f, ax = fig_ax(7.2, 3.4)
    ax.plot(np.cumsum(act) / 100, color=C[0], lw=1.6, ls=STY[0])
    ax.plot(np.cumsum(ev) / 100, color=C[1], lw=1.6, ls=STY[1])
    ax.axhline(0, color=MUTED, lw=1)
    label_end(ax, len(act), np.cumsum(act)[-1] / 100, "raw", C[0])
    label_end(ax, len(act), np.cumsum(ev)[-1] / 100, "all-in EV", C[1])
    ax.set_xlim(right=len(act) * 1.12)
    ax.set_xlabel("hand number"); ax.set_ylabel("Pluribus cumulative result (big blinds)")
    ax.set_title("Cumulative result over the 10,000 hands", loc="left", fontsize=11, color=INK)
    save(f, "fig_B_cumulative.png")
print("figures written to", F)
