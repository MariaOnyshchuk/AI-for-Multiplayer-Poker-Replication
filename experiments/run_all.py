"""Run experiments E1-E7 and write CSV/JSON to results/. Usage: python run_all.py [E1 E2 ...]"""
import sys, os, json, csv, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy import stats
from pluribus_repl.games import Kuhn, Leduc
from pluribus_repl.tree import build_tree
from pluribus_repl import cfr, mccfr, search

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
want = set(sys.argv[1:]) or {"E1", "E2", "E3", "E4", "E5", "E6", "E7"}


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def full_tree_logs(t, variants, iters, every):
    rows = []
    for v in variants:
        avg, log = cfr.run_cfr(t, iters, v, eval_every=every)
        rows += [(v, it, nc, sec, nodes) for it, nc, sec, nodes in log]
    return rows


if "E1" in want:   # Kuhn poker: correctness check against the known solution
    t = build_tree(Kuhn(2))
    rows = full_tree_logs(t, ["vanilla", "cfr+", "linear"], 100000, 1000)
    write("E1_kuhn_curves.csv", ["variant", "iter", "nashconv", "sec", "nodes"], rows)
    avg, _ = cfr.run_cfr(t, 100000, "cfr+", eval_every=100000)
    u, br, nc = cfr.evaluate(t, avg)
    strat = {str(k): [round(float(x), 4) for x in avg[i, :t.info_nact[i]]]
             for k, i in t.info_ids.items()}
    json.dump(dict(value_p0=float(u[0]), analytic=-1 / 18, nashconv=nc, strategy=strat),
              open(os.path.join(OUT, "E1_kuhn_solution.json"), "w"), indent=1)
    print("E1 done: value", u[0], "(analytic %.5f)" % (-1 / 18), "nashconv", nc)

if "E2" in want:   # Leduc: CFR vs CFR+ vs Linear CFR (full tree)
    t = build_tree(Leduc())
    rows = full_tree_logs(t, ["vanilla", "cfr+", "linear"], 20000, 200)
    write("E2_leduc_cfr_variants.csv", ["variant", "iter", "nashconv", "sec", "nodes"], rows)
    avg, _ = cfr.run_cfr(t, 20000, "cfr+", eval_every=20000)
    print("E2 done: leduc value p0", cfr.evaluate(t, avg)[0][0], "(literature about -0.0856)")

if "E3" in want:   # external-sampling MCCFR vs MCCFR + linear vs MCCFR-P
    t = build_tree(Leduc())
    rows = []
    cfgs = {"mccfr": dict(linear=False), "mccfr+linear": dict(linear=True),
            "mccfr-P (linear+pruning)": dict(linear=True, prune=True, C=-300.0, floor=-310.0)}
    for name, kw in cfgs.items():
        for seed in range(3):
            _, log, _ = mccfr.run_mccfr(t, 3_000_000, seed=seed, **kw)
            rows += [(name, seed, it, nc, sec, nodes) for it, nc, sec, nodes in log]
            print("E3", name, seed, "final nashconv %.4f" % log[-1][1], flush=True)
    write("E3_leduc_mccfr.csv", ["variant", "seed", "iter", "nashconv", "sec", "nodes"], rows)

if "E4" in want:   # pruning threshold sweep
    t = build_tree(Leduc())
    rows = []
    base = {}
    for C in [None, -30.0, -100.0, -300.0, -1000.0]:
        for seed in range(3):
            kw = dict(linear=True, prune=C is not None)
            if C is not None:
                kw.update(C=C, floor=C - 10.0)
            _, log, _ = mccfr.run_mccfr(t, 2_000_000, seed=seed, **kw)
            it, nc, sec, nodes = log[-1]
            rows.append(("none" if C is None else C, seed, nc, sec, nodes))
            print("E4 C=", C, seed, "nashconv %.4f nodes %.3e" % (nc, nodes), flush=True)
    write("E4_pruning_sweep.csv", ["C", "seed", "nashconv", "sec", "nodes"], rows)

if "E5" in want:   # action abstraction + depth-limited search
    g, ga = Leduc(), Leduc(max_raises=1)
    t, ta = build_tree(g), build_tree(ga)
    rows = []
    # (a) blueprint solved in the *full* game: search should not help
    for it in (100, 1000, 20000):
        bp, _ = cfr.run_cfr(t, it, "cfr+", eval_every=it)
        r = [cfr.evaluate(t, bp)[2]]
        for K in (1, 2, 4):
            comb, _ = search.search_round1(g, t, bp, iters=3000, num=K)
            r.append(cfr.evaluate(t, comb)[2])
        rows.append(("full-game blueprint", it, *r))
    # (b) blueprint solved in the action-abstracted game (max 1 raise / round)
    for it in (100, 1000, 20000):
        av, _ = cfr.run_cfr(ta, it, "cfr+", eval_every=it)
        bp = search.translate(t, ta, av)
        r = [cfr.evaluate(t, bp)[2]]
        for K in (1, 2, 4):
            comb, _ = search.search_round1(g, t, bp, iters=3000, num=K)
            r.append(cfr.evaluate(t, comb)[2])
        rows.append(("abstracted blueprint", it, *r))
    write("E5_search.csv", ["blueprint", "blueprint_iters", "nashconv_blueprint",
                            "search_K1", "search_K2", "search_K4"], rows)
    for r in rows: print("E5", r)

if "E6" in want:   # 3-player Kuhn: convergence without a guarantee
    t = build_tree(Kuhn(3))
    rows = full_tree_logs(t, ["vanilla", "cfr+", "linear"], 50000, 500)
    write("E6_kuhn3_cfr.csv", ["variant", "iter", "nashconv", "sec", "nodes"], rows)
    rows = []
    for seed in range(3):
        _, log, _ = mccfr.run_mccfr(t, 2_000_000, seed=seed, linear=True)
        rows += [("mccfr+linear", seed, it, nc, sec, nodes) for it, nc, sec, nodes in log]
    write("E6_kuhn3_mccfr.csv", ["variant", "seed", "iter", "nashconv", "sec", "nodes"], rows)
    print("E6 done")

if "E7" in want:   # head-to-head, paper-style statistics (mean, SE, one-tailed p)
    t = build_tree(Kuhn(3))
    avg, _ = cfr.run_cfr(t, 50000, "cfr+", eval_every=50000)
    labs = search.info_labels(t)

    def fixed(kind):
        s = np.zeros((t.num_info, t.amax))
        for I in range(t.num_info):
            L = labs[I]
            for a, lab in enumerate(L):
                if kind == "random": s[I, a] = 1.0 / len(L)
                elif kind == "aggressive": s[I, a] = 1.0 if lab in ("b", "c") else 0.0
                elif kind == "passive": s[I, a] = 1.0 if lab in ("p", "f") else 0.0
        return s
    agents = {"cfr": avg, "random": fixed("random"), "aggressive": fixed("aggressive"),
              "passive": fixed("passive")}

    def play(strats, n, rng):
        out = np.zeros((n, 3))
        for h in range(n):
            v = 0
            while t.ntype[v] != 2:
                s0, na = t.nstart[v], t.nact[v]
                if t.ntype[v] == 1:
                    p = t.child_prob[s0:s0 + na]
                else:
                    p = strats[t.nplayer[v]][t.ninfo[v], :na]
                v = t.child_idx[s0 + rng.choice(na, p=p / p.sum())]
            out[h] = t.util[v]
        return out

    rng = np.random.default_rng(0)
    rows = []
    N = 30000
    for opp in [("random", "random"), ("aggressive", "aggressive"), ("passive", "passive"),
                ("random", "aggressive"), ("random", "passive"), ("aggressive", "passive")]:
        res = []
        for seat in range(3):   # rotate the CFR agent through all seats
            others = list(opp)
            st = [agents[others.pop(0)] if q != seat else agents["cfr"] for q in range(3)]
            res.append(play(st, N // 3, rng)[:, seat])
        x = np.concatenate(res)
        m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
        rows.append(("cfr vs " + "+".join(opp), len(x), m, se, 1 - stats.norm.cdf(m / se)))
        print("E7", rows[-1])
    # self-play: every seat the same CFR profile, zero-sum => mean 0
    write("E7_kuhn3_headtohead.csv", ["match", "hands", "mean_ante_per_hand", "se", "p_one_tailed"], rows)
print("finished", sorted(want))
