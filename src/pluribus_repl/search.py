"""Depth-limited search with biased continuation strategies (a one-step,
non-nested simplification of Algorithm 2 / Section 'Depth-limited search').

At the end of betting round 1 of Leduc (the depth limit), every player picks one
of four continuation strategies for the rest of the hand, without seeing the
other player's choice:
    0 blueprint, 1 fold x5, 2 call x5, 3 raise x5  (renormalised)
Leaf values are the exact expected payoffs of the remaining game when the two
players follow their chosen continuation strategies. The resulting subgame is
solved with CFR+; the solution replaces the blueprint for round 1 only."""
from __future__ import annotations
import numpy as np
from .tree import build_tree
from . import cfr

BIAS = 5.0


def info_labels(t):
    """action labels of every information set of the full tree."""
    labs = [None] * t.num_info
    for v in range(t.n):
        if t.ntype[v] == 0 and labs[t.ninfo[v]] is None:
            labs[t.ninfo[v]] = t.child_lab[t.nstart[v]:t.nstart[v] + t.nact[v]]
    return labs


def continuation_strategies(t, blueprint, num=4):
    labs = info_labels(t)
    out = [blueprint.copy()]
    for target in ("f", "c", "r"):
        s = blueprint.copy()
        for I in range(t.num_info):
            for a, lab in enumerate(labs[I]):
                if lab == target:
                    s[I, a] *= BIAS
            s[I, :t.info_nact[I]] /= s[I, :t.info_nact[I]].sum()
        out.append(s)
    return out[:num]


def leaf_tables(t, blueprint, num=4):
    """table[(cards, hist)] -> array K x K x P of payoffs."""
    conts = continuation_strategies(t, blueprint, num)
    K = len(conts)
    vals = {}
    for k0 in range(K):
        for k1 in range(K):
            strat = np.where((t.info_player == 0)[:, None], conts[k0], conts[k1])
            vals[(k0, k1)] = cfr.node_values(t.ntype, t.nstart, t.nact, t.child_idx,
                                              t.child_prob, t.ninfo, t.nplayer, t.util,
                                              strat, t.P)
    tab = {}
    for v in range(t.n):
        st = t.nstate[v]
        # chance node that deals the board: both private cards known, no board yet
        if t.ntype[v] == 1 and isinstance(st, tuple) and len(st) == 3 \
                and len(st[0]) == 2 and st[1] is None:
            arr = np.zeros((K, K, t.P))
            for (k0, k1), val in vals.items():
                arr[k0, k1] = val[v]
            tab[st] = arr
    return tab


def search_round1(game, t, blueprint, iters=3000, num=4):
    """Solve the depth-limited round-1 subgame; return a full-game strategy that
    uses the search solution in round 1 and the blueprint afterwards."""
    tab = leaf_tables(t, blueprint, num)
    ts = build_tree(game, cut=lambda s: tab.get(s.key()))
    avg_s, _ = cfr.run_cfr(ts, iters, "cfr+", eval_every=iters)
    combined = blueprint.copy()
    for key, I_s in ts.info_ids.items():
        if key[0] == "L" and key in t.info_ids:
            I = t.info_ids[key]
            combined[I, :t.info_nact[I]] = avg_s[I_s, :t.info_nact[I]]
    return combined, ts


def translate(t_full, t_abs, abs_avg):
    """Map a strategy of an action-abstracted game onto the full game.
    Actions missing in the abstraction get probability 0; information sets that do
    not exist in the abstraction (after a second raise) fall back to 'call'."""
    full_labs, abs_labs = info_labels(t_full), info_labels(t_abs)
    out = np.zeros((t_full.num_info, t_full.amax))
    for key, I in t_full.info_ids.items():
        labs = full_labs[I]
        if key in t_abs.info_ids:
            J = t_abs.info_ids[key]
            for a, lab in enumerate(labs):
                if lab in abs_labs[J]:
                    out[I, a] = abs_avg[J, abs_labs[J].index(lab)]
            s = out[I, :len(labs)].sum()
            out[I, :len(labs)] /= s
        else:
            out[I, labs.index("c")] = 1.0
    return out
