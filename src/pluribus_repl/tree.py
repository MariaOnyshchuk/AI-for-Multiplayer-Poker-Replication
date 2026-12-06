"""Flatten a game into arrays (pre-order, parent index < child index) so that
CFR / MCCFR / best-response code can run in numba."""
from __future__ import annotations
import numpy as np


class Tree:
    pass


def build_tree(game, cut=None):
    P = game.num_players
    ntype, nplayer, nstart, nact = [], [], [], []
    ninfo, util, ndepth, nlast, nstate = [], [], [], [], []
    child_idx, child_prob, child_lab = [], [], []
    info_ids, info_player, info_nact, info_keys = {}, [], [], []
    pending_children = {}

    def new_node():
        i = len(ntype)
        ntype.append(0); nplayer.append(-1); nstart.append(0); nact.append(0)
        ninfo.append(-1); util.append([0.0] * P); ndepth.append(0); nlast.append(False)
        nstate.append(None)
        return i

    def rec(s, depth):
        i = new_node()
        ndepth[i] = depth
        nstate[i] = s.key()
        k = s.kind()
        table = cut(s) if (cut is not None and k == "chance") else None
        if table is not None:
            # leaf of a depth-limited subgame: each player (blind to the other's
            # choice) picks one of the continuation strategies; payoff = table
            return rec_choice(i, s, table, depth)
        if k == "terminal":
            ntype[i] = 2
            util[i] = list(s.returns())
            return i
        if k == "chance":
            ntype[i] = 1
            outs = s.chance_outcomes()
            labs = [a for a, _ in outs]
            probs = [p for _, p in outs]
        else:
            ntype[i] = 0
            p = s.player()
            nplayer[i] = p
            labs = s.actions()
            probs = [0.0] * len(labs)
            key = s.info_key(p)
            if key not in info_ids:
                info_ids[key] = len(info_keys)
                info_keys.append(key)
                info_player.append(p)
                info_nact.append(len(labs))
            ninfo[i] = info_ids[key]
            nlast[i] = s.is_last_round()
        kids = [rec(s.apply(a), depth + 1) for a in labs]
        pending_children[i] = (kids, probs, labs)
        return i

    def info_id(key, p, n_act):
        if key not in info_ids:
            info_ids[key] = len(info_keys)
            info_keys.append(key); info_player.append(p); info_nact.append(n_act)
        return info_ids[key]

    def rec_choice(i, s, table, depth):
        K = table.shape[0]
        ntype[i] = 0; nplayer[i] = 0
        ninfo[i] = info_id(("C", 0, s.cards[0] // 2, s.hist), 0, K)
        kids0 = []
        for k0 in range(K):
            j = new_node(); ndepth[j] = depth + 1; nstate[j] = ("choice1", s.key(), k0)
            ntype[j] = 0; nplayer[j] = 1
            ninfo[j] = info_id(("C", 1, s.cards[1] // 2, s.hist), 1, K)
            kids1 = []
            for k1 in range(K):
                u = new_node(); ndepth[u] = depth + 2; nstate[u] = ("leaf", s.key(), k0, k1)
                ntype[u] = 2; util[u] = list(table[k0, k1])
                kids1.append(u)
            pending_children[j] = (kids1, [0.0] * K, [f"k{x}" for x in range(K)])
            kids0.append(j)
        pending_children[i] = (kids0, [0.0] * K, [f"k{x}" for x in range(K)])
        return i

    import sys
    sys.setrecursionlimit(10000)
    rec(game.initial(), 0)
    n = len(ntype)
    for i in range(n):
        if i in pending_children:
            kids, probs, labs = pending_children[i]
            nstart[i] = len(child_idx)
            nact[i] = len(kids)
            child_idx.extend(kids); child_prob.extend(probs); child_lab.extend(labs)
    t = Tree()
    t.game, t.P, t.n = game, P, n
    t.ntype = np.array(ntype, np.int8)
    t.nplayer = np.array(nplayer, np.int8)
    t.nstart = np.array(nstart, np.int64)
    t.nact = np.array(nact, np.int64)
    t.child_idx = np.array(child_idx, np.int64)
    t.child_prob = np.array(child_prob, np.float64)
    t.child_lab = child_lab
    t.ninfo = np.array(ninfo, np.int64)
    t.util = np.array(util, np.float64)
    t.ndepth = np.array(ndepth, np.int64)
    t.nlast = np.array(nlast, np.bool_)
    t.nstate = nstate
    t.num_info = len(info_keys)
    t.info_player = np.array(info_player, np.int64)
    t.info_nact = np.array(info_nact, np.int64)
    t.info_keys = info_keys
    t.amax = int(t.info_nact.max())
    t.info_ids = info_ids
    return t
