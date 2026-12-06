"""MCCFR with negative-regret pruning and Linear-CFR discounting, following
Algorithm 1 of the supplement of Brown & Sandholm (2019) (MCCFR-P).

Faithful parts
  * external-sampling traversal for the traverser P_i (all own actions explored,
    chance and opponent actions sampled from the regret-matched strategy);
  * regret update  R(I,a) += v(a) - v(sigma);
  * UPDATE-STRATEGY: P_i's own actions are sampled and counted, opponents' actions
    are enumerated; counters are the average strategy;
  * pruned traversal: an own action is skipped when R(I,a) <= C, in a fraction
    `prune_prob` of iterations after `prune_start`, except on the last betting
    round or when the action leads straight to a terminal node (text of the SM);
  * regrets floored at `floor` (< C, so pruned actions can recover);
  * Linear CFR: every `disc_interval` iterations until `disc_until`, regrets and
    average-strategy counters are multiplied by k/(k+1), k = t / disc_interval.

Adaptations (needed for toy games, documented in the report)
  * time (minutes) in the paper's schedule is replaced by iteration counts;
  * the paper keeps the average strategy only for the first betting round (later
    rounds are re-solved by search); we keep it for every round;
  * C and floor are scaled to the payoff range of the toy games.
"""
from __future__ import annotations
import time
import numpy as np
from numba import njit
from .cfr import regret_matching, average_strategy, evaluate


# NOTE: numba functions that are (transitively) recursive must not use cache=True:
# loading them from the on-disk cache segfaults.
@njit(cache=True)
def _sigma(R, I, na):
    out = np.empty(na)
    tot = 0.0
    for a in range(na):
        if R[I, a] > 0.0:
            tot += R[I, a]
    for a in range(na):
        out[a] = (max(R[I, a], 0.0) / tot) if tot > 0.0 else 1.0 / na
    return out


@njit(cache=True)
def _sample(p):
    r = np.random.random()
    acc = 0.0
    for a in range(p.shape[0]):
        acc += p[a]
        if r < acc:
            return a
    return p.shape[0] - 1


@njit
def traverse(v, i, ntype, nplayer, nstart, nact, child_idx, child_prob, ninfo,
             util, nlast, R, prune, C, floor, cnt):
    """TRAVERSE-MCCFR (prune=False) / TRAVERSE-MCCFR-P (prune=True)."""
    cnt[0] += 1
    t = ntype[v]
    if t == 2:
        return util[v, i]
    na = nact[v]
    s0 = nstart[v]
    if t == 1:
        a = _sample(child_prob[s0:s0 + na])
        return traverse(child_idx[s0 + a], i, ntype, nplayer, nstart, nact, child_idx,
                        child_prob, ninfo, util, nlast, R, prune, C, floor, cnt)
    I = ninfo[v]
    sig = _sigma(R, I, na)
    if nplayer[v] != i:
        a = _sample(sig)
        return traverse(child_idx[s0 + a], i, ntype, nplayer, nstart, nact, child_idx,
                        child_prob, ninfo, util, nlast, R, prune, C, floor, cnt)
    vals = np.zeros(na)
    expl = np.zeros(na, dtype=np.bool_)
    vnode = 0.0
    for a in range(na):
        c = child_idx[s0 + a]
        if prune and R[I, a] <= C and (not nlast[v]) and ntype[c] != 2:
            continue
        vals[a] = traverse(c, i, ntype, nplayer, nstart, nact, child_idx, child_prob,
                           ninfo, util, nlast, R, prune, C, floor, cnt)
        expl[a] = True
        vnode += sig[a] * vals[a]
    for a in range(na):
        if expl[a]:
            R[I, a] = max(R[I, a] + vals[a] - vnode, floor)
    return vnode


@njit
def update_strategy(v, i, ntype, nplayer, nstart, nact, child_idx, child_prob,
                    ninfo, R, S, cnt):
    """UPDATE-STRATEGY: counters of P_i's sampled actions."""
    cnt[1] += 1
    t = ntype[v]
    if t == 2:
        return
    na = nact[v]
    s0 = nstart[v]
    if t == 1:
        a = _sample(child_prob[s0:s0 + na])
        update_strategy(child_idx[s0 + a], i, ntype, nplayer, nstart, nact, child_idx,
                        child_prob, ninfo, R, S, cnt)
        return
    I = ninfo[v]
    if nplayer[v] == i:
        sig = _sigma(R, I, na)
        a = _sample(sig)
        S[I, a] += 1.0
        update_strategy(child_idx[s0 + a], i, ntype, nplayer, nstart, nact, child_idx,
                        child_prob, ninfo, R, S, cnt)
    else:
        for a in range(na):
            update_strategy(child_idx[s0 + a], i, ntype, nplayer, nstart, nact,
                            child_idx, child_prob, ninfo, R, S, cnt)


@njit
def mccfr_chunk(t0, t1, P, ntype, nplayer, nstart, nact, child_idx, child_prob, ninfo,
                util, nlast, R, S, strategy_interval, disc_interval, disc_until,
                prune_start, prune_prob, C, floor, cnt):
    for t in range(t0, t1 + 1):
        for i in range(P):
            if t % strategy_interval == 0:
                update_strategy(0, i, ntype, nplayer, nstart, nact, child_idx,
                                child_prob, ninfo, R, S, cnt)
            prune = False
            if t > prune_start and np.random.random() < prune_prob:
                prune = True
            traverse(0, i, ntype, nplayer, nstart, nact, child_idx, child_prob,
                     ninfo, util, nlast, R, prune, C, floor, cnt)
        if disc_interval > 0 and t % disc_interval == 0 and t <= disc_until:
            k = t // disc_interval
            d = k / (k + 1.0)
            R *= d
            S *= d


def run_mccfr(t, iters, *, strategy_interval=1, linear=True, disc_interval=None,
              disc_until=None, prune=False, prune_start=None, prune_prob=0.95,
              C=-50.0, floor=-60.0, seed=0, eval_points=40):
    """Run MCCFR(-P). Returns (average strategy, log) where each log entry is
    (iteration, nashconv, seconds, nodes_touched)."""
    np.random.seed(seed)
    _seed_numba(seed)
    R = np.zeros((t.num_info, t.amax))
    S = np.zeros((t.num_info, t.amax))
    cnt = np.zeros(2, dtype=np.int64)
    if linear:
        disc_interval = disc_interval or max(1, iters // 100)
        disc_until = disc_until or int(0.8 * iters)
    else:
        disc_interval, disc_until = 0, 0
    if prune:
        prune_start = iters // 20 if prune_start is None else prune_start
    else:
        prune_start = iters + 1
    pts = sorted(set(np.unique(np.geomspace(max(1, iters // 1000), iters, eval_points).astype(int))))
    log, done, t_run = [], 0, 0.0
    a = (t.ntype, t.nplayer, t.nstart, t.nact, t.child_idx, t.child_prob, t.ninfo,
         t.util, t.nlast)
    for p in pts:
        t_s = time.time()
        mccfr_chunk(done + 1, p, t.P, *a, R, S, strategy_interval, disc_interval,
                    disc_until, prune_start, prune_prob, C, floor, cnt)
        t_run += time.time() - t_s
        done = p
        avg = average_strategy(S, t.info_nact)
        _, _, nc = evaluate(t, avg)
        log.append((p, nc, t_run, int(cnt[0] + cnt[1])))
    return average_strategy(S, t.info_nact), log, R


@njit(cache=True)
def _seed_numba(s):
    np.random.seed(s)
