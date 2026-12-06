"""Full-tree CFR variants (vanilla, CFR+, Linear CFR) and exploitability.

Because the tree is stored in pre-order (parent < child), one CFR iteration is
two linear sweeps: a forward sweep computing reach probabilities and a backward
sweep computing counterfactual values / regrets. No recursion needed."""
from __future__ import annotations
import time
import numpy as np
from numba import njit


@njit(cache=True)
def regret_matching(R, nact):
    """CALCULATE-STRATEGY of the paper: strategy proportional to positive regret,
    uniform if no regret is positive."""
    I, A = R.shape
    S = np.zeros((I, A))
    for i in range(I):
        tot = 0.0
        for a in range(nact[i]):
            if R[i, a] > 0.0:
                tot += R[i, a]
        if tot > 0.0:
            for a in range(nact[i]):
                S[i, a] = max(R[i, a], 0.0) / tot
        else:
            for a in range(nact[i]):
                S[i, a] = 1.0 / nact[i]
    return S


@njit(cache=True)
def average_strategy(S, nact):
    I, A = S.shape
    out = np.zeros((I, A))
    for i in range(I):
        tot = 0.0
        for a in range(nact[i]):
            tot += S[i, a]
        for a in range(nact[i]):
            out[i, a] = S[i, a] / tot if tot > 0 else 1.0 / nact[i]
    return out


@njit(cache=True)
def cfr_pass(ntype, nplayer, nstart, nact, child_idx, child_prob, ninfo, util,
             strat, P, reg_d, avg_d):
    n = ntype.shape[0]
    reach = np.ones((n, P))
    creach = np.ones(n)
    for v in range(n):
        if ntype[v] == 0:
            p = nplayer[v]
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                for q in range(P):
                    reach[c, q] = reach[v, q]
                reach[c, p] = reach[v, p] * strat[ninfo[v], a]
                creach[c] = creach[v]
        elif ntype[v] == 1:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                for q in range(P):
                    reach[c, q] = reach[v, q]
                creach[c] = creach[v] * child_prob[nstart[v] + a]
    val = np.zeros((n, P))
    for v in range(n - 1, -1, -1):
        if ntype[v] == 2:
            for q in range(P):
                val[v, q] = util[v, q]
        elif ntype[v] == 1:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                for q in range(P):
                    val[v, q] += child_prob[nstart[v] + a] * val[c, q]
        else:
            p = nplayer[v]
            I = ninfo[v]
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                for q in range(P):
                    val[v, q] += strat[I, a] * val[c, q]
            opp = creach[v]
            for q in range(P):
                if q != p:
                    opp *= reach[v, q]
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                reg_d[I, a] += opp * (val[c, p] - val[v, p])
                avg_d[I, a] += reach[v, p] * strat[I, a]
    return val[0]


@njit(cache=True)
def best_response_value(ntype, nplayer, nstart, nact, child_idx, child_prob,
                        ninfo, util, ndepth, avg, P, br, num_info, amax):
    """Value (for player br) of a best response against the profile `avg`."""
    n = ntype.shape[0]
    oc = np.ones(n)  # reach of chance and all players other than br
    for v in range(n):
        if ntype[v] == 0:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                oc[c] = oc[v] if nplayer[v] == br else oc[v] * avg[ninfo[v], a]
        elif ntype[v] == 1:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                oc[c] = oc[v] * child_prob[nstart[v] + a]
    maxd = 0
    for v in range(n):
        if ndepth[v] > maxd:
            maxd = ndepth[v]
    val = np.zeros(n)
    best = -np.ones(num_info, dtype=np.int64)
    for d in range(maxd, -1, -1):
        cf = np.zeros((num_info, amax))
        for v in range(n):
            if ndepth[v] == d and ntype[v] == 0 and nplayer[v] == br:
                for a in range(nact[v]):
                    cf[ninfo[v], a] += oc[v] * val[child_idx[nstart[v] + a]]
        for v in range(n):
            if ndepth[v] == d and ntype[v] == 0 and nplayer[v] == br:
                I = ninfo[v]
                if best[I] < 0:
                    b = 0
                    for a in range(1, nact[v]):
                        if cf[I, a] > cf[I, b]:
                            b = a
                    best[I] = b
        for v in range(n):
            if ndepth[v] != d:
                continue
            if ntype[v] == 2:
                val[v] = util[v, br]
            elif ntype[v] == 1:
                s = 0.0
                for a in range(nact[v]):
                    s += child_prob[nstart[v] + a] * val[child_idx[nstart[v] + a]]
                val[v] = s
            elif nplayer[v] == br:
                val[v] = val[child_idx[nstart[v] + best[ninfo[v]]]]
            else:
                s = 0.0
                for a in range(nact[v]):
                    s += avg[ninfo[v], a] * val[child_idx[nstart[v] + a]]
                val[v] = s
    return val[0]


@njit(cache=True)
def profile_value(ntype, nplayer, nstart, nact, child_idx, child_prob, ninfo, util, avg, P):
    n = ntype.shape[0]
    val = np.zeros((n, P))
    for v in range(n - 1, -1, -1):
        if ntype[v] == 2:
            for q in range(P):
                val[v, q] = util[v, q]
        else:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                w = child_prob[nstart[v] + a] if ntype[v] == 1 else avg[ninfo[v], a]
                for q in range(P):
                    val[v, q] += w * val[c, q]
    return val[0]


def evaluate(t, avg):
    """Return (values, br_values, nashconv).
    nashconv = sum_i (BR_i(sigma_-i) - u_i(sigma)); for 2-player zero-sum games
    exploitability = nashconv / 2 (same convention as OpenSpiel)."""
    a = (t.ntype, t.nplayer, t.nstart, t.nact, t.child_idx, t.child_prob, t.ninfo, t.util)
    u = profile_value(*a, avg, t.P)
    br = np.array([best_response_value(*a, t.ndepth, avg, t.P, p, t.num_info, t.amax)
                   for p in range(t.P)])
    return u, br, float(np.sum(br - u))


def run_cfr(t, iters, variant="vanilla", eval_every=None, verbose=False):
    """variant: 'vanilla' | 'cfr+' | 'linear'.
    vanilla: uniform weights; cfr+: regrets floored at 0 and linear averaging;
    linear (Linear CFR, Brown & Sandholm 2019): iteration t weighted by t in both
    regrets and average strategy."""
    R = np.zeros((t.num_info, t.amax))
    S = np.zeros((t.num_info, t.amax))
    a = (t.ntype, t.nplayer, t.nstart, t.nact, t.child_idx, t.child_prob, t.ninfo, t.util)
    log = []
    t0 = time.time()
    eval_every = eval_every or max(1, iters // 50)
    for it in range(1, iters + 1):
        strat = regret_matching(R, t.info_nact)
        rd, ad = np.zeros_like(R), np.zeros_like(S)
        cfr_pass(*a, strat, t.P, rd, ad)
        if variant == "vanilla":
            R += rd; S += ad
        elif variant == "cfr+":
            R = np.maximum(R + rd, 0.0); S += it * ad
        elif variant == "linear":
            R += it * rd; S += it * ad
        else:
            raise ValueError(variant)
        if it % eval_every == 0 or it == iters:
            avg = average_strategy(S, t.info_nact)
            _, _, nc = evaluate(t, avg)
            log.append((it, nc, time.time() - t0, it * t.n))
            if verbose:
                print(variant, it, nc)
    return average_strategy(S, t.info_nact), log


@njit(cache=True)
def node_values(ntype, nstart, nact, child_idx, child_prob, ninfo, nplayer, util, strat, P):
    """Expected utility vector of every node's subtree under a (behavioural) profile
    `strat[info, action]` (used for the leaf values of depth-limited search)."""
    n = ntype.shape[0]
    val = np.zeros((n, P))
    for v in range(n - 1, -1, -1):
        if ntype[v] == 2:
            for q in range(P):
                val[v, q] = util[v, q]
        else:
            for a in range(nact[v]):
                c = child_idx[nstart[v] + a]
                w = child_prob[nstart[v] + a] if ntype[v] == 1 else strat[ninfo[v], a]
                for q in range(P):
                    val[v, q] += w * val[c, q]
    return val
