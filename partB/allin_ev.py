"""All-in EV adjustment of Pluribus' result in the released hand histories.

For every hand in which Pluribus is still contesting the pot when the last betting
action has been taken but board cards remain to be dealt ("all-in lock"), the
realised payoff is replaced by its expectation over the unseen board cards,
conditional on all hole cards. This is a *chance-event-only* variance reduction
(a weak relative of AIVAT, which additionally uses the players' strategies).
It is unbiased: E[adjusted] = E[raw]."""
import json, sys, itertools, random, math, collections
import numpy as np
from pokerkit import StandardHighHand

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def parse(h):
    """Return dict with hole cards, board (list of cards in order of dealing),
    folded set at lock, contributions at lock, number of board cards visible at lock."""
    n = 6
    start = h["start"]
    street_bet = list(h["blinds"])
    total = [0] * n
    folded = [False] * n
    hole = [None] * n
    board, board_at_lock = [], None
    last_act = max(i for i, a in enumerate(h["actions"]) if a.split()[0] != "d" and a.split()[1] in ("f", "cc", "cbr"))
    lock_state = None
    for i, a in enumerate(h["actions"]):
        p = a.split()
        if p[0] == "d" and p[1] == "dh":
            hole[int(p[2][1:]) - 1] = [p[3][k:k + 2] for k in range(0, len(p[3]), 2)]
        elif p[0] == "d" and p[1] == "db":
            for b in range(0, len(p[2]), 2):
                board.append(p[2][b:b + 2])
            for k in range(n):
                total[k] += street_bet[k]
            street_bet = [0] * n
        else:
            k = int(p[0][1:]) - 1
            if p[1] == "f":
                folded[k] = True
            elif p[1] == "cc":
                cap = start[k] - total[k]
                street_bet[k] = min(max(street_bet), cap)
            elif p[1] == "cbr":
                street_bet[k] = int(p[2])
            # 'sm' = show/muck: no chips move
        if i == last_act:
            lock_state = (list(total), list(street_bet), list(folded), len(board))
    fin_total = [total[k] + street_bet[k] for k in range(n)]
    lt, ls, lf, nb = lock_state
    # contributions at the end of betting = totals of closed streets + open street bets
    contrib = [lt[k] + ls[k] for k in range(n)]
    # refund of an uncalled bet
    order = sorted(range(n), key=lambda k: -contrib[k])
    if contrib[order[0]] > contrib[order[1]]:
        contrib[order[0]] = contrib[order[1]]
    return dict(hole=hole, board=board, nb_lock=nb, folded=lf, contrib=contrib)


def payout(contrib, folded, hole, board7):
    """net result per seat for a complete 5-card board (side pots, ties split)."""
    n = len(contrib)
    elig = [k for k in range(n) if not folded[k]]
    strength = {k: StandardHighHand.from_game("".join(hole[k]), "".join(board7)) for k in elig}
    win = [0.0] * n
    levels = sorted(set(c for c in contrib if c > 0))
    prev = 0
    for L in levels:
        layer = sum(min(c, L) - min(c, prev) for c in contrib)
        cands = [k for k in elig if contrib[k] >= L]
        if cands:
            best = max(strength[k] for k in cands)
            ws = [k for k in cands if strength[k] == best]
            for k in ws:
                win[k] += layer / len(ws)
        prev = L
    return [win[k] - contrib[k] for k in range(n)]


def ev_for_hand(info, seat, rng, max_enum=1200, samples=400):
    board = info["board"]
    seen = list(board[:info["nb_lock"]])
    used = set(seen) | {c for hc in info["hole"] if hc for c in hc}
    rest = [c for c in DECK if c not in used]
    need = 5 - len(seen)
    combos = None
    from math import comb
    if comb(len(rest), need) <= max_enum:
        combos = itertools.combinations(rest, need)
        cnt = comb(len(rest), need)
    else:
        combos = (rng.sample(rest, need) for _ in range(samples))
        cnt = samples
    tot = 0.0
    for extra in combos:
        tot += payout(info["contrib"], info["folded"], info["hole"], seen + list(extra))[seat]
    return tot / cnt


def main(hands_json, out_json, limit=None, seed=0):
    H = json.load(open(hands_json))
    rng = random.Random(seed)
    res, checked, bad = [], 0, 0
    for idx, h in enumerate(H):
        seat = h["players"].index("Pluribus")
        actual = h["fin"][seat] - h["start"][seat]
        info = parse(h)
        lock = (info["nb_lock"] < 5) and (not info["folded"][seat]) and \
               sum(1 for f in info["folded"] if not f) >= 2
        # engine validation on every hand that reaches a full board and a showdown
        if len(info["board"]) == 5 and sum(1 for f in info["folded"] if not f) >= 2:
            pay = payout(info["contrib"], info["folded"], info["hole"], info["board"])
            checked += 1
            if abs(pay[seat] - actual) > 1.0:
                bad += 1
        ev = actual
        if lock:
            ev = ev_for_hand(info, seat, rng)
        res.append(dict(i=idx, actual=actual, ev=ev, lock=bool(lock)))
        if limit and idx + 1 >= limit:
            break
    json.dump(dict(res=res, checked=checked, mismatches=bad), open(out_json, "w"))
    print("hands", len(res), "locked", sum(r["lock"] for r in res), "engine check", checked, "mismatches", bad)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
