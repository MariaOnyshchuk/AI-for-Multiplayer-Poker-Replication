"""Behavioural statistics from the released hand histories: preflop limping and
donk betting, Pluribus vs the human professionals."""
import json, sys, collections


def streets(actions):
    cur, out = [], []
    for a in actions:
        p = a.split()
        if p[0] == "d" and p[1] == "db":
            out.append(cur); cur = []
        elif p[0] == "d":
            continue
        else:
            cur.append(p)
    out.append(cur)
    return out


def main(path, out_json):
    H = json.load(open(path))
    pre = collections.defaultdict(lambda: collections.Counter())   # who -> counts
    donk = collections.defaultdict(lambda: collections.Counter())
    for h in H:
        names = h["players"]
        isP = lambda k: names[k] == "Pluribus"
        who = lambda k: "Pluribus" if isP(k) else "humans"
        S = streets(h["actions"])
        folded = [False] * 6
        # ---- preflop: first voluntary action, 'limp' = call of the BB with no raise before
        raised, acted = False, set()
        for p in S[0]:
            k = int(p[0][1:]) - 1
            if k in acted:
                continue
            acted.add(k)
            seat = k            # 0=SB, 1=BB, 2..5 = UTG..BTN (blinds are seats 1,2)
            if k == 1 and p[1] == "cc" and not raised:
                continue         # BB checking its option is not a limp
            kind = "limp" if (p[1] == "cc" and not raised) else \
                   "raise" if p[1] == "cbr" else "fold" if p[1] == "f" else "call"
            tag = "SB" if k == 0 else "other"
            if p[1] == "cbr":
                raised = True
            pre[who(k)][(tag, kind)] += 1
            pre[who(k)][(tag, "n")] += 1
        # ---- donk bets
        last_aggr = None
        for p in S[0]:
            if p[1] == "cbr":
                last_aggr = int(p[0][1:]) - 1
        for p in S[0]:
            if p[1] == "f":
                folded[int(p[0][1:]) - 1] = True
        for si in range(1, len(S)):
            st = S[si]
            aggr = last_aggr
            new_aggr, bet_seen = None, False
            for p in st:
                k = int(p[0][1:]) - 1
                if p[1] == "f":
                    folded[k] = True
                if (not bet_seen) and aggr is not None and k != aggr and not folded[aggr] \
                        and k < aggr and p[1] in ("cc", "cbr"):
                    donk[who(k)]["opps"] += 1
                    if p[1] == "cbr":
                        donk[who(k)]["donk"] += 1
                if p[1] == "cbr":
                    bet_seen = True
                    new_aggr = k
            last_aggr = new_aggr if new_aggr is not None else None
    for w in ("Pluribus", "humans"):
        c = pre[w]
        print(f"[{w}] SB limp {c[('SB','limp')]}/{c[('SB','n')]} = {c[('SB','limp')]/max(1,c[('SB','n')]):.3f} ;"
              f" non-SB first-in limp {c[('other','limp')]}/{c[('other','n')]} = {c[('other','limp')]/max(1,c[('other','n')]):.3f}"
              f" ; open-raise {c[('other','raise')]/max(1,c[('other','n')]):.3f}")
    for w in ("Pluribus", "humans"):
        c = donk[w]
        print(f"[{w}] donk bets {c['donk']}/{c['opps']} = {c['donk']/max(1,c['opps']):.4f}")
    json.dump({w: {"pre": {str(k): v for k, v in pre[w].items()}, "donk": dict(donk[w])} for w in pre},
              open(out_json, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
