"""Second chance-event correction: a control variate based on the strength of
Pluribus' own hole cards.

f(hole) = preflop equity against one random hand (Monte Carlo, per 169 starting-hand
classes). Under uniform dealing E[f] is known exactly (average over all 1326 combos),
so  adjusted = payoff - beta * (f - E[f])  is unbiased up to the estimation of beta
(beta from OLS on the same sample; the bias is O(1/n) and is reported as 'in-sample')."""
import json, sys, random, math, itertools
import numpy as np
from scipy import stats
from pokerkit import StandardHighHand

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]
RANKS = "23456789TJQKA"


def cls(c1, c2):
    r1, r2 = sorted((RANKS.index(c1[0]), RANKS.index(c2[0])), reverse=True)
    return (r1, r2, c1[1] == c2[1] if r1 != r2 else None)


def class_equity(n=500, seed=1):
    rng = random.Random(seed)
    table = {}
    for c1, c2 in itertools.combinations(DECK, 2):
        k = cls(c1, c2)
        if k in table:
            continue
        wins = 0.0
        rest = [c for c in DECK if c not in (c1, c2)]
        for _ in range(n):
            s = rng.sample(rest, 7)
            a = StandardHighHand.from_game(c1 + c2, "".join(s[2:7]))
            b = StandardHighHand.from_game("".join(s[0:2]), "".join(s[2:7]))
            wins += 1.0 if a > b else 0.5 if a == b else 0.0
        table[k] = wins / n
    return table


def main(hands_json, allin_json, out_json):
    H = json.load(open(hands_json))
    A = json.load(open(allin_json))["res"]
    tab = class_equity()
    # exact expectation over the 1326 combos
    Ef = np.mean([tab[cls(a, b)] for a, b in itertools.combinations(DECK, 2)])
    f, y = [], []
    for h, r in zip(H, A):
        seat = h["players"].index("Pluribus")
        hole = None
        for a in h["actions"]:
            p = a.split()
            if p[0] == "d" and p[1] == "dh" and int(p[2][1:]) - 1 == seat:
                hole = [p[3][:2], p[3][2:4]]
                break
        f.append(tab[cls(*hole)] - Ef)
        y.append(r["ev"])
    f, y = np.array(f), np.array(y)
    beta = np.cov(f, y)[0, 1] / np.var(f, ddof=1)
    adj = y - beta * f
    n = len(y)
    out = {}
    for name, a in (("all-in EV", y), ("all-in EV + hole-card control", adj)):
        m = a.mean() / 100 * 1000
        se = a.std(ddof=1) / math.sqrt(n) / 100 * 1000
        out[name] = (m, se, 1 - stats.norm.cdf(m / se))
        print(f"{name:32s} {m:7.1f} mbb/hand  SE {se:5.1f}  p {out[name][2]:.3f}")
    print("mean hole-card equity of Pluribus %.4f vs expected %.4f  (z = %.2f)" %
          (f.mean() + Ef, Ef, f.mean() / (f.std(ddof=1) / math.sqrt(n))))
    print("beta (chips per unit equity): %.1f" % beta)
    json.dump(dict(out=out, beta=beta), open(out_json, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
