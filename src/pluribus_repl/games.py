"""Small imperfect-information poker games used to study the algorithms of
Brown & Sandholm (2019): N-player Kuhn poker and 2-player Leduc Hold'em.

Every game exposes the same minimal interface (used by tree.build_tree):
    num_players, initial()                      -> initial state
    state.kind()                                -> 'chance' | 'player' | 'terminal'
    state.player()                              -> acting player (if 'player')
    state.actions()                             -> list of action labels
    state.chance_outcomes()                     -> list of (label, prob)
    state.apply(label)                          -> child state
    state.returns()                             -> utility vector (terminal)
    state.info_key(player)                      -> hashable information-set key
    state.is_last_round()                       -> bool (for the pruning exceptions)
    state.key()                                 -> hashable history key
"""
from __future__ import annotations


# --------------------------------------------------------------------------- #
# N-player Kuhn poker
# --------------------------------------------------------------------------- #
class KuhnState:
    __slots__ = ("g", "cards", "hist")

    def __init__(self, g, cards=(), hist=""):
        self.g, self.cards, self.hist = g, cards, hist

    # --- betting-structure helpers -------------------------------------- #
    def _bettor(self):
        i = self.hist.find("b")
        return None if i < 0 else i

    def _responders(self):
        k, n = self._bettor(), self.g.num_players
        return [(k + 1 + j) % n for j in range(n - 1)]

    def kind(self):
        n = self.g.num_players
        if len(self.cards) < n:
            return "chance"
        k = self._bettor()
        if k is None:
            return "terminal" if len(self.hist) == n else "player"
        return "terminal" if len(self.hist) - (k + 1) == n - 1 else "player"

    def player(self):
        k = self._bettor()
        if k is None:
            return len(self.hist)
        return self._responders()[len(self.hist) - (k + 1)]

    def actions(self):
        return ["p", "b"] if self._bettor() is None else ["f", "c"]

    def chance_outcomes(self):
        left = [c for c in range(self.g.num_players + 1) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def apply(self, a):
        if self.kind() == "chance":
            return KuhnState(self.g, self.cards + (a,), self.hist)
        return KuhnState(self.g, self.cards, self.hist + a)

    def returns(self):
        n, k = self.g.num_players, self._bettor()
        contrib = [1] * n
        if k is None:
            contenders = list(range(n))
        else:
            contenders = [k]
            contrib[k] += 1
            for r, a in zip(self._responders(), self.hist[k + 1:]):
                if a == "c":
                    contrib[r] += 1
                    contenders.append(r)
        pot = sum(contrib)
        w = max(contenders, key=lambda p: self.cards[p])
        return [(pot - contrib[w]) if p == w else -contrib[p] for p in range(n)]

    def info_key(self, p):
        return ("K", p, self.cards[p], self.hist)

    def is_last_round(self):
        return True

    def key(self):
        return (self.cards, self.hist)


class Kuhn:
    def __init__(self, num_players=2):
        self.num_players = num_players
        self.name = f"kuhn{num_players}"

    def initial(self):
        return KuhnState(self)


# --------------------------------------------------------------------------- #
# 2-player Leduc Hold'em
# --------------------------------------------------------------------------- #
class LeducState:
    """6 cards (3 ranks x 2 suits); ante 1; two betting rounds with raise sizes
    2 and 4; at most 2 raises per round. A pair with the board wins, otherwise
    the higher rank wins. Information sets use ranks only (suits are irrelevant)."""
    __slots__ = ("g", "cards", "board", "rnd", "hist", "contrib", "nraise",
                 "nact", "turn", "folded", "done")

    def __init__(self, g, cards=(), board=None, rnd=0, hist="", contrib=(1, 1),
                 nraise=0, nact=0, turn=0, folded=None, done=False):
        self.g, self.cards, self.board, self.rnd = g, cards, board, rnd
        self.hist, self.contrib, self.nraise = hist, contrib, nraise
        self.nact, self.turn, self.folded, self.done = nact, turn, folded, done

    def kind(self):
        if len(self.cards) < 2:
            return "chance"
        if self.done or self.folded is not None:
            return "terminal"
        if self.rnd == 1 and self.board is None:
            return "chance"
        return "player"

    def player(self):
        return self.turn

    def actions(self):
        a = ["c"]
        if self.contrib[0] != self.contrib[1]:
            a.insert(0, "f")
        if self.nraise < self.g.max_raises:
            a.append("r")
        return a

    def chance_outcomes(self):
        used = set(self.cards) | ({self.board} if self.board is not None else set())
        left = [c for c in range(6) if c not in used]
        return [(c, 1.0 / len(left)) for c in left]

    def apply(self, a):
        if self.kind() == "chance":
            if len(self.cards) < 2:
                return LeducState(self.g, self.cards + (a,), None, 0, "", (1, 1), 0, 0, 0)
            return LeducState(self.g, self.cards, a, 1, self.hist + "|", self.contrib, 0, 0, 0)
        p, c = self.turn, list(self.contrib)
        h, nr, na = self.hist + a, self.nraise, self.nact + 1
        if a == "f":
            return LeducState(self.g, self.cards, self.board, self.rnd, h, tuple(c), nr, na, p, folded=p)
        if a == "r":
            c[p] = max(c) + (2 if self.rnd == 0 else 4)
            nr += 1
        else:
            c[p] = max(c)
        if a == "c" and c[0] == c[1] and (na >= 2 or nr > 0):
            # betting round closes
            if self.rnd == 1:
                return LeducState(self.g, self.cards, self.board, 1, h, tuple(c), nr, na, p, done=True)
            return LeducState(self.g, self.cards, None, 1, h, tuple(c), 0, 0, 0)
        return LeducState(self.g, self.cards, self.board, self.rnd, h, tuple(c), nr, na, 1 - p)

    def returns(self):
        if self.folded is not None:
            return self._fold(1 - self.folded)
        r = [x // 2 for x in self.cards]
        b = self.board // 2
        s = [(2 if r[q] == b else 0) * 10 + r[q] for q in (0, 1)]
        if s[0] == s[1]:
            return [0.0, 0.0]
        w = 0 if s[0] > s[1] else 1
        return self._fold(w)

    def _fold(self, w):
        c = self.contrib
        out = [0.0, 0.0]
        out[w], out[1 - w] = c[1 - w], -c[1 - w]
        return out

    def info_key(self, p):
        rb = None if self.board is None else self.board // 2
        return ("L", p, self.cards[p] // 2, rb, self.hist)

    def is_last_round(self):
        return self.rnd == 1

    def key(self):
        return (self.cards, self.board, self.hist)


class Leduc:
    num_players = 2

    def __init__(self, max_raises=2):
        # max_raises < 2 is the *action abstraction* used in experiment E5
        self.max_raises = max_raises
        self.name = "leduc" if max_raises == 2 else f"leduc_r{max_raises}"

    def initial(self):
        return LeducState(self)
