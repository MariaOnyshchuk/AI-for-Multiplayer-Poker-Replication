import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pytest
from pluribus_repl.games import Kuhn, Leduc
from pluribus_repl.tree import build_tree
from pluribus_repl import cfr, mccfr, search


def test_kuhn2_tree_size():
    t = build_tree(Kuhn(2))
    assert t.num_info == 12            # 3 cards x 4 histories
    assert t.n == 58


def test_zero_sum_terminals():
    for g in (Kuhn(2), Kuhn(3), Leduc()):
        t = build_tree(g)
        term = t.util[t.ntype == 2]
        assert np.allclose(term.sum(axis=1), 0.0)


def test_kuhn2_converges_to_known_value():
    t = build_tree(Kuhn(2))
    avg, _ = cfr.run_cfr(t, 20000, "cfr+", eval_every=20000)
    u, _, nc = cfr.evaluate(t, avg)
    assert u[0] == pytest.approx(-1 / 18, abs=1e-3)   # value of Kuhn poker
    assert nc < 5e-3


def test_exploitability_of_uniform_is_positive():
    t = build_tree(Kuhn(2))
    uni = np.zeros((t.num_info, t.amax))
    for i in range(t.num_info):
        uni[i, :t.info_nact[i]] = 1.0 / t.info_nact[i]
    assert cfr.evaluate(t, uni)[2] > 0.3


def test_leduc_value():
    t = build_tree(Leduc())
    avg, _ = cfr.run_cfr(t, 5000, "cfr+", eval_every=5000)
    u, _, nc = cfr.evaluate(t, avg)
    assert u[0] == pytest.approx(-0.0856, abs=3e-3)
    assert nc < 0.01


def test_mccfr_improves():
    t = build_tree(Kuhn(2))
    _, log, _ = mccfr.run_mccfr(t, 200000, seed=1, linear=True)
    assert log[-1][1] < 0.05 < log[0][1] + 1


def test_search_tree_is_smaller_and_improves_abstracted_blueprint():
    g, ga = Leduc(), Leduc(max_raises=1)
    t, ta = build_tree(g), build_tree(ga)
    av, _ = cfr.run_cfr(ta, 3000, "cfr+", eval_every=3000)
    bp = search.translate(t, ta, av)
    comb, ts = search.search_round1(g, t, bp, iters=1500, num=4)
    assert ts.n < t.n
    assert cfr.evaluate(t, comb)[2] < cfr.evaluate(t, bp)[2]
