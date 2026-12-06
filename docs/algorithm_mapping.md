# Mapping: paper (supplement) -> code

Source: Brown & Sandholm, *Superhuman AI for multiplayer poker*, Science 365 (2019) and its
supplementary materials (Algorithm 1 "MCCFR with negative-regret pruning", Algorithm 2
"Nested search used in Pluribus"). The original code was never released.

| Paper element | Where | Notes |
|---|---|---|
| CALCULATE-STRATEGY (regret matching) | `cfr.regret_matching`, `mccfr._sigma` | positive regrets normalised, uniform if none |
| TRAVERSE-MCCFR (external sampling) | `mccfr.traverse(prune=False)` | traverser enumerates own actions, samples chance and opponents |
| TRAVERSE-MCCFR-P (pruning) | `mccfr.traverse(prune=True)` | skip own action if R <= C, except on the last betting round or if the child is terminal (text of the supplement) |
| UPDATE-STRATEGY (average strategy) | `mccfr.update_strategy` | P_i's action sampled and counted, opponents enumerated |
| Linear CFR discounting | `mccfr.mccfr_chunk` (`disc_interval`, `disc_until`) | multiply regrets and counters by k/(k+1) every interval, for the first part of training |
| Regret floor (below pruning threshold) | `mccfr.traverse` (`floor`) | lets pruned actions recover |
| Linear CFR (full tree) | `cfr.run_cfr(variant="linear")` | iteration t weighted by t (regrets and average) |
| CFR+ (reference) | `cfr.run_cfr(variant="cfr+")` | regret floor 0 + linear averaging |
| Depth-limited search, 4 continuation strategies | `search.continuation_strategies` | blueprint, fold x5, call x5, raise x5, renormalised |
| Leaf choice nodes (each player picks a continuation strategy without seeing the other's pick) | `tree.build_tree(cut=...)` | exact leaf values from `cfr.node_values` |
| Search at the start of a betting round | `search.search_round1` | one non-nested step (Algorithm 2's nesting is not implemented) |
| Action abstraction (blueprint on a reduced action set) | `games.Leduc(max_raises=1)` + `search.translate` | off-tree opponent actions fall back to "call" (the paper uses pseudo-harmonic mapping) |
| Statistical evaluation (mbb/game, SE, one-tailed p) | `experiments/run_all.py` E7, `partB/*.py` | |

## Deliberate deviations (toy-game scale)

1. Time schedule in minutes -> iteration counts.
2. Average strategy kept for every betting round (paper: preflop only, the later rounds use search).
3. Pruning threshold C and regret floor scaled to the payoff range of the toy games.
4. Search is a single (non-nested) step at the start of round 1.
5. No card abstraction is needed in Kuhn/Leduc.
6. AIVAT cannot be reproduced for the released logs (needs Pluribus' strategy); we use all-in EV and a hole-card control variate instead.
