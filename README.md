# Pluribus replication: a simple guide

This repository is our course project on the paper **Superhuman AI for Multiplayer Poker**
(Brown and Sandholm, Science 2019, https://www.science.org/doi/10.1126/science.aay2400).

The task was: study the algorithms of the paper, understand how they work, implement them, test them, and write a report.
The authors never released the code of Pluribus, so everything here is written by us from the paper and its supplement.

---

## 1. What is in this project

There are two parts.

| Part | What we did | Game |
|---|---|---|
| A. Algorithms | Wrote our own versions of the paper's algorithms and tested them | Small games: Kuhn poker and Leduc Hold'em |
| B. Real logs | Analysed 10,000 real hands that Pluribus played and the authors published | Six-player no-limit Texas Hold'em |

We did **not** run our algorithms on Texas Hold'em. That game is far too large for a course project.
Pluribus itself was also not run: its strategy was never published.

---

## 2. The ideas, in plain words

### The goal: a Nash equilibrium
A strategy is an equilibrium if no player gains by changing only their own strategy.
In two-player games with zero sum this is a safe strategy: it cannot lose in the long run.
With three or more players there is no such guarantee. The paper shows it works well in practice anyway.

### CFR (Counterfactual Regret Minimization)
The bot plays against itself many times. At each decision it asks: how much better would I have done
if I had always chosen action X here? That difference is the **regret** of X.
Next time it picks actions with more regret more often. This is called **regret matching**.
After many rounds, the **average** of all its strategies gets close to an equilibrium.

### CFR+ and Linear CFR
Two small changes that make CFR faster:
- **CFR+**: negative regrets are set to zero.
- **Linear CFR**: later rounds count more than early ones (round number k has weight k).

### MCCFR (Monte Carlo CFR)
Full CFR visits the whole game tree on every round, which is too slow for big games.
MCCFR visits only a random sample of it.

### Pruning (MCCFR-P)
If an action has a very negative regret, skip it most of the time. It is probably bad,
and skipping saves time. This is Algorithm 1 in the supplement of the paper.

### Blueprint and search
- **Blueprint**: a rough strategy for the whole game, computed before play.
- **Search**: during play, the bot solves the small part of the game that is left, with more accuracy.
  It looks only a few steps ahead. At the end of that part it needs a guess of what happens next.
  Pluribus lets each player choose one of four continuation strategies: the blueprint, or one that folds more,
  calls more or raises more. This hides what the bot really plans to do.

### NashConv (our quality measure)
NashConv says how far a strategy is from an equilibrium. Zero means perfect.
For each player we compute the best possible answer to the strategy and add up how much it wins.
In a two-player game, exploitability equals NashConv divided by 2.

---

## 3. The games we used

| Game | Rules in one sentence | Why we use it |
|---|---|---|
| Kuhn poker | 3 cards, one betting round, 2 or 3 players | So small that the answer is known: the first player loses 1/18 per hand |
| Leduc Hold'em | 6 cards, two betting rounds, one private and one shared card, 2 players | Looks like real Hold'em but can still be solved exactly |

---

## 4. Folder structure

```
pluribus-replication/
  README.md               this file
  requirements.txt        Python packages
  src/pluribus_repl/      the algorithms (the main code)
    games.py                rules of Kuhn and Leduc
    tree.py                 turns a game into a tree stored in arrays
    cfr.py                  CFR, CFR+, Linear CFR, best response, NashConv
    mccfr.py                sampled CFR, linear weighting, pruning
    search.py               search with four continuation strategies, action translation
  tests/test_core.py      7 automatic tests
  experiments/
    run_all.py              runs all experiments E1 to E7 and saves CSV files
    plots.py                draws the figures
  partB/                  analysis of the real Pluribus hands
    load_pluribus.py        reads the hand files
    analyze.py              win rate and basic statistics
    allin_ev.py             all-in luck correction
    hole_card_luck.py       correction for the cards dealt
    behavior.py             how Pluribus plays compared to humans
    run_partB.sh            runs all of the above
  results/                numbers produced by the experiments (CSV, JSON, logs)
  docs/
    algorithm_mapping.md    which paper element is in which function, and our differences
    figures/                the pictures
```

---

## 5. The main functions

| Function | File | What it does |
|---|---|---|
| `build_tree(game)` | tree.py | Builds the whole game tree and stores it in flat arrays so the code runs fast |
| `regret_matching(R, nact)` | cfr.py | Turns regrets into action probabilities |
| `average_strategy(S, nact)` | cfr.py | The final strategy: the average over all rounds |
| `cfr_pass(...)` | cfr.py | One full round of CFR over the tree |
| `run_cfr(t, iters, variant)` | cfr.py | Runs many rounds. `variant` is vanilla, cfr+ or linear |
| `best_response_value(...)` | cfr.py | Value of the best possible answer to a strategy |
| `evaluate(t, avg)` | cfr.py | Returns game value, best responses and NashConv |
| `traverse(...)` | mccfr.py | One sampled walk through the tree, with optional pruning |
| `update_strategy(...)` | mccfr.py | Adds the current play to the average strategy |
| `run_mccfr(t, iters, ...)` | mccfr.py | Runs sampled CFR with linear weighting and pruning |
| `continuation_strategies(...)` | search.py | Makes the four strategies used at the end of the search |
| `search_round1(...)` | search.py | Solves the first betting round again with search |
| `translate(...)` | search.py | Maps the strategy from a reduced game back to the full game |

---

## 6. How to run it

```
pip install -r requirements.txt
python3 -m pytest -q tests          # 7 tests, should all pass
python3 experiments/run_all.py      # all experiments, writes results/
python3 experiments/plots.py        # figures, writes docs/figures/
```

For part B, download the hands first:
```
git clone https://github.com/uoftcprg/phh-dataset
./partB/run_partB.sh phh-dataset/data/pluribus
```

---

## 7. Tests: is the code correct?

The code gives the known game values, so the tree and CFR are correct.

| Game | Our value for player 1 | Known value |
|---|---|---|
| Kuhn, 2 players | -1/18 (about -0.0556) | -1/18 |
| Leduc | about -0.0856 | about -0.0856 (check the exact rules in docs/algorithm_mapping.md) |

The other tests check the size of the tree, that payoffs sum to zero, that a uniform strategy is exploitable,
that MCCFR improves a strategy, and that search improves a coarse blueprint.

---

## 8. Results

### 8.1 Which CFR version is fastest (Leduc, 20,000 rounds)

| Variant | NashConv, lower is better |
|---|---|
| **CFR+** | **0.0018** |
| CFR | 0.0139 |
| Linear CFR | 0.0158 |

The paper does not compare these versions, so this is an extra data point, not a contradiction.

### 8.2 Sampling and pruning
Sampling (MCCFR) works. Pruning and linear weighting gave no gain in games this small.
The paper's benefit appears in much larger games.

### 8.3 Search (Leduc)

| Blueprint | NashConv before search | NashConv after search (4 strategies) |
|---|---|---|
| Rough (reduced actions) | 2.09 | **1.00** |
| Exact (full game) | 0.0018 | 0.08 |

Search helps when the blueprint is rough, and hurts when the blueprint is already almost perfect.

### 8.4 Real Pluribus hands (part B)

| Quantity | Value |
|---|---|
| Hands | 10,000 |
| Raw result of Pluribus | -708.6 big blinds, which is -70.9 mbb per hand |
| Standard error | 88.1 mbb per hand |
| Result in the paper | +47.7 mbb per hand, after a method called AIVAT |
| Hands where all-in came before the board was complete: result vs expected | +222 vs +758 big blinds |
| Donk bets, Pluribus vs humans | 3.8% vs 1.6% (p below 0.001) |
| Largest stack after a hand | 30,200 (every hand starts at 10,000) |

What this tells us:
- The raw result is not significantly different from zero, so it neither confirms nor contradicts the paper.
- AIVAT needs the strategy of Pluribus, which is unpublished, so we cannot check the +47.7.
- A stack above 10,000 only means a win in that one hand, because stacks are reset before every hand.

---

## 9. Limits of our work

- Only small games (Kuhn, Leduc); no run on Texas Hold'em.
- Search is a single step, not the nested search of the paper.
- No card abstraction, because the small games do not need it.
- Times in minutes in the paper became counts of rounds in our code.
- Full list of differences: `docs/algorithm_mapping.md`.

---

## 10. Sources

- Brown and Sandholm, Superhuman AI for multiplayer poker, Science 365, 885-890 (2019): https://www.science.org/doi/10.1126/science.aay2400
- Linear CFR: Brown and Sandholm, AAAI 2019: https://arxiv.org/abs/1809.04040
- CFR+: Tammelin, 2014: https://arxiv.org/abs/1407.5042
- MCCFR: Lanctot, Waugh, Zinkevich, Bowling, NIPS 2009
- AIVAT: Burch, Schmid, Moravcik, Morrill, Bowling, AAAI 2018
- Hand histories (PHH format): https://github.com/uoftcprg/phh-dataset
