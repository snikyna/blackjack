# Blackjack

An adaptive blackjack strategy, with a simulator that compares it against basic strategy and card counting.

The strategy tracks the cards still unseen. It recomputes the expected value of standing, hitting, doubling and splitting for every decision, bets half Kelly on its estimated edge, and takes insurance only when that pays.

## Run it

You need Python 3.10 or later and numpy (`python3 -m pip install numpy`).

Compare the strategies (add a number of rounds to change the default of 200,000):

```bash
python3 -m blackjack.compare
```

Print the basic strategy chart:

```bash
python3 -m blackjack.compare chart
```

Run the tests:

```bash
python3 -m unittest
```

## Results

About 4 million rounds each, with bets of 1 to 12 units and a bankroll of 1,000 units:

| Strategy | Average bet | Return per unit bet | Units per 100 rounds | Risk of ruin |
|---|---|---|---|---|
| Adaptive | 1.64 | +0.78% ± 0.17% | +1.28 ± 0.28 | 4% |
| Hi-Lo count | 1.61 | +0.33% ± 0.16% | +0.53 ± 0.26 | 23% |
| Adaptive, flat bets | 1.00 | -0.28% ± 0.11% | -0.28 ± 0.11 | 100% |
| Basic strategy | 1.00 | -0.52% ± 0.11% | -0.52 ± 0.11 | 100% |
| Mimic the dealer | 1.00 | -5.72% ± 0.10% | -5.72 ± 0.10 | 100% |
| Never bust | 1.00 | -6.10% ± 0.09% | -6.10 ± 0.09 | 100% |

Margins are 95%. `python3 -m blackjack.compare 4000000` reruns the comparison and takes several minutes.

## Rules assumed

Six decks with 75% dealt, dealer stands on all 17s and checks for blackjack, blackjack pays 3 to 2, double any two cards (also after a split), split once, split aces get one card each, no surrender. Other rules change the results.

## Code

| Path | Contents |
|---|---|
| `blackjack/engine.py` | Rules, EV model, edge estimate and strategies |
| `blackjack/compare.py` | Simulation and basic strategy chart |
| `tests/test_engine.py` | Tests |
