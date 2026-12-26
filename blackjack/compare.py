"""Compare blackjack strategies by simulation.

Run from the project root:
  python3 -m blackjack.compare [rounds] [seed]   compare every strategy
  python3 -m blackjack.compare chart             print the basic strategy

Every strategy starts from the same shuffled shoes. Bets are 1 to 12 units, scaled
for a bankroll of 1,000 units. Margins are 95%, taken between shoes because rounds
from the same shoe are related.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from math import exp

import numpy as np

from .engine import FRESH, Adaptive, Basic, HiLo, MimicDealer, NeverBust, play_shoe, value

STRATEGIES = {
    "mimic dealer": MimicDealer(),
    "never bust": NeverBust(),
    "basic": Basic(),
    "adaptive, flat bets": Adaptive(flat=True),
    "hi-lo count": HiLo(),
    "adaptive": Adaptive(),
}
ROUNDS_PER_SHOE = 43  # roughly, only used to choose the number of shoes
CHUNKS = 24


def run(job):
    """One row per shoe: rounds, units bet, net result, sum of squared results."""
    name, seed, shoes = job
    out = []
    for i in range(shoes):
        r = np.array(play_shoe(np.random.default_rng([*seed, i]), STRATEGIES[name]))
        out.append((len(r), r[:, 0].sum(), r[:, 1].sum(), (r[:, 1] ** 2).sum()))
    return name, out


def ratio(top, bottom):
    """Ratio of sums over shoes with its 95% margin."""
    mean = top.sum() / bottom.sum()
    return mean, 1.96 * (top - mean * bottom).std() / bottom.mean() / len(top) ** 0.5


def risk_of_ruin(win, sd, bankroll):
    """Chance of ever losing the bankroll, treating results as Brownian motion with
    drift. `win` and `sd` are per 100 rounds."""
    return 1.0 if win <= 0 else exp(-2 * win * bankroll / sd**2)


def compare(rounds, seed):
    shoes = max(1, round(rounds / ROUNDS_PER_SHOE / CHUNKS))
    jobs = [(name, (seed, k), shoes) for name in STRATEGIES for k in range(CHUNKS)]
    found = {name: [] for name in STRATEGIES}
    with ProcessPoolExecutor(6) as pool:
        for name, rows in pool.map(run, jobs):
            found[name] += rows
    print(f"{'':20}{'rounds':>10}{'avg bet':>9}{'per unit bet':>18}{'units/100 rounds':>19}{'sd/100':>8}{'ruin':>7}")
    for name, rows in found.items():
        n, bet, net, squares = np.array(rows).T
        (per_bet, m1), (per_round, m2) = ratio(net, bet), ratio(net, n)
        sd = 10 * (squares.sum() / n.sum() - per_round**2) ** 0.5
        ruin = risk_of_ruin(100 * per_round, sd, 1000)
        print(f"{name:20}{int(n.sum()):10,}{bet.sum() / n.sum():9.2f}{per_bet:+11.2%} ±{m1:.2%}"
              f"{100 * per_round:+12.2f} ±{100 * m2:.2f}{sd:8.1f}{ruin:7.0%}")
    a, h = (np.array(found[name]).T for name in ("adaptive", "hi-lo count"))
    gap = 100 * (a[2] - h[2]) / a[0].mean()
    print(f"\nadaptive minus hi-lo on the same shoes: {gap.mean():+.2f} "
          f"±{1.96 * gap.std() / len(gap) ** 0.5:.2f} units per 100 rounds")


def chart():
    ups = [*range(2, 11), 1]
    print("S stand, H hit, D double, P split, d double or else stand.\n"
          "With three or more cards, hit where it says D.\n")
    print(f"{'':9}" + "".join(f"{'A' if u == 1 else u:>3}" for u in ups))
    rows = [(f"hard {t}", (t, False), 0) for t in range(17, 7, -1)]
    rows += [(f"soft {t}", (t, True), 0) for t in range(20, 12, -1)]
    rows += [(f"{'A' if c == 1 else c},{'A' if c == 1 else c}", value((c, c)), c) for c in (1, *range(10, 1, -1))]
    for name, hand, pair in rows:
        cells = []
        for up in ups:
            o = FRESH.options(*hand, up, True, pair)
            best = max(o, key=o.get)
            cells.append("d" if best == "double" and o["stand"] > o["hit"] else
                         {"stand": "S", "hit": "H", "double": "D", "split": "P"}[best])
        print(f"{name:9}" + "".join(f"{c:>3}" for c in cells))


def main():
    if sys.argv[1:] == ["chart"]:
        return chart()
    given = [int(x) for x in sys.argv[1:]]
    compare(*(given + [200_000, 1][len(given):])[:2])


if __name__ == "__main__":
    main()
