"""Monte Carlo simulation behind docs/report/report.pdf.

Run from the project root: python3 -m blackjack.simulation [rounds] [seed]
Saves one row per shoe to docs/report/simulation.npz, which blackjack.figures reads.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .compare import CHUNKS, ROUNDS_PER_SHOE, STRATEGIES
from .engine import Shoe, edge, fresh, play_round

FILE = Path(__file__).resolve().parent.parent / "docs/report/simulation.npz"
# Flat adaptive play is not run separately: bets do not affect how the hands are
# played, so it is the adaptive run with every result divided by its bet.
MAIN = ["mimic dealer", "never bust", "basic", "hi-lo count", "adaptive"]
DEALT = (0.5, 0.9)                     # other shares of the shoe to deal, besides 75%
BINS = np.arange(-0.0475, 0.05, 0.005)   # edges of the bins for the estimated edge


def run(job):
    """Per shoe: rounds, bet, net, net squared, net per unit, its square.
    Also counts, sums and squares of net per unit by estimated edge, and outcome counts."""
    name, dealt, seed, shoes = job
    strategy = STRATEGIES[name]
    deck = [v for v, n in enumerate(fresh()) for _ in range(n)]
    rows, bins, outcomes = [], np.zeros((len(BINS) + 1, 4)), {}
    for i in range(shoes):
        shoe, rounds = Shoe(np.random.default_rng([*seed, i]).permutation(deck).tolist()), []
        while shoe.at < dealt * len(deck):
            guess = edge(shoe.unseen)
            bet, net = play_round(shoe, strategy)
            rounds.append((guess, bet, net))
            outcomes[net / bet] = outcomes.get(net / bet, 0) + 1
        guess, bet, net = np.array(rounds).T
        unit = net / bet
        rows.append((len(rounds), bet.sum(), net.sum(), (net**2).sum(), unit.sum(), (unit**2).sum()))
        np.add.at(bins, np.digitize(guess, BINS), np.stack([np.ones_like(unit), unit, unit**2, guess], axis=1))
    return rows, bins, outcomes


def simulate(rounds, seed):
    plans = [(n, 0.75, rounds) for n in MAIN]
    plans += [(n, d, rounds // 4) for d in DEALT for n in ("hi-lo count", "adaptive")]
    jobs, owner = [], []
    for p, (name, dealt, size) in enumerate(plans):
        shoes = max(1, round(size / (ROUNDS_PER_SHOE * dealt / 0.75) / CHUNKS))
        jobs += [(name, dealt, (seed, k), shoes) for k in range(CHUNKS)]
        owner += [p] * CHUNKS
    rows, saved = [[] for _ in plans], {"bins": BINS}
    with ProcessPoolExecutor(6) as pool:
        for p, (r, bins, outcomes) in zip(owner, pool.map(run, jobs)):
            name, dealt, _ = plans[p]
            rows[p] += r
            if dealt == 0.75:
                saved[f"bins {name}"] = saved.get(f"bins {name}", 0) + bins
                for value, count in outcomes.items():
                    key = f"outcome {name} {value:g}"
                    saved[key] = saved.get(key, 0) + count
    for (name, dealt, _), r in zip(plans, rows):
        saved[f"{name} {dealt:g}"] = np.array(r, dtype=np.float32)
    np.savez_compressed(FILE, **saved)


if __name__ == "__main__":
    given = [int(x) for x in sys.argv[1:]]
    simulate(*(given + [4_000_000, 2][len(given):])[:2])
