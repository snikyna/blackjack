"""Print the numbers and make the figures for docs/report/report.tex.

Run from the project root, after blackjack.simulation: python3 -m blackjack.figures
Needs matplotlib.
"""
from math import exp, log, sqrt
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from .compare import ratio, risk_of_ruin
from .engine import FRESH, edge_weights
from .simulation import DEALT, FILE, MAIN

OUT = FILE.parent / "figures"
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
COUNT = FuncFormatter(lambda v, _: f"{v:,.0f}")
SIGNED = FuncFormatter(lambda v, _: f"{v:+.0%}" if v else "0%")
HORIZON = 100_000  # rounds in the bankroll simulation
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "ytick.major.size": 0, "lines.linewidth": 2, "legend.frameon": False, "pdf.fonttype": 42})


def chart():
    return plt.subplots(figsize=(5.6, 2.7), layout="constrained")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def summary(rows, flat=False):
    n, bet, net, squares, unit, unit2 = rows.astype(float).T
    if flat:
        bet, net, squares = n, unit, unit2
    per_round, margin = ratio(net, n)
    sd = 10 * sqrt(squares.sum() / n.sum() - per_round**2)
    return n.sum(), bet.sum() / n.sum(), *ratio(net, bet), 100 * per_round, 100 * margin, sd


def table(label, s):
    ruin = risk_of_ruin(s[4], s[6], 1000)
    print(f"{label:22}{s[0]:11,.0f}{s[1]:7.2f}{s[2]:+9.2%} ±{s[3]:.2%}{s[4]:+8.2f} ±{s[5]:.2f}{s[6]:7.1f}{ruin:6.0%}")


def convergence(data):
    fig, ax = chart()
    for name, color, label in (("adaptive", BLUE, "Adaptive"), ("basic", ORANGE, "Basic strategy")):
        n, bet, net = data[f"{name} 0.75"][:, :3].astype(float).T
        at = np.unique(np.geomspace(200, len(n), 250).astype(int))
        mean = np.cumsum(net)[at - 1] / np.cumsum(bet)[at - 1]
        margin = np.array([ratio(net[:k], bet[:k])[1] for k in at])
        rounds = np.cumsum(n)[at - 1]
        ax.fill_between(rounds, mean - margin, mean + margin, color=color, alpha=0.15, lw=0)
        ax.plot(rounds, mean, color=color, label=label)
        ax.annotate(f"{mean[-1]:+.2%}", (rounds[-1], mean[-1]), (6, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=GREY, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.set(xscale="log", xlabel="Rounds simulated", ylabel="Return per unit bet", ylim=(-0.06, 0.06))
    ax.xaxis.set_major_formatter(COUNT)
    ax.yaxis.set_major_formatter(SIGNED)
    ax.legend(loc="upper right")
    save(fig, "convergence")


def calibration(data):
    n, total, squares, guess = data["bins adaptive"].T
    keep = n > 5000
    x, y = guess[keep] / n[keep], total[keep] / n[keep]
    margin = 1.96 * np.sqrt((squares[keep] / n[keep] - y**2) / n[keep])
    fig, ax = chart()
    span = np.array([x.min() - 0.003, x.max() + 0.003])
    ax.plot(span, span, color=GREY, lw=1.2, ls=(0, (6, 4)), zorder=1, label="Perfect estimate")
    ax.errorbar(x, y, margin, fmt="o", color=BLUE, ms=6, mec="white", mew=1, elinewidth=1.5, label="Simulated, 95% interval")
    ax.set(xlabel="Estimated edge before the bet", ylabel="Average result per unit")
    ax.xaxis.set_major_formatter(SIGNED)
    ax.yaxis.set_major_formatter(SIGNED)
    ax.legend(loc="upper left")
    save(fig, "calibration")
    print("\nestimated edge, simulated, margin, share of rounds")
    for a, b, m, k in zip(x, y, margin, n[keep] / n.sum()):
        print(f"  {a:+.2%} {b:+.2%} ±{m:.2%} {k:6.1%}")
    print(f"share of rounds with a positive estimate about {n[guess / np.maximum(n, 1) > 0.0005].sum() / n.sum():.1%}")


def ruin_within(win, sd, bankroll, rounds):
    """Chance of ruin within `rounds` for Brownian motion with drift."""
    t, cdf = rounds / 100, NormalDist().cdf
    s = sd * sqrt(t)
    reach = cdf((win * t - bankroll) / s)
    return cdf((-win * t - bankroll) / s) + (exp(log(reach) - 2 * win * bankroll / sd**2) if reach else 0)


def bankroll(data, win, sd, paths=20_000, batch=1000):
    """Resample whole shoes to follow a player for HORIZON rounds."""
    rng = np.random.default_rng(3)
    net, per_shoe = data["adaptive 0.75"][:, 2], data["adaptive 0.75"][:, 0].mean()
    shoes = round(HORIZON / per_shoe)
    at = np.linspace(0, shoes, 101).astype(int)
    kept, lowest = [], []
    for _ in range(paths // batch):
        walk = np.cumsum(rng.choice(net, (batch, shoes)), axis=1)
        walk = np.concatenate([np.zeros((batch, 1)), walk], axis=1)
        kept.append(walk[:, at])
        lowest.append(walk.min(axis=1))
    kept, lowest = np.concatenate(kept), np.concatenate(lowest)
    x = at * per_shoe

    fig, ax = chart()
    low, q1, mid, q3, high = np.quantile(kept, (0.05, 0.25, 0.5, 0.75, 0.95), axis=0)
    ax.fill_between(x, low, high, color=BLUE, alpha=0.12, lw=0, label="90% of players")
    ax.fill_between(x, q1, q3, color=BLUE, alpha=0.22, lw=0, label="Middle 50%")
    ax.plot(x, mid, color=BLUE, label="Median")
    ax.axhline(0, color=GREY, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.set(xlabel="Rounds played", ylabel="Units won")
    ax.xaxis.set_major_formatter(COUNT)
    ax.yaxis.set_major_formatter(COUNT)
    ax.legend(loc="upper left")
    save(fig, "bankroll")
    print("\nrounds, 5% / median / 95%, share behind")
    for r in (1000, 10_000, 50_000, 100_000):
        i = np.abs(x - r).argmin()
        print(f"  {x[i]:8,.0f} {low[i]:+7.0f} {mid[i]:+7.0f} {high[i]:+7.0f} {(kept[:, i] < 0).mean():6.1%}")

    dots = [250, 500, 750, 1000, 1500, 2000]
    simulated = [(lowest <= -b).mean() for b in dots]
    print("\nbankroll, ruin within 100,000 rounds simulated and by formula, ever by formula")
    for b, s in zip(dots, simulated):
        print(f"  {b:5} {s:6.1%} {ruin_within(win, sd, b, HORIZON):6.1%} {risk_of_ruin(win, sd, b):6.1%}")


def main():
    data = dict(np.load(FILE))
    base, weights = edge_weights()
    print(f"edge of a full shoe {FRESH.round_ev():+.3%}")
    print("weights", [round(w, 3) for w in weights[1:]])
    print(f"\n{'':22}{'rounds':>11}{'bet':>7}{'per unit bet':>17}{'per 100':>15}{'sd':>7}{'ruin':>6}")
    for name in MAIN:
        table(name, summary(data[f"{name} 0.75"]))
    table("adaptive, flat bets", summary(data["adaptive 0.75"], flat=True))
    for dealt in DEALT:
        for name in ("hi-lo count", "adaptive"):
            table(f"{name}, {dealt:.0%} dealt", summary(data[f"{name} {dealt:g}"]))
    a, h, b = (data[f"{n} 0.75"].astype(float) for n in ("adaptive", "hi-lo count", "basic"))
    for label, gap, n in (("adaptive minus hi-lo", a[:, 2] - h[:, 2], a[:, 0]),
                          ("adaptive flat minus basic", a[:, 4] - b[:, 2], a[:, 0])):
        gap = 100 * gap / n.mean()
        print(f"{label}, same shoes: {gap.mean():+.2f} ±{1.96 * gap.std() / len(gap) ** 0.5:.2f} per 100 rounds")
    for name in ("basic", "adaptive"):
        found = {float(k.split()[-1]): int(v) for k, v in data.items() if k.startswith(f"outcome {name} ")}
        n = sum(found.values())
        print(f"{name}: win {sum(v for k, v in found.items() if k > 0) / n:.2%}, push {found[0.0] / n:.2%}, "
              f"lose {sum(v for k, v in found.items() if k < 0) / n:.2%}; "
              + ", ".join(f"{k:+g}: {v / n:.2%}" for k, v in sorted(found.items())))
    convergence(data)
    calibration(data)
    s = summary(data["adaptive 0.75"])
    bankroll(data, s[4], s[6])


if __name__ == "__main__":
    main()
