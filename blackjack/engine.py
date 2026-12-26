"""Blackjack: expected value of every decision, and strategies built on it.

Rules: six decks, dealer stands on all 17s and checks for blackjack, blackjack pays
3 to 2, double any two cards (also after a split), split once, split aces get one
card each, no surrender.

A card is its value, 1 (ace) to 10. A composition is a list of 11 counts indexed by
value, with index 0 unused. EVs treat draws as independent with the frequencies of
the unseen cards, which is a close approximation with many decks.
"""
from __future__ import annotations

from functools import lru_cache

DECKS = 6
VALUES = range(1, 11)
VARIANCE = 1.3  # of one round per unit bet squared, for Kelly


def fresh(decks: int = DECKS) -> list[int]:
    return [0] + [4 * decks] * 9 + [16 * decks]


def add(total: int, soft: bool, card: int) -> tuple[int, bool]:
    """Add a card to a hand. A soft hand has an ace counted as 11."""
    total += card
    if card == 1 and total + 10 <= 21:
        return total + 10, True
    if total > 21 and soft:
        return total - 10, False
    return total, soft


def value(cards) -> tuple[int, bool]:
    hand = (0, False)
    for c in cards:
        hand = add(*hand, c)
    return hand


class Model:
    """EVs in units of the original bet, for one composition of unseen cards."""

    def __init__(self, unseen):
        n = sum(unseen)
        self.p = [c / n for c in unseen]
        self._finish, self._dealer, self._stand, self._hit = {}, {}, {}, {}

    def _final(self, total, soft):
        """Chances that a dealer on this hand ends on 17, 18, 19, 20, 21 or busts."""
        if total >= 17:
            return [float(i == min(total, 22) - 17) for i in range(6)]
        key = total, soft
        if key not in self._finish:
            out = [0.0] * 6
            for c in VALUES:
                for i, x in enumerate(self._final(*add(total, soft, c))):
                    out[i] += self.p[c] * x
            self._finish[key] = out
        return self._finish[key]

    def blackjack(self, up: int) -> float:
        """Chance that the hole card gives the dealer blackjack."""
        return self.p[{1: 10, 10: 1}.get(up, 0)]

    def dealer(self, up: int) -> list[float]:
        """Dealer's final hand once blackjack has been ruled out."""
        if up not in self._dealer:
            out, start = [0.0] * 6, add(0, False, up)
            for c in VALUES:
                if {up, c} == {1, 10}:
                    continue
                for i, x in enumerate(self._final(*add(*start, c))):
                    out[i] += self.p[c] * x / (1 - self.blackjack(up))
            self._dealer[up] = out
        return self._dealer[up]

    def stand(self, total: int, up: int) -> float:
        if total > 21:
            return -1.0
        key = total, up
        if key not in self._stand:
            d = self.dealer(up)
            self._stand[key] = d[5] + sum(d[i] * ((total > 17 + i) - (total < 17 + i)) for i in range(5))
        return self._stand[key]

    def hit(self, total: int, soft: bool, up: int) -> float:
        key = total, soft, up
        if key not in self._hit:
            ev = 0.0
            for c in VALUES:
                t, s = add(total, soft, c)
                ev += self.p[c] * (-1.0 if t > 21 else max(self.stand(t, up), self.hit(t, s, up)))
            self._hit[key] = ev
        return self._hit[key]

    def options(self, total: int, soft: bool, up: int, double: bool = False, pair: int = 0) -> dict[str, float]:
        """EV of each action. `pair` is the card value if the hand can be split."""
        out = {"stand": self.stand(total, up), "hit": self.hit(total, soft, up)}
        if double:
            out["double"] = 2 * sum(self.p[c] * self.stand(add(total, soft, c)[0], up) for c in VALUES)
        if pair:
            start = add(0, False, pair)
            out["split"] = 2 * sum(
                self.p[c] * (self.stand(add(*start, c)[0], up) if pair == 1
                             else max(self.options(*add(*start, c), up, double=True).values()))
                for c in VALUES)
        return out

    def round_ev(self) -> float:
        """EV of a round before any card is dealt, with the best play and no insurance."""
        ev = 0.0
        for up in VALUES:
            bj = self.blackjack(up)
            for a in VALUES:
                for b in range(a, 11):
                    chance = self.p[up] * self.p[a] * self.p[b] * (1 if a == b else 2)
                    if (a, b) == (1, 10):
                        ev += chance * 1.5 * (1 - bj)
                    else:
                        best = max(self.options(*value((a, b)), up, True, a if a == b else 0).values())
                        ev += chance * ((1 - bj) * best - bj)
        return ev


FRESH = Model(fresh())


@lru_cache(maxsize=1)
def edge_weights(step: float = 0.001) -> tuple[float, list[float]]:
    """Linear estimate of round_ev: the base, and the effect of each value's frequency.

    Computing round_ev before every bet is slow, so take its gradient at a full shoe.
    The step must be small and two-sided: round_ev curves, and a coarse one-sided step
    overstates the edge of every shoe."""
    base, weights = FRESH.round_ev(), [0.0]
    for v in VALUES:
        up, down = (Model([(1 - h) * x + h * (i == v) for i, x in enumerate(FRESH.p)]).round_ev()
                    for h in (step, -step))
        weights.append((up - down) / (2 * step))
    # Near-ties such as 16 against 10 put a kink here, which leaves a small offset.
    # Remove it so that the estimate is exact for a full shoe.
    return base - sum(w * x for w, x in zip(weights, FRESH.p)), weights


def edge(unseen) -> float:
    """Estimated EV per unit bet of the next round."""
    base, weights = edge_weights()
    n = sum(unseen)
    return base + sum(w * c / n for w, c in zip(weights, unseen))


def kelly_bet(advantage: float, bankroll: float = 1000, fraction: float = 0.5, most: int = 12) -> int:
    """Whole units to bet: a fraction of Kelly, between the minimum of 1 and `most`."""
    return max(1, min(most, round(fraction * bankroll * advantage / VARIANCE)))


class Basic:
    """The best fixed strategy: EVs of a full shoe, whatever has been dealt since."""

    def bet(self, unseen) -> int:
        return 1

    def insure(self, unseen) -> bool:
        return False

    def model(self, unseen) -> Model:
        return FRESH

    def choose(self, total, soft, up, double, pair, unseen) -> str:
        options = self.model(unseen).options(total, soft, up, double, pair)
        return max(options, key=options.get)


class HiLo(Basic):
    """Basic play, with bets and insurance from the classic +1/-1 count."""

    def count(self, unseen) -> float:
        """True count: low cards gone minus high cards gone, per deck left."""
        return 52 * (unseen[1] + unseen[10] - sum(unseen[2:7])) / sum(unseen)

    def bet(self, unseen) -> int:
        return kelly_bet(0.005 * (self.count(unseen) - 1))

    def insure(self, unseen) -> bool:
        return self.count(unseen) >= 3


class Adaptive(Basic):
    """Recompute every EV from the cards still unseen, and bet half Kelly on the edge."""

    def __init__(self, flat: bool = False):
        self.flat = flat

    def bet(self, unseen) -> int:
        return 1 if self.flat else kelly_bet(edge(unseen))

    def insure(self, unseen) -> bool:
        return 3 * unseen[10] > sum(unseen)  # pays 2 to 1

    def model(self, unseen) -> Model:
        return Model(unseen)


class MimicDealer(Basic):
    def choose(self, total, soft, up, double, pair, unseen) -> str:
        return "hit" if total < 17 else "stand"


class NeverBust(Basic):
    def choose(self, total, soft, up, double, pair, unseen) -> str:
        return "hit" if total < 12 or (soft and total < 18) else "stand"


class Shoe:
    def __init__(self, cards):
        self.cards, self.at = list(cards), 0
        self.unseen = [0] * 11
        for c in self.cards:
            self.unseen[c] += 1

    def draw(self, hidden: bool = False) -> int:
        card = self.cards[self.at]
        self.at += 1
        if not hidden:
            self.unseen[card] -= 1
        return card


def play_round(shoe: Shoe, strategy) -> tuple[int, float]:
    """Play one round. Returns the opening bet and the net result.

    Cards come in the order player, player, dealer's up card, dealer's hole card.
    The hole card counts as unseen until the strategy has finished acting."""
    bet = strategy.bet(shoe.unseen)
    cards = [shoe.draw(), shoe.draw()]
    up = shoe.draw()
    hole = shoe.draw(hidden=True)
    dealer = value((up, hole))
    net = 0.0
    if up == 1 and strategy.insure(shoe.unseen):
        net += bet if hole == 10 else -bet / 2

    natural, dealer_natural = value(cards)[0] == 21, dealer[0] == 21
    if natural or dealer_natural:
        shoe.unseen[hole] -= 1
        return bet, net + bet * (1.5 * natural if not dealer_natural else natural - 1)

    results = []  # (total, stake)

    def play(hand, pair):
        stake, first = bet, True
        while hand[0] < 21:
            action = strategy.choose(*hand, up, first, pair, shoe.unseen)
            if action == "split":
                for _ in range(2):
                    new = add(*add(0, False, pair), shoe.draw())
                    if pair == 1:
                        results.append((new[0], bet))
                    else:
                        play(new, 0)
                return
            if action == "stand":
                break
            hand = add(*hand, shoe.draw())
            if action == "double":
                stake *= 2
                break
            first, pair = False, 0
        results.append((hand[0], stake))

    play(value(cards), cards[0] if cards[0] == cards[1] else 0)
    shoe.unseen[hole] -= 1
    if any(total <= 21 for total, _ in results):
        while dealer[0] < 17:
            dealer = add(*dealer, shoe.draw())
    for total, stake in results:
        if total > 21:
            net -= stake
        elif dealer[0] > 21 or total > dealer[0]:
            net += stake
        elif total < dealer[0]:
            net -= stake
    return bet, net


def play_shoe(rng, strategy, penetration: float = 0.75) -> list[tuple[int, float]]:
    """Shuffle a full shoe and play until `penetration` of it has been dealt."""
    cards = [v for v, n in enumerate(fresh()) for _ in range(n)]
    shoe, rounds = Shoe(rng.permutation(cards).tolist()), []
    while shoe.at < penetration * len(cards):
        rounds.append(play_round(shoe, strategy))
    return rounds
