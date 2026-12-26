import unittest

import numpy as np

from blackjack.engine import (FRESH, Adaptive, Basic, HiLo, Model, NeverBust, Shoe, edge, fresh,
                                 play_round, play_shoe, value)


class Scripted(Basic):
    def __init__(self, *moves, insure=False):
        self.moves, self.wants = list(moves), insure

    def insure(self, unseen):
        return self.wants

    def choose(self, *state):
        return self.moves.pop(0)


def result(cards, *moves, **kw):
    """Net result with cards in the order player, player, up, hole, then draws."""
    return play_round(Shoe(cards), Scripted(*moves, **kw))[1]


class Rules(unittest.TestCase):
    def test_hand_values(self):
        self.assertEqual(value((1, 6)), (17, True))
        self.assertEqual(value((1, 6, 10)), (17, False))
        self.assertEqual(value((1, 1)), (12, True))
        self.assertEqual(value((1, 10)), (21, True))
        self.assertEqual(value((10, 6, 1)), (17, False))
        self.assertEqual(value((1, 5, 10, 10))[0], 26)

    def test_settlement(self):
        self.assertEqual(result([1, 10, 9, 10]), 1.5)
        self.assertEqual(result([1, 10, 1, 10]), 0)
        self.assertEqual(result([10, 9, 10, 1]), -1)
        self.assertEqual(result([10, 9, 10, 8], "stand"), 1)
        self.assertEqual(result([10, 8, 10, 8], "stand"), 0)
        self.assertEqual(result([10, 6, 10, 8, 10], "hit"), -1)
        self.assertEqual(result([6, 5, 6, 10, 10, 10], "double"), 2)
        self.assertEqual(result([10, 7, 1, 6], "stand"), 0)          # dealer stands on soft 17

    def test_insurance(self):
        self.assertEqual(result([10, 9, 1, 10], insure=True), 0)
        self.assertEqual(result([10, 9, 1, 7], "stand", insure=True), 0.5)

    def test_splits(self):
        # 8,8 against 6: stand on 18, then double 8+3 to 21, and the dealer busts.
        self.assertEqual(result([8, 8, 6, 10, 10, 3, 10, 10], "split", "stand", "double"), 3)
        # Split aces take one card each: 21 wins even money, 16 loses to 20.
        self.assertEqual(result([1, 1, 10, 10, 10, 5], "split"), 0)

    def test_hole_card_stays_hidden(self):
        seen = []

        class Spy(Scripted):
            def choose(self, *state):
                seen.append(sum(state[-1]))
                return "stand"
        shoe = Shoe([10, 7, 9, 5, 10, 10])
        play_round(shoe, Spy())
        self.assertEqual(seen, [3])          # the hole card and two undealt cards
        self.assertEqual(sum(shoe.unseen), len(shoe.cards) - shoe.at)


class Values(unittest.TestCase):
    def test_dealer_distribution(self):
        for up in range(1, 11):
            self.assertAlmostEqual(sum(FRESH.dealer(up)), 1)
        self.assertAlmostEqual(FRESH.dealer(6)[5], 0.423, delta=0.001)   # known infinite-deck values
        self.assertAlmostEqual(FRESH.dealer(10)[5], 0.230, delta=0.001)

    def test_known_basic_strategy(self):
        known = {
            (10, 6, 10): "hit", (10, 6, 6): "stand", (10, 2, 3): "hit", (10, 2, 4): "stand",
            (6, 5, 6): "double", (7, 2, 2): "hit", (7, 2, 3): "double", (1, 7, 9): "hit",
            (1, 7, 3): "double", (1, 7, 8): "stand", (8, 8, 10): "split", (1, 1, 10): "split",
            (10, 10, 6): "stand", (9, 9, 7): "stand", (9, 9, 9): "split", (5, 5, 9): "double",
        }
        for (a, b, up), best in known.items():
            pair = a if a == b else 0
            self.assertEqual(Basic().choose(*value((a, b)), up, True, pair, None), best, (a, b, up))

    def test_house_edge(self):
        self.assertTrue(-0.008 < FRESH.round_ev() < -0.003)

    def test_simulation_matches_the_ev(self):
        """Stand on 16 against 10, dealt many times from a full shoe."""
        rng, cards = np.random.default_rng(1), [v for v, n in enumerate(fresh()) for _ in range(n)]
        for c in (10, 6, 10):
            cards.remove(c)
        net = []
        for _ in range(20_000):
            deal = [10, 6, 10] + rng.choice(cards, 12, replace=False).tolist()
            if deal[3] != 1:
                net.append(result(deal, "stand"))
        self.assertAlmostEqual(np.mean(net), FRESH.stand(16, 10), delta=0.025)


class Counting(unittest.TestCase):
    rich = [0, 20, 12, 12, 12, 12, 12, 18, 18, 18, 80]     # many tens and aces left
    poor = [0, 8, 20, 20, 20, 20, 20, 16, 16, 16, 40]

    def test_edge_tracks_the_full_calculation(self):
        self.assertAlmostEqual(edge(fresh()), FRESH.round_ev(), places=5)
        rng, cards = np.random.default_rng(3), [v for v, n in enumerate(fresh()) for _ in range(n)]
        error = []
        for _ in range(60):
            unseen = np.bincount(rng.permutation(cards)[:rng.integers(80, 300)], minlength=11).tolist()
            error.append(edge(unseen) - Model(unseen).round_ev())
        self.assertLess(abs(np.mean(error)), 0.002)      # a bias here means betting on losing shoes
        self.assertLess(np.std(error), 0.004)
        self.assertGreater(edge(self.rich), 0)
        self.assertLess(edge(self.poor), edge(fresh()))

    def test_bets_and_insurance(self):
        for s in (Adaptive(), HiLo()):
            self.assertEqual((s.bet(fresh()), s.bet(self.poor)), (1, 1))
            self.assertGreater(s.bet(self.rich), 3)
            self.assertTrue(s.insure(self.rich))
            self.assertFalse(s.insure(fresh()))

    def test_play_adapts(self):
        """16 against 10 is close: hit from a full shoe, stand when many tens are left."""
        self.assertEqual(Adaptive().choose(16, False, 10, False, 0, fresh()), "hit")
        self.assertEqual(Adaptive().choose(16, False, 10, False, 0, self.rich), "stand")

    def test_shoes_play_out(self):
        for s in (Adaptive(), HiLo(), NeverBust()):
            rounds = play_shoe(np.random.default_rng(2), s)
            self.assertGreater(len(rounds), 30)
            self.assertTrue(all(1 <= bet <= 12 and abs(net) <= 4.5 * bet for bet, net in rounds))


if __name__ == "__main__":
    unittest.main()
