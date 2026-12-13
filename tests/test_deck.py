"""Tests for pokercfr.deck."""
import numpy as np
import pytest

from pokercfr.deck import Deck


# 1. A new deck is full and has no duplicates.
def test_new_deck_has_52_unique_cards():
    deck = Deck()
    assert len(deck) == 52
    cards = deck.deal(52)
    # A set drops duplicates, so 52 items in the set means 52 distinct cards.
    assert len(set(cards)) == 52


# 2. Dealing returns the right number and shrinks the deck.
def test_deal_reduces_count():
    deck = Deck()
    hand = deck.deal(5)
    assert len(hand) == 5
    assert len(deck) == 47


# 3. Cards never repeat across separate deal() calls.
def test_no_repeats_across_deals():
    deck = Deck(np.random.default_rng(0))
    deck.shuffle()
    dealt = []
    for n in [2, 2, 5, 43]:          # adds up to 52
        dealt.extend(deck.deal(n))   # .extend adds each item of a list to another list
    assert len(dealt) == 52
    assert len(set(dealt)) == 52
    assert len(deck) == 0


# 4a. Invalid sizes on a fresh deck.
@pytest.mark.parametrize("n", [0, -1, 53])
def test_bad_deal_sizes_raise(n):
    deck = Deck()
    with pytest.raises(ValueError):
        deck.deal(n)


# 4b. Asking for more than what's left.
def test_deal_more_than_remaining_raises():
    deck = Deck()
    deck.deal(50)
    with pytest.raises(ValueError):
        deck.deal(3)
    # The failed deal should not have changed anything.
    assert len(deck) == 2


# 5. Same seed → same shuffled order.
def test_same_seed_same_order():
    d1 = Deck(np.random.default_rng(42))
    d2 = Deck(np.random.default_rng(42))
    d1.shuffle()
    d2.shuffle()
    # List == compares item by item, using Card.__eq__ on each pair.
    assert d1.deal(52) == d2.deal(52)


# 6. Different seeds → different orders.
def test_different_seeds_different_order():
    d1 = Deck(np.random.default_rng(1))
    d2 = Deck(np.random.default_rng(2))
    d1.shuffle()
    d2.shuffle()
    assert d1.deal(52) != d2.deal(52)


# 7. Reset refills the deck.
def test_reset_refills_deck():
    deck = Deck()
    deck.deal(10)
    deck.reset()
    assert len(deck) == 52


# 8. Reset keeps the seeded RNG (guards against the reset-calls-__init__ bug).
def test_reset_keeps_seeded_rng():
    def run() -> list:
        # A function defined inside a test: a small helper used only here,
        # so both decks go through exactly the same steps.
        deck = Deck(np.random.default_rng(42))
        deck.shuffle()
        deck.reset()
        deck.shuffle()
        return deck.deal(52)

    assert run() == run()