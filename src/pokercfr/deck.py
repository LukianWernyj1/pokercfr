import numpy as np
from pokercfr.cards import Card

class Deck:
    
    def __init__(self, rng: np.random.Generator | None = None) -> None:
        """Create a full 52-card deck in a fixed order (not shuffled yet)."""
        # Use the generator we were given; only make a fresh one if none was passed.
        # "x if condition else y" is Python's one-line if/else expression.
        self._rng = rng if rng is not None else np.random.default_rng()
        self._build()

    def _build(self) -> None:
        """(Private) Put all 52 cards back in order and move the pointer to the top."""
        # Outer loop is suit, inner is rank → c2, c3, ..., cA, d2, d3, ...
        self._cards: list[Card] = [
            Card(rank=rank, suit=suit) for suit in range(4) for rank in range(13)
        ]
        self._top = 0  # index of the next card to deal

    def shuffle(self) -> None:
        """Shuffle the remaining (undealt) cards in place using self._rng."""
        # Slicing a list makes a COPY, so we shuffle the copy,
        # then assign it back into that slice of the real list.
        # Cards already dealt (before _top) are left alone.
        remaining = self._cards[self._top:]
        self._rng.shuffle(remaining)
        self._cards[self._top:] = remaining

    def deal(self, n: int = 1) -> list[Card]:
        """Remove and return the top n cards. Raise ValueError if n < 1
        or n is more than the cards remaining."""
        if n < 1:
            raise ValueError(f"must deal at least 1 card, got {n}")
        if n > len(self):  # len(self) calls our own __len__ below
            raise ValueError(f"cannot deal {n} cards, only {len(self)} remaining")

        dealt = self._cards[self._top : self._top + n]
        self._top += n  # move the pointer; the list itself is never shrunk
        return dealt

    def reset(self) -> None:
        """Return to a full, unshuffled 52-card deck (keeps the same RNG)."""
        self._build()

    def __len__(self) -> int:
        """Number of cards remaining."""
        return len(self._cards) - self._top