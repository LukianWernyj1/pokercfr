"""Card representation for poker games."""
from dataclasses import dataclass

RANKS = "23456789TJQKA"
SUITS = "cdhs"


@dataclass(frozen=True)
class Card:
    rank: int  # 0 (deuce) .. 12 (ace)
    suit: int  # 0 (clubs) .. 3 (spades)

    def __post_init__(self) -> None:
        """Raise ValueError if rank or suit is out of range."""
        for name, value, hi in (("rank", self.rank, 12), ("suit", self.suit, 3)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {value!r}")
            if not 0 <= value <= hi:
                raise ValueError(f"{name} must be 0-{hi}, got {value}")

    @classmethod
    def from_str(cls, s: str) -> "Card":
        """Parse 'Ah' -> Card(rank=12, suit=2). Raise ValueError on bad input."""
        if not isinstance(s, str) or len(s) != 2:
            raise ValueError(f"Card string must be 2 characters, got {s!r}")

        rank_char, suit_char = s

        try:
            rank = RANKS.index(rank_char)
            suit = SUITS.index(suit_char)
        except ValueError:
            raise ValueError(f"Invalid card string: {s!r}") from None

        return cls(rank=rank, suit=suit)

    @classmethod
    def from_id(cls, card_id: int) -> "Card":
        """Inverse of .id: 0..51 -> Card."""
        if not 0 <= card_id <= 51:
            raise ValueError(f"card_id must be 0-51, got {card_id}")
        if not isinstance(card_id, int) or isinstance(card_id, bool):
            raise ValueError(f"card_id must be an int, got {card_id!r}")

        rank, suit = divmod(card_id, 4)
        return cls(rank=rank, suit=suit)

    @property
    def id(self) -> int:
        """Unique integer 0..51 for this card."""
        return self.rank * 4 + self.suit

    def __str__(self) -> str:
        """Card(rank=12, suit=2) -> 'Ah'"""
        return f"{RANKS[self.rank]}{SUITS[self.suit]}"