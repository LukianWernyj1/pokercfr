"""Tests for pokercfr.cards."""
import pytest

from pokercfr.cards import Card


# Helper

def all_cards() -> list[Card]:
    """Return all 52 cards, ordered by rank then suit."""
    # A list comprehension: same as the nested for-loops, written in one expression.
    # Read it as: "Card(rank, suit) for every rank, for every suit."
    return [Card(rank=rank, suit=suit) for rank in range(13) for suit in range(4)]


# Tests

def test_package_imports():
    import pokercfr
    assert pokercfr is not None


def test_from_str_parses_ace_of_hearts():
    # Card.from_str is a classmethod: you call it on the CLASS, not an instance.
    card = Card.from_str("Ah")
    # .rank and .suit are attributes stored on the instance.
    assert card.rank == 12
    assert card.suit == 2


# 1. Round trip: str -> Card -> str gets you back where you started.
def test_str_round_trip():
    for card in all_cards():
        # str(card) calls card.__str__() behind the scenes, e.g. "Ah".
        text = str(card)
        # == works because @dataclass generated __eq__ for us:
        # two Cards are equal if their rank and suit are equal.
        assert Card.from_str(text) == card


# 2. IDs are unique and cover exactly 0..51.
def test_ids_are_unique_and_in_range():
    # A set comprehension (curly braces): duplicates collapse automatically.
    # card.id has no parentheses because it's a @property.
    ids = {card.id for card in all_cards()}
    # If any two cards shared an id, the set would have fewer than 52 items,
    # so this one comparison checks both "unique" and "in range."
    assert ids == set(range(52))


# 3. from_id undoes .id
def test_from_id_inverts_id():
    for card in all_cards():
        assert Card.from_id(card.id) == card


# 4. Bad strings raise ValueError.
# parametrize runs this function once per value in the list,
# passing each value in as the argument named "bad".
@pytest.mark.parametrize("bad", ["Xh", "Az", "A", "Ahh", ""])
def test_bad_strings_raise(bad):
    # The test passes only if the code inside the with-block raises ValueError.
    # If nothing is raised (or a different error is), the test fails.
    with pytest.raises(ValueError):
        Card.from_str(bad)


# 5. Cards are hashable, so equal cards collapse in a set.
def test_cards_are_hashable():
    a = Card.from_str("Ks")
    b = Card.from_str("Ks")
    # a and b are two separate objects in memory...
    assert a is not b
    # ...but they're equal, and frozen=True gave them a matching __hash__,
    # so a set treats them as the same item.
    assert len({a, b}) == 1


# 6a. Wrong type -> TypeError (needs review fix #1 in cards.py)
@pytest.mark.parametrize("rank", [12.0, True, "A"])
def test_non_int_rank_raises_type_error(rank):
    with pytest.raises(TypeError):
        Card(rank=rank, suit=0)


# 6b. Out-of-range values -> ValueError
@pytest.mark.parametrize("rank, suit", [(13, 0), (-1, 0), (0, 4), (0, -1)])
def test_out_of_range_raises_value_error(rank, suit):
    # Two parameters: each tuple is unpacked into rank and suit.
    with pytest.raises(ValueError):
        Card(rank=rank, suit=suit)


# 6c. from_id rejects ids outside 0..51 (needs review fix #3)
@pytest.mark.parametrize("bad_id", [52, -1, 100])
def test_from_id_out_of_range_raises(bad_id):
    with pytest.raises(ValueError):
        Card.from_id(bad_id)


# Bonus: frozen=True really does make cards immutable.
def test_cards_are_immutable():
    card = Card.from_str("Ah")
    # dataclasses raise FrozenInstanceError, a subclass of AttributeError.
    with pytest.raises(AttributeError):
        card.rank = 5

