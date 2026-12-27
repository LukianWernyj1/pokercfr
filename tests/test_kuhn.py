"""Tests for pokercfr.games.kuhn."""
from itertools import permutations

import pytest

from pokercfr.games.kuhn import TERMINAL_HISTORIES, KuhnState

ALL_DEALS = list(permutations(range(3), 2))   # the 6 possible (P1, P2) deals


# 1. The starting state is a chance node with 6 equally likely deals.
def test_initial_state_is_chance():
    s = KuhnState()
    assert s.is_chance()
    outcomes = s.chance_outcomes()
    assert len(outcomes) == 6

    # Floats can be off by tiny rounding errors (6 * 1/6 might be 0.9999999999999999),
    # so compare with pytest.approx instead of ==.
    assert sum(prob for _deal, prob in outcomes) == pytest.approx(1.0)

    # No deal gives both players the same card.
    for (c1, c2), _prob in outcomes:
        assert c1 != c2


# 2. After the deal, P1 acts first and can check or bet.
def test_after_deal():
    s = KuhnState().apply((1, 2))      # P1 = Q, P2 = K
    assert not s.is_chance()
    assert not s.is_terminal()
    assert s.current_player() == 0
    assert s.legal_actions() == ["p", "b"]
    assert s.infoset_key() == "Q"      # P1 knows only their own card so far


# 3. Exactly the five endings are terminal.
@pytest.mark.parametrize(
    "history, expected",
    [("pp", True), ("bp", True), ("bb", True), ("pbp", True), ("pbb", True),
     ("", False), ("p", False), ("b", False), ("pb", False)],
)
def test_terminal_detection(history, expected):
    # Shortcut: build the exact state we want to test directly,
    # instead of reaching it through a chain of apply() calls.
    s = KuhnState(cards=(0, 1), history=history)
    assert s.is_terminal() == expected


# 4. Your utility table, from P1's point of view. (Cards: 0 = J, 1 = Q, 2 = K)
@pytest.mark.parametrize(
    "cards, history, expected",
    [
        ((2, 0), "pp", 1),     # check-check, P1's K wins
        ((0, 2), "pp", -1),    # check-check, P1's J loses
        ((0, 2), "bp", 1),     # P2 folds: P1 wins even holding the J
        ((2, 0), "bp", 1),
        ((2, 0), "bb", 2),     # bet-call, P1 wins
        ((0, 2), "bb", -2),    # bet-call, P1 loses
        ((2, 0), "pbp", -1),   # P1 folds: loses the ante even holding the K
        ((2, 0), "pbb", 2),    # check-bet-call, P1 wins
        ((0, 2), "pbb", -2),   # check-bet-call, P1 loses
    ],
)
def test_utility_table(cards, history, expected):
    s = KuhnState(cards=cards, history=history)
    assert s.utility(0) == expected


# 5. Zero-sum: whatever P1 wins, P2 loses, in every possible ending.
def test_zero_sum():
    for deal in ALL_DEALS:
        for history in TERMINAL_HISTORIES:
            s = KuhnState(cards=deal, history=history)
            assert s.utility(0) == -s.utility(1)


# 6. Imperfect information: P2 holding the Q can't tell a J from a K.
def test_imperfect_information():
    vs_jack = KuhnState().apply((0, 1)).apply("p")   # P1 has J, P2 has Q, P1 checked
    vs_king = KuhnState().apply((2, 1)).apply("p")   # P1 has K, P2 has Q, P1 checked
    assert vs_jack != vs_king                         # different real states...
    assert vs_jack.infoset_key() == vs_king.infoset_key() == "Qp"   # ...same infoset


# 7. apply() returns a new state and leaves the old one unchanged.
def test_apply_does_not_modify_original():
    s = KuhnState().apply((0, 1))
    s2 = s.apply("p")
    assert s.history == ""
    assert s2.history == "p"


# 8. Illegal actions are rejected.
def test_illegal_action_raises():
    s = KuhnState().apply((0, 1))
    with pytest.raises(ValueError):
        s.apply("x")


# Bonus edge cases: asking questions that don't make sense at this point.
def test_current_player_at_chance_raises():
    with pytest.raises(ValueError):
        KuhnState().current_player()


def test_utility_before_terminal_raises():
    s = KuhnState(cards=(0, 1), history="p")
    with pytest.raises(ValueError):
        s.utility(0)


# 9. Walk the whole game tree with recursion and count the infosets.
def collect_infosets(state, found: set[str]) -> None:
    """Visit every state in the game tree and record each infoset key."""
    if state.is_terminal():
        return                                     # base case: a leaf, so stop
    if state.is_chance():
        for outcome, _prob in state.chance_outcomes():
            collect_infosets(state.apply(outcome), found)
        return
    found.add(state.infoset_key())
    for action in state.legal_actions():
        collect_infosets(state.apply(action), found)  # the function calls itself


def test_kuhn_has_12_infosets():
    found: set[str] = set()
    collect_infosets(KuhnState(), found)
    assert len(found) == 12