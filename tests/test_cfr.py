"""Tests for pokercfr.solvers.cfr (vanilla CFR on Kuhn poker)."""
import numpy as np
import pytest

from pokercfr.evaluation import expected_value
from pokercfr.games.kuhn import KuhnState
from pokercfr.solvers.cfr import CFRSolver, InfoSetNode

PASS, BET = 0, 1   # index of each action in a strategy array: [pass, bet]


# ---------------------------------------------------------------------------
# Fixtures: shared setup that pytest builds once and hands to the tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def policy() -> dict[str, np.ndarray]:
    """Train CFR once for this whole file and share the resulting strategy."""
    solver = CFRSolver(KuhnState())
    solver.train(2_000)
    return solver.average_policy()


# ---------------------------------------------------------------------------
# InfoSetNode: regret matching on its own
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "regrets, expected",
    [
        ([-2.0, 6.0], [0.0, 1.0]),    # only positive regret counts
        ([1.0, 3.0], [0.25, 0.75]),   # proportional to positive regret
        ([-1.0, -1.0], [0.5, 0.5]),   # nothing positive -> uniform
        ([0.0, 0.0], [0.5, 0.5]),     # brand-new node -> uniform
    ],
)
def test_regret_matching(regrets, expected):
    node = InfoSetNode(["p", "b"])
    node.regret_sum = np.array(regrets)
    node.update_strategy()
    assert node.strategy == pytest.approx(expected)


def test_average_strategy_of_untouched_node_is_uniform():
    node = InfoSetNode(["p", "b"])
    assert node.average_strategy() == pytest.approx([0.5, 0.5])


# ---------------------------------------------------------------------------
# The trained Kuhn strategy
# ---------------------------------------------------------------------------

# 1. The game value matches theory.
def test_game_value_is_minus_one_eighteenth(policy):
    assert expected_value(KuhnState(), policy) == pytest.approx(-1 / 18, abs=1e-3)


# 2. CFR visited every infoset.
def test_policy_covers_all_12_infosets(policy):
    assert len(policy) == 12


# 3. Every strategy is a valid probability distribution.
def test_strategies_are_valid_distributions(policy):
    for key, probs in policy.items():
        assert np.all(probs >= 0), key           # the second argument is shown if the assert fails
        assert probs.sum() == pytest.approx(1.0), key


# 4. Dominated plays disappear.
@pytest.mark.parametrize(
    "infoset, action, expected",
    [
        ("Jb", PASS, 1.0),   # P2 with the J folds to a bet
        ("Kb", BET, 1.0),    # P2 with the K always calls
        ("Q", PASS, 1.0),    # P1 never opens with the Q
    ],
)
def test_dominated_plays_disappear(policy, infoset, action, expected):
    assert policy[infoset][action] == pytest.approx(expected, abs=0.01)


# 5. The equilibrium relationships hold.
def test_equilibrium_relationships(policy):
    alpha = policy["J"][BET]                  # how often P1 bluffs the J
    assert 0.0 <= alpha <= 1 / 3 + 0.01
    assert policy["K"][BET] == pytest.approx(3 * alpha, abs=0.05)
    assert policy["Qpb"][BET] == pytest.approx(alpha + 1 / 3, abs=0.05)