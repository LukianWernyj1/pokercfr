"""Tools for measuring how good a strategy is. Works for any solver."""
import numpy as np

from pokercfr.games.base import GameState


def expected_value(state: GameState, policy: dict[str, np.ndarray]) -> float:
    """Player 0's expected winnings if both players follow `policy`."""
    if state.is_terminal():
        return state.utility(0)
    if state.is_chance():
        return sum(p * expected_value(state.apply(o), policy)
                   for o, p in state.chance_outcomes())
    probs = policy[state.infoset_key()]
    return sum(p * expected_value(state.apply(a), policy)
               for p, a in zip(probs, state.legal_actions()))