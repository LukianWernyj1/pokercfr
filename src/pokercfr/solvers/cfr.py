"""Vanilla Counterfactual Regret Minimization (CFR)."""
import numpy as np

from pokercfr.games.base import GameState


class InfoSetNode:
    """Everything CFR remembers about one information set."""

    def __init__(self, actions: list) -> None:
        n = len(actions)
        self.actions = actions
        self.regret_sum = np.zeros(n)            # cumulative regret per action
        self.strategy_sum = np.zeros(n)          # running total, for the average strategy
        self.strategy = np.full(n, 1.0 / n)      # current strategy, starts uniform

    def update_strategy(self) -> None:
        """Regret matching: play in proportion to positive cumulative regret."""
        positive = np.maximum(self.regret_sum, 0.0)   # negative regrets count as 0
        total = positive.sum()
        if total > 0:
            self.strategy = positive / total
        else:
            self.strategy = np.full(len(self.actions), 1.0 / len(self.actions))

    def average_strategy(self) -> np.ndarray:
        """The strategy that converges to equilibrium."""
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.full(len(self.actions), 1.0 / len(self.actions))


class CFRSolver:
    """Vanilla CFR: walk the entire game tree once per iteration."""

    def __init__(self, root: GameState) -> None:
        self.root = root
        self.nodes: dict[str, InfoSetNode] = {}
        self.iterations = 0

    def train(self, iterations: int) -> None:
        for _ in range(iterations):
            self._cfr(self.root, reach0=1.0, reach1=1.0, reach_chance=1.0)
            # Update every strategy AFTER the full tree walk, so the whole
            # iteration plays one consistent strategy.
            for node in self.nodes.values():
                node.update_strategy()
            self.iterations += 1

    def average_policy(self) -> dict[str, np.ndarray]:
        """The trained strategy: infoset key -> action probabilities."""
        return {key: node.average_strategy() for key, node in self.nodes.items()}

    def _get_node(self, state: GameState) -> InfoSetNode:
        """Look up this state's infoset node, creating it the first time we see it."""
        key = state.infoset_key()
        if key not in self.nodes:
            self.nodes[key] = InfoSetNode(state.legal_actions())
        return self.nodes[key]

    def _cfr(self, state: GameState, reach0: float, reach1: float,
             reach_chance: float) -> float:
        """Walk the subtree below `state`. Returns its expected value for player 0."""
        # Leaf: the hand is over.
        if state.is_terminal():
            return state.utility(0)

        # Chance node: average over every deal, weighted by its probability.
        if state.is_chance():
            value = 0.0
            for outcome, prob in state.chance_outcomes():
                value += prob * self._cfr(state.apply(outcome), reach0, reach1,
                                          reach_chance * prob)
            return value

        # Decision node.
        player = state.current_player()
        node = self._get_node(state)
        strategy = node.strategy

        # Value of each action: recurse into each child, multiplying the acting
        # player's reach probability by the chance of taking that action.
        action_values = np.zeros(len(node.actions))
        for i, action in enumerate(node.actions):
            child = state.apply(action)
            if player == 0:
                action_values[i] = self._cfr(child, reach0 * strategy[i], reach1, reach_chance)
            else:
                action_values[i] = self._cfr(child, reach0, reach1 * strategy[i], reach_chance)

        # Value of this node under the current strategy (a weighted average).
        node_value = strategy @ action_values           # @ = dot product

        # Values are from P1's point of view; flip the sign for P2 (zero-sum).
        sign = 1.0 if player == 0 else -1.0
        my_reach = reach0 if player == 0 else reach1
        opp_reach = (reach1 if player == 0 else reach0) * reach_chance

        # Regret: how much better each action was than the strategy overall,
        # weighted by how likely OTHERS were to bring us here (the counterfactual part).
        node.regret_sum += opp_reach * sign * (action_values - node_value)
        # Average strategy: weighted by how likely WE were to get here.
        node.strategy_sum += my_reach * strategy

        return node_value