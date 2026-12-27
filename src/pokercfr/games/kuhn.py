"""Kuhn poker: 3 cards (J, Q, K), 2 players, 1-chip ante, 1-chip bets."""
from dataclasses import dataclass, replace
from itertools import permutations

from pokercfr.games.base import GameState

CARD_NAMES = "JQK"                  # card 0 = J, 1 = Q, 2 = K
PASS, BET = "p", "b"                # pass = check/fold, bet = bet/call
TERMINAL_HISTORIES = frozenset({"pp", "bp", "bb", "pbp", "pbb"})


@dataclass(frozen=True)
class KuhnState(GameState):         # inherits the interface from GameState
    cards: tuple[int, int] | None = None   # (P1's card, P2's card); None = not dealt yet
    history: str = ""                       # e.g. "pb"

    # --- chance -------------------------------------------------------------

    def is_chance(self) -> bool:
        return self.cards is None

    def chance_outcomes(self) -> list[tuple[tuple[int, int], float]]:
        # permutations(range(3), 2) → (0,1), (0,2), (1,0), (1,2), (2,0), (2,1)
        deals = list(permutations(range(3), 2))
        return [(deal, 1 / len(deals)) for deal in deals]

    # --- decisions ----------------------------------------------------------

    def is_terminal(self) -> bool:
        return self.history in TERMINAL_HISTORIES

    def current_player(self) -> int:
        if self.is_chance() or self.is_terminal():
            raise ValueError("no player acts at a chance or terminal state")
        return len(self.history) % 2   # players alternate: 0, 1, 0

    def legal_actions(self) -> list[str]:
        if self.is_chance() or self.is_terminal():
            return []
        return [PASS, BET]             # in Kuhn, both are always legal

    def apply(self, action) -> "KuhnState":
        if self.is_chance():
            # replace() copies a frozen dataclass, changing only the named fields
            return replace(self, cards=action)
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r} at history {self.history!r}")
        return replace(self, history=self.history + action)

    # --- payoffs and information ----------------------------------------------

    def utility(self, player: int) -> float:
        if not self.is_terminal():
            raise ValueError("utility is only defined at terminal states")

        # Your table, from P1's (player 0's) point of view:
        if self.history == "bp":                 # P2 folded
            u0 = 1
        elif self.history == "pbp":              # P1 folded
            u0 = -1
        else:                                    # showdown: pp, bb, pbb
            stake = 2 if self.history.endswith("bb") else 1
            p1_wins = self.cards[0] > self.cards[1]
            u0 = stake if p1_wins else -stake

        return u0 if player == 0 else -u0        # zero-sum: P2 gets the opposite

    def infoset_key(self) -> str:
        player = self.current_player()
        return CARD_NAMES[self.cards[player]] + self.history   # e.g. "Qp"

    def __str__(self) -> str:
        if self.cards is None:
            return "KuhnState(<not dealt>)"
        c = "".join(CARD_NAMES[i] for i in self.cards)
        return f"KuhnState(cards={c}, history={self.history!r})"