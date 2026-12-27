"""The interface every game must implement so solvers can work on any game."""
from abc import ABC, abstractmethod
from typing import Any


class GameState(ABC):
    """One snapshot of a game. Immutable: apply() returns a new state."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """True if the hand is over."""

    @abstractmethod
    def is_chance(self) -> bool:
        """True if the next step is a random event (e.g. dealing), not a player decision."""

    @abstractmethod
    def chance_outcomes(self) -> list[tuple[Any, float]]:
        """At a chance node: every possible outcome and its probability."""

    @abstractmethod
    def current_player(self) -> int:
        """Index of the player to act (0 or 1)."""

    @abstractmethod
    def legal_actions(self) -> list[Any]:
        """Actions the current player may take."""

    @abstractmethod
    def apply(self, action: Any) -> "GameState":
        """Return the NEW state after taking `action` (a chance outcome or a player action)."""

    @abstractmethod
    def utility(self, player: int) -> float:
        """At a terminal state: chips won (positive) or lost (negative) by `player`."""

    @abstractmethod
    def infoset_key(self) -> str:
        """What the current player can observe. States they can't tell apart share a key."""