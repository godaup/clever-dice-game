"""Greedy baselines: the most points now, optionally weighted per area (cheap, diverse opponents)."""

from __future__ import annotations

from clever.agents.valued import ValuedAgent
from clever.engine import PlayerState


class GreedyAgent(ValuedAgent):
    """Takes the move that adds the most points now; never rerolls.

    Args:
        area_weights: ``(area, weight)`` pairs; an area's points count ``weight`` times (default 1),
            which makes archetypes such as a grid player (yellow and blue).
        fox_weight: how much the fox points count (a fox hunter weighs them higher).
    """

    name = 'greedy'

    def __init__(self, area_weights: tuple[tuple[str, float], ...] = (), fox_weight: float = 1.0) -> None:
        super().__init__()
        self.area_weights = dict(area_weights)
        self.fox_weight = fox_weight

    def measure(self, player: PlayerState) -> float:
        score = player.score(self.areas)
        weights = self.area_weights
        points = sum(weights.get(area_id, 1.0) * p for area_id, p in score.areas.items())
        return points + self.fox_weight * score.fox_points
