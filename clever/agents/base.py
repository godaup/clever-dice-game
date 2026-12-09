"""The agent interface and the random baseline."""

from __future__ import annotations

import random

from clever.engine import Action, Observation


class Agent:
    """Decides one move from an observation. Subclasses implement :meth:`decide`."""

    name = 'agent'
    needs_position = False  # search agents: observations then carry the position to fork

    def decide(self, observation: Observation) -> Action:
        """Return one of ``observation.legal``."""
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> None:
        """Called before every game (re-seed any randomness here)."""


class RandomAgent(Agent):
    """Any legal move, uniformly at random."""

    name = 'random'

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng.seed(seed)

    def decide(self, observation: Observation) -> Action:
        return self.rng.choice(observation.legal)
