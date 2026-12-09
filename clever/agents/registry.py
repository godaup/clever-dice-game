"""The built-in agents by name, as picklable recipes (so games can run in worker processes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from clever.agents.base import Agent, RandomAgent
from clever.agents.baselines import GreedyAgent
from clever.agents.heuristic import HeuristicAgent
from clever.agents.lookahead import LookaheadAgent


@dataclass(frozen=True)
class AgentSpec:
    """A recipe for an agent: its class and keyword arguments; the agent takes the spec's name."""

    name: str
    cls: type[Agent]
    kwargs: tuple[tuple[str, Any], ...] = ()
    description: str = ''

    @classmethod
    def of(cls, spec_name: str, agent_cls: type[Agent], /, description: str = '', **kwargs: Any) -> AgentSpec:
        return cls(spec_name, agent_cls, tuple(sorted(kwargs.items())), description)

    def build(self) -> Agent:
        agent = self.cls(**dict(self.kwargs))
        agent.name = self.name
        return agent


AGENTS: dict[str, AgentSpec] = {
    spec.name: spec
    for spec in (
        AgentSpec.of('random', RandomAgent, description='any legal move, uniformly at random'),
        AgentSpec.of('greedy', GreedyAgent, description='the most points now'),
        AgentSpec.of(
            'grid',
            GreedyAgent,
            description='greedy, yellow and blue points count double',
            area_weights=(('blue', 2.0), ('yellow', 2.0)),
        ),
        AgentSpec.of(
            'track',
            GreedyAgent,
            description='greedy, green and purple points count double',
            area_weights=(('green', 2.0), ('purple', 2.0)),
        ),
        AgentSpec.of('fox', GreedyAgent, description='greedy, fox points count triple', fox_weight=3.0),
        AgentSpec.of(
            'heuristic',
            HeuristicAgent,
            description='the projected final score, with the dice left in the turn and sampled rerolls',
        ),
        AgentSpec.of(
            'lookahead',
            LookaheadAgent,
            description='heuristic, plus expectimax over the next roll for active picks (on forks of the game)',
        ),
    )
}


def build_agent(name: str) -> Agent:
    """A fresh agent by its registry name."""
    try:
        return AGENTS[name].build()
    except KeyError:
        raise ValueError(f'unknown agent {name!r}; known: {", ".join(AGENTS)}') from None
