"""The built-in agents by name, as picklable recipes (so games can run in worker processes).

An agent with an optional dependency (the trained network needs PyTorch) names its class by import
path, ``'module:Class'``, which is imported only when the agent is built; its spec lists what it
``requires``, so it is listed everywhere and offered only where that is installed. Besides the
names in :data:`AGENTS`, :func:`resolve_agent` takes ``neural:<checkpoint.pt>`` (and
``neural-search:<checkpoint.pt>``): a network of one's own.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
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
    cls: type[Agent] | str  # a class, or 'module:Class', imported when the agent is built
    kwargs: tuple[tuple[str, Any], ...] = ()
    description: str = ''
    requires: tuple[str, ...] = ()  # modules the agent needs beyond the core (e.g. 'torch')
    sheets: tuple[str, ...] = ()  # the sheets the agent is made for (empty: any sheet)

    @classmethod
    def of(
        cls,
        spec_name: str,
        agent_cls: type[Agent] | str,
        /,
        description: str = '',
        requires: tuple[str, ...] = (),
        sheets: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> AgentSpec:
        return cls(spec_name, agent_cls, tuple(sorted(kwargs.items())), description, requires, sheets)

    @property
    def available(self) -> bool:
        """Whether everything the agent requires is installed."""
        return all(importlib.util.find_spec(module) is not None for module in self.requires)

    def plays(self, sheet_id: str) -> bool:
        """Whether the agent is made for the sheet (the bundled network and the archetypes know only one)."""
        return not self.sheets or sheet_id in self.sheets

    def agent_class(self) -> type[Agent]:
        if not isinstance(self.cls, str):
            return self.cls
        module, _, attr = self.cls.partition(':')
        agent_cls: type[Agent] = getattr(importlib.import_module(module), attr)
        return agent_cls

    def build(self) -> Agent:
        agent = self.agent_class()(**dict(self.kwargs))
        agent.name = self.name
        return agent


NEURAL = 'clever.ml.agent:NeuralAgent'
SEARCH = 'clever.ml.search:SearchAgent'
NETWORK_AGENTS = {'neural': NEURAL, 'neural-search': SEARCH}  # the prefixes of neural:<checkpoint.pt>
FIRST = ('ganz_schoen_clever',)  # the archetypes' areas and the bundled network belong to the first sheet


AGENTS: dict[str, AgentSpec] = {
    spec.name: spec
    for spec in (
        AgentSpec.of('random', RandomAgent, description='any legal move, uniformly at random'),
        AgentSpec.of('greedy', GreedyAgent, description='the most points now'),
        AgentSpec.of(
            'grid',
            GreedyAgent,
            description='greedy, yellow and blue points count double',
            sheets=FIRST,
            area_weights=(('blue', 2.0), ('yellow', 2.0)),
        ),
        AgentSpec.of(
            'track',
            GreedyAgent,
            description='greedy, green and purple points count double',
            sheets=FIRST,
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
        AgentSpec.of(
            'neural',
            NEURAL,
            description='the bundled trained network, one forward pass per move (needs PyTorch)',
            requires=('torch',),
            sheets=FIRST,
        ),
        AgentSpec.of(
            'neural-search',
            SEARCH,
            description='the bundled network, plus expectimax over the next roll for active picks (needs PyTorch)',
            requires=('torch',),
            sheets=FIRST,
        ),
    )
}


def resolve_agent(entry: str) -> AgentSpec:
    """A registry name, or ``neural:<checkpoint.pt>`` / ``neural-search:<checkpoint.pt>`` for a network of one's own."""
    prefix, colon, path = entry.partition(':')
    if colon and prefix in NETWORK_AGENTS:
        path = os.path.abspath(path)
        label = f'{prefix}:{os.path.splitext(os.path.basename(path))[0]}'
        cls = NETWORK_AGENTS[prefix]
        return AgentSpec.of(label, cls, description=f'the network in {path}', requires=('torch',), checkpoint=path)
    try:
        return AGENTS[entry]
    except KeyError:
        raise ValueError(f'unknown agent {entry!r}; known: {", ".join(AGENTS)} or neural:<checkpoint.pt>') from None


def build_agent(name: str) -> Agent:
    """A fresh agent by its registry name (or ``neural:<checkpoint.pt>``)."""
    return resolve_agent(name).build()
