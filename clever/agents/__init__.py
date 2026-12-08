"""Agents: the ``decide(observation) -> action`` interface, baselines and matches."""

from clever.agents.base import Agent, RandomAgent
from clever.agents.match import play_match

AGENTS: dict[str, type[Agent]] = {'random': RandomAgent}

__all__ = ['AGENTS', 'Agent', 'RandomAgent', 'play_match']
