"""Agents: the ``decide(observation) -> action`` interface, baselines, search, matches and benchmarks."""

from clever.agents.base import Agent, RandomAgent
from clever.agents.baselines import GreedyAgent
from clever.agents.heuristic import HeuristicAgent
from clever.agents.lookahead import LookaheadAgent
from clever.agents.match import play_match
from clever.agents.registry import AGENTS, AgentSpec, build_agent, resolve_agent
from clever.agents.value import Clock, Evaluator, Weights

__all__ = [
    'AGENTS',
    'Agent',
    'AgentSpec',
    'Clock',
    'Evaluator',
    'GreedyAgent',
    'HeuristicAgent',
    'LookaheadAgent',
    'RandomAgent',
    'Weights',
    'build_agent',
    'play_match',
    'resolve_agent',
]
