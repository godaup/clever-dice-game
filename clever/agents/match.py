"""Play one game between agents and record it."""

from __future__ import annotations

from collections.abc import Sequence

from clever.agents.base import Agent
from clever.engine import Action, DecisionPoint, Game, GameRecord, play_and_record
from clever.sheets import load_sheet


def play_match(
    agents: Sequence[Agent],
    seed: int | None = None,
    sheet_id: str = 'ganz_schoen_clever',
    log: bool = False,
) -> tuple[Game, GameRecord]:
    """One game with one agent per seat (one agent = the solo game). Agents are re-seeded from ``seed``."""
    game = Game(load_sheet(sheet_id), len(agents), seed=seed, log=log)
    for seat, agent in enumerate(agents):
        agent.reset(None if seed is None else seed * 1000 + seat + 1)

    def policy(g: Game, decision: DecisionPoint) -> dict[int, Action]:
        return {seat: agents[seat].decide(g.observe(seat, agents[seat].needs_position)) for seat in decision.seats}

    record = play_and_record(game, policy, sheet_id, names=[a.name for a in agents], seed=seed)
    return game, record
