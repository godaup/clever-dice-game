"""The rules: dice, the turn coroutine, actions, bonuses, scoring, observations and records.

:meth:`Game.steps` yields every decision point (active picks, simultaneous passive picks, extra
dice, bonus placements, the round-4 gift) and is driven alike by matches, replays and environments.
"""

from clever.engine.actions import REROLL, SKIP, STOP, Action, ActionKind, DecisionKind, DecisionPoint
from clever.engine.dice import DiceSource, RandomDice, Roll, ScriptedDice
from clever.engine.game import FIELD, PLATTER, POOL, Game, IllegalAction, Policy, Steps, drive
from clever.engine.observation import Observation, SheetView, build_observation
from clever.engine.player import PlayerState, ScoreBreakdown, ranks
from clever.engine.record import GameRecord, play_and_record

__all__ = [
    'FIELD',
    'PLATTER',
    'POOL',
    'REROLL',
    'SKIP',
    'STOP',
    'Action',
    'ActionKind',
    'DecisionKind',
    'DecisionPoint',
    'DiceSource',
    'Game',
    'GameRecord',
    'IllegalAction',
    'Observation',
    'PlayerState',
    'Policy',
    'RandomDice',
    'Roll',
    'ScoreBreakdown',
    'ScriptedDice',
    'SheetView',
    'Steps',
    'build_observation',
    'drive',
    'play_and_record',
    'ranks',
]
