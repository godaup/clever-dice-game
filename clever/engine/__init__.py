"""The rules: dice, the turn coroutine, actions, bonuses, scoring, observations and records.

:meth:`Game.steps` yields every decision point (active picks, simultaneous passive picks, extra
dice, bonus placements, the round-4 gift) and is driven alike by matches, replays and environments.
"""

from clever.engine.actions import REROLL, SKIP, STOP, Action, ActionKind, DecisionKind, DecisionPoint
from clever.engine.dice import ContinuedDice, DiceSource, RandomDice, Roll, ScriptedDice
from clever.engine.game import (
    ACTIVE,
    FIELD,
    GIFTS,
    PASSIVE,
    PLATTER,
    POOL,
    SOLO_PASSIVE,
    CompiledSheet,
    Game,
    IllegalAction,
    Placement,
    Policy,
    Position,
    Snapshot,
    Steps,
    compile_sheet,
    drive,
    pick_actions,
    placements,
)
from clever.engine.observation import Observation, SheetView, build_observation
from clever.engine.player import PlayerState, ScoreBreakdown, ranks
from clever.engine.record import GameRecord, play_and_record

__all__ = [
    'ACTIVE',
    'GIFTS',
    'PASSIVE',
    'SOLO_PASSIVE',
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
    'CompiledSheet',
    'ContinuedDice',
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
    'Placement',
    'Position',
    'Snapshot',
    'Steps',
    'build_observation',
    'compile_sheet',
    'drive',
    'pick_actions',
    'placements',
    'play_and_record',
    'ranks',
]
