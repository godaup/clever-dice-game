"""``GameRecord``: the replayable notation of a game.

A record holds the setup (sheet, players, names, seed), **every roll** in order (with the landing
order) and every real decision. :meth:`GameRecord.replay` re-simulates the game from the recorded
rolls without any RNG, so a record stays valid when the RNG or the agents change. Forced moves
are not recorded: the engine takes them itself, on replay too.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clever.engine.actions import Action, DecisionPoint
from clever.engine.dice import Roll, ScriptedDice
from clever.engine.game import Game, Policy, drive
from clever.sheets import load_sheet

FORMAT = 1


@dataclass
class GameRecord:
    """Setup, rolls and decisions of one game, plus the final totals as a check."""

    sheet: str
    players: int
    names: list[str] = field(default_factory=list)
    seed: int | None = None
    rolls: list[Roll] = field(default_factory=list)
    decisions: list[dict[int, Action]] = field(default_factory=list)
    totals: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            'format': FORMAT,
            'sheet': self.sheet,
            'players': self.players,
            'names': self.names,
            'seed': self.seed,
            'rolls': [[[die, value] for die, value in roll] for roll in self.rolls],
            'decisions': [{str(seat): action.encode() for seat, action in d.items()} for d in self.decisions],
            'totals': self.totals,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> GameRecord:
        if data.get('format') != FORMAT:
            raise ValueError(f'unsupported record format {data.get("format")!r}')
        return GameRecord(
            sheet=data['sheet'],
            players=int(data['players']),
            names=list(data.get('names', [])),
            seed=data.get('seed'),
            rolls=[[(str(die), int(value)) for die, value in roll] for roll in data['rolls']],
            decisions=[{int(seat): Action.decode(a) for seat, a in d.items()} for d in data['decisions']],
            totals=[int(t) for t in data.get('totals', [])],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(',', ':'))

    @staticmethod
    def from_json(text: str) -> GameRecord:
        return GameRecord.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + '\n', encoding='utf-8')

    @staticmethod
    def load(path: str | Path) -> GameRecord:
        return GameRecord.from_json(Path(path).read_text(encoding='utf-8'))

    def digest(self) -> str:
        """A short hash of the record, for determinism checks."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def replay(self, log: bool = False) -> Game:
        """Re-simulate the game from the recorded rolls and decisions; checks the final totals."""
        game = Game(load_sheet(self.sheet), self.players, dice=ScriptedDice(self.rolls), log=log)
        decisions = iter(self.decisions)

        def recorded(_: Game, decision: DecisionPoint) -> dict[int, Action]:
            try:
                choice = next(decisions)
            except StopIteration:
                raise ValueError('the record has no more decisions') from None
            if sorted(choice) != list(decision.seats):
                raise ValueError(f'the record decides for seats {sorted(choice)}, the game asks {list(decision.seats)}')
            return choice

        drive(game, recorded)
        if next(decisions, None) is not None:
            raise ValueError('the record has decisions left after the game ended')
        totals = [s.total for s in game.scores()]
        if self.totals and totals != self.totals:
            raise ValueError(f'replay totals {totals} differ from the recorded {self.totals}')
        return game


def play_and_record(
    game: Game, policy: Policy, sheet_id: str, names: list[str] | None = None, seed: int | None = None
) -> GameRecord:
    """Drive a fresh game with a policy and return its record."""
    record = GameRecord(sheet=sheet_id, players=game.n, names=list(names or []), seed=seed)
    drive(game, policy, on_decision=lambda _, choice: record.decisions.append(dict(choice)))
    record.rolls = list(game.rolls)
    record.totals = [s.total for s in game.scores()]
    return record
