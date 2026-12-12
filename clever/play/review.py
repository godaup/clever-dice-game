"""A game step by step: the table at every recorded decision, for the review on the page.

:class:`Review` replays a :class:`~clever.engine.GameRecord` (its rolls, no agents).
:meth:`Review.timeline` lists every decision with its moves in words; :meth:`Review.frame` shows
the table at one of them, as it stood when the seats chose:

* the dice and every sheet;
* the moves the seats made there, with the dice and fields they used;
* the fields the decision before entered, with the bonuses those entries set off;
* the events in between (entries, bonuses, the roll that brought the dice now shown).

The frame after the last decision is the end of the game. A frame replays the game from its start
(about a millisecond for a whole game), so a review keeps no state between requests. The move
analysis (:mod:`clever.play.analysis`) rates the same decisions: its ``decision`` is the step here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from clever.engine import ACTIVE, Action, Game, GameRecord, ScriptedDice
from clever.i18n import ENGLISH, Translator
from clever.play.session import sheet_card
from clever.play.svg import color
from clever.play.words import event_message, move_message
from clever.sheets import load_sheet

States = list[dict[str, tuple[int, ...]]]


def target(action: Action) -> dict[str, Any]:
    """What a move uses, for highlighting it: its kind and, where it has them, its die, area, field and number."""
    view: dict[str, Any] = {'kind': action.kind.value}
    for key in ('die', 'area', 'field', 'value'):
        value = getattr(action, key)
        if value is not None:
            view['number' if key == 'value' else key] = value
    return view


class Review:
    """The table at every recorded decision of a game.

    Args:
        record: the game; it need not be finished.
        names: the players' names as shown (already translated).
        agents: what plays each seat (``human`` or an agent's name), shown on the sheets.
        seat: whose view this is (the analysed player): their sheet comes first on the page.
    """

    def __init__(
        self, record: GameRecord, names: Sequence[str], agents: Sequence[str] | None = None, seat: int = 0
    ) -> None:
        if len(names) != record.players:
            raise ValueError(f'{len(names)} names for {record.players} players')
        self.record = record
        self.sheet = load_sheet(record.sheet)
        self.names = list(names)
        self.agents = list(agents) if agents is not None else [''] * record.players
        self.seat = seat

    @property
    def steps(self) -> int:
        """The recorded decisions; frames run from 0 to this (the end of the recorded game)."""
        return len(self.record.decisions)

    def _game(self) -> Game:
        return Game(self.sheet, self.record.players, dice=ScriptedDice(self.record.rolls), log=True)

    @staticmethod
    def _states(game: Game) -> States:
        return [{area: tuple(state) for area, state in player.areas.items()} for player in game.players]

    @staticmethod
    def _where(game: Game) -> dict[str, Any]:
        decision = game.decision
        return {
            'round': game.round,
            'part': game.part,
            'active': game.active,
            'roll': game.roll_number if game.part == ACTIVE else 0,
            'kind': None if decision is None else decision.kind.value,
            'seats': [] if decision is None else list(decision.seats),
        }

    def _moves(self, game: Game, actions: dict[int, Action], t: Translator) -> list[dict[str, Any]]:
        return [
            {
                'seat': seat,
                **target(action),
                'move': action.encode(),
                'text': t.render(move_message(game, seat, action)),
            }
            for seat, action in sorted(actions.items())
        ]

    def timeline(self, t: Translator = ENGLISH) -> dict[str, Any]:
        """Every recorded decision: where in the game it fell and the moves made, in words."""
        game = self._game()
        game.start()
        steps = []
        for step, actions in enumerate(self.record.decisions):
            steps.append({'step': step, **self._where(game), 'moves': self._moves(game, actions, t)})
            game.step(actions)
        return {
            'seat': self.seat,
            'players': [
                {'seat': s, 'name': self.names[s], 'agent': self.agents[s]} for s in range(self.record.players)
            ],
            'rounds': game.rounds,
            'steps': steps,
            'finished': game.finished,
            'totals': [s.total for s in game.scores()],
        }

    def frame(self, step: int, t: Translator = ENGLISH) -> dict[str, Any]:
        """The table when the seats made decision ``step`` (``steps``: after the last one)."""
        decisions = self.record.decisions
        if not 0 <= step <= len(decisions):
            raise ValueError(f'no step {step}: the game has steps 0 to {len(decisions)}')
        game = self._game()
        before, mark = self._states(game), 0
        game.start()
        for k, actions in enumerate(decisions[:step]):
            if k == step - 1:
                before, mark = self._states(game), len(game.events or ())
            game.step(actions)
        after = self._states(game)
        changed = [
            [seat, area, field]
            for seat, (old, new) in enumerate(zip(before, after, strict=True))
            for area, state in new.items()
            for field, value in enumerate(state)
            if value != old[area][field]
        ]
        obs = game.observe(self.seat)
        views = {obs.seat_of(i): view for i, view in enumerate(obs.sheets)}
        events = (game.events or [])[mark:]
        scores = game.scores()
        return {
            'step': step,
            'steps': len(decisions),
            **self._where(game),
            'rounds': game.rounds,
            'dice': [
                {'die': die, 'value': value, 'location': where, 'color': list(color(die)), 'name': t(die, 'die')}
                for die, (value, where) in obs.dice.items()
            ],
            'dice_fields': list(obs.dice_fields),
            'extra_used': sorted(obs.extra_used),
            'sheets': [
                sheet_card(self.sheet, game, seat, views[seat], self.names[seat], self.agents[seat], t)
                for seat in range(game.n)
            ],
            'moves': self._moves(game, decisions[step], t) if step < len(decisions) else [],
            'changed': changed,
            'events': [t.render(event_message(e, game.areas, self.names)) for e in events],
            'finished': game.finished,
            'totals': [s.total for s in scores],
            'ranks': game.ranks() if game.finished else None,
        }
