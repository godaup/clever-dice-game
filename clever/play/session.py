"""One human seat against agents, stepped one human decision at a time.

:class:`HumanSession` holds a :class:`~clever.engine.Game` that keeps its events. The agent seats play
until the human must decide (in the passive turn the human and the agents decide at once), and
:meth:`HumanSession.state` returns a JSON-ready view for the page, in the player's language: the
sheets as SVG, the dice, the legal actions in words, and the events since the human's last move, so
the page can replay what the agents did and how a bonus chain resolved, step by step. Nothing in
this game is hidden, so the view is the whole table.

Every decision is kept, so :meth:`HumanSession.record` is a :class:`~clever.engine.GameRecord` that
``clever replay`` checks, and :meth:`HumanSession.saved` / :meth:`HumanSession.restore` save a game
and pick it up again (:mod:`clever.storage`): the same seed and the recorded decisions rebuild it.
The agents are not asked again for their recorded moves (that would take seconds for the searching
ones), so an agent that draws random numbers may continue differently than it would have without
the break; a restored game still goes on the same way every time it is restored.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from clever.agents import AGENTS, Agent, build_agent
from clever.areas import EMPTY
from clever.engine import Action, Game, GameRecord, IllegalAction, Observation, SheetView
from clever.i18n import ENGLISH, Message, Translator, msg
from clever.play.rating import RATED_SHEET
from clever.play.svg import COLORS, color, sheet_svg
from clever.play.words import bonus_message, event_message, move_message
from clever.sheets import Sheet, bundled_sheets, load_sheet
from clever.storage import new_id, now

HUMAN = 'human'
YOU = 'You'
MIN_PLAYERS, MAX_PLAYERS = 1, 4
DEFAULT_SHEET = 'ganz_schoen_clever'
DEFAULT_SEATS = (HUMAN, 'heuristic')

# The rulebook's solo bands (lowest and highest total), in our own words; the top one is open.
SOLO_SCALE: tuple[tuple[int, int | None, str], ...] = (
    (281, None, 'Brilliant'),
    (260, 280, 'Outstanding'),
    (240, 259, 'Excellent'),
    (220, 239, 'Very strong'),
    (200, 219, 'Strong'),
    (180, 199, 'Good'),
    (160, 179, 'Decent'),
    (140, 159, 'Fair'),
    (0, 139, 'Keep practising'),
)


class ConfigError(ValueError):
    """A game the menu cannot start, or a move the game cannot take."""


def _band(low: int, high: int | None) -> Message:
    if high is None:
        return msg('over {n}', n=low - 1)
    if low == 0:
        return msg('under {n}', n=high + 1)
    return msg('{low}–{high}', low=low, high=high)


def solo_rating(total: int, t: Translator = ENGLISH) -> dict[str, Any]:
    """Where a solo total lands on the scale: its band (``200–219``), words and level (0 = the top)."""
    for level, (low, high, words) in enumerate(SOLO_SCALE):
        if total >= low:
            return {'band': t.render(_band(low, high)), 'words': t(words), 'level': level}
    raise ValueError(f'negative total {total}')  # pragma: no cover - totals are never negative


def scale(t: Translator = ENGLISH) -> list[dict[str, Any]]:
    """The solo scale, top band first."""
    return [solo_rating(low, t) for low, _, _ in SOLO_SCALE]


@dataclass
class GameConfig:
    """The menu's choices: one entry per seat (``human`` or an agent name), the seed, the sheet."""

    seats: list[str] = field(default_factory=lambda: list(DEFAULT_SEATS))
    seed: int | None = None
    sheet: str = DEFAULT_SHEET

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameConfig:
        seats = data.get('seats', list(DEFAULT_SEATS))
        if not isinstance(seats, list) or not all(isinstance(s, str) for s in seats):
            raise ConfigError('seats must be a list of names')
        seed = data.get('seed')
        if seed is not None and seed != '':
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                raise ConfigError(f'the seed must be a whole number, not {seed!r}') from None
        else:
            seed = None
        return cls(seats=list(seats), seed=seed, sheet=str(data.get('sheet') or DEFAULT_SHEET))

    def to_dict(self) -> dict[str, Any]:
        return {'seats': list(self.seats), 'seed': self.seed, 'sheet': self.sheet}


def offered_agents(sheet_id: str | None = None) -> list[str]:
    """The registry's agents whose requirements are installed (the network needs PyTorch), for a sheet."""
    return [name for name, spec in AGENTS.items() if spec.available and (sheet_id is None or spec.plays(sheet_id))]


def menu_options(t: Translator = ENGLISH) -> dict[str, Any]:
    """What the new-game menu offers: the agents, and per sheet its name and the agents made for it."""
    sheets = [load_sheet(sheet_id) for sheet_id in bundled_sheets()]
    return {
        'agents': [{'id': name, 'description': t(AGENTS[name].description)} for name in offered_agents()],
        'sheets': [
            {'id': s.id, 'name': s.name, 'agents': offered_agents(s.id), 'rated': s.id == RATED_SHEET} for s in sheets
        ],
        'default': GameConfig().to_dict(),
        'min_players': MIN_PLAYERS,
        'max_players': MAX_PLAYERS,
        'scale': scale(t),
        'colors': {name: list(c) for name, c in COLORS.items()},
    }


def _filled(state: Sequence[int]) -> int:
    return sum(1 for value in state if value != EMPTY)


def sheet_card(
    sheet: Sheet, game: Game, seat: int, view: SheetView, name: str, agent: str, t: Translator
) -> dict[str, Any]:
    """A seat's sheet as the page shows it: the drawing, the points per area and the actions left."""
    score = view.score
    return {
        'seat': seat,
        'name': name,
        'agent': agent,
        'svg': sheet_svg(sheet, game.areas, view, t),
        'areas': dict(score.areas),
        'foxes': score.foxes,
        'fox_value': score.fox_value,
        'fox_points': score.fox_points,
        'total': score.total,
        'actions': {a: view.available(a) for a in sheet.actions},
    }


class HumanSession:
    """A game with exactly one human seat; the other seats are agents.

    Args:
        config: the menu's choices.
        game_id: the id of a saved game (a new one by default).
        decisions: decisions to replay first (a saved game's record).
        hints: coach hints taken so far.
    """

    def __init__(
        self,
        config: GameConfig,
        game_id: str | None = None,
        decisions: Sequence[dict[int, Action]] = (),
        hints: int = 0,
    ) -> None:
        seats = config.seats
        if not MIN_PLAYERS <= len(seats) <= MAX_PLAYERS:
            raise ConfigError(f'{MIN_PLAYERS} to {MAX_PLAYERS} players, not {len(seats)}')
        if seats.count(HUMAN) != 1:
            raise ConfigError('choose exactly one human seat')
        if config.sheet not in bundled_sheets():
            raise ConfigError(f'unknown sheet {config.sheet!r}')
        offered = offered_agents()
        unknown = [name for name in seats if name != HUMAN and name not in offered]
        if unknown:
            raise ConfigError(f'unknown agent(s) {", ".join(unknown)}; known: {", ".join(offered)}')
        fitting = offered_agents(config.sheet)
        unfit = [name for name in seats if name != HUMAN and name not in fitting]
        if unfit:
            raise ConfigError(f'{", ".join(unfit)} cannot play {config.sheet!r}; these can: {", ".join(fitting)}')
        self.config = config
        self.id = game_id or new_id()
        self.created = now()
        self.finished_at: str | None = None
        self.hints = hints
        self.seed = config.seed if config.seed is not None else random.randrange(2**31)
        self.human = seats.index(HUMAN)
        self.sheet = load_sheet(config.sheet)
        self.game = Game(self.sheet, len(seats), seed=self.seed, log=True)
        self.agents: dict[int, Agent] = {}
        for seat, name in enumerate(seats):
            if seat != self.human:
                agent = self.agents[seat] = build_agent(name)
                agent.reset(self.seed * 1000 + seat + 1)  # as play_match seeds them
        self.names = [self._name(seat) for seat in range(len(seats))]
        self.decisions: list[dict[int, Action]] = []
        self.mark = 0  # the events from here on happened since the human's last move
        self.game.start()
        for step in decisions:
            self._replay(step)
        self._advance()

    def _name(self, seat: int) -> str:
        if seat == self.human:
            return YOU
        name = self.config.seats[seat]
        twins = self.config.seats.count(name) > 1
        return f'{name} {seat + 1}' if twins else name

    def display_names(self, t: Translator = ENGLISH) -> list[str]:
        """The players' names as the page shows them (``You`` translated)."""
        return [t(YOU) if seat == self.human else name for seat, name in enumerate(self.names)]

    # -- play ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.game.finished

    def _step(self, actions: dict[int, Action]) -> None:
        self.decisions.append(dict(actions))
        self.game.step(actions)
        if self.game.finished and self.finished_at is None:
            self.finished_at = now()

    def _agent_moves(self) -> dict[int, Action]:
        game, decision = self.game, self.game.decision
        assert decision is not None
        return {
            seat: agent.decide(game.observe(seat, agent.needs_position))
            for seat, agent in self.agents.items()
            if seat in decision.seats
        }

    def _advance(self) -> None:
        """Let the agents play until the human must decide or the game ends."""
        while self.game.decision is not None and self.human not in self.game.decision.seats:
            self._step(self._agent_moves())

    def _replay(self, step: dict[int, Action]) -> None:
        """Play a recorded decision again (restoring a saved game)."""
        decision = self.game.decision
        if decision is None or sorted(step) != list(decision.seats):
            raise ConfigError('the saved game no longer matches the rules: it cannot be restored')
        if self.human in step:
            self.mark = len(self.game.events or ())
        try:
            self._step(step)
        except IllegalAction as exc:
            raise ConfigError(f'the saved game no longer matches the rules ({exc})') from None

    def act(self, index: int) -> None:
        """Play the human's ``index``-th legal action (as listed in :meth:`state`)."""
        decision = self.game.decision
        if decision is None:
            raise ConfigError('the game is over')
        legal = self.game.legal[self.human]
        if not 0 <= index < len(legal):
            raise ConfigError(f'no legal action #{index}')
        moves = self._agent_moves()
        moves[self.human] = legal[index]
        self.mark = len(self.game.events or ())
        self._step(moves)
        self._advance()

    # -- views -----------------------------------------------------------------
    def observation(self) -> Observation:
        return self.game.observe(self.human)

    def _action(self, index: int, action: Action, t: Translator) -> dict[str, Any]:
        game = self.game
        view: dict[str, Any] = {'index': index, 'kind': action.kind.value}
        if action.area is not None and action.field is not None:
            view.update(area=action.area, field=action.field)
            if action.die is not None:
                view.update(die=action.die, value=game.areas[action.area].die_value(action.die, game.values))
            if action.value is not None:  # a number of the player's choice
                view.update(number=action.value)
        elif action.die is not None:  # a return
            view.update(die=action.die)
        view['text'] = t.render(move_message(game, self.human, action))
        return view

    def state(self, t: Translator = ENGLISH) -> dict[str, Any]:
        """The JSON-ready view of the table for the human seat, in the language of ``t``."""
        game = self.game
        obs = self.observation()
        names = self.display_names(t)
        views = {obs.seat_of(i): view for i, view in enumerate(obs.sheets)}
        events = game.events or []
        bonus = None if obs.bonus is None else {'code': obs.bonus.code, 'text': t.render(bonus_message(obs.bonus))}
        return {
            'id': self.id,
            'config': self.config.to_dict(),
            'seed': self.seed,
            'sheet': {
                'id': self.sheet.id,
                'name': self.sheet.name,
                'areas': list(game.areas),
                'area_names': {area: t.area(area) for area in game.areas},
            },
            'human': self.human,
            'players': [{'seat': s, 'name': names[s], 'agent': self.config.seats[s]} for s in range(game.n)],
            'round': obs.round,
            'rounds': obs.rounds,
            'part': obs.part,
            'active': obs.active,
            'roll': obs.roll,
            'decision': obs.decision.value if obs.decision is not None else None,
            'bonus': bonus,
            'dice': [
                {'die': die, 'value': value, 'location': where, 'color': list(color(die)), 'name': t(die, 'die')}
                for die, (value, where) in obs.dice.items()
            ],
            'dice_fields': list(obs.dice_fields),
            'extra_used': sorted(obs.extra_used),
            'actions': [self._action(i, action, t) for i, action in enumerate(obs.legal)],
            'sheets': [
                sheet_card(self.sheet, game, seat, views[seat], names[seat], self.config.seats[seat], t)
                for seat in range(game.n)
            ],
            'events': [
                {**e.to_dict(), 'text': t.render(event_message(e, game.areas, names))} for e in events[self.mark :]
            ],
            'done': self.done,
            'hints': self.hints,
            'result': self.result(t),
        }

    def result(self, t: Translator = ENGLISH) -> dict[str, Any] | None:
        """The final facts of every seat (``None`` while the game runs), as ratings and achievements read them.

        Totals, ranks and winners; per seat the points per area, the foxes and their value, the fields
        filled per area and the actions earned and used; solo on the first sheet: the rating on the
        rulebook's scale.
        """
        game = self.game
        if not game.finished:
            return None
        scores, ranks = game.scores(), game.ranks()
        players = game.players
        result: dict[str, Any] = {
            'totals': [s.total for s in scores],
            'ranks': ranks,
            'winners': [seat for seat, rank in enumerate(ranks) if rank == 1],
            'areas': [dict(s.areas) for s in scores],
            'foxes': [s.foxes for s in scores],
            'fox_value': [s.fox_value for s in scores],
            'filled': [{area: _filled(state) for area, state in p.areas.items()} for p in players],
            'sizes': {area_id: area.size for area_id, area in game.areas.items()},
            'earned': [dict(p.earned) for p in players],
            'used': [dict(p.used) for p in players],
        }
        if game.n == 1 and self.sheet.id == DEFAULT_SHEET:  # the rulebook's scale is the first sheet's
            result['solo'] = solo_rating(scores[0].total, t)
        return result

    def record(self) -> GameRecord:
        """The game so far as a GameRecord; ``clever replay`` checks a finished one."""
        game = self.game
        return GameRecord(
            sheet=self.sheet.id,
            players=game.n,
            names=list(self.names),
            seed=self.seed,
            rolls=list(game.rolls),
            decisions=[dict(d) for d in self.decisions],
            totals=[s.total for s in game.scores()] if game.finished else [],
        )

    # -- saving ------------------------------------------------------------------
    def progress(self) -> dict[str, Any] | None:
        """Where an unfinished game stands (``None`` once it is over)."""
        game = self.game
        return None if game.finished else {'round': game.round, 'rounds': game.rounds}

    def saved(self) -> dict[str, Any]:
        """The game as a :class:`~clever.storage.Store` file: the choices, players, record and result."""
        return {
            'id': self.id,
            'created': self.created,
            'finished': self.done,
            'finished_at': self.finished_at,
            'config': {**self.config.to_dict(), 'seed': self.seed},
            'human': self.human,
            'players': [{'name': self.names[s], 'agent': self.config.seats[s]} for s in range(self.game.n)],
            'progress': self.progress(),
            'hints': self.hints,
            'result': self.result(),
            'record': self.record().to_dict(),
        }

    @classmethod
    def restore(cls, saved: dict[str, Any]) -> HumanSession:
        """Rebuild a game from :meth:`saved`: the same seed, every recorded decision replayed."""
        try:
            record = GameRecord.from_dict(saved['record'])
            config = GameConfig.from_dict(saved['config'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f'the saved game cannot be read ({exc})') from None
        session = cls(config, game_id=str(saved['id']), decisions=record.decisions, hints=int(saved.get('hints', 0)))
        if session.game.rolls[: len(record.rolls)] != record.rolls:
            raise ConfigError('the saved game no longer matches the dice: it cannot be restored')
        session.created = str(saved.get('created') or session.created)
        session.finished_at = saved.get('finished_at') or session.finished_at
        return session
