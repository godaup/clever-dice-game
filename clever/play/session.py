"""One human seat against agents, stepped one human decision at a time.

:class:`HumanSession` holds a :class:`~clever.engine.Game` that keeps its events. The agent seats play
until the human must decide (in the passive turn the human and the agents decide at once), and
:meth:`HumanSession.state` returns a JSON-ready view for the page: the sheets as SVG, the dice, the
legal actions in words, and the events since the human's last move, so the page can replay what the
agents did and how a bonus chain resolved, step by step. Nothing in this game is hidden, so the
view is the whole table.

Every decision is kept, so :meth:`HumanSession.record` is a :class:`~clever.engine.GameRecord` that
``clever replay`` checks.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from clever.agents import AGENTS, Agent, build_agent
from clever.engine import Action, ActionKind, Game, GameRecord, Observation, SheetView
from clever.engine.events import describe
from clever.play.svg import COLORS, action_name, bonus_text, color, sheet_svg
from clever.sheets import bundled_sheets, load_sheet

HUMAN = 'human'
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


def solo_rating(total: int) -> dict[str, Any]:
    """Where a solo total lands on the scale: its band (``200–219``), words and level (0 = the top)."""
    for level, (low, high, words) in enumerate(SOLO_SCALE):
        if total >= low:
            band = f'over {low - 1}' if high is None else (f'under {high + 1}' if low == 0 else f'{low}–{high}')
            return {'band': band, 'words': words, 'level': level}
    raise ValueError(f'negative total {total}')  # pragma: no cover - totals are never negative


def scale() -> list[dict[str, Any]]:
    """The solo scale, top band first."""
    return [solo_rating(low) for low, _, _ in SOLO_SCALE]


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


def offered_agents() -> list[str]:
    """The registry's agents whose requirements are installed (the network needs PyTorch)."""
    return [name for name, spec in AGENTS.items() if spec.available]


def menu_options() -> dict[str, Any]:
    """What the new-game menu offers."""
    return {
        'agents': [{'id': name, 'description': AGENTS[name].description} for name in offered_agents()],
        'sheets': bundled_sheets(),
        'default': GameConfig().to_dict(),
        'min_players': MIN_PLAYERS,
        'max_players': MAX_PLAYERS,
        'scale': scale(),
        'colors': {name: list(c) for name, c in COLORS.items()},
    }


class HumanSession:
    """A game with exactly one human seat; the other seats are agents."""

    def __init__(self, config: GameConfig) -> None:
        seats = config.seats
        if not MIN_PLAYERS <= len(seats) <= MAX_PLAYERS:
            raise ConfigError(f'{MIN_PLAYERS} to {MAX_PLAYERS} players, not {len(seats)}')
        if seats.count(HUMAN) != 1:
            raise ConfigError('choose exactly one human seat')
        offered = offered_agents()
        unknown = [name for name in seats if name != HUMAN and name not in offered]
        if unknown:
            raise ConfigError(f'unknown agent(s) {", ".join(unknown)}; known: {", ".join(offered)}')
        if config.sheet not in bundled_sheets():
            raise ConfigError(f'unknown sheet {config.sheet!r}')
        self.config = config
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
        self._advance()

    def _name(self, seat: int) -> str:
        if seat == self.human:
            return 'You'
        name = self.config.seats[seat]
        twins = self.config.seats.count(name) > 1
        return f'{name} {seat + 1}' if twins else name

    # -- play ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.game.finished

    def _step(self, actions: dict[int, Action]) -> None:
        self.decisions.append(dict(actions))
        self.game.step(actions)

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

    def _action(self, index: int, action: Action, obs: Observation) -> dict[str, Any]:
        game = self.game
        view: dict[str, Any] = {'index': index, 'kind': action.kind.value}
        if action.area is not None and action.field is not None:
            area = game.areas[action.area]
            view.update(area=action.area, field=action.field)
            where = f'{action.area} {area.field_label(action.field)}'
            if action.kind is ActionKind.PICK:
                assert action.die is not None
                face, value = game.values[action.die], area.die_value(action.die, game.values)
                view.update(die=action.die, value=value)
                shown = f'{action.die} {face}' + (f' (= {value})' if value != face else '')
                view['text'] = f'{shown} → {where}'
            else:
                view['text'] = f'{bonus_text(obs.bonus) if obs.bonus else "bonus"} → {where}'
        elif action.kind is ActionKind.REROLL:
            left = obs.own.available('reroll')
            view['text'] = f'Reroll all dice still in play ({left} {action_name("reroll", left != 1)} left)'
        elif action.kind is ActionKind.SKIP:
            view['text'] = 'Use no die'
        else:
            view['text'] = 'Take no more extra dice'
        return view

    def _sheet(self, seat: int, view: SheetView) -> dict[str, Any]:
        score = view.score
        return {
            'seat': seat,
            'name': self.names[seat],
            'agent': self.config.seats[seat],
            'svg': sheet_svg(self.sheet, self.game.areas, view),
            'areas': dict(score.areas),
            'foxes': score.foxes,
            'fox_value': score.fox_value,
            'fox_points': score.fox_points,
            'total': score.total,
            'actions': {a: view.available(a) for a in self.sheet.actions},
        }

    def state(self) -> dict[str, Any]:
        """The JSON-ready view of the table for the human seat."""
        game = self.game
        obs = self.observation()
        views = {obs.seat_of(i): view for i, view in enumerate(obs.sheets)}
        events = game.events or []
        state: dict[str, Any] = {
            'config': self.config.to_dict(),
            'seed': self.seed,
            'sheet': {'id': self.sheet.id, 'name': self.sheet.name, 'areas': list(game.areas)},
            'human': self.human,
            'players': [{'seat': s, 'name': self.names[s], 'agent': self.config.seats[s]} for s in range(game.n)],
            'round': obs.round,
            'rounds': obs.rounds,
            'part': obs.part,
            'active': obs.active,
            'roll': obs.roll,
            'decision': obs.decision.value if obs.decision is not None else None,
            'bonus': None if obs.bonus is None else {'code': obs.bonus.code, 'text': bonus_text(obs.bonus)},
            'dice': [
                {'die': die, 'value': value, 'location': where, 'color': list(color(die))}
                for die, (value, where) in obs.dice.items()
            ],
            'dice_fields': list(obs.dice_fields),
            'extra_used': sorted(obs.extra_used),
            'actions': [self._action(i, action, obs) for i, action in enumerate(obs.legal)],
            'sheets': [self._sheet(seat, views[seat]) for seat in range(game.n)],
            'events': [{**e.to_dict(), 'text': describe(e, game.areas).strip()} for e in events[self.mark :]],
            'done': self.done,
            'result': self.result(),
        }
        return state

    def result(self) -> dict[str, Any] | None:
        """The final scores, ranks and winners (``None`` while the game runs); solo: the rating."""
        game = self.game
        if not game.finished:
            return None
        scores, ranks = game.scores(), game.ranks()
        result: dict[str, Any] = {
            'totals': [s.total for s in scores],
            'ranks': ranks,
            'winners': [seat for seat, rank in enumerate(ranks) if rank == 1],
        }
        if game.n == 1:
            result['solo'] = solo_rating(scores[0].total)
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
