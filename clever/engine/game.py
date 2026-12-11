"""The rules: one coroutine drives a whole game.

:meth:`Game.steps` is the single source of truth for turn order. It yields a
:class:`~clever.engine.actions.DecisionPoint` whenever players must decide and receives
``{seat: Action}`` for the deciding seats; :func:`drive` runs it with a policy, and matches,
replays and environments all go through it. A decision with exactly one legal action is taken
automatically and never yielded (nor recorded), so every yielded decision is a real choice.
A game can also hold its coroutine itself: :meth:`Game.start` and :meth:`Game.step`.

**Positions and forks.** A round is played in *turns*: a seat's active turn with the passive turn
that follows (solo: the active and the solo passive turn); the round's first turn includes its gifts.
At the start of each turn, the game takes an immutable :class:`Snapshot` of its state and then
remembers the turn's rolls and decisions. :meth:`Game.position` packs these into a :class:`Position`,
a value that stays valid however the game goes on; :meth:`Position.fork` (and :meth:`Game.fork`)
rebuilds a live game at that decision by restoring the snapshot and replaying the turn so far, which
costs a few decisions rather than a whole game. This is what search agents build on.

Rules follow ``docs/rules/ganz-schoen-clever.md`` including its *Rule decisions*.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from clever.areas import Area, State, build_areas
from clever.engine import events as ev
from clever.engine.actions import REROLL, SKIP, STOP, Action, ActionKind, DecisionKind, DecisionPoint
from clever.engine.dice import ContinuedDice, DiceSource, RandomDice, Roll
from clever.engine.events import Event, describe
from clever.engine.player import PlayerSnapshot, PlayerState, ScoreBreakdown, ranks
from clever.sheets import ACTION, ANY, CHOICE, FOX, MARK, Bonus, Sheet

if TYPE_CHECKING:
    from clever.engine.observation import Observation

# Where a die is during a turn.
POOL = 'pool'  # with the active player: rolled (or about to be rolled again)
FIELD = 'field'  # on one of the active player's dice fields
PLATTER = 'platter'  # on the silver platter

REROLL_ACTION = 'reroll'
EXTRA_DIE_ACTION = 'extra_die'
RETURN_ACTION = 'return'  # bring a die back from the platter before a roll (sheets with this track)
ROLLS_PER_TURN = 3
SOLO_PLATTER = 3  # the solo game's passive turn puts this many lowest dice on the platter

# The parts of a turn (see the module docstring).
GIFTS = 'gifts'
ACTIVE = 'active'
PASSIVE = 'passive'
SOLO_PASSIVE = 'solo_passive'

Steps = Generator[DecisionPoint, dict[int, Action], None]
Placement = tuple[str, int, int | None]  # area, field, value (None = an X)


class IllegalAction(ValueError):
    """An action that is not among the legal ones of the open decision."""


def _illegal(seat: int, action: Action | None, kind: DecisionKind, legal: list[Action]) -> IllegalAction:
    return IllegalAction(f'P{seat}: {action} is not legal in {kind.value}; legal: {[str(a) for a in legal]}')


Route = tuple[str, Area, list[Action]]  # an area that takes a die, and its pick action per field


class CompiledSheet:
    """A sheet's stateless parts, built once per sheet and shared by all its games.

    ``areas`` are the area objects; ``routes[die]`` lists the areas that take the die, each with
    the interned pick action of every field; ``place_actions[area][field]`` are the interned bonus
    placements, ``value_places[area][field][number]`` those that name the number (a ``?`` bonus in an
    area that keeps numbers), and ``return_actions[die]`` bring a die back from the platter. Reusing
    these action objects spares an allocation per legal move.
    """

    def __init__(self, sheet: Sheet) -> None:
        self.areas: dict[str, Area] = build_areas(sheet)
        self.routes: dict[str, list[Route]] = {
            die: [
                (area_id, area, [Action.pick(die, area_id, f) for f in range(area.size)])
                for area_id, area in self.areas.items()
                if area.accepts(die)
            ]
            for die in sheet.dice
        }
        self.place_actions: dict[str, list[Action]] = {
            area_id: [Action.place(area_id, f) for f in range(area.size)] for area_id, area in self.areas.items()
        }
        self.value_places: dict[str, list[dict[int, Action]]] = {
            area_id: [{v: Action.place(area_id, f, v) for v in area.value_range} for f in range(area.size)]
            for area_id, area in self.areas.items()
            if area.keeps_value
        }
        self.return_actions: dict[str, Action] = {die: Action.return_die(die) for die in sheet.dice}

    def place_action(self, bonus: Bonus, placement: Placement) -> Action:
        """The action of a placement of ``bonus``: it names the number when the player chose it."""
        area_id, f, value = placement
        if value is not None and area_id in self.value_places and _chooses(bonus, area_id):
            return self.value_places[area_id][f][value]
        return self.place_actions[area_id][f]


def _chooses(bonus: Bonus, area_id: str) -> bool:
    """Whether the bonus lets the player choose the number in the area (a ``?`` option for it)."""
    return any(o.kind == ANY and area_id in o.areas for o in (bonus.options if bonus.kind == CHOICE else (bonus,)))


# Keyed by the sheet object itself: Sheet equality ignores area parameters (unhashable dicts), so
# an edited sheet with the same id must not find the old areas. The entry keeps the sheet alive, so
# its id is never reused.
_COMPILED: dict[int, tuple[Sheet, CompiledSheet]] = {}


def pick_actions(
    compiled: CompiledSheet, areas: dict[str, State], dice: Iterable[str], values: dict[str, int]
) -> list[Action]:
    """Every way to use one of the dice on a sheet with these area states (the dice showing ``values``)."""
    actions = []
    for die in dice:
        for area_id, area, table in compiled.routes[die]:
            for f in area.entries(areas[area_id], area.die_value(die, values)):
                actions.append(table[f])
    return actions


def placements(areas: dict[str, Area], state: dict[str, State], bonus: Bonus) -> list[Placement]:
    """Every field a mark / number / ``?`` bonus (or a choice of them) can go to.

    A ``?`` bonus offers every number the area takes; where the area keeps no numbers (a grid, regions)
    each field is offered once, with the lowest number that reaches it.
    """
    options = bonus.options if bonus.kind == CHOICE else (bonus,)
    result: list[Placement] = []
    for option in options:
        if option.kind == ANY:
            for area_id in option.areas:
                area = areas[area_id]
                seen: set[int] = set()
                for number in area.value_range:
                    for f in area.entries(state[area_id], number):
                        if area.keeps_value or f not in seen:
                            seen.add(f)
                            result.append((area_id, f, number))
            continue
        value = None if option.kind == MARK else option.value
        for area_id in option.areas:
            for f in areas[area_id].entries(state[area_id], value):
                result.append((area_id, f, value))
    return result


def compile_sheet(sheet: Sheet) -> CompiledSheet:
    """The sheet's :class:`CompiledSheet`, built on first use."""
    entry = _COMPILED.get(id(sheet))
    if entry is None or entry[0] is not sheet:
        entry = (sheet, CompiledSheet(sheet))
        _COMPILED[id(sheet)] = entry
    return entry[1]


class Snapshot(NamedTuple):
    """A game's state at the start of a turn (immutable; restored by forks)."""

    point: tuple[int, int]  # (round, index of the turn in the round)
    players: tuple[PlayerSnapshot, ...]
    values: tuple[int, ...]  # per die, in the sheet's dice order
    location: tuple[str, ...]
    dice_fields: tuple[str, ...]
    part: str
    active: int | None
    roll_number: int


@dataclass(frozen=True)
class Position:
    """An open decision of a game as a value.

    It holds the snapshot of the decision's turn, then the turn's rolls and decisions so far, and stays
    valid however the game it came from goes on.
    """

    sheet: Sheet = field(repr=False)
    players: int
    snapshot: Snapshot = field(repr=False)
    rolls: tuple[Roll, ...] = field(repr=False)  # made in the turn so far
    decisions: tuple[dict[int, Action], ...] = field(repr=False)  # taken in the turn so far

    def fork(self, seed: int | None = None, dice: DiceSource | None = None, log: bool = False) -> Game:
        """A live game at this decision; its later rolls come from ``dice`` (or ``RandomDice(seed)``).

        The fork's :attr:`Game.rolls` start at the snapshot: forks are for search and analysis, records
        for games played from the start.
        """
        source = dice if dice is not None else RandomDice(seed)
        catch_up = ContinuedDice(self.rolls, source)
        game = Game(self.sheet, self.players, dice=catch_up, log=log)
        game._restore(self.snapshot)
        game._steps = game.steps(start=self.snapshot)
        decision = game._advance(None)
        for answer in self.decisions:
            decision = game._advance(answer)
        if decision is None or catch_up.pending:
            raise RuntimeError('the position does not replay to an open decision')  # pragma: no cover
        return game


class Game:
    """One game of a sheet's variant for 1-4 players.

    Args:
        sheet: the variant's sheet.
        players: the number of players (1 = the solo game).
        seed: seed for the dice when ``dice`` is not given.
        dice: where the rolls come from (a :class:`~clever.engine.dice.ScriptedDice` to replay).
        log: keep the game's :attr:`events` (and so the text transcript :attr:`log`).
    """

    def __init__(
        self,
        sheet: Sheet,
        players: int,
        seed: int | None = None,
        dice: DiceSource | None = None,
        log: bool = False,
    ) -> None:
        self.sheet = sheet
        self.n = players
        self.rounds = sheet.rounds_for(players)
        compiled = self.compiled = compile_sheet(sheet)
        self.areas: dict[str, Area] = compiled.areas
        self.players = [PlayerState(self.areas, sheet.actions) for _ in range(players)]
        self.dice_source: DiceSource = dice if dice is not None else RandomDice(seed)

        self.values: dict[str, int] = {die: 0 for die in sheet.dice}
        self.location: dict[str, str] = {die: POOL for die in sheet.dice}
        self.dice_fields: list[str] = []  # the active player's dice fields, in order
        self.round = 0
        self.part = GIFTS  # the part of the turn being played (GIFTS, ACTIVE, PASSIVE or SOLO_PASSIVE)
        self.active: int | None = None  # None during the solo game's passive turn
        self.roll_number = 0
        self.extra_used: dict[int, set[str]] = {seat: set() for seat in range(players)}

        self.rolls: list[Roll] = []
        self.decision: DecisionPoint | None = None
        self.legal: dict[int, list[Action]] = {}
        self.bonus: Bonus | None = None  # the bonus being placed, in a BONUS decision
        self.finished = False
        self.events: list[Event] | None = [] if log else None  # see clever.engine.events

        self._steps: Steps | None = None  # the coroutine, when the game holds it (start / step)
        self._snapshot: Snapshot | None = None  # taken at the start of the current turn
        self._turn_rolls = 0  # where the turn's rolls start in self.rolls
        self._since: list[dict[int, Action]] = []  # the turn's decisions so far
        self._checked: dict[int, Action] | None = None  # an answer step() has validated already

    # ------------------------------------------------------------------ public helpers

    def dice_at(self, where: str) -> list[str]:
        """The dice at a location, in the sheet's dice order (dice fields: in field order)."""
        if where == FIELD:
            return list(self.dice_fields)
        return [die for die in self.sheet.dice if self.location[die] == where]

    def legal_actions(self, seat: int) -> list[Action]:
        """The legal actions of a seat in the open decision (empty if it does not decide)."""
        return list(self.legal.get(seat, ()))

    def observe(self, seat: int, position: bool = False) -> Observation:
        """The game from a seat's view; with ``position``, it carries the :class:`Position` to fork."""
        from clever.engine.observation import build_observation

        return build_observation(self, seat, position)

    def scores(self) -> list[ScoreBreakdown]:
        return [player.score(self.areas) for player in self.players]

    @property
    def log(self) -> list[str] | None:
        """The text transcript of the :attr:`events` (``None`` unless the game was created with ``log``)."""
        if self.events is None:
            return None
        return [describe(event, self.areas) for event in self.events]

    # ------------------------------------------------------------------ stepping and forking

    @property
    def started(self) -> bool:
        """Whether the game holds its coroutine (after :meth:`start`, and every fork)."""
        return self._steps is not None

    def start(self) -> DecisionPoint | None:
        """Start the game; returns the first decision (``None`` if the game needs none)."""
        if self._steps is not None:
            raise RuntimeError('the game has already started')
        self._steps = self.steps()
        return self._advance(None)

    def step(self, actions: dict[int, Action]) -> DecisionPoint | None:
        """Answer the open decision with ``{seat: action}`` for its seats.

        Returns the next decision, or ``None`` when the game is over. An illegal action raises
        :class:`IllegalAction` and changes nothing, so the decision stays open.
        """
        decision = self.decision
        if self._steps is None or decision is None:
            raise RuntimeError('no open decision')
        for seat in decision.seats:
            action = actions.get(seat)
            if action is None or action not in self.legal[seat]:
                raise _illegal(seat, action, decision.kind, self.legal[seat])
        self._checked = actions
        return self._advance(actions)

    def _advance(self, actions: dict[int, Action] | None) -> DecisionPoint | None:
        assert self._steps is not None
        try:
            return next(self._steps) if actions is None else self._steps.send(actions)
        except StopIteration:
            return None

    def position(self) -> Position:
        """The open decision as a :class:`Position` (see the module docstring)."""
        snapshot = self._snapshot
        if self.decision is None or snapshot is None:
            raise RuntimeError('a position is taken at an open decision')
        return Position(self.sheet, self.n, snapshot, tuple(self.rolls[self._turn_rolls :]), tuple(self._since))

    def fork(self, seed: int | None = None, dice: DiceSource | None = None, log: bool = False) -> Game:
        """A live copy of the game at its open decision (continue it with :meth:`step`).

        Its later rolls come from ``dice`` (or ``RandomDice(seed)``); see :meth:`Position.fork`.
        """
        return self.position().fork(seed, dice, log)

    def _checkpoint(self, point: tuple[int, int]) -> None:
        # values and location are kept in the sheet's dice order (see __init__ and _restore)
        self._snapshot = Snapshot(
            point,
            tuple([player.snapshot() for player in self.players]),
            tuple(self.values.values()),
            tuple(self.location.values()),
            tuple(self.dice_fields),
            self.part,
            self.active,
            self.roll_number,
        )
        self._turn_rolls = len(self.rolls)
        self._since = []

    def _restore(self, snapshot: Snapshot) -> None:
        for player, saved in zip(self.players, snapshot.players, strict=True):
            player.restore(saved)
        dice = self.sheet.dice
        self.values = dict(zip(dice, snapshot.values, strict=True))
        self.location = dict(zip(dice, snapshot.location, strict=True))
        self.dice_fields = list(snapshot.dice_fields)
        self.round = snapshot.point[0]
        self.part = snapshot.part
        self.active = snapshot.active
        self.roll_number = snapshot.roll_number
        self._snapshot = snapshot
        self._turn_rolls = len(self.rolls)

    def ranks(self) -> list[int]:
        return ranks(self.scores())

    # ------------------------------------------------------------------ the coroutine

    def turns(self) -> list[list[tuple[str, int]]]:
        """A round's turns, each a list of ``(part, active seat)``.

        A turn is a seat's active turn and the passive turn after it (solo: the active, then the solo
        passive turn); the round's first turn starts with the gifts.
        """
        if self.n == 1:
            return [[(GIFTS, 0), (ACTIVE, 0), (SOLO_PASSIVE, 0)]]
        turns = [[(ACTIVE, seat), (PASSIVE, seat)] for seat in range(self.n)]
        turns[0].insert(0, (GIFTS, 0))
        return turns

    def steps(self, start: Snapshot | None = None) -> Steps:
        """Play the whole game, yielding every real decision; from a restored ``start`` snapshot on."""
        turns = self.turns()
        first_round, first_turn = start.point if start is not None else (1, 0)
        for round_number in range(first_round, self.rounds + 1):
            self.round = round_number
            for index in range(first_turn if round_number == first_round else 0, len(turns)):
                if start is None or (round_number, index) != start.point:
                    self._checkpoint((round_number, index))
                for part, seat in turns[index]:
                    self.part = part
                    if part == GIFTS:
                        self._event(ev.ROUND, None, round=round_number)
                        yield from self._gifts(round_number)
                    elif part == ACTIVE:
                        yield from self._active_turn(seat)
                    elif part == PASSIVE:
                        yield from self._passive_turn(seat)
                    else:
                        yield from self._solo_passive_turn()
        self.finished = True
        self.active = None
        self._event(ev.END, None, totals=[s.total for s in self.scores()])

    def _ask(
        self, kind: DecisionKind, legal: dict[int, list[Action]]
    ) -> Generator[DecisionPoint, dict[int, Action], dict[int, Action]]:
        """Ask the seats with a real choice (simultaneously); forced moves are taken directly."""
        chosen = {seat: actions[0] for seat, actions in legal.items() if len(actions) == 1}
        open_seats = {seat: actions for seat, actions in legal.items() if len(actions) > 1}
        if open_seats:
            self.decision = DecisionPoint(kind, tuple(sorted(open_seats)))
            self.legal = open_seats
            answer = yield self.decision
            checked, self._checked = answer is self._checked, None
            for seat, actions in open_seats.items():
                action = answer.get(seat) if answer else None
                if not checked and (action is None or action not in actions):
                    raise _illegal(seat, action, kind, actions)
                chosen[seat] = action  # type: ignore[assignment]
            self._since.append(chosen)  # (never changed afterwards)
            self.decision = None
            self.legal = {}
        return chosen

    # ------------------------------------------------------------------ dice

    def _roll(self, dice: Sequence[str]) -> list[str]:
        """Roll dice; returns them in landing order."""
        result = self.dice_source.roll(dice)
        self.rolls.append(result)
        for die, value in result:
            self.values[die] = value
        if self.events is not None:
            self._event(ev.ROLL, self.active, dice=[[die, value] for die, value in result])
        return [die for die, _ in result]

    def _reset_dice(self) -> None:
        for die in self.sheet.dice:
            self.location[die] = POOL
        self.dice_fields = []
        self.roll_number = 0

    # ------------------------------------------------------------------ legality

    def _picks(self, seat: int, dice: Iterable[str]) -> list[Action]:
        """Every way the seat can use one of the dice."""
        return pick_actions(self.compiled, self.players[seat].areas, dice, self.values)

    def _placements(self, seat: int, bonus: Bonus) -> list[Placement]:
        return placements(self.areas, self.players[seat].areas, bonus)

    # ------------------------------------------------------------------ entering and bonuses

    def _enter(self, seat: int, area_id: str, field: int, value: int | None, die: str | None = None) -> list[Bonus]:
        area = self.areas[area_id]
        bonuses = self.players[seat].enter(area, field, value)
        if self.events is not None:
            face = None if die is None else self.values[die]
            self._event(ev.ENTER, seat, area=area_id, field=field, value=value, die=die, face=face)
        return bonuses

    def _use(self, seat: int, action: Action) -> Steps:
        """Enter a picked die and resolve the bonuses it earns."""
        assert action.die is not None and action.area is not None and action.field is not None
        value = self.areas[action.area].die_value(action.die, self.values)
        bonuses = self._enter(seat, action.area, action.field, value, action.die)
        yield from self._resolve(seat, bonuses)

    def _resolve(self, seat: int, bonuses: list[Bonus]) -> Steps:
        """Resolve bonuses in order; a bonus a bonus earns is resolved immediately (chaining)."""
        queue = list(bonuses)
        player = self.players[seat]
        while queue:
            bonus = queue.pop(0)
            if bonus.kind == FOX:
                player.add_fox()
                if self.events is not None:
                    self._event(ev.FOX, seat, foxes=player.foxes)
            elif bonus.kind == ACTION:
                assert bonus.action is not None
                unlocked = player.unlock(bonus.action)
                if self.events is not None:
                    self._event(ev.UNLOCK, seat, action=bonus.action, unlocked=unlocked)
                end = self.sheet.track_bonuses.get(bonus.action)
                if unlocked and end is not None and player.earned[bonus.action] == player.tracks[bonus.action]:
                    self._event(ev.TRACK_BONUS, seat, action=bonus.action, bonus=end.code)
                    queue.insert(0, end)
            else:
                options = self._placements(seat, bonus)
                if not options:
                    self._event(ev.LOST, seat, bonus=bonus.code, gift=False)
                    continue
                by_action = {self.compiled.place_action(bonus, option): option for option in options}
                self.bonus = bonus
                chosen = (yield from self._ask(DecisionKind.BONUS, {seat: list(by_action)}))[seat]
                self.bonus = None
                area_id, f, value = by_action[chosen]
                queue[0:0] = self._enter(seat, area_id, f, value)

    def _gifts(self, round_number: int) -> Steps:
        """The round track's gifts; a choice (round 4) is decided by all players at once."""
        for gift in self.sheet.gifts.get(round_number, ()):
            if gift.kind in (FOX, ACTION):
                for seat in range(self.n):
                    yield from self._resolve(seat, [gift])
                continue
            legal: dict[int, list[Action]] = {}
            placements: dict[int, dict[Action, Placement]] = {}
            for seat in range(self.n):
                options = {self.compiled.place_action(gift, p): p for p in self._placements(seat, gift)}
                if options:
                    placements[seat] = options
                    legal[seat] = list(options)
                else:
                    self._event(ev.LOST, seat, bonus=gift.code, gift=True)
            self.bonus = gift
            chosen = yield from self._ask(DecisionKind.BONUS, legal)
            self.bonus = None
            for seat in sorted(chosen):
                area_id, f, value = placements[seat][chosen[seat]]
                yield from self._resolve(seat, self._enter(seat, area_id, f, value))

    # ------------------------------------------------------------------ turns

    def _active_turn(self, seat: int) -> Steps:
        self._reset_dice()
        self.active = seat
        player = self.players[seat]
        self._event(ev.TURN, seat, part=ACTIVE)
        for roll_number in range(1, ROLLS_PER_TURN + 1):
            if roll_number > 1 and RETURN_ACTION in player.earned:
                yield from self._returns(seat)
            pool = self.dice_at(POOL)
            if not pool:
                break
            self.roll_number = roll_number
            self._roll(pool)
            while True:
                picks = self._picks(seat, pool)
                legal = list(picks)
                if not picks or self.sheet.rules.voluntary_skip:
                    legal.append(SKIP)
                if player.available(REROLL_ACTION):
                    legal.append(REROLL)
                action = (yield from self._ask(DecisionKind.ACTIVE_PICK, {seat: legal}))[seat]
                if action.kind is not ActionKind.REROLL:
                    break
                player.spend(REROLL_ACTION)
                self._event(ev.REROLL, seat)
                self._roll(pool)
            if action.kind is ActionKind.SKIP:
                self._event(ev.SKIP, seat, active=True)
                continue
            assert action.die is not None
            chosen = action.die
            self.location[chosen] = FIELD
            self.dice_fields.append(chosen)
            for die in pool:
                if die != chosen and self.values[die] < self.values[chosen]:
                    self.location[die] = PLATTER
            yield from self._use(seat, action)
        for die in self.dice_at(POOL):
            self.location[die] = PLATTER
        yield from self._extra_dice(seat)

    def _returns(self, seat: int) -> Steps:
        """Before a roll: return actions bring dice back from the platter into the dice to roll."""
        player = self.players[seat]
        while player.available(RETURN_ACTION):
            platter = self.dice_at(PLATTER)
            if not platter:
                break
            legal = [self.compiled.return_actions[die] for die in platter] + [SKIP]
            action = (yield from self._ask(DecisionKind.RETURN, {seat: legal}))[seat]
            if action.kind is ActionKind.SKIP:
                break
            assert action.die is not None
            player.spend(RETURN_ACTION)
            self.location[action.die] = POOL
            self._event(ev.RETURN, seat, die=action.die)

    def _passive_turn(self, active: int) -> Steps:
        yield from self._passive_picks([seat for seat in range(self.n) if seat != active])

    def _solo_passive_turn(self) -> Steps:
        """Solo: roll all dice, the three lowest (ties: landing order) go to the platter."""
        self._reset_dice()
        self.active = None
        self._event(ev.TURN, 0, part=SOLO_PASSIVE)
        landing = self._roll(self.sheet.dice)
        order = sorted(landing, key=lambda die: (self.values[die], landing.index(die)))
        for die in order[:SOLO_PLATTER]:
            self.location[die] = PLATTER
        for die in landing:
            if self.location[die] == POOL:
                self.location[die] = FIELD
                self.dice_fields.append(die)
        yield from self._passive_picks([0])

    def _passive_picks(self, seats: list[int]) -> Steps:
        """Every passive seat picks one platter die at once (or falls back to the dice fields)."""
        self.roll_number = 0
        legal: dict[int, list[Action]] = {}
        for seat in seats:
            picks = self._picks(seat, self.dice_at(PLATTER))
            if not picks:
                picks = self._picks(seat, self.dice_fields)
            if not picks or self.sheet.rules.passive_decline:
                picks.append(SKIP)
            legal[seat] = picks
        chosen = yield from self._ask(DecisionKind.PASSIVE_PICK, legal)
        bonuses: dict[int, list[Bonus]] = {}
        for seat in seats:
            action = chosen[seat]
            if action.kind is ActionKind.SKIP:
                self._event(ev.SKIP, seat, active=False)
                bonuses[seat] = []
                continue
            assert action.die is not None and action.area is not None and action.field is not None
            value = self.areas[action.area].die_value(action.die, self.values)
            bonuses[seat] = self._enter(seat, action.area, action.field, value, action.die)
        for seat in seats:
            yield from self._resolve(seat, bonuses[seat])
            yield from self._extra_dice(seat)

    def _extra_dice(self, seat: int) -> Steps:
        """Extra-die actions at the end of the seat's turn part: any die, each at most once."""
        player = self.players[seat]
        used = self.extra_used[seat]
        used.clear()
        while player.available(EXTRA_DIE_ACTION):
            picks = self._picks(seat, [die for die in self.sheet.dice if die not in used])
            if not picks:
                break
            action = (yield from self._ask(DecisionKind.EXTRA_DIE, {seat: picks + [STOP]}))[seat]
            if action.kind is ActionKind.STOP:
                break
            assert action.die is not None
            player.spend(EXTRA_DIE_ACTION)
            used.add(action.die)
            self._event(ev.EXTRA_DIE, seat)
            yield from self._use(seat, action)
        used.clear()

    def _event(self, kind: str, seat: int | None, **data: Any) -> None:
        if self.events is not None:
            self.events.append(Event(kind, seat, data))


Policy = Callable[[Game, DecisionPoint], dict[int, Action]]


def drive(
    game: Game, policy: Policy, on_decision: Callable[[DecisionPoint, dict[int, Action]], None] | None = None
) -> Game:
    """Play a game to the end, asking ``policy`` for every decision.

    A started game (e.g. a fork) is played on from its open decision.
    """
    decision = game.decision if game.started else game.start()
    while decision is not None:
        choice = policy(game, decision)
        if on_decision is not None:
            on_decision(decision, choice)
        decision = game.step(choice)
    return game
