"""The rules: one coroutine drives a whole game.

:meth:`Game.steps` is the single source of truth for turn order. It yields a
:class:`~clever.engine.actions.DecisionPoint` whenever players must decide and receives
``{seat: Action}`` for the deciding seats; :func:`drive` runs it with a policy, and matches,
replays and environments all go through it. A decision with exactly one legal action is taken
automatically and never yielded (nor recorded), so every yielded decision is a real choice.

Rules follow ``docs/rules/ganz-schoen-clever.md`` including its *Rule decisions*.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Sequence
from typing import TYPE_CHECKING

from clever.areas import Area, build_areas
from clever.engine.actions import REROLL, SKIP, STOP, Action, ActionKind, DecisionKind, DecisionPoint
from clever.engine.dice import DiceSource, RandomDice, Roll
from clever.engine.player import PlayerState, ScoreBreakdown, ranks
from clever.sheets import ACTION, CHOICE, FOX, MARK, Bonus, Sheet

if TYPE_CHECKING:
    from clever.engine.observation import Observation

# Where a die is during a turn.
POOL = 'pool'  # with the active player: rolled (or about to be rolled again)
FIELD = 'field'  # on one of the active player's dice fields
PLATTER = 'platter'  # on the silver platter

REROLL_ACTION = 'reroll'
EXTRA_DIE_ACTION = 'extra_die'
ROLLS_PER_TURN = 3
SOLO_PLATTER = 3  # the solo game's passive turn puts this many lowest dice on the platter

Steps = Generator[DecisionPoint, dict[int, Action], None]
Placement = tuple[str, int, int | None]  # area, field, value (None = an X)


class IllegalAction(ValueError):
    """An action that is not among the legal ones of the open decision."""


Route = tuple[str, Area, list[Action]]  # an area that takes a die, and its pick action per field


class CompiledSheet:
    """A sheet's stateless parts, built once per sheet and shared by all its games.

    ``areas`` are the area objects; ``routes[die]`` lists the areas that take the die, each with
    the interned pick action of every field; ``place_actions[area][field]`` are the interned bonus
    placements. Reusing these action objects spares an allocation per legal move.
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


# Keyed by the sheet object itself: Sheet equality ignores area parameters (unhashable dicts), so
# an edited sheet with the same id must not find the old areas. The entry keeps the sheet alive, so
# its id is never reused.
_COMPILED: dict[int, tuple[Sheet, CompiledSheet]] = {}


def compile_sheet(sheet: Sheet) -> CompiledSheet:
    """The sheet's :class:`CompiledSheet`, built on first use."""
    entry = _COMPILED.get(id(sheet))
    if entry is None or entry[0] is not sheet:
        entry = (sheet, CompiledSheet(sheet))
        _COMPILED[id(sheet)] = entry
    return entry[1]


class Game:
    """One game of a sheet's variant for 1-4 players.

    Args:
        sheet: the variant's sheet.
        players: the number of players (1 = the solo game).
        seed: seed for the dice when ``dice`` is not given.
        dice: where the rolls come from (a :class:`~clever.engine.dice.ScriptedDice` to replay).
        log: keep a human-readable transcript in :attr:`log`.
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
        compiled = compile_sheet(sheet)
        self.areas: dict[str, Area] = compiled.areas
        self._routes = compiled.routes
        self._place_actions = compiled.place_actions
        self.players = [PlayerState(self.areas, sheet.actions) for _ in range(players)]
        self.dice_source: DiceSource = dice if dice is not None else RandomDice(seed)

        self.values: dict[str, int] = {die: 0 for die in sheet.dice}
        self.location: dict[str, str] = {die: POOL for die in sheet.dice}
        self.dice_fields: list[str] = []  # the active player's dice fields, in order
        self.round = 0
        self.active: int | None = None  # None during the solo game's passive turn
        self.roll_number = 0
        self.extra_used: dict[int, set[str]] = {seat: set() for seat in range(players)}

        self.rolls: list[Roll] = []
        self.decision: DecisionPoint | None = None
        self.legal: dict[int, list[Action]] = {}
        self.finished = False
        self.log: list[str] | None = [] if log else None

    # ------------------------------------------------------------------ public helpers

    def dice_at(self, where: str) -> list[str]:
        """The dice at a location, in the sheet's dice order (dice fields: in field order)."""
        if where == FIELD:
            return list(self.dice_fields)
        return [die for die in self.sheet.dice if self.location[die] == where]

    def legal_actions(self, seat: int) -> list[Action]:
        """The legal actions of a seat in the open decision (empty if it does not decide)."""
        return list(self.legal.get(seat, ()))

    def observe(self, seat: int) -> Observation:
        from clever.engine.observation import build_observation

        return build_observation(self, seat)

    def scores(self) -> list[ScoreBreakdown]:
        return [player.score(self.areas) for player in self.players]

    def ranks(self) -> list[int]:
        return ranks(self.scores())

    # ------------------------------------------------------------------ the coroutine

    def steps(self) -> Steps:
        """Play the whole game, yielding every real decision."""
        for round_number in range(1, self.rounds + 1):
            self.round = round_number
            self._say(f'Round {round_number}')
            yield from self._gifts(round_number)
            if self.n == 1:
                yield from self._active_turn(0)
                yield from self._solo_passive_turn()
            else:
                for seat in range(self.n):
                    yield from self._active_turn(seat)
                    yield from self._passive_turn(seat)
        self.finished = True
        self.active = None
        if self.log is not None:
            self._say('Game over: ' + ', '.join(f'P{seat} {s.total}' for seat, s in enumerate(self.scores())))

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
            for seat, actions in open_seats.items():
                action = answer.get(seat) if answer else None
                if action is None or action not in actions:
                    raise IllegalAction(
                        f'P{seat}: {action} is not legal in {kind.value}; legal: {[str(a) for a in actions]}'
                    )
                chosen[seat] = action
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
        if self.log is not None:
            self._say('  rolls ' + ' '.join(f'{die} {value}' for die, value in result))
        return [die for die, _ in result]

    def _reset_dice(self) -> None:
        for die in self.sheet.dice:
            self.location[die] = POOL
        self.dice_fields = []
        self.roll_number = 0

    # ------------------------------------------------------------------ legality

    def _picks(self, seat: int, dice: Iterable[str]) -> list[Action]:
        """Every way the seat can use one of the dice."""
        state = self.players[seat].areas
        values = self.values
        actions = []
        for die in dice:
            for area_id, area, table in self._routes[die]:
                for f in area.entries(state[area_id], area.die_value(die, values)):
                    actions.append(table[f])
        return actions

    def _placements(self, seat: int, bonus: Bonus) -> list[Placement]:
        """Every field a mark / number bonus (or a choice of them) can go to."""
        options = bonus.options if bonus.kind == CHOICE else (bonus,)
        state = self.players[seat].areas
        placements: list[Placement] = []
        for option in options:
            value = None if option.kind == MARK else option.value
            for area_id in option.areas:
                for f in self.areas[area_id].entries(state[area_id], value):
                    placements.append((area_id, f, value))
        return placements

    # ------------------------------------------------------------------ entering and bonuses

    def _enter(self, seat: int, area_id: str, field: int, value: int | None, die: str | None = None) -> list[Bonus]:
        area = self.areas[area_id]
        bonuses = self.players[seat].enter(area, field, value)
        if self.log is not None:
            what = 'X' if value is None else str(value)
            source = f'{die} {self.values[die]}' if die is not None else 'bonus'
            self._say(f'  P{seat}: {source} -> {what} in {area_id} {area.field_label(field)}')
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
                if self.log is not None:
                    self._say(f'  P{seat}: fox ({player.foxes})')
            elif bonus.kind == ACTION:
                assert bonus.action is not None
                unlocked = player.unlock(bonus.action)
                if self.log is not None:
                    self._say(f'  P{seat}: {bonus.action} action' + ('' if unlocked else ' (track full, lost)'))
            else:
                placements = self._placements(seat, bonus)
                if not placements:
                    self._say(f'  P{seat}: bonus {bonus.code} cannot be used and is lost')
                    continue
                by_action = {self._place_actions[area_id][f]: (area_id, f, value) for area_id, f, value in placements}
                chosen = (yield from self._ask(DecisionKind.BONUS, {seat: list(by_action)}))[seat]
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
                options = {self._place_actions[a][f]: (a, f, v) for a, f, v in self._placements(seat, gift)}
                if options:
                    placements[seat] = options
                    legal[seat] = list(options)
                else:
                    self._say(f'  P{seat}: gift {gift.code} cannot be used and is lost')
            chosen = yield from self._ask(DecisionKind.BONUS, legal)
            for seat in sorted(chosen):
                area_id, f, value = placements[seat][chosen[seat]]
                yield from self._resolve(seat, self._enter(seat, area_id, f, value))

    # ------------------------------------------------------------------ turns

    def _active_turn(self, seat: int) -> Steps:
        self._reset_dice()
        self.active = seat
        player = self.players[seat]
        self._say(f' P{seat} is active')
        for roll_number in range(1, ROLLS_PER_TURN + 1):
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
                self._say(f'  P{seat}: reroll')
                self._roll(pool)
            if action.kind is ActionKind.SKIP:
                self._say(f'  P{seat}: no die for this roll')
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

    def _passive_turn(self, active: int) -> Steps:
        yield from self._passive_picks([seat for seat in range(self.n) if seat != active])

    def _solo_passive_turn(self) -> Steps:
        """Solo: roll all dice, the three lowest (ties: landing order) go to the platter."""
        self._reset_dice()
        self.active = None
        self._say(' P0 is passive')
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
                self._say(f'  P{seat}: no die')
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
            self._say(f'  P{seat}: extra die')
            yield from self._use(seat, action)
        used.clear()

    def _say(self, line: str) -> None:
        if self.log is not None:
            self.log.append(line)


Policy = Callable[[Game, DecisionPoint], dict[int, Action]]


def drive(
    game: Game, policy: Policy, on_decision: Callable[[DecisionPoint, dict[int, Action]], None] | None = None
) -> Game:
    """Play a game to the end, asking ``policy`` for every decision."""
    steps = game.steps()
    try:
        decision = next(steps)
        while True:
            choice = policy(game, decision)
            if on_decision is not None:
                on_decision(decision, choice)
            decision = steps.send(choice)
    except StopIteration:
        pass
    return game
