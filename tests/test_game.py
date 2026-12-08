"""The rules of a turn, each checked on a scripted game (docs/rules/ganz-schoen-clever.md)."""

from dataclasses import replace

import pytest

from clever.areas import CROSS, EMPTY, GridArea
from clever.engine import (
    FIELD,
    PLATTER,
    POOL,
    REROLL,
    SKIP,
    STOP,
    Action,
    ActionKind,
    DecisionKind,
    DecisionPoint,
    Game,
    IllegalAction,
    PlayerState,
    Roll,
    ScoreBreakdown,
    ScriptedDice,
    Steps,
    ranks,
)
from clever.sheets import Rules, Sheet, load_sheet, parse_bonus

SHEET = load_sheet()


def roll(**values: int) -> Roll:
    """A roll; the keyword order is the landing order."""
    return list(values.items())


class Run:
    """Steps a game's coroutine by hand."""

    def __init__(self, game: Game, steps: Steps | None = None) -> None:
        self.game = game
        self.steps = steps if steps is not None else game.steps()
        self.decision: DecisionPoint | None = next(self.steps, None)

    def send(self, choice: dict[int, Action]) -> DecisionPoint | None:
        try:
            self.decision = self.steps.send(choice)
        except StopIteration:
            self.decision = None
        return self.decision

    def legal(self, seat: int) -> list[Action]:
        return self.game.legal_actions(seat)


def game(players: int, *rolls: Roll, sheet: Sheet = SHEET) -> Game:
    return Game(sheet, players, dice=ScriptedDice(rolls), log=True)


def field_of(g: Game, area: str, row: int, column: int) -> int:
    grid = g.areas[area]
    assert isinstance(grid, GridArea)
    return grid.positions.index((row, column))


def fill_all(player: PlayerState, *areas: str) -> None:
    for area in areas:
        state = player.areas[area]
        state[:] = [1] * len(state) if area in ('orange', 'purple') else [CROSS] * len(state)


# Paula's turn from the rulebook: purple 3, then the white 4 as purple, then an orange 3.
PAULA = (
    roll(purple=3, yellow=2, white=5, blue=4, green=6, orange=5),
    roll(white=4, blue=1, green=2, orange=5),
    roll(orange=3),
)


def play_paula(run: Run) -> None:
    assert run.decision == DecisionPoint(DecisionKind.ACTIVE_PICK, (0,))
    run.send({0: Action.pick('purple', 'purple', 0)})
    run.send({0: Action.pick('white', 'purple', 1)})
    run.send({0: Action.pick('orange', 'orange', 0)})


def test_paula_active_turn() -> None:
    g = game(2, *PAULA)
    run = Run(g)
    assert run.decision == DecisionPoint(DecisionKind.ACTIVE_PICK, (0,))
    assert REROLL in run.legal(0)  # the round-1 gift
    run.send({0: Action.pick('purple', 'purple', 0)})
    assert g.location['purple'] == FIELD
    assert g.location['yellow'] == PLATTER  # lower than 3
    assert g.dice_at(POOL) == ['white', 'blue', 'green', 'orange']
    run.send({0: Action.pick('white', 'purple', 1)})
    assert g.dice_at(PLATTER) == ['yellow', 'blue', 'green']
    assert g.dice_at(POOL) == ['orange']
    run.send({0: Action.pick('orange', 'orange', 0)})
    assert g.players[0].areas['purple'][:2] == [3, 4]
    assert g.players[0].areas['orange'][0] == 3
    assert g.dice_fields == ['purple', 'white', 'orange']
    assert g.dice_at(PLATTER) == ['yellow', 'blue', 'green']

    # The passive player picks from the platter only; blue counts as blue + white = 5.
    assert run.decision == DecisionPoint(DecisionKind.PASSIVE_PICK, (1,))
    assert set(run.legal(1)) == {
        Action.pick('yellow', 'yellow', field_of(g, 'yellow', 1, 0)),
        Action.pick('yellow', 'yellow', field_of(g, 'yellow', 2, 2)),
        Action.pick('blue', 'blue', field_of(g, 'blue', 1, 0)),
        Action.pick('green', 'green', 0),
    }


def test_equal_dice_stay_with_the_active_player() -> None:
    g = game(2, roll(purple=3, yellow=3, white=5, blue=4, green=6, orange=1), roll(white=1, yellow=1, blue=1, green=1))
    run = Run(g)
    run.send({0: Action.pick('purple', 'purple', 0)})
    assert g.location['yellow'] == POOL
    assert g.location['orange'] == PLATTER


def test_taking_the_highest_die_ends_the_turn_early() -> None:
    g = game(2, roll(purple=6, yellow=1, white=2, blue=3, green=4, orange=5))
    run = Run(g)
    run.send({0: Action.pick('purple', 'purple', 0)})
    assert g.dice_at(PLATTER) == ['white', 'yellow', 'blue', 'green', 'orange']
    assert run.decision is not None and run.decision.kind is DecisionKind.PASSIVE_PICK
    assert len(g.rolls) == 1


def test_reroll_rerolls_all_dice_just_rolled() -> None:
    g = game(2, PAULA[0], roll(white=6, green=6, yellow=6, purple=6, blue=6, orange=6))
    run = Run(g)
    run.send({0: REROLL})
    assert g.players[0].used['reroll'] == 1
    assert run.decision == DecisionPoint(DecisionKind.ACTIVE_PICK, (0,))
    assert REROLL not in run.legal(0)  # only one reroll unlocked
    assert all(g.values[die] == 6 for die in g.sheet.dice)


def test_skip_only_when_no_die_is_usable() -> None:
    g = game(2, *PAULA)
    run = Run(g)
    assert SKIP not in run.legal(0)

    g = game(2, PAULA[0], PAULA[0], PAULA[0])
    fill_all(g.players[0], 'yellow', 'blue', 'green', 'orange', 'purple')
    run = Run(g)
    assert set(run.legal(0)) == {SKIP, REROLL}
    run.send({0: SKIP})  # the roll is lost, no die moves
    assert g.dice_at(POOL) == list(g.sheet.dice)
    run.send({0: SKIP})
    run.send({0: SKIP})
    assert len(g.rolls) == 3
    assert g.dice_at(PLATTER) == list(g.sheet.dice)


def test_voluntary_skip_rule_flag() -> None:
    sheet = replace(SHEET, rules=Rules(voluntary_skip=True))
    run = Run(game(2, *PAULA, sheet=sheet))
    assert SKIP in run.legal(0)


def test_passive_fallback_to_the_active_players_dice() -> None:
    g = game(2, *PAULA)
    fill_all(g.players[1], 'yellow', 'blue', 'green', 'purple')  # nothing on the platter fits
    run = Run(g)
    play_paula(run)
    assert set(run.legal(1)) == {Action.pick('white', 'orange', 0), Action.pick('orange', 'orange', 0)}


def test_passive_player_without_any_usable_die_skips() -> None:
    g = game(2, *PAULA)
    fill_all(g.players[1], 'yellow', 'blue', 'green', 'orange', 'purple')
    run = Run(g)
    with pytest.raises(ValueError, match='no more rolls'):  # the forced skip runs on into P1's turn
        play_paula(run)
    assert '  P1: no die' in (g.log or [])


def test_passive_player_cannot_decline() -> None:
    run = Run(game(2, *PAULA))
    play_paula(run)
    assert SKIP not in run.legal(1)
    sheet = replace(SHEET, rules=Rules(passive_decline=True))
    run = Run(game(2, *PAULA, sheet=sheet))
    play_paula(run)
    assert SKIP in run.legal(1)


def test_passive_players_choose_simultaneously() -> None:
    run = Run(game(3, *PAULA))
    play_paula(run)
    assert run.decision == DecisionPoint(DecisionKind.PASSIVE_PICK, (1, 2))
    green = Action.pick('green', 'green', 0)
    with pytest.raises(ValueError, match='no more rolls'):  # the script ends with this turn
        run.send({1: green, 2: green})  # the same die for both
    assert run.game.players[1].areas['green'][0] == 2
    assert run.game.players[2].areas['green'][0] == 2


def test_extra_die_rulebook_example() -> None:
    """White 4 as a yellow 4, then the blue die: blue 3 + white 4 = blue 7; white not twice."""
    g = game(2, roll(green=6, white=4, blue=3, yellow=1, orange=5, purple=2))
    g.players[0].earned['extra_die'] = 2
    run = Run(g)
    kinds = [run.decision.kind if run.decision else None]
    run.send({0: Action.pick('green', 'green', 0)})  # all other dice are lower: one roll only
    kinds.append(run.decision.kind if run.decision else None)
    assert kinds == [DecisionKind.ACTIVE_PICK, DecisionKind.EXTRA_DIE]
    yellow_four = Action.pick('white', 'yellow', field_of(g, 'yellow', 2, 3))
    assert yellow_four in run.legal(0) and STOP in run.legal(0)
    run.send({0: yellow_four})
    assert run.decision == DecisionPoint(DecisionKind.EXTRA_DIE, (0,))
    assert all(a.die != 'white' for a in run.legal(0))
    blue_seven = Action.pick('blue', 'blue', field_of(g, 'blue', 1, 2))
    assert blue_seven in run.legal(0)
    run.send({0: blue_seven})
    assert g.players[0].used['extra_die'] == 2
    assert g.players[0].areas['blue'][field_of(g, 'blue', 1, 2)] == CROSS
    assert run.decision is not None and run.decision.kind is DecisionKind.PASSIVE_PICK


def test_extra_die_only_after_the_rolls() -> None:
    g = game(2, *PAULA)
    g.players[0].earned['extra_die'] = 1
    run = Run(g)
    kinds = []
    for action in (
        Action.pick('purple', 'purple', 0),
        Action.pick('white', 'purple', 1),
        Action.pick('orange', 'orange', 0),
    ):
        assert run.decision is not None
        kinds.append(run.decision.kind)
        run.send({0: action})
    assert kinds == [DecisionKind.ACTIVE_PICK] * 3
    assert run.decision == DecisionPoint(DecisionKind.EXTRA_DIE, (0,))
    run.send({0: STOP})
    assert g.players[0].available('extra_die') == 1  # saved for later


FOUR_PURPLE = roll(purple=4, white=1, yellow=1, blue=1, green=1, orange=1)


def test_bonus_chain() -> None:
    """Purple field 4 gives a blue X; the last free blue field completes a row and a column."""
    g = game(2, FOUR_PURPLE)
    p = g.players[0]
    p.areas['purple'][:3] = [1, 2, 3]
    p.areas['blue'][:] = [EMPTY] + [CROSS] * 10  # only the 2 is free
    run = Run(g)
    run.send({0: Action.pick('purple', 'purple', 3)})
    assert p.areas['blue'] == [CROSS] * 11
    assert p.areas['orange'][0] == 5  # row bonus: orange 5
    assert p.areas['green'][0] == CROSS  # column bonus: green X
    assert run.decision is not None and run.decision.kind is DecisionKind.PASSIVE_PICK


def test_a_bonus_that_cannot_be_used_is_lost() -> None:
    g = game(2, FOUR_PURPLE)
    p = g.players[0]
    p.areas['purple'][:3] = [1, 2, 3]
    p.areas['blue'][:] = [EMPTY] + [CROSS] * 10
    fill_all(p, 'orange')
    Run(g).send({0: Action.pick('purple', 'purple', 3)})
    assert p.areas['orange'] == [1] * 11
    assert p.areas['green'][0] == CROSS
    assert any('cannot be used' in line for line in g.log or [])


def test_bonus_placement_is_a_decision() -> None:
    g = game(2, FOUR_PURPLE)
    g.players[0].areas['purple'][:3] = [1, 2, 3]
    run = Run(g)
    run.send({0: Action.pick('purple', 'purple', 3)})
    assert run.decision == DecisionPoint(DecisionKind.BONUS, (0,))
    assert set(run.legal(0)) == {Action.place('blue', f) for f in range(11)}
    run.send({0: Action.place('blue', 5)})
    assert g.players[0].areas['blue'][5] == CROSS


def test_choice_gift_is_simultaneous() -> None:
    sheet = replace(SHEET, gifts={1: (parse_bonus(['X:yellow|blue|green', '6:orange|purple']),)})
    g = game(2, PAULA[0], sheet=sheet)
    run = Run(g)
    assert run.decision == DecisionPoint(DecisionKind.BONUS, (0, 1))
    assert len(run.legal(0)) == 12 + 11 + 1 + 1 + 1
    run.send({0: Action.place('orange', 0), 1: Action.place('green', 0)})
    assert g.players[0].areas['orange'][0] == 6
    assert g.players[1].areas['green'][0] == CROSS
    assert run.decision == DecisionPoint(DecisionKind.ACTIVE_PICK, (0,))


def test_illegal_action_is_refused() -> None:
    run = Run(game(2, *PAULA))
    with pytest.raises(IllegalAction):
        run.send({0: Action.pick('purple', 'orange', 0)})


def test_forced_moves_are_not_asked() -> None:
    g = game(2, *PAULA)
    run = Run(g)
    p = g.players[0]
    p.used['reroll'] = p.earned['reroll']  # spend the round-1 reroll: no alternative on the last roll
    run.send({0: Action.pick('purple', 'purple', 0)})
    run.send({0: Action.pick('white', 'purple', 1)})
    # orange 3 fits orange only (white is on a dice field): taken without asking
    assert g.players[0].areas['orange'][0] == 3
    assert run.decision is not None and run.decision.kind is DecisionKind.PASSIVE_PICK


# ---------------------------------------------------------------- solo


def solo_passive(*rolls: Roll) -> Run:
    g = Game(SHEET, 1, dice=ScriptedDice(rolls), log=True)
    g.players[0].earned['reroll'] = 1
    return Run(g, g._solo_passive_turn())


def test_solo_passive_lowest_three_ties_by_landing_order() -> None:
    run = solo_passive(roll(green=2, yellow=2, blue=1, white=5, orange=2, purple=6))
    g = run.game
    assert set(g.dice_at(PLATTER)) == {'blue', 'green', 'yellow'}  # orange 2 landed further away
    assert g.dice_fields == ['white', 'orange', 'purple']
    assert run.decision == DecisionPoint(DecisionKind.PASSIVE_PICK, (0,))
    assert REROLL not in run.legal(0)
    assert {a.die for a in run.legal(0)} == {'blue', 'green', 'yellow'}


def test_solo_passive_fallback() -> None:
    g = Game(SHEET, 1, dice=ScriptedDice([roll(green=2, yellow=2, blue=1, white=5, orange=2, purple=6)]))
    fill_all(g.players[0], 'yellow', 'blue', 'green')
    run = Run(g, g._solo_passive_turn())
    assert {a.die for a in run.legal(0)} == {'white', 'orange', 'purple'}


def test_solo_game_alternates_active_and_passive() -> None:
    from clever.agents import RandomAgent, play_match

    g, record = play_match([RandomAgent()], seed=5, log=True)
    assert g.log is not None
    assert sum('P0 is active' in line for line in g.log) == 6
    assert sum('P0 is passive' in line for line in g.log) == 6


# ---------------------------------------------------------------- scoring


def test_foxes_are_worth_the_weakest_area() -> None:
    p = PlayerState(Game(SHEET, 1).areas, SHEET.actions)
    fill_all(p, 'yellow', 'blue', 'green')
    p.areas['orange'][0] = 5
    p.areas['purple'][0] = 6
    p.foxes = 2
    score = p.score(Game(SHEET, 1).areas)
    assert score.areas == {'yellow': 60, 'blue': 56, 'green': 66, 'orange': 5, 'purple': 6}
    assert score.fox_value == 5 and score.fox_points == 10
    assert score.total == 60 + 56 + 66 + 5 + 6 + 10


def test_foxes_worthless_with_an_empty_area() -> None:
    areas = Game(SHEET, 1).areas
    p = PlayerState(areas, SHEET.actions)
    fill_all(p, 'yellow', 'blue', 'green', 'purple')
    p.foxes = 5
    assert p.score(areas).fox_points == 0


def breakdown(total: int, best: int) -> ScoreBreakdown:
    return ScoreBreakdown({'a': best}, 0, 0, total)


def test_ranks_with_tie_break() -> None:
    scores = [breakdown(100, 40), breakdown(100, 50), breakdown(120, 30), breakdown(100, 50)]
    assert ranks(scores) == [4, 2, 1, 2]


def test_action_kinds_round_trip() -> None:
    for action in (Action.pick('white', 'blue', 3), Action.place('green', 0), REROLL, SKIP, STOP):
        assert Action.decode(action.encode()) == action
    assert Action.decode(['reroll']).kind is ActionKind.REROLL
