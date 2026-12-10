"""The move analysis and the coach: keyed dice, paired ratings, labels, reasons, reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from clever.agents import build_agent, play_match
from clever.cli import main
from clever.engine import REROLL, Action, DecisionKind, Game, GameRecord
from clever.i18n import Translator, english
from clever.play.analysis import (
    GOOD,
    LABELS,
    Effect,
    KeyedDice,
    Outcomes,
    advise,
    analyse,
    effect,
    keyed_fork,
    label,
    localize,
    margin,
    paired,
    rate,
    reason,
    rollout_policy,
    shortlist,
    summary_text,
)
from clever.sheets import load_sheet

SHEET = load_sheet('ganz_schoen_clever')
POLICY = 'greedy'  # fast, and needs no PyTorch


def _at(players: int, kind: DecisionKind, seed: int = 2) -> Game:
    """A game at its first decision of ``kind`` for seat 0 (greedy plays up to there)."""
    game = Game(SHEET, players, seed=seed)
    decision = game.start()
    agent = build_agent('greedy')
    while decision is not None and not (decision.kind is kind and 0 in decision.seats):
        decision = game.step({s: agent.decide(game.observe(s)) for s in decision.seats})
    assert decision is not None
    return game


def test_keyed_dice_depend_only_on_the_place_of_the_roll() -> None:
    game = _at(1, DecisionKind.ACTIVE_PICK)
    dice = KeyedDice(7, SHEET.dice)
    dice.game = game
    first = dict(dice.roll(['white', 'yellow', 'blue']))
    again = KeyedDice(7, SHEET.dice)
    again.game = game
    fewer = dict(again.roll(['yellow', 'blue']))
    assert fewer == {d: first[d] for d in ('yellow', 'blue')}  # the same dice, whatever else is rolled
    again.roll(['yellow', 'blue'])  # a reroll of the same roll: the next attempt
    assert list(again.attempts.values()) == [2]
    other = KeyedDice(8, SHEET.dice)
    other.game = game
    assert [dict(other.roll(SHEET.dice)) for _ in range(3)] != [dict(dice.roll(SHEET.dice)) for _ in range(3)]
    with pytest.raises(AssertionError):
        KeyedDice(1, SHEET.dice).roll(['white'])


def test_the_same_move_on_the_same_dice_gives_the_same_outcome() -> None:
    game = _at(2, DecisionKind.ACTIVE_PICK)
    move = game.legal[0][0]
    with rollout_policy(POLICY) as policy:
        a, b = rate(game.position(), 0, [move, move], policy, samples=6, seed=3)
    assert a.values == b.values and a.areas == b.areas and a.others == b.others
    assert len(a.values) == 6 and len(set(a.values)) > 1  # the samples differ
    with rollout_policy(POLICY) as policy:
        again = rate(game.position(), 0, [move], policy, samples=6, seed=3)[0]
    assert again.values == a.values
    assert set(a.areas) == set(game.areas) | {'foxes'}


def test_margin_and_paired_differences() -> None:
    game, _ = play_match([build_agent('greedy'), build_agent('random')], seed=1)
    totals = [s.total for s in game.scores()]
    assert margin(game, 0) == totals[0] - totals[1] == -margin(game, 1)
    solo, _ = play_match([build_agent('greedy')], seed=1)
    assert margin(solo, 0) == solo.scores()[0].total
    mean, se = paired([3.0, 5.0, 7.0], [1.0, 2.0, 3.0])
    assert mean == 3.0 and se == pytest.approx(1 / 3**0.5)
    assert paired([1.0], [0.0])[1] == float('inf')


def test_labels() -> None:
    assert label(0.0, 0.0, best=True) == 'best'
    assert label(GOOD - 0.1, 0.0, best=False) == 'good'
    assert label(30.0, 20.0, best=False) == 'good'  # within the noise
    assert [label(t + 0.1, 0.1, best=False) for t, _ in LABELS] == [name for _, name in LABELS]


def test_shortlist_puts_the_played_move_first() -> None:
    game = _at(1, DecisionKind.ACTIVE_PICK)
    with rollout_policy(POLICY) as policy:
        ranked = policy.rank(game, 0)
        assert sorted(map(str, ranked)) == sorted(map(str, game.legal[0]))
        worst = ranked[-1]
        options = shortlist(game, 0, policy, 3, worst)
        assert options[0] == worst and options[1:] == ranked[:2]
        assert shortlist(game, 0, policy, 3, None) == ranked[:3]
        assert len(shortlist(game, 0, policy, 1, ranked[0])) == 2  # always something to compare with


def test_policies_are_reused_and_never_shared() -> None:
    with rollout_policy(POLICY) as first:
        with rollout_policy(POLICY) as second:
            assert first is not second  # one at a time each
    with rollout_policy(POLICY) as again:
        assert again in (first, second)


def test_immediate_effects() -> None:
    game = _at(3, DecisionKind.ACTIVE_PICK, seed=5)
    picks = [a for a in game.legal[0] if a.kind.value == 'pick']
    effects = {a: effect(game, 0, a) for a in picks}
    for action, e in effects.items():
        face = game.values[action.die]  # type: ignore[index]
        higher = sum(1 for d in game.sheet.dice if d != action.die and game.values[d] >= face)
        assert e.kept == higher and e.platter is not None
    if REROLL in game.legal[0]:
        assert effect(game, 0, REROLL).kept is None
    assert game.decision is not None and game.decision.kind is DecisionKind.ACTIVE_PICK  # unchanged


def test_reasons_name_what_the_better_move_does() -> None:
    zero = (('reroll', 0), ('extra_die', 0))
    played = Effect(0, zero, kept=1, platter=6)
    best = Effect(1, (('reroll', 1), ('extra_die', 0)), kept=3, platter=4)
    out = Outcomes([0.0], {'yellow': 10.0, 'blue': 10.0, 'foxes': 20.0}, 50.0)
    better = Outcomes([5.0], {'yellow': 14.0, 'blue': 10.5, 'foxes': 20.0}, 45.0)
    text = english(reason(played, best, out, better, table=True, limit=5))
    assert text == (
        'forfeits a fox; misses a reroll; burns 2 dice for the next roll; feeds the others a 6; '
        '4.0 fewer points in yellow'
    )
    plain = Effect(0, zero, None, None)
    assert (
        english(reason(plain, plain, out, better, table=True))
        == '4.0 fewer points in yellow; the others score 5.0 more'
    )
    assert reason(plain, plain, out, out, table=False) is None
    de = Translator('de').render(reason(played, best, out, better, table=False))
    assert de == 'verschenkt einen Fuchs; verpasst einen Neuwurf'


@pytest.fixture(scope='module')
def record() -> GameRecord:
    _, record = play_match([build_agent('random'), build_agent('greedy')], seed=4)
    return record


def test_analysing_a_game(record: GameRecord) -> None:
    calls: list[tuple[int, int]] = []
    report = analyse(record, 0, POLICY, samples=4, seed=1, progress=lambda done, total: calls.append((done, total)))
    report = json.loads(json.dumps(report))  # JSON-ready
    decisions = report['decisions']
    assert len(decisions) == sum(1 for d in record.decisions if 0 in d) == report['summary']['decisions']
    assert calls[0] == (0, len(decisions)) and calls[-1] == (len(decisions), len(decisions))
    assert report['measure'] == 'margin' and report['players'] == 2 and report['policy'] == POLICY
    for d in decisions:
        assert d['loss'] >= 0 and d['label'] in ('best', 'good', 'inaccuracy', 'mistake', 'blunder')
        assert d['played']['move'] == record.decisions[d['decision']][0].encode()
        assert (d['label'] == 'best') == (d['played']['move'] == d['best']['move'])
        assert (d['reason'] is None) or d['label'] not in ('best', 'good')
        values = [c['value'] for c in d['candidates']]
        assert values == sorted(values, reverse=True)
    assert sum(report['summary'][k] for k in ('best', 'good', 'inaccuracy', 'mistake', 'blunder')) == len(decisions)
    errors = [i for i, d in enumerate(decisions) if d['label'] not in ('best', 'good')]
    assert set(report['moments']) <= set(errors) and len(report['moments']) == min(5, len(errors))
    assert errors, 'random play makes mistakes'
    assert report['patterns'] and all(p['text'] for p in report['patterns'])
    final = record.replay()
    assert report['final'] == pytest.approx(margin(final, 0), abs=0.01)


def test_analysis_is_reproducible_with_any_number_of_processes(record: GameRecord) -> None:
    one = analyse(record, 1, POLICY, samples=3, seed=2)
    two = analyse(record, 1, POLICY, samples=3, seed=2, processes=2)
    assert one == two


def test_localized_reports_and_the_summary(record: GameRecord) -> None:
    report = analyse(record, 0, POLICY, samples=3, seed=1)
    de = localize(report, Translator('de'))
    first = de['decisions'][0]
    assert isinstance(first['played']['text'], str) and first['label_text']
    assert all(isinstance(p['text'], str) for p in de['patterns'])
    text = summary_text(report, Translator('de'))
    assert 'Entscheidungen' in text and 'Schlüsselmomente' in text
    assert 'decisions rated by greedy' in summary_text(report)


def test_the_coach_ranks_the_open_decision() -> None:
    game = _at(1, DecisionKind.ACTIVE_PICK, seed=9)
    advice = advise(game, 0, POLICY, samples=4, candidates=3)
    assert 2 <= len(advice) <= 3 and advice[0]['loss'] == 0
    assert [a['value'] for a in advice] == sorted((a['value'] for a in advice), reverse=True)
    assert all(isinstance(a['action'], Action) and a['action'] in game.legal[0] for a in advice)
    with pytest.raises(ValueError):
        advise(game, 1, POLICY)


def test_keyed_forks_start_from_the_position() -> None:
    game = _at(2, DecisionKind.PASSIVE_PICK)
    fork = keyed_fork(game.position(), 5)
    assert fork.decision == game.decision and fork.values == game.values


def test_the_analyse_command(tmp_path: Path, record: GameRecord) -> None:
    path = tmp_path / 'game.json'
    record.save(path)
    out = tmp_path / 'report.json'
    runner = CliRunner()
    result = runner.invoke(main, ['analyse', str(path), '--policy', POLICY, '--samples', '3', '-o', str(out)])
    assert result.exit_code == 0, result.output
    assert 'decisions rated by greedy' in result.output and json.loads(out.read_text())['seat'] == 0
    result = runner.invoke(main, ['analyse', str(path), '--seat', '3'])
    assert result.exit_code != 0 and 'seats' in result.output
    result = runner.invoke(main, ['analyse', str(path), '--policy', 'nobody'])
    assert result.exit_code != 0
