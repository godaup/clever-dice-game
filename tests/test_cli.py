from typing import Any

import pytest
from click.testing import CliRunner

from clever import __version__
from clever.cli import main


def test_version() -> None:
    result = CliRunner().invoke(main, ['--version'])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_help() -> None:
    result = CliRunner().invoke(main, ['--help'])
    assert result.exit_code == 0
    assert 'clever' in result.output.lower()


def test_play_quiet() -> None:
    result = CliRunner().invoke(main, ['play', '-n', '3', '-s', '1', '-q'])
    assert result.exit_code == 0, result.output
    assert 'total' in result.output and result.output.count('random') == 3


def test_play_transcript_and_sheets() -> None:
    result = CliRunner().invoke(main, ['play', '-a', 'random,random', '-s', '2'])
    assert result.exit_code == 0, result.output
    assert 'Round 6' in result.output and 'P1 is active' in result.output and 'foxes' in result.output


def test_play_record_and_replay(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / 'game.json')
    played = CliRunner().invoke(main, ['play', '-n', '2', '-s', '4', '-q', '-r', path])
    assert played.exit_code == 0, played.output
    replayed = CliRunner().invoke(main, ['replay', path])
    assert replayed.exit_code == 0, replayed.output
    assert 'result matches the record' in replayed.output
    assert played.output.split('\n\n')[0] == replayed.output.split('\n\n')[0]  # the same score table


def test_unknown_agent() -> None:
    result = CliRunner().invoke(main, ['play', '-a', 'genius'])
    assert result.exit_code != 0
    assert 'unknown agent' in result.output


def test_sheet() -> None:
    result = CliRunner().invoke(main, ['sheet'])
    assert result.exit_code == 0, result.output
    assert 'Ganz schön clever' in result.output and '-> fox' in result.output


def test_agents_lists_the_registry() -> None:
    result = CliRunner().invoke(main, ['agents'])
    assert result.exit_code == 0
    assert all(name in result.output for name in ('random', 'greedy', 'heuristic', 'lookahead'))


def test_bench_at_a_table() -> None:
    result = CliRunner().invoke(main, ['bench', '-a', 'greedy,random', '-g', '4'])
    assert result.exit_code == 0, result.output
    assert '4 games, 2 players' in result.output and 'win%' in result.output


def test_bench_solo() -> None:
    result = CliRunner().invoke(main, ['bench', '-a', 'greedy,fox', '--solo', '-g', '3'])
    assert result.exit_code == 0, result.output
    assert '3 solo games per agent' in result.output and 'vs greedy' in result.output


def test_bench_checks_the_lineup() -> None:
    assert 'unknown agent' in CliRunner().invoke(main, ['bench', '-a', 'genius']).output
    assert '2 to 4 seats' in CliRunner().invoke(main, ['bench', '-a', 'random,' * 4 + 'random']).output
    assert 'once' in CliRunner().invoke(main, ['bench', '-a', 'random,random', '--solo']).output


def test_play_search_agents() -> None:
    result = CliRunner().invoke(main, ['play', '-a', 'heuristic,lookahead', '-s', '1', '-q'])
    assert result.exit_code == 0, result.output
    assert 'heuristic' in result.output and 'lookahead' in result.output


def test_gui_help() -> None:
    result = CliRunner().invoke(main, ['gui', '--help'])
    assert result.exit_code == 0, result.output
    assert '--port' in result.output and '--no-browser' in result.output


def test_gui_passes_its_options(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr('clever.play.server.serve', lambda **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(main, ['gui', '--port', '9000', '--no-browser', '--no-save'])
    assert result.exit_code == 0, result.output
    assert calls == [{'port': 9000, 'open_browser': False, 'save': False}]
