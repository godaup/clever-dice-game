"""Console script for clever."""

from __future__ import annotations

import click

from clever import __version__
from clever.agents import AGENTS, play_match
from clever.engine import Game, GameRecord
from clever.render import render_scores, render_sheet
from clever.sheets import bundled_sheets, load_sheet


def _agents(spec: str, players: int | None) -> list[str]:
    names = [name.strip() for name in spec.split(',') if name.strip()]
    if players is not None:
        if len(names) == 1:
            names = names * players
        elif len(names) != players:
            raise click.BadParameter(f'{len(names)} agents for {players} players', param_hint='--agents')
    unknown = [name for name in names if name not in AGENTS]
    if unknown:
        raise click.BadParameter(f'unknown agent(s) {", ".join(unknown)}; known: {", ".join(AGENTS)}')
    if not 1 <= len(names) <= 4:
        raise click.BadParameter('1 to 4 players', param_hint='--agents')
    return names


@click.group()
@click.version_option(__version__, prog_name='clever')
def main() -> None:
    """Ganz schön clever-style dice game engine."""


@main.command()
@click.option('-a', '--agents', default='random', show_default=True, help='Comma-separated agents, one per seat.')
@click.option('-n', '--players', type=click.IntRange(1, 4), help='Number of players (repeats a single agent).')
@click.option('-s', '--seed', type=int, help='Seed for the dice and the agents.')
@click.option('--sheet', 'sheet_id', default='ganz_schoen_clever', show_default=True, help='The variant.')
@click.option('-r', '--record', 'record_path', type=click.Path(dir_okay=False), help='Save the game record here.')
@click.option('-q', '--quiet', is_flag=True, help='Only the score table, no transcript or sheets.')
def play(
    agents: str, players: int | None, seed: int | None, sheet_id: str, record_path: str | None, quiet: bool
) -> None:
    """Play one game between agents: transcript, final sheets and scores."""
    names = _agents(agents, players)
    game, record = play_match([AGENTS[name]() for name in names], seed=seed, sheet_id=sheet_id, log=not quiet)
    if not quiet:
        click.echo('\n'.join(game.log or []))
        click.echo()
        for seat in range(game.n):
            click.echo(render_sheet(game, seat, names[seat]))
            click.echo()
    click.echo(render_scores(game, names))
    if record_path:
        record.save(record_path)
        click.echo(f'\nrecord saved to {record_path}')


@main.command()
@click.argument('path', type=click.Path(exists=True, dir_okay=False))
@click.option('-v', '--verbose', is_flag=True, help='Print the transcript and the sheets.')
def replay(path: str, verbose: bool) -> None:
    """Re-simulate a game record and check its result."""
    record = GameRecord.load(path)
    game = record.replay(log=verbose)
    if verbose:
        click.echo('\n'.join(game.log or []))
        click.echo()
        for seat in range(game.n):
            click.echo(render_sheet(game, seat))
            click.echo()
    click.echo(render_scores(game, record.names))
    click.echo(f'\nreplayed {len(record.decisions)} decisions and {len(record.rolls)} rolls: result matches the record')


@main.command()
@click.option('--sheet', 'sheet_id', default='ganz_schoen_clever', show_default=True, help='The variant.')
def sheet(sheet_id: str) -> None:
    """Show an empty score sheet and the bundled variants."""
    data = load_sheet(sheet_id)
    click.echo(f'{data.name} ({data.id}); bundled sheets: {", ".join(bundled_sheets())}')
    click.echo('rounds by players: ' + ', '.join(f'{n}: {r}' for n, r in sorted(data.rounds.items())))
    click.echo('round gifts: ' + ', '.join(f'{r}: ' + ' + '.join(map(str, g)) for r, g in sorted(data.gifts.items())))
    click.echo()
    click.echo(render_sheet(Game(data, 1), 0))


if __name__ == '__main__':
    main()  # pragma: no cover
