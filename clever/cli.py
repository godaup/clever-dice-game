"""Console script for clever."""

from __future__ import annotations

import os
from typing import Any

import click

from clever import __version__
from clever.agents import AGENTS, AgentSpec, play_match, resolve_agent
from clever.engine import Game, GameRecord
from clever.render import render_scores, render_sheet
from clever.sheets import bundled_sheets, load_sheet

AGENT_HELP = 'registry names (clever agents) or neural:<checkpoint.pt>'


def _specs(spec: str) -> list[AgentSpec]:
    """Comma-separated agents as specs; an unknown name or a missing requirement is a usage error."""
    specs = []
    for entry in (name.strip() for name in spec.split(',')):
        if not entry:
            continue
        try:
            resolved = resolve_agent(entry)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint='--agents') from None
        if not resolved.available:
            needs = ', '.join(resolved.requires)
            raise click.BadParameter(
                f"{entry} needs {needs}: pip install 'clever-dice-game[ml]'", param_hint='--agents'
            )
        specs.append(resolved)
    return specs


def _for_sheet(specs: list[AgentSpec], sheet_id: str) -> list[AgentSpec]:
    """The agents, if each is made for the sheet (the bundled network and the archetypes know the first one)."""
    unfit = [spec.name for spec in specs if not spec.plays(sheet_id)]
    if unfit:
        raise click.BadParameter(f'{", ".join(unfit)} cannot play {sheet_id}', param_hint='--agents')
    return specs


def _agents(spec: str, players: int | None) -> list[AgentSpec]:
    specs = _specs(spec)
    if players is not None:
        if len(specs) == 1:
            specs = specs * players
        elif len(specs) != players:
            raise click.BadParameter(f'{len(specs)} agents for {players} players', param_hint='--agents')
    if not 1 <= len(specs) <= 4:
        raise click.BadParameter('1 to 4 players', param_hint='--agents')
    return specs


@click.group()
@click.version_option(__version__, prog_name='clever')
def main() -> None:
    """Ganz schön clever-style dice game engine."""


@main.command()
@click.option(
    '-a', '--agents', default='random', show_default=True, help=f'Comma-separated agents, one per seat: {AGENT_HELP}.'
)
@click.option('-n', '--players', type=click.IntRange(1, 4), help='Number of players (repeats a single agent).')
@click.option('-s', '--seed', type=int, help='Seed for the dice and the agents.')
@click.option(
    '--sheet',
    'sheet_id',
    type=click.Choice(bundled_sheets()),
    default='ganz_schoen_clever',
    show_default=True,
    help='The sheet to play on.',
)
@click.option('-r', '--record', 'record_path', type=click.Path(dir_okay=False), help='Save the game record here.')
@click.option('-q', '--quiet', is_flag=True, help='Only the score table, no transcript or sheets.')
def play(
    agents: str, players: int | None, seed: int | None, sheet_id: str, record_path: str | None, quiet: bool
) -> None:
    """Play one game between agents: transcript, final sheets and scores."""
    specs = _for_sheet(_agents(agents, players), sheet_id)
    names = [spec.name for spec in specs]
    game, record = play_match([spec.build() for spec in specs], seed=seed, sheet_id=sheet_id, log=not quiet)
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
@click.argument('path', type=click.Path(exists=True, dir_okay=False))
@click.option('--seat', type=click.IntRange(0, 3), help='The seat to analyse (default: "You", else seat 0).')
@click.option(
    '--policy', help='The rollout policy: an agent name (default: neural with PyTorch installed, else heuristic).'
)
@click.option('--samples', default=32, type=click.IntRange(2), show_default=True, help='Sampled rolls per move.')
@click.option('--candidates', default=4, type=click.IntRange(1), show_default=True, help='Moves compared per decision.')
@click.option('-s', '--seed', default=0, type=int, show_default=True)
@click.option('-p', '--processes', default=1, type=click.IntRange(1), show_default=True, help='Worker processes.')
@click.option('--lang', default='en', show_default=True, help='The language of the report (en, de).')
@click.option('-o', '--output', type=click.Path(dir_okay=False), help='Also save the full report as JSON.')
def analyse(
    path: str,
    seat: int | None,
    policy: str | None,
    samples: int,
    candidates: int,
    seed: int,
    processes: int,
    lang: str,
    output: str | None,
) -> None:
    """Rate every move of one seat in a game record by its expected cost in final points."""
    import json

    from clever.i18n import Translator
    from clever.play.analysis import analyse as run
    from clever.play.analysis import summary_text

    record = GameRecord.load(path)
    if seat is None:
        seat = record.names.index('You') if 'You' in record.names else 0
    if seat >= record.players:
        raise click.BadParameter(f'the game has {record.players} seats', param_hint='--seat')
    if policy is not None:
        _specs(policy)
    report = run(record, seat, policy, samples, candidates, seed, processes)
    click.echo(summary_text(report, Translator(lang)))
    if output:
        with open(output, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False)
        click.echo(f'\nreport saved to {output}')


@main.command()
def agents() -> None:
    """List the built-in agents."""
    width = max(len(name) for name in AGENTS)
    for name, spec in AGENTS.items():
        missing = '' if spec.available else f' [not installed: {", ".join(spec.requires)}]'
        click.echo(f'{name:<{width}}  {spec.description}{missing}')
    click.echo(f'{"neural:<path>":<{width}}  a trained network from a checkpoint file (needs PyTorch)')


@main.command()
@click.option(
    '-a',
    '--agents',
    'lineup',
    default='heuristic,greedy,random',
    show_default=True,
    help=f'Comma-separated agents: one per seat (2-4), or with --solo each on its own; {AGENT_HELP}.',
)
@click.option('-g', '--games', default=200, type=click.IntRange(1), show_default=True, help='Games (solo: per agent).')
@click.option('-s', '--seed', default=0, type=int, show_default=True)
@click.option('--solo', is_flag=True, help='Every agent plays the same solo games (implied by a single agent).')
@click.option('-p', '--processes', default=1, type=click.IntRange(1), show_default=True, help='Worker processes.')
@click.option(
    '--sheet',
    'sheet_id',
    type=click.Choice(bundled_sheets()),
    default='ganz_schoen_clever',
    show_default=True,
    help='The sheet to play on.',
)
def bench(lineup: str, games: int, seed: int, solo: bool, processes: int, sheet_id: str) -> None:
    """Benchmark agents: win rates at one table, or solo scores on the same dice."""
    from clever.agents.bench import run_bench, run_solo

    specs = _for_sheet(_specs(lineup), sheet_id)
    if solo or len(specs) == 1:
        if len({spec.name for spec in specs}) != len(specs):
            raise click.BadParameter('list each agent once for solo games', param_hint='--agents')
        result = run_solo(specs, games=games, seed=seed, processes=processes, sheet_id=sheet_id)
    else:
        if len(specs) > 4:
            raise click.BadParameter('a table has 2 to 4 seats', param_hint='--agents')
        result = run_bench(specs, games=games, seed=seed, processes=processes, sheet_id=sheet_id)
    click.echo(result.table())


@main.command()
@click.option('--port', default=8766, show_default=True, type=click.IntRange(0, 65535), help='0 picks a free port.')
@click.option('--no-browser', is_flag=True, help='Do not open a browser.')
@click.option('--no-save', is_flag=True, help='Do not save the games (they are kept in $CLEVER_HOME, ~/.clever).')
def gui(port: int, no_browser: bool, no_save: bool) -> None:
    """Play in the browser: solo against the rulebook's scale, or at a table of 2-4 with agents."""
    from clever.play.server import serve

    serve(port=port, open_browser=not no_browser, save=not no_save)


def _ml() -> None:
    """Fail with a usage hint unless PyTorch is installed."""
    import importlib.util

    if importlib.util.find_spec('torch') is None:
        raise click.UsageError("training needs PyTorch: pip install 'clever-dice-game[ml]'")


@main.group()
def train() -> None:
    """Train a network: record a teacher, clone it, improve it with PPO (needs PyTorch)."""


@train.command()
@click.option('-n', '--games', default=2000, type=click.IntRange(1), show_default=True, help='Games to record.')
@click.option(
    '-t',
    '--table',
    'tables',
    multiple=True,
    help='A lineup (comma-separated agents, 1-4); repeat for more. Default: lookahead alone and at 2 and 3 seats.',
)
@click.option('--teacher', help='Record only the seats of this agent (default: every seat).')
@click.option('-s', '--seed', default=0, type=int, show_default=True)
@click.option('-p', '--processes', default=1, type=click.IntRange(1), show_default=True, help='Worker processes.')
@click.option('-o', '--out', default='data.pt', show_default=True, type=click.Path(dir_okay=False))
def collect(games: int, tables: tuple[str, ...], teacher: str | None, seed: int, processes: int, out: str) -> None:
    """Play games between agents and record the teacher's decisions for imitation."""
    _ml()
    from clever.ml.imitation import DEFAULT_TABLES
    from clever.ml.imitation import collect as collect_games

    lineups = [tuple(spec.name for spec in _agents(table, None)) for table in tables] or list(DEFAULT_TABLES)
    data = collect_games(games, lineups, teacher=teacher, seed=seed, processes=processes, log=click.echo)
    data.save(out)
    click.echo(f'{len(data)} decisions from {games} games saved to {out}')


@train.command()
@click.argument('data', nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
@click.option('--init', 'init_path', type=click.Path(exists=True, dir_okay=False), help='Start from a checkpoint.')
@click.option('--hidden', default=512, type=click.IntRange(1), show_default=True, help='Hidden layer width.')
@click.option('--layers', default=3, type=click.IntRange(1), show_default=True, help='Hidden layers.')
@click.option('--epochs', default=10, type=click.IntRange(1), show_default=True)
@click.option('--lr', default=1e-3, type=float, show_default=True, help='Peak learning rate (one cycle).')
@click.option('--batch', default=1024, type=click.IntRange(1), show_default=True)
@click.option('-s', '--seed', default=0, type=int, show_default=True)
@click.option('-o', '--out', default='imitation.pt', show_default=True, type=click.Path(dir_okay=False))
def imitate(
    data: tuple[str, ...],
    init_path: str | None,
    hidden: int,
    layers: int,
    epochs: int,
    lr: float,
    batch: int,
    seed: int,
    out: str,
) -> None:
    """Clone the decisions recorded by 'clever train collect' into a network."""
    _ml()
    from clever.ml import load_checkpoint, new_model, save_checkpoint
    from clever.ml.imitation import Dataset, train_imitation

    dataset = Dataset.concat([Dataset.load(path) for path in data])
    click.echo(f'{len(dataset)} decisions')
    model = load_checkpoint(init_path)[0] if init_path else new_model(hidden=hidden, layers=layers)
    metrics = train_imitation(model, dataset, epochs=epochs, lr=lr, batch_size=batch, seed=seed, log=click.echo)
    save_checkpoint(out, model, source='imitation', data=list(data), epochs=epochs, **metrics)
    click.echo(f'saved {out}')


@train.command()
@click.option('--init', 'init_path', type=click.Path(exists=True, dir_okay=False), help='Start from a checkpoint.')
@click.option('--tables', default='1', show_default=True, help='Player counts of the envs, cycled (e.g. 1,2,3,4).')
@click.option('--opponents', default='heuristic', show_default=True, help=f'The opponent pool: {AGENT_HELP}.')
@click.option('--league', is_flag=True, help='Add snapshots of the learner to the opponent pool.')
@click.option('--snapshot-every', default=0, type=click.IntRange(0), show_default=True, help='Iterations.')
@click.option('--league-dir', default='league', show_default=True, type=click.Path(file_okay=False))
@click.option('-n', '--iterations', default=100, type=click.IntRange(1), show_default=True)
@click.option('--envs', default=64, type=click.IntRange(1), show_default=True, help='Parallel games.')
@click.option('--envs-per-worker', default=8, type=click.IntRange(0), show_default=True, help='0: no workers.')
@click.option('--rollout', default=128, type=click.IntRange(1), show_default=True, help='Steps per env and iteration.')
@click.option('--lr', default=1e-4, type=float, show_default=True)
@click.option('--lr-schedule', type=click.Choice(['constant', 'linear']), default='constant', show_default=True)
@click.option('--entropy', default=0.003, type=float, show_default=True, help='Entropy bonus.')
@click.option('--hidden', default=512, type=click.IntRange(1), show_default=True, help='Without --init.')
@click.option('--layers', default=3, type=click.IntRange(1), show_default=True, help='Without --init.')
@click.option('-s', '--seed', default=0, type=int, show_default=True)
@click.option('--save-every', default=0, type=click.IntRange(0), show_default=True, help='Also save the network.')
@click.option('--metrics', 'metrics_path', type=click.Path(dir_okay=False), help='Append metrics here (JSON lines).')
@click.option('-o', '--out', default='ppo.pt', show_default=True, type=click.Path(dir_okay=False))
def ppo(
    init_path: str | None,
    tables: str,
    opponents: str,
    league: bool,
    snapshot_every: int,
    league_dir: str,
    iterations: int,
    envs: int,
    envs_per_worker: int,
    rollout: int,
    lr: float,
    lr_schedule: str,
    entropy: float,
    hidden: int,
    layers: int,
    seed: int,
    save_every: int,
    metrics_path: str | None,
    out: str,
) -> None:
    """Improve a network with PPO: solo games and tables against agents (and a league of itself)."""
    _ml()
    import json

    from clever.ml import load_checkpoint, new_model, save_checkpoint
    from clever.ml.ppo import PPOConfig, train_ppo

    try:
        counts = tuple(int(n) for n in tables.split(','))
    except ValueError:
        raise click.BadParameter('comma-separated player counts', param_hint='--tables') from None
    if not counts or not all(1 <= n <= 4 for n in counts):
        raise click.BadParameter('player counts from 1 to 4', param_hint='--tables')
    pool = _pool(opponents)
    if league and not snapshot_every:
        raise click.BadParameter('a league needs --snapshot-every', param_hint='--league')
    config = PPOConfig(
        tables=counts,
        opponents=pool,
        league=league,
        snapshot_every=snapshot_every,
        league_dir=league_dir,
        iterations=iterations,
        n_envs=envs,
        envs_per_worker=envs_per_worker,
        rollout_steps=rollout,
        lr=lr,
        lr_schedule=lr_schedule,
        entropy_coef=entropy,
        seed=seed,
    )
    model = load_checkpoint(init_path)[0] if init_path else new_model(hidden=hidden, layers=layers)
    settings: dict[str, Any] = {
        'init': init_path or '',
        'tables': list(counts),
        'opponents': list(pool),
        'league': league,
    }

    def on_iteration(iteration: int, metrics: dict[str, float]) -> None:
        if metrics_path:  # strict JSON: no games of a kind in the iteration is null, not NaN
            row = {key: None if value != value else value for key, value in metrics.items()}
            with open(metrics_path, 'a') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
        if save_every and iteration % save_every == 0:
            save_checkpoint(out, model, source='ppo', iterations=iteration, **settings)

    train_ppo(model, config, log=click.echo, on_iteration=on_iteration)
    save_checkpoint(out, model, source='ppo', iterations=iterations, **settings)
    click.echo(f'saved {out}')


def _pool(spec: str) -> tuple[str, ...]:
    """The opponent pool's entries (checked like --agents), checkpoints with absolute paths for the workers."""
    _specs(spec)
    entries = [name.strip() for name in spec.split(',') if name.strip()]
    return tuple(f'neural:{os.path.abspath(e[len("neural:"):])}' if e.startswith('neural:') else e for e in entries)


@main.command()
@click.option(
    '--sheet',
    'sheet_id',
    type=click.Choice(bundled_sheets()),
    default='ganz_schoen_clever',
    show_default=True,
    help='The sheet to play on.',
)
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
