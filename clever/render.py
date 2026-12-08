"""Plain-text rendering of score sheets and results."""

from __future__ import annotations

from clever.engine import Game


def render_sheet(game: Game, seat: int, name: str | None = None) -> str:
    """One player's sheet as text: every area, foxes, actions and the score."""
    player = game.players[seat]
    score = player.score(game.areas)
    lines = [f'P{seat}' + (f' ({name})' if name else '') + f': {score.total} points']
    for area_id, area in game.areas.items():
        view = area.render(player.areas[area_id])
        lines.append(f'  {area_id:<7} {view[0]}   = {score.areas[area_id]}')
        lines.extend(f'          {row}' for row in view[1:])
    actions = ', '.join(f'{a} {player.available(a)}/{player.earned[a]}' for a in player.tracks)
    lines.append(f'  foxes   {score.foxes} x {score.fox_value} = {score.fox_points}    actions left: {actions}')
    return '\n'.join(lines)


def render_scores(game: Game, names: list[str] | None = None) -> str:
    """The final score table: one row per seat, one column per area."""
    scores = game.scores()
    ranks = game.ranks()
    areas = list(game.areas)
    header = f'{"seat":<16}' + ''.join(f'{a:>8}' for a in areas) + f'{"foxes":>8}{"total":>8}{"rank":>6}'
    rows = [header]
    for seat, s in enumerate(scores):
        label = f'P{seat}' + (f' {names[seat]}' if names and seat < len(names) else '')
        rows.append(
            f'{label:<16}'
            + ''.join(f'{s.areas[a]:>8}' for a in areas)
            + f'{s.fox_points:>8}{s.total:>8}{ranks[seat]:>6}'
        )
    return '\n'.join(rows)
