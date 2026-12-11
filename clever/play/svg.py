"""Score sheets as SVG, drawn from the sheet data alone (no publisher artwork).

Every area is drawn from its :meth:`~clever.areas.Area.layout`: the renderer knows the slot kinds
(fields, blanks, bonuses, points, notes), never the area kinds, so a new sheet or area kind draws
without changes here. Colours come from the area and die names (:data:`COLORS`).

For the browser page, every field is a ``<g class="field">`` with ``data-area`` and ``data-field``
(plus ``filled`` once used), and what was entered in it is drawn in ``class="mark"`` elements, so the
page can highlight legal targets and reveal the entries of a turn one by one. Every word is passed
through a :class:`~clever.i18n.Translator`, so a sheet is drawn in the player's language.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from html import escape

from clever.areas import (
    BLANK_SLOT,
    BONUS_SLOT,
    CIRCLE,
    CROSS,
    EMPTY,
    FIELD_SLOT,
    NOTE_SLOT,
    POINTS_SLOT,
    STRUCK,
    Area,
    Slot,
)
from clever.engine import SheetView
from clever.i18n import ENGLISH, Translator
from clever.play.words import action_name, bonus_message
from clever.sheets import ACTION, ANY, FOX, MARK, NUMBER, Bonus, Sheet

UNIT = 34  # a field cell, in px
PAD = 8  # inside an area panel
HEADER = 22  # an area panel's title line
GAP = 8  # between panels
NOTE_CHARS = 5.4  # the width of a small-print character, for wrapping notes

INK = '#2b2b2b'
MUTED = '#8a8f98'
PAPER = '#ffffff'
BLACK_BONUS = '#4a4a4a'  # a bonus the player may put in one of several areas

# Main colour, tint and the ink that reads on the main colour, by area or die name.
COLORS: dict[str, tuple[str, str, str]] = {
    'white': ('#f4f4f4', '#fafafa', INK),
    'yellow': ('#e8b923', '#fdf4d3', INK),
    'blue': ('#3b78c9', '#e2ecf9', PAPER),
    'green': ('#3f9a46', '#e2f2e2', PAPER),
    'orange': ('#e57f22', '#fde9d6', INK),
    'purple': ('#8650b8', '#efe5f8', PAPER),
    'silver': ('#9aa0a8', '#eef0f2', INK),
    'turquoise': ('#22a5a3', '#ddf3f2', PAPER),
    'brown': ('#8a5a2e', '#f1e6db', PAPER),
    'pink': ('#d9619f', '#fae3ef', PAPER),
    'red': ('#cc3d3d', '#f9e0e0', PAPER),
    'grey': ('#7a7f87', '#eceef1', PAPER),
    'black': ('#333333', '#e6e6e6', PAPER),
}
DEFAULT_COLOR = COLORS['grey']
SHADE_OPACITY = (0.0, 0.18, 0.36, 0.54, 0.72)  # a field's background tint by its slot's shade (0: none)

# The height of a layout row by what it holds, in cells (the tallest slot kind wins).
ROW_HEIGHT = {FIELD_SLOT: 1.0, BLANK_SLOT: 1.0, BONUS_SLOT: 0.8, POINTS_SLOT: 0.6}
NOTE_LINE = 0.5


def color(name: str) -> tuple[str, str, str]:
    """The main colour, tint and ink of an area or die (grey for unknown names)."""
    return COLORS.get(name, DEFAULT_COLOR)


@dataclass(frozen=True)
class _Panel:
    area: Area
    slots: tuple[Slot, ...]
    tops: tuple[float, ...]  # the top of every layout row, in px from the panel's content
    heights: tuple[float, ...]
    notes: tuple[tuple[int, float, tuple[str, ...]], ...]  # per note row: row, column, wrapped lines
    width: float
    height: float


def _wrap(text: str, chars: int) -> list[str]:
    lines: list[str] = []
    for word in text.split(' '):
        if lines and len(lines[-1]) + 1 + len(word) <= chars:
            lines[-1] += ' ' + word
        else:
            lines.append(word)
    return lines


@lru_cache(maxsize=256)
def _panel(area: Area, t: Translator) -> _Panel:
    slots = area.layout()
    columns = math.ceil(max((s.column for s in slots if s.kind != NOTE_SLOT), default=0)) + 1
    width = 2 * PAD + columns * UNIT
    chars = int((width - 2 * PAD) / NOTE_CHARS)
    rows = max(s.row for s in slots) + 1
    heights = [0.0] * rows
    notes: dict[int, tuple[float, list[str]]] = {}
    for s in slots:
        if s.kind == NOTE_SLOT:
            column, lines = notes.setdefault(s.row, (s.column, []))
            lines.extend(_wrap(t.render(s.message) if s.message else t(s.text), chars))
            heights[s.row] = NOTE_LINE * len(lines) * UNIT
        else:
            heights[s.row] = max(heights[s.row], ROW_HEIGHT[s.kind] * UNIT)
    tops, y = [], 0.0
    for h in heights:
        tops.append(y)
        y += h
    wrapped = tuple((row, column, tuple(lines)) for row, (column, lines) in notes.items())
    return _Panel(area, slots, tuple(tops), tuple(heights), wrapped, width, HEADER + y + PAD)


def _fox(cx: float, cy: float, size: float) -> str:
    """A fox's head (our own simple drawing)."""
    s = size / 20

    def p(x: float, y: float) -> str:
        return f'{cx + (x - 10) * s:.1f},{cy + (y - 10) * s:.1f}'

    head = ' '.join(p(x, y) for x, y in ((1, 2), (7, 7), (13, 7), (19, 2), (18, 11), (10, 19), (2, 11)))
    eyes = ''.join(
        f'<circle cx="{cx + (x - 10) * s:.1f}" cy="{cy + 1 * s:.1f}" r="{1.3 * s:.1f}" fill="{INK}"/>' for x in (7, 13)
    )
    nose = f'<circle cx="{cx:.1f}" cy="{cy + 7.5 * s:.1f}" r="{1.4 * s:.1f}" fill="{INK}"/>'
    return f'<polygon points="{head}" fill="#d9622b" stroke="{INK}" stroke-width="0.8"/>{eyes}{nose}'


def bonus_svg(bonus: Bonus, cx: float, cy: float, size: float, t: Translator = ENGLISH) -> str:
    """A bonus symbol centred on ``(cx, cy)``: X or a number in its area's colour, a fox, an action."""
    half = size / 2
    title = f'<title>{escape(t.render(bonus_message(bonus)))}</title>'
    if bonus.kind in (MARK, NUMBER, ANY):
        fill, _, ink = color(bonus.areas[0]) if len(bonus.areas) == 1 else (BLACK_BONUS, '', PAPER)
        text = 'X' if bonus.kind == MARK else ('?' if bonus.kind == ANY else str(bonus.value))
        return (
            f'<g class="bonus">{title}<rect x="{cx - half:.1f}" y="{cy - half:.1f}" width="{size:.1f}" '
            f'height="{size:.1f}" rx="{size / 4:.1f}" fill="{fill}" stroke="{INK}" stroke-width="0.8"/>'
            f'<text x="{cx:.1f}" y="{cy + size * 0.3:.1f}" text-anchor="middle" font-size="{size * 0.8:.1f}" '
            f'font-weight="700" fill="{ink}">{text}</text></g>'
        )
    if bonus.kind == FOX:
        return f'<g class="bonus">{title}{_fox(cx, cy, size)}</g>'
    if bonus.kind == ACTION and bonus.action == 'reroll':
        return (
            f'<g class="bonus">{title}<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{half:.1f}" fill="{PAPER}" '
            f'stroke="{INK}" stroke-width="1"/><text x="{cx:.1f}" y="{cy + size * 0.28:.1f}" text-anchor="middle" '
            f'font-size="{size * 0.75:.1f}" font-weight="700" fill="{INK}">↻</text></g>'
        )
    if bonus.kind == ACTION:
        label = {'extra_die': '+', 'return': '↩'}.get(bonus.action or '', (bonus.action or '?')[:1].upper())
        return (
            f'<g class="bonus">{title}<rect x="{cx - half:.1f}" y="{cy - half:.1f}" width="{size:.1f}" '
            f'height="{size:.1f}" rx="{size / 5:.1f}" fill="{PAPER}" stroke="{INK}" stroke-width="1"/>'
            f'<text x="{cx:.1f}" y="{cy + size * 0.32:.1f}" text-anchor="middle" font-size="{size * 0.85:.1f}" '
            f'font-weight="700" fill="{INK}">{escape(label)}</text></g>'
        )
    return (  # a choice (only gifts are choices)
        f'<g class="bonus">{title}<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" font-size="10" '
        f'fill="{INK}">{escape(bonus.code)}</text></g>'
    )


def _field(area: Area, slot: Slot, value: int, x: float, y: float, main: str, t: Translator) -> str:
    assert slot.field is not None
    filled = value != EMPTY
    cls = 'field filled' if filled else 'field'
    label = escape(t.render(area.field_message(slot.field)))
    parts = [
        f'<g class="{cls}" data-area="{escape(area.id)}" data-field="{slot.field}"><title>{label}</title>',
        f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{UNIT - 4}" height="{UNIT - 4}" rx="4" fill="{PAPER}" '
        f'stroke="{main}" stroke-width="1.5"/>',
    ]
    if slot.shade:
        parts.append(
            f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{UNIT - 4}" height="{UNIT - 4}" rx="4" fill="{main}" '
            f'opacity="{SHADE_OPACITY[slot.shade]}"/>'
        )
    cx, cy = x + UNIT / 2, y + UNIT / 2
    if slot.bonus is not None and not filled:  # a bonus printed in the field (a region's)
        parts.append(f'<g opacity="0.75">{bonus_svg(slot.bonus, cx + UNIT * 0.2, cy + UNIT * 0.2, UNIT * 0.36, t)}</g>')
    printed = slot.text.lstrip('▶').isdigit()  # a grid field's number stays readable under its mark
    if slot.text and (printed or not filled):
        size, ink = (15, INK) if printed else (11, MUTED)
        parts.append(
            f'<text class="label" x="{cx:.1f}" y="{cy + size * 0.35:.1f}" text-anchor="middle" '
            f'font-size="{size}" fill="{ink}">{escape(slot.text)}</text>'
        )
    if value == CROSS:
        d = UNIT * 0.3
        parts.append(
            f'<path class="mark" d="M{cx - d:.1f},{cy - d:.1f}L{cx + d:.1f},{cy + d:.1f}M{cx + d:.1f},{cy - d:.1f}'
            f'L{cx - d:.1f},{cy + d:.1f}" stroke="{INK}" stroke-width="2.6" stroke-linecap="round"/>'
        )
    elif value == CIRCLE:
        parts.append(
            f'<circle class="mark" cx="{cx:.1f}" cy="{cy:.1f}" r="{UNIT * 0.36:.1f}" fill="none" stroke="{INK}" '
            f'stroke-width="2.2"/>'
        )
    elif value == STRUCK:
        d = UNIT * 0.32
        parts.append(
            f'<path class="mark" d="M{cx - d:.1f},{cy + d:.1f}L{cx + d:.1f},{cy - d:.1f}" stroke="{MUTED}" '
            f'stroke-width="2" stroke-linecap="round"/>'
        )
    elif filled:
        parts.append(
            f'<text class="mark" x="{cx:.1f}" y="{cy + 6:.1f}" text-anchor="middle" font-size="17" '
            f'font-weight="700" fill="{INK}">{value}</text>'
        )
    parts.append('</g>')
    return ''.join(parts)


def _draw_panel(panel: _Panel, view: SheetView, x0: float, y0: float, t: Translator) -> str:
    area = panel.area
    main, tint, _ = color(area.id)
    state = view.areas[area.id]
    out = [
        f'<g class="area" data-area="{escape(area.id)}">',
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{panel.width:.1f}" height="{panel.height:.1f}" rx="7" '
        f'fill="{tint}" stroke="{main}" stroke-width="2"/>',
        f'<text x="{x0 + PAD:.1f}" y="{y0 + 16:.1f}" font-size="13" font-weight="700" fill="{INK}">'
        f'{escape(t.area(area.id))}</text>',
        f'<text class="area-score" x="{x0 + panel.width - PAD:.1f}" y="{y0 + 16:.1f}" text-anchor="end" '
        f'font-size="13" font-weight="700" fill="{INK}">{view.score.areas[area.id]}</text>',
    ]
    top = y0 + HEADER
    for slot in panel.slots:
        x = x0 + PAD + slot.column * UNIT
        y = top + panel.tops[slot.row]
        h = panel.heights[slot.row]
        if slot.kind == FIELD_SLOT:
            assert slot.field is not None
            out.append(_field(area, slot, state[slot.field], x, y, main, t))
        elif slot.kind == BLANK_SLOT:
            out.append(
                f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{UNIT - 4}" height="{UNIT - 4}" rx="4" '
                f'fill="{main}" opacity="0.35"/>'
            )
            if slot.text:  # a printed number (a chain's start)
                out.append(
                    f'<text x="{x + UNIT / 2:.1f}" y="{y + UNIT / 2 + 6:.1f}" text-anchor="middle" font-size="17" '
                    f'font-weight="700" fill="{INK}">{escape(slot.text)}</text>'
                )
        elif slot.kind == BONUS_SLOT and slot.bonus is not None:
            out.append(bonus_svg(slot.bonus, x + UNIT / 2, y + h / 2, min(h, UNIT) * 0.62, t))
        elif slot.kind == POINTS_SLOT:
            out.append(
                f'<text x="{x + UNIT / 2:.1f}" y="{y + h / 2 + 4:.1f}" text-anchor="middle" font-size="11" '
                f'fill="{INK}">{escape(slot.text)}</text>'
            )
    for row, column, lines in panel.notes:
        x, y = x0 + PAD + column * UNIT, top + panel.tops[row]
        for i, line in enumerate(lines):
            out.append(
                f'<text x="{x:.1f}" y="{y + (i + 0.75) * NOTE_LINE * UNIT:.1f}" font-size="9.5" '
                f'fill="{MUTED}">{escape(line)}</text>'
            )
    out.append('</g>')
    return ''.join(out)


def _footer(sheet: Sheet, view: SheetView, x0: float, y0: float, width: float, t: Translator) -> tuple[str, float]:
    """The action tracks, the foxes and the total; returns the SVG and its height."""
    out = ['<g class="footer">']
    y = y0
    for action, length in sheet.actions.items():
        earned, used = view.actions_earned[action], view.actions_used[action]
        out.append(
            f'<text x="{x0:.1f}" y="{y + 15:.1f}" font-size="12" fill="{INK}">{escape(t(action_name(action, True)))}'
            f'</text>'
        )
        for i in range(length):
            cx, cy, r = x0 + 92 + i * 22, y + 11, 8
            state = 'used' if i < used else ('earned' if i < earned else 'locked')
            fill = INK if state == 'earned' else PAPER
            opacity = '0.35' if state == 'locked' else '1'
            out.append(
                f'<circle class="slot {state}" cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{INK}" '
                f'stroke-width="1.2" opacity="{opacity}"/>'
            )
            if state == 'used':
                out.append(
                    f'<path d="M{cx - 5},{cy - 5}L{cx + 5},{cy + 5}M{cx + 5},{cy - 5}L{cx - 5},{cy + 5}" '
                    f'stroke="{INK}" stroke-width="1.8"/>'
                )
        out.append(
            f'<text x="{x0 + 92 + length * 22 + 4:.1f}" y="{y + 15:.1f}" font-size="11" fill="{MUTED}">'
            f'{escape(t("{n} left", n=earned - used))}</text>'
        )
        y += 24
    score = view.score
    y += 4
    out.append(_fox(x0 + 9, y + 9, 18))
    each = t('(each fox: the lowest area, {value})', value=score.fox_value)
    out.append(
        f'<text x="{x0 + 24:.1f}" y="{y + 14:.1f}" font-size="12" fill="{INK}">× {score.foxes} = '
        f'{score.fox_points}  <tspan fill="{MUTED}">{escape(each)}</tspan></text>'
    )
    out.append(
        f'<text class="total" x="{x0 + width:.1f}" y="{y + 15:.1f}" text-anchor="end" font-size="17" '
        f'font-weight="700" fill="{INK}">{escape(t("Total {total}", total=score.total))}</text>'
    )
    out.append('</g>')
    return ''.join(out), y + 24 - y0


def sheet_svg(sheet: Sheet, areas: Mapping[str, Area], view: SheetView, t: Translator = ENGLISH) -> str:
    """One player's sheet: the areas (flowing side by side where they fit), action tracks, foxes, total."""
    panels = [_panel(area, t) for area in areas.values()]
    width = max(p.width for p in panels)
    placed: list[tuple[_Panel, float, float]] = []
    x = y = row_height = 0.0
    for panel in panels:
        if x > 0 and x + panel.width > width:
            x, y, row_height = 0.0, y + row_height + GAP, 0.0
        placed.append((panel, x, y))
        x += panel.width + GAP
        row_height = max(row_height, panel.height)
    y += row_height + GAP
    body = [_draw_panel(panel, view, GAP + px, GAP + py, t) for panel, px, py in placed]
    footer, height = _footer(sheet, view, GAP, GAP + y, width, t)
    total_w, total_h = width + 2 * GAP, GAP + y + height + GAP
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="sheet" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">'
        + ''.join(body)
        + footer
        + '</svg>'
    )
