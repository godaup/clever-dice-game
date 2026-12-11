"""Translations: the catalogs are well formed, and everything the game shows has a German translation."""

from __future__ import annotations

import ast
import json
import re
import string
from importlib import resources
from pathlib import Path

import pytest

from clever.agents import AGENTS
from clever.areas.track import ORDER_RULES
from clever.engine import Game
from clever.i18n import Translator, alternatives, catalog, english, join, languages, msg
from clever.play.achievements import ACHIEVEMENTS
from clever.play.analysis import KINDS
from clever.play.session import GameConfig, HumanSession, menu_options
from clever.play.svg import sheet_svg
from clever.play.words import ACTION_COUNTS, ACTION_NAMES, bonus_message, event_message, move_message
from clever.sheets import bundled_sheets, load_sheet, parse_bonus

ROOT = Path(__file__).resolve().parent.parent
QUOTED = r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\""


def _fields(text: str) -> list[str]:
    return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)


def _bundled() -> list[str]:
    return sorted(p.name[:-5] for p in resources.files('clever.i18n').iterdir() if p.name.endswith('.json'))


@pytest.mark.parametrize('lang', _bundled())
def test_bundled_catalogs_are_well_formed(lang: str) -> None:
    text = resources.files('clever.i18n').joinpath(f'{lang}.json').read_text(encoding='utf-8')
    pairs = json.loads(text, object_pairs_hook=list)
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})
    for key, value in pairs:
        if key.startswith('_'):
            continue
        assert value.strip(), key
        assert _fields(key.split('|')[0]) == _fields(value), key  # the same {fields}, or formatting breaks
    assert dict(pairs)['_language']


def test_translator_formats_numbers_contexts_and_messages() -> None:
    de = Translator('de')
    assert de('{n} left', n=3) == '3 übrig'
    assert de('{vp:.1f} fewer fox points', vp=2.5) == '2,5 Fuchspunkte weniger'  # a decimal comma
    assert de('yellow', 'area') == 'Gelb' and de.area('purple') == 'Lila'
    assert de('Not in any catalog', 'context') == 'Not in any catalog'  # falls back to English
    choice = alternatives([msg('yellow', 'area'), msg('blue', 'area'), msg('green', 'area')])
    assert english(msg('an X in {areas}', areas=choice)) == 'an X in yellow, blue or green'
    assert de.render(msg('an X in {areas}', areas=choice)) == 'ein X in Gelb, Blau oder Grün'
    assert de.render(join(['a', 'b'], msg(' or '))) == 'a oder b'
    assert de.render(msg('{name}: reroll', name='Ana')) == 'Ana: Neuwurf'  # names stay as they are
    assert Translator('xx').lang == 'en' and languages()['de'] == 'Deutsch' and next(iter(languages())) == 'en'


class Recording(Translator):
    """A German translator that records every text it is asked for."""

    def __init__(self) -> None:
        super().__init__('de')
        self.used: set[str] = set()

    def lookup(self, text: str, context: str | None = None) -> str:
        if text:
            self.used.add(f'{text}|{context}' if context else text)
        return super().lookup(text, context)


def _python_keys() -> set[str]:
    """Every text the Python side shows: a German session of every size played to the end, and more."""
    t = Recording()
    menu_options(t)
    for achievement in ACHIEVEMENTS:
        t(achievement.name)
        t(achievement.description)
    for spec in AGENTS.values():
        t(spec.description)
    for action, names in ACTION_NAMES.items():
        for name in names:
            t(name)
    for action in ACTION_COUNTS:
        for n in (1, 2):
            t.render(msg(ACTION_COUNTS[action][n > 1], n=n))
    for code in ('X:blue', '4:orange', 'fox', 'reroll', 'extra_die', ['X:yellow|blue', '6:purple'], '?:pink'):
        t.render(bonus_message(parse_bonus(code)))
    t('an {n} in {areas}', n=8, areas='orange')  # numbers above six (no bundled sheet has them yet)
    t('an {n} → {field}', n=8, field='blue')
    for rule in ORDER_RULES.values():  # the orders no bundled sheet uses yet
        t(rule)
    for sheet_id in bundled_sheets():
        sheet = load_sheet(sheet_id)
        for seats in (['human'], ['human', 'greedy'], ['random', 'human', 'greedy', 'heuristic']):
            session = HumanSession(GameConfig(seats=seats, seed=3, sheet=sheet_id))
            while not session.done:
                state = session.state(t)
                for legal in session.observation().legal:  # every move's text, not only the one played
                    t.render(move_message(session.game, session.human, legal))
                session.act(len(state['actions']) - 1)
            session.state(t)
            game = session.game
            for seat in range(game.n):
                sheet_svg(sheet, game.areas, game.observe(seat).own, t)
        for die in sheet.dice:
            t(die, 'die')
        for area in sheet.areas:
            t(area.id, 'area')
    sheet = load_sheet('ganz_schoen_clever')
    game = Game(sheet, 2, seed=1, log=True)
    game.start()
    for move in game.legal_actions(0):
        t.render(move_message(game, 0, move))
    from clever.engine.events import Event

    for event in (
        Event('unlock', 0, {'action': 'reroll', 'unlocked': False}),
        Event('lost', 0, {'bonus': 'fox', 'gift': True}),
        Event('lost', 0, {'bonus': 'X:blue', 'gift': False}),
        Event('skip', 0, {'active': True}),
        Event('extra_die', 0, {}),
        Event('reroll', 0, {}),
        Event('return', 0, {'die': 'blue'}),
        Event('track_bonus', 0, {'action': 'reroll', 'bonus': '?:blue'}),
    ):
        t.render(event_message(event, game.areas, ['A', 'B']))
    return t.used


def _analysis_keys() -> set[str]:
    """The analysis' messages, read from its source (every msg() and t() with a literal text)."""
    tree = ast.parse((ROOT / 'clever' / 'play' / 'analysis.py').read_text(encoding='utf-8'))
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) in ('msg', 't') and node.args:
            first = node.args[0]
            context = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and context in (None, 'label'):
                keys.add(first.value if context is None else f'{first.value}|{context}')
    keys |= set(KINDS.values()) | {f'{name}|label' for name in ('best', 'good', 'inaccuracy', 'mistake', 'blunder')}
    keys |= {f'{names[0]}|object' for names in ACTION_NAMES.values()}  # misses {action}
    return keys


def _gui_keys() -> set[str]:
    html = (ROOT / 'clever' / 'play' / 'static' / 'index.html').read_text(encoding='utf-8')
    markup, script = html[: html.index('<script>')], html[html.index('<script>') :]
    keys: set[str] = set()
    call = re.compile(rf"\b(?:t|N)\(\s*(?:[^'\"()]*?\?\s*)?({QUOTED})(?:\s*:\s*({QUOTED}))?")
    for match in call.finditer(script):
        keys |= {ast.literal_eval(g) for g in match.groups() if g}
    keys |= {text.strip() for text in re.findall(r'data-i18n[^>]*>([^<]+)<', markup)}
    for names, rest in re.findall(r'data-i18n-attrs="([^"]+)"([^>]*)>', markup):
        for attribute in names.split(','):
            found = re.search(f'{attribute}="([^"]*)"', rest)
            if found:
                keys.add(found.group(1))
    labels = {'best', 'good', 'inaccuracy', 'mistake', 'blunder'}
    return (keys - labels) | {f'{name}|label' for name in labels}


def test_every_text_has_a_german_translation() -> None:
    keys = _python_keys() | _analysis_keys() | _gui_keys()
    assert len(keys) > 200
    assert sorted(k for k in keys if k not in catalog('de') and k.split('|')[0] not in catalog('de')) == []


def test_the_catalog_has_no_unused_keys() -> None:
    used = _python_keys() | _analysis_keys() | _gui_keys()
    used |= {k.split('|')[0] for k in used}
    unused = sorted(k for k in catalog('de') if not k.startswith('_') and k not in used)
    assert unused == []
