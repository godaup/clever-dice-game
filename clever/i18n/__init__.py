"""Translations of everything a player reads: the page, the sheets, achievements and the move analysis.

A language is a flat catalog that maps the **English text** to its translation
(``clever/i18n/<lang>.json``; ``"_language"`` holds the language's own name, ``"_decimal"`` its
decimal separator). Anything missing falls back to English, so a partial translation works.

* Templates use :meth:`str.format` fields: ``"{n} left": "{n} übrig"``. Numbers are formatted with
  the language's decimal separator.
* A key may carry a context after ``|`` when one English word needs two translations (``"yellow|area"``
  the area, ``"yellow|die"`` the die); lookups fall back to the bare word.
* Text built from parts is passed around as a :data:`Message`, ``{'text': template, 'args': {...}}``,
  whose args may be messages (or lists of them, joined with ``", "``; ``{'join': ' + ', 'items': [...]}``
  picks the separator), so it can be stored in English (a saved analysis) and shown later in any
  language (:meth:`Translator.render`). Plain string args (player names) are never translated.

This module imports nothing from the rest of the package, so every layer may use it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources
from typing import Any

DEFAULT = 'en'
Message = dict[str, Any]


def msg(text: str, context: str | None = None, **args: Any) -> Message:
    """A translatable message: ``text`` is the English template, ``args`` fill its fields."""
    out: Message = {'text': text, 'args': args}
    if context:
        out['context'] = context
    return out


def join(items: Sequence[Any], separator: Any = ', ') -> Message:
    """Messages (or plain text) joined with ``separator`` (text or a message) once rendered."""
    return {'join': separator, 'items': list(items)}


def alternatives(items: Sequence[Any]) -> Any:
    """``a``, ``a or b``, ``a, b or c``: the items as alternatives."""
    if len(items) == 1:
        return items[0]
    return msg('{rest} or {last}', rest=join(items[:-1]), last=items[-1])


@lru_cache(maxsize=None)
def catalog(lang: str) -> dict[str, str]:
    """The bundled catalog of ``lang`` (empty for English and unknown languages)."""
    path = resources.files('clever.i18n').joinpath(f'{lang}.json')
    if lang == DEFAULT or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    return {str(k): str(v) for k, v in data.items()}


@lru_cache(maxsize=None)
def languages() -> dict[str, str]:
    """The available languages, ``{code: own name}``, English first."""
    codes = sorted(p.name[:-5] for p in resources.files('clever.i18n').iterdir() if p.name.endswith('.json'))
    return {DEFAULT: 'English', **{code: catalog(code).get('_language', code) for code in codes}}


class _Number:
    """A number that formats with the language's decimal separator."""

    def __init__(self, value: float, decimal: str) -> None:
        self.value, self.decimal = value, decimal

    def __format__(self, spec: str) -> str:
        text = format(self.value, spec)
        return text.replace('.', self.decimal) if self.decimal != '.' else text


class Translator:
    """Translate English text into one language (English itself is the identity).

    Args:
        lang: the language code; unknown languages translate nothing.
        missing: collects the keys that had no translation (for tests and translators).
    """

    def __init__(self, lang: str = DEFAULT, missing: set[str] | None = None) -> None:
        self.lang = lang if lang in languages() else DEFAULT
        self.missing = missing
        self.strings = catalog(self.lang)

    def lookup(self, text: str, context: str | None = None) -> str:
        """The translation of ``text`` (in ``context``, if given), or ``text`` itself."""
        strings = self.strings
        if context and f'{text}|{context}' in strings:
            return strings[f'{text}|{context}']
        if text in strings:
            return strings[text]
        if self.missing is not None and text:
            self.missing.add(f'{text}|{context}' if context else text)
        return text

    def __call__(self, text: str, context: str | None = None, **args: Any) -> str:
        """Translate ``text`` and fill its fields; numbers get the language's decimal separator."""
        template = self.lookup(text, context)
        if not args:
            return template
        decimal = self.strings.get('_decimal', '.')
        values = {
            k: _Number(v, decimal) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
            for k, v in args.items()
        }
        return template.format(**values)

    def render(self, message: Any) -> Any:
        """A :data:`Message` as text; anything else unchanged.

        A list of messages is joined with ``", "``, ``{'join': sep, 'items': [...]}`` with ``sep`` (itself
        text or a message).
        """
        if isinstance(message, list):
            return ', '.join(str(self.render(m)) for m in message)
        if isinstance(message, dict) and 'join' in message:
            return str(self.render(message['join'])).join(str(self.render(m)) for m in message['items'])
        if isinstance(message, dict) and 'text' in message:
            args = {k: self.render(v) for k, v in message.get('args', {}).items()}
            return self(message['text'], message.get('context'), **args)
        return message

    def area(self, area: str) -> str:
        """An area's (or a die's) colour name, as printed on the sheet: ``Yellow``."""
        name = self.lookup(area, 'area')
        return name[:1].upper() + name[1:]


ENGLISH = Translator(DEFAULT)


def english(message: Any) -> str:
    """A :data:`Message` rendered in English."""
    return str(ENGLISH.render(message))


__all__ = [
    'DEFAULT',
    'ENGLISH',
    'Message',
    'Translator',
    'alternatives',
    'catalog',
    'english',
    'join',
    'languages',
    'msg',
]
