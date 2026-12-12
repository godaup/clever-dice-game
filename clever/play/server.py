"""A dependency-free local web server for :class:`~clever.play.session.HumanSession`.

It serves the single-page UI (``static/index.html``) and a small JSON API. Every view takes a
``?lang=`` query (``en``, ``de``):

- ``GET /api/options``: the new-game menu (agents with their Elo, sheets, player limits, the solo
  scale, colours, languages)
- ``GET /api/locale``: the page's translations for ``lang``
- ``POST /api/new``: start a game from a :class:`~clever.play.session.GameConfig` dict
  (``{"seats": ["human", "heuristic"], "seed": 7}``)
- ``GET /api/state``: the table from the human's seat (``{"state": null}`` before the first game)
- ``POST /api/act``: ``{"index": i}`` plays the human's i-th legal action
- ``POST /api/hint``: the coach's best moves for the open decision (the game then counts as coached)
- ``POST /api/analyse`` / ``GET /api/analysis``: rate the human's moves of the finished game (in the
  background; the report is saved with the game)
- ``GET /api/review``: every decision of the current game with its moves in words;
  ``GET /api/review/frame?step=``: the table at one of them (:mod:`clever.play.review`)
- ``GET /api/record``: the game record as a JSON download (``clever replay`` checks it)
- ``GET /api/games``: the saved games, newest first, and the player's rating history;
  ``POST /api/games/open`` / ``POST /api/games/delete`` with ``{"id": ...}``;
  ``GET /api/games/record?id=``: a saved game's record
- ``GET /api/achievements``: every achievement with the player's progress
- ``GET /favicon.svg``: the logo

It binds to localhost and hosts one game at a time; every game is saved under ``$CLEVER_HOME``
(:mod:`clever.storage`) unless the server runs without a store. Moves are only taken from JSON
requests that name this machine as their host, so another web site cannot play (or start) games
through it.
"""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from collections.abc import Callable
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse, urlsplit

from clever.i18n import DEFAULT, Translator, catalog, languages
from clever.play.achievements import achievements, earned, score
from clever.play.rating import AGENT_ELO, DEFAULT_AGENT_ELO, START, agent_elo, player_history, rated_game
from clever.play.review import Review
from clever.play.session import ConfigError, GameConfig, HumanSession, menu_options
from clever.storage import StorageError, Store

Response = tuple[int, bytes, str, tuple[tuple[str, str], ...]]
Query = dict[str, str]
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')
NOT_FOUND = 'not found'
IDLE: dict[str, Any] = {'status': 'idle'}


@lru_cache(maxsize=None)
def _static(name: str) -> bytes:
    return resources.files('clever.play').joinpath('static', name).read_bytes()


@lru_cache(maxsize=16)
def translator(lang: str) -> Translator:
    """One translator per language (they cache the sheets' drawings)."""
    return Translator(lang)


def _t(query: Query) -> Translator:
    return translator(query.get('lang') or DEFAULT)


def _finished_at(game: dict[str, Any]) -> str:
    return str(game.get('finished_at') or game.get('updated') or '')


class PlayServer:
    """The one game this server hosts, guarded by a lock; ``store`` keeps every game (``None``: none).

    ``policy``, ``samples`` and ``processes`` set how the coach and the analysis rate moves (by default
    the bundled network if PyTorch is installed, 32 sampled rolls, and all but one core up to six).
    """

    def __init__(
        self, store: Store | None = None, policy: str | None = None, samples: int = 32, processes: int | None = None
    ) -> None:
        self.store = store
        self.policy = policy
        self.samples = samples
        self.processes = processes if processes is not None else max(1, min(6, (os.cpu_count() or 2) - 1))
        self.session: HumanSession | None = None
        self.lock = threading.Lock()
        self.analysis: dict[str, Any] = dict(IDLE)  # the move analysis of the current game
        self.advice: tuple[int, list[dict[str, Any]]] | None = None  # the coach's hint for a decision

    # -- the current game ------------------------------------------------------------------
    def options(self, t: Translator) -> dict[str, Any]:
        options = menu_options(t)
        for agent in options['agents']:
            agent['elo'] = agent_elo(agent['id'])
        return {**options, 'languages': languages(), 'saving': self.store is not None}

    def _save(self) -> None:
        """Save the current game (called with the lock held)."""
        if self.store is not None and self.session is not None:
            data = self.session.saved()
            if self.analysis.get('status') == 'done':
                data['analysis'] = self.analysis['report']
            self.store.save_game(data)

    def _start(self, session: HumanSession, analysis: dict[str, Any] | None = None) -> None:
        self.session = session
        self.analysis = {'status': 'done', 'report': analysis} if analysis else dict(IDLE)
        self.advice = None

    def new_game(self, data: dict[str, Any], t: Translator) -> dict[str, Any]:
        config = GameConfig.from_dict(data)
        session = HumanSession(config)
        with self.lock:
            self._start(session)
            self._save()
            return session.state(t)

    def state(self, t: Translator) -> dict[str, Any] | None:
        with self.lock:
            return None if self.session is None else self.session.state(t)

    def act(self, index: int, t: Translator) -> dict[str, Any]:
        with self.lock:
            if self.session is None:
                raise ConfigError('no game in progress')
            self.session.act(index)
            self.advice = None
            self._save()
            return self.session.state(t)

    def record(self) -> str | None:
        with self.lock:
            return None if self.session is None else self.session.record().to_json()

    # -- the coach -------------------------------------------------------------------------
    def hint(self, t: Translator) -> dict[str, Any]:
        """The coach's best moves for the human's open decision (the game counts as coached from now on)."""
        from clever.play.analysis import advise

        with self.lock:
            session = self.session
            if session is None or session.done:
                raise ConfigError('no decision to advise on')
            step = len(session.decisions)
            if self.advice is not None and self.advice[0] == step:
                return self._hint_view(self.advice[1], t)
            game = session.game.fork()
            seat = session.human
        advice = advise(game, seat, self.policy, self.samples, seed=session.seed + step)
        legal = game.legal[seat]
        for entry in advice:
            entry['index'] = legal.index(entry.pop('action'))
        with self.lock:
            if self.session is session and len(session.decisions) == step:
                if self.advice is None or self.advice[0] != step:
                    session.hints += 1
                    self._save()
                self.advice = (step, advice)
        return self._hint_view(advice, t)

    @staticmethod
    def _hint_view(advice: list[dict[str, Any]], t: Translator) -> dict[str, Any]:
        return {'hint': [{**entry, 'text': t.render(entry['text'])} for entry in advice]}

    # -- the move analysis ------------------------------------------------------------------
    def start_analysis(self) -> dict[str, Any]:
        """Rate the human's moves of the finished game in a background thread."""
        with self.lock:
            session = self.session
            if session is None or not session.done:
                raise ConfigError('finish the game first')
            if self.analysis['status'] in ('running', 'done'):
                return {'status': self.analysis['status']}
            self.analysis = {'status': 'running', 'done': 0, 'total': 0}
            record = session.record()
        threading.Thread(target=self._analyse, args=(session, record), daemon=True).start()
        return {'status': 'running'}

    def _analyse(self, session: HumanSession, record: Any) -> None:
        from clever.play.analysis import analyse

        def progress(done: int, total: int) -> None:
            with self.lock:
                if self.session is session:
                    self.analysis.update(done=done, total=total)

        try:
            report = analyse(
                record, session.human, self.policy, self.samples, processes=self.processes, progress=progress
            )
            result: dict[str, Any] = {'status': 'done', 'report': report}
        except Exception as exc:  # pragma: no cover - surfaced to the page
            result = {'status': 'error', 'error': str(exc)}
        with self.lock:
            if self.session is session:  # a new game started meanwhile: drop the stale result
                self.analysis = result
                self._save()

    def analysis_state(self, t: Translator) -> dict[str, Any]:
        from clever.play.analysis import localize

        with self.lock:
            state = dict(self.analysis)
        if state.get('status') == 'done':
            state['report'] = localize(state['report'], t)
        return state

    # -- the review -------------------------------------------------------------------------
    def _review(self, t: Translator) -> Review:
        with self.lock:
            session = self.session
            if session is None:
                raise ConfigError('no game to review')
            return Review(session.record(), session.display_names(t), session.config.seats, session.human)

    def review(self, t: Translator) -> dict[str, Any]:
        """Every decision of the current game with its moves (see :class:`~clever.play.review.Review`)."""
        return self._review(t).timeline(t)

    def review_frame(self, step: str, t: Translator) -> dict[str, Any]:
        """The table at decision ``step`` of the current game."""
        return self._review(t).frame(int(step), t)

    # -- saved games -----------------------------------------------------------------------
    def _store(self) -> Store:
        if self.store is None:
            raise ConfigError('games are not saved (the server runs without saving)')
        return self.store

    def _saved(self) -> list[dict[str, Any]]:
        return self.store.list_games() if self.store is not None else []

    @staticmethod
    def _history(saved: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Any]]:
        """The finished games in the order they ended, and the human's rating after each rated one."""
        finished = sorted((g for g in saved if g.get('finished')), key=_finished_at)
        rated = [r for r in (rated_game(g) for g in finished) if r is not None]
        return finished, player_history(rated)

    def games(self, t: Translator) -> dict[str, Any]:
        """The saved games, newest first, and the human's rating history over the rated ones."""
        saved = self._saved()
        finished, history = self._history(saved)
        points = {p.id: p for p in history}
        by_id = {g['id']: g for g in finished}
        with self.lock:
            current = self.session.id if self.session is not None else None
        games = []
        for game in reversed(saved):
            entry = {
                **game,
                'current': game['id'] == current,
                'players': [
                    {
                        **p,
                        'name': t('You') if p['agent'] == 'human' else p['name'],
                        'elo': None if p['agent'] == 'human' else agent_elo(p['agent']),
                    }
                    for p in game['players']
                ],
                'achievements': earned(game),
            }
            point = points.get(game['id'])
            if point is not None:
                entry['rating'] = {'before': round(point.before), 'after': round(point.after)}
            games.append(entry)
        return {
            'saving': self.store is not None,
            'games': games,
            'rating': {
                'start': START,
                'current': round(history[-1].after) if history else START,
                'games': len(history),
                'history': [
                    {
                        'id': p.id,
                        'rating': round(p.after, 1),
                        'at': _finished_at(by_id[p.id]),
                        'rank': by_id[p.id]['result']['ranks'][by_id[p.id]['human']],
                        'players': len(by_id[p.id]['players']),
                    }
                    for p in history
                ],
                'agents': dict(AGENT_ELO),
                'default_agent': DEFAULT_AGENT_ELO,
            },
        }

    def open_game(self, game_id: str, t: Translator) -> dict[str, Any]:
        """Make a saved game the current one: an unfinished game goes on, a finished one shows its result."""
        saved = self._store().load_game(game_id)
        session = HumanSession.restore(saved)
        with self.lock:
            self._start(session, saved.get('analysis'))
            return session.state(t)

    def delete_game(self, game_id: str) -> dict[str, Any]:
        with self.lock:
            self._store().delete_game(game_id)
            if self.session is not None and self.session.id == game_id:
                self.session = None
                self.analysis = dict(IDLE)
                self.advice = None
        return {'deleted': game_id}

    def saved_record(self, game_id: str) -> str:
        record = self._store().load_game(game_id).get('record')
        if record is None:
            raise StorageError(f'saved game {game_id!r} has no record')
        return json.dumps(record, ensure_ascii=False)

    def achievements(self, t: Translator) -> dict[str, Any]:
        """Every achievement (translated) with its progress over the finished games."""
        finished, history = self._history(self._saved())
        entries = achievements(finished, {p.id: p.after for p in history})
        for entry in entries:
            entry['name'] = t(entry['name'])
            entry['description'] = t(entry['description'])
        return {'achievements': entries, 'score': score(entries), 'games': len(finished)}


def _json(payload: Any, status: int = HTTPStatus.OK) -> Response:
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    return status, body, 'application/json; charset=utf-8', (('Cache-Control', 'no-store'),)


def _error(message: str, status: int = HTTPStatus.BAD_REQUEST) -> Response:
    return _json({'error': message}, status)


def _download(text: str | None, filename: str) -> Response:
    if text is None:
        return _error('no game in progress', HTTPStatus.NOT_FOUND)
    disposition = ('Content-Disposition', f'attachment; filename="{filename}"')
    return HTTPStatus.OK, text.encode('utf-8'), 'application/json; charset=utf-8', (disposition,)


def _saved_record(play: PlayServer, game_id: str) -> Response:
    try:
        return _download(play.saved_record(game_id), f'clever-{game_id}.json')
    except (StorageError, ConfigError) as exc:
        return _error(str(exc), HTTPStatus.NOT_FOUND)


def _index(play: PlayServer, query: Query) -> Response:
    return HTTPStatus.OK, _static('index.html'), 'text/html; charset=utf-8', (('Cache-Control', 'no-store'),)


GET_ROUTES: dict[str, Callable[[PlayServer, Query], Response]] = {
    '/': _index,
    '/index.html': _index,
    '/favicon.svg': lambda play, q: (HTTPStatus.OK, _static('logo.svg'), 'image/svg+xml', ()),
    '/api/options': lambda play, q: _json(play.options(_t(q))),
    '/api/locale': lambda play, q: _json(catalog(_t(q).lang)),
    '/api/state': lambda play, q: _json({'state': play.state(_t(q))}),
    '/api/record': lambda play, q: _download(play.record(), 'clever-game.json'),
    '/api/analysis': lambda play, q: _json(play.analysis_state(_t(q))),
    '/api/review': lambda play, q: _json(play.review(_t(q))),
    '/api/review/frame': lambda play, q: _json(play.review_frame(q.get('step', ''), _t(q))),
    '/api/games': lambda play, q: _json(play.games(_t(q))),
    '/api/games/record': lambda play, q: _saved_record(play, q.get('id', '')),
    '/api/achievements': lambda play, q: _json(play.achievements(_t(q))),
}
# POST routes get the JSON body and the query string (for ``lang``).
POST_ROUTES: dict[str, Callable[[PlayServer, dict[str, Any], Query], Response]] = {
    '/api/new': lambda play, body, q: _json({'state': play.new_game(body, _t(q))}),
    '/api/act': lambda play, body, q: _json({'state': play.act(int(body.get('index', -1)), _t(q))}),
    '/api/hint': lambda play, body, q: _json(play.hint(_t(q))),
    '/api/analyse': lambda play, body, q: _json(play.start_analysis()),
    '/api/games/open': lambda play, body, q: _json({'state': play.open_game(str(body.get('id', '')), _t(q))}),
    '/api/games/delete': lambda play, body, q: _json(play.delete_game(str(body.get('id', '')))),
}


class Handler(BaseHTTPRequestHandler):
    """Routes requests to the :class:`PlayServer` set as ``play`` (see :func:`make_server`)."""

    server_version = 'clever-play'
    play: PlayServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet by default
        pass

    def _send(self, response: Response) -> None:
        status, body, content_type, extra = response
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _local(self) -> bool:
        """Whether the request names this machine (a page on another site cannot rebind to it)."""
        try:
            return urlsplit('//' + (self.headers.get('Host') or '')).hostname in LOCAL_HOSTS
        except ValueError:
            return False

    def _route(self) -> tuple[str, Query]:
        url = urlparse(self.path)
        return url.path, {k: v[0] for k, v in parse_qs(url.query).items()}

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path, query = self._route()
        route = GET_ROUTES.get(path)
        if route is None:
            self._send(_error(NOT_FOUND, HTTPStatus.NOT_FOUND))
            return
        try:
            self._send(route(self.play, query))
        except (ConfigError, StorageError, ValueError) as exc:
            self._send(_error(str(exc)))

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        path, query = self._route()
        route = POST_ROUTES.get(path)
        if route is None:
            self._send(_error(NOT_FOUND, HTTPStatus.NOT_FOUND))
            return
        # A JSON content type needs a CORS preflight, which this server never grants: no cross-site moves.
        if not self._local() or not (self.headers.get('Content-Type') or '').startswith('application/json'):
            self._send(_error('only local JSON requests may play', HTTPStatus.FORBIDDEN))
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(body, dict):
                raise ConfigError('expected a JSON object')
            self._send(route(self.play, body, query))
        except (ConfigError, StorageError, ValueError, TypeError) as exc:
            self._send(_error(str(exc)))


def make_server(
    host: str = '127.0.0.1', port: int = 8766, store: Store | None = None, **settings: Any
) -> ThreadingHTTPServer:
    """Build (but do not start) the server; ``port=0`` picks a free port, ``store=None`` saves nothing.

    ``settings`` go to :class:`PlayServer` (the coach's and the analysis' policy, samples, processes).
    """
    handler = type('BoundHandler', (Handler,), {'play': PlayServer(store, **settings)})
    return ThreadingHTTPServer((host, port), handler)


def serve(host: str = '127.0.0.1', port: int = 8766, open_browser: bool = True, save: bool = True) -> None:
    """Run the UI until interrupted; games are saved under ``$CLEVER_HOME`` unless ``save`` is off."""
    store = Store() if save else None
    httpd = make_server(host, port, store)
    url = f'http://{host}:{httpd.server_address[1]}/'
    print(f'clever: playing at {url} (Ctrl+C to stop)')
    if store is not None:
        print(f'clever: games are saved in {store.games_dir}')
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
