"""A dependency-free local web server for :class:`~clever.play.session.HumanSession`.

It serves the single-page UI (``static/index.html``) and a small JSON API:

- ``GET /api/options``: the new-game menu (agents, sheets, player limits, the solo scale, colours)
- ``POST /api/new``: start a game from a :class:`~clever.play.session.GameConfig` dict
  (``{"seats": ["human", "heuristic"], "seed": 7}``)
- ``GET /api/state``: the table from the human's seat (``{"state": null}`` before the first game)
- ``POST /api/act``: ``{"index": i}`` plays the human's i-th legal action
- ``GET /api/record``: the game record as a JSON download (``clever replay`` checks it)
- ``GET /favicon.svg``: the logo

It binds to localhost and hosts one game at a time. Moves are only taken from JSON requests that
name this machine as their host, so another web site cannot play (or start) games through it.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Callable
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import urlparse, urlsplit

from clever.play.session import ConfigError, GameConfig, HumanSession, menu_options

Response = tuple[int, bytes, str, tuple[tuple[str, str], ...]]
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')
NOT_FOUND = 'not found'


@lru_cache(maxsize=None)
def _static(name: str) -> bytes:
    return resources.files('clever.play').joinpath('static', name).read_bytes()


class PlayServer:
    """The one game this server hosts, guarded by a lock."""

    def __init__(self) -> None:
        self.session: HumanSession | None = None
        self.lock = threading.Lock()

    def new_game(self, data: dict[str, Any]) -> dict[str, Any]:
        config = GameConfig.from_dict(data)
        with self.lock:
            self.session = HumanSession(config)
            return self.session.state()

    def state(self) -> dict[str, Any] | None:
        with self.lock:
            return None if self.session is None else self.session.state()

    def act(self, index: int) -> dict[str, Any]:
        with self.lock:
            if self.session is None:
                raise ConfigError('no game in progress')
            self.session.act(index)
            return self.session.state()

    def record(self) -> str | None:
        with self.lock:
            return None if self.session is None else self.session.record().to_json()


def _json(payload: Any, status: int = HTTPStatus.OK) -> Response:
    return status, json.dumps(payload).encode('utf-8'), 'application/json', (('Cache-Control', 'no-store'),)


def _error(message: str, status: int = HTTPStatus.BAD_REQUEST) -> Response:
    return _json({'error': message}, status)


def _record(play: PlayServer) -> Response:
    record = play.record()
    if record is None:
        return _error('no game in progress', HTTPStatus.NOT_FOUND)
    disposition = ('Content-Disposition', 'attachment; filename="clever-game.json"')
    return HTTPStatus.OK, record.encode('utf-8'), 'application/json', (disposition,)


def _index(play: PlayServer) -> Response:
    return HTTPStatus.OK, _static('index.html'), 'text/html; charset=utf-8', (('Cache-Control', 'no-store'),)


GET_ROUTES: dict[str, Callable[[PlayServer], Response]] = {
    '/': _index,
    '/index.html': _index,
    '/favicon.svg': lambda play: (HTTPStatus.OK, _static('logo.svg'), 'image/svg+xml', ()),
    '/api/options': lambda play: _json(menu_options()),
    '/api/state': lambda play: _json({'state': play.state()}),
    '/api/record': _record,
}
POST_ROUTES: dict[str, Callable[[PlayServer, dict[str, Any]], Response]] = {
    '/api/new': lambda play, body: _json({'state': play.new_game(body)}),
    '/api/act': lambda play, body: _json({'state': play.act(int(body.get('index', -1)))}),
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

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        route = GET_ROUTES.get(urlparse(self.path).path)
        self._send(route(self.play) if route else _error(NOT_FOUND, HTTPStatus.NOT_FOUND))

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        route = POST_ROUTES.get(urlparse(self.path).path)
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
            self._send(route(self.play, body))
        except (ConfigError, ValueError, TypeError) as exc:
            self._send(_error(str(exc)))


def make_server(host: str = '127.0.0.1', port: int = 8766) -> ThreadingHTTPServer:
    """Build (but do not start) the server; ``port=0`` picks a free port."""
    handler = type('BoundHandler', (Handler,), {'play': PlayServer()})
    return ThreadingHTTPServer((host, port), handler)


def serve(host: str = '127.0.0.1', port: int = 8766, open_browser: bool = True) -> None:
    """Run the UI until interrupted."""
    httpd = make_server(host, port)
    url = f'http://{host}:{httpd.server_address[1]}/'
    print(f'clever: playing at {url} (Ctrl+C to stop)')
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
