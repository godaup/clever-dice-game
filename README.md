<h1 align="center">clever</h1>

<p align="center">
  <b>How clever is your agent?</b><br>
  A rules-exact engine for a <i>Ganz schön clever</i>-style roll-and-write dice game,
  made for agents and learning: the sibling of <a href="https://github.com/godaup/wonders">wonders</a>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%E2%80%93%203.14-3776ab?logo=python&logoColor=white" alt="Python 3.11–3.14">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
  <img src="https://img.shields.io/badge/code%20style-black-000000" alt="code style: black">
  <img src="https://img.shields.io/badge/types-mypy-2a6db2" alt="type-checked with mypy">
  <img src="https://img.shields.io/badge/status-engine%20playable-yellowgreen" alt="status: engine playable">
</p>

> **Disclaimer.** This is an independent, non-commercial fan project. It is not affiliated with,
> endorsed or sponsored by Schmidt Spiele or Wolfgang Warsch. *Ganz schön clever* and its
> successors are trademarks of their respective owners. No publisher artwork is included, and the
> rules are restated in our own words.

## Status

**The engine plays the base game** for 1–4 players and solo, with every rule from the rulebook,
replayable game records and a random agent. Scripted agents, a benchmark, browser play and a
trained network come next: see the [roadmap](ROADMAP.md).

## Command line

```
clever play -n 2 -s 7                  # one game between random agents: transcript, sheets, scores
clever play -n 1 -q                    # a solo game, only the score table
clever play -n 3 -s 7 -r game.json     # save the game record
clever replay game.json -v             # re-simulate a record and check its result
clever sheet                           # the empty score sheet and the round gifts
```

## Documentation

* [Rules of *Ganz schön clever*](docs/rules/ganz-schoen-clever.md): the specification for the
  engine, including the complete score sheet layout and the rule decisions.
* [The successor games](docs/variants.md): *Doppelt so clever*, *Clever hoch drei*, *Clever 4ever*,
  and what they demand of the engine.
* [Architecture](docs/architecture.md): packages, area kinds, the turn coroutine, records and the
  action space.

## Development

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test,dev]"
make test                        # format, lint (flake8 + mypy), pytest
```

## License

MIT, see [LICENSE](LICENSE).
