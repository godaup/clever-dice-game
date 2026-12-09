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
replayable game records, and copies of any position for search (`Game.fork`). Agents from random to
a searching `lookahead` and a benchmark are in place; browser play, learning environments and a
trained network come next: see the [roadmap](ROADMAP.md).

## Command line

```
clever play -n 2 -s 7                  # one game between random agents: transcript, sheets, scores
clever play -n 1 -q                    # a solo game, only the score table
clever play -n 3 -s 7 -r game.json     # save the game record
clever replay game.json -v             # re-simulate a record and check its result
clever sheet                           # the empty score sheet and the round gifts
clever agents                          # the built-in agents
clever play -a heuristic,greedy -s 3   # one game between two agents
clever bench -a lookahead,heuristic -g 200 -p 8      # win rates at one table (seats rotate)
clever bench -a heuristic,greedy --solo -g 500 -p 8  # solo scores on the same dice
```

## Agents

| Agent       | Plays |
|-------------|-------|
| `random`    | any legal move |
| `greedy`    | the most points now; `grid`, `track` and `fox` weigh yellow/blue, green/purple or foxes higher |
| `heuristic` | the projected final score of its sheet, the dice a pick leaves for the turn, sampled rerolls |
| `lookahead` | the heuristic, plus expectimax over the next roll on copies of the game |

Solo scores, 500 games each on the same dice (`clever bench --solo -g 500`, December 2026); the
rulebook rates a solo game from below 140 up to above 280 in steps of 20:

| Agent       | Mean (95%)  | 10th–90th percentile | Median | ≥ 160 | ≥ 200 | ≥ 240 |
|-------------|-------------|----------------------|--------|-------|-------|-------|
| `lookahead` | 207.5 ± 2.3 | 173–242              | 209    | 95%   | 64%   | 12%   |
| `heuristic` | 197.3 ± 2.8 | 153–237              | 199    | 86%   | 50%   | 8%    |
| `track`     | 108.5 ± 1.6 | 85–134               | 108    | 0.6%  | 0     | 0     |
| `grid`      | 106.1 ± 1.5 | 85–129               | 105    | 0.2%  | 0     | 0     |
| `greedy`    | 105.8 ± 1.3 | 88–127               | 105    | 0.2%  | 0     | 0     |
| `fox`       | 105.7 ± 1.2 | 88–126               | 105    | 0.2%  | 0     | 0     |
| `random`    | 75.3 ± 1.8  | 51–104               | 74     | 0     | 0     | 0     |

At the table, `heuristic` wins every one of 400 two-player games against `greedy`, and `lookahead`
wins 62.5% (95% interval 56–69%) of 200 against `heuristic`.

## Documentation

* [Rules of *Ganz schön clever*](docs/rules/ganz-schoen-clever.md): the specification for the
  engine, including the complete score sheet layout and the rule decisions.
* [The successor games](docs/variants.md): *Doppelt so clever*, *Clever hoch drei*, *Clever 4ever*,
  and what they demand of the engine.
* [Architecture](docs/architecture.md): packages, area kinds, the turn coroutine, positions and
  forks, the agents and the benchmark, records and the action space.

## Development

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test,dev]"
make test                        # format, lint (flake8 + mypy), pytest
```

## License

MIT, see [LICENSE](LICENSE).
