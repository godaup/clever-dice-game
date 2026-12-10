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
  <img src="https://img.shields.io/badge/status-playable%20in%20the%20browser-yellowgreen" alt="status: playable in the browser">
</p>

> **Disclaimer.** This is an independent, non-commercial fan project. It is not affiliated with,
> endorsed or sponsored by Schmidt Spiele or Wolfgang Warsch. *Ganz schön clever* and its
> successors are trademarks of their respective owners. No publisher artwork is included, and the
> rules are restated in our own words.

## Status

**The base game is playable in the browser**, solo or at a table of up to four with agents, up to
a **trained network** that averages 258 points solo and wins 89% of two-player games against the
best scripted agent. The engine has every rule from the rulebook, replayable game records, and
copies of any position for search (`Game.fork`); a benchmark, training environments and the
training pipeline are in place. Analysis of your moves, ratings and German come next: see the
[roadmap](ROADMAP.md).

## Play in the browser

```
clever gui                             # opens http://127.0.0.1:8766/
```

Play solo and see where your score lands on the rulebook's scale, or take a seat at a table of two
to four against any of the agents. Choose a die, then one of the highlighted fields; the moves of the
other players and every bonus chain are replayed step by step. The record of each game can be
downloaded and checked with `clever replay`. The sheet is drawn from the sheet data; no publisher
artwork is used.

<p align="center"><img src="docs/images/game.png" alt="A three-player game in the browser: your sheet with the legal fields for a bonus highlighted, the dice and the platter, and the sheets of heuristic and lookahead" width="900"></p>

## Command line

```
clever gui                             # play in the browser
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
| `neural` | the bundled network's most likely move (needs PyTorch) |
| `neural-search` | the network, plus expectimax over the next roll with rollouts to the end of the game |

Solo scores, 500 games each on the same dice (`clever bench --solo -g 500`, December 2026); the
rulebook rates a solo game from below 140 up to above 280 in steps of 20:

| Agent           | Mean (95%)  | 10th–90th percentile | Median | ≥ 160 | ≥ 200 | ≥ 240 | ≥ 280 |
|-----------------|-------------|----------------------|--------|-------|-------|-------|-------|
| `neural-search` | 260.5 ± 2.3 | 233–286              | 266    | 99%   | 97%   | 86%   | 21%   |
| `neural`        | 257.7 ± 2.3 | 233–285              | 262    | 98%   | 97%   | 83%   | 16%   |
| `lookahead`     | 207.5 ± 2.3 | 173–242              | 209    | 95%   | 64%   | 12%   | 0     |
| `heuristic`     | 197.3 ± 2.8 | 153–237              | 199    | 86%   | 50%   | 8%    | 0.4%  |
| `track`         | 108.5 ± 1.6 | 85–134               | 108    | 0.6%  | 0     | 0     | 0     |
| `grid`          | 106.1 ± 1.5 | 85–129               | 105    | 0.2%  | 0     | 0     | 0     |
| `greedy`        | 105.8 ± 1.3 | 88–127               | 105    | 0.2%  | 0     | 0     | 0     |
| `fox`           | 105.7 ± 1.2 | 88–126               | 105    | 0.2%  | 0     | 0     | 0     |
| `random`        | 75.3 ± 1.8  | 51–104               | 74     | 0     | 0     | 0     | 0     |

At the table, `heuristic` wins every one of 400 two-player games against `greedy`, and `lookahead`
wins 62.5% (95% interval 56–69%) of 200 against `heuristic`. The network wins 89.2% (86–92%) of 400
two-player games against `lookahead`, 85.0% of 300 three-player games against two of them and 80.1%
of 400 four-player games against three (fair shares: 50%, 33%, 25%).

## The trained network

```
pip install -e ".[ml]"                 # PyTorch and NumPy
clever play -a neural -n 1 -q          # a solo game of the bundled network
clever bench -a neural,lookahead -g 200 -p 8
```

With PyTorch installed, the browser offers `neural` and `neural-search` as opponents too. The
network is an MLP (3 × 512) over the environments' encoding with a policy and a value head, cloned
from `lookahead` and then trained with PPO, solo and at tables of up to four against itself; the
recipe, its cost (about 70 minutes on a desktop with one GPU) and what did not work are in
[docs/training.md](docs/training.md). Train your own and play or benchmark it as
`neural:<checkpoint.pt>`:

```
clever train collect -n 6000 -t lookahead -p 12 -o data.pt      # record a teacher's decisions
clever train imitate data.pt --epochs 20 -o clone.pt             # clone them
clever train ppo --init clone.pt --tables 1 -n 300 -o solo.pt    # improve it with PPO
clever train ppo --init solo.pt --tables 1,2,3,4 --opponents heuristic --league --snapshot-every 50 -o table.pt
clever bench -a neural:table.pt,neural --solo -g 500 -p 8
```

## Training environments

Gym- and PettingZoo-style environments with a fixed action space (395 actions) and legal-action
masks, without any dependency beyond the core package:

```python
import random
from clever.env import SoloEnv, SingleAgentEnv

env = SoloEnv()                                # reward: the final score (or reward='dense')
obs, info = env.reset(seed=1)                  # {'observation': 529 floats, 'action_mask': 395 flags}
done = False
while not done:
    action = random.choice([i for i, ok in enumerate(obs['action_mask']) if ok])
    obs, reward, done, truncated, info = env.step(action)
print(info['scores'], info['record'].digest())

table = SingleAgentEnv(['heuristic', 'greedy'], reward='margin')   # one learner against agents
```

`CleverEnv` is the parallel multi-agent version (the passive picks are simultaneous), and
`SyncVectorEnv` / `SubprocVectorEnv` step many games at once: about 26,500 solo steps per second
per core.

## Documentation

* [Rules of *Ganz schön clever*](docs/rules/ganz-schoen-clever.md): the specification for the
  engine, including the complete score sheet layout and the rule decisions.
* [The successor games](docs/variants.md): *Doppelt so clever*, *Clever hoch drei*, *Clever 4ever*,
  and what they demand of the engine.
* [Architecture](docs/architecture.md): packages, area kinds, the turn coroutine and its events,
  positions and forks, the agents and the benchmark, records, browser play, the training
  environments and the learned agent.
* [Training the bundled network](docs/training.md): the recipe step by step, with its results.

## Development

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test,dev]"      # add ml for the network and its tests (tests/test_ml.py)
make test                        # format, lint (flake8 + mypy), pytest
```

## License

MIT, see [LICENSE](LICENSE).
