# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`clever` is a Python implementation of a *Ganz schön clever*-style roll-and-write dice game,
**optimized for agents and Deep Learning** (clean, machine-consumable state and action interfaces).
It is the sibling of the `wonders` project (`../wonders`, a 7 Wonders-style engine) and follows its
tooling, layering and conventions; when in doubt, look at how `wonders` does it.

**Status:** phases 1–7 of `ROADMAP.md` are done: the base game engine for 1–4 players and
solo, records and replay, positions and forks, the agents (random, greedy and archetypes,
heuristic, lookahead), the benchmark, the CLI, play in the browser (`clever gui`), the training
environments, the learned agent (`clever.ml`, the bundled network `neural` and `neural-search`),
the full play experience (move analysis and coach, saved games, Elo, achievements, German), and the
later mechanics as building blocks with two original sheets (`mosaik`, `zickzack`). The published
successor games' sheets are **not** transcribed (their layouts and names); new mechanics are general
and shown on sheets of our own.
The specification lives in `docs/`:

* `docs/rules/ganz-schoen-clever.md`: the rules and the complete score sheet layout (the source
  of truth for the engine; its *Rule decisions* settle what the rulebook leaves open).
* `docs/rules/mechanics.md`: the later mechanics (area kinds and parameters, `?` bonuses, track-end
  bonuses, returns) with their rule decisions; `docs/rules/mosaik.md`, `docs/rules/zickzack.md`: the
  original sheets.
* `docs/variants.md`: notes on the successor games and what they require of the core.
* `docs/architecture.md`: the design as built (and what is still planned).
* `ROADMAP.md`: the order of work.

## Tooling & Commands

Plain **virtual environment + pip** (PEP 621 metadata in `pyproject.toml`, setuptools):

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test,dev]"
```

The `makefile` is the task runner (activate the venv first):

- `make test`: `format`, `lint`, then `unittest` (the full local gate)
- `make format`: `isort` + `black` (line length **120**)
- `make lint`: `flake8` + `mypy` (both must pass)
- `make unittest`: `pytest`
- `make coverage`: pytest with branch coverage

`tox` mirrors CI (py311–py314 plus format-check, lint, build). CI installs the package (not
editable), so an untracked file fails there: check `git status` for new files. JSON sheet data,
the translation catalogs, the page's static files and the bundled network must be listed under
`[tool.setuptools.package-data]`. The `ml` CI job runs `tests/test_ml.py` on CPU-only torch; the
main matrix skips it.

The console entry point `clever` maps to `clever.cli:main`, a Click group: `clever play` (one game
between agents, transcript + sheets + scores, `-r` saves the record), `clever replay <record.json>`,
`clever analyse <record.json>` (rate a seat's moves), `clever sheet`, `clever agents`, `clever bench`
(`--solo`, `-p` processes), `clever gui` (the browser page on 127.0.0.1:8766; games saved under
`$CLEVER_HOME`, default `~/.clever`, unless `--no-save`), `clever train collect | imitate | ppo` (needs
PyTorch: the `[ml]` extra).
Agents are named by registry name or `neural:<checkpoint.pt>` / `neural-search:<checkpoint.pt>`
(`resolve_agent`). Training runs belong in `runs/` (ignored); `docs/training.md` is the recipe of the
bundled network.

## Architecture (details in docs/architecture.md)

- `clever/sheets/`: `spec.py` parses `data/<id>.json` into a frozen `Sheet` (dice, wild die, rounds,
  gifts, action tracks with optional last-slot bonuses, `Rules` flags, `AreaSpec`s) and validates
  cross-references. Bonuses are strings in the JSON (`"fox"`, `"reroll"`, `"X:blue"`, `"4:orange"`,
  `"?:pink"`, `"X:yellow|blue|green"`, a list = choice); in area parameters every value under a key
  `bonus` or `*bonuses` is parsed as a bonus. **Content is data:** a new sheet is a JSON file.
- `clever/areas/`: area kinds with uniform hooks (`accepts`, `die_value`, `entries(state, value)`,
  `apply(state, field, value) -> bonuses`, `score`, `render`, `field_message`, `layout`: how it is
  printed, as `Slot`s on a cell grid, for the SVG, and `features` / `feature_size`: its state for a
  network), registered in `AREA_KINDS` (`grid`, `track`, `chain`, `regions`).
  Areas hold no player state; a player's area state is a `list[int]` (`EMPTY` 0, `CROSS` -1, `STRUCK`
  -2 a lost field, `CIRCLE` -3 a first mark, else the number). `keeps_value` / `value_range`: whether
  a `?` bonus must name its number. **The engine and the renderer never type-switch on a kind**: a
  new mechanic is a new kind or a new parameter, whose default keeps the first game's behaviour.
- `clever/engine/`: `Game.steps()` is **the single source of truth for turn order**: a coroutine
  yielding `DecisionPoint(kind, seats)` (`ACTIVE_PICK`, `PASSIVE_PICK` simultaneous, `EXTRA_DIE`,
  `BONUS`, `RETURN` before the second and third roll) and receiving `{seat: Action}`; `drive(game, policy)` runs it, or `Game.start()` /
  `Game.step(actions)`. Decisions with a single legal action are taken automatically and are not
  yielded or recorded. Bonuses resolve through a queue with chaining (`_resolve`). A snapshot is taken
  at every turn start; `Game.position()` (immutable, picklable) and `Position.fork()` / `Game.fork()`
  rebuild a live game at any decision by replaying the turn so far. `pick_actions` / `placements`
  are the legality rules, public so agents use the same. `dice.py`: a roll returns dice in landing
  order (solo tie-break); `RandomDice(seed)` / `ScriptedDice(rolls)` / `ContinuedDice`. `record.py`:
  `GameRecord` stores every roll and decision; `replay()` uses no RNG and checks the totals.
  `observation.py`: full public state, own sheet first, the bonus being placed, the turn part; the
  `Position` only on request (`Agent.needs_position`). `events.py`: with `log=True` a game keeps
  structured `Event`s (rolls, entries, foxes, ...) in resolution order; `Game.log` is their text.
- `clever/agents/`: `Agent.decide(observation) -> Action`; `registry.py`: `AGENTS` of picklable
  `AgentSpec`s (`sheets`: the sheets an agent is made for, `plays(sheet_id)`; `grid`, `track` and the
  networks only play the first sheet); `random`, `greedy` and archetypes (`baselines.py`), `heuristic` (`value.py`: the
  projected final score with tunable `Weights`, and the `Clock`), `lookahead` (expectimax over the
  next roll on forks); `valued.py` tries moves on a copied `PlayerState`; `bench.py`: `run_bench`
  (table, seat rotation, Wilson intervals) and `run_solo` (same seeds, paired differences).
- `clever/env/`: `ActionSpace` (fixed per variant: 6 dice × 56 fields picks, 56 places, reroll / skip /
  stop = 395; sheets with `?` bonuses or returns append valued places and returns; `mask`, `to_action`
  returning the engine's interned actions), `FlatEncoder` (`flat-v1`, 529 floats: a global block,
  then per seat from the observer on, padded to 4 seats; its decision kinds are pinned to the first
  four, `RETURN` encodes as the active pick; reads the `Game`, not an `Observation`), `CleverEnv` (parallel, PettingZoo-style), `SingleAgentEnv`,
  `SoloEnv`, rewards `score` / `margin` / `win` / `dense`; `vector.py`: `SyncVectorEnv` /
  `SubprocVectorEnv` (auto-reset, per-env seeds, `compact` arrays), `SingleAgentEnvFactory`.
  `clever/_mp.py`: the start method (forkserver once torch is loaded) and single-threaded workers.
- `clever/i18n/`: imports nothing from the package. Text built from parts is a **message**
  (`msg(template, context, **args)`, `join`, `alternatives`), rendered by a `Translator(lang)` at the
  end; `de.json` maps the English template (`"text|context"` where one word needs two translations)
  to German, missing keys stay English.
- `clever/play/`: `session.py` (`HumanSession`: agents play until the human decides; `state(t)` is the
  page's JSON view, events since the human's last move included; `record()`; `saved()` / `restore()`),
  `words.py` (moves, bonuses, events as messages), `svg.py` (sheets drawn from the areas' layouts,
  fields tagged `data-area` / `data-field`), `analysis.py` (`rate`: candidates played out on forks
  over `KeyedDice`, common rolls keyed by their place in the game; `analyse` a record, `advise` the
  coach), `review.py` (`Review`: the table at every recorded decision, replayed from the record; the
  analysis' `decision` is its step), `rating.py` (`AGENT_ELO`, fitted with `python -m clever.play.rating`), `achievements.py`,
  `server.py` (stdlib, one game, moves only from local JSON requests, `?lang=` on every route),
  `static/index.html` (vanilla JS, no build step). `clever/storage.py`: one JSON file per game under
  `$CLEVER_HOME/games/`; ratings and achievements are derived from the saved games, never stored.
- `clever/render.py`: text sheets and score tables (CLI).
- `clever/ml/` (the only package importing torch; the registry names its agents by import path,
  `AgentSpec(..., 'clever.ml.agent:NeuralAgent', requires=('torch',))`, built lazily): `model.py`
  (`PolicyValueNet`, checkpoints with the variant and `ActionSpace.meta()`, `check_fit`,
  `VALUE_SCALE`), `agent.py` (`NeuralAgent`, encodes with `FlatEncoder.encode_observation`),
  `imitation.py` (`collect`, `Dataset`, `train_imitation`), `ppo.py` (`PPOConfig`, `train_ppo`:
  tables of 1-4, opponent pool, league), `search.py` (`SearchAgent`: expectimax over the next roll,
  rollouts to the end, a paired test before overriding the policy), `pretrained/clever-v1.pt`.

Import direction is one-way: sheets → areas → engine → agents → env; `play` and `ml` sit on top.

Invariants to keep:
- Games are bit-identical from a seed (`tests/test_record.py` pins golden digests; update them only
  for deliberate rule or agent changes). Every rule change needs the rules doc and a test.
- **Caches** (`docs/architecture.md`, *Speed and caches*): a player's score, observation `SheetView`,
  snapshot and encoder block (`encoded`) are cached by `PlayerState.version`, which only
  `PlayerState.enter / add_fox / unlock / spend / restore` bump. Never change `areas`, `foxes`, `earned`
  or `used` directly (tests may, before anything was scored, observed or encoded). Cached views are
  shared, so they stay read-only (tuples, mapping proxies). A change to the encoding is a new encoder
  name (checkpoints name theirs), never an edit of `flat-v1`; `encode` and `encode_observation` must
  give the same vector (`tests/test_env.py`). A change to a sheet's fields or the action space makes
  `check_fit` refuse the bundled network: retrain it (`docs/training.md`) and keep its metadata free
  of local paths.
- Everything a player reads is translated (`tests/test_i18n.py` fails on a German text missing or
  unused): build text as messages (`msg`), never format English and translate afterwards; add new
  texts to `clever/i18n/de.json`; the page's texts go through `t()`. Changing `AGENT_ELO`, achievement
  thresholds or the saved-game format affects players' existing saves (`storage.SCHEMA`).
- `CompiledSheet` (areas, die routes, interned actions) is cached per sheet **object**
  (`compile_sheet`), because `Sheet` equality ignores area parameters.
- **Forks** (`tests/test_fork.py`): everything a turn needs to resume must be in the `Snapshot`
  (`_checkpoint` / `_restore`); new game state that lives across decisions goes there too, or forks
  drift. Agent changes that alter their games are deliberate: re-tune or re-benchmark, and update the
  README's solo table.
- **More sheets** (`tests/test_mechanics.py`): a new mechanic's defaults must leave the first game
  bit-identical, its 395 actions and its `flat-v1` vectors unchanged (new decision kinds are not
  added to the encoder's `DECISIONS`). Bundled sheets are original designs; changing one is
  deliberate: re-benchmark it (`clever bench --sheet <id> --solo`) and update its rules doc. Ratings
  and achievements only count the first sheet's games.
- Never mutate a game's state outside the coroutine except in tests.

## Conventions

- `black` and `isort` are authoritative (line length 120, `skip-string-normalization`).
  Google-style docstrings; flake8 requires module docstrings (D100) and ignores `E203, E266, W503`.
- Type annotations everywhere; mypy runs over `clever` and `tests`.
- Python **3.11+**.
- Every rule gets a test, starting with the rulebook's own examples. Games must be deterministic
  from a seed.
- Rules are restated in our own words; no publisher artwork or rulebook text in the repository
  (see the README disclaimer).
