# Architecture

How the engine is built. It follows the sibling project `wonders` (same tooling, same layering,
same "content is data, behaviour is pluggable" rule), adapted to a roll-and-write dice game. Rules:
[`rules/ganz-schoen-clever.md`](rules/ganz-schoen-clever.md); what the successor games demand of
this design: [`variants.md`](variants.md). Parts marked *(planned)* do not exist yet.

## Goals

1. **A rules-exact engine** for *Ganz schön clever* (1–4 players and solo), extensible to the
   successor games without rewriting the core.
2. **Made for agents and learning:** explicit, serializable state; a uniform decision interface;
   legal-action masks; deterministic, replayable games from a seed.
3. **Fast enough for self-play:** millions of games for training and benchmarks; no I/O or
   rendering in the hot path.
4. **Dependency-light core:** `click` only; PyTorch strictly optional (`[ml]` extra).

## Packages

```
clever/
  sheets/    static content: sheet definitions as JSON (data/<id>.json), typed loader (spec.py)
  areas/     area kinds: the behaviour behind a colour area (base.py hooks, grid.py, track.py, registry)
  engine/    dice.py, actions.py, player.py (state, scoring), game.py (the coroutine),
             observation.py, record.py
  agents/    Agent interface, RandomAgent, play_match (scripted agents and the benchmark: planned)
  env/       (planned) Gym-/PettingZoo-style environments with action masks, vector envs
  play/      (planned) local browser play, like wonders' GUI
  ml/        (planned, optional torch) policy/value network, training
  render.py  plain-text sheets and score tables
  cli.py     `clever play | replay | sheet`
```

Import direction is one-way: `sheets` → `areas` → `engine` → `agents` → `env` → `play`/`ml`.

## Content is data

A variant's sheet is one JSON file under `clever/sheets/data/` (`ganz_schoen_clever.json`): the
dice, the wild die, rounds per player count, round gifts, action tracks (with their lengths), rule
flags, and each **area** as `{"id", "kind", "dice", ...parameters}`. `sheets/spec.py` parses it into
a frozen `Sheet` and checks every cross-reference (bonuses name existing areas and actions).

Bonuses are short strings in the JSON: `"fox"`, an action name (`"reroll"`, `"extra_die"`),
`"X:blue"` (mark a field), `"4:orange"` (enter a number), `"X:yellow|blue|green"` (the area is the
player's choice), and a list of these for a choice (the round-4 gift).

## Area kinds (the pluggable behaviour)

An `Area` (`areas/base.py`) is built once per game from its spec and holds no player state. A
player's state of an area is a plain `list[int]`, one slot per field: `EMPTY` (0), `CROSS` (−1, a
mark without a number) or the number entered. Every kind answers the same hooks, so the engine
never type-switches on a concrete kind:

* `accepts(die)` and `die_value(die, values)`: which dice the area takes (its colours plus the wild
  die) and what number a die stands for (blue: the sum of blue and white).
* `entries(state, value) -> list[int]`: the fields a number may go to; `None` is an X.
* `apply(state, field, value) -> list[Bonus]`: fill the field and return the bonuses earned
  (the field's own bonus and every line it completes).
* `score(state)`, `render(state)`, `field_label(field)`.

Two parameterised kinds cover the first game:

* `grid` (yellow, blue): fields in any order; `null` cells are no field (pre-crossed or a symbol);
  row/column/extra-line bonuses on completion; column points and/or a points-by-count table.
* `track` (green, orange, purple): left to right; per-field minimum, multiplier, bonus and points;
  `order: increasing` with `reset_after` (purple); score `sum` or `last` (green).

The successor games add kinds (see `variants.md`, *Consequences*). Some of them will need more than
a number per die use (which roll it came from, who uses it, the dice it sends to the platter). The
hooks then take a richer *die use* object instead of `value`. That change is deferred until the first
variant needs it, so the base game carries no unused fields.

## The turn as a coroutine

As in `wonders` (`Game.age_steps`), **one coroutine is the single source of truth for turn order**:
`Game.steps()` yields a `DecisionPoint(kind, seats)` and receives `{seat: Action}`. `drive(game,
policy)` runs it; matches, replays and (later) the environments all go through it.
`Game.legal_actions(seat)` lists the open decision's choices.

| Kind           | Who                                      | Choices |
|----------------|------------------------------------------|---------|
| `ACTIVE_PICK`  | the active player, after each roll       | `pick(die, area, field)`, `reroll`, `skip` (only if nothing is usable, unless the variant allows it) |
| `PASSIVE_PICK` | all passive players **at once**          | `pick` from the platter, else from the active player's dice fields, else `skip` |
| `EXTRA_DIE`    | at the end of one's own turn part        | `pick` (any die, each die once per turn part) or `stop` |
| `BONUS`        | whoever earned a mark/number bonus with a choice; the round-4 gift (all players at once) | `place(area, field)` |

* A decision with **exactly one legal action is taken automatically** and neither yielded nor
  recorded, so every yielded decision is a real choice.
* Bonuses resolve in a queue; a bonus earned while placing a bonus is resolved immediately
  (chaining). Foxes and actions need no decision; a mark or number with a single possible field is
  placed directly; one that fits nowhere is lost.
* Passive players' picks are revealed together; their bonus placements and extra dice then follow
  seat by seat (their sheets are independent, so the order does not matter).
* Solo: every round is an active turn, then a passive turn (roll all six; the three lowest go to the
  platter, ties broken by landing order; the other three serve as the dice fields for the fallback).

## Observation, information and randomness

The game has **no hidden information**: every sheet and every die is public, and the only
uncertainty is future rolls. `Game.observe(seat)` gives the full public state from one seat's view:
the sheets **from the observer's seat on** (own sheet first), every die's value and location, the
dice fields in order, the extra dice already taken, round and roll, and the open decision with its
legal actions. Search agents can sample future rolls directly; no world sampling is needed.

## Determinism and records

* Dice come from a `DiceSource`. `RandomDice(seed)` is a seeded RNG. A roll returns the dice in
  **landing order** with their values; the order breaks solo ties ("closest to the platter").
* `GameRecord` (the replayable notation): sheet, players, names, seed, **every roll** (with its
  landing order), every real decision, and the final totals. `replay()` re-simulates from the
  recorded rolls through `ScriptedDice`, without any RNG, so records survive RNG or agent changes;
  it checks the totals. Actions are stored compactly (`["pick", "white", "blue", 4]`).
* A golden-digest test pins that games stay bit-identical (`tests/test_record.py`; update it only for
  deliberate rule or agent changes).

## Action space for learning *(planned, phase 4)*

A fixed discrete space per variant, derived from the sheet: `(die, area, field)` for every die and
field (base game: 6 dice × 56 fields = 336), one `place` per field for bonuses (56), and the
controls `reroll`, `skip`, `stop`: 395 actions, each decision with a mask.

## Speed and caches

Random agents, one core, Python 3.14 (December 2026):

| Players | Games/s with an observation per decision | Engine only |
|---------|------------------------------------------|-------------|
| 1       | ~1,760                                   | ~3,280      |
| 2       | ~930                                     | ~1,880      |
| 4       | ~500                                     | ~1,090      |

What keeps it fast (games stay bit-identical; the golden digests pin that):

* **Per sheet, once** (`CompiledSheet`, cached by sheet *object*, since `Sheet` equality ignores area
  parameters): the area objects, per die the areas that take it, and interned `Action` objects for
  every pick and placement, so listing legal moves allocates no actions.
* **Per player, until the sheet changes:** the score and the observation's `SheetView`, keyed by
  `PlayerState.version`. Every change goes through `PlayerState.enter / add_fox / unlock / spend`,
  which bump it; nothing else may change a sheet. Cached views are shared between observations, so
  they are read-only (tuples and mapping proxies).
* Grid fields are indexed by number; track lookups and counts use list built-ins; no transcript text
  is built unless the game logs.

Observations are still about half of the time. The phase-4 encoders should therefore read
`PlayerState` directly rather than build `Observation`s. Copying a position mid-turn (for search
and analysis) currently means a full replay (0.35 ms solo, 0.9 ms with 4 players); a cheaper
`Game.fork()` (a snapshot at the turn's start plus a replay of that turn only) is planned for phase 2.

## Testing

* `tests/test_sheet.py`: transcription invariants (7 sources per 7-slot action track, 5 foxes, field
  counts) and loader errors.
* `tests/test_areas.py`: every area's rules, including the rulebook's scoring examples.
* `tests/test_game.py`: the turn rules on scripted dice: the rulebook's turn and extra-die examples,
  the platter rule, rerolls, skipping, the passive fallback, simultaneous picks, bonus chains and
  forfeits, the gifts, solo, foxes and the tie-break; every [rule
  decision](rules/ganz-schoen-clever.md#rule-decisions) is pinned here.
* `tests/test_record.py`: hundreds of random games for 1–4 players keep the rules' invariants and
  replay exactly from their JSON records; golden digests.
* `tests/test_caches.py`: cached scores and views always equal a fresh computation during play, are
  read-only, and are never shared between different sheet objects.
